import json
import shutil

import numpy as np
import pytest

from ml.evaluation.metrics import LABELS
from ml.inference import CALIBRATION_FILE, MODEL_DIR, apply_temperature, load_calibration, load_model
from ml.preprocessing.dataset import DEFAULT_DATASET
from ml.preprocessing.split import dataset_fingerprint, get_split
from ml.training import calibrate
from ml.training.calibrate import (
    calibration_metrics,
    cross_fitted_evaluation,
    fit_temperature,
    out_of_fold_probabilities,
    refresh_model_card,
    reliability_bins,
    run_calibration,
)


def softmax(logits):
    e = np.exp(logits - logits.max(axis=1, keepdims=True))
    return e / e.sum(axis=1, keepdims=True)


# ---- temperature scaling ---------------------------------------------------------------------------

def test_temperature_one_changes_nothing():
    probs = softmax(np.random.default_rng(0).normal(size=(20, 5)))
    assert np.allclose(apply_temperature(probs, 1.0), probs)


@pytest.mark.parametrize("temperature", [0.1, 0.5, 2.0, 5.0])
def test_temperature_never_changes_the_most_likely_label(temperature):
    probs = softmax(np.random.default_rng(1).normal(size=(200, 5)) * 2)
    scaled = apply_temperature(probs, temperature)
    assert (scaled.argmax(axis=1) == probs.argmax(axis=1)).all()
    assert np.allclose(scaled.sum(axis=1), 1.0)


def test_low_temperature_sharpens_and_high_temperature_softens():
    probs = np.array([[0.5, 0.3, 0.2]])
    assert apply_temperature(probs, 0.5).max() > 0.5 > apply_temperature(probs, 2.0).max()


def test_zero_probabilities_do_not_produce_nan():
    scaled = apply_temperature(np.array([[1.0, 0.0, 0.0]]), 0.3)
    assert np.isfinite(scaled).all() and scaled.argmax() == 0


def test_fit_temperature_recovers_a_known_value():
    """Labels are drawn from probabilities sharpened by T=0.5; the model reports the unsharpened ones."""
    rng = np.random.default_rng(2)
    logits = rng.normal(size=(6000, 5)) * 1.5
    model_probs = softmax(logits)
    true_probs = softmax(logits / 0.5)
    labels = np.array([rng.choice(5, p=row) for row in true_probs])
    assert fit_temperature(model_probs, labels) == pytest.approx(0.5, abs=0.04)


def test_an_already_calibrated_model_gets_a_temperature_near_one():
    rng = np.random.default_rng(3)
    probs = softmax(rng.normal(size=(6000, 5)))
    labels = np.array([rng.choice(5, p=row) for row in probs])
    assert fit_temperature(probs, labels) == pytest.approx(1.0, abs=0.06)


# ---- the metrics, checked by hand --------------------------------------------------------------------

def test_calibration_metrics_hand_computed():
    probs = np.array([[0.9, 0.1], [0.9, 0.1]])
    y = np.array([0, 1])  # confident both times, right once
    m = calibration_metrics(probs, y)
    assert m["mean_confidence"] == 0.9 and m["accuracy"] == 0.5
    assert m["expected_calibration_error"] == pytest.approx(0.4)          # |0.5 - 0.9|
    assert m["negative_log_likelihood"] == pytest.approx(1.2040, abs=1e-3)  # (-ln 0.9 - ln 0.1) / 2
    assert m["brier_score"] == pytest.approx(0.82)                         # (0.02 + 1.62) / 2


def test_a_well_calibrated_model_has_a_small_error():
    rng = np.random.default_rng(4)
    probs = softmax(rng.normal(size=(20000, 4)) * 1.5)
    labels = np.array([rng.choice(4, p=row) for row in probs])
    assert calibration_metrics(probs, labels)["expected_calibration_error"] < 0.03


def test_an_overconfident_model_has_a_large_error():
    rng = np.random.default_rng(5)
    labels = rng.integers(0, 4, 4000)
    probs = np.full((4000, 4), 0.01)
    probs[np.arange(4000), (labels + rng.integers(0, 2, 4000) * 1) % 4] = 0.97  # right about half the time, always sure
    assert calibration_metrics(probs, labels)["expected_calibration_error"] > 0.3


def test_reliability_bins_account_for_every_row():
    probs = softmax(np.random.default_rng(6).normal(size=(500, 5)))
    labels = np.random.default_rng(7).integers(0, 5, 500)
    assert sum(b["rows"] for b in reliability_bins(probs, labels)) == 500


# ---- cross-fitting on the real data ---------------------------------------------------------------------

@pytest.fixture(scope="module")
def pool():
    return get_split("train") + get_split("validation")


@pytest.fixture(scope="module")
def baseline_oof(pool):
    return out_of_fold_probabilities(pool, "baseline_lr_word", repeats=1)


def test_out_of_fold_probabilities_cover_every_example(pool, baseline_oof):
    probs, y_idx, example_idx = baseline_oof
    assert probs.shape == (len(pool), len(LABELS)) and np.allclose(probs.sum(axis=1), 1.0)
    assert sorted(example_idx) == list(range(len(pool)))
    assert [LABELS[i] for i in y_idx] == [e.label.value for e in pool]


def test_cross_fitted_calibration_improves_an_underconfident_model(pool, baseline_oof):
    result = cross_fitted_evaluation(*baseline_oof, pool)
    assert result["after"]["expected_calibration_error"] < result["before"]["expected_calibration_error"]
    assert result["after"]["negative_log_likelihood"] < result["before"]["negative_log_likelihood"]
    assert result["same_predictions"] is True
    assert len(result["temperature_per_group"]) == 5 and all(t < 1 for t in result["temperature_per_group"])
    assert result["before"]["accuracy"] == result["after"]["accuracy"]


def test_cross_fitting_is_deterministic(pool, baseline_oof):
    assert cross_fitted_evaluation(*baseline_oof, pool) == cross_fitted_evaluation(*baseline_oof, pool)


# ---- saving and using it -----------------------------------------------------------------------------------

@pytest.fixture(scope="module")
def calibrated_copy(tmp_path_factory):
    """A copy of the real saved model with a fresh calibration, so the repository files are never touched."""
    copy = tmp_path_factory.mktemp("model") / "m"
    copy.mkdir()
    for name in ("manifest.json", "model.joblib", "metrics.json"):
        shutil.copy(MODEL_DIR / name, copy / name)
    requested = []
    real = calibrate.get_split
    calibrate.get_split = lambda name, allow_test=False, **kw: (requested.append((name, allow_test)), real(name, allow_test=allow_test, **kw))[1]
    try:
        result = run_calibration(copy)
    finally:
        calibrate.get_split = real
    return copy, result, requested


def test_calibration_never_uses_the_test_split(calibrated_copy):
    _, result, requested = calibrated_copy
    assert {name for name, _ in requested} == {"train", "validation"} and not any(allow for _, allow in requested)
    assert result["test_split_used"] is False


def test_saved_calibration_describes_how_it_was_made(calibrated_copy):
    copy, result, _ = calibrated_copy
    saved = json.loads((copy / CALIBRATION_FILE).read_text(encoding="utf-8"))
    manifest = json.loads((copy / "manifest.json").read_text(encoding="utf-8"))
    assert saved == result
    assert saved["artifact_sha256"] == manifest["artifact_sha256"] and saved["dataset_sha256"] == dataset_fingerprint(DEFAULT_DATASET)
    assert 0.05 <= saved["temperature"] < 1 and saved["examples"] == 428 and saved["fit_rows"] == 428 * 3
    assert saved["cross_fitted"]["after"]["expected_calibration_error"] < saved["cross_fitted"]["before"]["expected_calibration_error"]


def test_load_calibration_accepts_a_matching_model_and_rejects_a_stale_one(calibrated_copy):
    copy, _, _ = calibrated_copy
    _, manifest = load_model(copy)
    assert load_calibration(copy, manifest)["temperature"] > 0
    with pytest.raises(ValueError, match="different model file"):
        load_calibration(copy, {**manifest, "artifact_sha256": "0" * 64})


def test_no_calibration_file_means_none(tmp_path):
    assert load_calibration(tmp_path) is None


def test_the_model_card_is_refreshed_with_the_calibration(calibrated_copy):
    copy, result, _ = calibrated_copy
    refresh_model_card(copy)
    text = (copy / "model_card.md").read_text(encoding="utf-8")
    assert "### After calibration" in text and str(result["temperature"]) in text
    assert "cannot change which label is most likely" in text
    assert "Evaluation on the locked test set (used once)" in text  # the original test results are still there


# ---- the real files in the repository ---------------------------------------------------------------------------

def test_the_saved_calibration_belongs_to_the_saved_model():
    _, manifest = load_model()
    saved = load_calibration(MODEL_DIR, manifest)
    assert saved is not None and saved["test_split_used"] is False
    assert saved["cross_fitted"]["same_predictions"] is True
    assert saved["cross_fitted"]["after"]["expected_calibration_error"] < 0.1
    assert "### After calibration" in (MODEL_DIR / "model_card.md").read_text(encoding="utf-8")
