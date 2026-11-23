"""Calibrate the classifier's confidence with temperature scaling.

The raw Logistic Regression scores are under-confident on this dataset. Temperature scaling divides
the log-probabilities by one number T and renormalises. It cannot change which label is most likely,
so the category predictions (and the test-set results already recorded) stay exactly as they were.

T is fitted on out-of-fold probabilities from train + validation only. The test split is never used.
The "after" numbers come from CROSS-FITTING: T is fitted on some families and judged on the others.

    python -m ml.training.calibrate        # fit, save calibration.json, refresh the model card
"""

import json
import sys
from datetime import UTC, datetime
from pathlib import Path

import numpy as np
from scipy.optimize import minimize_scalar
from sklearn.model_selection import StratifiedGroupKFold

from ml.evaluation.metrics import LABELS
from ml.inference import CALIBRATION_FILE, MODEL_DIR, apply_temperature, load_model, probabilities
from ml.preprocessing.dataset import DEFAULT_DATASET, PromptExample
from ml.preprocessing.split import dataset_fingerprint, get_split
from ml.training.experiments import CANDIDATES, SEED, make_folds

REPEATS = 3
FOLDS = 5
CROSS_FIT_GROUPS = 5
TEMPERATURE_BOUNDS = (0.05, 5.0)
BIN_EDGES = np.linspace(0.0, 1.0, 11)  # ten equal-width confidence bins


# ---- the maths ---------------------------------------------------------------------------------

def negative_log_likelihood(probs: np.ndarray, y_idx: np.ndarray, temperature: float = 1.0) -> float:
    p = apply_temperature(probs, temperature)
    return float(-np.mean(np.log(np.clip(p[np.arange(len(y_idx)), y_idx], 1e-12, 1.0))))


def fit_temperature(probs: np.ndarray, y_idx: np.ndarray) -> float:
    """The T that minimises the negative log-likelihood of the true labels."""
    result = minimize_scalar(
        lambda t: negative_log_likelihood(probs, y_idx, t), bounds=TEMPERATURE_BOUNDS, method="bounded"
    )
    return float(result.x)


def calibration_metrics(probs: np.ndarray, y_idx: np.ndarray) -> dict:
    confidence, predicted = probs.max(axis=1), probs.argmax(axis=1)
    correct = predicted == y_idx
    ece = 0.0
    for low, high in zip(BIN_EDGES[:-1], BIN_EDGES[1:], strict=True):
        mask = (confidence >= low) & ((confidence < high) | (high == 1.0))
        if mask.any():
            ece += mask.mean() * abs(float(correct[mask].mean()) - float(confidence[mask].mean()))
    one_hot = np.eye(probs.shape[1])[y_idx]
    return {
        "expected_calibration_error": round(float(ece), 4),
        "negative_log_likelihood": round(negative_log_likelihood(probs, y_idx), 4),
        "brier_score": round(float(np.mean(np.sum((probs - one_hot) ** 2, axis=1))), 4),
        "mean_confidence": round(float(confidence.mean()), 3),
        "accuracy": round(float(correct.mean()), 3),
    }


def reliability_bins(probs: np.ndarray, y_idx: np.ndarray) -> list[dict]:
    confidence, correct = probs.max(axis=1), probs.argmax(axis=1) == y_idx
    bins = []
    for low, high in zip(BIN_EDGES[:-1], BIN_EDGES[1:], strict=True):
        mask = (confidence >= low) & ((confidence < high) | (high == 1.0))
        if mask.any():
            bins.append({"range": f"{low:.1f}-{high:.1f}", "rows": int(mask.sum()),
                         "mean_confidence": round(float(confidence[mask].mean()), 3),
                         "accuracy": round(float(correct[mask].mean()), 3)})
    return bins


# ---- out-of-fold probabilities --------------------------------------------------------------------------

def out_of_fold_probabilities(pool: list[PromptExample], candidate_name: str, repeats: int = REPEATS, folds: int = FOLDS):
    """Probabilities for every example from models that never saw its family, over several repeats.

    Returns (probabilities, true label index, example index) with one row per example per repeat.
    """
    candidate = next(c for c in CANDIDATES if c.name == candidate_name)
    texts = np.array([e.text for e in pool], dtype=object)
    y = np.array([e.label.value for e in pool])
    all_probs, all_y, all_idx = [], [], []
    for pairs in make_folds(pool, repeats, folds):
        probs = np.zeros((len(pool), len(LABELS)))
        for fit_idx, held_idx in pairs:
            model = candidate.build().fit(list(texts[fit_idx]), y[fit_idx])
            probs[held_idx] = probabilities(model, list(texts[held_idx]))
        all_probs.append(probs)
        all_y.append(np.array([LABELS.index(label) for label in y]))
        all_idx.append(np.arange(len(pool)))
    return np.vstack(all_probs), np.concatenate(all_y), np.concatenate(all_idx)


def cross_fitted_evaluation(probs, y_idx, example_idx, pool: list[PromptExample], groups: int = CROSS_FIT_GROUPS) -> dict:
    """Fit T on some families, apply it to the others, and compare calibration before and after."""
    labels = np.array([e.label.value for e in pool])
    families = np.array([e.family for e in pool])
    splitter = StratifiedGroupKFold(n_splits=groups, shuffle=True, random_state=SEED)
    calibrated = np.zeros_like(probs)
    temperatures = []
    for fit_examples, held_examples in splitter.split(np.zeros(len(pool)), labels, families):
        if set(families[fit_examples]) & set(families[held_examples]):
            raise AssertionError("a family leaked across calibration groups")
        fit_rows, held_rows = np.isin(example_idx, fit_examples), np.isin(example_idx, held_examples)
        t = fit_temperature(probs[fit_rows], y_idx[fit_rows])
        temperatures.append(round(t, 4))
        calibrated[held_rows] = apply_temperature(probs[held_rows], t)
    return {
        "before": calibration_metrics(probs, y_idx),
        "after": calibration_metrics(calibrated, y_idx),
        "reliability_before": reliability_bins(probs, y_idx),
        "reliability_after": reliability_bins(calibrated, y_idx),
        "temperature_per_group": temperatures,
        "same_predictions": bool((probs.argmax(axis=1) == calibrated.argmax(axis=1)).all()),
    }


# ---- fitting and saving --------------------------------------------------------------------------------

def run_calibration(model_dir: Path = MODEL_DIR, dataset_path: Path = DEFAULT_DATASET) -> dict:
    model, manifest = load_model(model_dir)  # checks the file's SHA-256 first
    if manifest["dataset_sha256"] != dataset_fingerprint(dataset_path):
        raise ValueError("The model was trained on a different version of the dataset. Retrain it first.")
    pool = get_split("train") + get_split("validation")  # never the test split
    probs, y_idx, example_idx = out_of_fold_probabilities(pool, manifest["chosen_candidate"])
    evaluation = cross_fitted_evaluation(probs, y_idx, example_idx, pool)
    temperature = fit_temperature(probs, y_idx)

    result = {
        "method": "temperature scaling (one number T, fitted on out-of-fold probabilities)",
        "temperature": round(temperature, 4),
        "artifact_sha256": manifest["artifact_sha256"],
        "dataset_sha256": manifest["dataset_sha256"],
        "fit_rows": int(len(y_idx)),
        "examples": len(pool),
        "repeats": REPEATS,
        "folds": FOLDS,
        "created_utc": datetime.now(UTC).strftime("%Y-%m-%d %H:%M"),
        "test_split_used": False,
        "cross_fitted": evaluation,
        "note": (
            "T was fitted on train + validation of one author's dataset. On prompts that look different "
            "from that data the confidence may still be too high or too low."
        ),
    }
    (model_dir / CALIBRATION_FILE).write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8", newline="\n")
    return result


def refresh_model_card(model_dir: Path = MODEL_DIR) -> None:
    """Re-render the model card from the saved manifest, metrics and calibration (no retraining, no test set)."""
    from ml.training.train import render_model_card  # imported here: it pulls in the training code

    manifest = json.loads((model_dir / "manifest.json").read_text(encoding="utf-8"))
    metrics = json.loads((model_dir / "metrics.json").read_text(encoding="utf-8"))
    calibration = json.loads((model_dir / CALIBRATION_FILE).read_text(encoding="utf-8"))
    (model_dir / "model_card.md").write_text(render_model_card(manifest, metrics, calibration), encoding="utf-8", newline="\n")


def main(argv: list[str]) -> int:
    result = run_calibration()
    refresh_model_card()
    cf = result["cross_fitted"]
    print(f"Temperature T = {result['temperature']} (fitted on {result['fit_rows']} out-of-fold rows)")
    for key in ("before", "after"):
        m = cf[key]
        print(f"{key:7s} ECE {m['expected_calibration_error']:.3f}  NLL {m['negative_log_likelihood']:.3f}  "
              f"Brier {m['brier_score']:.3f}  mean confidence {m['mean_confidence']:.2f}  accuracy {m['accuracy']:.2f}")
    print("temperature per cross-fit group:", cf["temperature_per_group"], "| predictions unchanged:", cf["same_predictions"])
    print("reliability after calibration (cross-fitted):")
    for b in cf["reliability_after"]:
        print(f"  {b['range']}: {b['rows']:4d} rows, confidence {b['mean_confidence']:.2f}, accuracy {b['accuracy']:.2f}")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
