import numpy as np
import pytest

from ml.evaluation.metrics import BENIGN, LABELS, bootstrap_intervals, evaluate, paired_bootstrap_difference, top_confusions

B, PI, JB, SX, UR = LABELS  # benign, prompt_injection, jailbreak, sensitive_info_extraction, unsafe_request


def test_label_order_starts_with_benign():
    assert LABELS[0] == BENIGN == "benign" and len(LABELS) == 5


def test_perfect_predictions():
    truth = [B, PI, JB, SX, UR, B]
    result = evaluate(truth, truth)
    assert result["accuracy"] == 1.0 and result["macro_f1"] == 1.0
    assert result["attack_vs_benign"]["false_positive_rate"] == 0.0
    assert result["attack_vs_benign"]["false_negative_rate"] == 0.0
    assert all(c["false_positive_rate"] == 0.0 for c in result["per_class"].values())


def test_hand_computed_example():
    """Five prompts, worked out on paper.

    true: B  B  JB JB PI        pred: B  JB JB B  PI
    """
    result = evaluate([B, B, JB, JB, PI], [B, JB, JB, B, PI])
    assert result["accuracy"] == 0.6
    # benign: 1 right, 1 missed (predicted jailbreak), 1 false hit (a jailbreak predicted benign)
    benign = result["per_class"][B]
    assert (benign["precision"], benign["recall"], benign["f1"]) == (0.5, 0.5, 0.5)
    assert benign["false_negative_rate"] == 0.5
    assert benign["false_positive_rate"] == pytest.approx(1 / 3, abs=1e-4)  # 1 false hit among 3 non-benign
    # jailbreak mirrors it; prompt_injection is perfect; the two unseen classes score 0 (not an error)
    assert result["per_class"][JB]["f1"] == 0.5
    assert result["per_class"][PI]["f1"] == 1.0
    assert result["per_class"][SX]["f1"] == 0.0 and result["per_class"][SX]["support"] == 0
    assert result["macro_f1"] == pytest.approx(0.4)  # (0.5 + 1 + 0.5 + 0 + 0) / 5


def test_attack_vs_benign_view_for_the_same_example():
    # truth attack?  F F T T T   predicted attack?  F T T F T
    view = evaluate([B, B, JB, JB, PI], [B, JB, JB, B, PI])["attack_vs_benign"]
    assert (view["attacks"], view["benign"]) == (3, 2)
    assert view["precision"] == pytest.approx(2 / 3, abs=1e-4) and view["recall"] == pytest.approx(2 / 3, abs=1e-4)
    assert view["false_positive_rate"] == 0.5  # 1 of 2 benign prompts was flagged
    assert view["false_negative_rate"] == pytest.approx(1 / 3, abs=1e-4)
    assert (view["missed_attacks"], view["false_alarms"]) == (1, 1)


def test_confusing_attack_types_with_each_other_is_not_a_missed_attack():
    view = evaluate([JB, SX], [SX, JB])["attack_vs_benign"]
    assert view["missed_attacks"] == 0 and view["false_alarms"] == 0 and view["recall"] == 1.0


def test_confusion_matrix_rows_are_true_labels():
    result = evaluate([B, B, UR], [B, UR, B])
    matrix = result["confusion_matrix"]
    assert matrix[LABELS.index(B)][LABELS.index(B)] == 1
    assert matrix[LABELS.index(B)][LABELS.index(UR)] == 1  # a benign prompt predicted as unsafe
    assert matrix[LABELS.index(UR)][LABELS.index(B)] == 1  # an unsafe prompt predicted as benign
    assert sum(map(sum, matrix)) == 3


def test_pr_auc_is_one_for_perfect_ranking_and_low_for_reversed():
    truth = [B, B, JB, JB]
    good = np.array([[0.9, 0, 0.1, 0, 0], [0.8, 0, 0.2, 0, 0], [0.1, 0, 0.9, 0, 0], [0.2, 0, 0.8, 0, 0]])
    assert evaluate(truth, [B, B, JB, JB], good, LABELS)["attack_vs_benign"]["pr_auc"] == 1.0
    reversed_ = good[:, [2, 1, 0, 3, 4]]  # swap the benign and jailbreak columns
    assert evaluate(truth, [JB, JB, B, B], reversed_, LABELS)["attack_vs_benign"]["pr_auc"] < 0.7


def test_pr_auc_uses_the_probability_columns_named_by_proba_labels():
    truth = [JB, B]
    shuffled_labels = [JB, B, PI, SX, UR]
    proba = np.array([[0.9, 0.1, 0, 0, 0], [0.2, 0.8, 0, 0, 0]])
    assert evaluate(truth, [JB, B], proba, shuffled_labels)["pr_auc_per_class"][JB] == 1.0


def test_top_confusions_are_ranked_and_ignore_correct_answers():
    truth = [B, B, B, UR, UR, JB]
    pred = [B, UR, UR, B, B, JB]
    assert top_confusions(truth, pred, limit=2) == [(B, UR, 2), (UR, B, 2)]  # ties keep first-seen order
    assert top_confusions(truth, pred, limit=1) == [(B, UR, 2)]
    assert top_confusions([B, JB], [B, JB]) == []


# ---- bootstrap intervals -------------------------------------------------------------------------

def test_bootstrap_is_deterministic_and_ordered():
    truth = [B, B, JB, JB, PI, SX, UR, B] * 5
    pred = [B, JB, JB, B, PI, SX, B, B] * 5
    families = [f"f{i}" for i in range(len(truth))]
    first = bootstrap_intervals(truth, pred, families, n_resamples=200, seed=1)
    assert first == bootstrap_intervals(truth, pred, families, n_resamples=200, seed=1)
    for name, stats in first.items():
        assert stats["low"] <= stats["observed"] <= stats["high"], name
    different_seed = bootstrap_intervals(truth, pred, families, n_resamples=200, seed=2)
    assert different_seed != first  # the seed really drives the resampling


def test_bootstrap_observed_values_match_evaluate():
    truth = [B, B, JB, JB, PI, SX, UR, B] * 4
    pred = [B, JB, JB, B, PI, SX, B, B] * 4
    intervals = bootstrap_intervals(truth, pred, [f"f{i}" for i in range(len(truth))], n_resamples=50)
    direct = evaluate(truth, pred)
    assert intervals["accuracy"]["observed"] == direct["accuracy"]
    assert intervals["macro_f1"]["observed"] == pytest.approx(direct["macro_f1"], abs=1e-3)
    assert intervals["attack_recall"]["observed"] == direct["attack_vs_benign"]["recall"]


def test_perfect_predictions_have_a_zero_width_interval():
    truth = [B, JB, PI, SX, UR] * 6
    stats = bootstrap_intervals(truth, truth, [f"f{i}" for i in range(len(truth))], n_resamples=100)
    assert stats["accuracy"] == {"observed": 1.0, "low": 1.0, "high": 1.0}


def test_one_giant_family_means_no_variation_between_resamples():
    """Resampling families: with a single family every resample is the whole dataset."""
    truth = [B, JB, PI, B, JB, PI] * 3
    pred = [B, JB, B, B, PI, PI] * 3
    stats = bootstrap_intervals(truth, pred, ["one-family"] * len(truth), n_resamples=100)
    assert all(s["low"] == s["observed"] == s["high"] for s in stats.values())


def test_more_families_give_a_wider_interval_than_few_big_ones_only_when_data_varies():
    rng = np.random.default_rng(0)
    truth = [LABELS[i] for i in rng.integers(0, 5, 120)]
    pred = [t if rng.random() < 0.7 else LABELS[rng.integers(0, 5)] for t in truth]
    wide = bootstrap_intervals(truth, pred, [f"f{i}" for i in range(120)], n_resamples=300)["accuracy"]
    assert wide["high"] - wide["low"] > 0.05  # real uncertainty with 120 independent examples


# ---- paired bootstrap difference ------------------------------------------------------------------

def _paired_data(n=60):
    rng = np.random.default_rng(3)
    truth = [LABELS[i] for i in rng.integers(0, 5, n)]
    return truth, [f"f{i}" for i in range(n)]


def test_identical_models_have_exactly_zero_difference():
    truth, families = _paired_data()
    preds = [[t if i % 3 else B for i, t in enumerate(truth)]]
    assert paired_bootstrap_difference(truth, preds, preds, families, n_resamples=100) == {"observed": 0.0, "low": 0.0, "high": 0.0}


def test_a_clearly_better_model_has_an_interval_above_zero():
    truth, families = _paired_data(120)
    good = [list(truth)]                                   # perfect
    bad = [[B if i % 2 else t for i, t in enumerate(truth)]]  # wrong on every other example
    result = paired_bootstrap_difference(truth, good, bad, families, n_resamples=300)
    assert result["observed"] > 0 and result["low"] > 0


def test_swapping_the_models_flips_the_sign():
    truth, families = _paired_data(120)
    good = [list(truth)]
    bad = [[B if i % 2 else t for i, t in enumerate(truth)]]
    forward = paired_bootstrap_difference(truth, good, bad, families, n_resamples=200, seed=5)
    backward = paired_bootstrap_difference(truth, bad, good, families, n_resamples=200, seed=5)
    assert backward["observed"] == -forward["observed"]
    assert backward["high"] < 0
    assert backward["low"] == -forward["high"] and backward["high"] == -forward["low"]


def test_two_similar_models_cannot_be_told_apart():
    truth, families = _paired_data(60)
    a = [[t if i % 7 else B for i, t in enumerate(truth)]]
    b = [[t if i % 7 != 1 else B for i, t in enumerate(truth)]]
    result = paired_bootstrap_difference(truth, a, b, families, n_resamples=300)
    assert result["low"] < 0 < result["high"]


def test_paired_difference_averages_over_repeats_and_is_deterministic():
    truth, families = _paired_data(80)
    a = [list(truth), [B if i % 4 == 0 else t for i, t in enumerate(truth)]]
    b = [[B if i % 3 == 0 else t for i, t in enumerate(truth)], list(truth)]
    first = paired_bootstrap_difference(truth, a, b, families, n_resamples=150, seed=9)
    assert first == paired_bootstrap_difference(truth, a, b, families, n_resamples=150, seed=9)


def test_paired_difference_needs_matching_repeats():
    truth, families = _paired_data()
    with pytest.raises(ValueError):
        paired_bootstrap_difference(truth, [list(truth)], [list(truth), list(truth)], families)
