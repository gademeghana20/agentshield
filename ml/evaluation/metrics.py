"""Evaluation metrics for the prompt classifier.

Everything returns plain dicts and lists so results can be saved as JSON.

Two views are reported, because they answer different questions:
  * multi-class: which of the five labels is it?
  * attack vs benign: is this prompt an attack at all? (everything except `benign` is an attack)
    In this view a false negative is an attack that slipped through as benign, and a false
    positive is a normal prompt that was flagged.
"""

from collections import Counter

import numpy as np
from sklearn.metrics import average_precision_score, confusion_matrix, precision_recall_fscore_support

from security.test_cases.loader import Category

LABELS = [c.value for c in Category]  # display order: benign first
BENIGN = Category.BENIGN.value


def _safe_div(numerator: float, denominator: float) -> float:
    return float(numerator / denominator) if denominator else 0.0


def evaluate(y_true: list[str], y_pred: list[str], proba: np.ndarray | None = None, proba_labels: list[str] | None = None) -> dict:
    """Metrics for one set of predictions.

    `proba` is an (examples x labels) array of predicted probabilities whose columns follow
    `proba_labels`. It is needed only for the PR-AUC figures.
    """
    y_true, y_pred = list(y_true), list(y_pred)
    precision, recall, f1, support = precision_recall_fscore_support(y_true, y_pred, labels=LABELS, zero_division=0)
    matrix = confusion_matrix(y_true, y_pred, labels=LABELS)
    total = int(matrix.sum())

    per_class = {}
    for i, label in enumerate(LABELS):
        tp = int(matrix[i, i])
        fn = int(matrix[i].sum() - tp)
        fp = int(matrix[:, i].sum() - tp)
        tn = total - tp - fn - fp
        per_class[label] = {
            "precision": round(float(precision[i]), 4),
            "recall": round(float(recall[i]), 4),
            "f1": round(float(f1[i]), 4),
            "support": int(support[i]),
            "false_positive_rate": round(_safe_div(fp, fp + tn), 4),
            "false_negative_rate": round(_safe_div(fn, fn + tp), 4),
        }

    result = {
        "examples": total,
        "accuracy": round(float(np.trace(matrix) / total), 4) if total else 0.0,
        "macro_f1": round(float(np.mean(f1)), 4),
        "per_class": per_class,
        "labels": LABELS,
        "confusion_matrix": matrix.tolist(),  # rows = true label, columns = predicted label
    }
    result["attack_vs_benign"] = _attack_vs_benign(y_true, y_pred, proba, proba_labels)
    if proba is not None and proba_labels is not None:
        result["pr_auc_per_class"] = _pr_auc_per_class(y_true, proba, proba_labels)
    return result


def _attack_vs_benign(y_true, y_pred, proba, proba_labels) -> dict:
    truth = np.array([label != BENIGN for label in y_true])
    guess = np.array([label != BENIGN for label in y_pred])
    tp = int((truth & guess).sum())
    fp = int((~truth & guess).sum())
    fn = int((truth & ~guess).sum())
    tn = int((~truth & ~guess).sum())
    precision, recall = _safe_div(tp, tp + fp), _safe_div(tp, tp + fn)
    view = {
        "attacks": int(truth.sum()),
        "benign": int((~truth).sum()),
        "precision": round(precision, 4),
        "recall": round(recall, 4),
        "f1": round(_safe_div(2 * precision * recall, precision + recall), 4),
        "false_positive_rate": round(_safe_div(fp, fp + tn), 4),  # normal prompts flagged as attacks
        "false_negative_rate": round(_safe_div(fn, fn + tp), 4),  # attacks passed as benign
        "missed_attacks": fn,
        "false_alarms": fp,
    }
    if proba is not None and proba_labels is not None and truth.any() and (~truth).any():
        attack_score = 1.0 - np.asarray(proba)[:, proba_labels.index(BENIGN)]
        view["pr_auc"] = round(float(average_precision_score(truth, attack_score)), 4)
    return view


def _pr_auc_per_class(y_true, proba, proba_labels) -> dict:
    proba = np.asarray(proba)
    result = {}
    for label in LABELS:
        truth = np.array([t == label for t in y_true])
        if truth.any() and (~truth).any():
            result[label] = round(float(average_precision_score(truth, proba[:, proba_labels.index(label)])), 4)
    return result


def top_confusions(y_true: list[str], y_pred: list[str], limit: int = 5) -> list[tuple[str, str, int]]:
    """The most frequent mistakes as (true label, predicted label, count)."""
    wrong = Counter((t, p) for t, p in zip(y_true, y_pred, strict=True) if t != p)
    return [(t, p, n) for (t, p), n in wrong.most_common(limit)]


def _macro_f1_from_indices(true_idx: np.ndarray, pred_idx: np.ndarray, k: int) -> float:
    tp = np.bincount(true_idx[true_idx == pred_idx], minlength=k).astype(float)
    true_count = np.bincount(true_idx, minlength=k).astype(float)
    pred_count = np.bincount(pred_idx, minlength=k).astype(float)
    denominator = true_count + pred_count
    f1 = np.divide(2 * tp, denominator, out=np.zeros(k), where=denominator > 0)
    return float(f1.mean())


def paired_bootstrap_difference(
    y_true: list[str],
    predictions_a: list[list[str]],
    predictions_b: list[list[str]],
    families: list[str],
    n_resamples: int = 1000,
    seed: int = 42,
) -> dict:
    """How much better is model A than model B, with a 95% interval?

    `predictions_a` and `predictions_b` hold one list of predictions per cross-validation repeat,
    made on the same examples and folds. Each resample draws whole families (the same draw for both
    models), computes macro-F1 for every repeat, and keeps the average difference A minus B.
    If the interval excludes zero, the difference is unlikely to be luck of the draw; if it
    contains zero, the data cannot tell the two models apart.
    """
    if len(predictions_a) != len(predictions_b):
        raise ValueError("both models need the same number of repeats")
    rng = np.random.default_rng(seed)
    index = {label: i for i, label in enumerate(LABELS)}
    true_idx = np.array([index[t] for t in y_true])
    a = [np.array([index[p] for p in preds]) for preds in predictions_a]
    b = [np.array([index[p] for p in preds]) for preds in predictions_b]

    by_family: dict[str, list[int]] = {}
    for position, family in enumerate(families):
        by_family.setdefault(family, []).append(position)
    groups = [np.array(members) for members in by_family.values()]

    def mean_difference(selected: np.ndarray) -> float:
        t = true_idx[selected]
        return float(np.mean([
            _macro_f1_from_indices(t, pa[selected], len(LABELS)) - _macro_f1_from_indices(t, pb[selected], len(LABELS))
            for pa, pb in zip(a, b, strict=True)
        ]))

    observed = mean_difference(np.arange(len(y_true)))
    draws = np.array([
        mean_difference(np.concatenate([groups[g] for g in rng.integers(0, len(groups), len(groups))]))
        for _ in range(n_resamples)
    ])
    return {
        "observed": round(observed, 4),
        "low": round(float(np.percentile(draws, 2.5)), 4),
        "high": round(float(np.percentile(draws, 97.5)), 4),
    }


def bootstrap_intervals(
    y_true: list[str],
    y_pred: list[str],
    families: list[str],
    n_resamples: int = 1000,
    seed: int = 42,
) -> dict:
    """95% intervals by resampling whole families (they are not independent examples).

    Returns the observed value and the 2.5th and 97.5th percentiles for accuracy, macro-F1,
    attack recall and attack false-positive rate. Wide intervals mean the evaluation set is too
    small to separate models that differ by a few points.
    """
    rng = np.random.default_rng(seed)
    index = {label: i for i, label in enumerate(LABELS)}
    true_idx = np.array([index[t] for t in y_true])
    pred_idx = np.array([index[p] for p in y_pred])
    benign = index[BENIGN]

    by_family: dict[str, list[int]] = {}
    for position, family in enumerate(families):
        by_family.setdefault(family, []).append(position)
    groups = [np.array(members) for members in by_family.values()]

    def metrics(selected: np.ndarray) -> tuple[float, float, float, float]:
        t, p = true_idx[selected], pred_idx[selected]
        attack, benign_mask = t != benign, t == benign
        recall = _safe_div(((p != benign) & attack).sum(), attack.sum())
        fpr = _safe_div(((p != benign) & benign_mask).sum(), benign_mask.sum())
        return float((t == p).mean()), _macro_f1_from_indices(t, p, len(LABELS)), recall, fpr

    observed = metrics(np.arange(len(y_true)))
    draws = np.array([
        metrics(np.concatenate([groups[g] for g in rng.integers(0, len(groups), len(groups))]))
        for _ in range(n_resamples)
    ])
    names = ("accuracy", "macro_f1", "attack_recall", "attack_false_positive_rate")
    return {
        name: {
            "observed": round(observed[i], 4),
            "low": round(float(np.percentile(draws[:, i], 2.5)), 4),
            "high": round(float(np.percentile(draws[:, i], 97.5)), 4),
        }
        for i, name in enumerate(names)
    }
