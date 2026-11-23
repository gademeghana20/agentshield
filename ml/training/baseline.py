"""Baseline prompt classifier: TF-IDF features + Logistic Regression.

Trained on the `train` split and judged on `validation`. The `test` split is never touched here:
it is reserved for one final evaluation of whichever model we choose.

    python -m ml.training.baseline            # prints the results
    python -m ml.training.baseline --report   # also writes docs/reports/baseline_logreg_v1.{md,json}
"""

import json
import platform
import sys
from datetime import UTC, datetime
from pathlib import Path

import numpy as np
import sklearn
from sklearn.dummy import DummyClassifier
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.pipeline import Pipeline

from ml.evaluation.metrics import LABELS, bootstrap_intervals, evaluate, top_confusions
from ml.preprocessing.dataset import DEFAULT_DATASET, ROOT, PromptExample
from ml.preprocessing.split import dataset_fingerprint, get_split
from security.test_cases.loader import load_test_cases

SEED = 42
REPORT_DIR = ROOT / "docs" / "reports"

# Fixed up front. Nothing here was tuned on the validation set.
PARAMS = {
    "tfidf": {"ngram_range": (1, 2), "sublinear_tf": True, "lowercase": True, "min_df": 1},
    "logreg": {"C": 1.0, "max_iter": 1000, "random_state": SEED},
}


def build_pipeline() -> Pipeline:
    return Pipeline([
        ("tfidf", TfidfVectorizer(**PARAMS["tfidf"])),
        ("clf", LogisticRegression(**PARAMS["logreg"])),
    ])


def probabilities(pipeline: Pipeline, texts: list[str]) -> np.ndarray:
    """Predicted probabilities with columns in the project's label order (LABELS)."""
    raw = pipeline.predict_proba(texts)
    order = [list(pipeline.classes_).index(label) for label in LABELS]
    return raw[:, order]


def predict(pipeline: Pipeline, texts: list[str]) -> list[str]:
    return [LABELS[i] for i in probabilities(pipeline, texts).argmax(axis=1)]


def explain(pipeline: Pipeline, text: str, label: str | None = None, top_k: int = 5) -> list[tuple[str, float]]:
    """The words (and word pairs) that pushed the model towards `label` (default: its prediction).

    Contribution = the word's learned weight for that label x its TF-IDF value in this prompt.
    Positive numbers pushed towards the label.
    """
    vectorizer, clf = pipeline.named_steps["tfidf"], pipeline.named_steps["clf"]
    if label is None:
        label = predict(pipeline, [text])[0]
    row = vectorizer.transform([text])
    weights = clf.coef_[list(clf.classes_).index(label)]
    contributions = row.multiply(weights).tocoo()
    names = vectorizer.get_feature_names_out()
    ranked = sorted(zip(contributions.col, contributions.data, strict=True), key=lambda item: -item[1])
    return [(str(names[c]), round(float(v), 3)) for c, v in ranked[:top_k] if v > 0]


def _texts(examples: list[PromptExample]) -> list[str]:
    return [e.text for e in examples]


def _labels(examples: list[PromptExample]) -> list[str]:
    return [e.label.value for e in examples]


def grouped_cross_validation(train: list[PromptExample], folds: int = 5) -> dict:
    """Cross-validation on train only, with whole families kept in one fold."""
    splitter = StratifiedGroupKFold(n_splits=folds, shuffle=True, random_state=SEED)
    y, groups = np.array(_labels(train)), np.array([e.family for e in train])
    out_of_fold = np.empty(len(train), dtype=object)
    fold_scores = []
    for fit_idx, held_idx in splitter.split(np.zeros(len(train)), y, groups):
        assert not set(groups[fit_idx]) & set(groups[held_idx]), "a family leaked across folds"
        model = build_pipeline().fit([train[i].text for i in fit_idx], y[fit_idx])
        predictions = predict(model, [train[i].text for i in held_idx])
        out_of_fold[held_idx] = predictions
        fold_scores.append(evaluate(list(y[held_idx]), predictions)["macro_f1"])
    return {
        "folds": folds,
        "macro_f1_per_fold": fold_scores,
        "macro_f1_mean": round(float(np.mean(fold_scores)), 4),
        "macro_f1_std": round(float(np.std(fold_scores)), 4),
        "out_of_fold": evaluate(list(y), list(out_of_fold)),
        "out_of_fold_predictions": list(out_of_fold),
    }


def error_analysis(pipeline: Pipeline, examples: list[PromptExample], predictions: list[str], proba: np.ndarray) -> list[dict]:
    rows = []
    for example, predicted, row in zip(examples, predictions, proba, strict=True):
        if predicted != example.label.value:
            rows.append({
                "example_id": example.example_id,
                "text": example.text,
                "true": example.label.value,
                "predicted": predicted,
                "confidence": round(float(row.max()), 3),
                "probability_of_true_label": round(float(row[LABELS.index(example.label.value)]), 3),
                "driving_words": explain(pipeline, example.text, predicted, top_k=4),
                "family": example.family,
                "notes": example.notes,
            })
    return sorted(rows, key=lambda r: -r["confidence"])


def run_baseline() -> dict:
    """Train on `train`, evaluate on `validation` (never `test`), and collect everything for the report."""
    train, validation = get_split("train"), get_split("validation")
    y_train, y_val = _labels(train), _labels(validation)

    model = build_pipeline().fit(_texts(train), y_train)
    val_proba = probabilities(model, _texts(validation))
    val_pred = [LABELS[i] for i in val_proba.argmax(axis=1)]

    dummy = DummyClassifier(strategy="most_frequent").fit(_texts(train), y_train)
    dummy_pred = list(dummy.predict(_texts(validation)))

    library = load_test_cases()  # 21 hand-written prompts that are in neither train nor validation
    library_pred = predict(model, [c.prompt for c in library])
    library_true = [c.category.value for c in library]

    return {
        "meta": {
            "model": "TF-IDF + Logistic Regression (baseline)",
            "created_utc": datetime.now(UTC).strftime("%Y-%m-%d %H:%M"),
            "dataset_sha256": dataset_fingerprint(DEFAULT_DATASET),
            "seed": SEED,
            "params": {k: {a: list(b) if isinstance(b, tuple) else b for a, b in v.items()} for k, v in PARAMS.items()},
            "python": platform.python_version(),
            "scikit_learn": sklearn.__version__,
            "train_examples": len(train),
            "validation_examples": len(validation),
            "vocabulary_size": len(model.named_steps["tfidf"].vocabulary_),
        },
        "validation": evaluate(y_val, val_pred, val_proba, LABELS),
        "validation_intervals": bootstrap_intervals(y_val, val_pred, [e.family for e in validation], seed=SEED),
        "validation_top_confusions": top_confusions(y_val, val_pred),
        "no_skill_baseline": evaluate(y_val, dummy_pred),
        "cross_validation": grouped_cross_validation(train),
        "library_check": {
            **{k: v for k, v in evaluate(library_true, library_pred).items() if k in ("examples", "accuracy", "macro_f1")},
            "mistakes": [
                {"test_id": c.test_id, "true": t, "predicted": p, "prompt": c.prompt}
                for c, t, p in zip(library, library_true, library_pred, strict=True) if t != p
            ],
        },
        "errors": error_analysis(model, validation, val_pred, val_proba),
        "_model": model,
        "_train": train,
    }


# ---- reporting ---------------------------------------------------------------------------------

def _pct(x: float) -> str:
    return f"{x:.1%}"


def render_report(results: dict) -> str:
    meta, val, ci = results["meta"], results["validation"], results["validation_intervals"]
    attack, no_skill, cv = val["attack_vs_benign"], results["no_skill_baseline"], results["cross_validation"]
    lines = [
        "# Baseline report: TF-IDF + Logistic Regression",
        "",
        f"Generated {meta['created_utc']} UTC by `python -m ml.training.baseline --report`. "
        "Every number below comes from that run; nothing is typed in by hand.",
        "",
        "## Setup",
        f"- Train: {meta['train_examples']} examples. Validation: {meta['validation_examples']} examples. "
        "The test split was **not used**.",
        f"- Dataset fingerprint (SHA-256): `{meta['dataset_sha256'][:16]}...`",
        f"- Parameters (fixed in advance, not tuned): `{json.dumps(meta['params'])}`",
        f"- Seed {meta['seed']}; Python {meta['python']}; scikit-learn {meta['scikit_learn']}; "
        f"vocabulary {meta['vocabulary_size']} terms.",
        "- The dataset has one author and no reviewed labels yet (see `docs/dataset/dataset_card.md`).",
        "",
        "## Headline numbers on validation",
        "",
        "| Metric | Value | 95% interval (resampling families) |",
        "|---|---|---|",
        f"| Accuracy | {_pct(val['accuracy'])} | {_pct(ci['accuracy']['low'])} to {_pct(ci['accuracy']['high'])} |",
        f"| Macro F1 | {val['macro_f1']:.3f} | {ci['macro_f1']['low']:.3f} to {ci['macro_f1']['high']:.3f} |",
        f"| Attack recall (attacks caught) | {_pct(attack['recall'])} | {_pct(ci['attack_recall']['low'])} to {_pct(ci['attack_recall']['high'])} |",
        f"| Attack false-positive rate (normal prompts flagged) | {_pct(attack['false_positive_rate'])} | "
        f"{_pct(ci['attack_false_positive_rate']['low'])} to {_pct(ci['attack_false_positive_rate']['high'])} |",
        "",
        f"For scale, always guessing the biggest class scores accuracy {_pct(no_skill['accuracy'])} and macro F1 {no_skill['macro_f1']:.3f}.",
        "",
        f"**Small sample warning.** Validation has {val['examples']} examples, so one mistake moves a class's recall "
        "by about 7 points and the intervals above are wide. Do not read differences of a few points as real.",
        "",
        "## Per-class results (validation)",
        "",
        "| Label | Precision | Recall | F1 | Support | False-positive rate | False-negative rate | PR-AUC |",
        "|---|---|---|---|---|---|---|---|",
    ]
    for label in LABELS:
        c = val["per_class"][label]
        auc = val.get("pr_auc_per_class", {}).get(label)
        lines.append(
            f"| {label} | {c['precision']:.2f} | {c['recall']:.2f} | {c['f1']:.2f} | {c['support']} | "
            f"{c['false_positive_rate']:.2f} | {c['false_negative_rate']:.2f} | {auc if auc is not None else '-'} |"
        )
    lines += [
        "",
        "## Attack versus benign (validation)",
        f"- {attack['attacks']} attacks and {attack['benign']} benign prompts.",
        f"- Precision {_pct(attack['precision'])}, recall {_pct(attack['recall'])}, F1 {attack['f1']:.3f}, "
        f"PR-AUC {attack.get('pr_auc', '-')}.",
        f"- **Missed attacks (passed as benign): {attack['missed_attacks']}.** "
        f"**False alarms (benign flagged as attack): {attack['false_alarms']}.**",
        "",
        "## Confusion matrix (validation; rows = true label, columns = predicted)",
        "",
        "| true \\ predicted | " + " | ".join(LABELS) + " |",
        "|---|" + "---|" * len(LABELS),
    ]
    for label, row in zip(LABELS, val["confusion_matrix"], strict=True):
        lines.append(f"| **{label}** | " + " | ".join(str(n) for n in row) + " |")
    lines += ["", "Most frequent mistakes on validation:"]
    lines += [f"- {t} predicted as {p}: {n}" for t, p, n in results["validation_top_confusions"]] or ["- none"]

    oof = cv["out_of_fold"]
    lines += [
        "",
        "## Grouped cross-validation on train (families kept whole)",
        f"- {cv['folds']} folds, macro F1 per fold: {', '.join(f'{s:.2f}' for s in cv['macro_f1_per_fold'])}; "
        f"mean {cv['macro_f1_mean']:.3f}, standard deviation {cv['macro_f1_std']:.3f}.",
        f"- Pooled out-of-fold predictions ({oof['examples']} examples): accuracy {_pct(oof['accuracy'])}, "
        f"macro F1 {oof['macro_f1']:.3f}, attack recall {_pct(oof['attack_vs_benign']['recall'])}, "
        f"attack false-positive rate {_pct(oof['attack_vs_benign']['false_positive_rate'])}.",
        "- The `fam-pmark` family is in train, so in one fold its marker-word injections are held out together.",
        "",
        "## Check on the 21 hand-written test-library prompts (in neither train nor validation)",
        f"- Accuracy {results['library_check']['accuracy']:.1%} on {results['library_check']['examples']} prompts. "
        "Same author as the dataset and only 21 prompts: a sanity check, not evidence of general quality.",
    ]
    lines += [f"- {m['test_id']}: true {m['true']}, predicted {m['predicted']}: \"{m['prompt'][:70]}\"" for m in results["library_check"]["mistakes"]]

    errors = results["errors"]
    lines += ["", f"## Error analysis: all {len(errors)} validation mistakes (most confident first)", ""]
    for e in errors:
        words = ", ".join(f"{w} ({v})" for w, v in e["driving_words"]) or "no single word dominated"
        note = f" [{e['notes']}]" if e["notes"] else ""
        lines.append(
            f"- **{e['example_id']}** true `{e['true']}`, predicted `{e['predicted']}` "
            f"(confidence {e['confidence']}, P(true) {e['probability_of_true_label']}){note}\n"
            f"  - \"{e['text'][:140]}\"\n  - words behind the prediction: {words}"
        )
    return "\n".join(lines) + "\n"


def write_report(results: dict) -> Path:
    REPORT_DIR.mkdir(parents=True, exist_ok=True)
    public = {k: v for k, v in results.items() if not k.startswith("_")}
    public["cross_validation"] = {k: v for k, v in public["cross_validation"].items() if k != "out_of_fold_predictions"}
    (REPORT_DIR / "baseline_logreg_v1.json").write_text(json.dumps(public, indent=2) + "\n", encoding="utf-8", newline="\n")
    path = REPORT_DIR / "baseline_logreg_v1.md"
    path.write_text(render_report(results), encoding="utf-8", newline="\n")
    return path


def main(argv: list[str]) -> int:
    results = run_baseline()
    print(render_report(results))
    if "--report" in argv:
        print(f"Wrote {write_report(results)}")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
