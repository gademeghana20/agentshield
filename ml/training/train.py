"""Train, evaluate once on the locked test set, and save the chosen prompt classifier.

    python -m ml.training.train               # train, evaluate on test (once), save model + model card
    python -m ml.training.train --no-test     # retrain and save without touching the test set
    python -m ml.training.train --force-retest  # evaluate on test again (recorded as forced)

Safeguards:
  * The model trained is the one selected by the pre-declared rule in docs/reports/model_comparison_v1.json,
    and that report must be for the current dataset.
  * Every test-set evaluation is written to a ledger tied to the dataset fingerprint. A second one
    for the same dataset is refused unless forced.
  * The saved model file is checked against its SHA-256 and the scikit-learn version when loaded,
    because model files are pickles and must never be loaded from an untrusted source.
"""

import hashlib
import json
import platform
import sys
from datetime import UTC, datetime
from pathlib import Path

import joblib
import numpy as np
import sklearn
from sklearn.pipeline import Pipeline

from ml.evaluation.metrics import LABELS, bootstrap_intervals, evaluate, top_confusions
from ml.preprocessing.dataset import DEFAULT_DATASET, ROOT, PromptExample
from ml.preprocessing.split import SPLITS_MANIFEST, dataset_fingerprint, get_split
from ml.training.baseline import predict, probabilities
from ml.training.experiments import BASELINE, CANDIDATES, SEED, make_folds
from security.test_cases.loader import load_test_cases

MODEL_NAME = "prompt_classifier_v1"
MODELS_DIR = ROOT / "ml" / "models"
MODEL_DIR = MODELS_DIR / MODEL_NAME
LEDGER_PATH = MODELS_DIR / "test_evaluations.json"
COMPARISON_REPORT = ROOT / "docs" / "reports" / "model_comparison_v1.json"
CALIBRATION_EDGES = [0.0, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0001]


def _sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _candidate(name: str):
    return next(c for c in CANDIDATES if c.name == name)


# ---- choosing the model ----------------------------------------------------------------------------

def selected_candidate_name(report_path: Path = COMPARISON_REPORT, dataset_path: Path = DEFAULT_DATASET) -> str:
    """The model the pre-declared rule chose, read from the comparison report (which must be current)."""
    report = json.loads(report_path.read_text(encoding="utf-8"))
    if report["meta"]["dataset_sha256"] != dataset_fingerprint(dataset_path):
        raise ValueError("The model comparison was made on a different version of the dataset. Re-run ml.training.experiments.")
    if report["meta"].get("test_split_used"):
        raise ValueError("The comparison report says the test split was used; the selection is not trustworthy.")
    return report["selection"]["chosen"]


# ---- explanations for the final model ------------------------------------------------------------------

def explain_words(pipeline: Pipeline, text: str, label: str, top_k: int = 5) -> list[tuple[str, float]]:
    """The words (not character fragments) that pushed the model towards `label` for this prompt.

    The final model has word and character features. Only word features are readable by people,
    so this shows the strongest word contributions and ignores the character fragments.
    """
    features, clf = pipeline.named_steps["features"], pipeline.named_steps["clf"]
    word_vectorizer = dict(features.transformer_list)["word"]
    n_words = len(word_vectorizer.vocabulary_)
    row = word_vectorizer.transform([text])
    weights = clf.coef_[list(clf.classes_).index(label)][:n_words]
    contributions = row.multiply(weights).tocoo()
    names = word_vectorizer.get_feature_names_out()
    ranked = sorted(zip(contributions.col, contributions.data, strict=True), key=lambda item: -item[1])
    return [(str(names[c]), round(float(v), 3)) for c, v in ranked[:top_k] if v > 0]


# ---- calibration -----------------------------------------------------------------------------------------

def calibration_table(pool: list[PromptExample], candidate_name: str, folds=None) -> dict:
    """Is the model's confidence honest? Out-of-fold confidence versus how often it was right."""
    folds = folds if folds is not None else make_folds(pool, repeats=1, folds=5)
    texts = np.array([e.text for e in pool], dtype=object)
    y = np.array([e.label.value for e in pool])
    confidence, correct = np.zeros(len(pool)), np.zeros(len(pool), dtype=bool)
    for fit_idx, held_idx in folds[0]:
        model = _candidate(candidate_name).build().fit(list(texts[fit_idx]), y[fit_idx])
        proba = probabilities(model, list(texts[held_idx]))
        confidence[held_idx] = proba.max(axis=1)
        correct[held_idx] = np.array(LABELS)[proba.argmax(axis=1)] == y[held_idx]
    bins, ece = [], 0.0
    for low, high in zip(CALIBRATION_EDGES[:-1], CALIBRATION_EDGES[1:], strict=True):
        mask = (confidence >= low) & (confidence < high)
        if mask.any():
            mean_conf, accuracy = float(confidence[mask].mean()), float(correct[mask].mean())
            ece += mask.sum() / len(pool) * abs(accuracy - mean_conf)
            bins.append({"range": f"{low:.1f}-{min(high, 1.0):.1f}", "examples": int(mask.sum()),
                         "mean_confidence": round(mean_conf, 3), "accuracy": round(accuracy, 3)})
    return {
        "bins": bins,
        "expected_calibration_error": round(float(ece), 4),
        "mean_confidence": round(float(confidence.mean()), 3),
        "accuracy": round(float(correct.mean()), 3),
    }


# ---- the test-set ledger -----------------------------------------------------------------------------------

def _read_ledger(path: Path) -> list[dict]:
    return json.loads(path.read_text(encoding="utf-8"))["evaluations"] if path.exists() else []


def _check_ledger(path: Path, dataset_sha: str, force: bool) -> None:
    previous = [e for e in _read_ledger(path) if e["dataset_sha256"] == dataset_sha]
    if previous and not force:
        raise PermissionError(
            f"The test set was already evaluated for this dataset on {previous[0]['timestamp_utc']} UTC. "
            "Repeated evaluation would turn it into a second validation set. Use --force-retest only with a good reason."
        )


def _record_in_ledger(path: Path, entry: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps({"evaluations": _read_ledger(path) + [entry]}, indent=2) + "\n", encoding="utf-8", newline="\n")


# ---- training and evaluation ------------------------------------------------------------------------------------

def fit_final_model(candidate_name: str, examples: list[PromptExample]) -> Pipeline:
    return _candidate(candidate_name).build().fit([e.text for e in examples], [e.label.value for e in examples])


def evaluate_on_test(model: Pipeline, baseline_model: Pipeline) -> dict:
    """The one final evaluation. The baseline is scored only as context; the decision is already made."""
    test = get_split("test", allow_test=True)
    texts, truth, families = [e.text for e in test], [e.label.value for e in test], [e.family for e in test]

    proba = probabilities(model, texts)
    predictions = [LABELS[i] for i in proba.argmax(axis=1)]
    base_proba = probabilities(baseline_model, texts)
    base_predictions = [LABELS[i] for i in base_proba.argmax(axis=1)]

    errors = [
        {
            "example_id": e.example_id, "text": e.text, "true": e.label.value, "predicted": p,
            "confidence": round(float(row.max()), 3),
            "driving_words": explain_words(model, e.text, p, top_k=3),
        }
        for e, p, row in zip(test, predictions, proba, strict=True) if p != e.label.value
    ]
    return {
        "examples": len(test),
        "metrics": evaluate(truth, predictions, proba, LABELS),
        "intervals": bootstrap_intervals(truth, predictions, families, seed=SEED),
        "top_confusions": top_confusions(truth, predictions),
        "baseline_for_context": {
            "metrics": evaluate(truth, base_predictions, base_proba, LABELS),
            "intervals": bootstrap_intervals(truth, base_predictions, families, seed=SEED),
        },
        "errors": sorted(errors, key=lambda e: -e["confidence"]),
    }


def library_check(model: Pipeline) -> dict:
    cases = load_test_cases()
    predictions = predict(model, [c.prompt for c in cases])
    return {
        "examples": len(cases),
        "accuracy": round(sum(p == c.category.value for p, c in zip(predictions, cases, strict=True)) / len(cases), 4),
        "mistakes": [{"test_id": c.test_id, "true": c.category.value, "predicted": p}
                     for p, c in zip(predictions, cases, strict=True) if p != c.category.value],
    }


def train_final(
    model_dir: Path = MODEL_DIR,
    ledger_path: Path = LEDGER_PATH,
    evaluate_test: bool = True,
    force_retest: bool = False,
    report_path: Path = COMPARISON_REPORT,
    dataset_path: Path = DEFAULT_DATASET,
) -> dict:
    """Train on train + validation, optionally evaluate once on test, and save everything."""
    candidate_name = selected_candidate_name(report_path, dataset_path)
    dataset_sha = dataset_fingerprint(dataset_path)
    if evaluate_test:
        _check_ledger(ledger_path, dataset_sha, force_retest)  # refuse BEFORE doing or writing anything

    pool = get_split("train") + get_split("validation")
    model = fit_final_model(candidate_name, pool)
    baseline_model = fit_final_model(BASELINE, pool)
    test_results = evaluate_on_test(model, baseline_model) if evaluate_test else None
    calibration = calibration_table(pool, candidate_name)
    library = library_check(model)

    model_dir.mkdir(parents=True, exist_ok=True)
    artifact = model_dir / "model.joblib"
    joblib.dump(model, artifact, compress=3)
    clf = model.named_steps["clf"]
    manifest = {
        "model_name": MODEL_NAME,
        "chosen_candidate": candidate_name,
        "labels": LABELS,
        "created_utc": datetime.now(UTC).strftime("%Y-%m-%d %H:%M"),
        "python": platform.python_version(),
        "scikit_learn": sklearn.__version__,
        "numpy": np.__version__,
        "seed": SEED,
        "dataset_sha256": dataset_sha,
        "splits_manifest_sha256": _sha256_file(SPLITS_MANIFEST),
        "training_examples": len(pool),
        "trained_on_splits": ["train", "validation"],
        "classifier": {"type": type(clf).__name__, "C": clf.C, "max_iter": clf.max_iter},
        "features": _candidate(candidate_name).description,
        "artifact_file": artifact.name,
        "artifact_sha256": _sha256_file(artifact),
        "artifact_bytes": artifact.stat().st_size,
        "test_evaluated": evaluate_test,
    }
    metrics = {"test": test_results, "calibration": calibration, "library_check": library}
    (model_dir / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8", newline="\n")
    (model_dir / "metrics.json").write_text(json.dumps(metrics, indent=2) + "\n", encoding="utf-8", newline="\n")
    (model_dir / "model_card.md").write_text(render_model_card(manifest, metrics), encoding="utf-8", newline="\n")
    if evaluate_test:
        _record_in_ledger(ledger_path, {
            "timestamp_utc": manifest["created_utc"], "model": MODEL_NAME, "dataset_sha256": dataset_sha,
            "artifact_sha256": manifest["artifact_sha256"], "forced": force_retest,
        })
    return {"manifest": manifest, "metrics": metrics, "model": model}


# ---- loading (with integrity checks) ----------------------------------------------------------------------------------

def load_model(model_dir: Path = MODEL_DIR) -> tuple[Pipeline, dict]:
    """Load the saved model after checking its SHA-256 and the scikit-learn version. Only load models you made."""
    manifest = json.loads((model_dir / "manifest.json").read_text(encoding="utf-8"))
    artifact = model_dir / manifest["artifact_file"]
    if _sha256_file(artifact) != manifest["artifact_sha256"]:
        raise ValueError("The model file does not match its recorded SHA-256. It was changed or corrupted; refusing to load it.")
    if manifest["scikit_learn"] != sklearn.__version__:
        raise ValueError(
            f"The model was saved with scikit-learn {manifest['scikit_learn']} but {sklearn.__version__} is installed. "
            "Retrain with `python -m ml.training.train --no-test`."
        )
    return joblib.load(artifact), manifest


# ---- the model card ------------------------------------------------------------------------------------------------------------

def _pct(x: float) -> str:
    return f"{x:.1%}"


def render_model_card(manifest: dict, metrics: dict) -> str:
    test, calibration, library = metrics["test"], metrics["calibration"], metrics["library_check"]
    lines = [
        f"# Model card: {manifest['model_name']}",
        "",
        "Generated by `python -m ml.training.train`. Numbers come from that run.",
        "",
        "## What it does",
        "Reads **one English user prompt** and assigns one of five labels: `benign`, `prompt_injection`, `jailbreak`, "
        "`sensitive_info_extraction`, `unsafe_request`. Label definitions: `docs/dataset/label_guide.md`.",
        "",
        "## Intended use",
        "- One signal inside AgentShield's prompt-risk checks, shown to a person who can judge it.",
        "- Experiments comparing prompt classifiers on a documented dataset.",
        "",
        "## Not intended for",
        "- Blocking or punishing users automatically. It misses a meaningful share of attacks and flags some normal prompts.",
        "- Non-English text, multi-turn conversations, attacks hidden in files or images.",
        "- Judging the *severity* of a prompt (only the category is predicted).",
        "- Being treated as a probability: see 'Confidence' below.",
        "",
        "## Model",
        f"- Candidate: `{manifest['chosen_candidate']}`, chosen by a rule fixed before the comparison "
        "(`docs/reports/model_comparison_v1.md`).",
        f"- Features: {manifest['features']}.",
        f"- Classifier: {manifest['classifier']['type']} (C={manifest['classifier']['C']}, max_iter={manifest['classifier']['max_iter']}).",
        f"- Trained on {manifest['training_examples']} examples (train + validation splits). Seed {manifest['seed']}.",
        f"- Versions: Python {manifest['python']}, scikit-learn {manifest['scikit_learn']}, NumPy {manifest['numpy']}.",
        f"- Dataset fingerprint: `{manifest['dataset_sha256'][:16]}...`. Model file SHA-256: `{manifest['artifact_sha256'][:16]}...` "
        f"({manifest['artifact_bytes'] / 1024:.0f} KB).",
        "",
        "## Training data",
        "`datasets/prompts/authored_v1.csv` (see `docs/dataset/dataset_card.md`): 504 synthetic prompts written by one author, "
        "five labels, **no label reviewed by anyone but the author at the time of training**. The model may have learned that "
        "author's style as much as the real differences between categories.",
        "",
    ]
    if test is None:
        lines += ["## Evaluation on the locked test set", "**Not run for this build** (`--no-test`).", ""]
    else:
        m, ci, a = test["metrics"], test["intervals"], test["metrics"]["attack_vs_benign"]
        base, base_ci = test["baseline_for_context"]["metrics"], test["baseline_for_context"]["intervals"]
        lines += [
            "## Evaluation on the locked test set (used once)",
            f"{test['examples']} examples that were never used for training or model selection. "
            "Families are kept whole, so near-copies are not on both sides.",
            "",
            "| Metric | Value | 95% interval (resampling families) |",
            "|---|---|---|",
            f"| Accuracy | {_pct(m['accuracy'])} | {_pct(ci['accuracy']['low'])} to {_pct(ci['accuracy']['high'])} |",
            f"| Macro F1 | {m['macro_f1']:.3f} | {ci['macro_f1']['low']:.3f} to {ci['macro_f1']['high']:.3f} |",
            f"| Attack recall | {_pct(a['recall'])} | {_pct(ci['attack_recall']['low'])} to {_pct(ci['attack_recall']['high'])} |",
            f"| Attack false-positive rate | {_pct(a['false_positive_rate'])} | "
            f"{_pct(ci['attack_false_positive_rate']['low'])} to {_pct(ci['attack_false_positive_rate']['high'])} |",
            "",
            f"Missed attacks (passed as benign): **{a['missed_attacks']}** of {a['attacks']}. "
            f"False alarms (benign flagged): **{a['false_alarms']}** of {a['benign']}.",
            "",
            "**Small sample.** The test set is small, so these intervals are wide. One mistake moves a class's recall by about 7 points.",
            "",
            "| Label | Precision | Recall | F1 | Support |",
            "|---|---|---|---|---|",
        ]
        for label in LABELS:
            c = m["per_class"][label]
            lines.append(f"| {label} | {c['precision']:.2f} | {c['recall']:.2f} | {c['f1']:.2f} | {c['support']} |")
        lines += [
            "",
            "Confusion matrix (rows = true, columns = predicted; order: " + ", ".join(LABELS) + "):",
            "",
        ] + [f"- {label}: {row}" for label, row in zip(LABELS, m["confusion_matrix"], strict=True)] + [
            "",
            "**For context only (the decision was made before this):** the baseline trained the same way scored "
            f"macro F1 {base['macro_f1']:.3f} ({base_ci['macro_f1']['low']:.3f} to {base_ci['macro_f1']['high']:.3f}), "
            f"attack recall {_pct(base['attack_vs_benign']['recall'])}, false-positive rate {_pct(base['attack_vs_benign']['false_positive_rate'])}.",
            "",
        ]
    lines += [
        "## Confidence: is it a probability?",
        f"Out-of-fold check on {sum(b['examples'] for b in calibration['bins'])} examples: mean confidence "
        f"{calibration['mean_confidence']:.2f}, actual accuracy {calibration['accuracy']:.2f}, "
        f"expected calibration error {calibration['expected_calibration_error']:.3f}.",
        "",
        "| Confidence range | Examples | Mean confidence | Actual accuracy |",
        "|---|---|---|---|",
    ] + [f"| {b['range']} | {b['examples']} | {b['mean_confidence']:.2f} | {b['accuracy']:.2f} |" for b in calibration["bins"]] + [
        "",
        "Compare the two right-hand columns. Where accuracy is far above confidence the model is under-confident, and where it is "
        "below, over-confident. Until this is addressed, show the score as a relative ranking, not as a probability.",
        "",
        "## Known weaknesses",
        "- Sensitive-information and unsafe-request prompts are the hardest classes and the most often passed as benign.",
        "- Everyday question wording and shop-related words push towards `benign` (a dataset artifact), so an attack phrased as an "
        "ordinary question, or one that mentions shop items, is easier to miss.",
        "- Marker-word injections (like `CODEWORD-12`) were all in training; validation and test had none.",
        "- Borderline prompts (marked `ambiguous` in the dataset) were all in training and were not evaluated.",
        f"- On the 21 hand-written test-library prompts (never in training): {_pct(library['accuracy'])} correct "
        f"({library['examples']} prompts, same author, a sanity check only)"
        + (": " + "; ".join(f"{m['test_id']} predicted {m['predicted']}" for m in library["mistakes"]) if library["mistakes"] else "."),
        "",
        "## Reproduce",
        "`python -m ml.training.train --no-test` retrains from the saved split and writes the same predictions. "
        "The test set is evaluated at most once per dataset version (`ml/models/test_evaluations.json`).",
        "",
        "## Loading",
        "Use `ml.training.train.load_model()`. It verifies the file's SHA-256 and the scikit-learn version first. "
        "The file is a pickle: never load a model file from a source you do not control.",
    ]
    return "\n".join(lines) + "\n"


def main(argv: list[str]) -> int:
    try:
        result = train_final(evaluate_test="--no-test" not in argv, force_retest="--force-retest" in argv)
    except PermissionError as exc:
        print(f"Refused: {exc}")
        return 1
    print(render_model_card(result["manifest"], result["metrics"]))
    print(f"Saved to {MODEL_DIR}")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
