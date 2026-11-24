"""Model comparison for the prompt classifier, decided in advance.

The candidates, the data and the selection rule below were fixed BEFORE any result was seen.
Models are compared by repeated grouped cross-validation on train + validation pooled, using
identical folds for every candidate. The test split is never touched here.

Selection rule (`select_model`): a candidate replaces the baseline only if its 95% interval for the
difference in macro-F1 is entirely above zero. If nothing clearly wins, the baseline is kept, because
it is the simplest and the most explainable. Among clear winners the highest macro-F1 wins.

    python -m ml.training.experiments            # run and print
    python -m ml.training.experiments --report   # also write docs/reports/model_comparison_v1.{md,json}
    python -m ml.training.experiments --track    # also record the run in MLflow, on this machine only (see ml/tracking.py)
"""

import json
import sys
import time
from collections.abc import Callable
from dataclasses import dataclass

import numpy as np
import sklearn
import xgboost
from sklearn.base import BaseEstimator, ClassifierMixin
from sklearn.dummy import DummyClassifier
from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS, TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.pipeline import FeatureUnion, Pipeline
from sklearn.preprocessing import LabelEncoder
from xgboost import XGBClassifier

from ml.evaluation.metrics import BENIGN, LABELS, evaluate, paired_bootstrap_difference
from ml.preprocessing.dataset import DEFAULT_DATASET, ROOT, PromptExample
from ml.preprocessing.split import dataset_fingerprint, get_split

SEED = 42
REPEATS = 3
FOLDS = 5
BASELINE = "baseline_lr_word"
REPORT_DIR = ROOT / "docs" / "reports"


class LabelEncodedXGB(BaseEstimator, ClassifierMixin):
    """XGBoost that accepts text labels (it wants 0..k-1 numbers) and returns the original labels."""

    def __init__(self, n_estimators=200, max_depth=4, learning_rate=0.1, subsample=0.8, colsample_bytree=0.8, random_state=SEED):
        self.n_estimators = n_estimators
        self.max_depth = max_depth
        self.learning_rate = learning_rate
        self.subsample = subsample
        self.colsample_bytree = colsample_bytree
        self.random_state = random_state

    def fit(self, X, y):
        self.encoder_ = LabelEncoder().fit(y)
        self.classes_ = self.encoder_.classes_
        self.model_ = XGBClassifier(
            n_estimators=self.n_estimators, max_depth=self.max_depth, learning_rate=self.learning_rate,
            subsample=self.subsample, colsample_bytree=self.colsample_bytree, random_state=self.random_state,
            objective="multi:softprob", tree_method="hist", verbosity=0, n_jobs=4,
        )
        self.model_.fit(X, self.encoder_.transform(y))
        return self

    def predict_proba(self, X):
        return self.model_.predict_proba(X)

    def predict(self, X):
        return self.encoder_.inverse_transform(self.model_.predict(X))


def _word_tfidf(**overrides) -> TfidfVectorizer:
    return TfidfVectorizer(**{"ngram_range": (1, 2), "sublinear_tf": True, "lowercase": True, **overrides})


def _word_and_char() -> FeatureUnion:
    return FeatureUnion([
        ("word", _word_tfidf()),
        ("char", TfidfVectorizer(analyzer="char_wb", ngram_range=(2, 5), sublinear_tf=True, lowercase=True)),
    ])


def _logreg(**overrides) -> LogisticRegression:
    return LogisticRegression(**{"C": 1.0, "max_iter": 2000, "random_state": SEED, **overrides})


@dataclass(frozen=True)
class Candidate:
    name: str
    description: str
    build: Callable[[], Pipeline]


CANDIDATES: list[Candidate] = [
    Candidate(BASELINE, "Reference: word TF-IDF (1-2 grams) + Logistic Regression, C=1",
              lambda: Pipeline([("features", _word_tfidf()), ("clf", _logreg())])),
    Candidate("lr_balanced", "Same, with class weights that give small classes more influence",
              lambda: Pipeline([("features", _word_tfidf()), ("clf", _logreg(class_weight="balanced"))])),
    Candidate("lr_c10", "Same, with weaker regularization (C=10)",
              lambda: Pipeline([("features", _word_tfidf()), ("clf", _logreg(C=10.0))])),
    Candidate("lr_stopwords", "Same, with English stop words removed (also removes words like 'no' and 'without')",
              lambda: Pipeline([("features", _word_tfidf(stop_words=sorted(ENGLISH_STOP_WORDS))), ("clf", _logreg())])),
    Candidate("lr_word_char", "Word plus character n-gram (2-5) TF-IDF + Logistic Regression, C=1",
              lambda: Pipeline([("features", _word_and_char()), ("clf", _logreg())])),
    Candidate("xgb_word", "XGBoost (200 trees, depth 4) on word TF-IDF",
              lambda: Pipeline([("features", _word_tfidf()), ("clf", LabelEncodedXGB())])),
    Candidate("xgb_word_char", "XGBoost (200 trees, depth 4) on word plus character TF-IDF",
              lambda: Pipeline([("features", _word_and_char()), ("clf", LabelEncodedXGB())])),
]


def make_folds(examples: list[PromptExample], repeats: int = REPEATS, folds: int = FOLDS) -> list[list[tuple[np.ndarray, np.ndarray]]]:
    """Identical grouped folds for every candidate: one list of (fit, held-out) index pairs per repeat."""
    y = np.array([e.label.value for e in examples])
    groups = np.array([e.family for e in examples])
    all_repeats = []
    for repeat in range(repeats):
        splitter = StratifiedGroupKFold(n_splits=folds, shuffle=True, random_state=SEED + repeat)
        pairs = []
        for fit_idx, held_idx in splitter.split(np.zeros(len(examples)), y, groups):
            if set(groups[fit_idx]) & set(groups[held_idx]):
                raise AssertionError("a family leaked across folds")
            pairs.append((fit_idx, held_idx))
        all_repeats.append(pairs)
    return all_repeats


def out_of_fold_predictions(build: Callable[[], Pipeline], examples: list[PromptExample], folds) -> tuple[list[list[str]], float]:
    """One list of predictions per repeat, each example predicted by a model that never saw its family."""
    texts = np.array([e.text for e in examples], dtype=object)
    y = np.array([e.label.value for e in examples])
    started = time.perf_counter()
    per_repeat = []
    for pairs in folds:
        predictions = np.empty(len(examples), dtype=object)
        for fit_idx, held_idx in pairs:
            predictions[held_idx] = build().fit(list(texts[fit_idx]), y[fit_idx]).predict(list(texts[held_idx]))
        per_repeat.append(list(predictions))
    return per_repeat, time.perf_counter() - started


def _dummy_predictions(examples: list[PromptExample], folds) -> list[list[str]]:
    texts = np.array([e.text for e in examples], dtype=object)
    y = np.array([e.label.value for e in examples])
    result = []
    for pairs in folds:
        predictions = np.empty(len(examples), dtype=object)
        for fit_idx, held_idx in pairs:
            model = DummyClassifier(strategy="most_frequent").fit(list(texts[fit_idx]), y[fit_idx])
            predictions[held_idx] = model.predict(list(texts[held_idx]))
        result.append(list(predictions))
    return result


def summarize(y_true: list[str], per_repeat: list[list[str]]) -> dict:
    """Average the per-repeat metrics (mean and spread across repeats)."""
    runs = [evaluate(y_true, predictions) for predictions in per_repeat]

    def mean_std(values):
        return {"mean": round(float(np.mean(values)), 4), "std": round(float(np.std(values)), 4)}

    return {
        "macro_f1": mean_std([r["macro_f1"] for r in runs]),
        "accuracy": mean_std([r["accuracy"] for r in runs]),
        "attack_recall": mean_std([r["attack_vs_benign"]["recall"] for r in runs]),
        "attack_false_positive_rate": mean_std([r["attack_vs_benign"]["false_positive_rate"] for r in runs]),
        "recall_per_class": {label: round(float(np.mean([r["per_class"][label]["recall"] for r in runs])), 4) for label in LABELS},
    }


def verdict(difference: dict) -> str:
    if difference["low"] > 0:
        return "clear gain"
    if difference["high"] < 0:
        return "clear loss"
    return "no clear difference"


def select_model(comparison: dict[str, dict], baseline: str = BASELINE) -> dict:
    """Apply the pre-declared rule. `comparison[name]` needs 'summary' and 'difference_vs_baseline'."""
    winners = [
        name for name, entry in comparison.items()
        if name != baseline and entry["difference_vs_baseline"]["low"] > 0
    ]
    if not winners:
        return {"chosen": baseline, "reason": "No candidate's 95% interval for the macro-F1 difference was entirely above zero, so the simplest, most explainable model is kept."}
    best = max(winners, key=lambda n: comparison[n]["summary"]["macro_f1"]["mean"])
    return {"chosen": best, "reason": f"{best} had the highest macro-F1 among the {len(winners)} candidate(s) with a clearly positive difference."}


def run_experiments(repeats: int = REPEATS, folds_per_repeat: int = FOLDS, names: list[str] | None = None, n_resamples: int = 1000) -> dict:
    pool = get_split("train") + get_split("validation")  # the test split is never requested
    y_true = [e.label.value for e in pool]
    families = [e.family for e in pool]
    folds = make_folds(pool, repeats, folds_per_repeat)

    chosen = [c for c in CANDIDATES if names is None or c.name in names or c.name == BASELINE]
    predictions: dict[str, list[list[str]]] = {}
    seconds: dict[str, float] = {}
    for candidate in chosen:
        predictions[candidate.name], seconds[candidate.name] = out_of_fold_predictions(candidate.build, pool, folds)

    comparison = {}
    for candidate in chosen:
        entry = {
            "description": candidate.description,
            "summary": summarize(y_true, predictions[candidate.name]),
            "seconds": round(seconds[candidate.name], 1),
        }
        entry["difference_vs_baseline"] = (
            {"observed": 0.0, "low": 0.0, "high": 0.0} if candidate.name == BASELINE
            else paired_bootstrap_difference(y_true, predictions[candidate.name], predictions[BASELINE], families, n_resamples, SEED)
        )
        entry["verdict"] = "reference" if candidate.name == BASELINE else verdict(entry["difference_vs_baseline"])
        comparison[candidate.name] = entry

    return {
        "meta": {
            "dataset_sha256": dataset_fingerprint(DEFAULT_DATASET),
            "examples_pooled": len(pool),
            "repeats": repeats,
            "folds": folds_per_repeat,
            "seed": SEED,
            "scikit_learn": sklearn.__version__,
            "xgboost": xgboost.__version__,
            "test_split_used": False,
        },
        "no_skill": summarize(y_true, _dummy_predictions(pool, folds)),
        "comparison": comparison,
        "selection": select_model(comparison),
    }


# ---- reporting ---------------------------------------------------------------------------------

def _pm(stat: dict) -> str:
    return f"{stat['mean']:.3f} ± {stat['std']:.3f}"


def render_report(results: dict) -> str:
    meta, comparison, selection = results["meta"], results["comparison"], results["selection"]
    no_skill = results["no_skill"]
    lines = [
        "# Model comparison report",
        "",
        "Generated by `python -m ml.training.experiments --report`. Every number comes from that run.",
        "",
        "## How the comparison was done",
        f"- Data: train + validation pooled, {meta['examples_pooled']} examples. The test split was **not used** "
        f"(`test_split_used` = {meta['test_split_used']}).",
        f"- {meta['repeats']} repeats x {meta['folds']}-fold cross-validation, whole families kept in one fold, "
        "**identical folds for every candidate** (so the comparison is paired).",
        "- Candidates and the selection rule were fixed before any result was seen.",
        f"- scikit-learn {meta['scikit_learn']}, XGBoost {meta['xgboost']}, seed {meta['seed']}, dataset `{meta['dataset_sha256'][:16]}...`.",
        "- 'Difference vs baseline' is the change in macro-F1, with a 95% interval from resampling families. "
        "If the interval contains zero, the data cannot tell the two models apart.",
        "",
        "## Results",
        "",
        "| Model | Macro F1 (mean ± std over repeats) | Attack recall | Attack false-positive rate | Difference vs baseline (95% interval) | Verdict | Seconds |",
        "|---|---|---|---|---|---|---|",
    ]
    for name, entry in comparison.items():
        s, d = entry["summary"], entry["difference_vs_baseline"]
        diff = "-" if name == BASELINE else f"{d['observed']:+.3f} ({d['low']:+.3f} to {d['high']:+.3f})"
        lines.append(
            f"| `{name}` | {_pm(s['macro_f1'])} | {s['attack_recall']['mean']:.1%} | {s['attack_false_positive_rate']['mean']:.1%} "
            f"| {diff} | {entry['verdict']} | {entry['seconds']} |"
        )
    lines += [
        f"| *no skill (always the biggest class)* | {_pm(no_skill['macro_f1'])} | {no_skill['attack_recall']['mean']:.1%} | "
        f"{no_skill['attack_false_positive_rate']['mean']:.1%} | - | - | - |",
        "",
        "### Recall per class (mean over repeats)",
        "",
        "| Model | " + " | ".join(LABELS) + " |",
        "|---|" + "---|" * len(LABELS),
    ]
    for name, entry in comparison.items():
        recalls = entry["summary"]["recall_per_class"]
        lines.append(f"| `{name}` | " + " | ".join(f"{recalls[label]:.2f}" for label in LABELS) + " |")
    lines += ["", "### What each candidate is", ""]
    lines += [f"- `{name}`: {entry['description']}" for name, entry in comparison.items()]
    lines += [
        "",
        "## Selection (pre-declared rule)",
        f"- **Chosen: `{selection['chosen']}`.** {selection['reason']}",
        "",
        "## Caveats",
        "- Seven candidates were compared, so a single 'clear gain' is somewhat optimistic (some of seven will look good by chance).",
        "- 428 examples from one author with unreviewed labels: results may not carry over to attacks written by other people.",
        f"- The class '{BENIGN}' is the largest, so the attack false-positive rate is based on a modest number of benign prompts.",
        "- XGBoost ran with fixed, untuned settings. After seeing its low score, one possible cause (the `min_child_weight` "
        "setting) was checked on a single repeat and made no meaningful difference; no other tuning was tried. "
        "Read the XGBoost rows as 'these settings, on this small dataset', not as a verdict on XGBoost.",
        "- Macro-F1 does not capture the trade-off between catching attacks and flagging normal prompts. Some candidates "
        "catch more attacks but flag many more benign prompts; compare the two columns, not only macro-F1.",
        "- The locked test set is still unused. It gets one final evaluation of the chosen model.",
    ]
    return "\n".join(lines) + "\n"


def write_report(results: dict) -> None:
    REPORT_DIR.mkdir(parents=True, exist_ok=True)
    (REPORT_DIR / "model_comparison_v1.json").write_text(json.dumps(results, indent=2) + "\n", encoding="utf-8", newline="\n")
    (REPORT_DIR / "model_comparison_v1.md").write_text(render_report(results), encoding="utf-8", newline="\n")


def main(argv: list[str]) -> int:
    results = run_experiments()
    print(render_report(results))
    if "--report" in argv:
        write_report(results)
        print(f"Wrote {REPORT_DIR / 'model_comparison_v1.md'}")
    if "--track" in argv:  # opt-in; MLflow is only imported here, and only after the results exist
        try:
            from ml.tracking import log_comparison

            run_id = log_comparison(results)
        except Exception as exc:  # the results above are already printed and saved; say plainly that recording failed
            print(f"TRACKING FAILED ({type(exc).__name__}): the comparison was not recorded in MLflow.")
            return 1
        print(f"Recorded in MLflow (run {run_id[:8]}). List runs with: python -m ml.tracking")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
