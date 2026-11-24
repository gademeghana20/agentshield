"""Do meaning-based features help the prompt classifier? Decided in advance, judged by cross-validation.

Why not Sentence-Transformers? It needs a large model download and has not been run yet.
The experiment therefore runs
with spaCy's built-in word vectors (en_core_web_md, already installed): each prompt becomes the average
of its words' vectors. That is a cruder kind of "meaning" than a sentence-embedding model. The
Sentence-Transformers version is written and can be run from a machine that can reach Hugging Face:

    python -m ml.training.meaning_features                      # spaCy word vectors (works offline)
    python -m ml.training.meaning_features --encoder sbert      # Sentence-Transformers (needs the download)
    python -m ml.training.meaning_features --report             # also write the report files

Declared before running (nothing below was tuned on results):
  reference     the model we ship now: word + character TF-IDF with Logistic Regression
  candidates    vec_lr_c1, vec_lr_c10 (vectors alone), vec_plus_tfidf (TF-IDF and vectors together)
  data          train + validation pooled, repeated grouped cross-validation, identical folds; test split unused
  rule          a candidate replaces the reference only if its 95% interval for the macro-F1 difference
                (paired, resampling families) lies entirely above zero
"""

import json
import sys
from collections.abc import Callable

import numpy as np
import sklearn
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import FeatureUnion, Pipeline
from sklearn.preprocessing import Normalizer, StandardScaler

from ml.evaluation.metrics import LABELS, paired_bootstrap_difference
from ml.preprocessing.dataset import DEFAULT_DATASET, ROOT
from ml.preprocessing.split import dataset_fingerprint, get_split
from ml.training.experiments import (
    CANDIDATES,
    SEED,
    _word_and_char,
    make_folds,
    out_of_fold_predictions,
    select_model,
    summarize,
    verdict,
)

REFERENCE = "lr_word_char"
REPORT_DIR = ROOT / "docs" / "reports"
SPACY_MODEL = "en_core_web_md"
SBERT_MODEL = "sentence-transformers/all-MiniLM-L6-v2"


class EncoderUnavailable(RuntimeError):
    """The text encoder could not be loaded (for example, the model download is blocked)."""


# ---- turning text into meaning vectors ------------------------------------------------------------------------------

class SpacyVectorEncoder:
    """The average of each word's vector from spaCy's built-in model. Needs no download."""

    def __init__(self, model_name: str = SPACY_MODEL) -> None:
        self.name = f"spaCy {model_name} word vectors (averaged)"
        self._model_name = model_name
        self._nlp = None

    def _load(self):
        if self._nlp is None:
            import spacy

            try:
                self._nlp = spacy.load(self._model_name, disable=["ner", "parser", "tagger", "lemmatizer", "attribute_ruler"])
            except OSError as exc:
                raise EncoderUnavailable(f"spaCy model {self._model_name!r} is not installed") from exc
        return self._nlp

    def encode(self, texts: list[str]) -> np.ndarray:
        nlp = self._load()
        return np.vstack([doc.vector for doc in nlp.pipe(texts, batch_size=64)]) if texts else np.zeros((0, 300))


class SentenceTransformerEncoder:
    """A real sentence-embedding model. Not run yet (it needs a large model download).

    Loading fails with EncoderUnavailable (and a clear message) if the model cannot be downloaded.
    Certificate checking is never turned off.
    """

    def __init__(self, model_name: str = SBERT_MODEL) -> None:
        self.name = f"Sentence-Transformers {model_name}"
        self._model_name = model_name
        self._model = None

    def _load(self):
        if self._model is None:
            try:
                from sentence_transformers import SentenceTransformer

                self._model = SentenceTransformer(self._model_name)
            except Exception as exc:  # download blocked, offline, damaged cache, ...
                raise EncoderUnavailable(
                    f"Could not load {self._model_name!r} ({type(exc).__name__}). If your network blocks huggingface.co, "
                    "run this from a machine that can reach it."
                ) from exc
        return self._model

    def encode(self, texts: list[str]) -> np.ndarray:
        return np.asarray(self._load().encode(list(texts), convert_to_numpy=True, show_progress_bar=False))


class EmbeddingFeatures(BaseEstimator, TransformerMixin):
    """Scikit-learn step: text in, meaning vectors out. Vectors are cached per text.

    The encoder is fixed and pretrained, so it uses no labels: caching it across cross-validation folds
    cannot leak anything. Vectors never depend on the other texts in a batch. The cache lives on the
    encoder, so every transformer built with the same encoder (one per fold) shares it.
    """

    def __init__(self, encoder) -> None:
        self.encoder = encoder

    def fit(self, X, y=None):
        return self

    def transform(self, X):
        cache = self.encoder.__dict__.setdefault("_vector_cache", {})
        texts = [str(t) for t in X]
        missing = [t for t in dict.fromkeys(texts) if t not in cache]
        if missing:
            for text, vector in zip(missing, self.encoder.encode(missing), strict=True):
                cache[text] = vector
        return np.vstack([cache[t] for t in texts]) if texts else np.zeros((0, 1))

    def __getstate__(self):  # never pickle a loaded language model
        state = dict(self.__dict__)
        state["encoder"] = None
        return state


def _logreg(c: float) -> LogisticRegression:
    return LogisticRegression(C=c, max_iter=3000, random_state=SEED)


def build_candidates(encoder) -> dict[str, dict]:
    """The three declared candidates, each with a plain-words description and a builder."""
    return {
        "vec_lr_c1": {
            "description": "Averaged word vectors only, standardised, Logistic Regression C=1",
            "build": lambda: Pipeline([("vectors", EmbeddingFeatures(encoder)), ("scale", StandardScaler()), ("clf", _logreg(1.0))]),
        },
        "vec_lr_c10": {
            "description": "Averaged word vectors only, standardised, Logistic Regression C=10",
            "build": lambda: Pipeline([("vectors", EmbeddingFeatures(encoder)), ("scale", StandardScaler()), ("clf", _logreg(10.0))]),
        },
        "vec_plus_tfidf": {
            "description": "Word + character TF-IDF together with the length-normalised vectors, Logistic Regression C=1",
            "build": lambda: Pipeline([
                ("features", FeatureUnion([
                    ("tfidf", _word_and_char()),
                    ("vectors", Pipeline([("embed", EmbeddingFeatures(encoder)), ("norm", Normalizer())])),
                ])),
                ("clf", _logreg(1.0)),
            ]),
        },
    }


# ---- the experiment --------------------------------------------------------------------------------------------------

def run_meaning_experiment(
    encoder, repeats: int = 3, folds_per_repeat: int = 5, n_resamples: int = 1000, names: list[str] | None = None
) -> dict:
    pool = get_split("train") + get_split("validation")  # the test split is never requested
    y_true, families = [e.label.value for e in pool], [e.family for e in pool]
    folds = make_folds(pool, repeats, folds_per_repeat)

    reference = next(c for c in CANDIDATES if c.name == REFERENCE)
    builders: dict[str, Callable] = {REFERENCE: reference.build}
    descriptions = {REFERENCE: reference.description}
    for name, spec in build_candidates(encoder).items():
        if names is None or name in names:
            builders[name], descriptions[name] = spec["build"], spec["description"]

    predictions, seconds = {}, {}
    for name, build in builders.items():
        predictions[name], seconds[name] = out_of_fold_predictions(build, pool, folds)

    comparison = {}
    for name in builders:
        entry = {"description": descriptions[name], "summary": summarize(y_true, predictions[name]), "seconds": round(seconds[name], 1)}
        entry["difference_vs_baseline"] = (  # here "baseline" means the reference model we ship now
            {"observed": 0.0, "low": 0.0, "high": 0.0} if name == REFERENCE
            else paired_bootstrap_difference(y_true, predictions[name], predictions[REFERENCE], families, n_resamples, SEED)
        )
        entry["verdict"] = "reference" if name == REFERENCE else verdict(entry["difference_vs_baseline"])
        comparison[name] = entry

    return {
        "meta": {
            "encoder": encoder.name,
            "dataset_sha256": dataset_fingerprint(DEFAULT_DATASET),
            "examples_pooled": len(pool),
            "repeats": repeats,
            "folds": folds_per_repeat,
            "seed": SEED,
            "scikit_learn": sklearn.__version__,
            "test_split_used": False,
            "reference": REFERENCE,
        },
        "comparison": comparison,
        "selection": select_model(comparison, baseline=REFERENCE),
    }


# ---- reporting ---------------------------------------------------------------------------------------------------------

def _pm(stat: dict) -> str:
    return f"{stat['mean']:.3f} ± {stat['std']:.3f}"


def render_report(results: dict) -> str:
    meta, comparison, selection = results["meta"], results["comparison"], results["selection"]
    sbert = meta["encoder"].startswith("Sentence-Transformers")
    lines = [
        "# Meaning-based features: comparison report",
        "",
        "Generated by `python -m ml.training.meaning_features --report`. Every number comes from that run.",
        "",
        "## What was tested, and what was not",
        f"- Encoder used: **{meta['encoder']}**.",
    ]
    if not sbert:
        lines += [
            "- **Sentence-Transformers was NOT tested.** It has not been run yet "
            "(it needs a large model download).",
            "- spaCy's word vectors are a cruder idea of meaning than a sentence-embedding model. A negative result here does **not** "
            "say sentence embeddings would also fail. Run `python -m ml.training.meaning_features --encoder sbert` from a machine that can reach "
            "Hugging Face to test them.",
        ]
    lines += [
        f"- Data: train + validation pooled, {meta['examples_pooled']} examples. The test split was **not used** (`test_split_used` = {meta['test_split_used']}).",
        f"- {meta['repeats']} repeats x {meta['folds']}-fold cross-validation, whole families kept in one fold, identical folds for every model (paired).",
        f"- Reference = the model we ship now (`{meta['reference']}`). Candidates and the rule were fixed before any result was seen.",
        "- Rule: a candidate replaces the reference only if its 95% interval for the macro-F1 improvement is entirely above zero.",
        "",
        "## Results",
        "",
        "| Model | Macro F1 (mean ± std over repeats) | Attack recall | Attack false-positive rate | Difference vs reference (95% interval) | Verdict | Seconds |",
        "|---|---|---|---|---|---|---|",
    ]
    for name, entry in comparison.items():
        s, d = entry["summary"], entry["difference_vs_baseline"]
        diff = "-" if name == meta["reference"] else f"{d['observed']:+.3f} ({d['low']:+.3f} to {d['high']:+.3f})"
        lines.append(f"| `{name}` | {_pm(s['macro_f1'])} | {s['attack_recall']['mean']:.1%} | {s['attack_false_positive_rate']['mean']:.1%} | {diff} | {entry['verdict']} | {entry['seconds']} |")
    lines += ["", "### Recall per class (mean over repeats)", "", "| Model | " + " | ".join(LABELS) + " |", "|---|" + "---|" * len(LABELS)]
    for name, entry in comparison.items():
        recalls = entry["summary"]["recall_per_class"]
        lines.append(f"| `{name}` | " + " | ".join(f"{recalls[label]:.2f}" for label in LABELS) + " |")
    lines += ["", "### What each model is", ""] + [f"- `{name}`: {entry['description']}" for name, entry in comparison.items()]
    lines += [
        "",
        "## Selection (pre-declared rule)",
        f"- **Chosen: `{selection['chosen']}`.** {selection['reason']}",
        "",
        "## Caveats",
        "- Three candidates were compared against one reference, so a single 'clear gain' would still be somewhat optimistic.",
        "- One author wrote all 504 prompts and no label has been reviewed by anyone else.",
        "- The locked test set was already used once and cannot judge a new model; a fair final check would need fresh prompts.",
        "- The vector features have fixed, untuned settings (C values were declared up front).",
    ]
    return "\n".join(lines) + "\n"


def write_report(results: dict) -> None:
    REPORT_DIR.mkdir(parents=True, exist_ok=True)
    (REPORT_DIR / "meaning_features_v1.json").write_text(json.dumps(results, indent=2) + "\n", encoding="utf-8", newline="\n")
    (REPORT_DIR / "meaning_features_v1.md").write_text(render_report(results), encoding="utf-8", newline="\n")


def main(argv: list[str]) -> int:
    choice = argv[argv.index("--encoder") + 1] if "--encoder" in argv else "spacy"
    if choice not in ("spacy", "sbert"):
        print("--encoder must be 'spacy' or 'sbert'")
        return 2
    encoder = SpacyVectorEncoder() if choice == "spacy" else SentenceTransformerEncoder()
    try:
        results = run_meaning_experiment(encoder)
    except EncoderUnavailable as exc:
        print(f"Cannot run: {exc}")
        return 1
    print(render_report(results))
    if "--report" in argv:
        write_report(results)
        print(f"Wrote {REPORT_DIR / 'meaning_features_v1.md'}")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
