"""Lightweight pieces needed to USE a saved prompt classifier (no training code, no XGBoost).

The API imports this module, so it stays small. Training code imports from here too, so there is
one definition of how a model is loaded, checked and explained.
"""

import hashlib
import json
from pathlib import Path

import joblib
import numpy as np
import sklearn
from sklearn.pipeline import Pipeline

from ml.evaluation.metrics import LABELS
from ml.preprocessing.dataset import ROOT

MODEL_NAME = "prompt_classifier_v1"
MODELS_DIR = ROOT / "ml" / "models"
MODEL_DIR = MODELS_DIR / MODEL_NAME
CALIBRATION_FILE = "calibration.json"


def sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def load_model(model_dir: Path = MODEL_DIR) -> tuple[Pipeline, dict]:
    """Load the saved model after checking its SHA-256 and the scikit-learn version. Only load models you made."""
    manifest = json.loads((model_dir / "manifest.json").read_text(encoding="utf-8"))
    artifact = model_dir / manifest["artifact_file"]
    if sha256_file(artifact) != manifest["artifact_sha256"]:
        raise ValueError("The model file does not match its recorded SHA-256. It was changed or corrupted; refusing to load it.")
    if manifest["scikit_learn"] != sklearn.__version__:
        raise ValueError(
            f"The model was saved with scikit-learn {manifest['scikit_learn']} but {sklearn.__version__} is installed. "
            "Retrain with `python -m ml.training.train --no-test`."
        )
    return joblib.load(artifact), manifest


def load_calibration(model_dir: Path = MODEL_DIR, manifest: dict | None = None) -> dict | None:
    """The saved calibration, or None if there is none. A calibration made for a different model file is rejected."""
    path = model_dir / CALIBRATION_FILE
    if not path.exists():
        return None
    calibration = json.loads(path.read_text(encoding="utf-8"))
    if manifest is not None and calibration.get("artifact_sha256") != manifest["artifact_sha256"]:
        raise ValueError("The calibration was made for a different model file. Re-run `python -m ml.training.calibrate`.")
    return calibration


def probabilities(pipeline: Pipeline, texts: list[str]) -> np.ndarray:
    """Predicted probabilities with columns in the project's label order (LABELS)."""
    raw = pipeline.predict_proba(texts)
    order = [list(pipeline.classes_).index(label) for label in LABELS]
    return raw[:, order]


def predict(pipeline: Pipeline, texts: list[str]) -> list[str]:
    return [LABELS[i] for i in probabilities(pipeline, texts).argmax(axis=1)]


def apply_temperature(probs: np.ndarray, temperature: float) -> np.ndarray:
    """Sharpen (T < 1) or soften (T > 1) probabilities. The most likely label never changes."""
    logits = np.log(np.clip(probs, 1e-12, 1.0)) / temperature
    logits -= logits.max(axis=1, keepdims=True)
    exp = np.exp(logits)
    return exp / exp.sum(axis=1, keepdims=True)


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
