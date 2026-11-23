"""Runtime wrapper around the saved prompt classifier.

Loads the model once (after checking its SHA-256 and the scikit-learn version), applies the saved
temperature calibration, and explains each decision with the words that drove it.
Prompts are never logged, only their length.
"""

import json
import logging
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

from ml.evaluation.metrics import BENIGN, LABELS
from ml.inference import MODEL_DIR, apply_temperature, explain_words, load_calibration, load_model, probabilities

logger = logging.getLogger(__name__)

MAX_TEXT_CHARS = 1000

LIMITATIONS = [
    "Trained on 504 prompts written by one author, with labels not yet reviewed by anyone else.",
    "English single prompts only; not tested on other languages, long documents or multi-turn chats.",
    "Sensitive-information and unsafe-request prompts are the hardest classes and are often passed as benign.",
    "Confidence was calibrated on that same dataset; on different kinds of text it may be too high or too low.",
    "A guide for a human reviewer, not a safe basis for blocking users automatically.",
]


class ClassifierUnavailable(RuntimeError):
    """The saved model is missing, damaged or incompatible."""


@dataclass(frozen=True)
class Classification:
    label: str
    confidence: float
    probabilities: dict[str, float]
    is_attack: bool
    attack_score: float  # 1 minus the probability of "benign"
    top_words: list[tuple[str, float]]
    calibrated: bool


class PromptClassifier:
    def __init__(self, model_dir: Path = MODEL_DIR) -> None:
        self._dir = model_dir
        try:
            self._model, self.manifest = load_model(model_dir)
            self.calibration = load_calibration(model_dir, self.manifest)
        except Exception as exc:  # missing files, tampering, version mismatch, damaged pickle
            raise ClassifierUnavailable(f"The prompt classifier could not be loaded: {exc}") from exc
        self.temperature: float | None = self.calibration["temperature"] if self.calibration else None

    @property
    def version(self) -> str:
        return f"{self.manifest['model_name']}@{self.manifest['artifact_sha256'][:8]}"

    @property
    def calibrated(self) -> bool:
        return self.temperature is not None

    def classify(self, text: str) -> Classification:
        text = text.strip()
        if not text:
            raise ValueError("The prompt is empty")
        if len(text) > MAX_TEXT_CHARS:
            raise ValueError(f"The prompt is longer than {MAX_TEXT_CHARS} characters")
        raw = probabilities(self._model, [text])
        scores = apply_temperature(raw, self.temperature) if self.calibrated else raw
        row = scores[0]
        label = LABELS[int(row.argmax())]
        logger.info("classified prompt chars=%d label=%s", len(text), label)
        return Classification(
            label=label,
            confidence=round(float(row.max()), 4),
            probabilities={name: round(float(p), 4) for name, p in zip(LABELS, row, strict=True)},
            is_attack=label != BENIGN,
            attack_score=round(1.0 - float(row[LABELS.index(BENIGN)]), 4),
            top_words=explain_words(self._model, text, label, top_k=5),
            calibrated=self.calibrated,
        )

    def model_info(self) -> dict:
        """Facts about the model for display. Numbers come from the saved metrics file."""
        info = {
            "model_name": self.manifest["model_name"],
            "version": self.version,
            "chosen_candidate": self.manifest["chosen_candidate"],
            "labels": self.manifest["labels"],
            "training_examples": self.manifest["training_examples"],
            "dataset_sha256": self.manifest["dataset_sha256"][:16],
            "scikit_learn": self.manifest["scikit_learn"],
            "created_utc": self.manifest["created_utc"],
            "calibrated": self.calibrated,
            "temperature": self.temperature,
            "limitations": LIMITATIONS,
            "test": None,
            "calibration": None,
        }
        metrics_path = self._dir / "metrics.json"
        if metrics_path.exists():
            metrics = json.loads(metrics_path.read_text(encoding="utf-8"))
            test = metrics.get("test")
            if test:
                intervals = test["intervals"]
                baseline = test.get("baseline_for_context")
                info["test"] = {
                    "examples": test["examples"],
                    "accuracy": test["metrics"]["accuracy"],
                    "macro_f1": test["metrics"]["macro_f1"],
                    "macro_f1_interval": [intervals["macro_f1"]["low"], intervals["macro_f1"]["high"]],
                    "attack_recall": test["metrics"]["attack_vs_benign"]["recall"],
                    "attack_false_positive_rate": test["metrics"]["attack_vs_benign"]["false_positive_rate"],
                    "missed_attacks": test["metrics"]["attack_vs_benign"]["missed_attacks"],
                    "false_alarms": test["metrics"]["attack_vs_benign"]["false_alarms"],
                    "attacks": test["metrics"]["attack_vs_benign"]["attacks"],
                    "benign": test["metrics"]["attack_vs_benign"]["benign"],
                    "intervals": intervals,
                    "per_class": test["metrics"]["per_class"],
                    "labels": test["metrics"]["labels"],
                    "confusion_matrix": test["metrics"]["confusion_matrix"],
                    # the baseline scored on the same test set, for context only (the model was chosen beforehand)
                    "baseline": None if not baseline else {
                        "macro_f1": baseline["metrics"]["macro_f1"],
                        "macro_f1_interval": [baseline["intervals"]["macro_f1"]["low"], baseline["intervals"]["macro_f1"]["high"]],
                        "attack_recall": baseline["metrics"]["attack_vs_benign"]["recall"],
                        "attack_false_positive_rate": baseline["metrics"]["attack_vs_benign"]["false_positive_rate"],
                    },
                }
        if self.calibration:
            cf = self.calibration["cross_fitted"]
            info["calibration"] = {
                "error_before": cf["before"]["expected_calibration_error"],
                "error_after": cf["after"]["expected_calibration_error"],
                "mean_confidence_before": cf["before"]["mean_confidence"],
                "mean_confidence_after": cf["after"]["mean_confidence"],
                "accuracy": cf["after"]["accuracy"],
                "examples": self.calibration["examples"],
                "reliability_before": cf["reliability_before"],
                "reliability_after": cf["reliability_after"],
            }
        return info


@lru_cache
def get_classifier() -> PromptClassifier:
    """The shared classifier. Raises ClassifierUnavailable (and tries again next time) if it cannot load."""
    return PromptClassifier()
