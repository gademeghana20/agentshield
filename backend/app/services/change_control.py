"""What the dashboard shows about where the classifier in use came from: its registered version and the latest regression check.

Read-only. Both records are kept on the machine running the API (in `.mlflow/`, see `ml/tracking.py` and `ml/registry.py`).
They are a convenience record, not a lock, and the dashboard says so. Nothing here changes the model, the registry or any scan.

Reading the registry imports MLflow (slow, once), so the answer is kept for a short time. A problem reading either record never
becomes an error for the caller: that part simply says it is unavailable. Only short hash prefixes and version numbers are returned.
"""

import logging
import time
from datetime import UTC, datetime
from pathlib import Path

from ml import registry, tracking
from ml.inference import MODEL_DIR

logger = logging.getLogger(__name__)

CACHE_SECONDS = 30.0
_cache: dict[tuple, tuple[float, dict]] = {}

NOTES = (
    "These records live on the machine that runs the API (in .mlflow/). They are a convenience record, not a lock: anyone who can edit the model folder can also edit them.",
    "A regression check judges a recipe on development data only. It does not test the model in use, never uses the locked test set, and 'pass' means no regression was detected, not that anything is better or safe.",
    "Monitoring of live traffic is not built.",
)


def _short(value: str | None) -> str | None:
    return value[:8] if value else None


def _registry_part(model_dir: Path, directory: Path) -> dict:
    try:
        status = registry.registry_status(model_dir, directory)
    except Exception as exc:  # a broken store must not break the page
        logger.warning("the model registry could not be read (%s)", type(exc).__name__)
        return {"state": "unavailable", "ok": False, "message": "The model registry could not be read.", "current_version": None, "model_file": None, "versions": []}
    return {
        "state": status["state"], "ok": status["ok"], "message": status["message"], "current_version": status["current_version"],
        "model_file": _short(status["model_sha256"]),
        "versions": [{"version": v["version"], "model_file": _short(v["artifact_sha256"]), "data": _short(v["dataset_sha256"]),
                      "git_commit": _short(v["git_commit"]), "chosen_candidate": v.get("chosen_candidate"), "current": v["current"]} for v in status["versions"]],
    }


def _regression_part(directory: Path) -> dict | None:
    try:
        latest = tracking.latest_regression(directory)
    except Exception as exc:
        logger.warning("the latest regression check could not be read (%s)", type(exc).__name__)
        return None
    if latest is None:
        return None
    return {
        "verdict": latest["verdict"], "candidate": latest["candidate"], "reference": latest["reference"], "reference_source": latest["reference_source"],
        "time": datetime.fromtimestamp(latest["start_time_ms"] / 1000, UTC).strftime("%Y-%m-%d %H:%M") if latest["start_time_ms"] else None,
        "git_commit": _short(latest["git_commit"]), "git_uncommitted_changes": latest["git_uncommitted_changes"] == "True",
        "macro_f1_difference": latest["macro_f1_difference"], "attack_recall_difference": latest["attack_recall_difference"],
        "library_candidate_mistakes": latest["library_candidate_mistakes"], "library_reference_mistakes": latest["library_reference_mistakes"],
    }


def get_change_control(model_dir: Path = MODEL_DIR, directory: Path | None = None) -> dict:
    directory = directory or tracking.DEFAULT_DIR
    key = (str(model_dir), str(directory))
    cached = _cache.get(key)
    if cached and time.monotonic() - cached[0] < CACHE_SECONDS:
        return cached[1]
    result = {"registry": _registry_part(model_dir, directory), "latest_regression": _regression_part(directory), "notes": list(NOTES)}
    _cache[key] = (time.monotonic(), result)
    return result


def clear_cache() -> None:
    _cache.clear()
