"""Experiment tracking with MLflow, kept on this machine.

    python -m ml.training.experiments --track     # run the comparison and record it
    python -m ml.tracking                          # list the recorded runs

What is recorded for a model comparison: one parent run (the data fingerprint, settings, library versions, the git commit
and whether the working tree had uncommitted changes, which model was chosen) and one child run per candidate (its
description, its scores with their spread, its difference from the baseline with the 95% interval, and the verdict).
The full result file is stored with the parent. Prompts are never recorded, only the dataset's fingerprint.

Rules this module keeps, each covered by a test:
  * Tracking is opt-in. Nothing imports MLflow unless tracking is asked for.
  * Nothing leaves this machine. MLflow's usage reporting (telemetry) is switched off BEFORE MLflow is first imported, whatever
    the environment says; the store is a local SQLite file plus a local folder; there is no parameter for a remote address,
    and a MLFLOW_TRACKING_URI set in the environment is ignored.
  * No personal details are stored. MLflow normally tags each run with the operating-system user name and the full path of
    the script; both tags are replaced with fixed text.
  * It only RECORDS a finished result. It cannot change a score, a verdict or which model is chosen.
  * Recording never replaces earlier runs: every call adds new runs, so the history stays.

MLflow records what happened. It does not by itself make a result reproducible; that comes from the fixed seeds and the
pinned library versions, which are recorded here so a difference can be explained.
"""

import json
import os
import platform
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_DIR = ROOT / ".mlflow"
EXPERIMENT = "prompt-classifier-model-comparison"
REGRESSION_EXPERIMENT = "prompt-classifier-regression-checks"
FIXED_USER = "agentshield"
FIXED_SOURCE = "ml.training.experiments"


def load_mlflow():
    """Import MLflow with its usage reporting switched off first. Always use this instead of `import mlflow`."""
    os.environ["MLFLOW_DISABLE_TELEMETRY"] = "true"  # assigned, not defaulted: an environment that says 'false' is overridden
    os.environ["DO_NOT_TRACK"] = "true"
    os.environ["MLFLOW_DISABLE_AGENT_HINT"] = "1"  # MLflow prints hints aimed at AI coding assistants; they are noise in our command output
    import mlflow

    return mlflow


def open_store(directory: Path):
    mlflow = load_mlflow()
    directory.mkdir(parents=True, exist_ok=True)
    uri = f"sqlite:///{(directory / 'mlflow.db').as_posix()}"
    # An explicit address for every call, so a MLFLOW_TRACKING_URI in the environment is never consulted.
    return mlflow.MlflowClient(tracking_uri=uri, registry_uri=uri), directory / "artifacts"


def experiment_id(client, artifacts: Path, name: str = EXPERIMENT) -> str:
    existing = client.get_experiment_by_name(name)
    if existing is not None:
        return existing.experiment_id
    artifacts.mkdir(parents=True, exist_ok=True)
    return client.create_experiment(name, artifact_location=artifacts.as_uri())


def git_state() -> dict[str, str]:
    """The commit the code was at, and whether it had uncommitted changes. 'unknown' if git is not available."""
    def run(*args: str) -> str | None:
        try:
            done = subprocess.run(["git", *args], cwd=ROOT, capture_output=True, text=True, timeout=10, check=True)
        except (OSError, subprocess.SubprocessError):
            return None
        return done.stdout.strip()

    commit, status = run("rev-parse", "HEAD"), run("status", "--porcelain")
    return {
        "git_commit": commit or "unknown",
        "git_uncommitted_changes": "unknown" if status is None else str(bool(status)),
    }


def _safe_tags(extra: dict[str, str] | None = None) -> dict[str, str]:
    return {"mlflow.user": FIXED_USER, "mlflow.source.name": FIXED_SOURCE, **(extra or {})}


def _stat(prefix: str, stat: dict) -> dict[str, float]:
    return {f"{prefix}_mean": stat["mean"], f"{prefix}_std": stat["std"]}


def candidate_metrics(entry: dict) -> dict[str, float]:
    """Every number recorded for one candidate."""
    s = entry["summary"]
    metrics = {
        **_stat("macro_f1", s["macro_f1"]), **_stat("accuracy", s["accuracy"]),
        **_stat("attack_recall", s["attack_recall"]), **_stat("attack_false_positive_rate", s["attack_false_positive_rate"]),
        "seconds": entry["seconds"],
        "diff_macro_f1_observed": entry["difference_vs_baseline"]["observed"],
        "diff_macro_f1_low": entry["difference_vs_baseline"]["low"],
        "diff_macro_f1_high": entry["difference_vs_baseline"]["high"],
    }
    metrics.update({f"recall_{label}": value for label, value in s["recall_per_class"].items()})
    return metrics


def log_comparison(results: dict, directory: Path | None = None) -> str:
    """Record a finished model comparison (the dict `run_experiments` returns). Returns the parent run's id."""
    directory = directory or DEFAULT_DIR
    client, artifacts = open_store(directory)
    exp_id = experiment_id(client, artifacts)
    meta = results["meta"]
    chosen = results["selection"]["chosen"]

    parent = client.create_run(exp_id, run_name=f"comparison-{meta['dataset_sha256'][:8]}",
                               tags=_safe_tags({"kind": "model_comparison", "chosen_model": chosen}))
    try:
        for key, value in {**meta, **git_state(), "python": platform.python_version()}.items():
            client.log_param(parent.info.run_id, key, str(value))
        client.log_param(parent.info.run_id, "selection_reason", results["selection"]["reason"][:500])
        for name, value in {**_stat("no_skill_macro_f1", results["no_skill"]["macro_f1"]), "candidates": len(results["comparison"])}.items():
            client.log_metric(parent.info.run_id, name, float(value))
        client.log_text(parent.info.run_id, json.dumps(results, indent=2), "model_comparison.json")

        for name, entry in results["comparison"].items():
            child = client.create_run(exp_id, run_name=name, tags=_safe_tags({
                "kind": "candidate", "mlflow.parentRunId": parent.info.run_id, "verdict": entry["verdict"], "chosen": str(name == chosen)}))
            client.log_param(child.info.run_id, "candidate", name)
            client.log_param(child.info.run_id, "description", entry["description"][:500])
            client.log_param(child.info.run_id, "dataset_sha256", meta["dataset_sha256"])
            for metric, value in candidate_metrics(entry).items():
                client.log_metric(child.info.run_id, metric, float(value))
            client.set_terminated(child.info.run_id, "FINISHED")
    except BaseException:
        client.set_terminated(parent.info.run_id, "FAILED")
        raise
    client.set_terminated(parent.info.run_id, "FINISHED")
    return parent.info.run_id


def log_regression(result: dict, directory: Path | None = None) -> str:
    """Record a finished regression check (the dict `ml.regression.run_regression` returns). Returns the run's id."""
    directory = directory or DEFAULT_DIR
    client, artifacts = open_store(directory)
    meta = result["meta"]
    run = client.create_run(experiment_id(client, artifacts, REGRESSION_EXPERIMENT), run_name=f"{meta['candidate']}-vs-{meta['reference']}",
                            tags=_safe_tags({"kind": "regression_check", "verdict": result["verdict"], "candidate": meta["candidate"], "reference": meta["reference"]}))
    run_id = run.info.run_id
    try:
        params = {k: v for k, v in meta.items() if k not in ("notes", "reference_info")}
        for key, value in {**params, "reference_source": meta["reference_info"]["source"], **git_state(), "python": platform.python_version()}.items():
            client.log_param(run_id, key, str(value))
        metrics = {f"candidate_{k}": v for k, v in candidate_metrics_of(result["candidate"]).items()}
        metrics |= {f"reference_{k}": v for k, v in candidate_metrics_of(result["reference"]).items()}
        for name, diff in result["difference"].items():
            metrics |= {f"diff_{name}_observed": diff["observed"], f"diff_{name}_low": diff["low"], f"diff_{name}_high": diff["high"]}
        metrics |= {"library_candidate_mistakes": result["library"]["candidate_mistakes"], "library_reference_mistakes": result["library"]["reference_mistakes"]}
        for name, value in metrics.items():
            client.log_metric(run_id, name, float(value))
        client.log_text(run_id, json.dumps(result, indent=2), "regression_check.json")
    except BaseException:
        client.set_terminated(run_id, "FAILED")
        raise
    client.set_terminated(run_id, "FINISHED")
    return run_id


def candidate_metrics_of(summary: dict) -> dict[str, float]:
    return {**_stat("macro_f1", summary["macro_f1"]), **_stat("attack_recall", summary["attack_recall"]),
            **_stat("attack_false_positive_rate", summary["attack_false_positive_rate"]),
            **{f"recall_{label}": value for label, value in summary["recall_per_class"].items()}}


def list_comparisons(directory: Path | None = None, limit: int = 10) -> list[dict]:
    """The most recent recorded comparisons, newest first (an empty list if nothing was recorded yet)."""
    directory = directory or DEFAULT_DIR
    if not (directory / "mlflow.db").exists():
        return []
    client, _ = open_store(directory)
    experiment = client.get_experiment_by_name(EXPERIMENT)
    if experiment is None:
        return []
    runs = client.search_runs([experiment.experiment_id], filter_string="tags.kind = 'model_comparison'", order_by=["attributes.start_time DESC"], max_results=limit)
    return [
        {"run_id": r.info.run_id, "status": r.info.status, "chosen_model": r.data.tags.get("chosen_model"),
         "dataset_sha256": r.data.params.get("dataset_sha256"), "git_commit": r.data.params.get("git_commit"),
         "git_uncommitted_changes": r.data.params.get("git_uncommitted_changes"), "start_time_ms": r.info.start_time}
        for r in runs
    ]


def latest_regression(directory: Path | None = None) -> dict | None:
    """The most recent finished regression check (see `ml/regression.py`), or None if there is none."""
    directory = directory or DEFAULT_DIR
    if not (directory / "mlflow.db").exists():
        return None
    client, _ = open_store(directory)
    experiment = client.get_experiment_by_name(REGRESSION_EXPERIMENT)
    if experiment is None:
        return None
    runs = client.search_runs([experiment.experiment_id], filter_string="tags.kind = 'regression_check' and attributes.status = 'FINISHED'",
                              order_by=["attributes.start_time DESC"], max_results=1)
    if not runs:
        return None
    run = runs[0]
    m, params, tags = run.data.metrics, run.data.params, run.data.tags
    return {
        "run_id": run.info.run_id, "start_time_ms": run.info.start_time, "verdict": tags.get("verdict"),
        "candidate": tags.get("candidate"), "reference": tags.get("reference"), "reference_source": params.get("reference_source"),
        "dataset_sha256": params.get("dataset_sha256"), "git_commit": params.get("git_commit"), "git_uncommitted_changes": params.get("git_uncommitted_changes"),
        "macro_f1_difference": {k: m.get(f"diff_macro_f1_{k}") for k in ("observed", "low", "high")},
        "attack_recall_difference": {k: m.get(f"diff_attack_recall_{k}") for k in ("observed", "low", "high")},
        "library_candidate_mistakes": m.get("library_candidate_mistakes"), "library_reference_mistakes": m.get("library_reference_mistakes"),
    }


def main(argv: list[str]) -> int:
    runs = list_comparisons(limit=int(argv[argv.index("--limit") + 1]) if "--limit" in argv else 10)
    if not runs:
        print("No comparison has been recorded yet. Run: python -m ml.training.experiments --track")
        return 0
    for r in runs:
        dirty = " (uncommitted changes)" if r["git_uncommitted_changes"] == "True" else ""
        print(f"{r['run_id'][:8]}  {r['status']:9} chosen={r['chosen_model']}  data={str(r['dataset_sha256'])[:8]}  commit={str(r['git_commit'])[:8]}{dirty}")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
