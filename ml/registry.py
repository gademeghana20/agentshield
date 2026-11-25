"""A local registry of prompt-classifier versions, and a check that the model in use is the one that was registered.

    python -m ml.registry               # is the model folder the registered model? (exit code 0 = yes, 1 = no)
    python -m ml.registry --register    # register the model in ml/models/ as the next version and make it current

The model folder (`ml/models/prompt_classifier_v1/`) is what the API loads, and the loader already checks the model file
against the SHA-256 in the folder's own manifest. That check cannot notice a model that was swapped together with its manifest.
The registry keeps an INDEPENDENT record: each registered version stores the model file's SHA-256, the data fingerprint, the
library versions, the git commit and a copy of the files. `status` compares the folder with the version marked `current`.

  not_registered                    nothing has been registered yet
  in_sync                           the folder holds exactly the registered current version
  folder_changed_since_registration the folder holds a model nobody registered (it was retrained, replaced or edited)
  folder_matches_older_version      the folder holds an earlier registered version, not the current one
  file_does_not_match_manifest      the model file is damaged or was changed without its manifest

What registering does and does not do:
  * It copies files and recorded numbers. It never loads (unpickles) the model, never evaluates it, and never touches the
    locked test split or the test-evaluation ledger. The test numbers it records are copied from `metrics.json`.
  * Registering a model that is already registered adds nothing; it only makes that version current again.
  * Registering is refused for a model whose file does not match its manifest, or whose calibration belongs to another file.
  * The registry lives in the local, telemetry-free store of `ml/tracking.py`. It is a convenience record on this machine, not
    a tamper-proof one: someone who can edit the model folder can also edit `.mlflow/`.
"""

import json
import sys
from dataclasses import dataclass
from pathlib import Path

from ml import tracking
from ml.inference import CALIBRATION_FILE, MODEL_DIR, load_calibration, sha256_file

REGISTERED_NAME = "prompt_classifier"
REGISTRY_EXPERIMENT = "prompt-classifier-registry"
CURRENT = "current"
_FILES = ("manifest.json", "model.joblib", "model_card.md", CALIBRATION_FILE, "metrics.json")


@dataclass(frozen=True)
class Registration:
    version: str
    created: bool
    artifact_sha256: str
    run_id: str | None = None


def _manifest(model_dir: Path) -> dict:
    return json.loads((model_dir / "manifest.json").read_text(encoding="utf-8"))


def _folder_hash(model_dir: Path, manifest: dict) -> str:
    return sha256_file(model_dir / manifest["artifact_file"])


def _versions(client) -> list:
    from mlflow.exceptions import MlflowException

    try:
        return sorted(client.search_model_versions(f"name='{REGISTERED_NAME}'"), key=lambda v: int(v.version))
    except MlflowException:
        return []


def _current_version(client) -> str | None:
    from mlflow.exceptions import MlflowException

    try:
        return str(client.get_model_version_by_alias(REGISTERED_NAME, CURRENT).version)
    except MlflowException:
        return None


def _test_numbers(model_dir: Path) -> dict[str, float]:
    """The headline test numbers COPIED from metrics.json (the test set was used once, long ago; nothing is recomputed)."""
    path = model_dir / "metrics.json"
    if not path.exists():
        return {}
    test = json.loads(path.read_text(encoding="utf-8")).get("test")
    if not test:
        return {}
    return {"test_macro_f1": test["metrics"]["macro_f1"], "test_accuracy": test["metrics"]["accuracy"],
            "test_attack_recall": test["metrics"]["attack_vs_benign"]["recall"], "test_examples": float(test["metrics"]["examples"])}


def register_current_model(model_dir: Path = MODEL_DIR, directory: Path | None = None) -> Registration:
    """Register the model in `model_dir` (or find it, if it is already registered) and make it the current version."""
    manifest = _manifest(model_dir)
    digest = _folder_hash(model_dir, manifest)
    if digest != manifest["artifact_sha256"]:
        raise ValueError("The model file does not match its manifest, so it will not be registered.")
    load_calibration(model_dir, manifest)  # raises if the calibration belongs to a different model file

    tracking.load_mlflow()
    client, artifacts = tracking.open_store(directory or tracking.DEFAULT_DIR)
    for version in _versions(client):
        if version.tags.get("artifact_sha256") == digest:
            client.set_registered_model_alias(REGISTERED_NAME, CURRENT, str(version.version))
            return Registration(str(version.version), False, digest, version.run_id)

    from mlflow.exceptions import MlflowException

    try:
        client.get_registered_model(REGISTERED_NAME)
    except MlflowException:
        client.create_registered_model(REGISTERED_NAME, description="Prompt classifier versions. Mirrors ml/models/; see ml/registry.py.")

    comparisons = tracking.list_comparisons(directory, limit=50)
    matching = next((c["run_id"] for c in comparisons if c["dataset_sha256"] == manifest["dataset_sha256"] and c["chosen_model"] == manifest["chosen_candidate"]), "none")
    tags = {
        "artifact_sha256": digest, "dataset_sha256": manifest["dataset_sha256"], "splits_manifest_sha256": manifest["splits_manifest_sha256"],
        "chosen_candidate": manifest["chosen_candidate"], "scikit_learn": manifest["scikit_learn"], "numpy": manifest["numpy"], "python": manifest["python"],
        "trained_on_splits": ",".join(manifest["trained_on_splits"]), "training_examples": str(manifest["training_examples"]), "seed": str(manifest["seed"]),
        "test_evaluated": str(manifest["test_evaluated"]), "comparison_run_id": matching, **tracking.git_state(),
    }
    run = client.create_run(tracking.experiment_id(client, artifacts, REGISTRY_EXPERIMENT), run_name=f"registration-{digest[:8]}",
                            tags={"mlflow.user": tracking.FIXED_USER, "mlflow.source.name": "ml.registry", "kind": "model_registration"})
    run_id = run.info.run_id
    try:
        for key, value in tags.items():
            client.log_param(run_id, key, value)
        for name, value in _test_numbers(model_dir).items():
            client.log_metric(run_id, name, float(value))
        for name in _FILES:
            if (model_dir / name).exists():
                client.log_artifact(run_id, str(model_dir / name), artifact_path="model")
        client.set_terminated(run_id, "FINISHED")
        version = client.create_model_version(REGISTERED_NAME, source=f"runs:/{run_id}/model", run_id=run_id, tags=tags,
                                              description=f"{manifest['model_name']}: {manifest['features']}")
        client.set_registered_model_alias(REGISTERED_NAME, CURRENT, str(version.version))
    except BaseException:
        client.set_terminated(run_id, "FAILED")
        raise
    return Registration(str(version.version), True, digest, run_id)


def registry_status(model_dir: Path = MODEL_DIR, directory: Path | None = None) -> dict:
    """Is the model in `model_dir` the registered current version? Never raises for a bad or missing model: it says so."""
    directory = directory or tracking.DEFAULT_DIR
    try:
        manifest = _manifest(model_dir)
        digest = _folder_hash(model_dir, manifest)
    except (OSError, ValueError, KeyError) as exc:
        return _status("file_does_not_match_manifest", False, f"The model folder could not be read ({type(exc).__name__}).", None, [])
    if digest != manifest["artifact_sha256"]:
        return _status("file_does_not_match_manifest", False, "The model file does not match its manifest: it was changed or damaged.", digest, [])
    if not (directory / "mlflow.db").exists():
        return _status("not_registered", False, "No model has been registered yet. Run: python -m ml.registry --register", digest, [])

    tracking.load_mlflow()
    client, _ = tracking.open_store(directory)
    versions = _versions(client)
    current = _current_version(client)
    listing = [{"version": str(v.version), "artifact_sha256": v.tags.get("artifact_sha256"), "dataset_sha256": v.tags.get("dataset_sha256"),
                "chosen_candidate": v.tags.get("chosen_candidate"), "git_commit": v.tags.get("git_commit"), "current": str(v.version) == current} for v in versions]
    if current is None:
        return _status("not_registered", False, "No model has been registered yet. Run: python -m ml.registry --register", digest, listing)
    registered = next(v for v in listing if v["current"])
    if registered["artifact_sha256"] == digest:
        return _status("in_sync", True, f"The model in use is registered version {current}.", digest, listing, current)
    older = next((v for v in listing if v["artifact_sha256"] == digest), None)
    if older:
        return _status("folder_matches_older_version", False,
                       f"The model in use is registered version {older['version']}, but version {current} is marked current.", digest, listing, current)
    return _status("folder_changed_since_registration", False,
                   f"The model in use is not registered. It differs from registered version {current}: it was retrained, replaced or edited. "
                   "If that was intended, register it with: python -m ml.registry --register", digest, listing, current)


def _status(state: str, ok: bool, message: str, digest: str | None, versions: list[dict], current: str | None = None) -> dict:
    return {"state": state, "ok": ok, "message": message, "model_sha256": digest, "current_version": current, "versions": versions}


def main(argv: list[str]) -> int:
    if "--register" in argv:
        try:
            result = register_current_model()
        except (OSError, ValueError, KeyError) as exc:
            print(f"NOT REGISTERED: {exc}")
            return 1
        print(f"{'Registered' if result.created else 'Already registered; made current'}: version {result.version} (model file {result.artifact_sha256[:8]}).")
    status = registry_status()
    print(status["message"])
    for v in status["versions"]:
        print(f"  v{v['version']}  model={str(v['artifact_sha256'])[:8]}  data={str(v['dataset_sha256'])[:8]}  commit={str(v['git_commit'])[:8]}{'  <- current' if v['current'] else ''}")
    return 0 if status["ok"] else 1


if __name__ == "__main__":
    sys.exit(main(sys.argv))
