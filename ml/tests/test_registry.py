import getpass
import hashlib
import json
import shutil
import socket
import sys
from pathlib import Path

import pytest

from ml import registry, tracking
from ml.inference import MODEL_DIR, sha256_file
from ml.tests.test_tracking import fake_results

ROOT = Path(__file__).resolve().parents[2]
LEDGER = ROOT / "ml" / "models" / "test_evaluations.json"


def copy_model(tmp_path: Path) -> Path:
    target = tmp_path / "model"
    shutil.copytree(MODEL_DIR, target)
    return target


def swap_model(model_dir: Path, marker: bytes = b"retrained") -> str:
    """Replace the model file AND keep the manifest and calibration consistent with it (what a careful swap looks like)."""
    artifact = model_dir / "model.joblib"
    artifact.write_bytes(artifact.read_bytes() + marker)
    digest = sha256_file(artifact)
    manifest = json.loads((model_dir / "manifest.json").read_text(encoding="utf-8"))
    manifest["artifact_sha256"] = digest
    (model_dir / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
    calibration = json.loads((model_dir / "calibration.json").read_text(encoding="utf-8"))
    calibration["artifact_sha256"] = digest
    (model_dir / "calibration.json").write_text(json.dumps(calibration), encoding="utf-8")
    return digest


def client_for(directory):
    client, _ = tracking.open_store(directory)
    return client


@pytest.fixture
def env(tmp_path):
    return copy_model(tmp_path), tmp_path / "store"


# ---- registering ------------------------------------------------------------------------------------------------------

def test_registering_creates_version_one_and_makes_it_current(env):
    model_dir, store = env
    result = registry.register_current_model(model_dir, store)
    manifest = json.loads((model_dir / "manifest.json").read_text(encoding="utf-8"))
    assert (result.version, result.created, result.artifact_sha256) == ("1", True, manifest["artifact_sha256"])
    client = client_for(store)
    assert registry._current_version(client) == "1"
    version = client.get_model_version(registry.REGISTERED_NAME, "1")
    assert version.tags["artifact_sha256"] == manifest["artifact_sha256"] and version.tags["dataset_sha256"] == manifest["dataset_sha256"]
    assert version.tags["chosen_candidate"] == "lr_word_char" and version.tags["scikit_learn"] == manifest["scikit_learn"] and "git_commit" in version.tags


def test_the_files_and_the_copied_test_numbers_are_stored_with_the_version(env):
    model_dir, store = env
    result = registry.register_current_model(model_dir, store)
    client = client_for(store)
    assert sorted(a.path for a in client.list_artifacts(result.run_id, "model")) == ["model/calibration.json", "model/manifest.json", "model/metrics.json", "model/model.joblib", "model/model_card.md"]
    saved = json.loads((model_dir / "metrics.json").read_text(encoding="utf-8"))["test"]["metrics"]
    metrics = client.get_run(result.run_id).data.metrics
    assert metrics["test_macro_f1"] == saved["macro_f1"] and metrics["test_attack_recall"] == saved["attack_vs_benign"]["recall"] and metrics["test_examples"] == 76


def test_registering_the_same_model_again_adds_nothing(env):
    model_dir, store = env
    first = registry.register_current_model(model_dir, store)
    again = registry.register_current_model(model_dir, store)
    assert (again.version, again.created) == ("1", False) and again.run_id == first.run_id
    assert len(registry._versions(client_for(store))) == 1


def test_a_changed_model_becomes_the_next_version_and_history_is_kept(env):
    model_dir, store = env
    registry.register_current_model(model_dir, store)
    swap_model(model_dir)
    second = registry.register_current_model(model_dir, store)
    assert (second.version, second.created) == ("2", True)
    status = registry.registry_status(model_dir, store)
    assert status["ok"] and status["current_version"] == "2" and [v["version"] for v in status["versions"]] == ["1", "2"]
    assert [v["current"] for v in status["versions"]] == [False, True]


def test_the_link_to_the_comparison_that_chose_the_model(env):
    model_dir, store = env
    run_id = tracking.log_comparison(fake_results(chosen="lr_word_char"), store)
    assert client_for(store).get_model_version  # store is usable
    registry.register_current_model(model_dir, store)
    assert client_for(store).get_model_version(registry.REGISTERED_NAME, "1").tags["comparison_run_id"] == run_id


def test_without_a_matching_comparison_the_link_says_none(env):
    model_dir, store = env
    tracking.log_comparison(fake_results(chosen="baseline_lr_word"), store)  # a different chosen model: not the one that produced this folder
    registry.register_current_model(model_dir, store)
    assert client_for(store).get_model_version(registry.REGISTERED_NAME, "1").tags["comparison_run_id"] == "none"


# ---- refusing what should not be registered --------------------------------------------------------------------------------

def test_a_damaged_model_file_is_refused_and_nothing_is_registered(env):
    model_dir, store = env
    (model_dir / "model.joblib").write_bytes(b"not the model")
    with pytest.raises(ValueError, match="does not match its manifest"):
        registry.register_current_model(model_dir, store)
    assert not store.exists() or registry._versions(client_for(store)) == []


def test_a_calibration_made_for_another_file_is_refused(env):
    model_dir, store = env
    calibration = json.loads((model_dir / "calibration.json").read_text(encoding="utf-8"))
    calibration["artifact_sha256"] = "0" * 64
    (model_dir / "calibration.json").write_text(json.dumps(calibration), encoding="utf-8")
    with pytest.raises(ValueError, match="different model file"):
        registry.register_current_model(model_dir, store)


def test_registering_never_loads_evaluates_or_touches_the_test_set(env, monkeypatch):
    model_dir, store = env
    ledger_before = hashlib.sha256(LEDGER.read_bytes()).hexdigest()
    import joblib

    from ml.preprocessing import split

    def forbidden(*args, **kwargs):
        raise AssertionError("the registry must not do this")

    monkeypatch.setattr(joblib, "load", forbidden)
    monkeypatch.setattr(split, "get_split", forbidden)
    registry.register_current_model(model_dir, store)
    registry.registry_status(model_dir, store)
    assert hashlib.sha256(LEDGER.read_bytes()).hexdigest() == ledger_before


def test_a_failure_while_registering_leaves_no_version_and_marks_the_run_failed(env, monkeypatch):
    model_dir, store = env
    real_open = tracking.open_store

    class Flaky:
        def __init__(self, inner):
            self._inner = inner

        def __getattr__(self, name):
            return getattr(self._inner, name)

        def create_model_version(self, *args, **kwargs):
            raise RuntimeError("boom")

    monkeypatch.setattr(tracking, "open_store", lambda directory: (Flaky(real_open(directory)[0]), real_open(directory)[1]))
    with pytest.raises(RuntimeError):
        registry.register_current_model(model_dir, store)
    monkeypatch.undo()
    client = client_for(store)
    runs = client.search_runs([client.get_experiment_by_name(registry.REGISTRY_EXPERIMENT).experiment_id])
    assert [r.info.status for r in runs] == ["FAILED"] and registry._versions(client) == []
    assert registry.registry_status(model_dir, store)["state"] == "not_registered"


# ---- the independent check --------------------------------------------------------------------------------------------------

def test_before_anything_is_registered_the_status_says_so_and_creates_nothing(env):
    model_dir, store = env
    status = registry.registry_status(model_dir, store)
    assert (status["state"], status["ok"], status["versions"]) == ("not_registered", False, []) and "--register" in status["message"] and not store.exists()


def test_after_registering_the_folder_is_in_sync(env):
    model_dir, store = env
    registry.register_current_model(model_dir, store)
    status = registry.registry_status(model_dir, store)
    assert (status["state"], status["ok"], status["current_version"]) == ("in_sync", True, "1") and "registered version 1" in status["message"]
    assert status["model_sha256"] == status["versions"][0]["artifact_sha256"]


def test_a_model_swapped_together_with_its_manifest_is_noticed(env):
    """The loader's own check passes (file and manifest agree). Only the independent record can see the swap."""
    model_dir, store = env
    registry.register_current_model(model_dir, store)
    new_hash = swap_model(model_dir)
    manifest = json.loads((model_dir / "manifest.json").read_text(encoding="utf-8"))
    assert sha256_file(model_dir / "model.joblib") == manifest["artifact_sha256"] == new_hash  # the manifest check alone is satisfied
    status = registry.registry_status(model_dir, store)
    assert (status["state"], status["ok"]) == ("folder_changed_since_registration", False)
    assert "not registered" in status["message"] and "version 1" in status["message"]


def test_a_model_file_changed_without_its_manifest_is_noticed(env):
    model_dir, store = env
    registry.register_current_model(model_dir, store)
    (model_dir / "model.joblib").write_bytes((model_dir / "model.joblib").read_bytes() + b"x")
    status = registry.registry_status(model_dir, store)
    assert (status["state"], status["ok"]) == ("file_does_not_match_manifest", False)


def test_an_unreadable_model_folder_is_reported_not_raised(tmp_path):
    status = registry.registry_status(tmp_path / "missing", tmp_path / "store")
    assert (status["state"], status["ok"]) == ("file_does_not_match_manifest", False) and "could not be read" in status["message"]


def test_going_back_to_an_older_version_is_noticed_and_can_be_made_current(env, tmp_path):
    model_dir, store = env
    registry.register_current_model(model_dir, store)
    original = copy_model(tmp_path / "backup")
    swap_model(model_dir)
    registry.register_current_model(model_dir, store)            # version 2 is current
    shutil.rmtree(model_dir)
    shutil.copytree(original, model_dir)                         # the folder now holds version 1 again
    status = registry.registry_status(model_dir, store)
    assert (status["state"], status["ok"]) == ("folder_matches_older_version", False) and "version 1" in status["message"] and "version 2 is marked current" in status["message"]
    again = registry.register_current_model(model_dir, store)
    assert (again.version, again.created) == ("1", False) and registry.registry_status(model_dir, store)["ok"]
    assert len(registry._versions(client_for(store))) == 2


# ---- privacy, network, command line --------------------------------------------------------------------------------------------

def test_nothing_personal_is_stored_and_no_connection_is_attempted(env, monkeypatch):
    model_dir, store = env

    def refuse(*args, **kwargs):
        raise AssertionError("a network connection was attempted")

    monkeypatch.setenv("MLFLOW_TRACKING_URI", "http://evil.example:5000")
    monkeypatch.setattr(socket.socket, "connect", refuse)
    monkeypatch.setattr(socket, "create_connection", refuse)
    result = registry.register_current_model(model_dir, store)
    registry.registry_status(model_dir, store)
    client = client_for(store)
    run = client.get_run(result.run_id)
    version = client.get_model_version(registry.REGISTERED_NAME, "1")
    assert run.data.tags["mlflow.user"] == tracking.FIXED_USER and run.data.tags["mlflow.source.name"] == "ml.registry"
    everything = " | ".join([*run.data.tags.values(), *run.data.params.values(), *version.tags.values()])
    assert getpass.getuser() not in everything and str(ROOT) not in everything and str(ROOT).replace("\\", "/") not in everything


def test_the_command_line_registers_the_real_model_and_checks_it(tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(tracking, "DEFAULT_DIR", tmp_path / "store")
    assert registry.main(["x"]) == 1 and "No model has been registered yet" in capsys.readouterr().out
    assert registry.main(["x", "--register"]) == 0
    out = capsys.readouterr().out
    assert "Registered: version 1" in out and "<- current" in out and "registered version 1" in out
    assert registry.main(["x"]) == 0
    assert registry.main(["x", "--register"]) == 0 and "Already registered; made current: version 1" in capsys.readouterr().out


def test_the_command_line_refuses_a_bad_model_with_a_clear_message(tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(tracking, "DEFAULT_DIR", tmp_path / "store")

    def refuse(*args, **kwargs):
        raise ValueError("The model file does not match its manifest, so it will not be registered.")

    monkeypatch.setattr(registry, "register_current_model", refuse)
    assert registry.main(["x", "--register"]) == 1
    assert "NOT REGISTERED: The model file does not match its manifest" in capsys.readouterr().out


def test_importing_the_registry_does_not_import_mlflow():
    import subprocess

    code = "import sys, ml.registry; print('mlflow' in sys.modules)"
    out = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, env={"PYTHONPATH": str(ROOT), "SYSTEMROOT": __import__("os").environ.get("SYSTEMROOT", "")}, cwd=ROOT, timeout=120)
    assert out.stdout.strip().splitlines()[-1] == "False", out.stderr[-400:]
