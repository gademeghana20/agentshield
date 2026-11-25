import json
import shutil
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from backend.app.main import app
from backend.app.services import change_control
from ml import registry, tracking
from ml.inference import MODEL_DIR
from ml.tests.test_regression import fake_result
from ml.tests.test_tracking import fake_results as fake_comparison

ROOT = Path(__file__).resolve().parents[2]


@pytest.fixture(autouse=True)
def _fresh_cache():
    change_control.clear_cache()
    yield
    change_control.clear_cache()


@pytest.fixture
def model_dir(tmp_path):
    target = tmp_path / "model"
    shutil.copytree(MODEL_DIR, target)
    return target


# ---- the latest regression check, read back from the store ------------------------------------------------------------------

def test_no_store_and_no_regression_runs_mean_none(tmp_path):
    assert tracking.latest_regression(tmp_path / "nothing") is None
    tracking.log_comparison(fake_comparison(), tmp_path)  # a store that has a comparison but no regression runs
    assert tracking.latest_regression(tmp_path) is None


def test_the_newest_finished_regression_run_is_returned(tmp_path):
    tracking.log_regression(fake_result("PASS"), tmp_path)
    newest = tracking.log_regression(fake_result("FAIL"), tmp_path)
    latest = tracking.latest_regression(tmp_path)
    assert latest["run_id"] == newest and latest["verdict"] == "FAIL" and latest["candidate"] == "lr_c10" and latest["reference"] == "lr_word_char"
    assert latest["macro_f1_difference"] == {"observed": 0.0, "low": 0.0, "high": 0.0} and latest["library_candidate_mistakes"] == 6 and latest["library_reference_mistakes"] == 3
    assert latest["start_time_ms"] > 0 and latest["git_uncommitted_changes"] in ("True", "False", "unknown")


def test_a_failed_recording_is_not_shown_as_the_latest_check(tmp_path):
    good = tracking.log_regression(fake_result("PASS"), tmp_path)
    broken = fake_result("FAIL")
    del broken["library"]  # recording this one fails part-way and is marked FAILED
    with pytest.raises(KeyError):
        tracking.log_regression(broken, tmp_path)
    assert tracking.latest_regression(tmp_path)["run_id"] == good


# ---- the service -------------------------------------------------------------------------------------------------------------------

def test_before_anything_is_recorded_it_says_so_and_creates_nothing(model_dir, tmp_path):
    result = change_control.get_change_control(model_dir, tmp_path / "store")
    assert result["registry"]["state"] == "not_registered" and result["registry"]["ok"] is False and result["registry"]["versions"] == []
    assert result["latest_regression"] is None and not (tmp_path / "store").exists()
    assert any("Monitoring of live traffic is not built" in n for n in result["notes"]) and any("not a lock" in n for n in result["notes"])


def test_a_registered_model_and_a_regression_check_are_reported_with_short_hashes(model_dir, tmp_path):
    store = tmp_path / "store"
    registry.register_current_model(model_dir, store)
    tracking.log_regression(fake_result("WARN"), store)
    result = change_control.get_change_control(model_dir, store)
    reg = result["registry"]
    manifest = json.loads((model_dir / "manifest.json").read_text(encoding="utf-8"))
    assert (reg["state"], reg["ok"], reg["current_version"], reg["model_file"]) == ("in_sync", True, "1", manifest["artifact_sha256"][:8])
    version = reg["versions"][0]
    assert version["model_file"] == manifest["artifact_sha256"][:8] and version["data"] == manifest["dataset_sha256"][:8] and version["current"] and version["chosen_candidate"] == "lr_word_char"
    latest = result["latest_regression"]
    assert latest["verdict"] == "WARN" and latest["candidate"] == "lr_c10" and len(latest["time"]) == 16 and latest["library_candidate_mistakes"] == 4
    assert manifest["artifact_sha256"] not in json.dumps(result) and manifest["dataset_sha256"] not in json.dumps(result)


def test_a_swapped_model_is_reported_as_an_error_state(model_dir, tmp_path):
    from ml.tests.test_registry import swap_model

    store = tmp_path / "store"
    registry.register_current_model(model_dir, store)
    swap_model(model_dir)
    reg = change_control.get_change_control(model_dir, store)["registry"]
    assert reg["state"] == "folder_changed_since_registration" and reg["ok"] is False and "not registered" in reg["message"]


def test_a_broken_registry_or_store_never_raises(model_dir, tmp_path, monkeypatch, caplog):
    def broken(*args, **kwargs):
        raise RuntimeError("db is locked")

    monkeypatch.setattr(registry, "registry_status", broken)
    monkeypatch.setattr(tracking, "latest_regression", broken)
    result = change_control.get_change_control(model_dir, tmp_path / "store")
    assert result["registry"]["state"] == "unavailable" and result["registry"]["ok"] is False and result["latest_regression"] is None
    assert "db is locked" not in json.dumps(result) and "db is locked" not in caplog.text


def test_the_answer_is_kept_briefly_and_then_refreshed(model_dir, tmp_path, monkeypatch):
    calls = []
    real = registry.registry_status
    monkeypatch.setattr(registry, "registry_status", lambda *a, **k: calls.append(1) or real(*a, **k))
    clock = [1000.0]
    monkeypatch.setattr(change_control.time, "monotonic", lambda: clock[0])
    change_control.get_change_control(model_dir, tmp_path / "s")
    change_control.get_change_control(model_dir, tmp_path / "s")
    assert len(calls) == 1
    clock[0] += change_control.CACHE_SECONDS + 1
    change_control.get_change_control(model_dir, tmp_path / "s")
    assert len(calls) == 2


def test_importing_the_service_and_the_api_does_not_import_mlflow():
    import os
    import subprocess
    import sys

    code = "import sys, backend.app.main; print('mlflow' in sys.modules)"
    out = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, env={**os.environ, "PYTHONPATH": str(ROOT)}, cwd=ROOT, timeout=180)
    assert out.stdout.strip().splitlines()[-1] == "False", out.stderr[-400:]


# ---- the API ---------------------------------------------------------------------------------------------------------------------------

def test_the_endpoint_returns_the_report_in_the_documented_shape(tmp_path, monkeypatch):
    store = tmp_path / "store"
    registry.register_current_model(MODEL_DIR, store)
    tracking.log_regression(fake_result("FAIL"), store)
    monkeypatch.setattr(tracking, "DEFAULT_DIR", store)
    response = TestClient(app).get("/classify/model/change-control")
    assert response.status_code == 200
    data = response.json()
    assert set(data) == {"registry", "latest_regression", "notes"} and data["registry"]["state"] == "in_sync" and data["registry"]["ok"] is True
    assert data["latest_regression"]["verdict"] == "FAIL" and set(data["latest_regression"]["macro_f1_difference"]) == {"observed", "low", "high"}
    assert data["registry"]["versions"][0]["current"] is True


def test_the_endpoint_works_without_any_registry_and_the_model_route_still_works(tmp_path, monkeypatch):
    monkeypatch.setattr(tracking, "DEFAULT_DIR", tmp_path / "empty")
    client = TestClient(app)
    data = client.get("/classify/model/change-control").json()
    assert data["registry"]["state"] == "not_registered" and data["latest_regression"] is None
    assert client.get("/classify/model").status_code == 200
