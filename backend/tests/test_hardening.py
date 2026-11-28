"""Task 40: the optional API key, the production start-up guard, hidden docs and the database-version check."""

import subprocess
import sys
from pathlib import Path

import pytest
from alembic import command
from alembic.config import Config
from fastapi.testclient import TestClient
from sqlalchemy.exc import OperationalError

from backend.app.core import security
from backend.app.core.config import Settings
from backend.app.database.session import get_session, schema_state
from backend.app.main import app

ROOT = Path(__file__).resolve().parents[2]


def make_settings(**values) -> Settings:
    return Settings(_env_file=None, **values)  # ignore any real .env on this machine


@pytest.fixture
def key_required(monkeypatch):
    monkeypatch.setattr(security, "get_settings", lambda: make_settings(api_key="s3cret-key"))


@pytest.fixture
def client():
    return TestClient(app)


# ---- settings ------------------------------------------------------------------

def test_development_needs_no_key():
    make_settings(environment="development").check_production_ready()


def test_production_without_a_key_is_refused():
    with pytest.raises(RuntimeError, match="API_KEY"):
        make_settings(environment="production").check_production_ready()


def test_production_with_a_blank_key_is_refused():
    with pytest.raises(RuntimeError):
        make_settings(environment="production", api_key="   ").check_production_ready()


def test_production_with_a_key_is_allowed_and_case_does_not_matter():
    settings = make_settings(environment="Production", api_key="abc")
    settings.check_production_ready()
    assert settings.is_production


def test_the_key_is_never_printed():
    settings = make_settings(api_key="s3cret-key")
    assert "s3cret-key" not in repr(settings)
    assert "s3cret-key" not in str(settings.model_dump())


# ---- the key check on the actions that change things ----------------------------

def test_registering_is_open_when_no_key_is_configured(client):
    # past the key check: the address is not on the allowed list, so the answer is 422, not 401
    reply = client.post("/applications", json={"name": "x", "base_url": "http://example.com"})
    assert reply.status_code == 422


def test_registering_without_the_key_is_refused(client, key_required):
    reply = client.post("/applications", json={"name": "x", "base_url": "http://example.com"})
    assert reply.status_code == 401
    assert "API key" in reply.json()["detail"]


def test_registering_with_a_wrong_key_is_refused(client, key_required):
    reply = client.post("/applications", json={"name": "x", "base_url": "http://example.com"}, headers={"X-API-Key": "nope"})
    assert reply.status_code == 401


def test_registering_with_the_right_key_gets_past_the_check(client, key_required):
    reply = client.post("/applications", json={"name": "x", "base_url": "http://example.com"}, headers={"X-API-Key": "s3cret-key"})
    assert reply.status_code == 422  # reached the normal address check


def test_running_a_scan_needs_the_key(client, key_required):
    assert client.post("/scans", json={"application_id": 1}).status_code == 401
    assert client.post("/scans", json={"application_id": 1}, headers={"X-API-Key": "wrong"}).status_code == 401


def test_reading_is_locked_too_but_health_stays_open(client, key_required):
    # Task 40 first protected only the actions that change things; reading is locked as well now (see test_api_locked.py for the full list)
    assert client.get("/classify/model").status_code == 401
    assert client.get("/scans").status_code == 401
    assert client.get("/health").status_code != 401


def test_a_key_of_a_different_length_is_refused(client, key_required):
    assert client.post("/scans", json={"application_id": 1}, headers={"X-API-Key": "s3cret-key-and-more"}).status_code == 401
    assert client.post("/scans", json={"application_id": 1}, headers={"X-API-Key": ""}).status_code == 401


# ---- production start-up and hidden documentation ---------------------------------

def run_import(env: dict) -> subprocess.CompletedProcess:
    code = (
        "from backend.app.main import app; "
        "print('docs', app.docs_url, app.redoc_url, app.openapi_url)"
    )
    import os

    clean = {k: v for k, v in os.environ.items() if k not in ("ENVIRONMENT", "API_KEY")}
    return subprocess.run([sys.executable, "-c", code], cwd=ROOT, env={**clean, **env}, capture_output=True, text=True, timeout=120)


def test_production_without_a_key_does_not_start():
    done = run_import({"ENVIRONMENT": "production"})
    assert done.returncode != 0
    assert "API_KEY" in done.stderr


def test_production_with_a_key_starts_with_the_documentation_pages_off():
    done = run_import({"ENVIRONMENT": "production", "API_KEY": "a-key"})
    assert done.returncode == 0, done.stderr
    assert "docs None None None" in done.stdout


def test_development_keeps_the_documentation_pages():
    done = run_import({"ENVIRONMENT": "development"})
    assert done.returncode == 0, done.stderr
    assert "docs /docs /redoc /openapi.json" in done.stdout


# ---- the database-version check --------------------------------------------------

def migrate(url: str, target: str, direction: str = "upgrade") -> None:
    cfg = Config(str(ROOT / "alembic.ini"))
    cfg.set_main_option("script_location", str(ROOT / "migrations"))
    cfg.cmd_opts = type("Options", (), {"x": [f"db_url={url}"]})()
    getattr(command, direction)(cfg, target)


def test_schema_state_current_outdated_and_empty(tmp_path):
    url = f"sqlite:///{tmp_path / 'check.db'}"
    assert schema_state(url) == "outdated"  # an empty database: nothing has been applied
    migrate(url, "head")
    assert schema_state(url) == "current"
    migrate(url, "-1", "downgrade")
    assert schema_state(url) == "outdated"  # one step behind, exactly the state that gave a bare 500 earlier


def test_health_reports_an_out_of_date_database(client, monkeypatch):
    monkeypatch.setattr("backend.app.main.check_connection", lambda: True)
    monkeypatch.setattr("backend.app.main.schema_state", lambda: "outdated")
    reply = client.get("/health")
    assert reply.status_code == 503
    assert reply.json()["schema"] == "outdated"
    assert reply.json()["status"] == "degraded"


def test_health_when_the_database_is_down_does_not_check_the_layout(client, monkeypatch):
    monkeypatch.setattr("backend.app.main.check_connection", lambda: False)
    monkeypatch.setattr("backend.app.main.schema_state", lambda: pytest.fail("should not be called"))
    reply = client.get("/health")
    assert reply.status_code == 503
    assert reply.json()["database"] == "down"


def test_a_database_error_becomes_a_clear_503_without_details(monkeypatch):
    class Broken:
        def scalars(self, *_args, **_kwargs):
            raise OperationalError("SELECT secret_column", {}, Exception("no such column: scans.secret_column"))

    app.dependency_overrides[get_session] = lambda: Broken()
    try:
        reply = TestClient(app).get("/applications")
    finally:
        app.dependency_overrides.pop(get_session, None)
    assert reply.status_code == 503
    assert "not ready" in reply.json()["detail"]
    assert "secret_column" not in reply.text  # the database details stay in the log
