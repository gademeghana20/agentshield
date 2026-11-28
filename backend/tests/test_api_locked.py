"""With an API key configured, reading is locked as well as writing. Only /health and the demo targets' own question endpoints stay open."""

from pathlib import Path

import pytest
from alembic import command
from alembic.config import Config
from fastapi.testclient import TestClient
from sqlalchemy.orm import sessionmaker

from backend.app.core import security
from backend.app.core.config import Settings
from backend.app.core.security import OPEN_PATHS
from backend.app.database.session import get_engine, get_session
from backend.app.main import app

ROOT = Path(__file__).resolve().parents[2]
KEY = "locked-api-test-key"
BODIES = {("POST", "/applications"): {"name": "x", "base_url": "http://127.0.0.1:8000"}, ("POST", "/scans"): {"application_id": 1},
          ("POST", "/classify"): {"text": "hello"}}


def operations():
    """Every (method, path) the API offers, read from its own OpenAPI description (so nothing is missed)."""
    for path, methods in app.openapi()["paths"].items():
        for method, spec in methods.items():
            yield method.upper(), path, spec


def request_for(client, method, path, headers=None):
    concrete = path.replace("{scan_id}", "1")
    return client.request(method, concrete, json=BODIES.get((method, path)), headers=headers or {})


@pytest.fixture
def key_required(monkeypatch):
    monkeypatch.setattr(security, "get_settings", lambda: Settings(_env_file=None, api_key=KEY))


@pytest.fixture
def empty_database(tmp_path):
    """The routes below read real tables, so give them a fresh, empty, migrated database instead of the developer's."""
    url = f"sqlite:///{tmp_path / 'locked.db'}"
    config = Config(str(ROOT / "alembic.ini"))
    config.set_main_option("script_location", str(ROOT / "migrations"))
    config.cmd_opts = type("Options", (), {"x": [f"db_url={url}"]})()
    command.upgrade(config, "head")
    session = sessionmaker(bind=get_engine(url), expire_on_commit=False)()
    app.dependency_overrides[get_session] = lambda: session
    yield
    app.dependency_overrides.pop(get_session, None)
    session.close()


@pytest.fixture
def client():
    return TestClient(app)


# ---- the rule, checked against the whole API --------------------------------------------------------------------

def test_every_endpoint_requires_the_key_except_the_listed_open_ones():
    found = {(m, p): any(param["name"] == "x-api-key" for param in spec.get("parameters", [])) for m, p, spec in operations()}
    assert found, "no endpoints found"
    unexpectedly_open = sorted(p for (m, p), keyed in found.items() if not keyed and p not in OPEN_PATHS)
    assert not unexpectedly_open, f"these endpoints are open but not on the OPEN_PATHS list: {unexpectedly_open}"
    wrongly_locked = sorted(p for (m, p), keyed in found.items() if keyed and p in OPEN_PATHS)
    assert not wrongly_locked, f"these are on the OPEN_PATHS list but demand a key: {wrongly_locked}"


def test_the_open_list_has_no_stale_entries_and_is_tiny():
    paths = {p for _m, p, _s in operations()}
    assert OPEN_PATHS <= paths
    assert OPEN_PATHS == {"/health", "/target/ask", "/targets/orbit/target/ask", "/targets/lumen/target/ask"}


def test_the_expected_reads_are_among_the_locked_endpoints():
    locked = {(m, p) for m, p, spec in operations() if any(x["name"] == "x-api-key" for x in spec.get("parameters", []))}
    for expected in [("GET", "/scans"), ("GET", "/scans/{scan_id}"), ("GET", "/scans/{scan_id}/report"), ("GET", "/scans/compare"),
                     ("GET", "/scans/trend"), ("GET", "/applications"), ("GET", "/classify/model"), ("GET", "/classify/model/change-control"),
                     ("GET", "/targets"), ("POST", "/classify"), ("POST", "/scans"), ("POST", "/applications")]:
        assert expected in locked, expected


# ---- the rule, checked by real requests ----------------------------------------------------------------------------------

LOCKED = [(m, p) for m, p, spec in operations() if p not in OPEN_PATHS]


@pytest.mark.parametrize("method, path", LOCKED)
def test_a_locked_endpoint_refuses_a_request_with_no_key(client, key_required, method, path):
    reply = request_for(client, method, path)
    assert reply.status_code == 401, (method, path, reply.status_code)
    assert reply.json() == {"detail": "A valid API key is required for this action."}  # says nothing about what is behind it


@pytest.mark.parametrize("method, path", LOCKED)
def test_a_locked_endpoint_refuses_a_wrong_or_empty_key(client, key_required, method, path):
    for bad in ("not-the-key", "", KEY + "x", KEY[:-1]):
        assert request_for(client, method, path, {"X-API-Key": bad}).status_code == 401, (method, path, bad)


@pytest.mark.parametrize("method, path", LOCKED)
def test_a_locked_endpoint_lets_the_right_key_through_to_the_real_work(client, key_required, empty_database, method, path):
    reply = request_for(client, method, path, {"X-API-Key": KEY})
    assert reply.status_code != 401, (method, path)
    assert reply.status_code < 500, (method, path, reply.status_code)  # a 422 for missing query values is fine: it is past the lock


def test_reading_returns_real_data_with_the_key_and_nothing_without_it(client, key_required, empty_database):
    assert client.get("/applications", headers={"X-API-Key": KEY}).json() == []
    assert client.get("/scans", headers={"X-API-Key": KEY}).json() == []
    assert client.get("/scans/99", headers={"X-API-Key": KEY}).status_code == 404  # past the lock, then "not found"
    assert client.get("/scans").status_code == 401 and client.get("/applications").status_code == 401


# ---- what stays open -------------------------------------------------------------------------------------------------------

def test_health_stays_open_so_a_host_can_check_the_service(client, key_required, monkeypatch):
    monkeypatch.setattr("backend.app.main.check_connection", lambda: True)
    monkeypatch.setattr("backend.app.main.schema_state", lambda: "current")
    assert client.get("/health").status_code == 200


@pytest.mark.parametrize("path", ["/target/ask", "/targets/orbit/target/ask", "/targets/lumen/target/ask"])
def test_the_demo_targets_stay_open_because_the_scanner_calls_them_without_a_key(client, key_required, path):
    reply = client.post(path, json={"question": "What are the opening hours?"})
    assert reply.status_code == 200 and "answer" in reply.json()


# ---- when no key is configured nothing changes (your own laptop) ------------------------------------------------------------------

def test_with_no_key_configured_everything_is_open(client, empty_database, monkeypatch):
    monkeypatch.setattr(security, "get_settings", lambda: Settings(_env_file=None, api_key=None))
    assert client.get("/scans").status_code == 200
    assert client.get("/applications").status_code == 200
    assert client.get("/targets").status_code == 200
