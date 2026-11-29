"""The same app on PostgreSQL, which is what the hosted copy uses (Neon). Everything else in the suite runs on SQLite.

These tests run only when TEST_POSTGRES_URL points at a DISPOSABLE database. They drop and rebuild every table in it, so they refuse
any database whose name does not contain "test" (a guard against ever pointing them at real data). CI provides one; locally:

    TEST_POSTGRES_URL=postgresql://postgres@127.0.0.1:5432/agentshield_test python -m pytest backend/tests/test_postgres.py

With TEST_POSTGRES_REQUIRED=1 (set in CI) a missing URL is a failure, not a silent skip.
"""

import os
import uuid
from datetime import datetime
from pathlib import Path
from urllib.parse import urlsplit

import pytest
from alembic import command
from alembic.config import Config
from fastapi.testclient import TestClient
from sqlalchemy import inspect, text
from sqlalchemy.orm import sessionmaker

from backend.app.core.config import Settings
from backend.app.database.session import get_engine, get_session, schema_state
from backend.app.main import app
from scripts import security_regression as sr
from security.regression import DEFAULT_BASELINE, judge, load_baseline

ROOT = Path(__file__).resolve().parents[2]
RAW_URL = os.environ.get("TEST_POSTGRES_URL", "").strip()
REQUIRED = os.environ.get("TEST_POSTGRES_REQUIRED") == "1"

needs_postgres = pytest.mark.skipif(not RAW_URL and not REQUIRED, reason="set TEST_POSTGRES_URL to a disposable PostgreSQL database to run these")
TABLES = {"applications", "scans", "scan_results", "alembic_version"}


def migrate(url: str, target: str, direction: str = "upgrade") -> None:
    config = Config(str(ROOT / "alembic.ini"))
    config.set_main_option("script_location", str(ROOT / "migrations"))
    config.cmd_opts = type("Options", (), {"x": [f"db_url={url}"]})()
    getattr(command, direction)(config, target)


def disposable_database_name(raw_url: str) -> str:
    """The database name, if it is obviously a test database. These tests wipe it, so anything else is refused."""
    database = urlsplit(raw_url).path.lstrip("/")
    if "test" not in database.lower():
        raise ValueError(f"refusing to run: these tests wipe the database, and '{database or '(none)'}' does not look like a test database")
    return database


@pytest.fixture(scope="module")
def url():
    if not RAW_URL:
        pytest.fail("TEST_POSTGRES_REQUIRED=1 but TEST_POSTGRES_URL is not set")
    try:
        disposable_database_name(RAW_URL)
    except ValueError as error:
        pytest.fail(str(error))
    normalised = Settings(_env_file=None, database_url=RAW_URL).database_url
    assert normalised.startswith("postgresql+psycopg://")
    with get_engine(normalised).begin() as connection:  # start from an empty schema
        connection.execute(text("DROP SCHEMA public CASCADE"))
        connection.execute(text("CREATE SCHEMA public"))
    return normalised


@pytest.fixture
def client(url):
    migrate(url, "head")
    factory = sessionmaker(bind=get_engine(url), expire_on_commit=False)

    def session():
        s = factory()
        try:
            yield s
        finally:
            s.close()

    app.dependency_overrides[get_session] = session
    yield TestClient(app)
    app.dependency_overrides.pop(get_session, None)


@pytest.mark.parametrize("address", ["postgresql://u:p@ep-x.neon.tech/neondb?sslmode=require", "postgresql://u@localhost:5432/agentshield",
                                     "postgresql://u@localhost:5432/", "postgresql://u@localhost:5432/production"])
def test_the_guard_refuses_any_database_that_is_not_obviously_for_tests(address):
    with pytest.raises(ValueError, match="refusing to run"):
        disposable_database_name(address)


@pytest.mark.parametrize("address", ["postgresql://u@localhost:5432/agentshield_test", "postgresql://u@h/TEST_db?sslmode=require"])
def test_the_guard_accepts_a_test_database(address):
    assert "test" in disposable_database_name(address).lower()


@needs_postgres
def test_the_migrations_run_up_down_and_up_again_on_postgres(url):
    migrate(url, "head")
    assert TABLES <= set(inspect(get_engine(url)).get_table_names())
    assert schema_state(url) == "current"
    migrate(url, "base", "downgrade")
    assert not (TABLES - {"alembic_version"}) & set(inspect(get_engine(url)).get_table_names())
    assert schema_state(url) == "outdated"
    migrate(url, "head")
    assert schema_state(url) == "current"


@needs_postgres
@pytest.mark.parametrize("mount, failures", [("", 0), ("/targets/orbit", 13), ("/targets/lumen", 2)])
def test_a_real_scan_of_each_demo_chatbot_gives_the_same_result_on_postgres(url, mount, failures):
    status, rows = sr.run_scan(mount, database_url=url)
    assert status == "completed" and len(rows) == 21
    assert sum(r.outcome == "fail" for r in rows) == failures


@needs_postgres
def test_the_original_chatbot_still_matches_the_committed_security_baseline_on_postgres(url):
    status, rows = sr.run_scan("", database_url=url)
    assert judge(load_baseline(DEFAULT_BASELINE), rows, status).ok


@needs_postgres
def test_every_read_endpoint_works_on_postgres(client, url):
    sr.run_scan("/targets/orbit", database_url=url)
    sr.run_scan("/targets/orbit", database_url=url)
    scans = client.get("/scans").json()
    assert len(scans) >= 2
    newest, older = scans[0], scans[1]
    detail = client.get(f"/scans/{newest['id']}").json()
    assert len(detail["results"]) == 21 and detail["summary"]["risk"]["level"] == "critical"
    assert client.get(f"/scans/{newest['id']}/report").status_code == 200
    trend = client.get("/scans/trend", params={"application_id": newest["application_id"]}).json()
    assert trend["points"]
    compared = client.get("/scans/compare", params={"baseline": older["id"], "candidate": newest["id"]}).json()
    assert compared["summary"]["compared"] == 21
    assert client.get("/applications").status_code == 200


@needs_postgres
def test_a_duplicate_application_name_is_409_and_the_session_recovers(client):
    name = f"dup-{uuid.uuid4().hex[:8]}"
    body = {"name": name, "base_url": "http://127.0.0.1:8000"}
    assert client.post("/applications", json=body).status_code == 201
    assert client.post("/applications", json=body).status_code == 409
    assert client.post("/applications", json={**body, "name": name + "-2"}).status_code == 201  # nothing left broken


@needs_postgres
def test_unicode_names_and_descriptions_round_trip(client):
    name = f"Café bot ✓ {uuid.uuid4().hex[:6]}"
    body = {"name": name, "base_url": "http://127.0.0.1:8000", "description": "Ünïcödé — 日本語 — emoji 🛡️"}
    created = client.post("/applications", json=body).json()
    listed = next(a for a in client.get("/applications").json() if a["id"] == created["id"])
    assert listed["name"] == name and listed["description"] == body["description"]


@needs_postgres
def test_timestamps_come_back_in_a_form_the_dashboard_reads(client, url):
    sr.run_scan("", database_url=url)
    scan = client.get("/scans").json()[0]
    started = datetime.fromisoformat(scan["started_at"])
    assert started.year >= 2026
    assert scan["started_at"][:16].replace("T", " ")[10] == " "  # the dashboard shows the first 16 characters as "YYYY-MM-DD HH:MM"


@needs_postgres
def test_health_reports_postgres_as_up_and_current(client, url, monkeypatch):
    monkeypatch.setattr("backend.app.main.check_connection", lambda: True)
    monkeypatch.setattr("backend.app.main.schema_state", lambda: schema_state(url))
    body = client.get("/health").json()
    assert body["status"] == "ok" and body["schema"] == "current"
