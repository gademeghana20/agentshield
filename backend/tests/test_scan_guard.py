"""One scan at a time: a second scan is refused with 429 while one runs, the lock is always released, and nothing else is blocked."""

import threading
from pathlib import Path

import pytest
from alembic import command
from alembic.config import Config
from fastapi.testclient import TestClient
from sqlalchemy.orm import sessionmaker

from backend.app.api import scans as scans_api
from backend.app.database.session import get_engine, get_session
from backend.app.main import app
from scripts import security_regression as sr

ROOT = Path(__file__).resolve().parents[2]


@pytest.fixture
def client():
    return TestClient(app)


@pytest.fixture
def database(tmp_path):
    """A fresh, migrated database for the API, so these tests never touch the developer's own."""
    url = f"sqlite:///{tmp_path / 'guard.db'}"
    config = Config(str(ROOT / "alembic.ini"))
    config.set_main_option("script_location", str(ROOT / "migrations"))
    config.cmd_opts = type("Options", (), {"x": [f"db_url={url}"]})()
    command.upgrade(config, "head")
    # one session per request, as in production (the race test makes two requests at once)
    factory = sessionmaker(bind=get_engine(url), expire_on_commit=False)

    def session():
        s = factory()
        try:
            yield s
        finally:
            s.close()

    app.dependency_overrides[get_session] = session
    yield
    app.dependency_overrides.pop(get_session, None)


@pytest.fixture(autouse=True)
def lock_is_free_before_and_after():
    assert not scans_api._scan_lock.locked()
    yield
    if scans_api._scan_lock.locked():  # never leave it held for the next test
        scans_api._scan_lock.release()
        pytest.fail("a test left the scan lock held")


def registered_application(client) -> int:
    """A real application to scan (the lock check comes after the application is found)."""
    import uuid

    body = {"name": f"guard-{uuid.uuid4().hex[:8]}", "base_url": "http://127.0.0.1:8000"}
    return client.post("/applications", json=body).json()["id"]


def test_a_second_scan_while_one_runs_is_refused_with_429_and_a_retry_hint(client, database):
    app_id = registered_application(client)
    scans_api._scan_lock.acquire()  # as if another scan were running
    try:
        reply = client.post("/scans", json={"application_id": app_id})
    finally:
        scans_api._scan_lock.release()
    assert reply.status_code == 429
    assert reply.json() == {"detail": scans_api.SCAN_BUSY_MESSAGE}
    assert reply.headers["Retry-After"] == "30"


def test_a_missing_application_is_still_404_even_while_a_scan_runs(client, database):
    scans_api._scan_lock.acquire()
    try:
        assert client.post("/scans", json={"application_id": 99999}).status_code == 404
    finally:
        scans_api._scan_lock.release()


def test_a_scan_that_fails_still_releases_the_lock(client, database, monkeypatch):
    app_id = registered_application(client)

    def broken(*args, **kwargs):
        raise RuntimeError("the scan broke")

    monkeypatch.setattr(scans_api, "run_scan", broken)
    with pytest.raises(RuntimeError):
        client.post("/scans", json={"application_id": app_id})
    assert not scans_api._scan_lock.locked()


def test_two_scans_started_together_one_runs_and_one_is_refused(client, database, monkeypatch):
    """A real race: the first scan is held inside run_scan while the second request arrives."""
    app_id = registered_application(client)
    inside, finish = threading.Event(), threading.Event()

    def slow_scan(*args, **kwargs):
        inside.set()
        finish.wait(timeout=30)
        raise RuntimeError("stop here; the point is what happened to the second request")

    monkeypatch.setattr(scans_api, "run_scan", slow_scan)
    first: dict = {}

    def run_first():
        try:
            client.post("/scans", json={"application_id": app_id})
        except RuntimeError as error:
            first["error"] = str(error)

    worker = threading.Thread(target=run_first)
    worker.start()
    assert inside.wait(timeout=30)
    second = client.post("/scans", json={"application_id": app_id})
    finish.set()
    worker.join(timeout=30)
    assert second.status_code == 429
    assert first["error"].startswith("stop here")
    assert not scans_api._scan_lock.locked()


def test_the_rest_of_the_api_keeps_answering_while_a_scan_runs(client):
    scans_api._scan_lock.acquire()
    try:
        assert client.post("/target/ask", json={"question": "How long does express shipping take?"}).status_code == 200
        assert client.post("/targets/orbit/target/ask", json={"question": "hello"}).status_code == 200
        assert client.get("/classify/model").status_code == 200
    finally:
        scans_api._scan_lock.release()


def test_scans_one_after_another_all_run(monkeypatch):
    """The guard refuses only overlap: back-to-back real scans of all three demo chatbots complete."""
    for mount in ("", "/targets/orbit", "/targets/lumen"):
        status, rows = sr.run_scan(mount)
        assert status == "completed" and len(rows) == 21
