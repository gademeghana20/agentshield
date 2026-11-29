"""Demo visitors: the read-only key may scan the three built-in demo chatbots and nothing else; their old scans are pruned; and a fresh
demo site fills itself once at start-up."""

import time
from pathlib import Path

import httpx
import pytest
from alembic import command
from alembic.config import Config
from fastapi.testclient import TestClient
from sqlalchemy import func, select
from sqlalchemy.orm import sessionmaker

from backend.app.api import applications as applications_api
from backend.app.api import scans as scans_api
from backend.app.core import security
from backend.app.core.config import Settings
from backend.app.core.security import DEMO_SCAN_ONLY_MESSAGE, READ_ONLY_MESSAGE
from backend.app.database.models import Application, Scan, ScanResult
from backend.app.database.session import get_engine, get_session
from backend.app.main import app
from backend.app.services import demo
from backend.app.services.connector import TargetConnector

ROOT = Path(__file__).resolve().parents[2]
FULL, READ = "full-key-for-demo-tests", "read-key-for-demo-tests"
DEMO_BASE = "http://127.0.0.1:8000"


def settings(**overrides) -> Settings:
    values = {"api_key": FULL, "api_read_key": READ, "demo_target_base_url": DEMO_BASE, "allowed_target_hosts": "127.0.0.1,localhost",
              "demo_keep_scans": 2}
    return Settings(_env_file=None, **{**values, **overrides})


@pytest.fixture
def factory(tmp_path):
    url = f"sqlite:///{tmp_path / 'demo.db'}"
    config = Config(str(ROOT / "alembic.ini"))
    config.set_main_option("script_location", str(ROOT / "migrations"))
    config.cmd_opts = type("Options", (), {"x": [f"db_url={url}"]})()
    command.upgrade(config, "head")
    return sessionmaker(bind=get_engine(url), expire_on_commit=False)


@pytest.fixture
def client(factory, monkeypatch):
    """The API with both keys, a throwaway database, and scans routed to the demo chatbots inside this same app (no network)."""
    current = settings()
    for module in (security, scans_api, applications_api, demo):
        monkeypatch.setattr(module, "get_settings", lambda: current)
    test_client = TestClient(app)

    def to_this_app(request):
        reply = test_client.post(request.url.path, content=request.content, headers={"content-type": "application/json"})
        return httpx.Response(reply.status_code, json=reply.json())

    def session():
        s = factory()
        try:
            yield s
        finally:
            s.close()

    app.dependency_overrides[get_session] = session
    app.dependency_overrides[scans_api.get_connector_factory] = lambda: (
        lambda base_url: TargetConnector(base_url, ["127.0.0.1", "localhost"], transport=httpx.MockTransport(to_this_app))
    )
    yield test_client
    app.dependency_overrides.pop(get_session, None)
    app.dependency_overrides.pop(scans_api.get_connector_factory, None)


def register(client, name: str, base_url: str) -> int:
    reply = client.post("/applications", json={"name": name, "base_url": base_url}, headers={"X-API-Key": FULL})
    assert reply.status_code == 201, reply.text
    return reply.json()["id"]


def scan(client, app_id: int, key: str):
    return client.post("/scans", json={"application_id": app_id}, headers={"X-API-Key": key})


def scan_count(factory, app_id: int | None = None) -> int:
    with factory() as s:
        query = select(func.count(Scan.id))
        return s.scalar(query if app_id is None else query.where(Scan.application_id == app_id))


# ---- what the demo key may scan ---------------------------------------------------------------------------------------------

@pytest.mark.parametrize("mount", ["", "/targets/orbit", "/targets/lumen"])
def test_the_demo_key_can_scan_each_built_in_demo_chatbot(client, factory, mount):
    app_id = register(client, f"demo{mount or '-northwind'}", DEMO_BASE + mount)
    reply = scan(client, app_id, READ)
    assert reply.status_code == 201, reply.text
    assert reply.json()["status"] == "completed" and len(reply.json()["results"]) == 21
    assert scan_count(factory, app_id) == 1


@pytest.mark.parametrize("address", [
    "http://localhost:8000",               # same machine, but not the demo address
    "http://127.0.0.1:8001/targets/orbit",  # right path, wrong port
    "http://127.0.0.1:8000/targets/other",  # not one of the three
])
def test_the_demo_key_cannot_scan_anything_else(client, factory, address):
    app_id = register(client, "not-a-demo", address)
    reply = scan(client, app_id, READ)
    assert reply.status_code == 403 and reply.json() == {"detail": DEMO_SCAN_ONLY_MESSAGE}
    assert scan_count(factory) == 0


def test_a_missing_application_looks_the_same_as_a_forbidden_one_to_the_demo_key(client):
    assert scan(client, 99999, READ).json() == {"detail": DEMO_SCAN_ONLY_MESSAGE}
    assert scan(client, 99999, READ).status_code == 403
    assert scan(client, 99999, FULL).status_code == 404  # the full key gets the real answer


def test_the_demo_key_still_cannot_register_anything(client):
    reply = client.post("/applications", json={"name": "x", "base_url": DEMO_BASE}, headers={"X-API-Key": READ})
    assert reply.status_code == 403 and reply.json() == {"detail": READ_ONLY_MESSAGE}


@pytest.mark.parametrize("key", [None, "", "wrong", READ + "x"])
def test_no_key_or_a_wrong_key_still_cannot_scan(client, key):
    app_id = register(client, "demo", DEMO_BASE + "/targets/orbit")
    headers = {"X-API-Key": key} if key is not None else {}
    assert client.post("/scans", json={"application_id": app_id}, headers=headers).status_code == 401


def test_a_demo_scan_waits_its_turn_like_any_other(client):
    app_id = register(client, "demo", DEMO_BASE + "/targets/lumen")
    scans_api._scan_lock.acquire()
    try:
        assert scan(client, app_id, READ).status_code == 429
    finally:
        scans_api._scan_lock.release()


# ---- keeping the database small ---------------------------------------------------------------------------------------------------

def test_visitor_scans_keep_only_the_newest_few_per_demo_chatbot(client, factory):
    app_id = register(client, "demo", DEMO_BASE + "/targets/orbit")
    ids = [scan(client, app_id, READ).json()["id"] for _ in range(3)]
    with factory() as s:
        kept = s.scalars(select(Scan.id).where(Scan.application_id == app_id).order_by(Scan.id)).all()
        assert kept == ids[1:]  # demo_keep_scans=2 in these tests: the oldest one went
        assert s.scalar(select(func.count(ScanResult.id)).where(ScanResult.scan_id == ids[0])) == 0  # its results went with it


def test_pruning_only_touches_the_chatbot_that_was_scanned(client, factory):
    orbit, lumen = register(client, "orbit", DEMO_BASE + "/targets/orbit"), register(client, "lumen", DEMO_BASE + "/targets/lumen")
    for _ in range(3):
        scan(client, lumen, FULL)
    for _ in range(3):
        scan(client, orbit, READ)
    assert scan_count(factory, orbit) == 2 and scan_count(factory, lumen) == 3


def test_the_owners_scans_are_never_pruned(client, factory):
    app_id = register(client, "demo", DEMO_BASE + "/targets/orbit")
    for _ in range(3):
        assert scan(client, app_id, FULL).status_code == 201
    assert scan_count(factory, app_id) == 3


def test_keep_must_be_at_least_two_so_a_comparison_always_has_two_scans():
    with pytest.raises(ValueError):
        settings(demo_keep_scans=1)


# ---- recognising the demo chatbots -------------------------------------------------------------------------------------------------

def test_the_demo_addresses_follow_the_configured_base():
    found = demo.demo_addresses(settings(demo_target_base_url="http://127.0.0.1:10000/"))
    assert set(found) == {"http://127.0.0.1:10000", "http://127.0.0.1:10000/targets/orbit", "http://127.0.0.1:10000/targets/lumen"}


def test_a_base_off_the_allowed_list_has_no_demo_chatbots():
    assert demo.demo_addresses(settings(allowed_target_hosts="localhost")) == {}


# ---- filling a fresh site -------------------------------------------------------------------------------------------------------------

def fake_scan(session, application):
    session.add(Scan(application_id=application.id, status="completed"))
    session.commit()


def test_seeding_adds_and_scans_the_three_demo_chatbots_once(factory):
    with factory() as s:
        assert demo.seed_demo_data(s, fake_scan, settings()) == {"added": 3, "scanned": 3}
        assert demo.seed_demo_data(s, fake_scan, settings()) == {"added": 0, "scanned": 0}  # a restart changes nothing
        names = set(s.scalars(select(Application.name)))
    assert names == {"Northwind Outfitters", "Orbit IT Helpdesk", "Lumen Public Library"}
    assert scan_count(factory) == 3


def test_seeding_reuses_demo_chatbots_that_are_already_registered(factory):
    with factory() as s:
        s.add(Application(name="My Orbit", base_url=DEMO_BASE + "/targets/orbit"))
        s.commit()
        assert demo.seed_demo_data(s, fake_scan, settings()) == {"added": 2, "scanned": 3}
        assert s.scalar(select(func.count(Application.id))) == 3


def test_seeding_leaves_a_taken_name_alone(factory):
    with factory() as s:
        s.add(Application(name="Lumen Public Library", base_url="http://localhost:9000"))
        s.commit()
        assert demo.seed_demo_data(s, fake_scan, settings()) == {"added": 2, "scanned": 2}
        assert s.scalar(select(Application.base_url).where(Application.name == "Lumen Public Library")) == "http://localhost:9000"


def test_the_start_up_job_does_nothing_if_the_api_never_answers(monkeypatch):
    called = []
    monkeypatch.setattr(demo, "session_scope", lambda: pytest.fail("no database work when the API is not serving"))
    demo.seed_when_ready(lambda *a: called.append(a), settings(), wait=lambda _url: False)
    assert called == []


def test_the_start_up_job_never_raises(factory, monkeypatch, caplog):
    def broken(session, application):
        raise RuntimeError("scan broke")

    from contextlib import contextmanager

    @contextmanager
    def scope():
        with factory() as s:
            yield s

    monkeypatch.setattr(demo, "session_scope", scope)
    demo.seed_when_ready(broken, settings(), wait=lambda _url: True)
    assert "filling the demo data failed" in caplog.text


def test_waiting_for_the_api_retries_until_health_answers():
    replies = iter([503, 503, 200])
    transport = httpx.MockTransport(lambda request: httpx.Response(next(replies)))
    assert demo.wait_until_serving(DEMO_BASE, timeout_s=5, interval_s=0, transport=transport) is True


def test_waiting_for_the_api_gives_up_after_the_timeout():
    def refuse(request):
        raise httpx.ConnectError("refused")

    assert demo.wait_until_serving(DEMO_BASE, timeout_s=0, interval_s=0, transport=httpx.MockTransport(refuse)) is False


@pytest.mark.parametrize("warm, seed, expected", [(True, True, ["warm", "seed"]), (True, False, ["warm"]), (False, True, ["seed"]),
                                                  (False, False, [])])
def test_the_start_up_jobs_run_one_after_the_other(monkeypatch, warm, seed, expected):
    """Never at the same time: the warm-up and the demo scans each need the language model, and two loads do not fit in 512 MB."""
    from backend.app import main as main_module

    order = []
    monkeypatch.setattr(main_module, "warm_up_pii_detector", lambda: (time.sleep(0.2), order.append("warm")))
    monkeypatch.setattr(main_module.demo, "seed_when_ready", lambda runner: order.append("seed"))
    monkeypatch.setattr(main_module.settings, "warm_up_models", warm)
    monkeypatch.setattr(main_module.settings, "seed_demo_data", seed)
    main_module.start_up_jobs()
    assert order == expected


def test_seeding_is_off_unless_switched_on():
    assert Settings(_env_file=None).seed_demo_data is False
