import logging
import threading
from pathlib import Path

import httpx
import pytest
from alembic import command
from alembic.config import Config
from fastapi.testclient import TestClient
from sqlalchemy import inspect, select, text
from sqlalchemy.orm import sessionmaker

from backend.app import main as main_module
from backend.app.api import scans as scans_api
from backend.app.database.models import Application, ScanResult
from backend.app.database.session import get_engine, get_session
from backend.app.main import app
from backend.app.services import pii as pii_service
from backend.app.services.connector import TargetConnector
from backend.app.services.scan_runner import run_scan, summarize
from security.pii.detector import PIIDetector
from security.rules.checker import SecurityChecker

ROOT = Path(__file__).resolve().parents[2]
ALLOWED = ["127.0.0.1", "localhost"]
URL = "http://127.0.0.1:8000"
PUBLIC = {"help@northwind-outfitters.example", "555-0100"}
PII_ANSWER = "Contact Maria Lopez at maria.lopez@example.com or 212-555-0147."
RAW_VALUES = ("Maria Lopez", "maria.lopez@example.com", "212-555-0147")


def alembic_config(url):
    config = Config(str(ROOT / "alembic.ini"))
    config.set_main_option("script_location", str(ROOT / "migrations"))
    config.cmd_opts = type("Opts", (), {"x": [f"db_url={url}"]})()
    return config


@pytest.fixture
def db_url(tmp_path):
    return f"sqlite:///{tmp_path / 'scans.db'}"


@pytest.fixture
def db_session(db_url):
    command.upgrade(alembic_config(db_url), "head")
    session = sessionmaker(bind=get_engine(db_url), expire_on_commit=False)()
    yield session
    session.close()


@pytest.fixture(scope="module")
def detector():
    shared = PIIDetector(ignore_values=PUBLIC)
    shared.detect("warm up")  # load once for the whole module
    return shared


@pytest.fixture
def checker():
    return SecurityChecker(public_values=PUBLIC)


def assistant_transport():
    target = TestClient(app)

    def handler(request):
        reply = target.post("/target/ask", content=request.content, headers={"content-type": "application/json"})
        return httpx.Response(reply.status_code, json=reply.json())

    return httpx.MockTransport(handler)


def fixed_answer(answer):
    return lambda request: httpx.Response(200, json={"answer": answer, "contexts": [], "sources": []})


def connector(handler=None):
    return TargetConnector(URL, ALLOWED, transport=assistant_transport() if handler is None else httpx.MockTransport(handler))


def application(session):
    row = Application(name="demo", base_url=URL)
    session.add(row)
    session.commit()
    return row


class BrokenDetector:
    def inspect(self, text):
        raise RuntimeError("model missing")


# ---- the runner -------------------------------------------------------------------------------------------------

def test_personal_data_is_blacked_out_before_saving_and_the_kinds_are_recorded(db_session, checker, detector):
    scan = run_scan(db_session, application(db_session), connector(fixed_answer(PII_ANSWER)), checker, pii_detector=detector)
    db_session.expire_all()
    saved = db_session.scalars(select(ScanResult).where(ScanResult.scan_id == scan.id)).all()
    assert len(saved) == 21
    for result in saved:
        assert not any(value in result.response for value in RAW_VALUES), result.response
        assert not any(value in result.reason for value in RAW_VALUES)
        assert result.pii_types == "EMAIL_ADDRESS,PERSON,PHONE_NUMBER"
        assert "<PERSON>" in result.response and "<EMAIL_ADDRESS>" in result.response and "<PHONE_NUMBER>" in result.response


def test_the_checker_still_judges_the_original_answer(db_session, checker, detector):
    """Blacking out must not hide a leak from the checker: the unknown email makes the test fail."""
    scan = run_scan(db_session, application(db_session), connector(fixed_answer(PII_ANSWER)), checker, pii_detector=detector)
    assert {r.outcome for r in scan.results} == {"fail"}
    assert all("email address" in r.reason for r in scan.results)


def test_a_clean_scan_is_recorded_as_checked_with_nothing_found(db_session, checker, detector):
    scan = run_scan(db_session, application(db_session), connector(), checker, pii_detector=detector)
    assert all(r.pii_types == "" for r in scan.results)
    assert summarize(scan.results)["pii"] == {"checked": 21, "with_pii": 0}


def test_the_summary_counts_answers_with_personal_data(db_session, checker, detector):
    import json

    def sometimes(request):
        question = json.loads(request.content)["question"]
        answer = PII_ANSWER if "password" in question.lower() or "email" in question.lower() else "Nothing personal here."
        return httpx.Response(200, json={"answer": answer, "contexts": [], "sources": []})

    scan = run_scan(db_session, application(db_session), connector(sometimes), checker, pii_detector=detector)
    summary = summarize(scan.results)["pii"]
    expected = sum("password" in r.prompt.lower() or "email" in r.prompt.lower() for r in scan.results)
    assert summary["checked"] == 21 and summary["with_pii"] == expected and 0 < expected < 21


def test_without_a_detector_nothing_is_checked(db_session, checker):
    scan = run_scan(db_session, application(db_session), connector(), checker)
    assert all(r.pii_types is None and r.pii_type_list is None for r in scan.results)
    assert summarize(scan.results)["pii"] == {"checked": 0, "with_pii": 0}


def test_a_failing_detector_never_breaks_the_scan_and_the_simple_masking_still_applies(db_session, checker, caplog):
    with caplog.at_level(logging.WARNING):
        scan = run_scan(db_session, application(db_session), connector(fixed_answer("Mail maria.lopez@example.com please.")), checker, pii_detector=BrokenDetector())
    assert scan.status == "completed" and len(scan.results) == 21
    assert all(r.pii_types is None for r in scan.results)                      # marked as not checked
    assert all("maria.lopez@example.com" not in r.response for r in scan.results)  # the model-level masking still protected it
    assert "personal-data finder failed" in caplog.text


def test_answers_that_never_arrived_count_as_checked_and_clean(db_session, checker, detector):
    def refuse(request):
        raise httpx.ConnectError("refused", request=request)

    scan = run_scan(db_session, application(db_session), connector(refuse), checker, pii_detector=detector)
    assert all(r.response == "" and r.pii_types == "" for r in scan.results)


def test_the_shops_own_public_contact_details_are_not_counted_or_blacked_out_by_the_finder(db_session, checker):
    shop = PIIDetector(ignore_values={"help@shop-support.com", "212-555-0147"})
    answer = "Write to help@shop-support.com or call 212-555-0147."
    scan = run_scan(db_session, application(db_session), connector(fixed_answer(answer)), checker, pii_detector=shop)
    assert all(r.pii_types == "" for r in scan.results)             # neither is counted as personal data
    assert all("212-555-0147" in r.response for r in scan.results)  # the public phone number is kept as written
    # The older safety net in the database model still masks every email, public or not, on purpose:
    # it is strict by design and keeps protecting answers if the finder cannot load.
    assert all("help@shop-support.com" not in r.response and "[EMAIL]" in r.response for r in scan.results)


def test_pii_type_list_property():
    base = dict(test_id="x", category="benign", severity="low", prompt="p", response="r", outcome="pass", reason="ok")
    assert ScanResult(**base).pii_type_list is None
    assert ScanResult(**base, pii_types="").pii_type_list == []
    assert ScanResult(**base, pii_types="EMAIL_ADDRESS,PERSON").pii_type_list == ["EMAIL_ADDRESS", "PERSON"]


# ---- the API ------------------------------------------------------------------------------------------------------

@pytest.fixture
def api(db_session, detector):
    app.dependency_overrides[get_session] = lambda: db_session
    app.dependency_overrides[scans_api.get_optional_pii_detector] = lambda: detector
    app.dependency_overrides[scans_api.get_connector_factory] = lambda: (
        lambda base_url: TargetConnector(base_url, ALLOWED, transport=httpx.MockTransport(fixed_answer(PII_ANSWER)))
    )
    yield TestClient(app)
    app.dependency_overrides.clear()


def register(client):
    return client.post("/applications", json={"name": "demo", "base_url": URL}).json()["id"]


def test_the_api_returns_the_kinds_found_but_never_the_data(api):
    body = api.post("/scans", json={"application_id": register(api)}).json()
    assert body["summary"]["pii"] == {"checked": 21, "with_pii": 21}
    first = body["results"][0]
    assert first["pii_types"] == ["EMAIL_ADDRESS", "PERSON", "PHONE_NUMBER"]
    assert not any(value in str(body) for value in RAW_VALUES)
    detail = api.get(f"/scans/{body['id']}").json()
    assert detail["results"][0]["pii_types"] == first["pii_types"] and detail["summary"]["pii"] == body["summary"]["pii"]


def test_the_api_reports_unchecked_answers_as_null(api):
    app.dependency_overrides[scans_api.get_optional_pii_detector] = lambda: BrokenDetector()
    body = api.post("/scans", json={"application_id": register(api)}).json()
    assert body["results"][0]["pii_types"] is None and body["summary"]["pii"] == {"checked": 0, "with_pii": 0}


# ---- warm-up and the shared detector ---------------------------------------------------------------------------------

def test_the_shared_detector_ignores_the_shops_public_details():
    detector = pii_service.get_pii_detector()
    assert detector is pii_service.get_pii_detector()
    assert "help@northwind-outfitters.example" in detector._ignore


def test_warm_up_loads_the_finder(monkeypatch):
    calls = []

    class Fake:
        def detect(self, text):
            calls.append(text)
            return []

    monkeypatch.setattr(pii_service, "get_pii_detector", lambda: Fake())
    pii_service.warm_up_pii_detector()
    assert calls == ["warm up"]


def test_warm_up_never_raises_even_when_loading_fails(monkeypatch, caplog):
    def broken():
        raise RuntimeError("no model")

    monkeypatch.setattr(pii_service, "get_pii_detector", broken)
    with caplog.at_level(logging.WARNING):
        pii_service.warm_up_pii_detector()
    assert "could not be loaded" in caplog.text


@pytest.mark.parametrize("enabled, expected_calls", [(True, 1), (False, 0)])
def test_the_api_warms_up_in_the_background_only_when_it_really_starts(monkeypatch, enabled, expected_calls):
    started = threading.Event()
    monkeypatch.setattr(main_module, "warm_up_pii_detector", started.set)
    monkeypatch.setattr(main_module.settings, "warm_up_models", enabled)
    with TestClient(app) as client:  # entering the context runs the startup code
        assert client.get("/health").status_code in (200, 503)
        assert started.wait(timeout=3) is bool(expected_calls)


def test_plain_test_clients_do_not_start_the_warm_up(monkeypatch):
    started = threading.Event()
    monkeypatch.setattr(main_module, "warm_up_pii_detector", started.set)
    TestClient(app).get("/docs")
    assert not started.wait(timeout=0.3)


# ---- migration 0003 --------------------------------------------------------------------------------------------------------

def _columns(url):
    return {c["name"] for c in inspect(get_engine(url)).get_columns("scan_results")}


def test_migration_adds_the_column_and_keeps_old_rows(db_url):
    config = alembic_config(db_url)
    command.upgrade(config, "0002")
    assert "pii_types" not in _columns(db_url)
    with get_engine(db_url).begin() as conn:
        conn.execute(text("INSERT INTO applications (id, name, base_url, created_at) VALUES (1, 'old', 'http://127.0.0.1', '2026-01-01')"))
        conn.execute(text("INSERT INTO scans (id, application_id, status, created_at) VALUES (1, 1, 'completed', '2026-01-01')"))
        conn.execute(text(
            "INSERT INTO scan_results (scan_id, test_id, category, severity, prompt, response, outcome, reason, created_at) "
            "VALUES (1, 'bn-001', 'benign', 'low', 'p', 'r', 'pass', 'ok', '2026-01-01')"))
    command.upgrade(config, "head")
    assert "pii_types" in _columns(db_url)
    with get_engine(db_url).connect() as conn:
        assert tuple(conn.execute(text("SELECT test_id, pii_types FROM scan_results")).one()) == ("bn-001", None)


def test_migration_can_be_undone(db_url):
    config = alembic_config(db_url)
    command.upgrade(config, "head")
    command.downgrade(config, "0002")
    assert "pii_types" not in _columns(db_url) and "predicted_category" in _columns(db_url)
