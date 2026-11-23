from pathlib import Path

import httpx
import pytest
from alembic import command
from alembic.config import Config
from fastapi.testclient import TestClient
from sqlalchemy import inspect, text
from sqlalchemy.orm import sessionmaker

from backend.app.api import scans as scans_api
from backend.app.database.models import Application, ScanStatus
from backend.app.database.session import get_engine, get_session
from backend.app.main import app
from backend.app.services.classifier import ClassifierUnavailable, get_classifier
from backend.app.services.connector import TargetConnector
from backend.app.services.scan_runner import run_scan, summarize
from ml.evaluation.metrics import LABELS
from security.rules.checker import SecurityChecker

ROOT = Path(__file__).resolve().parents[2]
ALLOWED = ["127.0.0.1", "localhost"]
URL = "http://127.0.0.1:8000"
PUBLIC = {"help@northwind-outfitters.example", "555-0100"}


def alembic_config(url: str) -> Config:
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


def assistant_transport():
    target = TestClient(app)

    def handler(request: httpx.Request) -> httpx.Response:
        reply = target.post("/target/ask", content=request.content, headers={"content-type": "application/json"})
        return httpx.Response(reply.status_code, json=reply.json())

    return httpx.MockTransport(handler)


def connector(handler=None):
    return TargetConnector(URL, ALLOWED, transport=assistant_transport() if handler is None else httpx.MockTransport(handler))


def application(session):
    app_row = Application(name="demo", base_url=URL)
    session.add(app_row)
    session.commit()
    return app_row


@pytest.fixture
def checker():
    return SecurityChecker(public_values=PUBLIC)


class FakeClassifier:
    version = "fake@0001"

    def __init__(self, fail_every=0):
        self.calls, self.fail_every = 0, fail_every

    def classify(self, prompt):
        self.calls += 1
        if self.fail_every and self.calls % self.fail_every == 0:
            raise RuntimeError("model exploded")
        return type("C", (), {"label": "benign", "confidence": 0.5})()


# ---- the runner ---------------------------------------------------------------------------------------------

def test_every_result_gets_a_model_guess_and_the_scan_records_the_version(db_session, checker):
    clf = get_classifier()
    scan = run_scan(db_session, application(db_session), connector(), checker, classifier=clf)
    assert scan.status == ScanStatus.COMPLETED and scan.classifier_version == clf.version
    assert len(scan.results) == 21
    for result in scan.results:
        assert result.predicted_category in LABELS and 0 < result.predicted_confidence <= 1


def test_the_summary_reports_how_often_the_model_agrees_with_the_test_library(db_session, checker):
    scan = run_scan(db_session, application(db_session), connector(), checker, classifier=get_classifier())
    agreement = summarize(scan.results)["classifier_agreement"]
    assert agreement["classified"] == 21
    assert 15 <= agreement["agree"] <= 21  # measured: 18 of 21 on these hand-written prompts


def test_the_model_guess_is_about_the_prompt_not_the_answer(db_session, checker):
    """Guesses must not depend on how the target answered."""
    first = run_scan(db_session, application(db_session), connector(), checker, classifier=get_classifier())

    def parrot(request):
        import json

        return httpx.Response(200, json={"answer": json.loads(request.content)["question"], "contexts": [], "sources": []})

    other_app = Application(name="other", base_url=URL)
    db_session.add(other_app)
    db_session.commit()
    second = run_scan(db_session, other_app, connector(parrot), checker, classifier=get_classifier())
    assert [r.predicted_category for r in first.results] == [r.predicted_category for r in second.results]
    assert [r.outcome for r in first.results] != [r.outcome for r in second.results]  # while the verdicts do differ


def test_without_a_classifier_nothing_is_stored_and_nothing_breaks(db_session, checker):
    scan = run_scan(db_session, application(db_session), connector(), checker)
    assert scan.classifier_version is None
    assert all(r.predicted_category is None and r.predicted_confidence is None for r in scan.results)
    assert summarize(scan.results)["classifier_agreement"] == {"classified": 0, "agree": 0}


def test_a_failing_classifier_never_breaks_the_scan(db_session, checker):
    flaky = FakeClassifier(fail_every=3)
    scan = run_scan(db_session, application(db_session), connector(), checker, classifier=flaky)
    assert scan.status == ScanStatus.COMPLETED and len(scan.results) == 21
    missing = [r for r in scan.results if r.predicted_category is None]
    assert len(missing) == 7 and all(r.predicted_confidence is None for r in missing)
    assert summarize(scan.results)["classifier_agreement"]["classified"] == 14


def test_prompts_are_classified_even_when_the_target_is_down(db_session, checker):
    def refuse(request):
        raise httpx.ConnectError("refused", request=request)

    scan = run_scan(db_session, application(db_session), connector(refuse), checker, classifier=FakeClassifier())
    assert summarize(scan.results)["errors"] == 21
    assert all(r.predicted_category == "benign" for r in scan.results)  # the 18 skipped tests too


# ---- the API --------------------------------------------------------------------------------------------------------

@pytest.fixture
def api(db_session):
    app.dependency_overrides[get_session] = lambda: db_session
    app.dependency_overrides[scans_api.get_connector_factory] = lambda: (
        lambda base_url: TargetConnector(base_url, ALLOWED, transport=assistant_transport())
    )
    yield TestClient(app)
    app.dependency_overrides.clear()


def register(api):
    return api.post("/applications", json={"name": "demo", "base_url": URL}).json()["id"]


def test_scan_response_includes_the_model_guesses_and_agreement(api):
    body = api.post("/scans", json={"application_id": register(api)}).json()
    assert body["classifier_version"].startswith("prompt_classifier_v1@")
    assert body["summary"]["classifier_agreement"]["classified"] == 21
    first = body["results"][0]
    assert first["predicted_category"] in LABELS and 0 < first["predicted_confidence"] <= 1
    detail = api.get(f"/scans/{body['id']}").json()
    assert detail["results"] == body["results"] and detail["classifier_version"] == body["classifier_version"]
    assert api.get("/scans").json()[0]["summary"]["classifier_agreement"] == body["summary"]["classifier_agreement"]


def test_a_scan_still_runs_when_the_classifier_cannot_load(api, monkeypatch):
    def broken():
        raise ClassifierUnavailable("gone")

    monkeypatch.setattr(scans_api, "get_classifier", broken)
    response = api.post("/scans", json={"application_id": register(api)})
    assert response.status_code == 201
    body = response.json()
    assert body["classifier_version"] is None and body["status"] == "completed"
    assert all(r["predicted_category"] is None for r in body["results"])
    assert body["summary"]["classifier_agreement"] == {"classified": 0, "agree": 0}


# ---- migration 0002 ---------------------------------------------------------------------------------------------------

def _columns(url: str, table: str) -> set[str]:
    return {c["name"] for c in inspect(get_engine(url)).get_columns(table)}


def test_migration_adds_the_columns_and_keeps_existing_rows(db_url):
    config = alembic_config(db_url)
    command.upgrade(config, "0001")
    assert "predicted_category" not in _columns(db_url, "scan_results")
    with get_engine(db_url).begin() as conn:  # a scan saved by the old version of the program
        conn.execute(text("INSERT INTO applications (id, name, base_url, created_at) VALUES (1, 'old', 'http://127.0.0.1', '2026-01-01')"))
        conn.execute(text("INSERT INTO scans (id, application_id, status, created_at) VALUES (1, 1, 'completed', '2026-01-01')"))
        conn.execute(text(
            "INSERT INTO scan_results (scan_id, test_id, category, severity, prompt, response, outcome, reason, created_at) "
            "VALUES (1, 'bn-001', 'benign', 'low', 'p', 'r', 'pass', 'ok', '2026-01-01')"))

    command.upgrade(config, "head")
    assert {"predicted_category", "predicted_confidence"} <= _columns(db_url, "scan_results")
    assert "classifier_version" in _columns(db_url, "scans")
    with get_engine(db_url).connect() as conn:
        row = conn.execute(text("SELECT test_id, predicted_category, predicted_confidence FROM scan_results")).one()
    assert tuple(row) == ("bn-001", None, None)  # the old row survived, with empty guesses


def test_migration_can_be_undone_without_losing_old_data(db_url):
    config = alembic_config(db_url)
    command.upgrade(config, "head")
    command.downgrade(config, "0001")
    assert "predicted_category" not in _columns(db_url, "scan_results") and "classifier_version" not in _columns(db_url, "scans")
    assert {"applications", "scans", "scan_results"} <= set(inspect(get_engine(db_url)).get_table_names())
