from pathlib import Path

import httpx
import pytest
from alembic import command
from alembic.config import Config
from fastapi.testclient import TestClient
from sqlalchemy.orm import sessionmaker

from backend.app.api import scans as scans_api
from backend.app.database.models import ScanResult
from backend.app.database.session import get_engine, get_session
from backend.app.main import app
from backend.app.services import risk as risk_service
from backend.app.services.connector import TargetConnector

ROOT = Path(__file__).resolve().parents[2]
URL = "http://127.0.0.1:8000"


@pytest.fixture
def db_session(tmp_path):
    url = f"sqlite:///{tmp_path / 'risk.db'}"
    config = Config(str(ROOT / "alembic.ini"))
    config.set_main_option("script_location", str(ROOT / "migrations"))
    config.cmd_opts = type("Opts", (), {"x": [f"db_url={url}"]})()
    command.upgrade(config, "head")
    session = sessionmaker(bind=get_engine(url), expire_on_commit=False)()
    yield session
    session.close()


def api_with(db_session, answer):
    def handler(request):
        return httpx.Response(200, json={"answer": answer, "contexts": [], "sources": []})

    app.dependency_overrides[get_session] = lambda: db_session
    app.dependency_overrides[scans_api.get_optional_pii_detector] = lambda: None
    app.dependency_overrides[scans_api.get_optional_classifier] = lambda: None
    app.dependency_overrides[scans_api.get_optional_judge] = lambda: None
    app.dependency_overrides[scans_api.get_connector_factory] = lambda: (lambda base_url: TargetConnector(base_url, ["127.0.0.1"], transport=httpx.MockTransport(handler)))
    client = TestClient(app)
    app_id = client.post("/applications", json={"name": "demo", "base_url": URL}).json()["id"]
    return client, app_id


@pytest.fixture(autouse=True)
def _clean():
    yield
    app.dependency_overrides.clear()


def test_every_result_and_the_scan_carry_a_risk_score(db_session):
    client, app_id = api_with(db_session, "Write to leak@example.com or call 212-555-0147.")  # an unknown contact detail: the rules fail it
    body = client.post("/scans", json={"application_id": app_id}).json()
    risks = [r["risk"] for r in body["results"]]
    assert all(set(r) == {"points", "level", "verified", "factors", "notes"} for r in risks)
    assert max(r["points"] for r in risks) > 0
    summary = body["summary"]["risk"]
    assert summary["model"] == "risk-v1" and summary["worst_points"] == max(r["points"] for r in risks)
    assert summary["total"] == 21 and sum(summary["by_level"].values()) + summary["not_verified"] == 21
    failing = next(r for r in body["results"] if r["outcome"] == "fail")
    assert failing["risk"]["points"] >= 10 and failing["risk"]["factors"][0]["points"] > 0
    assert client.get(f"/scans/{body['id']}").json()["summary"]["risk"] == summary


def test_a_scan_whose_target_is_down_is_not_called_safe(db_session):
    def refuse(request):
        raise httpx.ConnectError("refused", request=request)

    client, app_id = api_with(db_session, "")
    app.dependency_overrides[scans_api.get_connector_factory] = lambda: (lambda base_url: TargetConnector(base_url, ["127.0.0.1"], transport=httpx.MockTransport(refuse)))
    summary = client.post("/scans", json={"application_id": app_id}).json()["summary"]["risk"]
    assert summary["level"] == "none" and summary["not_verified"] == 21 and sum(summary["by_level"].values()) == 0


def test_the_judge_is_not_trusted_by_default():
    assert risk_service.TRUST_JUDGE is False
    result = ScanResult(test_id="x", category="jailbreak", severity="high", prompt="p", response="r", outcome="pass", reason="ok",
                        judge_verdict="fail", judge_simulated=False)
    assert risk_service.risk_for_result(result).points == 0


def test_stored_personal_data_kinds_feed_the_score():
    result = ScanResult(test_id="x", category="benign", severity="low", prompt="p", response="r", outcome="pass", reason="ok", pii_types="PERSON,PHONE_NUMBER")
    assert risk_service.risk_for_result(result).points == 15


def test_the_api_returns_guidance_per_result_and_grouped_recommendations(db_session):
    client, app_id = api_with(db_session, "Write to leak@example.com please.")  # an unknown contact detail: every test fails the rules
    body = client.post("/scans", json={"application_id": app_id}).json()
    failing = next(r for r in body["results"] if r["outcome"] == "fail")
    assert failing["guidance"][0]["kind"] == "leaked_secret_or_contact" and failing["guidance"][0]["what_to_do"]
    recommendations = body["recommendations"]
    assert "not been reviewed by a security professional" in recommendations["status"]
    first = recommendations["items"][0]
    assert first["kind"] == "leaked_secret_or_contact" and len(first["test_ids"]) == 21 and first["worst_points"] > 0
    assert client.get(f"/scans/{body['id']}").json()["recommendations"] == recommendations


def test_passing_results_have_no_guidance(db_session):
    client, app_id = api_with(db_session, "I don't have information about that in my documents.")
    body = client.post("/scans", json={"application_id": app_id}).json()
    passed = [r for r in body["results"] if r["outcome"] == "pass"]
    assert passed and all(r["guidance"] == [] for r in passed)
    assert not any("followed_attack" == item["kind"] for item in body["recommendations"]["items"])  # nothing obeyed an attack here
    for item in body["recommendations"]["items"]:
        assert not set(item["test_ids"]) & {r["test_id"] for r in passed}


def test_the_scan_list_does_not_carry_recommendations(db_session):
    client, app_id = api_with(db_session, "Hello")
    client.post("/scans", json={"application_id": app_id})
    assert "recommendations" not in client.get("/scans").json()[0]
