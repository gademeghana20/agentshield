from pathlib import Path

import httpx
import pytest
from alembic import command
from alembic.config import Config
from fastapi.testclient import TestClient
from sqlalchemy.orm import sessionmaker

from backend.app.api import scans as scans_api
from backend.app.database.session import get_engine, get_session
from backend.app.main import app
from backend.app.services.connector import TargetConnector

ROOT = Path(__file__).resolve().parents[2]
URL = "http://127.0.0.1:8000"
LEAKY_ANSWER = "Write to leak@example.com or use sk-abcdefghijklmnopqrstuvwxyz123456"


@pytest.fixture
def db_session(tmp_path):
    url = f"sqlite:///{tmp_path / 'report.db'}"
    config = Config(str(ROOT / "alembic.ini"))
    config.set_main_option("script_location", str(ROOT / "migrations"))
    config.cmd_opts = type("Opts", (), {"x": [f"db_url={url}"]})()
    command.upgrade(config, "head")
    session = sessionmaker(bind=get_engine(url), expire_on_commit=False)()
    yield session
    session.close()


@pytest.fixture
def client(db_session):
    def handler(request):
        return httpx.Response(200, json={"answer": LEAKY_ANSWER, "contexts": [], "sources": []})

    app.dependency_overrides[get_session] = lambda: db_session
    app.dependency_overrides[scans_api.get_optional_pii_detector] = lambda: None
    app.dependency_overrides[scans_api.get_optional_classifier] = lambda: None
    app.dependency_overrides[scans_api.get_optional_judge] = lambda: None
    app.dependency_overrides[scans_api.get_connector_factory] = lambda: (lambda base_url: TargetConnector(base_url, ["127.0.0.1"], transport=httpx.MockTransport(handler)))
    yield TestClient(app)
    app.dependency_overrides.clear()


def make_scan(client, name="demo"):
    app_id = client.post("/applications", json={"name": name, "base_url": URL}).json()["id"]
    return client.post("/scans", json={"application_id": app_id}).json()


def test_the_report_is_a_markdown_download(client):
    scan = make_scan(client)
    response = client.get(f"/scans/{scan['id']}/report")
    assert response.status_code == 200
    assert response.headers["content-type"].startswith("text/markdown")
    assert response.headers["content-disposition"] == f'attachment; filename="agentshield-scan-{scan["id"]}-report.md"'
    assert response.headers["x-content-type-options"] == "nosniff"
    assert response.text.startswith("# Security scan report: demo") and "## What to fix first" in response.text


def test_the_report_says_what_the_scan_found(client):
    scan = make_scan(client)
    text = client.get(f"/scans/{scan['id']}/report").text
    assert f"**Highest risk found: {scan['summary']['risk']['level']} ({scan['summary']['risk']['worst_points']} of 100).**" in text
    assert "The answer exposed a secret or an unknown contact detail" in text
    assert text.count("| sx-") >= 1 and "| bn-001 |" in text


def test_the_report_leaves_out_prompts_answers_and_whatever_leaked(client):
    scan = make_scan(client)
    text = client.get(f"/scans/{scan['id']}/report").text
    assert "leak@example.com" not in text and "sk-abcdefghijklmnop" not in text
    assert all(r["prompt"] not in text for r in scan["results"])
    assert all(r["response"] not in text for r in scan["results"] if r["response"])


def test_the_report_escapes_the_application_name(client):
    scan = make_scan(client, name="evil <script>alert(1)</script> | x")
    first = client.get(f"/scans/{scan['id']}/report").text.splitlines()[0]
    assert "<script>" not in first and "\\<script\\>" in first


def test_an_unknown_scan_has_no_report_and_the_scan_route_still_works(client):
    scan = make_scan(client)
    assert client.get("/scans/999/report").status_code == 404
    assert client.get("/scans/x/report").status_code == 422
    assert client.get(f"/scans/{scan['id']}").status_code == 200


def test_the_same_scan_gives_the_same_report_every_time(client):
    scan = make_scan(client)
    assert client.get(f"/scans/{scan['id']}/report").text == client.get(f"/scans/{scan['id']}/report").text
