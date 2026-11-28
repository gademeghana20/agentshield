from fastapi.testclient import TestClient

from backend.app import __version__
from backend.app.main import app

client = TestClient(app)


def test_health_returns_ok(monkeypatch):
    monkeypatch.setattr("backend.app.main.check_connection", lambda: True)  # no real database file
    monkeypatch.setattr("backend.app.main.schema_state", lambda: "current")
    response = client.get("/health")
    assert response.status_code == 200
    body = response.json()
    assert body["status"] == "ok"
    assert body["app"] == "AgentShield"
    assert body["version"] == __version__


def test_unknown_route_returns_404():
    assert client.get("/does-not-exist").status_code == 404


def test_docs_page_is_available():
    assert client.get("/docs").status_code == 200
