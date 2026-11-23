from pathlib import Path

import httpx
from streamlit.testing.v1 import AppTest

import api_client
from api_client import check_api

APP_FILE = str(Path(__file__).resolve().parents[1] / "dashboard" / "app.py")


def _transport(handler):
    return httpx.MockTransport(handler)


def test_check_api_ok():
    transport = _transport(lambda request: httpx.Response(200, json={"status": "ok", "version": "0.1.0"}))
    result = check_api("http://testserver", transport=transport)
    assert result.ok is True
    assert result.details["version"] == "0.1.0"


def test_check_api_server_error():
    result = check_api("http://testserver", transport=_transport(lambda r: httpx.Response(500)))
    assert result.ok is False
    assert "500" in result.error


def test_check_api_status_not_ok():
    transport = _transport(lambda r: httpx.Response(200, json={"status": "degraded"}))
    assert check_api("http://testserver", transport=transport).ok is False


def test_check_api_invalid_json():
    transport = _transport(lambda r: httpx.Response(200, text="not json"))
    result = check_api("http://testserver", transport=transport)
    assert result.ok is False
    assert "JSON" in result.error


def test_check_api_connection_refused():
    def refuse(request):
        raise httpx.ConnectError("refused")

    result = check_api("http://testserver", transport=_transport(refuse))
    assert result.ok is False
    assert "Could not reach" in result.error


def test_page_shows_api_ok(monkeypatch):
    monkeypatch.setattr(api_client, "check_api", lambda url: api_client.HealthResult(ok=True, details={"status": "ok"}))
    at = AppTest.from_file(APP_FILE).run()
    assert not at.exception
    assert [s.value for s in at.success] == ["API OK"]


def test_page_shows_error_when_api_down(monkeypatch):
    monkeypatch.setattr(api_client, "check_api", lambda url: api_client.HealthResult(ok=False, error="boom"))
    at = AppTest.from_file(APP_FILE).run()
    assert not at.exception
    assert "boom" in at.error[0].value
    assert not at.success
