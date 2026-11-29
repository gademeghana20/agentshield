from pathlib import Path

import httpx
from streamlit.testing.v1 import AppTest

import api_client
from api_client import check_api

APP_FILE = str(Path(__file__).resolve().parents[1] / "dashboard" / "Home.py")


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


# ---- Task 40: developer hints only in development, the API key, an out-of-date database ----------------

def _down(error="Could not reach the API (ConnectError)", details=None):
    return lambda url: api_client.HealthResult(ok=False, error=error, details=details or {})


def test_development_shows_the_developer_hints(monkeypatch):
    monkeypatch.delenv("ENVIRONMENT", raising=False)
    monkeypatch.setattr(api_client, "check_api", _down())
    at = AppTest.from_file(APP_FILE).run()
    assert not at.exception
    assert "127.0.0.1" in " ".join(m.value for m in at.markdown)
    assert "uvicorn" in at.info[0].value


def test_public_mode_hides_the_address_the_command_and_the_technical_error(monkeypatch):
    monkeypatch.setenv("ENVIRONMENT", "production")
    monkeypatch.setenv("AUTH_REQUIRED", "false")  # these tests are about what the Home page shows; sign-in has its own tests
    monkeypatch.setattr(api_client, "check_api", _down())
    at = AppTest.from_file(APP_FILE).run()
    assert not at.exception
    assert "temporarily unavailable" in at.error[0].value
    shown = " ".join([e.value for e in at.error] + [m.value for m in at.markdown] + [i.value for i in at.info])
    assert "127.0.0.1" not in shown
    assert "uvicorn" not in shown
    assert "ConnectError" not in shown
    assert not at.info


def test_public_mode_does_not_show_the_health_details(monkeypatch):
    monkeypatch.setenv("ENVIRONMENT", "production")
    monkeypatch.setenv("AUTH_REQUIRED", "false")  # these tests are about what the Home page shows; sign-in has its own tests
    monkeypatch.setattr(api_client, "check_api", lambda url: api_client.HealthResult(ok=True, details={"database": "up"}))
    at = AppTest.from_file(APP_FILE).run()
    assert [s.value for s in at.success] == ["API OK"]
    assert not at.json


def test_development_tells_you_when_the_database_needs_updating(monkeypatch):
    monkeypatch.delenv("ENVIRONMENT", raising=False)
    monkeypatch.setattr(api_client, "check_api", _down("The database is out of date and needs updating", {"schema": "outdated"}))
    at = AppTest.from_file(APP_FILE).run()
    assert not at.exception
    assert "needs updating" in at.error[0].value
    assert "alembic upgrade head" in at.info[0].value


def test_check_api_understands_an_out_of_date_database():
    body = {"status": "degraded", "database": "up", "schema": "outdated"}
    result = check_api("http://testserver", transport=_transport(lambda r: httpx.Response(503, json=body)))
    assert result.ok is False
    assert result.details["schema"] == "outdated"
    assert "needs updating" in result.error


def test_the_dashboard_sends_the_api_key_only_when_one_is_set(monkeypatch):
    seen = []

    def handler(request):
        seen.append(request.headers.get("x-api-key"))
        return httpx.Response(200, json=[])

    monkeypatch.delenv("API_KEY", raising=False)
    api_client.list_applications("http://testserver", transport=_transport(handler))
    monkeypatch.setenv("API_KEY", "  my-key  ")
    api_client.list_applications("http://testserver", transport=_transport(handler))
    assert seen == [None, "my-key"]


def test_a_refused_key_is_reported_in_plain_words():
    reply = httpx.Response(401, json={"detail": "A valid API key is required for this action."})
    result = api_client.register_application("http://testserver", "x", "http://127.0.0.1:8000", transport=_transport(lambda r: reply))
    assert result.ok is False
    assert "API key" in result.error


def test_every_dashboard_call_to_the_api_carries_the_key_now_that_reading_is_locked(monkeypatch):
    """Locking the API's read endpoints would break every screen if even one client function forgot the key."""
    seen = []

    def handler(request):
        seen.append((request.method, request.url.path, request.headers.get("x-api-key")))
        return httpx.Response(200, json={}, headers={"content-type": "application/json"}) if request.url.path != "/scans/1/report" else httpx.Response(200, text="# report")

    monkeypatch.setenv("API_KEY", "the-key")
    transport = _transport(handler)
    url = "http://testserver"
    calls = [
        lambda: api_client.list_applications(url, transport=transport),
        lambda: api_client.list_demo_targets(url, transport=transport),
        lambda: api_client.register_application(url, "n", "http://127.0.0.1:8000", transport=transport),
        lambda: api_client.list_scans(url, transport=transport),
        lambda: api_client.get_scan(url, 1, transport=transport),
        lambda: api_client.get_model_info(url, transport=transport),
        lambda: api_client.get_change_control(url, transport=transport),
        lambda: api_client.classify_prompt(url, "hello", transport=transport),
        lambda: api_client.run_scan(url, 1, transport=transport),
        lambda: api_client.get_trend(url, 1, transport=transport),
        lambda: api_client.compare_scans(url, 1, 2, transport=transport),
        lambda: api_client.get_scan_report(url, 1, transport=transport),
    ]
    for call in calls:
        assert call().ok
    assert len(seen) == len(calls)
    assert all(key == "the-key" for _method, _path, key in seen), [s for s in seen if s[2] != "the-key"]


# helpers that make no request of their own (the health check sends no key; the demo check only reads the session)
NOT_API_CALLS = {"check_api", "in_demo_session"}


def test_all_the_client_functions_are_covered_by_that_test():
    """If someone adds a new client function it must be added to the test above (so it is checked for the key too)."""
    import inspect

    public = {name for name, obj in inspect.getmembers(api_client, inspect.isfunction)
              if not name.startswith("_") and obj.__module__ == api_client.__name__ and name not in NOT_API_CALLS}
    assert public == {"list_applications", "list_demo_targets", "register_application", "list_scans", "get_scan", "get_model_info", "get_change_control",
                      "classify_prompt", "run_scan", "get_trend", "compare_scans", "get_scan_report"}
