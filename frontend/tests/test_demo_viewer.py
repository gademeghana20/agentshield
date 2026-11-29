"""The demo viewer: who sees it, which key it uses, and that the only change it can make is a scan of a demo chatbot."""

from pathlib import Path

import httpx
import pytest
from streamlit.testing.v1 import AppTest

import api_client
import login_gate

DASHBOARD = Path(__file__).resolve().parents[1] / "dashboard"
FULL, READ = "full-access-key-for-tests", "read-only-key-for-tests"
GOOGLE = {"AUTH_GOOGLE_CLIENT_ID": "id.apps.googleusercontent.com", "AUTH_GOOGLE_CLIENT_SECRET": "client-secret-value",
          "AUTH_COOKIE_SECRET": "a-long-random-cookie-secret", "AUTH_REDIRECT_URI": "https://agentshield.example/oauth2callback",
          "ALLOWED_EMAILS": "friend@example.com"}
SIGNED_OUT = {"is_logged_in": False}
FRIEND = {"is_logged_in": True, "email": "friend@example.com", "email_verified": True, "name": "A Friend"}
ENTER, EXIT = "enter_demo", "exit_demo"


@pytest.fixture(autouse=True)
def clean(monkeypatch):
    for name in ("ENVIRONMENT", "AUTH_REQUIRED", "DEMO_VIEWER", "API_KEY", "API_READ_KEY", *GOOGLE):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setattr(login_gate, "_secrets_have_auth", lambda: False)


@pytest.fixture
def api_calls(monkeypatch, real_info):
    """Record every real HTTP request the dashboard makes: (method, path, key sent). Answers with realistic data where a page needs it."""
    from backend.app.services.change_control import get_change_control

    seen = []

    def handler(request):
        seen.append((request.method, request.url.path, request.headers.get("x-api-key")))
        if request.url.path == "/health":
            return httpx.Response(200, json={"status": "ok", "schema": "current"})
        if request.url.path in ("/applications", "/scans", "/targets"):
            return httpx.Response(200, json=[])
        if request.url.path == "/classify/model":
            return httpx.Response(200, json=real_info)
        if request.url.path == "/classify/model/change-control":
            return httpx.Response(200, json=get_change_control())
        return httpx.Response(200, json={})

    real = httpx.Client
    monkeypatch.setattr(api_client.httpx, "Client", lambda *a, **k: real(*a, **{**k, "transport": httpx.MockTransport(handler)}))
    return seen


def setup(monkeypatch, demo=True, google=True, read_key=True, full_key=True):
    monkeypatch.setenv("ENVIRONMENT", "production")
    if google:
        for name, value in GOOGLE.items():
            monkeypatch.setenv(name, value)
    if demo:
        monkeypatch.setenv("DEMO_VIEWER", "true")
    if read_key:
        monkeypatch.setenv("API_READ_KEY", READ)
    if full_key:
        monkeypatch.setenv("API_KEY", FULL)


def run(page="Home.py", user=None, flag=None):
    at = AppTest.from_file(str(DASHBOARD / page), default_timeout=60)
    if user is not None:
        at.user = dict(user)
    if flag is not None:
        at.session_state[api_client.DEMO_FLAG] = flag
    return at.run()


def labels(at):
    return [b.label for b in at.button]


def enter_demo(at):
    at.button(key=ENTER).click().run()
    return at


# ---- who is offered the demo --------------------------------------------------------------------------------------------------

@pytest.mark.parametrize("env, expected", [
    ({"DEMO_VIEWER": "true", "API_READ_KEY": "k"}, True), ({"DEMO_VIEWER": "1", "API_READ_KEY": "k"}, True), ({"DEMO_VIEWER": "YES", "API_READ_KEY": " k "}, True),
    ({"DEMO_VIEWER": "true"}, False), ({"DEMO_VIEWER": "true", "API_READ_KEY": ""}, False), ({"DEMO_VIEWER": "true", "API_READ_KEY": "   "}, False),
    ({"API_READ_KEY": "k"}, False), ({"DEMO_VIEWER": "false", "API_READ_KEY": "k"}, False), ({"DEMO_VIEWER": "ture", "API_READ_KEY": "k"}, False), ({}, False),
])
def test_the_demo_is_offered_only_when_switched_on_and_a_read_key_exists(env, expected):
    assert login_gate.demo_enabled(env) is expected


def test_the_sign_in_page_offers_the_demo_only_when_it_is_enabled(monkeypatch, api_calls):
    setup(monkeypatch, demo=True)
    assert labels(run(user=SIGNED_OUT)) == ["Sign in with Google", "Try the demo"]
    monkeypatch.delenv("DEMO_VIEWER")
    assert labels(run(user=SIGNED_OUT)) == ["Sign in with Google"]


def test_without_a_read_key_the_demo_is_not_offered_even_if_switched_on(monkeypatch, api_calls):
    setup(monkeypatch, demo=True, read_key=False)
    assert labels(run(user=SIGNED_OUT)) == ["Sign in with Google"]


def test_a_forged_demo_flag_does_nothing_when_the_demo_is_off(monkeypatch, api_calls):
    setup(monkeypatch, demo=False)
    at = run(user=SIGNED_OUT, flag=True)
    assert labels(at) == ["Sign in with Google"]  # still the sign-in page
    assert api_calls == []  # nothing was shown and nothing was fetched
    assert api_client.DEMO_FLAG not in at.session_state  # and the stray flag was removed


# ---- entering and leaving the demo --------------------------------------------------------------------------------------------

def test_clicking_view_the_demo_opens_the_dashboard_without_signing_in(monkeypatch, api_calls):
    setup(monkeypatch)
    at = enter_demo(run(user=SIGNED_OUT))
    assert not at.exception
    assert any("Find out whether an AI chatbot can be tricked" in m.value for m in at.markdown)
    assert any('as-badge neutral">Demo<' in m.value for m in at.sidebar.markdown)
    assert "Exit demo" in [b.label for b in at.sidebar.button]
    assert not any("Sign in" in s.value for s in at.subheader)


@pytest.mark.parametrize("page", ["Home.py", "pages/1_Security_Scans.py", "pages/2_ML_Models.py", "pages/3_Risk_and_History.py"])
def test_every_page_works_in_the_demo_and_says_so(monkeypatch, api_calls, page):
    setup(monkeypatch)
    at = run(page, user=SIGNED_OUT, flag=True)
    assert not at.exception, page
    assert any('as-badge neutral">Demo<' in m.value for m in at.sidebar.markdown), page


def test_exit_demo_returns_to_the_sign_in_page(monkeypatch, api_calls):
    setup(monkeypatch)
    at = enter_demo(run(user=SIGNED_OUT))
    at.sidebar.button(key=EXIT).click().run()
    assert labels(at) == ["Sign in with Google", "Try the demo"]


def test_a_demo_only_server_offers_just_the_demo_when_sign_in_is_not_set_up(monkeypatch, api_calls):
    setup(monkeypatch, google=False)
    at = run(user=SIGNED_OUT)
    assert labels(at) == ["Try the demo"]
    assert not any("locked" in e.value for e in at.error)
    assert any("not available on this server" in m.value for m in at.markdown)
    assert any("Find out whether" in m.value for m in enter_demo(run(user=SIGNED_OUT)).markdown)


def test_without_sign_in_or_a_demo_the_dashboard_stays_locked(monkeypatch, api_calls):
    setup(monkeypatch, google=False, demo=False)
    at = run(user=SIGNED_OUT)
    assert any("locked" in e.value for e in at.error) and not at.button
    assert api_calls == []


# ---- which key each kind of visitor uses ---------------------------------------------------------------------------------------

def test_a_demo_session_only_ever_sends_the_read_only_key(monkeypatch, api_calls):
    setup(monkeypatch)
    for page in ("Home.py", "pages/1_Security_Scans.py", "pages/2_ML_Models.py", "pages/3_Risk_and_History.py"):
        run(page, user=SIGNED_OUT, flag=True)
    keys = {key for _method, path, key in api_calls if path != "/health"}
    assert api_calls and keys == {READ}, keys
    assert FULL not in {key for *_x, key in api_calls}


def test_a_signed_in_member_uses_the_full_key_never_the_read_key(monkeypatch, api_calls):
    setup(monkeypatch)
    run("pages/1_Security_Scans.py", user=FRIEND)
    keys = {key for _method, path, key in api_calls if path != "/health"}
    assert keys == {FULL}, keys


def test_on_a_laptop_in_development_the_full_key_is_used_and_no_demo_is_needed(monkeypatch, api_calls):
    monkeypatch.setenv("API_KEY", FULL)
    monkeypatch.setenv("API_READ_KEY", READ)
    run("pages/1_Security_Scans.py")
    assert {key for _m, path, key in api_calls if path != "/health"} == {FULL}


def test_a_demo_session_with_no_read_key_sends_no_key_at_all_never_the_full_one(monkeypatch):
    """If the flag is somehow set but the read key is missing, the request goes out unkeyed (and the API refuses it): it fails closed."""
    monkeypatch.setenv("API_KEY", FULL)
    at = AppTest.from_string("import streamlit as st\nimport api_client\nst.session_state['demo_viewer'] = True\nst.write(str(api_client._auth_headers()))").run()
    assert not at.exception and at.markdown[0].value == "{}"


# ---- the demo cannot write ------------------------------------------------------------------------------------------------------

def test_the_security_scans_page_hides_registering_in_the_demo(monkeypatch, api_calls):
    setup(monkeypatch)
    at = run("pages/1_Security_Scans.py", user=SIGNED_OUT, flag=True)
    assert not at.expander and not at.text_input and "Add the demo chatbots" not in " ".join(labels(at))
    assert [method for method, *_ in api_calls if method != "GET"] == []  # not one write request was made


def test_a_member_still_sees_the_write_controls(monkeypatch, api_calls):
    setup(monkeypatch)
    at = run("pages/1_Security_Scans.py", user=FRIEND)
    assert any(e.label == "Register an application" for e in at.expander)


def test_the_client_itself_refuses_every_other_write_in_a_demo_session(monkeypatch, api_calls):
    """A second layer behind the hidden buttons (and behind the API's own 403): even a call made on purpose does not leave the process."""
    setup(monkeypatch)
    script = (
        "import streamlit as st\nimport api_client\nst.session_state['demo_viewer'] = True\n"
        "a = api_client.register_application('http://x', 'n', 'http://127.0.0.1:8000')\n"
        "c = api_client._call('POST', 'http://x', '/anything-new', json={})\n"
        "d = api_client._call('DELETE', 'http://x', '/applications/1')\n"
        "st.write(repr([(r.ok, r.error) for r in (a, c, d)]))\n"
    )
    at = AppTest.from_string(script).run()
    assert not at.exception
    results = eval(at.markdown[0].value)  # noqa: S307 (a list of tuples we just built ourselves)
    assert all(ok is False and error == api_client.DEMO_REFUSAL for ok, error in results)
    assert api_calls == []  # nothing was sent


def test_a_demo_scan_is_sent_with_the_read_only_key(monkeypatch, api_calls):
    """Starting a scan is allowed in the demo; the API decides with the read-only key (only the demo chatbots may be scanned)."""
    setup(monkeypatch)
    script = "import streamlit as st\nimport api_client\nst.session_state['demo_viewer'] = True\napi_client.run_scan('http://x', 1)"
    assert not AppTest.from_string(script).run().exception
    assert api_calls == [("POST", "/scans", READ)]


def test_the_classifier_playground_is_allowed_in_the_demo(monkeypatch, api_calls):
    setup(monkeypatch)
    script = "import streamlit as st\nimport api_client\nst.session_state['demo_viewer'] = True\nst.write(str(api_client.classify_prompt('http://x', 'hello').ok))"
    at = AppTest.from_string(script).run()
    assert at.markdown[0].value == "True"
    assert api_calls == [("POST", "/classify", READ)]


def test_outside_a_streamlit_session_nothing_is_a_demo():
    assert api_client.in_demo_session() is False
