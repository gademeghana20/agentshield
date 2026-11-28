"""Sign-in: who gets into which page. Streamlit's test harness lets us act as a signed-out, allowed, refused or unverified user."""

import re
from pathlib import Path

import pytest
from streamlit.testing.v1 import AppTest

import api_client
import login_gate

DASHBOARD = Path(__file__).resolve().parents[1] / "dashboard"
PAGES = ["Home.py", "pages/1_Security_Scans.py", "pages/2_ML_Models.py", "pages/3_Risk_and_History.py"]
CONFIG = {"AUTH_GOOGLE_CLIENT_ID": "id.apps.googleusercontent.com", "AUTH_GOOGLE_CLIENT_SECRET": "client-secret-value",
          "AUTH_COOKIE_SECRET": "a-long-random-cookie-secret", "AUTH_REDIRECT_URI": "https://agentshield.example/oauth2callback",
          "ALLOWED_EMAILS": "Friend@Example.com, owner@example.com"}
SIGNED_OUT = {"is_logged_in": False}
FRIEND = {"is_logged_in": True, "email": "friend@example.com", "email_verified": True, "name": "A Friend"}


@pytest.fixture(autouse=True)
def clean_environment(monkeypatch):
    """Start every test from a known environment (no real settings from this machine) and record every call to the API."""
    for name in ("ENVIRONMENT", "AUTH_REQUIRED", *CONFIG):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setattr(login_gate, "_secrets_have_auth", lambda: False)  # ignore any real ~/.streamlit/secrets.toml
    calls = []

    def record(*args, **kwargs):
        calls.append(args)
        return api_client.ApiResult(ok=False, error="recorded")

    monkeypatch.setattr(api_client, "_call", record)
    monkeypatch.setattr(api_client, "check_api", lambda *a, **k: calls.append(a) or api_client.HealthResult(ok=False, error="recorded"))
    return calls


def production(monkeypatch, **overrides):
    monkeypatch.setenv("ENVIRONMENT", "production")
    for name, value in {**CONFIG, **overrides}.items():
        if value is None:
            monkeypatch.delenv(name, raising=False)
        else:
            monkeypatch.setenv(name, value)


def run(page, user=None):
    at = AppTest.from_file(str(DASHBOARD / page), default_timeout=60)
    if user is not None:
        at.user = dict(user)
    return at.run()


def text_of(at):
    parts = [e.value for e in (*at.title, *at.subheader, *at.error, *at.info, *at.success, *at.markdown, *at.caption)]
    return " ".join(parts) + " " + " ".join(c.value for c in at.sidebar.caption)


# ---- the rules, without a browser -----------------------------------------------------------------------------

@pytest.mark.parametrize("text, expected", [
    ("a@x.com, B@X.com", {"a@x.com", "b@x.com"}),
    ("a@x.com;b@x.com  c@x.com\nd@x.com", {"a@x.com", "b@x.com", "c@x.com", "d@x.com"}),
    ("not-an-email, a@x.com", {"a@x.com"}),
    ("", set()), (None, set()), ("   ,  ;  ", set()),
])
def test_the_allowed_list_is_read_forgivingly(text, expected):
    assert login_gate.parse_emails(text) == expected


@pytest.mark.parametrize("email, verified, allowed_in, expected", [
    ("friend@example.com", True, {"friend@example.com"}, True),
    ("FRIEND@Example.com ", True, {"friend@example.com"}, True),
    ("friend@example.com", False, {"friend@example.com"}, False),
    ("friend@example.com", "true", {"friend@example.com"}, False),  # only a real True counts
    ("friend@example.com", None, {"friend@example.com"}, False),
    ("other@example.com", True, {"friend@example.com"}, False),
    ("friend@example.com", True, set(), False),  # an empty list lets nobody in
    ("", True, {"friend@example.com"}, False), (None, True, {"friend@example.com"}, False),
])
def test_only_a_verified_address_on_the_list_is_allowed(email, verified, allowed_in, expected):
    assert login_gate.is_allowed(email, verified, frozenset(allowed_in)) is expected


@pytest.mark.parametrize("env, required", [
    ({}, False), ({"ENVIRONMENT": "development"}, False), ({"ENVIRONMENT": "Development "}, False),
    ({"ENVIRONMENT": "production"}, True), ({"ENVIRONMENT": "staging"}, True),
    ({"ENVIRONMENT": "production", "AUTH_REQUIRED": "false"}, False), ({"ENVIRONMENT": "production", "AUTH_REQUIRED": "NO"}, False),
    ({"ENVIRONMENT": "development", "AUTH_REQUIRED": "true"}, True), ({"ENVIRONMENT": "development", "AUTH_REQUIRED": "1"}, True),
    ({"ENVIRONMENT": "production", "AUTH_REQUIRED": "flase"}, True),  # a typo must not open the door
    ({"ENVIRONMENT": "production", "AUTH_REQUIRED": ""}, True),
])
def test_sign_in_is_required_unless_this_is_development_or_switched_off_on_purpose(env, required):
    assert login_gate.settings_from_env(env).required is required


def test_configured_needs_all_four_settings():
    assert login_gate.settings_from_env(CONFIG).configured
    for name in login_gate.AUTH_VARIABLES:
        partial = {k: v for k, v in CONFIG.items() if k != name}
        assert not login_gate.settings_from_env(partial).configured, name
    assert not login_gate.settings_from_env({**CONFIG, "AUTH_COOKIE_SECRET": "   "}).configured


# ---- a visitor who may not see a page sees nothing and causes no API call ------------------------------------------------

@pytest.mark.parametrize("page", PAGES)
def test_a_signed_out_visitor_gets_only_the_sign_in_page(monkeypatch, clean_environment, page):
    production(monkeypatch)
    at = run(page, SIGNED_OUT)
    assert not at.exception
    assert [b.label for b in at.button] == ["Sign in with Google"]
    assert any("Sign in" in s.value for s in at.subheader)
    assert clean_environment == []  # the API was never touched
    assert not at.dataframe and not at.selectbox and not at.metric


@pytest.mark.parametrize("page", PAGES)
def test_a_signed_in_stranger_is_refused_and_sees_nothing(monkeypatch, clean_environment, page):
    production(monkeypatch)
    at = run(page, {**FRIEND, "email": "stranger@example.com"})
    assert not at.exception
    assert "not on the access list" in at.error[0].value
    assert "stranger@example.com" in text_of(at)  # they are told which account they used
    assert [b.label for b in at.button] == ["Sign out"]
    assert clean_environment == []


@pytest.mark.parametrize("page", PAGES)
def test_an_unverified_email_is_refused_even_if_it_is_on_the_list(monkeypatch, clean_environment, page):
    production(monkeypatch)
    at = run(page, {**FRIEND, "email_verified": False})
    assert "not on the access list" in at.error[0].value
    assert clean_environment == []


@pytest.mark.parametrize("page", PAGES)
def test_a_missing_email_is_refused(monkeypatch, clean_environment, page):
    production(monkeypatch)
    at = run(page, {"is_logged_in": True, "email_verified": True})
    assert at.error and "not on the access list" in at.error[0].value
    assert clean_environment == []


@pytest.mark.parametrize("page", PAGES)
def test_an_empty_access_list_lets_nobody_in(monkeypatch, clean_environment, page):
    production(monkeypatch, ALLOWED_EMAILS="")
    at = run(page, FRIEND)
    assert "not on the access list" in at.error[0].value
    assert clean_environment == []


@pytest.mark.parametrize("page", PAGES)
def test_required_but_not_configured_locks_everything_without_naming_settings(monkeypatch, clean_environment, page):
    production(monkeypatch, AUTH_GOOGLE_CLIENT_SECRET=None)
    at = run(page, FRIEND)  # even a perfect user cannot get in
    assert not at.exception
    assert "locked" in at.error[0].value
    shown = text_of(at)
    assert "AUTH_" not in shown and "CLIENT" not in shown  # production visitors learn nothing about the setup
    assert not at.button
    assert clean_environment == []


def test_in_development_the_locked_page_names_the_missing_settings(monkeypatch, clean_environment):
    monkeypatch.setenv("AUTH_REQUIRED", "true")
    at = run("Home.py")
    assert "locked" in at.error[0].value
    assert "AUTH_GOOGLE_CLIENT_ID" in at.info[0].value and "AUTH_REQUIRED=false" in at.info[0].value
    assert clean_environment == []


# ---- a permitted visitor gets in -------------------------------------------------------------------------------------

@pytest.mark.parametrize("page", PAGES)
def test_an_allowed_visitor_reaches_the_page_and_the_page_calls_the_api(monkeypatch, clean_environment, page):
    production(monkeypatch)
    at = run(page, FRIEND)
    assert not at.exception
    assert not any("access list" in e.value or "locked" in e.value for e in at.error)
    assert clean_environment  # the page ran normally (the recorded API failure is expected here)
    assert any("Signed in as A Friend" in c.value for c in at.sidebar.caption)
    assert [b.label for b in at.sidebar.button] == ["Sign out"]


def test_the_list_ignores_capitals_and_spaces(monkeypatch, clean_environment):
    production(monkeypatch, ALLOWED_EMAILS="  FRIEND@EXAMPLE.COM ")
    at = run("Home.py", FRIEND)
    assert not any("access list" in e.value for e in at.error)


def test_the_owner_on_the_list_can_use_every_page(monkeypatch, clean_environment):
    production(monkeypatch)
    owner = {**FRIEND, "email": "owner@example.com", "name": ""}
    for page in PAGES:
        at = run(page, owner)
        assert any("Signed in as owner@example.com" in c.value for c in at.sidebar.caption), page  # no name: the email is shown


# ---- development and the deliberate opt-out ------------------------------------------------------------------------------

@pytest.mark.parametrize("page", PAGES)
def test_development_needs_no_sign_in(clean_environment, page):
    at = run(page)
    assert not at.exception
    assert not any("Sign in" in s.value for s in at.subheader) and not any("locked" in e.value for e in at.error)
    assert clean_environment  # it went straight to its work


def test_switching_sign_in_off_on_purpose_works_even_in_production(monkeypatch, clean_environment):
    """For a local `docker compose` bound to 127.0.0.1 only."""
    production(monkeypatch, AUTH_REQUIRED="false", AUTH_GOOGLE_CLIENT_SECRET=None, ALLOWED_EMAILS="")
    at = run("Home.py")
    assert not any("locked" in e.value or "access list" in e.value for e in at.error)
    assert clean_environment


def test_a_typo_in_auth_required_does_not_switch_sign_in_off(monkeypatch, clean_environment):
    production(monkeypatch, AUTH_REQUIRED="flase")
    at = run("Home.py", SIGNED_OUT)
    assert [b.label for b in at.button] == ["Sign in with Google"]


# ---- the buttons --------------------------------------------------------------------------------------------------------

def test_signing_out_returns_to_the_sign_in_page(monkeypatch, clean_environment):
    production(monkeypatch)
    at = run("Home.py", FRIEND)
    assert "Check again" in [b.label for b in at.button]  # the page content is showing
    at.sidebar.button(key="sign_out").click().run()
    assert "Check again" not in [b.label for b in at.button]  # nothing more is rendered once Sign out is pressed
    at.run()  # the next run (the browser comes back after logging out) sees a signed-out user
    assert [b.label for b in at.button] == ["Sign in with Google"]


def test_a_refused_visitor_can_sign_out(monkeypatch, clean_environment):
    production(monkeypatch)
    at = run("Home.py", {**FRIEND, "email": "stranger@example.com"})
    at.button(key="denied_sign_out").click().run()
    at.run()
    assert [b.label for b in at.button] == ["Sign in with Google"]


def test_a_failing_google_sign_in_is_reported_not_crashed(monkeypatch, clean_environment):
    """Here there is no [auth] secrets file, so st.login itself raises. The visitor gets a plain message."""
    production(monkeypatch)
    at = run("Home.py", SIGNED_OUT)
    at.button[0].click().run()
    assert not at.exception
    assert any("Sign-in is not working" in e.value for e in at.error)


# ---- every page is guarded, in the right place -------------------------------------------------------------------------------

@pytest.mark.parametrize("page", PAGES)
def test_every_page_checks_the_login_straight_after_page_config_and_before_any_other_work(page):
    source = (DASHBOARD / page).read_text(encoding="utf-8")
    config = source.index("st.set_page_config(")
    guard = source.index("require_login()")
    assert config < guard
    assert not re.search(r"^\s*st\.(?!set_page_config)\w+\(", source[:guard], re.M), "Streamlit output before the login check"
    for risky in ("api_client.", "check_api(", "views."):
        for match in re.finditer(re.escape(risky), source):
            assert match.start() > guard, f"{risky} is used before the login check in {page}"


def test_a_new_page_cannot_be_forgotten():
    """Any page file added later must also call the gate."""
    found = [str(p.relative_to(DASHBOARD)).replace("\\", "/") for p in [DASHBOARD / "Home.py", *sorted((DASHBOARD / "pages").glob("*.py"))]]
    assert sorted(found) == sorted(PAGES)
