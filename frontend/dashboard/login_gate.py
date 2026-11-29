"""Sign-in for the dashboard: Google (through Streamlit's st.login) plus a list of email addresses allowed in.

Every page calls `require_login()` right after `st.set_page_config(...)` and before it shows or fetches anything. Streamlit pages
can each be opened directly by their address, so the check has to be on every page, not only on the home page.

How it decides (the rules are small on purpose):

  * Is sign-in REQUIRED?   Yes unless ENVIRONMENT=development. AUTH_REQUIRED=true or false overrides either way. So a public
                           deployment is locked by default, and your own laptop is open by default.
  * Is it CONFIGURED?      The four AUTH_* settings below (or a [auth] section in Streamlit's secrets file) are all present.
  * Required but not configured -> the page is locked for everyone ("fail closed"). A forgotten setting never opens the door.
  * Not signed in          -> a sign-in page with a Google button.
  * Signed in              -> allowed only if Google says the email is VERIFIED and it is on ALLOWED_EMAILS (case-insensitive).
                              An empty list lets nobody in.

Settings (environment variables on the dashboard; none of them belongs in the code or in Git):
  AUTH_GOOGLE_CLIENT_ID, AUTH_GOOGLE_CLIENT_SECRET   the OAuth client you create in your own Google account
  AUTH_COOKIE_SECRET                                 a long random value that signs the sign-in cookie
  AUTH_REDIRECT_URI                                  the dashboard's public address + /oauth2callback
  ALLOWED_EMAILS                                     comma-separated email addresses that may sign in
  AUTH_REQUIRED                                      optional: true / false to override the default above

Limits: this protects the dashboard. It does not protect the API (see the README), it knows nothing about roles (everyone on the list can do
everything), and everyone on the list shares one scan history.
"""

import logging
import os
import re
from collections.abc import Mapping
from dataclasses import dataclass

import streamlit as st
import style
from api_client import DEMO_FLAG

logger = logging.getLogger(__name__)

AUTH_VARIABLES = ("AUTH_GOOGLE_CLIENT_ID", "AUTH_GOOGLE_CLIENT_SECRET", "AUTH_COOKIE_SECRET", "AUTH_REDIRECT_URI")
_TRUE = {"1", "true", "yes", "on"}
_FALSE = {"0", "false", "no", "off"}


@dataclass(frozen=True)
class AuthSettings:
    required: bool
    configured: bool
    allowed_emails: frozenset[str]
    development: bool


def parse_emails(text: str | None) -> frozenset[str]:
    """Comma, semicolon or space separated addresses, lower-cased. Anything without an @ is ignored."""
    parts = re.split(r"[,;\s]+", (text or "").strip().lower())
    return frozenset(p for p in parts if "@" in p)


def is_allowed(email: str | None, email_verified: object, allowed: frozenset[str]) -> bool:
    """Only a verified address that is on the list gets in. `verified` must be exactly True (a string such as "false" is not)."""
    return bool(email) and email_verified is True and email.strip().lower() in allowed


def _secrets_have_auth() -> bool:
    try:
        section = st.secrets["auth"]
        return all(section.get(key) for key in ("client_id", "client_secret", "cookie_secret", "redirect_uri"))
    except Exception:  # no secrets file, or no [auth] section
        return False


def settings_from_env(env: Mapping[str, str] | None = None) -> AuthSettings:
    env = os.environ if env is None else env
    development = env.get("ENVIRONMENT", "development").strip().lower() == "development"
    override = env.get("AUTH_REQUIRED", "").strip().lower()
    required = (override in _TRUE) if override in _TRUE | _FALSE else not development  # an unreadable value falls back to the safe default
    configured = all(env.get(name, "").strip() for name in AUTH_VARIABLES) or _secrets_have_auth()
    return AuthSettings(required, configured, parse_emails(env.get("ALLOWED_EMAILS")), development)


def demo_enabled(env: Mapping[str, str] | None = None) -> bool:
    """The demo viewer is offered only when the operator switched it on (DEMO_VIEWER=true) AND set a read-only API key for it.
    With that key a visitor can read everything and scan the built-in demo chatbots, and nothing else (the API enforces it).

    Without the read-only key there is nothing safe for a demo session to use, so the demo stays off (fail closed).
    """
    env = os.environ if env is None else env
    return env.get("DEMO_VIEWER", "").strip().lower() in _TRUE and bool(env.get("API_READ_KEY", "").strip())


def is_demo() -> bool:
    """This session is a demo viewer: the demo is enabled and this visitor chose it."""
    return demo_enabled() and st.session_state.get(DEMO_FLAG) is True


def _demo_sidebar() -> None:
    with st.sidebar:
        st.markdown('<span class="as-badge neutral">Demo</span>', unsafe_allow_html=True)
        st.caption("You can scan the three demo chatbots and explore the results. Adding your own chatbot needs sign-in.")
        if st.button("Exit demo", key="exit_demo"):
            st.session_state.pop(DEMO_FLAG, None)
            st.rerun()


def _header() -> None:
    style.signed_out_chrome()
    st.title("AgentShield")
    st.caption("AI Security, Evaluation & Observability Platform")


def _locked(settings: AuthSettings) -> None:
    _header()
    st.error("Sign-in is not set up on this server, so the dashboard is locked.")
    if settings.development:
        st.info("Set " + ", ".join(AUTH_VARIABLES) + " and ALLOWED_EMAILS (see the README, 'Sign-in'), or set AUTH_REQUIRED=false for local use.")
    logger.warning("dashboard is locked: sign-in is required but not configured")
    st.stop()


def _sign_in_page(google: bool = True) -> None:
    """The page for a visitor who is not in. `google=False` is a demo-only server (sign-in is not set up, but the demo is on)."""
    style.signed_out_chrome()
    left, right = st.columns([1.15, 1], gap="large")
    left.markdown(style.brand_panel(), unsafe_allow_html=True)
    with right:
        st.markdown('<div class="as-signin-card"></div>', unsafe_allow_html=True)
        if google:
            st.subheader("Sign in")
            st.write("Use your Google account. Access is limited to people on the invitation list.")
            if st.button("Sign in with Google", type="primary", use_container_width=True):
                try:
                    st.login()
                except Exception:
                    logger.exception("st.login failed")
                    st.error("Sign-in is not working on this server. Please tell the owner.")
            st.caption("AgentShield only sees your name and verified email address.")
        else:
            st.subheader("Welcome")
            st.write("Signing in is not available on this server, but you can try the demo.")
        if demo_enabled():
            st.markdown("---")
            st.caption("Just looking?")
            if st.button("Try the demo", use_container_width=True, key="enter_demo"):
                st.session_state[DEMO_FLAG] = True  # a demo session only ever gets the read-only (demo) key (see api_client)
                st.rerun()
    st.stop()


def _denied_page(email: str) -> None:
    _header()
    st.error("This account is not on the access list.")
    st.write(f"You are signed in as **{email}**. Ask the owner to add this address, or sign in with a different Google account.")
    if st.button("Sign out", key="denied_sign_out"):
        st.logout()
        st.stop()
    logger.info("sign-in refused: account not on the access list")
    st.stop()


def require_login() -> dict | None:
    """Call at the top of every page. Stops the page for anyone who may not see it; returns the user (None when sign-in is off)."""
    settings = settings_from_env()
    if not settings.required:
        return None
    if not demo_enabled():
        st.session_state.pop(DEMO_FLAG, None)  # a leftover demo flag must not follow a visitor into a normal session
    if is_demo():
        _demo_sidebar()
        return {"role": "demo"}
    if not settings.configured:
        if demo_enabled():
            _sign_in_page(google=False)  # stops: a demo-only server
        _locked(settings)  # stops
    user = st.user.to_dict()
    if not user.get("is_logged_in"):
        _sign_in_page()  # stops
    email = str(user.get("email") or "")
    if not is_allowed(email, user.get("email_verified"), settings.allowed_emails):
        _denied_page(email or "an account without a verified email")  # stops
    with st.sidebar:
        st.caption(f"Signed in as {user.get('name') or email}")
        if st.button("Sign out", key="sign_out"):
            st.logout()
            st.stop()  # show nothing more in this run; the browser is being sent to the logout address
    return user
