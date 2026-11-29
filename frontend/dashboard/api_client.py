"""Small client the dashboard uses to talk to the AgentShield API.

No function here raises on network or API problems: failures come back with ok=False
and a short, readable message.
"""

import os
from dataclasses import dataclass, field
from typing import Any

import httpx


@dataclass
class HealthResult:
    ok: bool
    details: dict = field(default_factory=dict)
    error: str = ""


@dataclass
class ApiResult:
    ok: bool
    data: Any = None
    error: str = ""


def check_api(
    base_url: str,
    timeout: float = 3.0,
    transport: httpx.BaseTransport | None = None,
) -> HealthResult:
    """Call GET /health. Never raises: problems come back as ok=False with an error text."""
    try:
        with httpx.Client(base_url=base_url, timeout=timeout, transport=transport) as client:
            response = client.get("/health")
        response.raise_for_status()
        body = response.json()
    except httpx.HTTPStatusError as exc:
        try:
            body = exc.response.json()
        except ValueError:
            body = None
        details = body if isinstance(body, dict) else {}
        if details.get("schema") == "outdated":
            return HealthResult(ok=False, details=details, error="The database is out of date and needs updating")
        return HealthResult(ok=False, details=details, error=f"API answered with status {exc.response.status_code}")
    except httpx.HTTPError as exc:
        return HealthResult(ok=False, error=f"Could not reach the API ({type(exc).__name__})")
    except ValueError:
        return HealthResult(ok=False, error="API answered, but not with valid JSON")

    if not isinstance(body, dict) or body.get("status") != "ok":
        return HealthResult(ok=False, details=body if isinstance(body, dict) else {}, error="API reported a problem")
    return HealthResult(ok=True, details=body)


def _error_text(response: httpx.Response) -> str:
    """Turn an API error answer into one readable sentence."""
    try:
        detail = response.json().get("detail")
    except (ValueError, AttributeError):
        detail = None
    if isinstance(detail, str):
        return detail
    if isinstance(detail, list):
        messages = [str(item.get("msg", "")) for item in detail if isinstance(item, dict)]
        if any(messages):
            return "; ".join(m for m in messages if m)
    return f"The API answered with status {response.status_code}"


# The session-state key that marks a visitor as a demo viewer (set by login_gate). A stray flag can only LOWER privilege.
DEMO_FLAG = "demo_viewer"
# what a demo session may send besides reads: classifying a prompt, and starting a scan (the API itself allows the demo key to scan only
# the built-in demo chatbots). Every other request counts as a change, so a new endpoint is refused in a demo by default.
_DEMO_POSTS = frozenset({"/classify", "/scans"})
DEMO_REFUSAL = "This is a demo: adding your own chatbot needs sign-in."


def in_demo_session() -> bool:
    """True when the current Streamlit session is a demo viewer. Outside a Streamlit run (tests, scripts) it is False."""
    try:
        import streamlit as st
        from streamlit.runtime.scriptrunner import get_script_run_ctx

        return get_script_run_ctx() is not None and st.session_state.get(DEMO_FLAG) is True
    except Exception:
        return False


def _auth_headers() -> dict[str, str]:
    """The key this session may use. A demo viewer gets the READ-ONLY key and never the full one (no key at all if none is set)."""
    name = "API_READ_KEY" if in_demo_session() else "API_KEY"
    key = os.environ.get(name, "").strip()
    return {"X-API-Key": key} if key else {}


def _call(
    method: str,
    base_url: str,
    path: str,
    *,
    json: dict | None = None,
    params: dict | None = None,
    timeout: float = 10.0,
    transport: httpx.BaseTransport | None = None,
    as_text: bool = False,
) -> ApiResult:
    if in_demo_session() and method.upper() != "GET" and path not in _DEMO_POSTS:
        return ApiResult(ok=False, error=DEMO_REFUSAL)
    try:
        with httpx.Client(base_url=base_url, timeout=timeout, transport=transport) as client:
            response = client.request(method, path, json=json, params=params, headers=_auth_headers())
    except httpx.TimeoutException:
        return ApiResult(ok=False, error="The API took too long to answer")
    except httpx.HTTPError as exc:
        return ApiResult(ok=False, error=f"Could not reach the API ({type(exc).__name__})")
    if response.status_code >= 400:
        return ApiResult(ok=False, error=_error_text(response))
    if as_text:
        return ApiResult(ok=True, data=response.text)
    try:
        return ApiResult(ok=True, data=response.json())
    except ValueError:
        return ApiResult(ok=False, error="The API answered, but not with valid JSON")


def list_applications(base_url: str, **kwargs) -> ApiResult:
    return _call("GET", base_url, "/applications", **kwargs)


def list_demo_targets(base_url: str, **kwargs) -> ApiResult:
    """The built-in demo targets and the address to register for each (GET /targets)."""
    return _call("GET", base_url, "/targets", **kwargs)


def register_application(base_url: str, name: str, target_url: str, **kwargs) -> ApiResult:
    return _call("POST", base_url, "/applications", json={"name": name, "base_url": target_url}, **kwargs)


def list_scans(base_url: str, limit: int = 50, **kwargs) -> ApiResult:
    return _call("GET", base_url, "/scans", params={"limit": limit}, **kwargs)


def get_scan(base_url: str, scan_id: int, **kwargs) -> ApiResult:
    return _call("GET", base_url, f"/scans/{scan_id}", **kwargs)


def get_model_info(base_url: str, **kwargs) -> ApiResult:
    """Facts and evaluation results for the prompt classifier (GET /classify/model)."""
    return _call("GET", base_url, "/classify/model", **kwargs)


def get_change_control(base_url: str, **kwargs) -> ApiResult:
    """Registered version and latest regression check for the classifier (GET /classify/model/change-control)."""
    return _call("GET", base_url, "/classify/model/change-control", **kwargs)


def classify_prompt(base_url: str, text: str, **kwargs) -> ApiResult:
    """Ask the prompt classifier about one prompt (POST /classify)."""
    return _call("POST", base_url, "/classify", json={"text": text}, **kwargs)


def run_scan(base_url: str, application_id: int, timeout: float = 180.0, **kwargs) -> ApiResult:
    """Start a scan and wait for it to finish (it runs all tests in one go)."""
    return _call("POST", base_url, "/scans", json={"application_id": application_id}, timeout=timeout, **kwargs)


def get_trend(base_url: str, application_id: int, limit: int = 20, **kwargs) -> ApiResult:
    """The risk of an application's recent scans, oldest first (GET /scans/trend)."""
    return _call("GET", base_url, "/scans/trend", params={"application_id": application_id, "limit": limit}, **kwargs)


def compare_scans(base_url: str, baseline: int, candidate: int, **kwargs) -> ApiResult:
    """What changed between two scans (GET /scans/compare)."""
    return _call("GET", base_url, "/scans/compare", params={"baseline": baseline, "candidate": candidate}, **kwargs)


def get_scan_report(base_url: str, scan_id: int, **kwargs) -> ApiResult:
    """The Markdown report for one scan, as text (GET /scans/{id}/report)."""
    return _call("GET", base_url, f"/scans/{scan_id}/report", as_text=True, **kwargs)
