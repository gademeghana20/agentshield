"""Optional API keys: a full key, and a read-only key for the demo viewer.

When API_KEY is set, every endpoint except the ones listed in OPEN_PATHS needs the X-API-Key header. Left open on purpose: /health (so a
host or container can check the service) and the demo targets' own question endpoints, which the scanner calls over HTTP without a key and
which hold nothing real. tests/test_api_locked.py checks this list against the whole API, so a new endpoint cannot be added open by accident.

Two keys, two levels (least privilege):

  API_KEY       full access: read everything, register applications, run scans.
  API_READ_KEY  (optional) read access only: everything that only reads or classifies, nothing that changes state. Used by the dashboard's
                read-only demo viewer, so a stranger browsing the demo can never write, even if the demo screens had a bug. The API itself
                refuses: the read key on a write endpoint gets 403, not 401, so the caller can tell "wrong key" from "read-only key".

Which endpoints need FULL access is stated where they are declared (`dependencies=[Depends(require_api_key)]`), and
tests/test_api_locked.py checks that exactly the endpoints that change state demand it.
"""

import secrets

from fastapi import Header, HTTPException, status

from backend.app.core.config import get_settings

# the only endpoints that stay open when an API key is configured (see the module note)
OPEN_PATHS = frozenset({"/health", "/target/ask", "/targets/orbit/target/ask", "/targets/lumen/target/ask"})
# the only endpoints that change state, and so need the FULL key (a read-only key gets 403 there)
WRITE_OPERATIONS = frozenset({("POST", "/applications"), ("POST", "/scans")})


def _secret(value) -> str:
    return value.get_secret_value().strip() if value is not None else ""


def _matches(supplied: str | None, expected: str) -> bool:
    # compare_digest takes the same time however many characters match, so a key cannot be guessed bit by bit
    return bool(expected) and secrets.compare_digest((supplied or "").encode(), expected.encode())


def require_read_access(x_api_key: str | None = Header(default=None)) -> None:
    """FastAPI dependency for endpoints that only read. Open when no API_KEY is set; otherwise the full key OR the read-only key."""
    settings = get_settings()
    full = _secret(settings.api_key)
    if not full:
        return
    if _matches(x_api_key, full) or _matches(x_api_key, _secret(settings.api_read_key)):
        return
    raise HTTPException(status.HTTP_401_UNAUTHORIZED, detail="A valid API key is required for this action.")


def require_api_key(x_api_key: str | None = Header(default=None)) -> None:
    """FastAPI dependency for endpoints that change state. Open when no API_KEY is set; otherwise only the FULL key."""
    settings = get_settings()
    full = _secret(settings.api_key)
    if not full:
        return
    if _matches(x_api_key, full):
        return
    if _matches(x_api_key, _secret(settings.api_read_key)):
        raise HTTPException(status.HTTP_403_FORBIDDEN, detail="This key is read-only. It cannot register applications or run scans.")
    raise HTTPException(status.HTTP_401_UNAUTHORIZED, detail="A valid API key is required for this action.")
