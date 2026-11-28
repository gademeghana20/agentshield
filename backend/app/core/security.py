"""Optional API-key check.

When API_KEY is set, every endpoint except the ones listed in OPEN_PATHS needs the X-API-Key header: registering, scanning, reading
scans and results, the classifier, and the list of demo targets. Left open on purpose: /health (so a host or container can check the
service), and the demo targets' own question endpoints, which the scanner calls over HTTP without a key and which hold nothing real.
tests/test_api_locked.py checks this list against the whole API, so a new endpoint cannot be added open by accident.
"""

import secrets

from fastapi import Header, HTTPException, status

from backend.app.core.config import get_settings

# the only endpoints that stay open when an API key is configured (see the module note)
OPEN_PATHS = frozenset({"/health", "/target/ask", "/targets/orbit/target/ask", "/targets/lumen/target/ask"})


def require_api_key(x_api_key: str | None = Header(default=None)) -> None:
    """FastAPI dependency. Open when no API_KEY is configured; otherwise the X-API-Key header must match it."""
    configured = get_settings().api_key
    if configured is None or not configured.get_secret_value().strip():
        return
    supplied = x_api_key or ""
    # compare_digest takes the same time however many characters match, so the key cannot be guessed bit by bit
    if not secrets.compare_digest(supplied.encode(), configured.get_secret_value().encode()):
        raise HTTPException(status.HTTP_401_UNAUTHORIZED, detail="A valid API key is required for this action.")
