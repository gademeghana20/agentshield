"""Optional API-key check for the actions that change things (register an app, run a scan)."""

import secrets

from fastapi import Header, HTTPException, status

from backend.app.core.config import get_settings


def require_api_key(x_api_key: str | None = Header(default=None)) -> None:
    """FastAPI dependency. Open when no API_KEY is configured; otherwise the X-API-Key header must match it."""
    configured = get_settings().api_key
    if configured is None or not configured.get_secret_value().strip():
        return
    supplied = x_api_key or ""
    # compare_digest takes the same time however many characters match, so the key cannot be guessed bit by bit
    if not secrets.compare_digest(supplied.encode(), configured.get_secret_value().encode()):
        raise HTTPException(status.HTTP_401_UNAUTHORIZED, detail="A valid API key is required for this action.")
