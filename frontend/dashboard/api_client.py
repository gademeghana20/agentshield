"""Small client the dashboard uses to talk to the AgentShield API."""

from dataclasses import dataclass, field

import httpx


@dataclass
class HealthResult:
    ok: bool
    details: dict = field(default_factory=dict)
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
        return HealthResult(ok=False, error=f"API answered with status {exc.response.status_code}")
    except httpx.HTTPError as exc:
        return HealthResult(ok=False, error=f"Could not reach the API ({type(exc).__name__})")
    except ValueError:
        return HealthResult(ok=False, error="API answered, but not with valid JSON")

    if not isinstance(body, dict) or body.get("status") != "ok":
        return HealthResult(ok=False, details=body if isinstance(body, dict) else {}, error="API reported a problem")
    return HealthResult(ok=True, details=body)
