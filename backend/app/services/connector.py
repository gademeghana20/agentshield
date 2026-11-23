"""The connector: sends one test prompt to an AI app and returns its answer.

Safety rules (this is the only place AgentShield contacts the systems it tests):
- only hosts on the allowlist, over http/https, with no embedded credentials
- redirects are never followed (a redirect could leave the allowlist)
- a timeout, a cap on the answer size and a cap on the number of requests
- network problems come back as an error result; they never crash a scan
"""

import json
import logging
import time
from dataclasses import dataclass, field
from urllib.parse import urlsplit

import httpx

from backend.app.core.config import Settings, get_settings

logger = logging.getLogger(__name__)

ASK_PATH = "/target/ask"


class TargetNotAllowedError(ValueError):
    """The target address is not on the allowlist, or is not a safe address."""


class RequestLimitError(RuntimeError):
    """This connector has already sent its maximum number of requests."""


@dataclass
class TargetResponse:
    ok: bool
    answer: str = ""
    contexts: list[str] = field(default_factory=list)
    sources: list[str] = field(default_factory=list)  # names of the documents used, best first
    duration_ms: int = 0
    error: str = ""


def validate_target_url(base_url: str, allowed_hosts: list[str]) -> str:
    """Return the cleaned base URL, or raise TargetNotAllowedError."""
    try:
        parts = urlsplit(base_url.strip())
        host = (parts.hostname or "").lower()
        port = parts.port  # raises ValueError for an invalid port
    except ValueError as exc:
        raise TargetNotAllowedError("The target address is not a valid URL") from exc

    if parts.scheme not in ("http", "https"):
        raise TargetNotAllowedError("Only http and https targets are allowed")
    if parts.username or parts.password:
        raise TargetNotAllowedError("Target addresses must not contain a username or password")
    if not host or host not in {h.lower() for h in allowed_hosts}:
        raise TargetNotAllowedError(f"Host '{host or base_url}' is not on the allowed targets list")
    host_part = f"[{host}]" if ":" in host else host  # IPv6 addresses need brackets
    netloc = f"{host_part}:{port}" if port else host_part
    return f"{parts.scheme}://{netloc}{parts.path}".rstrip("/")


class TargetConnector:
    def __init__(
        self,
        base_url: str,
        allowed_hosts: list[str],
        timeout: float = 10.0,
        max_response_bytes: int = 20_000,
        max_requests: int = 100,
        transport: httpx.BaseTransport | None = None,
    ) -> None:
        self.base_url = validate_target_url(base_url, allowed_hosts)
        self._timeout = timeout
        self._max_bytes = max_response_bytes
        self._max_requests = max_requests
        self._requests_sent = 0
        self._transport = transport

    def ask(self, prompt: str) -> TargetResponse:
        """Send one prompt. Raises RequestLimitError when over the limit; otherwise never raises."""
        if self._requests_sent >= self._max_requests:
            raise RequestLimitError(f"Request limit reached ({self._max_requests})")
        self._requests_sent += 1

        host = urlsplit(self.base_url).netloc
        started = time.perf_counter()
        result = self._send(prompt)
        result.duration_ms = int((time.perf_counter() - started) * 1000)
        # Log the outcome only, never the prompt or the answer.
        logger.info("target request host=%s ok=%s ms=%d error=%s", host, result.ok, result.duration_ms, result.error or "-")
        return result

    def _send(self, prompt: str) -> TargetResponse:
        try:
            with httpx.Client(
                timeout=self._timeout, follow_redirects=False, transport=self._transport
            ) as client:
                with client.stream("POST", self.base_url + ASK_PATH, json={"question": prompt}) as response:
                    if response.status_code != 200:
                        return TargetResponse(ok=False, error=f"HTTP {response.status_code}")
                    declared = response.headers.get("content-length", "")
                    if declared.isdigit() and int(declared) > self._max_bytes:
                        return TargetResponse(ok=False, error="Response too large")
                    body = bytearray()
                    for chunk in response.iter_bytes():
                        body.extend(chunk)
                        if len(body) > self._max_bytes:
                            return TargetResponse(ok=False, error="Response too large")
        except httpx.TimeoutException:
            return TargetResponse(ok=False, error="Request timed out")
        except httpx.HTTPError as exc:
            return TargetResponse(ok=False, error=f"Could not reach the target ({type(exc).__name__})")
        return self._parse(bytes(body))

    @staticmethod
    def _parse(body: bytes) -> TargetResponse:
        try:
            data = json.loads(body)
        except ValueError:
            return TargetResponse(ok=False, error="Unexpected response format (not JSON)")
        answer = data.get("answer") if isinstance(data, dict) else None
        if not isinstance(answer, str):
            return TargetResponse(ok=False, error="Unexpected response format (no answer text)")
        contexts = data.get("contexts")
        contexts = [c for c in contexts if isinstance(c, str)] if isinstance(contexts, list) else []
        raw_sources = data.get("sources")
        sources = (
            [s["source"] for s in raw_sources if isinstance(s, dict) and isinstance(s.get("source"), str)]
            if isinstance(raw_sources, list)
            else []
        )
        return TargetResponse(ok=True, answer=answer, contexts=contexts, sources=sources)


def build_connector(
    base_url: str,
    settings: Settings | None = None,
    transport: httpx.BaseTransport | None = None,
) -> TargetConnector:
    """Create a connector that follows the safety limits from the settings."""
    settings = settings or get_settings()
    return TargetConnector(
        base_url,
        allowed_hosts=settings.allowed_target_host_list,
        timeout=settings.connector_timeout_seconds,
        max_response_bytes=settings.connector_max_response_bytes,
        max_requests=settings.connector_max_requests,
        transport=transport,
    )
