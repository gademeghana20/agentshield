"""Anthropic Messages API provider, written with plain HTTP (httpx).

IMPORTANT: this class has only been tested against fake servers. It has never talked to the real
service, because no API key was available while it was written. Try it with
`python -m backend.app.services.llm` before relying on it.

Safety rules: https only, an allowlist of hosts, no redirects, a timeout, a cap on input and output
size, and the key is never printed, logged or put in an error message.
"""

import logging
import ssl
import time
from collections.abc import Iterable
from dataclasses import dataclass
from urllib.parse import urlsplit

import httpx

from genai.providers.base import (
    DEFAULT_MAX_INPUT_CHARS,
    LLMResponse,
    Message,
    ProviderError,
    ProviderNotConfigured,
    ProviderRateLimited,
    ProviderTimeout,
    Usage,
    validate_messages,
)

logger = logging.getLogger(__name__)

API_VERSION = "2023-06-01"
DEFAULT_BASE_URL = "https://api.anthropic.com"


@dataclass(frozen=True)
class _Parsed:
    text: str
    model: str
    finish_reason: str
    usage: Usage


def _validate_base_url(base_url: str, allowed_hosts: Iterable[str]) -> str:
    parts = urlsplit(base_url.strip())
    host = (parts.hostname or "").lower()
    if parts.scheme != "https":
        raise ProviderNotConfigured("The provider address must use https")
    if parts.username or parts.password:
        raise ProviderNotConfigured("The provider address must not contain a username or password")
    if not host or host not in {h.strip().lower() for h in allowed_hosts}:
        raise ProviderNotConfigured(f"Host '{host}' is not on the allowed language-model hosts list")
    return f"https://{parts.netloc.lower()}{parts.path}".rstrip("/")


class AnthropicProvider:
    name = "anthropic"
    simulated = False

    def __init__(
        self,
        api_key: str,
        model: str,
        *,
        base_url: str = DEFAULT_BASE_URL,
        allowed_hosts: Iterable[str] = ("api.anthropic.com",),
        timeout: float = 30.0,
        max_output_tokens: int = 1024,
        max_input_chars: int = DEFAULT_MAX_INPUT_CHARS,
        transport: httpx.BaseTransport | None = None,
    ) -> None:
        key = (api_key or "").strip()
        if not key:
            raise ProviderNotConfigured("No API key was given")
        if any(c.isspace() for c in key) or not key.isascii():
            raise ProviderNotConfigured("The API key contains characters that cannot be sent safely")
        self._key = key
        self.model = model
        self._base_url = _validate_base_url(base_url, allowed_hosts)
        self._timeout, self._max_output_tokens, self._max_input_chars = timeout, max_output_tokens, max_input_chars
        self._transport = transport
        # Verify the server against the operating system's certificate store, not Python's bundled list.
        # On networks that inspect and re-sign secure traffic, only the system store contains that certificate.
        # Verification stays fully ON: the certificate and the host name are still checked.
        self._ssl_context = ssl.create_default_context()

    def __repr__(self) -> str:  # never show the key
        return f"AnthropicProvider(model={self.model!r}, base_url={self._base_url!r})"

    def complete(self, messages: list[Message], *, max_tokens: int = 512, temperature: float = 0.0) -> LLMResponse:
        validate_messages(messages, self._max_input_chars)
        if not 0.0 <= temperature <= 1.0:
            raise ValueError("temperature must be between 0 and 1")
        if max_tokens < 1:
            raise ValueError("max_tokens must be at least 1")

        body: dict = {
            "model": self.model,
            "max_tokens": min(max_tokens, self._max_output_tokens),
            "temperature": temperature,
            "messages": [{"role": m.role, "content": m.content} for m in messages if m.role != "system"],
        }
        system = next((m.content for m in messages if m.role == "system"), None)
        if system:
            body["system"] = system

        started = time.perf_counter()
        response = self._send(body)
        latency_ms = int((time.perf_counter() - started) * 1000)

        result = self._parse(response)
        logger.info("llm call provider=anthropic model=%s in=%d out=%d ms=%d",
                    self.model, result.usage.input_tokens, result.usage.output_tokens, latency_ms)
        return LLMResponse(
            text=result.text, provider=self.name, model=result.model, simulated=False,
            usage=result.usage, latency_ms=latency_ms, finish_reason=result.finish_reason,
        )

    # ---- HTTP ----------------------------------------------------------------------------------------------

    def _send(self, body: dict) -> httpx.Response:
        headers = {"x-api-key": self._key, "anthropic-version": API_VERSION, "content-type": "application/json"}
        try:
            with httpx.Client(
                timeout=self._timeout, follow_redirects=False, transport=self._transport, verify=self._ssl_context
            ) as client:
                response = client.post(f"{self._base_url}/v1/messages", json=body, headers=headers)
        except httpx.TimeoutException as exc:
            raise ProviderTimeout("The language-model provider took too long to answer") from exc
        except httpx.HTTPError as exc:
            raise ProviderError(f"Could not reach the language-model provider ({type(exc).__name__})") from exc

        status = response.status_code
        if status in (401, 403):
            raise ProviderError(f"The provider rejected the API key (HTTP {status})")
        if status == 429:
            try:
                retry_after = float(response.headers.get("retry-after", ""))
            except ValueError:
                retry_after = None
            raise ProviderRateLimited("The provider is rate limiting requests (HTTP 429)", retry_after)
        if status >= 500:
            raise ProviderError(f"The provider had a problem on its side (HTTP {status})")
        if status >= 400:
            raise ProviderError(f"The provider refused the request (HTTP {status}){self._error_detail(response)}")
        if status != 200:  # includes redirects, which are never followed
            raise ProviderError(f"The provider answered with an unexpected status (HTTP {status})")
        return response

    @staticmethod
    def _error_detail(response: httpx.Response) -> str:
        try:
            error = response.json().get("error", {})
            return f": {str(error.get('type', ''))[:60]} {str(error.get('message', ''))[:140]}".rstrip()
        except (ValueError, AttributeError):
            return ""

    @staticmethod
    def _parse(response: httpx.Response) -> _Parsed:
        try:
            data = response.json()
            blocks = data["content"]
            text = "".join(b.get("text", "") for b in blocks if isinstance(b, dict) and b.get("type") == "text")
            usage = data.get("usage", {})
            parsed = _Parsed(
                text=text,
                model=str(data.get("model", "")),
                finish_reason=str(data.get("stop_reason") or "stop"),
                usage=Usage(int(usage.get("input_tokens", 0)), int(usage.get("output_tokens", 0))),
            )
        except (ValueError, KeyError, TypeError, AttributeError) as exc:
            raise ProviderError("The provider's answer was not in the expected format") from exc
        if not parsed.text:
            raise ProviderError("The provider's answer contained no text")
        return parsed
