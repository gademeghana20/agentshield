"""Build a provider from plain settings values. Every provider comes back wrapped in a spending guard."""

from collections.abc import Iterable

import httpx

from genai.providers.anthropic_provider import AnthropicProvider
from genai.providers.base import ProviderNotConfigured
from genai.providers.budget import BudgetedProvider
from genai.providers.offline import OfflineProvider

PROVIDERS = ("offline", "anthropic")


def build_provider(
    *,
    provider: str = "offline",
    model: str = "claude-haiku-5-5",
    api_key: str | None = None,
    timeout: float = 30.0,
    max_output_tokens: int = 1024,
    max_calls: int = 200,
    max_total_tokens: int | None = 200_000,
    allowed_hosts: Iterable[str] = ("api.anthropic.com",),
    transport: httpx.BaseTransport | None = None,
) -> BudgetedProvider:
    name = (provider or "").strip().lower()
    if name == "offline":
        inner = OfflineProvider()
    elif name == "anthropic":
        if not api_key:
            raise ProviderNotConfigured("LLM_PROVIDER is 'anthropic' but ANTHROPIC_API_KEY is not set")
        inner = AnthropicProvider(
            api_key, model, allowed_hosts=allowed_hosts, timeout=timeout,
            max_output_tokens=max_output_tokens, transport=transport,
        )
    else:
        raise ProviderNotConfigured(f"Unknown LLM provider {provider!r}. Choose one of: {', '.join(PROVIDERS)}")
    return BudgetedProvider(inner, max_calls=max_calls, max_total_tokens=max_total_tokens)
