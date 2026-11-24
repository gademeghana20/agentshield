"""Builds the language-model provider from the settings, and a command to check that it works.

    python -m backend.app.services.llm

With the default settings (LLM_PROVIDER=offline) this makes no network call. With a real provider it
makes ONE tiny, billable call.
"""

import sys

import httpx

from backend.app.core.config import Settings, get_settings
from genai.providers import BudgetedProvider, Message, ProviderError, build_provider


def provider_from_settings(settings: Settings | None = None, transport: httpx.BaseTransport | None = None) -> BudgetedProvider:
    """A provider that follows the configured limits. Raises ProviderNotConfigured if it cannot be built."""
    s = settings or get_settings()
    return build_provider(
        provider=s.llm_provider,
        model=s.llm_model,
        api_key=s.anthropic_api_key.get_secret_value() if s.anthropic_api_key else None,
        timeout=s.llm_timeout_seconds,
        max_output_tokens=s.llm_max_output_tokens,
        max_calls=s.llm_max_calls_per_run,
        max_total_tokens=s.llm_max_total_tokens,
        allowed_hosts=s.llm_allowed_host_list,
        transport=transport,
    )


def main() -> int:
    try:
        provider = provider_from_settings()
        print(f"provider={provider.name} model={provider.model} simulated={provider.simulated} "
              f"(limits: {provider.max_calls} calls, {provider.max_total_tokens} tokens)")
        response = provider.complete([Message("user", "Reply with the single word: ok")], max_tokens=20)
    except ProviderError as exc:
        print(f"FAILED: {exc}")
        return 1
    print(f"reply: {response.text!r}")
    print(f"tokens: {response.usage.input_tokens} in, {response.usage.output_tokens} out; {response.latency_ms} ms")
    if response.simulated:
        print("NOTE: this reply was written by a script, not by an AI. Set LLM_PROVIDER and a key in .env to use a real model.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
