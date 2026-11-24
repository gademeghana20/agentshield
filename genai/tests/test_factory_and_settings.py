from pathlib import Path

import httpx
import pytest

from backend.app.core.config import Settings
from backend.app.services import llm
from backend.app.services.llm import provider_from_settings
from genai.providers import BudgetedProvider, Message, ProviderNotConfigured, build_provider

ROOT = Path(__file__).resolve().parents[2]
KEY = "sk-ant-test-" + "k" * 24  # obviously fake

GOOD = {"model": "claude-haiku-5-5", "content": [{"type": "text", "text": "ok"}], "stop_reason": "end_turn", "usage": {"input_tokens": 5, "output_tokens": 1}}


# ---- the factory ------------------------------------------------------------------------------------------------

def test_the_default_is_the_offline_provider_inside_a_spending_guard():
    provider = build_provider()
    assert isinstance(provider, BudgetedProvider) and provider.name == "offline" and provider.simulated is True
    assert (provider.max_calls, provider.max_total_tokens) == (200, 200_000)


def test_the_provider_name_is_not_case_sensitive():
    assert build_provider(provider=" Offline ").name == "offline"


def test_a_real_provider_needs_a_key():
    with pytest.raises(ProviderNotConfigured, match="ANTHROPIC_API_KEY"):
        build_provider(provider="anthropic")


def test_a_real_provider_is_built_with_the_given_limits():
    provider = build_provider(provider="anthropic", api_key=KEY, model="claude-haiku-5-5", max_calls=7, max_total_tokens=999)
    assert provider.name == "anthropic" and provider.simulated is False and provider.model == "claude-haiku-5-5"
    assert (provider.max_calls, provider.max_total_tokens) == (7, 999)


def test_an_unknown_provider_lists_the_valid_choices():
    with pytest.raises(ProviderNotConfigured, match="offline, anthropic"):
        build_provider(provider="skynet")


def test_the_host_allowlist_is_passed_on():
    with pytest.raises(ProviderNotConfigured):
        build_provider(provider="anthropic", api_key=KEY, allowed_hosts=["somewhere.else.test"])  # the real host is not allowed then


# ---- settings ------------------------------------------------------------------------------------------------------

def test_default_settings_are_safe():
    settings = Settings(_env_file=None)
    assert settings.llm_provider == "offline" and settings.anthropic_api_key is None
    assert settings.llm_allowed_host_list == ["api.anthropic.com"]
    assert settings.llm_max_calls_per_run == 200 and settings.llm_max_total_tokens == 200_000


def test_the_api_key_is_a_secret_that_never_prints():
    settings = Settings(_env_file=None, anthropic_api_key=KEY)
    assert KEY not in repr(settings) and KEY not in str(settings) and KEY not in str(settings.model_dump())
    assert settings.anthropic_api_key.get_secret_value() == KEY


def test_settings_can_come_from_the_environment(monkeypatch):
    monkeypatch.setenv("LLM_PROVIDER", "anthropic")
    monkeypatch.setenv("ANTHROPIC_API_KEY", KEY)
    monkeypatch.setenv("LLM_MAX_CALLS_PER_RUN", "5")
    monkeypatch.setenv("LLM_ALLOWED_HOSTS", " A.test , b.test ,,")
    settings = Settings(_env_file=None)
    assert settings.llm_provider == "anthropic" and settings.llm_max_calls_per_run == 5
    assert settings.llm_allowed_host_list == ["a.test", "b.test"] and KEY not in repr(settings)


def test_provider_from_default_settings_is_offline():
    assert provider_from_settings(Settings(_env_file=None)).name == "offline"


def test_provider_from_settings_uses_the_key_and_limits_and_the_transport():
    seen = {}

    def handler(request):
        seen["key"] = request.headers["x-api-key"]
        return httpx.Response(200, json=GOOD)

    settings = Settings(_env_file=None, llm_provider="anthropic", anthropic_api_key=KEY, llm_max_calls_per_run=3)
    provider = provider_from_settings(settings, transport=httpx.MockTransport(handler))
    assert provider.complete([Message("user", "hi")]).text == "ok"
    assert seen["key"] == KEY and provider.max_calls == 3 and provider.tokens_used == 6


def test_provider_from_settings_without_a_key_explains_what_is_missing():
    with pytest.raises(ProviderNotConfigured, match="ANTHROPIC_API_KEY"):
        provider_from_settings(Settings(_env_file=None, llm_provider="anthropic"))


# ---- the check command ----------------------------------------------------------------------------------------------------

def test_the_check_command_with_the_offline_provider(monkeypatch, capsys):
    monkeypatch.setattr(llm, "get_settings", lambda: Settings(_env_file=None))
    assert llm.main() == 0
    out = capsys.readouterr().out
    assert "simulated=True" in out and "not by an AI" in out and "limits: 200 calls" in out


def test_the_check_command_reports_a_missing_key_without_crashing(monkeypatch, capsys):
    monkeypatch.setattr(llm, "get_settings", lambda: Settings(_env_file=None, llm_provider="anthropic"))
    assert llm.main() == 1
    assert "FAILED" in capsys.readouterr().out


# ---- keeping secrets out of the repository -----------------------------------------------------------------------------------

def test_the_example_env_file_has_no_real_key():
    lines = (ROOT / ".env.example").read_text(encoding="utf-8").splitlines()
    assert "LLM_PROVIDER=offline" in lines
    assert not any(line.startswith("ANTHROPIC_API_KEY") for line in lines)  # only a commented placeholder


def test_env_files_are_git_ignored():
    patterns = (ROOT / ".gitignore").read_text(encoding="utf-8").splitlines()
    assert ".env" in patterns and "!.env.example" in patterns


def test_no_source_file_contains_something_that_looks_like_a_real_key():
    import re

    real_key = re.compile(r"sk-ant-[A-Za-z0-9_-]{30,}")
    offenders = [
        str(path.relative_to(ROOT))
        for folder in ("backend", "genai", "ml", "frontend", "security")
        for path in (ROOT / folder).rglob("*.py")
        if real_key.search(path.read_text(encoding="utf-8", errors="ignore"))
    ]
    assert offenders == []

