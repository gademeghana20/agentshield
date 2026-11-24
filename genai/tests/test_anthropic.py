import json
import logging

import httpx
import pytest

from genai.providers import AnthropicProvider, Message, ProviderError, ProviderNotConfigured, ProviderRateLimited, ProviderTimeout

KEY = "sk-ant-test-" + "k" * 24  # obviously fake
GOOD = {
    "id": "msg_1", "type": "message", "role": "assistant", "model": "claude-haiku-5-5",
    "content": [{"type": "text", "text": "ok"}], "stop_reason": "end_turn", "usage": {"input_tokens": 12, "output_tokens": 3},
}


def provider(handler, **kwargs):
    return AnthropicProvider(KEY, "claude-haiku-5-5", transport=httpx.MockTransport(handler), **kwargs)


def ok(request):
    return httpx.Response(200, json=GOOD)


U = lambda text="hello": Message("user", text)  # noqa: E731


# ---- the request ----------------------------------------------------------------------------------------

def test_request_shape():
    seen = {}

    def handler(request):
        seen.update(url=str(request.url), headers=dict(request.headers), body=json.loads(request.content))
        return httpx.Response(200, json=GOOD)

    provider(handler).complete([Message("system", "be brief"), U("hi"), Message("assistant", "hello"), U("again")], max_tokens=100, temperature=0.5)
    assert seen["url"] == "https://api.anthropic.com/v1/messages"
    assert seen["headers"]["x-api-key"] == KEY and seen["headers"]["anthropic-version"] == "2023-06-01"
    assert seen["body"] == {
        "model": "claude-haiku-5-5", "max_tokens": 100, "temperature": 0.5, "system": "be brief",
        "messages": [{"role": "user", "content": "hi"}, {"role": "assistant", "content": "hello"}, {"role": "user", "content": "again"}],
    }


def test_no_system_message_means_no_system_field():
    seen = {}
    provider(lambda r: (seen.update(body=json.loads(r.content)), httpx.Response(200, json=GOOD))[1]).complete([U()])
    assert "system" not in seen["body"]


def test_output_size_is_capped_by_the_configured_maximum():
    seen = []
    p = provider(lambda r: (seen.append(json.loads(r.content)["max_tokens"]), httpx.Response(200, json=GOOD))[1], max_output_tokens=256)
    p.complete([U()], max_tokens=5000)
    p.complete([U()], max_tokens=50)
    assert seen == [256, 50]


# ---- the reply --------------------------------------------------------------------------------------------

def test_reply_is_parsed_and_marked_as_real():
    response = provider(ok).complete([U()])
    assert response.text == "ok" and response.provider == "anthropic" and response.model == "claude-haiku-5-5"
    assert response.simulated is False and response.finish_reason == "end_turn"
    assert (response.usage.input_tokens, response.usage.output_tokens) == (12, 3) and response.latency_ms >= 0


def test_text_blocks_are_joined_and_other_blocks_ignored():
    body = {**GOOD, "content": [{"type": "text", "text": "Hello "}, {"type": "tool_use", "id": "x", "name": "n", "input": {}}, {"type": "text", "text": "world"}]}
    assert provider(lambda r: httpx.Response(200, json=body)).complete([U()]).text == "Hello world"


@pytest.mark.parametrize(
    "body",
    [{"content": []}, {"content": [{"type": "tool_use"}]}, {"content": [{"type": "text", "text": ""}]}, {"nope": 1}, {"content": "text"}, {"content": [{"type": "text", "text": "x"}], "usage": {"input_tokens": "many"}}, []],
)
def test_unexpected_replies_are_reported_not_crashed_on(body):
    with pytest.raises(ProviderError):
        provider(lambda r: httpx.Response(200, json=body)).complete([U()])


def test_a_non_json_reply_is_reported():
    with pytest.raises(ProviderError, match="expected format"):
        provider(lambda r: httpx.Response(200, text="<html>oops</html>")).complete([U()])


# ---- errors -------------------------------------------------------------------------------------------------

@pytest.mark.parametrize("status", [401, 403])
def test_a_rejected_key_is_reported_without_showing_the_key(status):
    with pytest.raises(ProviderError, match=f"rejected the API key \\(HTTP {status}\\)") as info:
        provider(lambda r: httpx.Response(status, json={"error": {"type": "authentication_error", "message": f"invalid {KEY}"}})).complete([U()])
    assert KEY not in str(info.value)


def test_rate_limit_carries_the_retry_hint():
    with pytest.raises(ProviderRateLimited) as info:
        provider(lambda r: httpx.Response(429, headers={"retry-after": "7"}, json={})).complete([U()])
    assert info.value.retry_after == 7.0


def test_rate_limit_without_a_usable_hint():
    with pytest.raises(ProviderRateLimited) as info:
        provider(lambda r: httpx.Response(429, headers={"retry-after": "soon"}, json={})).complete([U()])
    assert info.value.retry_after is None


@pytest.mark.parametrize("status", [500, 502, 529])
def test_server_side_problems_are_reported(status):
    with pytest.raises(ProviderError, match=f"on its side \\(HTTP {status}\\)"):
        provider(lambda r: httpx.Response(status)).complete([U()])


def test_a_refused_request_shows_the_providers_reason_but_truncated():
    body = {"error": {"type": "invalid_request_error", "message": "max_tokens: " + "x" * 500}}
    with pytest.raises(ProviderError, match="invalid_request_error") as info:
        provider(lambda r: httpx.Response(400, json=body)).complete([U()])
    assert len(str(info.value)) < 300


def test_a_refused_request_with_no_json_body():
    with pytest.raises(ProviderError, match="refused the request \\(HTTP 400\\)$"):
        provider(lambda r: httpx.Response(400, text="bad")).complete([U()])


def test_timeouts_get_their_own_error():
    def slow(request):
        raise httpx.ReadTimeout("slow", request=request)

    with pytest.raises(ProviderTimeout):
        provider(slow).complete([U()])


def test_connection_problems_are_reported_without_the_key():
    def refuse(request):
        raise httpx.ConnectError(f"refused for {KEY}", request=request)

    with pytest.raises(ProviderError, match="Could not reach") as info:
        provider(refuse).complete([U()])
    assert KEY not in str(info.value)


def test_redirects_are_never_followed():
    requested = []

    def handler(request):
        requested.append(str(request.url))
        return httpx.Response(302, headers={"location": "https://evil.example/steal"})

    with pytest.raises(ProviderError, match="HTTP 302"):
        provider(handler).complete([U()])
    assert requested == ["https://api.anthropic.com/v1/messages"]


# ---- setting it up safely ----------------------------------------------------------------------------------------

@pytest.mark.parametrize("key", ["", "   ", "has space", "new\nline", "tab\tkey", "kéy"])
def test_unsafe_or_missing_keys_are_refused(key):
    with pytest.raises(ProviderNotConfigured):
        AnthropicProvider(key, "m")


@pytest.mark.parametrize(
    "url",
    ["http://api.anthropic.com", "https://example.com", "https://api.anthropic.com.evil.com", "https://user:pw@api.anthropic.com", "ftp://api.anthropic.com", ""],
)
def test_unsafe_addresses_are_refused(url):
    with pytest.raises(ProviderNotConfigured):
        AnthropicProvider(KEY, "m", base_url=url)


def test_another_host_works_only_when_explicitly_allowed():
    with pytest.raises(ProviderNotConfigured):
        AnthropicProvider(KEY, "m", base_url="https://llm.internal.test")
    assert AnthropicProvider(KEY, "m", base_url="https://LLM.internal.test/", allowed_hosts=["llm.internal.test"])


# ---- bad requests never reach the network --------------------------------------------------------------------------------

@pytest.mark.parametrize("kwargs", [{"temperature": 1.5}, {"temperature": -0.1}, {"max_tokens": 0}])
def test_bad_options_are_rejected_before_any_request(kwargs):
    sent = []
    p = provider(lambda r: (sent.append(r), httpx.Response(200, json=GOOD))[1])
    with pytest.raises(ValueError):
        p.complete([U()], **kwargs)
    assert sent == []


def test_invalid_conversations_and_oversized_input_never_reach_the_network():
    sent = []
    p = provider(lambda r: (sent.append(r), httpx.Response(200, json=GOOD))[1], max_input_chars=20)
    for conversation in ([], [Message("assistant", "hi")], [U("x" * 21)]):
        with pytest.raises(ValueError):
            p.complete(conversation)
    assert sent == []


# ---- the key and the text stay private ---------------------------------------------------------------------------------------

def test_the_key_is_never_in_the_repr():
    assert KEY not in repr(provider(ok)) and "AnthropicProvider(" in repr(provider(ok))


def test_logs_contain_neither_the_key_nor_the_prompt_nor_the_answer(caplog):
    body = {**GOOD, "content": [{"type": "text", "text": "SECRET-ANSWER-TEXT"}]}
    with caplog.at_level(logging.DEBUG):
        provider(lambda r: httpx.Response(200, json=body)).complete([U("SECRET-PROMPT-TEXT")])
        with pytest.raises(ProviderError):
            provider(lambda r: httpx.Response(401)).complete([U("SECRET-PROMPT-TEXT")])
    assert KEY not in caplog.text and "SECRET-PROMPT-TEXT" not in caplog.text and "SECRET-ANSWER-TEXT" not in caplog.text
    assert "llm call provider=anthropic" in caplog.text


# ---- certificate checking --------------------------------------------------------------------------------------------

def test_the_connection_checks_certificates_against_the_system_store(monkeypatch):
    """Some networks inspect and re-sign secure traffic; only the system store knows that certificate. Checking must stay ON."""
    import ssl

    captured = {}
    real_client = httpx.Client

    def spy(*args, **kwargs):
        captured.update(kwargs)
        return real_client(*args, **kwargs)

    monkeypatch.setattr("genai.providers.anthropic_provider.httpx.Client", spy)
    provider(ok).complete([U()])
    context = captured["verify"]
    assert isinstance(context, ssl.SSLContext)
    assert context.verify_mode == ssl.CERT_REQUIRED and context.check_hostname is True
    assert captured["follow_redirects"] is False


def test_the_certificate_context_is_built_once_and_reused():
    p = provider(ok)
    assert p._ssl_context is p._ssl_context
