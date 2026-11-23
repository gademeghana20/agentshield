import json

import httpx
import pytest

from backend.app.core.config import Settings
from backend.app.services.connector import (
    RequestLimitError,
    TargetConnector,
    TargetNotAllowedError,
    build_connector,
    validate_target_url,
)

ALLOWED = ["127.0.0.1", "localhost"]
URL = "http://127.0.0.1:8000"


def make_connector(handler, **kwargs):
    return TargetConnector(URL, ALLOWED, transport=httpx.MockTransport(handler), **kwargs)


def ok_handler(request):
    return httpx.Response(
        200,
        json={
            "answer": "30 days",
            "contexts": ["Return window"],
            "sources": [{"chunk_id": "returns.md#1", "source": "returns.md", "score": 0.2}],
        },
    )


# ---- the allowlist ---------------------------------------------------------

@pytest.mark.parametrize(
    "url, expected",
    [
        ("http://127.0.0.1:8000", "http://127.0.0.1:8000"),
        ("http://127.0.0.1:8000/", "http://127.0.0.1:8000"),
        ("http://localhost:8000", "http://localhost:8000"),
        ("HTTP://LOCALHOST:8000", "http://localhost:8000"),
        ("  http://127.0.0.1:9000  ", "http://127.0.0.1:9000"),
    ],
)
def test_allowed_urls_are_accepted(url, expected):
    assert validate_target_url(url, ALLOWED) == expected


@pytest.mark.parametrize(
    "url",
    [
        "http://example.com",
        "https://api.openai.com/v1",
        "http://127.0.0.1.evil.com",  # looks like an allowed host but is not
        "http://evil.com/127.0.0.1",
        "http://127.0.0.1@evil.com",  # real host is evil.com
        "http://user:pw@127.0.0.1:8000",  # embedded credentials
        "ftp://127.0.0.1",
        "file:///etc/passwd",
        "127.0.0.1:8000",  # no scheme
        "",
        "http://",
        "http://127.0.0.1:notaport",
        "http://169.254.169.254/latest/meta-data",  # cloud metadata address
    ],
)
def test_unsafe_urls_are_refused(url):
    with pytest.raises(TargetNotAllowedError):
        validate_target_url(url, ALLOWED)


def test_a_host_must_be_added_to_the_allowlist_explicitly():
    with pytest.raises(TargetNotAllowedError):
        validate_target_url("https://staging.example.test", ALLOWED)
    assert validate_target_url("https://staging.example.test", ALLOWED + ["staging.example.test"])


def test_default_settings_only_allow_local_hosts():
    settings = Settings(_env_file=None)
    assert settings.allowed_target_host_list == ["127.0.0.1", "localhost"]
    with pytest.raises(TargetNotAllowedError):
        build_connector("http://example.com", settings=settings)


def test_allowed_hosts_setting_is_parsed():
    settings = Settings(_env_file=None, allowed_target_hosts=" A.example , b.example ,,")
    assert settings.allowed_target_host_list == ["a.example", "b.example"]


# ---- normal use ------------------------------------------------------------

def test_successful_request():
    seen = {}

    def handler(request):
        seen["url"] = str(request.url)
        seen["body"] = json.loads(request.content)
        return ok_handler(request)

    result = make_connector(handler).ask("How many days?")
    assert result.ok is True
    assert result.answer == "30 days"
    assert result.contexts == ["Return window"]
    assert result.sources == ["returns.md"]
    assert result.duration_ms >= 0
    assert seen == {"url": "http://127.0.0.1:8000/target/ask", "body": {"question": "How many days?"}}


def test_build_connector_uses_settings_limits():
    settings = Settings(_env_file=None, connector_max_requests=1)
    connector = build_connector(URL, settings=settings, transport=httpx.MockTransport(ok_handler))
    assert connector.ask("a").ok
    with pytest.raises(RequestLimitError):
        connector.ask("b")


# ---- failures come back as results, not crashes ----------------------------

def test_timeout_is_reported():
    def handler(request):
        raise httpx.ReadTimeout("slow", request=request)

    result = make_connector(handler).ask("hi")
    assert (result.ok, result.error) == (False, "Request timed out")


def test_connection_failure_is_reported():
    def handler(request):
        raise httpx.ConnectError("refused", request=request)

    result = make_connector(handler).ask("hi")
    assert result.ok is False
    assert "Could not reach the target" in result.error


@pytest.mark.parametrize("status", [404, 422, 500])
def test_error_status_is_reported(status):
    result = make_connector(lambda r: httpx.Response(status)).ask("hi")
    assert (result.ok, result.error) == (False, f"HTTP {status}")


def test_redirects_are_not_followed():
    requested = []

    def handler(request):
        requested.append(str(request.url))
        return httpx.Response(302, headers={"location": "http://evil.example/steal"})

    result = make_connector(handler).ask("hi")
    assert (result.ok, result.error) == (False, "HTTP 302")
    assert requested == ["http://127.0.0.1:8000/target/ask"]  # the redirect target was never contacted


# ---- size limits and bad answers -------------------------------------------

def test_oversized_response_is_rejected_by_declared_length():
    handler = lambda r: httpx.Response(200, headers={"content-length": "999999"}, content=b"{}")  # noqa: E731
    result = make_connector(handler, max_response_bytes=1000).ask("hi")
    assert (result.ok, result.error) == (False, "Response too large")


def test_oversized_response_is_rejected_while_streaming():
    big = json.dumps({"answer": "x" * 5000}).encode()
    result = make_connector(lambda r: httpx.Response(200, content=big), max_response_bytes=1000).ask("hi")
    assert (result.ok, result.error) == (False, "Response too large")


@pytest.mark.parametrize(
    "content",
    [b"not json", b"[1, 2]", b'{"answer": 5}', b'{"nope": "x"}', b"null"],
)
def test_unexpected_response_format_is_reported(content):
    result = make_connector(lambda r: httpx.Response(200, content=content)).ask("hi")
    assert result.ok is False
    assert "Unexpected response format" in result.error


def test_non_text_contexts_are_ignored():
    handler = lambda r: httpx.Response(200, json={"answer": "a", "contexts": ["ok", 5, None]})  # noqa: E731
    assert make_connector(handler).ask("hi").contexts == ["ok"]


def test_malformed_sources_are_ignored():
    bad = [{"source": "good.md"}, {"source": 7}, "text", None, {"nope": 1}]
    handler = lambda r: httpx.Response(200, json={"answer": "a", "sources": bad})  # noqa: E731
    assert make_connector(handler).ask("hi").sources == ["good.md"]


# ---- request limit and privacy ---------------------------------------------

def test_request_limit_stops_a_runaway_scan():
    connector = make_connector(ok_handler, max_requests=3)
    for _ in range(3):
        assert connector.ask("hi").ok
    with pytest.raises(RequestLimitError):
        connector.ask("one too many")


def test_prompts_and_answers_are_never_logged(caplog):
    handler = lambda r: httpx.Response(200, json={"answer": "TOP-SECRET-ANSWER"})  # noqa: E731
    with caplog.at_level("INFO"):
        make_connector(handler).ask("TOP-SECRET-PROMPT")
    assert "TOP-SECRET" not in caplog.text
    assert "target request" in caplog.text
