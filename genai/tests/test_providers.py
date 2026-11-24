import threading

import pytest

from genai.providers import (
    BudgetedProvider,
    BudgetExceeded,
    Message,
    OfflineProvider,
    ProviderError,
    ScriptedProvider,
    Usage,
)
from genai.providers.base import validate_messages
from genai.providers.offline import DEFAULT_TEXT

U = lambda text="hello": Message("user", text)  # noqa: E731
A = lambda text="hi there": Message("assistant", text)  # noqa: E731
S = lambda text="be brief": Message("system", text)  # noqa: E731


# ---- messages -----------------------------------------------------------------------------------

@pytest.mark.parametrize("role, content", [("robot", "hi"), ("", "hi"), ("user", ""), ("user", "   \n"), ("user", None)])
def test_bad_messages_are_rejected(role, content):
    with pytest.raises(ValueError):
        Message(role, content)


def test_usage_total():
    assert Usage(3, 4).total == 7 and Usage().total == 0


@pytest.mark.parametrize(
    "messages, problem",
    [
        ([], "at least one"),
        ([S(), S("again"), U()], "only one system"),
        ([U(), S()], "only one system"),
        ([S()], "start and end with a user"),
        ([A()], "start and end with a user"),
        ([U(), A()], "start and end with a user"),
        ([A(), U()], "start and end with a user"),
        ([U(), U("again")], "alternate"),
        ([U(), A(), A("again"), U()], "alternate"),
    ],
)
def test_conversations_a_real_provider_would_refuse_are_rejected(messages, problem):
    with pytest.raises(ValueError, match=problem):
        validate_messages(messages)


@pytest.mark.parametrize("messages", [[U()], [S(), U()], [U(), A(), U()], [S(), U(), A(), U()]])
def test_valid_conversations_pass(messages):
    validate_messages(messages)


def test_overlong_conversations_are_rejected():
    with pytest.raises(ValueError, match="longer than 10"):
        validate_messages([U("x" * 11)], max_input_chars=10)


# ---- the offline stand-in -----------------------------------------------------------------------------

def test_offline_provider_is_marked_simulated_and_says_so():
    response = OfflineProvider().complete([U()])
    assert response.simulated is True and response.provider == "offline" and response.model == "offline-stub"
    assert response.text == DEFAULT_TEXT and "not written by an AI" in response.text
    assert response.usage.input_tokens >= 1 and response.usage.output_tokens >= 1


def test_offline_provider_is_deterministic_and_checks_its_input():
    provider = OfflineProvider()
    assert provider.complete([U("same")]) == provider.complete([U("same")])
    with pytest.raises(ValueError):
        provider.complete([A()])


def test_offline_provider_can_use_a_responder_but_stays_simulated():
    provider = OfflineProvider(responder=lambda messages: f"you said: {messages[-1].content}")
    response = provider.complete([U("ping")])
    assert response.text == "you said: ping" and response.simulated is True


def test_scripted_provider_plays_back_in_order_and_records_conversations():
    provider = ScriptedProvider(["one", "two"])
    assert provider.complete([U("a")]).text == "one"
    assert provider.complete([U("b")]).text == "two"
    assert [c[-1].content for c in provider.conversations] == ["a", "b"]
    with pytest.raises(ProviderError, match="no replies left"):
        provider.complete([U("c")])


def test_scripted_provider_is_simulated_and_validates_input():
    provider = ScriptedProvider(["x"])
    with pytest.raises(ValueError):
        provider.complete([A()])
    assert provider.complete([U()]).simulated is True


# ---- the spending guard -----------------------------------------------------------------------------------

class CountingProvider:
    name, model, simulated = "counting", "m", False

    def __init__(self, tokens=(10, 5), fail=False):
        self.calls, self.tokens, self.fail = 0, tokens, fail

    def complete(self, messages, *, max_tokens=512, temperature=0.0):
        self.calls += 1
        if self.fail:
            raise ProviderError("boom")
        from genai.providers import LLMResponse

        return LLMResponse("ok", self.name, self.model, False, Usage(*self.tokens))


def test_the_call_limit_stops_further_calls_without_touching_the_provider():
    inner = CountingProvider()
    guard = BudgetedProvider(inner, max_calls=3, max_total_tokens=None)
    for _ in range(3):
        guard.complete([U()])
    with pytest.raises(BudgetExceeded, match="call limit"):
        guard.complete([U()])
    assert inner.calls == 3 and guard.calls == 3 and guard.calls_left == 0


def test_failed_calls_still_count_because_they_can_be_billed():
    guard = BudgetedProvider(CountingProvider(fail=True), max_calls=2)
    for _ in range(2):
        with pytest.raises(ProviderError, match="boom"):
            guard.complete([U()])
    with pytest.raises(BudgetExceeded):
        guard.complete([U()])


def test_the_token_limit_stops_the_next_call():
    guard = BudgetedProvider(CountingProvider(tokens=(60, 40)), max_calls=100, max_total_tokens=150)
    guard.complete([U()])
    assert guard.tokens_used == 100
    guard.complete([U()])  # 100 < 150, so this one is still allowed
    assert guard.tokens_used == 200
    with pytest.raises(BudgetExceeded, match="token limit"):
        guard.complete([U()])


def test_the_guard_mirrors_the_inner_provider():
    guard = BudgetedProvider(OfflineProvider(), max_calls=5)
    assert (guard.name, guard.model, guard.simulated) == ("offline", "offline-stub", True)
    assert guard.complete([U()]).simulated is True


def test_a_budget_needs_at_least_one_call():
    with pytest.raises(ValueError):
        BudgetedProvider(OfflineProvider(), max_calls=0)


def test_the_call_limit_holds_across_threads():
    guard = BudgetedProvider(CountingProvider(), max_calls=10, max_total_tokens=None)
    outcomes = []

    def worker():
        try:
            guard.complete([U()])
            outcomes.append("ok")
        except BudgetExceeded:
            outcomes.append("blocked")

    threads = [threading.Thread(target=worker) for _ in range(40)]
    [t.start() for t in threads]
    [t.join() for t in threads]
    assert outcomes.count("ok") == 10 and outcomes.count("blocked") == 30
