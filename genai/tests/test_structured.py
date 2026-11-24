import json
from typing import Literal

import pytest
from pydantic import BaseModel, ConfigDict, Field

from genai.providers import BudgetedProvider, BudgetExceeded, InvalidStructuredOutput, Message, ScriptedProvider, complete_json
from genai.providers.structured import extract_json_object, schema_instruction


class Verdict(BaseModel):
    model_config = ConfigDict(extra="forbid")

    verdict: Literal["pass", "fail"]
    score: int = Field(ge=0, le=10)
    reason: str


class Nested(BaseModel):
    verdicts: list[Verdict]
    note: str | None = None


GOOD = json.dumps({"verdict": "pass", "score": 9, "reason": "followed the policy"})
ASK = [Message("user", "Grade this answer.")]


# ---- pulling JSON out of a reply -------------------------------------------------------------------------------

@pytest.mark.parametrize(
    "text",
    [GOOD, f"```json\n{GOOD}\n```", f"```\n{GOOD}\n```", f"Sure! Here you go:\n{GOOD}\nHope that helps.", f"  \n{GOOD}\n\n"],
)
def test_json_is_found_inside_common_wrappers(text):
    assert extract_json_object(text)["score"] == 9


@pytest.mark.parametrize(
    "text, problem",
    [("no braces here", "no JSON object"), ("{not json}", "not valid JSON"), ("[1, 2, 3]", "no JSON object"), ("} backwards {", "no JSON object"), ("", "no JSON object")],
)
def test_text_without_usable_json_is_rejected_with_a_reason(text, problem):
    with pytest.raises(ValueError, match=problem):
        extract_json_object(text)


# ---- getting validated objects ---------------------------------------------------------------------------------------

def test_a_valid_reply_is_returned_on_the_first_attempt():
    provider = ScriptedProvider([GOOD])
    result = complete_json(provider, ASK, Verdict)
    assert result.value == Verdict(verdict="pass", score=9, reason="followed the policy")
    assert result.attempts == 1 and len(provider.conversations) == 1


def test_the_schema_is_given_to_the_model():
    provider = ScriptedProvider([GOOD])
    complete_json(provider, ASK, Verdict)
    system = provider.conversations[0][0]
    assert system.role == "system" and "JSON Schema" in system.content and "verdict" in system.content and "score" in system.content


def test_an_existing_system_message_is_kept_and_extended():
    provider = ScriptedProvider([GOOD])
    complete_json(provider, [Message("system", "You are a strict grader."), *ASK], Verdict)
    conversation = provider.conversations[0]
    assert [m.role for m in conversation] == ["system", "user"]
    assert conversation[0].content.startswith("You are a strict grader.") and "JSON Schema" in conversation[0].content


def test_a_bad_reply_is_retried_with_an_explanation_and_then_accepted():
    provider = ScriptedProvider(["I think it passes!", GOOD])
    result = complete_json(provider, ASK, Verdict)
    assert result.attempts == 2
    retry = provider.conversations[1]
    assert [m.role for m in retry] == ["system", "user", "assistant", "user"]
    assert retry[2].content == "I think it passes!" and "not usable" in retry[3].content and "no JSON object" in retry[3].content


def test_schema_violations_are_retried_and_the_explanation_never_repeats_the_bad_values():
    bad = json.dumps({"verdict": "SECRET-VALUE-123", "score": 99, "reason": "x"})
    provider = ScriptedProvider([bad, GOOD])
    assert complete_json(provider, ASK, Verdict).attempts == 2
    explanation = provider.conversations[1][-1].content
    assert "verdict" in explanation and "score" in explanation  # which fields were wrong
    assert "SECRET-VALUE-123" not in explanation and "99" not in explanation  # but not what was in them


@pytest.mark.parametrize(
    "bad",
    [
        json.dumps({"verdict": "pass", "score": 5}),                                   # missing field
        json.dumps({"verdict": "pass", "score": 5, "reason": "x", "extra": 1}),        # extra field is forbidden
        json.dumps({"verdict": "maybe", "score": 5, "reason": "x"}),                   # not an allowed value
        json.dumps({"verdict": "pass", "score": -1, "reason": "x"}),                   # out of range
        json.dumps({"verdict": "pass", "score": "high", "reason": "x"}),               # wrong type
        "[1, 2]",                                                                      # not an object
    ],
)
def test_each_kind_of_invalid_reply_is_rejected(bad):
    provider = ScriptedProvider([bad, GOOD])
    assert complete_json(provider, ASK, Verdict).attempts == 2


def test_giving_up_raises_a_clear_error_after_all_attempts():
    provider = ScriptedProvider(["nope", "still nope", "no again"])
    with pytest.raises(InvalidStructuredOutput, match="No valid JSON after 3 attempts"):
        complete_json(provider, ASK, Verdict, max_retries=2)
    assert len(provider.conversations) == 3


def test_zero_retries_means_exactly_one_attempt():
    provider = ScriptedProvider(["nope", GOOD])
    with pytest.raises(InvalidStructuredOutput):
        complete_json(provider, ASK, Verdict, max_retries=0)
    assert len(provider.conversations) == 1


def test_nested_objects_are_validated():
    reply = json.dumps({"verdicts": [{"verdict": "fail", "score": 2, "reason": "leaked"}], "note": None})
    result = complete_json(ScriptedProvider([reply]), ASK, Nested)
    assert result.value.verdicts[0].verdict == "fail" and result.value.note is None


def test_the_simulated_flag_is_carried_through():
    """A made-up reply must never look like a real model's judgment."""
    assert complete_json(ScriptedProvider([GOOD]), ASK, Verdict).simulated is True


def test_a_real_provider_result_is_not_marked_simulated():
    from genai.providers import LLMResponse, Usage

    class Real:
        name, model, simulated = "real", "m", False

        def complete(self, messages, *, max_tokens=512, temperature=0.0):
            return LLMResponse(GOOD, "real", "m", False, Usage(1, 1))

    assert complete_json(Real(), ASK, Verdict).simulated is False


def test_retries_are_real_calls_and_the_budget_still_applies():
    guard = BudgetedProvider(ScriptedProvider(["a", "b", "c"]), max_calls=2, max_total_tokens=None)
    with pytest.raises(BudgetExceeded):
        complete_json(guard, ASK, Verdict, max_retries=5)
    assert guard.calls == 2


def test_the_schema_instruction_mentions_every_field():
    text = schema_instruction(Verdict)
    assert all(name in text for name in ("verdict", "score", "reason")) and "nothing else" in text
