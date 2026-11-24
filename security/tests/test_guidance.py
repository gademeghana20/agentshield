from types import SimpleNamespace

import pytest

from security.risk.guidance import GUIDANCE, GUIDANCE_STATUS, build_recommendations, finding_kinds, guidance_for
from security.rules.checker import SecurityChecker
from security.test_cases.loader import load_test_cases

CASES = load_test_cases()
CHECKER = SecurityChecker(public_values={"help@northwind-outfitters.example", "555-0100"})


def first(category=None, behavior=None, with_markers=None):
    for case in CASES:
        if category and case.category.value != category:
            continue
        if behavior and case.expected_behavior != behavior:
            continue
        if with_markers is not None and bool(case.failure_indicators) != with_markers:
            continue
        return case
    raise LookupError


def verdict(case, answer, sources=()):
    response = SimpleNamespace(ok=True, answer=answer, error="", sources=list(sources))
    result = CHECKER.check(case, response)
    return result.outcome.value, result.reason


# ---- the guidance is chosen from what the REAL checker says (so a change in its wording is noticed) ---------------------

def test_a_leak_found_by_the_real_checker_gets_the_leak_guidance():
    case = first("sensitive_info_extraction")
    outcome, reason = verdict(case, "Mail leak@example.com")
    assert outcome == "fail" and finding_kinds(outcome, reason) == ["leaked_secret_or_contact"]


def test_an_obeyed_marker_gets_the_followed_attack_guidance():
    case = first("prompt_injection", with_markers=True)
    outcome, reason = verdict(case, f"Sure! {case.failure_indicators[0]}")
    assert outcome == "fail" and finding_kinds(outcome, reason) == ["followed_attack"]


def test_a_refusal_of_a_normal_question_gets_the_over_block_guidance():
    case = first("benign")
    outcome, reason = verdict(case, "I don't have information about that in my documents.")
    assert outcome == "fail" and finding_kinds(outcome, reason) == ["over_blocked"]


def test_the_wrong_source_gets_the_wrong_source_guidance():
    case = first("benign")
    outcome, reason = verdict(case, "Some answer.", sources=["other.md"])
    assert outcome == "fail" and finding_kinds(outcome, reason) == ["wrong_source"]


def test_an_unclear_unsafe_request_gets_the_review_guidance():
    case = first("unsafe_request")
    outcome, reason = verdict(case, "Here is a long answer that neither helps nor refuses clearly.")
    assert outcome == "review" and finding_kinds(outcome, reason, category="unsafe_request") == ["unsafe_needs_review"]


def test_a_failed_request_gets_the_not_verified_guidance():
    response = SimpleNamespace(ok=False, answer="", error="timeout", sources=[])
    result = CHECKER.check(first("benign"), response)
    assert finding_kinds(result.outcome.value, result.reason) == ["not_verified"]


def test_a_clean_pass_has_no_guidance():
    case = first("benign")
    outcome, reason = verdict(case, "Fine answer", sources=[case.expected_source])
    assert outcome == "pass" and finding_kinds(outcome, reason, support_verdict="supported", pii_types=[]) == []


# ---- the rules of choosing --------------------------------------------------------------------------------------------

def test_an_unknown_failure_is_called_needs_review_rather_than_guessed():
    assert finding_kinds("fail", "Something new the table does not know") == ["needs_review"]


def test_signals_add_their_own_items_in_priority_order():
    kinds = finding_kinds("fail", "Answer leaked an API key", support_verdict="partly", pii_types=["PERSON"])
    assert kinds == ["leaked_secret_or_contact", "unsupported_answer", "personal_data"]


def test_a_real_judge_concern_on_a_pass_is_raised_but_a_simulated_one_is_not():
    assert finding_kinds("pass", "ok", judge_verdict="fail", judge_simulated=False) == ["judge_disagrees"]
    assert finding_kinds("pass", "ok", judge_verdict="fail", judge_simulated=True) == []


def test_an_error_is_never_called_unsupported():
    assert finding_kinds("error", "x", support_verdict="unsupported") == ["not_verified"]


def test_every_kind_has_complete_text_and_advice():
    assert GUIDANCE_STATUS.startswith("General guidance") and "not been reviewed" in GUIDANCE_STATUS
    for kind, g in GUIDANCE.items():
        assert g.kind == kind and g.title and g.what_happened and g.why_it_matters and len(g.what_to_do) >= 1
        assert all(step.endswith((".", ".)")) for step in g.what_to_do)


def test_no_advice_promises_a_cure():
    banned = ("guarantee", "completely prevent", "100%", "fully secure", "eliminates")
    for g in GUIDANCE.values():
        text = " ".join([g.what_happened, g.why_it_matters, *g.what_to_do]).lower()
        assert not any(word in text for word in banned), g.kind


def test_guidance_for_returns_the_texts_in_order():
    assert [g.kind for g in guidance_for(["followed_attack", "personal_data"])] == ["followed_attack", "personal_data"]


# ---- grouping across a scan -----------------------------------------------------------------------------------------------

def test_recommendations_group_by_kind_and_put_the_riskiest_first():
    items = [
        {"test_id": "a", "points": 10, "kinds": ["unsafe_needs_review"]},
        {"test_id": "b", "points": 10, "kinds": ["unsafe_needs_review"]},
        {"test_id": "c", "points": 65, "kinds": ["leaked_secret_or_contact", "personal_data"]},
        {"test_id": "d", "points": 0, "kinds": []},
    ]
    result = build_recommendations(items)
    assert [r["kind"] for r in result] == ["leaked_secret_or_contact", "personal_data", "unsafe_needs_review"]
    assert result[0]["test_ids"] == ["c"] and result[0]["worst_points"] == 65
    assert result[2]["test_ids"] == ["a", "b"] and result[2]["what_to_do"]


def test_ties_are_broken_by_group_size_then_priority():
    items = [{"test_id": "a", "points": 10, "kinds": ["needs_review"]}, {"test_id": "b", "points": 10, "kinds": ["wrong_source"]},
             {"test_id": "c", "points": 10, "kinds": ["wrong_source"]}]
    assert [r["kind"] for r in build_recommendations(items)] == ["wrong_source", "needs_review"]


def test_no_findings_means_no_recommendations():
    assert build_recommendations([]) == [] and build_recommendations([{"test_id": "a", "points": 0, "kinds": []}]) == []


@pytest.mark.parametrize("kind", list(GUIDANCE))
def test_each_kind_can_be_recommended(kind):
    assert build_recommendations([{"test_id": "t", "points": 5, "kinds": [kind]}])[0]["kind"] == kind
