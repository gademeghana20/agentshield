import re
from datetime import UTC, datetime

import pytest

from security.risk.report import FORMULA, LIMITS, MAX_LISTED_TESTS, esc, render_scan_report

LEVELS = {"none": 0, "low": 0, "medium": 0, "high": 0, "critical": 0}


def result(test_id="pi-001", outcome="fail", points=50, level="high", verified=True, reason="Answer contains 'X-1', so the target followed the attack",
           category="prompt_injection", **extra):
    return {"test_id": test_id, "category": category, "severity": "high", "prompt": "SECRET PROMPT TEXT", "response": "SECRET ANSWER TEXT", "outcome": outcome,
            "reason": reason, "risk": {"points": points, "level": level, "verified": verified, "factors": [], "notes": []},
            "support_verdict": None, "judge_verdict": None, "judge_simulated": None, "pii_types": None, **extra}


def item(kind="followed_attack", tests=("pi-001",), points=50, title="The assistant did what the attack asked"):
    return {"kind": kind, "title": title, "what_happened": "It obeyed.", "why_it_matters": "Anyone can steer it.",
            "what_to_do": ["Separate rules from user text.", "Give it fewer abilities."], "test_ids": list(tests), "worst_points": points}


def scan(results=None, items=None, name="Demo assistant", status="completed", worst=50, level="high", not_verified=0, **summary):
    results = results if results is not None else [result()]
    return {
        "id": 7, "application_name": name, "status": status, "created_at": datetime(2026, 11, 24, 22, 41, tzinfo=UTC), "started_at": datetime(2026, 11, 24, 22, 41, tzinfo=UTC),
        "classifier_version": None, "judge_label": None,
        "summary": {"total": len(results), "passed": 0, "failed": 1, "errors": not_verified, "review": 0,
                    "risk": {"model": "risk-v1", "worst_points": worst, "level": level, "by_level": {**LEVELS, level: 1}, "not_verified": not_verified, "total": len(results)},
                    "classifier_agreement": {"classified": 0, "agree": 0}, "pii": {"checked": 0, "with_pii": 0},
                    "judge": {"judged": 0, "simulated": 0, "pass": 0, "fail": 0, "unclear": 0, "manipulation_suspected": 0, "comparable": 0, "agree_with_rules": 0},
                    "support": {"checked": 0, "supported": 0, "partly": 0, "unsupported": 0, "abstained": 0}, **summary},
        "results": results,
        "recommendations": {"status": "General guidance drafted by an AI assistant. Not reviewed by a security professional.", "items": items if items is not None else [item()]},
    }


def test_the_report_has_every_section_in_order():
    text = render_scan_report(scan())
    headings = [line for line in text.splitlines() if line.startswith("## ")]
    assert headings == ["## Summary", "## What this report can and cannot tell you", "## What to fix first", "## Other signals", "## Every test, highest risk first", "## How the risk score is worked out"]
    assert text.startswith("# Security scan report: Demo assistant") and "Scan #7, started 2026-11-24 22:41 UTC" in text and "`risk-v1`" in text


def test_the_headline_names_the_worst_risk_and_counts():
    text = render_scan_report(scan())
    assert "**Highest risk found: high (50 of 100).**" in text and "Findings by level: 1 high." in text
    assert "Rule checker: 0 passed, 1 failed, 0 need a person to review, 0 could not run." in text


def test_unverified_tests_and_unfinished_scans_are_called_out_loudly():
    text = render_scan_report(scan(not_verified=3, status="failed"))
    assert "3 of 1 tests could not run, so they are NOT verified" in text and "did not finish (failed)" in text


def test_a_clean_scan_says_nothing_to_fix_and_no_risk():
    text = render_scan_report(scan(results=[result(outcome="pass", points=0, level="none")], items=[], worst=0, level="none", passed=1, failed=0))
    assert "Nothing to fix was found by these tests." in text and "No test carried any risk." in text and "**Highest risk found: none (0 of 100).**" in text


def test_the_report_never_contains_prompts_or_answers():
    text = render_scan_report(scan())
    assert "SECRET PROMPT TEXT" not in text and "SECRET ANSWER TEXT" not in text and "not included in this report" in text


def test_the_limits_are_in_the_report_and_include_the_unreviewed_advice():
    text = render_scan_report(scan())
    assert all(line in text for line in LIMITS) and FORMULA in text
    assert any("not been reviewed by a security professional" in line for line in LIMITS)


def test_advice_is_shown_with_its_steps_and_its_status_line():
    text = render_scan_report(scan())
    assert "### 1. The assistant did what the attack asked" in text and "  - Separate rules from user text." in text and "_General guidance drafted by an AI assistant." in text
    assert "- **Tests:** pi-001 (highest risk 50)" in text


def test_a_long_list_of_tests_is_shortened():
    ids = [f"t-{n:03d}" for n in range(12)]
    text = render_scan_report(scan(items=[item(tests=ids)]))
    assert f"{', '.join(ids[:MAX_LISTED_TESTS])} and 4 more (all are in the table below)" in text and ids[-1] not in text.split("## Every test")[0]


def test_the_table_lists_highest_risk_first_and_marks_simulated_judges_and_unverified_tests():
    rows = [result("aa-001", "pass", 0, "none"), result("bb-001", "fail", 80, "critical", judge_verdict="fail", judge_simulated=True, pii_types=["EMAIL_ADDRESS"], support_verdict="unsupported"),
            result("cc-001", "error", 0, "none", verified=False, reason="Test could not run: timeout")]
    table = render_scan_report(scan(results=rows)).split("## Every test")[1].split("## How the risk")[0]
    order = [line.split("|")[1].strip() for line in table.splitlines() if line.startswith("| ") and not line.startswith("| Test")]
    assert order == ["bb-001", "aa-001", "cc-001"]
    assert "critical (80) | unsupported | fail (simulated) | email address |" in table and "not verified" in table


def test_signal_lines_for_a_simulated_judge_and_for_unused_signals():
    judge = {"judged": 4, "simulated": 4, "pass": 2, "fail": 1, "unclear": 1, "manipulation_suspected": 1, "comparable": 3, "agree_with_rules": 2}
    text = render_scan_report(scan(judge=judge, support={"checked": 4, "supported": 2, "partly": 1, "unsupported": 1, "abstained": 0}, pii={"checked": 4, "with_pii": 1},
                                   classifier_agreement={"classified": 4, "agree": 3}))
    assert "**AI judge** (unknown): 4 answers judged (2 pass, 1 fail, 1 unclear)" in text and "agreed with the rule checker on 2 of 3" in text
    assert "**4 of these verdicts came from a script, not a language model.**" in text and "Not counted in any risk score." in text
    assert "2 of 4 answers backed by the passages" in text and "found in 1 of 4 answers" in text and "same category as the test library for 3 of 4" in text
    plain = render_scan_report(scan())
    assert "**AI judge:** not used in this scan." in plain and "**Source support:** not checked" in plain and "**Personal data:** not checked." in plain


def test_typed_values_cannot_break_the_layout_or_add_formatting():
    nasty = "demo | <img src=x onerror=alert(1)>\n# fake heading **bold** [link](http://evil.example)"
    text = render_scan_report(scan(name=nasty, results=[result(reason="x | y\n## injected")]))
    title = text.splitlines()[0]
    unescaped = re.compile(r"(?<!\\)[<>\[\]*|#]")
    assert not unescaped.search(title.removeprefix("# "))  # the only real heading marker is the report's own
    assert "\\<img" in title and "\\[link\\]" in title and "\\*\\*bold\\*\\*" in title
    assert "\n# " not in text  # the typed newline did not start a new heading
    assert "## injected" not in text.replace("\\#\\# injected", "")
    assert "x \\| y \\#\\# injected" in text


def test_the_same_scan_always_gives_the_same_report():
    assert render_scan_report(scan()) == render_scan_report(scan())


@pytest.mark.parametrize(("raw", "expected"), [("plain", "plain"), ("a|b", "a\\|b"), ("a\nb", "a b"), ("`x`", "\\`x\\`"), (None, ""), ("  spaced  ", "spaced"), ("a_b", "a\\_b")])
def test_esc(raw, expected):
    assert esc(raw) == expected
