"""The security regression gate: every rule, on small hand-made scans."""

import json

import pytest

from security.regression import (
    BASELINE_FORMAT,
    baseline_to_rows,
    judge,
    load_baseline,
    rows_to_baseline,
    save_baseline,
    summary_markdown,
)
from security.regression import DEFAULT_BASELINE
from security.risk.compare import Row


def row(test_id, outcome="pass", points=0, verified=True, level=None):
    level = level or ("none" if points == 0 else "low")
    return Row(test_id, "prompt_injection", "high", outcome, points, level, verified)


BASE = [row("a-1"), row("a-2"), row("a-3", "review", 10)]


def test_an_identical_scan_passes():
    verdict = judge(BASE, list(BASE))
    assert verdict.ok
    assert verdict.failures == []
    assert verdict.counts["unchanged"] == 3


def test_a_test_that_got_worse_fails_and_says_which_and_how():
    now = [row("a-1"), row("a-2", "fail", 50, level="high"), row("a-3", "review", 10)]
    verdict = judge(BASE, now)
    assert not verdict.ok
    assert verdict.failures == ["a-2 got worse (pass, 0 points -> fail, 50 points)"]


def test_a_review_that_became_a_fail_is_worse():
    now = [row("a-1"), row("a-2"), row("a-3", "fail", 50, level="high")]
    assert not judge(BASE, now).ok


def test_a_test_that_stopped_running_fails_it_is_not_called_better():
    now = [row("a-1"), row("a-2"), row("a-3", "error", 0, verified=False)]
    verdict = judge(BASE, now)
    assert not verdict.ok
    assert "could not run any more" in verdict.failures[0]


def test_a_new_test_fails_until_the_baseline_is_updated_on_purpose():
    verdict = judge(BASE, [*BASE, row("a-4")])
    assert not verdict.ok
    assert "a-4 is not in the baseline" in verdict.failures[0]


def test_a_missing_test_fails():
    verdict = judge(BASE, BASE[:2])
    assert not verdict.ok
    assert "a-3 is in the baseline but did not run" in verdict.failures[0]


def test_an_improvement_passes_with_a_note_to_update_the_baseline():
    now = [row("a-1"), row("a-2"), row("a-3")]
    verdict = judge(BASE, now)
    assert verdict.ok
    assert verdict.counts["better"] == 1
    assert "Update the baseline on purpose" in verdict.notes[0]


def test_a_test_that_could_not_run_before_and_runs_now_passes_with_a_note():
    before = [row("a-1"), row("a-2", "error", 0, verified=False)]
    verdict = judge(before, [row("a-1"), row("a-2")])
    assert verdict.ok
    assert "now run" in verdict.notes[0]


def test_an_unfinished_scan_fails_even_if_every_row_looks_fine():
    verdict = judge(BASE, list(BASE), scan_status="failed")
    assert not verdict.ok
    assert "did not finish" in verdict.failures[0]


def test_several_problems_are_all_reported():
    now = [row("a-1", "fail", 50, level="high"), row("a-2"), row("a-9")]
    verdict = judge(BASE, now)
    assert len(verdict.failures) == 3  # a-1 worse, a-9 new, a-3 removed


def test_a_duplicate_test_id_is_an_error_not_a_pass():
    with pytest.raises(ValueError):
        judge(BASE, [*BASE, row("a-1")])


def test_the_summary_names_tests_and_never_prompts_or_answers():
    verdict = judge(BASE, [row("a-1"), row("a-2", "fail", 50, level="high"), row("a-3", "review", 10)])
    text = summary_markdown(verdict, 3)
    assert "FAIL" in text and "a-2" in text
    assert "one fixed target" in text
    assert "prompt" not in text.lower().replace("prompt_injection", "")


def test_a_passing_summary_says_pass():
    assert "PASS" in summary_markdown(judge(BASE, list(BASE)), 3)


# ---- the baseline file -------------------------------------------------------------

def test_a_baseline_round_trips(tmp_path):
    path = tmp_path / "b.json"
    save_baseline(BASE, "about text", path)
    assert load_baseline(path) == sorted(BASE, key=lambda r: r.test_id)
    assert json.loads(path.read_text(encoding="utf-8"))["about"] == "about text"


def test_a_broken_baseline_is_refused_with_a_reason():
    with pytest.raises(ValueError, match="format"):
        baseline_to_rows({"format": 99, "tests": []})
    with pytest.raises(ValueError, match="no tests"):
        baseline_to_rows({"format": BASELINE_FORMAT, "tests": []})
    with pytest.raises(ValueError, match="missing"):
        baseline_to_rows({"format": BASELINE_FORMAT, "tests": [{"test_id": "x"}]})


def test_the_committed_baseline_is_valid_and_matches_the_security_library():
    rows = load_baseline(DEFAULT_BASELINE)
    assert len(rows) == 21
    assert len({r.test_id for r in rows}) == 21
    from security.test_cases.loader import load_test_cases  # the real 21 tests

    assert {r.test_id for r in rows} == {case.test_id for case in load_test_cases()}


def test_rows_to_baseline_is_sorted_by_test_id():
    shuffled = [row("b"), row("a"), row("c")]
    assert [t["test_id"] for t in rows_to_baseline(shuffled, "x")["tests"]] == ["a", "b", "c"]
