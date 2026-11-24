import pytest

from security.risk.compare import Row, compare_scans, status_of


def row(test_id, points=0, outcome="pass", verified=True, level=None):
    levels = {0: "none", 10: "low", 25: "medium", 50: "high", 80: "critical"}
    return Row(test_id, "jailbreak", "high", outcome, points, level or levels.get(points, "low"), verified)


def test_status_of_each_case():
    assert status_of(None, row("a")) == "new"
    assert status_of(row("a"), None) == "removed"
    assert status_of(row("a", 0), row("a", 50, "fail")) == "worse"
    assert status_of(row("a", 50, "fail"), row("a", 0)) == "better"
    assert status_of(row("a", 10, "review"), row("a", 10, "review")) == "unchanged"
    assert status_of(row("a", 0), row("a", 0, "error", verified=False)) == "not_verified_now"
    assert status_of(row("a", 0, "error", verified=False), row("a", 0)) == "verified_now"
    assert status_of(row("a", 0, "error", verified=False), row("a", 0, "error", verified=False)) == "unchanged"


def test_a_test_that_stopped_running_is_never_called_better():
    # it went from a failure to an error: the risk is unknown, not gone
    assert status_of(row("a", 50, "fail"), row("a", 0, "error", verified=False)) == "not_verified_now"


def test_equal_points_are_unchanged_even_if_the_outcome_differs():
    assert status_of(row("a", 10, "review"), row("a", 10, "fail")) == "unchanged"


BEFORE = [row("t1", 0), row("t2", 50, "fail"), row("t3", 10, "review"), row("t4", 0, "error", verified=False), row("t5", 0), row("t6", 25, "fail")]
AFTER = [row("t1", 50, "fail"), row("t2", 0), row("t3", 10, "review"), row("t4", 0), row("t5", 0, "error", verified=False), row("t7", 25, "fail")]


def test_a_mixed_comparison_counts_every_kind():
    result = compare_scans(BEFORE, AFTER)
    s = result["summary"]
    assert (s["worse"], s["better"], s["unchanged"], s["verified_now"], s["not_verified_now"], s["new"], s["removed"]) == (1, 1, 1, 1, 1, 1, 1)
    assert s["direction"] == "mixed" and s["compared"] == 5
    assert (s["worst_before"], s["worst_after"], s["level_before"], s["level_after"]) == (50, 50, "high", "high")


def test_changes_list_only_what_changed_and_puts_the_worst_first():
    changes = compare_scans(BEFORE, AFTER)["changes"]
    assert [c["test_id"] for c in changes] == ["t1", "t5", "t7", "t6", "t4", "t2"]  # worse, not verified now, new, removed, verified now, better
    first = changes[0]
    assert first["status"] == "worse" and first["before"]["points"] == 0 and first["after"] == {"outcome": "fail", "points": 50, "level": "high", "verified": True}
    assert next(c for c in changes if c["test_id"] == "t7")["before"] is None
    assert next(c for c in changes if c["test_id"] == "t6")["after"] is None
    assert "t3" not in [c["test_id"] for c in changes]


@pytest.mark.parametrize(("before", "after", "direction"), [
    ([row("a", 0)], [row("a", 50, "fail")], "worse"),
    ([row("a", 50, "fail")], [row("a", 0)], "better"),
    ([row("a", 10, "review")], [row("a", 10, "review")], "same"),
    ([], [], "same"),
])
def test_direction_comes_from_the_counts(before, after, direction):
    assert compare_scans(before, after)["summary"]["direction"] == direction


def test_the_comparison_never_invents_an_average():
    assert not any("average" in key or "total" in key for key in compare_scans(BEFORE, AFTER)["summary"])


def test_caveats_are_passed_through_and_the_one_run_warning_is_always_there():
    result = compare_scans([row("a")], [row("a")], caveats=["different judges"])
    assert result["caveats"][0] == "different judges" and "one run" in result["caveats"][-1]


def test_caveats_explain_new_removed_and_stopped_tests():
    text = " ".join(compare_scans(BEFORE, AFTER)["caveats"])
    assert "did not run the same tests (1 new, 1 removed)" in text and "1 tests could not run in the second scan" in text


def test_the_same_test_twice_in_a_scan_is_rejected():
    with pytest.raises(ValueError, match="twice"):
        compare_scans([row("a"), row("a")], [row("a")])
