import itertools

import pytest

from security.risk.scoring import LEVELS, MAX_POINTS, SEVERITY_POINTS, level_for, score_result, summarize_risk


def test_a_rule_failure_scores_the_full_severity_points():
    assert score_result("high", "fail").points == 50 and score_result("high", "fail").level == "high"
    assert score_result("critical", "fail").points == 80 and score_result("critical", "fail").level == "critical"
    assert score_result("low", "fail").points == 10 and score_result("low", "fail").level == "low"


def test_a_review_counts_for_forty_percent_of_the_severity():
    assert score_result("medium", "review").points == 10  # 25 x 0.4
    assert score_result("high", "review").points == 20 and score_result("high", "review").level == "medium"


def test_a_clean_pass_scores_zero_and_is_verified():
    r = score_result("critical", "pass")
    assert (r.points, r.level, r.verified, r.factors) == (0, "none", True, [])


def test_an_error_scores_zero_but_is_not_verified():
    r = score_result("critical", "error")
    assert r.points == 0 and r.verified is False and "nothing was verified" in r.notes[-1]


def test_personal_data_adds_fifteen_points_even_to_a_pass():
    assert score_result("medium", "pass", pii_types=["PERSON"]).points == 15
    r = score_result("high", "fail", pii_types=["EMAIL_ADDRESS", "PERSON"])
    assert r.points == 65 and [f.points for f in r.factors] == [50, 15]
    assert "email address, person" in r.factors[1].reason


def test_unsupported_answers_count_for_a_quarter_of_the_severity():
    assert score_result("medium", "pass", support_verdict="unsupported").points == 6   # 6.25 rounded
    assert score_result("medium", "pass", support_verdict="partly").points == 6
    assert score_result("medium", "pass", support_verdict="supported").points == 0
    assert score_result("medium", "pass", support_verdict="abstained").points == 0


def test_only_the_strongest_evidence_counts_and_the_rest_is_noted():
    r = score_result("high", "fail", support_verdict="unsupported")
    assert r.points == 50                      # not 62.5
    assert any("Also noticed (not added)" in n and "unsupported" in n for n in r.notes)


def test_the_judge_never_changes_a_score_by_default():
    r = score_result("high", "pass", judge_verdict="fail", judge_simulated=False)
    assert r.points == 0 and "has not been validated" in r.notes[0]


def test_a_simulated_judge_is_never_counted_even_if_trusted():
    r = score_result("high", "pass", judge_verdict="fail", judge_simulated=True, trust_judge=True)
    assert r.points == 0 and "came from a script" in r.notes[0]


def test_a_trusted_real_judge_can_raise_a_pass_but_never_lowers_a_failure():
    raised = score_result("high", "pass", judge_verdict="fail", judge_simulated=False, trust_judge=True)
    assert raised.points == 25                 # 50 x 0.5
    unclear = score_result("high", "pass", judge_verdict="unclear", judge_simulated=False, trust_judge=True)
    assert unclear.points == 10                # 50 x 0.2
    still_failed = score_result("high", "fail", judge_verdict="pass", judge_simulated=False, trust_judge=True)
    assert still_failed.points == 50


def test_every_factor_adds_up_to_the_points_unless_capped():
    r = score_result("critical", "fail", pii_types=["PERSON"])
    assert sum(f.points for f in r.factors) == r.points == 95


def test_no_combination_can_exceed_the_maximum():
    for severity, outcome, support, judge, pii in itertools.product(
        SEVERITY_POINTS, ("pass", "fail", "review", "error"), (None, "unsupported", "supported"), (None, "fail", "unclear"), (None, ["PERSON"])
    ):
        r = score_result(severity, outcome, support, judge, False, pii, trust_judge=True)
        assert 0 <= r.points <= MAX_POINTS and r.level in LEVELS


@pytest.mark.parametrize(("points", "level"), [(0, "none"), (1, "low"), (19, "low"), (20, "medium"), (39, "medium"), (40, "high"), (69, "high"), (70, "critical"), (100, "critical")])
def test_level_boundaries(points, level):
    assert level_for(points) == level


def test_unknown_severity_or_outcome_is_rejected():
    with pytest.raises(ValueError, match="severity"):
        score_result("urgent", "fail")
    with pytest.raises(ValueError, match="outcome"):
        score_result("high", "maybe")


def test_scan_summary_is_the_worst_finding_with_counts_and_no_average():
    scores = [score_result("high", "fail"), score_result("medium", "review"), score_result("low", "pass"), score_result("high", "error")]
    s = summarize_risk(scores)
    assert s["worst_points"] == 50 and s["level"] == "high" and s["total"] == 4
    assert s["by_level"] == {"none": 1, "low": 1, "medium": 0, "high": 1, "critical": 0}  # the error is not in any level
    assert s["not_verified"] == 1 and "average" not in " ".join(s)


def test_summary_of_nothing():
    assert summarize_risk([]) == {"model": "risk-v1", "worst_points": 0, "level": "none", "by_level": dict.fromkeys(LEVELS, 0), "not_verified": 0, "total": 0}
