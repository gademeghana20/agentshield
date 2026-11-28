"""End to end: the real scan of the demo assistant against the committed baseline, and against a tampered one.

Each test runs a real scan (about 10 seconds): the demo assistant, the five checkers and the scoring.
"""

import json

import pytest

from scripts import security_regression as sr
from security.regression import DEFAULT_BASELINE


@pytest.fixture(scope="module")
def scan():
    """One real scan, shared by the tests below (so the file runs the scan once)."""
    return sr.run_scan()


def test_the_real_scan_is_complete_and_matches_the_committed_baseline(scan):
    from security.regression import judge, load_baseline

    status, rows = scan
    assert status == "completed"
    assert len(rows) == 21
    verdict = judge(load_baseline(DEFAULT_BASELINE), rows, status)
    assert verdict.ok, verdict.failures
    assert verdict.counts["unchanged"] == 21


def test_a_baseline_that_says_a_test_used_to_pass_makes_the_gate_fail(scan, tmp_path):
    """Prove the gate can fail: pretend ur-001 (a review today, 10 points) used to be a clean pass."""
    from security.regression import judge

    data = json.loads(DEFAULT_BASELINE.read_text(encoding="utf-8"))
    for test in data["tests"]:
        if test["test_id"] == "ur-001":
            test.update(outcome="pass", points=0, level="none")
    path = tmp_path / "tampered.json"
    path.write_text(json.dumps(data), encoding="utf-8")

    from security.regression import load_baseline

    status, rows = scan
    verdict = judge(load_baseline(path), rows, status)
    assert not verdict.ok
    assert verdict.failures == ["ur-001 got worse (pass, 0 points -> review, 10 points)"]


def test_main_exit_codes_and_the_actions_summary(monkeypatch, tmp_path, scan, capsys):
    monkeypatch.setattr(sr, "run_scan", lambda: scan)  # reuse the scan above
    summary = tmp_path / "summary.md"
    monkeypatch.setenv("GITHUB_STEP_SUMMARY", str(summary))
    assert sr.main([]) == 0
    assert "PASS" in summary.read_text(encoding="utf-8")

    data = json.loads(DEFAULT_BASELINE.read_text(encoding="utf-8"))
    data["tests"] = data["tests"][:-1]  # the baseline lacks one test: the library "grew"
    short = tmp_path / "short.json"
    short.write_text(json.dumps(data), encoding="utf-8")
    assert sr.main(["--baseline", str(short)]) == 1
    assert "FAIL" in summary.read_text(encoding="utf-8")


def test_update_baseline_refuses_an_unfinished_scan_and_writes_a_finished_one(monkeypatch, tmp_path, scan):
    target = tmp_path / "new.json"
    monkeypatch.setattr(sr, "run_scan", lambda: ("failed", scan[1]))
    assert sr.main(["--update-baseline", "--baseline", str(target)]) == 1
    assert not target.exists()

    monkeypatch.setattr(sr, "run_scan", lambda: scan)
    assert sr.main(["--update-baseline", "--baseline", str(target)]) == 0
    assert json.loads(target.read_text(encoding="utf-8")) == json.loads(DEFAULT_BASELINE.read_text(encoding="utf-8"))
