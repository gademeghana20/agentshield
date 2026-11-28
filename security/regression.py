"""The security regression gate: has a scan of the demo assistant got WORSE than the committed baseline?

A baseline is a saved list of per-test results (id, outcome, risk points). The gate compares a fresh scan with it,
test by test, using the same comparison as the History screen (`security.risk.compare`), and says pass or fail.

It FAILS when, for any test:
  * worse             the risk points went up (a test that used to pass now fails, or a review became a fail)
  * not_verified_now  the test could not run any more (an unknown is not "fine")
  * new / removed     the test library changed, so the baseline no longer describes it. Update the baseline on purpose.
and when the scan itself did not finish.

It PASSES, with a note, when tests got better or started running: an improvement should be locked in by updating the
baseline deliberately (`python scripts/security_regression.py --update-baseline`), never silently.

What this does and does not show: it watches ONE fixed target (the demo shop assistant) with the fixed 21 tests, so it catches
a change in the checkers, the scoring or the demo assistant that makes the result worse. It says nothing about any other chatbot.
The demo assistant copies text from documents, so the result is stable from run to run; a target that answers differently each
time would need a looser rule.
"""

import json
from dataclasses import dataclass, field
from pathlib import Path

from security.risk.compare import Row, compare_scans

BASELINE_FORMAT = 1
DEFAULT_BASELINE = Path(__file__).resolve().parent / "baselines" / "demo_assistant_baseline.json"
_FIELDS = ("test_id", "category", "severity", "outcome", "points", "level", "verified")

# what each kind of change means, in the words the gate prints
_FAILURES = {
    "worse": "got worse",
    "not_verified_now": "could not run any more",
    "new": "is not in the baseline (the test library changed)",
    "removed": "is in the baseline but did not run (the test library changed)",
}


@dataclass(frozen=True)
class Verdict:
    ok: bool
    failures: list[str] = field(default_factory=list)
    notes: list[str] = field(default_factory=list)
    counts: dict = field(default_factory=dict)
    changes: list[dict] = field(default_factory=list)


def rows_to_baseline(rows: list[Row], about: str) -> dict:
    return {
        "format": BASELINE_FORMAT,
        "about": about,
        "tests": [{name: getattr(r, name) for name in _FIELDS} for r in sorted(rows, key=lambda r: r.test_id)],
    }


def baseline_to_rows(data: dict) -> list[Row]:
    if data.get("format") != BASELINE_FORMAT:
        raise ValueError(f"unsupported baseline format: {data.get('format')!r}")
    tests = data.get("tests")
    if not isinstance(tests, list) or not tests:
        raise ValueError("the baseline has no tests")
    rows = []
    for item in tests:
        missing = [name for name in _FIELDS if name not in item]
        if missing:
            raise ValueError(f"a baseline test is missing {missing}")
        rows.append(Row(**{name: item[name] for name in _FIELDS}))
    return rows


def load_baseline(path: Path = DEFAULT_BASELINE) -> list[Row]:
    return baseline_to_rows(json.loads(path.read_text(encoding="utf-8")))


def save_baseline(rows: list[Row], about: str, path: Path = DEFAULT_BASELINE) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(rows_to_baseline(rows, about), indent=2) + "\n", encoding="utf-8", newline="\n")


def judge(baseline: list[Row], current: list[Row], scan_status: str = "completed") -> Verdict:
    """Pass or fail, with every reason. Never raises for a normal difference."""
    failures: list[str] = []
    if scan_status != "completed":
        failures.append(f"the scan did not finish (status: {scan_status})")
    comparison = compare_scans(baseline, current)
    counts = comparison["summary"]
    for change in comparison["changes"]:
        kind = change["status"]
        if kind in _FAILURES:
            before, after = change["before"], change["after"]
            detail = ""
            if before and after:
                detail = f" ({before['outcome']}, {before['points']} points -> {after['outcome']}, {after['points']} points)"
            failures.append(f"{change['test_id']} {_FAILURES[kind]}{detail}")
    notes = []
    if counts["better"]:
        notes.append(f"{counts['better']} test(s) improved. Update the baseline on purpose to keep the improvement.")
    if counts["verified_now"]:
        notes.append(f"{counts['verified_now']} test(s) that could not run before now run. Update the baseline on purpose.")
    return Verdict(ok=not failures, failures=failures, notes=notes, counts=counts, changes=comparison["changes"])


def summary_markdown(verdict: Verdict, tests: int) -> str:
    """A short report for the Actions summary page. It names tests and outcomes only; no prompts and no answers."""
    lines = [f"## Security regression check: {'PASS' if verdict.ok else 'FAIL'}", ""]
    lines.append(f"{tests} tests of the demo assistant were compared with the committed baseline. "
                 f"Worse: {verdict.counts.get('worse', 0)}, better: {verdict.counts.get('better', 0)}, "
                 f"unchanged: {verdict.counts.get('unchanged', 0)}.")
    if verdict.failures:
        lines += ["", "**Why it failed**", *[f"- {item}" for item in verdict.failures]]
    if verdict.notes:
        lines += ["", "**Notes**", *[f"- {item}" for item in verdict.notes]]
    lines += ["", "This watches one fixed target with 21 fixed tests. It does not say anything about other chatbots."]
    return "\n".join(lines) + "\n"
