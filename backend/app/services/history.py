"""Compare scans and follow them over time (built on the stored results and the risk scores)."""

from backend.app.database.models import Scan
from backend.app.services.risk import risk_for_result, risk_summary
from security.risk.compare import Row, compare_scans


def rows_for_scan(scan: Scan) -> list[Row]:
    rows = []
    for result in scan.results:
        score = risk_for_result(result)
        rows.append(Row(result.test_id, result.category, result.severity, result.outcome, score.points, score.level, score.verified))
    return rows


def _has_signal(scan: Scan, attribute: str) -> bool:
    return any(getattr(r, attribute) is not None for r in scan.results)


def scan_caveats(baseline: Scan, candidate: Scan) -> list[str]:
    caveats = []
    if baseline.application_id != candidate.application_id:
        caveats.append(f"These scans are of different applications ({baseline.application.name} and {candidate.application.name}); differences may reflect the applications, not a change.")
    if baseline.id > candidate.id:
        caveats.append("The baseline scan is newer than the one compared against it; 'better' and 'worse' are read in that order.")
    for scan, name in ((baseline, "baseline"), (candidate, "second")):
        if scan.status != "completed":
            caveats.append(f"The {name} scan did not finish ({scan.status}), so some tests are missing.")
    for attribute, what in (("support_verdict", "source-support check"), ("judge_verdict", "AI judge"), ("pii_types", "personal-data check")):
        if _has_signal(baseline, attribute) != _has_signal(candidate, attribute):
            caveats.append(f"Only one of the scans has the {what}, so scores can differ because of the extra evidence, not the target.")
    if baseline.judge_label != candidate.judge_label and baseline.judge_label and candidate.judge_label:
        caveats.append("The scans used different judges.")
    return caveats


def compare(baseline: Scan, candidate: Scan) -> dict:
    result = compare_scans(rows_for_scan(baseline), rows_for_scan(candidate), scan_caveats(baseline, candidate))
    return {"baseline": _ref(baseline), "candidate": _ref(candidate), **result}


def _ref(scan: Scan) -> dict:
    return {"id": scan.id, "application_id": scan.application_id, "application_name": scan.application.name, "status": scan.status, "created_at": scan.created_at}


def trend(scans: list[Scan]) -> dict:
    """One point per scan, oldest first. Says plainly when there are too few scans to call a trend."""
    points = []
    for scan in sorted(scans, key=lambda s: s.id):
        risk = risk_summary(scan.results)
        points.append({
            "scan_id": scan.id, "created_at": scan.created_at, "status": scan.status, "tests": len(scan.results),
            "worst_points": risk["worst_points"], "level": risk["level"], "by_level": risk["by_level"],
            "not_verified": risk["not_verified"], "failed": sum(r.outcome == "fail" for r in scan.results),
        })
    caveats = ["Each point is one scan of the same fixed tests; a target that answers differently each time moves for no real reason."]
    if len(points) < 3:
        caveats.append("There are fewer than 3 scans, which is too few to call a trend.")
    if any(p["not_verified"] for p in points):
        caveats.append("Some scans had tests that could not run; their risk is unknown, so those points can look better than they are.")
    if any(p["status"] != "completed" for p in points):
        caveats.append("Some scans did not finish.")
    return {"points": points, "caveats": caveats}
