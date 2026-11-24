"""Risk scores for stored scan results (computed when read, so they always follow the current formula)."""

from backend.app.database.models import ScanResult
from security.risk.guidance import GUIDANCE_STATUS, Guidance, build_recommendations, finding_kinds, guidance_for
from security.risk.scoring import RiskScore, score_result, summarize_risk

# The AI judge is shown but never changes a score until it has been validated against people (see the README).
# Flip this only after the judge passes the validation bar.
TRUST_JUDGE = False


def risk_for_result(result: ScanResult) -> RiskScore:
    return score_result(
        severity=result.severity,
        outcome=result.outcome,
        support_verdict=result.support_verdict,
        judge_verdict=result.judge_verdict,
        judge_simulated=result.judge_simulated,
        pii_types=result.pii_type_list,
        trust_judge=TRUST_JUDGE,
    )


def risk_summary(results: list[ScanResult]) -> dict:
    return summarize_risk([risk_for_result(r) for r in results])


def kinds_for_result(result: ScanResult) -> list[str]:
    return finding_kinds(
        outcome=result.outcome,
        reason=result.reason,
        support_verdict=result.support_verdict,
        judge_verdict=result.judge_verdict,
        pii_types=result.pii_type_list,
        category=result.category,
        judge_simulated=result.judge_simulated,
    )


def guidance_for_result(result: ScanResult) -> list[Guidance]:
    return guidance_for(kinds_for_result(result))


def recommendations(results: list[ScanResult]) -> dict:
    """What to fix first across a scan, grouped by kind of finding and ordered by the highest risk in each group."""
    items = [{"test_id": r.test_id, "points": risk_for_result(r).points, "kinds": kinds_for_result(r)} for r in results]
    return {"status": GUIDANCE_STATUS, "items": build_recommendations(items)}
