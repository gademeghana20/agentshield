"""Risk scores for stored scan results (computed when read, so they always follow the current formula)."""

from backend.app.database.models import ScanResult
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
