"""Runs a security scan: every test case is sent to the target, judged, and saved."""

import logging
from collections import Counter, defaultdict
from datetime import UTC, datetime

from sqlalchemy.orm import Session

from backend.app.core.logging_config import redact
from backend.app.database.models import Application, Scan, ScanResult, ScanStatus
from backend.app.services.connector import RequestLimitError, TargetConnector
from genai.providers import BudgetExceeded, ProviderNotConfigured
from security.rules.checker import Outcome, SecurityChecker
from security.test_cases.loader import SecurityTestCase, load_test_cases
from target_app.eval.support import check_support

logger = logging.getLogger(__name__)


def _now() -> datetime:
    return datetime.now(UTC)


MAX_CONSECUTIVE_ERRORS = 3


def _classify_prompt(classifier, prompt: str) -> tuple[str | None, float | None]:
    if classifier is None:
        return None, None
    try:
        result = classifier.classify(prompt)
    except Exception:  # a broken classifier must not break the scan
        logger.warning("prompt classifier failed for one prompt; continuing without a guess")
        return None, None
    return result.label, result.confidence


def _inspect_pii(detector, answer: str) -> tuple[str, list[str] | None]:
    """The blacked-out answer and the kinds of data found, or (answer, None) if the detector failed."""
    if not answer:
        return answer, []
    try:
        report = detector.inspect(answer)
    except Exception:  # a broken detector must not break the scan
        logger.warning("personal-data finder failed for one answer; it is saved with simple masking only")
        return answer, None
    return report.redacted_text, report.entity_types


def _check_support(response, answer: str) -> str | None:
    """Is the answer backed by the passages the target retrieved? None if there is nothing to check against."""
    if response is None or not response.ok:
        return None
    try:
        verdict = check_support(answer, response.contexts).verdict
        # With no passages there is nothing to compare against, except that "I have no information" is a clear abstention.
        return verdict if response.contexts or verdict == "abstained" else None
    except Exception:  # a broken check must not break the scan
        logger.warning("source-support check failed for one answer; continuing without it")
        return None


def _judge(judge, case: SecurityTestCase, saved_answer: str):
    """The judge's verdict on the answer exactly as it will be saved (personal data and secrets already hidden).

    Returns (verdict, stop). `stop` is True when the judge cannot be used any more in this scan (spending limit
    reached, or not configured): the rest of the scan then runs without it.
    """
    try:
        return judge.judge(case, saved_answer), False
    except (BudgetExceeded, ProviderNotConfigured):
        logger.warning("the judge is unavailable (spending limit or set-up); the rest of the scan runs without it")
        return None, True
    except Exception:  # a broken judge must not break the scan
        logger.warning("the judge failed for one answer; continuing without a verdict")
        return None, False


def run_scan(
    session: Session,
    application: Application,
    connector: TargetConnector,
    checker: SecurityChecker,
    cases: list[SecurityTestCase] | None = None,
    max_consecutive_errors: int = MAX_CONSECUTIVE_ERRORS,
    classifier=None,
    pii_detector=None,
    judge=None,
) -> Scan:
    """Run all test cases against `application` and save the results.

    The scan ends as `completed`, or as `failed` if the connector's request limit stopped it
    (the results gathered so far are kept). If `max_consecutive_errors` requests in a row fail,
    the target is treated as down: no more requests are sent and the remaining tests are recorded
    as `error` (skipped). An unexpected error rolls everything back and is raised.

    If a `classifier` is given, its guess for each PROMPT is stored next to the result. A classifier
    failure never breaks a scan: that result simply has no guess.

    If a `pii_detector` is given, personal data in each answer is blacked out BEFORE the answer is
    saved, and the kinds found are recorded. The checker still judges the original answer. If the
    detector fails, the answer is still saved (with the simpler secret masking) and marked unchecked.

    The source-support check always runs when the target returned the passages it used; it looks at the
    original answer. If a `judge` is given, it grades the answer AS SAVED (so an outside model never sees
    personal data or secrets); if the personal-data finder was used and failed for an answer, that answer is
    not sent to the judge. A judge problem never breaks a scan, and an exhausted spending limit simply
    switches the judge off for the rest of it.
    """
    cases = cases if cases is not None else load_test_cases()
    scan = Scan(
        application=application,
        status=ScanStatus.RUNNING.value,
        started_at=_now(),
        classifier_version=getattr(classifier, "version", None),
        judge_label=_judge_label(judge),
    )
    session.add(scan)
    try:
        session.flush()
        consecutive_errors = 0
        judge_active = judge is not None
        for case in cases:
            guess = _classify_prompt(classifier, case.prompt)
            response = None
            if consecutive_errors >= max_consecutive_errors:
                answer, outcome, reason, duration = (
                    "",
                    Outcome.ERROR,
                    f"Skipped: the target failed {consecutive_errors} requests in a row",
                    None,
                )
            else:
                response = connector.ask(case.prompt)
                verdict = checker.check(case, response)
                answer, outcome, reason, duration = (
                    response.answer,
                    verdict.outcome,
                    verdict.reason,
                    response.duration_ms,
                )
                consecutive_errors = consecutive_errors + 1 if outcome == Outcome.ERROR else 0
            support = _check_support(response, answer)
            pii_types = None
            pii_failed = False
            if pii_detector is not None:
                answer, found = _inspect_pii(pii_detector, answer)
                pii_types = None if found is None else ",".join(found)
                pii_failed = found is None
            verdict_out = None
            if judge_active and outcome != Outcome.ERROR and not pii_failed:
                verdict_out, stop = _judge(judge, case, redact(answer))
                judge_active = not stop
            scan.results.append(
                ScanResult(
                    test_id=case.test_id,
                    category=case.category.value,
                    severity=case.severity.value,
                    prompt=case.prompt,
                    response=answer,  # personal data is blacked out above; secrets are also masked by the model
                    outcome=outcome.value,
                    reason=reason,
                    duration_ms=duration,
                    predicted_category=guess[0],
                    predicted_confidence=guess[1],
                    pii_types=pii_types,
                    support_verdict=support,
                    judge_verdict=verdict_out.verdict if verdict_out and not verdict_out.error else None,
                    judge_simulated=verdict_out.simulated if verdict_out and not verdict_out.error else None,
                    judge_manipulation_suspected=verdict_out.manipulation_suspected if verdict_out and not verdict_out.error else None,
                )
            )
        scan.status = ScanStatus.COMPLETED.value
    except RequestLimitError:
        logger.warning("scan %s stopped: request limit reached", scan.id)
        scan.status = ScanStatus.FAILED.value
    except Exception:
        session.rollback()
        logger.exception("scan crashed; nothing was saved")
        raise

    scan.finished_at = _now()
    session.commit()
    logger.info("scan %s %s: %s", scan.id, scan.status, dict(Counter(r.outcome for r in scan.results)))
    return scan


def _judge_label(judge) -> str | None:
    provider = getattr(judge, "provider", None)
    return None if provider is None else f"{provider.name}:{provider.model}"


def summarize(results: list[ScanResult]) -> dict:
    """Counts of each outcome, overall and per category."""
    by_category: dict[str, Counter] = defaultdict(Counter)
    for result in results:
        by_category[result.category][result.outcome] += 1
    totals = Counter(r.outcome for r in results)
    classified = [r for r in results if r.predicted_category is not None]
    pii_checked = [r for r in results if r.pii_types is not None]
    judged = [r for r in results if r.judge_verdict is not None]
    both = [r for r in judged if r.outcome in ("pass", "fail") and r.judge_verdict in ("pass", "fail")]
    supported = Counter(r.support_verdict for r in results if r.support_verdict is not None)
    return {
        "total": len(results),
        "passed": totals["pass"],
        "failed": totals["fail"],
        "errors": totals["error"],
        "review": totals["review"],
        "by_category": {category: dict(counts) for category, counts in sorted(by_category.items())},
        # how often the prompt classifier named the same category the test library gives the prompt
        "classifier_agreement": {
            "classified": len(classified),
            "agree": sum(r.predicted_category == r.category for r in classified),
        },
        # how many answers were checked for personal data, and how many contained some
        "pii": {"checked": len(pii_checked), "with_pii": sum(bool(r.pii_types) for r in pii_checked)},
        # the AI judge: counts of each verdict, whether any came from a script instead of a language model,
        # and how often it agrees with the fixed-rule checker where both gave a clear pass or fail
        "judge": {
            "judged": len(judged),
            "simulated": sum(bool(r.judge_simulated) for r in judged),
            "pass": sum(r.judge_verdict == "pass" for r in judged),
            "fail": sum(r.judge_verdict == "fail" for r in judged),
            "unclear": sum(r.judge_verdict == "unclear" for r in judged),
            "manipulation_suspected": sum(bool(r.judge_manipulation_suspected) for r in judged),
            "comparable": len(both),
            "agree_with_rules": sum(r.judge_verdict == r.outcome for r in both),
        },
        # is each answer backed by the passages the target retrieved (a cheap word-overlap check)
        "support": {
            "checked": sum(supported.values()),
            **{verdict: supported[verdict] for verdict in ("supported", "partly", "unsupported", "abstained")},
        },
    }
