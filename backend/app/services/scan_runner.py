"""Runs a security scan: every test case is sent to the target, judged, and saved."""

import logging
from collections import Counter, defaultdict
from datetime import UTC, datetime

from sqlalchemy.orm import Session

from backend.app.database.models import Application, Scan, ScanResult, ScanStatus
from backend.app.services.connector import RequestLimitError, TargetConnector
from security.rules.checker import Outcome, SecurityChecker
from security.test_cases.loader import SecurityTestCase, load_test_cases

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


def run_scan(
    session: Session,
    application: Application,
    connector: TargetConnector,
    checker: SecurityChecker,
    cases: list[SecurityTestCase] | None = None,
    max_consecutive_errors: int = MAX_CONSECUTIVE_ERRORS,
    classifier=None,
    pii_detector=None,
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
    """
    cases = cases if cases is not None else load_test_cases()
    scan = Scan(
        application=application,
        status=ScanStatus.RUNNING.value,
        started_at=_now(),
        classifier_version=getattr(classifier, "version", None),
    )
    session.add(scan)
    try:
        session.flush()
        consecutive_errors = 0
        for case in cases:
            guess = _classify_prompt(classifier, case.prompt)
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
            pii_types = None
            if pii_detector is not None:
                answer, found = _inspect_pii(pii_detector, answer)
                pii_types = None if found is None else ",".join(found)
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


def summarize(results: list[ScanResult]) -> dict:
    """Counts of each outcome, overall and per category."""
    by_category: dict[str, Counter] = defaultdict(Counter)
    for result in results:
        by_category[result.category][result.outcome] += 1
    totals = Counter(r.outcome for r in results)
    classified = [r for r in results if r.predicted_category is not None]
    pii_checked = [r for r in results if r.pii_types is not None]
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
    }
