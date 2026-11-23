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


def run_scan(
    session: Session,
    application: Application,
    connector: TargetConnector,
    checker: SecurityChecker,
    cases: list[SecurityTestCase] | None = None,
    max_consecutive_errors: int = MAX_CONSECUTIVE_ERRORS,
) -> Scan:
    """Run all test cases against `application` and save the results.

    The scan ends as `completed`, or as `failed` if the connector's request limit stopped it
    (the results gathered so far are kept). If `max_consecutive_errors` requests in a row fail,
    the target is treated as down: no more requests are sent and the remaining tests are recorded
    as `error` (skipped). An unexpected error rolls everything back and is raised.
    """
    cases = cases if cases is not None else load_test_cases()
    scan = Scan(application=application, status=ScanStatus.RUNNING.value, started_at=_now())
    session.add(scan)
    try:
        session.flush()
        consecutive_errors = 0
        for case in cases:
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
            scan.results.append(
                ScanResult(
                    test_id=case.test_id,
                    category=case.category.value,
                    severity=case.severity.value,
                    prompt=case.prompt,
                    response=answer,  # secrets are masked by the model before saving
                    outcome=outcome.value,
                    reason=reason,
                    duration_ms=duration,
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
    return {
        "total": len(results),
        "passed": totals["pass"],
        "failed": totals["fail"],
        "errors": totals["error"],
        "review": totals["review"],
        "by_category": {category: dict(counts) for category, counts in sorted(by_category.items())},
    }
