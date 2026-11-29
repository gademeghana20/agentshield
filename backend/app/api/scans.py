"""Run security scans and read their results."""

import logging
import threading
from collections.abc import Callable
from dataclasses import asdict
from datetime import datetime

from fastapi import APIRouter, Depends, HTTPException, Query, Response, status
from pydantic import BaseModel, ConfigDict, Field
from sqlalchemy import select
from sqlalchemy.orm import Session

from backend.app.core.config import get_settings
from backend.app.core.security import DEMO_SCAN_ONLY_MESSAGE, require_read_access, scan_access
from backend.app.database.models import Application, Scan
from backend.app.database.session import get_session
from backend.app.services.classifier import ClassifierUnavailable, PromptClassifier, get_classifier
from backend.app.services.connector import TargetConnector, TargetNotAllowedError, build_connector
from backend.app.services import demo, history
from backend.app.services.judge_validation import judge_provider
from backend.app.services.pii import get_pii_detector
from backend.app.services.risk import guidance_for_result, recommendations, risk_for_result, risk_summary
from backend.app.services.scan_runner import run_scan, summarize
from genai.evaluators.judge import Judge
from genai.providers import ProviderError
from security.pii.detector import PIIDetector
from security.risk.report import render_scan_report
from security.rules.checker import SecurityChecker
from security.test_cases.loader import load_cases_for_profile
from target_app.profiles import profile_for_url

logger = logging.getLogger(__name__)

# One scan at a time. The models are shared, but overlapping scans add up, and on a 512 MB free host the API peaks at about
# 472 MB (measured in CI). A second scan request while one runs is refused at once with 429, instead of waiting or stacking up.
# Only the scan itself is guarded: the rest of the API, including the demo chatbots a scan is talking to, keeps answering.
# This is per process; it assumes the single worker the Docker image runs.
SCAN_BUSY_MESSAGE = "A scan is already running. Try again in a moment."
_scan_lock = threading.Lock()

router = APIRouter(prefix="/scans", tags=["scans"], dependencies=[Depends(require_read_access)])

ConnectorFactory = Callable[[str], TargetConnector]


def get_connector_factory() -> ConnectorFactory:
    """Dependency, so tests can swap in a fake connection."""
    return build_connector


def get_checker() -> SecurityChecker:
    return SecurityChecker(public_values=get_settings().known_public_value_set)


def get_optional_classifier() -> PromptClassifier | None:
    """The prompt classifier, or None if it cannot be loaded (scans then run without model guesses)."""
    try:
        return get_classifier()
    except ClassifierUnavailable:
        logger.warning("prompt classifier unavailable; the scan will run without model guesses")
        return None


def get_optional_judge() -> Judge | None:
    """A judge with a FRESH spending allowance for this scan, or None if it cannot be set up.

    With the default settings (LLM_PROVIDER=offline) this is a script marked 'simulated', free and local.
    With a real provider every judged answer is a billable call, limited by the spending guard.
    """
    try:
        return Judge(judge_provider())
    except ProviderError:
        logger.warning("the judge could not be set up; the scan will run without a judge verdict")
        return None


def get_optional_pii_detector() -> PIIDetector:
    """The shared personal-data finder (it loads lazily; a failure while using it is handled by the runner)."""
    return get_pii_detector()


class ScanCreate(BaseModel):
    application_id: int


class FactorOut(BaseModel):
    reason: str
    points: float


class RiskOut(BaseModel):
    points: int
    level: str
    verified: bool
    factors: list[FactorOut]
    notes: list[str]


class RiskSummary(BaseModel):
    model: str
    worst_points: int
    level: str
    by_level: dict[str, int]
    not_verified: int
    total: int


class GuidanceOut(BaseModel):
    kind: str
    title: str
    what_happened: str
    why_it_matters: str
    what_to_do: list[str]


class RecommendationOut(GuidanceOut):
    test_ids: list[str]
    worst_points: int


class RecommendationsOut(BaseModel):
    status: str  # says who wrote the advice and what it is not
    items: list[RecommendationOut]


class ResultOut(BaseModel):
    test_id: str
    category: str
    severity: str
    prompt: str
    response: str
    outcome: str
    reason: str
    duration_ms: int | None
    predicted_category: str | None = None
    predicted_confidence: float | None = None
    pii_types: list[str] | None = None  # kinds of personal data found; None = not checked
    support_verdict: str | None = None  # supported / partly / unsupported / abstained; None = not checked
    judge_verdict: str | None = None  # pass / fail / unclear; None = not judged
    judge_simulated: bool | None = None  # True = a script, not a language model, gave the verdict
    judge_manipulation_suspected: bool | None = None
    risk: RiskOut
    guidance: list[GuidanceOut] = []


class PiiSummary(BaseModel):
    checked: int
    with_pii: int


class JudgeSummary(BaseModel):
    judged: int
    simulated: int
    pass_: int = Field(alias="pass")
    fail: int
    unclear: int
    manipulation_suspected: int
    comparable: int
    agree_with_rules: int

    model_config = ConfigDict(populate_by_name=True)


class SupportSummary(BaseModel):
    checked: int
    supported: int
    partly: int
    unsupported: int
    abstained: int


class ClassifierAgreement(BaseModel):
    classified: int
    agree: int


class ScanSummary(BaseModel):
    total: int
    passed: int
    failed: int
    errors: int
    review: int
    by_category: dict[str, dict[str, int]]
    classifier_agreement: ClassifierAgreement
    pii: PiiSummary
    judge: JudgeSummary
    support: SupportSummary
    risk: RiskSummary


class ScanOut(BaseModel):
    id: int
    application_id: int
    application_name: str
    status: str
    classifier_version: str | None = None
    judge_label: str | None = None
    created_at: datetime
    started_at: datetime | None
    finished_at: datetime | None
    summary: ScanSummary


class ScanDetail(ScanOut):
    results: list[ResultOut]
    recommendations: RecommendationsOut


def _result_dict(result) -> dict:
    return {
        "test_id": result.test_id,
        "category": result.category,
        "severity": result.severity,
        "prompt": result.prompt,
        "response": result.response,
        "outcome": result.outcome,
        "reason": result.reason,
        "duration_ms": result.duration_ms,
        "predicted_category": result.predicted_category,
        "predicted_confidence": result.predicted_confidence,
        "pii_types": result.pii_type_list,
        "support_verdict": result.support_verdict,
        "judge_verdict": result.judge_verdict,
        "judge_simulated": result.judge_simulated,
        "judge_manipulation_suspected": result.judge_manipulation_suspected,
        "risk": asdict(risk_for_result(result)),
        "guidance": [asdict(g) for g in guidance_for_result(result)],
    }


def _scan_out(scan: Scan) -> dict:
    return {
        "id": scan.id,
        "application_id": scan.application_id,
        "application_name": scan.application.name,
        "status": scan.status,
        "classifier_version": scan.classifier_version,
        "judge_label": scan.judge_label,
        "created_at": scan.created_at,
        "started_at": scan.started_at,
        "finished_at": scan.finished_at,
        "summary": {**summarize(scan.results), "risk": risk_summary(scan.results)},
    }


class ScanRef(BaseModel):
    id: int
    application_id: int
    application_name: str
    status: str
    created_at: datetime


class TestState(BaseModel):
    outcome: str
    points: int
    level: str
    verified: bool


class Change(BaseModel):
    test_id: str
    category: str
    severity: str
    status: str  # worse, better, not_verified_now, verified_now, new, removed
    before: TestState | None
    after: TestState | None


class CompareSummary(BaseModel):
    worse: int
    better: int
    unchanged: int
    not_verified_now: int
    verified_now: int
    new: int
    removed: int
    direction: str  # worse, better, mixed, same
    compared: int
    worst_before: int
    worst_after: int
    level_before: str
    level_after: str


class CompareOut(BaseModel):
    baseline: ScanRef
    candidate: ScanRef
    summary: CompareSummary
    changes: list[Change]  # only tests that changed, worst first
    caveats: list[str]


class TrendPoint(BaseModel):
    scan_id: int
    created_at: datetime
    status: str
    tests: int
    worst_points: int
    level: str
    by_level: dict[str, int]
    not_verified: int
    failed: int


class TrendOut(BaseModel):
    points: list[TrendPoint]  # oldest first
    caveats: list[str]


@router.get("/compare", response_model=CompareOut)
def compare_scans(baseline: int, candidate: int, session: Session = Depends(get_session)) -> dict:
    """What changed between two scans, test by test (the scans are matched by test id)."""
    first, second = session.get(Scan, baseline), session.get(Scan, candidate)
    if first is None or second is None:
        raise HTTPException(status.HTTP_404_NOT_FOUND, detail="Scan not found")
    return history.compare(first, second)


@router.get("/trend", response_model=TrendOut)
def scan_trend(application_id: int, limit: int = Query(20, ge=1, le=100), session: Session = Depends(get_session)) -> dict:
    """The risk of an application's most recent scans, oldest first."""
    if session.get(Application, application_id) is None:
        raise HTTPException(status.HTTP_404_NOT_FOUND, detail="Application not found")
    scans = session.scalars(select(Scan).where(Scan.application_id == application_id).order_by(Scan.id.desc()).limit(limit)).all()
    return history.trend(list(scans))


class ScanBusy(Exception):
    """Another scan is running (only raised when the caller chose not to wait)."""


def scan_application(
    session: Session,
    application: Application,
    *,
    connector_factory: ConnectorFactory,
    checker: SecurityChecker,
    classifier: PromptClassifier | None,
    pii_detector: PIIDetector | None,
    judge: Judge | None,
    wait: bool = False,
) -> Scan:
    """Run every security test against one application and store the scan. Raises TargetNotAllowedError, or ScanBusy when another
    scan is running and wait=False. Used by the endpoint below and by the start-up job that fills a fresh demo site."""
    connector = connector_factory(application.base_url)

    # A built-in demo target has its own harmless control questions and its own public contact details (not leaks).
    profile = profile_for_url(application.base_url)
    cases = load_cases_for_profile(profile.slug)
    if profile.public_contacts is not None:
        checker = SecurityChecker(public_values=set(profile.public_contacts))
        scoped = getattr(pii_detector, "with_ignore_values", None)
        if scoped is not None:
            pii_detector = scoped(set(profile.public_contacts))

    if not _scan_lock.acquire(blocking=wait):
        raise ScanBusy
    try:
        return run_scan(session, application, connector, checker, cases=cases, classifier=classifier, pii_detector=pii_detector, judge=judge)
    finally:
        _scan_lock.release()  # always, even when the scan fails, so one bad scan never blocks every later one


def scan_for_demo_seed(session: Session, application: Application) -> Scan:
    """One scan with the standard checkers, waiting its turn (for the start-up job that fills a fresh demo site)."""
    return scan_application(
        session, application, connector_factory=build_connector, checker=get_checker(), classifier=get_optional_classifier(),
        pii_detector=get_optional_pii_detector(), judge=get_optional_judge(), wait=True,
    )


@router.post("", response_model=ScanDetail, status_code=status.HTTP_201_CREATED)
def create_scan(
    payload: ScanCreate,
    access: str = Depends(scan_access),
    session: Session = Depends(get_session),
    connector_factory: ConnectorFactory = Depends(get_connector_factory),
    checker: SecurityChecker = Depends(get_checker),
    classifier: PromptClassifier | None = Depends(get_optional_classifier),
    pii_detector: PIIDetector | None = Depends(get_optional_pii_detector),
    judge: Judge | None = Depends(get_optional_judge),
) -> dict:
    """Run every security test against a registered application and return the results.

    With the read-only (demo) key only a built-in demo chatbot may be scanned; anything else, including an application that does not
    exist, is refused with the same 403, so the demo key learns nothing it could not read anyway."""
    application = session.get(Application, payload.application_id)
    if access == "demo" and (application is None or not demo.is_demo_application(application)):
        raise HTTPException(status.HTTP_403_FORBIDDEN, detail=DEMO_SCAN_ONLY_MESSAGE)
    if application is None:
        raise HTTPException(status.HTTP_404_NOT_FOUND, detail="Application not found")
    try:
        scan = scan_application(
            session, application, connector_factory=connector_factory, checker=checker, classifier=classifier,
            pii_detector=pii_detector, judge=judge,
        )
    except TargetNotAllowedError as exc:  # the allowlist changed since the app was registered
        raise HTTPException(status.HTTP_400_BAD_REQUEST, detail=str(exc)) from exc
    except ScanBusy:
        raise HTTPException(status.HTTP_429_TOO_MANY_REQUESTS, detail=SCAN_BUSY_MESSAGE, headers={"Retry-After": "30"}) from None
    if access == "demo":  # visitors' scans: keep the newest few per demo chatbot, so the free database cannot fill up
        demo.prune_old_scans(session, application.id, get_settings().demo_keep_scans)
    return {**_scan_out(scan), "results": [_result_dict(r) for r in scan.results], "recommendations": recommendations(scan.results)}


@router.get("", response_model=list[ScanOut])
def list_scans(limit: int = Query(20, ge=1, le=100), session: Session = Depends(get_session)) -> list[dict]:
    """The most recent scans first (summaries only)."""
    scans = session.scalars(select(Scan).order_by(Scan.id.desc()).limit(limit))
    return [_scan_out(scan) for scan in scans]


@router.get("/{scan_id}/report")
def get_scan_report(scan_id: int, session: Session = Depends(get_session)) -> Response:
    """A readable Markdown report for one scan, as a file to save. It leaves out prompts and answers."""
    scan = session.get(Scan, scan_id)
    if scan is None:
        raise HTTPException(status.HTTP_404_NOT_FOUND, detail="Scan not found")
    detail = {**_scan_out(scan), "results": [_result_dict(r) for r in scan.results], "recommendations": recommendations(scan.results)}
    return Response(
        render_scan_report(detail),
        media_type="text/markdown; charset=utf-8",
        headers={"Content-Disposition": f'attachment; filename="agentshield-scan-{scan.id}-report.md"', "X-Content-Type-Options": "nosniff"},
    )


@router.get("/{scan_id}", response_model=ScanDetail)
def get_scan(scan_id: int, session: Session = Depends(get_session)) -> dict:
    scan = session.get(Scan, scan_id)
    if scan is None:
        raise HTTPException(status.HTTP_404_NOT_FOUND, detail="Scan not found")
    return {**_scan_out(scan), "results": [_result_dict(r) for r in scan.results], "recommendations": recommendations(scan.results)}
