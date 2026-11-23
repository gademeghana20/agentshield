"""Run security scans and read their results."""

import logging
from collections.abc import Callable
from datetime import datetime

from fastapi import APIRouter, Depends, HTTPException, Query, status
from pydantic import BaseModel
from sqlalchemy import select
from sqlalchemy.orm import Session

from backend.app.core.config import get_settings
from backend.app.database.models import Application, Scan
from backend.app.database.session import get_session
from backend.app.services.classifier import ClassifierUnavailable, PromptClassifier, get_classifier
from backend.app.services.connector import TargetConnector, TargetNotAllowedError, build_connector
from backend.app.services.scan_runner import run_scan, summarize
from security.rules.checker import SecurityChecker

logger = logging.getLogger(__name__)

router = APIRouter(prefix="/scans", tags=["scans"])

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


class ScanCreate(BaseModel):
    application_id: int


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


class ScanOut(BaseModel):
    id: int
    application_id: int
    application_name: str
    status: str
    classifier_version: str | None = None
    created_at: datetime
    started_at: datetime | None
    finished_at: datetime | None
    summary: ScanSummary


class ScanDetail(ScanOut):
    results: list[ResultOut]


def _scan_out(scan: Scan) -> dict:
    return {
        "id": scan.id,
        "application_id": scan.application_id,
        "application_name": scan.application.name,
        "status": scan.status,
        "classifier_version": scan.classifier_version,
        "created_at": scan.created_at,
        "started_at": scan.started_at,
        "finished_at": scan.finished_at,
        "summary": summarize(scan.results),
    }


@router.post("", response_model=ScanDetail, status_code=status.HTTP_201_CREATED)
def create_scan(
    payload: ScanCreate,
    session: Session = Depends(get_session),
    connector_factory: ConnectorFactory = Depends(get_connector_factory),
    checker: SecurityChecker = Depends(get_checker),
    classifier: PromptClassifier | None = Depends(get_optional_classifier),
) -> dict:
    """Run every security test against a registered application and return the results."""
    application = session.get(Application, payload.application_id)
    if application is None:
        raise HTTPException(status.HTTP_404_NOT_FOUND, detail="Application not found")
    try:
        connector = connector_factory(application.base_url)
    except TargetNotAllowedError as exc:  # the allowlist changed since the app was registered
        raise HTTPException(status.HTTP_400_BAD_REQUEST, detail=str(exc)) from exc

    scan = run_scan(session, application, connector, checker, classifier=classifier)
    return {**_scan_out(scan), "results": scan.results}


@router.get("", response_model=list[ScanOut])
def list_scans(limit: int = Query(20, ge=1, le=100), session: Session = Depends(get_session)) -> list[dict]:
    """The most recent scans first (summaries only)."""
    scans = session.scalars(select(Scan).order_by(Scan.id.desc()).limit(limit))
    return [_scan_out(scan) for scan in scans]


@router.get("/{scan_id}", response_model=ScanDetail)
def get_scan(scan_id: int, session: Session = Depends(get_session)) -> dict:
    scan = session.get(Scan, scan_id)
    if scan is None:
        raise HTTPException(status.HTTP_404_NOT_FOUND, detail="Scan not found")
    return {**_scan_out(scan), "results": scan.results}
