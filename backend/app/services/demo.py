"""The built-in demo chatbots as stored applications: recognising them, filling an empty site, and keeping visitor scans in bounds.

A demo chatbot is recognised by its ADDRESS, not its name: the three live inside this API (DEMO_TARGET_BASE_URL plus their path), they are
rule-based and fictional, and scanning them reaches nothing outside this service. That is why the read-only demo key may scan them and
nothing else.
"""

import logging
import time
from collections.abc import Callable

import httpx
from sqlalchemy import select
from sqlalchemy.orm import Session

from backend.app.core.config import Settings, get_settings
from backend.app.database.models import Application, Scan
from backend.app.database.session import session_scope
from backend.app.services.connector import TargetNotAllowedError, validate_target_url
from target_app.profiles import PROFILES, TargetProfile

logger = logging.getLogger(__name__)

ScanRunner = Callable[[Session, Application], object]


def demo_addresses(settings: Settings | None = None) -> dict[str, TargetProfile]:
    """The cleaned address of each built-in demo chatbot on this server, mapped to its profile."""
    settings = settings or get_settings()
    base = settings.demo_target_base_url.strip().rstrip("/")
    found = {}
    for profile in PROFILES.values():
        try:
            found[validate_target_url(base + profile.mount, settings.allowed_target_host_list)] = profile
        except TargetNotAllowedError:  # the operator removed this server from the allowed targets: then it is no demo either
            continue
    return found


def is_demo_application(application: Application, settings: Settings | None = None) -> bool:
    return application.base_url.strip().rstrip("/") in demo_addresses(settings)


def prune_old_scans(session: Session, application_id: int, keep: int) -> int:
    """Delete the scans of one application beyond the newest `keep` (their results go with them). Returns how many were removed."""
    old = session.scalars(select(Scan).where(Scan.application_id == application_id).order_by(Scan.id.desc()).offset(keep)).all()
    for scan in old:
        session.delete(scan)
    if old:
        session.commit()
    return len(old)


def seed_demo_data(session: Session, run_scan_for: ScanRunner, settings: Settings | None = None) -> dict[str, int]:
    """Register each demo chatbot that is missing and scan each one that has no scan yet. Safe to call on every start: it does
    nothing once every demo chatbot has a scan. A name already used by a different application is left alone."""
    settings = settings or get_settings()
    applications = list(session.scalars(select(Application)))
    by_address = {a.base_url.strip().rstrip("/"): a for a in applications}
    names = {a.name for a in applications}
    added = scanned = 0
    for address, profile in demo_addresses(settings).items():
        application = by_address.get(address)
        if application is None:
            if profile.name in names:
                logger.warning("demo data: the name %r is taken by another application, so %s was not added", profile.name, profile.slug)
                continue
            application = Application(name=profile.name, base_url=address, description=profile.description)
            session.add(application)
            session.commit()
            added += 1
        if session.scalar(select(Scan.id).where(Scan.application_id == application.id).limit(1)) is None:
            run_scan_for(session, application)
            scanned += 1
    return {"added": added, "scanned": scanned}


def wait_until_serving(base_url: str, timeout_s: float = 180.0, interval_s: float = 2.0, transport: httpx.BaseTransport | None = None) -> bool:
    """Wait until this API answers its own /health (a scan of a demo chatbot calls back into it over HTTP)."""
    deadline = time.monotonic() + timeout_s
    while True:
        try:
            with httpx.Client(timeout=5.0, transport=transport) as client:
                if client.get(base_url.rstrip("/") + "/health").status_code == 200:
                    return True
        except httpx.HTTPError:
            pass
        if time.monotonic() >= deadline:
            return False
        time.sleep(interval_s)


def seed_when_ready(run_scan_for: ScanRunner, settings: Settings | None = None, wait: Callable[[str], bool] = wait_until_serving) -> None:
    """Start-up job (runs in a background thread): wait for the API to serve, then fill the demo data. Never raises."""
    settings = settings or get_settings()
    try:
        if not wait(settings.demo_target_base_url):
            logger.warning("demo data: the API did not answer at DEMO_TARGET_BASE_URL in time, so nothing was filled")
            return
        with session_scope() as session:
            result = seed_demo_data(session, run_scan_for, settings)
        logger.info("demo data: %d demo chatbots added, %d scanned", result["added"], result["scanned"])
    except Exception:
        logger.exception("demo data: filling the demo data failed")
