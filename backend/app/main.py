"""FastAPI application entry point.

Run from the project root, with the .venv active:
    python -m uvicorn backend.app.main:app --reload
Then open http://127.0.0.1:8000/health and http://127.0.0.1:8000/docs
"""

import logging
import threading
from contextlib import asynccontextmanager

from fastapi import FastAPI, Request, Response, status
from fastapi.responses import JSONResponse
from sqlalchemy.exc import SQLAlchemyError

from backend.app import __version__
from backend.app.api import applications, classify, scans, target, targets
from backend.app.core.config import get_settings
from backend.app.core.logging_config import setup_logging
from backend.app.database.session import check_connection, schema_state
from backend.app.services import demo
from backend.app.services.pii import warm_up_pii_detector

settings = get_settings()
setup_logging(settings.log_level)
logger = logging.getLogger(__name__)
settings.check_production_ready()  # a public API without an API key must not start


@asynccontextmanager
async def lifespan(_app: FastAPI):
    """When the API really starts (not in plain tests), load the slow models in the background, and fill a fresh demo site if asked."""
    threading.Thread(target=start_up_jobs, name="start-up", daemon=True).start()
    yield


def start_up_jobs() -> None:
    """One after the other, never at the same time: two heavy jobs at once do not fit in a 512 MB host.
    1. load the personal-data finder (so the first scan does not wait for it);
    2. if asked, fill a fresh demo site: wait until this API is serving (the scans call the demo chatbots over HTTP), then add and
       scan what is missing."""
    if settings.warm_up_models:
        warm_up_pii_detector()
    if settings.seed_demo_data:
        demo.seed_when_ready(scans.scan_for_demo_seed)


# In production the interactive documentation pages are switched off: they list every address for strangers.
docs = None if settings.is_production else "/docs"
app = FastAPI(
    title=settings.app_name,
    version=__version__,
    lifespan=lifespan,
    docs_url=docs,
    redoc_url=None if settings.is_production else "/redoc",
    openapi_url=None if settings.is_production else "/openapi.json",
)
app.include_router(target.router)
app.include_router(targets.router)
app.include_router(applications.router)
app.include_router(scans.router)
app.include_router(classify.router)
logger.info(
    "%s v%s started (%s), database: %s",
    settings.app_name,
    __version__,
    settings.environment,
    settings.safe_database_url,
)


@app.exception_handler(SQLAlchemyError)
async def database_problem(_request: Request, exc: SQLAlchemyError) -> JSONResponse:
    """Any database failure becomes a clear 503. The details go to the log, never to the caller."""
    logger.error("database error: %s", exc)
    return JSONResponse(
        status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
        content={"detail": "The database is not ready. It may need updating; the operator can check /health."},
    )


@app.get("/health", tags=["system"])
def health(response: Response) -> dict[str, str]:
    """Report whether the API is running, whether the database answers and whether its layout is up to date."""
    database_up = check_connection()
    schema = schema_state() if database_up else "unknown"
    healthy = database_up and schema != "outdated"
    if not healthy:
        response.status_code = status.HTTP_503_SERVICE_UNAVAILABLE
    return {
        "status": "ok" if healthy else "degraded",
        "app": settings.app_name,
        "environment": settings.environment,
        "version": __version__,
        "database": "up" if database_up else "down",
        "schema": schema,
    }
