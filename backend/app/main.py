"""FastAPI application entry point.

Run from the project root, with the .venv active:
    python -m uvicorn backend.app.main:app --reload
Then open http://127.0.0.1:8000/health and http://127.0.0.1:8000/docs
"""

import logging

from fastapi import FastAPI, Response, status

from backend.app import __version__
from backend.app.api import applications, classify, scans, target
from backend.app.core.config import get_settings
from backend.app.core.logging_config import setup_logging
from backend.app.database.session import check_connection

settings = get_settings()
setup_logging(settings.log_level)
logger = logging.getLogger(__name__)

app = FastAPI(title=settings.app_name, version=__version__)
app.include_router(target.router)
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


@app.get("/health", tags=["system"])
def health(response: Response) -> dict[str, str]:
    """Report whether the API is running and whether the database answers."""
    database_up = check_connection()
    if not database_up:
        response.status_code = status.HTTP_503_SERVICE_UNAVAILABLE
    return {
        "status": "ok" if database_up else "degraded",
        "app": settings.app_name,
        "environment": settings.environment,
        "version": __version__,
        "database": "up" if database_up else "down",
    }
