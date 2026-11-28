"""Database connection helpers. Works with SQLite (local dev) and Postgres (hosted, later).

Nothing connects when this file is imported. Connections open on first use.
"""

from collections.abc import Iterator
from contextlib import contextmanager
from functools import lru_cache
from pathlib import Path

from sqlalchemy import Engine, create_engine, text
from sqlalchemy.engine import make_url
from sqlalchemy.orm import DeclarativeBase, Session, sessionmaker

from backend.app.core.config import get_settings


class Base(DeclarativeBase):
    """Parent class for all database table models (added in Phase 2)."""


@lru_cache
def _engine_for(url: str) -> Engine:
    if make_url(url).get_backend_name() == "sqlite":
        # FastAPI may use a connection from a different thread than the one that opened it.
        return create_engine(url, connect_args={"check_same_thread": False})
    # Hosted Postgres closes idle connections, so test each one before using it.
    return create_engine(url, pool_pre_ping=True, pool_recycle=1800)


def get_engine(url: str | None = None) -> Engine:
    return _engine_for(url or get_settings().database_url)


def get_session() -> Iterator[Session]:
    """FastAPI dependency: gives a request its own session and always closes it."""
    session = sessionmaker(bind=get_engine(), expire_on_commit=False)()
    try:
        yield session
    finally:
        session.close()


@contextmanager
def session_scope(url: str | None = None) -> Iterator[Session]:
    """Do some work in one transaction: save if it succeeds, undo everything if it fails."""
    session = sessionmaker(bind=get_engine(url), expire_on_commit=False)()
    try:
        yield session
        session.commit()
    except Exception:
        session.rollback()
        raise
    finally:
        session.close()


def schema_state(url: str | None = None) -> str:
    """Is the database's layout the one this code expects? 'current', 'outdated' or 'unknown'.

    Compares the migration the database is on with the newest migration in the code. 'unknown' means
    the check itself could not run (for example the migrations folder is missing), which is not an error.
    """
    from alembic.script import ScriptDirectory

    migrations = Path(__file__).resolve().parents[3] / "migrations"
    try:
        head = ScriptDirectory(str(migrations)).get_current_head()
    except Exception:
        return "unknown"
    try:
        with get_engine(url).connect() as connection:
            row = connection.execute(text("SELECT version_num FROM alembic_version")).first()
    except Exception:
        return "outdated"  # the database answers but has no migration record: no migration has been applied
    return "current" if row is not None and row[0] == head else "outdated"


def check_connection(url: str | None = None) -> bool:
    """Return True if the database answers a trivial query."""
    try:
        with get_engine(url).connect() as connection:
            connection.execute(text("SELECT 1"))
        return True
    except Exception:
        return False
