import pytest
from fastapi.testclient import TestClient
from sqlalchemy import String, select
from sqlalchemy.orm import DeclarativeBase, Mapped, mapped_column

from backend.app import __version__
from backend.app.core.config import Settings
from backend.app.database import session as db
from backend.app.main import app


class _TestBase(DeclarativeBase):
    """Private base so these throwaway tables never leak into the real `Base`."""


class _Note(_TestBase):
    __tablename__ = "notes"
    id: Mapped[int] = mapped_column(primary_key=True)
    text: Mapped[str] = mapped_column(String(50))


@pytest.fixture
def sqlite_url(tmp_path):
    url = f"sqlite:///{tmp_path / 'test.db'}"
    _TestBase.metadata.create_all(db.get_engine(url))
    return url


# ---- connection check -----------------------------------------------------

def test_check_connection_true(sqlite_url):
    assert db.check_connection(sqlite_url) is True


def test_check_connection_false_for_unreachable_database(tmp_path):
    bad_url = f"sqlite:///{tmp_path / 'missing_folder' / 'x.db'}"
    assert db.check_connection(bad_url) is False


# ---- sessions -------------------------------------------------------------

def test_session_scope_saves_on_success(sqlite_url):
    with db.session_scope(sqlite_url) as session:
        session.add(_Note(text="hello"))
    with db.session_scope(sqlite_url) as session:
        assert session.scalars(select(_Note.text)).all() == ["hello"]


def test_session_scope_rolls_back_on_error(sqlite_url):
    with pytest.raises(RuntimeError):
        with db.session_scope(sqlite_url) as session:
            session.add(_Note(text="should not be saved"))
            session.flush()
            raise RuntimeError("boom")
    with db.session_scope(sqlite_url) as session:
        assert session.scalars(select(_Note)).all() == []


def test_get_session_dependency_yields_and_closes(monkeypatch, sqlite_url):
    monkeypatch.setattr(db, "get_engine", lambda url=None: db._engine_for(sqlite_url))
    generator = db.get_session()
    session = next(generator)
    assert session.execute(select(1)).scalar() == 1
    with pytest.raises(StopIteration):
        next(generator)


# ---- settings -------------------------------------------------------------

def test_postgres_url_is_routed_to_psycopg_driver():
    settings = Settings(_env_file=None, database_url="postgresql://u:p@host:5432/db")
    assert settings.database_url == "postgresql+psycopg://u:p@host:5432/db"


def test_postgres_short_scheme_is_also_routed():
    settings = Settings(_env_file=None, database_url="postgres://u:p@host/db")
    assert settings.database_url.startswith("postgresql+psycopg://")


def test_safe_database_url_hides_password():
    settings = Settings(_env_file=None, database_url="postgresql://app:s3cretpw@host:5432/db")
    assert "s3cretpw" not in settings.safe_database_url
    assert "app" in settings.safe_database_url


# ---- /health reports database status ---------------------------------------

client = TestClient(app)


def test_health_ok_when_database_up(monkeypatch):
    monkeypatch.setattr("backend.app.main.check_connection", lambda: True)
    # The health check also asks whether the database layout is up to date. Pin it: otherwise this test depends on whether the
    # machine running it has an up-to-date development database (a laptop did, a clean CI machine did not).
    monkeypatch.setattr("backend.app.main.schema_state", lambda: "current")
    response = client.get("/health")
    assert response.status_code == 200
    body = response.json()
    assert body["status"] == "ok"
    assert body["database"] == "up"
    assert body["version"] == __version__


def test_health_degraded_when_database_down(monkeypatch):
    monkeypatch.setattr("backend.app.main.check_connection", lambda: False)
    response = client.get("/health")
    assert response.status_code == 503
    assert response.json()["status"] == "degraded"
    assert response.json()["database"] == "down"
