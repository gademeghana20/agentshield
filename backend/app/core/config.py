"""Application settings.

Values come from environment variables or a `.env` file in the project root.
Nothing secret is hardcoded here: real values live in `.env`, which Git ignores.
"""

from functools import lru_cache
from pathlib import Path

from pydantic import field_validator
from pydantic_settings import BaseSettings, SettingsConfigDict
from sqlalchemy.engine import make_url

# backend/app/core/config.py -> parents[3] is the project root (the agentshield folder)
PROJECT_ROOT = Path(__file__).resolve().parents[3]


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=PROJECT_ROOT / ".env",
        env_file_encoding="utf-8",
        extra="ignore",  # ignore unrelated variables in .env
    )

    app_name: str = "AgentShield"
    environment: str = "development"
    log_level: str = "INFO"
    # SQLite file for local development. A hosted Postgres URL replaces this later.
    database_url: str = "sqlite:///./agentshield_dev.db"

    @field_validator("database_url")
    @classmethod
    def _use_psycopg_driver(cls, value: str) -> str:
        """Hosted providers give 'postgresql://...'. Route it to the psycopg 3 driver we use."""
        value = value.strip()
        for prefix in ("postgresql://", "postgres://"):
            if value.startswith(prefix):
                return "postgresql+psycopg://" + value[len(prefix):]
        return value

    @property
    def safe_database_url(self) -> str:
        """The database URL with the password hidden, safe to log or display."""
        return make_url(self.database_url).render_as_string(hide_password=True)


@lru_cache
def get_settings() -> Settings:
    """Create the settings once and reuse them everywhere."""
    return Settings()
