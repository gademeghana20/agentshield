"""Application settings.

Values come from environment variables or a `.env` file in the project root.
Nothing secret is hardcoded here: real values live in `.env`, which Git ignores.
"""

from functools import lru_cache
from pathlib import Path

from pydantic import Field, SecretStr, field_validator, model_validator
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

    # Outbound safety rules for talking to the AI apps we test.
    # AgentShield may only contact these hosts (comma-separated, exact match).
    allowed_target_hosts: str = "127.0.0.1,localhost"
    # Where this API can reach itself. The built-in demo targets live on the same API, so a scan of one calls back here.
    demo_target_base_url: str = "http://127.0.0.1:8000"
    # Hosted demo: when the database has no demo chatbots yet, register the three and scan each once at start-up, so a fresh site is
    # never empty. Off by default (a laptop or a test database is never filled behind your back).
    seed_demo_data: bool = False
    # Demo visitors may scan the built-in demo chatbots with the read-only key. To keep the database small, a visitor's scan removes
    # the oldest scans of that chatbot beyond this many.
    demo_keep_scans: int = Field(default=20, ge=2, le=500)
    connector_timeout_seconds: float = 10.0
    connector_max_response_bytes: int = 20_000
    connector_max_requests: int = 100  # per connector, i.e. per scan

    # Language-model provider for the GenAI features. "offline" needs no account and uses a scripted
    # stand-in whose output is marked as simulated. A real provider costs money: keep the limits low.
    llm_provider: str = "offline"
    llm_model: str = "claude-haiku-5-5"
    anthropic_api_key: SecretStr | None = None  # never printed; set it in .env, never in code
    llm_timeout_seconds: float = 30.0
    llm_max_output_tokens: int = 1024
    llm_max_calls_per_run: int = 200
    llm_max_total_tokens: int = 200_000
    llm_allowed_hosts: str = "api.anthropic.com"  # comma-separated; only these may be contacted

    # Load the slower models (personal-data finder) in the background when the API starts.
    warm_up_models: bool = True

    # Optional key for the actions that change things (register an app, run a scan). Unset = open, which is
    # fine on your own laptop. With ENVIRONMENT=production the API refuses to start without one.
    api_key: SecretStr | None = None
    # Optional second key that can only READ (see core/security.py). Used by the dashboard's read-only demo viewer. It must differ from API_KEY.
    api_read_key: SecretStr | None = None

    @model_validator(mode="after")
    def _read_key_must_differ_from_the_full_key(self) -> "Settings":
        full = self.api_key.get_secret_value().strip() if self.api_key else ""
        read = self.api_read_key.get_secret_value().strip() if self.api_read_key else ""
        if full and read and full == read:
            raise ValueError("API_READ_KEY must be different from API_KEY, otherwise it is not read-only")
        return self

    @property
    def is_production(self) -> bool:
        return self.environment.strip().lower() == "production"

    def check_production_ready(self) -> None:
        """Refuse to run a public (production) API that anyone could use to start scans."""
        if self.is_production and not (self.api_key and self.api_key.get_secret_value().strip()):
            raise RuntimeError("ENVIRONMENT=production requires API_KEY to be set (see .env.example).")

    @property
    def llm_allowed_host_list(self) -> list[str]:
        return [h.strip().lower() for h in self.llm_allowed_hosts.split(",") if h.strip()]

    # Contact details the tested app is allowed to show (comma-separated). Anything else that
    # looks like an email or phone number in an answer is treated as a leak. Demo shop values.
    known_public_values: str = "help@northwind-outfitters.example,555-0100"

    @property
    def allowed_target_host_list(self) -> list[str]:
        return [h.strip().lower() for h in self.allowed_target_hosts.split(",") if h.strip()]

    @property
    def known_public_value_set(self) -> set[str]:
        return {v.strip() for v in self.known_public_values.split(",") if v.strip()}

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
