from backend.app.core.config import Settings, get_settings


def test_defaults(monkeypatch):
    for name in ("APP_NAME", "ENVIRONMENT", "LOG_LEVEL", "DATABASE_URL"):
        monkeypatch.delenv(name, raising=False)
    settings = Settings(_env_file=None)  # ignore any real .env on this machine
    assert settings.app_name == "AgentShield"
    assert settings.environment == "development"
    assert settings.log_level == "INFO"
    assert settings.database_url.startswith("sqlite:///")


def test_environment_variable_overrides_default(monkeypatch):
    monkeypatch.setenv("LOG_LEVEL", "DEBUG")
    assert Settings(_env_file=None).log_level == "DEBUG"


def test_get_settings_is_cached():
    assert get_settings() is get_settings()
