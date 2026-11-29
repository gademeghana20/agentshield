"""render.yaml: the two free services for the live site. Checks the settings that would break the site or leak a secret."""

from pathlib import Path

import pytest
import yaml

ROOT = Path(__file__).resolve().parents[2]


def services() -> dict[str, dict]:
    data = yaml.safe_load((ROOT / "render.yaml").read_text(encoding="utf-8"))
    return {s["name"]: s for s in data["services"]}


def env(service: str) -> dict[str, dict]:
    return {e["key"]: e for e in services()[service]["envVars"]}


def test_there_are_exactly_the_api_and_the_dashboard():
    assert set(services()) == {"agentshield-api", "agentshield-dashboard"}


@pytest.mark.parametrize("name, part", [("agentshield-api", "api"), ("agentshield-dashboard", "dashboard")])
def test_each_service_is_free_built_from_the_dockerfile_and_picks_its_part(name, part):
    s = services()[name]
    assert s["plan"] == "free" and s["runtime"] == "docker" and s["dockerfilePath"] == "./Dockerfile"
    assert env(name)["SERVICE"]["value"] == part
    assert env(name)["ENVIRONMENT"]["value"] == "production"
    assert s["autoDeployTrigger"] == "checksPass"  # a push goes live only after the GitHub Actions checks pass


def test_both_services_sit_in_the_same_region():
    assert len({s["region"] for s in services().values()}) == 1


def test_no_secret_value_is_written_in_the_file():
    for name in services():
        for key, entry in env(name).items():
            if key in {"DATABASE_URL", "API_KEY", "API_READ_KEY", "API_BASE_URL"}:
                assert "value" not in entry, f"{name}: {key} must be entered in Render, generated, or copied from the API"
    assert env("agentshield-api")["DATABASE_URL"]["sync"] is False
    assert env("agentshield-api")["API_KEY"]["generateValue"] is True
    assert env("agentshield-api")["API_READ_KEY"]["generateValue"] is True


def test_the_dashboard_uses_the_keys_the_api_was_given():
    for key in ("API_KEY", "API_READ_KEY"):
        assert env("agentshield-dashboard")[key]["fromService"] == {"type": "web", "name": "agentshield-api", "envVarKey": key}


def test_the_demo_chatbots_are_called_on_the_port_the_api_listens_on():
    api = env("agentshield-api")
    assert api["DEMO_TARGET_BASE_URL"]["value"] == f"http://127.0.0.1:{api['PORT']['value']}"


def test_a_fresh_site_fills_itself_and_offers_the_demo():
    assert env("agentshield-api")["SEED_DEMO_DATA"]["value"] == "true"
    assert env("agentshield-dashboard")["DEMO_VIEWER"]["value"] == "true"


def test_sign_in_settings_keep_secrets_and_emails_out_of_the_file():
    dashboard = env("agentshield-dashboard")
    assert dashboard["AUTH_COOKIE_SECRET"] == {"key": "AUTH_COOKIE_SECRET", "generateValue": True}
    assert dashboard["AUTH_REDIRECT_URI"]["value"] == "https://agentshield-dashboard.onrender.com/oauth2callback"
    for private in ("AUTH_GOOGLE_CLIENT_ID", "AUTH_GOOGLE_CLIENT_SECRET", "ALLOWED_EMAILS"):
        assert private not in dashboard  # typed into Render by the owner
    assert "@" not in (ROOT / "render.yaml").read_text(encoding="utf-8")  # no email address in the file


def test_health_checks_point_at_each_programs_health_page():
    assert services()["agentshield-api"]["healthCheckPath"] == "/health"
    assert services()["agentshield-dashboard"]["healthCheckPath"] == "/_stcore/health"
