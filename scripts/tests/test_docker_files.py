"""Docker is not installed on this machine, so check what can be checked without it: the Dockerfile, .dockerignore and
docker-compose.yml are consistent with the repository and with each other. The real build runs in GitHub Actions."""

import fnmatch
import json
import re
from pathlib import Path

import pytest
import yaml

ROOT = Path(__file__).resolve().parents[2]


def read(name: str) -> str:
    return (ROOT / name).read_text(encoding="utf-8")


def stages() -> dict[str, list[str]]:
    """Dockerfile instructions per stage name (continuation lines joined, comments dropped)."""
    text = read("Dockerfile").replace("\\\n", " ")
    result, current = {}, None
    for line in text.splitlines():
        m = re.match(r"FROM\s+(\S+)\s+AS\s+(\w+)", line)
        if m:
            current = m.group(2)
            result[current] = [f"FROM {m.group(1)}"]
        elif current and line.strip() and not line.strip().startswith("#"):
            result[current].append(line.strip())
    return result


def instructions(stage: str, keyword: str) -> list[str]:
    inherited = stages()["base"] if stage != "base" else []
    return [line.split(None, 1)[1] for line in inherited + stages()[stage] if line.split(None, 1)[0] == keyword]


def copy_sources(stage: str) -> list[str]:
    return [line.split()[0] for line in instructions(stage, "COPY")]


def ignore_patterns() -> list[str]:
    return [line.strip() for line in read(".dockerignore").splitlines() if line.strip() and not line.startswith(("#", "!"))]


def ignored(path: str) -> bool:
    """Whether .dockerignore would drop this path (a simple reading: the path or a parent matches, or a glob matches)."""
    parts = path.split("/")
    for pattern in ignore_patterns():
        pattern = pattern.rstrip("/")
        for i in range(1, len(parts) + 1):
            candidate = "/".join(parts[:i])
            if fnmatch.fnmatch(candidate, pattern) or (pattern.startswith("**/") and fnmatch.fnmatch(parts[i - 1], pattern[3:])):
                return True
    return False


# ---- the Dockerfile -----------------------------------------------------------------------------------------

def test_there_are_two_targets_built_from_one_pinned_base():
    assert set(stages()) == {"base", "api", "dashboard", "final"}
    assert stages()["base"][0] == "FROM python:3.12-slim"  # a tag, never `latest`


def test_the_last_stage_only_picks_api_or_dashboard_and_defaults_to_the_api():
    # Render cannot choose a target, so it builds the last stage; SERVICE (a build argument) says which part that is
    assert stages()["final"] == ["FROM ${SERVICE}"]
    assert re.search(r"^ARG SERVICE=api$", read("Dockerfile"), re.M)


@pytest.mark.parametrize("stage, default_port", [("api", "8000"), ("dashboard", "8501")])
def test_each_program_listens_on_the_port_the_host_gives_it(stage, default_port):
    assert f"${{PORT:-{default_port}}}" in instructions(stage, "CMD")[-1]
    assert f"${{PORT:-{default_port}}}" in instructions(stage, "HEALTHCHECK")[-1]


@pytest.mark.parametrize("stage", ["api", "dashboard"])
def test_each_image_runs_as_an_ordinary_user_with_a_health_check_and_a_command(stage):
    assert "app" in instructions(stage, "USER")
    assert instructions(stage, "HEALTHCHECK")
    assert instructions(stage, "CMD")
    last_user = [line for line in stages()[stage] if line.startswith(("USER", "CMD"))]
    assert last_user[0].startswith("USER"), "switch to the ordinary user before the command"


@pytest.mark.parametrize("stage", ["api", "dashboard"])
def test_everything_copied_into_an_image_exists_and_is_not_thrown_away_by_dockerignore(stage):
    for source in copy_sources(stage):
        assert (ROOT / source).exists(), source
        assert not ignored(source), f"{source} is copied but .dockerignore drops it"


def test_the_api_image_carries_every_folder_the_running_api_imports():
    needed = set()
    for folder in ("backend", "genai", "ml", "security", "target_app"):
        for path in (ROOT / folder).rglob("*.py"):
            if "tests" in path.parts or "__pycache__" in path.parts:
                continue
            needed.update(re.findall(r"^\s*(?:from|import)\s+(backend|genai|ml|security|target_app)\b", path.read_text(encoding="utf-8"), re.M))
    assert needed <= set(copy_sources("api")), needed - set(copy_sources("api"))
    for source in ("alembic.ini", "migrations", "requirements.txt", "requirements"):
        assert source in copy_sources("api")


def test_the_model_and_the_knowledge_base_survive_dockerignore():
    for path in ("ml/models/prompt_classifier_v1/model.joblib", "ml/models/prompt_classifier_v1/manifest.json",
                 "ml/models/test_evaluations.json", "target_app/knowledge_base", "target_app/orbit/knowledge_base",
                 "target_app/lumen/knowledge_base", "security/test_cases/profiles/orbit.json", "security/test_cases/profiles/lumen.json",
                 "security/test_cases", "migrations/env.py", "backend/app/main.py"):
        assert (ROOT / path).exists(), path
        assert not ignored(path), path


def test_the_dashboard_image_holds_only_the_screens_and_the_dashboard_needs_nothing_else():
    assert copy_sources("dashboard") == ["requirements/constraints.txt", "frontend/dashboard", ".streamlit/config.toml"]
    for path in (ROOT / "frontend" / "dashboard").rglob("*.py"):
        text = path.read_text(encoding="utf-8")
        assert not re.search(r"^\s*(?:from|import)\s+(backend|genai|ml|security|target_app)\b", text, re.M), path


def test_packages_are_installed_at_the_tested_versions():
    assert any("-r requirements.txt" in run for run in instructions("api", "RUN"))
    root_requirements = read("requirements.txt")
    assert "-c requirements/constraints.txt" in root_requirements and "-r requirements/app.in" in root_requirements
    dashboard_install = [run for run in instructions("dashboard", "RUN") if "pip install" in run]
    assert dashboard_install and "-c requirements/constraints.txt" in dashboard_install[0]


def test_the_dashboard_packages_are_all_in_the_app_requirements():
    installed = {"streamlit", "pandas", "httpx", "Authlib"}
    assert installed <= set(re.findall(r"^([A-Za-z0-9_.\[\]-]+)", read("requirements/app.in"), re.M))


def test_the_api_starts_in_production_mode_after_bringing_the_database_up_to_date():
    command = json.loads(re.search(r"^CMD (\[.*\])$", "\n".join(stages()["api"]), re.M).group(1))
    assert command[:2] == ["sh", "-c"]
    assert command[2].index("alembic upgrade head") < command[2].index("uvicorn")
    assert "exec" in command[2] and "--host 0.0.0.0" in command[2]
    env = " ".join(instructions("api", "ENV"))
    assert "ENVIRONMENT=production" in env and "DATABASE_URL=sqlite:////data/" in env


def test_streamlit_usage_statistics_are_switched_off():
    assert "--browser.gatherUsageStats=false" in " ".join(instructions("dashboard", "CMD"))


def test_no_secret_is_baked_into_the_image():
    code = [line for line in read("Dockerfile").splitlines() if line.strip() and not line.lstrip().startswith("#")]  # comments may mention API_KEY
    text = "\n".join(code)
    assert "API_KEY" not in text and "ANTHROPIC" not in text
    # Render hands EVERY service setting (secrets included) to the build, but only a declared ARG reaches the image:
    # SERVICE is the one build argument there may be
    assert re.findall(r"^ARG (\w+)", text, re.M) == ["SERVICE"]
    assert not any(line.split()[0] == "COPY" and ".env" in line for line in code)


# ---- .dockerignore --------------------------------------------------------------------------------------------

@pytest.mark.parametrize("path", [".env", ".env.local", ".git/config", ".venv/Scripts/python.exe", ".mlflow/x", "agentshield_dev.db",
                                  "backend/tests/test_scans.py", "ml/tests/test_split.py", "backend/app/__pycache__/main.pyc"])
def test_secrets_local_data_and_tests_stay_out_of_the_images(path):
    assert ignored(path), path


def test_the_example_env_file_is_not_a_secret_and_stays_available():
    assert "!.env.example" in read(".dockerignore")


# ---- docker-compose.yml ---------------------------------------------------------------------------------------

@pytest.fixture(scope="module")
def compose():
    return yaml.safe_load(read("docker-compose.yml"))


def test_compose_builds_the_targets_the_dockerfile_defines(compose):
    assert set(compose["services"]) == {"api", "dashboard"}
    for name, service in compose["services"].items():
        assert service["build"]["target"] == name
        assert name in stages()


def test_compose_refuses_to_start_without_an_api_key(compose):
    for service in compose["services"].values():
        assert service["environment"]["API_KEY"].startswith("${API_KEY:?")
        assert service["environment"]["ENVIRONMENT"] == "production"


def test_ports_are_reachable_from_this_computer_only(compose):
    for service in compose["services"].values():
        assert all(port.startswith("127.0.0.1:") for port in service["ports"])


def test_the_database_is_kept_in_a_named_volume(compose):
    api = compose["services"]["api"]
    assert "agentshield-data:/data" in api["volumes"]
    assert api["environment"]["DATABASE_URL"].startswith("sqlite:////data/")
    assert "agentshield-data" in compose["volumes"]


def test_the_dashboard_waits_for_a_healthy_api_and_finds_it_by_service_name(compose):
    dashboard = compose["services"]["dashboard"]
    assert dashboard["depends_on"]["api"]["condition"] == "service_healthy"
    assert dashboard["environment"]["API_BASE_URL"] == "http://api:8000"


# ---- sign-in in the dashboard image ----------------------------------------------------------------------------

def test_the_dashboard_image_installs_authlib_and_writes_the_secrets_file_before_starting_streamlit():
    assert any("Authlib" in run for run in instructions("dashboard", "RUN") if "pip install" in run)
    command = json.loads(re.search(r"^CMD (\[.*\])$", "\n".join(stages()["dashboard"]), re.M).group(1))
    assert command[:2] == ["sh", "-c"]
    script = command[2]
    assert script.index("auth_secrets.py --overwrite") < script.index("streamlit run")
    assert "&& exec python -m streamlit" in script  # a failing secrets step stops the container instead of starting an unlocked one
    assert (ROOT / "frontend" / "dashboard" / "auth_secrets.py").is_file()


def test_compose_passes_every_sign_in_setting_to_the_dashboard_only_and_none_to_the_api(compose):
    dashboard = compose["services"]["dashboard"]["environment"]
    for name in ("AUTH_REQUIRED", "AUTH_GOOGLE_CLIENT_ID", "AUTH_GOOGLE_CLIENT_SECRET", "AUTH_COOKIE_SECRET", "AUTH_REDIRECT_URI", "ALLOWED_EMAILS"):
        assert name in dashboard, name
    assert not [name for name in compose["services"]["api"]["environment"] if name.startswith("AUTH_") or name == "ALLOWED_EMAILS"]


def test_the_sign_in_settings_in_the_example_env_file_are_placeholders_only():
    text = read(".env.example")
    for name in ("AUTH_GOOGLE_CLIENT_ID", "AUTH_GOOGLE_CLIENT_SECRET", "AUTH_COOKIE_SECRET", "ALLOWED_EMAILS", "AUTH_REQUIRED"):
        assert f"# {name}=" in text  # present, and commented out so nothing is switched on by copying the file
    assert "apps.googleusercontent.com" not in text


def test_a_compose_start_with_no_sign_in_settings_still_starts_the_dashboard(compose, tmp_path, monkeypatch):
    """Compose passes every unset AUTH_* variable as an empty string (or its default). That must not look like a half-finished setup."""
    import sys

    monkeypatch.syspath_prepend(str(ROOT / "frontend" / "dashboard"))
    sys.modules.pop("auth_secrets", None)
    import auth_secrets

    env = {}
    for name, value in compose["services"]["dashboard"]["environment"].items():
        match = re.fullmatch(r"\$\{[A-Z_]+:-(.*)\}", str(value))
        if match and (name.startswith("AUTH_") or name == "ALLOWED_EMAILS"):
            env[name] = match.group(1)  # what the container gets when the person set nothing
    assert env and set(env) >= {"AUTH_REDIRECT_URI", "AUTH_GOOGLE_CLIENT_ID"}
    assert auth_secrets.main(["--path", str(tmp_path / "secrets.toml"), "--overwrite"], env=env) == 0
    assert not (tmp_path / "secrets.toml").exists()


def test_the_dashboard_image_carries_the_theme_but_never_the_sign_in_secrets():
    assert ".streamlit/config.toml" in copy_sources("dashboard")
    assert all("secrets" not in source for stage in ("api", "dashboard") for source in copy_sources(stage))
    assert ignored(".streamlit/secrets.toml") and not ignored(".streamlit/config.toml")
    assert ".streamlit/secrets.toml" in read(".gitignore")


def test_the_read_only_key_reaches_the_api_and_the_dashboard_and_the_demo_switch_only_the_dashboard(compose):
    api, dashboard = compose["services"]["api"]["environment"], compose["services"]["dashboard"]["environment"]
    assert api["API_READ_KEY"] == "${API_READ_KEY:-}" and dashboard["API_READ_KEY"] == "${API_READ_KEY:-}"
    assert dashboard["DEMO_VIEWER"] == "${DEMO_VIEWER:-}"
    assert "DEMO_VIEWER" not in api  # the API has no demo mode: it only enforces what each key may do
    assert "API_KEY" in api and "API_KEY" in dashboard


def test_a_compose_start_without_the_demo_settings_changes_nothing(compose):
    """Unset, both new settings are empty strings, which means 'off' (no read key and no demo)."""
    for name in ("API_READ_KEY", "DEMO_VIEWER"):
        assert str(compose["services"]["dashboard"]["environment"][name]).endswith(":-}"), name
