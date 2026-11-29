"""The CI workflow cannot be run on this machine, so check what can be checked: structure, safety and that every file it names exists."""

import re
from pathlib import Path

import pytest
import yaml

ROOT = Path(__file__).resolve().parents[2]
WORKFLOW = ROOT / ".github" / "workflows" / "ci.yml"


@pytest.fixture(scope="module")
def workflow():
    return yaml.safe_load(WORKFLOW.read_text(encoding="utf-8"))


def steps(workflow):
    return [(name, step) for name, job in workflow["jobs"].items() for step in job["steps"]]


def test_it_runs_on_pushes_to_main_and_on_pull_requests(workflow):
    triggers = workflow.get("on", workflow.get(True))  # YAML reads a bare `on` as True
    assert triggers["push"]["branches"] == ["main"]
    assert "pull_request" in triggers


def test_the_jobs_may_only_read_the_repository_and_use_no_secrets(workflow):
    assert workflow["permissions"] == {"contents": "read"}
    assert "secrets." not in WORKFLOW.read_text(encoding="utf-8")


def test_the_five_jobs_exist_and_have_time_limits(workflow):
    assert set(workflow["jobs"]) == {"lint-and-test", "regression-checks", "dependency-audit", "docker", "postgres"}
    assert all("timeout-minutes" in job for job in workflow["jobs"].values())


def test_only_the_audit_may_fail_without_blocking(workflow):
    blocking = {name for name, job in workflow["jobs"].items() if not job.get("continue-on-error")}
    assert blocking == {"lint-and-test", "regression-checks", "docker", "postgres"}


def test_every_action_is_pinned_to_a_version_not_a_branch(workflow):
    used = [step["uses"] for _, step in steps(workflow) if "uses" in step]
    assert used
    for action in used:
        assert re.fullmatch(r"[\w.-]+/[\w.-]+@v\d+(\.\d+)*", action), action


def test_python_is_the_version_the_project_uses(workflow):
    versions = {s["with"]["python-version"] for _, s in steps(workflow) if s.get("uses", "").startswith("actions/setup-python")}
    assert versions == {"3.12"}


def test_installs_use_the_tested_pins(workflow):
    installs = [s["run"] for _, s in steps(workflow) if "pip install" in s.get("run", "")]
    assert any("requirements/dev.in -c requirements/constraints.txt" in cmd for cmd in installs)
    assert any("-r requirements.txt" in cmd for cmd in installs)  # the runtime-only install (it carries the pins itself)
    for cmd in installs:
        assert "pip install" in cmd and "--upgrade" not in cmd


def test_every_file_a_command_names_exists(workflow):
    named = set()
    for _, step in steps(workflow):
        named.update(re.findall(r"[\w./-]+\.(?:py|in|txt|json)\b", step.get("run", "")))
    named.update(re.findall(r"[\w./-]+\.(?:in|txt)\b", " ".join(s.get("with", {}).get("cache-dependency-path", "") for _, s in steps(workflow))))
    assert named
    missing = [name for name in named if not (ROOT / name).exists()]
    assert not missing, missing


def test_the_checks_run_the_same_commands_a_person_runs_locally(workflow):
    commands = " ".join(s.get("run", "") for _, s in steps(workflow))
    for expected in ("ruff check .", "pytest -q", "scripts/security_regression.py", "ml.preprocessing.split", "load_model()", "docker compose build", "scripts/docker_smoke.py"):
        assert expected in commands, expected


def test_the_module_a_step_runs_can_be_imported():
    import importlib

    for module in ("ml.preprocessing.split", "ml.inference"):
        importlib.import_module(module)


def test_the_docker_job_always_cleans_up_and_shows_logs_on_failure(workflow):
    docker_steps = workflow["jobs"]["docker"]["steps"]
    cleanup = [s for s in docker_steps if "down -v" in s.get("run", "")]
    logs = [s for s in docker_steps if "compose logs" in s.get("run", "")]
    assert cleanup and cleanup[0]["if"] == "always()"
    assert logs and logs[0]["if"] == "failure()"


def test_the_docker_job_key_is_a_throwaway_literal_not_a_secret(workflow):
    assert workflow["jobs"]["docker"]["env"]["API_KEY"].startswith("ci-smoke-test")


def test_the_docker_job_gives_the_smoke_test_a_read_only_key_that_differs_from_the_full_one(workflow):
    env = workflow["jobs"]["docker"]["env"]
    assert env["API_READ_KEY"].startswith("ci-smoke-read-key") and env["API_READ_KEY"] != env["API_KEY"]
    smoke = [s["run"] for s in workflow["jobs"]["docker"]["steps"] if "docker_smoke.py" in s.get("run", "")]
    assert smoke and '--read-key "$API_READ_KEY"' in smoke[0]


def test_the_docker_job_reports_peak_memory_after_the_smoke_test_without_blocking(workflow):
    steps = workflow["jobs"]["docker"]["steps"]
    runs = [s.get("run", "") for s in steps]
    smoke = next(i for i, r in enumerate(runs) if "docker_smoke.py" in r)
    report = next(i for i, r in enumerate(runs) if "report_container_memory.py" in r)
    cleanup = next(i for i, r in enumerate(runs) if "down -v" in r)
    assert smoke < report < cleanup  # after the scans have run, before the containers are removed
    assert steps[report]["if"] == "success() || failure()"


def test_the_postgres_job_uses_a_pinned_throwaway_database_and_cannot_silently_skip(workflow):
    job = workflow["jobs"]["postgres"]
    service = job["services"]["postgres"]
    assert service["image"] == "postgres:16"  # a version, never "latest"
    assert "test" in service["env"]["POSTGRES_DB"]  # the tests refuse any database without "test" in its name
    assert job["env"]["TEST_POSTGRES_REQUIRED"] == "1"
    assert job["env"]["TEST_POSTGRES_URL"].endswith("/" + service["env"]["POSTGRES_DB"])
    assert service["env"]["POSTGRES_PASSWORD"].startswith("ci-only")
    assert any("test_postgres.py" in step.get("run", "") for step in job["steps"])
