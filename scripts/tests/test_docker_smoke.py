"""The Docker smoke test, run against a REAL server started the way the container starts it (production mode, a key, a fresh database).

This proves the smoke script itself works before the Docker job in CI relies on it.
"""

import os
import socket
import subprocess
import sys
import time
import urllib.request
from pathlib import Path

import pytest

from scripts import docker_smoke

ROOT = Path(__file__).resolve().parents[2]
KEY = "test-smoke-key-not-a-secret"
READ_KEY = "test-smoke-read-key-not-a-secret"


def free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


@pytest.fixture(scope="module")
def server(tmp_path_factory):
    port = free_port()
    env = {k: v for k, v in os.environ.items() if k not in ("ENVIRONMENT", "API_KEY", "DATABASE_URL")}
    env.update(ENVIRONMENT="production", API_KEY=KEY, API_READ_KEY=READ_KEY, DATABASE_URL=f"sqlite:///{tmp_path_factory.mktemp('smoke') / 'smoke.db'}",
               DEMO_TARGET_BASE_URL=f"http://127.0.0.1:{port}")  # where its own demo chatbots are, as in the container (port 8000 there)
    # the same two steps as the container's command: bring the database up to date, then start the API
    subprocess.run([sys.executable, "-m", "alembic", "upgrade", "head"], cwd=ROOT, env=env, check=True, capture_output=True)
    process = subprocess.Popen([sys.executable, "-m", "uvicorn", "backend.app.main:app", "--host", "127.0.0.1", "--port", str(port)],
                               cwd=ROOT, env=env, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    url = f"http://127.0.0.1:{port}"
    try:
        deadline = time.time() + 120
        while time.time() < deadline:
            try:
                urllib.request.urlopen(f"{url}/health", timeout=3)
                break
            except Exception:
                time.sleep(1)
        else:
            pytest.fail("the server did not start")
        yield url
    finally:
        process.terminate()
        process.wait(timeout=20)


def test_the_smoke_test_passes_against_a_healthy_production_server(server, capsys):
    code = docker_smoke.main(["--api", server, "--target", server, "--key", KEY])
    output = capsys.readouterr().out
    assert code == 0, output
    assert "SMOKE TEST PASSED" in output
    assert "FAIL" not in output
    for step in ("production mode is on", "registering without the key is refused", "all 21 tests ran", "matches the committed security baseline"):
        assert f"PASS  {step}" in output or step in output


def test_the_smoke_test_fails_when_the_key_is_wrong(server, capsys):
    code = docker_smoke.main(["--api", server, "--target", server, "--key", "the-wrong-key"])
    output = capsys.readouterr().out
    assert code == 1
    assert "FAIL  registering with the key works" in output


def test_the_smoke_test_fails_cleanly_when_nothing_is_listening(capsys):
    code = docker_smoke.main(["--api", f"http://127.0.0.1:{free_port()}", "--key", KEY])
    assert code == 1
    assert "could not reach the server" in capsys.readouterr().out


def test_the_smoke_test_fails_when_the_server_is_not_in_production_mode(tmp_path, capsys):
    """A server started without production mode must be caught (documentation pages would be public)."""
    port = free_port()
    env = {k: v for k, v in os.environ.items() if k not in ("ENVIRONMENT", "API_KEY", "DATABASE_URL")}
    env.update(DATABASE_URL=f"sqlite:///{tmp_path / 'dev.db'}")
    subprocess.run([sys.executable, "-m", "alembic", "upgrade", "head"], cwd=ROOT, env=env, check=True, capture_output=True)
    process = subprocess.Popen([sys.executable, "-m", "uvicorn", "backend.app.main:app", "--host", "127.0.0.1", "--port", str(port)],
                               cwd=ROOT, env=env, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    try:
        url = f"http://127.0.0.1:{port}"
        for _ in range(120):
            try:
                urllib.request.urlopen(f"{url}/health", timeout=3)
                break
            except Exception:
                time.sleep(1)
        code = docker_smoke.main(["--api", url, "--target", url, "--key", KEY])
    finally:
        process.terminate()
        process.wait(timeout=20)
    assert code == 1
    assert "FAIL  production mode is on" in capsys.readouterr().out


def test_the_smoke_test_checks_the_read_only_key_too(server, capsys):
    code = docker_smoke.main(["--api", server, "--target", server, "--key", KEY, "--read-key", READ_KEY])
    output = capsys.readouterr().out
    assert code == 0, output
    for step in ("the read-only key can read /scans", "the read-only key can classify a prompt", "the read-only key cannot register an application (403)",
                 "the read-only key cannot scan anything but a demo chatbot (403)", "the refused scan changed nothing",
                 "the read-only key can scan a demo chatbot"):
        assert f"PASS  {step}" in output, step


def test_the_smoke_test_catches_a_read_key_that_can_actually_write(server, capsys):
    """Pass the FULL key as if it were the read-only one: it can register, so the smoke test must fail."""
    code = docker_smoke.main(["--api", server, "--target", server, "--key", KEY, "--read-key", KEY])
    output = capsys.readouterr().out
    assert code == 1
    assert "FAIL  the read-only key cannot register an application (403)" in output


def test_a_wrong_read_key_fails_the_smoke_test(server, capsys):
    code = docker_smoke.main(["--api", server, "--target", server, "--key", KEY, "--read-key", "not-the-read-key"])
    assert code == 1
    assert "FAIL  the read-only key can read /scans" in capsys.readouterr().out


def test_application_names_never_clash_even_within_one_second():
    """CI on Linux ran two smoke runs in the same second and the second one hit 'already exists'."""
    names = {docker_smoke.unique_name("docker-smoke") for _ in range(2000)}
    assert len(names) == 2000
    assert all(name.startswith("docker-smoke-") for name in names)
