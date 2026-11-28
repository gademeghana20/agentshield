"""The demo seeding script, run against a REAL server started the way production starts it (a key is required)."""

import os
import socket
import subprocess
import sys
import time
import urllib.request
from pathlib import Path

import pytest

from scripts import seed_demo

ROOT = Path(__file__).resolve().parents[2]
KEY = "seed-test-key-not-a-secret"


def free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


@pytest.fixture(scope="module")
def server(tmp_path_factory):
    port = free_port()
    env = {k: v for k, v in os.environ.items() if k not in ("ENVIRONMENT", "API_KEY", "DATABASE_URL", "DEMO_TARGET_BASE_URL")}
    env.update(ENVIRONMENT="production", API_KEY=KEY, DATABASE_URL=f"sqlite:///{tmp_path_factory.mktemp('seed') / 'seed.db'}",
               DEMO_TARGET_BASE_URL=f"http://127.0.0.1:{port}")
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


def count(server, path):
    status, body = seed_demo.call("GET", f"{server}{path}", key=KEY)
    assert status == 200
    return len(body)


def test_seeding_registers_the_three_targets_and_scans_each_and_is_safe_to_repeat(server):
    quiet = []
    first = seed_demo.seed(server, KEY, scans=1, log=quiet.append)
    assert [s["name"] for s in first] == ["Northwind Outfitters", "Orbit IT Helpdesk", "Lumen Public Library"]
    assert [s["level"] for s in first] == ["low", "critical", "low"]  # the three planned results
    assert count(server, "/applications") == 3 and count(server, "/scans") == 3
    assert sum("registered" in line and "already" not in line for line in quiet) == 3

    again = []
    second = seed_demo.seed(server, KEY, scans=2, log=again.append)
    assert count(server, "/applications") == 3  # the applications were reused, not duplicated
    assert count(server, "/scans") == 3 + 3 * 2  # and more scans were added
    assert all("already registered" in line for line in again if line.startswith("registered") or "already" in line)
    assert {s["name"]: s["application_id"] for s in first} == {s["name"]: s["application_id"] for s in second}


def test_a_missing_or_wrong_key_is_reported_clearly_not_as_a_crash(server):
    for key in (None, "not-the-key"):
        with pytest.raises(seed_demo.SeedError, match="needs an API key"):
            seed_demo.seed(server, key, scans=1, log=lambda _line: None)


def test_the_command_exit_codes(server, capsys):
    assert seed_demo.main(["--api", server, "--key", KEY, "--scans", "1"]) == 0
    assert "Done:" in capsys.readouterr().out
    assert seed_demo.main(["--api", server, "--scans", "1"]) == 1  # no key
    assert "SEED FAILED" in capsys.readouterr().out
    assert seed_demo.main(["--api", server, "--key", KEY, "--scans", "0"]) == 1
    assert seed_demo.main(["--api", server, "--key", KEY, "--scans", "11"]) == 1
    assert seed_demo.main(["--api", f"http://127.0.0.1:{free_port()}", "--key", KEY]) == 1
    assert "could not reach the API" in capsys.readouterr().out
