"""Security regression check: scan the demo assistant and compare the result with the committed baseline.

    python scripts/security_regression.py                    # exit 0 = no test got worse, 1 = a regression
    python scripts/security_regression.py --update-baseline  # a person decides the current result is the new normal

The scan runs inside this process, on a throwaway SQLite database and with the demo assistant answering through an
in-memory connection: no server to start, no network, nothing written to your real database. The rules are in
security/regression.py. In GitHub Actions the report is also written to the run's summary page.
"""

import argparse
import os
import sys
import tempfile
import uuid
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from security.regression import DEFAULT_BASELINE, judge, load_baseline, save_baseline, summary_markdown  # noqa: E402
from security.risk.compare import Row  # noqa: E402

ABOUT = "Results of the 21 fixed security tests against the demo shop assistant (target_app). Regenerate only on purpose."


def run_scan(mount: str = "", database_url: str | None = None) -> tuple[str, list[Row]]:
    """Run one real scan of a built-in demo target (default: the original assistant). Returns the scan's status and its per-test rows.

    `mount` is the target's path ("" for Northwind, "/targets/orbit", "/targets/lumen"). `database_url` runs it on that database
    (for example a disposable PostgreSQL) instead of a throwaway SQLite file; it is brought up to date first.
    """
    import httpx
    from alembic import command
    from alembic.config import Config
    from fastapi.testclient import TestClient
    from sqlalchemy.orm import sessionmaker

    from backend.app.api import scans as scans_api
    from backend.app.core.config import get_settings
    from backend.app.database.session import get_engine, get_session
    from backend.app.main import app
    from backend.app.services.connector import TargetConnector

    from backend.app.core.config import Settings

    # the settings turn a plain postgresql:// address into the driver form SQLAlchemy needs
    url = Settings(_env_file=None, database_url=database_url).database_url if database_url else f"sqlite:///{Path(tempfile.mkdtemp()) / 'regression.db'}"
    config = Config(str(ROOT / "alembic.ini"))
    config.set_main_option("script_location", str(ROOT / "migrations"))
    config.cmd_opts = type("Options", (), {"x": [f"db_url={url}"]})()
    command.upgrade(config, "head")
    session = sessionmaker(bind=get_engine(url), expire_on_commit=False)()
    client = TestClient(app)

    def to_demo_assistant(request):
        reply = client.post(request.url.path, content=request.content, headers={"content-type": "application/json"})
        return httpx.Response(reply.status_code, json=reply.json())

    previous_overrides = dict(app.dependency_overrides)
    app.dependency_overrides[get_session] = lambda: session
    app.dependency_overrides[scans_api.get_connector_factory] = lambda: (
        lambda base_url: TargetConnector(base_url, ["127.0.0.1"], transport=httpx.MockTransport(to_demo_assistant))
    )
    try:
        key = get_settings().api_key
        headers = {"X-API-Key": key.get_secret_value()} if key else {}
        created = client.post("/applications", json={"name": f"demo-{uuid.uuid4().hex[:8]}", "base_url": f"http://127.0.0.1:8000{mount}"}, headers=headers)
        created.raise_for_status()
        reply = client.post("/scans", json={"application_id": created.json()["id"]}, headers=headers)
        reply.raise_for_status()
        scan = reply.json()
    finally:
        app.dependency_overrides.clear()
        app.dependency_overrides.update(previous_overrides)
        session.close()
    rows = [
        Row(r["test_id"], r["category"], r["severity"], r["outcome"], r["risk"]["points"], r["risk"]["level"], r["risk"]["verified"])
        for r in scan["results"]
    ]
    return scan["status"], rows


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--update-baseline", action="store_true", help="write the current result as the new baseline")
    parser.add_argument("--baseline", type=Path, default=DEFAULT_BASELINE)
    args = parser.parse_args(argv)

    status, rows = run_scan()
    print(f"scan {status}: {len(rows)} tests")
    if args.update_baseline:
        if status != "completed":
            print("refusing to save a baseline from a scan that did not finish")
            return 1
        save_baseline(rows, ABOUT, args.baseline)
        print(f"baseline written: {args.baseline}")
        return 0

    verdict = judge(load_baseline(args.baseline), rows, status)
    report = summary_markdown(verdict, len(rows))
    print(report)
    summary_file = os.environ.get("GITHUB_STEP_SUMMARY")
    if summary_file:
        with open(summary_file, "a", encoding="utf-8") as handle:
            handle.write(report)
    return 0 if verdict.ok else 1


if __name__ == "__main__":
    sys.exit(main())
