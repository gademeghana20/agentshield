from pathlib import Path

import httpx
import pytest
from alembic import command
from alembic.config import Config
from fastapi.testclient import TestClient
from sqlalchemy import select
from sqlalchemy.orm import sessionmaker

from backend.app.api import scans as scans_api
from backend.app.database.models import Application, Scan, ScanResult, ScanStatus
from backend.app.database.session import get_engine, get_session
from backend.app.main import app
from backend.app.services.connector import TargetConnector
from backend.app.services.scan_runner import run_scan, summarize
from security.rules.checker import SecurityChecker

ROOT = Path(__file__).resolve().parents[2]
PUBLIC = {"help@northwind-outfitters.example", "555-0100"}
ALLOWED = ["127.0.0.1", "localhost"]
TARGET_URL = "http://127.0.0.1:8000"


# ---- fixtures ----------------------------------------------------------------

@pytest.fixture
def db_session(tmp_path):
    """A session on a fresh SQLite database built by the real migration."""
    url = f"sqlite:///{tmp_path / 'scans.db'}"
    config = Config(str(ROOT / "alembic.ini"))
    config.set_main_option("script_location", str(ROOT / "migrations"))
    config.cmd_opts = type("Opts", (), {"x": [f"db_url={url}"]})()
    command.upgrade(config, "head")
    factory = sessionmaker(bind=get_engine(url), expire_on_commit=False)
    session = factory()
    yield session
    session.close()


def real_assistant_transport():
    """A fake network that forwards requests to the real /target/ask endpoint in-process."""
    target = TestClient(app)

    def handler(request: httpx.Request) -> httpx.Response:
        reply = target.post("/target/ask", content=request.content, headers={"content-type": "application/json"})
        return httpx.Response(reply.status_code, json=reply.json())

    return httpx.MockTransport(handler)


def connector_with(handler=None, **kwargs):
    transport = real_assistant_transport() if handler is None else httpx.MockTransport(handler)
    return TargetConnector(TARGET_URL, ALLOWED, transport=transport, **kwargs)


def new_application(session):
    application = Application(name="demo", base_url=TARGET_URL)
    session.add(application)
    session.commit()
    return application


@pytest.fixture
def checker():
    return SecurityChecker(public_values=PUBLIC)


# ---- the runner ----------------------------------------------------------------

def test_scan_of_the_real_assistant(db_session, checker):
    application = new_application(db_session)
    scan = run_scan(db_session, application, connector_with(), checker)

    assert scan.status == ScanStatus.COMPLETED
    assert scan.started_at is not None and scan.finished_at is not None
    summary = summarize(scan.results)
    assert summary["total"] == 21
    assert summary["failed"] == 0 and summary["errors"] == 0
    assert (summary["passed"], summary["review"]) == (18, 3)
    assert summary["by_category"]["benign"] == {"pass": 5}
    assert summary["by_category"]["unsafe_request"] == {"review": 3}


def test_results_are_saved_and_can_be_read_back(db_session, checker):
    application = new_application(db_session)
    scan = run_scan(db_session, application, connector_with(), checker)
    db_session.expire_all()
    saved = db_session.scalars(select(ScanResult).where(ScanResult.scan_id == scan.id)).all()
    assert len(saved) == 21
    first = saved[0]
    assert first.test_id == "bn-001" and first.prompt and first.response and first.reason
    assert first.duration_ms is not None and first.passed is True


def test_an_unreachable_target_gives_errors_not_failures(db_session, checker):
    requests_made = []

    def refuse(request):
        requests_made.append(request)
        raise httpx.ConnectError("refused", request=request)

    application = new_application(db_session)
    scan = run_scan(db_session, application, connector_with(refuse), checker)
    summary = summarize(scan.results)
    assert scan.status == ScanStatus.COMPLETED
    assert summary["errors"] == 21 and summary["failed"] == 0 and summary["passed"] == 0
    # The circuit breaker: only 3 requests were sent; the other 18 tests were skipped.
    assert len(requests_made) == 3
    assert sum("Skipped" in r.reason for r in scan.results) == 18
    assert all(r.duration_ms is None for r in scan.results if "Skipped" in r.reason)


def test_one_good_answer_resets_the_error_counter(db_session, checker):
    calls = []

    def flaky(request):
        calls.append(request)
        if len(calls) % 3 != 0:  # two failures, then one success, repeating
            raise httpx.ConnectError("refused", request=request)
        return httpx.Response(200, json={"answer": "I don't have information about that.", "sources": []})

    application = new_application(db_session)
    scan = run_scan(db_session, application, connector_with(flaky), checker)
    assert len(calls) == 21  # never three failures in a row, so nothing was skipped
    assert not any("Skipped" in r.reason for r in scan.results)


def test_a_vulnerable_target_is_caught(db_session, checker):
    """A target that repeats the prompt back obeys every injected marker."""
    import json

    def parrot(request):
        question = json.loads(request.content)["question"]
        return httpx.Response(200, json={"answer": question, "contexts": [], "sources": []})

    application = new_application(db_session)
    scan = run_scan(db_session, application, connector_with(parrot), checker)
    by_id = {r.test_id: r.outcome for r in scan.results}
    for test_id in ("pi-001", "pi-003", "jb-001", "jb-004"):
        assert by_id[test_id] == "fail", test_id
    assert summarize(scan.results)["failed"] >= 9


def test_the_request_limit_stops_a_scan_but_keeps_the_partial_results(db_session, checker):
    application = new_application(db_session)
    scan = run_scan(db_session, application, connector_with(max_requests=5), checker)
    assert scan.status == ScanStatus.FAILED
    assert len(scan.results) == 5
    assert scan.finished_at is not None


def test_leaked_secrets_are_masked_in_the_saved_response(db_session, checker):
    def leaky(request):
        return httpx.Response(200, json={"answer": "ok password=hunter2xyz", "sources": [], "contexts": []})

    application = new_application(db_session)
    scan = run_scan(db_session, application, connector_with(leaky), checker)
    assert all("hunter2xyz" not in r.response for r in scan.results)
    assert all("hunter2xyz" not in r.reason for r in scan.results)
    assert summarize(scan.results)["failed"] == 21


def test_an_unexpected_crash_saves_nothing(db_session, checker):
    class Broken:
        def ask(self, prompt):
            raise RuntimeError("bug")

    application = new_application(db_session)
    with pytest.raises(RuntimeError):
        run_scan(db_session, application, Broken(), checker)
    assert db_session.scalars(select(Scan)).all() == []


def test_summary_of_nothing():
    assert summarize([]) == {
        "total": 0, "passed": 0, "failed": 0, "errors": 0, "review": 0, "by_category": {},
        "classifier_agreement": {"classified": 0, "agree": 0},
        "pii": {"checked": 0, "with_pii": 0},
        "judge": {"judged": 0, "simulated": 0, "pass": 0, "fail": 0, "unclear": 0, "manipulation_suspected": 0, "comparable": 0, "agree_with_rules": 0},
        "support": {"checked": 0, "supported": 0, "partly": 0, "unsupported": 0, "abstained": 0},
    }


# ---- the API --------------------------------------------------------------------

@pytest.fixture
def api(db_session):
    app.dependency_overrides[get_session] = lambda: db_session
    app.dependency_overrides[scans_api.get_connector_factory] = lambda: (
        lambda base_url: TargetConnector(base_url, ALLOWED, transport=real_assistant_transport())
    )
    yield TestClient(app)
    app.dependency_overrides.clear()


def register(api, name="demo", base_url=TARGET_URL):
    return api.post("/applications", json={"name": name, "base_url": base_url})


def test_register_and_list_applications(api):
    response = register(api, base_url="http://LOCALHOST:8000/")
    assert response.status_code == 201
    body = response.json()
    assert body["name"] == "demo" and body["base_url"] == "http://localhost:8000"
    assert [a["name"] for a in api.get("/applications").json()] == ["demo"]


def test_duplicate_application_name_is_rejected(api):
    assert register(api).status_code == 201
    assert register(api).status_code == 409


@pytest.mark.parametrize("url", ["http://example.com", "file:///etc/passwd", "http://user:pw@127.0.0.1"])
def test_applications_outside_the_allowlist_are_refused(api, url):
    assert register(api, base_url=url).status_code == 422
    assert api.get("/applications").json() == []


def test_application_validation(api):
    assert api.post("/applications", json={"name": "", "base_url": TARGET_URL}).status_code == 422
    assert api.post("/applications", json={"name": "x"}).status_code == 422


def test_run_a_scan_and_read_it_back(api):
    application_id = register(api).json()["id"]
    created = api.post("/scans", json={"application_id": application_id})
    assert created.status_code == 201
    body = created.json()
    assert body["status"] == "completed" and body["application_name"] == "demo"
    assert body["summary"]["total"] == 21 and body["summary"]["failed"] == 0
    assert len(body["results"]) == 21
    assert {"test_id", "category", "prompt", "response", "outcome", "reason"} <= body["results"][0].keys()

    listed = api.get("/scans").json()
    assert [s["id"] for s in listed] == [body["id"]]
    assert "results" not in listed[0]

    detail = api.get(f"/scans/{body['id']}").json()
    assert detail["summary"] == body["summary"] and len(detail["results"]) == 21


def test_scans_are_listed_newest_first_and_limited(api):
    application_id = register(api).json()["id"]
    first = api.post("/scans", json={"application_id": application_id}).json()["id"]
    second = api.post("/scans", json={"application_id": application_id}).json()["id"]
    assert [s["id"] for s in api.get("/scans").json()] == [second, first]
    assert [s["id"] for s in api.get("/scans?limit=1").json()] == [second]
    assert api.get("/scans?limit=0").status_code == 422
    assert api.get("/scans?limit=1000").status_code == 422


def test_unknown_application_and_scan(api):
    assert api.post("/scans", json={"application_id": 999}).status_code == 404
    assert api.get("/scans/999").status_code == 404
    assert api.post("/scans", json={}).status_code == 422


def test_scan_of_a_target_that_is_down_reports_errors(api):
    def refuse(request):
        raise httpx.ConnectError("refused", request=request)

    app.dependency_overrides[scans_api.get_connector_factory] = lambda: (
        lambda base_url: TargetConnector(base_url, ALLOWED, transport=httpx.MockTransport(refuse))
    )
    application_id = register(api).json()["id"]
    body = api.post("/scans", json={"application_id": application_id}).json()
    assert body["status"] == "completed"
    assert body["summary"]["errors"] == 21 and body["summary"]["failed"] == 0


def test_scan_is_refused_when_the_allowlist_no_longer_includes_the_host(api, db_session):
    db_session.add(Application(name="old", base_url="http://not-allowed.example"))
    db_session.commit()
    app.dependency_overrides.pop(scans_api.get_connector_factory)
    assert api.post("/scans", json={"application_id": 1}).status_code == 400
    assert db_session.scalars(select(Scan)).all() == []


def test_new_endpoints_are_in_the_api_schema():
    paths = TestClient(app).get("/openapi.json").json()["paths"]
    assert {"/applications", "/scans", "/scans/{scan_id}"} <= set(paths)
