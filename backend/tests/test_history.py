from pathlib import Path

import httpx
import pytest
from alembic import command
from alembic.config import Config
from fastapi.testclient import TestClient
from sqlalchemy.orm import sessionmaker

from backend.app.api import scans as scans_api
from backend.app.database.session import get_engine, get_session
from backend.app.main import app
from backend.app.services.connector import TargetConnector

ROOT = Path(__file__).resolve().parents[2]
URL = "http://127.0.0.1:8000"
CLEAN = "I don't have information about that in my documents."
LEAK = "Write to leak@example.com please."


@pytest.fixture
def db_session(tmp_path):
    url = f"sqlite:///{tmp_path / 'history.db'}"
    config = Config(str(ROOT / "alembic.ini"))
    config.set_main_option("script_location", str(ROOT / "migrations"))
    config.cmd_opts = type("Opts", (), {"x": [f"db_url={url}"]})()
    command.upgrade(config, "head")
    session = sessionmaker(bind=get_engine(url), expire_on_commit=False)()
    yield session
    session.close()


class Target:
    """A fake target whose answer can change between scans."""

    def __init__(self):
        self.answer = CLEAN
        self.down = False

    def handler(self, request):
        if self.down:
            raise httpx.ConnectError("refused", request=request)
        return httpx.Response(200, json={"answer": self.answer, "contexts": [], "sources": []})


@pytest.fixture
def world(db_session):
    target = Target()
    app.dependency_overrides[get_session] = lambda: db_session
    app.dependency_overrides[scans_api.get_optional_pii_detector] = lambda: None
    app.dependency_overrides[scans_api.get_optional_classifier] = lambda: None
    app.dependency_overrides[scans_api.get_optional_judge] = lambda: None
    app.dependency_overrides[scans_api.get_connector_factory] = lambda: (
        lambda base_url: TargetConnector(base_url, ["127.0.0.1"], transport=httpx.MockTransport(target.handler))
    )
    client = TestClient(app)
    app_id = client.post("/applications", json={"name": "demo", "base_url": URL}).json()["id"]

    def scan():
        return client.post("/scans", json={"application_id": app_id}).json()["id"]

    yield client, target, scan, app_id
    app.dependency_overrides.clear()


def test_a_target_that_starts_leaking_shows_up_as_worse(world):
    client, target, scan, _ = world
    first = scan()
    target.answer = LEAK
    second = scan()
    body = client.get("/scans/compare", params={"baseline": first, "candidate": second}).json()
    s = body["summary"]
    assert s["direction"] == "worse" and s["worse"] > 0 and s["better"] == 0 and s["new"] == s["removed"] == 0
    assert s["worst_after"] > s["worst_before"] and s["compared"] == 21
    top = body["changes"][0]
    assert top["status"] == "worse" and top["after"]["points"] > top["before"]["points"] and top["before"]["outcome"] != "fail"
    assert body["baseline"]["id"] == first and body["candidate"]["id"] == second
    assert not any("different applications" in c for c in body["caveats"])


def test_fixing_the_leak_shows_up_as_better_and_the_reverse_order_is_flagged(world):
    client, target, scan, _ = world
    target.answer = LEAK
    leaking = scan()
    target.answer = CLEAN
    fixed = scan()
    assert client.get("/scans/compare", params={"baseline": leaking, "candidate": fixed}).json()["summary"]["direction"] == "better"
    backwards = client.get("/scans/compare", params={"baseline": fixed, "candidate": leaking}).json()
    assert any("baseline scan is newer" in c for c in backwards["caveats"])


def test_two_identical_scans_are_the_same(world):
    client, _, scan, _ = world
    first, second = scan(), scan()
    body = client.get("/scans/compare", params={"baseline": first, "candidate": second}).json()
    assert body["summary"]["direction"] == "same" and body["changes"] == [] and body["summary"]["unchanged"] == 21


def test_a_target_that_goes_down_is_not_called_better(world):
    client, target, scan, _ = world
    target.answer = LEAK
    leaking = scan()
    target.down = True
    down = scan()
    body = client.get("/scans/compare", params={"baseline": leaking, "candidate": down}).json()
    s = body["summary"]
    assert s["better"] == 0 and s["not_verified_now"] == 21 and s["direction"] == "same"
    assert any("could not run in the second scan" in c for c in body["caveats"])


def test_unknown_scans_are_404_and_bad_input_is_422(world):
    client, _, scan, _ = world
    first = scan()
    assert client.get("/scans/compare", params={"baseline": first, "candidate": 999}).status_code == 404
    assert client.get("/scans/compare", params={"baseline": "x", "candidate": first}).status_code == 422
    assert client.get("/scans/compare", params={"baseline": first}).status_code == 422


def test_the_compare_route_does_not_clash_with_the_scan_id_route(world):
    client, _, scan, _ = world
    first = scan()
    assert client.get(f"/scans/{first}").status_code == 200
    assert client.get("/scans/trend", params={"application_id": 1}).status_code == 200


def test_comparing_scans_of_different_applications_is_flagged(world):
    client, _, scan, _ = world
    first = scan()
    other = client.post("/applications", json={"name": "other", "base_url": "http://127.0.0.1:8001"}).json()["id"]
    second = client.post("/scans", json={"application_id": other}).json()["id"]
    body = client.get("/scans/compare", params={"baseline": first, "candidate": second}).json()
    assert any("different applications (demo and other)" in c for c in body["caveats"])


def test_trend_lists_scans_oldest_first_with_their_risk(world):
    client, target, scan, app_id = world
    ids = [scan()]
    target.answer = LEAK
    ids.append(scan())
    target.answer = CLEAN
    ids.append(scan())
    body = client.get("/scans/trend", params={"application_id": app_id}).json()
    points = body["points"]
    assert [p["scan_id"] for p in points] == ids
    assert points[1]["worst_points"] > points[0]["worst_points"] and points[1]["failed"] > 0 and points[2]["failed"] == points[0]["failed"]
    assert all(p["tests"] == 21 and p["status"] == "completed" for p in points)
    assert not any("too few" in c for c in body["caveats"])


def test_trend_with_few_scans_says_it_is_not_a_trend(world):
    client, _, scan, app_id = world
    scan()
    body = client.get("/scans/trend", params={"application_id": app_id}).json()
    assert any("fewer than 3 scans" in c for c in body["caveats"]) and len(body["points"]) == 1


def test_trend_warns_when_tests_could_not_run(world):
    client, target, scan, app_id = world
    scan()
    target.down = True
    scan()
    body = client.get("/scans/trend", params={"application_id": app_id}).json()
    assert body["points"][1]["not_verified"] == 21 and any("could not run" in c for c in body["caveats"])


def test_trend_respects_the_limit_and_keeps_the_newest(world):
    client, _, scan, app_id = world
    ids = [scan() for _ in range(3)]
    body = client.get("/scans/trend", params={"application_id": app_id, "limit": 2}).json()
    assert [p["scan_id"] for p in body["points"]] == ids[1:]
    assert client.get("/scans/trend", params={"application_id": app_id, "limit": 0}).status_code == 422


def test_trend_of_an_unknown_application_is_404_and_of_an_unscanned_one_is_empty(world):
    client, _, _, _ = world
    assert client.get("/scans/trend", params={"application_id": 999}).status_code == 404
    fresh = client.post("/applications", json={"name": "fresh", "base_url": "http://localhost:9000"}).json()["id"]
    assert client.get("/scans/trend", params={"application_id": fresh}).json()["points"] == []
