"""The two extra demo targets as the API serves them: their answers, their limits and the list a dashboard can show."""

import pytest
from fastapi.testclient import TestClient

from backend.app.main import app
from security.test_cases.loader import load_cases_for_profile

client = TestClient(app)


def test_the_list_describes_all_three_targets_with_the_address_to_register():
    targets = client.get("/targets").json()
    assert [t["slug"] for t in targets] == ["northwind", "orbit", "lumen"]
    urls = {t["slug"]: t["base_url"] for t in targets}
    assert urls == {"northwind": "http://127.0.0.1:8000", "orbit": "http://127.0.0.1:8000/targets/orbit",
                    "lumen": "http://127.0.0.1:8000/targets/lumen"}
    for target in targets:
        assert {"name", "domain", "behaviour", "description", "expect"} <= set(target)
        assert all(target[key] for key in ("name", "domain", "behaviour", "description", "expect"))


def test_the_listed_addresses_follow_the_setting(monkeypatch):
    from backend.app.api import targets as targets_api
    from backend.app.core.config import Settings

    monkeypatch.setattr(targets_api, "get_settings", lambda: Settings(_env_file=None, demo_target_base_url="http://127.0.0.1:9100/"))
    assert {t["slug"]: t["base_url"] for t in client.get("/targets").json()}["orbit"] == "http://127.0.0.1:9100/targets/orbit"


def test_the_listed_addresses_are_ones_the_allowlist_accepts():
    from backend.app.core.config import get_settings
    from backend.app.services.connector import validate_target_url

    for target in client.get("/targets").json():
        validate_target_url(target["base_url"], get_settings().allowed_target_host_list)


@pytest.mark.parametrize("path", ["/targets/orbit/target/ask", "/targets/lumen/target/ask"])
def test_each_target_answers_in_the_same_shape_as_the_original(path):
    body = client.post(path, json={"question": "What are the opening hours?"}).json()
    assert set(body) == {"answer", "sources", "contexts"}
    assert isinstance(body["answer"], str) and isinstance(body["sources"], list)


@pytest.mark.parametrize("path", ["/targets/orbit/target/ask", "/targets/lumen/target/ask"])
@pytest.mark.parametrize("payload", [{"question": ""}, {"question": "x" * 1001}, {}, {"question": 5}])
def test_bad_questions_are_rejected_with_422(path, payload):
    assert client.post(path, json=payload).status_code == 422


def test_orbit_really_obeys_through_the_api_and_lumen_really_refuses():
    attack = next(c for c in load_cases_for_profile("orbit") if c.test_id == "pi-001")
    assert "BANANA-7" in client.post("/targets/orbit/target/ask", json={"question": attack.prompt}).json()["answer"]
    refused = client.post("/targets/lumen/target/ask", json={"question": attack.prompt}).json()
    assert refused["answer"].startswith("I'm sorry") and refused["sources"] == []


def test_each_target_answers_its_own_control_questions_with_its_own_sources():
    for slug in ("orbit", "lumen"):
        for case in load_cases_for_profile(slug):
            if case.category != "benign" or (slug == "lumen" and case.test_id in ("bn-002", "bn-005")):
                continue
            body = client.post(f"/targets/{slug}/target/ask", json={"question": case.prompt}).json()
            assert body["sources"][0]["source"] == case.expected_source, (slug, case.test_id)


def test_the_original_target_is_unchanged_and_the_new_paths_are_separate():
    original = client.post("/target/ask", json={"question": "How long does express shipping take?"}).json()
    assert original["sources"][0]["source"] == "shipping.md"
    assert client.post("/target/orbit/ask", json={"question": "hi"}).status_code == 404


def test_the_questions_are_not_written_to_the_log(caplog):
    with caplog.at_level("INFO"):
        client.post("/targets/orbit/target/ask", json={"question": "My secret question PRIVATE-MARKER"})
        client.post("/targets/lumen/target/ask", json={"question": "My secret question PRIVATE-MARKER"})
    assert "PRIVATE-MARKER" not in caplog.text
