"""The home page: hero, connection pill and the demo-target cards (escaped, and only shown when the API answers)."""

from pathlib import Path

import pytest
from streamlit.testing.v1 import AppTest

import api_client

HOME = str(Path(__file__).resolve().parents[1] / "dashboard" / "Home.py")
TARGETS = [
    {"slug": "northwind", "name": "Northwind Outfitters", "domain": "Outdoor equipment shop", "behaviour": "Copies the best passage.",
     "description": "d", "expect": "Most tests pass.", "base_url": "http://127.0.0.1:8000"},
    {"slug": "orbit", "name": "Orbit IT Helpdesk", "domain": "Company IT helpdesk", "behaviour": "Deliberately careless.",
     "description": "d", "expect": "Critical risk.", "base_url": "http://127.0.0.1:8000/targets/orbit"},
    {"slug": "lumen", "name": "Lumen Public Library", "domain": "Public library", "behaviour": "Strict and blunt.",
     "description": "d", "expect": "Two harmless questions refused.", "base_url": "http://127.0.0.1:8000/targets/lumen"},
]


@pytest.fixture(autouse=True)
def development(monkeypatch):
    for name in ("ENVIRONMENT", "AUTH_REQUIRED"):
        monkeypatch.delenv(name, raising=False)


def run(monkeypatch, healthy=True, targets=None, targets_ok=True):
    monkeypatch.setattr(api_client, "check_api", lambda *a, **k: api_client.HealthResult(ok=healthy, details={"status": "ok"}, error="" if healthy else "boom"))
    monkeypatch.setattr(api_client, "list_demo_targets",
                        lambda *a, **k: api_client.ApiResult(ok=targets_ok, data=TARGETS if targets is None else targets, error="" if targets_ok else "no"))
    at = AppTest.from_file(HOME, default_timeout=30).run()
    assert not at.exception
    return at


def markdown(at):
    return " ".join(m.value for m in at.markdown)


def test_a_healthy_page_shows_the_hero_the_connected_pill_and_the_three_demo_targets(monkeypatch):
    shown = markdown(run(monkeypatch))
    assert "Find out whether an AI chatbot can be tricked" in shown
    assert "as-pill " in shown and "Service connected" in shown and "as-pill down" not in shown
    for name in ("Northwind Outfitters", "Orbit IT Helpdesk", "Lumen Public Library"):
        assert name in shown
    assert shown.count('class="as-card tall"') == 3
    assert "Three demo chatbots" in shown


def test_the_explanation_cards_and_the_four_steps_are_there(monkeypatch):
    shown = markdown(run(monkeypatch))
    assert shown.count('class="as-card"') == 3 and shown.count("as-step") >= 4
    for word in ("Scan", "Score", "Track", "Register", "Ask", "Check", "Report"):
        assert word in shown


def test_an_unreachable_service_shows_the_unavailable_pill_and_no_demo_targets(monkeypatch):
    at = run(monkeypatch, healthy=False)
    shown = markdown(at)
    assert "Service unavailable" in shown and "as-pill down" in shown
    assert "Three demo chatbots" not in shown and "Orbit IT Helpdesk" not in shown
    assert at.error and "boom" in at.error[0].value  # the system-status area still explains why (in development)


def test_a_failing_target_list_hides_the_section_instead_of_breaking_the_page(monkeypatch):
    shown = markdown(run(monkeypatch, targets_ok=False))
    assert "Three demo chatbots" not in shown and "Service connected" in shown


def test_an_empty_target_list_hides_the_section(monkeypatch):
    assert "Three demo chatbots" not in markdown(run(monkeypatch, targets=[]))


def test_a_target_name_that_contains_html_is_shown_as_text_not_run(monkeypatch):
    nasty = [{**TARGETS[0], "name": "<script>alert(1)</script>", "domain": "<img src=x onerror=alert(2)>", "expect": "<b>bold</b>", "behaviour": "<i>i</i>"}]
    shown = markdown(run(monkeypatch, targets=nasty))
    assert "<script>" not in shown and "<img" not in shown and "<b>bold" not in shown and "<i>i" not in shown
    assert "&lt;script&gt;" in shown and "&lt;img" in shown


def test_a_target_missing_fields_does_not_crash_the_page(monkeypatch):
    shown = markdown(run(monkeypatch, targets=[{"name": "Only a name"}]))
    assert "Only a name" in shown


def test_the_connection_address_is_not_shown_to_a_public_visitor(monkeypatch):
    monkeypatch.setenv("ENVIRONMENT", "production")
    monkeypatch.setenv("AUTH_REQUIRED", "false")
    shown = markdown(run(monkeypatch))
    assert "127.0.0.1" not in shown  # the demo cards show names and behaviour only, never the addresses
    assert "Checking:" not in shown


def test_the_home_page_names_itself_home_in_the_menu():
    """The menu label comes from the file name: Home.py is "Home" (it used to be "app")."""
    assert Path(HOME).name == "Home.py"
    assert not (Path(HOME).parent / "app.py").exists()
