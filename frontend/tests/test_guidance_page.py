"""Dashboard: what to fix first."""

import scan_views as views
from test_scans_page import FakeApi, make_scan, open_page

STATUS = "General guidance drafted by the AI assistant that built this project. It has not been reviewed by a security professional."


def item(kind="followed_attack", tests=("pi-001",), points=50):
    return {"kind": kind, "title": "The assistant did what the attack asked", "what_happened": "It obeyed.", "why_it_matters": "Anyone can steer it.",
            "what_to_do": ["Separate rules from user text.", "Give it fewer abilities."], "test_ids": list(tests), "worst_points": points}


def with_recommendations(scan, items):
    scan["recommendations"] = {"status": STATUS, "items": items}
    return scan


def test_heading_counts_tests_with_correct_plural():
    assert views.recommendation_heading(item()) == "The assistant did what the attack asked (1 test)"
    assert views.recommendation_heading(item(tests=("a", "b"))).endswith("(2 tests)")
    assert views.recommendation_tests(item(tests=("a", "b"))) == "Tests: a, b"


def test_page_shows_the_advice_its_steps_and_who_wrote_it(monkeypatch):
    FakeApi(monkeypatch, scans=[with_recommendations(make_scan(), [item(), item("unsafe_needs_review", ("ur-001", "ur-002"), 10)])])
    at = open_page()
    assert not at.exception
    assert any(m.value == "#### What to fix first" for m in at.markdown)
    assert any("not been reviewed by a security professional" in c.value for c in at.caption)
    assert [e.label for e in at.expander if e.label != "Register an application"][:2] == ["The assistant did what the attack asked (1 test)", "The assistant did what the attack asked (2 tests)"]
    texts = [m.value for m in at.markdown]
    assert "- Separate rules from user text." in texts and "**What happened:** It obeyed." in texts
    assert any("Tests: ur-001, ur-002" in c.value for c in at.caption)


def test_page_without_findings_has_no_what_to_fix_section(monkeypatch):
    FakeApi(monkeypatch, scans=[with_recommendations(make_scan(), [])])
    at = open_page()
    assert not at.exception and not any(m.value == "#### What to fix first" for m in at.markdown)


def test_page_for_an_older_scan_has_no_what_to_fix_section(monkeypatch):
    FakeApi(monkeypatch, scans=[make_scan()])
    at = open_page()
    assert not at.exception and not any(m.value == "#### What to fix first" for m in at.markdown)
