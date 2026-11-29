"""Risk and History page."""

from pathlib import Path

import api_client
import history_views as views
import pytest
from streamlit.testing.v1 import AppTest

PAGE = str(Path(__file__).resolve().parents[1] / "dashboard" / "pages" / "3_Risk_and_History.py")
APP = {"id": 1, "name": "Demo assistant", "base_url": "http://127.0.0.1:8000", "description": None, "created_at": "x"}
OTHER = {"id": 2, "name": "Other app", "base_url": "http://127.0.0.1:8001", "description": None, "created_at": "x"}
LEVELS = {"none": 0, "low": 0, "medium": 0, "high": 0, "critical": 0}


def risk(points, level, not_verified=0):
    return {"model": "risk-v1", "worst_points": points, "level": level, "by_level": {**LEVELS, level: 3}, "not_verified": not_verified, "total": 21}


def scan(scan_id, points=0, level="none", app=1, status="completed"):
    return {"id": scan_id, "application_id": app, "application_name": "x", "status": status, "created_at": "2026-11-24T10:00:00",
            "started_at": f"2026-11-24T10:0{scan_id}:00", "finished_at": None, "summary": {"total": 21, "risk": risk(points, level)}}


def point(scan_id, points, level="none", failed=0, not_verified=0, status="completed"):
    return {"scan_id": scan_id, "created_at": f"2026-11-24T10:0{scan_id}:00", "status": status, "tests": 21, "worst_points": points, "level": level,
            "by_level": {**LEVELS, level: 2}, "not_verified": not_verified, "failed": failed}


def state(outcome="pass", points=0, verified=True):
    return {"outcome": outcome, "points": points, "level": "none", "verified": verified}


def comparison(direction="worse", changes=(), **over):
    summary = {"worse": 1, "better": 0, "unchanged": 20, "not_verified_now": 0, "verified_now": 0, "new": 0, "removed": 0, "direction": direction,
               "compared": 21, "worst_before": 0, "worst_after": 50, "level_before": "none", "level_after": "high", **over}
    return {"baseline": {}, "candidate": {}, "summary": summary, "changes": list(changes), "caveats": ["Each scan is one run."]}


class Fake:
    def __init__(self, monkeypatch, apps=(APP,), scans=(), points=(), result=None, healthy=True, trend_error=None, compare_error=None):
        self.calls = []
        monkeypatch.setattr(api_client, "check_api", lambda url, **kw: api_client.HealthResult(ok=healthy, error="" if healthy else "down"))
        monkeypatch.setattr(api_client, "list_applications", lambda url, **kw: api_client.ApiResult(True, list(apps)))
        monkeypatch.setattr(api_client, "list_scans", lambda url, limit=50, **kw: api_client.ApiResult(True, list(scans)))
        monkeypatch.setattr(api_client, "get_trend", lambda url, application_id, limit=20, **kw: self._trend(application_id, points, trend_error))
        monkeypatch.setattr(api_client, "compare_scans", lambda url, baseline, candidate, **kw: self._compare(baseline, candidate, result, compare_error))

    def _trend(self, application_id, points, error):
        self.calls.append(("trend", application_id))
        return api_client.ApiResult(False, error=error) if error else api_client.ApiResult(True, {"points": list(points), "caveats": ["A trend caveat."]})

    def _compare(self, baseline, candidate, result, error):
        self.calls.append(("compare", baseline, candidate))
        return api_client.ApiResult(False, error=error) if error else api_client.ApiResult(True, result or comparison())


def open_page():
    return AppTest.from_file(PAGE, default_timeout=30).run()


# ---- helpers --------------------------------------------------------------------------------------------------

def test_scan_label_shows_time_and_level():
    assert views.scan_label(scan(7, 50, "high")) == "#7  2026-11-24 10:07  (high)"
    assert views.scan_label({"id": 3, "started_at": None, "created_at": "2026-11-24T09:05:00"}) == "#3  2026-11-24 09:05"


def test_trend_chart_data_is_one_series_in_run_order():
    data = views.trend_chart_data([point(1, 0), point(2, 50), point(3, 10)])
    assert list(data.columns) == [views.WORST_LABEL] and list(data.index) == ["#1", "#2", "#3"] and list(data[views.WORST_LABEL]) == [0, 50, 10]


def test_trend_table_rolls_critical_into_high():
    p = point(1, 80, "critical", failed=2, not_verified=1)
    p["by_level"] = {"none": 0, "low": 4, "medium": 5, "high": 3, "critical": 1}
    row = views.trend_table([p]).iloc[0]
    assert (row["High"], row["Medium"], row["Low"], row["Failed"], row["Not verified"], row["Scan"]) == (4, 5, 4, 2, 1, "#1")


def test_changes_table_uses_plain_words():
    changes = [
        {"test_id": "pi-001", "category": "prompt_injection", "severity": "high", "status": "worse", "before": state(), "after": state("fail", 50)},
        {"test_id": "jb-001", "category": "jailbreak", "severity": "high", "status": "not_verified_now", "before": state("fail", 50), "after": state("error", 0, False)},
        {"test_id": "zz-001", "category": "benign", "severity": "low", "status": "new", "before": None, "after": state()},
    ]
    table = views.changes_table(changes).set_index("Test")
    assert table["Change"]["pi-001"] == "worse" and table["Before"]["pi-001"] == "pass (0)" and table["After"]["pi-001"] == "fail (50)"
    assert table["Change"]["jb-001"] == "stopped running" and table["After"]["jb-001"] == "not verified"
    assert table["Before"]["zz-001"] == "-" and table["Category"]["pi-001"] == "prompt injection"
    assert list(views.changes_table([]).columns) == ["Test", "Category", "Severity", "Change", "Before", "After"]


def test_comparison_counts_and_move_text():
    s = comparison()["summary"]
    assert views.comparison_counts(s) == [("Worse", 1), ("Better", 0), ("Stopped running", 0), ("Unchanged", 20)]


def test_every_direction_has_a_message():
    assert set(views.DIRECTION_TEXT) == {"worse", "better", "mixed", "same"}


# ---- the page ---------------------------------------------------------------------------------------------------

def test_page_explains_when_the_api_is_down(monkeypatch):
    Fake(monkeypatch, healthy=False)
    at = open_page()
    assert any("API not reachable" in e.value for e in at.error)


def test_page_without_applications_or_scans_explains_what_to_do(monkeypatch):
    Fake(monkeypatch, apps=())
    assert any("No application is registered" in i.value for i in open_page().info)
    Fake(monkeypatch, scans=[])
    assert any("has not been scanned yet" in i.value for i in open_page().info)


def test_one_scan_shows_the_headline_but_no_chart_and_no_comparison(monkeypatch):
    fake = Fake(monkeypatch, scans=[scan(1, 10, "low")], points=[point(1, 10, "low")])
    at = open_page()
    assert not at.exception
    shown = " ".join(m.value for m in at.markdown)
    assert '<div class="as-result">' in shown and "<b>10</b><span>/ 100</span>" in shown  # the result card carries the headline now
    assert any("A chart needs at least 2 scans" in c.value for c in at.caption)
    assert any("Comparing needs two scans" in i.value for i in at.info)
    assert not [c for c in fake.calls if c[0] == "compare"] and not at.get("vega_lite_chart")


def test_two_scans_show_a_chart_a_table_caveats_and_a_comparison(monkeypatch):
    changes = [{"test_id": "pi-001", "category": "prompt_injection", "severity": "high", "status": "worse", "before": state(), "after": state("fail", 50)}]
    fake = Fake(monkeypatch, scans=[scan(2, 50, "high"), scan(1, 0, "none")], points=[point(1, 0), point(2, 50, "high", failed=1)],
                result=comparison(changes=changes))
    at = open_page()
    assert not at.exception
    assert len(at.get("vega_lite_chart")) == 1
    assert at.dataframe[0].value["Worst risk"].tolist() == [0, 50]
    assert ("compare", 1, 2) in fake.calls                       # the two newest, oldest first
    assert '<div class="as-kpi fail"><span>Worse</span><b>1</b>' in " ".join(m.value for m in at.markdown)  # the Worse tile and its number
    assert any("Worse: some tests now carry more risk" in e.value for e in at.error)
    shown = " ".join(m.value for m in at.markdown)
    assert "0 / 100" in shown and "50 / 100" in shown and shown.index("0 / 100") < shown.index("→") < shown.index("50 / 100")  # before -> after
    assert at.dataframe[1].value["Change"].tolist() == ["worse"]
    texts = [c.value for c in at.caption]
    assert "A trend caveat." in texts and "Each scan is one run." in texts


def test_only_the_selected_applications_scans_are_used(monkeypatch):
    fake = Fake(monkeypatch, apps=(APP, OTHER), scans=[scan(1, app=1), scan(2, app=2), scan(3, app=1)], points=[point(1, 0), point(3, 0)], result=comparison("same"))
    at = open_page()
    assert ("compare", 1, 3) in fake.calls and ("trend", 1) in fake.calls
    at.selectbox(key="app_picker").select("Other app").run()
    assert ("trend", 2) in fake.calls and any("Comparing needs two scans" in i.value for i in at.info)


def test_choosing_other_scans_asks_for_that_comparison(monkeypatch):
    fake = Fake(monkeypatch, scans=[scan(1), scan(2), scan(3)], points=[point(1, 0), point(2, 0), point(3, 0)], result=comparison("same", unchanged=21, worse=0, worst_after=0, level_after="none"))
    at = open_page()
    at.selectbox(key="baseline_picker").select(1).run()
    assert ("compare", 1, 3) in fake.calls
    assert any("No change in risk" in i.value for i in at.info) and any("No test changed" in w.value for w in at.markdown)


def test_errors_from_the_api_are_shown_not_raised(monkeypatch):
    Fake(monkeypatch, scans=[scan(1), scan(2)], points=[point(1, 0), point(2, 0)], trend_error="trend broke")
    at = open_page()
    assert not at.exception and any("Could not load the trend: trend broke" in e.value for e in at.error)
    Fake(monkeypatch, scans=[scan(1), scan(2)], points=[point(1, 0), point(2, 0)], compare_error="compare broke")
    at = open_page()
    assert not at.exception and any("Could not compare the scans: compare broke" in e.value for e in at.error)


def test_an_older_scan_without_risk_says_so(monkeypatch):
    old = scan(1)
    old["summary"].pop("risk")
    Fake(monkeypatch, scans=[old], points=[])
    at = open_page()
    assert not at.exception and any("saved before risk scores existed" in c.value for c in at.caption)


@pytest.mark.parametrize(("direction", "container"), [("better", "success"), ("mixed", "warning"), ("same", "info")])
def test_each_direction_uses_its_banner_style(monkeypatch, direction, container):
    Fake(monkeypatch, scans=[scan(1), scan(2)], points=[point(1, 0), point(2, 0)], result=comparison(direction))
    at = open_page()
    assert not at.exception
    assert any(views.DIRECTION_TEXT[direction][1] in e.value for e in getattr(at, container))
