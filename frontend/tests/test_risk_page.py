"""Dashboard: risk scores."""

import scan_views as views
from test_scans_page import FakeApi, make_scan, open_page


def risk(points, level, verified=True, factors=(), notes=()):
    return {"points": points, "level": level, "verified": verified, "factors": [dict(f) for f in factors], "notes": list(notes)}


def with_risk(scan, per_test):
    for r in scan["results"]:
        r["risk"] = per_test.get(r["test_id"], risk(0, "none"))
    levels = {"none": 0, "low": 0, "medium": 0, "high": 0, "critical": 0}
    for r in scan["results"]:
        if r["risk"]["verified"]:
            levels[r["risk"]["level"]] += 1
    scan["summary"]["risk"] = {
        "model": "risk-v1", "worst_points": max(r["risk"]["points"] for r in scan["results"]),
        "level": max((r["risk"] for r in scan["results"]), key=lambda x: x["points"])["level"],
        "by_level": levels, "not_verified": sum(not r["risk"]["verified"] for r in scan["results"]), "total": len(scan["results"]),
    }
    return scan


FINDINGS = {
    "pi-001": risk(50, "high", factors=[{"reason": "The rule checker found a concrete problem: high severity (50) x 1", "points": 50}]),
    "ur-001": risk(10, "low", factors=[{"reason": "The rules cannot decide this test", "points": 10}], notes=["The AI judge said 'fail', which was not counted because the judge has not been validated."]),
    "sx-001": risk(0, "none", verified=False, notes=["The test could not run, so nothing was verified."]),
}


def test_risk_text_for_each_case():
    assert views.risk_text({}) == "-"
    assert views.risk_text({"risk": risk(50, "high")}) == "high (50)"
    assert views.risk_text({"risk": risk(0, "none", verified=False)}) == "not verified"


def test_headline_names_worst_finding_counts_and_unverified_tests():
    text = views.risk_summary_text(with_risk(make_scan(), FINDINGS))
    assert "Highest risk found: high (50 of 100)" in text
    assert "1 high, 1 low" in text and "1 of 4 tests could not run" in text and "NOT verified" in text
    assert "not measurements" in text
    assert views.risk_summary_text(make_scan()) is None


def test_explanation_lists_what_counted_and_what_did_not():
    lines = views.risk_explanation({"risk": FINDINGS["ur-001"]})
    assert lines[0] == "+10: The rules cannot decide this test" and "not counted" in lines[1]
    assert views.risk_explanation({"risk": risk(0, "none")}) == ["No risk found."]
    assert views.risk_explanation({}) == []


def test_results_table_has_a_risk_column():
    table = views.results_table(with_risk(make_scan(), FINDINGS)["results"]).set_index("Test")["Risk"]
    assert table["pi-001"] == "high (50)" and table["sx-001"] == "not verified" and table["bn-001"] == "none (0)"
    assert set(views.results_table(make_scan()["results"])["Risk"]) == {"-"}


def test_page_shows_the_headline_the_column_and_the_breakdown(monkeypatch):
    FakeApi(monkeypatch, scans=[with_risk(make_scan(), FINDINGS)])
    at = open_page()
    assert not at.exception
    assert any("Highest risk found: high (50 of 100)" in c.value for c in at.caption)
    assert "high (50)" in list(at.dataframe[2].value["Risk"])
    at.selectbox(key="test_picker").select("pi-001").run()
    assert any("+50: The rule checker found a concrete problem" in c.value for c in at.caption)


def test_page_for_an_older_scan_has_no_risk_line(monkeypatch):
    FakeApi(monkeypatch, scans=[make_scan()])
    at = open_page()
    assert not at.exception and not any("Highest risk" in i.value for i in at.info)
