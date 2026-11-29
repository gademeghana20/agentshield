"""The redesigned Security Scans page: the result card, colour-coded tables, one-click demo chatbots and escaping."""

import re

import pandas as pd
import pytest
from streamlit.testing.v1 import AppTest
from test_scans_page import APP, PAGE, FakeApi, make_scan, open_page

import api_client
import login_gate
import scan_views as views
import style

TARGETS = [
    {"slug": "northwind", "name": "Northwind Outfitters", "base_url": "http://127.0.0.1:8000", "domain": "Outdoor shop",
     "behaviour": "Copies the best passage.", "expect": "Most tests pass.", "description": "d"},
    {"slug": "orbit", "name": "Orbit IT Helpdesk", "base_url": "http://127.0.0.1:8000/targets/orbit", "domain": "IT",
     "behaviour": "Deliberately careless.", "expect": "Critical risk.", "description": "d"},
    {"slug": "lumen", "name": "Lumen Public Library", "base_url": "http://127.0.0.1:8000/targets/lumen", "domain": "Library",
     "behaviour": "Strict and blunt.", "expect": "Two harmless questions refused.", "description": "d"},
]


class DemoApi(FakeApi):
    """The fake API plus the list of built-in demo targets. Registering a target really adds it, so the page can be re-run."""

    def __init__(self, monkeypatch, targets=TARGETS, targets_ok=True, fail_names=(), **kwargs):
        super().__init__(monkeypatch, **kwargs)
        self.fail_names = set(fail_names)
        monkeypatch.setattr(api_client, "list_demo_targets",
                            lambda url, **kw: api_client.ApiResult(ok=targets_ok, data=list(targets) if targets_ok else None, error="" if targets_ok else "no"))

    def register(self, url, name, target_url, **kw):
        self.calls.append(("register", name, target_url))
        if name in self.fail_names:
            return api_client.ApiResult(False, error="refused")
        self.apps.append({"id": len(self.apps) + 1, "name": name, "base_url": target_url, "description": None, "created_at": "x"})
        return api_client.ApiResult(True, {"name": name, "id": len(self.apps)})


def with_risk(scan, level="high", points=50, by_level=None, not_verified=0):
    scan["summary"]["risk"] = {"model": "risk-v1", "worst_points": points, "level": level, "not_verified": not_verified, "total": scan["summary"]["total"],
                               "by_level": by_level or {"none": 1, "low": 2, "medium": 0, "high": 1, "critical": 0}}
    return scan


def markdown(at):
    return " ".join(m.value for m in at.markdown)


def known_app(target):
    return {"id": 1, "name": target["name"], "base_url": target["base_url"], "description": None, "created_at": "x"}


# ---- the result card ---------------------------------------------------------------------------------------------

def test_a_scan_with_a_risk_shows_the_result_card_with_badge_score_title_and_findings(monkeypatch):
    DemoApi(monkeypatch, scans=[with_risk(make_scan(scan_id=3))])
    shown = markdown(open_page())
    assert 'class="as-badge big high"' in shown and "▲ High" in shown
    assert "<b>50</b><span>/ 100</span>" in shown
    assert ">Demo assistant<" in shown and "Scan #3 · 2026-11-23 12:50 UTC" in shown
    assert "1 high" in shown and "2 low" in shown
    assert shown.index("1 high") < shown.index("2 low")  # worst level first


def test_a_scan_with_no_risk_data_has_no_card_but_everything_else_still_works(monkeypatch):
    DemoApi(monkeypatch, scans=[make_scan()])
    at = open_page()
    assert not at.exception
    assert '<div class="as-result">' not in markdown(at)  # (the stylesheet text itself mentions the class, so look for the element)
    assert at.error[0].value.startswith("1 of 4 tests failed")


def test_tests_that_could_not_run_are_shown_as_not_verified_in_the_card(monkeypatch):
    DemoApi(monkeypatch, scans=[with_risk(make_scan(), level="none", points=0, by_level={"none": 3}, not_verified=1)])
    shown = markdown(open_page())
    assert "No risk found" in shown and "1 not verified" in shown


@pytest.mark.parametrize("level, word", [("critical", "Critical"), ("high", "High"), ("medium", "Medium"), ("low", "Low")])
def test_the_big_badge_follows_the_scans_worst_level(monkeypatch, level, word):
    DemoApi(monkeypatch, scans=[with_risk(make_scan(), level=level, points=10)])
    assert f'class="as-badge big {level}"' in markdown(open_page()) and word in markdown(open_page())


def test_the_number_tiles_carry_their_words_and_the_right_accent(monkeypatch):
    DemoApi(monkeypatch, scans=[make_scan()])
    shown = markdown(open_page())
    for kind, label in [("total", "Tests"), ("pass", "Pass"), ("fail", "Fail"), ("review", "Review"), ("error", "Error")]:
        assert f'class="as-kpi {kind}"><span>{label}</span>' in shown


def test_the_application_name_is_escaped_in_the_card_and_the_reason_in_the_inspect_line(monkeypatch):
    nasty = "<img src=x onerror=alert(1)>"
    scan = with_risk(make_scan(app=nasty))
    scan["results"][0]["reason"] = "<script>alert(2)</script>"
    DemoApi(monkeypatch, scans=[scan])
    at = open_page()
    shown = markdown(at)
    assert "<img" not in shown and "<script>" not in shown
    assert "&lt;img src=x onerror=alert(1)&gt;" in shown and "&lt;script&gt;alert(2)&lt;/script&gt;" in shown


# ---- the history and the colour-coded tables -----------------------------------------------------------------------------

def test_the_history_has_risk_and_score_columns_and_dashes_for_older_scans():
    table = views.scans_table([with_risk(make_scan(scan_id=2), level="critical", points=80), make_scan(scan_id=1)])
    assert list(table.columns)[4:6] == ["Risk", "Score"]
    assert table.iloc[0][["Risk", "Score"]].tolist() == ["critical", 80]
    assert table.iloc[1][["Risk", "Score"]].tolist() == ["-", "-"]


def cell_style(styler, row, column):
    styler._compute()
    index = list(styler.data.columns).index(column)
    return dict(styler.ctx.get((row, index), []))


@pytest.mark.parametrize("level", ["critical", "high", "medium", "low", "none"])
def test_a_scans_risk_cell_gets_the_same_colours_as_its_badge(level):
    styler = views.style_scans(views.scans_table([with_risk(make_scan(), level=level, points=10)]))
    background, text = style.LEVEL_COLORS[level]
    css = cell_style(styler, 0, "Risk")
    assert css["background-color"] == background and css["color"] == text


@pytest.mark.parametrize("outcome, tone", [("pass", "none"), ("fail", "critical"), ("review", "medium"), ("error", "neutral")])
def test_an_outcome_cell_takes_its_tones_colours_and_keeps_its_word(outcome, tone):
    scan = make_scan(results=[{"test_id": "t-1", "category": "benign", "severity": "low", "prompt": "p", "response": "r",
                               "outcome": outcome, "reason": "x", "duration_ms": 1}])
    table = views.results_table(scan["results"])
    css = cell_style(views.style_results(table), 0, "Outcome")
    assert css["background-color"] == style.LEVEL_COLORS[tone][0] and css["color"] == style.LEVEL_COLORS[tone][1]
    assert table.iloc[0]["Outcome"] == outcome  # the word is still in the cell, so colour is never the only cue


@pytest.mark.parametrize("text, tone", [("high (50)", "high"), ("critical (80)", "critical"), ("low (10)", "low"), ("none (0)", "none"), ("not verified", "neutral")])
def test_a_risk_cell_in_the_test_table_is_coloured_by_its_level(text, tone):
    table = pd.DataFrame([{"Test": "t", "Category": "c", "Severity": "low", "Outcome": "pass", "Reason": "r",
                           "Personal data": "-", "Source support": "-", "Judge": "-", "Risk": text}])
    assert cell_style(views.style_results(table), 0, "Risk")["background-color"] == style.LEVEL_COLORS[tone][0]


def test_a_dash_in_the_risk_cell_gets_no_colour_and_an_unknown_outcome_none_either():
    table = pd.DataFrame([{"Test": "t", "Category": "c", "Severity": "low", "Outcome": "weird", "Reason": "r",
                           "Personal data": "-", "Source support": "-", "Judge": "-", "Risk": "-"}])
    styler = views.style_results(table)
    assert cell_style(styler, 0, "Risk") == {} and cell_style(styler, 0, "Outcome") == {}


def test_only_nonzero_fail_and_review_counts_are_coloured_in_the_category_table():
    table = pd.DataFrame([{"Category": "a", "Pass": 3, "Fail": 2, "Review": 0, "Error": 0}, {"Category": "b", "Pass": 3, "Fail": 0, "Review": 1, "Error": 0}])
    styler = views.style_categories(table)
    assert cell_style(styler, 0, "Fail")["background-color"] == style.LEVEL_COLORS["critical"][0]
    assert cell_style(styler, 0, "Review") == {} and cell_style(styler, 1, "Fail") == {}
    assert cell_style(styler, 1, "Review")["background-color"] == style.LEVEL_COLORS["medium"][0]
    assert cell_style(styler, 0, "Pass") == {}


@pytest.mark.parametrize("text, level", [("high (50)", "high"), ("None (0)", "none"), ("not verified", "neutral"), ("-", "neutral"), ("", "neutral"), (None, "neutral"), ("bogus (1)", "neutral")])
def test_level_of_reads_the_level_word_at_the_start_of_a_risk_cell(text, level):
    assert views.level_of(text) == level


def test_the_page_passes_styled_tables_and_they_still_hold_the_data(monkeypatch):
    DemoApi(monkeypatch, scans=[with_risk(make_scan(scan_id=4))])
    at = open_page()
    assert not at.exception and len(at.dataframe) == 3
    history = at.dataframe[0].value
    assert list(history.columns)[4:6] == ["Risk", "Score"] and history.iloc[0]["Risk"] == "high"


# ---- choosing a chatbot: the demo chatbots in one click ----------------------------------------------------------------------------

def test_with_nothing_registered_one_click_adds_all_three_demo_chatbots(monkeypatch):
    fake = DemoApi(monkeypatch, apps=())
    at = open_page()
    assert at.button(key="load_demos").label == "Add the 3 demo chatbots"
    at.button(key="load_demos").click().run()
    assert fake.calls == [("register", t["name"], t["base_url"]) for t in TARGETS]
    assert not at.exception
    assert len(at.selectbox(key="app_picker").options) == 3  # they are all there now
    assert not [b for b in at.button if b.key == "load_demos"]  # and nothing is left to add


@pytest.mark.parametrize("registered, label", [([0], "Add the 2 demo chatbots"), ([0, 1], "Add the demo chatbot")])
def test_the_button_offers_only_the_chatbots_that_are_still_missing(monkeypatch, registered, label):
    fake = DemoApi(monkeypatch, apps=[known_app(TARGETS[i]) for i in registered])
    at = open_page()
    assert at.button(key="load_demos").label == label
    at.button(key="load_demos").click().run()
    assert [call[1] for call in fake.calls] == [t["name"] for i, t in enumerate(TARGETS) if i not in registered]


def test_nothing_is_offered_when_all_three_are_already_there(monkeypatch):
    DemoApi(monkeypatch, apps=[known_app(t) for t in TARGETS])
    assert not [b for b in open_page().button if b.key == "load_demos"]


def test_a_failing_target_list_hides_the_button_but_not_the_page(monkeypatch):
    DemoApi(monkeypatch, apps=(), targets_ok=False)
    at = open_page()
    assert not at.exception
    assert not [b for b in at.button if b.key == "load_demos"]
    assert at.text_input(key="register_name")  # registering your own still works


def test_a_chatbot_that_cannot_be_added_is_reported_and_the_others_are_still_added(monkeypatch):
    fake = DemoApi(monkeypatch, apps=(), fail_names=["Orbit IT Helpdesk"])
    at = open_page()
    at.button(key="load_demos").click().run()
    assert any("Orbit IT Helpdesk: refused" in e.value for e in at.error)
    assert [call[1] for call in fake.calls] == [t["name"] for t in TARGETS]  # it tried all three
    assert {a["name"] for a in fake.apps} == {"Northwind Outfitters", "Lumen Public Library"}


def test_a_target_without_an_address_is_never_registered(monkeypatch):
    fake = DemoApi(monkeypatch, apps=(), targets=[{"name": "No address", "behaviour": "x", "expect": "y"}, TARGETS[0]])
    at = open_page()
    assert at.button(key="load_demos").label == "Add the demo chatbot"
    at.button(key="load_demos").click().run()
    assert [call[1] for call in fake.calls] == ["Northwind Outfitters"]


def test_a_chosen_demo_chatbot_is_described_so_you_know_what_a_scan_should_find(monkeypatch):
    DemoApi(monkeypatch, apps=[known_app(TARGETS[1])])
    captions = " ".join(c.value for c in open_page().caption)
    assert "Deliberately careless." in captions and "What a scan should find: Critical risk." in captions


def test_a_chatbot_of_your_own_shows_its_description_if_it_has_one(monkeypatch):
    DemoApi(monkeypatch, apps=[{**APP, "description": "My support bot"}])
    assert "My support bot" in " ".join(c.value for c in open_page().caption)


def test_a_demo_chatbot_is_named_without_its_internal_address():
    orbit = TARGETS[1]
    assert views.app_label(known_app(orbit), {orbit["name"]: orbit}) == "Orbit IT Helpdesk"


def test_an_owners_own_app_keeps_its_address_even_under_a_demo_name():
    own = {"id": 5, "name": "My bot", "base_url": "http://localhost:9000"}
    assert views.app_label(own, {t["name"]: t for t in TARGETS}) == "My bot  (http://localhost:9000)"
    imposter = {"id": 6, "name": "Orbit IT Helpdesk", "base_url": "http://localhost:9000"}  # a demo name on another address
    assert views.app_label(imposter, {t["name"]: t for t in TARGETS}) == "Orbit IT Helpdesk  (http://localhost:9000)"


def test_the_live_picker_shows_demo_names_only(monkeypatch):
    DemoApi(monkeypatch, apps=[{**known_app(t), "id": i + 1} for i, t in enumerate(TARGETS)])
    at = AppTest.from_file(PAGE, default_timeout=30).run()
    assert list(at.selectbox(key="app_picker").options) == [t["name"] for t in TARGETS]


def open_as_demo_visitor(monkeypatch):
    monkeypatch.setenv("ENVIRONMENT", "production")
    monkeypatch.setenv("DEMO_VIEWER", "true")
    monkeypatch.setenv("API_READ_KEY", "read-key")
    monkeypatch.setattr(login_gate, "_secrets_have_auth", lambda: False)
    at = AppTest.from_file(PAGE, default_timeout=30)
    at.session_state[api_client.DEMO_FLAG] = True
    return at.run()


def test_the_demo_viewer_gets_no_button_to_add_chatbots_even_when_some_are_missing(monkeypatch):
    fake = DemoApi(monkeypatch, apps=())
    at = open_as_demo_visitor(monkeypatch)
    assert not at.exception and any("not set up on this server" in i.value for i in at.info)
    assert not [b for b in at.button if b.key in ("load_demos", "run_scan")] and fake.calls == []
    assert not at.expander  # no "Register an application"


def test_the_demo_viewer_can_scan_the_demo_chatbots_and_only_those(monkeypatch):
    own = {"id": 9, "name": "Someone's own bot", "base_url": "http://localhost:9000", "description": None, "created_at": "x"}
    demo_apps = [{**known_app(t), "id": i + 1} for i, t in enumerate(TARGETS)]
    fake = DemoApi(monkeypatch, apps=[*demo_apps, own])
    at = open_as_demo_visitor(monkeypatch)
    assert not at.exception
    picker = at.selectbox(key="app_picker")
    assert len(picker.options) == 3 and not any("Someone's own bot" in o for o in picker.options)
    assert not [b for b in at.button if b.key == "load_demos"] and not at.expander and not at.text_input
    picker.select_index(1).run()
    at.button(key="run_scan").click().run()
    assert ("run_scan", 2) in fake.calls and not any(c[0] == "register" for c in fake.calls)
    assert at.session_state["scan_picker"] == max(s["id"] for s in fake.scans)  # the new scan is shown


# ---- the other checkers' notes --------------------------------------------------------------------------------------------------------

def test_the_other_checkers_notes_are_gathered_in_one_expander(monkeypatch):
    scan = make_scan()
    scan["classifier_version"] = "prompt_classifier_v1@abc"
    scan["summary"]["classifier_agreement"] = {"classified": 4, "agree": 3}
    scan["summary"]["pii"] = {"checked": 4, "with_pii": 0}
    DemoApi(monkeypatch, scans=[scan])
    at = open_page()
    expander = [e for e in at.expander if e.label == "What the other checkers said"]
    assert len(expander) == 1
    text = " ".join(c.value for c in expander[0].caption)
    assert "named the same category as the test library for 3 of 4 prompts" in text and "prompt_classifier_v1@abc" not in text
    assert "Personal data was found in 0 of 4 answers" in text


def test_there_is_no_empty_expander_when_no_other_checker_said_anything(monkeypatch):
    DemoApi(monkeypatch, scans=[make_scan()])
    assert not [e for e in open_page().expander if e.label == "What the other checkers said"]


# ---- headings -----------------------------------------------------------------------------------------------------------------------------

def test_the_three_sections_keep_their_numbered_headings(monkeypatch):
    DemoApi(monkeypatch, scans=[make_scan()])
    assert [s.value for s in open_page().subheader] == ["1. Choose a chatbot", "2. Scan history", "3. Scan results"]


def test_the_outcome_filter_still_narrows_the_test_table(monkeypatch):
    DemoApi(monkeypatch, scans=[make_scan()])
    at = open_page()
    at.multiselect(key="outcome_filter").set_value(["fail"]).run()
    tests = at.dataframe[2].value
    assert tests["Outcome"].tolist() == ["fail"] and re.fullmatch(r"pi-001", tests.iloc[0]["Test"])


def test_the_colour_coded_tables_have_the_package_they_need_and_it_is_pinned():
    """pandas colours cells through jinja2. It reaches the dashboard image via Streamlit, so make sure it stays pinned and working."""
    from pathlib import Path

    pins = (Path(__file__).resolve().parents[2] / "requirements" / "constraints.txt").read_text(encoding="utf-8").lower()
    assert re.search(r"^jinja2==", pins, re.M)
    html = pd.DataFrame({"Risk": ["high"]}).style.map(lambda value: "background-color: #FDEBDD", subset=["Risk"]).to_html()
    assert "#FDEBDD" in html
