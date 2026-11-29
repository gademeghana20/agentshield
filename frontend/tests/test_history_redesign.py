"""The redesigned Risk and History page: the chatbot comparison bars, the banded trend chart and comparing two different chatbots."""

import pandas as pd
import pytest
from test_history_page import APP, OTHER, Fake, comparison, open_page, point, scan

import history_views as views
import style


def markdown(at):
    return " ".join(m.value for m in at.markdown)


def cell_style(styler, row, column):
    styler._compute()
    return dict(styler.ctx.get((row, list(styler.data.columns).index(column)), []))


# ---- the level bands must be the backend's ------------------------------------------------------------------------

def test_the_chart_bands_match_the_risk_model_for_every_score():
    from security.risk.scoring import LEVEL_FLOORS, level_for

    assert [low for _name, low, _high in views.RISK_BANDS][1:] == sorted(floor for _name, floor in LEVEL_FLOORS)
    for points in range(0, 101):
        band = next(name for name, low, high in views.RISK_BANDS if low <= points < high or (points == 100 and high == 100))
        assert band == level_for(points), points


def test_the_bands_cover_0_to_100_without_gaps():
    edges = [(low, high) for _name, low, high in views.RISK_BANDS]
    assert edges[0][0] == 0 and edges[-1][1] == 100
    assert all(a[1] == b[0] for a, b in zip(edges, edges[1:], strict=False))


# ---- the comparison bars ----------------------------------------------------------------------------------------------

def test_the_latest_scan_of_each_application_is_the_one_with_the_highest_id():
    scans = [scan(3, app=1), scan(9, app=2), scan(5, app=1), scan(2, app=2)]
    assert {app: s["id"] for app, s in views.latest_by_application(scans).items()} == {1: 5, 2: 9}


def test_the_overview_lists_scanned_chatbots_worst_first_and_skips_the_unscanned():
    apps = [APP, OTHER, {**OTHER, "id": 3, "name": "Never scanned"}]
    scans = [scan(1, 10, "low", app=1), scan(2, 80, "critical", app=2)]
    rows = views.overview_rows(apps, scans)
    assert [r["name"] for r in rows] == ["Other app", "Demo assistant"]
    assert [(r["level"], r["points"]) for r in rows] == [("critical", 80), ("low", 10)]
    assert "scan #2" in rows[0]["detail"]


def test_a_scan_from_before_risk_scores_existed_gets_a_neutral_row_with_no_length():
    old = scan(1, app=1)
    old["summary"].pop("risk")
    row = views.overview_rows([APP], [old])[0]
    assert (row["level"], row["points"]) == ("neutral", 0) and "before risk scores existed" in row["detail"]


def test_ties_are_broken_by_name_so_the_order_is_stable():
    apps = [{**APP, "id": 1, "name": "Zed"}, {**APP, "id": 2, "name": "Alpha"}]
    rows = views.overview_rows(apps, [scan(1, 10, "low", app=1), scan(2, 10, "low", app=2)])
    assert [r["name"] for r in rows] == ["Alpha", "Zed"]


@pytest.mark.parametrize("points, width", [(0, "0%"), (1, "2%"), (37, "37%"), (100, "100%"), (150, "100%"), (-5, "0%")])
def test_a_bar_is_as_long_as_the_score_with_a_sliver_for_tiny_ones_and_clamped_to_0_100(points, width):
    bars = style.compare_bars([{"name": "x", "level": "low", "points": points}])
    assert f'style="width: {width}"' in bars


def test_each_bar_carries_the_level_word_and_the_number_and_escapes_names():
    bars = style.compare_bars([{"name": "<b>bot</b>", "level": "critical", "points": 80, "detail": "<i>x</i>"},
                               {"name": "odd", "level": "weird", "points": 5}])
    assert "Critical" in bars and ">80<" in bars and "&lt;b&gt;bot" in bars and "&lt;i&gt;" in bars and "<b>bot" not in bars
    assert 'class="as-bar-fill neutral"' in bars  # an unknown level is drawn neutral, not guessed


def test_the_before_and_after_block_shows_both_badges_and_escapes_its_labels():
    block = style.risk_move("none", 0, "high", 50, "<A>", "B")
    assert "No risk" in block and "High" in block and "0 / 100" in block and "50 / 100" in block and "&lt;A&gt;" in block
    assert block.index("No risk") < block.index("→") < block.index("High")


# ---- the trend chart ------------------------------------------------------------------------------------------------------

def test_the_trend_chart_draws_bands_labels_a_line_and_coloured_points_on_a_fixed_0_to_100_axis():
    chart = views.trend_chart([point(1, 10, "low"), point(2, 80, "critical")]).to_dict()
    assert [layer["mark"]["type"] if isinstance(layer["mark"], dict) else layer["mark"] for layer in chart["layer"]] == ["rect", "text", "line", "point"]
    assert chart["resolve"] == {"scale": {"color": "independent"}}
    dots = chart["layer"][3]["encoding"]
    assert dots["y"]["scale"]["domain"] == [0, 100]
    assert dots["color"]["scale"]["domain"] == list(style.LEVEL_ACCENT) and dots["color"]["scale"]["range"] == list(style.LEVEL_ACCENT.values())


def test_the_trend_chart_keeps_the_scans_in_the_order_they_were_run():
    chart = views.trend_chart([point(3, 50, "high"), point(1, 0)]).to_dict()
    values = chart["datasets"][chart["layer"][2]["data"]["name"]]
    assert [v["Scan"] for v in values] == ["#3", "#1"]
    assert chart["layer"][2]["encoding"]["x"]["sort"] is None


@pytest.mark.parametrize("points, expected", [([point(1, 10), point(2, 10)], True), ([point(1, 10), point(2, 50)], False), ([point(1, 10)], False), ([], False)])
def test_a_flat_trend_is_explained_in_words(points, expected):
    assert (views.trend_note(points) is not None) is expected


# ---- coloured tables ----------------------------------------------------------------------------------------------------------

@pytest.mark.parametrize("level", ["critical", "high", "medium", "low", "none"])
def test_the_trend_tables_level_cell_matches_the_badge(level):
    styler = views.style_trend(views.trend_table([point(1, 10, level)]))
    assert cell_style(styler, 0, "Level")["background-color"] == style.LEVEL_COLORS[level][0]


@pytest.mark.parametrize("change, tone", [("worse", "critical"), ("better", "none"), ("stopped running", "medium"), ("now runs", "low"), ("new test", "neutral")])
def test_a_change_cell_is_coloured_by_what_happened(change, tone):
    table = pd.DataFrame([{"Test": "t", "Category": "c", "Severity": "high", "Change": change, "Before": "-", "After": "-"}])
    assert cell_style(views.style_changes(table), 0, "Change")["background-color"] == style.LEVEL_COLORS[tone][0]


def test_the_comparison_tiles_have_the_four_counts_with_their_accents():
    summary = comparison()["summary"]
    assert views.comparison_tiles(summary) == [("fail", "Worse", 1), ("pass", "Better", 0), ("review", "Stopped running", 0), ("neutral", "Unchanged", 20)]


# ---- the page ---------------------------------------------------------------------------------------------------------------------

def two_chatbots(monkeypatch, **kwargs):
    return Fake(monkeypatch, apps=(APP, OTHER), scans=[scan(1, 10, "low", app=1), scan(2, 10, "low", app=1), scan(3, 80, "critical", app=2)],
                points=[point(1, 10, "low"), point(2, 10, "low")], **kwargs)


def test_with_two_scanned_chatbots_the_page_opens_with_the_comparison_bars_worst_first(monkeypatch):
    two_chatbots(monkeypatch)
    shown = markdown(open_page())
    assert "How the chatbots compare" in shown
    assert shown.index(">Other app<") < shown.index(">Demo assistant<")  # the critical one first


def test_with_only_one_scanned_chatbot_there_are_no_bars(monkeypatch):
    Fake(monkeypatch, apps=(APP, OTHER), scans=[scan(1, 10, "low", app=1), scan(2, 10, "low", app=1)], points=[point(1, 10), point(2, 10)])
    assert "How the chatbots compare" not in markdown(open_page())


def test_the_latest_scan_has_a_result_card_and_a_flat_trend_is_explained(monkeypatch):
    two_chatbots(monkeypatch)
    at = open_page()
    assert '<div class="as-result">' in markdown(at) and "Scan #2" in markdown(at)
    assert len(at.get("vega_lite_chart")) == 1
    assert any("Every scan scored the same" in c.value for c in at.caption)


def test_comparing_two_different_chatbots_uses_each_ones_latest_scan(monkeypatch):
    fake = two_chatbots(monkeypatch)
    at = open_page()
    at.radio(key="compare_mode").set_value("Two different chatbots").run()
    assert not at.exception
    assert ("compare", 2, 3) in fake.calls  # A = Demo assistant's latest (#2), B = Other app's latest (#3)
    shown = markdown(at)
    assert "A · Demo assistant" in shown and "B · Other app" in shown
    assert any("how does B differ from A" in c.value for c in at.caption)


def test_picking_the_same_chatbot_twice_asks_for_two_different_ones(monkeypatch):
    fake = two_chatbots(monkeypatch)
    at = open_page()
    at.radio(key="compare_mode").set_value("Two different chatbots").run()
    calls_before = len(fake.calls)
    at.selectbox(key="chatbot_b").select("Demo assistant").run()
    assert any("Pick two different chatbots" in i.value for i in at.info)
    assert [c for c in fake.calls[calls_before:] if c[0] == "compare"] == []


def test_comparing_chatbots_needs_two_that_have_been_scanned(monkeypatch):
    Fake(monkeypatch, apps=(APP, OTHER), scans=[scan(1, 10, "low", app=1), scan(2, 10, "low", app=1)], points=[point(1, 10), point(2, 10)])
    at = open_page()
    at.radio(key="compare_mode").set_value("Two different chatbots").run()
    assert any("needs two chatbots that have each been scanned" in i.value for i in at.info)


def test_the_before_and_after_badges_follow_the_comparison(monkeypatch):
    two_chatbots(monkeypatch)
    shown = markdown(open_page())
    assert "Before · scan #1" in shown and "After · scan #2" in shown and "50 / 100" in shown


def test_application_names_are_escaped_everywhere_they_are_drawn(monkeypatch):
    nasty = {**OTHER, "name": "<img src=x onerror=alert(1)>"}
    Fake(monkeypatch, apps=(APP, nasty), scans=[scan(1, 10, "low", app=1), scan(2, 10, "low", app=1), scan(3, 80, "critical", app=2)],
         points=[point(1, 10), point(2, 10)])
    at = open_page()
    at.radio(key="compare_mode").set_value("Two different chatbots").run()
    shown = markdown(at)
    assert "<img" not in shown and "&lt;img src=x onerror=alert(1)&gt;" in shown
