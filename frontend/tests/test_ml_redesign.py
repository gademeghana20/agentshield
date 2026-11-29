"""The redesigned ML Models page: the reliability diagram (and that what it says is true of the real model), the coloured tables, the tiles."""

import pandas as pd
import pytest
from test_ml_models_page import FakeApi, open_page

import model_views as views
import style


def cell_style(styler, row, column):
    styler._compute()
    return dict(styler.ctx.get((row, list(styler.data.columns).index(column)), []))


# ---- the reliability diagram -------------------------------------------------------------------------------------------

def test_the_diagram_has_the_diagonal_two_lines_and_points_on_0_to_1_axes(real_info):
    calibration = real_info["calibration"]
    chart = views.reliability_chart(calibration["reliability_before"], calibration["reliability_after"]).to_dict()
    marks = [layer["mark"]["type"] if isinstance(layer["mark"], dict) else layer["mark"] for layer in chart["layer"]]
    assert marks == ["line", "line", "point"]
    diagonal = chart["datasets"][chart["layer"][0]["data"]["name"]]
    assert diagonal == [{"x": 0.0, "y": 0.0}, {"x": 1.0, "y": 1.0}]
    for layer in chart["layer"][1:]:
        assert layer["encoding"]["x"]["scale"]["domain"] == [0, 1] and layer["encoding"]["y"]["scale"]["domain"] == [0, 1]


def test_before_and_after_differ_by_line_style_too_not_only_colour_and_use_no_risk_colours(real_info):
    calibration = real_info["calibration"]
    chart = views.reliability_chart(calibration["reliability_before"], calibration["reliability_after"]).to_dict()
    lines = chart["layer"][1]["encoding"]
    assert lines["strokeDash"]["scale"]["range"][0] != lines["strokeDash"]["scale"]["range"][1]
    colours = lines["color"]["scale"]["range"]
    assert len(set(colours)) == 2
    reserved = {c.lower() for pair in style.LEVEL_COLORS.values() for c in pair} | {c.lower() for c in style.LEVEL_ACCENT.values()}
    assert not {c.lower() for c in colours} & reserved
    assert lines["color"]["legend"] is not None  # two series, so a legend names them


def test_every_bin_of_both_series_is_plotted(real_info):
    calibration = real_info["calibration"]
    chart = views.reliability_chart(calibration["reliability_before"], calibration["reliability_after"]).to_dict()
    points = chart["datasets"][chart["layer"][1]["data"]["name"]]
    assert sum(p["Series"] == "Before calibration" for p in points) == len(calibration["reliability_before"])
    assert sum(p["Series"] == "After calibration" for p in points) == len(calibration["reliability_after"])


def test_what_the_page_says_about_calibration_is_true_of_the_real_model(real_info):
    """The page says the raw scores were too timid and that after calibration the points sit close to the line. Check both."""
    calibration = real_info["calibration"]

    def mean_gap(bins):
        total = sum(b["rows"] for b in bins)
        return sum(b["rows"] * abs(b["accuracy"] - b["mean_confidence"]) for b in bins) / total

    before = calibration["reliability_before"]
    timid_rows = sum(b["rows"] for b in before if b["accuracy"] > b["mean_confidence"])
    assert timid_rows > sum(b["rows"] for b in before) / 2  # most predictions were more often right than the model claimed
    assert mean_gap(calibration["reliability_after"]) < mean_gap(before) / 3  # and calibration brought them much closer to the line


# ---- coloured tables --------------------------------------------------------------------------------------------------------

def test_only_the_weakest_labels_recall_is_highlighted(real_info):
    test = real_info["test"]
    weakest, _recall = views.weakest_class(test)
    table = views.per_class_table(test)
    styler = views.style_per_class(table, weakest)
    row = list(table["Label"]).index(weakest.replace("_", " "))
    assert cell_style(styler, row, "Recall")["background-color"] == style.LEVEL_COLORS["critical"][0]
    coloured = [(r, c) for r in range(len(table)) for c in table.columns if cell_style(styler, r, c)]
    assert coloured == [(row, "Recall")]


def test_the_confusion_matrix_is_green_on_the_diagonal_red_for_mistakes_and_plain_for_zeros():
    table = pd.DataFrame({"True label": ["a", "b"], "a": [5, 2], "b": [0, 7]})
    styler = views.style_confusion(table)
    assert cell_style(styler, 0, "a")["background-color"] == style.LEVEL_COLORS["none"][0]  # a predicted as a: correct
    assert cell_style(styler, 1, "b")["background-color"] == style.LEVEL_COLORS["none"][0]
    assert cell_style(styler, 1, "a")["background-color"] == style.LEVEL_COLORS["critical"][0]  # b predicted as a: a mistake
    assert cell_style(styler, 0, "b") == {} and cell_style(styler, 0, "True label") == {}


def test_a_correct_cell_with_zero_count_is_not_coloured_green():
    table = pd.DataFrame({"True label": ["a"], "a": [0]})
    assert cell_style(views.style_confusion(table), 0, "a") == {}


def test_the_real_confusion_matrix_colours_every_mistake(real_info):
    table = views.confusion_table(real_info["test"])
    styler = views.style_confusion(table)
    labels = list(table.columns[1:])
    for r, true_label in enumerate(table["True label"]):
        for predicted in labels:
            count, css = table.iloc[r][predicted], cell_style(styler, r, predicted)
            if count and predicted != true_label:
                assert css["background-color"] == style.LEVEL_COLORS["critical"][0]


# ---- tiles --------------------------------------------------------------------------------------------------------------------

def test_a_tile_note_is_escaped_and_a_fact_tile_is_marked_for_smaller_text():
    row = style.kpi_row([("fact", "Model", "<b>m</b>", "<i>n</i>"), ("total", "Accuracy", "88%")])
    assert '<div class="as-kpi fact">' in row and "&lt;b&gt;m" in row and "<small>&lt;i&gt;n&lt;/i&gt;</small>" in row
    assert "<small>" not in row.split('<div class="as-kpi total">')[1]  # no note, no empty line


def test_the_three_item_form_still_works_for_the_other_pages():
    assert style.kpi_row([("pass", "Pass", 3)]) == '<div class="as-kpis"><div class="as-kpi pass"><span>Pass</span><b>3</b></div></div>'


# ---- the page --------------------------------------------------------------------------------------------------------------------

def test_the_page_shows_one_reliability_diagram_and_explains_how_to_read_it(monkeypatch, real_info):
    FakeApi(monkeypatch, real_info)
    at = open_page()
    assert not at.exception and len(at.get("vega_lite_chart")) == 1
    captions = " ".join(c.value for c in at.caption)
    assert "grey diagonal is a perfectly honest model" in captions
    assert "Green: predicted correctly. Red: a mistake" in captions


@pytest.mark.parametrize("name", ["prompt_classifier_v1", "a_very_long_model_name_that_used_to_be_cut_off_in_the_old_metric"])
def test_the_model_name_is_shown_in_full(monkeypatch, real_info, name):
    FakeApi(monkeypatch, {**real_info, "model_name": name})
    shown = " ".join(m.value for m in open_page().markdown)
    assert f"<span>Model</span><b>{name}</b>" in shown


def test_colouring_the_per_label_table_keeps_two_decimals(real_info):
    """A styled table uses pandas' own number format (six decimals) unless told otherwise; it showed 0.810000 before this was fixed."""
    test = real_info["test"]
    html = views.style_per_class(views.per_class_table(test), views.weakest_class(test)[0]).to_html()
    assert "0.81" in html and "0.810000" not in html


def test_each_point_is_sized_by_how_many_prompts_it_stands_for(real_info):
    calibration = real_info["calibration"]
    chart = views.reliability_chart(calibration["reliability_before"], calibration["reliability_after"]).to_dict()
    assert chart["layer"][2]["encoding"]["size"]["field"] == "Rows"
