"""The shared look: badges, cards, escaping, the theme file and the assets. Contrast is computed, not eyeballed."""

import re
import tomllib
import xml.etree.ElementTree as ET
from pathlib import Path

import pytest

import style

ROOT = Path(__file__).resolve().parents[2]
THEME = tomllib.loads((ROOT / ".streamlit" / "config.toml").read_text(encoding="utf-8"))


def luminance(hex_colour: str) -> float:
    channels = [int(hex_colour[i:i + 2], 16) / 255 for i in (1, 3, 5)]
    linear = [c / 12.92 if c <= 0.03928 else ((c + 0.055) / 1.055) ** 2.4 for c in channels]
    return 0.2126 * linear[0] + 0.7152 * linear[1] + 0.0722 * linear[2]


def contrast(a: str, b: str) -> float:
    high, low = sorted((luminance(a), luminance(b)), reverse=True)
    return (high + 0.05) / (low + 0.05)


# ---- risk badges ----------------------------------------------------------------------------------------------

@pytest.mark.parametrize("level, word", [("critical", "Critical"), ("high", "High"), ("medium", "Medium"), ("low", "Low"), ("none", "No risk")])
def test_every_level_has_a_badge_with_its_word_not_only_a_colour(level, word):
    badge = style.level_badge(level)
    assert f'class="as-badge {level}"' in badge and word in badge


def test_a_level_is_matched_case_insensitively_and_an_unknown_one_is_neutral_not_guessed():
    assert "as-badge critical" in style.level_badge("CRITICAL")
    for unknown in ("severe", "", None, "wat"):
        assert "as-badge neutral" in style.level_badge(unknown)


def test_a_custom_label_is_escaped():
    badge = style.level_badge("low", "<b>x</b>")
    assert "&lt;b&gt;" in badge and "<b>" not in badge


def test_the_levels_have_distinct_glyphs_for_the_serious_end_and_a_tick_for_no_risk():
    assert style.LEVEL_LABELS["critical"][1] != style.LEVEL_LABELS["low"][1]
    assert style.LEVEL_LABELS["none"][1] == "✓"


@pytest.mark.parametrize("level", ["critical", "high", "medium", "low", "none", "neutral"])
def test_badge_text_is_readable_on_its_own_background(level):
    """The stylesheet claims a contrast above 7:1. WCAG AA needs 4.5:1 and AAA 7:1."""
    rule = re.search(r"\.as-badge\." + level + r"\s*\{\s*background:\s*(#[0-9A-Fa-f]{6});\s*color:\s*(#[0-9A-Fa-f]{6});", style.CSS)
    assert rule, level
    assert contrast(rule.group(1), rule.group(2)) >= 7.0, (level, contrast(rule.group(1), rule.group(2)))


def test_the_brand_blue_is_not_one_of_the_reserved_risk_colours():
    badge_rules = " ".join(re.findall(r"\.as-badge\.(?:critical|high|medium|low|none)[^}]*\}", style.CSS))
    reserved = {c.lower() for c in re.findall(r"#[0-9A-Fa-f]{6}", badge_rules)}
    assert THEME["theme"]["primaryColor"].lower() not in reserved


# ---- cards, steps, hero ----------------------------------------------------------------------------------------------

def test_a_card_escapes_everything_that_could_come_from_outside():
    nasty = "<script>alert(1)</script><img src=x onerror=alert(2)>"
    markup = style.card(nasty, nasty, "scan", meta="")
    assert "<script>" not in markup and "<img" not in markup and "&lt;script&gt;" in markup


def test_a_card_icon_must_be_a_known_one():
    assert style.card("t", "b", "scan").count("<svg") == 1
    with pytest.raises(KeyError):
        style.card("t", "b", "does-not-exist")
    assert "<svg" not in style.card("t", "b")


def test_every_icon_is_a_small_self_contained_svg():
    for name, svg in style.ICONS.items():
        ET.fromstring(svg)  # well-formed
        assert svg.startswith("<svg") and "currentColor" in svg, name
        assert "http" not in svg and "<script" not in svg, name


def test_a_step_and_a_status_pill_escape_their_text():
    assert "&lt;i&gt;" in style.step(1, "<i>t</i>", "<i>x</i>")
    down = style.status_pill(False, "<b>down</b>")
    assert "as-pill down" in down and "&lt;b&gt;" in down
    assert "down" not in style.status_pill(True, "ok")


def test_the_brand_panel_is_fixed_text_with_the_logo_inline():
    panel = style.brand_panel()
    assert panel.count("<img") == 1 and "data:image/svg+xml;base64," in panel
    assert "AUTH_" not in panel and "client_secret" not in panel.lower()


# ---- the theme file and the assets ----------------------------------------------------------------------------------------

def test_the_theme_file_is_valid_and_hides_the_developer_toolbar():
    assert THEME["client"]["toolbarMode"] == "minimal"
    for key in ("primaryColor", "backgroundColor", "secondaryBackgroundColor", "textColor"):
        assert re.fullmatch(r"#[0-9A-Fa-f]{6}", THEME["theme"][key]), key
    assert "backgroundColor" in THEME["theme"]["sidebar"]
    assert "auth" not in THEME  # sign-in secrets never live in the committed theme file


def test_the_theme_text_is_readable_on_its_background():
    theme = THEME["theme"]
    assert contrast(theme["textColor"], theme["backgroundColor"]) >= 7
    assert contrast(theme["sidebar"]["textColor"], theme["sidebar"]["backgroundColor"]) >= 7
    assert contrast("#FFFFFF", theme["primaryColor"]) >= 4.5  # white text on the brand-blue buttons


@pytest.mark.parametrize("name", ["logo.svg", "icon.svg"])
def test_the_logo_files_are_valid_svg_with_an_accessible_name(name):
    root = ET.fromstring((style.ASSETS / name).read_text(encoding="utf-8"))
    assert root.tag.endswith("svg") and root.attrib.get("aria-label") == "AgentShield"


def test_the_stylesheet_is_one_balanced_style_block_with_no_external_resources():
    assert style.CSS.strip().startswith("<style>") and style.CSS.strip().endswith("</style>")
    assert style.CSS.count("{") == style.CSS.count("}")
    assert "http://" not in style.CSS and "https://" not in style.CSS and "@import" not in style.CSS  # nothing is fetched from elsewhere


def test_small_print_in_the_sidebar_is_readable_on_the_navy_background():
    rule = re.search(r'\[data-testid="stSidebar"\] \[data-testid="stCaptionContainer"\]\s*\{\s*color:\s*(#[0-9A-Fa-f]{6})', style.CSS)
    assert rule, "the sidebar caption colour is not set"
    assert contrast(rule.group(1), THEME["theme"]["sidebar"]["backgroundColor"]) >= 7.0


def test_the_result_card_lists_findings_worst_first_whatever_order_they_arrive_in():
    card = style.result_card("critical", 80, "T", "S", {"none": 1, "low": 2, "medium": 3, "high": 4, "critical": 5})
    positions = [card.index(f"{count} {name}") for count, name in ((5, "critical"), (4, "high"), (3, "medium"), (2, "low"))]
    assert positions == sorted(positions)
    assert "1 none" not in card  # clean tests are not "findings"
    assert "0 " not in style.result_card("low", 10, "T", "S", {"low": 1, "high": 0})  # a level with no findings is left out


def test_the_result_card_escapes_its_title_and_subtitle_and_clamps_nothing_it_was_not_given():
    card = style.result_card("low", 10, "<b>x</b>", "<i>y</i>", None)
    assert "&lt;b&gt;" in card and "&lt;i&gt;" in card and "<b>x" not in card
    assert "as-chips\"></div>" in card  # no findings and none unverified: an empty chip row, not a crash
