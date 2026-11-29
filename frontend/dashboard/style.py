"""The look of the dashboard: one stylesheet and a few small building blocks every page shares.

Streamlit's theme (colours, radius) lives in .streamlit/config.toml. This module adds what a theme cannot: cards, a hero, risk
badges, and the sign-in layout. Rules kept on purpose:

  * The brand colour is blue. Red, orange, amber and green are RESERVED for risk levels, so a colour always means a level.
  * A level is never shown by colour alone: every badge carries the level's word as well.
  * Anything that comes from the API (names, descriptions) is HTML-escaped before it is placed in a page.
"""

import base64
import html
from functools import lru_cache
from pathlib import Path

import streamlit as st

ASSETS = Path(__file__).resolve().parent / "assets"
LEVELS = ("critical", "high", "medium", "low", "none")
# level -> (label, glyph). The glyph is a second cue besides colour.
LEVEL_LABELS = {"critical": ("Critical", "▲"), "high": ("High", "▲"), "medium": ("Medium", "●"), "low": ("Low", "●"), "none": ("No risk", "✓")}

# The one place the level colours are defined: (background, text). The badge stylesheet and the table cell colours both read it.
LEVEL_COLORS = {
    "critical": ("#FDE7E4", "#8C1D13"), "high": ("#FDEBDD", "#88310F"), "medium": ("#FBF0CC", "#704406"),
    "low": ("#DDF1EE", "#0A554F"), "none": ("#E3F3E5", "#1A5A20"), "neutral": ("#E8ECF4", "#34415C"),
}
# Saturated versions of the same levels, for drawing (bars, chart points). The words and numbers always sit beside them.
LEVEL_ACCENT = {"critical": "#C0392B", "high": "#D9622B", "medium": "#D9A21B", "low": "#2FA39A", "none": "#2E9B4F", "neutral": "#7A869E"}
# A test outcome takes the colour of the level it most resembles. "error" is neutral: it says nothing about the target.
OUTCOME_TONE = {"pass": "none", "fail": "critical", "review": "medium", "error": "neutral"}
OUTCOME_GLYPH = {"pass": "✓", "fail": "✕", "review": "●", "error": "–"}

CSS = """
<style>
:root { --as-ink:#17233B; --as-muted:#5B6B86; --as-border:#DDE3EE; --as-brand:#2A5BD7; --as-navy:#0E1B33; }
[data-testid="stMainBlockContainer"] { max-width: 1180px; padding-top: 2.4rem; padding-bottom: 4rem; }
header[data-testid="stHeader"] { background: transparent; }
h1 { font-weight: 760; letter-spacing: -0.02em; }
h2, h3 { font-weight: 700; letter-spacing: -0.012em; }
[data-testid="stCaptionContainer"] { color: var(--as-muted); }
[data-testid="stSidebar"] [data-testid="stCaptionContainer"] { color: #B8C7E6; }  /* small print on the navy sidebar: 10:1 contrast */
[data-testid="stMarkdownContainer"] h4 { margin-top: 2rem !important; margin-bottom: .2rem !important; font-size: 1.12rem; font-weight: 700; }

/* hero */
.as-hero { background: linear-gradient(135deg, #0E1B33 0%, #1B3A7A 62%, #2A5BD7 100%); color: #fff; border-radius: 20px;
  padding: 2.4rem 2.6rem; margin-bottom: 1.6rem; position: relative; overflow: hidden; }
.as-hero::after { content: ""; position: absolute; right: -70px; top: -90px; width: 300px; height: 300px; border-radius: 50%;
  background: rgba(255,255,255,0.07); }
.as-hero h1 { color: #fff; font-size: 2.35rem; margin: 0 0 .5rem 0; padding: 0; }
.as-hero p { color: #E8EFFE; font-size: 1.12rem; margin: 0 0 .35rem 0; max-width: 46rem; line-height: 1.5; }
.as-hero p + p { color: #B9CCF3; font-size: 1.02rem; }
.as-hero .as-eyebrow { color: #9FBBF5; font-size: .82rem; font-weight: 650; letter-spacing: .09em; text-transform: uppercase; margin-bottom: .6rem; }

/* cards */
.as-card { background: #fff; border: 1px solid var(--as-border); border-radius: 16px; padding: 1.15rem 1.25rem; min-height: 10.5rem;
  box-shadow: 0 1px 2px rgba(15,31,61,.04); }
.as-card h4 { margin: 0 0 .35rem 0 !important; font-size: 1.04rem; color: var(--as-ink); }
.as-card.tall { min-height: 15.5rem; }
.as-card p { margin: 0; color: var(--as-muted); font-size: .94rem; line-height: 1.5; }
.as-card .as-icon { width: 2.4rem; height: 2.4rem; border-radius: 10px; background: #E6EDFD; color: var(--as-brand); display: flex;
  align-items: center; justify-content: center; margin-bottom: .7rem; }
.as-card .as-icon svg { width: 1.3rem; height: 1.3rem; }
.as-card .as-meta { margin-top: .7rem; font-size: .84rem; color: var(--as-muted); }
.as-card .as-meta b { color: var(--as-ink); }
.as-step { display: flex; gap: .8rem; align-items: flex-start; }
.as-step .as-num { flex: 0 0 2rem; height: 2rem; border-radius: 50%; background: var(--as-brand); color: #fff; font-weight: 700;
  display: flex; align-items: center; justify-content: center; font-size: .95rem; }
.as-step b { display: block; color: var(--as-ink); }
.as-step span { color: var(--as-muted); font-size: .92rem; }

/* risk badges: tinted background + dark text of the same hue (contrast above 7:1), always with the level's word */
.as-badge { display: inline-flex; align-items: center; gap: .35rem; font-weight: 650; font-size: .82rem; line-height: 1;
  padding: .3rem .7rem; border-radius: 999px; white-space: nowrap; }
/*BADGE_RULES*/
.as-pill { display: inline-flex; align-items: center; gap: .4rem; font-size: .84rem; font-weight: 600; padding: .28rem .75rem;
  border-radius: 999px; background: rgba(255,255,255,.14); color: #fff; margin-top: .9rem; }
.as-pill .as-dot { width: .55rem; height: .55rem; border-radius: 50%; background: #5FD38D; display: inline-block; }
.as-pill.down .as-dot { background: #FF9C8F; }

/* KPI tiles: the accent colour is decoration; every tile also carries its word */
.as-kpis { display: grid; grid-template-columns: repeat(auto-fit, minmax(125px, 1fr)); gap: .8rem; margin: .6rem 0 1.1rem 0; }
.as-kpi { background: #fff; border: 1px solid var(--as-border); border-top: 4px solid var(--as-border); border-radius: 14px; padding: .75rem 1rem .8rem 1rem; }
.as-kpi span { display: block; color: var(--as-muted); font-size: .82rem; font-weight: 650; letter-spacing: .02em; }
.as-kpi b { display: block; font-size: 1.85rem; line-height: 1.25; color: var(--as-ink); font-weight: 720; }
.as-kpi.total { border-top-color: var(--as-brand); }
.as-kpi.pass { border-top-color: #2E9B4F; }
.as-kpi.fail { border-top-color: #C0392B; }
.as-kpi.review { border-top-color: #C28A0A; }
.as-kpi.error, .as-kpi.neutral { border-top-color: #7A869E; }
.as-kpi.fact { border-top-color: var(--as-brand); }
.as-kpi.fact b { font-size: 1.2rem; line-height: 1.35; padding-top: .25rem; overflow-wrap: anywhere; }  /* text values such as a model name */
.as-kpi small { display: block; color: var(--as-muted); font-size: .78rem; margin-top: .15rem; }

/* one bar per chatbot: how risky its latest scan was */
.as-bars { background: #fff; border: 1px solid var(--as-border); border-radius: 16px; padding: 1rem 1.3rem; margin: .4rem 0 1rem 0; }
.as-bar-row { display: grid; grid-template-columns: minmax(9rem, 14rem) 1fr minmax(8rem, 11rem); gap: 1rem; align-items: center; padding: .5rem 0; }
.as-bar-row + .as-bar-row { border-top: 1px solid #EDF0F6; }
.as-bar-name { font-weight: 650; color: var(--as-ink); }
.as-bar-name small { display: block; font-weight: 500; color: var(--as-muted); font-size: .8rem; }
.as-bar-track { background: #EEF1F7; border-radius: 999px; height: .85rem; overflow: hidden; }
.as-bar-fill { height: 100%; border-radius: 999px; min-width: 0; }
.as-bar-meta { display: flex; gap: .55rem; align-items: center; justify-content: flex-end; color: var(--as-ink); font-weight: 700; }
.as-bar-meta span.as-bar-score { min-width: 2.2rem; text-align: right; }

/* before -> after */
.as-move { display: flex; align-items: center; gap: .9rem; flex-wrap: wrap; margin: .4rem 0 .6rem 0; }
.as-move .as-arrow { color: var(--as-muted); font-size: 1.3rem; }
.as-move .as-point { display: flex; align-items: center; gap: .5rem; font-weight: 700; color: var(--as-ink); }
.as-move .as-point small { color: var(--as-muted); font-weight: 500; }

/* the result card at the top of a scan */
.as-result { display: flex; gap: 1.8rem; align-items: center; flex-wrap: wrap; background: #fff; border: 1px solid var(--as-border);
  border-radius: 18px; padding: 1.3rem 1.7rem; margin: .4rem 0 1rem 0; box-shadow: 0 1px 2px rgba(15,31,61,.04); }
.as-result .as-score b { font-size: 3rem; line-height: 1; color: var(--as-ink); font-weight: 760; }
.as-result .as-score span { color: var(--as-muted); font-size: 1.05rem; margin-left: .3rem; }
.as-result .as-badge.big { font-size: 1.05rem; padding: .5rem 1.05rem; margin-bottom: .55rem; }
.as-result .as-result-title { font-size: 1.2rem; font-weight: 700; color: var(--as-ink); }
.as-result .as-result-sub { color: var(--as-muted); font-size: .92rem; margin: .15rem 0 .6rem 0; }
.as-chips { display: flex; gap: .4rem; flex-wrap: wrap; }

/* the sign-in page: brand panel on the left, the form on the right */
div[data-testid="stColumn"]:has(.as-brand-panel) { background: linear-gradient(160deg, #0E1B33 0%, #1B3A7A 70%, #2A5BD7 100%);
  border-radius: 22px; padding: 2.6rem 2.4rem; min-height: 34rem; }
.as-brand-panel img { height: 2.4rem; margin-bottom: 3.2rem; }
.as-brand-panel h2 { color: #fff; font-size: 2rem; line-height: 1.18; margin: 0 0 .8rem 0; padding: 0; }
.as-brand-panel p { color: #D5E1FA; font-size: 1.02rem; line-height: 1.5; margin: 0 0 1.4rem 0; }
.as-brand-panel ul { list-style: none; padding: 0; margin: 0; }
.as-brand-panel li { color: #E8EFFE; margin: 0 0 .75rem 0; padding-left: 1.6rem; position: relative; font-size: .97rem; }
.as-brand-panel li::before { content: "✓"; position: absolute; left: 0; color: #7FA6FF; font-weight: 800; }
.as-signin-card { padding-top: 5rem; }
.as-hide-sidebar [data-testid="stSidebar"], .as-hide-sidebar [data-testid="stSidebarCollapsedControl"] { display: none; }
</style>
"""
CSS = CSS.replace("</style>", "\n".join(f".as-bar-fill.{name} {{ background: {colour}; }}" for name, colour in LEVEL_ACCENT.items()) + "\n</style>")
CSS = CSS.replace("/*BADGE_RULES*/", "\n".join(f".as-badge.{name} {{ background: {bg}; color: {fg}; }}" for name, (bg, fg) in LEVEL_COLORS.items()))


def chrome() -> None:
    """Add the shared stylesheet and the logo. Call once per page, after set_page_config and the login check."""
    st.markdown(CSS, unsafe_allow_html=True)
    try:
        st.logo(str(ASSETS / "logo.svg"), icon_image=str(ASSETS / "icon.svg"), size="large")
    except Exception:  # an older Streamlit without st.logo, or a missing file: the page still works
        pass


def signed_out_chrome() -> None:
    """The look for pages a visitor sees before (or instead of) the dashboard: the stylesheet, no menu and no logo in the sidebar."""
    st.markdown(CSS, unsafe_allow_html=True)
    hide_sidebar()


@lru_cache
def _logo_data_uri() -> str:
    return "data:image/svg+xml;base64," + base64.b64encode((ASSETS / "logo.svg").read_bytes()).decode()


def brand_panel() -> str:
    """The left half of the sign-in page. Plain, fixed text: nothing here comes from a user or from the API."""
    return (
        f'<div class="as-brand-panel"><img src="{_logo_data_uri()}" alt="AgentShield">'
        "<h2>Test your chatbot's defences before an attacker does.</h2>"
        "<p>AgentShield sends a chatbot a fixed set of tricky questions and shows you exactly what it obeys, leaks or wrongly refuses.</p>"
        "<ul><li>21 tests across injections, jailbreaks, secrets and unsafe requests</li>"
        "<li>A transparent risk score and plain advice on what to fix first</li>"
        "<li>Compare scans over time and between chatbots</li></ul></div>"
    )


def hide_sidebar() -> None:
    """For the sign-in page: a visitor who is not signed in has no menu to show."""
    st.markdown("<style>[data-testid=\"stSidebar\"], [data-testid=\"stSidebarCollapsedControl\"] { display: none; }</style>", unsafe_allow_html=True)


def level_badge(level: str | None, label: str | None = None) -> str:
    """A risk badge as HTML. An unknown level is shown as a neutral badge rather than guessed."""
    key = (level or "").lower()
    if key not in LEVEL_LABELS:
        return f'<span class="as-badge neutral">{html.escape(label or (level or "Unknown").title())}</span>'
    word, glyph = LEVEL_LABELS[key]
    return f'<span class="as-badge {key}">{glyph} {html.escape(label or word)}</span>'


def outcome_badge(outcome: str | None) -> str:
    """A test outcome (pass / fail / review / error) as a badge: tinted colour, a glyph and the word."""
    key = (outcome or "").lower()
    if key not in OUTCOME_TONE:
        return f'<span class="as-badge neutral">{html.escape(str(outcome or "Unknown")).title()}</span>'
    return f'<span class="as-badge {OUTCOME_TONE[key]}">{OUTCOME_GLYPH[key]} {key.capitalize()}</span>'


def cell_css(tone: str) -> str:
    """The same colours as the badges, as inline CSS for a table cell (pandas Styler). An unknown tone gets no colour."""
    if tone not in LEVEL_COLORS:
        return ""
    background, text = LEVEL_COLORS[tone]
    return f"background-color: {background}; color: {text}; font-weight: 600"


def kpi_row(items: list[tuple]) -> str:
    """A row of number tiles. Each item is (kind, label, value) or (kind, label, value, note): kind picks the accent (total, pass, fail,
    review, error, neutral; "fact" for a text value such as a name, shown smaller so it is never cut off), and the note is a small line under the value."""
    tiles = []
    for kind, label, value, *rest in items:
        note = f"<small>{html.escape(str(rest[0]))}</small>" if rest and rest[0] else ""
        tiles.append(f'<div class="as-kpi {html.escape(kind)}"><span>{html.escape(label)}</span><b>{html.escape(str(value))}</b>{note}</div>')
    return f'<div class="as-kpis">{"".join(tiles)}</div>'


def result_card(level: str, points: int, title: str, subtitle: str, by_level: dict[str, int] | None = None, not_verified: int = 0) -> str:
    """The headline of one scan: its worst risk as a big badge and a score out of 100, the application and time, and the findings per level."""
    word = "No risk found" if (level or "").lower() == "none" else None
    counts = by_level or {}
    chips = "".join(level_badge(name, f"{counts[name]} {name}") for name in ("critical", "high", "medium", "low") if counts.get(name))  # worst first, whatever order the API sent
    if not_verified:
        chips += level_badge("neutral", f"{not_verified} not verified")
    big = level_badge(level, word).replace('class="as-badge ', 'class="as-badge big ', 1)
    return (f'<div class="as-result"><div class="as-score">{big}<br><b>{int(points)}</b><span>/ 100</span></div>'
            f'<div><div class="as-result-title">{html.escape(title)}</div><div class="as-result-sub">{html.escape(subtitle)}</div>'
            f'<div class="as-chips">{chips}</div></div></div>')


def compare_bars(rows: list[dict]) -> str:
    """One bar per chatbot. Each row needs name, level, points; optional detail (a short line under the name). The bar is a length, the badge and the number carry the meaning."""
    out = []
    for row in rows:
        points = max(0, min(100, int(row["points"])))
        width = 0 if points == 0 else max(points, 2)  # a tiny score still shows a sliver
        detail = f"<small>{html.escape(row['detail'])}</small>" if row.get("detail") else ""
        level = row["level"] if row["level"] in LEVEL_ACCENT else "neutral"
        out.append(
            f'<div class="as-bar-row"><div class="as-bar-name">{html.escape(row["name"])}{detail}</div>'
            f'<div class="as-bar-track"><div class="as-bar-fill {level}" style="width: {width}%"></div></div>'
            f'<div class="as-bar-meta">{level_badge(row["level"])}<span class="as-bar-score">{points}</span></div></div>'
        )
    return '<div class="as-bars">' + "".join(out) + "</div>"


def risk_move(before_level: str, before_points: int, after_level: str, after_points: int, before_name: str = "Before", after_name: str = "After") -> str:
    """The worst risk of two scans side by side: a badge and score, an arrow, a badge and score."""
    def point(name: str, level: str, points: int) -> str:
        return f'<div class="as-point"><small>{html.escape(name)}</small>{level_badge(level)}<span>{int(points)} / 100</span></div>'
    return f'<div class="as-move">{point(before_name, before_level, before_points)}<span class="as-arrow">→</span>{point(after_name, after_level, after_points)}</div>'


def hero(title: str, tagline: str, detail: str = "", eyebrow: str = "", pill: str = "") -> None:
    parts = [f'<div class="as-eyebrow">{html.escape(eyebrow)}</div>' if eyebrow else "", f"<h1>{html.escape(title)}</h1>",
             f"<p>{html.escape(tagline)}</p>", f"<p>{html.escape(detail)}</p>" if detail else "", pill]
    st.markdown('<div class="as-hero">' + "".join(parts) + "</div>", unsafe_allow_html=True)


def status_pill(ok: bool, text: str) -> str:
    return f'<span class="as-pill {"" if ok else "down"}"><span class="as-dot"></span>{html.escape(text)}</span>'


ICONS = {  # small line icons (24x24, drawn with the text colour), so no emoji and no external files
    "scan": '<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><circle cx="12" cy="12" r="9"/><circle cx="12" cy="12" r="4.5"/><circle cx="12" cy="12" r=".8" fill="currentColor"/></svg>',
    "score": '<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><path d="M4 19V10"/><path d="M10 19V5"/><path d="M16 19v-7"/><path d="M21 19H3"/></svg>',
    "track": '<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><path d="M3 17l5-5 4 4 8-9"/><path d="M15 7h5v5"/></svg>',
    "shield": '<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><path d="M12 3l7 3v5c0 5-3 8-7 10-4-2-7-5-7-10V6z"/><path d="M9 12l2 2 4-4"/></svg>',
}


def card(title: str, body: str, icon: str = "", meta: str = "", tall: bool = False) -> str:
    """One card as HTML. `icon` is the name of an entry in ICONS. `meta` may contain trusted HTML (such as a badge); title and body are escaped."""
    return (f'<div class="as-card{" tall" if tall else ""}">{f"<span class=as-icon>{ICONS[icon]}</span>" if icon else ""}<h4>{html.escape(title)}</h4>'
            f'<p>{html.escape(body)}</p>{f"<div class=as-meta>{meta}</div>" if meta else ""}</div>')


def step(number: int, title: str, text: str) -> str:
    return (f'<div class="as-step"><div class="as-num">{number}</div><div><b>{html.escape(title)}</b>'
            f"<span>{html.escape(text)}</span></div></div>")
