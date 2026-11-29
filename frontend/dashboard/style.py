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
.as-badge.critical { background: #FDE7E4; color: #8C1D13; }
.as-badge.high     { background: #FDEBDD; color: #88310F; }
.as-badge.medium   { background: #FBF0CC; color: #704406; }
.as-badge.low      { background: #DDF1EE; color: #0A554F; }
.as-badge.none     { background: #E3F3E5; color: #1A5A20; }
.as-badge.neutral  { background: #E8ECF4; color: #34415C; }
.as-pill { display: inline-flex; align-items: center; gap: .4rem; font-size: .84rem; font-weight: 600; padding: .28rem .75rem;
  border-radius: 999px; background: rgba(255,255,255,.14); color: #fff; margin-top: .9rem; }
.as-pill .as-dot { width: .55rem; height: .55rem; border-radius: 50%; background: #5FD38D; display: inline-block; }
.as-pill.down .as-dot { background: #FF9C8F; }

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
