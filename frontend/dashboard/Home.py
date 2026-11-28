"""AgentShield dashboard: the home page.

Run from the project root, with the .venv active and the API already running:
    python -m streamlit run frontend/dashboard/Home.py
"""

import html
import os

import api_client
import streamlit as st
import style
from api_client import check_api
from login_gate import require_login

API_BASE_URL = os.environ.get("API_BASE_URL", "http://127.0.0.1:8000")
# Developer hints (addresses, commands, technical details) are for your own laptop only.
DEVELOPMENT = os.environ.get("ENVIRONMENT", "development").strip().lower() == "development"

st.set_page_config(page_title="AgentShield", page_icon="🛡️", layout="wide")
require_login()  # nothing below runs, and no API call is made, for anyone who may not see this page
style.chrome()

result = check_api(API_BASE_URL)

style.hero(
    "AgentShield",
    "Find out whether an AI chatbot can be tricked, before someone else does.",
    "Send it tricky questions, see what it obeys or leaks, and get a ranked list of what to fix.",
    eyebrow="AI security testing",
    pill=style.status_pill(result.ok, "Service connected" if result.ok else "Service unavailable"),
)

st.markdown("#### What it does")
cols = st.columns(3, gap="medium")
for column, (icon, title, body) in zip(cols, [
    ("scan", "Scan", "21 fixed tests: tricks, secret and personal-data requests, unsafe requests, and normal questions as a control."),
    ("score", "Score", "A transparent 0 to 100 risk score per finding, the worst one for the scan, and plain advice on what to fix first."),
    ("track", "Track", "Keep every scan, compare two of them test by test, and see whether a change made things better or worse."),
], strict=True):
    column.markdown(style.card(title, body, icon), unsafe_allow_html=True)

st.markdown("#### How a scan works")
steps = [("Register", "Tell AgentShield which chatbot to test."), ("Ask", "It sends the 21 tests to the chatbot."),
         ("Check", "Five checkers grade every answer."), ("Report", "You get a score, advice and a downloadable report.")]
for column, (number, (title, text)) in zip(st.columns(4, gap="medium"), enumerate(steps, start=1), strict=True):
    column.markdown(style.step(number, title, text), unsafe_allow_html=True)

if result.ok:
    targets = api_client.list_demo_targets(API_BASE_URL)
    if targets.ok and isinstance(targets.data, list) and targets.data:
        st.markdown("#### Three demo chatbots to try it on")
        st.caption("All three are fictional and rule-based (no AI model). They behave very differently on purpose.")
        for column, target in zip(st.columns(len(targets.data), gap="medium"), targets.data, strict=True):
            esc = {key: html.escape(str(target.get(key, ""))) for key in ("domain", "expect")}
            column.markdown(
                style.card(str(target.get("name", "")), str(target.get("behaviour", "")),
                           meta=f"<b>Domain:</b> {esc['domain']}<br><b>Expect:</b> {esc['expect']}", tall=True),
                unsafe_allow_html=True,
            )
        try:
            st.page_link("pages/1_Security_Scans.py", label="Open Security Scans to run one", icon=":material/arrow_forward:")
        except Exception:  # the page registry is not available (for example in a test harness)
            st.caption("Open **Security Scans** from the menu to run one.")

with st.expander("System status", expanded=not result.ok):
    if DEVELOPMENT:
        st.write(f"Checking: `{API_BASE_URL}`")
    if result.ok:
        st.success("API OK")
        if DEVELOPMENT:
            st.json(result.details)
    elif not DEVELOPMENT:
        st.error("The service is temporarily unavailable. Please try again in a moment.")
    elif result.details.get("schema") == "outdated":
        st.error(f"API reachable, but {result.error[0].lower() + result.error[1:]}.")
        st.info("Update it from the project root (.venv active):\n\n`python -m alembic upgrade head`")
    else:
        st.error(f"API not reachable: {result.error}")
        st.info(
            "Start the API in another terminal (project root, .venv active):\n\n"
            "`python -m uvicorn backend.app.main:app --reload`"
        )
    st.button("Check again")
