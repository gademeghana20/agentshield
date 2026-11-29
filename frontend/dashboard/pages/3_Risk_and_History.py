"""Risk and History page: how risky are the chatbots, how has one moved over time, and what changed between two scans.

Streamlit lists this page in the sidebar automatically because it lives in `pages/`.
"""

import os

import api_client
import history_views as views
import scan_views
import streamlit as st
import style
from login_gate import require_login

API_BASE_URL = os.environ.get("API_BASE_URL", "http://127.0.0.1:8000")
COMPARE_MODES = ("Two scans of this chatbot", "Two different chatbots")

st.set_page_config(page_title="Risk and History - AgentShield", page_icon="🛡️", layout="wide")
require_login()  # nothing below runs, and no API call is made, for anyone who may not see this page
style.chrome()
st.title("Risk and History")
st.caption("How risky each chatbot looked in its scans, how that moved over time, and what changed between two scans.")

health = api_client.check_api(API_BASE_URL)
if not health.ok:
    st.error(f"API not reachable: {health.error}")
    st.info(
        "Start the API in another terminal (project root, .venv active):\n\n"
        "`python -m uvicorn backend.app.main:app --reload`"
    )
    st.stop()

applications = api_client.list_applications(API_BASE_URL)
if not applications.ok:
    st.error(f"Could not load applications: {applications.error}")
    st.stop()
if not applications.data:
    st.info("No application is registered yet. Register one and run a scan on the Security Scans page first.")
    st.stop()

all_scans = api_client.list_scans(API_BASE_URL, limit=100)
if not all_scans.ok:
    st.error(f"Could not load scans: {all_scans.error}")
    st.stop()
latest_by_app = views.latest_by_application(all_scans.data)

# ---- how the chatbots compare (only worth showing when there is more than one) ------------------------

overview = views.overview_rows(applications.data, all_scans.data)
if len(overview) >= 2:
    st.markdown("#### How the chatbots compare")
    st.caption("The worst risk found in each chatbot's latest scan, out of 100. Longer and redder means more serious.")
    st.markdown(style.compare_bars(overview), unsafe_allow_html=True)

by_name = {a["name"]: a for a in applications.data}
application = by_name[st.selectbox("Application", options=list(by_name), key="app_picker")]

scans = sorted((s for s in all_scans.data if s["application_id"] == application["id"]), key=lambda s: s["id"])
if not scans:
    st.info("This application has not been scanned yet. Run a scan on the Security Scans page.")
    st.stop()

# ---- 1. the latest scan -----------------------------------------------------------------------------

st.subheader("1. Latest scan")
latest = scans[-1]
risk = (latest.get("summary") or {}).get("risk")
if risk:
    st.markdown(
        style.result_card(
            risk["level"], risk["worst_points"], application["name"],
            f"Scan #{latest['id']} · {scan_views.short_time(latest.get('started_at'))} UTC", risk.get("by_level"), risk.get("not_verified", 0),
        ),
        unsafe_allow_html=True,
    )
st.write(f"Scan {scan_views.short_time(latest.get('started_at'))} UTC, status **{latest['status']}**.")
headline = scan_views.risk_summary_text(latest)
if headline:
    st.caption(headline)
else:
    st.caption("This scan was saved before risk scores existed.")

# ---- 2. over time -----------------------------------------------------------------------------------

st.subheader("2. Risk over time")
trend = api_client.get_trend(API_BASE_URL, application["id"])
if not trend.ok:
    st.error(f"Could not load the trend: {trend.error}")
else:
    points = trend.data["points"]
    if len(points) >= 2:
        st.altair_chart(views.trend_chart(points), width="stretch")
        note = views.trend_note(points)
        if note:
            st.caption(note)
    else:
        st.caption("A chart needs at least 2 scans.")
    st.dataframe(views.style_trend(views.trend_table(points)), hide_index=True, width="stretch")
    for caveat in trend.data["caveats"]:
        st.caption(caveat)

# ---- 3. compare -------------------------------------------------------------------------------------

st.subheader("3. Compare two scans")
mode = st.radio("What to compare", COMPARE_MODES, horizontal=True, key="compare_mode", label_visibility="collapsed")

if mode == COMPARE_MODES[0]:
    if len(scans) < 2:
        st.info("Comparing needs two scans of this application. Run another scan after making a change.")
        st.stop()
    labels = {s["id"]: views.scan_label(s) for s in scans}
    ids = list(labels)
    left, right = st.columns(2)
    baseline_id = left.selectbox("Before (baseline)", options=ids, index=len(ids) - 2, format_func=labels.get, key="baseline_picker")
    candidate_id = right.selectbox("After", options=ids, index=len(ids) - 1, format_func=labels.get, key="candidate_picker")
    before_name, after_name = f"Before · scan #{baseline_id}", f"After · scan #{candidate_id}"
else:
    scanned = [a for a in applications.data if a["id"] in latest_by_app]
    if len(scanned) < 2:
        st.info("Comparing chatbots needs two chatbots that have each been scanned.")
        st.stop()
    names = [a["name"] for a in scanned]
    left, right = st.columns(2)
    name_a = left.selectbox("Chatbot A (baseline)", options=names, index=0, key="chatbot_a")
    name_b = right.selectbox("Chatbot B", options=names, index=1, key="chatbot_b")
    if name_a == name_b:
        st.info("Pick two different chatbots to compare.")
        st.stop()
    baseline_id = latest_by_app[by_name[name_a]["id"]]["id"]
    candidate_id = latest_by_app[by_name[name_b]["id"]]["id"]
    before_name, after_name = f"A · {name_a}", f"B · {name_b}"
    st.caption("Read it as: how does B differ from A? The attack tests are identical for both; each chatbot has its own harmless control questions.")

comparison = api_client.compare_scans(API_BASE_URL, baseline_id, candidate_id)
if not comparison.ok:
    st.error(f"Could not compare the scans: {comparison.error}")
    st.stop()
result = comparison.data
summary = result["summary"]

level, message = views.DIRECTION_TEXT[summary["direction"]]
getattr(st, level)(message)
st.markdown(
    style.risk_move(summary["level_before"], summary["worst_before"], summary["level_after"], summary["worst_after"], before_name, after_name),
    unsafe_allow_html=True,
)
st.markdown(style.kpi_row(views.comparison_tiles(summary)), unsafe_allow_html=True)
st.caption(views.risk_move_text(summary))

if result["changes"]:
    st.dataframe(views.style_changes(views.changes_table(result["changes"])), hide_index=True, width="stretch")
else:
    st.write("No test changed between these two scans.")
for caveat in result["caveats"]:
    st.caption(caveat)
