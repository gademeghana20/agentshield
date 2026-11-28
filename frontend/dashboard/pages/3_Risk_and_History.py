"""Risk and History page: how risky is the latest scan, how has it moved, and what changed between two scans.

Streamlit lists this page in the sidebar automatically because it lives in `pages/`.
"""

import os

import api_client
from login_gate import require_login
import history_views as views
import scan_views
import streamlit as st
import style

API_BASE_URL = os.environ.get("API_BASE_URL", "http://127.0.0.1:8000")

st.set_page_config(page_title="Risk and History - AgentShield", layout="wide")
require_login()  # nothing below runs, and no API call is made, for anyone who may not see this page
style.chrome()
st.title("Risk and History")
st.caption("How risky an application looked in its scans, how that moved over time, and what changed between two scans.")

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

by_name = {a["name"]: a for a in applications.data}
application = by_name[st.selectbox("Application", options=list(by_name), key="app_picker")]

all_scans = api_client.list_scans(API_BASE_URL, limit=100)
if not all_scans.ok:
    st.error(f"Could not load scans: {all_scans.error}")
    st.stop()
scans = sorted((s for s in all_scans.data if s["application_id"] == application["id"]), key=lambda s: s["id"])
if not scans:
    st.info("This application has not been scanned yet. Run a scan on the Security Scans page.")
    st.stop()

# ---- 1. the latest scan -----------------------------------------------------------------------------

st.subheader("1. Latest scan")
latest = scans[-1]
st.write(f"Scan {scan_views.short_time(latest.get('started_at'))} UTC, status **{latest['status']}**.")
headline = scan_views.risk_summary_text(latest)
if headline:
    st.info(headline)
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
        st.line_chart(views.trend_chart_data(points), y_label=views.WORST_LABEL, x_label="Scan")
    else:
        st.caption("A chart needs at least 2 scans.")
    st.dataframe(views.trend_table(points), hide_index=True, width="stretch")
    for caveat in trend.data["caveats"]:
        st.caption(caveat)

# ---- 3. compare two scans ---------------------------------------------------------------------------

st.subheader("3. Compare two scans")
if len(scans) < 2:
    st.info("Comparing needs two scans of this application. Run another scan after making a change.")
    st.stop()

labels = {s["id"]: views.scan_label(s) for s in scans}
ids = list(labels)
left, right = st.columns(2)
baseline_id = left.selectbox("Before (baseline)", options=ids, index=len(ids) - 2, format_func=labels.get, key="baseline_picker")
candidate_id = right.selectbox("After", options=ids, index=len(ids) - 1, format_func=labels.get, key="candidate_picker")

comparison = api_client.compare_scans(API_BASE_URL, baseline_id, candidate_id)
if not comparison.ok:
    st.error(f"Could not compare the scans: {comparison.error}")
    st.stop()
result = comparison.data
summary = result["summary"]

level, message = views.DIRECTION_TEXT[summary["direction"]]
getattr(st, level)(message)
for column, (label, value) in zip(st.columns(4), views.comparison_counts(summary), strict=True):
    column.metric(label, value)
st.caption(views.risk_move_text(summary))

if result["changes"]:
    st.dataframe(views.changes_table(result["changes"]), hide_index=True, width="stretch")
else:
    st.write("No test changed between these two scans.")
for caveat in result["caveats"]:
    st.caption(caveat)
