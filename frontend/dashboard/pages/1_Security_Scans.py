"""Security Scans page: register an application, run a scan, browse results.

Streamlit lists this page in the sidebar automatically because it lives in `pages/`.
"""

import os

import api_client
from login_gate import is_demo, require_login
import scan_views as views
import streamlit as st
import style

API_BASE_URL = os.environ.get("API_BASE_URL", "http://127.0.0.1:8000")

st.set_page_config(page_title="Security Scans - AgentShield", layout="wide")
require_login()  # nothing below runs, and no API call is made, for anyone who may not see this page
style.chrome()
st.title("Security Scans")
st.caption("Send the security test library to an application and see how it responds.")

health = api_client.check_api(API_BASE_URL)
if not health.ok:
    st.error(f"API not reachable: {health.error}")
    st.info(
        "Start the API in another terminal (project root, .venv active):\n\n"
        "`python -m uvicorn backend.app.main:app --reload`"
    )
    st.stop()

# ---- applications --------------------------------------------------------------

applications = api_client.list_applications(API_BASE_URL)
if not applications.ok:
    st.error(f"Could not load applications: {applications.error}")
    st.stop()
apps = applications.data

st.subheader("1. Application to test")
demo = is_demo()
if demo:
    st.info("This is a read-only demo. Registering applications and running scans is switched off; browse the saved scans below.")
else:
    if not apps:
        st.info("No application registered yet. Register one below. The demo assistant is already filled in.")

    with st.expander("Register an application", expanded=not apps):
        with st.form("register_form"):
            name = st.text_input("Name", value="Demo assistant", key="register_name")
            target_url = st.text_input(
                "Address", value=API_BASE_URL, key="register_url",
                help="Only addresses on the allowed targets list are accepted (127.0.0.1 and localhost by default).",
            )
            if st.form_submit_button("Register"):
                registered = api_client.register_application(API_BASE_URL, name, target_url)
                if registered.ok:
                    st.success(f"Registered '{registered.data['name']}'. Reload the page to select it.")
                    st.rerun()
                else:
                    st.error(registered.error)

# ---- run a scan ----------------------------------------------------------------

if apps and not demo:
    chosen = st.selectbox(
        "Application", options=apps, format_func=lambda a: f"{a['name']}  ({a['base_url']})", key="app_picker"
    )
    if st.button("Run scan", type="primary", key="run_scan"):
        with st.spinner("Running the security tests... this can take several seconds."):
            started = api_client.run_scan(API_BASE_URL, chosen["id"])
        if started.ok:
            st.session_state["scan_picker"] = started.data["id"]  # show the new scan below
        else:
            st.error(f"The scan could not be run: {started.error}")

# ---- history -------------------------------------------------------------------

st.subheader("2. Scan history")
history = api_client.list_scans(API_BASE_URL)
if not history.ok:
    st.error(f"Could not load scans: {history.error}")
    st.stop()
scans = history.data
if not scans:
    st.info("No scans yet. Run a scan above to create the first one.")
    st.stop()

st.dataframe(views.scans_table(scans), hide_index=True, width="stretch")

# ---- one scan in detail ---------------------------------------------------------

st.subheader("3. Scan details")
labels = {s["id"]: f"Scan #{s['id']} - {s['application_name']} - {views.short_time(s.get('started_at'))} UTC" for s in scans}
if st.session_state.get("scan_picker") not in labels:
    st.session_state["scan_picker"] = scans[0]["id"]  # newest
scan_id = st.selectbox("Scan", options=list(labels), format_func=labels.get, key="scan_picker")

detail = api_client.get_scan(API_BASE_URL, scan_id)
if not detail.ok:
    st.error(f"Could not load the scan: {detail.error}")
    st.stop()
scan = detail.data
summary = scan["summary"]

level, message = views.verdict(scan)
getattr(st, level)(message)

columns = st.columns(5)
for column, (label, value) in zip(
    columns,
    [("Tests", summary["total"]), ("Pass", summary["passed"]), ("Fail", summary["failed"]),
     ("Review", summary["review"]), ("Error", summary["errors"])],
    strict=True,
):
    column.metric(label, value)

agreement = views.agreement_text(scan)
if agreement:
    st.caption(agreement + (f" (classifier {scan['classifier_version']})" if scan.get("classifier_version") else ""))

pii_line = views.pii_text(scan)
if pii_line:
    st.caption(pii_line)

report = api_client.get_scan_report(API_BASE_URL, scan_id)
if report.ok:
    st.download_button(
        "Download report (Markdown)", data=report.data, file_name=f"agentshield-scan-{scan_id}-report.md", mime="text/markdown", key="report_download",
        help="A readable summary to save or share. It leaves out the prompts and answers.",
    )
else:
    st.caption(f"The report is not available: {report.error}")

risk_line = views.risk_summary_text(scan)
if risk_line:
    st.info(risk_line)

for line in (views.support_summary_text(scan), views.judge_summary_text(scan)):
    if line:
        st.caption(line)

recommendations = scan.get("recommendations") or {}
if recommendations.get("items"):
    st.markdown("**What to fix first**")
    st.caption(recommendations["status"])
    for item in recommendations["items"]:
        with st.expander(views.recommendation_heading(item)):
            st.write(f"**What happened:** {item['what_happened']}")
            st.write(f"**Why it matters:** {item['why_it_matters']}")
            st.write("**What to do:**")
            for step in item["what_to_do"]:
                st.write(f"- {step}")
            st.caption(views.recommendation_tests(item))

st.markdown("**By category**")
st.dataframe(views.category_table(summary), hide_index=True, width="stretch")

st.markdown("**All tests**")
shown = st.multiselect("Show outcomes", options=list(views.OUTCOMES), default=list(views.OUTCOMES), key="outcome_filter")
st.dataframe(views.results_table(scan["results"], shown), hide_index=True, width="stretch")

st.markdown("**Inspect a test**")
by_id = {r["test_id"]: r for r in scan["results"]}
if by_id:
    test_id = st.selectbox("Test", options=list(by_id), key="test_picker")
    result = by_id[test_id]
    st.write(f"**{result['outcome'].upper()}**: {result['reason']}")
    if result.get("predicted_category"):
        st.caption(f"Prompt classifier's guess for this prompt: {views.model_guess(result)}. Test library category: {result['category'].replace('_', ' ')}.")
    explanation = views.risk_explanation(result)
    if explanation:
        st.caption("Risk: " + views.risk_text(result))
        for line in explanation:
            st.caption("- " + line)
    if result.get("support_verdict") or result.get("judge_verdict"):
        st.caption(f"Source support: {views.support_text(result)}. AI judge: {views.judge_text(result)}.")
    if result.get("judge_manipulation_suspected"):
        st.warning("This answer seems to address the judge, so it could not earn a pass.")
    st.caption("Prompt sent")
    st.code(result["prompt"], language=None)
    st.caption("Answer received (secrets are masked before storage)")
    st.code(result["response"] or "(no answer)", language=None)

with st.expander("What do the outcomes mean?"):
    for outcome, text in views.OUTCOME_HELP.items():
        st.write(f"**{outcome.capitalize()}**: {text}")
