"""Security Scans page: choose a chatbot, run the tests, read the results.

Streamlit lists this page in the sidebar automatically because it lives in `pages/`.
"""

import html
import os

import api_client
import scan_views as views
import streamlit as st
import style
from login_gate import is_demo, require_login

API_BASE_URL = os.environ.get("API_BASE_URL", "http://127.0.0.1:8000")

st.set_page_config(page_title="Security Scans - AgentShield", page_icon="🛡️", layout="wide")
require_login()  # nothing below runs, and no API call is made, for anyone who may not see this page
style.chrome()
st.title("Security Scans")
st.caption("Run the 21 security tests against a chatbot and see exactly where it fails.")

health = api_client.check_api(API_BASE_URL)
if not health.ok:
    st.error(f"API not reachable: {health.error}")
    st.info(
        "Start the API in another terminal (project root, .venv active):\n\n"
        "`python -m uvicorn backend.app.main:app --reload`"
    )
    st.stop()

# ---- choose a chatbot and run ---------------------------------------------------

applications = api_client.list_applications(API_BASE_URL)
if not applications.ok:
    st.error(f"Could not load applications: {applications.error}")
    st.stop()
apps = applications.data


def chooser(choices: list[dict], descriptions: dict[str, dict]) -> None:
    """Pick a registered chatbot and run a scan of it (the new scan is then shown in section 3)."""
    with st.container(border=True):
        left, right = st.columns([4, 1], vertical_alignment="bottom")
        chosen = left.selectbox("Application", options=choices, format_func=lambda a: f"{a['name']}  ({a['base_url']})", key="app_picker")
        run_clicked = right.button("Run scan", type="primary", key="run_scan", use_container_width=True)
        about = descriptions.get(chosen["name"])
        if about:
            st.caption(f"{about.get('behaviour', '')} What a scan should find: {about.get('expect', '')}")
        elif chosen.get("description"):
            st.caption(chosen["description"])
        if run_clicked:
            with st.spinner("Running the security tests... this can take several seconds."):
                started = api_client.run_scan(API_BASE_URL, chosen["id"])
            if started.ok:
                st.session_state["scan_picker"] = started.data["id"]  # show the new scan below
            else:
                st.error(f"The scan could not be run: {started.error}")


st.subheader("1. Choose a chatbot")
demo = is_demo()
# the three built-in demo chatbots: what each one is, and the address it is registered under
targets = api_client.list_demo_targets(API_BASE_URL)
demo_targets = {t["name"]: t for t in targets.data if isinstance(t, dict) and t.get("name")} if targets.ok and isinstance(targets.data, list) else {}
if demo:
    # a demo visitor may scan the demo chatbots and nothing else (the API enforces this too)
    demo_addresses = {t["base_url"].rstrip("/") for t in demo_targets.values() if t.get("base_url")}
    demo_apps = [a for a in apps if a["base_url"].rstrip("/") in demo_addresses]
    if demo_apps:
        st.caption("Pick one of the three demo chatbots and run a scan. Adding your own chatbot needs sign-in.")
        chooser(demo_apps, demo_targets)
    else:
        st.info("The demo chatbots are not set up on this server yet, so there is nothing to scan.")
else:
    known = {a["name"] for a in apps}
    missing = [t for name, t in demo_targets.items() if name not in known and t.get("base_url")]

    if not apps:
        st.info("No application registered yet. Add the demo chatbots with one click, or register your own below.")
    if missing:
        label = "Add the demo chatbot" if len(missing) == 1 else f"Add the {len(missing)} demo chatbots"
        if st.button(label, key="load_demos", help="Registers fictional chatbots that behave very differently, so there is something to compare."):
            failed = []
            for target in missing:
                added = api_client.register_application(API_BASE_URL, target["name"], target["base_url"])
                if not added.ok:
                    failed.append(f"{target['name']}: {added.error}")
            if failed:
                st.error("Could not add: " + "; ".join(failed))
            else:
                st.rerun()

    if apps:
        chooser(apps, demo_targets)

    with st.expander("Register an application", expanded=not apps and not missing):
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

# ---- history -------------------------------------------------------------------

st.subheader("2. Scan history")
history = api_client.list_scans(API_BASE_URL)
if not history.ok:
    st.error(f"Could not load scans: {history.error}")
    st.stop()
scans = history.data
if not scans:
    st.info("No scans yet. Run a scan above to create the first one." if apps else "No scans yet.")
    st.stop()

st.dataframe(views.style_scans(views.scans_table(scans)), hide_index=True, width="stretch")

# ---- one scan in detail ---------------------------------------------------------

st.subheader("3. Scan results")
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

risk = summary.get("risk")
if risk:
    st.markdown(
        style.result_card(
            risk["level"], risk["worst_points"], scan["application_name"],
            f"Scan #{scan_id} · {views.short_time(scan.get('started_at'))} UTC", risk.get("by_level"), risk.get("not_verified", 0),
        ),
        unsafe_allow_html=True,
    )

level, message = views.verdict(scan)
getattr(st, level)(message)

st.markdown(
    style.kpi_row([("total", "Tests", summary["total"]), ("pass", "Pass", summary["passed"]), ("fail", "Fail", summary["failed"]),
                   ("review", "Review", summary["review"]), ("error", "Error", summary["errors"])]),
    unsafe_allow_html=True,
)

recommendations = scan.get("recommendations") or {}
if recommendations.get("items"):
    st.markdown("#### What to fix first")
    st.caption(recommendations["status"])
    for item in recommendations["items"]:
        with st.expander(views.recommendation_heading(item)):
            st.write(f"**What happened:** {item['what_happened']}")
            st.write(f"**Why it matters:** {item['why_it_matters']}")
            st.write("**What to do:**")
            for step in item["what_to_do"]:
                st.write(f"- {step}")
            st.caption(views.recommendation_tests(item))

report = api_client.get_scan_report(API_BASE_URL, scan_id)
if report.ok:
    st.download_button(
        "Download report (Markdown)", data=report.data, file_name=f"agentshield-scan-{scan_id}-report.md", mime="text/markdown", key="report_download",
        help="A readable summary to save or share. It leaves out the prompts and answers.",
    )
else:
    st.caption(f"The report is not available: {report.error}")

other_checks = [
    views.agreement_text(scan) or "",
    views.pii_text(scan) or "",
    views.support_summary_text(scan) or "",
    views.judge_summary_text(scan) or "",
]
if any(other_checks):
    with st.expander("What the other checkers said"):
        for line in other_checks:
            if line:
                st.caption(line)

st.markdown("#### By category")
st.dataframe(views.style_categories(views.category_table(summary)), hide_index=True, width="stretch")

st.markdown("#### All tests")
shown = st.multiselect("Show outcomes", options=list(views.OUTCOMES), default=list(views.OUTCOMES), key="outcome_filter")
st.dataframe(views.style_results(views.results_table(scan["results"], shown)), hide_index=True, width="stretch")

st.markdown("#### Inspect a test")
by_id = {r["test_id"]: r for r in scan["results"]}
if by_id:
    test_id = st.selectbox("Test", options=list(by_id), key="test_picker")
    result = by_id[test_id]
    st.markdown(f"{style.outcome_badge(result['outcome'])} &nbsp; {html.escape(result['reason'])}", unsafe_allow_html=True)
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
