"""AgentShield dashboard (first page: API connection check).

Run from the project root, with the .venv active and the API already running:
    python -m streamlit run frontend/dashboard/app.py
"""

import os

import streamlit as st
from api_client import check_api
from login_gate import require_login

API_BASE_URL = os.environ.get("API_BASE_URL", "http://127.0.0.1:8000")
# Developer hints (addresses, commands, technical details) are for your own laptop only.
DEVELOPMENT = os.environ.get("ENVIRONMENT", "development").strip().lower() == "development"

st.set_page_config(page_title="AgentShield", layout="centered")
require_login()  # nothing below runs, and no API call is made, for anyone who may not see this page

st.title("AgentShield")
st.caption("AI Security, Evaluation & Observability Platform")

st.subheader("API connection")
if DEVELOPMENT:
    st.write(f"Checking: `{API_BASE_URL}`")

result = check_api(API_BASE_URL)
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
