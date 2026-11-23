"""AgentShield dashboard (first page: API connection check).

Run from the project root, with the .venv active and the API already running:
    python -m streamlit run frontend/dashboard/app.py
"""

import os

import streamlit as st
from api_client import check_api

API_BASE_URL = os.environ.get("API_BASE_URL", "http://127.0.0.1:8000")

st.set_page_config(page_title="AgentShield", layout="centered")

st.title("AgentShield")
st.caption("AI Security, Evaluation & Observability Platform")

st.subheader("API connection")
st.write(f"Checking: `{API_BASE_URL}`")

result = check_api(API_BASE_URL)
if result.ok:
    st.success("API OK")
    st.json(result.details)
else:
    st.error(f"API not reachable: {result.error}")
    st.info(
        "Start the API in another terminal (project root, .venv active):\n\n"
        "`python -m uvicorn backend.app.main:app --reload`"
    )

st.button("Check again")
