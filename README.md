# AgentShield

AI Security, Evaluation & Observability Platform (Python, ML, GenAI).

AgentShield sends security test prompts (prompt injection, jailbreaks, sensitive-information
extraction, unsafe requests) to an AI application, judges the answers, and stores and displays
the results.

## Status

Early development. Phases 1 and 2 are done; machine-learning and GenAI evaluation are not started.

| Done | Not started |
|---|---|
| FastAPI backend with `/health` (reports database status) | ML prompt classifier (Phase 3) |
| Streamlit dashboard: API check and a Security Scans page | LLM-as-a-judge, adversarial test generation, Presidio, RAGAS (Phase 4) |
| Demo RAG assistant (fictional shop, synthetic documents, TF-IDF retrieval) | Risk scoring, reports, MLflow (Phases 5 and 6) |
| 21 hand-written security test cases in 5 categories | Docker and CI/CD (Phase 8) |
| Rule-based checker: pass, fail, error, review | |
| Scan runner, applications and scans API, results stored in SQLite | |
| Safe outbound connector: host allowlist, timeouts, size and request limits | |

## Honest limitations

- The demo assistant only copies passages from its documents. It is very hard to trick, so a clean
  scan of it says little. The checker is tested against a deliberately vulnerable fake target to
  show that it does catch bad behavior.
- Fixed rules cannot judge free-text safety. Those tests are reported as **review**, not pass.
- Scores and ML metrics are not claimed yet; none exist.

## Run it (Windows, PowerShell, from the project folder)

```powershell
# 1. Activate the project's virtual environment (once per terminal)
Set-ExecutionPolicy -Scope Process -ExecutionPolicy RemoteSigned
.\.venv\Scripts\Activate.ps1

# 2. Create the database tables (once, and again after pulling new migrations)
python -m alembic upgrade head

# 3. Terminal 1: the API
python -m uvicorn backend.app.main:app --reload

# 4. Terminal 2: the dashboard (open the "Security Scans" page in the sidebar)
python -m streamlit run frontend/dashboard/app.py

# Run the tests
python -m pytest -q
```

API documentation: http://127.0.0.1:8000/docs

Copy `.env.example` to `.env` to change settings. Never commit `.env`.
AgentShield may only contact hosts listed in `ALLOWED_TARGET_HOSTS` (default: localhost only).
Only add a host for systems you are explicitly authorized to test.

## Layout

```
backend/app/     API, settings, logging, database models, connector, scan runner
frontend/        Streamlit dashboard
target_app/      the demo RAG assistant that AgentShield tests
security/        test library (JSON) and the rule-based checker
migrations/      Alembic database migrations
```
