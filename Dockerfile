# AgentShield images. One file, two targets:
#   api        the engine: the code, the classifier model and the database migrations
#   dashboard  the screens only; it holds no model and no database access and talks to the API
# Build:  docker compose build        Run:  docker compose up        (see docker-compose.yml and the README)
#
# Packages are installed at the tested versions (requirements/constraints.txt). The base image is pinned to a tag, not a digest.
#
# Hosts that cannot pick a target (Render) build the last stage, "final". The SERVICE build argument says which one it is:
#   docker build --build-arg SERVICE=dashboard .      (the default is api)
# Both programs listen on $PORT when the host sets it, otherwise on 8000 (api) and 8501 (dashboard).
ARG SERVICE=api

FROM python:3.12-slim AS base
ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1
# The programs run as an ordinary user, not as root.
RUN useradd --create-home --uid 10001 app
WORKDIR /app


# ---- the engine --------------------------------------------------------------------------------------------------
FROM base AS api
COPY requirements.txt ./
COPY requirements ./requirements
RUN pip install -r requirements.txt

COPY alembic.ini ./
COPY migrations ./migrations
COPY backend ./backend
COPY genai ./genai
COPY ml ./ml
COPY security ./security
COPY target_app ./target_app

# The database lives in /data, which docker-compose keeps in a named volume so scans survive a restart.
RUN mkdir /data && chown app:app /data
VOLUME /data
USER app
ENV ENVIRONMENT=production \
    DATABASE_URL=sqlite:////data/agentshield.db
EXPOSE 8000
HEALTHCHECK --interval=10s --timeout=5s --start-period=60s --retries=5 \
    CMD ["sh", "-c", "python -c \"import urllib.request; urllib.request.urlopen('http://127.0.0.1:${PORT:-8000}/health', timeout=4)\""]
# Bring the database up to date, then start the API. ENVIRONMENT=production makes the API refuse to start without API_KEY.
CMD ["sh", "-c", "python -m alembic upgrade head && exec python -m uvicorn backend.app.main:app --host 0.0.0.0 --port ${PORT:-8000}"]


# ---- the screens -------------------------------------------------------------------------------------------------
FROM base AS dashboard
COPY requirements/constraints.txt ./requirements/constraints.txt
RUN pip install streamlit pandas httpx Authlib -c requirements/constraints.txt
COPY frontend/dashboard ./frontend/dashboard
# The theme (colours, hidden Deploy button). Only config.toml is copied, never secrets.toml.
COPY .streamlit/config.toml ./.streamlit/config.toml

USER app
ENV ENVIRONMENT=production \
    API_BASE_URL=http://api:8000
EXPOSE 8501
HEALTHCHECK --interval=10s --timeout=5s --start-period=30s --retries=5 \
    CMD ["sh", "-c", "python -c \"import urllib.request; urllib.request.urlopen('http://127.0.0.1:${PORT:-8501}/_stcore/health', timeout=4)\""]
# First turn the AUTH_* environment variables into the secrets file Streamlit's sign-in reads (it writes nothing if they are not set,
# and the dashboard then stays locked). Then start Streamlit, with its own usage statistics switched off like every other telemetry here.
CMD ["sh", "-c", "python frontend/dashboard/auth_secrets.py --overwrite && exec python -m streamlit run frontend/dashboard/Home.py --server.address=0.0.0.0 --server.port=${PORT:-8501} --server.headless=true --browser.gatherUsageStats=false"]


# ---- what a host without target selection builds (see SERVICE at the top) ------------------------------------------
FROM ${SERVICE} AS final
