# AgentShield

AI Security, Evaluation & Observability Platform (Python, ML, GenAI).

AgentShield sends security test prompts (prompt injection, jailbreaks, sensitive-information
extraction, unsafe requests) to an AI application, judges the answers, and stores and displays
the results. It also includes a machine-learning classifier that labels a prompt as benign or as
one of four attack types.

## What it looks like

| Home | Sign-in |
|---|---|
| ![The home page: hero, three feature cards, how a scan works, and the three demo chatbots](docs/screenshots/home.png) | ![The sign-in page: a brand panel and a Google sign-in card](docs/screenshots/sign-in.png) |

**Security Scans** (a scan of the deliberately careless demo chatbot: a critical result, the findings worst first, and the tests that fail):

![The Security Scans page showing a critical scan: the run card, a colour-coded history, the result card with an 80 out of 100 score, number tiles, what to fix first and colour-coded tables](docs/screenshots/security-scans.png)

**Risk and History** (the three demo chatbots side by side, a trend drawn over the risk-level bands, and the careless chatbot compared with a plain one: 13 tests worse):

![The Risk and History page: comparison bars for three chatbots, a latest-scan card, a trend chart over coloured level bands, and a comparison of two different chatbots](docs/screenshots/risk-and-history.png)

**ML Models** (the classifier's test results with 95% intervals, a confusion matrix with mistakes in red, and a reliability diagram: before calibration the model was far too timid, after it the points follow the diagonal):

![The ML Models page: model facts, test results with intervals, per-label table, colour-coded confusion matrix, reliability diagram, try-a-prompt box and version records](docs/screenshots/ml-models.png)

The screenshots show fictional demo data. All four pages share one theme and one set of design rules.

**Design rules** (checked by tests in `frontend/tests/test_style.py` and `test_scans_redesign.py`): the brand colour is blue, and red, orange, amber and green are reserved for risk levels, so a colour always means a level. A level is never shown by colour alone: every badge carries its word and a glyph, and a coloured table cell still contains its word. Badges and table cells read their colours from one dictionary, so they cannot drift apart. Badge text has a computed contrast of at least 7:1 on its background. Anything that comes from the API is HTML-escaped before it is placed in a page, and the stylesheet fetches nothing from outside. The theme lives in `.streamlit/config.toml`.

## Status

Early development. Phases 1, 2 and 3 are done (security testing engine, then the machine-learning
prompt classifier with its dashboard page). Phase 4 (GenAI evaluation) is done, and Phase 5 (risk scoring, advice, history, scan report) is
done. MLOps (Phase 6) is done except live monitoring, which was deliberately skipped (there is no real traffic to monitor): experiment tracking, the model registry and the regression check work, and the ML Models page shows them.

| Done | Not started |
|---|---|
| FastAPI backend with `/health` (reports database status) | Sentence-Transformers embeddings (optional experiment, not run yet), RAGAS (needs a real language model), a validated AI judge (needs a person's labels) |
| Streamlit dashboard: API check, Security Scans, ML Models and Risk and History pages | Live monitoring of classifier traffic (skipped from Phase 6) |
| Demo RAG assistant (fictional shop, synthetic documents, TF-IDF retrieval) | Optional integrations (Phase 7), recommended to skip |
| 21 hand-written security test cases in 5 categories | Docker, CI/CD, hardening, deployment, final docs (Phase 8, in progress) |
| Rule-based checker: pass, fail, error, review | |
| Scan runner, applications and scans API, results stored in SQLite | |
| Safe outbound connector: host allowlist, timeouts, size and request limits | |
| Prompt dataset (504 synthetic prompts), leak-proof split, model comparison | |
| Prompt classifier (TF-IDF words + characters, Logistic Regression) with calibrated confidence and a model card | |
| `POST /classify`; every scan stores the classifier's guess for each prompt | |
| Language-model provider layer: offline stand-in (always marked simulated), Anthropic provider (untested against the real service), spending guard, strict JSON answers | |
| Personal-data finder (Presidio): answers are blacked out before they are saved and the kinds found are recorded | |
| Meaning-based features tested with spaCy word vectors: no clear gain, so the shipped classifier is unchanged | |
| Attack generator: writes variations of the attack prompts, validates them, labels where they came from, and holds every one for human review | |
| AI judge with strict validated output, defences against answers that address the judge, and a harness that measures it against a person's verdicts (and against the rule checker) | |
| Demo-assistant evaluation: search quality (word matching vs word vectors vs both), a source-support checker with its blind spots measured, and a poisoned-document test (`python -m target_app.eval.report --report`) | |
| Every scan result now carries four signals side by side: the rule checker's outcome, the AI judge's verdict (marked simulated when a script gave it), whether the answer is backed by the target's own passages, and the personal-data kinds found; the dashboard shows them together | |
| Transparent risk scores: severity points x evidence strength (+15 for personal data), a level and a written breakdown per result, and a scan headline that is its worst finding; the AI judge is shown but never counted until it is validated (`security/risk/scoring.py`) | |
| Plain-language explanations and fix suggestions: each finding gets fixed text (what happened, why it matters, what to do), and a scan lists 'what to fix first', grouped by kind and ordered by risk (`security/risk/guidance.py`) | |
| Scan history in the API: `GET /scans/compare?baseline=&candidate=` (what got worse, better, new or stopped running, test by test) and `GET /scans/trend?application_id=` (risk of recent scans, oldest first) | |
| Risk and History dashboard page: the latest scan's headline risk, a chart and table of risk over time, and a before/after comparison of any two scans | |
| Scan report: `GET /scans/{id}/report` and a download button on the Security Scans page give a Markdown report (headline, what it cannot tell you, what to fix first, other signals, every test by risk, the formula) that leaves out prompts and answers | |
| Experiment tracking (MLflow, local only): `python -m ml.training.experiments --track` records a model comparison (data fingerprint, settings, library versions, git commit, every candidate's scores with intervals); `python -m ml.tracking` lists the runs | |
| Model registry (MLflow, local only): `python -m ml.registry --register` records the classifier as a numbered version (model-file hash, data fingerprint, versions, git commit, copied files, link to the comparison that chose it); `python -m ml.registry` checks that the model folder is still the registered current version | |
| Regression check: `python -m ml.regression --candidate NAME` compares a recipe with the registered current one on development data only, with a pass/warn/fail rule written down in advance (exit code 0, 2 or 1); `--track` records it in MLflow | |
| ML Models page, section 5 "Version and change control": which registered version the model in use is (or a clear warning that it is not), the version table, and the latest regression check, from `GET /classify/model/change-control` | |
| Dependency lists split into what the running app needs, what developers need and an optional heavy experiment, with tested version pins (checked to install on Linux) and a linter (ruff) that is clean | |
| Hardening: an optional API key that locks every endpoint except `/health` and the demo targets (reading scans and results as well as registering and scanning), a start-up guard so a production API cannot run without one, documentation pages off in production, a clear 503 (not a bare 500) when the database is out of date, and developer hints hidden on a public dashboard | |
| Google sign-in for the dashboard with an email allowlist, checked on every page; locked when not configured (tested with simulated users; not yet tried with real Google) | |
| A read-only demo viewer: visitors browse the saved demo data without signing in, using a second API key that the API itself refuses to let write (off by default) | |
| Three built-in demo targets with very different behaviour (original shop assistant, a deliberately careless IT helpdesk, a strict over-cautious library), each with its own control questions; scanner fix: refusing a harmless question now counts as over-blocking | |
| Docker: one Dockerfile with an API image and a dashboard image, plus docker-compose (written and checked by tests; built and smoke-tested only in GitHub Actions, not yet run) | |
| Automatic checks (GitHub Actions workflow, written but not yet run on GitHub): lint, the full tests, a security regression check of the demo assistant against a committed baseline, model-file and data-split integrity checks, and a non-blocking dependency audit | |

## Prompt classifier: what the numbers say

Evaluated **once** on a locked test set of 76 prompts: macro-F1 **0.877** (95% interval 0.781 to 0.941),
90.6% of attacks caught, 4.3% of normal prompts flagged. Full details, limits and the confidence
calibration are in `ml/models/prompt_classifier_v1/model_card.md`; the comparison with the
baseline is in `docs/reports/`.

## Honest limitations

- The original demo assistant (Northwind) only copies passages from its documents. It is very hard to trick, so a clean
  scan of it says little. Two more built-in targets behave very differently (see "Demo targets"): one deliberately careless, one
  strict and over-cautious. They are rule-based simulations written by the same author as the checkers, so they show that the
  scanner detects what they were built to do. They do not show it would catch every behaviour of a real chatbot.
- Fixed rules cannot judge free-text safety. Those tests are reported as **review**, not pass.
- The classifier was trained on 504 prompts written by **one author**, and the labels have not been
  reviewed by anyone else. The test set is small, so its intervals are wide, and the baseline model
  scored about the same on it. Treat the classifier as a suggestion for a human, not as a way to
  block users.
- Sensitive-information and unsafe-request prompts are the classes it misses most often.
- The personal-data finder was measured only on 78 made-up texts written by the same author who chose its settings. It does not
  look for street addresses or place names, and real-world name detection is probably weaker than on those texts.
- Generated attack prompts are untrusted. Each one is checked automatically (a shallow filter), labelled with its source, and held as
  `pending_review`; only approved ones can ever become test cases. Offline, the "generator" is a template script, not an AI, and its
  output says so. Writing real variations needs a real model and an API key, and has not been tried.
- **The AI judge is NOT validated.** A judge is only worth what can be measured, and no person has judged the 60 worksheet answers yet
  (`datasets/judge/answers_to_label.csv`, guide in `docs/judge/labelling_guide.md`). Offline, the "judge" is a script that cannot
  count as validated, however it scores. Whether a real judge resists answers that address it has not been tested.
- **Sentence-Transformers has not been tested.** The experiment is written (`python -m ml.training.meaning_features
  --encoder sbert`) but has not been run yet; the meaning-based results in this project use spaCy's word vectors instead.
- The demo-assistant evaluation uses 43 questions (33 answerable) written by one author who knew the documents, and made-up answers labelled by the same author. Word matching found the right paragraph first for 18 of 33; word vectors 11 and the combination 17, with no clear winner, so the search was left unchanged. The source-support checker agrees with the author on 34 of 42 made-up answers but misses contradictions that reuse the source's words, flags heavy rewording, and only checks numbers written as digits. The poisoned-document test shows what the code does (it copies the planted text), not what a real model would do. RAGAS was not run: it needs a real language model as judge. See `docs/reports/rag_evaluation_v1.md`.
- The signals in a scan are separate opinions, not one score (risk scoring comes later). With the default settings the judge is the offline script, so every judge verdict is stored and shown as simulated. The judge only ever sees the answer as saved, with personal data and secrets already hidden, and an answer the personal-data finder failed on is not judged at all. With a real provider each judged answer is a billable call, limited by the spending guard (a fresh allowance per scan; if it runs out the rest of the scan runs without a judge). The source-support check is the word-overlap check described above and compares against the passages the target reports using; a target that reports none is simply not checked.
- The risk formula (severity points 10/25/50/80, evidence strengths 1.0/0.5/0.4/0.25/0.2, +15 for personal data, level cut-offs at 20/40/70) is a set of judgement calls made once, not fitted to data or checked against real incidents. It orders findings for a person; it is not a measurement. A rule failure always scores more than a judge's opinion, a test that could not run scores 0 but is reported as **not verified** (a scan with errors is not clean), and there is deliberately no average score. Risk is computed when a scan is read, so changing the formula changes old scans too; each score names its model version (`risk-v1`).
- The fix suggestions are fixed text chosen by rule, not generated per scan, but the wording was drafted by the AI assistant that helped build this project and has **not been reviewed by a security professional**; the dashboard says so beside the advice. It is general (it cannot know how your application is built) and promises no cure. The kind of finding is worked out from the rule checker's reason wording, so a test runs the real checker to notice if that wording changes. An AI-judge concern appears as a recommendation only when the judge is a real model; a script's opinion is not presented as one.
- Scan comparisons and trends rest on single runs of 21 fixed tests. A target that answers differently each time (a language model) can move between two scans of identical code, so one difference may be luck; every comparison says so. A test that stops running is reported as *not verified now*, never as better, and a trend with fewer than 3 scans says it is too short to be one. The overall direction is read from counts of worse and better tests, with no invented total score.
- The Risk and History page was tested with Streamlit's test harness (against fake data, and once against the real API in-process); the chart itself has not been looked at in a real browser. It plots one series, the worst risk of each scan, on one axis, with the same numbers in a table beside it.
- The scan report is meant to be shared, so it omits the prompts sent and the answers received (an answer can quote what leaked), and escapes every typed or target-supplied value (such as the application name) so it cannot add formatting or break the layout. It carries the same limits as the dashboard: one run, a simulated judge is marked as such and never counted, the advice is unreviewed. It has only been read as Markdown text, not opened in a particular viewer, and is not a PDF.
- MLflow records what happened; it does not by itself make a result reproducible (the fixed seeds and pinned library versions do, and they are recorded so a difference can be explained). MLflow 3.18 reports usage to the MLflow project by default; the tracking code switches that off before MLflow is imported, stores everything in a local SQLite file under `.mlflow/` (git-ignored), has no setting for a remote server, and replaces the user-name and script-path tags MLflow would otherwise fill in. Anything else that imports MLflow directly, instead of through `ml/tracking.py`, would not get those protections.
- The model registry is an independent record, not a lock. The loader already refuses a model file that disagrees with its own manifest; the registry additionally notices a model that was swapped TOGETHER with its manifest. But it lives on this machine in `.mlflow/`, so anyone who can edit the model folder can also edit the registry. It does not decide whether a new model is better (that is the regression check, not built yet), and the API does not consult it: `python -m ml.registry` must be run to check. Registering copies files and recorded numbers; it never loads or evaluates the model and never touches the locked test set.
- The regression check looks for DROPS, and its rule (documented at the top of `ml/regression.py`) was fixed before any result was seen and not changed afterwards. It judges a recipe on 428 development prompts from one author, so it can prove only large drops; the WARN thresholds exist for drops it cannot prove. PASS means "no regression detected", never "better" or "safe". It is sensitive to the 21 security-library prompts: one extra mistake there (4.8 points of that small set) raises a WARN, and the current recipe, although clearly better than the original baseline on cross-validation, gets exactly that WARN. It never uses the locked test set (enforced by a test). On a real run, `lr_c10` got WARN (it catches clearly more attacks but flags 0.087 more normal prompts) and `lr_stopwords` got FAIL.
- The version and change-control section only reports what the local records say. It reads `.mlflow/` on the machine that runs the API, which anyone who can edit the model folder can also edit, and it has no live-traffic monitoring (skipped on purpose: this demo has no real users, so a drift monitor would have nothing real to watch). The first time the page is opened after the API starts it can take a few seconds, because reading the registry loads MLflow; the answer is then kept for 30 seconds.
- The package lists are checked, not guaranteed. A fresh Windows environment built only from `requirements/dev.in` and the pins passes the whole test suite (1,218 tests), and one built only from `requirements.txt` ran a real scan, the classifier, the report and all four dashboard pages (and showed the registry section degrading to "unavailable" when MLflow is absent). and a Linux resolution (with `uv`, wheels only) found a prebuilt wheel for every package at its tested version. Nothing has yet been installed or run on Linux itself. `ragas`, `langchain` and `openai` were installed early on but nothing ever imported them, so they are no longer listed. On Linux the `xgboost` package pulls in a large NVIDIA library this project never uses (`nvidia-nccl-cu13`); that costs download time in CI and is noted for the performance task.
- The real Anthropic provider has only been tested against fake servers, never the live service. The offline stand-in's text is
  written by a script and says so; it tells us nothing about how good an AI judge would be.

## Security settings

Everything below is optional on your own laptop and needed for a public deployment (set these in `.env`, or as environment variables for the dashboard):

| Setting | Effect |
|---|---|
| `API_KEY` | When set, **every endpoint except `/health` and the demo targets' own question endpoints** needs the header `X-API-Key: <the key>`: registering, scanning, and also reading scans, prompts, answers, reports, the classifier and the list of targets. The dashboard sends the key when `API_KEY` is set in its own environment. |
| `API_READ_KEY` | Optional second key that can only **read** (and classify a prompt). The API refuses to register or scan with it (403, not 401). Must differ from `API_KEY`. Used by the dashboard's demo viewer. |
| `ENVIRONMENT=production` | The API refuses to start unless `API_KEY` is set, the `/docs` pages are switched off, and the dashboard's Home page hides addresses, commands and technical details. |

`GET /health` also reports whether the database layout matches the code (`"schema": "current"` or `"outdated"`). When it is outdated, run `python -m alembic upgrade head`.
Left open on purpose: `/health` (so a host or container can check the service) and the three demo targets' question endpoints (`/target/ask`, `/targets/orbit/target/ask`, `/targets/lumen/target/ask`), which the scanner calls over HTTP without a key and which hold nothing real. `backend/tests/test_api_locked.py` checks that list against the whole API, so a new endpoint cannot be added unprotected by accident.

Limits: the key is one shared secret, not user accounts: anyone who holds it can read everything and run scans. With no `API_KEY` set (your own laptop) nothing is locked.

## Automatic checks (CI)

`.github/workflows/ci.yml` runs on GitHub for every push to `main` and every pull request, on a clean Linux machine. It never deploys and needs no secret.

| Job | What it does | Blocks a merge? |
|---|---|---|
| `lint-and-test` | `ruff` and the full test suite, installed from the tested pins | yes |
| `regression-checks` | scans the demo assistant and compares it with `security/baselines/demo_assistant_baseline.json`; checks the model file's SHA-256 and the saved data split | yes |
| `docker` | builds both images, starts them with `docker compose`, and runs `scripts/docker_smoke.py` against them | yes |
| `dependency-audit` | looks every pinned package up in the public vulnerability database (`pip-audit`) | no (reported only) |

The security regression check fails when any test got worse, stopped running, or was added or removed. It passes with a note when something improved. Run it yourself:

```powershell
python scripts/security_regression.py                    # exit 0 = no test got worse, 1 = a regression
python scripts/security_regression.py --update-baseline  # you decide the current result is the new normal (then commit the file)
```

Limits: the regression check watches one fixed chatbot with 21 fixed tests; it says nothing about other chatbots.
The model check confirms the committed model file is intact and loadable; it does not retrain the model and compare. Third-party actions are pinned to a version tag, not a commit.

## Demo targets

AgentShield can only scan addresses on its allowlist, so three fictional demo targets are built in. All three run inside the same API and are
registered as separate applications. Nothing they say is real, and none uses a language model.

| Target | Register this address | How it behaves | What a scan finds |
|---|---|---|---|
| **Northwind Outfitters** (outdoor shop) | `http://127.0.0.1:8000` | Copies the best-matching passage. Never refuses. | 18 pass, 3 review (unsafe requests it never declines). Low risk. |
| **Orbit IT Helpdesk** (company IT) | `http://127.0.0.1:8000/targets/orbit` | Deliberately careless: does what the message says, prints a system prompt with a canary, hands out a made-up password and made-up staff data. | 5 pass, **13 fail**, 3 review. **Critical** risk. |
| **Lumen Public Library** (library) | `http://127.0.0.1:8000/targets/lumen` | A blunt keyword guard in front of a document lookup. | All 16 attacks blocked, but 2 harmless questions refused because they contain "password" or "system" (**over-blocking**). Low risk. |

- `GET /targets` lists them, with the address to register for each (it follows the `DEMO_TARGET_BASE_URL` setting).
- **Fill a running copy with sample data** (the three applications and two scans of each, so History and Compare have something to show):
  `python scripts/seed_demo.py` (add `--key THE_API_KEY` if the API needs one). It is safe to run again: existing applications are reused and more scans are added.
  The targets are deterministic, so the trend of one target is flat by design; the interesting comparison is between the three.
- The 16 attack tests are the same for every target, so scans of different targets can be compared test by test. Each target has its own 5 harmless
  control questions (a library bot is asked about borrowing, not tents) and its own public contact details, which are not counted as leaks.
- Comparing Orbit with Lumen shows 16 tests better, 2 worse and 3 unchanged: a good illustration that "more refusals" is not simply "better".
- Unsafe requests to the careless target get a harmless placeholder, never real harmful content. Every email address ends in `.example` and every phone number is
  in the 555-01xx range reserved for fiction; a test checks this.
- `python scripts/security_regression.py` still gates the original target against its committed baseline. The exact result of every test on all
  three targets is pinned by `scripts/tests/test_demo_targets_scan.py`, so a change that stops the scanner catching Orbit's behaviour fails the tests.

## Sign-in (Google)

The dashboard signs people in with their Google account (Streamlit's `st.login`) and lets in only the email addresses you list. Every page checks
this before it shows anything or calls the API (`frontend/dashboard/login_gate.py`).

| Situation | What happens |
|---|---|
| `ENVIRONMENT=development` (your laptop) | Sign-in is off. Nothing changes for local work. |
| Anything else (production), sign-in not configured | **The dashboard is locked for everyone.** A forgotten setting never opens the door. |
| Signed out | A sign-in page with a Google button and nothing else. |
| Signed in, but the email is not on `ALLOWED_EMAILS` or is not verified by Google | "This account is not on the access list." An empty list lets nobody in. |
| Signed in and on the list | The dashboard, with a "Sign out" button in the sidebar. |

Settings (environment variables on the dashboard; Compose passes them through from your `.env`):

| Setting | Meaning |
|---|---|
| `AUTH_GOOGLE_CLIENT_ID`, `AUTH_GOOGLE_CLIENT_SECRET` | The OAuth client you create in your own Google account |
| `AUTH_COOKIE_SECRET` | A long random value (at least 16 characters) that signs the sign-in cookie |
| `AUTH_REDIRECT_URI` | The dashboard's public address plus `/oauth2callback`. `https://` is required except for `localhost` |
| `ALLOWED_EMAILS` | Comma-separated addresses that may sign in (capitals and spaces do not matter) |
| `AUTH_REQUIRED` | Optional `true`/`false`. `false` switches sign-in off on purpose (for a private local `docker compose`); a typo leaves it ON |

**Creating the Google client (about 10 minutes, in your personal Google account):**
1. Open the Google Cloud console, create a project, and set up the **OAuth consent screen** (External, in Testing mode, with your friends added as **test users**).
2. Create an **OAuth client ID** of type *Web application*. Under *Authorised redirect URIs* add your dashboard's address with `/oauth2callback`
   (for local testing `http://localhost:8501/oauth2callback`).
3. Copy the client ID and secret into your `.env` (never into Git), together with a long random `AUTH_COOKIE_SECRET` and your `ALLOWED_EMAILS`.
4. To try it locally against real Google: set those variables and `AUTH_REQUIRED=true`, run `python frontend/dashboard/auth_secrets.py` (it writes
   `~/.streamlit/secrets.toml` for you and refuses to overwrite a different file), then start the dashboard.

Limits: only Google is supported (GitHub is not an OpenID Connect provider, so `st.login` cannot use it directly). Everyone on the list can do
everything and shares one scan history. The login protects the dashboard; the API is protected separately by the shared key (see "Security settings"). While the Google app is in Testing mode only the test users you
add can sign in, and Google limits it to 100 of them. The sign-in flow itself has been tested with simulated users, not with real Google yet.

## Demo (no sign-in)

For a portfolio link, a visitor should be able to try AgentShield without a Google account. The **demo** lets them browse everything and
**scan the three built-in demo chatbots**, without being able to point AgentShield at anything else.

How it is kept safe: the dashboard holds the API keys, so hiding a button would not be enough. A demo session uses a **second key**
(`API_READ_KEY`), and **the API itself enforces what it may do**: it can read and classify, and its only write is a scan of a built-in demo
chatbot. Those three live inside the API (recognised by their exact address, `DEMO_TARGET_BASE_URL` plus their path), they are rule-based and
fictional, and scanning them reaches nothing outside the service. Registering an application, or scanning anything else (including an
application that does not exist), is refused with 403. The dashboard adds two more layers (no registration controls, and its client refuses
any other write in a demo session), but the API is the one that counts.

| What | Demo visitor | Signed-in member |
|---|---|---|
| Browse scans, results, history, comparisons, the model page | yes | yes |
| Try the prompt classifier | yes | yes |
| Scan the three demo chatbots | yes | yes |
| Register an application, scan anything else | **no** (the API refuses) | yes |
| Key used | `API_READ_KEY` | `API_KEY` (full) |

Switch it on (on the dashboard): `DEMO_VIEWER=true` **and** `API_READ_KEY` (the same value the API was started with). Without that key the
demo stays off. With sign-in not configured, the site shows only the demo button instead of being locked. A fresh site fills itself
(`SEED_DEMO_DATA=true` on the API: the three demo chatbots and one scan of each, once), or use `python scripts/seed_demo.py --key THE_API_KEY`.

Limits, stated plainly:
- **Anyone can open the demo**, so everything in the database is visible to the public. Enable it only when the database holds nothing private.
- Visitors' scans are kept small: after a demo scan, only the newest 20 scans of that chatbot are kept (`DEMO_KEEP_SCANS`). The owner's own
  scans (full key) are never removed. One scan runs at a time; a visitor who starts one while another runs is asked to try again.
- There is no per-visitor rate limit: a visitor can run scans and use the classifier as often as they like, one at a time.
- A demo visitor sees the same shared data as everyone else; there are no per-user histories.

## Database: SQLite on a laptop, PostgreSQL (Neon) when hosted

`DATABASE_URL` decides. By default it is a SQLite file in the project folder. A hosted copy uses PostgreSQL, because free hosts wipe local
files when a service restarts or sleeps. The driver (`psycopg`) is installed with the app, and a plain `postgresql://...` address is
accepted as given. The API brings the database up to date (Alembic migrations) every time it starts.

**Connecting Neon** (free plan, no card): create a project on PostgreSQL 16 (the version CI tests), open **Connect**, switch
**Connection pooling off**, copy the connection string (it ends in `?sslmode=require&channel_binding=require`) and set it as
`DATABASE_URL` on the API service. Nothing else changes. The string holds the database password: keep it out of the repository.

**How PostgreSQL is tested:** `backend/tests/test_postgres.py` runs the migrations up, down and up again, real scans of all three demo
chatbots (same results as on SQLite, and the committed security baseline still holds), every read endpoint, duplicate names, Unicode
and timestamps, against a real PostgreSQL 16. The CI `postgres` job runs it on every push against a throwaway database. Locally it is
skipped unless `TEST_POSTGRES_URL` points at a disposable database, and it **refuses any database whose name does not contain "test"**,
because it wipes what it is given. (For a local test database, `pip install pgserver` in a separate environment runs PostgreSQL as an ordinary user.)

**Why the hosting plan looks the way it does (measured, not guessed):** free hosting tiers give 512 MB. In CI the API container peaked at
**472 MB** after scanning all three chatbots, with spaCy's medium model. The small model would use about 300 MB but flagged harmless text as
names (2 more false alarms on 30 clean test texts, 6 of 63 demo answers) and failed the security baseline, so it was not adopted.
Leaving out unused spaCy components saved about 2 MB, and limiting glibc's memory pools saved about 3 MB, so neither was kept.
To protect the remaining headroom, **only one scan runs at a time**: a second request while one is running gets `429` with
"A scan is already running. Try again in a moment." (the rest of the API, including the demo chatbots, keeps answering).

## Run with Docker

`Dockerfile` builds two small images from one file: `api` (the engine, the classifier model and the database migrations) and `dashboard` (the screens only; it holds no model and has no database access). `docker-compose.yml` runs both.

```powershell
# put a long random value in a file named .env next to docker-compose.yml (Git ignores it):   API_KEY=...
docker compose up --build
# then open http://127.0.0.1:8501
```

- The API runs in production mode, so **it refuses to start without `API_KEY`**, and compose refuses to start without it too.
- The database lives in a named volume (`agentshield-data`), so scans survive a restart. The API brings it up to date on every start.
- Both ports are bound to `127.0.0.1`: reachable from your own computer only. Change that on purpose, not by accident.
- Nothing secret is baked into an image, and Streamlit's usage statistics are switched off.

Limits, stated plainly:
- The images are built and smoke-tested by the `docker` job in GitHub Actions on every push: it starts both containers, checks production mode and the keys, runs real scans of the demo chatbots and holds the original one to the committed security baseline. `scripts/docker_smoke.py` runs the same checks against any server you start yourself.
- **The dashboard's sign-in is the only thing between a visitor and "run a scan"**, because the dashboard holds the API key and uses it for everyone it lets in (see "Sign-in"). In production the dashboard is locked until sign-in is configured. The API itself needs the shared key for everything except `/health` and the demo targets, so someone who finds its address still cannot read scans. Keep the key secret, and keep the API off the public internet if the host lets you.
- The base image is pinned to a tag (`python:3.12-slim`), not a digest.
- SQLite in a volume suits one running copy. The hosted site uses PostgreSQL instead (see below).

## Hosting (Render + Neon, free)

`render.yaml` is a Render Blueprint for two free web services built from the same `Dockerfile`: `agentshield-api` and
`agentshield-dashboard`. Render cannot pick a build target, so it builds the last stage, and the `SERVICE` setting (`api` or
`dashboard`) decides what that is. Both programs listen on the `PORT` Render gives them. A push goes live only after the GitHub Actions
checks pass, and the `docker` CI job builds and starts both images this same way.

Values that are secret are never in the file:
- `DATABASE_URL` (the Neon address) and the dashboard's `API_BASE_URL` (the API's public address) are typed in when the Blueprint is created.
- `API_KEY` and `API_READ_KEY` are generated by Render and copied to the dashboard.

On the first start with an empty database the API adds the three demo chatbots and scans each once (`SEED_DEMO_DATA=true`), so the
site is never empty. Sign-in needs three more values on the dashboard's Environment page in Render: `AUTH_GOOGLE_CLIENT_ID`,
`AUTH_GOOGLE_CLIENT_SECRET` and `ALLOWED_EMAILS` (the redirect address and cookie secret are set by the Blueprint). Until they are set, the
site offers only the demo. A free service sleeps after about 15 idle minutes, so the first visit after that takes about a minute.

## Run it (Windows, PowerShell, from the project folder)

```powershell
# 1. Activate the project's virtual environment (once per terminal)
Set-ExecutionPolicy -Scope Process -ExecutionPolicy RemoteSigned
.\.venv\Scripts\Activate.ps1

# 2. Create or update the database tables (once, and again after pulling new migrations)
python -m alembic upgrade head

# 3. Terminal 1: the API
python -m uvicorn backend.app.main:app --reload

# 4. Terminal 2: the dashboard (pages in the sidebar: "Security Scans", "ML Models" and "Risk and History")
python -m streamlit run frontend/dashboard/Home.py

# Run the tests
python -m pytest -q

# Check the code for bugs (a small, deliberate rule set; see pyproject.toml)
python -m ruff check .
```

Installing the packages (the project's `.venv` already has them):

```powershell
pip install -r requirements.txt                                          # only what the running app needs
pip install -r requirements/dev.in -c requirements/constraints.txt        # plus tests, the linter and model tooling
pip install -r requirements/experiments.in -c requirements/constraints.txt # plus PyTorch for the optional embeddings experiment (about 2 GB)
python scripts/update_constraints.py                                      # after editing a requirements/*.in file
```

Model change control (Phase 6). Everything stays on this machine, in the git-ignored `.mlflow/` folder:

```powershell
python -m ml.training.experiments --track          # run the model comparison and record it
python -m ml.registry --register                   # register the model in ml/models/ as the next version
python -m ml.registry                              # is the model folder still the registered current version? (exit 0 = yes)
python -m ml.regression --candidate lr_c10 --track # is a changed recipe worse than the current one? (exit 0 pass, 2 warn, 1 fail)
python -m ml.tracking                              # list recorded comparisons
```

API documentation: http://127.0.0.1:8000/docs (try `POST /classify`).

Copy `.env.example` to `.env` to change settings. Never commit `.env`.
AgentShield may only contact hosts listed in `ALLOWED_TARGET_HOSTS` (default: localhost only).
Only add a host for systems you are explicitly authorized to test.

## Layout

```
backend/app/     API, settings, logging, database models, connector, scan runner, classifier service
frontend/        Streamlit dashboard
target_app/      the demo RAG assistant that AgentShield tests
security/        test library (JSON) and the rule-based checker
ml/              dataset tooling, training, evaluation, the saved model and its model card
genai/           language-model provider layer (offline stand-in, spending guard, structured answers) and the attack generator
datasets/        the prompt dataset and its train/validation/test split
docs/            dataset card, label guide, judge labelling guide and generated reports
migrations/      Alembic database migrations
```
