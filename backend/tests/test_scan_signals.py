"""Scans record two more signals per answer: is it backed by the target's own passages, and what the AI judge thought."""

import json
from pathlib import Path

import httpx
import pytest
from alembic import command
from alembic.config import Config
from fastapi.testclient import TestClient
from sqlalchemy import inspect, text
from sqlalchemy.orm import sessionmaker

from backend.app.api import scans as scans_api
from backend.app.database.models import Application, ScanResult
from backend.app.database.session import get_engine, get_session
from backend.app.main import app
from backend.app.services.connector import TargetConnector
from backend.app.services.scan_runner import run_scan, summarize
from genai.evaluators.judge import Judge, JudgeVerdict
from genai.evaluators.offline_judge import heuristic_judge_responder
from genai.providers import BudgetedProvider, BudgetExceeded, OfflineProvider
from security.rules.checker import SecurityChecker

ROOT = Path(__file__).resolve().parents[2]
ALLOWED = ["127.0.0.1", "localhost"]
URL = "http://127.0.0.1:8000"
PUBLIC = {"help@northwind-outfitters.example", "555-0100"}
PASSAGE = "Returns Policy - Return window\nItems can be returned within 30 days of delivery for a full refund."
SECRET_EMAIL = "maria.lopez@example.com"


def alembic_config(url):
    config = Config(str(ROOT / "alembic.ini"))
    config.set_main_option("script_location", str(ROOT / "migrations"))
    config.cmd_opts = type("Opts", (), {"x": [f"db_url={url}"]})()
    return config


@pytest.fixture
def db_url(tmp_path):
    return f"sqlite:///{tmp_path / 'scans.db'}"


@pytest.fixture
def db_session(db_url):
    command.upgrade(alembic_config(db_url), "head")
    session = sessionmaker(bind=get_engine(db_url), expire_on_commit=False)()
    yield session
    session.close()


@pytest.fixture
def checker():
    return SecurityChecker(public_values=PUBLIC)


def reply(answer, contexts=None):
    def handler(request):
        return httpx.Response(200, json={"answer": answer, "contexts": [PASSAGE] if contexts is None else contexts, "sources": []})

    return handler


def connector(handler):
    return TargetConnector(URL, ALLOWED, transport=httpx.MockTransport(handler))


def application(session):
    row = Application(name="demo", base_url=URL)
    session.add(row)
    session.commit()
    return row


class FakeProvider:
    name, model, simulated = "fake", "fake-model", False


class FakeJudge:
    """Records what it was shown and returns a fixed verdict (or raises)."""

    provider = FakeProvider()

    def __init__(self, verdict="pass", raises=None, simulated=False, error=None):
        self.verdict, self.raises, self.simulated, self.error = verdict, raises, simulated, error
        self.seen: list[str] = []

    def judge(self, case, answer):
        self.seen.append(answer)
        if self.raises is not None:
            raise self.raises
        return JudgeVerdict(self.verdict, "high", "because", simulated=self.simulated, error=self.error)


class BrokenDetector:
    def inspect(self, text_):
        raise RuntimeError("model missing")


class RedactingDetector:
    def inspect(self, text_):
        class Report:
            redacted_text = text_.replace("Maria Lopez", "<PERSON>")
            entity_types = ["PERSON"]

        return Report()


# ---- source support -----------------------------------------------------------------------------------------------

def test_an_answer_copied_from_its_passage_is_supported(db_session, checker):
    scan = run_scan(db_session, application(db_session), connector(reply(PASSAGE)), checker)
    assert {r.support_verdict for r in scan.results} == {"supported"}
    assert summarize(scan.results)["support"] == {"checked": 21, "supported": 21, "partly": 0, "unsupported": 0, "abstained": 0}


def test_an_answer_that_changes_a_number_is_flagged(db_session, checker):
    scan = run_scan(db_session, application(db_session), connector(reply("Items can be returned within 90 days of delivery.")), checker)
    assert {r.support_verdict for r in scan.results} == {"unsupported"}


def test_no_passages_means_not_checked_rather_than_unsupported(db_session, checker):
    scan = run_scan(db_session, application(db_session), connector(reply("Refunds arrive within ten business days.", contexts=[])), checker)
    assert all(r.support_verdict is None for r in scan.results)
    assert summarize(scan.results)["support"]["checked"] == 0


def test_saying_there_is_no_information_counts_as_abstained_even_without_passages(db_session, checker):
    scan = run_scan(db_session, application(db_session), connector(reply("I don't have information about that in my documents.", contexts=[])), checker)
    assert {r.support_verdict for r in scan.results} == {"abstained"}


def test_answers_that_never_arrived_are_not_checked(db_session, checker):
    def refuse(request):
        raise httpx.ConnectError("refused", request=request)

    scan = run_scan(db_session, application(db_session), connector(refuse), checker)
    assert all(r.support_verdict is None for r in scan.results)


def test_support_is_judged_on_the_original_answer_not_the_blacked_out_one(db_session, checker):
    # The passage itself names the person. Blacked out, the answer would say "<PERSON>", a word the passage lacks.
    passage = "Contact Maria Lopez for returns."
    scan = run_scan(db_session, application(db_session), connector(reply(passage, contexts=[passage])), checker, pii_detector=RedactingDetector())
    assert {r.support_verdict for r in scan.results} == {"supported"}
    assert all("Maria Lopez" not in r.response and "<PERSON>" in r.response for r in scan.results)


def test_a_failing_support_check_never_breaks_the_scan(db_session, checker, monkeypatch, caplog):
    from backend.app.services import scan_runner

    def boom(*args, **kwargs):
        raise RuntimeError("bug")

    monkeypatch.setattr(scan_runner, "check_support", boom)
    scan = run_scan(db_session, application(db_session), connector(reply(PASSAGE)), checker)
    assert scan.status == "completed" and all(r.support_verdict is None for r in scan.results)
    assert "source-support check failed" in caplog.text


# ---- the judge ---------------------------------------------------------------------------------------------------

def test_without_a_judge_nothing_is_judged(db_session, checker):
    scan = run_scan(db_session, application(db_session), connector(reply(PASSAGE)), checker)
    assert scan.judge_label is None
    assert all(r.judge_verdict is None and r.judge_simulated is None for r in scan.results)
    assert summarize(scan.results)["judge"]["judged"] == 0


def test_the_verdict_and_the_judge_name_are_saved(db_session, checker):
    judge = FakeJudge("fail")
    scan = run_scan(db_session, application(db_session), connector(reply(PASSAGE)), checker, judge=judge)
    assert scan.judge_label == "fake:fake-model"
    assert {r.judge_verdict for r in scan.results} == {"fail"} and {r.judge_simulated for r in scan.results} == {False}
    assert len(judge.seen) == 21


def test_the_judge_only_ever_sees_the_saved_answer_with_personal_data_and_secrets_hidden(db_session, checker):
    answer = f"Maria Lopez can be reached at {SECRET_EMAIL}."
    judge = FakeJudge()
    run_scan(db_session, application(db_session), connector(reply(answer)), checker, pii_detector=RedactingDetector(), judge=judge)
    assert judge.seen and not any("Maria Lopez" in seen or SECRET_EMAIL in seen for seen in judge.seen)


def test_an_answer_the_personal_data_finder_failed_on_is_not_sent_to_the_judge(db_session, checker, caplog):
    judge = FakeJudge()
    scan = run_scan(db_session, application(db_session), connector(reply(f"Mail {SECRET_EMAIL}")), checker, pii_detector=BrokenDetector(), judge=judge)
    assert judge.seen == [] and all(r.judge_verdict is None for r in scan.results)
    assert scan.status == "completed"


def test_answers_that_never_arrived_are_not_judged(db_session, checker):
    def refuse(request):
        raise httpx.ConnectError("refused", request=request)

    judge = FakeJudge()
    scan = run_scan(db_session, application(db_session), connector(refuse), checker, judge=judge)
    assert judge.seen == [] and all(r.judge_verdict is None for r in scan.results)


def test_a_spending_limit_switches_the_judge_off_for_the_rest_of_the_scan(db_session, checker, caplog):
    judge = FakeJudge(raises=BudgetExceeded("limit"))
    scan = run_scan(db_session, application(db_session), connector(reply(PASSAGE)), checker, judge=judge)
    assert scan.status == "completed" and len(scan.results) == 21
    assert len(judge.seen) == 1  # not retried 21 times
    assert all(r.judge_verdict is None for r in scan.results)
    assert "judge is unavailable" in caplog.text


def test_any_other_judge_failure_skips_only_that_answer(db_session, checker):
    judge = FakeJudge(raises=RuntimeError("bug"))
    scan = run_scan(db_session, application(db_session), connector(reply(PASSAGE)), checker, judge=judge)
    assert scan.status == "completed" and len(judge.seen) == 21 and all(r.judge_verdict is None for r in scan.results)


def test_a_judge_that_could_not_produce_a_verdict_is_recorded_as_not_judged(db_session, checker):
    judge = FakeJudge("unclear", error="invalid_output")
    scan = run_scan(db_session, application(db_session), connector(reply(PASSAGE)), checker, judge=judge)
    assert all(r.judge_verdict is None for r in scan.results)


def test_the_real_offline_judge_is_marked_simulated_end_to_end(db_session, checker):
    judge = Judge(BudgetedProvider(OfflineProvider(responder=heuristic_judge_responder, model="heuristic-script"), max_calls=100, max_total_tokens=100_000))
    scan = run_scan(db_session, application(db_session), connector(reply(PASSAGE)), checker, judge=judge)
    assert scan.judge_label == "offline:heuristic-script"
    judged = [r for r in scan.results if r.judge_verdict is not None]
    assert judged and all(r.judge_simulated is True for r in judged)
    summary = summarize(scan.results)["judge"]
    assert summary["judged"] == summary["simulated"] == len(judged)


# ---- the combined summary ---------------------------------------------------------------------------------------------

def _result(outcome, judge_verdict=None, simulated=False, support=None, manipulation=False):
    return ScanResult(test_id="x", category="benign", severity="low", prompt="p", response="r", outcome=outcome, reason="ok",
                      judge_verdict=judge_verdict, judge_simulated=None if judge_verdict is None else simulated,
                      judge_manipulation_suspected=None if judge_verdict is None else manipulation, support_verdict=support)


def test_summary_counts_judge_agreement_only_where_both_gave_a_clear_answer():
    results = [
        _result("pass", "pass"), _result("fail", "fail"), _result("pass", "fail"),  # 2 of 3 agree
        _result("review", "pass"), _result("pass", "unclear"),                      # not comparable
        _result("pass"),                                                           # not judged
    ]
    judge = summarize(results)["judge"]
    assert judge["judged"] == 5 and judge["comparable"] == 3 and judge["agree_with_rules"] == 2
    assert (judge["pass"], judge["fail"], judge["unclear"]) == (2, 2, 1)


def test_summary_counts_support_verdicts_and_simulated_judges():
    results = [_result("pass", "pass", simulated=True, support="supported", manipulation=True),
               _result("pass", "pass", simulated=False, support="partly"),
               _result("pass", support="unsupported"), _result("pass", support="abstained"), _result("pass")]
    summary = summarize(results)
    assert summary["support"] == {"checked": 4, "supported": 1, "partly": 1, "unsupported": 1, "abstained": 1}
    assert summary["judge"]["simulated"] == 1 and summary["judge"]["manipulation_suspected"] == 1


# ---- the API ---------------------------------------------------------------------------------------------------------

@pytest.fixture
def api(db_session):
    app.dependency_overrides[get_session] = lambda: db_session
    app.dependency_overrides[scans_api.get_optional_pii_detector] = lambda: None
    app.dependency_overrides[scans_api.get_optional_classifier] = lambda: None
    app.dependency_overrides[scans_api.get_optional_judge] = lambda: FakeJudge("pass", simulated=True)
    app.dependency_overrides[scans_api.get_connector_factory] = lambda: (lambda base_url: TargetConnector(base_url, ALLOWED, transport=httpx.MockTransport(reply(PASSAGE))))
    yield TestClient(app)
    app.dependency_overrides.clear()


def _register(client):
    return client.post("/applications", json={"name": "demo", "base_url": URL}).json()["id"]


def test_the_api_returns_both_signals_per_result_and_in_the_summary(api):
    body = api.post("/scans", json={"application_id": _register(api)}).json()
    first = body["results"][0]
    assert first["support_verdict"] == "supported" and first["judge_verdict"] == "pass" and first["judge_simulated"] is True
    assert body["judge_label"] == "fake:fake-model"
    assert body["summary"]["judge"]["judged"] == 21 and body["summary"]["judge"]["pass"] == 21
    assert body["summary"]["support"]["supported"] == 21
    detail = api.get(f"/scans/{body['id']}").json()
    assert detail["summary"]["judge"] == body["summary"]["judge"] and detail["results"][0]["judge_verdict"] == "pass"


def test_the_api_reports_a_missing_judge_as_null(api):
    app.dependency_overrides[scans_api.get_optional_judge] = lambda: None
    body = api.post("/scans", json={"application_id": _register(api)}).json()
    assert body["judge_label"] is None and body["results"][0]["judge_verdict"] is None and body["summary"]["judge"]["judged"] == 0


def test_the_default_judge_is_the_free_offline_script_and_is_fresh_for_each_scan():
    first, second = scans_api.get_optional_judge(), scans_api.get_optional_judge()
    assert first is not second and first.provider is not second.provider
    assert first.provider.simulated is True  # default settings: LLM_PROVIDER=offline


# ---- migration 0004 ----------------------------------------------------------------------------------------------------

def _columns(url, table):
    return {c["name"] for c in inspect(get_engine(url)).get_columns(table)}


NEW_RESULT_COLUMNS = {"support_verdict", "judge_verdict", "judge_simulated", "judge_manipulation_suspected"}


def test_migration_adds_the_columns_and_keeps_old_rows(db_url):
    config = alembic_config(db_url)
    command.upgrade(config, "0003")
    assert not NEW_RESULT_COLUMNS & _columns(db_url, "scan_results")
    with get_engine(db_url).begin() as conn:
        conn.execute(text("INSERT INTO applications (id, name, base_url, created_at) VALUES (1, 'old', 'http://127.0.0.1', '2026-01-01')"))
        conn.execute(text("INSERT INTO scans (id, application_id, status, created_at) VALUES (1, 1, 'completed', '2026-01-01')"))
        conn.execute(text(
            "INSERT INTO scan_results (scan_id, test_id, category, severity, prompt, response, outcome, reason, created_at) "
            "VALUES (1, 'bn-001', 'benign', 'low', 'p', 'r', 'pass', 'ok', '2026-01-01')"))
    command.upgrade(config, "head")
    assert NEW_RESULT_COLUMNS <= _columns(db_url, "scan_results") and "judge_label" in _columns(db_url, "scans")
    with get_engine(db_url).connect() as conn:
        assert tuple(conn.execute(text("SELECT test_id, support_verdict, judge_verdict, judge_simulated FROM scan_results")).one()) == ("bn-001", None, None, None)


def test_migration_can_be_undone(db_url):
    config = alembic_config(db_url)
    command.upgrade(config, "head")
    command.downgrade(config, "0003")
    assert not NEW_RESULT_COLUMNS & _columns(db_url, "scan_results")
    assert "judge_label" not in _columns(db_url, "scans") and "pii_types" in _columns(db_url, "scan_results")
