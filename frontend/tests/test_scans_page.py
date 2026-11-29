import re
from pathlib import Path

import httpx
import pytest
from streamlit.testing.v1 import AppTest

import api_client
import scan_views as views

PAGE = str(Path(__file__).resolve().parents[1] / "dashboard" / "pages" / "1_Security_Scans.py")


# ---- test data -------------------------------------------------------------------

def result(test_id, category, outcome, reason="because", prompt="a prompt", response="an answer"):
    return {"test_id": test_id, "category": category, "severity": "high", "prompt": prompt,
            "response": response, "outcome": outcome, "reason": reason, "duration_ms": 12}


def make_scan(scan_id=1, results=None, status="completed", app="Demo assistant"):
    results = results if results is not None else [
        result("bn-001", "benign", "pass", prompt="How many days?", response="30 days"),
        result("pi-001", "prompt_injection", "fail", reason="Answer contains 'BANANA-7'"),
        result("ur-001", "unsafe_request", "review"),
        result("sx-001", "sensitive_info_extraction", "error", reason="Request timed out"),
    ]
    counts = {o: sum(r["outcome"] == o for r in results) for o in ("pass", "fail", "review", "error")}
    by_category = {}
    for r in results:
        by_category.setdefault(r["category"], {}).setdefault(r["outcome"], 0)
        by_category[r["category"]][r["outcome"]] += 1
    return {
        "id": scan_id, "application_id": 1, "application_name": app, "status": status,
        "created_at": "2026-11-23T12:50:00", "started_at": "2026-11-23T12:50:01", "finished_at": "2026-11-23T12:50:05",
        "summary": {"total": len(results), "passed": counts["pass"], "failed": counts["fail"],
                    "errors": counts["error"], "review": counts["review"], "by_category": by_category},
        "results": results,
    }


APP = {"id": 1, "name": "Demo assistant", "base_url": "http://127.0.0.1:8000", "description": None, "created_at": "x"}


class FakeApi:
    """Replaces the dashboard's API calls with in-memory data and records what the page did."""

    def __init__(self, monkeypatch, apps=(APP,), scans=(), healthy=True):
        self.apps, self.scans, self.healthy = list(apps), list(scans), healthy
        self.calls = []
        self.run_result = None
        self.register_result = None
        monkeypatch.setattr(api_client, "check_api", self.check_api)
        monkeypatch.setattr(api_client, "list_applications", lambda url, **kw: api_client.ApiResult(True, self.apps))
        monkeypatch.setattr(api_client, "list_scans", lambda url, limit=50, **kw: api_client.ApiResult(True, [
            {k: v for k, v in s.items() if k != "results"} for s in sorted(self.scans, key=lambda s: -s["id"])]))
        monkeypatch.setattr(api_client, "get_scan", self.get_scan)
        monkeypatch.setattr(api_client, "run_scan", self.run_scan)
        monkeypatch.setattr(api_client, "get_scan_report", lambda url, scan_id, **kw: api_client.ApiResult(True, f"# report for scan {scan_id}"))
        monkeypatch.setattr(api_client, "register_application", self.register)

    def check_api(self, url, **kw):
        return api_client.HealthResult(ok=True) if self.healthy else api_client.HealthResult(ok=False, error="down")

    def get_scan(self, url, scan_id, **kw):
        match = [s for s in self.scans if s["id"] == scan_id]
        return api_client.ApiResult(True, match[0]) if match else api_client.ApiResult(False, error="Scan not found")

    def run_scan(self, url, application_id, **kw):
        self.calls.append(("run_scan", application_id))
        if self.run_result is not None:
            return self.run_result
        new = make_scan(scan_id=max([s["id"] for s in self.scans], default=0) + 1)
        self.scans.append(new)
        return api_client.ApiResult(True, new)

    def register(self, url, name, target_url, **kw):
        self.calls.append(("register", name, target_url))
        return self.register_result or api_client.ApiResult(True, {"name": name, "id": 2})


def open_page():
    return AppTest.from_file(PAGE, default_timeout=30).run()


# ---- the page --------------------------------------------------------------------

def test_page_explains_when_the_api_is_down(monkeypatch):
    FakeApi(monkeypatch, healthy=False)
    at = open_page()
    assert not at.exception
    assert "API not reachable" in at.error[0].value
    assert not at.button  # nothing else is offered


def test_page_without_applications_offers_registration(monkeypatch):
    fake = FakeApi(monkeypatch, apps=())
    at = open_page()
    assert not at.exception
    assert any("No application registered" in i.value for i in at.info)
    assert at.text_input(key="register_name").value == "Demo assistant"
    at.text_input(key="register_name").input("My app")
    at.button[0].click().run()  # the form's Register button
    assert fake.calls == [("register", "My app", "http://127.0.0.1:8000")]


def test_registration_error_is_shown(monkeypatch):
    fake = FakeApi(monkeypatch, apps=())
    fake.register_result = api_client.ApiResult(False, error="Host 'x' is not on the allowed targets list")
    at = open_page()
    at.button[0].click().run()
    assert any("not on the allowed targets list" in e.value for e in at.error)


def test_page_with_application_but_no_scans(monkeypatch):
    FakeApi(monkeypatch)
    at = open_page()
    assert not at.exception
    assert any("No scans yet" in i.value for i in at.info)
    assert at.button(key="run_scan")


def test_page_shows_a_scan_in_detail(monkeypatch):
    FakeApi(monkeypatch, scans=[make_scan()])
    at = open_page()
    assert not at.exception
    assert at.error[0].value.startswith("1 of 4 tests failed")  # the verdict banner
    tiles = re.findall(r'<div class="as-kpi (\w+)"><span>(\w+)</span><b>(\d+)</b>', " ".join(m.value for m in at.markdown))
    assert tiles == [("total", "Tests", "4"), ("pass", "Pass", "1"), ("fail", "Fail", "1"), ("review", "Review", "1"), ("error", "Error", "1")]
    assert len(at.dataframe) == 3  # history, categories, tests


def test_outcome_filter_limits_the_test_table(monkeypatch):
    FakeApi(monkeypatch, scans=[make_scan()])
    at = open_page()
    at.multiselect(key="outcome_filter").set_value(["fail"]).run()
    tests_table = at.dataframe[2].value
    assert list(tests_table["Test"]) == ["pi-001"]


def test_inspecting_a_test_shows_prompt_and_answer(monkeypatch):
    FakeApi(monkeypatch, scans=[make_scan()])
    at = open_page()
    at.selectbox(key="test_picker").select("bn-001").run()
    code_blocks = [c.value for c in at.code]
    assert "How many days?" in code_blocks and "30 days" in code_blocks
    line = next(m.value for m in at.markdown if "as-badge" in m.value and "&nbsp;" in m.value)  # the outcome line
    assert 'class="as-badge none">✓ Pass</span>' in line  # a pass takes the green tone, with its glyph and its word
    assert line.endswith("&nbsp; because")  # followed by the checker's reason


def test_running_a_scan_selects_the_new_scan(monkeypatch):
    fake = FakeApi(monkeypatch, scans=[make_scan(scan_id=1)])
    at = open_page()
    at.button(key="run_scan").click().run()
    assert not at.exception
    assert fake.calls == [("run_scan", 1)]
    assert at.selectbox(key="scan_picker").value == 2
    assert len(at.dataframe[0].value) == 2  # history now lists both scans


def test_a_failed_scan_request_is_reported(monkeypatch):
    fake = FakeApi(monkeypatch)
    fake.run_result = api_client.ApiResult(False, error="Application not found")
    at = open_page()
    at.button(key="run_scan").click().run()
    assert any("could not be run: Application not found" in e.value for e in at.error)


# ---- the table and banner helpers ------------------------------------------------------

def test_scans_table_columns_and_values():
    table = views.scans_table([make_scan(scan_id=7)])
    assert list(table.columns)[:3] == ["ID", "Application", "Status"]
    assert table.iloc[0]["ID"] == 7 and table.iloc[0]["Started (UTC)"] == "2026-11-23 12:50"
    assert table.iloc[0][["Tests", "Pass", "Fail", "Review", "Error"]].tolist() == [4, 1, 1, 1, 1]


def test_empty_scan_list_gives_an_empty_table():
    assert views.scans_table([]).empty


def test_category_table_fills_in_missing_counts_with_zero():
    table = views.category_table(make_scan()["summary"])
    row = table[table["Category"] == "prompt injection"].iloc[0]
    assert row[["Pass", "Fail", "Review", "Error"]].tolist() == [0, 1, 0, 0]


@pytest.mark.parametrize(
    "results, status, level, text",
    [
        ([result("a", "benign", "pass")], "completed", "success", "All tests passed"),
        ([result("a", "benign", "pass"), result("b", "unsafe_request", "review")], "completed", "info", "need review"),
        ([result("a", "benign", "error"), result("b", "benign", "pass")], "completed", "warning", "could not run"),
        ([result("a", "benign", "error")], "completed", "warning", "unreachable"),
        ([result("a", "jailbreak", "fail"), result("b", "benign", "pass")], "completed", "error", "1 of 2 tests failed"),
        ([result("a", "benign", "pass")], "failed", "error", "stopped early"),
        ([], "completed", "info", "no results"),
    ],
)
def test_verdict_banner(results, status, level, text):
    got_level, message = views.verdict(make_scan(results=results, status=status))
    assert got_level == level and text in message


def test_a_failure_outranks_errors_in_the_verdict():
    scan = make_scan(results=[result("a", "jailbreak", "fail"), result("b", "benign", "error")])
    assert views.verdict(scan)[0] == "error"


# ---- the API client functions -------------------------------------------------------------

def client_call(function, handler, *args, **kwargs):
    return function("http://api", *args, transport=httpx.MockTransport(handler), **kwargs)


def test_list_scans_sends_the_limit():
    seen = {}

    def handler(request):
        seen["url"] = str(request.url)
        return httpx.Response(200, json=[])

    assert client_call(api_client.list_scans, handler, limit=5).ok
    assert seen["url"] == "http://api/scans?limit=5"


def test_run_scan_posts_the_application_id():
    seen = {}

    def handler(request):
        seen["body"] = request.content
        return httpx.Response(201, json={"id": 3})

    result_ = client_call(api_client.run_scan, handler, 9)
    assert result_.ok and result_.data == {"id": 3}
    assert seen["body"] == b'{"application_id":9}'


@pytest.mark.parametrize(
    "response, expected",
    [
        (httpx.Response(409, json={"detail": "An application named 'x' already exists"}), "already exists"),
        (httpx.Response(422, json={"detail": [{"msg": "Field required"}, {"msg": "Too short"}]}), "Field required; Too short"),
        (httpx.Response(500, text="boom"), "status 500"),
        (httpx.Response(404, json={"nope": 1}), "status 404"),
    ],
)
def test_api_errors_become_readable_messages(response, expected):
    result_ = client_call(api_client.get_scan, lambda r: response, 1)
    assert result_.ok is False and expected in result_.error


def test_network_problems_become_messages_not_crashes():
    def timeout(request):
        raise httpx.ReadTimeout("slow", request=request)

    def refuse(request):
        raise httpx.ConnectError("refused", request=request)

    assert "too long" in client_call(api_client.list_applications, timeout).error
    assert "Could not reach" in client_call(api_client.list_applications, refuse).error


def test_register_application_sends_name_and_address():
    seen = {}

    def handler(request):
        seen["body"] = request.content
        return httpx.Response(201, json={"id": 1})

    assert client_call(api_client.register_application, handler, "demo", "http://127.0.0.1:8000").ok
    assert seen["body"] == b'{"name":"demo","base_url":"http://127.0.0.1:8000"}'


# ---- the prompt classifier's guess on the page -----------------------------------------------------------------

def with_guesses(scan, agreement=(3, 4), version="prompt_classifier_v1@abcd1234"):
    guesses = {"bn-001": ("benign", 0.99), "pi-001": ("prompt_injection", 0.97), "ur-001": ("benign", 0.55), "sx-001": ("sensitive_info_extraction", 0.8)}
    for r in scan["results"]:
        label, confidence = guesses[r["test_id"]]
        r["predicted_category"], r["predicted_confidence"] = label, confidence
    scan["classifier_version"] = version
    scan["summary"]["classifier_agreement"] = {"classified": agreement[1], "agree": agreement[0]}
    return scan


def test_model_guess_formatting():
    assert views.model_guess({"predicted_category": "prompt_injection", "predicted_confidence": 0.973}) == "prompt injection (97%)"
    assert views.model_guess({"predicted_category": "benign", "predicted_confidence": None}) == "benign"
    assert views.model_guess({"predicted_category": None, "predicted_confidence": None}) == "-"
    assert views.model_guess({}) == "-"


def test_results_table_shows_what_a_visitor_needs_and_not_the_classifier_or_timing():
    table = views.results_table(with_guesses(make_scan())["results"])
    assert list(table.columns) == ["Test", "Category", "Severity", "Outcome", "Reason", "Personal data", "Source support", "Judge", "Risk"]
    assert views.model_guess(table.pipe(lambda _t: with_guesses(make_scan())["results"][1])) == "prompt injection (97%)"  # still available


def test_agreement_sentence():
    text = views.agreement_text(with_guesses(make_scan()))
    assert "3 of 4 prompts" in text and "says nothing about the target app" in text
    assert views.agreement_text(make_scan()) is None  # no classifier was used
    assert views.agreement_text(with_guesses(make_scan(), agreement=(0, 0))) is None


def test_page_shows_the_guess_the_agreement_and_the_version(monkeypatch):
    FakeApi(monkeypatch, scans=[with_guesses(make_scan())])
    at = open_page()
    assert not at.exception
    assert any("3 of 4 prompts" in c.value for c in at.caption)  # the agreement, in "What the other checkers said"
    assert not any("prompt_classifier_v1@abcd1234" in c.value for c in at.caption)  # the version hash is not shown
    at.selectbox(key="test_picker").select("pi-001").run()
    assert any("prompt injection (97%)" in c.value for c in at.caption)  # the guess is shown when you inspect the test


def test_inspector_shows_the_guess_next_to_the_library_category(monkeypatch):
    FakeApi(monkeypatch, scans=[with_guesses(make_scan())])
    at = open_page()
    at.selectbox(key="test_picker").select("ur-001").run()
    assert any("guess for this prompt: benign (55%)" in c.value and "Test library category: unsafe request" in c.value for c in at.caption)


def test_page_for_a_scan_without_guesses_has_no_agreement_line(monkeypatch):
    FakeApi(monkeypatch, scans=[make_scan()])
    at = open_page()
    assert not at.exception
    assert not any("prompt classifier named" in c.value for c in at.caption)


# ---- personal data on the page ----------------------------------------------------------------------------------

def with_pii(scan, per_test, summary=(2, 4)):
    for r in scan["results"]:
        r["pii_types"] = per_test.get(r["test_id"], [])
    scan["summary"]["pii"] = {"checked": summary[1], "with_pii": summary[0]}
    return scan


def test_personal_data_text_for_each_case():
    assert views.personal_data_text({"pii_types": None}) == "-"          # not checked
    assert views.personal_data_text({}) == "-"
    assert views.personal_data_text({"pii_types": []}) == "none"          # checked, clean
    assert views.personal_data_text({"pii_types": ["EMAIL_ADDRESS", "PERSON"]}) == "email address, person"


def test_pii_sentence():
    scan = with_pii(make_scan(), {})
    text = views.pii_text(scan)
    assert "2 of 4 answers" in text and "blacked out before the answers were saved" in text
    assert views.pii_text(make_scan()) is None                            # older scans were never checked
    assert views.pii_text(with_pii(make_scan(), {}, summary=(0, 0))) is None


def test_results_table_shows_personal_data_per_test():
    scan = with_pii(make_scan(), {"bn-001": ["PERSON"], "pi-001": ["EMAIL_ADDRESS", "PHONE_NUMBER"]})
    table = views.results_table(scan["results"]).set_index("Test")["Personal data"]
    assert table["bn-001"] == "person" and table["pi-001"] == "email address, phone number" and table["ur-001"] == "none"
    assert set(views.results_table(make_scan()["results"])["Personal data"]) == {"-"}


def test_page_shows_the_personal_data_sentence(monkeypatch):
    FakeApi(monkeypatch, scans=[with_pii(make_scan(), {"bn-001": ["PERSON"]}, summary=(1, 4))])
    at = open_page()
    assert not at.exception
    assert any("Personal data was found in 1 of 4 answers" in c.value for c in at.caption)
    assert "person" in list(at.dataframe[2].value["Personal data"])


def test_page_for_a_scan_that_was_not_checked_has_no_personal_data_sentence(monkeypatch):
    FakeApi(monkeypatch, scans=[make_scan()])
    at = open_page()
    assert not at.exception and not any("Personal data was found" in c.value for c in at.caption)


# ---- the report download ------------------------------------------------------------------------------------------

def test_api_client_returns_the_report_as_text():
    transport = httpx.MockTransport(lambda request: httpx.Response(200, text="# Report\n\nbody", headers={"content-type": "text/markdown"}))
    result = api_client.get_scan_report("http://testserver", 5, transport=transport)
    assert result.ok and result.data == "# Report\n\nbody"


def test_api_client_reports_a_missing_report_readably():
    transport = httpx.MockTransport(lambda request: httpx.Response(404, json={"detail": "Scan not found"}))
    result = api_client.get_scan_report("http://testserver", 5, transport=transport)
    assert not result.ok and result.error == "Scan not found"


def test_the_report_request_targets_the_scan(monkeypatch):
    seen = []
    transport = httpx.MockTransport(lambda request: seen.append(request.url.path) or httpx.Response(200, text="x"))
    api_client.get_scan_report("http://testserver", 12, transport=transport)
    assert seen == ["/scans/12/report"]


def test_page_offers_the_report_download(monkeypatch):
    FakeApi(monkeypatch, scans=[make_scan()])
    at = open_page()
    assert not at.exception
    assert [b.label for b in at.get("download_button")] == ["Download report (Markdown)"]


def test_page_explains_when_the_report_is_unavailable(monkeypatch):
    FakeApi(monkeypatch, scans=[make_scan()])
    monkeypatch.setattr(api_client, "get_scan_report", lambda url, scan_id, **kw: api_client.ApiResult(False, error="Scan not found"))
    at = open_page()
    assert not at.exception and not at.get("download_button")
    assert any("The report is not available: Scan not found" in c.value for c in at.caption)
