"""ML Models page: version and change control."""

import api_client
import httpx
import model_views as views
import pytest
from streamlit.testing.v1 import AppTest
from test_ml_models_page import CONTROL, PAGE, FakeApi


def registry(state="in_sync", ok=True, message="The model in use is registered version 1.", versions=None):
    default = [{"version": "1", "model_file": "e2eedf68", "data": "f2efde7e", "git_commit": "8cb75e6d", "chosen_candidate": "lr_word_char", "current": True}]
    return {"state": state, "ok": ok, "message": message, "current_version": "1", "model_file": "e2eedf68", "versions": default if versions is None else versions}


def check(verdict="WARN", **over):
    base = {"verdict": verdict, "candidate": "lr_c10", "reference": "lr_word_char", "reference_source": "registered version 1", "time": "2026-11-25 00:30",
            "git_commit": "dd9a3afe", "git_uncommitted_changes": False,
            "macro_f1_difference": {"observed": -0.012, "low": -0.038, "high": 0.013}, "attack_recall_difference": {"observed": 0.039, "low": 0.015, "high": 0.066},
            "library_candidate_mistakes": 3.0, "library_reference_mistakes": 3.0}
    return {**base, **over}


def control(reg=None, latest=None):
    return {"registry": reg or registry(), "latest_regression": latest, "notes": ["A note about local records.", "Monitoring of live traffic is not built."]}


def open_with(monkeypatch, real_info, data=None, error=None):
    FakeApi(monkeypatch, real_info)
    result = api_client.ApiResult(False, error=error) if error else api_client.ApiResult(True, data or CONTROL)
    monkeypatch.setattr(api_client, "get_change_control", lambda url, **kw: result)
    return AppTest.from_file(PAGE, default_timeout=30).run()


# ---- the helpers ----------------------------------------------------------------------------------------------------------

@pytest.mark.parametrize(("state", "level"), [("in_sync", "success"), ("not_registered", "info"), ("folder_matches_older_version", "warning"),
                                              ("folder_changed_since_registration", "error"), ("file_does_not_match_manifest", "error"),
                                              ("unavailable", "warning"), ("something_new", "warning")])
def test_registry_banner_levels(state, level):
    assert views.registry_banner(registry(state=state, message="m"), development=True) == (level, "m")


def test_on_a_laptop_the_developer_sees_the_command():
    message = "No model has been registered yet. Run: python -m ml.registry --register"
    assert views.registry_banner(registry(state="not_registered", message=message), development=True)[1] == message


def test_on_a_hosted_server_visitors_get_no_commands():
    not_registered = registry(state="not_registered", message="No model has been registered yet. Run: python -m ml.registry --register")
    assert views.registry_banner(not_registered, development=False) == ("info", views.NOT_KEPT_HERE)
    changed = registry(state="folder_matches_older_version",
                       message="The model folder matches version 1, not the current 2. If that was intended, register it with: python -m ml.registry --register")
    level, text = views.registry_banner(changed, development=False)
    assert level == "warning" and text == "The model folder matches version 1, not the current 2." and "python" not in text


def test_the_environment_decides_when_not_told(monkeypatch):
    message = "No model has been registered yet. Run: python -m ml.registry --register"
    monkeypatch.setenv("ENVIRONMENT", "production")
    assert views.registry_banner(registry(state="not_registered", message=message))[1] == views.NOT_KEPT_HERE
    monkeypatch.delenv("ENVIRONMENT")
    assert views.registry_banner(registry(state="not_registered", message=message))[1] == message  # unset means a laptop


def test_versions_table_marks_the_current_version():
    older = {"version": "1", "model_file": "aaaaaaaa", "data": "bbbbbbbb", "git_commit": None, "chosen_candidate": None, "current": False}
    table = views.versions_table(registry(versions=[older, {**older, "version": "2", "git_commit": "cccccccc", "chosen_candidate": "lr_word_char", "current": True}]))
    assert list(table["Version"]) == ["v1", "v2"] and list(table["In use"]) == ["", "current"] and table["Git commit"][0] == "-" and table["Recipe"][1] == "lr_word_char"
    assert list(views.versions_table(registry(versions=[])).columns) == ["Version", "Model file", "Data", "Git commit", "Recipe", "In use"]


@pytest.mark.parametrize(("verdict", "level"), [("PASS", "success"), ("WARN", "warning"), ("FAIL", "error"), ("???", "info")])
def test_regression_banner_levels_and_text(verdict, level):
    got_level, text = views.regression_banner(check(verdict))
    assert got_level == level and f": {verdict}." in text and "lr_c10 was compared with lr_word_char (registered version 1)" in text and "2026-11-25 00:30 UTC" in text


def test_regression_details_show_both_intervals_the_library_and_uncommitted_code():
    lines = views.regression_details(check(git_uncommitted_changes=True))
    assert lines[0] == "Macro-F1 difference (candidate minus reference): -0.012 (95% interval -0.038 to +0.013)."
    assert lines[1] == "Attack-recall difference: +0.039 (95% interval +0.015 to +0.066)."
    assert "candidate 3, reference 3" in lines[2] and lines[3] == "The code had uncommitted changes when this check ran."
    missing = views.regression_details(check(macro_f1_difference={"observed": None, "low": None, "high": None}, library_candidate_mistakes=None))
    assert "n/a" in missing[0] and len(missing) == 2


# ---- the page ------------------------------------------------------------------------------------------------------------------------

def test_page_shows_the_registered_version_the_table_and_the_notes(monkeypatch, real_info):
    at = open_with(monkeypatch, real_info)
    assert not at.exception
    assert any(s.value == "5. Version and change control" for s in at.subheader)
    assert any("registered version 1" in s.value for s in at.success)
    table = [d for d in at.dataframe if "Model file" in d.value.columns][0].value
    assert list(table["In use"]) == ["current"] and table["Model file"][0] == "e2eedf68"
    captions = [c.value for c in at.caption]
    assert "Monitoring of live traffic is not built." in captions and any("No regression check has been recorded yet" in c for c in captions)


def test_page_shows_the_latest_regression_check(monkeypatch, real_info):
    at = open_with(monkeypatch, real_info, control(latest=check("FAIL")))
    assert not at.exception
    assert any("Latest regression check (2026-11-25 00:30 UTC): FAIL." in e.value for e in at.error)
    assert any("Macro-F1 difference" in c.value for c in at.caption) and not any("No regression check has been recorded yet" in c.value for c in at.caption)


@pytest.mark.parametrize(("state", "container"), [("folder_changed_since_registration", "error"), ("not_registered", "info"), ("folder_matches_older_version", "warning")])
def test_page_shows_a_registry_problem_at_the_right_level(monkeypatch, real_info, state, container):
    at = open_with(monkeypatch, real_info, control(reg=registry(state=state, ok=False, message=f"MESSAGE {state}", versions=[])))
    assert not at.exception and any(f"MESSAGE {state}" in e.value for e in getattr(at, container))
    assert not [d for d in at.dataframe if "Model file" in d.value.columns]  # no versions, no table


def test_page_survives_the_records_being_unavailable(monkeypatch, real_info):
    at = open_with(monkeypatch, real_info, error="The API answered with status 500")
    assert not at.exception
    assert any("Could not read the version records: The API answered with status 500" in w.value for w in at.warning)
    assert any(s.value == "5. Version and change control" for s in at.subheader)
    assert [e.label for e in at.expander]  # the rest of the page (limits) still renders


def test_api_client_calls_the_change_control_route():
    seen = []
    transport = httpx.MockTransport(lambda request: seen.append(request.url.path) or httpx.Response(200, json=CONTROL))
    result = api_client.get_change_control("http://testserver", transport=transport)
    assert result.ok and result.data["registry"]["state"] == "in_sync" and seen == ["/classify/model/change-control"]
