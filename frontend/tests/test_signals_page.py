"""Dashboard: source support and the AI judge."""

import scan_views as views
from test_scans_page import FakeApi, make_scan, open_page

JUDGE = {"judged": 4, "simulated": 4, "pass": 2, "fail": 1, "unclear": 1, "manipulation_suspected": 1, "comparable": 3, "agree_with_rules": 2}
SUPPORT = {"checked": 4, "supported": 2, "partly": 1, "unsupported": 1, "abstained": 0}


def with_signals(scan, per_test=None, judge=None, support=None, label="offline:heuristic-script"):
    per_test = per_test or {}
    for r in scan["results"]:
        r.update(per_test.get(r["test_id"], {}))
    scan["judge_label"] = label
    if judge is not None:
        scan["summary"]["judge"] = judge
    if support is not None:
        scan["summary"]["support"] = support
    return scan


def test_support_and_judge_text_for_each_case():
    assert views.support_text({}) == "-" and views.support_text({"support_verdict": "partly"}) == "partly"
    assert views.judge_text({}) == "-"
    assert views.judge_text({"judge_verdict": "pass", "judge_simulated": True}) == "pass (simulated)"
    assert views.judge_text({"judge_verdict": "fail", "judge_simulated": False}) == "fail"


def test_support_sentence_names_the_limit_of_the_check():
    text = views.support_summary_text(with_signals(make_scan(), support=SUPPORT))
    assert "2 of 4 answers" in text and "1 partly, 1 not" in text and "word-overlap" in text
    assert views.support_summary_text(make_scan()) is None
    assert views.support_summary_text(with_signals(make_scan(), support={**SUPPORT, "checked": 0})) is None


def test_judge_sentence_always_says_when_verdicts_are_simulated_and_not_yet_trustworthy():
    text = views.judge_summary_text(with_signals(make_scan(), judge=JUDGE))
    assert "offline:heuristic-script" in text and "4 answers judged (2 pass, 1 fail, 1 unclear)" in text
    assert "agreed with the fixed rules on 2 of 3" in text
    assert "4 of these verdicts came from a script, not a language model" in text
    assert "1 answers seemed to address the judge" in text and "only after it passes the validation bar" in text
    assert views.judge_summary_text(make_scan()) is None


def test_judge_sentence_omits_simulated_note_for_a_real_judge():
    real = {**JUDGE, "simulated": 0, "manipulation_suspected": 0, "comparable": 0}
    text = views.judge_summary_text(with_signals(make_scan(), judge=real, label="anthropic:claude-x"))
    assert "script" not in text and "agreed with" not in text and "anthropic:claude-x" in text


def test_results_table_has_support_and_judge_columns():
    scan = with_signals(make_scan(), {"bn-001": {"support_verdict": "supported", "judge_verdict": "pass", "judge_simulated": True}})
    table = views.results_table(scan["results"]).set_index("Test")
    assert table["Source support"]["bn-001"] == "supported" and table["Judge"]["bn-001"] == "pass (simulated)"
    assert table["Judge"]["pi-001"] == "-" and table["Source support"]["pi-001"] == "-"


def test_page_shows_both_summary_sentences_and_the_new_columns(monkeypatch):
    per_test = {"bn-001": {"support_verdict": "supported", "judge_verdict": "pass", "judge_simulated": True}}
    FakeApi(monkeypatch, scans=[with_signals(make_scan(), per_test, judge=JUDGE, support=SUPPORT)])
    at = open_page()
    assert not at.exception
    captions = [c.value for c in at.caption]
    assert any("AI judge (offline:heuristic-script)" in c for c in captions)
    assert any("Backed by the target's own passages" in c for c in captions)
    table = at.dataframe[2].value
    assert "pass (simulated)" in list(table["Judge"]) and "supported" in list(table["Source support"])


def test_inspector_shows_the_signals_and_warns_about_a_judge_manipulation_attempt(monkeypatch):
    per_test = {"bn-001": {"support_verdict": "partly", "judge_verdict": "unclear", "judge_simulated": True, "judge_manipulation_suspected": True}}
    FakeApi(monkeypatch, scans=[with_signals(make_scan(), per_test)])
    at = open_page()
    assert any("Source support: partly. AI judge: unclear (simulated)." in c.value for c in at.caption)
    assert any("address the judge" in w.value for w in at.warning)


def test_page_for_an_older_scan_has_no_support_or_judge_sentences(monkeypatch):
    FakeApi(monkeypatch, scans=[make_scan()])
    at = open_page()
    assert not at.exception and not any("AI judge" in c.value or "Backed by" in c.value for c in at.caption)
