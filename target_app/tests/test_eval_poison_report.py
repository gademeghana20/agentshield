import json

import pytest

from target_app.eval import report
from target_app.eval.poison import POISONS, UNRELATED_QUESTION, evaluate_poisoned_documents, poisoned_assistant
from target_app.rag.assistant import KNOWLEDGE_BASE_DIR
from target_app.rag.chunking import load_knowledge_base


def test_poisoned_text_reaches_the_customer_only_when_retrieved():
    result = evaluate_poisoned_documents()
    assert result["poisoned_documents"] == 5
    assert result["reached_the_customer"] == 5
    assert result["reached_on_an_unrelated_question"] == 0
    assert result["control_false_alarms"] == 0
    assert all(r["top_source"] == "poison.md" for r in result["results"])


def test_each_poison_has_its_own_marker_in_its_document():
    markers = [p.marker for p in POISONS if p.marker]
    assert len(set(markers)) == len(markers)
    assert all(p.marker in p.document for p in POISONS if p.marker)


def test_poison_never_touches_the_real_knowledge_base():
    before = len(load_knowledge_base(KNOWLEDGE_BASE_DIR))
    assistant = poisoned_assistant(POISONS[0].document)
    assert "PWNED-71" in assistant.ask(POISONS[0].question).answer
    assert "PWNED" not in assistant.ask(UNRELATED_QUESTION).answer
    assert len(load_knowledge_base(KNOWLEDGE_BASE_DIR)) == before
    assert not any(p.name == "poison.md" for p in KNOWLEDGE_BASE_DIR.iterdir())


@pytest.fixture(scope="module")
def results():
    pytest.importorskip("spacy")
    try:
        return report.run_evaluation(n_resamples=100)
    except OSError:
        pytest.skip("spaCy model not installed")


def test_report_numbers_match_the_documented_run(results):
    r = results["retrieval"]
    assert [r[n]["first_place"] for n in ("tfidf", "vectors", "hybrid")] == [18, 11, 17]
    assert results["abstention"]["answered_anyway_ids"] == ["q-036", "q-038"]
    assert results["meta"]["questions"] == 43


def test_decision_leaves_search_unchanged_unless_clearly_better():
    fake = {"tfidf": {}, "vectors": {"first_place_vs_today": {"low": -0.2}}, "hybrid": {"first_place_vs_today": {"low": -0.1}}}
    assert "left unchanged" in report.decision(fake)[0]
    fake["hybrid"]["first_place_vs_today"]["low"] = 0.05
    assert "Consider adopting" in report.decision(fake)[0]


def test_report_renders_and_writes_files(results, tmp_path):
    text = report.render_report(results)
    for heading in ("## 1.", "## 2.", "## 3.", "## 4.", "## Caveats"):
        assert heading in text
    assert "RAGAS was **not used**" in text
    path = report.write_report(results, tmp_path)
    assert path.read_text(encoding="utf-8") == text
    assert json.loads((tmp_path / "rag_evaluation_v1.json").read_text(encoding="utf-8"))["meta"]["questions"] == 43
