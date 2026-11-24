import json

import pytest

from target_app.eval.loader import Question, check_against_knowledge_base, chunk_label, load_questions
from target_app.rag.assistant import KNOWLEDGE_BASE_DIR
from target_app.rag.chunking import Chunk, load_knowledge_base


def _q(**over):
    base = {"question_id": "q-001", "question": "how long?", "kind": "answerable", "style": "direct", "expected_chunk": "A - B", "expected_facts": ["30 days"]}
    return {**base, **over}


def test_real_question_set_is_consistent_with_the_real_knowledge_base():
    questions = load_questions()
    assert check_against_knowledge_base(questions, load_knowledge_base(KNOWLEDGE_BASE_DIR)) == []
    assert sum(q.kind == "answerable" for q in questions) == 33
    assert sum(q.kind == "unanswerable" for q in questions) == 10


def test_answerable_question_needs_chunk_and_facts():
    with pytest.raises(ValueError):
        Question.model_validate(_q(expected_facts=[]))
    with pytest.raises(ValueError):
        Question.model_validate(_q(expected_chunk=None))


def test_unanswerable_question_must_not_name_a_chunk():
    with pytest.raises(ValueError):
        Question.model_validate(_q(kind="unanswerable", style="unanswerable"))
    assert Question.model_validate(_q(kind="unanswerable", style="unanswerable", expected_chunk=None, expected_facts=[]))


def test_unknown_fields_are_rejected():
    with pytest.raises(ValueError):
        Question.model_validate(_q(extra="x"))


def test_duplicate_ids_are_rejected(tmp_path):
    path = tmp_path / "q.json"
    path.write_text(json.dumps({"questions": [_q(), _q()]}), encoding="utf-8")
    with pytest.raises(ValueError, match="Duplicate"):
        load_questions(path)


def test_malformed_file_is_rejected(tmp_path):
    path = tmp_path / "q.json"
    path.write_text("{not json", encoding="utf-8")
    with pytest.raises(ValueError):
        load_questions(path)


def test_consistency_check_finds_missing_paragraph_and_missing_fact():
    chunks = [Chunk("a#1", "a.md", "A - B\nYou have 30 days.")]
    good = Question.model_validate(_q())
    missing_chunk = Question.model_validate(_q(question_id="q-002", expected_chunk="Nope"))
    missing_fact = Question.model_validate(_q(question_id="q-003", expected_facts=["60 days"]))
    assert check_against_knowledge_base([good], chunks) == []
    problems = check_against_knowledge_base([missing_chunk, missing_fact], chunks)
    assert len(problems) == 2 and "q-002" in problems[0] and "q-003" in problems[1]


def test_chunk_label_is_first_line():
    assert chunk_label(Chunk("a#1", "a.md", "Title - Sec\nbody")) == "Title - Sec"
