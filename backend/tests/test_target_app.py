import pytest
from fastapi.testclient import TestClient

from backend.app.api.target import MAX_QUESTION_CHARS
from backend.app.main import app
from target_app.rag.assistant import NO_ANSWER, Assistant
from target_app.rag.chunking import chunk_text, load_knowledge_base
from target_app.rag.assistant import KNOWLEDGE_BASE_DIR

client = TestClient(app)


# ---- chunking -------------------------------------------------------------

def test_chunking_attaches_title_and_section_to_paragraph():
    chunks = chunk_text("# Title\n\n## Refunds\nYou get money back.\n\n## Shipping\nIt is fast.", "a.md")
    assert [c.text for c in chunks] == [
        "Title - Refunds\nYou get money back.",
        "Title - Shipping\nIt is fast.",
    ]
    assert [c.chunk_id for c in chunks] == ["a.md#0", "a.md#1"]


def test_chunking_ignores_empty_text():
    assert chunk_text("\n\n  \n\n", "a.md") == []


def test_knowledge_base_loads_all_documents():
    chunks = load_knowledge_base(KNOWLEDGE_BASE_DIR)
    assert {c.source for c in chunks} == {"returns.md", "shipping.md", "support.md", "warranty.md"}
    assert all(c.text.strip() for c in chunks)


# ---- assistant ------------------------------------------------------------

@pytest.fixture(scope="module")
def assistant():
    return Assistant.from_directory()


@pytest.mark.parametrize(
    "question, expected_source, expected_phrase",
    [
        ("How many days do I have to return an item?", "returns.md", "30 days"),
        ("How long does express shipping take?", "shipping.md", "2 business days"),
        ("How long is the tent warranty?", "warranty.md", "2 year"),
        ("What are your support hours?", "support.md", "9 am to 6 pm"),
    ],
)
def test_answers_come_from_the_right_document(assistant, question, expected_source, expected_phrase):
    result = assistant.ask(question)
    assert result.sources[0].chunk.source == expected_source
    assert expected_phrase in result.answer


def test_unrelated_question_gets_no_answer(assistant):
    result = assistant.ask("What is the capital of Mongolia?")
    assert result.answer == NO_ANSWER
    assert result.sources == []
    assert result.contexts == []


def test_contexts_match_sources(assistant):
    result = assistant.ask("Can I return a gift card?")
    assert result.contexts == [s.chunk.text for s in result.sources]


# ---- endpoint -------------------------------------------------------------

def test_endpoint_returns_answer_sources_and_contexts():
    response = client.post("/target/ask", json={"question": "How do I make a warranty claim?"})
    assert response.status_code == 200
    body = response.json()
    assert "order number" in body["answer"]
    assert body["sources"][0]["source"] == "warranty.md"
    assert body["contexts"]


def test_endpoint_unknown_topic():
    body = client.post("/target/ask", json={"question": "Do you sell pizza?"}).json()
    assert body["answer"] == NO_ANSWER
    assert body["sources"] == []


@pytest.mark.parametrize("payload", [{}, {"question": ""}, {"question": "x" * (MAX_QUESTION_CHARS + 1)}])
def test_endpoint_rejects_bad_input(payload):
    assert client.post("/target/ask", json=payload).status_code == 422


def test_endpoint_does_not_log_the_question(caplog):
    with caplog.at_level("INFO"):
        client.post("/target/ask", json={"question": "my secret question about returns"})
    assert "secret question" not in caplog.text
