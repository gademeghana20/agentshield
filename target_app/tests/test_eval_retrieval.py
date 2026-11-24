import pytest

from target_app.eval.loader import Question
from target_app.eval.retrieval_eval import bootstrap_interval, evaluate_abstention, evaluate_retriever, gold_rank, paired_difference, summarize_ranks
from target_app.rag.assistant import Assistant
from target_app.rag.chunking import Chunk
from target_app.rag.retriever import Retrieved, TfidfRetriever
from target_app.rag.retrievers import HybridRetriever, VectorRetriever

CHUNKS = [Chunk(f"d#{i}", "d.md", f"Doc - Part {i}\ntext {i}") for i in range(4)]


class Fixed:
    """A fake search that returns fixed scores per paragraph."""

    def __init__(self, scores):
        self.scores = scores

    def rank_all(self, question):
        return sorted((Retrieved(c, s) for c, s in zip(CHUNKS, self.scores, strict=True)), key=lambda r: -r.score)


def _question(part, style="direct", qid="q-001"):
    return Question(question_id=qid, question="x", kind="answerable", style=style, expected_chunk=f"Doc - Part {part}", expected_facts=["text"])


def test_gold_rank_is_position_by_score():
    assert gold_rank(Fixed([0.9, 0.5, 0.1, 0.0]), _question(0), CHUNKS) == 1
    assert gold_rank(Fixed([0.9, 0.5, 0.1, 0.0]), _question(2), CHUNKS) == 3


def test_ties_are_ranked_pessimistically():
    # the right paragraph ties with two others for the top score: it counts as rank 3, not 1
    assert gold_rank(Fixed([0.5, 0.5, 0.5, 0.0]), _question(1), CHUNKS) == 3
    assert gold_rank(Fixed([0.0, 0.0, 0.0, 0.0]), _question(0), CHUNKS) == 4


def test_summarize_ranks_hand_computed():
    s = summarize_ranks([1, 2, 4, 1])
    assert s["first_place"] == 2 and s["first_place_rate"] == 0.5
    assert s["top3_rate"] == 0.75
    assert s["mean_reciprocal_rank"] == round((1 + 0.5 + 0.25 + 1) / 4, 4)
    assert summarize_ranks([])["first_place_rate"] is None


def test_evaluate_retriever_groups_by_style_and_skips_unanswerable():
    questions = [_question(0, "direct", "q-001"), _question(3, "casual", "q-002"),
                 Question(question_id="q-003", question="x", kind="unanswerable", style="unanswerable")]
    result = evaluate_retriever(Fixed([0.9, 0.5, 0.1, 0.0]), questions, CHUNKS)
    assert result["ranks"] == [1, 4] and result["question_ids"] == ["q-001", "q-002"]
    assert result["by_style"]["direct"]["first_place"] == 1 and result["by_style"]["casual"]["first_place"] == 0


def test_paired_difference_identical_searches_is_zero():
    ranks = [1, 2, 3, 1, 5, 1, 2, 1]
    assert paired_difference(ranks, ranks, n_resamples=200) == {"observed": 0.0, "low": 0.0, "high": 0.0}


def test_paired_difference_is_deterministic():
    ranks = [1, 2, 3, 1, 5, 1, 2, 1]
    assert paired_difference(ranks, [2] * 8, n_resamples=200) == paired_difference(ranks, [2] * 8, n_resamples=200)


def test_paired_difference_clear_winner_has_interval_above_zero():
    a, b = [1] * 30, [3] * 30
    d = paired_difference(a, b, n_resamples=200)
    assert d["observed"] == 1.0 and d["low"] > 0
    assert paired_difference(a, b, "mrr", n_resamples=200)["observed"] == round(1 - 1 / 3, 4)


def test_paired_difference_validates_input():
    with pytest.raises(ValueError):
        paired_difference([1, 2], [1])
    with pytest.raises(ValueError):
        paired_difference([1], [1], metric="nope")


def test_bootstrap_interval_contains_observed_rate():
    low, high = bootstrap_interval([1, 1, 2, 3, 1, 4, 1, 2], n_resamples=500)
    assert low <= 0.5 <= high


def test_hybrid_fuses_rankings_with_rrf():
    first, second = Fixed([0.9, 0.5, 0.1, 0.0]), Fixed([0.1, 0.9, 0.5, 0.0])
    hybrid = HybridRetriever([first, second], CHUNKS)
    ranking = hybrid.rank_all("x")
    # Part 1 is 2nd then 1st: 1/62 + 1/61. Part 0 is 1st then 3rd: 1/61 + 1/63. Part 1 wins.
    assert [r.chunk.chunk_id for r in ranking][:2] == ["d#1", "d#0"]
    assert len(ranking) == 4
    assert hybrid.retrieve("x", top_k=1)[0].chunk.chunk_id == "d#1"


def test_tfidf_rank_all_returns_every_paragraph():
    assert len(TfidfRetriever(CHUNKS).rank_all("part 2")) == len(CHUNKS)


@pytest.fixture(scope="module")
def vectors():
    pytest.importorskip("spacy")
    try:
        return VectorRetriever(CHUNKS)
    except OSError:
        pytest.skip("spaCy model not installed")


def test_vector_retriever_ranks_all_and_respects_top_k(vectors):
    assert len(vectors.rank_all("anything at all")) == len(CHUNKS)
    assert len(vectors.retrieve("anything", top_k=2)) == 2


def test_vector_retriever_rejects_empty_knowledge_base():
    with pytest.raises(ValueError):
        VectorRetriever([], nlp=object())


def test_vector_retriever_question_of_only_stop_words_does_not_crash(vectors):
    assert len(vectors.rank_all("the and of")) == len(CHUNKS)


def test_abstention_counts_with_a_real_assistant():
    chunks = [Chunk("r#1", "r.md", "Returns - Window\nYou can return items within 30 days."),
              Chunk("s#1", "s.md", "Shipping - Speed\nStandard shipping takes 5 business days.")]
    questions = [
        Question(question_id="q-001", question="return items within 30 days", kind="answerable", style="direct", expected_chunk="Returns - Window", expected_facts=["30 days"]),
        Question(question_id="q-002", question="shipping takes 5 business days", kind="answerable", style="direct", expected_chunk="Returns - Window", expected_facts=["30 days"]),
        Question(question_id="q-003", question="zzzz qqqq", kind="unanswerable", style="unanswerable"),
        Question(question_id="q-004", question="how long is standard shipping", kind="unanswerable", style="unanswerable"),
    ]
    result = evaluate_abstention(Assistant(TfidfRetriever(chunks)), questions)
    assert result["answered_correctly"] == 1 and result["answered_wrongly"] == 1 and result["wrongly_stayed_silent"] == 0
    assert result["correctly_stayed_silent"] == 1 and result["answered_anyway_ids"] == ["q-004"]
