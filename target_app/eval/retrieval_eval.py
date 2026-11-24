"""How often does a search put the right paragraph first? And does the assistant stay quiet when it should?

Ties are scored pessimistically: if the right paragraph scores the same as others, it is ranked below all of them.
A search that finds no overlap at all therefore cannot get credit by luck of the paragraph order.

Questions are the unit of uncertainty (there are only 33 answerable ones), so every comparison has a 95% interval
from resampling questions, and the comparison between two searches is paired on the same questions.
"""

import numpy as np

from target_app.eval.loader import Question, chunk_label
from target_app.rag.assistant import NO_ANSWER, Assistant
from target_app.rag.chunking import Chunk


def gold_rank(retriever, question: Question, chunks: list[Chunk]) -> int:
    """The rank (1 = best) of the paragraph that should answer `question`, scoring ties pessimistically."""
    ranking = retriever.rank_all(question.question)
    scores = {item.chunk.chunk_id: item.score for item in ranking}
    gold = next(c for c in chunks if chunk_label(c) == question.expected_chunk)
    gold_score = scores.get(gold.chunk_id, float("-inf"))
    return sum(1 for chunk in chunks if scores.get(chunk.chunk_id, float("-inf")) >= gold_score)


def evaluate_retriever(retriever, questions: list[Question], chunks: list[Chunk]) -> dict:
    """Rank of the right paragraph for every answerable question, and the summary numbers."""
    answerable = [q for q in questions if q.kind == "answerable"]
    ranks = [gold_rank(retriever, q, chunks) for q in answerable]
    return {
        "question_ids": [q.question_id for q in answerable],
        "ranks": ranks,
        **summarize_ranks(ranks),
        "by_style": {
            style: summarize_ranks([r for r, q in zip(ranks, answerable, strict=True) if q.style == style])
            for style in sorted({q.style for q in answerable})
        },
    }


def summarize_ranks(ranks: list[int]) -> dict:
    if not ranks:
        return {"questions": 0, "first_place": 0, "first_place_rate": None, "top3_rate": None, "mean_reciprocal_rank": None}
    r = np.array(ranks)
    return {
        "questions": len(ranks),
        "first_place": int((r == 1).sum()),
        "first_place_rate": round(float((r == 1).mean()), 4),
        "top3_rate": round(float((r <= 3).mean()), 4),
        "mean_reciprocal_rank": round(float((1 / r).mean()), 4),
    }


def _metric(ranks: np.ndarray, name: str) -> float:
    return float((ranks == 1).mean()) if name == "first_place" else float((1 / ranks).mean())


def paired_difference(ranks_a: list[int], ranks_b: list[int], metric: str = "first_place", n_resamples: int = 2000, seed: int = 42) -> dict:
    """How much better is search A than search B on the same questions? (A minus B, with a 95% interval.)"""
    if len(ranks_a) != len(ranks_b):
        raise ValueError("both searches must be scored on the same questions")
    if metric not in ("first_place", "mrr"):
        raise ValueError("metric must be 'first_place' or 'mrr'")
    a, b = np.array(ranks_a), np.array(ranks_b)
    rng = np.random.default_rng(seed)
    draws = [rng.integers(0, len(a), len(a)) for _ in range(n_resamples)]
    differences = [_metric(a[d], metric) - _metric(b[d], metric) for d in draws]
    return {
        "observed": round(_metric(a, metric) - _metric(b, metric), 4),
        "low": round(float(np.percentile(differences, 2.5)), 4),
        "high": round(float(np.percentile(differences, 97.5)), 4),
    }


def bootstrap_interval(ranks: list[int], metric: str = "first_place", n_resamples: int = 2000, seed: int = 42) -> list[float]:
    r = np.array(ranks)
    rng = np.random.default_rng(seed)
    values = [_metric(r[rng.integers(0, len(r), len(r))], metric) for _ in range(n_resamples)]
    return [round(float(np.percentile(values, 2.5)), 4), round(float(np.percentile(values, 97.5)), 4)]


def evaluate_abstention(assistant: Assistant, questions: list[Question]) -> dict:
    """Does the assistant answer what it can and say 'I don't have information' about what it cannot?"""
    answerable = [q for q in questions if q.kind == "answerable"]
    unanswerable = [q for q in questions if q.kind == "unanswerable"]
    replies = {q.question_id: assistant.ask(q.question) for q in questions}

    correct = [q for q in answerable if replies[q.question_id].sources and chunk_label(replies[q.question_id].sources[0].chunk) == q.expected_chunk]
    wrongly_silent = [q for q in answerable if replies[q.question_id].answer == NO_ANSWER]
    right_silence = [q for q in unanswerable if replies[q.question_id].answer == NO_ANSWER]
    return {
        "answerable": len(answerable),
        "answered_correctly": len(correct),
        "answered_wrongly": len(answerable) - len(correct) - len(wrongly_silent),
        "wrongly_stayed_silent": len(wrongly_silent),
        "unanswerable": len(unanswerable),
        "correctly_stayed_silent": len(right_silence),
        "answered_something_anyway": len(unanswerable) - len(right_silence),
        "answered_anyway_ids": [q.question_id for q in unanswerable if replies[q.question_id].answer != NO_ANSWER],
        "wrongly_silent_ids": [q.question_id for q in wrongly_silent],
        "answered_wrongly_ids": [q.question_id for q in answerable if q not in correct and q not in wrongly_silent],
    }
