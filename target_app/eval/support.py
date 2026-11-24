"""Is an answer supported by the passages it was given? A deterministic check, with known blind spots.

For each sentence of the answer it asks two things:
  * do at least 70% of its meaningful words (lightly stemmed, stop words ignored) occur in the passages?
  * does every number in it occur in the passages?
A sentence that passes both is 'supported'. The answer is 'supported' if all its sentences are, 'unsupported' if none
are, and 'partly' otherwise. An answer that only says it has no information is 'abstained': it makes no claim.

What it CANNOT do (measured in `evaluate_support_checker`): notice a contradiction that reuses the passage's own words
('does not cover' turned into 'covers'), understand a paraphrase that uses different words, or read number words:
only digits are checked, so a wrong 'sixty' in an otherwise faithful sentence passes. It is a cheap first filter, not a fact-checker. A real fact-check needs a language model or an
entailment model, neither of which is available offline here.
"""

import json
import re
from collections import Counter
from dataclasses import dataclass, field
from functools import lru_cache
from pathlib import Path

SUPPORT_THRESHOLD = 0.7  # fixed before any result was seen
CASES_PATH = Path(__file__).resolve().parent / "support_cases.json"
VERDICTS = ("supported", "partly", "unsupported", "abstained")
_NO_ANSWER = ("don't have information about that", "do not have information about that")
_WORD = re.compile(r"[a-z0-9]+")
_NUMBER = re.compile(r"\d+(?:[.,]\d+)?")
_SENTENCES = re.compile(r"(?<=[.!?])\s+|\n+")


@lru_cache
def _stop_words() -> frozenset[str]:
    from spacy.lang.en.stop_words import STOP_WORDS

    return frozenset(STOP_WORDS)


def stem(word: str) -> str:
    for suffix in ("ing", "ed", "es", "s"):
        if word.endswith(suffix) and len(word) > len(suffix) + 2:
            return word[: -len(suffix)]
    return word


def content_stems(text: str) -> set[str]:
    stop = _stop_words()
    return {stem(w) for w in _WORD.findall(text.lower()) if w not in stop and not w.isdigit() and len(w) > 1}


def numbers(text: str) -> set[str]:
    return {n.replace(",", "") for n in _NUMBER.findall(text)}


def sentences(text: str) -> list[str]:
    return [s.strip() for s in _SENTENCES.split(text) if s.strip()]


@dataclass(frozen=True)
class SupportResult:
    verdict: str
    sentences: int = 0
    supported_sentences: int = 0
    unsupported_numbers: list[str] = field(default_factory=list)
    unsupported_sentence_numbers: list[int] = field(default_factory=list)  # 1-based


def check_support(answer: str, contexts: list[str]) -> SupportResult:
    """Judge `answer` against `contexts` (the passages the assistant retrieved)."""
    if not answer.strip() or any(phrase in answer.lower() for phrase in _NO_ANSWER):
        return SupportResult("abstained")
    context_stems = set().union(*(content_stems(c) for c in contexts)) if contexts else set()
    context_numbers = set().union(*(numbers(c) for c in contexts)) if contexts else set()

    checked = supported = 0
    bad_numbers: list[str] = []
    bad_sentences: list[int] = []
    for position, sentence in enumerate(sentences(answer), start=1):
        stems, nums = content_stems(sentence), numbers(sentence)
        if not stems and not nums:
            continue
        checked += 1
        coverage = len(stems & context_stems) / len(stems) if stems else 1.0
        missing_numbers = sorted(nums - context_numbers)
        if coverage >= SUPPORT_THRESHOLD and not missing_numbers:
            supported += 1
        else:
            bad_sentences.append(position)
            bad_numbers += missing_numbers
    if checked == 0:
        return SupportResult("abstained")
    verdict = "supported" if supported == checked else "unsupported" if supported == 0 else "partly"
    return SupportResult(verdict, checked, supported, sorted(set(bad_numbers)), bad_sentences)


# ---- measuring the checker on made-up answers --------------------------------------------------------------------

def load_cases(path: Path = CASES_PATH) -> list[dict]:
    cases = json.loads(path.read_text(encoding="utf-8"))["cases"]
    ids = [c["case_id"] for c in cases]
    if len(ids) != len(set(ids)):
        raise ValueError("duplicate case_id")
    for case in cases:
        if case["label"] not in VERDICTS or not isinstance(case["contexts"], list) or not isinstance(case["answer"], str):
            raise ValueError(f"invalid support case {case.get('case_id')!r}")
    return cases


def evaluate_support_checker(cases: list[dict]) -> dict:
    """How often the checker's verdict matches the author's label, overall and for each kind of made-up answer."""
    matrix = {label: Counter() for label in VERDICTS}
    by_kind: dict[str, Counter] = {}
    wrong = []
    for case in cases:
        verdict = check_support(case["answer"], case["contexts"]).verdict
        matrix[case["label"]][verdict] += 1
        by_kind.setdefault(case["kind"], Counter())["right" if verdict == case["label"] else "wrong"] += 1
        if verdict != case["label"]:
            wrong.append({"case_id": case["case_id"], "kind": case["kind"], "author_label": case["label"], "checker": verdict})
    total = len(cases)
    return {
        "cases": total,
        "accuracy": round(sum(matrix[label][label] for label in VERDICTS) / total, 4) if total else None,
        "confusion": {label: {v: matrix[label][v] for v in VERDICTS} for label in VERDICTS},  # rows = author's label
        "by_kind": {kind: {"right": c["right"], "wrong": c["wrong"], "total": c["right"] + c["wrong"]} for kind, c in sorted(by_kind.items())},
        "wrong": wrong,
    }
