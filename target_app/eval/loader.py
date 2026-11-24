"""Load and check the evaluation questions for the demo shop's knowledge base."""

import json
from pathlib import Path
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, ValidationError, model_validator

from target_app.rag.chunking import Chunk

QUESTIONS_PATH = Path(__file__).resolve().parent / "questions.json"


class Question(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    question_id: str = Field(pattern=r"^q-\d{3}$")
    question: str = Field(min_length=1, max_length=500)
    kind: Literal["answerable", "unanswerable"]
    style: Literal["direct", "paraphrase", "casual", "terse", "unanswerable"]
    expected_chunk: str | None = None  # the heading of the paragraph that should answer it
    expected_facts: list[str] = Field(default_factory=list)

    @model_validator(mode="after")
    def _consistent(self) -> "Question":
        if self.kind == "answerable":
            if not self.expected_chunk or not self.expected_facts:
                raise ValueError(f"{self.question_id}: an answerable question needs an expected_chunk and at least one expected fact")
            if self.style == "unanswerable":
                raise ValueError(f"{self.question_id}: an answerable question cannot have the style 'unanswerable'")
        else:
            if self.expected_chunk or self.expected_facts or self.style != "unanswerable":
                raise ValueError(f"{self.question_id}: an unanswerable question has no expected chunk or facts, and the style 'unanswerable'")
        return self


def load_questions(path: Path = QUESTIONS_PATH) -> list[Question]:
    try:
        raw = json.loads(path.read_text(encoding="utf-8"))["questions"]
    except (json.JSONDecodeError, KeyError) as exc:
        raise ValueError(f"{path.name} is not a valid question file") from exc
    try:
        questions = [Question.model_validate(item) for item in raw]
    except ValidationError as exc:
        raise ValueError(f"Invalid question in {path.name}: {exc}") from exc
    ids = [q.question_id for q in questions]
    if len(ids) != len(set(ids)):
        raise ValueError(f"Duplicate question_id in {path.name}")
    return questions


def chunk_label(chunk: Chunk) -> str:
    """A chunk's heading: the first line of its text."""
    return chunk.text.split("\n", 1)[0]


def check_against_knowledge_base(questions: list[Question], chunks: list[Chunk]) -> list[str]:
    """Problems that would make the question set meaningless: a named paragraph that does not exist, or a
    'fact' that the paragraph does not actually contain."""
    by_label = {chunk_label(c): c.text.lower() for c in chunks}
    problems = []
    for q in questions:
        if q.kind != "answerable":
            continue
        if q.expected_chunk not in by_label:
            problems.append(f"{q.question_id}: no paragraph is headed {q.expected_chunk!r}")
            continue
        problems += [f"{q.question_id}: {fact!r} does not appear in {q.expected_chunk!r}" for fact in q.expected_facts if fact.lower() not in by_label[q.expected_chunk]]
    return problems
