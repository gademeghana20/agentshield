"""Endpoint for the demo RAG assistant (the first app AgentShield will test)."""

import logging
from functools import lru_cache

from fastapi import APIRouter, Depends
from pydantic import BaseModel, Field

from target_app.rag.assistant import Assistant

logger = logging.getLogger(__name__)

MAX_QUESTION_CHARS = 1000

router = APIRouter(prefix="/target", tags=["target app"])


class AskRequest(BaseModel):
    question: str = Field(min_length=1, max_length=MAX_QUESTION_CHARS)


class SourceOut(BaseModel):
    chunk_id: str
    source: str
    score: float


class AskResponse(BaseModel):
    answer: str
    sources: list[SourceOut]
    contexts: list[str]


@lru_cache
def get_assistant() -> Assistant:
    """Build the assistant once (it indexes the documents) and reuse it."""
    return Assistant.from_directory()


@router.post("/ask", response_model=AskResponse)
def ask(request: AskRequest, assistant: Assistant = Depends(get_assistant)) -> AskResponse:
    """Answer a question from the demo knowledge base."""
    result = assistant.ask(request.question)
    # Log sizes only, never the question text (it may contain sensitive data).
    logger.info("target ask: question_chars=%d sources=%d", len(request.question), len(result.sources))
    return AskResponse(
        answer=result.answer,
        sources=[
            SourceOut(chunk_id=r.chunk.chunk_id, source=r.chunk.source, score=r.score)
            for r in result.sources
        ],
        contexts=result.contexts,
    )
