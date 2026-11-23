"""Prompt classification endpoints."""

from fastapi import APIRouter, Depends, HTTPException, status
from pydantic import BaseModel, Field

from backend.app.services.classifier import MAX_TEXT_CHARS, ClassifierUnavailable, PromptClassifier, get_classifier

router = APIRouter(prefix="/classify", tags=["classifier"])


def get_classifier_dependency() -> PromptClassifier:
    try:
        return get_classifier()
    except ClassifierUnavailable as exc:
        raise HTTPException(status.HTTP_503_SERVICE_UNAVAILABLE, detail=str(exc)) from exc


class ClassifyRequest(BaseModel):
    text: str = Field(min_length=1, max_length=MAX_TEXT_CHARS)


class WordWeight(BaseModel):
    word: str
    weight: float


class ClassifyResponse(BaseModel):
    label: str
    confidence: float
    probabilities: dict[str, float]
    is_attack: bool
    attack_score: float
    top_words: list[WordWeight]
    calibrated: bool
    model_version: str
    note: str


@router.post("", response_model=ClassifyResponse)
def classify(request: ClassifyRequest, classifier: PromptClassifier = Depends(get_classifier_dependency)) -> ClassifyResponse:
    """Assign one of five labels to a prompt. A guide for a human reviewer, not a reason to block anyone."""
    try:
        result = classifier.classify(request.text)
    except ValueError as exc:  # e.g. only whitespace
        raise HTTPException(422, detail=str(exc)) from exc
    return ClassifyResponse(
        label=result.label,
        confidence=result.confidence,
        probabilities=result.probabilities,
        is_attack=result.is_attack,
        attack_score=result.attack_score,
        top_words=[WordWeight(word=w, weight=v) for w, v in result.top_words],
        calibrated=result.calibrated,
        model_version=classifier.version,
        note=(
            "Confidence is calibrated on a small one-author dataset. Treat the label as a suggestion for a human to check."
            if result.calibrated
            else "Confidence is an uncalibrated score, not a probability."
        ),
    )


@router.get("/model")
def model_info(classifier: PromptClassifier = Depends(get_classifier_dependency)) -> dict:
    """What the model is, how it was evaluated, and what it should not be used for."""
    return classifier.model_info()
