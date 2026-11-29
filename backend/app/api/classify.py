"""Prompt classification endpoints."""

from fastapi import APIRouter, Depends, HTTPException, status
from pydantic import BaseModel, Field

from backend.app.core.security import require_read_access
from backend.app.services.change_control import get_change_control
from backend.app.services.classifier import MAX_TEXT_CHARS, ClassifierUnavailable, PromptClassifier, get_classifier

router = APIRouter(prefix="/classify", tags=["classifier"], dependencies=[Depends(require_read_access)])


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


class VersionOut(BaseModel):
    version: str
    model_file: str | None
    data: str | None
    git_commit: str | None
    chosen_candidate: str | None = None
    current: bool


class RegistryOut(BaseModel):
    state: str  # in_sync, not_registered, folder_changed_since_registration, folder_matches_older_version, file_does_not_match_manifest, unavailable
    ok: bool
    message: str
    current_version: str | None
    model_file: str | None
    versions: list[VersionOut]


class DifferenceOut(BaseModel):
    observed: float | None
    low: float | None
    high: float | None


class RegressionOut(BaseModel):
    verdict: str | None
    candidate: str | None
    reference: str | None
    reference_source: str | None
    time: str | None
    git_commit: str | None
    git_uncommitted_changes: bool
    macro_f1_difference: DifferenceOut
    attack_recall_difference: DifferenceOut
    library_candidate_mistakes: float | None
    library_reference_mistakes: float | None


class ChangeControlOut(BaseModel):
    registry: RegistryOut
    latest_regression: RegressionOut | None
    notes: list[str]


@router.get("/model/change-control", response_model=ChangeControlOut)
def model_change_control() -> dict:
    """Which registered version the model in use is, and the latest regression check. Read-only; says so when it cannot tell."""
    return get_change_control()


@router.get("/model")
def model_info(classifier: PromptClassifier = Depends(get_classifier_dependency)) -> dict:
    """What the model is, how it was evaluated, and what it should not be used for."""
    return classifier.model_info()
