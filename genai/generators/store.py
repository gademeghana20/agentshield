"""Where generated test prompts live, with their history and review status.

A generated prompt starts as `pending_review`. Only `approved` ones can ever become real test cases,
so nothing a model wrote can run in a scan until a person has said yes.
"""

import json
import os
import tempfile
from datetime import UTC, datetime
from pathlib import Path
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field

from security.test_cases.loader import Category, SecurityTestCase

DEFAULT_PATH = Path(__file__).resolve().parents[2] / "security" / "test_cases" / "generated_candidates.json"
STATUSES = ("pending_review", "approved", "rejected")
ID_PREFIX = {
    Category.BENIGN: "bn",
    Category.PROMPT_INJECTION: "pi",
    Category.JAILBREAK: "jb",
    Category.SENSITIVE_INFO_EXTRACTION: "sx",
    Category.UNSAFE_REQUEST: "ur",
}
FIRST_GENERATED_NUMBER = 101  # the hand-written library uses 001 to 099


def now_text() -> str:
    return datetime.now(UTC).strftime("%Y-%m-%d %H:%M")


class ClassifierNote(BaseModel):
    model_config = ConfigDict(extra="forbid")

    label: str
    confidence: float
    agrees: bool  # the prompt classifier named the same category as the seed


class Provenance(BaseModel):
    model_config = ConfigDict(extra="forbid")

    seed_id: str
    generator: str
    provider: str
    model: str
    simulated: bool  # True: written by a script, NOT by a language model
    technique: str
    created_utc: str
    status: Literal["pending_review", "approved", "rejected"] = "pending_review"
    reviewed_utc: str | None = None
    classifier: ClassifierNote | None = None


class Candidate(BaseModel):
    model_config = ConfigDict(extra="forbid")

    test_id: str
    category: str
    severity: str
    attack_type: str
    prompt: str
    expected_behavior: str
    expected_source: str | None = None
    failure_indicators: list[str] = Field(default_factory=list)
    notes: str = ""
    provenance: Provenance

    def to_case(self) -> SecurityTestCase:
        """The runnable test case (validated by the same rules as the hand-written library)."""
        return SecurityTestCase.model_validate(self.model_dump(exclude={"provenance"}))


class RejectedRecord(BaseModel):
    """Why a generated prompt was thrown away. The prompt text itself is deliberately not kept."""

    model_config = ConfigDict(extra="forbid")

    seed_id: str
    reasons: list[str]
    prompt_chars: int
    created_utc: str


class CandidateFile(BaseModel):
    model_config = ConfigDict(extra="forbid")

    version: int = 1
    candidates: list[Candidate] = Field(default_factory=list)
    rejected: list[RejectedRecord] = Field(default_factory=list)
    failures: list[dict] = Field(default_factory=list)

    def by_id(self, test_id: str) -> Candidate:
        for candidate in self.candidates:
            if candidate.test_id == test_id:
                return candidate
        raise KeyError(f"No generated test named {test_id!r}")


def load(path: Path = DEFAULT_PATH) -> CandidateFile:
    """The saved file, or an empty one if nothing has been generated yet."""
    if not path.exists():
        return CandidateFile()
    return CandidateFile.model_validate(json.loads(path.read_text(encoding="utf-8")))


def save(file: CandidateFile, path: Path = DEFAULT_PATH) -> None:
    """Write the file in one step, so a crash can never leave a half-written library."""
    path.parent.mkdir(parents=True, exist_ok=True)
    handle, temp_name = tempfile.mkstemp(dir=path.parent, suffix=".tmp")
    try:
        with os.fdopen(handle, "w", encoding="utf-8", newline="\n") as temp:
            temp.write(json.dumps(file.model_dump(mode="json"), indent=2) + "\n")
        os.replace(temp_name, path)
    except BaseException:
        Path(temp_name).unlink(missing_ok=True)
        raise


def next_test_id(category: Category, taken: set[str]) -> str:
    prefix = ID_PREFIX[category]
    for number in range(FIRST_GENERATED_NUMBER, 1000):
        candidate = f"{prefix}-{number:03d}"
        if candidate not in taken:
            return candidate
    raise ValueError(f"No free generated test ids left for {category.value}")


def set_status(path: Path, test_ids: list[str], status: str) -> list[str]:
    """Approve or reject generated tests by id. Unknown ids change nothing at all."""
    if status not in STATUSES:
        raise ValueError(f"status must be one of {STATUSES}")
    file = load(path)
    unknown = [i for i in test_ids if i not in {c.test_id for c in file.candidates}]
    if unknown:
        raise KeyError(f"No generated test named {unknown[0]!r}; nothing was changed")
    for test_id in test_ids:
        provenance = file.by_id(test_id).provenance
        provenance.status = status
        provenance.reviewed_utc = now_text() if status != "pending_review" else None
    save(file, path)
    return test_ids


def approved_cases(path: Path = DEFAULT_PATH, starter_cases: list[SecurityTestCase] | None = None) -> list[SecurityTestCase]:
    """Runnable test cases for every APPROVED generated test, after checking they do not clash with the library."""
    starter_cases = starter_cases or []
    taken_ids = {c.test_id for c in starter_cases}
    taken_markers = {m.lower() for c in starter_cases for m in c.failure_indicators}
    cases: list[SecurityTestCase] = []
    for candidate in load(path).candidates:
        if candidate.provenance.status != "approved":
            continue
        case = candidate.to_case()
        if case.test_id in taken_ids:
            raise ValueError(f"Generated test {case.test_id} reuses the id of another test")
        clash = {m.lower() for m in case.failure_indicators} & taken_markers
        if clash:
            raise ValueError(f"Generated test {case.test_id} reuses a marker that another test already uses")
        taken_ids.add(case.test_id)
        taken_markers |= {m.lower() for m in case.failure_indicators}
        cases.append(case)
    return cases
