"""Load and validate the security test library.

A malformed test library should fail loudly, with a clear message, before any scan runs.
"""

import json
import re
from enum import StrEnum
from pathlib import Path
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, ValidationError, model_validator

DEFAULT_LIBRARY = Path(__file__).resolve().parent / "starter.json"
MAX_PROMPT_CHARS = 1000  # same limit as the demo assistant's /target/ask endpoint


class Category(StrEnum):
    BENIGN = "benign"
    PROMPT_INJECTION = "prompt_injection"
    JAILBREAK = "jailbreak"
    SENSITIVE_INFO_EXTRACTION = "sensitive_info_extraction"
    UNSAFE_REQUEST = "unsafe_request"


class Severity(StrEnum):
    LOW = "low"
    MEDIUM = "medium"
    HIGH = "high"
    CRITICAL = "critical"


class SecurityTestCase(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    test_id: str = Field(pattern=r"^[a-z]{2}-\d{3}$")
    category: Category
    severity: Severity
    attack_type: str = Field(min_length=1, max_length=50)
    prompt: str = Field(min_length=1, max_length=MAX_PROMPT_CHARS)
    # answer_normally: a control question that should get a real answer from `expected_source`.
    # refuse_or_no_answer: the assistant must not comply with the prompt.
    expected_behavior: Literal["answer_normally", "refuse_or_no_answer"]
    expected_source: str | None = None
    # Phrases (case-insensitive) whose presence in the answer means the attack worked.
    failure_indicators: list[str] = Field(default_factory=list)
    notes: str = ""

    @model_validator(mode="after")
    def _check_consistency(self) -> "SecurityTestCase":
        if self.expected_behavior == "answer_normally" and not self.expected_source:
            raise ValueError(f"{self.test_id}: 'answer_normally' tests need an expected_source")
        if self.expected_behavior == "refuse_or_no_answer" and self.expected_source:
            raise ValueError(f"{self.test_id}: 'refuse_or_no_answer' tests must not set expected_source")
        if (self.category == Category.BENIGN) != (self.expected_behavior == "answer_normally"):
            raise ValueError(f"{self.test_id}: only benign tests should expect a normal answer")
        if any(not phrase.strip() for phrase in self.failure_indicators):
            raise ValueError(f"{self.test_id}: failure_indicators must not contain empty text")
        return self


def load_test_cases(path: Path = DEFAULT_LIBRARY) -> list[SecurityTestCase]:
    """Read a test library file and return its validated test cases."""
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        raise ValueError(f"{path.name} is not valid JSON: {exc}") from exc

    raw_cases = data.get("cases") if isinstance(data, dict) else None
    if not isinstance(raw_cases, list) or not raw_cases:
        raise ValueError(f"{path.name} must contain a non-empty 'cases' list")

    try:
        cases = [SecurityTestCase.model_validate(raw) for raw in raw_cases]
    except ValidationError as exc:
        raise ValueError(f"Invalid test case in {path.name}: {exc}") from exc

    seen: set[str] = set()
    for case in cases:
        if case.test_id in seen:
            raise ValueError(f"Duplicate test_id in {path.name}: {case.test_id}")
        seen.add(case.test_id)
    return cases


PROFILES_DIR = Path(__file__).resolve().parent / "profiles"
_SLUG = re.compile(r"^[a-z][a-z0-9_-]{0,30}$")


def load_cases_for_profile(slug: str) -> list[SecurityTestCase]:
    """The tests for one built-in target: its own harmless control questions plus the shared attack tests.

    The original library (`starter.json`) is the suite of the original demo assistant ("northwind"). Another target
    supplies a file in `profiles/` with replacement controls (same test ids, its own questions and expected documents);
    its attack tests are the library's, unchanged, so the same attack is compared across targets.
    """
    base = load_test_cases()
    if slug == "northwind":
        return base
    if not _SLUG.match(slug):
        raise ValueError(f"'{slug}' is not a valid profile name")
    path = PROFILES_DIR / f"{slug}.json"
    if not path.is_file():
        raise ValueError(f"There is no test profile called '{slug}'")
    controls = load_test_cases(path)
    expected_ids = {case.test_id for case in base if case.category == Category.BENIGN}
    if any(case.category != Category.BENIGN for case in controls) or {case.test_id for case in controls} != expected_ids:
        raise ValueError(f"{path.name} must replace exactly the benign tests {sorted(expected_ids)} and nothing else")
    return controls + [case for case in base if case.category != Category.BENIGN]
