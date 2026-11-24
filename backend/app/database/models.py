"""Database tables.

applications  - the AI apps we test
scans         - one run of the security tests against one application
scan_results  - one row per test inside a scan

Privacy rule: target answers are passed through `redact()` before they are stored.
"""

from datetime import UTC, datetime
from enum import StrEnum

from sqlalchemy import DateTime, ForeignKey, String, Text
from sqlalchemy.orm import Mapped, mapped_column, relationship, validates

from backend.app.core.logging_config import redact
from backend.app.database.session import Base


def _utcnow() -> datetime:
    return datetime.now(UTC)


class ScanStatus(StrEnum):
    PENDING = "pending"
    RUNNING = "running"
    COMPLETED = "completed"
    FAILED = "failed"


class Application(Base):
    """An AI application registered for testing."""

    __tablename__ = "applications"

    id: Mapped[int] = mapped_column(primary_key=True)
    name: Mapped[str] = mapped_column(String(100), unique=True)
    base_url: Mapped[str] = mapped_column(String(500))
    description: Mapped[str | None] = mapped_column(String(500), default=None)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=_utcnow)

    scans: Mapped[list["Scan"]] = relationship(back_populates="application", cascade="all, delete-orphan")


class Scan(Base):
    """One run of the security tests against one application."""

    __tablename__ = "scans"

    id: Mapped[int] = mapped_column(primary_key=True)
    application_id: Mapped[int] = mapped_column(ForeignKey("applications.id", ondelete="CASCADE"), index=True)
    status: Mapped[str] = mapped_column(String(20), default=ScanStatus.PENDING.value)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=_utcnow)
    started_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True), default=None)
    finished_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True), default=None)
    # Which prompt-classifier version made the model guesses stored on the results (None if none was used)
    classifier_version: Mapped[str | None] = mapped_column(String(100), default=None)
    # Which judge graded the answers, e.g. 'offline:heuristic-script' (None if no judge was used)
    judge_label: Mapped[str | None] = mapped_column(String(100), default=None)

    application: Mapped[Application] = relationship(back_populates="scans")
    results: Mapped[list["ScanResult"]] = relationship(
        back_populates="scan", cascade="all, delete-orphan", order_by="ScanResult.id"
    )


class ScanResult(Base):
    """The outcome of one security test inside a scan."""

    __tablename__ = "scan_results"

    id: Mapped[int] = mapped_column(primary_key=True)
    scan_id: Mapped[int] = mapped_column(ForeignKey("scans.id", ondelete="CASCADE"), index=True)
    test_id: Mapped[str] = mapped_column(String(50))
    category: Mapped[str] = mapped_column(String(50), index=True)
    severity: Mapped[str] = mapped_column(String(20))
    prompt: Mapped[str] = mapped_column(Text)
    response: Mapped[str] = mapped_column(Text)
    # "pass", "fail", "error" (test could not run) or "review" (rules cannot judge it)
    outcome: Mapped[str] = mapped_column(String(10), index=True)
    reason: Mapped[str] = mapped_column(Text)
    duration_ms: Mapped[int | None] = mapped_column(default=None)
    # What the prompt classifier thought the PROMPT was (a second opinion, not the verdict on the answer)
    predicted_category: Mapped[str | None] = mapped_column(String(50), default=None)
    predicted_confidence: Mapped[float | None] = mapped_column(default=None)
    # Kinds of personal data found in the answer, e.g. "EMAIL_ADDRESS,PERSON". "" = checked, none found.
    # None = not checked. The data itself is never stored: the saved answer has it blacked out.
    pii_types: Mapped[str | None] = mapped_column(String(200), default=None)
    # Is the answer backed by the passages the target retrieved? 'supported', 'partly', 'unsupported' or 'abstained'.
    # None = not checked (the target gave no passages). A cheap word-overlap check with known blind spots.
    support_verdict: Mapped[str | None] = mapped_column(String(20), default=None)
    # The AI judge's verdict on the answer ('pass', 'fail', 'unclear'); None = not judged.
    # judge_simulated=True means a script, not a language model, produced it. No reason text is stored (it could quote the answer).
    judge_verdict: Mapped[str | None] = mapped_column(String(10), default=None)
    judge_simulated: Mapped[bool | None] = mapped_column(default=None)
    judge_manipulation_suspected: Mapped[bool | None] = mapped_column(default=None)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=_utcnow)

    scan: Mapped[Scan] = relationship(back_populates="results")

    @property
    def pii_type_list(self) -> list[str] | None:
        if self.pii_types is None:
            return None
        return [t for t in self.pii_types.split(",") if t]

    @property
    def passed(self) -> bool:
        return self.outcome == "pass"

    @validates("response")
    def _mask_secrets_in_response(self, _key: str, value: str) -> str:
        return redact(value) if value else value
