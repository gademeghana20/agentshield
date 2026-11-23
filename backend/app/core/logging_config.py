"""Logging setup that masks secrets before anything is written.

This is a safety net for obvious secrets (passwords, tokens, API keys, emails).
It is not full PII detection; Presidio-based redaction comes later.
"""

import logging
import re

# Order matters: URL passwords are masked before the email rule runs.
_RULES: list[tuple[re.Pattern[str], str]] = [
    # postgresql://user:password@host  ->  postgresql://user:***@host
    (re.compile(r"(?<=://)([^:/\s@]+):([^@\s/]+)@"), r"\1:***@"),
    # Authorization: Bearer <token>
    (re.compile(r"(?i)\bBearer\s+[A-Za-z0-9._~+/=-]+"), "Bearer ***"),
    # password=abc, "api_key": "abc", token: abc, secret=abc
    (
        re.compile(
            r"(?i)\b(api[_-]?key|password|passwd|secret|token|access[_-]?key)"
            r"""(["']?\s*[:=]\s*["']?)([^\s"',;&]+)"""
        ),
        r"\1\2***",
    ),
    # Well-known key shapes: OpenAI-style, GitHub, Hugging Face
    (re.compile(r"\bsk-[A-Za-z0-9_-]{16,}"), "***"),
    (re.compile(r"\bgh[pousr]_[A-Za-z0-9]{20,}"), "***"),
    (re.compile(r"\bhf_[A-Za-z0-9]{20,}"), "***"),
    # Email addresses
    (re.compile(r"[\w.+-]+@[\w-]+(?:\.[\w-]+)+"), "[EMAIL]"),
]

LOG_FORMAT = "%(asctime)s %(levelname)-8s %(name)s: %(message)s"


def redact(text: str) -> str:
    """Return `text` with secrets and emails masked."""
    for pattern, replacement in _RULES:
        text = pattern.sub(replacement, text)
    return text


class RedactingFormatter(logging.Formatter):
    """Formats a log record, then masks secrets in the final text (tracebacks included)."""

    def format(self, record: logging.LogRecord) -> str:
        return redact(super().format(record))


def setup_logging(level: str = "INFO") -> None:
    """Configure the root logger once. Safe to call repeatedly."""
    root = logging.getLogger()
    root.setLevel(level.upper())

    # Replace only the handler we installed before, so repeated calls don't duplicate lines.
    for handler in list(root.handlers):
        if getattr(handler, "_agentshield", False):
            root.removeHandler(handler)

    handler = logging.StreamHandler()
    handler.setFormatter(RedactingFormatter(LOG_FORMAT))
    handler._agentshield = True  # type: ignore[attr-defined]
    root.addHandler(handler)
