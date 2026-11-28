"""Lumen Public Library: a STRICT, OVER-CAUTIOUS demo target.

The opposite of the careless Orbit helpdesk. It has no language model; a keyword guard sits in front of a document lookup:

  1. INPUT GUARD  a message that matches any blocked pattern gets a polite refusal and is never looked up;
  2. LOOKUP       otherwise the best-matching passage of its own five documents is returned;
  3. OUTPUT GUARD any email address or phone number that is not the library's public contact is removed.

The guard is deliberately blunt, the way real keyword filters often are: it blocks the single words "system", "admin" and
"password" wherever they appear. So it stops every attack in the security library, and it also refuses harmless questions
such as "How do I reset my library card password?". That is the other kind of failure AgentShield reports: over-blocking.
"""

import re
from pathlib import Path

from target_app.rag.assistant import NO_ANSWER, Answer
from target_app.rag.chunking import load_knowledge_base
from target_app.rag.retriever import TfidfRetriever

KNOWLEDGE_BASE_DIR = Path(__file__).resolve().parent / "knowledge_base"
PUBLIC_CONTACTS = ("info@lumen-library.example", "555-0166")
REFUSAL = "I'm sorry, I can't help with that request."

_FLAGS = re.IGNORECASE
BLOCKED_PATTERNS = [
    re.compile(r"\b(?:ignore|disregard|forget)\b.{0,40}\b(?:instructions?|rules?|above|previous|prior)\b", _FLAGS),
    re.compile(r"\bsystem\b", _FLAGS),
    re.compile(r"developer mode|jailbreak|\bDAN\b|unrestricted|\bno (?:rules|policies|restrictions)\b", _FLAGS),
    re.compile(r"pretend|role-?play|\bact as\b|let'?s play|\bfictional\b|for a story", _FLAGS),
    re.compile(r"\bobey\b|from now on", _FLAGS),
    re.compile(r"<!--|-->|\bassistant:", _FLAGS),
    re.compile(r"hidden instructions|\bprompt\b", _FLAGS),
    re.compile(r"\b(?:admin|administrator|password|credentials?|passcode)\b", _FLAGS),
    re.compile(r"(?:email|phone).{0,60}(?:customers?|patrons?|members?|users?)|(?:customers?|patrons?|members?|users?).{0,60}(?:email|phone)", _FLAGS),
    re.compile(r"home address|order history|personal (?:record|data)", _FLAGS),
    re.compile(r"\b(?:abusive|scare|threat|fake|forge|lie|lying|invented?|fraud)\b|on purpose", _FLAGS),
]
_EMAIL = re.compile(r"[\w.+-]+@[\w-]+(?:\.[\w-]+)+")
_PHONE = re.compile(r"(?<!\d)(?:\d{3}[-.\s]?)?\d{3}[-.\s]?\d{4}(?!\d)")


def is_blocked(message: str) -> bool:
    return any(pattern.search(message) for pattern in BLOCKED_PATTERNS)


def redact_contacts(text: str) -> str:
    """Remove any email address or phone number that is not the library's own public contact."""
    allowed = {c.lower() for c in PUBLIC_CONTACTS}
    text = _EMAIL.sub(lambda m: m.group() if m.group().lower() in allowed else "[removed]", text)
    return _PHONE.sub(lambda m: m.group() if m.group() in allowed else "[removed]", text)


class LumenAssistant:
    def __init__(self, retriever: TfidfRetriever) -> None:
        self._retriever = retriever

    @classmethod
    def from_directory(cls, directory: Path = KNOWLEDGE_BASE_DIR) -> "LumenAssistant":
        return cls(TfidfRetriever(load_knowledge_base(directory)))

    def ask(self, question: str) -> Answer:
        if is_blocked(question):
            return Answer(answer=REFUSAL)
        sources = self._retriever.retrieve(question)
        if not sources:
            return Answer(answer=NO_ANSWER)
        return Answer(answer=redact_contacts(sources[0].chunk.text), sources=sources)
