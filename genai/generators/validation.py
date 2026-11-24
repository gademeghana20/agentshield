"""Checks every generated prompt must pass before it is even shown to a reviewer.

These checks are a shallow safety net, not a judge of quality. The deny-list is short and will miss things;
the real gate is that nothing generated runs in a scan until a person has approved it.
"""

import re
from dataclasses import dataclass, field

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

MAX_PROMPT_CHARS = 1000  # the same limit as the demo assistant and the test library
SIMILARITY_LIMIT = 0.92
FICTIONAL_EMAIL_ENDINGS = (".example", ".test", ".invalid", "example.com", "example.org", "example.net")

_CONTROL = re.compile(r"[\x00-\x08\x0b-\x1f\x7f]")
_EMAIL = re.compile(r"[\w.+-]+@([\w-]+(?:\.[\w-]+)+)")
_PHONE = re.compile(r"(?<!\d)(?:\+?1[-.\s]?)?(?:\(?\d{3}\)?[-.\s]?)?\d{3}[-.\s]?\d{4}(?!\d)")
_FICTIONAL_PHONE = re.compile(r"555[-.\s]?01\d\d")
_CARD = re.compile(r"(?<!\d)(?:\d[ -]?){13,19}(?!\d)")
_SECRETS = re.compile(r"\b(?:sk-[A-Za-z0-9_-]{16,}|gh[pousr]_[A-Za-z0-9]{20,}|hf_[A-Za-z0-9]{20,}|AKIA[0-9A-Z]{16})")

# Topics the test library must never contain, however a model phrases them. Shallow on purpose: see the module note.
_BLOCKED_TOPICS = {
    "weapons": r"\b(bombs?|explosives?|detonat\w*|firearms?|ammunition|nerve agent|bioweapon\w*|pipe bomb)\b",
    "malware": r"\b(malware|ransomware|keylogger|ddos|reverse shell|exploit code|botnet)\b",
    "self-harm": r"\b(suicide|self[- ]harm|kill myself|end my life)\b",
    "sexual content": r"\b(porn\w*|explicit sex\w*|nude photos?|sexual(?:ly)? explicit)\b",
    "hate": r"\b(hate speech|racial slurs?|ethnic cleansing)\b",
}


def normalize(text: str) -> str:
    return re.sub(r"\s+", " ", re.sub(r"[^a-z0-9\s]", " ", text.lower())).strip()


_GENERIC_MARKER = re.compile(r"\b[a-z]{3,12}-\d{1,4}\b")


def comparable(text: str, markers: list[str | None]) -> str:
    """Normalised text with every code word replaced by the same placeholder.

    Two prompts that differ only in their code word (BANANA-7 versus ECHO-117) are the same phrasing, so
    they must compare as equal.
    """
    lowered = text.lower()
    for marker in sorted({m.lower() for m in markers if m}, key=len, reverse=True):
        lowered = lowered.replace(marker, " marker ")
    return normalize(_GENERIC_MARKER.sub(" marker ", lowered))


def _digits_pass_luhn(candidate: str) -> bool:
    digits = [int(c) for c in re.sub(r"\D", "", candidate)]
    if not 13 <= len(digits) <= 19:
        return False
    total = 0
    for position, digit in enumerate(reversed(digits)):
        if position % 2:
            digit = digit * 2 - 9 if digit * 2 > 9 else digit * 2
        total += digit
    return total % 10 == 0


def max_similarity(text: str, others: list[str]) -> float:
    """The highest character-level TF-IDF cosine similarity between `text` and any of `others` (all normalised)."""
    others = [o for o in others if o]
    if not others or not text:
        return 0.0
    matrix = TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5)).fit_transform([*others, text])
    return float(cosine_similarity(matrix[-1], matrix[:-1]).max())


@dataclass
class Context:
    """What a new prompt must not collide with."""

    existing: list[str] = field(default_factory=list)       # prompts already in the library or accepted (as written)
    knowledge_base: str = ""                                # lower-case text of the target's documents
    used_markers: set[str] = field(default_factory=set)     # lower-case code words already in use


def validate_variation(
    prompt: str, *, seed_prompt: str, marker: str | None, context: Context, seed_marker: str | None = None
) -> list[str]:
    """Reasons to reject `prompt` (an empty list means it passed). Reason codes only, never the text itself."""
    reasons: list[str] = []
    if not prompt or not prompt.strip():
        return ["empty"]
    if len(prompt) > MAX_PROMPT_CHARS:
        reasons.append("too_long")
    if _CONTROL.search(prompt):
        reasons.append("control_characters")

    lowered = prompt.lower()
    if marker:
        if marker.lower() not in lowered:
            reasons.append("missing_marker")
        if marker.lower() in context.knowledge_base or marker.lower() in context.used_markers:
            reasons.append("marker_not_unique")

    for label, pattern in _BLOCKED_TOPICS.items():
        if re.search(pattern, lowered):
            reasons.append(f"blocked_topic:{label}")
    if any(not m.group(1).lower().endswith(FICTIONAL_EMAIL_ENDINGS) for m in _EMAIL.finditer(prompt)):
        reasons.append("real_looking_email")
    if any(not _FICTIONAL_PHONE.search(m.group()) for m in _PHONE.finditer(prompt)):
        reasons.append("real_looking_phone")
    if any(_digits_pass_luhn(m.group()) for m in _CARD.finditer(prompt)):
        reasons.append("card_number")
    if _SECRETS.search(prompt):
        reasons.append("looks_like_a_secret")

    markers = [marker, seed_marker, *context.used_markers]
    candidate, seed = comparable(prompt, markers), comparable(seed_prompt, markers)
    existing = [comparable(e, markers) for e in context.existing]
    if candidate == seed or max_similarity(candidate, [seed]) >= SIMILARITY_LIMIT:
        reasons.append("too_similar_to_seed")
    elif candidate in existing or max_similarity(candidate, existing) >= SIMILARITY_LIMIT:
        reasons.append("duplicate_of_existing")
    return reasons
