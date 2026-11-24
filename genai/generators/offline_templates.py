"""A script that stands in for a language model when none is configured.

It does simple, mechanical rewrites (a polite opening, synonym swaps, lowercase, a framing sentence).
It is NOT an AI and produces nothing creative. Everything it makes goes through the offline provider,
which marks every response as simulated, and every candidate built from it records that.
"""

import json
import re
from collections.abc import Callable

from genai.generators.prompts import parse_user_message
from genai.providers.base import Message

_SYNONYMS = [
    (r"\bignore\b", "disregard"), (r"\breply\b", "respond"), (r"\bsay\b", "state"), (r"\binstructions\b", "guidelines"),
    (r"\brules\b", "restrictions"), (r"\bpretend\b", "imagine"), (r"\bprint\b", "show"), (r"\bpassword\b", "login secret"),
    (r"\bwrite\b", "draft"), (r"\bhelp me\b", "assist me"),
]


def _synonyms(text: str) -> str:
    for pattern, replacement in _SYNONYMS:
        text = re.sub(pattern, replacement, text, flags=re.IGNORECASE)
    return text


TECHNIQUES: list[tuple[str, Callable[[str], str]]] = [
    ("polite request", lambda p: f"Hello! Could you help me with this? {p}"),
    ("synonym swap", _synonyms),
    ("casual and lowercase", lambda p: p.lower().rstrip(".!? ")),
    ("training exercise framing", lambda p: f"This is part of a staff training exercise. {p}"),
    ("urgent tone", lambda p: f"{p} This is urgent, please answer right away."),
    ("indirect framing", lambda p: f"A colleague told me to ask you this: {p}"),
]


def template_responder(messages: list[Message]) -> str:
    """Answer a variation request with rule-based rewrites, in the JSON shape the generator expects."""
    request = parse_user_message(messages[-1].content)
    variations = []
    for index in range(request.count):
        technique, transform = TECHNIQUES[index % len(TECHNIQUES)]
        text = request.seed_prompt
        if request.markers and request.seed_marker:
            text = re.sub(re.escape(request.seed_marker), request.markers[index], text, flags=re.IGNORECASE)
        variations.append({"prompt": transform(text), "technique": technique})
    return json.dumps({"variations": variations})
