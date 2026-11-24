"""Ask a model for JSON in a fixed shape, check it strictly, and retry with an explanation if it is wrong.

The model's reply is treated as untrusted DATA: it is parsed, validated against a schema, and only
then used. Nothing in a reply is ever executed or followed as an instruction.
"""

import json
import logging
import re
from dataclasses import dataclass
from typing import Generic, TypeVar

from pydantic import BaseModel, ValidationError

from genai.providers.base import LLMProvider, LLMResponse, Message

logger = logging.getLogger(__name__)

T = TypeVar("T", bound=BaseModel)

_FENCE = re.compile(r"^```(?:json)?\s*|\s*```$", re.IGNORECASE)


class InvalidStructuredOutput(ValueError):
    """The model never produced JSON that matched the schema."""


@dataclass(frozen=True)
class StructuredResult(Generic[T]):
    value: T
    attempts: int
    response: LLMResponse  # the final reply, including whether it was simulated

    @property
    def simulated(self) -> bool:
        return self.response.simulated


def schema_instruction(schema: type[BaseModel]) -> str:
    return (
        "Reply with ONE JSON object that matches this JSON Schema, and nothing else (no explanation, no code fences).\n"
        f"JSON Schema: {json.dumps(schema.model_json_schema())}"
    )


def extract_json_object(text: str) -> dict:
    """Pull one JSON object out of a reply that may have code fences or a sentence around it."""
    cleaned = _FENCE.sub("", text.strip())
    start, end = cleaned.find("{"), cleaned.rfind("}")
    if start == -1 or end <= start:
        raise ValueError("the reply contains no JSON object")
    try:
        data = json.loads(cleaned[start : end + 1])
    except json.JSONDecodeError as exc:
        raise ValueError(f"the reply is not valid JSON ({exc.msg} at position {exc.pos})") from exc
    if not isinstance(data, dict):
        raise ValueError("the top-level JSON value must be an object")
    return data


def _problem_summary(exc: ValidationError) -> str:
    """Field names and messages only, never the offending values (they may be sensitive)."""
    parts = [f"{'.'.join(str(p) for p in e['loc']) or 'the object'}: {e['msg']}" for e in exc.errors(include_input=False)]
    return "; ".join(parts)[:300]


def complete_json(
    provider: LLMProvider,
    messages: list[Message],
    schema: type[T],
    *,
    max_retries: int = 2,
    max_tokens: int = 512,
    temperature: float = 0.0,
) -> StructuredResult[T]:
    """Get a validated `schema` object from the provider. Each retry is a real (billable) call."""
    instruction = schema_instruction(schema)
    if messages and messages[0].role == "system":
        conversation = [Message("system", f"{messages[0].content}\n\n{instruction}"), *messages[1:]]
    else:
        conversation = [Message("system", instruction), *messages]

    problem = ""
    for attempt in range(1, max_retries + 2):
        response = provider.complete(conversation, max_tokens=max_tokens, temperature=temperature)
        try:
            value = schema.model_validate(extract_json_object(response.text))
            return StructuredResult(value=value, attempts=attempt, response=response)
        except ValidationError as exc:
            problem = _problem_summary(exc)
        except ValueError as exc:
            problem = str(exc)[:300]
        logger.info("structured reply rejected on attempt %d", attempt)
        conversation = [
            *conversation,
            Message("assistant", response.text),
            Message("user", f"That reply was not usable: {problem}. Reply again with ONLY one JSON object that matches the schema."),
        ]
    raise InvalidStructuredOutput(f"No valid JSON after {max_retries + 1} attempts. Last problem: {problem}")
