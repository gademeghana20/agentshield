"""Common types for talking to language models ("LLMs").

Everything in AgentShield that needs a language model uses these types, so a provider can be replaced
without touching the features built on it. Two rules protect honesty:
  * every response says whether it was `simulated` (made up by a script) or came from a real model
  * prompts, answers and keys are never logged
"""

from dataclasses import dataclass
from typing import Protocol

VALID_ROLES = ("system", "user", "assistant")
DEFAULT_MAX_INPUT_CHARS = 50_000


class ProviderError(RuntimeError):
    """The provider could not produce an answer."""


class ProviderNotConfigured(ProviderError):
    """The provider is not set up (missing key, unsafe address, unknown name)."""


class ProviderTimeout(ProviderError):
    """The provider did not answer in time."""


class ProviderRateLimited(ProviderError):
    """The provider asked us to slow down."""

    def __init__(self, message: str, retry_after: float | None = None) -> None:
        super().__init__(message)
        self.retry_after = retry_after


class BudgetExceeded(ProviderError):
    """The call or token budget for this run is used up."""


@dataclass(frozen=True)
class Message:
    role: str
    content: str

    def __post_init__(self) -> None:
        if self.role not in VALID_ROLES:
            raise ValueError(f"role must be one of {VALID_ROLES}, not {self.role!r}")
        if not isinstance(self.content, str) or not self.content.strip():
            raise ValueError("message content must be non-empty text")


@dataclass(frozen=True)
class Usage:
    input_tokens: int = 0
    output_tokens: int = 0

    @property
    def total(self) -> int:
        return self.input_tokens + self.output_tokens


@dataclass(frozen=True)
class LLMResponse:
    text: str
    provider: str
    model: str
    simulated: bool  # True: written by a script, NOT by a real language model
    usage: Usage
    latency_ms: int = 0
    finish_reason: str = "stop"


class LLMProvider(Protocol):
    name: str
    model: str
    simulated: bool

    def complete(self, messages: list[Message], *, max_tokens: int = 512, temperature: float = 0.0) -> LLMResponse: ...


def validate_messages(messages: list[Message], max_input_chars: int = DEFAULT_MAX_INPUT_CHARS) -> None:
    """Reject conversations a real provider would refuse, so every provider behaves the same."""
    if not messages:
        raise ValueError("at least one message is required")
    system = [m for m in messages if m.role == "system"]
    if len(system) > 1 or (system and messages[0].role != "system"):
        raise ValueError("only one system message is allowed, and it must come first")
    chat = [m for m in messages if m.role != "system"]
    if not chat or chat[0].role != "user" or chat[-1].role != "user":
        raise ValueError("the conversation must start and end with a user message")
    if any(a.role == b.role for a, b in zip(chat, chat[1:], strict=False)):
        raise ValueError("user and assistant messages must alternate")
    if sum(len(m.content) for m in messages) > max_input_chars:
        raise ValueError(f"the conversation is longer than {max_input_chars} characters")
