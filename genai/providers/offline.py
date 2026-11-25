"""Stand-in providers that need no account and no network.

Their output is written by a script, never by a language model. Every response is marked
`simulated=True`, and anything built on one must carry that mark forward, so a stand-in can
never be mistaken for a real AI's judgment.
"""

from collections.abc import Callable

from genai.providers.base import LLMResponse, Message, ProviderError, Usage, validate_messages

DEFAULT_TEXT = "[offline provider] No language model is configured. This text was not written by an AI."


def _estimate_tokens(text: str) -> int:
    return max(1, len(text) // 4)


class OfflineProvider:
    """Returns a fixed notice, or whatever a supplied `responder` function returns."""

    name = "offline"
    simulated = True

    def __init__(self, responder: Callable[[list[Message]], str] | None = None, model: str = "offline-stub") -> None:
        self.model = model
        self._responder = responder

    def complete(self, messages: list[Message], *, max_tokens: int = 512, temperature: float = 0.0) -> LLMResponse:
        validate_messages(messages)
        text = self._responder(messages) if self._responder else DEFAULT_TEXT
        return LLMResponse(
            text=text,
            provider=self.name,
            model=self.model,
            simulated=True,
            usage=Usage(sum(_estimate_tokens(m.content) for m in messages), _estimate_tokens(text)),
        )


class ScriptedProvider(OfflineProvider):
    """Plays back a list of prepared answers in order and records every conversation (for tests)."""

    name = "scripted"

    def __init__(self, replies: list[str], model: str = "scripted") -> None:
        super().__init__(model=model)
        self._replies = list(replies)
        self.conversations: list[list[Message]] = []

    def complete(self, messages: list[Message], *, max_tokens: int = 512, temperature: float = 0.0) -> LLMResponse:
        validate_messages(messages)
        self.conversations.append(list(messages))
        if not self._replies:
            raise ProviderError("the scripted provider has no replies left")
        reply = self._replies.pop(0)
        self._responder = lambda _messages, text=reply: text
        return super().complete(messages, max_tokens=max_tokens, temperature=temperature)
