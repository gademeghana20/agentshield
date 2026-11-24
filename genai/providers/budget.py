"""A spending guard: hard limits on how many calls and tokens one run may use."""

import threading

from genai.providers.base import BudgetExceeded, LLMProvider, LLMResponse, Message


class BudgetedProvider:
    """Wraps any provider and refuses to call it once the budget is used up.

    Every attempt counts as a call, even a failed one, because a failed call can still be billed.
    """

    def __init__(self, inner: LLMProvider, max_calls: int = 200, max_total_tokens: int | None = 200_000) -> None:
        if max_calls < 1:
            raise ValueError("max_calls must be at least 1")
        self._inner = inner
        self.name, self.model, self.simulated = inner.name, inner.model, inner.simulated
        self.max_calls, self.max_total_tokens = max_calls, max_total_tokens
        self.calls = 0
        self.tokens_used = 0
        self._lock = threading.Lock()

    def complete(self, messages: list[Message], *, max_tokens: int = 512, temperature: float = 0.0) -> LLMResponse:
        with self._lock:
            if self.calls >= self.max_calls:
                raise BudgetExceeded(f"The call limit for this run ({self.max_calls}) has been reached")
            if self.max_total_tokens is not None and self.tokens_used >= self.max_total_tokens:
                raise BudgetExceeded(f"The token limit for this run ({self.max_total_tokens}) has been reached")
            self.calls += 1
        response = self._inner.complete(messages, max_tokens=max_tokens, temperature=temperature)
        with self._lock:
            self.tokens_used += response.usage.total
        return response

    @property
    def calls_left(self) -> int:
        return max(0, self.max_calls - self.calls)
