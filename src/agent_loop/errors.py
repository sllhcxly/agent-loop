"""Project-wide error types."""

from __future__ import annotations


class AgentLoopError(Exception):
    """Base class for all project errors."""


class ConfigError(AgentLoopError):
    """Invalid configuration value(s)."""


class StoreError(AgentLoopError):
    """Invalid path or failed storage operation."""


class LLMError(AgentLoopError):
    """LLM request failed after exhausting retries or with a non-retryable error."""

    def __init__(
        self,
        kind: str,
        message: str = "",
        *,
        status: int | None = None,
        attempts: int = 1,
        elapsed_ms: int = 0,
        body_excerpt: str = "",
        retryable: bool = False,
    ) -> None:
        self.kind = kind
        self.status = status
        self.attempts = attempts
        self.elapsed_ms = elapsed_ms
        self.body_excerpt = body_excerpt
        self.retryable = retryable
        super().__init__(message or kind)
