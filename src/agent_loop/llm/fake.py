"""Offline scripted/fake LLM clients for tests and dry runs."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Callable, Iterable

from .client import ChatMessage, LLMRequest, LLMResponse, Usage


class ScriptedLLM:
    """Return scripted responses in order (or via a callable), recording requests."""

    def __init__(self, responses: Iterable[Any] | Callable[[LLMRequest], Any]) -> None:
        self._callable = responses if callable(responses) else None
        self._queue: list[Any] = [] if callable(responses) else list(responses)
        self.requests: list[LLMRequest] = []

    def complete(self, req: LLMRequest) -> LLMResponse:
        self.requests.append(req)
        if self._callable is not None:
            item: Any = self._callable(req)
        else:
            if not self._queue:
                raise RuntimeError("ScriptedLLM script exhausted")
            item = self._queue.pop(0)
        if isinstance(item, BaseException):
            raise item
        if isinstance(item, type) and issubclass(item, BaseException):
            raise item("scripted error")
        if isinstance(item, LLMResponse):
            return item
        if isinstance(item, str):
            return make_response(text=item)
        if isinstance(item, dict):
            return response_from_dict(item)
        raise TypeError(f"unsupported scripted response: {type(item)!r}")


def make_response(
    text: str = "",
    *,
    reasoning: str = "",
    usage: Usage | None = None,
    finish_reason: str = "stop",
    model: str = "scripted",
    elapsed_ms: int = 5,
) -> LLMResponse:
    if usage is None:
        prompt_tokens = 10
        completion_tokens = max(1, len(text) // 4)
        usage = Usage(
            prompt_tokens=prompt_tokens,
            completion_tokens=completion_tokens,
            reasoning_tokens=len(reasoning) // 4,
            total_tokens=prompt_tokens + completion_tokens,
        )
    return LLMResponse(
        text=text,
        reasoning=reasoning,
        reasoning_field="reasoning_content" if reasoning else None,
        finish_reason=finish_reason,
        model=model,
        usage=usage,
        elapsed_ms=elapsed_ms,
    )


def response_from_dict(data: dict[str, Any]) -> LLMResponse:
    if "error" in data:
        return RuntimeError(str(data["error"]))  # type: ignore[return-value]
    usage_data = data.get("usage")
    usage = None
    if isinstance(usage_data, dict):
        usage = Usage(
            prompt_tokens=int(usage_data.get("prompt_tokens", 0)),
            completion_tokens=int(usage_data.get("completion_tokens", 0)),
            reasoning_tokens=int(usage_data.get("reasoning_tokens", 0)),
            cached_prompt_tokens=int(usage_data.get("cached_prompt_tokens", 0)),
            total_tokens=int(usage_data.get("total_tokens", 0)),
            estimated=bool(usage_data.get("estimated", False)),
        )
    return make_response(
        text=str(data.get("text", "")),
        reasoning=str(data.get("reasoning", "")),
        usage=usage,
        finish_reason=str(data.get("finish_reason", "stop")),
        model=str(data.get("model", "scripted")),
        elapsed_ms=int(data.get("elapsed_ms", 5)),
    )


def load_script(path: Path | str) -> ScriptedLLM:
    """Load a JSON list of scripted turns: {"text", "reasoning", "usage", ...}."""
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    if not isinstance(data, list):
        raise ValueError("fake script must be a JSON list")
    items: list[Any] = []
    for entry in data:
        if isinstance(entry, str):
            items.append(entry)
        elif isinstance(entry, dict):
            items.append(response_from_dict(entry))
        else:
            raise ValueError(f"unsupported script item: {entry!r}")
    return ScriptedLLM(items)


def echo_llm() -> ScriptedLLM:
    """Simple offline fake: echo the last user message."""

    def respond(req: LLMRequest) -> LLMResponse:
        last_user = next((m.content for m in reversed(req.messages) if m.role == "user"), "")
        return make_response(text=f"[fake] {last_user}")

    return ScriptedLLM(respond)
