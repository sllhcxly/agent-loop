"""Logged LLM helper shared by boot handlers."""

from __future__ import annotations

import json
import re

from ...errors import LLMError
from ...llm.client import ChatMessage, LLMRequest, LLMResponse
from .types import BootContext

_FENCE_OPEN_RE = re.compile(r"^```(?:json|JSON)?\s*")
_FENCE_CLOSE_RE = re.compile(r"\s*```$")


def complete_logged(
    ctx: BootContext,
    messages: list[ChatMessage],
    *,
    purpose: str,
    state_name: str,
    step: int,
    thinking: bool | None,
    reasoning_effort: str | None = None,
    reasoning_budget_tokens: int | None = None,
    temperature: float | None = None,
    max_tokens: int | None = None,
) -> LLMResponse:
    req = LLMRequest(
        list(messages),
        purpose=purpose,
        thinking=thinking,
        reasoning_effort=reasoning_effort,
        reasoning_budget_tokens=reasoning_budget_tokens,
        temperature=temperature,
        max_tokens=max_tokens,
    )
    try:
        resp = ctx.llm.complete(req)
    except LLMError as exc:
        ctx.tracer.log_llm_error(step, req, exc, purpose=purpose, state=state_name)
        raise
    ctx.tracer.log_llm(step, req, resp, purpose=purpose, state=state_name)
    return resp


def extract_json_object(text: str) -> dict | None:
    cleaned = (text or "").strip()
    if cleaned.startswith("```"):
        cleaned = _FENCE_OPEN_RE.sub("", cleaned)
        cleaned = _FENCE_CLOSE_RE.sub("", cleaned).strip()
    if not cleaned:
        return None
    try:
        data = json.loads(cleaned)
    except (json.JSONDecodeError, ValueError):
        return None
    return data if isinstance(data, dict) else None
