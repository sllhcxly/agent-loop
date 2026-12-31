"""OpenAI-compatible chat client using only the standard library."""

from __future__ import annotations

import json
import socket
import time
import urllib.error
import urllib.request
from dataclasses import dataclass
from typing import Any, Callable, Protocol

from ..config import Config
from ..errors import LLMError
from ..tokens import estimate_messages_tokens, estimate_tokens

RETRYABLE_STATUS = {408, 429, 500, 502, 503, 504}


@dataclass(frozen=True)
class ChatMessage:
    role: str
    content: str
    tool_calls: list[dict] | None = None
    tool_call_id: str | None = None

    def wire(self):
        return {k: v for k, v in vars(self).items() if v is not None}


@dataclass(frozen=True)
class LLMRequest:
    messages: list[ChatMessage]
    purpose: str = "general"
    thinking: bool | None = None
    reasoning_effort: str | None = None
    reasoning_budget_tokens: int | None = None
    temperature: float | None = None
    max_tokens: int | None = None
    timeout_s: float | None = None
    tools: list[dict] | None = None


@dataclass
class Usage:
    prompt_tokens: int = 0
    completion_tokens: int = 0
    reasoning_tokens: int = 0
    cached_prompt_tokens: int = 0
    total_tokens: int = 0
    estimated: bool = False

    def to_dict(self) -> dict[str, Any]:
        return {
            "prompt_tokens": self.prompt_tokens,
            "completion_tokens": self.completion_tokens,
            "reasoning_tokens": self.reasoning_tokens,
            "cached_prompt_tokens": self.cached_prompt_tokens,
            "total_tokens": self.total_tokens,
            "estimated": self.estimated,
        }


@dataclass(frozen=True)
class LLMResponse:
    text: str
    reasoning: str = ""
    reasoning_field: str | None = None
    finish_reason: str = "unknown"
    model: str = ""
    usage: Usage | None = None
    elapsed_ms: int = 0
    attempts: int = 1
    cache_reuse: Any = None
    raw_request: dict[str, Any] | None = None
    raw_response: Any = None
    tool_calls: list[dict] | None = None


class LLMClient(Protocol):
    def complete(self, req: LLMRequest) -> LLMResponse: ...


Transport = Callable[[str, dict[str, str], bytes, float], tuple[int, bytes]]


def _default_transport(
    url: str, headers: dict[str, str], body: bytes, timeout: float
) -> tuple[int, bytes]:
    req = urllib.request.Request(url, data=body, headers=headers, method="POST")
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
    try:
        with opener.open(req, timeout=timeout) as resp:
            return resp.status, resp.read()
    except urllib.error.HTTPError as exc:
        try:
            payload = exc.read()
        except Exception:
            payload = b""
        return exc.code, payload


class HttpLLMClient:
    """OpenAI-compatible /chat/completions client (non-streaming)."""

    def __init__(
        self,
        config: Config,
        *,
        transport: Transport | None = None,
        sleep: Callable[[float], None] = time.sleep,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        self.config = config
        self._transport = transport or _default_transport
        self._sleep = sleep
        self._clock = clock

    def _build_payload(self, req: LLMRequest) -> dict[str, Any]:
        cfg = self.config
        thinking = cfg.thinking if req.thinking is None else req.thinking
        effort = cfg.reasoning_effort if req.reasoning_effort is None else req.reasoning_effort
        budget = (
            cfg.reasoning_budget_tokens
            if req.reasoning_budget_tokens is None
            else req.reasoning_budget_tokens
        )
        if effort == "off":
            thinking = False
        payload: dict[str, Any] = {
            "model": cfg.model,
            "messages": [m.wire() for m in req.messages],
            "stream": False,
            "chat_template_kwargs": {"enable_thinking": bool(thinking)},
        }
        if thinking:
            if effort:
                payload["reasoning_effort"] = effort
            if budget is not None:
                payload["reasoning_budget_tokens"] = budget
        temperature = cfg.temperature if req.temperature is None else req.temperature
        if temperature is not None:
            payload["temperature"] = temperature
        max_tokens = cfg.max_tokens if req.max_tokens is None else req.max_tokens
        if max_tokens is not None:
            payload["max_tokens"] = max_tokens
        if req.tools:
            payload["tools"] = req.tools
        return payload

    def complete(self, req: LLMRequest) -> LLMResponse:
        cfg = self.config
        payload = self._build_payload(req)
        body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
        headers = {
            "Content-Type": "application/json; charset=utf-8",
            "Authorization": f"Bearer {cfg.api_key}",
        }
        url = cfg.base_url.rstrip("/") + "/chat/completions"
        timeout = req.timeout_s if req.timeout_s is not None else cfg.timeout_s
        attempts_allowed = 1 + cfg.max_retries
        started = self._clock()
        last_error: LLMError | None = None

        for attempt in range(1, attempts_allowed + 1):
            try:
                status, resp_bytes = self._transport(url, headers, body, timeout)
            except (socket.timeout, TimeoutError) as exc:
                last_error = LLMError("timeout", f"request timed out: {exc}", attempts=attempt, elapsed_ms=int((self._clock() - started) * 1000), retryable=True)
            except (urllib.error.URLError, ConnectionError, OSError) as exc:
                reason = getattr(exc, "reason", exc)
                kind = "timeout" if isinstance(reason, (socket.timeout, TimeoutError)) else "connect"
                last_error = LLMError(kind, f"{kind} error: {reason}", attempts=attempt, elapsed_ms=int((self._clock() - started) * 1000), retryable=True)
            else:
                if status < 200 or status >= 300:
                    excerpt = resp_bytes.decode("utf-8", errors="replace")[: cfg.error_body_excerpt_chars]
                    retryable = status in RETRYABLE_STATUS
                    last_error = LLMError(
                        "http",
                        f"HTTP {status}",
                        status=status,
                        attempts=attempt,
                        elapsed_ms=int((self._clock() - started) * 1000),
                        body_excerpt=excerpt,
                        retryable=retryable,
                    )
                else:
                    try:
                        data = json.loads(resp_bytes.decode("utf-8"))
                        return self._parse_response(data, payload, attempts=attempt, started=started)
                    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
                        last_error = LLMError(
                            "protocol",
                            f"invalid JSON response: {exc}",
                            status=status,
                            attempts=attempt,
                            elapsed_ms=int((self._clock() - started) * 1000),
                            body_excerpt=resp_bytes.decode("utf-8", errors="replace")[: cfg.error_body_excerpt_chars],
                            retryable=True,
                        )
                    except LLMError as exc:
                        exc.attempts = attempt
                        exc.elapsed_ms = int((self._clock() - started) * 1000)
                        last_error = exc

            if last_error is not None and (not last_error.retryable or attempt >= attempts_allowed):
                raise last_error
            self._sleep(1.0 * (3 ** (attempt - 1)))

        raise last_error or LLMError("protocol", "request failed without an error")

    def _parse_response(
        self, data: Any, payload: dict[str, Any], *, attempts: int, started: float
    ) -> LLMResponse:
        cfg = self.config
        if not isinstance(data, dict) or not isinstance(data.get("choices"), list) or not data["choices"]:
            raise LLMError("protocol", "response missing choices", retryable=True)
        choice = data["choices"][0]
        message = choice.get("message") if isinstance(choice, dict) else None
        if not isinstance(message, dict):
            raise LLMError("protocol", "response missing message", retryable=True)

        text = message.get("content")
        text = "" if text is None else str(text)
        reasoning = ""
        reasoning_field: str | None = None
        for field in ("reasoning_content", "reasoning"):
            value = message.get(field)
            if isinstance(value, str) and value:
                reasoning = value
                reasoning_field = field
                break

        usage_raw = data.get("usage") if isinstance(data.get("usage"), dict) else None
        if usage_raw is None:
            prompt_tokens = estimate_messages_tokens(payload["messages"])
            completion_tokens = estimate_tokens(text) + estimate_tokens(reasoning)
            usage = Usage(
                prompt_tokens=prompt_tokens,
                completion_tokens=completion_tokens,
                reasoning_tokens=estimate_tokens(reasoning),
                cached_prompt_tokens=0,
                total_tokens=prompt_tokens + completion_tokens,
                estimated=True,
            )
        else:
            prompt_tokens = int(usage_raw.get("prompt_tokens") or 0)
            completion_tokens = int(usage_raw.get("completion_tokens") or 0)
            total_tokens = int(usage_raw.get("total_tokens") or (prompt_tokens + completion_tokens))
            prompt_details = usage_raw.get("prompt_tokens_details") if isinstance(usage_raw.get("prompt_tokens_details"), dict) else {}
            cached = int(prompt_details.get("cached_tokens") or 0)
            completion_details = usage_raw.get("completion_tokens_details") if isinstance(usage_raw.get("completion_tokens_details"), dict) else {}
            rt = completion_details.get("reasoning_tokens", usage_raw.get("reasoning_tokens"))
            estimated = False
            if rt is None:
                reasoning_tokens = estimate_tokens(reasoning)
                estimated = bool(reasoning)
            else:
                reasoning_tokens = int(rt)
            usage = Usage(
                prompt_tokens=prompt_tokens,
                completion_tokens=completion_tokens,
                reasoning_tokens=reasoning_tokens,
                cached_prompt_tokens=cached,
                total_tokens=total_tokens,
                estimated=estimated,
            )

        timings = data.get("timings") if isinstance(data.get("timings"), dict) else {}
        cache_reuse = timings.get("cache_reuse") if isinstance(timings, dict) else None
        return LLMResponse(
            text=text,
            tool_calls=message.get("tool_calls"),
            reasoning=reasoning,
            reasoning_field=reasoning_field,
            finish_reason=str(choice.get("finish_reason") or "unknown"),
            model=str(data.get("model") or cfg.model),
            usage=usage,
            elapsed_ms=int((self._clock() - started) * 1000),
            attempts=attempts,
            cache_reuse=cache_reuse,
            raw_request=payload,
            raw_response=data,
        )
