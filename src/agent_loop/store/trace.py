"""Trace events and usage metering."""

from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from ..config import Config
from ..errors import LLMError
from ..llm.client import LLMRequest, LLMResponse
from .run_store import RunStore

USAGE_KEYS = ("llm_calls", "prompt_tokens", "completion_tokens", "reasoning_tokens", "elapsed_ms")


def now_iso() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="milliseconds").replace("+00:00", "Z")


class UsageMeter:
    def __init__(self) -> None:
        self._total = {
            "llm_calls": 0,
            "prompt_tokens": 0,
            "completion_tokens": 0,
            "reasoning_tokens": 0,
            "cached_prompt_tokens": 0,
            "elapsed_ms": 0,
        }
        self._by_purpose: dict[str, dict[str, int]] = {}
        self._extra: dict[str, int] = {}

    def add_metric(self, name: str, delta: int = 1) -> None:
        self._extra[name] = self._extra.get(name, 0) + delta

    def extras(self) -> dict[str, int]:
        return dict(self._extra)

    def add(self, resp: LLMResponse, purpose: str) -> None:
        usage = resp.usage
        prompt_tokens = usage.prompt_tokens if usage else 0
        completion_tokens = usage.completion_tokens if usage else 0
        reasoning_tokens = usage.reasoning_tokens if usage else 0
        cached = usage.cached_prompt_tokens if usage else 0
        elapsed = resp.elapsed_ms
        bucket = self._by_purpose.setdefault(
            purpose or "general",
            {"llm_calls": 0, "prompt_tokens": 0, "completion_tokens": 0, "reasoning_tokens": 0, "cached_prompt_tokens": 0, "elapsed_ms": 0},
        )
        for target in (self._total, bucket):
            target["llm_calls"] += 1
            target["prompt_tokens"] += prompt_tokens
            target["completion_tokens"] += completion_tokens
            target["reasoning_tokens"] += reasoning_tokens
            target["cached_prompt_tokens"] += cached
            target["elapsed_ms"] += elapsed

    def totals(self) -> dict[str, int]:
        return dict(self._total)

    def seed(self, totals: dict[str, Any] | None, by_purpose: dict[str, dict[str, Any]] | None = None) -> None:
        """Overwrite cumulative counters, typically on resume from state.usage."""
        if isinstance(totals, dict):
            for key in (*USAGE_KEYS, "cached_prompt_tokens"):
                if key in totals:
                    try:
                        self._total[key] = int(totals.get(key, 0) or 0)
                    except (TypeError, ValueError):
                        self._total[key] = 0
        if isinstance(by_purpose, dict):
            restored: dict[str, dict[str, int]] = {}
            for purpose, bucket in by_purpose.items():
                if not isinstance(bucket, dict):
                    continue
                restored[str(purpose)] = {
                    key: int(bucket.get(key, 0) or 0)
                    for key in ("llm_calls", "prompt_tokens", "completion_tokens", "reasoning_tokens", "cached_prompt_tokens", "elapsed_ms")
                }
            self._by_purpose = restored

    def state_usage(self) -> dict[str, int]:
        totals = self._total
        return {key: totals[key] for key in USAGE_KEYS}

    def by_purpose(self) -> dict[str, dict[str, int]]:
        return {k: dict(v) for k, v in self._by_purpose.items()}

    def flush(self, store: RunStore) -> None:
        metrics = {
            "schema_version": "0.1",
            "run_id": store.run_id,
            **self._total,
            **self._extra,
            "by_purpose": self.by_purpose(),
            "updated_at": now_iso(),
        }
        store.write_json("metrics.json", metrics)


class Tracer:
    """Append trace events and log LLM calls with raw captures + metrics."""

    def __init__(self, store: RunStore, config: Config) -> None:
        self.store = store
        self.config = config
        self.run_id = store.run_id
        self.meter = UsageMeter()
        self.seq = self._max_seq(store.read_jsonl("trace.jsonl"))
        self._raw_seq = self._next_raw_seq()

    @staticmethod
    def _max_seq(records: list[dict[str, Any]]) -> int:
        max_seq = 0
        for record in records:
            try:
                max_seq = max(max_seq, int(record.get("seq", 0)))
            except (TypeError, ValueError):
                continue
        return max_seq

    def count(self, metric: str, delta: int = 1) -> None:
        self.meter.add_metric(metric, delta)
        self.meter.flush(self.store)

    def _next_raw_seq(self) -> int:
        raw_dir = self.store.root / "l2" / "raw"
        raw_dir.mkdir(parents=True, exist_ok=True)
        max_seq = 0
        for item in raw_dir.iterdir():
            if item.is_file() and item.name.startswith("llm-") and item.name.endswith(".json"):
                digits = item.name[4:-5]
                if digits.isdigit():
                    max_seq = max(max_seq, int(digits))
        return max_seq + 1

    def emit(
        self,
        event: str,
        *,
        step: int = 0,
        state_from: str | None = None,
        state_to: str | None = None,
        llm: dict[str, Any] | None = None,
        window_tokens: int | None = None,
        refs: list[str] | None = None,
        data: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        if data is not None:
            compact = json.dumps(data, ensure_ascii=False, separators=(",", ":"))
            if len(compact) > self.config.trace_data_max_chars:
                raise ValueError(
                    f"trace data too large: {len(compact)} > {self.config.trace_data_max_chars}"
                )
        self.seq += 1
        record: dict[str, Any] = {
            "ts": now_iso(),
            "run_id": self.run_id,
            "seq": self.seq,
            "step": step,
            "event": event,
            "state_from": state_from,
            "state_to": state_to,
            "refs": list(refs or []),
        }
        if llm is not None:
            record["llm"] = llm
        if window_tokens is not None:
            record["window_tokens"] = window_tokens
        if data is not None:
            record["data"] = data
        self.store.append_jsonl("trace.jsonl", record)
        return record

    def _write_raw(self, req: LLMRequest, resp: LLMResponse, purpose: str, *, allow_raw: bool = True) -> str | None:
        if not self.config.log_raw_llm or not allow_raw:
            return None
        raw = {
            "purpose": purpose,
            "request": resp.raw_request
            or {
                "model": self.config.model,
                "messages": [{"role": m.role, "content": m.content} for m in req.messages],
            },
            "response": resp.raw_response,
            "text": resp.text,
            "reasoning": resp.reasoning,
            "usage": resp.usage.to_dict() if resp.usage else None,
            "elapsed_ms": resp.elapsed_ms,
            "attempts": resp.attempts,
            "model": resp.model,
        }
        rel = f"l2/raw/llm-{self._raw_seq:04d}.json"
        self._raw_seq += 1
        return self.store.write_json(rel, raw)

    def _effective_thinking(self, req: LLMRequest) -> tuple[bool, str, int | None]:
        cfg = self.config
        thinking = cfg.thinking if req.thinking is None else req.thinking
        effort = cfg.reasoning_effort if req.reasoning_effort is None else req.reasoning_effort
        budget = cfg.reasoning_budget_tokens if req.reasoning_budget_tokens is None else req.reasoning_budget_tokens
        if effort == "off":
            thinking = False
        if not thinking:
            return False, "", None
        return True, effort, budget

    def log_llm(
        self,
        step: int,
        req: LLMRequest,
        resp: LLMResponse,
        *,
        purpose: str = "general",
        state: str | None = None,
        log_raw: bool | None = None,
    ) -> list[str]:
        refs: list[str] = []
        raw_rel = self._write_raw(req, resp, purpose, allow_raw=False if log_raw is False else True)
        if raw_rel:
            refs.append(raw_rel)
        self.meter.add(resp, purpose)
        self.meter.flush(self.store)
        thinking, effort, budget = self._effective_thinking(req)
        usage = resp.usage
        llm_block = {
            "model": resp.model or self.config.model,
            "thinking": thinking,
            "effort": effort,
            "budget_tokens": budget,
            "purpose": purpose,
            "prompt_tokens": usage.prompt_tokens if usage else 0,
            "completion_tokens": usage.completion_tokens if usage else 0,
            "reasoning_tokens": usage.reasoning_tokens if usage else 0,
            "reasoning_estimated": bool(usage.estimated) if usage else True,
            "cached_prompt_tokens": usage.cached_prompt_tokens if usage else 0,
            "elapsed_ms": resp.elapsed_ms,
            "attempts": resp.attempts,
            "finish_reason": resp.finish_reason,
        }
        data: dict[str, Any] = {"purpose": purpose}
        if state:
            data["state"] = state
        self.emit("llm_response", step=step, llm=llm_block, refs=refs, data=data)
        return refs

    def log_llm_error(
        self,
        step: int,
        req: LLMRequest,
        err: LLMError,
        *,
        purpose: str = "general",
        state: str | None = None,
    ) -> None:
        data: dict[str, Any] = {
            "kind": err.kind,
            "status": err.status,
            "attempts": err.attempts,
            "purpose": purpose,
            "body_excerpt": (err.body_excerpt or "")[: self.config.error_body_excerpt_chars],
        }
        if state:
            data["state"] = state
        try:
            self.emit("llm_error", step=step, data=data)
        except ValueError:
            data.pop("body_excerpt", None)
            self.emit("llm_error", step=step, data=data)
