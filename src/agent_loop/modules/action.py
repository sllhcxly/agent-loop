"""Action execution: DecisionCard action specs -> ActionReceipt."""

from __future__ import annotations

import concurrent.futures
import hashlib
import json
import time
from dataclasses import asdict, dataclass, field
from typing import Any, Callable, Protocol

from ..errors import AgentLoopError
from ..store.run_store import RunStore
from ..tools.base import ToolContext, ToolRegistry, ToolResult

STDOUT_EXCERPT_LIMIT = 4000
STDERR_EXCERPT_LIMIT = 2000
DEFAULT_SPILL_READ_LIMIT = 6000


class InteractionPort(Protocol):
    def reply(self, message: str) -> str: ...
    def final(self, message: str) -> str: ...
    def ask_user(self, question: str) -> str: ...


class NullInteractionPort:
    """Default offline port: echoes messages and answers ask_user with empty text."""

    def reply(self, message: str) -> str:
        return message

    def final(self, message: str) -> str:
        return message

    def ask_user(self, question: str) -> str:
        return ""


@dataclass
class ActionReceipt:
    action_id: str
    tool: str
    arguments_digest: str
    status: str
    exit_code: int
    stdout_excerpt: str
    stderr_excerpt: str
    truncated: bool
    spill_pointer: str | None
    next_read_command: str | None
    duration_ms: int
    data: Any = None

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "ActionReceipt":
        known = {key: data.get(key) for key in cls.__dataclass_fields__ if key in data}
        return cls(**known)

    def __getitem__(self, key: str) -> Any:
        return getattr(self, key)


def canonical_arguments_digest(arguments: Any) -> str:
    text = json.dumps(arguments, ensure_ascii=False, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(text.encode("utf-8")).hexdigest()[:16]


def _validate_argument_value(value: Any, schema: Any) -> str | None:
    if not isinstance(schema, dict):
        return None
    expected_type = schema.get("type")
    if expected_type:
        type_ok = True
        if expected_type == "string":
            type_ok = isinstance(value, str)
        elif expected_type == "integer":
            type_ok = isinstance(value, int) and not isinstance(value, bool)
        elif expected_type == "number":
            type_ok = isinstance(value, (int, float)) and not isinstance(value, bool)
        elif expected_type == "boolean":
            type_ok = isinstance(value, bool)
        elif expected_type == "array":
            type_ok = isinstance(value, list)
        elif expected_type == "object":
            type_ok = isinstance(value, dict)
        elif expected_type == "null":
            type_ok = value is None
        if not type_ok:
            return f"expected {expected_type}, got {type(value).__name__}"
    if "enum" in schema and isinstance(schema["enum"], list) and value not in schema["enum"]:
        return f"value {value!r} not in enum"
    if isinstance(value, dict) and schema.get("type") == "object":
        props = schema.get("properties") if isinstance(schema.get("properties"), dict) else {}
        required = schema.get("required") if isinstance(schema.get("required"), list) else []
        for key in required:
            if key not in value:
                return f"missing required argument: {key}"
        for key, item in value.items():
            if key in props:
                err = _validate_argument_value(item, props[key])
                if err:
                    return f"argument {key}: {err}"
    elif isinstance(value, list) and schema.get("type") == "array" and isinstance(schema.get("items"), dict):
        for index, item in enumerate(value):
            err = _validate_argument_value(item, schema["items"])
            if err:
                return f"argument[{index}]: {err}"
    return None


def validate_arguments(schema: Any, arguments: Any) -> list[str]:
    errors: list[str] = []
    if not isinstance(arguments, dict):
        return ["arguments: must be an object"]
    if not isinstance(schema, dict) or not schema:
        return []
    props = schema.get("properties") if isinstance(schema.get("properties"), dict) else {}
    required = schema.get("required") if isinstance(schema.get("required"), list) else []
    for key in required:
        if key not in arguments:
            errors.append(f"arguments.{key}: required")
    for key, value in arguments.items():
        if key in props:
            err = _validate_argument_value(value, props[key])
            if err:
                errors.append(f"arguments.{key}: {err}")
    return errors


def _truncate_stream(
    text: str,
    limit: int,
    *,
    spill_rel: str,
    store: RunStore | None,
) -> tuple[str, bool, str | None, str | None]:
    if len(text) <= limit:
        return text, False, None, None
    if store is not None:
        store.write_text(spill_rel, text)
    remaining = len(text)
    for _ in range(3):
        marker = f"\n…[truncated {remaining} chars; full: {spill_rel}]"
        prefix_len = max(0, limit - len(marker))
        new_remaining = max(0, len(text) - prefix_len)
        if new_remaining == remaining:
            break
        remaining = new_remaining
    marker = f"\n…[truncated {remaining} chars; full: {spill_rel}]"
    prefix_len = max(0, limit - len(marker))
    excerpt = text[:prefix_len] + marker
    if len(excerpt) > limit:
        excerpt = excerpt[:limit]
    offset = limit
    next_command = f"fs_read path={spill_rel} offset={offset} limit={DEFAULT_SPILL_READ_LIMIT}"
    return excerpt, True, spill_rel, next_command


def _last_exception_line(exc: BaseException) -> str:
    text = str(exc).strip()
    if text:
        line = [ln for ln in text.splitlines() if ln.strip()][-1]
    else:
        line = type(exc).__name__
    line = f"{type(exc).__name__}: {line}" if not line.startswith(type(exc).__name__) else line
    return line[:2000]


class ActionDispatcher:
    """Execute tool/message actions without raising business exceptions."""

    def __init__(
        self,
        store: RunStore | None,
        registry: ToolRegistry,
        interaction: InteractionPort | None = None,
        *,
        clock: Callable[[], float] | None = None,
        tracer: Any = None,
    ) -> None:
        self.store = store
        self.registry = registry
        self.interaction = interaction or NullInteractionPort()
        self._clock = clock or time.monotonic
        self._tracer = tracer
        self._step_counters: dict[int, int] = {}
        self._call_seq = 0

    def _next_action_id(self, step: int) -> str:
        seq = self._step_counters.get(step, 0) + 1
        self._step_counters[step] = seq
        return f"act-{step:04d}-{seq:02d}"

    def _persist_and_trace(self, receipt: ActionReceipt) -> None:
        refs: list[str] = []
        if self.store is not None:
            try:
                rel = self.store.write_json(f"l2/sources/actions/{receipt.action_id}.json", receipt.to_dict())
                refs.append(rel)
            except Exception:
                pass
        if self._tracer is not None:
            data = {
                "action_id": receipt.action_id,
                "tool": receipt.tool[:80],
                "status": receipt.status,
                "exit_code": receipt.exit_code,
                "truncated": receipt.truncated,
                "duration_ms": receipt.duration_ms,
                "spill_pointer": receipt.spill_pointer,
            }
            try:
                self._tracer.emit("action.receipt", step=0, state_from="action", state_to="verify", refs=refs, data=data)
            except Exception:
                pass

    def _make_receipt(
        self,
        *,
        action_id: str,
        tool: str,
        arguments: Any,
        status: str,
        exit_code: int,
        stdout: str = "",
        stderr: str = "",
        data: Any = None,
        duration_ms: int = 0,
    ) -> ActionReceipt:
        stdout_excerpt, out_trunc, out_rel, out_cmd = _truncate_stream(
            stdout or "", STDOUT_EXCERPT_LIMIT, spill_rel=f"l2/spilled/{action_id}.stdout.txt", store=self.store
        )
        stderr_excerpt, err_trunc, err_rel, err_cmd = _truncate_stream(
            stderr or "", STDERR_EXCERPT_LIMIT, spill_rel=f"l2/spilled/{action_id}.stderr.txt", store=self.store
        )
        spill_pointer = out_rel or err_rel
        next_command = out_cmd if out_rel else (err_cmd if err_rel else None)
        return ActionReceipt(
            action_id=action_id,
            tool=tool,
            arguments_digest=canonical_arguments_digest(arguments if arguments is not None else {}),
            status=status,
            exit_code=int(exit_code),
            stdout_excerpt=stdout_excerpt,
            stderr_excerpt=stderr_excerpt,
            truncated=bool(out_trunc or err_trunc),
            spill_pointer=spill_pointer,
            next_read_command=next_command,
            duration_ms=int(duration_ms),
            data=data,
        )

    def _interact(self, kind: str, text: str) -> str:
        port = self.interaction
        method = getattr(port, kind, None)
        if callable(method):
            result = method(text)
            return "" if result is None else str(result)
        send = getattr(port, "send", None)
        if callable(send):
            try:
                result = send(kind, text)
            except TypeError:
                result = send(text)
            return "" if result is None else str(result)
        if kind in {"reply", "final"}:
            return text
        return ""

    def execute(self, action_spec: dict[str, Any], ctx: ToolContext | None = None) -> ActionReceipt:
        ctx = ctx or ToolContext()
        if isinstance(action_spec, dict) and "kind" not in action_spec and isinstance(action_spec.get("action"), dict):
            action_spec = action_spec["action"]
        step = ctx.step
        action_id = self._next_action_id(step)
        started = self._clock()
        arguments = action_spec.get("arguments", {}) if isinstance(action_spec, dict) else {}
        tool_name = "unknown"
        receipt: ActionReceipt | None = None
        try:
            if not isinstance(action_spec, dict):
                receipt = self._make_receipt(
                    action_id=action_id,
                    tool="unknown",
                    arguments={},
                    status="invalid",
                    exit_code=2,
                    stderr="action spec must be an object",
                    duration_ms=int((self._clock() - started) * 1000),
                )
                return self._finish(receipt)

            kind = action_spec.get("kind")
            if arguments is None:
                arguments = {}
            if not isinstance(arguments, dict):
                receipt = self._make_receipt(
                    action_id=action_id,
                    tool=str(action_spec.get("tool") or f"msg:{kind}"),
                    arguments={},
                    status="invalid",
                    exit_code=2,
                    stderr="arguments: must be an object",
                    duration_ms=int((self._clock() - started) * 1000),
                )
                return self._finish(receipt)

            if kind in {"reply", "final", "ask_user"}:
                field_name = "question" if kind == "ask_user" else "message"
                message = arguments.get(field_name, "")
                tool_name = f"msg:{kind}"
                if not isinstance(message, str) or not message.strip():
                    receipt = self._make_receipt(
                        action_id=action_id,
                        tool=tool_name,
                        arguments=arguments,
                        status="invalid",
                        exit_code=2,
                        stderr=f"arguments.{field_name}: must be a non-empty string",
                        duration_ms=int((self._clock() - started) * 1000),
                    )
                    return self._finish(receipt)
                try:
                    output = self._interact(kind, message)
                    status, exit_code, stderr = "ok", 0, ""
                except Exception as exc:
                    output, status, exit_code, stderr = "", "error", 1, _last_exception_line(exc)
                receipt = self._make_receipt(
                    action_id=action_id,
                    tool=tool_name,
                    arguments=arguments,
                    status=status,
                    exit_code=exit_code,
                    stdout=output,
                    stderr=stderr,
                    data={"kind": kind, field_name: message},
                    duration_ms=int((self._clock() - started) * 1000),
                )
                return self._finish(receipt)

            if kind != "tool":
                receipt = self._make_receipt(
                    action_id=action_id,
                    tool=str(action_spec.get("tool") or "unknown"),
                    arguments=arguments,
                    status="invalid",
                    exit_code=2,
                    stderr=f"action.kind: invalid kind {kind!r}",
                    duration_ms=int((self._clock() - started) * 1000),
                )
                return self._finish(receipt)

            tool_name = str(action_spec.get("tool") or "")
            tool = self.registry.get(tool_name) if tool_name else None
            if tool is None:
                receipt = self._make_receipt(
                    action_id=action_id,
                    tool=tool_name or "unknown",
                    arguments=arguments,
                    status="invalid",
                    exit_code=127,
                    stderr=f"unknown tool: {tool_name}",
                    duration_ms=int((self._clock() - started) * 1000),
                )
                return self._finish(receipt)

            errors = validate_arguments(tool.parameters, arguments)
            if errors:
                receipt = self._make_receipt(
                    action_id=action_id,
                    tool=tool_name,
                    arguments=arguments,
                    status="invalid",
                    exit_code=2,
                    stderr="; ".join(errors),
                    duration_ms=int((self._clock() - started) * 1000),
                )
                return self._finish(receipt)

            ctx.action_id = action_id
            timeout_s = getattr(tool, "timeout_s", 30.0)
            executor = concurrent.futures.ThreadPoolExecutor(max_workers=1)
            future = executor.submit(tool.run, dict(arguments), ctx)
            try:
                result = future.result(timeout=timeout_s)
            except concurrent.futures.TimeoutError:
                future.cancel()
                elapsed = int((self._clock() - started) * 1000)
                executor.shutdown(wait=False, cancel_futures=True)
                receipt = self._make_receipt(
                    action_id=action_id,
                    tool=tool_name,
                    arguments=arguments,
                    status="timeout",
                    exit_code=124,
                    stderr=f"timeout after {timeout_s}s",
                    duration_ms=elapsed,
                )
                return self._finish(receipt)
            except TimeoutError:
                elapsed = int((self._clock() - started) * 1000)
                executor.shutdown(wait=False, cancel_futures=True)
                receipt = self._make_receipt(
                    action_id=action_id,
                    tool=tool_name,
                    arguments=arguments,
                    status="timeout",
                    exit_code=124,
                    stderr=f"timeout after {timeout_s}s",
                    duration_ms=elapsed,
                )
                return self._finish(receipt)
            except Exception as exc:
                elapsed = int((self._clock() - started) * 1000)
                executor.shutdown(wait=False, cancel_futures=True)
                receipt = self._make_receipt(
                    action_id=action_id,
                    tool=tool_name,
                    arguments=arguments,
                    status="error",
                    exit_code=1,
                    stderr=_last_exception_line(exc),
                    duration_ms=elapsed,
                )
                return self._finish(receipt)
            executor.shutdown(wait=True)

            if not isinstance(result, ToolResult):
                receipt = self._make_receipt(
                    action_id=action_id,
                    tool=tool_name,
                    arguments=arguments,
                    status="error",
                    exit_code=1,
                    stderr=f"tool returned invalid result type: {type(result).__name__}",
                    duration_ms=int((self._clock() - started) * 1000),
                )
                return self._finish(receipt)

            exit_code = int(result.exit_code)
            if result.ok and exit_code == 0:
                status = "ok"
            elif result.ok and exit_code != 0:
                status = "error"
            elif not result.ok:
                status = "error"
                if exit_code == 0:
                    exit_code = 1
            else:
                status = "ok"
            receipt = self._make_receipt(
                action_id=action_id,
                tool=tool_name,
                arguments=arguments,
                status=status,
                exit_code=exit_code,
                stdout=result.stdout or "",
                stderr=result.stderr or "",
                data=result.data,
                duration_ms=int((self._clock() - started) * 1000),
            )
            return self._finish(receipt)
        except Exception as exc:
            receipt = self._make_receipt(
                action_id=action_id,
                tool=tool_name,
                arguments=arguments if isinstance(arguments, dict) else {},
                status="error",
                exit_code=1,
                stderr=_last_exception_line(exc),
                duration_ms=int((self._clock() - started) * 1000),
            )
            return self._finish(receipt)

    def _finish(self, receipt: ActionReceipt) -> ActionReceipt:
        self._persist_and_trace(receipt)
        return receipt
