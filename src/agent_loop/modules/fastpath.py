"""FastPath: deterministic guarded path library (no LLM dependencies)."""

from __future__ import annotations

import copy
import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from ..store.run_store import RunStore

PATHS_REL = "memory/paths.json"
CERTS_REL = "memory/certificates.jsonl"

HIT = "hit"
MISS = "miss"
UNKNOWN = "unknown"

OPS = frozenset({"eq", "neq", "contains", "not_contains", "equals_json", "empty", "non_empty", "exists", "in"})
VALUE_OPS = frozenset({"eq", "neq", "contains", "not_contains", "equals_json", "in"})
CTX_FIELDS = frozenset({"ctx.task_tag", "ctx.step_goal_key", "ctx.last_tool", "ctx.phase", "ctx.brief_version"})
SIMPLE_RECEIPT_FIELDS = frozenset({"receipt.tool", "receipt.status", "receipt.exit_code", "receipt.stdout", "receipt.stderr"})
TEXT_RECEIPT_FIELDS = frozenset({"receipt.stdout", "receipt.stderr"})
EXPECTED_RECEIPT_KEYS = frozenset({"tool", "status", "exit_code", "json_equals"})
VERIFY_TYPES = frozenset({"exit_code", "stdout_contains", "json_assert", "file_exists", "custom"})
DEFAULT_SAVED_PROMPT_TOKENS_EST = 1500
MAX_PATHS = 32
MAX_PATHS_BYTES = 16 * 1024

_MISSING = object()
_NO_JSON = object()
_MISSING_PATH = object()
_UNRESOLVED = object()


class PathSchemaError(ValueError):
    """Invalid PathEntry/precondition schema."""


def _now_iso() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="milliseconds").replace("+00:00", "Z")


def _default_stats() -> dict[str, Any]:
    return {
        "uses": 0,
        "successes": 0,
        "failures": 0,
        "last_used": None,
        "guard_unknowns": 0,
        "last_failure_signature": None,
    }


def _validate_ref(value: Any, where: str) -> None:
    if not isinstance(value, str) or not value:
        raise PathSchemaError(f"{where}: $ref must be non-empty string")
    if value == "ctx.step_goal_key" or value == "receipt.stdout":
        return
    if value.startswith("receipt.json.") and all(seg for seg in value[len("receipt.json.") :].split(".")):
        return
    raise PathSchemaError(f"{where}: disallowed $ref {value!r}")


def _validate_argument_value(value: Any, where: str) -> None:
    if isinstance(value, dict):
        if "$ref" in value:
            if set(value) != {"$ref"}:
                raise PathSchemaError(f"{where}: $ref object must contain only '$ref'")
            _validate_ref(value["$ref"], where)
            return
        for key, item in value.items():
            _validate_argument_value(item, f"{where}.{key}")
    elif isinstance(value, list):
        for index, item in enumerate(value):
            _validate_argument_value(item, f"{where}[{index}]")


def validate_path_entry(entry: Any, *, index: int | None = None) -> dict[str, Any]:
    where = f"paths[{index}]" if index is not None else "path"
    if not isinstance(entry, dict):
        raise PathSchemaError(f"{where}: entry must be an object")
    path_id = entry.get("path_id")
    if not isinstance(path_id, str) or not path_id.strip():
        raise PathSchemaError(f"{where}: path_id must be non-empty string")
    name = entry.get("name")
    if name is None:
        name = path_id
    if not isinstance(name, str) or not name.strip():
        raise PathSchemaError(f"{where}: name must be non-empty string")
    status = entry.get("status", "active")
    if status not in {"active", "suspect", "deprecated"}:
        raise PathSchemaError(f"{where}: invalid status {status!r}")

    raw_preconditions = entry.get("precondition", [])
    if not isinstance(raw_preconditions, list):
        raise PathSchemaError(f"{where}: precondition must be a list")
    preconditions: list[dict[str, Any]] = []
    for p_index, pred in enumerate(raw_preconditions):
        p_where = f"{where}.precondition[{p_index}]"
        if not isinstance(pred, dict):
            raise PathSchemaError(f"{p_where}: predicate must be an object")
        field = pred.get("field")
        op = pred.get("op")
        if not isinstance(field, str) or not field:
            raise PathSchemaError(f"{p_where}: field must be non-empty string")
        if field.startswith("ctx."):
            if field not in CTX_FIELDS:
                raise PathSchemaError(f"{p_where}: unknown ctx field {field!r}")
        elif field.startswith("receipt."):
            if field not in SIMPLE_RECEIPT_FIELDS:
                if not (field.startswith("receipt.json.") and all(seg for seg in field[len("receipt.json.") :].split("."))):
                    raise PathSchemaError(f"{p_where}: invalid receipt field {field!r}")
        else:
            raise PathSchemaError(f"{p_where}: field must start with ctx. or receipt.")
        if op not in OPS:
            raise PathSchemaError(f"{p_where}: invalid op {op!r}")
        if op in VALUE_OPS and "value" not in pred:
            raise PathSchemaError(f"{p_where}: op {op!r} requires value")
        if op == "in" and not isinstance(pred.get("value"), list):
            raise PathSchemaError(f"{p_where}: op 'in' requires list value")
        normalized = {"field": field, "op": op}
        if "value" in pred:
            normalized["value"] = copy.deepcopy(pred["value"])
        preconditions.append(normalized)

    raw_actions = entry.get("actions")
    if not isinstance(raw_actions, list) or not (1 <= len(raw_actions) <= 3):
        raise PathSchemaError(f"{where}: actions must contain 1-3 items")
    actions: list[dict[str, Any]] = []
    for a_index, action in enumerate(raw_actions):
        a_where = f"{where}.actions[{a_index}]"
        if not isinstance(action, dict):
            raise PathSchemaError(f"{a_where}: action must be an object")
        tool = action.get("tool")
        if not isinstance(tool, str) or not tool.strip():
            raise PathSchemaError(f"{a_where}: tool must be non-empty string")
        arguments = action.get("arguments", {})
        if not isinstance(arguments, dict):
            raise PathSchemaError(f"{a_where}: arguments must be an object")
        _validate_argument_value(arguments, f"{a_where}.arguments")
        actions.append({"tool": tool, "arguments": copy.deepcopy(arguments)})

    expected = entry.get("expected_receipt", {})
    if not isinstance(expected, dict):
        raise PathSchemaError(f"{where}: expected_receipt must be an object")
    unknown_expected = set(expected) - EXPECTED_RECEIPT_KEYS
    if unknown_expected:
        raise PathSchemaError(f"{where}: unknown expected_receipt keys {sorted(unknown_expected)}")

    verify = entry.get("verify")
    if not isinstance(verify, dict) or verify.get("type") not in VERIFY_TYPES:
        raise PathSchemaError(f"{where}: verify.type must be one of {sorted(VERIFY_TYPES)}")

    stats = _default_stats()
    raw_stats = entry.get("stats")
    if raw_stats is not None:
        if not isinstance(raw_stats, dict):
            raise PathSchemaError(f"{where}: stats must be an object")
        for key in ("uses", "successes", "failures", "guard_unknowns"):
            if key in raw_stats:
                value = raw_stats[key]
                if isinstance(value, bool) or not isinstance(value, int) or value < 0:
                    raise PathSchemaError(f"{where}.stats.{key}: must be non-negative int")
                stats[key] = value
        if "last_used" in raw_stats:
            stats["last_used"] = raw_stats["last_used"]
        if "last_failure_signature" in raw_stats:
            stats["last_failure_signature"] = raw_stats["last_failure_signature"]

    normalized: dict[str, Any] = {
        "schema_version": entry.get("schema_version", "0.1"),
        "path_id": path_id,
        "name": name,
        "status": status,
        "precondition": preconditions,
        "actions": actions,
        "expected_receipt": copy.deepcopy(expected),
        "verify": copy.deepcopy(verify),
        "stats": stats,
        "created_at": entry.get("created_at") or "",
    }
    for optional in ("source", "notes"):
        if optional in entry:
            normalized[optional] = entry[optional]
    return normalized


def _validate_paths_list(entries: list[Any]) -> list[dict[str, Any]]:
    normalized: list[dict[str, Any]] = []
    seen: set[str] = set()
    for index, entry in enumerate(entries):
        item = validate_path_entry(entry, index=index)
        if item["path_id"] in seen:
            raise PathSchemaError(f"duplicate path_id {item['path_id']!r}")
        seen.add(item["path_id"])
        normalized.append(item)
    return normalized


def load_paths(source: RunStore | Path | str | list[Any] | dict[str, Any]) -> list[dict[str, Any]]:
    if isinstance(source, RunStore):
        raw = source.read_json(PATHS_REL, default={"schema_version": "0.1", "entries": []})
    elif isinstance(source, (str, Path)):
        raw = json.loads(Path(source).read_text(encoding="utf-8"))
    else:
        raw = source
    if isinstance(raw, dict):
        entries = raw.get("entries", [])
    elif isinstance(raw, list):
        entries = raw
    else:
        raise PathSchemaError("paths data must be an object with 'entries' or a list")
    if not isinstance(entries, list):
        raise PathSchemaError("paths entries must be a list")
    return _validate_paths_list(entries)


def save_paths(store: RunStore, paths: list[dict[str, Any]]) -> dict[str, Any]:
    payload = {"schema_version": "0.1", "entries": paths}
    store.write_json(PATHS_REL, payload)
    return payload


def _get_ctx_value(ctx: Any, key: str) -> Any:
    if isinstance(ctx, dict):
        return ctx.get(key, _MISSING)
    return getattr(ctx, key, _MISSING)


def _describe(pred: dict[str, Any]) -> str:
    text = f"{pred.get('field')} {pred.get('op')}"
    if "value" in pred:
        rendered = json.dumps(pred["value"], ensure_ascii=False)
        text += f" {rendered[:60]}"
    return text


def _apply_op(op: str, actual: Any, expected: Any) -> bool | None:
    if op == "eq":
        return actual == expected
    if op == "neq":
        return actual != expected
    if op in {"contains", "not_contains"}:
        if isinstance(actual, str) and isinstance(expected, str):
            found = expected in actual
            return found if op == "contains" else not found
        if isinstance(actual, (list, tuple, dict)):
            found = expected in actual
            return found if op == "contains" else not found
        return None
    if op == "equals_json":
        return actual == expected
    if op == "empty":
        return actual is None or actual == "" or actual == [] or actual == {}
    if op == "non_empty":
        if actual is None or actual == "" or actual == [] or actual == {}:
            return False
        return True
    if op == "exists":
        return True
    if op == "in":
        if not isinstance(expected, list):
            return None
        return actual in expected
    return None


def _ctx_failed(entry: dict[str, Any], ctx: Any) -> list[str]:
    failed: list[str] = []
    for pred in entry.get("precondition", []):
        field = pred.get("field", "")
        if not field.startswith("ctx."):
            continue
        value = _get_ctx_value(ctx, field[4:])
        if value is _MISSING or value is None:
            failed.append(f"{field} inapplicable")
            continue
        if _apply_op(pred["op"], value, pred.get("value")) is not True:
            failed.append(_describe(pred))
    return failed


def ctx_matches(entry: dict[str, Any], ctx: Any) -> bool:
    return not _ctx_failed(entry, ctx)


def _get_json_path(data: Any, path: str) -> Any:
    current = data
    for segment in path.split("."):
        if isinstance(current, dict) and segment in current:
            current = current[segment]
        elif isinstance(current, list) and segment.isdigit() and int(segment) < len(current):
            current = current[int(segment)]
        else:
            return _MISSING_PATH
    return current


def _receipt_json(receipt: Any) -> tuple[bool, Any]:
    if not isinstance(receipt, dict):
        return False, None
    if "json" in receipt:
        if receipt["json"] is None:
            return False, None
        return True, receipt["json"]
    raw = receipt.get("stdout_excerpt", receipt.get("stdout"))
    if not isinstance(raw, str) or not raw.strip() or receipt.get("truncated"):
        return False, None
    try:
        return True, json.loads(raw)
    except (ValueError, TypeError):
        return False, None


def _lookup_receipt(receipt: Any, field: str) -> Any:
    if not isinstance(receipt, dict):
        return _MISSING
    if field == "receipt.tool":
        return receipt.get("tool", _MISSING)
    if field == "receipt.status":
        return receipt.get("status", _MISSING)
    if field == "receipt.exit_code":
        return receipt.get("exit_code", _MISSING)
    if field == "receipt.stdout":
        if "stdout_excerpt" in receipt:
            return receipt["stdout_excerpt"]
        if "stdout" in receipt:
            return receipt["stdout"]
        return _MISSING
    if field == "receipt.stderr":
        if "stderr_excerpt" in receipt:
            return receipt["stderr_excerpt"]
        if "stderr" in receipt:
            return receipt["stderr"]
        return _MISSING
    if field.startswith("receipt.json."):
        found, data = _receipt_json(receipt)
        if not found:
            return _NO_JSON
        return _get_json_path(data, field[len("receipt.json.") :])
    return _MISSING


def _eval_receipt_predicate(pred: dict[str, Any], receipt: Any) -> bool | None:
    field = pred["field"]
    op = pred["op"]
    expected = pred.get("value")
    value = _lookup_receipt(receipt, field)
    if value is _NO_JSON:
        return None
    if value is _MISSING_PATH:
        if op == "exists":
            return False
        return None
    if value is _MISSING:
        return None
    if op == "exists":
        return True
    truncated = isinstance(receipt, dict) and bool(receipt.get("truncated")) and field in TEXT_RECEIPT_FIELDS
    if truncated:
        if op == "contains":
            if isinstance(value, str) and isinstance(expected, str):
                return True if expected in value else None
            return None
        if op in {"not_contains", "empty", "non_empty", "eq", "neq", "equals_json", "in"}:
            return None
    return _apply_op(op, value, expected)


def eval_receipt_guard(preconditions: list[dict[str, Any]], receipt: Any) -> tuple[str, list[str]]:
    receipt_preds = [p for p in preconditions if p.get("field", "").startswith("receipt.")]
    if not receipt_preds:
        return MISS, ["empty receipt guard"]
    rcpt = receipt if isinstance(receipt, dict) else {}
    if rcpt.get("status") in {"error", "timeout", "invalid"} or rcpt.get("exit_code") not in (0, None):
        return MISS, [f"receipt is_error (status={rcpt.get('status')!r}, exit_code={rcpt.get('exit_code')!r})"]
    failed: list[str] = []
    saw_unknown = False
    for pred in receipt_preds:
        result = _eval_receipt_predicate(pred, rcpt)
        if result is False:
            return MISS, failed + [_describe(pred)]
        if result is None:
            saw_unknown = True
            failed.append(_describe(pred))
    if saw_unknown:
        return UNKNOWN, failed
    return HIT, []


def eval_guard(entry: dict[str, Any], ctx: Any, receipt: Any) -> dict[str, Any]:
    ctx_failed = _ctx_failed(entry, ctx)
    if ctx_failed:
        return {
            "path_id": entry.get("path_id"),
            "result": MISS,
            "failed_predicates": ctx_failed,
            "candidate": False,
        }
    result, failed = eval_receipt_guard(entry.get("precondition", []), receipt)
    return {
        "path_id": entry.get("path_id"),
        "result": result,
        "failed_predicates": failed,
        "candidate": True,
    }


def resolve_candidates(paths: list[dict[str, Any]], ctx: Any) -> list[dict[str, Any]]:
    return [entry for entry in paths if entry.get("status") == "active" and ctx_matches(entry, ctx)]


def _resolve_ref(ref: str, ctx: Any, receipt: Any) -> Any:
    if ref == "ctx.step_goal_key":
        value = _get_ctx_value(ctx, "step_goal_key")
        if value is _MISSING or value is None:
            return _UNRESOLVED
        return value
    if ref == "receipt.stdout":
        if not isinstance(receipt, dict) or receipt.get("truncated"):
            return _UNRESOLVED
        value = receipt.get("stdout_excerpt", receipt.get("stdout"))
        if value is None:
            return _UNRESOLVED
        return value
    if ref.startswith("receipt.json."):
        value = _lookup_receipt(receipt, ref)
        if value is _MISSING or value is _NO_JSON or value is _MISSING_PATH:
            return _UNRESOLVED
        return value
    return _UNRESOLVED


def _resolve_args(value: Any, ctx: Any, receipt: Any) -> tuple[bool, Any, list[str]]:
    if isinstance(value, dict):
        if "$ref" in value:
            resolved = _resolve_ref(value["$ref"], ctx, receipt)
            if resolved is _UNRESOLVED:
                return False, None, [value["$ref"]]
            return True, resolved, []
        resolved_dict: dict[str, Any] = {}
        for key, item in value.items():
            ok, resolved_item, missing = _resolve_args(item, ctx, receipt)
            if not ok:
                return False, None, missing
            resolved_dict[key] = resolved_item
        return True, resolved_dict, []
    if isinstance(value, list):
        resolved_list: list[Any] = []
        for item in value:
            ok, resolved_item, missing = _resolve_args(item, ctx, receipt)
            if not ok:
                return False, None, missing
            resolved_list.append(resolved_item)
        return True, resolved_list, []
    return True, value, []


def resolve_actions(entry: dict[str, Any], ctx: Any, receipt: Any) -> tuple[bool, list[dict[str, Any]], list[str]]:
    resolved_actions: list[dict[str, Any]] = []
    for action in entry.get("actions", []):
        ok, arguments, missing = _resolve_args(action.get("arguments", {}), ctx, receipt)
        if not ok:
            return False, [], missing
        resolved_actions.append({"tool": action["tool"], "arguments": arguments})
    return True, resolved_actions, []


def build_fastpath_decision(
    entry: dict[str, Any],
    ctx: Any,
    receipt: Any,
    *,
    step: int,
    resolved_actions: list[dict[str, Any]] | None = None,
) -> dict[str, Any]:
    if resolved_actions is None:
        ok, resolved_actions, missing = resolve_actions(entry, ctx, receipt)
        if not ok:
            raise PathSchemaError(f"cannot resolve fastpath action refs: {missing}")
    if not resolved_actions:
        raise PathSchemaError("fastpath entry has no resolvable actions")
    first = resolved_actions[0]
    path_id = entry["path_id"]
    return {
        "decision_id": f"fp-{step:04d}-{path_id}",
        "action": {"kind": "tool", "tool": first["tool"], "arguments": copy.deepcopy(first["arguments"])},
        "success_criterion": copy.deepcopy(entry.get("verify", {})),
        "fallback": {"type": "think"},
        "memory_points": [],
        "rationale": f"fastpath:{path_id}"[:200],
        "final": False,
        "fastpath": {
            "path_id": path_id,
            "actions": copy.deepcopy(resolved_actions),
            "expected_receipt": copy.deepcopy(entry.get("expected_receipt", {})),
        },
    }


def check_expected_receipt(entry: dict[str, Any], receipt: Any) -> tuple[bool, list[str]]:
    expected = entry.get("expected_receipt") or {}
    if not isinstance(receipt, dict):
        return False, ["receipt is not an object"]
    errors: list[str] = []
    if not expected:
        if receipt.get("status") != "ok":
            errors.append(f"status={receipt.get('status')!r} != 'ok'")
        if receipt.get("exit_code") not in (0, None):
            errors.append(f"exit_code={receipt.get('exit_code')!r} not in (0, None)")
        return not errors, errors
    if "tool" in expected and receipt.get("tool") != expected["tool"]:
        errors.append(f"tool={receipt.get('tool')!r} != {expected['tool']!r}")
    if "status" in expected and receipt.get("status") != expected["status"]:
        errors.append(f"status={receipt.get('status')!r} != {expected['status']!r}")
    if "exit_code" in expected and receipt.get("exit_code") != expected["exit_code"]:
        errors.append(f"exit_code={receipt.get('exit_code')!r} != {expected['exit_code']!r}")
    if "json_equals" in expected:
        found, data = _receipt_json(receipt)
        if not found:
            errors.append("json_equals: receipt has no valid JSON")
        elif data != expected["json_equals"]:
            errors.append("json_equals mismatch")
    return not errors, errors


def _find_entry(paths: list[dict[str, Any]], path_id: str) -> dict[str, Any] | None:
    for entry in paths:
        if entry.get("path_id") == path_id:
            return entry
    return None


def update_stats(
    paths: list[dict[str, Any]],
    path_id: str,
    *,
    uses: int = 0,
    successes: int = 0,
    failures: int = 0,
    guard_unknowns: int = 0,
    last_failure_signature: str | None = None,
    now: str | None = None,
) -> dict[str, Any] | None:
    entry = _find_entry(paths, path_id)
    if entry is None:
        return None
    stats = entry.setdefault("stats", _default_stats())
    for key, value in _default_stats().items():
        stats.setdefault(key, value)
    if uses:
        stats["uses"] = int(stats["uses"]) + uses
        stats["last_used"] = now or _now_iso()
    if successes:
        stats["successes"] = int(stats["successes"]) + successes
    if failures:
        stats["failures"] = int(stats["failures"]) + failures
        if last_failure_signature is not None:
            stats["last_failure_signature"] = last_failure_signature
    if guard_unknowns:
        stats["guard_unknowns"] = int(stats["guard_unknowns"]) + guard_unknowns
    return entry


def _emit(tracer: Any, event: str, *, step: int = 0, state_from: str | None = None, data: dict[str, Any] | None = None, refs: list[str] | None = None) -> None:
    if tracer is None:
        return
    tracer.emit(event, step=step, state_from=state_from, state_to=None, refs=refs or [], data=data)


def _count(tracer: Any, metric: str, delta: int = 1) -> None:
    if tracer is None:
        return
    counter = getattr(tracer, "count", None)
    if callable(counter):
        counter(metric, delta)


def demote_if_needed(paths: list[dict[str, Any]], path_id: str, *, tracer: Any = None, step: int = 0) -> bool:
    entry = _find_entry(paths, path_id)
    if entry is None:
        return False
    stats = entry.get("stats") or {}
    uses = int(stats.get("uses", 0))
    successes = int(stats.get("successes", 0))
    failures = int(stats.get("failures", 0))
    should_demote = failures >= 2 or (uses >= 2 and (successes / uses) < 0.5)
    if not should_demote or entry.get("status") == "suspect":
        return False
    entry["status"] = "suspect"
    _emit(
        tracer,
        "path_demoted",
        step=step,
        state_from="fastpath",
        data={"path_id": path_id, "reason": f"stats failures={failures} uses={uses} successes={successes}"},
    )
    return True


def mark_suspect(
    paths: list[dict[str, Any]],
    path_id: str,
    *,
    reason: str = "drift",
    tracer: Any = None,
    step: int = 0,
) -> bool:
    entry = _find_entry(paths, path_id)
    if entry is None or entry.get("status") == "suspect":
        return False
    entry["status"] = "suspect"
    _emit(tracer, "path_demoted", step=step, state_from="fastpath", data={"path_id": path_id, "reason": reason})
    return True


def _canonical_json(value: Any) -> str:
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"))


def compute_receipt_hash(receipt: Any, arguments: Any = None) -> str:
    rcpt = receipt if isinstance(receipt, dict) else {}
    args = arguments if arguments is not None else rcpt.get("arguments", {})
    payload = {
        "tool": rcpt.get("tool"),
        "arguments": args,
        "status": rcpt.get("status"),
        "exit_code": rcpt.get("exit_code"),
        "json": rcpt.get("json"),
    }
    return hashlib.sha256(_canonical_json(payload).encode("utf-8")).hexdigest()


def compute_saved_prompt_tokens_est(store: RunStore, *, default: int = DEFAULT_SAVED_PROMPT_TOKENS_EST, window: int = 5) -> int:
    try:
        records = store.read_jsonl("trace.jsonl")
    except Exception:
        return default
    values: list[int] = []
    for record in reversed(records):
        if record.get("event") != "llm_response":
            continue
        llm = record.get("llm") or {}
        if llm.get("purpose") != "think":
            continue
        tokens = int(llm.get("prompt_tokens", 0) or 0)
        if tokens > 0:
            values.append(tokens)
        if len(values) >= window:
            break
    if values:
        return int(round(sum(values) / len(values)))
    return default


def build_certificate(
    *,
    path_id: str,
    step: int,
    receipt: Any,
    arguments: Any = None,
    saved_prompt_tokens_est: int = DEFAULT_SAVED_PROMPT_TOKENS_EST,
    bypassed_think: bool = True,
    run_id: str | None = None,
    action_id: str | None = None,
    decision_id: str | None = None,
    ts: str | None = None,
) -> dict[str, Any]:
    cert: dict[str, Any] = {
        "cert_id": f"cert-{int(step):04d}-{path_id}",
        "path_id": path_id,
        "step": int(step),
        "bypassed_think": bool(bypassed_think),
        "saved_prompt_tokens_est": int(saved_prompt_tokens_est),
        "receipt_hash": compute_receipt_hash(receipt, arguments),
        "ts": ts or _now_iso(),
    }
    if run_id is not None:
        cert["run_id"] = run_id
    if action_id is not None:
        cert["action_id"] = action_id
    if decision_id is not None:
        cert["decision_id"] = decision_id
    return cert


def load_certificates(store: RunStore) -> list[dict[str, Any]]:
    return store.read_jsonl(CERTS_REL)


def issue_certificate(
    store: RunStore,
    *,
    path_id: str,
    step: int,
    receipt: Any,
    arguments: Any = None,
    saved_prompt_tokens_est: int | None = None,
    bypassed_think: bool = True,
    run_id: str | None = None,
    action_id: str | None = None,
    decision_id: str | None = None,
    ts: str | None = None,
    tracer: Any = None,
) -> dict[str, Any]:
    if saved_prompt_tokens_est is None:
        saved_prompt_tokens_est = compute_saved_prompt_tokens_est(store)
    cert = build_certificate(
        path_id=path_id,
        step=step,
        receipt=receipt,
        arguments=arguments,
        saved_prompt_tokens_est=saved_prompt_tokens_est,
        bypassed_think=bypassed_think,
        run_id=run_id if run_id is not None else store.run_id,
        action_id=action_id,
        decision_id=decision_id,
        ts=ts,
    )
    store.append_jsonl(CERTS_REL, cert)
    _emit(
        tracer,
        "fastpath_certificate",
        step=int(step),
        state_from="fastpath",
        refs=[CERTS_REL],
        data={
            "cert_id": cert["cert_id"],
            "path_id": path_id,
            "bypassed_think": cert["bypassed_think"],
            "saved_prompt_tokens_est": cert["saved_prompt_tokens_est"],
        },
    )
    _count(tracer, "saved_prompt_tokens_est", int(cert["saved_prompt_tokens_est"]))
    return cert


def _reflect_key(entry: dict[str, Any]) -> tuple[Any, Any, Any]:
    task_tag = None
    step_goal_key = None
    for pred in entry.get("precondition", []):
        if pred.get("op") == "eq" and pred.get("field") == "ctx.task_tag":
            task_tag = pred.get("value")
        elif pred.get("op") == "eq" and pred.get("field") == "ctx.step_goal_key":
            step_goal_key = pred.get("value")
    actions = entry.get("actions") or []
    tool = actions[0].get("tool") if actions else None
    return (task_tag, step_goal_key, tool)


def register_from_receipt(
    ctx: Any,
    receipt: Any,
    verify: Any,
    *,
    paths: list[dict[str, Any]],
    now: str | None = None,
) -> dict[str, Any] | None:
    if not isinstance(verify, dict) or verify.get("passed") is not True:
        return None
    if not isinstance(receipt, dict):
        return None
    tool = receipt.get("tool")
    if not isinstance(tool, str) or not tool.strip():
        return None
    if receipt.get("status") != "ok" or receipt.get("exit_code") not in (0, None):
        return None
    found_json, json_data = _receipt_json(receipt)
    if not found_json or not isinstance(json_data, (dict, list)):
        return None
    step_goal_key = _get_ctx_value(ctx, "step_goal_key")
    if step_goal_key is _MISSING or not isinstance(step_goal_key, str) or not step_goal_key:
        return None
    task_tag = _get_ctx_value(ctx, "task_tag")
    if task_tag is _MISSING:
        task_tag = None
    raw_arguments = receipt.get("arguments", {})
    if not isinstance(raw_arguments, dict):
        return None
    resolved_args: dict[str, Any] = {}
    for key, value in raw_arguments.items():
        if value == step_goal_key:
            resolved_args[key] = {"$ref": "ctx.step_goal_key"}
        else:
            return None
    key = (task_tag, step_goal_key, tool)
    for existing in paths:
        if _reflect_key(existing) == key:
            return None
    criterion = {
        k: copy.deepcopy(v)
        for k, v in verify.items()
        if k not in {"passed", "observed", "error_signature", "verify_id", "action_id", "detail"}
    }
    if "type" not in criterion:
        return None
    next_index = len(paths) + 1
    entry = {
        "schema_version": "0.1",
        "path_id": f"p-reflect-{next_index:03d}",
        "name": f"learned:{tool}",
        "status": "active",
        "precondition": [
            *(
                [{"field": "ctx.task_tag", "op": "eq", "value": task_tag}]
                if task_tag is not None
                else []
            ),
            {"field": "ctx.step_goal_key", "op": "eq", "value": step_goal_key},
            {"field": "receipt.tool", "op": "eq", "value": tool},
            {"field": "receipt.status", "op": "eq", "value": "ok"},
        ],
        "actions": [{"tool": tool, "arguments": resolved_args}],
        "expected_receipt": {"tool": tool, "status": "ok", "exit_code": 0},
        "verify": criterion,
        "stats": _default_stats(),
        "created_at": now or _now_iso(),
        "source": "reflect",
    }
    try:
        normalized = validate_path_entry(entry)
    except PathSchemaError:
        return None
    if len(paths) >= MAX_PATHS:
        return None
    candidate_payload = {"schema_version": "0.1", "entries": [*paths, normalized]}
    if len(json.dumps(candidate_payload, ensure_ascii=False).encode("utf-8")) > MAX_PATHS_BYTES:
        return None
    paths.append(normalized)
    return normalized
