"""Deterministic verification of ActionReceipts and error signature normalization."""

from __future__ import annotations

import json
import re
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Callable, Mapping

from .action import ActionReceipt

OBSERVED_MAX_CHARS = 200
SIGNATURE_MAX_CHARS = 160
CRITERION_TYPES = {"exit_code", "stdout_contains", "json_assert", "file_exists", "custom"}
JSON_OPS = {"eq", "ne", "in", "contains", "gt", "lt", "exists", "regex"}

_MISSING = object()
_UUID_RE = re.compile(r"\b[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}\b", re.I)
_TS_RE = re.compile(r"\d{4}-\d{2}-\d{2}[t ]\d{2}:\d{2}:\d{2}(?:\.\d+)?(?:z|[+-]\d{2}:?\d{2})?", re.I)
_WIN_PATH_RE = re.compile(r"\b[A-Za-z]:\\[^\s'\"<>|]+")
_POSIX_PATH_RE = re.compile(r"(?<![A-Za-z0-9:])/(?:[A-Za-z0-9_.\-]+/)*[A-Za-z0-9_.\-]+")
_HEX0X_RE = re.compile(r"0x[0-9a-f]+", re.I)
_HEX_RE = re.compile(r"\b[0-9a-f]{8,}\b", re.I)
_ID_RE = re.compile(r"\b(?:act|ver|ckpt)-\d+(?:-\d+)?\b", re.I)
_NUM_RE = re.compile(r"\d+")
_EXCEPTION_RE = re.compile(r"(?:^|\n)(?:Traceback \(most recent call last\)|[\w.]+(?:Error|Exception)\b)")
_PATH_TOKEN_RE = re.compile(r"\.([A-Za-z0-9_\-]+)|\[(\d+)\]")


@dataclass
class VerifyResult:
    verify_id: str
    action_id: str
    passed: bool
    observed: str
    error_signature: str | None
    detail: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @property
    def state_patch(self) -> dict[str, Any]:
        if not self.passed:
            return {}
        return {"flags": {"fail_streak": 0, "last_failure_signature": None}}

    def __getitem__(self, key: str) -> Any:
        return getattr(self, key)


@dataclass
class VerifyContext:
    store: Any = None
    work_root: Path | None = None
    extra: dict[str, Any] = field(default_factory=dict)


class _Outcome:
    def __init__(
        self,
        passed: bool,
        observed: str,
        *,
        source: str = "criterion_mismatch",
        raw: str | None = None,
        detail: dict[str, Any] | None = None,
        extractor_error: str | None = None,
    ) -> None:
        self.passed = passed
        self.observed = str(observed)[:OBSERVED_MAX_CHARS]
        self.source = source
        self.raw = raw if raw is not None else f"{self.observed}"
        self.detail = dict(detail or {})
        if extractor_error:
            self.detail["extractor_error"] = extractor_error


def _normalize_signature_text(raw: str) -> str:
    text = (raw or "").strip()
    line = ""
    for candidate in text.splitlines():
        if candidate.strip():
            line = candidate.strip()
            break
    line = line[:500].lower()
    line = _UUID_RE.sub("<uuid>", line)
    line = _TS_RE.sub("<ts>", line)
    line = _WIN_PATH_RE.sub("<path>", line)
    line = _POSIX_PATH_RE.sub("<path>", line)
    line = _HEX0X_RE.sub("<hex>", line)
    line = _HEX_RE.sub("<hex>", line)
    line = _ID_RE.sub("<id>", line)
    line = _NUM_RE.sub("#", line)
    line = re.sub(r"\s+", " ", line).strip()
    line = line.strip(".,;:'\"!?()[]{}<>")
    return line


def normalize_signature(tool: str, source: str, raw: str | None) -> str:
    norm = _normalize_signature_text(raw or "")
    if not norm:
        norm = "unknown"
    signature = f"{tool or 'unknown'}|{source or 'unknown'}|{norm}"
    return signature[:SIGNATURE_MAX_CHARS]


def _full_stream(receipt: ActionReceipt, stream: str, store: Any = None, work_root: Path | None = None) -> str:
    spill = getattr(receipt, "spill_pointer", None)
    if stream == "stdout" and spill and str(spill).endswith(".stdout.txt"):
        if store is not None:
            try:
                return store.read_text(spill)
            except Exception:
                pass
        elif work_root is not None:
            try:
                path = (Path(work_root) / spill).resolve()
                path.relative_to(Path(work_root).resolve())
                return path.read_text(encoding="utf-8", errors="replace")
            except Exception:
                pass
    if stream == "stdout":
        return receipt.stdout_excerpt
    return receipt.stderr_excerpt


def full_output(receipt: ActionReceipt, stream: str = "stdout", store: Any = None) -> str:
    return _full_stream(receipt, stream, store=store)


def _failure_source_for_receipt(receipt: ActionReceipt) -> str:
    if receipt.status == "timeout":
        return "timeout"
    if receipt.status == "invalid":
        return "unknown_tool" if receipt.exit_code == 127 else "invalid_args"
    if receipt.status == "error":
        stderr = receipt.stderr_excerpt or ""
        if _EXCEPTION_RE.search(stderr):
            return "exception"
        return "rejected"
    return "criterion_mismatch"


def _config_error(ctype: str, reason: str, observed: str | None = None) -> _Outcome:
    text = observed or f"invalid criterion: {reason}"
    return _Outcome(
        False,
        text,
        source="verify_config",
        raw=f"{ctype}:{reason}",
        detail={"criterion_type": ctype, "expected": None, "actual": None},
        extractor_error="invalid_criterion",
    )


def _parse_json_path(path: Any) -> tuple[list[str | int] | None, str | None]:
    if not isinstance(path, str) or not path.startswith("$"):
        return None, "path must start with '$'"
    rest = path[1:]
    tokens: list[str | int] = []
    pos = 0
    while pos < len(rest):
        match = _PATH_TOKEN_RE.match(rest, pos)
        if not match:
            return None, f"unsupported path syntax near {rest[pos:]!r}"
        if match.group(1) is not None:
            tokens.append(match.group(1))
        else:
            tokens.append(int(match.group(2)))
        pos = match.end()
    return tokens, None


def _resolve_json_path(data: Any, tokens: list[str | int]) -> Any:
    current = data
    for token in tokens:
        if isinstance(token, int):
            if not isinstance(current, list) or token >= len(current):
                return _MISSING
            current = current[token]
        else:
            if not isinstance(current, dict) or token not in current:
                return _MISSING
            current = current[token]
    return current


def _apply_json_op(op: str, actual: Any, value: Any, compiled_regex: re.Pattern[str] | None) -> bool:
    if op == "eq":
        return actual == value
    if op == "ne":
        return actual != value
    if op == "in":
        return isinstance(value, list) and actual in value
    if op == "contains":
        if isinstance(actual, str) and isinstance(value, str):
            return value in actual
        if isinstance(actual, (list, tuple, dict)):
            return value in actual
        return False
    if op == "gt":
        return isinstance(actual, (int, float)) and not isinstance(actual, bool) and isinstance(value, (int, float)) and not isinstance(value, bool) and actual > value
    if op == "lt":
        return isinstance(actual, (int, float)) and not isinstance(actual, bool) and isinstance(value, (int, float)) and not isinstance(value, bool) and actual < value
    if op == "exists":
        return True
    if op == "regex":
        return (
            compiled_regex is not None
            and isinstance(actual, str)
            and compiled_regex.search(actual) is not None
        )
    return False


def _eval_exit_code(receipt: ActionReceipt, criterion: dict[str, Any]) -> _Outcome:
    ctype = "exit_code"
    if "in" in criterion:
        expected = criterion.get("in")
        if not isinstance(expected, list) or not expected:
            return _config_error(ctype, "in must be a non-empty list")
        passed = receipt.exit_code in expected
        expected_label = f"in={expected}"
    else:
        expected = criterion.get("equals", 0)
        if isinstance(expected, bool) or not isinstance(expected, int):
            return _config_error(ctype, "equals must be an integer")
        passed = receipt.exit_code == expected
        expected_label = f"equals={expected}"
    observed = f"exit_code={receipt.exit_code} vs {expected_label}"
    return _Outcome(
        passed,
        observed,
        source="criterion_mismatch" if not passed else "criterion_mismatch",
        raw=observed,
        detail={"criterion_type": ctype, "expected": expected, "actual": receipt.exit_code},
    )


def _eval_stdout_contains(receipt: ActionReceipt, criterion: dict[str, Any], store: Any) -> _Outcome:
    ctype = "stdout_contains"
    text = criterion.get("text")
    if not isinstance(text, str) or text == "":
        return _config_error(ctype, "text must be a non-empty string")
    case_sensitive = criterion.get("case_sensitive", False)
    if not isinstance(case_sensitive, bool):
        return _config_error(ctype, "case_sensitive must be a boolean")
    full = _full_stream(receipt, "stdout", store=store)
    haystack = full if case_sensitive else full.casefold()
    needle = text if case_sensitive else text.casefold()
    passed = needle in haystack
    observed = f"stdout {'contains' if passed else 'missing'} {text[:60]!r}"
    return _Outcome(
        passed,
        observed,
        raw=observed if not passed else None,
        detail={"criterion_type": ctype, "expected": text, "actual": "matched" if passed else "unchanged"},
    )


def _eval_json_assert(receipt: ActionReceipt, criterion: dict[str, Any], store: Any) -> _Outcome:
    ctype = "json_assert"
    path = criterion.get("path")
    op = criterion.get("op")
    if op not in JSON_OPS:
        return _config_error(ctype, f"unknown op {op!r}")
    tokens, path_err = _parse_json_path(path)
    if path_err:
        return _config_error(ctype, path_err)
    if op != "exists" and "value" not in criterion:
        return _config_error(ctype, "value is required")
    value = criterion.get("value")
    compiled_regex = None
    if op == "regex":
        if not isinstance(value, str):
            return _config_error(ctype, "regex value must be a string")
        try:
            compiled_regex = re.compile(value)
        except re.error as exc:
            return _config_error(ctype, f"invalid regex: {exc}")
    if op == "in" and not isinstance(value, list):
        return _config_error(ctype, "in value must be a list")

    data = receipt.data
    if data is None:
        full = _full_stream(receipt, "stdout", store=store)
        try:
            data = json.loads(full)
        except (ValueError, TypeError) as exc:
            return _Outcome(
                False,
                f"stdout_not_json: {type(exc).__name__}",
                source="verify_config",
                raw=f"{ctype}:stdout_not_json:{type(exc).__name__}",
                detail={"criterion_type": ctype, "expected": value, "actual": None},
                extractor_error="json_parse_error",
            )
    actual = _resolve_json_path(data, tokens or [])
    if actual is _MISSING:
        observed = f"{path}:path_missing"
        return _Outcome(
            False,
            observed,
            raw=observed,
            detail={"criterion_type": ctype, "expected": value, "actual": None},
        )
    passed = _apply_json_op(op, actual, value, compiled_regex)
    if passed:
        observed = f"{path}: {actual!r}"
    else:
        observed = f"{path}:expected={value!r}:got={actual!r}"
    return _Outcome(
        passed,
        observed,
        raw=observed if not passed else None,
        detail={"criterion_type": ctype, "expected": value, "actual": actual},
    )


def _eval_file_exists(receipt: ActionReceipt, criterion: dict[str, Any], work_root: Path | None) -> _Outcome:
    ctype = "file_exists"
    rel = criterion.get("path")
    if not isinstance(rel, str) or not rel:
        return _config_error(ctype, "path must be a non-empty string")
    non_empty = criterion.get("non_empty", False)
    contains = criterion.get("contains")
    if not isinstance(non_empty, bool):
        return _config_error(ctype, "non_empty must be a boolean")
    if contains is not None and not isinstance(contains, str):
        return _config_error(ctype, "contains must be a string")
    root = (work_root or Path.cwd()).resolve()
    candidate_rel = Path(rel)
    if candidate_rel.is_absolute() or re.match(r"^[A-Za-z]:", rel) or rel.startswith(("/", "\\")):
        observed = f"path_outside_root: {rel}"
        return _Outcome(
            False,
            observed,
            source="verify_config",
            raw=f"{ctype}:path_outside_root",
            detail={"criterion_type": ctype, "expected": rel, "actual": None},
            extractor_error="path_outside_root",
        )
    target = (root / candidate_rel).resolve()
    try:
        target.relative_to(root)
    except ValueError:
        observed = f"path_outside_root: {rel}"
        return _Outcome(
            False,
            observed,
            source="verify_config",
            raw=f"{ctype}:path_outside_root",
            detail={"criterion_type": ctype, "expected": rel, "actual": None},
            extractor_error="path_outside_root",
        )
    exists = target.exists()
    if not exists:
        observed = f"file missing: {rel}"
        return _Outcome(
            False,
            observed,
            raw=observed,
            detail={"criterion_type": ctype, "expected": rel, "actual": False},
        )
    if not target.is_file():
        observed = f"not a file: {rel}"
        return _Outcome(
            False,
            observed,
            raw=observed,
            detail={"criterion_type": ctype, "expected": rel, "actual": "directory"},
        )
    if non_empty and target.stat().st_size == 0:
        observed = f"file empty: {rel}"
        return _Outcome(
            False,
            observed,
            raw=observed,
            detail={"criterion_type": ctype, "expected": "non_empty", "actual": "empty"},
        )
    if contains is not None:
        try:
            text = target.read_text(encoding="utf-8", errors="replace")
        except OSError as exc:
            return _Outcome(
                False,
                f"read_error: {type(exc).__name__}",
                source="verify_config",
                raw=f"{ctype}:read_error",
                detail={"criterion_type": ctype, "expected": contains, "actual": None},
                extractor_error="read_error",
            )
        if contains not in text:
            observed = f"file does not contain {contains[:60]!r}"
            return _Outcome(
                False,
                observed,
                raw=observed,
                detail={"criterion_type": ctype, "expected": contains, "actual": "missing"},
            )
    return _Outcome(
        True,
        f"file exists: {rel}",
        raw=None,
        detail={"criterion_type": ctype, "expected": rel, "actual": "exists"},
    )


def _custom_non_empty_output(receipt: ActionReceipt, criterion: dict[str, Any], ctx: Any) -> tuple[bool, str]:
    text = (receipt.stdout_excerpt or "").strip()
    return bool(text), "output non-empty" if text else "output empty"


def _custom_always_pass(receipt: ActionReceipt, criterion: dict[str, Any], ctx: Any) -> tuple[bool, str]:
    return True, "always_pass"


def _custom_is_error_false(receipt: ActionReceipt, criterion: dict[str, Any], ctx: Any) -> tuple[bool, str]:
    data = receipt.data
    if data is None:
        store = getattr(ctx, "store", None)
        full = _full_stream(receipt, "stdout", store=store)
        try:
            data = json.loads(full)
        except (ValueError, TypeError):
            data = None
    if isinstance(data, dict) and "error" in data:
        ok = data.get("error") is False
        return ok, "error is false" if ok else "error is not false"
    if receipt.status == "ok" and int(receipt.exit_code) == 0:
        return True, "receipt status ok"
    return False, "stdout_not_json" if data is None else "error is not false"


CUSTOM_CHECKS: dict[str, Callable[..., Any]] = {
    "non_empty_output": _custom_non_empty_output,
    "always_pass": _custom_always_pass,
    "is_error_false": _custom_is_error_false,
}


def _eval_custom(
    receipt: ActionReceipt,
    criterion: dict[str, Any],
    ctx: VerifyContext,
    custom_checks: Mapping[str, Callable[..., Any]] | None,
) -> _Outcome:
    ctype = "custom"
    name = criterion.get("name")
    if not isinstance(name, str) or not name:
        return _config_error(ctype, "name must be a non-empty string")
    checks = dict(CUSTOM_CHECKS)
    if custom_checks:
        checks.update(custom_checks)
    check = checks.get(name)
    if check is None:
        observed = f"unknown_custom: {name}"
        return _Outcome(
            False,
            observed,
            source="verify_config",
            raw=f"unknown_custom:{name}",
            detail={"criterion_type": ctype, "expected": name, "actual": None},
            extractor_error="unknown_custom",
        )
    try:
        result = check(receipt, criterion, ctx)
    except Exception as exc:
        observed = f"custom_exception: {type(exc).__name__}"
        return _Outcome(
            False,
            observed,
            source="verify_config",
            raw=f"custom_exception:{type(exc).__name__}",
            detail={"criterion_type": ctype, "expected": name, "actual": None},
            extractor_error="custom_exception",
        )
    detail: dict[str, Any] = {}
    if isinstance(result, tuple):
        if len(result) >= 3 and isinstance(result[2], dict):
            detail.update(result[2])
        passed = bool(result[0]) if result else False
        observed = str(result[1]) if len(result) >= 2 else ("passed" if passed else "failed")
    else:
        passed = bool(result)
        observed = "passed" if passed else "failed"
    extractor_error = detail.get("extractor_error")
    source = "verify_config" if extractor_error else "criterion_mismatch"
    return _Outcome(
        passed,
        observed,
        source=source,
        raw=None if passed else observed,
        detail={"criterion_type": ctype, "expected": name, "actual": passed, **detail},
    )


def evaluate_criterion(
    receipt: ActionReceipt,
    criterion: Any,
    *,
    store: Any = None,
    work_root: Path | None = None,
    custom_checks: Mapping[str, Callable[..., Any]] | None = None,
    ctx: Any = None,
    verify_id: str = "",
) -> VerifyResult:
    verify_ctx = ctx if ctx is not None else VerifyContext(store=store, work_root=work_root)
    if not isinstance(criterion, dict):
        outcome = _config_error("unknown", "criterion must be an object")
    else:
        ctype = criterion.get("type")
        if ctype not in CRITERION_TYPES:
            outcome = _config_error(str(ctype), f"unknown criterion type {ctype!r}")
        elif receipt.status in {"timeout", "invalid"}:
            source = _failure_source_for_receipt(receipt)
            observed = f"status={receipt.status} exit_code={receipt.exit_code}"
            outcome = _Outcome(
                False,
                observed,
                source=source,
                raw=f"{ctype}:status={receipt.status}",
                detail={"criterion_type": ctype, "expected": criterion.get("equals", criterion.get("in")), "actual": receipt.exit_code},
            )
        elif ctype == "exit_code":
            outcome = _eval_exit_code(receipt, criterion)
        elif ctype == "stdout_contains":
            outcome = _eval_stdout_contains(receipt, criterion, store)
        elif ctype == "json_assert":
            outcome = _eval_json_assert(receipt, criterion, store)
        elif ctype == "file_exists":
            outcome = _eval_file_exists(receipt, criterion, work_root)
        else:
            outcome = _eval_custom(receipt, criterion, verify_ctx, custom_checks)

    if outcome.passed:
        error_signature = None
    else:
        source = outcome.source
        raw = outcome.raw
        if receipt.status in {"error", "timeout", "invalid"} and source == "criterion_mismatch":
            source = _failure_source_for_receipt(receipt)
        error_signature = normalize_signature(receipt.tool, source, raw)
    return VerifyResult(
        verify_id=verify_id,
        action_id=receipt.action_id,
        passed=outcome.passed,
        observed=outcome.observed,
        error_signature=error_signature,
        detail=outcome.detail,
    )


def _derive_ids(receipt: ActionReceipt, step: int | None, seq: int) -> tuple[int, int]:
    if step is not None:
        return step, seq
    match = re.match(r"^act-(\d+)-(\d+)$", receipt.action_id or "")
    if match:
        return int(match.group(1)), int(match.group(2))
    return 0, seq


def run_verify(
    receipt: ActionReceipt,
    criterion: Any,
    *,
    store: Any = None,
    work_root: Path | None = None,
    custom_checks: Mapping[str, Callable[..., Any]] | None = None,
    ctx: Any = None,
    verify_id: str | None = None,
    step: int | None = None,
    seq: int = 1,
    tracer: Any = None,
) -> VerifyResult:
    resolved_step, resolved_seq = _derive_ids(receipt, step, seq)
    if verify_id is None:
        verify_id = f"ver-{resolved_step:04d}-{resolved_seq:02d}"
    result = evaluate_criterion(
        receipt,
        criterion,
        store=store,
        work_root=work_root,
        custom_checks=custom_checks,
        ctx=ctx,
        verify_id=verify_id,
    )
    if tracer is not None:
        data: dict[str, Any] = {
            "verify_id": result.verify_id,
            "action_id": result.action_id[:80],
            "passed": result.passed,
            "observed": result.observed[:160],
            "error_signature": (result.error_signature or "")[:160],
        }
        try:
            tracer.emit(
                "verify.result",
                step=resolved_step,
                state_from="verify",
                state_to="checkpoint" if result.passed else "fail_loop",
                data=data,
            )
        except Exception:
            pass
    return result


def verify_state_patch(result: VerifyResult) -> dict[str, Any]:
    return result.state_patch
