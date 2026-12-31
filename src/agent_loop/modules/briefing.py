"""Briefing builder/validator/renderer and the briefing state handler."""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Any

from ..config import Config
from ..errors import StoreError
from ..store.run_store import RunStore
from ..store.trace import Tracer, now_iso
from ..tokens import estimate_tokens
from .contracts import Transition
from .window import (
    assemble_window,
    rebuild_after_compact,
    write_window,
)

POINTER_KEYS = ("how_to_check_env", "how_to_verify", "reusable_tools", "pitfalls", "files")
EXTENSION_LIST_KEYS = (
    "established_facts",
    "unverified_guesses",
    "changes_applied",
    "dead_ends",
    "archive_refs",
    "truncated_retrieval",
)


class BriefingError(Exception):
    """Base error for briefing build/validation failures."""


class BriefingValidationError(BriefingError):
    """Briefing is missing fields or violates invariants; nothing is written."""


class BriefingTooLongError(BriefingError):
    """Briefing exceeds mandatory limits even after allowed truncation."""


@dataclass
class BriefingContext:
    store: RunStore
    tracer: Tracer
    config: Config


def _clean(value: Any) -> str:
    if value is None:
        return ""
    return re.sub(r"\s+", " ", str(value)).strip()


def _truncate(text: str, limit: int) -> str:
    cleaned = _clean(text)
    if limit <= 0:
        return ""
    if len(cleaned) <= limit:
        return cleaned
    if limit == 1:
        return cleaned[:1]
    return cleaned[: limit - 1].rstrip() + "…"


def _entries(value: Any) -> list[Any]:
    if isinstance(value, list):
        return value
    if isinstance(value, dict):
        for key in ("entries", "items", "paths", "pitfalls"):
            if isinstance(value.get(key), list):
                return value[key]
    return []


def _collect_pointers(value: Any, sink: list[str]) -> None:
    if isinstance(value, str):
        item = value.strip()
        if item and item not in sink:
            sink.append(item)
    elif isinstance(value, list):
        for entry in value:
            _collect_pointers(entry, sink)
    elif isinstance(value, dict):
        for entry in value.values():
            _collect_pointers(entry, sink)


def _build_acceptance(brief: dict[str, Any]) -> list[dict[str, str]]:
    raw = brief.get("acceptance_criteria")
    if not isinstance(raw, list) or not raw:
        raise BriefingValidationError("brief.acceptance_criteria must be a non-empty list")
    if len(raw) > 8:
        raise BriefingTooLongError("acceptance_criteria exceeds 8 items")
    result: list[dict[str, str]] = []
    for index, item in enumerate(raw, start=1):
        if not isinstance(item, dict):
            raise BriefingValidationError(f"acceptance_criteria[{index}] must be an object")
        ac_id = _clean(item.get("id"))
        text = _clean(item.get("text"))
        check = _clean(item.get("check"))
        if not (ac_id and text and check):
            raise BriefingValidationError(f"acceptance_criteria[{index}] needs id/text/check")
        result.append({"id": ac_id, "text": text, "check": check})
    return result


def _build_next_actions(
    acceptance: list[dict[str, str]],
    checkpoint: dict[str, Any] | None,
) -> list[dict[str, str]]:
    actions: list[dict[str, str]] = []
    if checkpoint:
        ckpt_id = _clean(checkpoint.get("checkpoint_id")) or "unknown"
        raw_steps = checkpoint.get("next_steps") or []
        if isinstance(raw_steps, list):
            for item in raw_steps[:3]:
                done_when: str | None = None
                if isinstance(item, dict):
                    text = _clean(item.get("text"))
                    key = _clean(item.get("key")) or f"ckpt:{ckpt_id}:{len(actions) + 1}"
                    if item.get("done_when"):
                        done_when = _clean(item.get("done_when"))
                else:
                    text = _clean(item)
                    key = f"ckpt:{ckpt_id}:{len(actions) + 1}"
                if not text:
                    continue
                if len(text) > 120:
                    raise BriefingTooLongError("next_action exceeds 120 chars")
                action = {"id": f"na-{len(actions) + 1}", "text": text, "key": key}
                if done_when:
                    action["done_when"] = done_when
                actions.append(action)
    if actions:
        return actions
    for ac in acceptance[:3]:
        text = f"推进 {ac['id']}: {ac['text']}"
        if len(text) > 120:
            raise BriefingTooLongError("next_action exceeds 120 chars")
        actions.append(
            {
                "id": f"na-{len(actions) + 1}",
                "text": text,
                "key": f"ac:{ac['id']}",
                "done_when": ac["check"],
            }
        )
    return actions


def _derive_status(checkpoint: dict[str, Any] | None) -> str:
    if checkpoint is None:
        return "任务已确认，尚未开始执行"
    current_step = _clean(checkpoint.get("current_step"))
    last_result = checkpoint.get("last_result")
    passed: bool | None = None
    observed = ""
    if isinstance(last_result, dict):
        if isinstance(last_result.get("passed"), bool):
            passed = last_result["passed"]
        observed = _clean(last_result.get("observed_excerpt"))
    if current_step:
        status = current_step
        if passed is True:
            status += "（验证通过）"
        elif passed is False:
            status += "（验证未通过）"
    elif observed:
        status = f"最近操作：{observed}"
    else:
        ckpt_id = _clean(checkpoint.get("checkpoint_id"))
        status = f"已有检查点 {ckpt_id}，等待下一步" if ckpt_id else "已有检查点，等待下一步"
    return _truncate(status, 150)


def _merge_decisions(
    brief: dict[str, Any],
    previous_briefing: dict[str, Any] | None,
    extra_confirmed_decisions: list[str] | None,
) -> list[str]:
    confirmed: list[str] = []

    def add(text: Any) -> None:
        cleaned = _truncate(_clean(text), 120)
        if cleaned and cleaned not in confirmed:
            confirmed.append(cleaned)

    if previous_briefing:
        for item in previous_briefing.get("confirmed_decisions", []) or []:
            add(item)
    for item in brief.get("clarifications", []) or []:
        if isinstance(item, dict) and _clean(item.get("q")):
            add(f"{_clean(item.get('q'))} → {_clean(item.get('a'))}")
    for item in extra_confirmed_decisions or []:
        add(item)
    if len(confirmed) > 10:
        confirmed = confirmed[-10:]
    return confirmed


def _merge_deprecated(
    brief: dict[str, Any],
    previous_briefing: dict[str, Any] | None,
    extra_deprecated: list[dict[str, Any]] | None,
) -> list[dict[str, Any]]:
    merged: dict[str, dict[str, Any]] = {}

    def add(item: Any) -> None:
        if not isinstance(item, dict):
            return
        direction = _clean(item.get("direction"))
        if not direction:
            return
        reason = _clean(item.get("reason"))
        since = item.get("since", 0)
        existing = merged.get(direction)
        if existing is not None:
            if reason:
                existing["reason"] = reason
            if item.get("since") is not None:
                existing["since"] = since
        else:
            merged[direction] = {"direction": direction, "reason": reason, "since": since}

    if previous_briefing:
        for item in previous_briefing.get("deprecated_directions", []) or []:
            add(item)
    for item in brief.get("deprecated_directions", []) or []:
        add(item)
    for item in extra_deprecated or []:
        add(item)
    values = list(merged.values())
    if len(values) > 8:
        values = values[-8:]
    return values


def _build_pointers(
    brief: dict[str, Any],
    acceptance: list[dict[str, str]],
    checkpoint: dict[str, Any] | None,
    previous_briefing: dict[str, Any] | None,
    paths: list[Any],
    pitfalls: list[Any],
) -> dict[str, list[str]]:
    initial = [_truncate(_clean(item), 120) for item in brief.get("initial_pointers", []) or []]
    how_to_check_env = [item for item in initial if item][:3]

    how_to_verify = [f"{ac['id']}: {_truncate(ac['check'], 80)}" for ac in acceptance][:8]

    reusable_tools: list[str] = []
    for item in _entries(paths):
        if not isinstance(item, dict) or str(item.get("status", "")) != "active":
            continue
        path_id = _clean(item.get("path_id") or item.get("id"))
        name = _clean(item.get("name"))
        label = ": ".join(part for part in (path_id, name) if part)
        if label and label not in reusable_tools:
            reusable_tools.append(label)
        if len(reusable_tools) >= 5:
            break

    pitfall_refs: list[str] = []
    for item in _entries(pitfalls):
        if not isinstance(item, dict):
            continue
        status = _clean(item.get("status"))
        if status not in {"active", "suspect"}:
            continue
        pitfall_id = _clean(item.get("id"))
        claim = _truncate(_clean(item.get("claim") or item.get("text") or item.get("summary")), 40)
        prefix = f"{pitfall_id}: " if pitfall_id else ""
        label = f"{prefix}{claim} [{status}]".strip()
        if label and label not in pitfall_refs:
            pitfall_refs.append(label)
        if len(pitfall_refs) >= 5:
            break

    files: list[str] = []
    if previous_briefing:
        _collect_pointers(previous_briefing.get("pointers", {}).get("files", []), files)
    _collect_pointers(brief.get("initial_pointers", []) or [], files)
    if checkpoint:
        _collect_pointers(checkpoint.get("pointers"), files)
        if checkpoint.get("env_snapshot_pointer"):
            _collect_pointers(checkpoint.get("env_snapshot_pointer"), files)
    files = files[:8]

    return {
        "how_to_check_env": how_to_check_env,
        "how_to_verify": how_to_verify,
        "reusable_tools": reusable_tools,
        "pitfalls": pitfall_refs,
        "files": files,
    }


def build_briefing(
    *,
    brief: dict[str, Any],
    state: dict[str, Any],
    checkpoint: dict[str, Any] | None = None,
    previous_briefing: dict[str, Any] | None = None,
    paths: list[Any] | dict[str, Any] | None = None,
    pitfalls: list[Any] | dict[str, Any] | None = None,
    extra_confirmed_decisions: list[str] | None = None,
    extra_deprecated: list[dict[str, Any]] | None = None,
    extensions: dict[str, Any] | None = None,
    version: int | None = None,
    max_tokens: int = 1600,
    run_id: str | None = None,
    created_at: str | None = None,
) -> dict[str, Any]:
    if not isinstance(brief, dict):
        raise BriefingValidationError("brief must be an object")
    if brief.get("confirmed_by_user") is not True:
        raise BriefingValidationError("brief.confirmed_by_user must be true before building a briefing")
    objective = _clean(brief.get("goal"))
    if not objective:
        raise BriefingValidationError("brief.goal must be non-empty")
    if len(objective) > 200:
        raise BriefingTooLongError("objective exceeds 200 chars")

    acceptance = _build_acceptance(brief)

    constraints: list[str] = []
    raw_constraints = brief.get("constraints") or []
    if not isinstance(raw_constraints, list):
        raise BriefingValidationError("brief.constraints must be a list")
    for item in raw_constraints:
        cleaned = _clean(item)
        if not cleaned:
            continue
        if len(cleaned) > 120:
            raise BriefingTooLongError("hard_constraint exceeds 120 chars")
        constraints.append(cleaned)
    if len(constraints) > 10:
        raise BriefingTooLongError("hard_constraints exceeds 10 items")

    confirmed_decisions = _merge_decisions(brief, previous_briefing, extra_confirmed_decisions)
    deprecated = _merge_deprecated(brief, previous_briefing, extra_deprecated)
    next_actions = _build_next_actions(acceptance, checkpoint)
    pointers = _build_pointers(brief, acceptance, checkpoint, previous_briefing, _entries(paths), _entries(pitfalls))

    resolved_run_id = run_id or state.get("run_id") or "run"
    resolved_version = int(version) if version is not None else int(state.get("briefing_version") or 0) + 1
    if resolved_version < 1:
        raise BriefingValidationError("version must be >= 1")
    source_checkpoint_id = checkpoint.get("checkpoint_id") if checkpoint is not None else None

    briefing: dict[str, Any] = {
        "briefing_id": f"brief-{resolved_run_id}-{resolved_version:04d}",
        "version": resolved_version,
        "brief_version": brief.get("version"),
        "source_checkpoint_id": source_checkpoint_id,
        "objective": objective,
        "acceptance_criteria": acceptance,
        "hard_constraints": constraints,
        "confirmed_decisions": confirmed_decisions,
        "deprecated_directions": deprecated,
        "current_status": _derive_status(checkpoint),
        "next_actions": next_actions,
        "pointers": pointers,
        "est_tokens": 0,
        "created_at": created_at or now_iso(),
        "degraded": False,
    }
    for key in EXTENSION_LIST_KEYS:
        if isinstance(extensions, dict) and key in extensions:
            value = extensions[key]
        elif previous_briefing and isinstance(previous_briefing.get(key), list):
            value = previous_briefing[key]
        else:
            value = []
        briefing[key] = list(value) if isinstance(value, list) else []
    if isinstance(extensions, dict) and "degraded" in extensions:
        briefing["degraded"] = bool(extensions["degraded"])
    elif previous_briefing:
        briefing["degraded"] = bool(previous_briefing.get("degraded", False))

    md, est = _fit_briefing(briefing, max_tokens)
    briefing["est_tokens"] = est
    return briefing


def _fit_briefing(briefing: dict[str, Any], max_tokens: int) -> tuple[str, int]:
    md = render_briefing(briefing)
    est = estimate_tokens(md)
    if est <= max_tokens:
        return md, est

    # 1) shorten deprecated_directions reasons
    for limit in (60, 30, 12, 0):
        for item in briefing["deprecated_directions"]:
            item["reason"] = _truncate(item.get("reason", ""), limit)
        md = render_briefing(briefing)
        est = estimate_tokens(md)
        if est <= max_tokens:
            return md, est

    # 2) confirmed_decisions: keep latest N
    original_confirmed = list(briefing["confirmed_decisions"])
    for keep in range(len(original_confirmed) - 1, -1, -1):
        briefing["confirmed_decisions"] = original_confirmed[-keep:] if keep > 0 else []
        md = render_briefing(briefing)
        est = estimate_tokens(md)
        if est <= max_tokens:
            return md, est

    # 3) pointers: drop entries (longest list first, stable tie-break by key order)
    pointers = briefing["pointers"]
    while any(pointers.get(key) for key in POINTER_KEYS):
        key = max(POINTER_KEYS, key=lambda name: (len(pointers.get(name, [])), -POINTER_KEYS.index(name)))
        pointers[key].pop()
        md = render_briefing(briefing)
        est = estimate_tokens(md)
        if est <= max_tokens:
            return md, est

    raise BriefingTooLongError(f"briefing est_tokens {est} exceeds max_tokens {max_tokens}")


def render_briefing(briefing: dict[str, Any]) -> str:
    version = briefing.get("version", 1)
    source = briefing.get("source_checkpoint_id") or "none"
    lines = [f"# Briefing v{version} ({briefing.get('briefing_id', '')}) — source: {source}", ""]

    lines.append("## 目标")
    lines.append(str(briefing.get("objective", "")))
    lines.append("")

    lines.append("## 验收标准")
    criteria = briefing.get("acceptance_criteria") or []
    if criteria:
        for item in criteria:
            lines.append(f"- [{item.get('id', '')}] {item.get('text', '')}  (check: {item.get('check', '')})")
    else:
        lines.append("- （无）")
    lines.append("")

    lines.append("## 硬约束")
    constraints = briefing.get("hard_constraints") or []
    if constraints:
        lines.extend(f"- {item}" for item in constraints)
    else:
        lines.append("- （无）")
    lines.append("")

    lines.append("## 已确认决策")
    decisions = briefing.get("confirmed_decisions") or []
    if decisions:
        lines.extend(f"- {item}" for item in decisions)
    else:
        lines.append("- （无）")
    lines.append("")

    lines.append("## 废弃方向（勿再尝试）")
    deprecated = briefing.get("deprecated_directions") or []
    if deprecated:
        for item in deprecated:
            lines.append(f"- {item.get('direction', '')} — 原因: {item.get('reason', '')}")
    else:
        lines.append("- （无）")
    lines.append("")

    lines.append("## 当前状态")
    lines.append(str(briefing.get("current_status", "")))
    lines.append("")

    lines.append("## 下一步（按序）")
    actions = briefing.get("next_actions") or []
    if actions:
        for index, item in enumerate(actions, start=1):
            if isinstance(item, dict):
                line = f"{index}. {item.get('text', '')}"
                if item.get("done_when"):
                    line += f"（完成条件：{item['done_when']}）"
            else:
                line = f"{index}. {item}"
            lines.append(line)
    else:
        lines.append("- （无）")
    lines.append("")

    lines.append("## 指针（需要时再按指针读取，勿整份加载）")
    pointers = briefing.get("pointers") or {}
    for key in POINTER_KEYS:
        values = pointers.get(key) or []
        rendered = "; ".join(str(v) for v in values) if values else "-"
        lines.append(f"- {key}: {rendered}")
    _render_extensions(briefing, lines)
    return "\n".join(lines) + "\n"


def _render_extensions(briefing: dict[str, Any], lines: list[str]) -> None:
    facts = briefing.get("established_facts") or []
    if facts:
        lines.extend(["", "## 已确认事实（须带证据指针）"])
        for item in facts:
            if not isinstance(item, dict):
                continue
            carried = f" (carried_from: {item['carried_from']})" if item.get("carried_from") else ""
            lines.append(f"- {item.get('fact', '')} [evidence: {item.get('evidence_ref', '')}]{carried}")

    guesses = briefing.get("unverified_guesses") or []
    if guesses:
        lines.extend(["", "## 未验证猜测（不可当作事实）"])
        for item in guesses:
            if not isinstance(item, dict):
                continue
            lines.append(
                f"- {item.get('guess', '')} — 为何未验证: {item.get('why_unverified', '')}；如何核验: {item.get('check_how', '')}"
            )

    changes = briefing.get("changes_applied") or []
    if changes:
        lines.extend(["", "## 已落地改动"])
        for item in changes:
            if not isinstance(item, dict):
                continue
            lines.append(f"- {item.get('what', '')} @ {item.get('where', '')} (verify: {item.get('verify_ref', '')})")

    dead_ends = briefing.get("dead_ends") or []
    if dead_ends:
        lines.extend(["", "## 死路（勿重复尝试）"])
        for item in dead_ends:
            if not isinstance(item, dict):
                continue
            pit = f" [{item['pitfall_id']}]" if item.get("pitfall_id") else ""
            lines.append(f"- {item.get('direction', '')} — {item.get('why_failed', '')}{pit}")

    archive_refs = briefing.get("archive_refs") or []
    if archive_refs:
        lines.extend(["", "## 归档引用"])
        for item in archive_refs:
            if not isinstance(item, dict):
                continue
            note = f" — {item['note']}" if item.get("note") else ""
            lines.append(f"- {item.get('archive_id', '')}: {item.get('path', '')}{note}")

    truncated = briefing.get("truncated_retrieval") or []
    if truncated:
        lines.extend(["", "## 被截断输出的取回命令"])
        for item in truncated:
            if not isinstance(item, dict):
                continue
            lines.append(f"- {item.get('spill_pointer', '')} -> {item.get('next_read_command', '')}")


def _is_str_list(value: Any) -> bool:
    return isinstance(value, list) and all(isinstance(item, str) for item in value)


def validate_briefing(briefing: Any, *, state: dict[str, Any] | None = None) -> None:
    issues: list[str] = []
    if not isinstance(briefing, dict):
        raise BriefingValidationError("briefing must be an object")
    required = (
        "briefing_id",
        "version",
        "brief_version",
        "source_checkpoint_id",
        "objective",
        "acceptance_criteria",
        "hard_constraints",
        "confirmed_decisions",
        "deprecated_directions",
        "current_status",
        "next_actions",
        "pointers",
        "est_tokens",
        "created_at",
        "degraded",
        *EXTENSION_LIST_KEYS,
    )
    for key in required:
        if key not in briefing:
            issues.append(f"missing {key}")

    if issues:
        raise BriefingValidationError("invalid briefing: " + "; ".join(issues))

    if not isinstance(briefing["briefing_id"], str) or not briefing["briefing_id"].strip():
        issues.append("briefing_id must be non-empty string")
    if not isinstance(briefing["version"], int) or isinstance(briefing["version"], bool) or briefing["version"] < 1:
        issues.append("version must be positive int")
    if not isinstance(briefing["brief_version"], int) or isinstance(briefing["brief_version"], bool) or briefing["brief_version"] < 1:
        issues.append("brief_version must be positive int")
    if briefing["source_checkpoint_id"] is not None and not isinstance(briefing["source_checkpoint_id"], str):
        issues.append("source_checkpoint_id must be string or null")

    objective = briefing["objective"]
    if not isinstance(objective, str) or not objective.strip():
        issues.append("objective must be non-empty string")
    elif len(objective) > 200:
        issues.append("objective exceeds 200 chars")

    criteria = briefing["acceptance_criteria"]
    if not isinstance(criteria, list) or not (1 <= len(criteria) <= 8):
        issues.append("acceptance_criteria must have 1-8 items")
    else:
        for index, item in enumerate(criteria, start=1):
            if not isinstance(item, dict) or not all(
                isinstance(item.get(k), str) and item.get(k, "").strip() for k in ("id", "text", "check")
            ):
                issues.append(f"acceptance_criteria[{index}] needs id/text/check")

    constraints = briefing["hard_constraints"]
    if not isinstance(constraints, list) or len(constraints) > 10:
        issues.append("hard_constraints must be a list of at most 10 items")
    elif not all(isinstance(item, str) and item.strip() and len(item) <= 120 for item in constraints):
        issues.append("hard_constraints items must be non-empty strings <=120 chars")

    decisions = briefing["confirmed_decisions"]
    if not isinstance(decisions, list) or len(decisions) > 10:
        issues.append("confirmed_decisions must be a list of at most 10 items")
    elif not all(isinstance(item, str) and item.strip() and len(item) <= 120 for item in decisions):
        issues.append("confirmed_decisions items must be non-empty strings <=120 chars")

    deprecated = briefing["deprecated_directions"]
    if not isinstance(deprecated, list) or len(deprecated) > 8:
        issues.append("deprecated_directions must be a list of at most 8 items")
    else:
        for index, item in enumerate(deprecated, start=1):
            if not isinstance(item, dict) or not isinstance(item.get("direction"), str) or not item.get("direction", "").strip():
                issues.append(f"deprecated_directions[{index}] needs direction string")
            elif not isinstance(item.get("reason"), str):
                issues.append(f"deprecated_directions[{index}] needs reason string")
            elif not isinstance(item.get("since"), (int, str)) or isinstance(item.get("since"), bool):
                issues.append(f"deprecated_directions[{index}] needs since")

    status = briefing["current_status"]
    if not isinstance(status, str) or not status.strip():
        issues.append("current_status must be non-empty string")
    elif len(status) > 150:
        issues.append("current_status exceeds 150 chars")

    actions = briefing["next_actions"]
    if not isinstance(actions, list) or not (1 <= len(actions) <= 3):
        issues.append("next_actions must have 1-3 items")
    else:
        for index, item in enumerate(actions, start=1):
            if not isinstance(item, dict) or not all(
                isinstance(item.get(k), str) and item.get(k, "").strip() for k in ("id", "text", "key")
            ):
                issues.append(f"next_actions[{index}] needs id/text/key strings")
                continue
            if len(item["text"]) > 120:
                issues.append(f"next_actions[{index}].text exceeds 120 chars")
            if "done_when" in item and not (isinstance(item["done_when"], str) and item["done_when"].strip()):
                issues.append(f"next_actions[{index}].done_when must be non-empty string")

    pointers = briefing["pointers"]
    if not isinstance(pointers, dict):
        issues.append("pointers must be an object")
    else:
        for key in POINTER_KEYS:
            if key not in pointers:
                issues.append(f"pointers missing {key}")
            elif not _is_str_list(pointers.get(key)):
                issues.append(f"pointers.{key} must be list[str]")

    if not isinstance(briefing["est_tokens"], int) or isinstance(briefing["est_tokens"], bool) or briefing["est_tokens"] < 1:
        issues.append("est_tokens must be positive int")
    if not isinstance(briefing["created_at"], str) or not briefing["created_at"].strip():
        issues.append("created_at must be non-empty string")
    if not isinstance(briefing["degraded"], bool):
        issues.append("degraded must be bool")
    for key in EXTENSION_LIST_KEYS:
        if not isinstance(briefing[key], list):
            issues.append(f"{key} must be a list")

    if state is not None:
        active = state.get("active_checkpoint_id")
        if briefing["source_checkpoint_id"] != active:
            issues.append(f"source_checkpoint_id {briefing['source_checkpoint_id']!r} != state.active_checkpoint_id {active!r}")
        if state.get("brief_version") is not None and briefing["brief_version"] != state.get("brief_version"):
            issues.append(f"brief_version {briefing['brief_version']!r} != state.brief_version {state.get('brief_version')!r}")
        if state.get("briefing_version") is not None:
            try:
                if int(briefing["version"]) < int(state["briefing_version"]):
                    issues.append("version must not decrease")
            except (TypeError, ValueError):
                issues.append("state.briefing_version must be int")

    if issues:
        raise BriefingValidationError("invalid briefing: " + "; ".join(issues))


def write_briefing(store: RunStore, briefing: dict[str, Any], briefing_md: str) -> list[str]:
    store.write_json("l1/briefing.json", briefing)
    store.write_text("l1/briefing.md", briefing_md)
    return ["l1/briefing.json", "l1/briefing.md"]


def run_briefing(state: dict[str, Any], ctx: BriefingContext) -> Transition:
    step = int(state.get("step", 0) or 0)
    try:
        brief = ctx.store.read_json("l1/brief.json")
        active_id = state.get("active_checkpoint_id")
        checkpoint: dict[str, Any] | None = None
        if active_id:
            rel = f"l1/checkpoints/{active_id}.json"
            try:
                checkpoint = ctx.store.read_json(rel)
            except StoreError as exc:
                raise BriefingValidationError(f"active checkpoint not found: {active_id}") from exc
            if not isinstance(checkpoint, dict):
                raise BriefingValidationError("active checkpoint is not an object")
        previous = ctx.store.read_json("l1/briefing.json", default=None)
        paths = ctx.store.read_json("memory/paths.json", default=[])
        pitfalls = ctx.store.read_json("memory/pitfalls.json", default=[])
        version = int(state.get("briefing_version") or 0) + 1
        briefing = build_briefing(
            brief=brief,
            state=state,
            checkpoint=checkpoint,
            previous_briefing=previous if isinstance(previous, dict) else None,
            paths=paths,
            pitfalls=pitfalls,
            version=version,
            max_tokens=ctx.config.briefing_max_tokens,
            run_id=ctx.store.run_id,
            created_at=now_iso(),
        )
        validate_briefing(briefing, state=state)
        briefing_md = render_briefing(briefing)
        existing_window = ctx.store.read_json("window/current.json", default=None)
        write_briefing(ctx.store, briefing, briefing_md)
        rebuilt = False
        if isinstance(existing_window, dict) and int(existing_window.get("briefing_version") or 0) != int(briefing["version"]):
            new_window = rebuild_after_compact(
                ctx.store,
                ctx.config,
                briefing=briefing,
                briefing_md=briefing_md,
                step=step,
            )
            rebuilt = True
        elif isinstance(existing_window, dict):
            new_window = assemble_window(
                run_id=ctx.store.run_id,
                briefing=briefing,
                briefing_md=briefing_md,
                stretch_index=int(existing_window.get("stretch_index", 0)),
                last_compacted_step=existing_window.get("last_compacted_step"),
                config=ctx.config,
            )
            write_window(ctx.store, new_window)
        else:
            window_state = state.get("window") if isinstance(state.get("window"), dict) else {}
            new_window = assemble_window(
                run_id=ctx.store.run_id,
                briefing=briefing,
                briefing_md=briefing_md,
                stretch_index=int(window_state.get("stretch_index", 0) or 0),
                last_compacted_step=window_state.get("last_compacted_step"),
                config=ctx.config,
            )
            write_window(ctx.store, new_window)
    except (BriefingValidationError, BriefingTooLongError) as exc:
        ctx.tracer.emit(
            "briefing_failed",
            step=step,
            state_from="briefing",
            state_to=None,
            refs=["l1/brief.json"],
            data={"reason": str(exc)[:200]},
        )
        raise

    refs = ["l1/briefing.json", "l1/briefing.md", "window/current.json"]
    patch = {
        "briefing_version": int(briefing["version"]),
        "window": {
            "stretch_index": int(new_window["stretch_index"]),
            "est_input_tokens": int(new_window["est_input_tokens"]),
            "max_input_tokens": int(new_window["max_input_tokens"]),
            "last_compacted_step": new_window.get("last_compacted_step"),
        },
    }
    ctx.tracer.emit(
        "briefing_built",
        step=step,
        state_from="briefing",
        state_to="router",
        refs=refs,
        data={
            "briefing_id": briefing["briefing_id"],
            "version": briefing["version"],
            "source_checkpoint_id": briefing["source_checkpoint_id"],
            "est_tokens": briefing["est_tokens"],
            "est_input_tokens": new_window["est_input_tokens"],
            "stretch_index": new_window["stretch_index"],
            "rebuilt": rebuilt,
            "degraded": briefing["degraded"],
        },
    )
    return Transition(to="router", state_patch=patch, refs=refs, event="briefing_built")
