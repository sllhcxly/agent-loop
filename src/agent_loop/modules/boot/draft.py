"""Draft construction, diffing, and rendering for confirmation/clarification."""

from __future__ import annotations

import re
from typing import Any

UNANSWERED_BASES = ("轮次耗尽未获答复", "连续空回复未获答复")

_BACKTICK_RE = re.compile(r"`([^`]+)`")
_PATH_RE = re.compile(r"(?<![\w/])(?:[\w.-]+/)*[\w.-]+\.(?:py|txt|md|json|jsonl|csv|yaml|yml|toml|xlsx|docx|pdf)\b", re.IGNORECASE)
_HASH_RE = re.compile(r"#\d+")


def extract_initial_pointers(raw_message: str) -> list[str]:
    found: list[str] = []
    for regex in (_BACKTICK_RE, _PATH_RE, _HASH_RE):
        for match in regex.findall(raw_message):
            value = match.strip()
            if value and value not in found:
                found.append(value)
    return found


def _dedupe_assumptions(items: list[dict[str, str]]) -> list[dict[str, str]]:
    result: list[dict[str, str]] = []
    seen: set[str] = set()
    for item in items:
        text = str(item.get("text", "")).strip()
        if not text or text in seen:
            continue
        seen.add(text)
        result.append({"text": text, "basis": str(item.get("basis", "")).strip()})
    return result


def _merge_deprecated(
    previous: dict[str, Any] | None,
    analysis: dict[str, Any],
    round_no: int,
) -> list[dict[str, Any]]:
    merged: dict[str, dict[str, Any]] = {}
    if previous:
        for item in previous.get("deprecated_directions", []):
            direction = str(item.get("direction", "")).strip()
            if direction:
                merged[direction] = {
                    "direction": direction,
                    "reason": str(item.get("reason", "")).strip(),
                    "since": item.get("since", round_no),
                }
    for item in analysis.get("deprecated_directions_draft", []):
        direction = str(item.get("direction", "")).strip()
        if not direction:
            continue
        existing = merged.get(direction)
        raw_since = item.get("since", round_no)
        try:
            since = existing["since"] if existing else int(raw_since)
        except (TypeError, ValueError):
            since = existing["since"] if existing else round_no
        merged[direction] = {
            "direction": direction,
            "reason": str(item.get("reason", "")).strip(),
            "since": since,
        }
    return list(merged.values())


def _diff_drafts(old: dict[str, Any], new: dict[str, Any]) -> list[str]:
    changes: list[str] = []
    if old.get("goal") != new.get("goal"):
        changes.append(f"目标已更新为：{new.get('goal', '')}")

    for field, label in (("constraints", "硬约束"), ("out_of_scope", "不在范围")):
        old_items = list(old.get(field, []))
        new_items = list(new.get(field, []))
        for item in new_items:
            if item not in old_items:
                changes.append(f"{label}新增：{item}")
        for item in old_items:
            if item not in new_items:
                changes.append(f"{label}移除：{item}")

    old_criteria = {c.get("id"): c for c in old.get("acceptance_criteria", [])}
    new_criteria = {c.get("id"): c for c in new.get("acceptance_criteria", [])}
    for cid, item in new_criteria.items():
        previous = old_criteria.get(cid)
        if previous is None:
            changes.append(f"验收标准新增 {cid}：{item.get('text', '')}")
        elif previous.get("text") != item.get("text") or previous.get("check") != item.get("check"):
            changes.append(f"验收标准 {cid} 修改为：{item.get('text', '')}（检查方式：{item.get('check', '')}）")
    for cid, item in old_criteria.items():
        if cid not in new_criteria:
            changes.append(f"验收标准移除 {cid}：{item.get('text', '')}")

    old_assumptions = {a.get("text") for a in old.get("assumptions", [])}
    new_assumptions = {a.get("text") for a in new.get("assumptions", [])}
    for text in [a.get("text", "") for a in new.get("assumptions", [])]:
        if text not in old_assumptions:
            changes.append(f"假设新增：{text}")
    for text in [a.get("text", "") for a in old.get("assumptions", [])]:
        if text not in new_assumptions:
            changes.append(f"假设移除：{text}")

    old_directions = {d.get("direction") for d in old.get("deprecated_directions", [])}
    for item in new.get("deprecated_directions", []):
        direction = item.get("direction", "")
        if direction not in old_directions:
            reason = item.get("reason", "")
            suffix = f"（{reason}）" if reason else ""
            changes.append(f"已移除方向“{direction}”{suffix}")
    return changes


def build_draft(
    analysis: dict[str, Any],
    *,
    version: int,
    round_no: int,
    previous_draft: dict[str, Any] | None,
    extra_assumptions: list[dict[str, str]] | None = None,
    raw_message: str,
) -> dict[str, Any]:
    acceptance = [
        {"id": f"AC{index}", "text": item["text"], "check": item["check"]}
        for index, item in enumerate(analysis.get("acceptance_draft", []), start=1)
    ]

    assumptions: list[dict[str, str]] = []
    for item in analysis.get("assumptions_draft", []):
        assumptions.append({"text": item.get("text", ""), "basis": item.get("basis", "")})
    for gap in analysis.get("gaps", []):
        if gap.get("severity") != "minor":
            continue
        text = gap.get("default_assumption") or ""
        if not text:
            detail = gap.get("detail") or gap.get("question") or gap.get("field", "未说明项")
            text = f"默认按以下方式处理：{detail}"
        basis = f"次要歧义默认（{gap.get('field', 'ambiguity')}）"
        if gap.get("why"):
            basis += f"：{gap['why']}"
        assumptions.append({"text": text, "basis": basis})
    assumptions.extend(extra_assumptions or [])
    assumptions = _dedupe_assumptions(assumptions)

    draft: dict[str, Any] = {
        "version": version,
        "goal": analysis.get("goal_draft", ""),
        "constraints": list(analysis.get("constraints_draft", [])),
        "acceptance_criteria": acceptance,
        "out_of_scope": list(analysis.get("out_of_scope_draft", [])),
        "deprecated_directions": _merge_deprecated(previous_draft, analysis, round_no),
        "assumptions": assumptions,
        "initial_pointers": extract_initial_pointers(raw_message),
        "changes": [],
    }
    if previous_draft is not None:
        draft["changes"] = _diff_drafts(previous_draft, draft)
    return draft


def render_questions(gaps: list[dict[str, Any]]) -> str:
    lines = ["开始前需要和你确认几个细节（一次回复即可）："]
    for index, gap in enumerate(gaps, start=1):
        lines.append(f"{index}. {gap.get('question', '')}")
        options = gap.get("options") or []
        if options:
            opts = "；".join(f"{chr(65 + i)}) {option}" for i, option in enumerate(options))
            lines.append(f"   可选：{opts}")
        default = gap.get("default_assumption") or ""
        if default:
            lines.append(f"   没有特别要求的话，我默认按：{default}")
        why = gap.get("why") or ""
        if why:
            lines.append(f"   （为什么要问：{why}）")
    return "\n".join(lines)


def render_confirmation(draft: dict[str, Any]) -> str:
    version = draft.get("version", 1)
    lines = [f"【任务确认｜草案 v{version}】", f"目标：{draft.get('goal', '')}"]

    constraints = draft.get("constraints", [])
    if constraints:
        lines.append("硬约束：")
        lines.extend(f"- {item}" for item in constraints)
    else:
        lines.append("硬约束：无")

    lines.append("验收标准：")
    for item in draft.get("acceptance_criteria", []):
        lines.append(f"[{item.get('id', '')}] {item.get('text', '')}（检查方式：{item.get('check', '')}）")

    out_of_scope = draft.get("out_of_scope", [])
    if out_of_scope:
        lines.append("不在范围：")
        lines.extend(f"- {item}" for item in out_of_scope)
    else:
        lines.append("不在范围：无")

    assumptions = draft.get("assumptions", [])
    if assumptions:
        lines.append("我的假设（如有误请直接指出）：")
        for index, item in enumerate(assumptions, start=1):
            basis = item.get("basis") or "未说明"
            lines.append(f"[A{index}] {item.get('text', '')}（依据：{basis}）")
    else:
        lines.append("我的假设（如有误请直接指出）：无")

    unanswered = [a for a in assumptions if a.get("basis") in UNANSWERED_BASES]
    if unanswered:
        lines.append(f"注意：有 {len(unanswered)} 项假设未得到你的明确答复，如与实际不符请直接指出。")

    changes = draft.get("changes", [])
    if version > 1 and changes:
        lines.append(f"变更（相对 v{version - 1}）：" + "；".join(changes))

    lines.append("请回复：没问题就回“确认”；要修改哪条直接说（例：“验收标准改成 …”）。")
    return "\n".join(lines)
