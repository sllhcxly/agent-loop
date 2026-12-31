"""Schema normalization and validation for boot artifacts."""

from __future__ import annotations

from typing import Any

from .errors import BootInvariantError

VALID_FIELDS = ("goal", "acceptance", "constraints", "scope", "ambiguity")
VALID_KINDS = {"missing", "ambiguous"}
VALID_SEVERITIES = {"blocking", "minor"}
FIELD_PRIORITY = {"goal": 0, "acceptance": 1, "constraints": 2, "scope": 3, "ambiguity": 4}
FIELD_LABELS = {
    "goal": "目标",
    "acceptance": "验收标准",
    "constraints": "硬约束",
    "scope": "范围",
    "ambiguity": "歧义",
}


def _str(value: Any) -> str:
    if value is None:
        return ""
    return str(value).strip()


def _str_list(value: Any) -> list[str]:
    if not isinstance(value, list):
        return []
    result: list[str] = []
    for item in value:
        text = _str(item)
        if text:
            result.append(text)
    return result


def _normalize_acceptance(value: Any) -> list[dict[str, str]]:
    if not isinstance(value, list):
        return []
    items: list[dict[str, str]] = []
    for raw in value:
        if isinstance(raw, str):
            text, check = raw.strip(), ""
        elif isinstance(raw, dict):
            text, check = _str(raw.get("text")), _str(raw.get("check"))
        else:
            continue
        if not text:
            continue
        if not check:
            check = f"用户确认满足：{text}"
        items.append({"text": text, "check": check})
    return items


def _normalize_gaps(value: Any) -> list[dict[str, Any]]:
    if not isinstance(value, list):
        return []
    gaps: list[dict[str, Any]] = []
    seen_ids: set[str] = set()
    for index, raw in enumerate(value, start=1):
        if not isinstance(raw, dict):
            continue
        field = _str(raw.get("field")).lower()
        if field not in VALID_FIELDS:
            field = "ambiguity"
        kind = _str(raw.get("kind")).lower()
        if kind not in VALID_KINDS:
            kind = "ambiguous"
        severity = _str(raw.get("severity")).lower()
        if severity not in VALID_SEVERITIES:
            severity = "blocking"
        detail = _str(raw.get("detail"))
        question = _str(raw.get("question"))
        if severity == "blocking" and not question:
            label = FIELD_LABELS[field]
            question = f"关于{label}：能否补充说明？（{detail or label}）"
        gap_id = _str(raw.get("id")) or f"g{index}"
        while gap_id in seen_ids:
            gap_id = f"{gap_id}_{index}"
        seen_ids.add(gap_id)
        gaps.append(
            {
                "id": gap_id,
                "field": field,
                "kind": kind,
                "severity": severity,
                "detail": detail,
                "question": question,
                "options": _str_list(raw.get("options")),
                "default_assumption": _str(raw.get("default_assumption")),
                "why": _str(raw.get("why")),
            }
        )
    return gaps


def _normalize_assumptions(value: Any) -> list[dict[str, str]]:
    if not isinstance(value, list):
        return []
    result: list[dict[str, str]] = []
    for raw in value:
        if isinstance(raw, str):
            text, basis, from_gap = raw.strip(), "", ""
        elif isinstance(raw, dict):
            text = _str(raw.get("text"))
            basis = _str(raw.get("basis"))
            from_gap = _str(raw.get("from_gap"))
        else:
            continue
        if not text:
            continue
        item = {"text": text, "basis": basis}
        if from_gap:
            item["from_gap"] = from_gap
        result.append(item)
    return result


def _normalize_deprecated(value: Any) -> list[dict[str, str]]:
    if not isinstance(value, list):
        return []
    result: list[dict[str, str]] = []
    for raw in value:
        if isinstance(raw, str):
            direction, reason = raw.strip(), ""
        elif isinstance(raw, dict):
            direction = _str(raw.get("direction"))
            reason = _str(raw.get("reason"))
        else:
            continue
        if direction:
            result.append({"direction": direction, "reason": reason})
    return result


def normalize_analysis(
    raw: dict[str, Any] | None,
    *,
    raw_message: str,
    round_no: int,
    analysis_id: str,
    based_on: list[str],
    created_at: str,
) -> dict[str, Any]:
    data = raw if isinstance(raw, dict) else {}
    goal = _str(data.get("goal_draft")) or raw_message.strip()
    acceptance = _normalize_acceptance(data.get("acceptance_draft"))
    gaps = _normalize_gaps(data.get("gaps"))
    if not acceptance and not any(g["severity"] == "blocking" for g in gaps):
        gaps.append(
            {
                "id": f"g{len(gaps) + 1}",
                "field": "acceptance",
                "kind": "missing",
                "severity": "blocking",
                "detail": "缺少可检查的验收标准",
                "question": "怎样算完成？请给出可检查的验收标准（例如要产出什么、通过什么检查）。",
                "options": [],
                "default_assumption": "以原始请求的完成状态为准",
                "why": "没有验收标准就无法判断任务是否完成",
            }
        )
    return {
        "analysis_id": analysis_id,
        "round": round_no,
        "based_on": list(based_on),
        "created_at": created_at,
        "goal_draft": goal,
        "constraints_draft": _str_list(data.get("constraints_draft")),
        "acceptance_draft": acceptance,
        "out_of_scope_draft": _str_list(data.get("out_of_scope_draft")),
        "gaps": gaps,
        "assumptions_draft": _normalize_assumptions(data.get("assumptions_draft")),
        "deprecated_directions_draft": _normalize_deprecated(data.get("deprecated_directions_draft")),
        "ready_for_confirm": not any(g["severity"] == "blocking" for g in gaps),
    }


def blocking_gaps(analysis: dict[str, Any]) -> list[dict[str, Any]]:
    return [g for g in analysis.get("gaps", []) if g.get("severity") == "blocking"]


def sorted_blocking_gaps(gaps: list[dict[str, Any]]) -> list[dict[str, Any]]:
    return sorted(gaps, key=lambda g: (FIELD_PRIORITY.get(g.get("field", "ambiguity"), 99),))


def assumptions_from_gaps(gaps: list[dict[str, Any]], basis: str) -> list[dict[str, str]]:
    result: list[dict[str, str]] = []
    for gap in sorted_blocking_gaps(gaps):
        text = gap.get("default_assumption") or ""
        if not text:
            detail = gap.get("detail") or gap.get("question") or FIELD_LABELS.get(gap.get("field", "ambiguity"), "未说明项")
            text = f"默认按以下方式处理：{detail}"
        result.append({"text": text, "basis": basis})
    return result


def validate_brief(brief: Any) -> None:
    issues: list[str] = []
    if not isinstance(brief, dict):
        raise BootInvariantError("brief must be a JSON object")
    required = (
        "brief_id",
        "version",
        "raw_user_message",
        "goal",
        "constraints",
        "acceptance_criteria",
        "out_of_scope",
        "deprecated_directions",
        "assumptions",
        "clarifications",
        "initial_pointers",
        "confirmed_by_user",
        "confirmed_at",
    )
    for key in required:
        if key not in brief:
            issues.append(f"missing {key}")
    if issues:
        raise BootInvariantError("invalid brief: " + "; ".join(issues))

    if not isinstance(brief["brief_id"], str) or not brief["brief_id"].strip():
        issues.append("brief_id must be non-empty string")
    if not isinstance(brief["version"], int) or isinstance(brief["version"], bool) or brief["version"] < 1:
        issues.append("version must be positive int")
    if not isinstance(brief["raw_user_message"], str) or not brief["raw_user_message"].strip():
        issues.append("raw_user_message must be non-empty string")
    if not isinstance(brief["goal"], str) or not brief["goal"].strip():
        issues.append("goal must be non-empty string")
    for key in ("constraints", "out_of_scope", "initial_pointers"):
        if not _is_str_list(brief[key]):
            issues.append(f"{key} must be list[str]")

    criteria = brief["acceptance_criteria"]
    if not isinstance(criteria, list) or not criteria:
        issues.append("acceptance_criteria must be non-empty list")
    else:
        for index, item in enumerate(criteria, start=1):
            if not isinstance(item, dict) or not all(
                isinstance(item.get(k), str) and item.get(k, "").strip() for k in ("id", "text", "check")
            ):
                issues.append(f"acceptance_criteria[{index}] needs id/text/check strings")

    directions = brief["deprecated_directions"]
    if not isinstance(directions, list):
        issues.append("deprecated_directions must be list")
    else:
        for index, item in enumerate(directions, start=1):
            if not isinstance(item, dict) or not isinstance(item.get("direction"), str) or not isinstance(item.get("reason"), str):
                issues.append(f"deprecated_directions[{index}] needs direction/reason strings")
            elif not isinstance(item.get("since"), (int, str)) or isinstance(item.get("since"), bool):
                issues.append(f"deprecated_directions[{index}] needs since")

    assumptions = brief["assumptions"]
    if not isinstance(assumptions, list):
        issues.append("assumptions must be list")
    else:
        for index, item in enumerate(assumptions, start=1):
            if not isinstance(item, dict) or not isinstance(item.get("text"), str) or not item.get("text", "").strip():
                issues.append(f"assumptions[{index}] needs text string")
            elif not isinstance(item.get("basis"), str):
                issues.append(f"assumptions[{index}] needs basis string")

    clarifications = brief["clarifications"]
    if not isinstance(clarifications, list):
        issues.append("clarifications must be list")
    else:
        for index, item in enumerate(clarifications, start=1):
            if not isinstance(item, dict) or not isinstance(item.get("q"), str) or not isinstance(item.get("a"), str):
                issues.append(f"clarifications[{index}] needs q/a strings")

    if brief["confirmed_by_user"] is not True:
        issues.append("confirmed_by_user must be true")
    if not isinstance(brief["confirmed_at"], str) or not brief["confirmed_at"].strip():
        issues.append("confirmed_at must be non-empty string")

    if issues:
        raise BootInvariantError("invalid brief: " + "; ".join(issues))


def _is_str_list(value: Any) -> bool:
    return isinstance(value, list) and all(isinstance(item, str) for item in value)
