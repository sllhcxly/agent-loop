"""boot_intake handler and analysis helpers shared with clarify."""

from __future__ import annotations

from typing import Any

from ...config import Config
from ...llm.client import ChatMessage
from ...store.trace import now_iso
from . import prompts
from .draft import build_draft
from .errors import BootInvariantError
from .llm_call import complete_logged, extract_json_object
from .persistence import (
    BOOT_REL,
    abort_boot,
    boot_exists,
    emit_boot,
    load_boot,
    new_boot,
    save_boot,
)
from .schemas import blocking_gaps, normalize_analysis
from .types import BootContext, Transition


def intake_reasoning(config: Config) -> tuple[bool, str | None, int | None]:
    if not config.boot_intake_thinking or config.boot_intake_reasoning_effort == "off":
        return False, None, None
    effort = config.boot_intake_reasoning_effort or None
    budget = config.boot_intake_budget_tokens if effort != "off" else None
    return True, effort, budget


def _based_on(boot: dict[str, Any]) -> list[str]:
    return ["m0"] + [c["id"] for c in boot.get("clarifications", [])]


def current_analysis(boot: dict[str, Any]) -> dict[str, Any]:
    analyses = boot.get("analyses") or []
    if not analyses:
        raise BootInvariantError("boot has no intake analysis")
    current_id = boot.get("current_analysis_id")
    for analysis in analyses:
        if analysis.get("analysis_id") == current_id:
            return analysis
    return analyses[-1]


def active_blockers(boot: dict[str, Any]) -> list[dict[str, Any]]:
    if boot.get("suppressed_analysis_id") and boot.get("suppressed_analysis_id") == boot.get("current_analysis_id"):
        return []
    return blocking_gaps(current_analysis(boot))


def request_analysis(
    ctx: BootContext,
    boot: dict[str, Any],
    *,
    update: bool,
    purpose: str,
    state_name: str,
    step: int,
    thinking: bool,
    reasoning_effort: str | None,
    reasoning_budget_tokens: int | None,
) -> tuple[dict[str, Any] | None, bool]:
    """Call the LLM for an analysis JSON; retry once on invalid JSON. Returns (data, fallback_failed)."""
    messages = [
        ChatMessage("system", prompts.UPDATE_SYSTEM if update else prompts.INTAKE_SYSTEM),
        ChatMessage(
            "user",
            prompts.analysis_user_prompt(
                task_source=boot.get("task_source", "interactive"),
                raw_message=boot.get("raw_user_message", ""),
                clarifications=boot.get("clarifications", []),
                previous_draft=boot.get("draft") if update else None,
                previous_analysis=current_analysis(boot) if update and boot.get("analyses") else None,
            ),
        ),
    ]
    for attempt in (1, 2):
        resp = complete_logged(
            ctx,
            messages,
            purpose=purpose,
            state_name=state_name,
            step=step,
            thinking=thinking,
            reasoning_effort=reasoning_effort if thinking else None,
            reasoning_budget_tokens=reasoning_budget_tokens if thinking else None,
            temperature=0.0,
        )
        data = extract_json_object(resp.text)
        if data is not None:
            return data, False
        if attempt == 1:
            messages.append(ChatMessage("assistant", (resp.text or "")[:2000]))
            messages.append(
                ChatMessage("user", "上次输出不是合法 JSON。只输出一个 JSON 对象，不要 markdown 围栏或额外解释。")
            )
    return None, True


def fallback_analysis_raw(boot: dict[str, Any]) -> dict[str, Any]:
    return {
        "goal_draft": boot.get("raw_user_message", "").strip(),
        "constraints_draft": [],
        "acceptance_draft": [],
        "out_of_scope_draft": [],
        "gaps": [
            {
                "id": "g1",
                "field": "goal",
                "kind": "ambiguous",
                "severity": "blocking",
                "detail": "模型输出无法解析为合法 JSON，目标缺少可检查的描述与验收标准",
                "question": "能否用一两句话说明你最终想要的结果和怎样算完成？",
                "options": [],
                "default_assumption": "按原始消息字面理解执行",
                "why": "目标与验收不明确会导致做法偏差",
            }
        ],
        "assumptions_draft": [],
        "deprecated_directions_draft": [],
        "ready_for_confirm": False,
    }


def record_analysis(boot: dict[str, Any], raw: dict[str, Any], *, round_no: int) -> dict[str, Any]:
    analysis_id = f"ia-{len(boot.get('analyses', [])) + 1:04d}"
    analysis = normalize_analysis(
        raw,
        raw_message=boot.get("raw_user_message", ""),
        round_no=round_no,
        analysis_id=analysis_id,
        based_on=_based_on(boot),
        created_at=now_iso(),
    )
    previous = boot.get("analyses", [])[-1] if boot.get("analyses") else None
    previous_since = {
        item.get("direction"): item.get("since")
        for item in (previous or {}).get("deprecated_directions_draft", [])
        if isinstance(item, dict)
    }
    for item in analysis["deprecated_directions_draft"]:
        if item["direction"] in previous_since and previous_since[item["direction"]] is not None:
            item["since"] = previous_since[item["direction"]]
        else:
            item["since"] = round_no
    boot.setdefault("analyses", []).append(analysis)
    boot["current_analysis_id"] = analysis_id
    boot["suppressed_analysis_id"] = None
    boot["suppressed_basis"] = None
    return analysis


def rebuild_draft(
    boot: dict[str, Any],
    analysis: dict[str, Any],
    *,
    extra_assumptions: list[dict[str, str]] | None = None,
) -> dict[str, Any]:
    version = int(boot.get("draft_version", 0)) + 1
    previous = boot.get("draft")
    draft = build_draft(
        analysis,
        version=version,
        round_no=int(boot.get("round", 0)),
        previous_draft=previous,
        extra_assumptions=extra_assumptions,
        raw_message=boot.get("raw_user_message", ""),
    )
    boot["draft"] = draft
    boot["draft_version"] = version
    return draft


def run_intake(state: dict[str, Any], ctx: BootContext) -> Transition:
    step = int(state.get("step", 0) or 0)
    if boot_exists(ctx):
        boot = load_boot(ctx)
    else:
        raw_message = ctx.user.initial_message()
        boot = new_boot(ctx, raw_message)
        if not raw_message.strip():
            boot["status"] = "aborted"
            return abort_boot(ctx, boot, state, state_from="boot_intake", reason="empty_initial_message")
        save_boot(ctx, boot)

    fallback = False
    if not boot.get("analyses"):
        thinking, effort, budget = intake_reasoning(ctx.config)
        data, failed = request_analysis(
            ctx,
            boot,
            update=False,
            purpose="boot_intake",
            state_name="boot_intake",
            step=step,
            thinking=thinking,
            reasoning_effort=effort,
            reasoning_budget_tokens=budget,
        )
        fallback = failed or data is None
        if data is None:
            data = fallback_analysis_raw(boot)
        record_analysis(boot, data, round_no=int(boot.get("round", 0)))
        save_boot(ctx, boot)

    analysis = current_analysis(boot)
    blockers = blocking_gaps(analysis)
    if blockers:
        boot["status"] = "clarify"
        to = "boot_clarify"
    else:
        rebuild_draft(boot, analysis)
        boot["status"] = "confirm"
        to = "boot_confirm"
    save_boot(ctx, boot)
    emit_boot(
        ctx,
        state,
        "boot_intake_done",
        state_from="boot_intake",
        state_to=to,
        refs=[BOOT_REL],
        data={
            "analysis_id": analysis["analysis_id"],
            "blocking_gaps": len(blockers),
            "draft_version": int(boot.get("draft_version", 0)),
            "fallback": fallback,
            "ready": not blockers,
        },
    )
    return Transition(to=to, refs=[BOOT_REL], event="boot_intake_done")
