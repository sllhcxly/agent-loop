"""boot_clarify handler: ask <=3 questions per round, update analysis, respect limits."""

from __future__ import annotations

from typing import Any

from ...store.trace import now_iso
from .draft import render_questions
from .errors import BootInvariantError
from .intake import active_blockers, current_analysis, rebuild_draft, record_analysis, request_analysis
from .persistence import BOOT_REL, abort_boot, emit_boot, load_boot, save_boot
from .schemas import assumptions_from_gaps, sorted_blocking_gaps
from .types import BootContext, Transition


def _update_analysis(
    ctx: BootContext,
    boot: dict[str, Any],
    *,
    state: dict[str, Any],
) -> tuple[dict[str, Any] | None, bool]:
    step = int(state.get("step", 0) or 0)
    data, failed = request_analysis(
        ctx,
        boot,
        update=True,
        purpose="boot_update",
        state_name="boot_clarify",
        step=step,
        thinking=False,
        reasoning_effort=None,
        reasoning_budget_tokens=None,
    )
    if data is None:
        return None, failed
    return record_analysis(boot, data, round_no=int(boot.get("round", 0))), failed


def _finish_with_assumptions(
    ctx: BootContext,
    boot: dict[str, Any],
    state: dict[str, Any],
    analysis: dict[str, Any],
    blockers: list[dict[str, Any]],
    basis: str,
) -> Transition:
    extra = assumptions_from_gaps(blockers, basis)
    boot["suppressed_analysis_id"] = analysis["analysis_id"]
    boot["suppressed_basis"] = basis
    rebuild_draft(boot, analysis, extra_assumptions=extra)
    boot["status"] = "confirm"
    save_boot(ctx, boot)
    emit_boot(
        ctx,
        state,
        "boot_clarify_done",
        state_from="boot_clarify",
        state_to="boot_confirm",
        refs=[BOOT_REL],
        data={
            "analysis_id": analysis["analysis_id"],
            "draft_version": int(boot.get("draft_version", 0)),
            "assumptions_added": len(extra),
            "reason": basis,
        },
    )
    return Transition(to="boot_confirm", refs=[BOOT_REL], event="boot_clarify_done")


def _finish_ready(
    ctx: BootContext,
    boot: dict[str, Any],
    state: dict[str, Any],
    analysis: dict[str, Any],
    *,
    update_fallback: bool = False,
) -> Transition:
    rebuild_draft(boot, analysis)
    boot["status"] = "confirm"
    save_boot(ctx, boot)
    emit_boot(
        ctx,
        state,
        "boot_clarify_done",
        state_from="boot_clarify",
        state_to="boot_confirm",
        refs=[BOOT_REL],
        data={
            "analysis_id": analysis["analysis_id"],
            "draft_version": int(boot.get("draft_version", 0)),
            "update_fallback": update_fallback,
        },
    )
    return Transition(to="boot_confirm", refs=[BOOT_REL], event="boot_clarify_done")


def run_clarify(state: dict[str, Any], ctx: BootContext) -> Transition:
    boot = load_boot(ctx)
    cfg = ctx.config

    pending = boot.get("pending_modify")
    if pending:
        updated, _failed = _update_analysis(ctx, boot, state=state)
        if updated is None:
            raise BootInvariantError("boot_clarify: analysis update after modification failed")
        boot["pending_modify"] = None
        save_boot(ctx, boot)
        if not active_blockers(boot):
            return _finish_ready(ctx, boot, state, updated)

    blockers = active_blockers(boot)
    analysis = current_analysis(boot)
    if not blockers:
        if boot.get("draft") is not None:
            boot["status"] = "confirm"
            save_boot(ctx, boot)
            emit_boot(
                ctx,
                state,
                "boot_clarify_done",
                state_from="boot_clarify",
                state_to="boot_confirm",
                refs=[BOOT_REL],
                data={"analysis_id": analysis["analysis_id"], "draft_version": int(boot.get("draft_version", 0)), "skipped": True},
            )
            return Transition(to="boot_confirm", refs=[BOOT_REL], event="boot_clarify_done")
        return _finish_ready(ctx, boot, state, analysis)

    if int(boot.get("round", 0)) >= cfg.boot_max_clarify_rounds:
        return _finish_with_assumptions(ctx, boot, state, analysis, blockers, "轮次耗尽未获答复")

    selected = sorted_blocking_gaps(blockers)[: cfg.boot_max_questions_per_turn]
    prompt_text = render_questions(selected)
    empty_streak = 0
    while True:
        ask_text = prompt_text if empty_streak == 0 else prompt_text + "\n请简单说一句即可。"
        emit_boot(
            ctx,
            state,
            "boot_clarify_asked",
            state_from="boot_clarify",
            state_to=None,
            refs=[BOOT_REL],
            data={
                "round": int(boot.get("round", 0)) + 1,
                "gap_ids": [g.get("id") for g in selected],
                "empty_retry": empty_streak,
            },
        )
        reply = ctx.user.reply(ask_text)
        if reply is None:
            return abort_boot(ctx, boot, state, state_from="boot_clarify", reason="eof")
        if reply.strip():
            break
        empty_streak += 1
        if empty_streak >= cfg.boot_max_empty_retries:
            return _finish_with_assumptions(ctx, boot, state, analysis, blockers, "连续空回复未获答复")

    boot["round"] = int(boot.get("round", 0)) + 1
    clarification = {
        "id": f"c{len(boot.get('clarifications', [])) + 1}",
        "q": prompt_text,
        "a": reply.strip(),
        "kind": "clarify",
        "round": boot["round"],
        "ts": now_iso(),
    }
    boot.setdefault("clarifications", []).append(clarification)

    updated, update_fallback = _update_analysis(ctx, boot, state=state)
    if updated is not None:
        save_boot(ctx, boot)
    analysis = current_analysis(boot)
    blockers = active_blockers(boot)

    if not blockers:
        return _finish_ready(ctx, boot, state, analysis, update_fallback=update_fallback)

    if int(boot.get("round", 0)) >= cfg.boot_max_clarify_rounds:
        return _finish_with_assumptions(ctx, boot, state, analysis, blockers, "轮次耗尽未获答复")

    save_boot(ctx, boot)
    emit_boot(
        ctx,
        state,
        "boot_clarify_done",
        state_from="boot_clarify",
        state_to="boot_clarify",
        refs=[BOOT_REL],
        data={
            "analysis_id": analysis["analysis_id"],
            "round": int(boot.get("round", 0)),
            "blocking_gaps": len(blockers),
            "update_fallback": update_fallback,
        },
    )
    return Transition(to="boot_clarify", refs=[BOOT_REL], event="boot_clarify_done")
