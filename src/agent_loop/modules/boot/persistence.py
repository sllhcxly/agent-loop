"""Persistence for boot draft/history in l2/sources/boot/boot.json."""

from __future__ import annotations

from typing import Any

from ...errors import StoreError
from ...store.trace import now_iso
from .errors import BootInvariantError
from .types import BootContext, Transition

BOOT_REL = "l2/sources/boot/boot.json"


def new_boot(ctx: BootContext, raw_user_message: str) -> dict[str, Any]:
    now = now_iso()
    return {
        "schema_version": "0.1",
        "run_id": ctx.store.run_id,
        "task_source": ctx.user.task_source,
        "raw_user_message": raw_user_message,
        "status": "intake",
        "round": 0,
        "draft_version": 0,
        "analyses": [],
        "current_analysis_id": None,
        "clarifications": [],
        "draft": None,
        "pending_confirm": None,
        "pending_modify": None,
        "confirmations": [],
        "confirmed_draft_version": None,
        "confirmed_at": None,
        "suppressed_analysis_id": None,
        "suppressed_basis": None,
        "modify_count": 0,
        "confirm_round": 0,
        "aborted_reason": None,
        "anchored_at": None,
        "created_at": now,
        "updated_at": now,
    }


def boot_exists(ctx: BootContext) -> bool:
    return ctx.store.path(BOOT_REL).exists()


def load_boot(ctx: BootContext) -> dict[str, Any]:
    try:
        data = ctx.store.read_json(BOOT_REL)
    except StoreError as exc:
        raise BootInvariantError(f"boot state missing or unreadable: {exc}") from exc
    if not isinstance(data, dict):
        raise BootInvariantError("boot state is not a JSON object")
    return data


def save_boot(ctx: BootContext, boot: dict[str, Any]) -> str:
    boot["updated_at"] = now_iso()
    ctx.store.write_json(BOOT_REL, boot)
    return BOOT_REL


def emit_boot(
    ctx: BootContext,
    state: dict[str, Any],
    event: str,
    *,
    state_from: str,
    state_to: str | None = None,
    refs: list[str] | None = None,
    data: dict[str, Any] | None = None,
) -> dict[str, Any]:
    try:
        step = int(state.get("step", 0) or 0)
    except (TypeError, ValueError):
        step = 0
    return ctx.tracer.emit(
        event,
        step=step,
        state_from=state_from,
        state_to=state_to,
        refs=list(refs) if refs is not None else [BOOT_REL],
        data=data,
    )


def abort_boot(
    ctx: BootContext,
    boot: dict[str, Any],
    state: dict[str, Any],
    *,
    state_from: str,
    reason: str,
) -> Transition:
    boot["aborted_reason"] = reason
    boot["status"] = "aborted"
    save_boot(ctx, boot)
    emit_boot(ctx, state, "boot_aborted", state_from=state_from, state_to=None, data={"reason": reason})
    current = state.get("current_state")
    to = current if isinstance(current, str) and current.startswith("boot_") else state_from
    return Transition(to=to, refs=[BOOT_REL], event="boot_aborted", aborted=True)
