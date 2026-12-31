"""anchor handler: assert confirmation invariant, then write l1/brief.json."""

from __future__ import annotations

from typing import Any

from ...store.trace import now_iso
from .errors import BootInvariantError
from .persistence import BOOT_REL, emit_boot, load_boot, save_boot
from .schemas import validate_brief
from .types import BootContext, Transition

BRIEF_REL = "l1/brief.json"


def _rejection_reason(state: dict[str, Any], boot: dict[str, Any]) -> str | None:
    if state.get("user_confirmed") is not True:
        return "state.user_confirmed is not true"
    draft = boot.get("draft")
    if not isinstance(draft, dict):
        return "draft missing"
    confirmations = boot.get("confirmations") or []
    if not confirmations:
        return "missing confirmations"
    last = confirmations[-1]
    if last.get("decision") != "confirm":
        return f"last confirm decision is {last.get('decision')!r}"
    version = draft.get("version")
    if boot.get("confirmed_draft_version") != version:
        return f"confirmed_draft_version does not match draft v{version}"
    return None


def run_anchor(state: dict[str, Any], ctx: BootContext) -> Transition:
    boot = load_boot(ctx)
    reason = _rejection_reason(state, boot)
    if reason is not None:
        emit_boot(
            ctx,
            state,
            "boot_anchor_rejected",
            state_from="anchor",
            state_to=None,
            refs=[BOOT_REL],
            data={"reason": reason},
        )
        raise BootInvariantError(reason)

    draft = boot["draft"]
    version = int(draft["version"])
    brief = {
        "brief_id": f"brief-v{version}",
        "version": version,
        "raw_user_message": boot.get("raw_user_message", ""),
        "goal": draft.get("goal", ""),
        "constraints": list(draft.get("constraints", [])),
        "acceptance_criteria": [
            {"id": item["id"], "text": item["text"], "check": item["check"]}
            for item in draft.get("acceptance_criteria", [])
        ],
        "out_of_scope": list(draft.get("out_of_scope", [])),
        "deprecated_directions": [
            {"direction": item.get("direction", ""), "reason": item.get("reason", ""), "since": item.get("since", 0)}
            for item in draft.get("deprecated_directions", [])
        ],
        "assumptions": [
            {"text": item.get("text", ""), "basis": item.get("basis", "")}
            for item in draft.get("assumptions", [])
        ],
        "clarifications": [
            {"q": item.get("q", ""), "a": item.get("a", "")}
            for item in boot.get("clarifications", [])
        ],
        "initial_pointers": list(draft.get("initial_pointers", [])),
        "confirmed_by_user": True,
        "confirmed_at": boot.get("confirmed_at") or now_iso(),
    }
    validate_brief(brief)
    ctx.store.write_json(BRIEF_REL, brief)
    boot["status"] = "anchored"
    boot["anchored_at"] = now_iso()
    save_boot(ctx, boot)
    emit_boot(
        ctx,
        state,
        "boot_anchor_written",
        state_from="anchor",
        state_to="briefing",
        refs=[BOOT_REL, BRIEF_REL],
        data={"brief_version": version, "brief_id": brief["brief_id"]},
    )
    return Transition(
        to="briefing",
        state_patch={"brief_version": version, "user_confirmed": True},
        refs=[BOOT_REL, BRIEF_REL],
        event="boot_anchor_written",
    )
