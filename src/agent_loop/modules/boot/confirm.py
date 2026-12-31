"""boot_confirm handler: present draft, classify reply, never auto-confirm."""

from __future__ import annotations

import re
from typing import Any

from ...llm.client import ChatMessage
from ...store.trace import now_iso
from . import prompts
from .draft import render_confirmation
from .errors import BootInvariantError
from .llm_call import complete_logged, extract_json_object
from .persistence import BOOT_REL, abort_boot, emit_boot, load_boot, save_boot
from .types import BootContext, Transition

PURE_CONFIRM_RE = re.compile(
    r"^(?:确认|确认无误|是的|对|没问题|可以|好的|ok|okay|yes|是的，开始)[。.!！~ ]*$",
    re.IGNORECASE,
)
PURE_CANCEL_RE = re.compile(r"^(?:取消|算了|不做了|不用了|放弃|退出|quit|exit|cancel)[。.!！~ ]*$", re.IGNORECASE)
AMBIGUOUS_RE = re.compile(
    r"^(?:行吧|随便|看着办|都行|你决定|你看着办|无所谓|嗯+|哦+)[。.!！~ ]*$",
    re.IGNORECASE,
)
MODIFY_MARKERS_RE = re.compile(r"但是|不过|改成|改为|不是|不对|再加|还有|另外|不要|取消|先别|修改|换成|加上|去掉|删掉")
VALID_DECISIONS = {"confirm", "modify", "question", "cancel"}


def _normalize_changes(value: Any) -> list[dict[str, str]]:
    if not isinstance(value, list):
        return []
    result: list[dict[str, str]] = []
    for item in value:
        if not isinstance(item, dict):
            continue
        field = str(item.get("field", "")).strip()
        op = str(item.get("op", "")).strip()
        text = str(item.get("text", "")).strip()
        if not text:
            continue
        result.append({"field": field, "op": op, "text": text})
    return result


def classify_confirmation(
    ctx: BootContext,
    reply: str,
    draft: dict[str, Any],
    *,
    state: dict[str, Any],
) -> dict[str, Any]:
    text = reply.strip()
    if not text:
        return {"decision": "question", "changes": [], "source": "empty"}
    if PURE_CANCEL_RE.match(text):
        return {"decision": "cancel", "changes": [], "source": "rule"}
    if PURE_CONFIRM_RE.match(text):
        return {"decision": "confirm", "changes": [], "source": "rule"}
    if AMBIGUOUS_RE.match(text):
        return {"decision": "question", "changes": [], "source": "rule"}
    if MODIFY_MARKERS_RE.search(text):
        return {"decision": "modify", "changes": [], "source": "rule"}

    step = int(state.get("step", 0) or 0)
    messages = [
        ChatMessage("system", prompts.CLASSIFY_SYSTEM),
        ChatMessage("user", prompts.classification_user_prompt(draft, text)),
    ]
    resp = complete_logged(
        ctx,
        messages,
        purpose="boot_confirm_classify",
        state_name="boot_confirm",
        step=step,
        thinking=False,
        reasoning_effort=None,
        reasoning_budget_tokens=None,
        temperature=0.0,
        max_tokens=512,
    )
    data = extract_json_object(resp.text)
    if data is None:
        return {"decision": "question", "changes": [], "source": "llm_invalid"}
    decision = str(data.get("decision", "")).strip().lower()
    if decision not in VALID_DECISIONS:
        return {"decision": "question", "changes": [], "source": "llm_invalid"}
    if decision == "confirm" and ("?" in text or "？" in text):
        return {"decision": "question", "changes": [], "source": "llm_override"}
    return {"decision": decision, "changes": _normalize_changes(data.get("changes")), "source": "llm"}


def run_confirm(state: dict[str, Any], ctx: BootContext) -> Transition:
    boot = load_boot(ctx)
    draft = boot.get("draft")
    if not isinstance(draft, dict):
        raise BootInvariantError("boot_confirm: draft missing")
    state_name = "boot_confirm"
    prompt_text = render_confirmation(draft)
    confirm_round = int(boot.get("confirm_round", 0)) + 1
    boot["confirm_round"] = confirm_round
    boot["pending_confirm"] = {
        "draft_version": draft.get("version"),
        "presented_at": now_iso(),
        "confirm_round": confirm_round,
    }
    save_boot(ctx, boot)
    emit_boot(
        ctx,
        state,
        "boot_confirm_presented",
        state_from=state_name,
        state_to=None,
        refs=[BOOT_REL],
        data={"draft_version": draft.get("version"), "confirm_round": confirm_round},
    )

    reply = ctx.user.reply(prompt_text)
    if reply is None:
        return abort_boot(ctx, boot, state, state_from=state_name, reason="eof")

    if not reply.strip():
        emit_boot(
            ctx,
            state,
            "boot_confirm_result",
            state_from=state_name,
            state_to="boot_confirm",
            refs=[BOOT_REL],
            data={"decision": "question", "source": "empty", "draft_version": draft.get("version")},
        )
        return Transition(to="boot_confirm", refs=[BOOT_REL], event="boot_confirm_result")

    result = classify_confirmation(ctx, reply, draft, state=state)
    decision = result["decision"]
    record = {
        "draft_version": draft.get("version"),
        "reply": reply.strip(),
        "decision": decision,
        "source": result["source"],
        "changes": result["changes"],
        "ts": now_iso(),
    }
    boot.setdefault("confirmations", []).append(record)

    if decision == "confirm":
        boot["status"] = "confirmed"
        boot["confirmed_draft_version"] = draft.get("version")
        boot["confirmed_at"] = record["ts"]
        save_boot(ctx, boot)
        emit_boot(
            ctx,
            state,
            "boot_confirm_result",
            state_from=state_name,
            state_to="anchor",
            refs=[BOOT_REL],
            data={"decision": "confirm", "source": result["source"], "draft_version": draft.get("version")},
        )
        return Transition(to="anchor", state_patch={"user_confirmed": True}, refs=[BOOT_REL], event="boot_confirm_result")

    if decision == "cancel":
        save_boot(ctx, boot)
        emit_boot(
            ctx,
            state,
            "boot_confirm_result",
            state_from=state_name,
            state_to=None,
            refs=[BOOT_REL],
            data={"decision": "cancel", "source": result["source"], "draft_version": draft.get("version")},
        )
        return abort_boot(ctx, boot, state, state_from=state_name, reason="user_cancel")

    if decision == "modify":
        boot["round"] = int(boot.get("round", 0)) + 1
        boot["modify_count"] = int(boot.get("modify_count", 0)) + 1
        clarification = {
            "id": f"c{len(boot.get('clarifications', [])) + 1}",
            "q": f"确认请求（草案 v{draft.get('version')}）：目标={draft.get('goal', '')}",
            "a": reply.strip(),
            "kind": "confirm_modify",
            "round": boot["round"],
            "ts": record["ts"],
        }
        boot.setdefault("clarifications", []).append(clarification)
        if boot["modify_count"] >= ctx.config.boot_max_modify_loops:
            save_boot(ctx, boot)
            emit_boot(
                ctx,
                state,
                "boot_confirm_result",
                state_from=state_name,
                state_to=None,
                refs=[BOOT_REL],
                data={"decision": "modify", "source": result["source"], "modify_count": boot["modify_count"]},
            )
            return abort_boot(ctx, boot, state, state_from=state_name, reason="modify_limit")
        boot["pending_modify"] = {
            "clarification_id": clarification["id"],
            "round": boot["round"],
        }
        save_boot(ctx, boot)
        emit_boot(
            ctx,
            state,
            "boot_confirm_result",
            state_from=state_name,
            state_to="boot_clarify",
            refs=[BOOT_REL],
            data={
                "decision": "modify",
                "source": result["source"],
                "draft_version": draft.get("version"),
                "changes": len(result["changes"]),
            },
        )
        return Transition(to="boot_clarify", refs=[BOOT_REL], event="boot_confirm_result")

    save_boot(ctx, boot)
    emit_boot(
        ctx,
        state,
        "boot_confirm_result",
        state_from=state_name,
        state_to="boot_confirm",
        refs=[BOOT_REL],
        data={"decision": "question", "source": result["source"], "draft_version": draft.get("version")},
    )
    return Transition(to="boot_confirm", refs=[BOOT_REL], event="boot_confirm_result")
