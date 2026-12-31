"""FailLoop: attribution, repeated-signature switching, hints and pitfall drafts."""

from __future__ import annotations

import hashlib
import re
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from typing import Any, Protocol

from .action import ActionReceipt
from .verify import VerifyResult

MAX_CONSECUTIVE_FAILURES = 6
MAX_TOTAL_FAILURES = 15
MAX_DEAD_ENDS = 5
MAX_ENV_ACTIONS = 8
HINT_MAX_CHARS = 300
CLAIM_MAX_CHARS = 200
_ATTR_EXCEPTION_RE = re.compile(r"(?:Traceback \(most recent call last\)|[\w.]+(?:Error|Exception)\b)")


def _now_iso() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="milliseconds").replace("+00:00", "Z")


class PitfallSink(Protocol):
    def record(self, pitfall: dict[str, Any]) -> dict[str, Any]: ...


class NullPitfallSink:
    def record(self, pitfall: dict[str, Any]) -> dict[str, Any]:
        return pitfall


@dataclass
class FailureHint:
    signature: str
    repeated_count: int
    attribution: str
    hint: str
    switch_route: bool = False
    dead_ends: list[dict[str, Any]] = field(default_factory=list)
    env_changed_actions: list[dict[str, Any]] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class FailDecision:
    fail_id: str
    failure_signature: str
    repeated_count: int
    attribution: str
    hint: str
    action: str
    pitfall_id: str | None = None
    switch_route: bool = False
    rollback_to: str | None = None
    reason: str | None = None

    def to_dict(self) -> dict[str, Any]:
        data: dict[str, Any] = {
            "fail_id": self.fail_id,
            "failure_signature": self.failure_signature,
            "repeated_count": self.repeated_count,
            "attribution": self.attribution,
            "hint": self.hint,
            "action": self.action,
            "pitfall_id": self.pitfall_id,
            "switch_route": self.switch_route,
        }
        if self.rollback_to is not None:
            data["rollback_to"] = self.rollback_to
        if self.reason is not None:
            data["reason"] = self.reason
        return data


@dataclass
class FailLoopResult:
    decision: FailDecision
    failure_hint: FailureHint
    state_patch: dict[str, Any]
    pitfall: dict[str, Any] | None
    refs: list[str] = field(default_factory=list)
    consecutive_failures: int = 0
    total_failures: int = 0

    @property
    def action(self) -> str:
        return self.decision.action

    @property
    def repeated_count(self) -> int:
        return self.decision.repeated_count

    @property
    def switch_route(self) -> bool:
        return self.decision.switch_route

    @property
    def pitfall_id(self) -> str | None:
        return self.decision.pitfall_id

    @property
    def hint(self) -> str:
        return self.decision.hint

    def to_dict(self) -> dict[str, Any]:
        return {
            "decision": self.decision.to_dict(),
            "failure_hint": self.failure_hint.to_dict(),
            "state_patch": self.state_patch,
            "pitfall": self.pitfall,
            "refs": list(self.refs),
            "consecutive_failures": self.consecutive_failures,
            "total_failures": self.total_failures,
        }


def _signature_source(signature: str) -> str:
    parts = str(signature or "").split("|")
    return parts[1] if len(parts) >= 2 else ""


def _first_line(text: str) -> str:
    for line in (text or "").splitlines():
        if line.strip():
            return line.strip()
    return ""


def _attribute(verify_result: VerifyResult, receipt: ActionReceipt | None) -> tuple[str, str]:
    source = _signature_source(verify_result.error_signature or "")
    detail = verify_result.detail or {}
    tool = receipt.tool if receipt is not None else (str(verify_result.error_signature or "").split("|")[0] or "tool")
    status = receipt.status if receipt is not None else ""
    stderr = receipt.stderr_excerpt if receipt is not None else ""

    if source == "verify_config" or detail.get("extractor_error"):
        return "verify_config", "验证判据不可判定：请修正 success_criterion 的类型/路径/期望值。"
    if status == "invalid" or source in {"invalid_args", "unknown_tool", "invalid"}:
        return "decision_error", f"工具 {tool} 调用无效（未知工具或参数不合 schema）：请检查必填参数与合法工具名后重选。"
    if status == "timeout" or source in {"timeout", "tool_timeout"}:
        return "timeout", f"工具 {tool} 超时：请缩小范围、拆分步骤，禁止重复同一调用。"
    looks_exception = bool(_ATTR_EXCEPTION_RE.search(stderr or ""))
    if source in {"exception", "tool_error"} or (status == "error" and looks_exception):
        line = _first_line(stderr)[:80]
        extra = f"（{line}）" if line else ""
        return "tool_error", f"工具 {tool} 执行异常{extra}：请改用替代工具或先只读核实环境。"
    if source in {"rejected", "tool_rejected"} or status == "error":
        return "tool_rejected", f"工具 {tool} 被业务规则拒绝：请核对 policy 与参数取值（ID、枚举、前置状态）。"
    if source in {"criterion_mismatch", "wrong_effect"} or status == "ok":
        return "wrong_effect", "动作已返回但结果不符合预期：请先用只读查询确认当前状态，再改参数或换工具；同参数重试无效。"
    return "wrong_effect", "失败原因未归类：请先用只读查询确认当前状态，再调整参数或工具。"


def _dead_ends(
    step_failures: list[dict[str, Any]] | None,
    receipt: ActionReceipt | None,
    signature: str,
) -> list[dict[str, Any]]:
    items: list[dict[str, Any]] = []
    for item in step_failures or []:
        if isinstance(item, dict):
            entry = {
                "tool": item.get("tool"),
                "arguments_digest": item.get("arguments_digest"),
                "failure_signature": item.get("failure_signature"),
            }
        else:
            entry = {"tool": None, "arguments_digest": None, "failure_signature": str(item)}
        if entry not in items:
            items.append(entry)
    if receipt is not None:
        current = {
            "tool": receipt.tool,
            "arguments_digest": receipt.arguments_digest,
            "failure_signature": signature,
        }
        if current not in items:
            items.append(current)
    return items[-MAX_DEAD_ENDS:]


def _env_changed(env_changed_actions: list[dict[str, Any]] | None, receipt: ActionReceipt | None) -> list[dict[str, Any]]:
    items: list[dict[str, Any]] = []
    for item in env_changed_actions or []:
        if isinstance(item, dict):
            items.append(dict(item))
    if not items and receipt is not None:
        items.append({"tool": receipt.tool, "arguments_digest": receipt.arguments_digest, "status": receipt.status})
    return items[:MAX_ENV_ACTIONS]


def _combine_hint(parts: list[str], limit: int = HINT_MAX_CHARS) -> str:
    merged = ""
    for part in parts:
        part = (part or "").strip()
        if not part:
            continue
        if not merged:
            merged = part
        elif part not in merged:
            merged = merged + "；" + part
    return merged[:limit]


def _derive_fail_id(verify_result: VerifyResult, step: int | None, seq: int, fail_id: str | None) -> str:
    if fail_id:
        return fail_id
    if step is None:
        match = re.match(r"^ver-(\d+)-(\d+)$", verify_result.verify_id or "")
        if match:
            step = int(match.group(1))
            seq = int(match.group(2))
    return f"fail-{int(step or 0):04d}-{int(seq):02d}"


def build_pitfall_draft(
    *,
    signature: str,
    tool: str,
    attribution: str,
    hint: str,
    criterion_type: str | None,
    evidence: list[str],
    now: str,
) -> dict[str, Any]:
    pitfall_id = "pit-" + hashlib.sha1(signature.encode("utf-8")).hexdigest()[:8]
    claim = f"{tool}: {attribution} - {hint}"[:CLAIM_MAX_CHARS]
    return {
        "id": pitfall_id,
        "type": "pitfall",
        "claim": claim,
        "applicability": {"tool": tool, "criterion_type": criterion_type},
        "evidence": list(dict.fromkeys(item for item in evidence if item))[:5],
        "confidence": 0.4,
        "status": "candidate",
        "usage": {"used": 0, "helped": 0, "misled": 0},
        "created_at": now,
        "updated_at": now,
    }


def _record_pitfall(sink: Any, draft: dict[str, Any]) -> dict[str, Any]:
    if sink is None:
        return draft
    for method_name in ("record", "upsert_pitfall", "upsert", "write", "add", "save"):
        method = getattr(sink, method_name, None)
        if callable(method):
            try:
                result = method(dict(draft))
            except Exception:
                return draft
            return result if isinstance(result, dict) else draft
    if callable(sink):
        try:
            result = sink(dict(draft))
        except Exception:
            return draft
        return result if isinstance(result, dict) else draft
    return draft


def run_fail_loop(
    verify_result: VerifyResult,
    *,
    fallback: dict[str, Any] | None = None,
    receipt: ActionReceipt | None = None,
    flags: dict[str, Any] | None = None,
    fail_streak: int = 0,
    last_failure_signature: str | None = None,
    consecutive_failures: int = 0,
    total_failures: int = 0,
    step_failures: list[dict[str, Any]] | None = None,
    env_changed_actions: list[dict[str, Any]] | None = None,
    active_checkpoint: dict[str, Any] | None = None,
    pitfall_sink: PitfallSink | None = None,
    store: Any = None,
    step: int | None = None,
    seq: int = 1,
    fail_id: str | None = None,
    tracer: Any = None,
    max_consecutive_failures: int = MAX_CONSECUTIVE_FAILURES,
    max_total_failures: int = MAX_TOTAL_FAILURES,
    now: str | None = None,
) -> FailLoopResult:
    if flags:
        fail_streak = int(flags.get("fail_streak", fail_streak) or 0)
        last_failure_signature = flags.get("last_failure_signature", last_failure_signature)
        consecutive_failures = int(flags.get("consecutive_failures", consecutive_failures) or 0)
        total_failures = int(flags.get("total_failures", total_failures) or 0)

    signature = verify_result.error_signature or "unknown"
    repeated_count = fail_streak + 1 if last_failure_signature == signature and last_failure_signature is not None else 1
    consecutive_new = int(consecutive_failures) + 1
    total_new = int(total_failures) + 1
    timestamp = now or _now_iso()

    attribution, attr_hint = _attribute(verify_result, receipt)
    fallback = fallback if isinstance(fallback, dict) else {"type": "think"}
    fallback_type = fallback.get("type", "think")
    card_hint = fallback.get("hint") if isinstance(fallback.get("hint"), str) else ""

    dead_ends = _dead_ends(step_failures, receipt, signature)
    env_actions = _env_changed(env_changed_actions, receipt)
    tool_name = receipt.tool if receipt is not None else str(signature.split("|")[0] or "tool")
    checkpoint_id = active_checkpoint.get("checkpoint_id") if isinstance(active_checkpoint, dict) else None

    switch_route = False
    rollback_to: str | None = None
    action = "retry"
    hint_parts: list[str] = []
    if repeated_count >= 2:
        switch_route = True
        dead_text = ", ".join(
            f"{item.get('tool')}+{item.get('arguments_digest')}" for item in dead_ends
        ) or f"{tool_name}+{receipt.arguments_digest if receipt else 'unknown'}"
        hint_parts.append(
            f"同签名已连续 {repeated_count} 次，必须换路（换工具/换参数/拆步/先验证假设）；"
            f"禁止重复以下 tool+arguments_digest：{dead_text}。"
        )
        if fallback_type == "rollback" and checkpoint_id:
            action = "rollback"
            rollback_to = str(checkpoint_id)
        else:
            action = "retry"
            switch_route = True
        hint_parts.append(attr_hint)
        hint_parts.append(card_hint)
    else:
        if fallback_type == "rollback":
            if checkpoint_id:
                action = "rollback"
                rollback_to = str(checkpoint_id)
            else:
                action = "retry"
            hint_parts.append(card_hint)
            hint_parts.append(attr_hint)
        elif fallback_type == "retry_with_hint":
            action = "retry"
            hint_parts.append(card_hint)
            hint_parts.append(attr_hint)
        else:
            action = "retry"
            hint_parts.append(attr_hint)
            hint_parts.append(card_hint)
    if action == "rollback" and env_actions:
        hint_parts.append("以下动作可能已改变环境，先只读核实现状。")
    hint = _combine_hint(hint_parts)
    if not hint:
        hint = attr_hint[:HINT_MAX_CHARS]

    reason: str | None = None
    if consecutive_new >= max_consecutive_failures or total_new >= max_total_failures:
        action = "pause"
        reason = "too_many_failures"
        switch_route = False
        rollback_to = None

    resolved_fail_id = _derive_fail_id(verify_result, step, seq, fail_id)
    criterion_type = (verify_result.detail or {}).get("criterion_type")
    draft = build_pitfall_draft(
        signature=signature,
        tool=tool_name,
        attribution=attribution,
        hint=attr_hint,
        criterion_type=criterion_type,
        evidence=[verify_result.verify_id, verify_result.action_id],
        now=timestamp,
    )
    pitfall = _record_pitfall(pitfall_sink, draft)
    pitfall_id = pitfall.get("id") if isinstance(pitfall, dict) else draft["id"]

    decision = FailDecision(
        fail_id=resolved_fail_id,
        failure_signature=signature,
        repeated_count=repeated_count,
        attribution=attribution,
        hint=hint,
        action=action,
        pitfall_id=pitfall_id,
        switch_route=switch_route,
        rollback_to=rollback_to,
        reason=reason,
    )
    failure_hint = FailureHint(
        signature=signature,
        repeated_count=repeated_count,
        attribution=attribution,
        hint=hint,
        switch_route=switch_route,
        dead_ends=dead_ends,
        env_changed_actions=env_actions,
    )
    flags_patch: dict[str, Any] = {
        "fail_streak": repeated_count,
        "last_failure_signature": signature,
        "pending_hint": failure_hint.to_dict(),
    }
    if action == "pause":
        flags_patch["pause_reason"] = reason
    state_patch: dict[str, Any] = {"flags": flags_patch}

    refs: list[str] = []
    if store is not None:
        payload = decision.to_dict()
        payload.update(
            {
                "verify_id": verify_result.verify_id,
                "action_id": verify_result.action_id,
                "failure_hint": failure_hint.to_dict(),
                "pitfall": pitfall,
            }
        )
        try:
            rel = store.write_json(f"l2/sources/failures/{resolved_fail_id}.json", payload)
            refs.append(rel)
        except Exception:
            pass
    if tracer is not None:
        data = {
            "fail_id": resolved_fail_id,
            "failure_signature": signature[:160],
            "repeated_count": repeated_count,
            "attribution": attribution,
            "action": action,
            "switch_route": switch_route,
            "rollback_to": rollback_to,
            "reason": reason,
            "pitfall_id": pitfall_id,
        }
        try:
            tracer.emit(
                "fail.decision",
                step=int(step or 0),
                state_from="fail_loop",
                state_to="paused" if action == "pause" else "think",
                refs=refs,
                data=data,
            )
        except Exception:
            pass
    return FailLoopResult(
        decision=decision,
        failure_hint=failure_hint,
        state_patch=state_patch,
        pitfall=pitfall if isinstance(pitfall, dict) else draft,
        refs=refs,
        consecutive_failures=consecutive_new,
        total_failures=total_new,
    )
