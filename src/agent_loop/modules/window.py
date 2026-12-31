"""Window assembly, step appending, compaction rebuild, and token estimates."""

from __future__ import annotations

import hashlib
import json
import math
from typing import Any

from ..config import Config
from ..llm.client import ChatMessage
from ..store.run_store import RunStore
from ..store.trace import now_iso
from ..tokens import estimate_messages_tokens

SAFETY_FACTOR = 1.1
STEP_CONTEXT_MAX_TOKENS = 800
OBSERVATION_MAX_TOKENS = 500
DECISION_MAX_TOKENS = 800

SYSTEM_PROMPT_V0 = (
    "你是由外部状态机调度的任务执行助手。当前窗口只包含主线信息：系统提示、Briefing 与当前 stretch 的步骤消息。\n"
    "请以 Briefing 中的目标、验收标准、硬约束和下一步为准；需要细节或历史信息时，按 Briefing 中的指针读取，不要凭空假设未验证事实。\n"
    "执行动作前明确可验证的完成判据；思考内容不要复述进对外消息。"
)


def estimate_window_tokens(messages: list[dict[str, Any]]) -> int:
    return math.ceil(estimate_messages_tokens(messages) * SAFETY_FACTOR)


def message_tokens(message: dict[str, Any]) -> int:
    return math.ceil(estimate_messages_tokens([message]) * SAFETY_FACTOR)


def _sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def assemble_window(
    *,
    run_id: str,
    briefing: dict[str, Any],
    briefing_md: str,
    stretch_index: int = 0,
    last_compacted_step: int | None = None,
    config: Config,
) -> dict[str, Any]:
    messages = [
        {"role": "system", "tag": "sys", "content": SYSTEM_PROMPT_V0},
        {"role": "user", "tag": "briefing", "content": briefing_md},
    ]
    max_input = int(config.max_input_tokens)
    return {
        "schema_version": "0.1",
        "run_id": run_id,
        "stretch_index": int(stretch_index),
        "briefing_id": briefing.get("briefing_id"),
        "briefing_version": briefing.get("version"),
        "briefing_sha256": _sha256_text(briefing_md),
        "messages": messages,
        "est_input_tokens": estimate_window_tokens(messages),
        "max_input_tokens": max_input,
        "compact_threshold_tokens": int(max_input * config.compact_ratio),
        "last_compacted_step": last_compacted_step,
        "updated_at": now_iso(),
    }


def write_window(store: RunStore, window: dict[str, Any]) -> dict[str, Any]:
    store.write_json("window/current.json", window)
    return window


def _truncate_to_limit(role: str, tag: str, content: str, limit: int, marker: str) -> str:
    def fits(text: str) -> bool:
        return message_tokens({"role": role, "tag": tag, "content": text}) <= limit

    if fits(content):
        return content
    if not fits(marker):
        shortened = marker
        while shortened and not fits(shortened):
            shortened = shortened[: max(0, len(shortened) - 10)]
        marker = shortened or "…"
    lo, hi = 0, len(content)
    best = marker
    while lo <= hi:
        mid = (lo + hi) // 2
        trial = content[:mid] + marker
        if fits(trial):
            best = trial
            lo = mid + 1
        else:
            hi = mid - 1
    return best


def append_step(
    store: RunStore,
    *,
    tag: str,
    content: str,
    role: str | None = None,
    refs: list[str] | None = None,
    spill_pointer: str | None = None,
    next_read_command: str | None = None,
    max_tokens: int | None = None,
) -> dict[str, Any]:
    window = store.read_json("window/current.json")
    messages = window.get("messages")
    if not isinstance(messages, list) or len(messages) < 2:
        raise ValueError("window is missing the fixed sys/briefing prefix")
    msg_role = role or ("assistant" if tag == "decision" else "user")
    if max_tokens is None:
        if tag == "observation":
            max_tokens = OBSERVATION_MAX_TOKENS
        elif tag == "step":
            max_tokens = STEP_CONTEXT_MAX_TOKENS
        else:
            max_tokens = DECISION_MAX_TOKENS
    if spill_pointer:
        marker = f"\n...[内容过长已截断；完整内容见 {spill_pointer}"
        if next_read_command:
            marker += f"；取回命令: {next_read_command}"
        marker += "]..."
    else:
        marker = "\n...[内容过长已截断]..."
    final_content = _truncate_to_limit(msg_role, tag, content, max_tokens, marker)
    message: dict[str, Any] = {"role": msg_role, "tag": tag, "content": final_content}
    if refs:
        message["refs"] = list(refs)
    messages.append(message)
    window["est_input_tokens"] = estimate_window_tokens(messages)
    window["updated_at"] = now_iso()
    store.write_json("window/current.json", window)
    return window


def rebuild_after_compact(
    store: RunStore,
    config: Config,
    *,
    briefing: dict[str, Any],
    briefing_md: str,
    step: int,
) -> dict[str, Any]:
    old = store.read_json("window/current.json", default=None)
    if old is not None:
        old_stretch = int(old.get("stretch_index", 0))
        archive_index = old_stretch + 1
        archive_rel = f"l2/archive/window-{archive_index:04d}.json"
        if not store.path(archive_rel).exists():
            store.archive_window(archive_index, old)
        new_stretch = old_stretch + 1
    else:
        new_stretch = 0
    new_window = assemble_window(
        run_id=store.run_id,
        briefing=briefing,
        briefing_md=briefing_md,
        stretch_index=new_stretch,
        last_compacted_step=step,
        config=config,
    )
    return write_window(store, new_window)


def should_compact(window: dict[str, Any], config: Config | None = None) -> bool:
    threshold = window.get("compact_threshold_tokens")
    if threshold is None:
        if config is None:
            threshold = int(12000 * 0.80)
        else:
            threshold = int(config.max_input_tokens * config.compact_ratio)
    return int(window.get("est_input_tokens", 0)) >= int(threshold)


def to_llm_messages(window: dict[str, Any]) -> list[ChatMessage]:
    return [ChatMessage(str(m.get("role", "user")), str(m.get("content", ""))) for m in window.get("messages", [])]


def prefix_sha256(window: dict[str, Any]) -> str:
    prefix = window.get("messages", [])[:2]
    payload = json.dumps(prefix, ensure_ascii=False, sort_keys=True, separators=(",", ":"))
    return _sha256_text(payload)
