"""Compact: archive old window, build handoff briefing, reset window."""

from __future__ import annotations

import copy
import json
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from ..config import Config
from ..errors import AgentLoopError, LLMError
from ..llm.client import ChatMessage, LLMRequest
from ..store.run_store import RunStore
from ..store.trace import Tracer, now_iso
from ..tokens import estimate_tokens
from .briefing import (
    EXTENSION_LIST_KEYS,
    POINTER_KEYS,
    BriefingError,
    build_briefing,
    render_briefing,
    validate_briefing,
    write_briefing,
)
from .checkpoint import (
    CheckpointError,
    CheckpointNotFound,
    get as get_checkpoint,
    load_all,
    should_compact,
)
from .contracts import Transition
from .window import assemble_window, estimate_window_tokens, write_window

SCHEMA_VERSION = "0.1"
MAX_CHECKPOINTS_IN_PROMPT = 12
COMPACT_FIRST_MAX_TOKENS = 2000
COMPACT_RETRY_MAX_TOKENS = 2000
COMPACT_RETRY_BUDGET_TOKENS = 2048
COMPACT_TEMPERATURE = 0.2
MAX_LIST_ITEMS = 10
MAX_EXTENSION_ITEMS = 8
_PROMPT_PATH = Path(__file__).resolve().parent / "prompts" / "compact_briefing.md"


class CompactError(AgentLoopError):
    """Base error for compact state handling."""


class CompactValidationError(CompactError):
    """LLM output failed compact briefing validation (retryable)."""


@dataclass
class CompactContext:
    store: RunStore
    tracer: Tracer | None = None
    config: Config | None = None
    llm: Any = None
    work_root: Path | str | None = None


def _get(obj: Any, key: str, default: Any = None) -> Any:
    if obj is None:
        return default
    if isinstance(obj, dict):
        return obj.get(key, default)
    return getattr(obj, key, default)


def _clean(value: Any) -> str:
    if value is None:
        return ""
    return re.sub(r"\s+", " ", str(value)).strip()


def _truncate(value: Any, limit: int) -> str:
    cleaned = _clean(value)
    if limit <= 0:
        return ""
    if len(cleaned) <= limit:
        return cleaned
    if limit == 1:
        return cleaned[:1]
    return cleaned[: limit - 1].rstrip() + "…"


def _emit(
    tracer: Any,
    event: str,
    *,
    step: int = 0,
    state_from: str | None = None,
    state_to: str | None = None,
    refs: list[str] | None = None,
    data: dict[str, Any] | None = None,
    window_tokens: int | None = None,
) -> None:
    if tracer is None:
        return
    emit = getattr(tracer, "emit", None)
    if not callable(emit):
        return
    try:
        emit(
            event,
            step=step,
            state_from=state_from,
            state_to=state_to,
            refs=refs or [],
            data=data,
            window_tokens=window_tokens,
        )
    except Exception:
        try:
            emit(event, step=step, state_from=state_from, state_to=state_to, refs=refs or [], data=data)
        except Exception:
            pass


def _strip_reasoning(value: Any) -> Any:
    if isinstance(value, dict):
        result: dict[str, Any] = {}
        for key, item in value.items():
            lowered = str(key).lower()
            if "reasoning" in lowered or lowered in {"thinking", "thought", "thoughts"}:
                continue
            result[key] = _strip_reasoning(item)
        return result
    if isinstance(value, list):
        return [_strip_reasoning(item) for item in value]
    return value


def _sanitize_messages(messages: Any) -> list[dict[str, Any]]:
    result: list[dict[str, Any]] = []
    if not isinstance(messages, list):
        return result
    for msg in messages:
        if not isinstance(msg, dict):
            continue
        item: dict[str, Any] = {
            "role": str(msg.get("role", "user")),
            "content": str(msg.get("content", "")),
        }
        if msg.get("tag") is not None:
            item["tag"] = str(msg.get("tag"))
        if isinstance(msg.get("refs"), list):
            item["refs"] = [str(r) for r in msg.get("refs", [])]
        if msg.get("spill_pointer"):
            item["spill_pointer"] = str(msg.get("spill_pointer"))
        if msg.get("next_read_command"):
            item["next_read_command"] = str(msg.get("next_read_command"))
        result.append(item)
    return result


def _extract_json_object(text: str) -> str:
    if not isinstance(text, str) or not text.strip():
        raise ValueError("empty output")
    s = text.strip()
    if s.startswith("```"):
        first_newline = s.find("\n")
        if first_newline != -1:
            s = s[first_newline + 1 :]
        else:
            s = s.strip("`")
        trailing = s.rstrip()
        if trailing.endswith("```"):
            s = trailing[:-3]
    stripped = s.lstrip()
    if stripped.startswith("["):
        raise ValueError("expected a JSON object, got array")
    start = s.find("{")
    if start == -1:
        raise ValueError("no JSON object found")
    depth = 0
    in_string = False
    escaped = False
    end = -1
    for index in range(start, len(s)):
        ch = s[index]
        if in_string:
            if escaped:
                escaped = False
            elif ch == "\\":
                escaped = True
            elif ch == '"':
                in_string = False
            continue
        if ch == '"':
            in_string = True
        elif ch == "{":
            depth += 1
        elif ch == "}":
            depth -= 1
            if depth == 0:
                end = index
                break
    if end == -1:
        raise ValueError("unbalanced JSON object")
    rest = s[end + 1 :].strip()
    if rest:
        if rest.startswith("```"):
            tail = rest[3:].strip()
            if tail:
                raise ValueError("trailing non-empty text after JSON object")
        else:
            raise ValueError("trailing non-empty text after JSON object")
    return s[start : end + 1]


def parse_compact_json(text: str) -> dict[str, Any]:
    payload = _extract_json_object(text)
    try:
        data = json.loads(payload)
    except json.JSONDecodeError as exc:
        raise ValueError(f"invalid JSON: {exc}") from exc
    if not isinstance(data, dict):
        raise ValueError("expected JSON object")
    return data


def load_compact_system_prompt() -> str:
    try:
        return _PROMPT_PATH.read_text(encoding="utf-8")
    except OSError:
        return (
            "你是为下一个执行窗口写交接简报的助手。只输出一个 JSON 对象；"
            "objective 原样引用 task_brief.goal；established_facts 必须带可解析 evidence_ref；"
            "next_actions 为 1-3 条 {text, done_when}；pointers.how_to_check_env/how_to_verify 非空。"
        )


def _as_str_list(value: Any, *, max_items: int = MAX_LIST_ITEMS, item_limit: int = 200) -> list[str]:
    if value is None:
        items: list[Any] = []
    elif isinstance(value, str):
        items = [value]
    elif isinstance(value, (list, tuple)):
        items = list(value)
    else:
        return []
    result: list[str] = []
    for item in items:
        if isinstance(item, dict):
            text = item.get("text") or item.get("value") or item.get("name")
        else:
            text = item
        cleaned = _truncate(text, item_limit)
        if cleaned and cleaned not in result:
            result.append(cleaned)
        if len(result) >= max_items:
            break
    return result


def _looks_like_path(value: str) -> bool:
    text = value.strip()
    if not text or text.startswith("#"):
        return False
    return "/" in text or "\\" in text or "." in text


def _path_readable(value: str, work_root: Any = None, store_root: Any = None) -> bool:
    path = Path(value)
    candidates: list[Path] = []
    if path.is_absolute():
        candidates.append(path)
    else:
        if work_root is not None:
            candidates.append(Path(work_root) / path)
        if store_root is not None:
            candidates.append(Path(store_root) / path)
        candidates.append(path)
    for candidate in candidates:
        try:
            if candidate.is_file():
                with open(candidate, "r", encoding="utf-8", errors="ignore") as handle:
                    handle.read(1)
                return True
        except OSError:
            continue
    return False


def _resolve_work_root(ctx: CompactContext) -> Path | None:
    if ctx.work_root is not None:
        return Path(ctx.work_root)
    return None


def _load_inputs(store: RunStore, state: dict[str, Any]) -> tuple[dict[str, Any], dict[str, Any] | None, dict[str, Any], list[dict[str, Any]], Any, Any]:
    try:
        brief = store.read_json("l1/brief.json")
    except Exception as exc:
        raise CompactError("l1/brief.json is required for compact") from exc
    if not isinstance(brief, dict):
        raise CompactError("l1/brief.json must be an object")
    previous = store.read_json("l1/briefing.json", default=None)
    previous_briefing = previous if isinstance(previous, dict) else None
    old_window = store.read_json("window/current.json", default=None)
    if not isinstance(old_window, dict):
        raise CompactError("window/current.json is required for compact")
    checkpoints = [item.to_dict() for item in load_all(store)]
    paths = store.read_json("memory/paths.json", default=[])
    pitfalls = store.read_json("memory/pitfalls.json", default=[])
    return brief, previous_briefing, old_window, checkpoints, paths, pitfalls


def _stretch_checkpoints(checkpoints: list[dict[str, Any]], last_compacted_step: Any) -> list[dict[str, Any]]:
    try:
        last_step = int(last_compacted_step) if last_compacted_step is not None else None
    except (TypeError, ValueError):
        last_step = None
    selected: list[dict[str, Any]] = []
    for ckpt in checkpoints:
        try:
            step = int(ckpt.get("step", 0) or 0)
        except (TypeError, ValueError):
            step = 0
        if last_step is None or step > last_step:
            selected.append(ckpt)
    if not selected:
        selected = list(checkpoints)
    selected.sort(key=lambda item: int(item.get("step", 0) or 0))
    return selected[-MAX_CHECKPOINTS_IN_PROMPT:]


def _current_archive_refs(store: RunStore, previous_briefing: dict[str, Any] | None) -> list[str]:
    refs: list[str] = []
    archive_dir = store.root / "l2" / "archive"
    if archive_dir.is_dir():
        for item in sorted(archive_dir.glob("window-*.json")):
            rel = f"l2/archive/{item.name}"
            if rel not in refs:
                refs.append(rel)
    if isinstance(previous_briefing, dict):
        for item in previous_briefing.get("archive_refs", []) or []:
            if isinstance(item, dict):
                for key in ("path", "archive_id"):
                    value = item.get(key)
                    if isinstance(value, str) and value and value not in refs:
                        refs.append(value)
    return refs[:30]


def _spilled_index(store: RunStore) -> list[str]:
    spill_dir = store.root / "l2" / "spilled"
    if not spill_dir.is_dir():
        return []
    entries = sorted(item.name for item in spill_dir.iterdir() if item.is_file())
    return [f"l2/spilled/{name}" for name in entries[:40]]


def build_compact_prompt(
    *,
    brief: dict[str, Any],
    previous_briefing: dict[str, Any] | None,
    checkpoints: list[dict[str, Any]],
    old_window: dict[str, Any],
    archive_id: str,
    archive_rel: str,
    archive_refs: list[str],
    spilled_index: list[str],
    flags: dict[str, Any],
) -> list[ChatMessage]:
    system = load_compact_system_prompt()
    payload = {
        "task_brief": brief,
        "previous_briefing": previous_briefing,
        "checkpoints_in_stretch": _strip_reasoning(checkpoints),
        "window_messages": _sanitize_messages(old_window.get("messages", [])),
        "archive_being_created": {"archive_id": archive_id, "path": archive_rel},
        "existing_archive_refs": archive_refs,
        "spilled_index": spilled_index,
        "flags": flags,
        "allowed_evidence_refs": {
            "note": "evidence_ref 必须来自 verify_id / action_id / 文件路径#行号 / archive_id 或归档路径",
        },
    }
    user = "请根据以下输入生成交接简报，只输出 JSON 对象：\n" + json.dumps(payload, ensure_ascii=False, indent=2)
    return [ChatMessage(role="system", content=system), ChatMessage(role="user", content=user)]


def _normalize_next_actions(raw: Any) -> list[dict[str, str]]:
    if not isinstance(raw, list) or not (1 <= len(raw) <= 3):
        raise CompactValidationError("next_actions must have 1-3 items")
    result: list[dict[str, str]] = []
    for index, item in enumerate(raw, start=1):
        if not isinstance(item, dict):
            raise CompactValidationError(f"next_actions[{index}] must be an object")
        text = _clean(item.get("text"))
        done_when = _clean(item.get("done_when"))
        if not text:
            raise CompactValidationError(f"next_actions[{index}].text must be non-empty")
        if len(text) > 120:
            raise CompactValidationError(f"next_actions[{index}].text exceeds 120 chars")
        if not done_when:
            raise CompactValidationError(f"next_actions[{index}].done_when must be non-empty")
        result.append(
            {
                "id": f"na-{index}",
                "text": text,
                "key": f"compact:{index}",
                "done_when": _truncate(done_when, 160),
            }
        )
    return result


def _normalize_str_items(raw: Any, *, max_items: int = MAX_LIST_ITEMS) -> list[str]:
    if raw is None:
        return []
    if not isinstance(raw, list):
        raise CompactValidationError("expected a list of strings")
    result: list[str] = []
    for item in raw:
        cleaned = _truncate(item if not isinstance(item, dict) else item.get("text", ""), 120)
        if cleaned and cleaned not in result:
            result.append(cleaned)
        if len(result) >= max_items:
            break
    return result


def _normalize_deprecated(raw: Any, *, step: int) -> list[dict[str, Any]]:
    if raw is None:
        return []
    if not isinstance(raw, list):
        raise CompactValidationError("deprecated_directions must be a list")
    result: list[dict[str, Any]] = []
    for item in raw:
        if isinstance(item, str):
            direction = _clean(item)
            reason = ""
            since: Any = step
        elif isinstance(item, dict):
            direction = _clean(item.get("direction"))
            reason = _clean(item.get("reason"))
            since = item.get("since", step)
            if isinstance(since, bool) or not isinstance(since, (int, str)):
                since = step
        else:
            continue
        if not direction:
            continue
        entry = {"direction": _truncate(direction, 60), "reason": _truncate(reason, 120), "since": since}
        if entry not in result:
            result.append(entry)
        if len(result) >= MAX_EXTENSION_ITEMS:
            break
    return result


def _normalize_established_facts(raw: Any) -> list[dict[str, Any]]:
    if raw is None:
        return []
    if not isinstance(raw, list):
        raise CompactValidationError("established_facts must be a list")
    result: list[dict[str, Any]] = []
    for index, item in enumerate(raw, start=1):
        if not isinstance(item, dict):
            raise CompactValidationError(f"established_facts[{index}] must be an object")
        fact = _clean(item.get("fact"))
        if not fact:
            raise CompactValidationError(f"established_facts[{index}].fact must be non-empty")
        ref = _clean(item.get("evidence_ref"))
        entry: dict[str, Any] = {"fact": _truncate(fact, 240), "evidence_ref": _truncate(ref, 200)}
        carried = item.get("carried_from")
        if isinstance(carried, str) and carried.strip():
            entry["carried_from"] = _truncate(carried, 60)
        result.append(entry)
        if len(result) >= MAX_LIST_ITEMS:
            break
    return result


def _normalize_guesses(raw: Any) -> list[dict[str, Any]]:
    if raw is None:
        return []
    if not isinstance(raw, list):
        raise CompactValidationError("unverified_guesses must be a list")
    result: list[dict[str, Any]] = []
    for index, item in enumerate(raw, start=1):
        if not isinstance(item, dict):
            continue
        guess = _clean(item.get("guess"))
        if not guess:
            continue
        result.append(
            {
                "guess": _truncate(guess, 240),
                "why_unverified": _truncate(item.get("why_unverified") or "未说明", 160),
                "check_how": _truncate(item.get("check_how") or "待核验", 160),
            }
        )
        if len(result) >= MAX_LIST_ITEMS:
            break
    return result


def _normalize_changes(raw: Any) -> list[dict[str, Any]]:
    if raw is None:
        return []
    if not isinstance(raw, list):
        raise CompactValidationError("changes_applied must be a list")
    result: list[dict[str, Any]] = []
    for item in raw:
        if not isinstance(item, dict):
            continue
        what = _clean(item.get("what"))
        if not what:
            continue
        result.append(
            {
                "what": _truncate(what, 200),
                "where": _truncate(item.get("where", ""), 200),
                "verify_ref": _truncate(item.get("verify_ref", ""), 160),
            }
        )
        if len(result) >= MAX_LIST_ITEMS:
            break
    return result


def _normalize_dead_ends(raw: Any) -> list[dict[str, Any]]:
    if raw is None:
        return []
    if not isinstance(raw, list):
        raise CompactValidationError("dead_ends must be a list")
    result: list[dict[str, Any]] = []
    for item in raw:
        if not isinstance(item, dict):
            continue
        direction = _clean(item.get("direction"))
        if not direction:
            continue
        entry: dict[str, Any] = {
            "direction": _truncate(direction, 160),
            "why_failed": _truncate(item.get("why_failed", ""), 200),
        }
        pitfall_id = item.get("pitfall_id")
        if isinstance(pitfall_id, str) and pitfall_id.strip():
            entry["pitfall_id"] = _truncate(pitfall_id, 80)
        result.append(entry)
        if len(result) >= MAX_EXTENSION_ITEMS:
            break
    return result


def _normalize_archive_refs(raw: Any) -> list[dict[str, Any]]:
    if raw is None:
        return []
    if not isinstance(raw, list):
        raise CompactValidationError("archive_refs must be a list")
    result: list[dict[str, Any]] = []
    for item in raw:
        if isinstance(item, str):
            path = _clean(item)
            archive_id = Path(path).stem if path else ""
            note = ""
        elif isinstance(item, dict):
            archive_id = _clean(item.get("archive_id"))
            path = _clean(item.get("path"))
            note = _clean(item.get("note"))
        else:
            continue
        if not archive_id and not path:
            continue
        result.append(
            {
                "archive_id": _truncate(archive_id, 80),
                "path": _truncate(path, 200),
                "note": _truncate(note, 160),
            }
        )
        if len(result) >= MAX_EXTENSION_ITEMS:
            break
    return result


def _normalize_truncated(raw: Any) -> list[dict[str, Any]]:
    if raw is None:
        return []
    if not isinstance(raw, list):
        raise CompactValidationError("truncated_retrieval must be a list")
    result: list[dict[str, Any]] = []
    for item in raw:
        if not isinstance(item, dict):
            continue
        spill = _clean(item.get("spill_pointer"))
        command = _clean(item.get("next_read_command"))
        if not spill and not command:
            continue
        result.append(
            {
                "spill_pointer": _truncate(spill, 200),
                "next_read_command": _truncate(command, 240),
            }
        )
        if len(result) >= MAX_EXTENSION_ITEMS:
            break
    return result


def _normalize_pointers(
    raw: Any,
    fallback: dict[str, Any],
    *,
    work_root: Path | None,
    store_root: Path,
    archive_refs: list[dict[str, Any]],
    warnings: list[str],
) -> dict[str, list[str]]:
    if not isinstance(raw, dict):
        raise CompactValidationError("pointers must be an object")
    result: dict[str, list[str]] = {}
    for key in ("how_to_check_env", "how_to_verify"):
        if key not in raw:
            raise CompactValidationError(f"pointers.{key} is required and must be non-empty")
        values = _as_str_list(raw.get(key), max_items=8, item_limit=200)
        if not values:
            raise CompactValidationError(f"pointers.{key} must be non-empty")
        result[key] = values
    for key in POINTER_KEYS:
        if key in result:
            continue
        if key in raw and raw.get(key) not in (None, "", []):
            result[key] = _as_str_list(raw.get(key), max_items=8, item_limit=200)
        else:
            fallback_values = fallback.get(key) if isinstance(fallback, dict) else []
            result[key] = _as_str_list(fallback_values, max_items=8, item_limit=200)

    valid_files: list[str] = []
    moved: list[str] = []
    for value in result.get("files", []):
        if not _looks_like_path(value):
            valid_files.append(value)
            continue
        if _path_readable(value, work_root, store_root):
            valid_files.append(value)
        else:
            moved.append(value)
    result["files"] = valid_files[:8]
    for value in moved:
        archive_refs.append(
            {
                "archive_id": "",
                "path": _truncate(value, 200),
                "note": "文件不存在或不可读，已从 pointers.files 移入",
            }
        )
        warnings.append(f"pointers.files 路径不可读，已移入 archive_refs: {value}")
    return result


def _collect_strings(value: Any, sink: set[str], *, files: set[str] | None = None, archives: set[str] | None = None) -> None:
    if isinstance(value, str):
        item = value.strip()
        if item:
            sink.add(item)
            if files is not None:
                files.add(item)
            if archives is not None and ("window-" in item or "checkpoint" in item):
                archives.add(item)
    elif isinstance(value, dict):
        for item in value.values():
            _collect_strings(item, sink, files=files, archives=archives)
    elif isinstance(value, (list, tuple)):
        for item in value:
            _collect_strings(item, sink, files=files, archives=archives)


def _build_evidence_index(
    *,
    brief: dict[str, Any],
    previous_briefing: dict[str, Any] | None,
    checkpoints: list[dict[str, Any]],
    old_window: dict[str, Any],
    store: RunStore,
    archive_refs: list[dict[str, Any]],
    pointers_files: list[str],
    archive_id: str,
    archive_rel: str,
) -> dict[str, Any]:
    ids: set[str] = set()
    archive_ids: set[str] = {archive_id}
    archive_paths: set[str] = {archive_rel}
    files: set[str] = set(pointers_files)
    for item in archive_refs:
        if item.get("archive_id"):
            archive_ids.add(str(item["archive_id"]))
        if item.get("path"):
            archive_paths.add(str(item["path"]))
            if str(item["path"]).startswith("l2/archive/"):
                archive_paths.add(str(item["path"]))
    for ckpt in checkpoints:
        last_result = ckpt.get("last_result") if isinstance(ckpt, dict) else None
        if isinstance(last_result, dict):
            for key in ("action_id", "verify_id", "spill_pointer", "next_read_command"):
                value = last_result.get(key)
                if isinstance(value, str) and value.strip():
                    ids.add(value.strip())
        pointers = ckpt.get("pointers") if isinstance(ckpt, dict) else None
        if isinstance(pointers, dict):
            for key, value in pointers.items():
                if key == "files":
                    _collect_strings(value, ids, files=files)
                elif key == "archive":
                    _collect_strings(value, ids, archives=archive_ids)
                elif key == "evidence":
                    _collect_strings(value, ids, files=files)
                    for entry in value if isinstance(value, list) else [value]:
                        if isinstance(entry, str) and entry.strip():
                            stem = Path(entry.strip()).stem
                            if stem:
                                ids.add(stem)
                else:
                    _collect_strings(value, ids)
    if previous_briefing:
        for fact in previous_briefing.get("established_facts", []) or []:
            if isinstance(fact, dict) and fact.get("evidence_ref"):
                ids.add(str(fact["evidence_ref"]).strip())
        for change in previous_briefing.get("changes_applied", []) or []:
            if isinstance(change, dict) and change.get("verify_ref"):
                ids.add(str(change["verify_ref"]).strip())
        for item in previous_briefing.get("archive_refs", []) or []:
            if isinstance(item, dict):
                if item.get("archive_id"):
                    archive_ids.add(str(item["archive_id"]))
                if item.get("path"):
                    archive_paths.add(str(item["path"]))
        for key in ("how_to_check_env", "how_to_verify", "reusable_tools", "pitfalls", "files"):
            _collect_strings(previous_briefing.get("pointers", {}).get(key, []), ids, files=files if key == "files" else None)
        for item in previous_briefing.get("truncated_retrieval", []) or []:
            if isinstance(item, dict):
                for key in ("spill_pointer", "next_read_command"):
                    if item.get(key):
                        ids.add(str(item[key]))
    _collect_strings(brief.get("initial_pointers", []), ids, files=files)
    for msg in old_window.get("messages", []) if isinstance(old_window.get("messages"), list) else []:
        if isinstance(msg, dict):
            _collect_strings(msg.get("refs", []), ids)
            for key in ("spill_pointer", "next_read_command"):
                if msg.get(key):
                    ids.add(str(msg[key]))
    archive_dir = store.root / "l2" / "archive"
    if archive_dir.is_dir():
        for item in archive_dir.glob("window-*.json"):
            archive_ids.add(item.stem)
            archive_paths.add(f"l2/archive/{item.name}")
    evidence_dir = store.root / "l2" / "sources" / "evidence"
    if evidence_dir.is_dir():
        for item in evidence_dir.glob("ev-*.json"):
            ids.add(item.stem)
            ids.add(f"l2/sources/evidence/{item.name}")
    return {
        "ids": ids,
        "files": files,
        "archive_ids": archive_ids,
        "archive_paths": archive_paths,
        "work_root": None,
        "store_root": store.root,
    }


def _evidence_ref_valid(ref: str, index: dict[str, Any]) -> bool:
    text = (ref or "").strip()
    if not text:
        return False
    if text in index["ids"] or text in index["archive_ids"] or text in index["archive_paths"]:
        return True
    base, sep, rest = text.partition("#")
    base = base.strip()
    if base in index["ids"] or base in index["archive_ids"] or base in index["archive_paths"]:
        return True
    if sep and base:
        line_text = rest.strip()
        line_digits = line_text[1:] if line_text[:1] in {"L", "l"} else line_text
        if line_digits.isdigit() and int(line_digits) >= 1:
            if base in index["files"] or _path_readable(base, index.get("work_root"), index.get("store_root")):
                return True
    return False


def _fit_compact_briefing(briefing: dict[str, Any], max_tokens: int) -> tuple[str, int]:
    def render_and_estimate() -> tuple[str, int]:
        md_text = render_briefing(briefing)
        return md_text, estimate_tokens(md_text)

    md, est = render_and_estimate()
    if est <= max_tokens:
        briefing["est_tokens"] = max(1, est)
        return md, briefing["est_tokens"]
    while est > max_tokens and briefing.get("dead_ends"):
        briefing["dead_ends"].pop()
        md, est = render_and_estimate()
    while est > max_tokens and len(briefing.get("archive_refs") or []) > 1:
        briefing["archive_refs"].pop()
        md, est = render_and_estimate()
    while est > max_tokens and briefing.get("archive_refs"):
        briefing["archive_refs"].pop()
        md, est = render_and_estimate()
    if est > max_tokens:
        raise CompactValidationError(f"briefing est_tokens {est} exceeds {max_tokens} after allowed truncation")
    briefing["est_tokens"] = max(1, est)
    return md, briefing["est_tokens"]


def _build_llm_briefing(
    payload: dict[str, Any],
    *,
    brief: dict[str, Any],
    state: dict[str, Any],
    previous_briefing: dict[str, Any] | None,
    active_checkpoint: dict[str, Any] | None,
    checkpoints: list[dict[str, Any]],
    paths: Any,
    pitfalls: Any,
    store: RunStore,
    version: int,
    archive_id: str,
    archive_rel: str,
    archive_refs_existing: list[dict[str, Any]],
    step: int,
    now: str,
    max_tokens: int,
    work_root: Path | None,
) -> tuple[dict[str, Any], str, list[dict[str, str]], list[str]]:
    objective = payload.get("objective")
    if not isinstance(objective, str) or not objective.strip():
        raise CompactValidationError("objective must be a non-empty string")
    current_status = _clean(payload.get("current_status"))
    if not current_status:
        raise CompactValidationError("current_status must be non-empty")
    current_status = _truncate(current_status, 150)
    next_actions = _normalize_next_actions(payload.get("next_actions"))

    if "confirmed_decisions" in payload:
        extra_confirmed = _normalize_str_items(payload.get("confirmed_decisions"))
    else:
        extra_confirmed = None
    extra_deprecated = _normalize_deprecated(payload.get("deprecated_directions"), step=step) if "deprecated_directions" in payload else None

    if "established_facts" in payload:
        established = _normalize_established_facts(payload.get("established_facts"))
    else:
        established = copy.deepcopy((previous_briefing or {}).get("established_facts", []) or [])
    if "unverified_guesses" in payload:
        guesses = _normalize_guesses(payload.get("unverified_guesses"))
    else:
        guesses = copy.deepcopy((previous_briefing or {}).get("unverified_guesses", []) or [])
    if "changes_applied" in payload:
        changes = _normalize_changes(payload.get("changes_applied"))
    else:
        changes = copy.deepcopy((previous_briefing or {}).get("changes_applied", []) or [])
    if "dead_ends" in payload:
        dead_ends = _normalize_dead_ends(payload.get("dead_ends"))
    else:
        dead_ends = copy.deepcopy((previous_briefing or {}).get("dead_ends", []) or [])
    if "archive_refs" in payload:
        archive_refs = _normalize_archive_refs(payload.get("archive_refs"))
    else:
        archive_refs = copy.deepcopy((previous_briefing or {}).get("archive_refs", []) or [])
    if "truncated_retrieval" in payload:
        truncated = _normalize_truncated(payload.get("truncated_retrieval"))
    else:
        truncated = copy.deepcopy((previous_briefing or {}).get("truncated_retrieval", []) or [])

    extensions: dict[str, Any] = {
        "established_facts": established,
        "unverified_guesses": guesses,
        "changes_applied": changes,
        "dead_ends": dead_ends,
        "archive_refs": archive_refs,
        "truncated_retrieval": truncated,
        "degraded": False,
    }

    # Build the base via 03-briefing so objective/acceptance/constraints/deprecated remain authoritative.
    base = build_briefing(
        brief=brief,
        state=state,
        checkpoint=active_checkpoint,
        previous_briefing=previous_briefing,
        paths=paths,
        pitfalls=pitfalls,
        extra_confirmed_decisions=extra_confirmed,
        extra_deprecated=extra_deprecated,
        extensions=extensions,
        version=version,
        max_tokens=100000,
        run_id=store.run_id,
        created_at=now,
    )
    base["source_checkpoint_id"] = state.get("active_checkpoint_id")

    warnings: list[str] = []
    # Ensure current archive is referenced first.
    if not any(
        (item.get("archive_id") == archive_id) or (item.get("path") == archive_rel)
        for item in archive_refs
        if isinstance(item, dict)
    ):
        archive_refs.insert(
            0,
            {
                "archive_id": archive_id,
                "path": archive_rel,
                "note": f"被压缩窗口归档（stretch {int((store.read_json('window/current.json', default={}) or {}).get('stretch_index', 0) or 0)}）",
            },
        )
    for item in archive_refs_existing:
        if not any(
            (item.get("archive_id") and item.get("archive_id") == existing.get("archive_id"))
            or (item.get("path") and item.get("path") == existing.get("path"))
            for existing in archive_refs
            if isinstance(existing, dict)
        ):
            archive_refs.append(item)

    pointers = _normalize_pointers(
        payload.get("pointers"),
        base.get("pointers", {}),
        work_root=work_root,
        store_root=store.root,
        archive_refs=archive_refs,
        warnings=warnings,
    )
    if any("pointers.files" in item for item in warnings):
        _emit_warnings = [item for item in warnings if "pointers.files" in item]
        warnings = _emit_warnings

    # Auto-merge truncated-retrieval pointers from checkpoints.
    for ckpt in checkpoints:
        last_result = ckpt.get("last_result") if isinstance(ckpt, dict) else None
        if not isinstance(last_result, dict):
            continue
        spill = last_result.get("spill_pointer")
        command = last_result.get("next_read_command")
        if isinstance(spill, str) and spill and isinstance(command, str) and command:
            if not any(
                item.get("spill_pointer") == spill and item.get("next_read_command") == command
                for item in truncated
                if isinstance(item, dict)
            ):
                truncated.append({"spill_pointer": spill, "next_read_command": command})
    truncated = truncated[:MAX_EXTENSION_ITEMS]

    index = _build_evidence_index(
        brief=brief,
        previous_briefing=previous_briefing,
        checkpoints=checkpoints,
        old_window=store.read_json("window/current.json", default={}) or {},
        store=store,
        archive_refs=archive_refs,
        pointers_files=pointers.get("files", []),
        archive_id=archive_id,
        archive_rel=archive_rel,
    )
    index["work_root"] = work_root

    kept_facts: list[dict[str, Any]] = []
    demotions: list[dict[str, str]] = []
    for fact in established:
        if not isinstance(fact, dict):
            continue
        ref = str(fact.get("evidence_ref", ""))
        if _evidence_ref_valid(ref, index):
            kept_facts.append(fact)
        else:
            guess_text = fact.get("fact", "")
            demoted = {
                "guess": _truncate(f"{guess_text}（原证据: {ref}）" if ref else guess_text, 240),
                "why_unverified": _truncate(f"evidence_ref 无法解析: {ref or '空'}", 160),
                "check_how": "回读归档/回执或重新执行验证后再确认此事实",
            }
            guesses.append(demoted)
            demotions.append({"fact": str(fact.get("fact", ""))[:120], "evidence_ref": ref[:120]})
    established = kept_facts
    guesses = guesses[:MAX_LIST_ITEMS]

    base["current_status"] = current_status
    base["next_actions"] = next_actions
    base["pointers"] = pointers
    base["source_checkpoint_id"] = state.get("active_checkpoint_id")
    base["established_facts"] = established
    base["unverified_guesses"] = guesses
    base["changes_applied"] = changes
    base["dead_ends"] = dead_ends
    base["archive_refs"] = archive_refs
    base["truncated_retrieval"] = truncated
    base["degraded"] = False

    md, est = _fit_compact_briefing(base, max_tokens)
    base["est_tokens"] = est

    validation_state = dict(state)
    validation_state["briefing_version"] = version
    try:
        validate_briefing(base, state=validation_state)
    except BriefingError as exc:
        raise CompactValidationError(str(exc)) from exc
    return base, md, demotions, warnings


def _build_degraded_briefing(
    *,
    brief: dict[str, Any],
    state: dict[str, Any],
    previous_briefing: dict[str, Any] | None,
    active_checkpoint: dict[str, Any] | None,
    latest_checkpoint: dict[str, Any] | None,
    paths: Any,
    pitfalls: Any,
    store: RunStore,
    version: int,
    now: str,
    max_tokens: int,
) -> tuple[dict[str, Any], str]:
    checkpoint = active_checkpoint or latest_checkpoint
    extensions = {key: [] for key in EXTENSION_LIST_KEYS}
    extensions["degraded"] = True
    try:
        briefing = build_briefing(
            brief=brief,
            state=state,
            checkpoint=checkpoint,
            previous_briefing=previous_briefing,
            paths=paths,
            pitfalls=pitfalls,
            extensions=extensions,
            version=version,
            max_tokens=max_tokens,
            run_id=store.run_id,
            created_at=now,
        )
    except BriefingError as exc:
        raise CompactError(f"degraded briefing build failed: {exc}") from exc
    briefing["degraded"] = True
    briefing["source_checkpoint_id"] = state.get("active_checkpoint_id")
    md = render_briefing(briefing)
    est = estimate_tokens(md)
    briefing["est_tokens"] = max(1, est)
    validation_state = dict(state)
    validation_state["briefing_version"] = version
    try:
        validate_briefing(briefing, state=validation_state)
    except BriefingError as exc:
        raise CompactError(f"degraded briefing invalid: {exc}") from exc
    return briefing, md


def _archive_window(
    store: RunStore,
    old_window: dict[str, Any],
    *,
    archive_index: int,
    archive_id: str,
    archive_rel: str,
    step: int,
    now: str,
) -> str:
    target = store.path(archive_rel)
    if target.exists():
        return archive_rel
    payload = _strip_reasoning(copy.deepcopy(old_window))
    payload["archived_at"] = now
    payload["archive_id"] = archive_id
    payload["archive_ref"] = archive_rel
    try:
        est = int(old_window.get("est_input_tokens") or 0)
    except (TypeError, ValueError):
        est = 0
    if est <= 0:
        est = estimate_window_tokens(old_window.get("messages", []))
    payload["est_tokens"] = est
    try:
        start_step = int(old_window.get("last_compacted_step") or 0)
    except (TypeError, ValueError):
        start_step = 0
    payload["step_range"] = [start_step, int(step)]
    store.write_json(archive_rel, payload)
    return archive_rel


def _derive_llm_refs(tracer: Any, step: int, req: LLMRequest, resp: Any) -> list[str]:
    log_llm = getattr(tracer, "log_llm", None)
    if not callable(log_llm):
        return []
    try:
        logged = log_llm(step, req, resp, purpose="compact", state="compact", log_raw=False)
    except TypeError:
        logged = log_llm(step, req, resp, purpose="compact", state="compact")
    except Exception:
        return []
    return [str(item) for item in logged] if isinstance(logged, list) else []


def run_compact(
    state: dict[str, Any],
    ctx: CompactContext,
    *,
    llm: Any = None,
    reason: str | None = None,
    now: str | None = None,
) -> Transition:
    store = ctx.store
    config = ctx.config or Config()
    tracer = ctx.tracer
    llm_client = llm if llm is not None else ctx.llm
    work_root = _resolve_work_root(ctx)
    step = int(state.get("step", 0) or 0)
    timestamp = now or now_iso()

    brief, previous_briefing, old_window, checkpoints, paths, pitfalls = _load_inputs(store, state)
    active_id = state.get("active_checkpoint_id")
    active_checkpoint: dict[str, Any] | None = None
    if isinstance(active_id, str) and active_id:
        try:
            active_checkpoint = get_checkpoint(store, active_id).to_dict()
        except (CheckpointNotFound, CheckpointError, Exception) as exc:
            raise CompactError(f"active checkpoint not available: {active_id}") from exc
    latest_checkpoint = checkpoints[-1] if checkpoints else None

    old_stretch = int(old_window.get("stretch_index", 0) or 0)
    archive_index = old_stretch + 1
    archive_id = f"window-{archive_index:04d}"
    archive_rel = f"l2/archive/window-{archive_index:04d}.json"
    version = int((previous_briefing or {}).get("version") or state.get("briefing_version") or 0) + 1
    max_briefing_tokens = int(config.compact_max_briefing_tokens)

    last_compacted_step = old_window.get("last_compacted_step", (state.get("window") or {}).get("last_compacted_step") if isinstance(state.get("window"), dict) else None)
    stretch_checkpoints = _stretch_checkpoints(checkpoints, last_compacted_step)
    archive_refs_existing = [item for item in _current_archive_refs(store, previous_briefing)]
    # Existing archive refs are paths/ids; only turn prior archive_refs entries into dicts for merge.
    existing_archive_dicts: list[dict[str, Any]] = []
    if previous_briefing:
        for item in previous_briefing.get("archive_refs", []) or []:
            if isinstance(item, dict):
                existing_archive_dicts.append(dict(item))
    spilled = _spilled_index(store)
    flags_for_prompt = {
        "requirements_changed": bool((state.get("flags") or {}).get("requirements_changed")) if isinstance(state.get("flags"), dict) else False,
        "phase": state.get("phase"),
    }
    base_messages = build_compact_prompt(
        brief=brief,
        previous_briefing=previous_briefing,
        checkpoints=stretch_checkpoints,
        old_window=old_window,
        archive_id=archive_id,
        archive_rel=archive_rel,
        archive_refs=archive_refs_existing,
        spilled_index=spilled,
        flags=flags_for_prompt,
    )

    briefing: dict[str, Any] | None = None
    briefing_md: str | None = None
    demotions: list[dict[str, str]] = []
    warnings: list[str] = []
    attempts = 0
    errors: list[str] = []
    degraded_reason = ""

    if llm_client is not None:
        messages = list(base_messages)
        for attempt in (1, 2):
            is_retry = attempt == 2
            req = LLMRequest(
                messages=list(messages),
                purpose="compact",
                thinking=is_retry,
                reasoning_effort="medium" if is_retry else None,
                reasoning_budget_tokens=COMPACT_RETRY_BUDGET_TOKENS if is_retry else None,
                temperature=COMPACT_TEMPERATURE,
                max_tokens=COMPACT_RETRY_MAX_TOKENS if is_retry else COMPACT_FIRST_MAX_TOKENS,
            )
            try:
                resp = llm_client.complete(req)
            except LLMError as exc:
                log_error = getattr(tracer, "log_llm_error", None)
                if callable(log_error):
                    try:
                        log_error(step, req, exc, purpose="compact", state="compact")
                    except Exception:
                        pass
                degraded_reason = f"llm_{exc.kind}"
                break
            except Exception as exc:
                degraded_reason = f"llm_error:{type(exc).__name__}"
                break
            attempts += 1
            if tracer is not None:
                _derive_llm_refs(tracer, step, req, resp)
            try:
                payload = parse_compact_json(resp.text or "")
                briefing, briefing_md, demotions, warnings = _build_llm_briefing(
                    payload,
                    brief=brief,
                    state=state,
                    previous_briefing=previous_briefing,
                    active_checkpoint=active_checkpoint,
                    checkpoints=stretch_checkpoints,
                    paths=paths,
                    pitfalls=pitfalls,
                    store=store,
                    version=version,
                    archive_id=archive_id,
                    archive_rel=archive_rel,
                    archive_refs_existing=existing_archive_dicts,
                    step=step,
                    now=timestamp,
                    max_tokens=max_briefing_tokens,
                    work_root=work_root,
                )
                break
            except (CompactValidationError, BriefingError, ValueError, TypeError) as exc:
                errors.append(_truncate(str(exc), 200))
                if attempt == 1:
                    _emit(
                        tracer,
                        "compact_retry",
                        step=step,
                        state_from="compact",
                        state_to=None,
                        data={
                            "attempt": 2,
                            "reason": errors[-1][:180],
                            "thinking": True,
                            "reasoning_budget_tokens": COMPACT_RETRY_BUDGET_TOKENS,
                        },
                    )
                    repair = (
                        f"上一次输出无效：{errors[-1][:180]}。"
                        "请只输出一个合法 JSON 对象，补齐必填字段（objective/current_status/next_actions/pointers.how_to_check_env/pointers.how_to_verify），"
                        "不要加围栏或解释。"
                    )
                    messages = list(base_messages) + [
                        ChatMessage(role="assistant", content=(resp.text or "")[:3000]),
                        ChatMessage(role="user", content=repair),
                    ]
                    continue
                degraded_reason = "validation_failed"
    else:
        degraded_reason = "llm_unavailable"

    degraded = False
    if briefing is None or briefing_md is None:
        degraded = True
        briefing, briefing_md = _build_degraded_briefing(
            brief=brief,
            state=state,
            previous_briefing=previous_briefing,
            active_checkpoint=active_checkpoint,
            latest_checkpoint=latest_checkpoint,
            paths=paths,
            pitfalls=pitfalls,
            store=store,
            version=version,
            now=timestamp,
            max_tokens=max_briefing_tokens,
        )
        demotions = []
        warnings = []

    archive_rel_written = _archive_window(
        store,
        old_window,
        archive_index=archive_index,
        archive_id=archive_id,
        archive_rel=archive_rel,
        step=step,
        now=timestamp,
    )
    write_briefing(store, briefing, briefing_md)
    new_window = assemble_window(
        run_id=store.run_id,
        briefing=briefing,
        briefing_md=briefing_md,
        stretch_index=old_stretch + 1,
        last_compacted_step=step,
        config=config,
    )
    if state.get("phase") is not None:
        new_window["last_compacted_phase"] = state.get("phase")
    write_window(store, new_window)

    refs = [archive_rel_written, "l1/briefing.json", "l1/briefing.md", "window/current.json"]
    state_patch = {
        "briefing_version": int(briefing["version"]),
        "window": {
            "stretch_index": int(new_window["stretch_index"]),
            "est_input_tokens": int(new_window["est_input_tokens"]),
            "max_input_tokens": int(new_window["max_input_tokens"]),
            "last_compacted_step": new_window.get("last_compacted_step"),
        },
        "flags": {"needs_compact": False, "requirements_changed": False},
    }
    if state.get("phase") is not None:
        state_patch["window"]["last_compacted_phase"] = state.get("phase")

    resolved_reason = reason
    if not resolved_reason:
        needed, computed = should_compact(state, brief, config=config, window=old_window, store=store)
        resolved_reason = computed if needed else "manual"

    if demotions:
        _emit(
            tracer,
            "compact_evidence_demoted",
            step=step,
            state_from="compact",
            state_to=None,
            data={
                "count": len(demotions),
                "refs": [item["evidence_ref"][:80] for item in demotions[:3]],
            },
        )
    if warnings:
        _emit(
            tracer,
            "compact_warning",
            step=step,
            state_from="compact",
            state_to=None,
            data={"count": len(warnings), "warnings": [item[:120] for item in warnings[:2]]},
        )
    tokens_before = 0
    try:
        tokens_before = int(old_window.get("est_input_tokens") or 0)
    except (TypeError, ValueError):
        tokens_before = 0
    if tokens_before <= 0:
        tokens_before = estimate_window_tokens(old_window.get("messages", []))
    tokens_after = int(new_window["est_input_tokens"])
    if degraded:
        _emit(
            tracer,
            "compact_degraded",
            step=step,
            state_from="compact",
            state_to=None,
            data={"reason": degraded_reason[:120], "attempts": attempts, "briefing_version": version},
        )
    _emit(
        tracer,
        "compact",
        step=step,
        state_from="compact",
        state_to="router",
        refs=refs,
        window_tokens=tokens_after,
        data={
            "reason": resolved_reason[:80],
            "tokens_before": tokens_before,
            "tokens_after": tokens_after,
            "archive_ref": archive_rel_written,
            "briefing_version": int(briefing["version"]),
            "degraded": degraded,
            "attempts": attempts,
            "evidence_demoted": len(demotions),
        },
    )
    return Transition(to="router", state_patch=state_patch, refs=refs, event="compact")
