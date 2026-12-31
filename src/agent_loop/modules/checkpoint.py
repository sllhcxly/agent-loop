"""Checkpoint creation, lookup, rollback targets, pruning and compact triggers."""

from __future__ import annotations

import re
from dataclasses import asdict, dataclass, field
from typing import Any

from ..config import Config
from ..errors import StoreError
from ..store.run_store import RunStore
from ..store.trace import Tracer, now_iso
from .contracts import Transition

SCHEMA_VERSION = "0.1"
_CKPT_ID_RE = re.compile(r"^ckpt-(\d{4,})$")


class CheckpointError(Exception):
    """Base error for checkpoint failures."""


class CheckpointNotFound(CheckpointError):
    """Requested checkpoint file does not exist or id is invalid."""


@dataclass
class Checkpoint:
    checkpoint_id: str
    step: int
    created_at: str
    current_step: str
    last_result: dict[str, Any] = field(default_factory=dict)
    next_steps: list[str] = field(default_factory=list)
    open_questions: list[str] = field(default_factory=list)
    pointers: dict[str, Any] = field(default_factory=dict)
    briefing_version: int = 0
    env_snapshot_pointer: str | None = None
    schema_version: str = SCHEMA_VERSION

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "Checkpoint":
        known = {key: data.get(key) for key in cls.__dataclass_fields__ if key in data}
        if "pointers" in known and not isinstance(known["pointers"], dict):
            known["pointers"] = {}
        for key in ("next_steps", "open_questions"):
            if key in known and not isinstance(known[key], list):
                known[key] = []
        return cls(**known)

    def __getitem__(self, key: str) -> Any:
        return getattr(self, key)


@dataclass
class CheckpointContext:
    store: RunStore
    tracer: Tracer | None = None
    config: Config | None = None


def _get(obj: Any, key: str, default: Any = None) -> Any:
    if obj is None:
        return default
    if isinstance(obj, dict):
        return obj.get(key, default)
    return getattr(obj, key, default)


def _clean(text: Any) -> str:
    if text is None:
        return ""
    return re.sub(r"\s+", " ", str(text)).strip()


def _truncate(text: Any, limit: int) -> str:
    cleaned = _clean(text)
    if limit <= 0:
        return ""
    if len(cleaned) <= limit:
        return cleaned
    if limit == 1:
        return cleaned[:1]
    return cleaned[: limit - 1].rstrip() + "…"


def _resolve_store(obj: Any = None, *, store: Any = None, ctx: Any = None) -> RunStore:
    if ctx is not None and getattr(ctx, "store", None) is not None:
        return ctx.store
    if store is not None:
        return store
    if isinstance(obj, CheckpointContext):
        return obj.store
    if isinstance(obj, RunStore):
        return obj
    candidate = getattr(obj, "store", None)
    if isinstance(candidate, RunStore):
        return candidate
    raise CheckpointError("a RunStore (or CheckpointContext) is required")


def _resolve_tracer(obj: Any = None, *, tracer: Any = None, ctx: Any = None) -> Any:
    if tracer is not None:
        return tracer
    if ctx is not None and getattr(ctx, "tracer", None) is not None:
        return ctx.tracer
    if isinstance(obj, CheckpointContext):
        return obj.tracer
    return None


def _resolve_config(obj: Any = None, *, config: Any = None, ctx: Any = None) -> Config:
    if config is not None:
        return config
    if ctx is not None and getattr(ctx, "config", None) is not None:
        return ctx.config
    if isinstance(obj, CheckpointContext) and obj.config is not None:
        return obj.config
    return Config()


def _checkpoint_rel(checkpoint_id: str) -> str:
    if not isinstance(checkpoint_id, str) or not _CKPT_ID_RE.match(checkpoint_id):
        raise CheckpointError(f"invalid checkpoint_id: {checkpoint_id!r}")
    return f"l1/checkpoints/{checkpoint_id}.json"


def _validate_checkpoint_id(checkpoint_id: str) -> str:
    if not isinstance(checkpoint_id, str) or not _CKPT_ID_RE.match(checkpoint_id):
        raise CheckpointError(f"invalid checkpoint_id: {checkpoint_id!r}")
    return checkpoint_id


def _normalize_next_steps(value: Any) -> list[str]:
    items: list[Any]
    if isinstance(value, str):
        items = [value]
    elif isinstance(value, list):
        items = value
    else:
        items = []
    result: list[str] = []
    for item in items:
        if isinstance(item, dict):
            text = item.get("text") or item.get("step") or item.get("description")
        else:
            text = item
        cleaned = _truncate(text, 120)
        if cleaned and cleaned not in result:
            result.append(cleaned)
        if len(result) >= 3:
            break
    if not result:
        result = ["继续按照 Briefing 的下一步推进，并核对验收标准"]
    return result


def _normalize_questions(value: Any) -> list[str]:
    if isinstance(value, str):
        items = [value]
    elif isinstance(value, list):
        items = value
    else:
        items = []
    result: list[str] = []
    for item in items:
        if isinstance(item, dict):
            text = item.get("text") or item.get("question")
        else:
            text = item
        cleaned = _truncate(text, 160)
        if cleaned and cleaned not in result:
            result.append(cleaned)
        if len(result) >= 5:
            break
    return result


def _as_list(value: Any) -> list[Any]:
    if value is None:
        return []
    if isinstance(value, (list, tuple)):
        return list(value)
    return [value]


def _build_pointers(
    *,
    receipt: Any,
    verify: Any,
    decision: Any,
    store: RunStore,
    explicit: dict[str, Any] | None,
    evidence: list[Any] | None,
    archive: list[Any] | None,
    files: list[Any] | None,
) -> dict[str, Any]:
    action_id = _clean(_get(receipt, "action_id", ""))
    spill = _get(receipt, "spill_pointer")
    pointers: dict[str, Any] = {
        "receipt": f"l2/sources/actions/{action_id}.json" if action_id else None,
        "spill": spill if isinstance(spill, str) and spill else None,
        "evidence": [str(item) for item in _as_list(evidence) if clean_ptr(item)],
        "archive": [str(item) for item in _as_list(archive) if clean_ptr(item)],
        "files": [str(item) for item in _as_list(files) if clean_ptr(item)],
    }
    criterion = _get(decision, "success_criterion") if decision is not None else None
    if isinstance(criterion, dict) and criterion.get("type") == "file_exists":
        path = criterion.get("path")
        if isinstance(path, str) and path.strip() and path.strip() not in pointers["files"]:
            pointers["files"].append(path.strip())
    if isinstance(explicit, dict):
        for key, value in explicit.items():
            if key in {"evidence", "archive", "files"}:
                pointers[key] = [str(item) for item in _as_list(value) if clean_ptr(item)]
            else:
                pointers[key] = value
    return pointers


def clean_ptr(value: Any) -> bool:
    return isinstance(value, str) and bool(value.strip())


def write_checkpoint(
    state: dict[str, Any],
    receipt: Any,
    verify: Any,
    decision: Any = None,
    *,
    store: Any = None,
    ctx: Any = None,
    step: int | None = None,
    current_step: str | None = None,
    next_steps: list[Any] | None = None,
    open_questions: list[Any] | None = None,
    pointers: dict[str, Any] | None = None,
    evidence: list[Any] | None = None,
    archive: list[Any] | None = None,
    files: list[Any] | None = None,
    env_snapshot_pointer: str | None = None,
    now: str | None = None,
) -> Checkpoint:
    resolved_store = _resolve_store(store=store, ctx=ctx)
    passed = _get(verify, "passed", False)
    if passed is not True:
        raise CheckpointError("cannot write checkpoint for a failed verify result")

    new_step = int(step) if step is not None else int(state.get("step", 0) or 0) + 1
    if new_step < 0:
        raise CheckpointError("checkpoint step must be >= 0")
    checkpoint_id = f"ckpt-{new_step:04d}"
    created_at = now or now_iso()

    action_id = _clean(_get(receipt, "action_id", ""))
    verify_id = _clean(_get(verify, "verify_id", ""))
    tool = _clean(_get(receipt, "tool", ""))
    observed = _truncate(_get(verify, "observed", ""), 200)
    last_result: dict[str, Any] = {
        "action_id": action_id,
        "verify_id": verify_id,
        "tool": tool,
        "passed": bool(passed),
        "observed_excerpt": observed,
    }
    spill = _get(receipt, "spill_pointer")
    if isinstance(spill, str) and spill:
        last_result["spill_pointer"] = spill
    next_read = _get(receipt, "next_read_command")
    if isinstance(next_read, str) and next_read:
        last_result["next_read_command"] = next_read

    if current_step is None:
        current_step = _get(decision, "current_step")
    if not _clean(current_step):
        if tool:
            current_step = f"已完成 {tool}：{observed or verify_id}"
        else:
            current_step = f"已完成动作 {action_id or 'unknown'} 并通过验证 {verify_id or 'unknown'}"
    current_step_text = _truncate(current_step, 200)

    if next_steps is None:
        raw_steps = _get(decision, "next_steps")
        if raw_steps is None:
            action_kind = ""
            action = _get(decision, "action")
            if isinstance(action, dict):
                action_kind = str(action.get("kind", ""))
            if action_kind == "final":
                raw_steps = ["输出最终答复并结束任务"]
            elif _clean(_get(decision, "rationale", "")):
                raw_steps = [f"按决策继续推进 {new_step + 1}（{_clean(_get(decision, 'rationale', ''))[:80]}）"]
            else:
                raw_steps = [f"基于验证 {verify_id or 'verify'} 的结果继续推进下一步"]
        next_steps_value = _normalize_next_steps(raw_steps)
    else:
        next_steps_value = _normalize_next_steps(next_steps)

    if open_questions is None:
        raw_questions = _get(decision, "open_questions")
    else:
        raw_questions = open_questions
    questions_value = _normalize_questions(raw_questions)

    pointers_value = _build_pointers(
        receipt=receipt,
        verify=verify,
        decision=decision,
        store=resolved_store,
        explicit=pointers,
        evidence=evidence,
        archive=archive,
        files=files,
    )

    try:
        briefing_version = int(state.get("briefing_version") or 0)
    except (TypeError, ValueError):
        briefing_version = 0

    checkpoint = Checkpoint(
        checkpoint_id=checkpoint_id,
        step=new_step,
        created_at=created_at,
        current_step=current_step_text,
        last_result=last_result,
        next_steps=next_steps_value,
        open_questions=questions_value,
        pointers=pointers_value,
        briefing_version=briefing_version,
        env_snapshot_pointer=env_snapshot_pointer,
        schema_version=SCHEMA_VERSION,
    )
    resolved_store.write_json(_checkpoint_rel(checkpoint_id), checkpoint.to_dict())
    return checkpoint


def list_checkpoints(store_or_ctx: Any = None, *, store: Any = None, ctx: Any = None) -> list[str]:
    resolved_store = _resolve_store(store_or_ctx, store=store, ctx=ctx)
    directory = resolved_store.path("l1/checkpoints")
    if not directory.is_dir():
        return []
    found: list[tuple[int, str]] = []
    for item in directory.iterdir():
        if not item.is_file():
            continue
        match = _CKPT_ID_RE.match(item.stem)
        if match and item.suffix == ".json":
            found.append((int(match.group(1)), item.stem))
    found.sort(key=lambda pair: (pair[0], pair[1]))
    return [name for _, name in found]


list_ids = list_checkpoints


def get(store_or_ctx: Any, checkpoint_id: str, *, store: Any = None, ctx: Any = None) -> Checkpoint:
    resolved_store = _resolve_store(store_or_ctx, store=store, ctx=ctx)
    cp_id = _validate_checkpoint_id(checkpoint_id)
    rel = _checkpoint_rel(cp_id)
    try:
        data = resolved_store.read_json(rel)
    except StoreError as exc:
        raise CheckpointNotFound(f"checkpoint not found: {cp_id}") from exc
    if not isinstance(data, dict):
        raise CheckpointError(f"checkpoint is not an object: {cp_id}")
    return Checkpoint.from_dict(data)


def latest(store_or_ctx: Any, *, store: Any = None, ctx: Any = None) -> Checkpoint | None:
    ids = list_checkpoints(store_or_ctx, store=store, ctx=ctx)
    if not ids:
        return None
    return get(store_or_ctx, ids[-1], store=store, ctx=ctx)


def load_all(store_or_ctx: Any, *, store: Any = None, ctx: Any = None) -> list[Checkpoint]:
    resolved_store = _resolve_store(store_or_ctx, store=store, ctx=ctx)
    result: list[Checkpoint] = []
    for cp_id in list_checkpoints(resolved_store):
        result.append(get(resolved_store, cp_id))
    return result


def rollback_target(
    state: dict[str, Any] | None = None,
    checkpoint_id: str | None = None,
    *,
    store: Any = None,
    ctx: Any = None,
) -> Checkpoint | None:
    resolved_store = _resolve_store(state, store=store, ctx=ctx)
    ids = list_checkpoints(resolved_store)
    if not ids:
        return None
    if checkpoint_id is not None:
        try:
            cp_id = _validate_checkpoint_id(checkpoint_id)
        except CheckpointError:
            return None
        if cp_id not in ids:
            return None
        return get(resolved_store, cp_id)
    active = state.get("active_checkpoint_id") if isinstance(state, dict) else None
    if active not in ids:
        active = ids[-1]
    index = ids.index(active)
    if index <= 0:
        return None
    return get(resolved_store, ids[index - 1])


def archive_dir(store: RunStore) -> str:
    return "l2/archive/checkpoints"


def prune(
    state_or_store: Any = None,
    keep: int | None = None,
    *,
    store: Any = None,
    ctx: Any = None,
    config: Any = None,
    tracer: Any = None,
) -> list[str]:
    resolved_store = _resolve_store(state_or_store, store=store, ctx=ctx)
    resolved_config = _resolve_config(state_or_store, config=config, ctx=ctx)
    resolved_tracer = _resolve_tracer(state_or_store, tracer=tracer, ctx=ctx)
    keep_n = int(keep) if keep is not None else int(resolved_config.checkpoints_keep)
    if keep_n < 1:
        raise CheckpointError("keep must be >= 1")
    ids = list_checkpoints(resolved_store)
    if len(ids) <= keep_n:
        return []
    to_prune = ids[:-keep_n]
    pruned: list[str] = []
    for cp_id in to_prune:
        source_rel = _checkpoint_rel(cp_id)
        source = resolved_store.path(source_rel)
        if not source.exists():
            continue
        target_rel = f"{archive_dir(resolved_store)}/{cp_id}.json"
        target = resolved_store.path(target_rel)
        if not target.exists():
            try:
                data = resolved_store.read_json(source_rel)
            except StoreError:
                continue
            resolved_store.write_json(target_rel, data)
        try:
            source.unlink()
        except OSError:
            continue
        pruned.append(cp_id)
        if resolved_tracer is not None:
            _emit(
                resolved_tracer,
                "checkpoint_pruned",
                step=int((state_or_store or {}).get("step", 0) or 0) if isinstance(state_or_store, dict) else 0,
                refs=[target_rel],
                data={"checkpoint_id": cp_id, "archive": target_rel, "keep": keep_n},
            )
    return pruned


def _emit(tracer: Any, event: str, *, step: int = 0, state_from: str | None = None, state_to: str | None = None, refs: list[str] | None = None, data: dict[str, Any] | None = None) -> None:
    emit = getattr(tracer, "emit", None)
    if not callable(emit):
        return
    try:
        emit(event, step=step, state_from=state_from, state_to=state_to, refs=refs or [], data=data)
    except Exception:
        pass


def _window_for_state(state: dict[str, Any], store: RunStore | None = None) -> dict[str, Any]:
    window: dict[str, Any] = {}
    raw_window = state.get("window")
    if isinstance(raw_window, dict):
        window.update(raw_window)
    if store is not None:
        try:
            file_window = store.read_json("window/current.json", default=None)
        except Exception:
            file_window = None
        if isinstance(file_window, dict):
            for key in (
                "stretch_index",
                "est_input_tokens",
                "max_input_tokens",
                "compact_threshold_tokens",
                "last_compacted_step",
                "last_compacted_phase",
            ):
                if window.get(key) is None and file_window.get(key) is not None:
                    window[key] = file_window.get(key)
    return window


def should_compact(
    state: dict[str, Any],
    brief: dict[str, Any] | None = None,
    *,
    config: Config | None = None,
    window: dict[str, Any] | None = None,
    store: RunStore | None = None,
) -> tuple[bool, str]:
    cfg = config or Config()
    win = dict(window) if isinstance(window, dict) else _window_for_state(state, store)
    try:
        est = int(win.get("est_input_tokens", 0) or 0)
    except (TypeError, ValueError):
        est = 0
    try:
        max_input = int(win.get("max_input_tokens") or cfg.max_input_tokens)
    except (TypeError, ValueError):
        max_input = int(cfg.max_input_tokens)
    threshold = int(max_input * cfg.compact_ratio)
    flags = state.get("flags") if isinstance(state.get("flags"), dict) else {}

    if est >= max_input:
        return True, "hard_limit"
    if est >= threshold:
        return True, "token_threshold"
    if flags.get("needs_compact") is True:
        return True, "needs_compact"

    current_phase = state.get("phase")
    last_phase = win.get("last_compacted_phase", state.get("last_compacted_phase"))
    if isinstance(current_phase, str) and current_phase and last_phase is not None and current_phase != last_phase:
        return True, "phase_changed"

    try:
        step = int(state.get("step", 0) or 0)
    except (TypeError, ValueError):
        step = 0
    last_step_raw = win.get("last_compacted_step", state.get("last_compacted_step"))
    try:
        last_step = int(last_step_raw) if last_step_raw is not None else 0
    except (TypeError, ValueError):
        last_step = 0
    if step - last_step >= int(cfg.compact_max_steps_per_stretch):
        return True, "step_boundary"

    if flags.get("requirements_changed") is True:
        return True, "requirements_changed"

    return False, ""


def run_checkpoint(
    state: dict[str, Any],
    receipt: Any,
    verify: Any,
    decision: Any = None,
    ctx: Any = None,
    *,
    store: Any = None,
    tracer: Any = None,
    config: Any = None,
    brief: dict[str, Any] | None = None,
    current_step: str | None = None,
    next_steps: list[Any] | None = None,
    open_questions: list[Any] | None = None,
    pointers: dict[str, Any] | None = None,
    evidence: list[Any] | None = None,
    archive: list[Any] | None = None,
    files: list[Any] | None = None,
    env_snapshot_pointer: str | None = None,
    now: str | None = None,
    prune_keep: int | None = None,
) -> Transition:
    resolved_store = _resolve_store(store=store, ctx=ctx)
    resolved_tracer = _resolve_tracer(ctx, tracer=tracer, ctx=ctx)
    resolved_config = _resolve_config(ctx, config=config, ctx=ctx)

    old_step = int(state.get("step", 0) or 0)
    new_step = old_step + 1
    checkpoint = write_checkpoint(
        state,
        receipt,
        verify,
        decision,
        store=resolved_store,
        step=new_step,
        current_step=current_step,
        next_steps=next_steps,
        open_questions=open_questions,
        pointers=pointers,
        evidence=evidence,
        archive=archive,
        files=files,
        env_snapshot_pointer=env_snapshot_pointer,
        now=now,
    )
    prune(
        state,
        keep=prune_keep if prune_keep is not None else resolved_config.checkpoints_keep,
        store=resolved_store,
        config=resolved_config,
        tracer=resolved_tracer,
    )
    ckpt_rel = _checkpoint_rel(checkpoint.checkpoint_id)

    post_state = dict(state)
    post_state["step"] = new_step
    post_state["active_checkpoint_id"] = checkpoint.checkpoint_id
    flags_after = dict(state.get("flags")) if isinstance(state.get("flags"), dict) else {}
    flags_after.update({"fail_streak": 0, "last_failure_signature": None})

    decision_final = _get(decision, "final", False) is True
    compact_reason = ""
    if decision_final:
        next_state = "reflect"
        flags_after["needs_compact"] = False
    else:
        effective_window = _window_for_state(post_state, resolved_store)
        post_state["window"] = effective_window
        if brief is None:
            try:
                loaded = resolved_store.read_json("l1/brief.json", default=None)
            except Exception:
                loaded = None
            brief = loaded if isinstance(loaded, dict) else None
        needs_compact, compact_reason = should_compact(
            post_state,
            brief,
            config=resolved_config,
            window=effective_window,
        )
        if needs_compact:
            next_state = "compact"
            flags_after["needs_compact"] = True
        else:
            next_state = "router"

    state_patch: dict[str, Any] = {
        "step": new_step,
        "active_checkpoint_id": checkpoint.checkpoint_id,
        "flags": flags_after,
    }
    if resolved_tracer is not None:
        _emit(
            resolved_tracer,
            "checkpoint_written",
            step=new_step,
            state_from="checkpoint",
            state_to=next_state,
            refs=[ckpt_rel],
            data={
                "checkpoint_id": checkpoint.checkpoint_id,
                "step": new_step,
                "next_state": next_state,
                "compact_reason": compact_reason,
            },
        )
    return Transition(to=next_state, state_patch=state_patch, refs=[ckpt_rel], event="checkpoint_written")
