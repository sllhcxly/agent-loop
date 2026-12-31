"""State-machine driver: transitions, budgets, locking, pause/resume and trace."""

from __future__ import annotations

import copy
import os
import time
from dataclasses import dataclass, field
from enum import IntEnum
from pathlib import Path
from typing import Any, Callable, Mapping

from ..config import Config
from ..errors import AgentLoopError
from ..store.run_store import RunStore
from ..store.trace import Tracer, now_iso

SCHEMA_VERSION = "0.1"
USAGE_KEYS = ("llm_calls", "prompt_tokens", "completion_tokens", "reasoning_tokens", "elapsed_ms")

DEFAULT_MAX_TRANSITIONS = 40
DEFAULT_MAX_LLM_CALLS = 60
DEFAULT_MAX_WALL_SEC = 900.0

STATE_FIELDS = frozenset(
    {
        "schema_version",
        "run_id",
        "mode",
        "task_id",
        "task_source",
        "current_state",
        "step",
        "phase",
        "brief_version",
        "briefing_version",
        "active_checkpoint_id",
        "user_confirmed",
        "flags",
        "window",
        "usage",
        "updated_at",
        "created_at",
    }
)
PATCHABLE_FIELDS = STATE_FIELDS - {"schema_version", "run_id", "current_state", "created_at"}
FLAG_FIELDS = frozenset(
    {
        "needs_compact",
        "requirements_changed",
        "pause_requested",
        "fail_streak",
        "last_failure_signature",
        "fetch_count_this_step",
        "needs_fetch",
        "pending_hint",
        "last_error",
        "pause_reason",
        "pause_from_state",
        "user_answer",
        "pending_question",
    }
)
WINDOW_FIELDS = frozenset(
    {
        "stretch_index",
        "est_input_tokens",
        "max_input_tokens",
        "last_compacted_step",
        "last_compacted_phase",
        "compact_threshold_tokens",
    }
)

# Handler transitions. resume() uses RESUMABLE_STATES instead of the paused row.
_HANDLER_TRANSITIONS: dict[str, set[str]] = {
    "boot_intake": {"boot_clarify", "boot_confirm"},
    "boot_clarify": {"boot_clarify", "boot_confirm"},
    "boot_confirm": {"boot_confirm", "anchor", "boot_clarify"},
    "anchor": {"briefing"},
    "briefing": {"router"},
    "router": {"fastpath", "fetch", "think"},
    "fastpath": {"action", "think"},
    "fetch": {"think"},
    "think": {"action"},
    "action": {"verify"},
    "verify": {"checkpoint", "fail_loop"},
    "fail_loop": {"think", "checkpoint", "paused"},
    "checkpoint": {"compact", "reflect", "router"},
    "compact": {"router"},
    "reflect": {"done", "paused"},
    "done": set(),
    "paused": set(),
}
RESUMABLE_STATES = frozenset(_HANDLER_TRANSITIONS) - {"done", "paused"}
TRANSITIONS: dict[str, set[str]] = {
    state: set(targets) for state, targets in _HANDLER_TRANSITIONS.items()
}
TRANSITIONS["paused"] = set(RESUMABLE_STATES)


class MachineError(AgentLoopError):
    """Base error for orchestrator invariants."""


class StatePatchError(MachineError):
    """A state_patch touched unknown or protected fields."""


class BudgetExceeded(MachineError):
    """Driver budget (most commonly LLM calls) is exhausted."""

    def __init__(self, kind: str = "llm_calls") -> None:
        self.kind = kind
        super().__init__(f"budget exhausted: {kind}")


class UserInputRequired(MachineError):
    """Custom handler needs synchronous user input; driver pauses awaiting_user."""

    def __init__(self, question: str) -> None:
        self.question = str(question or "")
        super().__init__("awaiting user input")


class ResumeError(MachineError):
    """Run is not in a resumable paused state."""


class RunLockedError(MachineError):
    """Another process holds runs/<run_id>/.lock."""


class ExitCode(IntEnum):
    OK = 0
    INVALID = 1
    PAUSED = 2
    ERROR = 3


@dataclass
class Transition:
    """Shared handler transition (same shape as modules.contracts.Transition)."""

    to: str
    state_patch: dict[str, Any] = field(default_factory=dict)
    refs: list[str] = field(default_factory=list)
    event: str = "state_transition"
    aborted: bool = False


# Avoid duplicate class identity: handlers imported from modules return contracts.Transition.
from ..modules.contracts import Transition as ContractsTransition  # noqa: E402


@dataclass
class Ctx:
    state: dict[str, Any]
    run_dir: Path
    store: RunStore
    config: Config
    llm: "BudgetedLLM | Any"
    tools: Any = None
    stack: Any = None
    user: Any = None
    interaction: Any = None
    tracer: Tracer | None = None


Handler = Callable[[Ctx], Any]


@dataclass
class RunOutcome:
    exit_code: int
    state: dict[str, Any]
    reason: str | None = None
    transitions: int = 0
    stopped_at: str | None = None


def _now(now_fn: Callable[[], str] | None = None) -> str:
    return (now_fn or now_iso)()


def init_state(
    *,
    run_id: str,
    config: Config,
    task_source: str = "interactive",
    task_id: str | None = None,
    mode: str = "task",
    entry: str = "boot_intake",
    now: str | None = None,
) -> dict[str, Any]:
    timestamp = now or now_iso()
    return {
        "schema_version": SCHEMA_VERSION,
        "run_id": run_id,
        "mode": mode,
        "task_id": task_id,
        "task_source": task_source,
        "current_state": entry,
        "step": 0,
        "phase": None,
        "brief_version": None,
        "briefing_version": None,
        "active_checkpoint_id": None,
        "user_confirmed": False,
        "flags": {
            "needs_compact": False,
            "requirements_changed": False,
            "pause_requested": False,
            "fail_streak": 0,
            "last_failure_signature": None,
            "fetch_count_this_step": 0,
            "needs_fetch": False,
            "pending_hint": None,
            "last_error": None,
            "pause_reason": None,
            "pause_from_state": None,
            "user_answer": None,
            "pending_question": None,
        },
        "window": {
            "stretch_index": 0,
            "est_input_tokens": 0,
            "max_input_tokens": int(config.max_input_tokens),
            "last_compacted_step": None,
            "last_compacted_phase": None,
        },
        "usage": {key: 0 for key in USAGE_KEYS},
        "created_at": timestamp,
        "updated_at": timestamp,
    }


def validate_state_patch(patch: Any) -> None:
    if not isinstance(patch, dict):
        raise StatePatchError("state_patch must be an object")
    unknown = set(patch) - PATCHABLE_FIELDS
    if unknown:
        raise StatePatchError(f"unknown or protected fields: {', '.join(sorted(unknown))}")
    if "flags" in patch:
        flags = patch["flags"]
        if not isinstance(flags, dict):
            raise StatePatchError("flags must be an object")
        bad = set(flags) - FLAG_FIELDS
        if bad:
            raise StatePatchError(f"unknown flag fields: {', '.join(sorted(bad))}")
    if "window" in patch:
        window = patch["window"]
        if not isinstance(window, dict):
            raise StatePatchError("window must be an object")
        bad = set(window) - WINDOW_FIELDS
        if bad:
            raise StatePatchError(f"unknown window fields: {', '.join(sorted(bad))}")
    if "usage" in patch:
        usage = patch["usage"]
        if not isinstance(usage, dict):
            raise StatePatchError("usage must be an object")
        bad = set(usage) - set(USAGE_KEYS)
        if bad:
            raise StatePatchError(f"unknown usage fields: {', '.join(sorted(bad))}")


def apply_state_patch(state: dict[str, Any], patch: Mapping[str, Any]) -> None:
    validate_state_patch(dict(patch))
    for key, value in patch.items():
        if key in {"flags", "window", "usage"}:
            current = state.get(key)
            if not isinstance(current, dict):
                current = {}
                state[key] = current
            for sub_key, sub_value in value.items():
                current[sub_key] = copy.deepcopy(sub_value)
        else:
            state[key] = copy.deepcopy(value)


def _effective_llm_config(config: Any, req: Any) -> tuple[bool, str, int | None]:
    thinking = getattr(config, "thinking", True) if req.thinking is None else req.thinking
    effort = getattr(config, "reasoning_effort", "") if req.reasoning_effort is None else req.reasoning_effort
    budget = getattr(config, "reasoning_budget_tokens", None) if req.reasoning_budget_tokens is None else req.reasoning_budget_tokens
    if effort == "off":
        thinking = False
    if not thinking:
        return False, "", None
    return True, str(effort or ""), budget


class BudgetedLLM:
    """Wrap an LLM client with call-count budget and last-call metadata."""

    def __init__(
        self,
        inner: Any,
        *,
        config: Config | None = None,
        max_calls: int | None = None,
        initial_calls: int = 0,
    ) -> None:
        self.inner = inner
        self.config = config
        self.max_calls = max_calls
        self.calls = int(initial_calls or 0)
        self._last_meta: dict[str, Any] | None = None

    def reset_meta(self) -> None:
        self._last_meta = None

    def last_meta(self) -> dict[str, Any] | None:
        return copy.deepcopy(self._last_meta) if self._last_meta is not None else None

    def complete(self, req: Any) -> Any:
        if self.max_calls is not None and self.calls >= int(self.max_calls):
            raise BudgetExceeded("llm_calls")
        self.calls += 1
        resp = self.inner.complete(req)
        usage = getattr(resp, "usage", None)
        thinking, effort, budget = _effective_llm_config(self.config, req)
        self._last_meta = {
            "model": getattr(resp, "model", "") or getattr(self.config, "model", ""),
            "thinking": bool(thinking),
            "effort": effort,
            "budget_tokens": budget,
            "purpose": getattr(req, "purpose", "general"),
            "prompt_tokens": int(getattr(usage, "prompt_tokens", 0) or 0) if usage else 0,
            "completion_tokens": int(getattr(usage, "completion_tokens", 0) or 0) if usage else 0,
            "reasoning_tokens": int(getattr(usage, "reasoning_tokens", 0) or 0) if usage else 0,
            "elapsed_ms": int(getattr(resp, "elapsed_ms", 0) or 0),
            "attempts": int(getattr(resp, "attempts", 1) or 1),
        }
        return resp


class RunLock:
    """Single-process lock stored outside RunStore's path whitelist."""

    def __init__(self, run_dir: Path) -> None:
        self.path = Path(run_dir) / ".lock"
        self._fd: int | None = None

    def __enter__(self) -> "RunLock":
        try:
            fd = os.open(str(self.path), os.O_CREAT | os.O_EXCL | os.O_WRONLY)
        except FileExistsError as exc:
            raise RunLockedError(f"run is locked: {self.path}") from exc
        self._fd = fd
        try:
            os.write(fd, str(os.getpid()).encode("ascii"))
        except OSError:
            pass
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        if self._fd is not None:
            try:
                os.close(self._fd)
            except OSError:
                pass
            self._fd = None
        try:
            self.path.unlink(missing_ok=True)
        except OSError:
            pass


def _get_tracer(ctx: Ctx) -> Any:
    tracer = getattr(ctx, "tracer", None)
    if tracer is not None:
        return tracer
    stack = getattr(ctx, "stack", None)
    return getattr(stack, "tracer", None)


def _emit(ctx: Ctx, event: str, **kwargs: Any) -> None:
    tracer = _get_tracer(ctx)
    if tracer is None:
        return
    try:
        tracer.emit(event, **kwargs)
    except Exception:
        pass


def _flush_metrics(ctx: Ctx) -> None:
    tracer = _get_tracer(ctx)
    meter = getattr(tracer, "meter", None) if tracer is not None else None
    if meter is None:
        return
    try:
        meter.flush(ctx.store)
    except Exception:
        pass


def _sync_usage(ctx: Ctx) -> None:
    tracer = _get_tracer(ctx)
    meter = getattr(tracer, "meter", None) if tracer is not None else None
    if meter is None:
        return
    try:
        ctx.state["usage"] = meter.state_usage()
    except Exception:
        pass


def _sync_window(ctx: Ctx) -> None:
    try:
        window = ctx.store.read_json("window/current.json", default=None)
    except Exception:
        return
    if not isinstance(window, dict):
        return
    current = ctx.state.get("window")
    if not isinstance(current, dict):
        current = {}
        ctx.state["window"] = current
    for key in ("stretch_index", "est_input_tokens", "max_input_tokens", "last_compacted_step", "last_compacted_phase", "compact_threshold_tokens"):
        if key in window and window[key] is not None:
            current[key] = window[key]


def save_state(ctx: Ctx) -> None:
    _sync_usage(ctx)
    _sync_window(ctx)
    ctx.store.write_json("state.json", ctx.state)


def read_state(store: RunStore) -> dict[str, Any] | None:
    try:
        data = store.read_json("state.json", default=None)
    except Exception:
        return None
    return data if isinstance(data, dict) else None


def _window_tokens(ctx: Ctx) -> int | None:
    window = ctx.state.get("window")
    if isinstance(window, dict) and window.get("est_input_tokens") is not None:
        try:
            return int(window["est_input_tokens"])
        except (TypeError, ValueError):
            return None
    return None


def _emit_paused(ctx: Ctx, state_from: str, reason: str, refs: list[str] | None = None) -> None:
    _emit(
        ctx,
        "paused",
        step=int(ctx.state.get("step", 0) or 0),
        state_from=state_from,
        state_to="paused",
        refs=list(refs or []),
        data={"reason": str(reason)[:300]},
    )


def goto_paused(
    ctx: Ctx,
    state_from: str,
    reason: str,
    *,
    exit_code: int = int(ExitCode.PAUSED),
    pending_question: str | None = None,
    refs: list[str] | None = None,
) -> RunOutcome:
    state = ctx.state
    flags = state.get("flags")
    if not isinstance(flags, dict):
        flags = {}
        state["flags"] = flags
    flags["pause_requested"] = True
    flags["pause_reason"] = str(reason)[:300]
    flags["pause_from_state"] = state_from
    if pending_question is not None:
        flags["pending_question"] = str(pending_question)[:1000]
    if reason.startswith(("exception:", "budget_exhausted", "illegal_transition", "invalid_state_patch")):
        flags["last_error"] = str(reason)[:300]
    state["current_state"] = "paused"
    state["updated_at"] = now_iso()
    save_state(ctx)
    _flush_metrics(ctx)
    _emit_paused(ctx, state_from, reason, refs=refs)
    return RunOutcome(
        exit_code=int(exit_code),
        state=state,
        reason=str(reason),
        transitions=int(ctx.stack.get("transitions", 0)) if isinstance(getattr(ctx, "stack", None), dict) else 0,
        stopped_at=state_from,
    )


def _emit_done(ctx: Ctx) -> None:
    refs: list[str] = []
    try:
        if ctx.store.path("l1/delivery.json").exists():
            refs.append("l1/delivery.json")
    except Exception:
        pass
    _emit(
        ctx,
        "done",
        step=int(ctx.state.get("step", 0) or 0),
        state_from="done",
        state_to="done",
        refs=refs,
        window_tokens=_window_tokens(ctx),
        data={"step": int(ctx.state.get("step", 0) or 0)},
    )
    _flush_metrics(ctx)


def run_machine(
    ctx: Ctx,
    handlers: Mapping[str, Handler],
    *,
    entry: str = "boot_intake",
    max_transitions: int = DEFAULT_MAX_TRANSITIONS,
    max_llm_calls: int | None = DEFAULT_MAX_LLM_CALLS,
    max_wall_sec: float | None = DEFAULT_MAX_WALL_SEC,
    clock: Callable[[], float] | None = None,
    now_fn: Callable[[], str] | None = None,
) -> RunOutcome:
    state = ctx.state
    if not isinstance(state, dict) or not state:
        state = init_state(
            run_id=ctx.store.run_id,
            config=ctx.config,
            task_source=getattr(ctx.stack, "task_source", "interactive") if ctx.stack is not None else "interactive",
            task_id=getattr(ctx.stack, "task_id", None) if ctx.stack is not None else None,
            entry=entry,
            now=_now(now_fn),
        )
        ctx.state = state
    if "current_state" not in state:
        state["current_state"] = entry
    if not isinstance(state.get("flags"), dict):
        state["flags"] = {}

    clock = clock or time.monotonic
    started = clock()
    if isinstance(ctx.llm, BudgetedLLM):
        if max_llm_calls is not None:
            ctx.llm.max_calls = int(max_llm_calls)
        if ctx.llm.calls == 0:
            usage = state.get("usage") if isinstance(state.get("usage"), dict) else {}
            try:
                ctx.llm.calls = int(usage.get("llm_calls", 0) or 0)
            except (TypeError, ValueError):
                ctx.llm.calls = 0

    transitions = 0
    while True:
        st = state.get("current_state")
        if st == "done":
            _emit_done(ctx)
            return RunOutcome(exit_code=int(ExitCode.OK), state=state, reason=None, transitions=transitions, stopped_at="done")
        if st == "paused":
            _sync_window(ctx)
            save_state(ctx)
            _flush_metrics(ctx)
            reason = (state.get("flags") or {}).get("pause_reason") if isinstance(state.get("flags"), dict) else None
            return RunOutcome(
                exit_code=int(ExitCode.PAUSED),
                state=state,
                reason=str(reason) if reason is not None else None,
                transitions=transitions,
                stopped_at=(state.get("flags") or {}).get("pause_from_state") if isinstance(state.get("flags"), dict) else None,
            )
        if st not in TRANSITIONS:
            outcome = goto_paused(ctx, str(st), f"illegal_transition:unknown_state:{st}", exit_code=int(ExitCode.ERROR), refs=[])
            outcome.transitions = transitions
            return outcome

        if max_transitions is not None and transitions >= int(max_transitions):
            outcome = goto_paused(ctx, st, "budget_exhausted:max_transitions", exit_code=int(ExitCode.ERROR))
            outcome.transitions = transitions
            return outcome
        if max_wall_sec is not None and (clock() - started) > float(max_wall_sec):
            outcome = goto_paused(ctx, st, "budget_exhausted:wall_sec", exit_code=int(ExitCode.ERROR))
            outcome.transitions = transitions
            return outcome
        if max_llm_calls is not None and st in {"boot_intake", "think", "compact"}:
            usage = state.get("usage") if isinstance(state.get("usage"), dict) else {}
            try:
                calls_used = int(usage.get("llm_calls", 0) or 0)
            except (TypeError, ValueError):
                calls_used = 0
            if calls_used >= int(max_llm_calls):
                outcome = goto_paused(ctx, st, "budget_exhausted:llm_calls", exit_code=int(ExitCode.ERROR))
                outcome.transitions = transitions
                return outcome

        _emit(
            ctx,
            "state_enter",
            step=int(state.get("step", 0) or 0),
            state_from=st,
            state_to=st,
            window_tokens=_window_tokens(ctx),
            data={"step": int(state.get("step", 0) or 0)},
        )
        if isinstance(ctx.llm, BudgetedLLM):
            ctx.llm.reset_meta()
        handler = handlers.get(st)
        if handler is None:
            _emit(ctx, "error", step=int(state.get("step", 0) or 0), state_from=st, state_to=st, data={"detail": f"no_handler:{st}"})
            outcome = goto_paused(ctx, st, f"exception:no_handler:{st}", exit_code=int(ExitCode.ERROR))
            outcome.transitions = transitions
            return outcome

        try:
            tr = handler(ctx)
        except UserInputRequired as exc:
            outcome = goto_paused(
                ctx,
                st,
                "awaiting_user",
                exit_code=int(ExitCode.PAUSED),
                pending_question=exc.question,
            )
            outcome.transitions = transitions
            return outcome
        except BudgetExceeded as exc:
            outcome = goto_paused(ctx, st, f"budget_exhausted:{exc.kind}", exit_code=int(ExitCode.ERROR))
            outcome.transitions = transitions
            return outcome
        except Exception as exc:  # noqa: BLE001 - driver must catch all handler failures
            sig = f"{type(exc).__name__}:{str(exc)[:160]}"
            _emit(
                ctx,
                "error",
                step=int(state.get("step", 0) or 0),
                state_from=st,
                state_to=st,
                data={"detail": sig[:300]},
            )
            outcome = goto_paused(ctx, st, f"exception:{sig}", exit_code=int(ExitCode.ERROR))
            outcome.transitions = transitions
            return outcome

        if not isinstance(tr, (Transition, ContractsTransition)) or not isinstance(getattr(tr, "to", None), str):
            _emit(ctx, "error", step=int(state.get("step", 0) or 0), state_from=st, state_to=st, data={"detail": "handler returned invalid transition"})
            outcome = goto_paused(ctx, st, "exception:invalid_transition_object", exit_code=int(ExitCode.ERROR))
            outcome.transitions = transitions
            return outcome

        refs = list(getattr(tr, "refs", []) or [])
        if getattr(tr, "aborted", False):
            outcome = goto_paused(ctx, st, f"aborted:{tr.event}", exit_code=int(ExitCode.PAUSED), refs=refs)
            outcome.transitions = transitions
            return outcome

        if tr.to not in TRANSITIONS[st]:
            outcome = goto_paused(ctx, st, f"illegal_transition:{st}->{tr.to}", exit_code=int(ExitCode.ERROR))
            outcome.transitions = transitions
            return outcome

        try:
            apply_state_patch(state, dict(getattr(tr, "state_patch", {}) or {}))
        except StatePatchError as exc:
            _emit(ctx, "error", step=int(state.get("step", 0) or 0), state_from=st, state_to=st, data={"detail": str(exc)[:300]})
            outcome = goto_paused(ctx, st, f"invalid_state_patch:{exc}", exit_code=int(ExitCode.ERROR))
            outcome.transitions = transitions
            return outcome

        if tr.to == "paused":
            flags = state.setdefault("flags", {})
            reason = flags.get("pause_reason") or "state_paused"
            flags["pause_requested"] = True
            flags["pause_from_state"] = st
            state["current_state"] = "paused"
            state["updated_at"] = _now(now_fn)
            save_state(ctx)
            _flush_metrics(ctx)
            _emit_paused(ctx, st, str(reason), refs=refs)
            return RunOutcome(
                exit_code=int(ExitCode.PAUSED),
                state=state,
                reason=str(reason),
                transitions=transitions,
                stopped_at=st,
            )

        state["current_state"] = tr.to
        state["updated_at"] = _now(now_fn)
        transitions += 1
        save_state(ctx)
        llm_meta = ctx.llm.last_meta() if isinstance(ctx.llm, BudgetedLLM) else None
        _emit(
            ctx,
            "state_transition",
            step=int(state.get("step", 0) or 0),
            state_from=st,
            state_to=tr.to,
            llm=llm_meta,
            window_tokens=_window_tokens(ctx),
            refs=refs,
            data={"handler_event": str(getattr(tr, "event", "state_transition"))[:120], "transition_index": transitions},
        )


def resume_state(
    store: RunStore,
    *,
    answer: str | None = None,
    tracer: Tracer | None = None,
    now: str | None = None,
) -> dict[str, Any]:
    state = read_state(store)
    if state is None:
        raise ResumeError("state.json not found")
    if state.get("current_state") != "paused":
        raise ResumeError(f"run is not paused (current_state={state.get('current_state')!r})")
    flags = state.get("flags")
    if not isinstance(flags, dict):
        flags = {}
        state["flags"] = flags
    from_state = flags.get("pause_from_state")
    if from_state not in RESUMABLE_STATES:
        raise ResumeError(f"invalid or missing pause_from_state: {from_state!r}")
    old_reason = flags.get("pause_reason")
    flags["pause_requested"] = False
    flags["pause_reason"] = None
    if answer is not None and str(answer) != "":
        flags["user_answer"] = str(answer)
    if from_state == "fail_loop":
        flags["fail_streak"] = 0
        flags["last_failure_signature"] = None
        flags["pending_hint"] = None
    state["current_state"] = from_state
    state["updated_at"] = now or now_iso()
    store.write_json("state.json", state)
    if tracer is not None:
        tracer.emit(
            "resumed",
            step=int(state.get("step", 0) or 0),
            state_from="paused",
            state_to=from_state,
            data={
                "reason_was": str(old_reason or "")[:120],
                "has_answer": bool(answer is not None and str(answer) != ""),
            },
        )
    return state


__all__ = [
    "BudgetExceeded",
    "BudgetedLLM",
    "Ctx",
    "DEFAULT_MAX_LLM_CALLS",
    "DEFAULT_MAX_TRANSITIONS",
    "DEFAULT_MAX_WALL_SEC",
    "ExitCode",
    "Handler",
    "MachineError",
    "RESUMABLE_STATES",
    "RunLock",
    "RunLockedError",
    "RunOutcome",
    "ResumeError",
    "STATE_FIELDS",
    "StatePatchError",
    "TRANSITIONS",
    "Transition",
    "UserInputRequired",
    "apply_state_patch",
    "goto_paused",
    "init_state",
    "read_state",
    "resume_state",
    "run_machine",
    "save_state",
    "validate_state_patch",
]
