"""Task stack: wire implemented modules into state-machine handlers (09)."""

from __future__ import annotations

import copy
import json
import re
import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, TextIO

from ..config import Config
from ..modules import fastpath as fp
from ..modules import window as win
from ..modules.action import ActionDispatcher, ActionReceipt, NullInteractionPort
from ..modules.boot import (
    BootContext,
    UserPort,
    run_anchor,
    run_clarify,
    run_confirm,
    run_intake,
)
from ..modules.briefing import BriefingContext, run_briefing
from ..modules.checkpoint import CheckpointContext, run_checkpoint
from ..modules.compact import CompactContext, run_compact
from ..modules.fail_loop import NullPitfallSink, run_fail_loop
from ..modules.fetch import FetchRequest, FetchService, render_pack
from ..modules.reflect import run_reflect
from ..modules.router import RouteContext, decide_route, record_route_trace
from ..modules.think import THINK_MAX_TOKENS, run_think
from ..modules.verify import VerifyResult, run_verify
from ..store.run_store import RunStore
from ..store.trace import Tracer, now_iso
from ..tools.base import ToolContext, ToolRegistry
from ..tools.builtin import default_registry
from .machine import (
    BudgetedLLM,
    Ctx,
    DEFAULT_MAX_LLM_CALLS,
    DEFAULT_MAX_TRANSITIONS,
    DEFAULT_MAX_WALL_SEC,
    RunLock,
    RunOutcome,
    Transition,
    init_state,
    read_state,
    resume_state,
    run_machine,
    save_state,
)

DECISIONS_DIR = "l2/sources/decisions"
VERIFIES_DIR = "l2/sources/verifies"
ROUTE_REL = "l2/sources/route.json"
DELIVERY_REL = "l1/delivery.json"
FETCH_SEED_REL = "l2/sources/manifest.json"


def _safe_id(value: Any, default: str = "item") -> str:
    text = re.sub(r"[^A-Za-z0-9._-]+", "_", str(value or default)).strip("._-")
    return (text or default)[:80]


def _write_json_if_missing(store: RunStore, rel: str, payload: Any) -> str:
    if not store.path(rel).exists():
        store.write_json(rel, payload)
    return rel


class CliInteractionPort:
    """Synchronous terminal interaction port for reply/final/ask_user."""

    def __init__(self, *, stdin: TextIO | None = None, stdout: TextIO | None = None) -> None:
        self._stdin = stdin if stdin is not None else sys.stdin
        self._stdout = stdout if stdout is not None else sys.stdout

    def _write(self, text: str) -> None:
        self._stdout.write(text)
        self._stdout.flush()

    def reply(self, message: str) -> str:
        self._write(f"assistant> {message}\n")
        return message

    def final(self, message: str) -> str:
        self._write(f"final> {message}\n")
        return message

    def ask_user(self, question: str) -> str:
        self._write(f"agent> {question}\n")
        self._write("user> ")
        try:
            line = self._stdin.readline()
        except KeyboardInterrupt:
            return ""
        if line == "":
            return ""
        return line.rstrip("\r\n")


@dataclass
class TaskStack:
    config: Config
    store: RunStore
    tracer: Tracer
    llm: Any
    user: UserPort | None = None
    interaction: Any = None
    tools: ToolRegistry | None = None
    work_root: Path | None = None
    task_source: str = "interactive"
    task_id: str | None = None
    runtime: dict[str, Any] = field(default_factory=dict)
    dispatcher: ActionDispatcher | None = None

    def __post_init__(self) -> None:
        if self.tools is None:
            self.tools = default_registry()
        if self.interaction is None:
            self.interaction = NullInteractionPort()
        if self.work_root is None:
            self.work_root = self.store.root
        self.work_root = Path(self.work_root).resolve()
        self.dispatcher = ActionDispatcher(
            self.store,
            self.tools,
            interaction=self.interaction,
            tracer=self.tracer,
        )
        self._seed_action_counters()

    def _seed_action_counters(self) -> None:
        directory = self.store.path("l2/sources/actions")
        if not directory.is_dir():
            return
        counters: dict[int, int] = {}
        for item in directory.glob("act-*.json"):
            match = re.match(r"^act-(\d+)-(\d+)\.json$", item.name)
            if match:
                step, seq = int(match.group(1)), int(match.group(2))
                counters[step] = max(counters.get(step, 0), seq)
        if counters and self.dispatcher is not None:
            self.dispatcher._step_counters.update(counters)

    def handlers(self) -> dict[str, Callable[[Ctx], Any]]:
        return {
            "boot_intake": self.handle_boot_intake,
            "boot_clarify": self.handle_boot_clarify,
            "boot_confirm": self.handle_boot_confirm,
            "anchor": self.handle_anchor,
            "briefing": self.handle_briefing,
            "router": self.handle_router,
            "fastpath": self.handle_fastpath,
            "fetch": self.handle_fetch,
            "think": self.handle_think,
            "action": self.handle_action,
            "verify": self.handle_verify,
            "fail_loop": self.handle_fail_loop,
            "checkpoint": self.handle_checkpoint,
            "compact": self.handle_compact,
            "reflect": self.handle_reflect,
        }

    # ------------------------------------------------------------------ helpers

    def _read_json_optional(self, rel: str) -> Any:
        try:
            return self.store.read_json(rel, default=None)
        except Exception:
            return None

    def _read_text_optional(self, rel: str) -> str:
        try:
            return self.store.read_text(rel)
        except Exception:
            return ""

    def _append_window(
        self,
        ctx: Ctx,
        tag: str,
        content: str,
        *,
        role: str | None = None,
        refs: list[str] | None = None,
        spill_pointer: str | None = None,
        next_read_command: str | None = None,
    ) -> None:
        try:
            win.append_step(
                self.store,
                tag=tag,
                content=content,
                role=role,
                refs=refs,
                spill_pointer=spill_pointer,
                next_read_command=next_read_command,
            )
        except Exception:
            pass

    def _latest_in_dir(self, rel_dir: str) -> tuple[str | None, dict[str, Any] | None]:
        try:
            directory = self.store.path(rel_dir)
        except Exception:
            return None, None
        if not directory.is_dir():
            return None, None
        files = [item for item in directory.glob("*.json") if item.is_file()]
        if not files:
            return None, None
        files.sort(key=lambda item: (item.stat().st_mtime_ns, item.name))
        latest = files[-1]
        try:
            data = json.loads(latest.read_text(encoding="utf-8"))
        except Exception:
            return None, None
        rel = f"{rel_dir}/{latest.name}"
        return rel, data if isinstance(data, dict) else None

    def _write_decision(self, decision: dict[str, Any]) -> str:
        rel = f"{DECISIONS_DIR}/{_safe_id(decision.get('decision_id'), 'decision')}.json"
        self.store.write_json(rel, decision)
        return rel

    def _latest_decision(self) -> dict[str, Any] | None:
        cached = self.runtime.get("last_decision")
        if isinstance(cached, dict):
            return cached
        _, data = self._latest_in_dir(DECISIONS_DIR)
        return data

    def _latest_receipt(self) -> ActionReceipt | None:
        cached = self.runtime.get("last_receipt")
        if isinstance(cached, ActionReceipt):
            return cached
        if isinstance(cached, dict):
            try:
                return ActionReceipt.from_dict(cached)
            except Exception:
                return None
        _, data = self._latest_in_dir("l2/sources/actions")
        if not isinstance(data, dict):
            return None
        try:
            return ActionReceipt.from_dict(data)
        except Exception:
            return None

    def _latest_verify(self) -> VerifyResult | None:
        cached = self.runtime.get("last_verify")
        if isinstance(cached, VerifyResult):
            return cached
        if isinstance(cached, dict):
            try:
                return VerifyResult(**{key: cached.get(key) for key in VerifyResult.__dataclass_fields__ if key in cached})
            except Exception:
                return None
        _, data = self._latest_in_dir(VERIFIES_DIR)
        if not isinstance(data, dict):
            return None
        try:
            return VerifyResult(**{key: data.get(key) for key in VerifyResult.__dataclass_fields__ if key in data})
        except Exception:
            return None

    def _latest_verify_passed(self) -> bool | None:
        if "last_verify_passed" in self.runtime:
            return self.runtime.get("last_verify_passed")
        verify = self._latest_verify()
        return None if verify is None else bool(verify.passed)

    def _latest_evidence(self) -> dict[str, Any] | None:
        if "last_evidence" in self.runtime:
            evidence = self.runtime.get("last_evidence")
            return evidence if isinstance(evidence, dict) else None
        _, data = self._latest_in_dir("l2/sources/evidence")
        return data if isinstance(data, dict) else None

    def _route_decision(self) -> dict[str, Any] | None:
        cached = self.runtime.get("route_decision")
        if isinstance(cached, dict):
            return cached
        data = self._read_json_optional(ROUTE_REL)
        return data if isinstance(data, dict) else None

    def _next_seq_for(self, rel_dir: str, prefix: str, step: int) -> int:
        try:
            directory = self.store.path(rel_dir)
        except Exception:
            return 1
        if not directory.is_dir():
            return 1
        max_seq = 0
        pattern = re.compile(rf"^{re.escape(prefix)}-{int(step):04d}-(\d+)\.json$")
        for item in directory.glob("*.json"):
            match = pattern.match(item.name)
            if match:
                max_seq = max(max_seq, int(match.group(1)))
        return max_seq + 1

    def _next_decision_seq(self, step: int) -> int:
        return self._next_seq_for(DECISIONS_DIR, "dec", step)

    def _next_verify_seq(self, step: int) -> int:
        return self._next_seq_for(VERIFIES_DIR, "ver", step)

    def _next_fail_seq(self, step: int) -> int:
        return self._next_seq_for("l2/sources/failures", "fail", step)

    def _load_all_verifies(self) -> list[dict[str, Any]]:
        try:
            directory = self.store.path(VERIFIES_DIR)
        except Exception:
            return []
        if not directory.is_dir():
            return []
        results: list[dict[str, Any]] = []
        for item in sorted(directory.glob("ver-*.json")):
            try:
                data = json.loads(item.read_text(encoding="utf-8"))
            except Exception:
                continue
            if isinstance(data, dict):
                results.append(data)
        return results

    # --------------------------------------------------------------- boot states

    def _boot_context(self, ctx: Ctx) -> BootContext:
        user = ctx.user if ctx.user is not None else self.user
        if user is None:
            raise RuntimeError("run_task requires a UserPort for boot states")
        return BootContext(
            store=self.store,
            tracer=self.tracer,
            llm=ctx.llm,
            config=self.config,
            user=user,
        )

    def handle_boot_intake(self, ctx: Ctx) -> Any:
        return run_intake(ctx.state, self._boot_context(ctx))

    def handle_boot_clarify(self, ctx: Ctx) -> Any:
        return run_clarify(ctx.state, self._boot_context(ctx))

    def handle_boot_confirm(self, ctx: Ctx) -> Any:
        return run_confirm(ctx.state, self._boot_context(ctx))

    def handle_anchor(self, ctx: Ctx) -> Any:
        return run_anchor(ctx.state, self._boot_context(ctx))

    # ----------------------------------------------------------------- briefing

    def handle_briefing(self, ctx: Ctx) -> Any:
        return run_briefing(ctx.state, BriefingContext(store=self.store, tracer=self.tracer, config=self.config))

    # ------------------------------------------------------------------- router

    def _route_context(self, ctx: Ctx) -> RouteContext:
        state = ctx.state
        flags = state.get("flags") if isinstance(state.get("flags"), dict) else {}
        brief = self._read_json_optional("l1/brief.json")
        briefing = self._read_json_optional("l1/briefing.json")
        brief = brief if isinstance(brief, dict) else {}
        briefing = briefing if isinstance(briefing, dict) else {}
        paths = fp.load_paths(self.store)
        receipt = self._latest_receipt()
        receipt_dict = receipt.to_dict() if receipt is not None else None
        task_tag = brief.get("task_tag")
        task_source = state.get("task_source")
        if not task_tag and isinstance(task_source, str) and task_source.startswith("tau2:"):
            parts = task_source.split(":")
            task_tag = parts[1] if len(parts) > 1 and parts[1] else None
        step_goal_key: Any = None
        next_actions = briefing.get("next_actions")
        if isinstance(next_actions, list) and next_actions:
            first = next_actions[0]
            if isinstance(first, dict):
                step_goal_key = first.get("key")
            elif isinstance(first, str):
                step_goal_key = first
        return RouteContext(
            step=int(state.get("step", 0) or 0),
            requirements_changed=bool(flags.get("requirements_changed")),
            fail_streak=int(flags.get("fail_streak", 0) or 0),
            last_failure_signature=flags.get("last_failure_signature"),
            last_verify_passed=self._latest_verify_passed(),
            needs_fetch=bool(flags.get("needs_fetch")),
            fetch_count_this_step=int(flags.get("fetch_count_this_step", 0) or 0),
            max_fetch_per_step=int(self.config.max_fetch_per_step),
            task_tag=str(task_tag) if task_tag is not None else None,
            step_goal_key=str(step_goal_key) if step_goal_key is not None else None,
            phase=state.get("phase"),
            last_tool=receipt.tool if receipt is not None else None,
            last_receipt=receipt_dict,
            paths=paths,
            brief_version=state.get("brief_version"),
        )

    def handle_router(self, ctx: Ctx) -> Transition:
        route_ctx = self._route_context(ctx)
        decision = decide_route(route_ctx)
        record_route_trace(self.tracer, decision)
        self.runtime["route_decision"] = decision
        self.store.write_json(ROUTE_REL, decision)
        return Transition(to=str(decision["route"]), refs=[ROUTE_REL], event="route_decision")

    # ----------------------------------------------------------------- fastpath

    def handle_fastpath(self, ctx: Ctx) -> Transition:
        decision = self._route_decision()
        if not isinstance(decision, dict) or decision.get("route") != "fastpath":
            return Transition(to="think", event="fastpath_miss")
        path_id = decision.get("matched_path_id")
        if not path_id:
            return Transition(to="think", event="fastpath_miss")
        paths = fp.load_paths(self.store)
        entry = next((item for item in paths if item.get("path_id") == path_id), None)
        if entry is None:
            return Transition(to="think", event="fastpath_miss")
        route_ctx = self._route_context(ctx)
        receipt = self._latest_receipt()
        receipt_dict = receipt.to_dict() if receipt is not None else None
        try:
            card = fp.build_fastpath_decision(
                entry,
                route_ctx,
                receipt_dict,
                step=int(ctx.state.get("step", 0) or 0),
            )
        except Exception:
            return Transition(to="think", event="fastpath_miss")
        fp.update_stats(paths, str(path_id), uses=1)
        fp.save_paths(self.store, paths)
        rel = self._write_decision(card)
        self.runtime["last_decision"] = card
        self.runtime["fastpath"] = {"path_id": path_id, "decision_id": card["decision_id"]}
        self._append_window(
            ctx,
            "decision",
            json.dumps(card, ensure_ascii=False),
            role="assistant",
            refs=[rel],
        )
        return Transition(to="action", refs=[rel], event="fastpath_decision")

    # -------------------------------------------------------------------- fetch

    def handle_fetch(self, ctx: Ctx) -> Transition:
        flags = ctx.state.setdefault("flags", {})
        step = int(ctx.state.get("step", 0) or 0)
        count = int(flags.get("fetch_count_this_step", 0) or 0) + 1
        question = self.runtime.get("fetch_question")
        if not isinstance(question, str) or not question.strip():
            briefing = self._read_json_optional("l1/briefing.json")
            brief = self._read_json_optional("l1/brief.json")
            question = ""
            if isinstance(briefing, dict):
                question = str(briefing.get("objective") or "")
            if not question and isinstance(brief, dict):
                question = str(brief.get("goal") or "")
            question = question or "当前任务所需事实"
        manifest_path = self.store.path(FETCH_SEED_REL)
        sources_root = self.store.path("l2/sources")
        service = FetchService(manifest_path, sources_root, self.config, tracer=self.tracer)
        request_id = f"fr-{step * 100 + count:04d}"
        pack = service.fetch(
            FetchRequest(
                request_id=request_id,
                question=str(question),
                fetch_count_this_step=count,
                requested_by="router",
            )
        )
        pack_dict = pack.to_dict()
        self.runtime["last_evidence"] = pack_dict
        ev_rel = f"l2/sources/evidence/{pack.evidence_id}.json"
        if not self.store.path(ev_rel).exists():
            self.store.write_json(ev_rel, pack_dict)
        self._append_window(ctx, "evidence", render_pack(pack), role="user", refs=[ev_rel])
        patch = {"flags": {"fetch_count_this_step": count, "needs_fetch": False}}
        return Transition(to="think", state_patch=patch, refs=[ev_rel], event="fetch_done")

    # -------------------------------------------------------------------- think

    def _build_step_context(self, ctx: Ctx) -> str:
        state = ctx.state
        flags = state.get("flags") if isinstance(state.get("flags"), dict) else {}
        parts = [f"step={state.get('step', 0)}", f"active_checkpoint={state.get('active_checkpoint_id') or 'none'}"]
        if state.get("phase"):
            parts.append(f"phase={state.get('phase')}")
        active = state.get("active_checkpoint_id")
        if isinstance(active, str) and active:
            checkpoint = self._read_json_optional(f"l1/checkpoints/{active}.json")
            if isinstance(checkpoint, dict):
                if checkpoint.get("current_step"):
                    parts.append(f"最近进展：{checkpoint['current_step']}")
                next_steps = checkpoint.get("next_steps")
                if isinstance(next_steps, list) and next_steps:
                    parts.append("下一步建议：" + "；".join(str(item)[:80] for item in next_steps[:3]))
                last = checkpoint.get("last_result")
                if isinstance(last, dict) and last.get("observed_excerpt"):
                    parts.append(f"最近验证：{str(last.get('observed_excerpt'))[:160]}")
        answer = flags.get("user_answer")
        if answer:
            parts.append(f"用户补充：{str(answer)[:300]}")
        is_tau2 = str(state.get("task_source", "")).startswith("tau2:")
        observations = (self._recent_observations(limit=12, per_item=4000, total=16000)
                        if is_tau2 else self._recent_observations())
        if observations:
            parts.append("近期操作结果：\n" + observations)
        if is_tau2:
            policy = self._read_text_optional("l2/sources/docs/retail-policy.md")
            if policy:
                parts.append("平台政策（来自 sources）：\n" + policy[:7000])
        return "\n".join(parts)

    def _recent_observations(self, *, limit: int = 6, per_item: int = 1600, total: int = 8000) -> str:
        directory = self.store.path("l2/sources/actions")
        if not directory.is_dir():
            return ""
        files = sorted(directory.glob("act-*.json"))[-limit:]
        chunks: list[str] = []
        used = 0
        for path in reversed(files):
            try:
                data = json.loads(path.read_text(encoding="utf-8"))
            except Exception:
                continue
            tool = str(data.get("tool") or path.stem)
            text = str(data.get("stdout_excerpt") or "").strip()
            if not text:
                text = str(data.get("stderr_excerpt") or "").strip()
            if not text:
                continue
            snippet = text[:per_item]
            chunk = f"- {tool} ({path.stem}) -> {snippet}"
            if tool in ("msg:ask_user", "msg:reply"):
                decision = self._read_json_optional(f"l2/sources/decisions/dec-{path.stem[4:]}.json") or {}
                args = decision.get("action", {}).get("arguments", {})
                question = args.get("question") or args.get("message")
                if question:
                    chunk = f"Agent: {question[:1200]}\nCustomer reply: {chunk}"
            if used + len(chunk) > total:
                remaining = total - used
                if remaining < 120:
                    break
                chunk = chunk[:remaining]
            chunks.append(chunk)
            used += len(chunk)
        chunks.reverse()
        return "\n".join(chunks)

    def handle_think(self, ctx: Ctx) -> Transition:
        state = ctx.state
        step = int(state.get("step", 0) or 0)
        flags = state.get("flags") if isinstance(state.get("flags"), dict) else {}
        briefing_md = self._read_text_optional("l1/briefing.md")
        evidence = self.runtime.get("last_evidence") if "last_evidence" in self.runtime else None
        failure_hint = flags.get("pending_hint")
        seq = self._next_decision_seq(step)
        is_tau2 = str(state.get("task_source", "")).startswith("tau2:")
        if is_tau2 and self.user is not None:
            # A generated goal based on an off-topic opener must not override live dialogue.
            briefing_md = "Original customer message: " + str(self.user.initial_message())[:2000]
        card = run_think(
            ctx.llm,
            registry=self.tools,
            briefing=briefing_md,
            step_context=self._build_step_context(ctx),
            evidence=evidence if isinstance(evidence, dict) else None,
            failure_hint=failure_hint if isinstance(failure_hint, dict) else None,
            step=step,
            seq=seq,
            tracer=self.tracer,
            max_tool_chars=22000 if is_tau2 else 6000,
            max_tokens=8000 if is_tau2 else THINK_MAX_TOKENS,
            max_attempts=4 if is_tau2 else 3,
            action_only=is_tau2,
            allow_final=not is_tau2 or getattr(self.user, "allow_final", True),
            receipts=getattr(self.user, "receipt_summary", "") if is_tau2 else "",
            follow_up=(is_tau2 and not getattr(self.user, "has_resolution", True)
                       and not self.runtime.get("offered_follow_up")),
        )
        if is_tau2 and card.rationale == "retail_follow_up":
            self.runtime["offered_follow_up"] = True
        card_dict = card.to_dict()
        self.runtime["last_evidence"] = None
        self.runtime["last_decision"] = card_dict
        rel = self._write_decision(card_dict)
        self._append_window(
            ctx,
            "decision",
            json.dumps(card_dict, ensure_ascii=False),
            role="assistant",
            refs=[rel],
        )
        patch = {"flags": {"pending_hint": None, "user_answer": None}}
        return Transition(to="action", state_patch=patch, refs=[rel], event="think_decision")

    # ------------------------------------------------------------- action/verify

    def handle_action(self, ctx: Ctx) -> Transition:
        decision = self._latest_decision()
        if not isinstance(decision, dict) or not isinstance(decision.get("action"), dict):
            raise RuntimeError("action: decision card missing")
        step = int(ctx.state.get("step", 0) or 0)
        tool_ctx = ToolContext(store=self.store, step=step, work_root=self.work_root)
        receipt = self.dispatcher.execute(decision["action"], tool_ctx)
        self.runtime["last_receipt"] = receipt
        rel = f"l2/sources/actions/{receipt.action_id}.json"
        _write_json_if_missing(self.store, rel, receipt.to_dict())
        content = (
            f"tool={receipt.tool} status={receipt.status} exit_code={receipt.exit_code}\n"
            f"stdout: {receipt.stdout_excerpt}\nstderr: {receipt.stderr_excerpt}"
        )
        self._append_window(
            ctx,
            "observation",
            content,
            role="user",
            refs=[rel],
            spill_pointer=receipt.spill_pointer,
            next_read_command=receipt.next_read_command,
        )
        refs = [rel]
        if receipt.spill_pointer:
            refs.append(receipt.spill_pointer)
        return Transition(to="verify", refs=refs, event="action_done")

    def _record_fastpath_failure(self, decision: dict[str, Any], result: VerifyResult) -> None:
        info = decision.get("fastpath")
        if not isinstance(info, dict):
            return
        path_id = info.get("path_id")
        if not isinstance(path_id, str) or not path_id:
            return
        try:
            paths = fp.load_paths(self.store)
            fp.update_stats(
                paths,
                path_id,
                failures=1,
                last_failure_signature=result.error_signature,
            )
            fp.demote_if_needed(paths, path_id, tracer=self.tracer, step=int(self.store.read_json("state.json", default={}).get("step", 0) or 0))
            fp.save_paths(self.store, paths)
        except Exception:
            pass

    def handle_verify(self, ctx: Ctx) -> Transition:
        decision = self._latest_decision()
        receipt = self._latest_receipt()
        if not isinstance(decision, dict) or receipt is None:
            raise RuntimeError("verify: decision or receipt missing")
        step = int(ctx.state.get("step", 0) or 0)
        seq = self._next_verify_seq(step)
        verify_id = f"ver-{step:04d}-{seq:02d}"
        result = run_verify(
            receipt,
            decision.get("success_criterion"),
            store=self.store,
            work_root=self.work_root,
            verify_id=verify_id,
            step=step,
            seq=seq,
            tracer=self.tracer,
        )
        rel = f"{VERIFIES_DIR}/{verify_id}.json"
        self.store.write_json(rel, result.to_dict())
        self.runtime["last_verify"] = result
        self.runtime["last_verify_passed"] = bool(result.passed)
        if result.passed:
            self.runtime["consecutive_failures"] = 0
        else:
            self._record_fastpath_failure(decision, result)
        self._append_window(
            ctx,
            "verify",
            f"{verify_id} passed={result.passed} observed={result.observed} signature={result.error_signature or ''}",
            role="user",
            refs=[rel],
        )
        patch = result.state_patch if result.passed else {}
        to = "checkpoint" if result.passed else "fail_loop"
        event = "verify_passed" if result.passed else "verify_failed"
        return Transition(to=to, state_patch=copy.deepcopy(patch), refs=[rel], event=event)

    # ----------------------------------------------------------------- fail_loop

    def handle_fail_loop(self, ctx: Ctx) -> Transition:
        state = ctx.state
        verify_result = self._latest_verify()
        if verify_result is None or verify_result.passed:
            raise RuntimeError("fail_loop: failed verify result missing")
        receipt = self._latest_receipt()
        decision = self._latest_decision() or {}
        flags = state.get("flags") if isinstance(state.get("flags"), dict) else {}
        if int(flags.get("fail_streak", 0) or 0) == 0 and self.runtime.get("consecutive_failures"):
            self.runtime["consecutive_failures"] = 0
        consecutive = int(self.runtime.get("consecutive_failures", 0) or 0)
        failures_dir = self.store.path("l2/sources/failures")
        total_existing = len(list(failures_dir.glob("fail-*.json"))) if failures_dir.is_dir() else 0
        step = int(state.get("step", 0) or 0)
        step_failures = list(self.runtime.get("step_failures") or [])
        fallback_raw = decision.get("fallback") if isinstance(decision, dict) else None
        fallback = copy.deepcopy(fallback_raw) if isinstance(fallback_raw, dict) else {"type": "think"}
        if flags.get("user_answer"):
            base_hint = str(fallback.get("hint") or "")
            fallback["hint"] = (base_hint + "；用户补充：" + str(flags["user_answer"]))[:300]
        active_checkpoint = None
        active_id = state.get("active_checkpoint_id")
        if isinstance(active_id, str) and active_id:
            loaded = self._read_json_optional(f"l1/checkpoints/{active_id}.json")
            active_checkpoint = loaded if isinstance(loaded, dict) else None
        fail_seq = self._next_fail_seq(step)
        result = run_fail_loop(
            verify_result,
            fallback=fallback,
            receipt=receipt,
            flags=flags,
            fail_streak=int(flags.get("fail_streak", 0) or 0),
            last_failure_signature=flags.get("last_failure_signature"),
            consecutive_failures=consecutive,
            total_failures=total_existing,
            step_failures=step_failures,
            active_checkpoint=active_checkpoint,
            pitfall_sink=NullPitfallSink(),
            store=self.store,
            step=step,
            seq=fail_seq,
            fail_id=f"fail-{step:04d}-{fail_seq:02d}",
            tracer=self.tracer,
        )
        self.runtime["consecutive_failures"] = result.consecutive_failures
        step_failures.append(
            {
                "tool": receipt.tool if receipt is not None else "unknown",
                "arguments_digest": receipt.arguments_digest if receipt is not None else "unknown",
                "failure_signature": verify_result.error_signature or "unknown",
            }
        )
        self.runtime["step_failures"] = step_failures[-5:]
        patch = copy.deepcopy(result.state_patch)
        action = result.decision.action
        if action == "pause":
            flags_patch = patch.setdefault("flags", {})
            flags_patch["pause_reason"] = result.decision.reason or "too_many_failures"
            flags_patch["pause_requested"] = True
            return Transition(to="paused", state_patch=patch, refs=list(result.refs), event="fail_pause")
        if action == "rollback":
            tr_brief = run_briefing(
                state,
                BriefingContext(store=self.store, tracer=self.tracer, config=self.config),
            )
            merged = copy.deepcopy(tr_brief.state_patch)
            merged_flags = merged.setdefault("flags", {})
            merged_flags.update(patch.get("flags", {}))
            for key, value in patch.items():
                if key != "flags":
                    merged[key] = copy.deepcopy(value)
            refs = list(dict.fromkeys(list(tr_brief.refs) + list(result.refs)))
            return Transition(to="think", state_patch=merged, refs=refs, event="fail_rollback")
        return Transition(to="think", state_patch=patch, refs=list(result.refs), event="fail_retry")

    # ---------------------------------------------------------------- checkpoint

    def _issue_fastpath_certificate(self, ctx: Ctx, decision: dict[str, Any], receipt: ActionReceipt) -> None:
        info = decision.get("fastpath")
        if not isinstance(info, dict):
            return
        path_id = info.get("path_id")
        if not isinstance(path_id, str) or not path_id:
            return
        try:
            paths = fp.load_paths(self.store)
            fp.update_stats(paths, path_id, successes=1)
            action = decision.get("action") if isinstance(decision.get("action"), dict) else {}
            receipt_payload = {
                "tool": receipt.tool,
                "arguments": action.get("arguments", {}),
                "status": receipt.status,
                "exit_code": receipt.exit_code,
                "json": receipt.data,
            }
            fp.issue_certificate(
                self.store,
                path_id=path_id,
                step=int(ctx.state.get("step", 0) or 0),
                receipt=receipt_payload,
                arguments=action.get("arguments", {}),
                bypassed_think=True,
                action_id=receipt.action_id,
                decision_id=decision.get("decision_id"),
                tracer=self.tracer,
            )
            fp.save_paths(self.store, paths)
        except Exception:
            pass

    def handle_checkpoint(self, ctx: Ctx) -> Transition:
        receipt = self._latest_receipt()
        verify = self._latest_verify()
        decision = self._latest_decision() or {}
        if receipt is None or verify is None:
            raise RuntimeError("checkpoint: receipt or verify missing")
        if verify.passed and isinstance(decision, dict) and decision.get("fastpath"):
            self._issue_fastpath_certificate(ctx, decision, receipt)
        tr = run_checkpoint(
            ctx.state,
            receipt,
            verify,
            decision,
            ctx=CheckpointContext(store=self.store, tracer=self.tracer, config=self.config),
        )
        patch = copy.deepcopy(tr.state_patch)
        flags_patch = patch.setdefault("flags", {})
        flags_patch["fetch_count_this_step"] = 0
        self.runtime["step_failures"] = []
        self.runtime["consecutive_failures"] = 0
        self.runtime["last_verify_passed"] = True
        return Transition(to=tr.to, state_patch=patch, refs=list(tr.refs), event=tr.event)

    # ------------------------------------------------------------------- compact

    def handle_compact(self, ctx: Ctx) -> Transition:
        compact_ctx = CompactContext(
            store=self.store,
            tracer=self.tracer,
            config=self.config,
            llm=ctx.llm,
            work_root=self.work_root,
        )
        tr = run_compact(ctx.state, compact_ctx, llm=ctx.llm)
        return Transition(to=tr.to, state_patch=copy.deepcopy(tr.state_patch), refs=list(tr.refs), event=tr.event)

    # ------------------------------------------------------------------- reflect

    def _final_verify_payload(self) -> dict[str, Any]:
        verify = self._latest_verify()
        if verify is not None:
            return verify.to_dict()
        active = self._read_json_optional("state.json") or {}
        checkpoint_id = active.get("active_checkpoint_id")
        if isinstance(checkpoint_id, str) and checkpoint_id:
            checkpoint = self._read_json_optional(f"l1/checkpoints/{checkpoint_id}.json")
            if isinstance(checkpoint, dict) and isinstance(checkpoint.get("last_result"), dict):
                last = checkpoint["last_result"]
                return {
                    "verify_id": last.get("verify_id") or "final",
                    "action_id": last.get("action_id") or "",
                    "passed": bool(last.get("passed")),
                    "observed": last.get("observed_excerpt", ""),
                    "error_signature": None,
                    "detail": {},
                }
        return {"verify_id": "final", "action_id": "", "passed": False, "observed": "missing", "error_signature": None, "detail": {}}

    def _write_delivery(self, ctx: Ctx, result: Any) -> str:
        state = ctx.state
        brief = self._read_json_optional("l1/brief.json")
        brief = brief if isinstance(brief, dict) else {}
        decision = self._latest_decision() or {}
        receipt = self._latest_receipt()
        verify = self._latest_verify()
        action = decision.get("action") if isinstance(decision.get("action"), dict) else None
        message = ""
        if isinstance(action, dict):
            arguments = action.get("arguments") if isinstance(action.get("arguments"), dict) else {}
            message = str(arguments.get("message") or arguments.get("question") or "")
        if not message and receipt is not None:
            message = receipt.stdout_excerpt
        payload = {
            "schema_version": "0.1",
            "run_id": self.store.run_id,
            "task_id": state.get("task_id"),
            "task_source": state.get("task_source"),
            "status": "done",
            "goal": brief.get("goal"),
            "step": int(state.get("step", 0) or 0),
            "final_action": action,
            "final_message": message,
            "final_verify": verify.to_dict() if verify is not None else None,
            "active_checkpoint_id": state.get("active_checkpoint_id"),
            "reflect_report": result.report_pointer,
            "pointers": {
                "brief": "l1/brief.json",
                "briefing": "l1/briefing.json",
                "delivery": DELIVERY_REL,
                "reflect_report": result.report_pointer,
            },
            "created_at": now_iso(),
        }
        self.store.write_json(DELIVERY_REL, payload)
        return DELIVERY_REL

    def handle_reflect(self, ctx: Ctx) -> Transition:
        state = ctx.state
        inputs = {
            "run_id": self.store.run_id,
            "task_id": state.get("task_id"),
            "trigger": "final",
            "final_verify": self._final_verify_payload(),
            "verify_results": self._load_all_verifies(),
        }
        result = run_reflect(self.store, inputs, self.config, llm=ctx.llm, tracer=self.tracer)
        if result.next_state == "done":
            delivery = self._write_delivery(ctx, result)
            refs = list(dict.fromkeys([delivery] + list(result.refs)))
            return Transition(to="done", refs=refs, event="reflect_done")
        patch = {
            "flags": {
                "pause_reason": (result.error or "reflect_paused")[:300],
                "pause_requested": True,
            }
        }
        return Transition(to="paused", state_patch=patch, refs=list(result.refs), event="reflect_paused")


def build_stack(
    config: Config,
    store: RunStore,
    tracer: Tracer,
    llm: Any,
    *,
    user: UserPort | None = None,
    interaction: Any = None,
    tools: ToolRegistry | None = None,
    work_root: Path | str | None = None,
    task_source: str = "interactive",
    task_id: str | None = None,
) -> TaskStack:
    return TaskStack(
        config=config,
        store=store,
        tracer=tracer,
        llm=llm,
        user=user,
        interaction=interaction,
        tools=tools,
        work_root=Path(work_root) if work_root is not None else None,
        task_source=task_source,
        task_id=task_id,
    )


def seed_paths_for_run(store: RunStore) -> None:
    """Initialize an empty path library without external retail seeds."""
    if store.path("memory/paths.json").exists():
        return
    fp.save_paths(store, [])


def _seed_tracer_meter(tracer: Tracer, store: RunStore, state: dict[str, Any]) -> None:
    totals = state.get("usage") if isinstance(state.get("usage"), dict) else {}
    by_purpose = None
    try:
        metrics = store.read_json("metrics.json", default=None)
        if isinstance(metrics, dict):
            by_purpose = metrics.get("by_purpose")
    except Exception:
        by_purpose = None
    tracer.meter.seed(totals, by_purpose if isinstance(by_purpose, dict) else None)


def _make_ctx(
    stack: TaskStack,
    state: dict[str, Any],
    llm_wrapper: BudgetedLLM,
    *,
    user: UserPort | None,
    interaction: Any,
    tools: ToolRegistry | None,
) -> Ctx:
    return Ctx(
        state=state,
        run_dir=stack.store.root,
        store=stack.store,
        config=stack.config,
        llm=llm_wrapper,
        tools=stack.tools,
        stack=stack,
        user=user,
        interaction=interaction,
        tracer=stack.tracer,
    )


def run_task(
    config: Config,
    llm: Any,
    store: RunStore,
    tracer: Tracer,
    user: UserPort,
    *,
    interaction: Any = None,
    tools: ToolRegistry | None = None,
    work_root: Path | str | None = None,
    task_source: str = "interactive",
    task_id: str | None = None,
    entry: str = "boot_intake",
    max_transitions: int = DEFAULT_MAX_TRANSITIONS,
    max_llm_calls: int = DEFAULT_MAX_LLM_CALLS,
    max_wall_sec: float = DEFAULT_MAX_WALL_SEC,
    seed_paths: bool = True,
    state: dict[str, Any] | None = None,
    clock: Callable[[], float] | None = None,
    now_fn: Callable[[], str] | None = None,
) -> RunOutcome:
    stack = build_stack(
        config,
        store,
        tracer,
        llm,
        user=user,
        interaction=interaction,
        tools=tools,
        work_root=work_root,
        task_source=task_source,
        task_id=task_id,
    )
    with RunLock(store.root):
        current_state = state if isinstance(state, dict) else read_state(store)
        if current_state is None:
            current_state = init_state(
                run_id=store.run_id,
                config=config,
                task_source=task_source,
                task_id=task_id,
                entry=entry,
                now=(now_fn or now_iso)(),
            )
        _seed_tracer_meter(tracer, store, current_state)
        if seed_paths:
            seed_paths_for_run(store)
        tracer.meter.flush(store)
        initial_usage = current_state.get("usage") if isinstance(current_state.get("usage"), dict) else {}
        try:
            initial_calls = int(initial_usage.get("llm_calls", 0) or 0)
        except (TypeError, ValueError):
            initial_calls = 0
        llm_wrapper = BudgetedLLM(llm, config=config, max_calls=max_llm_calls, initial_calls=initial_calls)
        stack.llm = llm_wrapper
        ctx = _make_ctx(
            stack,
            current_state,
            llm_wrapper,
            user=user,
            interaction=interaction if interaction is not None else stack.interaction,
            tools=tools,
        )
        save_state(ctx)
        return run_machine(
            ctx,
            stack.handlers(),
            entry=entry,
            max_transitions=max_transitions,
            max_llm_calls=max_llm_calls,
            max_wall_sec=max_wall_sec,
            clock=clock,
            now_fn=now_fn,
        )


def resume_task(
    config: Config,
    llm: Any,
    store: RunStore,
    tracer: Tracer,
    user: UserPort,
    *,
    answer: str | None = None,
    interaction: Any = None,
    tools: ToolRegistry | None = None,
    work_root: Path | str | None = None,
    max_transitions: int = DEFAULT_MAX_TRANSITIONS,
    max_llm_calls: int = DEFAULT_MAX_LLM_CALLS,
    max_wall_sec: float = DEFAULT_MAX_WALL_SEC,
    clock: Callable[[], float] | None = None,
    now_fn: Callable[[], str] | None = None,
) -> RunOutcome:
    stack = build_stack(
        config,
        store,
        tracer,
        llm,
        user=user,
        interaction=interaction,
        tools=tools,
        work_root=work_root,
        task_source="interactive",
    )
    with RunLock(store.root):
        state = resume_state(store, answer=answer, tracer=tracer, now=(now_fn or now_iso)())
        stack.task_source = str(state.get("task_source") or "interactive")
        stack.task_id = state.get("task_id")
        _seed_tracer_meter(tracer, store, state)
        tracer.meter.flush(store)
        initial_usage = state.get("usage") if isinstance(state.get("usage"), dict) else {}
        try:
            initial_calls = int(initial_usage.get("llm_calls", 0) or 0)
        except (TypeError, ValueError):
            initial_calls = 0
        llm_wrapper = BudgetedLLM(llm, config=config, max_calls=max_llm_calls, initial_calls=initial_calls)
        stack.llm = llm_wrapper
        ctx = _make_ctx(
            stack,
            state,
            llm_wrapper,
            user=user,
            interaction=interaction if interaction is not None else stack.interaction,
            tools=tools,
        )
        return run_machine(
            ctx,
            stack.handlers(),
            entry=str(state.get("current_state") or "boot_intake"),
            max_transitions=max_transitions,
            max_llm_calls=max_llm_calls,
            max_wall_sec=max_wall_sec,
            clock=clock,
            now_fn=now_fn,
        )


def format_trace_line(record: dict[str, Any]) -> str:
    seq = record.get("seq")
    step = record.get("step", 0)
    event = record.get("event", "?")
    state_from = record.get("state_from") or "-"
    state_to = record.get("state_to") or "-"
    refs = record.get("refs") or []
    refs_text = ",".join(str(item) for item in refs) if refs else "-"
    return f"{str(seq).rjust(4)} step={step} {event} {state_from}->{state_to} refs={refs_text}"


__all__ = [
    "CliInteractionPort",
    "TaskStack",
    "build_stack",
    "format_trace_line",
    "resume_task",
    "run_task",
    "seed_paths_for_run",
]
