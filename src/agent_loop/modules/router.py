"""Router: deterministic routing decisions (no LLM dependencies)."""

from __future__ import annotations

import copy
from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Any

from .fastpath import HIT, UNKNOWN, eval_guard, resolve_actions, resolve_candidates

ROUTES = ("fastpath", "think", "fetch")
REASON_CODES = (
    "requirements_changed",
    "failure_escalation",
    "missing_facts",
    "fetch_limit_reached",
    "no_candidate",
    "path_hit",
    "ambiguous_candidates",
    "guard_unknown",
    "path_miss",
    "default_think",
)


def _now_iso() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="milliseconds").replace("+00:00", "Z")


@dataclass
class RouteContext:
    step: int = 0
    requirements_changed: bool = False
    fail_streak: int = 0
    last_failure_signature: str | None = None
    last_verify_passed: bool | None = None
    needs_fetch: bool = False
    fetch_count_this_step: int = 0
    max_fetch_per_step: int = 2
    task_tag: str | None = None
    step_goal_key: str | None = None
    phase: str | None = None
    last_tool: str | None = None
    last_receipt: dict[str, Any] | None = None
    paths: list[dict[str, Any]] = field(default_factory=list)
    brief_version: int | None = None


def _input_tags(ctx: RouteContext) -> list[str]:
    tags: list[str] = []
    if ctx.task_tag:
        tags.append(f"task_tag:{ctx.task_tag}")
    if ctx.step_goal_key:
        tags.append(f"step_goal_key:{ctx.step_goal_key}")
    if ctx.phase:
        tags.append(f"phase:{ctx.phase}")
    if ctx.last_tool:
        tags.append(f"last_tool:{ctx.last_tool}")
    if ctx.brief_version is not None:
        tags.append(f"brief_version:{ctx.brief_version}")
    if ctx.requirements_changed:
        tags.append("requirements_changed")
    if ctx.needs_fetch:
        tags.append("needs_fetch")
    return tags


def _make_decision(
    ctx: RouteContext,
    *,
    route: str,
    reason_code: str,
    candidates: list[str],
    guard_trace: list[dict[str, Any]],
    matched_path_id: str | None,
    matched_actions: list[dict[str, Any]],
    now: str | None,
) -> dict[str, Any]:
    step = int(ctx.step)
    return {
        "decision_id": f"route-{step:04d}-{route}-{reason_code}",
        "step": step,
        "route": route,
        "reason_code": reason_code,
        "input_tags": _input_tags(ctx),
        "candidates": list(candidates),
        "matched_path_id": matched_path_id,
        "matched_actions": matched_actions,
        "guard_trace": guard_trace,
        "ts": now or _now_iso(),
    }


def decide_route(ctx: RouteContext, *, now: str | None = None) -> dict[str, Any]:
    def result(
        route: str,
        reason_code: str,
        *,
        candidates: list[str] | None = None,
        guard_trace: list[dict[str, Any]] | None = None,
        matched_path_id: str | None = None,
        matched_actions: list[dict[str, Any]] | None = None,
    ) -> dict[str, Any]:
        return _make_decision(
            ctx,
            route=route,
            reason_code=reason_code,
            candidates=candidates or [],
            guard_trace=guard_trace or [],
            matched_path_id=matched_path_id,
            matched_actions=matched_actions or [],
            now=now,
        )

    if ctx.requirements_changed:
        return result("think", "requirements_changed")
    if ctx.last_verify_passed is False or int(ctx.fail_streak or 0) >= 2:
        return result("think", "failure_escalation")
    if ctx.needs_fetch:
        limit = ctx.max_fetch_per_step if ctx.max_fetch_per_step is not None else 2
        if int(ctx.fetch_count_this_step or 0) < int(limit):
            return result("fetch", "missing_facts")
        return result("think", "fetch_limit_reached")

    candidates = resolve_candidates(ctx.paths or [], ctx)
    candidate_ids = [entry["path_id"] for entry in candidates]
    if not candidates:
        return result("think", "no_candidate")

    guard_trace: list[dict[str, Any]] = []
    hits: list[tuple[dict[str, Any], list[dict[str, Any]]]] = []
    saw_unknown = False
    for entry in candidates:
        guard = eval_guard(entry, ctx, ctx.last_receipt)
        res = guard["result"]
        failed = list(guard["failed_predicates"])
        resolved_actions: list[dict[str, Any]] | None = None
        if res == HIT:
            ok, resolved, missing = resolve_actions(entry, ctx, ctx.last_receipt)
            if not ok:
                res = UNKNOWN
                failed.extend(f"actions.$ref:{ref}" for ref in missing)
            else:
                resolved_actions = resolved
        guard_trace.append(
            {"path_id": entry["path_id"], "result": res, "failed_predicates": failed}
        )
        if res == HIT and resolved_actions is not None:
            hits.append((entry, resolved_actions))
        elif res == UNKNOWN:
            saw_unknown = True

    if len(hits) == 1:
        entry, resolved_actions = hits[0]
        matched_actions = [
            {
                "tool": action["tool"],
                "arguments": copy.deepcopy(action["arguments"]),
                "success_criterion": copy.deepcopy(entry.get("verify", {})),
            }
            for action in resolved_actions
        ]
        return result(
            "fastpath",
            "path_hit",
            candidates=candidate_ids,
            guard_trace=guard_trace,
            matched_path_id=entry["path_id"],
            matched_actions=matched_actions,
        )
    if len(hits) >= 2:
        return result("think", "ambiguous_candidates", candidates=candidate_ids, guard_trace=guard_trace)
    if saw_unknown:
        return result("think", "guard_unknown", candidates=candidate_ids, guard_trace=guard_trace)
    return result("think", "path_miss", candidates=candidate_ids, guard_trace=guard_trace)


def record_route_trace(tracer: Any, decision: dict[str, Any]) -> None:
    if tracer is None:
        return
    step = int(decision.get("step", 0))
    route = decision.get("route")
    reason = decision.get("reason_code")
    matched_path_id = decision.get("matched_path_id")
    path_id = str(matched_path_id)[:64] if matched_path_id is not None else None
    tracer.emit(
        "route_decision",
        step=step,
        state_from="router",
        state_to=route,
        data={
            "decision_id": str(decision.get("decision_id"))[:80],
            "route": route,
            "reason_code": reason,
            "candidates": [str(c)[:64] for c in decision.get("candidates", [])[:8]],
            "matched_path_id": path_id,
        },
    )
    guard_trace = decision.get("guard_trace") or []
    if guard_trace:
        compact_guard = [
            {
                "path_id": str(item.get("path_id"))[:64],
                "result": item.get("result"),
                "failed": [str(f)[:80] for f in item.get("failed_predicates", [])[:2]],
            }
            for item in guard_trace[:5]
        ]
        tracer.emit(
            "fastpath_guard",
            step=step,
            state_from="router",
            state_to=None,
            data={"guard_trace": compact_guard},
        )
    if route == "fastpath":
        tracer.emit(
            "fastpath_hit",
            step=step,
            state_from="router",
            state_to="fastpath",
            data={"path_id": path_id, "step": step},
        )
    counter = getattr(tracer, "count", None)
    if callable(counter):
        if route == "fastpath":
            counter("fastpath_hits", 1)
        elif reason == "guard_unknown":
            counter("guard_unknowns", 1)
        elif reason == "ambiguous_candidates":
            counter("ambiguous", 1)
        elif reason in {"path_miss", "no_candidate"}:
            counter("fastpath_misses", 1)
