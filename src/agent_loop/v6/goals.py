"""Pure goal graph and transition rules. No model, filesystem or tool access."""
from __future__ import annotations

from dataclasses import asdict, dataclass, field


class Rejected(ValueError):
    """A command failed its preconditions; the caller must discard the draft."""


def require(condition, reason):
    if not condition:
        raise Rejected(reason)


def text(value):
    return isinstance(value, str) and bool(value.strip())


def names(values):
    return isinstance(values, list) and all(map(text, values)) and len(set(values)) == len(values)


@dataclass
class Goal:
    id: str
    objective: str
    checks: list[str]
    needs: list[str] = field(default_factory=list)
    permissions: list[str] = field(default_factory=list)
    parent: str | None = None
    version: int = 1
    status: str = "created"
    evidence: dict[str, str] = field(default_factory=dict)
    verdict: dict[str, bool] = field(default_factory=dict)
    reason: str = ""
    answer: str = ""
    inputs: dict[str, int] = field(default_factory=dict)


@dataclass
class Task:
    objective: str
    checks: list[str]
    permissions: list[str]
    constraints: list[str]
    max_depth: int = 3
    max_calls: int = 30
    max_steps: int = 120
    calls: int = 0
    steps: int = 0
    revision: int = 0
    route: int = 0
    phase: str = "intake"
    goals: dict[str, Goal] = field(default_factory=dict)
    stack: list[str] = field(default_factory=list)
    history: list[dict] = field(default_factory=list)
    reason: str = ""
    resume_at: str = ""
    delivery: str = ""

    def __post_init__(self):
        require(text(self.objective) and names(self.checks) and self.checks, "task contract")
        require(names(self.permissions) and names(self.constraints), "task scope")
        require(all(type(n) is int and n > 0 for n in
                    (self.max_calls, self.max_steps, self.max_depth)), "positive budgets required")

    @classmethod
    def restore(cls, data):
        goals = {key: Goal(**row) for key, row in data["goals"].items()}
        task = cls(**{**data, "goals": goals})
        task.validate()
        return task

    def children(self, parent):
        return [g for g in self.goals.values() if g.parent == parent and g.status != "cancelled"]

    def next_version(self, key):
        return 1 + max((h["goals"][key]["version"] for h in self.history
                        if key in h.get("goals", {})), default=0)

    def validate(self):
        require(self.phase in {"intake", "lookup", "plan", "select", "execute", "waiting",
                               "reassess", "final_verify", "deliver", "done", "failed",
                               "cancelled", "paused"}, "invalid task phase")
        require(0 <= self.calls <= self.max_calls and 0 <= self.steps <= self.max_steps, "invalid counters")
        require(len(self.stack) <= self.max_depth, "goal depth exceeded")
        parent = None
        for key in self.stack:
            require(key in self.goals and self.goals[key].parent == parent, "invalid goal stack")
            parent = key
        live = [g.id for g in self.goals.values() if g.status in ("active", "verifying", "blocked")]
        require(len(live) <= 1 and (not live or self.stack[-1:] == live), "multiple execution owners")
        phase = self.resume_at if self.phase == "paused" else self.phase
        if phase == "execute":
            require(live and self.goals[live[0]].status in ("active", "verifying"), "no execution owner")
        if phase == "done":
            require(text(self.delivery), "missing delivery receipt")
        if phase in ("final_verify", "deliver", "done"):
            require(self.children(None) and all(g.status == "completed" for g in self.children(None)),
                    "open goals in finalization")
        for key, g in self.goals.items():
            require(key == g.id and text(key) and text(g.objective), "invalid goal identity")
            require(type(g.version) is int and g.version > 0, "invalid goal version")
            require(names(g.checks) and g.checks and names(g.needs) and names(g.permissions), "invalid goal contract")
            if g.status == "cancelled":
                continue
            require(g.status in {"created", "waiting", "ready", "active", "suspended", "blocked",
                                 "verifying", "completed", "failed"}, "unknown goal state")
            require(g.parent is None or (g.parent in self.goals and self.goals[g.parent].status != "cancelled"),
                    "invalid parent")
            ancestor = g
            depth = 1
            while ancestor.parent is not None:
                depth += 1
                require(depth <= self.max_depth and ancestor.parent in self.goals, "invalid hierarchy")
                ancestor = self.goals[ancestor.parent]
            if g.status == "suspended":
                require(key in self.stack and self.children(key), "orphan suspended goal")
            owner = self.goals[g.parent] if g.parent else self
            require(set(g.permissions) <= set(owner.permissions), "permission escalation")
            require(all(n in self.goals and self.goals[n].parent == g.parent
                        and self.goals[n].status != "cancelled" for n in g.needs), "unknown or cross-scope dependency")
            if g.status == "completed":
                require(self.passed(g), "completed without proof")
                require(all(self.goals[n].version == g.inputs.get(n)
                            and self.goals[n].status == "completed"
                            for n in g.needs + [c.id for c in self.children(key)]), "stale inputs")
        for parent in [None, *self.goals]:
            group = self.children(parent)
            if not group:
                continue
            needed = self.goals[parent].checks if parent else self.checks
            require(set(needed) <= {c for g in group for c in g.checks}, "uncovered acceptance checks")
            pending = {g.id: set(g.needs) for g in group}
            while pending:
                ready = {k for k, deps in pending.items() if not deps}
                require(ready, "dependency cycle")
                pending = {k: v - ready for k, v in pending.items() if k not in ready}

    @staticmethod
    def passed(g):
        return all(text(g.evidence.get(c)) and g.verdict.get(c) is True for c in g.checks)

    def add_group(self, specs, parent=None):
        require(isinstance(specs, list) and specs, "empty plan")
        for spec in specs:
            require(isinstance(spec, dict) and {"id", "objective", "checks"} <= spec.keys()
                    <= {"id", "objective", "checks", "permissions", "needs"}, "invalid goal fields")
            require(text(spec["id"]) and spec["id"] not in self.goals, "duplicate or missing id")
            g = Goal(**spec, parent=parent, version=self.next_version(spec["id"]))
            self.goals[g.id] = g
        self.phase = "select"
        self.validate()
        self.route += 1
        self.refresh()

    def refresh(self):
        for g in self.goals.values():
            if g.status in ("created", "ready", "waiting"):
                available = all(self.goals[n].status == "completed" for n in g.needs)
                g.status = "ready" if available else "waiting"

    def select(self):
        self.refresh()
        parent = self.stack[-1] if self.stack else None
        group = self.children(parent)
        ready = next((g for g in group if g.status == "ready"), None)
        if ready:
            self.stack.append(ready.id)
            ready.inputs = {n: self.goals[n].version for n in ready.needs}
            ready.status = "active"
            children = self.children(ready.id)
            if any(g.status != "completed" for g in children):
                ready.status = "suspended"
                self.phase = "select"
            else:
                ready.inputs.update({g.id: g.version for g in children})
                self.phase = "execute"
        elif group and all(g.status == "completed" for g in group):
            if parent:
                g = self.goals[parent]
                g.status = "active"
                g.inputs.update({child.id: child.version for child in group})
                self.phase = "execute"
            else:
                self.phase = "final_verify"
        else:
            self.phase, self.reason = "waiting", "no ready goal"

    def revise(self, key, objective, reason):
        """Invalidate consumers and ancestors. Preserve verified independent siblings."""
        require(text(key) and key in self.goals and self.goals[key].status != "cancelled", "unknown revision target")
        require(text(objective) and text(reason), "revision needs objective and reason")
        dirty = {key}
        while True:
            more = {g.id for g in self.goals.values() if dirty.intersection(g.needs)}
            more.update(self.goals[k].parent for k in dirty if self.goals[k].parent)
            if more <= dirty:
                break
            dirty |= more
        # Descendants of an explicitly replaced goal or changed input need a fresh split.
        replaced = {key} | {k for k in dirty if dirty.intersection(self.goals[k].needs)}
        retired = set()
        while True:
            more = {g.id for g in self.goals.values() if g.parent in (replaced | retired)}
            if more <= retired:
                break
            retired |= more
        if self.phase == "waiting" and self.stack:
            require(self.stack[-1] in dirty | retired, "resolve outstanding blocker first")
        for g in self.goals.values():
            if g.status == "cancelled":
                continue
            if g.id in dirty | retired:
                self.history.append({"reason": reason, "goal": asdict(g)})
                g.version += 1
                g.status = "cancelled" if g.id in retired else "waiting"
                g.evidence, g.verdict, g.inputs = {}, {}, {}
                g.answer = g.reason = ""
            elif g.id in self.stack:
                g.status = "waiting"
        self.goals[key].objective = objective
        self.stack.clear()
        self.route += 1
        self.reason, self.resume_at = "", ""
        self.phase = "select"
        self.refresh()

    def replan(self, data):
        """Host-approved global change. The old graph remains auditable but grants no credit."""
        require(self.phase not in ("paused", "intake", "lookup"), "cannot replace route now")
        require(text(data.get("reason")) and text(data.get("objective")), "missing change rationale")
        scope = data.get("permissions", self.permissions)
        constraints = data.get("constraints", self.constraints)
        require(names(scope) and set(scope) <= set(self.permissions), "permission escalation")
        require(names(constraints) and set(self.constraints) <= set(constraints), "constraint removed")
        self.history.append({"route": self.route, "reason": data["reason"], "objective": self.objective,
                             "constraints": self.constraints, "permissions": self.permissions,
                             "goals": {k: asdict(g) for k, g in self.goals.items()}})
        self.goals.clear()
        self.stack.clear()
        self.permissions, self.constraints = scope, constraints
        self.objective = data["objective"]
        self.phase, self.reason = "lookup", ""

    def merge(self, ids, spec, reason):
        """Combine pending siblings without dropping prerequisites or checks."""
        require(names(ids) and len(ids) >= 2 and text(reason), "merge needs distinct goals and reason")
        require(all(k in self.goals for k in ids), "unknown goal")
        group = [self.goals[k] for k in ids]
        parent = group[0].parent
        require(all(g.parent == parent and g.status in ("ready", "waiting")
                    and not g.inputs and not self.children(g.id) for g in group), "merge pending siblings only")
        key = spec["id"]
        require(text(key) and key not in self.goals and text(spec["objective"]), "invalid merged id or objective")
        deps = list(dict.fromkeys(n for g in group for n in g.needs if n not in ids))
        checks = list(dict.fromkeys(c for g in group for c in g.checks))
        # A combined stage must not inherit authority beyond either source stage.
        scope = sorted(set.intersection(*(set(g.permissions) for g in group)))
        for g in group:
            g.status, g.reason = "cancelled", reason
        for g in self.goals.values():
            if g.status != "cancelled" and set(ids).intersection(g.needs):
                g.needs = list(dict.fromkeys(key if n in ids else n for n in g.needs))
                g.version += 1
        self.goals[key] = Goal(key, spec["objective"], checks, deps, scope, parent,
                               version=self.next_version(key))
        self.route += 1
        self.refresh()

    def transition(self, op, data):
        """Apply one event to an isolated draft. Runtime-only events are gated by Session."""
        require(self.phase not in ("done", "failed", "cancelled"), "terminal task")
        reason = data.get("reason", "")
        if op == "cancel":
            require(text(reason), "cancellation reason required")
            for g in self.goals.values():
                if g.status not in ("completed", "failed", "cancelled"):
                    g.status, g.reason = "cancelled", reason
            self.stack.clear()
            self.phase, self.reason = "cancelled", reason
        elif op == "pause":
            require(self.phase != "paused" and text(reason), "invalid pause")
            self.resume_at, self.phase, self.reason = self.phase, "paused", reason
        elif op == "resume":
            require(self.phase == "paused", "task is not paused")
            for key in ("max_calls", "max_steps"):
                value = data.get(key, getattr(self, key))
                require(type(value) is int and value >= getattr(self, key), "cannot shrink budget")
                setattr(self, key, value)
            require(self.steps < self.max_steps and
                    (self.reason != "call budget" or self.calls < self.max_calls), "budget exhausted")
            self.phase, self.resume_at, self.reason = self.resume_at, "", ""
        elif op == "revise":
            require(self.phase != "paused", "resume before revising")
            if "version" in data:
                require(text(data["goal"]) and data["goal"] in self.goals
                        and self.goals[data["goal"]].version == data["version"], "stale goal revision")
            self.revise(data["goal"], data["objective"], reason)
        elif op == "replan":
            self.replan(data)
        elif op == "merge" and self.phase in ("select", "reassess"):
            self.merge(data["ids"], data["target"], reason)
        elif op == "start" and self.phase == "intake":
            self.phase = "lookup"
        elif op == "lookup" and self.phase == "lookup":
            require(text(data.get("result")), "lookup result required")
            self.phase = "plan"
        elif op == "plan" and self.phase == "plan":
            self.add_group(data["goals"])
        elif op == "select" and self.phase == "select":
            self.select()
        elif op == "reassess" and self.phase == "reassess":
            require(text(reason), "reassessment needs reason")
            self.phase = "select"
        elif op == "accept" and self.phase == "final_verify":
            require(all(g.status == "completed" and self.passed(g) for g in self.children(None)),
                    "open goals")
            checks = data["checks"]
            require(isinstance(checks, dict) and all(text(checks.get(c)) for c in self.checks),
                    "task acceptance evidence required")
            self.phase = "deliver"
        elif op == "deliver" and self.phase == "deliver":
            require(text(data.get("receipt")), "missing delivery receipt")
            self.delivery, self.phase = data["receipt"], "done"
        else:
            require(self.stack and self.phase in ("execute", "waiting"), f"{op} invalid in {self.phase}")
            g = self.goals[self.stack[-1]]
            require(data.get("goal") == g.id and type(data.get("version")) is int
                    and data["version"] == g.version, "stale or inactive goal")
            if op == "unblock" and g.status == "blocked":
                require(text(data.get("answer")), "missing resolution")
                g.answer, g.reason, g.status = data["answer"], "", "ready"
                self.stack.pop()
                self.phase, self.reason = "select", ""
            elif op == "verify" and g.status == "verifying":
                verdict = data["verdict"]
                require(isinstance(verdict, dict) and set(verdict) <= set(g.checks)
                        and all(type(v) is bool for v in verdict.values()), "invalid verdict")
                g.verdict = verdict
                if self.passed(g):
                    g.status = "completed"
                    self.stack.pop()
                    self.refresh()
                    self.phase = "reassess"
                else:
                    g.status = "active"
                    g.reason = "missing or failed: " + ", ".join(
                        c for c in g.checks if not g.evidence.get(c) or not verdict.get(c))
            elif op == "split" and g.status == "active":
                require(len(self.stack) < self.max_depth and not self.children(g.id), "split unavailable")
                g.status = "suspended"
                self.add_group(data["goals"], g.id)
            elif op == "submit" and g.status == "active":
                evidence = data["evidence"]
                require(isinstance(evidence, dict) and set(evidence) <= set(g.checks)
                        and all(text(v) for v in evidence.values()), "invalid evidence")
                require(all(c.status == "completed" for c in self.children(g.id)), "open children")
                g.evidence, g.verdict, g.status, g.reason = evidence, {}, "verifying", ""
            elif op in ("block", "fail") and g.status in ("active", "verifying"):
                require(text(reason), "reason required")
                g.status, g.reason = ("blocked" if op == "block" else "failed"), reason
                self.phase, self.reason = "waiting", reason
            elif op == "abandon" and g.status == "failed":
                require(text(reason), "reason required")
                self.phase, self.reason = "failed", reason
                for ancestor in self.stack[:-1]:
                    self.goals[ancestor].status = "failed"
                    self.goals[ancestor].reason = reason
                self.stack.clear()
            else:
                raise Rejected(f"{op} invalid for {g.status}")
