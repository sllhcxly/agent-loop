"""V6 session with durable local operation intents."""
from copy import deepcopy
from dataclasses import asdict
import json

from . import context, operations
from ..store.run_store import RunStore
from .goals import Rejected, Task, require, text

FORMAT = "agent-loop.v6.m3"
MODEL_EVENTS = {"plan", "block", "split", "submit", "fail", "asset_run"}
CONTROL = {"pause", "resume", "cancel", "reconcile"}


class Session:
    def __init__(self, store):
        self.store = store

    @classmethod
    def create(cls, root, run_id, *, context_tokens=16384, **contract):
        require(set(contract) <= {"objective", "checks", "constraints", "permissions",
                                  "max_depth", "max_calls", "max_steps"}, "unknown task field")
        require(type(context_tokens) is int and context_tokens > 1280, "invalid context budget")
        task = Task(**contract)
        store = RunStore.create(root, run_id)
        store.write_json("state.json", {"schema": FORMAT, "run_id": store.run_id,
                                        "context_tokens": context_tokens, "windows": {},
                                        "task": asdict(task), "events": []})
        return cls(store)

    @classmethod
    def open(cls, root, run_id):
        session = cls(RunStore.open(root, run_id))
        session.read()
        return session

    def read(self):
        state = self.store.read_json("state.json")
        require(isinstance(state, dict) and state.get("schema") in (FORMAT, "agent-loop.v6.m2") and state.get("run_id") == self.store.run_id,
                "not a V6 session snapshot")
        try:
            context.validate(state)
            operations.validate(state)
            task = Task.restore(state["task"])
            events = state["events"]
            phase = "intake"
            ids = set()
            calls = steps = 0
            for index, event in enumerate(events, 1):
                req = event["request"]
                require(event["seq"] == index and req["expected"] == index - 1 and
                        req["id"] not in ids and event["from"] == phase, "broken event chain")
                ids.add(req["id"])
                phase = event["to"]
                if req["op"] not in CONTROL and "paused" not in event["outcome"]:
                    steps += 1
                    calls += int(req["op"] == "model")
            require(task.revision == len(events) and phase == task.phase and
                    task.calls == calls and task.steps == steps and
                    (not events or events[-1]["stack"] == task.stack), "inconsistent snapshot")
        except (KeyError, TypeError, AttributeError, IndexError) as exc:
            raise Rejected("malformed V6 snapshot") from exc
        return state

    def _commit(self, state, task, request, outcome, *, persist=True):
        state["schema"] = FORMAT
        task.validate()
        task.revision += 1
        state["events"].append({"seq": task.revision, "from": state["task"]["phase"],
                                "to": task.phase, "stack": task.stack.copy(),
                                "request": request, "outcome": outcome})
        state["task"] = asdict(task)
        if persist:
            self.store.write_json("state.json", state)
        return state

    def apply(self, request_id, expected, op, data=None, *, llm=None):
        """Trusted host dispatches events. A model can only propose MODEL_EVENTS."""
        require(text(request_id) and type(expected) is int and text(op), "invalid envelope")
        require(data is None or isinstance(data, dict), "invalid payload")
        request = {"id": request_id, "expected": expected, "op": op, "data": deepcopy(data or {})}
        with operations.session_lock(self.store.root):
            state = self.read()
            for event in state["events"]:
                if event["request"]["id"] == request_id:
                    require(request == event["request"], "request id conflict")
                    return state
            task = Task.restore(state["task"])
            require(expected == task.revision, "stale task revision")
            require(task.phase not in ("done", "cancelled", "failed") or
                    (op == "reconcile" and task.phase == "cancelled"), "terminal task")
            if state.get("pending"):
                require(op in ("reconcile", "cancel"), "pending write requires reconciliation")
            if op not in CONTROL:
                require(task.phase != "paused", "resume before dispatch")
                if op == "model":
                    require(llm is not None and task.phase in ("plan", "execute"), "model unavailable")
                    active = task.goals[task.stack[-1]] if task.stack else None
                    require(not active or active.status == "active", "runtime verification pending")
                limit = None
                if task.steps >= task.max_steps:
                    limit = "step budget"
                elif op == "model" and task.calls >= task.max_calls:
                    limit = "call budget"
                if not limit and op == "model":
                    if "probe" in request["data"]:
                        spec = request["data"]["probe"]
                        require(isinstance(spec, dict), "invalid host binding")
                        operations.bind(state, task, spec)
                    prompt = context.prepare(state, task)
                    if prompt is None:
                        limit = "context budget"
                if limit:
                    task.transition("pause", {"reason": limit})
                    return self._commit(state, task, request, {"paused": limit, "executed": False})
                task.steps += 1
            if op in ("authorize", "revoke", "asset_run", "reconcile"):
                self._commit(state, task, request, {"reserved": True}, persist=False)
                result = operations.execute(self.store, state, task, request)
                state["events"][-1]["outcome"] = result
                self.store.write_json("state.json", state)
                return state
            if op != "model":
                context.host_event(state, task, op, request["data"])
                return self._commit(state, task, request, {"executed": True})

            task.calls += 1
            # Persist the charge before inference. On interruption, never repeat the same call id.
            state = self._commit(state, task, request, {"reserved": True})
            candidate = deepcopy(state)
            series = context.current(candidate, task)
            draft = deepcopy(task)
            response = None
            try:
                response = llm.complete(prompt)
                binding = request["data"].get("probe")
                if binding is not None:
                    # The host pins exactly one implementation. Never resolve "latest".
                    pinned = binding["asset"]
                    allowed = (pinned, pinned.partition("@")[0])
                    require(not response.tool_calls and json.loads(response.text) in [
                        {"op": "asset_run", "data": {"asset": name}} for name in allowed
                    ], "outside probe scope")
                if response.tool_calls:
                    proposal = context.tool_turn(series, response, draft, state["context_tokens"] - 1280)
                else:
                    proposal = json.loads(response.text)
                    require(isinstance(proposal, dict) and set(proposal) == {"op", "data"}
                            and text(proposal["op"]) and proposal["op"] in MODEL_EVENTS
                            and isinstance(proposal["data"], dict), "unauthorized model event")
                    if proposal["op"] == "asset_run":
                        require(binding is not None, "host binding required")
                        operations.bind(candidate, draft, binding)
                    else:
                        draft.transition(proposal["op"], proposal["data"])
                    series[-1]["messages"].append({"role": "assistant", "content": response.text})
                draft.validate()
                state = candidate
            except Exception as exc:
                # Rejections are observable and charged, but cannot partially mutate the graph.
                window = context.current(state, task)[-1]
                if response and not response.tool_calls:
                    window["messages"].append({"role": "assistant", "content": response.text})
                error = {"rejected": type(exc).__name__}
                window["messages"].append(context.note(error))
                window["retained"].append(error)
                state["events"][-1]["outcome"] = {"rejected": type(exc).__name__}
                self.store.write_json("state.json", state)
                raise
            state["events"][-1].update(outcome={"proposal": proposal}, to=draft.phase,
                                       stack=draft.stack.copy())
            state["task"] = asdict(draft)
            if proposal["op"] == "asset_run":
                # Never roll back to the pre-call snapshot after an external effect.
                try:
                    command = dict(op="asset_run", data=binding, id=request_id)
                    receipt = operations.execute(self.store, state, draft, command)
                except Rejected as exc:
                    receipt = {"rejected": str(exc)}
                    series[-1]["messages"].append(context.note(receipt))
                state["events"][-1]["outcome"]["receipt"] = receipt
            self.store.write_json("state.json", state)
            return state
