"""Project-scoped inventory assets. Cards are data, never executable source."""
from contextlib import contextmanager
from contextvars import ContextVar
from pathlib import Path
import platform
from tempfile import TemporaryDirectory
from time import time_ns

from ..store.run_store import RunStore
from . import context, operations as ops
from .goals import Task, require
from .session import Session

# Explicit sample profiles. Never copy arbitrary user suffixes into the catalog.
PROFILES = {"txt", "csv", "json", "bin"}
SCRIPT = [ops.READ, "manifest.render@1", ops.WRITE]


_deployment = ContextVar("inventory_deployment", default=None)


@contextmanager
def deployment(label: str):
    """Host-only extra compatibility boundary. Never replace OS or Python checks."""
    require(isinstance(label, str) and label.strip(), "missing deployment label")
    token = _deployment.set(label)
    try:
        yield
    finally:
        _deployment.reset(token)


def environment():
    runtime = [platform.system(), platform.python_version()]
    label = _deployment.get()
    return runtime if label is None else [*runtime, label]


def implementation():
    return ops.digest(Path(ops.__file__).read_bytes() + Path(__file__).read_bytes())


def manifest(items):
    require(items and all(row["status"] == "verified" for row in items.values()), "incomplete input")
    return context.encode({name: {k: row[k] for k in ("bytes", "sha256")}
                           for name, row in items.items()})


def profile(name):
    suffix = Path(name).suffix[1:]
    require(suffix in PROFILES, "unsupported sample profile")
    return suffix


def dispatch(session, op, data, llm=None):
    rev = session.read()["task"]["revision"]
    result = session.apply(f"inventory-{rev}", rev, op, data, llm=llm)
    require(result["task"]["phase"] != "paused", "inventory paused")
    return result


def contract(profiles, write):
    return dict(domain="inventory", profiles=sorted(profiles), environment=environment(),
                implementation=implementation(), script=SCRIPT.copy() if write else [ops.READ],
                route=["digest", "render", "approval", "create"] if write else ["digest"],
                inputs="run-local files", outputs="verified sha256 and byte counts",
                permissions=["read", "write"] if write else ["read"])


def evidence(session, goal_id):
    state = session.read()
    goal = state["task"]["goals"][goal_id]
    require(goal["status"] == "completed", "unaccepted goal")
    rows, outputs = {}, []
    for key in sorted(set(goal["evidence"].values())):
        record = state.get("operations", {}).get(key)
        require(record and record["status"] == "verified", "unverified evidence")
        spec = record["spec"]
        require((spec["goal"], spec["version"]) == (goal_id, goal["version"]), "foreign evidence")
        if spec["asset"] == ops.READ:
            require(not rows.keys() & record["items"].keys(), "ambiguous inputs")
            rows.update(record["items"])
        else:
            require(ops.reconcile(session.store, record) == "verified", "output changed")
            outputs.append(spec["content"])
    require(rows and (not outputs or outputs == [manifest(rows)]), "not an inventory script")
    pins = [event["request"]["data"]["inventory"] for event in state["events"]
            if event["request"]["op"] == "observe" and "inventory" in event["request"]["data"]]
    require(any(pin["binding"]["goal"] == goal_id and pin["binding"]["version"] == goal["version"]
                and set(pin["binding"]["items"]) == set(rows) and pin["binding"]["write"] == bool(outputs)
                and pin["environment"] == environment() and pin["implementation"] == implementation()
                for pin in pins), "missing or stale provenance")
    source = ops.digest(state["run_id"].encode())
    sample = ops.digest(manifest(rows).encode())
    return contract({profile(n) for n in rows}, bool(outputs)), source, sample


def verify_fixture(card, root):
    """Exercise the fixed bindings in a fresh run with synthetic inputs only."""
    write = ops.WRITE in card["script"]
    require(card["profiles"] and set(card["profiles"]) <= PROFILES and
            card == contract(set(card["profiles"]), write), "invalid or stale contract")
    s = Session.create(root, "fixture", objective="inventory", checks=["test"],
                       permissions=card["permissions"], constraints=[])
    dispatch(s, "start", {})
    dispatch(s, "lookup", {"result": "isolated"})
    dispatch(s, "plan", {"goals": [dict(id="G", objective="inventory", checks=["test"],
                                         permissions=card["permissions"])]})
    dispatch(s, "select", {})
    folder = s.store.root / "l2/inputs"
    folder.mkdir()
    items = {}
    for suffix in card["profiles"]:
        for i, raw in enumerate((b"", b"example")):
            name = f"sample{i}.{suffix}"
            (folder / name).write_bytes(raw)
            items[name] = dict(status="verified", bytes=len(raw), sha256=ops.digest(raw))
    spec = dict(goal="G", version=1, logical_id="probe", asset=ops.READ, items=list(items))
    state = dispatch(s, "asset_run", spec)
    receipt = state["events"][-1]["outcome"]
    require(manifest(receipt["items"]) == manifest(items), "digest mismatch")
    require("reused" in dispatch(s, "asset_run", spec)["events"][-1]["outcome"], "duplicate")
    if write:
        output = dict(goal="G", version=1, logical_id="report", asset=ops.WRITE, content=manifest(items))
        dispatch(s, "authorize", output)
        result = dispatch(s, "asset_run", output)["events"][-1]["outcome"]
        require(result["status"] == "verified", "fixture write failed")
    require(dispatch(s, "asset_run", dict(spec, logical_id="missing", items=["missing.txt"]))
            ["events"][-1]["outcome"]["status"] == "partial", "missing file accepted")


class Catalog:
    """Maintenance is host-only. Persistence and locking reuse RunStore."""

    def __init__(self, directory, *, readonly=False):
        root = Path(directory)
        if not readonly:
            root.mkdir(parents=True, exist_ok=True)
        self.store = RunStore(root, "inventory")
        self.readonly = readonly

    def cards(self):
        return self.store.read_json("memory/inventory.json", default=[])

    def save(self, cards):
        require(not self.readonly, "read-only catalog")
        self.store.write_json("memory/inventory.json", cards)

    def _candidate(self, template, source, sample):
        with ops.session_lock(self.store.root):
            cards = self.cards()
            for card in reversed(cards):
                if card["template"] == template and card["status"] != "isolated":
                    card["sources"].setdefault(source, sample)
                    self.save(cards)
                    return card["version"]
            version = len(cards) + 1
            cards.append(dict(version=version, template=template, status="candidate",
                              sources={source: sample}, created=time_ns()))
            self.save(cards)
            return version

    def seed(self, profiles, write=False):
        require(profiles and set(profiles) <= PROFILES, "unsupported profile")
        return self._candidate(contract(set(profiles), write), "seed", "seed")

    def extract(self, session, goal_id):
        return self._candidate(*evidence(session, goal_id))

    def review(self, version, action="verify"):
        require(not self.readonly, "read-only catalog")
        with ops.session_lock(self.store.root):
            cards = self.cards()
            require(type(version) is int and 1 <= version <= len(cards), "unknown version")
            card = cards[version - 1]
            if action == "isolate":
                card.update(status="isolated", reason="host revoked")
            elif action == "stable":
                samples = {v for k, v in card["sources"].items() if k != "seed"}
                require(card["status"] == "verified" and len(samples) >= 2, "need independent variants")
                card.update(status="stable")
            else:
                require(action == "verify" and card["status"] == "candidate", "invalid promotion")
                try:
                    with TemporaryDirectory(dir=self.store.root) as root:
                        verify_fixture(card["template"], root)
                except Exception as exc:
                    card.update(status="isolated", reason=type(exc).__name__)
                    self.save(cards)
                    raise
                card.update(status="verified", verified=time_ns())
            self.save(cards)

    def lookup(self, profiles, write=False):
        hits, rejected = {}, {}
        cards = self.cards()
        for card in reversed(cards):
            t, version = card["template"], card["version"]
            if card["status"] not in ("verified", "stable"):
                rejected[version] = card["status"]
            elif t["environment"] != environment():
                rejected[version] = "environment"
            elif t["implementation"] != implementation():
                rejected[version] = "implementation"
            elif t != contract(set(t["profiles"]), ops.WRITE in t["script"]):
                rejected[version] = "contract"
            else:
                for suffix in set(profiles).intersection(t["profiles"]):
                    if suffix not in hits or (write and ops.WRITE in t["script"] and
                                               not hits[suffix]["write"]):
                        hits[suffix] = dict(version=version, write=ops.WRITE in t["script"])
        gaps = sorted(set(profiles) - hits.keys())
        route = next((c["version"] for c in reversed(cards)
            if write and c["version"] not in rejected and ops.WRITE in c["template"]["script"]
            and set(profiles) <= set(c["template"]["profiles"])), None)
        if route:
            hits = {suffix: dict(version=route, write=True) for suffix in profiles}
        route_gap = write and route is None
        return dict(hits=hits, gaps=gaps, route=route, route_gap=route_gap, rejected=rejected)

    def run(self, session, items, *, write=False, llm=None, batch="inventory"):
        """Run a pinned route. Return an unexecuted write spec for explicit host approval."""
        state = session.read()
        task = Task.restore(state["task"])
        require(task.phase == "execute" and task.stack, "active inventory goal required")
        goal = task.goals[task.stack[-1]]
        scope = dict(goal=goal.id, version=goal.version)
        ops.bind(state, task, dict(scope, asset=ops.READ, logical_id=batch, items=items))
        require(not write or "write" in goal.permissions, "write unavailable")
        groups = {}
        for name in items:
            groups.setdefault(profile(name), []).append(name)
        binding = dict(scope, batch=batch, items=items, write=write)
        previous = [e["request"]["data"]["inventory"] for e in state["events"]
                    if e["request"]["op"] == "observe" and "inventory" in e["request"]["data"]]
        pin = next((p for p in previous if p["binding"] == binding), None)
        if pin is None:
            plan = self.lookup(groups, write)
            pin = dict(binding=binding, plan=plan, environment=environment(), implementation=implementation())
            dispatch(session, "observe", dict(scope, inventory=pin, content=context.encode(plan)))
        plan = pin["plan"]

        def check():
            require(pin["environment"] == environment() and pin["implementation"] == implementation(),
                    "execution environment changed")
            cards = self.cards()
            for suffix, hit in plan["hits"].items():
                card = cards[hit["version"] - 1]
                t = card["template"]
                require(card["status"] in ("verified", "stable") and suffix in t["profiles"]
                        and t == contract(set(t["profiles"]), hit["write"]), "pinned asset withdrawn")

        rows, intents = {}, {}
        for suffix, names in groups.items():
            check()
            spec = dict(scope, asset=ops.READ, logical_id=f"{batch}:read:{suffix}", items=names)
            state = session.read()
            key = ops.bind(state, task, spec)
            entry = state.get("operations", {}).get(key)
            if entry:
                require(entry["spec"] == spec, "batch binding changed")
            if not entry or entry["status"] != "verified":
                if suffix in plan["hits"]:
                    state = dispatch(session, "asset_run", spec)
                else:
                    require(llm is not None, "uncovered input requires exploration")
                    dispatch(session, "observe", dict(scope, content=context.encode(
                        {"gap": suffix, "count": len(names),
                         "instruction": "Choose a bound operation for SHA256 and size. Available: files.digest@1. Return only op=asset_run and data with only asset."})))
                    state = dispatch(session, "model", {"probe": spec}, llm)
                entry = state["operations"][key]
            require(entry["status"] == "verified", "incomplete batch")
            rows.update(entry["items"])
            intents[suffix] = key
        result = dict(plan=plan, evidence=intents, manifest=manifest(rows))
        if write:
            check()
            output = dict(scope, asset=ops.WRITE, logical_id=f"{batch}:create", content=result["manifest"])
            key = ops.bind(state, task, output)
            record = state["operations"].get(key)
            if not record or record["status"] in ("absent", "revoked"):
                result["approval_required"] = output
                return result
            require(record["spec"] == output, "changed output")
            if record["status"] == "authorized":
                check()
                state = dispatch(session, "asset_run", output)
                record = state["operations"][key]
            require(record["status"] == "verified", "write requires reconciliation or approval")
            intents["output"] = key
        return result
