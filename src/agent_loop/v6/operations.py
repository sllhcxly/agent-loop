"""Fixed local capabilities. The trusted host supplies approval and logical IDs."""
from contextlib import contextmanager
from hashlib import sha256
import os
import re

from ..loop.machine import RunLockedError
from . import context
from .goals import names, require, text

READ = "files.digest@1"
WRITE = "files.create@1"


@contextmanager
def session_lock(root):
    """Kernel locks expire even on process termination. Respect legacy run locks."""
    if (root / ".lock").exists():
        raise RunLockedError("legacy run lock")
    with (root / ".v6-lock").open("a+b") as stream:
        stream.seek(0)
        try:
            if os.name == "nt":
                import msvcrt
                msvcrt.locking(stream.fileno(), msvcrt.LK_NBLCK, 1)
            else:
                import fcntl
                fcntl.flock(stream, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError as exc:
            raise RunLockedError("session busy") from exc
        yield


def digest(data):
    return sha256(data).hexdigest()


def bind(state, task, data):
    require(task.phase == "execute" and task.stack, "active goal required")
    goal = task.goals[task.stack[-1]]
    require(goal.status == "active" and data.get("goal") == goal.id and
            type(data.get("version")) is int and data["version"] == goal.version, "stale goal")
    asset = data.get("asset")
    require(asset in (READ, WRITE) and text(data.get("logical_id")), "unknown operation")
    require(("read" if asset == READ else "write") in goal.permissions, "permission denied")
    fields = {"asset", "logical_id", "goal", "version"}
    if asset == READ:
        items = data.get("items")
        require(set(data) == fields | {"items"} and names(items) and 0 < len(items) <= 100,
                "invalid batch")
        for name in items:
            require(re.fullmatch(r"[a-z0-9][a-z0-9_.-]{0,79}", name) and not name.endswith(".")
                    and name.split(".")[0] not in {"con", "prn", "aux", "nul"}
                    and not re.fullmatch(r"(com|lpt)[0-9]", name.split(".")[0]), "invalid input")
    else:
        require(set(data) == fields | {"content"} and text(data.get("content"))
                and len(data["content"].encode()) <= 65536, "invalid output")
    return digest(context.encode([state["run_id"], goal.id, goal.version, data["logical_id"]]).encode())


def path(store, rel):
    expected = store.root / rel
    require(expected.resolve() == expected and not expected.is_symlink(), "redirected path")
    return store.path(rel)


def fingerprint(target):
    stat = target.stat()
    require(target.is_file() and stat.st_nlink == 1 and stat.st_size <= 16 * 1024 * 1024,
            "unsupported file")
    raw = target.read_bytes()
    after = target.stat()
    require(after.st_ino == stat.st_ino and after.st_mtime_ns == stat.st_mtime_ns
            and len(raw) == stat.st_size == after.st_size, "input changed")
    return {"bytes": len(raw), "sha256": digest(raw)}


def create_file(target, raw):
    target.parent.mkdir(parents=True, exist_ok=True)
    with target.open("xb") as out:
        out.write(raw)
        out.flush()
        os.fsync(out.fileno())


def reconcile(store, record):
    try:
        actual = fingerprint(path(store, record["output"]))
    except FileNotFoundError:
        return "absent"
    except (OSError, ValueError):
        return "unknown"
    return "verified" if actual == record["expected"] else "unknown"


def publish(state, task, key, record):
    result = {"intent": key, "asset": record["spec"]["asset"], "status": record["status"],
              "items": record.get("items"), "output": record.get("output"),
              "expected": record.get("expected")}
    result["logical_id"] = record["spec"]["logical_id"]
    result["approval"] = record.get("approval")
    window = context.current(state, task)[-1]
    window["messages"].append(context.note({"receipt": result}))
    # Keep only the latest disposition for this intent across compression.
    window["retained"] = [item for item in window["retained"] if item.get("intent") != key]
    window["retained"].append({**result, "items": None})
    return result


def execute(store, state, task, request):
    """The request and its step charge are durable before the first external effect."""
    data, op = request["data"], request["op"]
    if op == "reconcile" and task.phase == "cancelled":
        key = state.get("pending")
        require(key and state["operations"][key]["spec"] == data, "no matching pending write")
    else:
        key = bind(state, task, data)
    ledger = state.setdefault("operations", {})
    if op == "asset_run" and data["asset"] == WRITE:
        require(key in ledger, "exact approval required")
    record = ledger.setdefault(key, {"spec": data, "status": "new", "attempts": []})
    require(record["spec"] == data, "logical id conflict")
    if op == "authorize":
        require(data["asset"] == WRITE and record["status"] in ("new", "absent", "revoked"),
                "cannot authorize")
        raw = data["content"].encode()
        record.update(approval=request["id"], status="authorized", output=f"l2/outputs/{key}.txt",
                      expected={"bytes": len(raw), "sha256": digest(raw)})
    elif op == "revoke":
        require(record["status"] == "authorized", "no active approval")
        record["status"] = "revoked"
    elif op == "reconcile":
        require(state.get("pending") == key, "no pending write")
        record["status"] = reconcile(store, record)
        if record["status"] != "unknown":
            del state["pending"]
    elif record["status"] == "verified":
        return {"reused": key}
    elif data["asset"] == READ:
        receipts = record.setdefault("items", {})
        for name in data["items"]:
            if receipts.get(name, {}).get("status") == "verified":
                continue
            receipts[name] = {"status": "pending", "request": request["id"]}
            store.write_json("state.json", state)
            try:
                receipts[name].update(fingerprint(path(store, "l2/inputs/" + name)), status="verified")
            except (OSError, ValueError) as exc:
                receipts[name].update(status="failed", error=type(exc).__name__)
            store.write_json("state.json", state)
        record["status"] = ("verified" if all(i["status"] == "verified" for i in receipts.values())
                            else "partial")
    else:
        require(record["status"] == "authorized", "exact approval required")
        target = path(store, record["output"])
        require(not target.exists(), "output already exists")
        record["attempts"].append({"request": request["id"], "approval": record["approval"]})
        state["pending"] = key
        record["status"] = "pending"
        store.write_json("state.json", state)
        try:
            create_file(target, data["content"].encode())
            record["status"] = reconcile(store, record)
        except OSError as exc:
            record["attempts"][-1]["error"] = type(exc).__name__
            record["status"] = "unknown"
        if record["status"] == "verified":
            del state["pending"]
        else:
            record["status"] = "unknown"
    if task.phase == "cancelled":
        return {"intent": key, "status": record["status"]}
    return publish(state, task, key, record)


def validate(state):
    pending = []
    for key, record in state.get("operations", {}).items():
        spec = record["spec"]
        identity = [state["run_id"], spec["goal"], spec["version"], spec["logical_id"]]
        require(key == digest(context.encode(identity).encode()), "invalid intent identity")
        if spec["asset"] == WRITE:
            raw = spec["content"].encode()
            require(record["output"] == f"l2/outputs/{key}.txt" and
                    record["expected"] == {"bytes": len(raw), "sha256": digest(raw)},
                    "invalid output binding")
            require(any(e["request"]["id"] == record["approval"] and
                        e["request"]["op"] == "authorize" and e["request"]["data"] == spec
                        for e in state["events"]), "missing approval")
            if record["status"] in ("pending", "unknown"):
                pending.append(key)
    require(pending == ([state["pending"]] if "pending" in state else []), "invalid pending ledger")
