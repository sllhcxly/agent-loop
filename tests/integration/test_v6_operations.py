import os
import subprocess
import sys

import pytest

from agent_loop.v6 import operations as ops
from agent_loop.v6.session import Session, Rejected


def send(s, op, data):
    rev = s.read()["task"]["revision"]
    return s.apply(str(rev), rev, op, data)


def start(root, permission="write"):
    s = Session.create(root, "m3", objective="local", checks=["ok"], constraints=[],
                       permissions=[permission])
    send(s, "start", {})
    send(s, "lookup", {"result": "fixture"})
    send(s, "plan", {"goals": [dict(id="G", objective="test", checks=["ok"],
                                    permissions=[permission])]})
    send(s, "select", {})
    return s


WRITE = dict(goal="G", version=1, asset=ops.WRITE, logical_id="first", content="example")
READ = dict(goal="G", version=1, asset=ops.READ, logical_id="batch", items=["a", "b"])


def record(state):
    return next(iter(state["operations"].values()))


def test_partial_only_retries_missing(tmp_path, monkeypatch):
    s = start(tmp_path, "read")
    inputs = s.store.root / "l2/inputs"
    inputs.mkdir()
    (inputs / "a").write_bytes(b"A")
    result = record(send(s, "asset_run", READ))
    assert result["status"] == "partial" and result["items"]["a"]["sha256"] == ops.digest(b"A")
    (inputs / "b").write_bytes(b"B")
    seen = []
    original = ops.fingerprint
    monkeypatch.setattr(ops, "fingerprint", lambda p: seen.append(p.name) or original(p))
    result = record(send(Session.open(tmp_path, "m3"), "asset_run", READ))
    assert result["status"] == "verified" and seen == ["b"]
    with pytest.raises(Rejected):
        send(s, "asset_run", dict(READ, items=["../state.json"]))
    with pytest.raises(Rejected):
        send(s, "authorize", WRITE)


def test_batch_interrupted(tmp_path, monkeypatch):
    s = start(tmp_path, "read")
    inputs = s.store.root / "l2/inputs"
    inputs.mkdir()
    for name in READ["items"]:
        (inputs / name).write_text(name)
    original = ops.fingerprint

    def crash(p):
        if p.name == "b":
            raise KeyboardInterrupt
        return original(p)

    with monkeypatch.context() as patch:
        patch.setattr(ops, "fingerprint", crash)
        with pytest.raises(KeyboardInterrupt):
            send(s, "asset_run", READ)
    s = Session.open(tmp_path, "m3")
    before = record(s.read())["items"]
    assert before["a"]["status"] == "verified" and before["b"]["status"] == "pending"
    after = record(send(s, "asset_run", READ))["items"]
    assert after["a"] == before["a"] and after["b"]["status"] == "verified"


def test_binding_and_duplicates(tmp_path):
    s = start(tmp_path)
    with pytest.raises(Rejected):
        send(s, "asset_run", WRITE)
    send(s, "authorize", WRITE)
    for data in (dict(WRITE, content="changed"), dict(WRITE, version=2), dict(WRITE, path="../x")):
        with pytest.raises(Rejected):
            send(s, "asset_run", data)
    send(s, "revoke", WRITE)
    with pytest.raises(Rejected):
        send(s, "asset_run", WRITE)
    send(s, "authorize", WRITE)
    done = send(s, "asset_run", WRITE)
    assert done == s.apply("7", 7, "asset_run", WRITE)
    assert "reused" in send(s, "asset_run", WRITE)["events"][-1]["outcome"]
    other = dict(WRITE, logical_id="second")
    send(s, "authorize", other)
    result = send(s, "asset_run", other)
    assert len(result["operations"]) == 2 and result["task"]["calls"] == 0
    for entry in result["operations"].values():
        assert len(entry["attempts"]) == 1
        assert (s.store.root / entry["output"]).read_bytes() == b"example"


@pytest.mark.parametrize("mode", ["before", "after", "partial"])
def test_timeout(tmp_path, monkeypatch, mode):
    s = start(tmp_path)
    send(s, "authorize", WRITE)
    original = ops.create_file

    def timeout(path, raw):
        assert s.read()["pending"]
        if mode != "before":
            original(path, raw if mode == "after" else raw[:1])
        raise TimeoutError

    with monkeypatch.context() as patch:
        patch.setattr(ops, "create_file", timeout)
        assert record(send(s, "asset_run", WRITE))["status"] == "unknown"
    s = Session.open(tmp_path, "m3")
    with pytest.raises(Rejected, match="pending write"):
        send(s, "submit", dict(goal="G", version=1, evidence={"ok": "claim"}))
    result = send(s, "reconcile", WRITE)
    if mode == "before":
        assert record(result)["status"] == "absent"
        with pytest.raises(Rejected):
            send(s, "asset_run", WRITE)
        send(s, "authorize", WRITE)
        assert record(send(s, "asset_run", WRITE))["status"] == "verified"
    elif mode == "partial":
        assert result["pending"]
        with pytest.raises(Rejected):
            send(s, "asset_run", WRITE)
    else:
        assert record(result)["status"] == "verified" and "pending" not in result
        assert len(record(send(s, "asset_run", WRITE))["attempts"]) == 1


def test_process_exit_after_creation(tmp_path):
    s = start(tmp_path)
    send(s, "authorize", WRITE)
    program = """
import os, sys
from agent_loop.v6 import operations
from agent_loop.v6.session import Session
s = Session.open(sys.argv[1], 'm3')
original = operations.create_file
def crash(path, raw):
    original(path, raw)
    os._exit(42)
operations.create_file = crash
s.apply('crash', 5, 'asset_run', next(iter(s.read()['operations'].values()))['spec'])
"""
    env = dict(os.environ, PYTHONPATH=os.pathsep.join(sys.path))
    assert subprocess.run([sys.executable, "-c", program, str(tmp_path)], env=env, timeout=15).returncode == 42
    s = Session.open(tmp_path, "m3")
    assert s.read()["pending"]
    result = send(s, "reconcile", WRITE)
    assert record(result)["status"] == "verified"
    assert len(record(result)["attempts"]) == 1


def test_model_cannot_authorize_but_can_use_exact_approval(tmp_path):
    import json
    from agent_loop.llm.fake import ScriptedLLM

    s = start(tmp_path)
    def model(op):
        rev = s.read()["task"]["revision"]
        llm = ScriptedLLM([json.dumps(dict(op=op, data={"asset": ops.WRITE}))])
        return s.apply(str(rev), rev, "model", {"probe": WRITE}, llm=llm)

    with pytest.raises(Rejected):
        model("authorize")
    denied = model("asset_run")
    assert "rejected" in denied["events"][-1]["outcome"]["receipt"]
    assert not (s.store.root / "l2/outputs").exists()
    send(s, "authorize", WRITE)
    result = model("asset_run")
    assert record(result)["status"] == "verified"
    assert s.read()["task"]["calls"] == 3
    assert len(record(model("asset_run"))["attempts"]) == 1


def test_cancel_only_allows_reconciliation(tmp_path, monkeypatch):
    s = start(tmp_path)
    send(s, "authorize", WRITE)
    def timeout(*args):
        raise TimeoutError
    monkeypatch.setattr(ops, "create_file", timeout)
    send(s, "asset_run", WRITE)
    send(s, "cancel", {"reason": "stop"})
    result = send(s, "reconcile", WRITE)
    assert record(result)["status"] == "absent" and result["task"]["phase"] == "cancelled"
    with pytest.raises(Rejected):
        send(s, "asset_run", WRITE)


@pytest.mark.parametrize("extra", [
    {"items": {"f0.bin": "inventory-8"}},
    {"items": ["f0.bin"]},
    {"goal": "G", "version": 1},
    {"logical_id": "overwrite"},
    {"asset": ops.WRITE},
    {"asset": "files.digest@2"},
])
def test_model_cannot_override_host_binding(tmp_path, extra):
    import json
    from agent_loop.llm.fake import ScriptedLLM

    s = start(tmp_path, "read")
    decision = {"op": "asset_run", "data": {"asset": ops.READ, **extra}}
    model = ScriptedLLM([json.dumps(decision)])
    with pytest.raises(Rejected, match="outside probe"):
        s.apply("override", 4, "model", {"probe": READ}, llm=model)
    assert not s.read().get("operations")


def test_model_requires_current_binding_before_dispatch(tmp_path):
    import json
    from agent_loop.llm.fake import ScriptedLLM

    s = start(tmp_path, "read")
    model = ScriptedLLM([json.dumps(dict(op="asset_run", data=READ))])
    with pytest.raises(Rejected, match="stale"):
        s.apply("stale", 4, "model", {"probe": dict(READ, version=2)}, llm=model)
    assert not model.requests
    with pytest.raises(Rejected, match="binding"):
        s.apply("free", 4, "model", llm=model)
    assert not s.read().get("operations")


def test_unversioned_decision_uses_pinned_batch(tmp_path):
    import json
    from agent_loop.llm.fake import ScriptedLLM

    s = start(tmp_path, "read")
    inputs = s.store.root / "l2/inputs"
    inputs.mkdir()
    names = [f"f{i}.bin" for i in range(15)]
    for name in names:
        (inputs / name).write_bytes(name.encode())
    model = ScriptedLLM([json.dumps(dict(op="asset_run", data={"asset": "files.digest"}))])
    spec = dict(READ, items=names)
    result = s.apply("selection", 4, "model", {"probe": spec}, llm=model)
    assert record(result)["spec"] == spec
    assert record(result)["status"] == "verified"
    assert list(record(result)["items"]) == names
    assert s.apply("selection", 4, "model", {"probe": spec}, llm=model) == result
    assert len(model.requests) == 1
