"""Additional V6 continuity checks, separate from the paired live measurements."""
import json

import pytest

from agent_loop.v6.assets import Catalog, dispatch
from agent_loop.v6.goals import Rejected
from agent_loop.v6.session import Session


def test_reuse_across_handoff_revision_and_compaction(tmp_path):
    lib = Catalog(tmp_path / "assets")
    lib.review(lib.seed(["txt", "csv"], write=True))
    s = Session.create(tmp_path, "handoff", objective="inventory", checks=["sample", "report"],
                       constraints=["no overwrite"], permissions=["read", "write"])
    inputs = s.store.root / "l2/inputs"
    inputs.mkdir()
    for name in ("a.txt", "b.csv"):
        (inputs / name).write_bytes(name.encode())
    dispatch(s, "start", {})
    dispatch(s, "lookup", {"result": "inventory"})
    dispatch(s, "plan", {"goals": [
        dict(id="A", objective="sample", checks=["sample"], permissions=["read"]),
        dict(id="B", objective="report", checks=["report"], needs=["A"], permissions=["read", "write"])]})
    dispatch(s, "select", {})
    sample = lib.run(s, ["a.txt"])["evidence"]["txt"]
    dispatch(s, "submit", dict(goal="A", version=1, evidence={"sample": sample}))
    dispatch(s, "verify", dict(goal="A", version=1, verdict={"sample": True}))
    s = Session.open(tmp_path, "handoff")
    dispatch(s, "reassess", {"reason": "pass"})
    dispatch(s, "select", {})
    old = lib.run(s, ["a.txt", "b.csv"], write=True)["approval_required"]
    dispatch(s, "authorize", old)
    dispatch(s, "revise", dict(goal="B", version=1, objective="CSV only", reason="user correction"))
    s = Session.open(tmp_path, "handoff")
    dispatch(s, "select", {})
    with pytest.raises(Rejected):
        dispatch(s, "asset_run", old)
    spec = lib.run(s, ["b.csv"], write=True)["approval_required"]
    dispatch(s, "compact", dict(goal="B", version=2, reason="checkpoint"))
    s = Session.open(tmp_path, "handoff")
    window = s.read()["windows"][json.dumps(["B", 2])][-1]
    assert sample in str(window["handoffs"]) and "no overwrite" in str(window["messages"])
    dispatch(s, "authorize", spec)
    s = Session.open(tmp_path, "handoff")
    result = lib.run(s, ["b.csv"], write=True)
    out, = (s.store.root / "l2/outputs").iterdir()
    assert list(json.loads(out.read_bytes())) == ["b.csv"]
    assert s.read()["task"]["calls"] == 0 and "output" in result["evidence"]
