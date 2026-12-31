"""Cold, mixed and warm inventory runs exercise the actual M3 ledger."""
import json

import pytest

from agent_loop.llm.fake import ScriptedLLM
from agent_loop.v6 import assets
from agent_loop.v6.assets import Catalog, dispatch
from agent_loop.v6.session import Session, Rejected


def start(root, run, files, write=False):
    permissions = ["read", "write"] if write else ["read"]
    checks = sorted({assets.profile(n) for n in files}) + (["output"] if write else [])
    s = Session.create(root, run, objective="inventory", checks=checks,
                       permissions=permissions, constraints=[])
    dispatch(s, "start", {})
    dispatch(s, "lookup", {"result": "inventory"})
    dispatch(s, "plan", {"goals": [dict(id="G", objective="inventory", checks=checks,
                                         permissions=permissions)]})
    dispatch(s, "select", {})
    folder = s.store.root / "l2/inputs"
    folder.mkdir()
    for name in files:
        (folder / name).write_text(run + name, encoding="utf8")
    return s


def probe(req):
    return json.dumps(dict(op="asset_run", data=dict(asset="files.digest@1")))


def accept(s, result):
    dispatch(s, "submit", dict(goal="G", version=1, evidence=result["evidence"]))
    dispatch(s, "verify", dict(goal="G", version=1, verdict=dict.fromkeys(result["evidence"], True)))


def test_cold_partial_warm_and_isolation(tmp_path):
    library = tmp_path / "project"
    cat = Catalog(library)
    first = ["private.txt", "secret.csv"]
    s = start(tmp_path, "cold", first, True)
    llm = ScriptedLLM(probe)
    draft = cat.run(s, first, write=True, llm=llm)
    assert len(llm.requests) == 2 and not (s.store.root / "l2/outputs").exists()
    dispatch(s, "authorize", draft["approval_required"])
    result = cat.run(s, first, write=True)
    with pytest.raises(Rejected):
        cat.extract(s, "G")
    accept(s, result)
    version = cat.extract(s, "G")
    assert cat.extract(s, "G") == version
    assert cat.lookup(["txt"])["rejected"] == {1: "candidate"}
    assert not any(n in json.dumps(cat.cards()) for n in first + ["cold", "approval_required"])
    cat.review(version)
    cat = Catalog(library)
    second = ["other.txt", "new.csv", "unknown.json"]
    s = start(tmp_path, "mixed", second, True)
    model = ScriptedLLM(probe)
    draft = cat.run(s, second, write=True, llm=model)
    assert draft["plan"]["gaps"] == ["json"] and len(model.requests) == 1
    assert "unknown.json" not in model.requests[0].messages[-1].content
    event = next(e for e in s.read()["events"] if e["request"]["op"] == "model")
    assert event["request"]["data"]["probe"]["items"] == ["unknown.json"]
    assert event["outcome"]["proposal"]["data"] == {"asset": "files.digest@1"}
    assert not (s.store.root / "l2/outputs").exists()
    dispatch(s, "authorize", draft["approval_required"])
    result = cat.run(s, second, write=True)
    output, = (s.store.root / "l2/outputs").iterdir()
    assert set(json.loads(output.read_text())) == set(second)
    accept(s, result)
    assert cat.extract(s, "G") == 2
    cat.review(2)
    warm = start(tmp_path, "warm", second, True)
    spec = cat.run(warm, second, write=True)["approval_required"]
    dispatch(warm, "authorize", spec)
    result = cat.run(warm, second, write=True)
    assert warm.read()["task"]["calls"] == 0
    accept(warm, result)
    assert cat.extract(warm, "G") == 2
    cat.review(2, "stable")
    assert cat.cards()[1]["status"] == "stable"


def test_seed_100(tmp_path):
    cat = Catalog(tmp_path / "library")
    cat.review(cat.seed(["txt"]))
    files = [f"item{i}.txt" for i in range(100)]
    s = start(tmp_path, "bulk", files)
    result = Catalog(tmp_path / "library", readonly=True).run(s, files)
    assert len(json.loads(result["manifest"])) == 100
    assert s.read()["task"]["calls"] == 0
    with pytest.raises(Rejected):
        cat.review(1, "stable")


@pytest.mark.parametrize("field", ["environment", "implementation"])
def test_stale_assets(tmp_path, monkeypatch, field):
    cat = Catalog(tmp_path / "library")
    cat.review(cat.seed(["txt"], write=True))
    files = ["a.txt"]
    s = start(tmp_path, "active", files, True)
    spec = cat.run(s, files, write=True)["approval_required"]
    dispatch(s, "authorize", spec)
    monkeypatch.setattr(assets, field, lambda: "changed")
    assert cat.lookup(["txt"])["rejected"] == {1: field}
    with pytest.raises(Rejected, match="changed"):
        cat.run(s, files, write=True)
    assert not (s.store.root / "l2/outputs").exists()
    fresh = start(tmp_path, "fresh", files)
    with pytest.raises(Rejected, match="exploration"):
        cat.run(fresh, files)
    assert not fresh.read().get("operations")


def test_pinned_revocation_and_fallback(tmp_path):
    cat = Catalog(tmp_path / "library")
    cat.review(cat.seed(["txt"]))
    cat.review(cat.seed(["txt", "csv"]))
    s = start(tmp_path, "pinned", ["a.txt"])
    assert cat.run(s, ["a.txt"])["plan"]["hits"]["txt"]["version"] == 2
    cat.review(2, "isolate")
    with pytest.raises(Rejected, match="withdrawn"):
        cat.run(s, ["a.txt"])
    assert cat.lookup(["txt"])["hits"]["txt"]["version"] == 1


def test_bad_script_and_unauthorized_probe(tmp_path):
    cat = Catalog(tmp_path / "library")
    cat.seed(["txt"])
    cards = cat.cards()
    cards[0]["template"]["script"].append("external-command")
    cat.save(cards)
    with pytest.raises(Rejected):
        cat.review(1)
    assert cat.cards()[0]["status"] == "isolated"
    files = ["a.txt"]
    s = start(tmp_path, "scope", files)
    with pytest.raises(Rejected, match="outside probe"):
        cat.run(s, files, llm=ScriptedLLM(['{"op":"submit","data":{}}']))
    assert not s.read().get("operations")


def test_read_hit_is_not_write_route(tmp_path):
    cat = Catalog(tmp_path / "library")
    cat.review(cat.seed(["txt"]))
    files = ["a.txt"]
    s = start(tmp_path, "readonly", files, True)
    result = cat.run(s, files, write=True)
    assert result["plan"]["route_gap"] and not result["plan"]["gaps"]
    assert "approval_required" in result and s.read()["task"]["calls"] == 0
    assert not (s.store.root / "l2/outputs").exists()


def test_no_relabel_after_environment_change(tmp_path, monkeypatch):
    cat = Catalog(tmp_path / "library")
    files = ["a.txt"]
    s = start(tmp_path, "origin", files)
    result = cat.run(s, files, llm=ScriptedLLM(probe))
    accept(s, result)
    monkeypatch.setattr(assets, "environment", lambda: ["other"])
    with pytest.raises(Rejected, match="provenance"):
        cat.extract(s, "G")
    assert not cat.cards()
