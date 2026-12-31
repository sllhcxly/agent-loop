"""End-to-end evidence checks, independent of the presentation's counters."""

import hashlib
import importlib.util
import json
from pathlib import Path
import re
import socket

import pytest

from agent_loop.__main__ import main
from agent_loop.examples.lifecycle import select_operation
from agent_loop.examples.report import render
from agent_loop.llm.fake import ScriptedLLM
from agent_loop.v6 import assets, inventory
from agent_loop.v6.goals import Rejected
from agent_loop.v6.session import Session


@pytest.fixture(scope="module")
def demo(tmp_path_factory):
    root = tmp_path_factory.mktemp("rounds")
    with pytest.MonkeyPatch.context() as patch:

        def offline(*args, **kwargs):
            pytest.fail("unexpected network request")

        patch.setattr(socket.socket, "connect", offline)
        patch.setattr(socket, "getaddrinfo", offline)
        patch.setenv("AGENT_LOOP_LLM_BASE_URL", "http://unused.invalid")
        from contextlib import redirect_stdout
        from io import StringIO

        output = StringIO()
        with redirect_stdout(output):
            assert main(["lifecycle", "--runs-dir", str(root), "--json"]) == 0
        data = json.loads(output.getvalue())
    directory = Path(data["root"])
    assert directory.parent == root.resolve()
    assert json.loads((directory / "summary.json").read_bytes()) == data["rounds"]
    return directory, data["rounds"]


def test_decisions_only_for_missing_profiles(demo):
    root, rows = demo
    assert [r["decisions"] for r in rows] == [2, 0, 1, 0, 3, 0]
    assert [r["plan"]["route"] for r in rows] == [None, 1, None, 2, None, 3]
    assert rows[2]["probes"] == [["extend.json"]]
    assert set(rows[2]["plan"]["hits"]) == {"txt", "csv"}
    for row in rows:
        session = Session.open(root, row["name"])
        state = session.read()
        assert state["task"]["phase"] == "done"
        events = [e for e in state["events"] if e["request"]["op"] == "model"]
        assert len(events) == row["decisions"]
        for e in events:
            assert e["outcome"]["proposal"]["data"] == {"asset": "files.digest@1"}
            assert e["request"]["data"]["probe"]["items"] in row["probes"]


def test_each_write_has_new_authorization_and_fresh_hashes(demo):
    root, rows = demo
    for row in rows:
        session = Session.open(root, row["name"])
        state = session.read()
        approvals = [e for e in state["events"] if e["request"]["op"] == "authorize"]
        assert len(approvals) == 1
        (output,) = (session.store.root / "l2/outputs").iterdir()
        assert output == root / row["output"]
        expected = {
            p.name: dict(
                bytes=p.stat().st_size,
                sha256=hashlib.sha256(p.read_bytes()).hexdigest(),
            )
            for p in (session.store.root / "l2/inputs").iterdir()
        }
        assert expected == json.loads(output.read_bytes())
        assert all(f.startswith(row["name"] + ".") for f in expected)
        assert row["writes"] == 1


def test_promotion_and_environment_rollback(demo):
    root, rows = demo
    assert [r["transitions"] for r in rows] == [
        ["candidate", "verified"],
        ["verified", "stable"],
    ] * 3
    assert [r["samples"] for r in rows] == [1, 2] * 3
    assert rows[4]["plan"]["rejected"] == {"1": "environment", "2": "environment"}
    assert not rows[4]["plan"]["hits"]
    catalog = assets.Catalog(root / "catalog", readonly=True)
    assert [c["status"] for c in catalog.cards()] == ["stable"] * 3
    assert "discover.txt" not in json.dumps(catalog.cards())
    for label, expected in [("A", 2), ("B", 3), ("A", 2)]:
        with assets.deployment(label):
            assert catalog.lookup(["csv", "txt", "json"], True)["route"] == expected
    assert catalog.lookup(["txt"], True)["route"] is None


def test_report_links_and_languages(demo):
    root, rows = demo
    for lang, word in [("zh", "脚本决策"), ("en", "Scripted decisions")]:
        assert word in render(root, rows, lang)
        html = (root / "report.html").read_text(encoding="utf8")
        assert word in html and html.count("<article>") == 6
        assert "<script" not in html and "https://" not in html
        links = re.findall('href="([^"]+)"', html)
        assert len(links) == 8
        assert all((root / path).is_file() for path in links)


def test_deployment_scope_restored_on_error():
    original = assets.environment()
    with assets.deployment("A"):
        with pytest.raises(RuntimeError), assets.deployment("B"):
            assert assets.environment() == original + ["B"]
            raise RuntimeError("cancel")
        assert assets.environment() == original + ["A"]
    assert assets.environment() == original
    with pytest.raises(Rejected), assets.deployment(" "):
        pass


def test_environment_changes_during_approval(tmp_path):
    catalog = assets.Catalog(tmp_path / "catalog")
    s = Session.create(
        tmp_path,
        "pinned",
        objective="Inventory",
        checks=["txt", "output"],
        permissions=["read", "write"],
        constraints=[],
    )
    folder = s.store.root / "l2/inputs"
    folder.mkdir()
    (folder / "a.txt").write_bytes(b"one")
    inventory.begin(s, ["txt", "output"], ["read", "write"])
    with assets.deployment("A"):
        catalog.review(catalog.seed(["txt"], write=True))
        spec = catalog.run(s, ["a.txt"], write=True)["approval_required"]
        assets.dispatch(s, "authorize", spec)
    with assets.deployment("B"), pytest.raises(Rejected, match="environment changed"):
        catalog.run(Session.open(tmp_path, "pinned"), ["a.txt"], write=True)
    assert not (s.store.root / "l2/outputs").exists()


def test_incomplete_proof_never_dispatches():
    with pytest.raises(Rejected, match="incomplete"):
        inventory.finish(None, ["txt", "output"], {"txt": "receipt"}, "report")


def test_m5_learn_preserves_reuse_and_recovery(tmp_path, monkeypatch):
    path = Path(__file__).resolve().parents[2] / "scripts/m5.py"
    spec = importlib.util.spec_from_file_location("inventory_benchmark", path)
    m5 = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m5)
    monkeypatch.setattr(m5, "HttpLLMClient", lambda cfg: ScriptedLLM(select_operation))
    for case in ("first", "repeat", "variant", "long"):
        m5.trial(tmp_path, case, "learn")
    rows = list(map(json.loads, (tmp_path / "results.jsonl").read_bytes().splitlines()))
    assert all(r["ok"] for r in rows)
    assert [r["calls"] for r in rows] == [2, 0, 1, 1]
    assert rows[-1]["recovered"]
