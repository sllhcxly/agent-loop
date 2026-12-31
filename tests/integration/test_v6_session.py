"""M1 contract tests: all model calls are scripted, all evidence is synthetic."""
import json

import pytest

from agent_loop.__main__ import main
from agent_loop.llm.fake import ScriptedLLM
from agent_loop.loop.machine import RunLock, RunLockedError
from agent_loop.store.run_store import RunStore
from agent_loop.v6.goals import Rejected
from agent_loop.v6.session import Session


def create(root, **limits):
    session = Session.create(root, "test", objective="inventory", checks=["list"],
                             permissions=["read"], constraints=["no writes"], **limits)
    session.apply("start", 0, "start")
    session.apply("lookup", 1, "lookup", {"result": "fixture"})
    return session


def scripted(op, **data):
    return ScriptedLLM([json.dumps({"op": op, "data": data})])


def plan():
    return scripted("plan", goals=[{"id": "G", "objective": "list", "checks": ["list"]}])


def test_cli_block_reopen_change_and_finish(tmp_path, capsys):
    def run(action, *extra):
        return main(["v6", action, "--run-id", "demo", "--runs-dir", str(tmp_path), "--json", *extra])

    assert run("demo") == 0
    first = json.loads(capsys.readouterr().out)
    assert first["task"]["phase"] == "waiting"
    assert first["task"]["goals"]["G2"]["status"] == "blocked"
    assert any(e["stack"] == ["G1", "G1.1"] for e in first["events"])
    assert run("resume") == 2
    assert run("demo") == 2
    assert run("show") == 0
    assert json.loads(capsys.readouterr().out) == first
    assert run("resume", "--answer", "CSV") == 0
    final = json.loads(capsys.readouterr().out)
    t = final["task"]
    assert t["phase"] == "done" and t["delivery"] == "fixture/delivery"
    assert t["goals"]["G1"] == first["task"]["goals"]["G1"]
    assert t["goals"]["G2"]["objective"] == "生成 CSV 报告"
    assert t["goals"]["G2"]["version"] == 2
    assert t["goals"]["G2"]["inputs"] == {"G1": 1}
    assert t["calls"] == 6 and t["revision"] == len(final["events"])
    assert run("resume", "--answer", "again") == 2


def test_call_budget_and_replay_survive_reload(tmp_path):
    s = create(tmp_path, max_calls=1)
    model = plan()
    s.apply("plan", 2, "model", llm=model)
    s.apply("pick", 3, "select")
    s = Session.open(tmp_path, "test")
    replay = s.apply("plan", 2, "model", llm=model)
    assert len(model.requests) == 1 and replay["task"]["revision"] == 4
    with pytest.raises(Rejected, match="conflict"):
        s.apply("plan", 4, "cancel", {"reason": "conflict"})
    with pytest.raises(Rejected, match="stale"):
        s.apply("obsolete", 2, "select")
    paused = s.apply("next", 4, "model", llm=model)
    assert paused["task"]["phase"] == "paused" and len(model.requests) == 1
    with pytest.raises(Rejected, match="exhausted"):
        s.apply("resume", 5, "resume")
    s.apply("resume", 5, "resume", {"max_calls": 2})
    reply = scripted("submit", goal="G", version=1, evidence={"list": "ref"})
    state = s.apply("submit", 6, "model", llm=reply)
    assert state["task"]["calls"] == 2
    assert state["task"]["goals"]["G"]["status"] == "verifying"
    with pytest.raises(Rejected, match="verification pending"):
        s.apply("bad", 7, "model", llm=model)
    s.apply("verify", 7, "verify", {"goal": "G", "version": 1, "verdict": {"list": True}})
    assert s.read()["task"]["phase"] == "reassess"


def test_pause_and_resume_nested_goal(tmp_path):
    s = create(tmp_path)
    s.apply("plan", 2, "model", llm=plan())
    s.apply("pick", 3, "select")
    child = {"id": "sub", "objective": "probe", "checks": ["list"]}
    s.apply("split", 4, "model", llm=scripted("split", goal="G", version=1, goals=[child]))
    s.apply("next", 5, "select")
    s.apply("pause", 6, "pause", {"reason": "operator"})
    s = Session.open(tmp_path, "test")
    with pytest.raises(Rejected, match="resume"):
        s.apply("plan2", 7, "model", llm=plan())
    state = s.apply("resume", 7, "resume")
    assert state["task"]["stack"] == ["G", "sub"]
    assert state["task"]["goals"]["G"]["status"] == "suspended"
    s.apply("change", 8, "revise", {"goal": "G", "objective": "different", "reason": "user"})
    s.apply("pick2", 9, "select")
    with pytest.raises(Rejected, match="stale"):
        s.apply("old", 10, "submit", {"goal": "G", "version": 1, "evidence": {"list": "old"}})
    assert s.read()["task"]["goals"]["sub"]["status"] == "cancelled"


@pytest.mark.parametrize("llm", [
    scripted("verify", goal="G", version=1, verdict={"list": True}),
    scripted("plan", goals=[{"id": "G", "objective": "list", "checks": ["list"], "permissions": ["write"]}]),
    scripted("plan", goals=[{"id": "a", "objective": "x", "checks": ["list"]}, {}]),
    ScriptedLLM(["broken json"]),
])
def test_bad_proposal_charged_without_partial_graph(tmp_path, llm):
    s = create(tmp_path)
    with pytest.raises(ValueError):
        s.apply("attempt", 2, "model", llm=llm)
    state = s.read()
    assert state["task"]["calls"] == 1 and not state["task"]["goals"]
    assert "rejected" in state["events"][-1]["outcome"]
    assert s.apply("attempt", 2, "model", llm=llm) == state
    assert len(llm.requests) == 1


def test_step_budget_and_lock(tmp_path):
    s = create(tmp_path, max_steps=2)
    with RunLock(s.store.root), pytest.raises(RunLockedError):
        s.apply("p", 2, "model", llm=plan())
    paused = s.apply("p", 2, "model", llm=plan())
    assert paused["task"]["reason"] == "step budget" and paused["task"]["calls"] == 0
    state = s.apply("resume", 3, "resume", {"max_steps": 3})
    assert state["task"]["steps"] == 2
    assert s.apply("p2", 4, "model", llm=plan())["task"]["steps"] == 3


def test_interruption_after_reservation_does_not_reissue(tmp_path):
    s = create(tmp_path)
    with pytest.raises(KeyboardInterrupt):
        s.apply("p", 2, "model", llm=ScriptedLLM([KeyboardInterrupt()]))
    reopened = Session.open(tmp_path, "test")
    model = plan()
    state = reopened.apply("p", 2, "model", llm=model)
    assert state["task"]["calls"] == 1 and not model.requests
    assert state["events"][-1]["outcome"] == {"reserved": True}
    assert reopened.apply("retry", 3, "model", llm=model)["task"]["calls"] == 2


def test_refuse_old_or_damaged_snapshot(tmp_path):
    old = RunStore.create(tmp_path, "old")
    old.write_json("state.json", {"current_state": "paused"})
    with pytest.raises(Rejected):
        Session.open(tmp_path, "old")
    assert old.read_json("state.json") == {"current_state": "paused"}
    s = create(tmp_path)
    state = s.read()
    state["events"].pop()
    s.store.write_json("state.json", state)
    with pytest.raises(Rejected):
        Session.open(tmp_path, "test")


def test_global_change_preserves_history_budget_and_hard_constraints(tmp_path):
    s = create(tmp_path)
    s.apply("plan", 2, "model", llm=plan())
    s.apply("pick", 3, "select")
    change = {"objective": "new inventory", "reason": "user change"}
    for invalid in [{"permissions": ["write"]}, {"constraints": []}]:
        with pytest.raises(Rejected):
            s.apply("change", 4, "replan", {**change, **invalid})
    t = s.apply("change", 4, "replan", change)["task"]
    assert not t["goals"] and t["history"][0]["goals"]["G"]["status"] == "active"
    assert t["phase"] == "lookup" and t["calls"] == 1
    s.apply("lookup2", 5, "lookup", {"result": "fixture"})
    t = s.apply("plan2", 6, "model", llm=plan())["task"]
    assert t["goals"]["G"]["version"] == 2 and t["route"] == 2
    assert t["calls"] == 2 and t["constraints"] == ["no writes"]


def test_blocked_goal_cannot_be_silently_reopened_by_unrelated_change(tmp_path):
    s = create(tmp_path)
    goals = [dict(id=k, objective=k, checks=["list"]) for k in ("G1", "G2")]
    s.apply("p", 2, "model", llm=scripted("plan", goals=goals))
    s.apply("pick", 3, "select")
    state = s.apply("wait", 4, "model", llm=scripted("block", goal="G1", version=1, reason="missing input"))
    with pytest.raises(Rejected, match="blocker"):
        s.apply("change", 5, "revise", {"goal": "G2", "objective": "new", "reason": "update"})
    assert s.read() == state


def test_recovery_rejects_reset_budgets(tmp_path):
    s = create(tmp_path)
    state = s.apply("p", 2, "model", llm=plan())
    state["task"]["calls"] = 0
    s.store.write_json("state.json", state)
    with pytest.raises(Rejected, match="inconsistent"):
        Session.open(tmp_path, "test")
