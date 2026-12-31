from copy import deepcopy

import pytest

from agent_loop.v6.goals import Rejected, Task


def card(key, needs=(), checks=None, permissions=()):
    return dict(id=key, objective="do " + key, needs=list(needs), checks=checks or [key],
                permissions=list(permissions))


def task(*goals, checks=None, **kwargs):
    t = Task("demo", checks or ["a"], ["read"], ["no writes"], **kwargs)
    t.transition("start", {})
    t.transition("lookup", {"result": "no match"})
    if goals:
        t.transition("plan", {"goals": list(goals)})
    return t


def step(t, op, **payload):
    if t.stack:
        g = t.goals[t.stack[-1]]
        payload = dict(goal=g.id, version=g.version, **payload)
    t.transition(op, payload)
    t.validate()


def finish(t):
    g = t.goals[t.stack[-1]]
    step(t, "submit", evidence={c: "output/" + c for c in g.checks})
    step(t, "verify", verdict=dict.fromkeys(g.checks, True))
    step(t, "reassess", reason="continue")


@pytest.mark.parametrize("goals,reason", [
    ([card("a", ["b"]), card("b", ["a"])], "cycle"),
    ([card("a", ["other"])], "unknown"),
    ([card("a"), card("a")], "duplicate"),
    ([card("a", permissions=["write"])], "escalation"),
    ([card("b")], "uncovered"),
])
def test_reject_plan(goals, reason):
    with pytest.raises(Rejected, match=reason):
        task(*goals)


def test_scheduler_waits_for_dependency_even_if_listed_first():
    t = task(card("b", ["a"]), card("a"))
    assert t.goals["b"].status == "waiting"
    step(t, "select")
    assert t.stack == ["a"]
    finish(t)
    step(t, "select")
    assert t.stack == ["b"] and t.goals["b"].inputs == {"a": 1}
    finish(t)
    step(t, "select")
    assert t.phase == "final_verify"
    with pytest.raises(Rejected):
        step(t, "accept", checks={})
    step(t, "accept", checks={"a": "test-result"})
    step(t, "deliver", receipt="delivery-1")
    assert t.phase == "done"
    with pytest.raises(Rejected):
        step(t, "cancel", reason="late")


def test_no_evidence_is_not_success():
    t = task(card("a"))
    step(t, "select")
    step(t, "submit", evidence={})
    step(t, "verify", verdict={"a": True})
    assert t.goals["a"].status == "active"
    step(t, "submit", evidence={"a": "ref"})
    step(t, "verify", verdict={"a": False})
    assert "a" in t.goals["a"].reason


def test_split_limits_and_sibling_scope():
    t = task(card("a"), max_depth=2)
    step(t, "select")
    for bad in [card("x", checks=["a"], permissions=["read"]), card("x", ["a"], checks=["a"])]:
        with pytest.raises(Rejected):
            step(deepcopy(t), "split", goals=[bad])
    step(t, "split", goals=[card("x", checks=["a"])])
    step(t, "select")
    with pytest.raises(Rejected, match="split unavailable"):
        step(t, "split", goals=[card("y", checks=["a"])])
    finish(t)
    step(t, "select")
    assert t.stack == ["a"] and t.goals["a"].inputs == {"x": 1}


def test_change_one_child_invalidates_consumers_and_preserves_other_verified_work():
    t = task(card("a"), card("b", ["a"]), card("c"))
    step(t, "select")
    step(t, "split", goals=[card("x", checks=["a"]), card("y")])
    for _ in range(4):
        step(t, "select")
        finish(t)
    assert t.goals["b"].status == "completed"
    t.transition("revise", dict(goal="x", objective="new inputs", reason="customer update"))
    t.validate()
    assert t.goals["y"].status == "completed"
    assert {k for k, g in t.goals.items() if g.version == 2} == {"a", "b", "x"}
    assert all(not t.goals[k].evidence for k in ["a", "b", "x"])
    assert any(h["goal"]["id"] == "b" and h["goal"]["evidence"] for h in t.history)
    step(t, "select")
    step(t, "select")
    assert t.stack == ["a", "x"]


def test_merge_keeps_checks_and_rewires_dependents():
    t = task(card("a", permissions=["read"]), card("b"), card("c", ["a", "b"]))
    step(t, "merge", ids=["a", "b"], target={"id": "ab", "objective": "combined"}, reason="one output")
    assert t.goals["ab"].checks == ["a", "b"]
    assert not t.goals["ab"].permissions
    assert t.goals["c"].needs == ["ab"]
    step(t, "select")
    assert t.stack == ["ab"]


def test_failure_never_completes_parent():
    t = task(card("a"))
    step(t, "select")
    step(t, "split", goals=[card("child", checks=["a"])])
    step(t, "select")
    step(t, "fail", reason="unsatisfiable")
    assert t.phase == "waiting"
    step(t, "abandon", reason="no other route")
    assert t.phase == "failed" and t.goals["a"].status == "failed"


def test_cancel_retains_previous_success():
    t = task(card("a"), card("b"))
    step(t, "select")
    finish(t)
    step(t, "cancel", reason="user stopped")
    assert t.goals["a"].status == "completed" and t.goals["b"].status == "cancelled"
