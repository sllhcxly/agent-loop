"""Inspect serialized HTTP requests without contacting a provider."""
import json

import pytest

from agent_loop.config import Config
from agent_loop.llm.client import HttpLLMClient
from agent_loop.v6.goals import Rejected
from agent_loop.v6.session import Session


def step(s, op, llm=None, **data):
    task = s.read()["task"]
    if task["stack"] and op not in ("select", "reassess", "model", "pause", "resume"):
        data.update(goal=task["stack"][-1], version=1)
    return s.apply(str(task["revision"]), task["revision"], op, data, llm=llm)


def goal(name, needs=None):
    return dict(id=name, checks=["ok"], objective=name, needs=needs or [])


def start(root, budget=16384):
    s = Session.create(root, "m2", objective="test", constraints=["never write"],
                       permissions=["read"], checks=["ok"], context_tokens=budget)
    step(s, "start")
    step(s, "lookup", result="empty")
    step(s, "plan", goals=[goal("A"), goal("B", ["A"])])
    step(s, "select")
    return s


def client(sent, *replies):
    queue = iter(replies)

    def transport(url, headers, body, timeout):
        sent.append(json.loads(body))
        return 200, json.dumps({"choices": [{"message": next(queue)}]}).encode()

    return HttpLLMClient(Config(), transport=transport)


def tool(i, name="fetch", **args):
    return {"content": None, "tool_calls": [{"id": str(i), "type": "function", "function": {
        "name": name, "arguments": json.dumps(args)}}]}


def submit(name):
    return {"content": json.dumps(dict(op="submit", data=dict(
        goal=name, version=1, evidence={"ok": "verified-" + name})))}


def test_three_native_turns_and_archive_reopen(tmp_path):
    s = start(tmp_path)
    step(s, "observe", content="pending-write", kind="pending")
    step(s, "observe", content="negative-proof", kind="failure")
    step(s, "observe", content="private-detail" + "x" * 4000)
    sent = []
    llm = client(sent, tool(0, "context_compact", reason="cleanup"),
                 *(tool(i, window=1, offset=i * 1024) for i in range(1, 4)), submit("A"))
    step(s, "model", llm)
    for _ in range(4):
        s = Session.open(tmp_path, "m2")
        step(s, "model", llm)
    first = json.dumps(sent[1])
    assert "private-detail" not in first and "negative-proof" in first
    assert "pending-write" in first and "never write" in first
    for i in range(1, 4):
        previous, following = sent[i], sent[i + 1]
        assert previous["tools"] == following["tools"]
        assert previous["messages"] == following["messages"][:-2]
        action, result = following["messages"][-2:]
        assert action["tool_calls"][0]["id"] == result["tool_call_id"] == str(i)
        assert result["role"] == "tool" and "xxxx" in result["content"]
    old, new = next(iter(s.read()["windows"].values()))
    assert old["messages"][-1]["tool_call_id"] == "0"
    assert new["after"] < new["before"] and new["fetches"] == 3


def finish(s, llm):
    step(s, "model", llm)
    step(s, "verify", verdict={"ok": True})
    step(s, "reassess", reason="verified")
    step(s, "select")


def test_return_parent_then_sibling(tmp_path):
    s = start(tmp_path)
    sent = []
    split = {"content": json.dumps(dict(op="split", data=dict(goal="A", version=1, goals=[goal("C")])))}
    llm = client(sent, split, submit("C"), submit("A"), submit("B"))
    step(s, "observe", content="parent-private")
    step(s, "model", llm)
    step(s, "select")
    step(s, "observe", content="child-private")
    finish(s, llm)
    finish(s, llm)
    step(s, "model", llm)
    assert "parent-private" not in json.dumps(sent[1])
    assert sent[2]["messages"][:-2] == sent[0]["messages"]
    assert "verified-C" in json.dumps(sent[2]) and "child-private" not in json.dumps(sent[2])
    sibling = json.dumps(sent[3])
    assert "verified-A" in sibling and "verified-C" not in sibling and "private" not in sibling


def test_budget_and_rollback(tmp_path):
    s = start(tmp_path, 2600)
    step(s, "observe", content="z" * 9000, kind="pending")
    before = s.read()
    with pytest.raises(Rejected):
        step(s, "compact", reason="manual")
    assert s.read() == before
    sent = []
    state = step(s, "model", client(sent))
    assert not sent and state["task"]["phase"] == "paused"
    assert state["windows"] == before["windows"]


def test_auto_compact_and_refuse_out_of_scope(tmp_path):
    s = start(tmp_path, 2600)
    step(s, "observe", content="z" * 9000)
    sent = []
    with pytest.raises(Rejected):
        step(s, "model", client(sent, tool(1, window="../../grader", offset=0)))
    assert "zzzz" not in json.dumps(sent)
    old, new = next(iter(s.read()["windows"].values()))
    assert new["reason"] == "budget" and new["fetches"] == 0
    assert "zzzz" in str(old)


def test_revision_isolates_old_archive(tmp_path):
    s = start(tmp_path)
    step(s, "observe", content="obsolete")
    step(s, "compact", reason="archive")
    step(s, "revise", objective="changed", reason="correction")
    step(s, "select")
    sent = []
    with pytest.raises(Rejected, match="unknown archive"):
        step(s, "model", client(sent, tool(1, window=1, offset=0)))
    assert "obsolete" not in json.dumps(sent) and "changed" in json.dumps(sent)


def test_archive_damage_detected(tmp_path):
    s = start(tmp_path)
    step(s, "observe", content="original")
    state = step(s, "compact", reason="manual")
    next(iter(state["windows"].values()))[0]["messages"][-1]["content"] = "changed"
    s.store.write_json("state.json", state)
    with pytest.raises(Rejected, match="damaged archive"):
        Session.open(tmp_path, "m2")


def test_user_resolution_and_failed_check_survive_compact(tmp_path):
    s = start(tmp_path)
    step(s, "block", reason="format")
    step(s, "unblock", answer="CSV")
    step(s, "select")
    step(s, "submit", evidence={"ok": "bad-reference"})
    step(s, "verify", verdict={"ok": False})
    step(s, "compact", reason="retry")
    sent = []
    step(s, "model", client(sent, submit("A")))
    assert all(x in json.dumps(sent) for x in ("bad-reference", "CSV", "missing or failed"))
