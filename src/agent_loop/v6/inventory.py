"""Shared inventory host lifecycle for the offline walkthrough and live M5."""

from .assets import dispatch
from .goals import require


def begin(session, checks, permissions):
    dispatch(session, "start", {})
    dispatch(session, "lookup", {"result": "inventory"})
    goal = dict(id="G", objective="Inventory", checks=checks, permissions=permissions)
    dispatch(session, "plan", {"goals": [goal]})
    dispatch(session, "select", {})


def finish(session, checks, proof, receipt):
    """Called only after the host has independently verified the output."""
    require(set(proof) == set(checks), "incomplete inventory proof")
    dispatch(session, "submit", dict(goal="G", version=1, evidence=proof))
    dispatch(
        session,
        "verify",
        dict(goal="G", version=1, verdict=dict.fromkeys(checks, True)),
    )
    dispatch(session, "reassess", {"reason": "verified"})
    dispatch(session, "select", {})
    dispatch(session, "accept", {"checks": proof})
    dispatch(session, "deliver", {"receipt": receipt})
    require(session.read()["task"]["phase"] == "done", "inventory did not finish")
