"""Six real inventory runs, a persistent catalog and one scripted operation selector."""

import hashlib
import json
from pathlib import Path
from uuid import uuid4

from ..llm.fake import ScriptedLLM
from ..v6 import assets, inventory, operations
from ..v6.goals import require
from ..v6.session import Session

BASIC = ("txt", "csv")
EXTENDED = BASIC + ("json",)
SCENARIOS = (
    ("discover", "A", BASIC),
    ("reuse", "A", BASIC),
    ("extend", "A", EXTENDED),
    ("reuse-extended", "A", EXTENDED),
    ("migrate", "B", EXTENDED),
    ("reuse-new", "B", EXTENDED),
)


def samples(name, profiles):
    content = {
        "txt": f"Inventory for {name}\n",
        "csv": f"batch,quantity\n{name},3\n",
        "json": json.dumps({"batch": name}),
    }
    return {f"{name}.{p}": content[p].encode() for p in profiles}


def select_operation(_request):
    # The host supplies paths, goal version and write authorization.
    return json.dumps({"op": "asset_run", "data": {"asset": operations.READ}})


def run_round(root, name, profiles):
    catalog = assets.Catalog(root / "catalog")
    checks = [*profiles, "output"]
    permissions = ["read", "write"]
    session = Session.create(
        root,
        name,
        objective="Inventory",
        checks=checks,
        constraints=["No overwrite"],
        permissions=permissions,
    )
    files = samples(name, profiles)
    inputs = session.store.root / "l2/inputs"
    inputs.mkdir()
    expected = {}
    for filename, raw in files.items():
        (inputs / filename).write_bytes(raw)
        expected[filename] = dict(
            bytes=len(raw), sha256=hashlib.sha256(raw).hexdigest()
        )
    inventory.begin(session, checks, permissions)
    selector = ScriptedLLM(select_operation)
    draft = catalog.run(session, list(files), write=True, llm=selector)
    plan = draft["plan"]
    output = draft["approval_required"]
    require(json.loads(output["content"]) == expected, "incorrect draft")
    require(not (session.store.root / "l2/outputs").exists(), "premature write")
    assets.dispatch(session, "authorize", output)
    result = catalog.run(session, list(files), write=True)
    state = session.read()
    record = state["operations"][result["evidence"]["output"]]
    path = session.store.root / record["output"]
    require(
        record["status"] == "verified"
        and len(record["attempts"]) == 1
        and json.loads(path.read_bytes()) == expected,
        "invalid delivery",
    )
    require(
        all((inputs / f).read_bytes() == data for f, data in files.items()),
        "input changed",
    )
    inventory.finish(session, checks, result["evidence"], record["output"])

    version = catalog.extract(session, "G")

    def card():
        return catalog.cards()[version - 1]

    transitions = [card()["status"]]
    if transitions[-1] == "candidate":
        require(
            catalog.lookup(profiles, True)["rejected"].get(version) == "candidate",
            "unverified asset was eligible",
        )
        catalog.review(version)
        transitions.append(card()["status"])
    if transitions[-1] == "verified" and len(set(card()["sources"].values())) >= 2:
        catalog.review(version, "stable")
        transitions.append(card()["status"])
    probes = [
        event["request"]["data"]["probe"]["items"]
        for event in state["events"]
        if event["request"]["op"] == "model"
    ]
    require(
        len(probes) == len(selector.requests) == state["task"]["calls"],
        "decision count mismatch",
    )
    return dict(
        name=name,
        environment=assets.environment(),
        plan=plan,
        probes=probes,
        decisions=len(probes),
        version=version,
        transitions=transitions,
        output=path.relative_to(root).as_posix(),
        samples=len(set(card()["sources"].values())),
        writes=len(record["attempts"]),
        phase=session.read()["task"]["phase"],
    )


def run_demo(directory):
    root = Path(directory).resolve() / ("lifecycle-" + uuid4().hex[:12])
    root.mkdir(parents=True, exist_ok=False)
    rounds = []
    for name, label, profiles in SCENARIOS:
        with assets.deployment(label):
            rounds.append(run_round(root, name, profiles))
    (root / "summary.json").write_text(
        json.dumps(rounds, indent=2) + "\n", encoding="utf8"
    )
    return root, rounds
