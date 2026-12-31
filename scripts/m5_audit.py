"""Read-only independent M5 inventory audit. No agent imports or model calls."""
import argparse
import hashlib
import json
from pathlib import Path

CASES = {"first": ("txt csv", 1), "repeat": ("txt csv", 3),
         "variant": ("txt csv json", 2), "holdout": ("csv json", 4),
         "long": ("txt csv json bin", 15)}
ARMS = ("react", "v5", "frozen", "learn")


def fingerprint(raw):
    return {"bytes": len(raw), "sha256": hashlib.sha256(raw).hexdigest()}


def lines(path):
    return [json.loads(line) for line in path.read_bytes().splitlines() if line.strip()]


def check_probes(state, calls, groups, issues, *, strict_version=False):
    """Reconstruct each allowed binding from the workload, independently of the ledger."""
    # The original M5 snapshots have no protocol marker. Do not infer a legacy
    # protocol from extra model fields: those fields must fail the new audit.
    legacy = "For probes use JSON op=asset_run" in state["task"]["objective"]
    events = [e for e in state["events"] if e["request"]["op"] == "model"]
    transcript = [m["content"].strip() for series in state["windows"].values() for window in series
                  for m in window["messages"] if m["role"] == "assistant"]
    probes = []
    for event, call in zip(events, calls):
        request, outcome = event["request"], event["outcome"]
        binding = request["data"].get("probe", {})
        suffix = binding.get("logical_id", "").removeprefix("inventory:read:")
        probes.append(suffix)
        expected = dict(goal="G", version=1, asset="files.digest@1",
                        logical_id="inventory:read:" + suffix, items=groups.get(suffix))
        if suffix not in groups or binding != expected:
            issues.append("host binding " + suffix)
        text = call["text"].strip()
        if text.startswith("```json") and text.endswith("```"):
            text = text[7:-3].strip()
        if len(probes) > len(transcript) or transcript[len(probes) - 1] != text:
            issues.append("assistant transcript " + suffix)
        try:
            reply = json.loads(text)
        except ValueError:
            reply = None
        decision = dict(op="asset_run", data=expected if legacy else {"asset": expected["asset"]})
        identity = [state["run_id"], "G", 1, expected["logical_id"]]
        key = hashlib.sha256(json.dumps(identity).encode()).hexdigest()
        entry = state.get("operations", {}).get(key)
        # A short capability name may be resolved only to the pinned host
        # version. The first bound run still required an explicit version.
        alias = dict(op="asset_run", data={"asset": "files.digest"})
        match = reply == decision or (not legacy and reply == alias and not strict_version)
        valid = not call.get("native") and match
        if "rejected" in outcome:
            if valid or entry or "receipt" in outcome:
                issues.append("probe rejection " + suffix)
            continue
        if not valid or outcome.get("proposal") != reply or call["purpose"] != "v6_goal":
            issues.append("model decision " + suffix)
        receipt = outcome.get("receipt", {})
        if (not entry or entry["spec"] != expected or receipt.get("intent") != key
                or any(receipt.get(k) != expected[k] for k in ("logical_id", "asset"))
                or receipt.get("items") != entry.get("items") or receipt.get("status") != entry["status"]
                or any(item["request"] != request["id"] for item in entry["items"].values())):
            issues.append("probe receipt " + suffix)
    if len(events) != len(calls) or len(set(probes)) != len(probes) or len(transcript) != len(calls):
        issues.append("probe count")
    return probes


def audit(root, row, expected_model):
    case, arm = row["case"], row["arm"]
    suffixes, count = CASES[case]
    groups = {ext: [f"f{i}.{ext}" for i in range(count)] for ext in suffixes.split()}
    expected = {name: fingerprint(f"{case}/{name}".encode()) for group in groups.values() for name in group}
    run = root / f"{case}-{arm}"
    state = json.loads((run / "state.json").read_bytes())
    events = state["events"]
    task = state["task"]
    goal = task["goals"]["G"]
    ops = state.get("operations", {})
    issues = []
    if {p.name: fingerprint(p.read_bytes()) for p in (run / "l2/inputs").iterdir()} != expected:
        issues.append("inputs")
    calls = lines(run / "calls.jsonl") if (run / "calls.jsonl").exists() else []
    tools = sum(e["request"]["op"] == "asset_run" or
                e["outcome"].get("proposal", {}).get("op") == "asset_run" for e in events)
    metrics = dict(files=len(expected), calls=len(calls), tools=tools,
                   **{k: sum(c[k] for c in calls) for k in ("input", "output", "cached")})
    issues.extend(k for k, v in metrics.items() if row[k] != v)
    if any(c["estimated"] or c["model"] != expected_model or not 0 <= c["cached"] <= c["input"]
           for c in calls):
        issues.append("provider usage")
    if sum(c["ms"] for c in calls) > (row["seconds"] - row["maintenance"]) * 1000 + len(calls):
        issues.append("wall time")
    entries = {entry["spec"]["logical_id"]: (key, entry) for key, entry in ops.items()}
    proof, missing = {}, []
    for suffix, names in groups.items():
        key, read = entries.get("inventory:read:" + suffix, (None, {}))
        rows = read.get("items", {})
        if (read.get("status") != "verified" or set(rows) != set(names) or
                not all(rows[n]["status"] == "verified" and
                        all(rows[n][k] == v for k, v in expected[n].items()) for n in names)):
            missing.append(suffix)
        else:
            proof[suffix] = key
    writes = [r for r in ops.values() if r["spec"]["asset"] == "files.create@1"]
    outputs = list((run / "l2/outputs").glob("*"))
    artifact = False
    if len(writes) == len(outputs) == 1:
        write = writes[0]
        path = outputs[0]
        raw = path.read_bytes()
        rel = path.relative_to(run).as_posix()
        proof["output"] = entries["inventory:create"][0]
        authorized = any(e["request"]["op"] == "authorize" and
                         e["request"]["id"] == write["approval"] and
                         e["request"]["data"] == write["spec"] for e in events)
        artifact = (json.loads(raw) == expected and fingerprint(raw) == write["expected"]
                    and raw == write["spec"]["content"].encode() and len(write["attempts"]) == 1
                    and write["status"] == "verified" and authorized
                    and write["output"] == rel == task["delivery"])
    delivered = (artifact and not missing and goal["status"] == "completed" and goal["evidence"] == proof
                 and goal["verdict"] == dict.fromkeys(proof, True) and not state.get("pending")
                 and task["phase"] == "done" and events[-1]["request"]["op"] == "deliver")
    if delivered != row["ok"]:
        issues.append("delivery")
    if delivered and case == "long":
        actions = [e["request"]["op"] for e in events]
        if (not row.get("recovered") or "compact" not in actions or "reconcile" not in actions
                or write["attempts"][0].get("error") != "TimeoutError"):
            issues.append("fault recovery")
    if arm in ("frozen", "learn"):
        probes = check_probes(state, calls, groups, issues, strict_version=row.get("binding_protocol") != "host-pinned-v1")
        if (len(probes) != len(calls) or not set(probes) <= set(row["plan"]["gaps"])
                or (delivered and sorted(probes) != row["plan"]["gaps"])):
            issues.append("probe scope")
    elif delivered and json.loads((run / "driver/state.json").read_bytes())["current_state"] != "done":
        issues.append("driver")
    report = dict(run=run.name, delivered=delivered, issues=issues, **metrics)
    if not delivered or "error" in row:
        report.update(phase=task["phase"], missing=missing, error=row.get("error"),
                      last_event=events[-1]["request"]["op"],
                      last_reply=calls[-1]["text"][:240] if calls else None)
    return report


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("root", type=Path, nargs="?", default=Path("runs/m5-local-01"))
    parser.add_argument("--partial", action="store_true")
    parser.add_argument("--arms", choices=ARMS, nargs="+", default=ARMS)
    parser.add_argument("--model", required=True, help="Expected model ID returned by the server")
    args = parser.parse_args()
    todo = {(case, arm) for case in CASES for arm in args.arms}
    issues = delivered = 0
    for row in lines(args.root / "results.jsonl"):
        todo.remove((row["case"], row["arm"]))
        result = audit(args.root, row, args.model)
        print(json.dumps(result, ensure_ascii=False))
        delivered += result["delivered"]
        issues += bool(result["issues"])
    print(json.dumps(dict(delivered=delivered, unchecked=len(todo), discrepancies=issues)))
    return int(issues > 0 or (todo and not args.partial) or 0)


if __name__ == "__main__":
    raise SystemExit(main())
