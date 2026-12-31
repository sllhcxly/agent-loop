"""Export audited M5 measurements only. Recalculate the public tables offline."""

import argparse
import hashlib
import json
import math
from pathlib import Path

from m5_audit import ARMS, CASES, audit, lines


def require(condition, message):
    if not condition:
        raise ValueError(message)


def expected_order(arms=ARMS):
    return [
        (case, arm)
        for i, case in enumerate(CASES)
        for arm in ARMS[i:] + ARMS[:i]
        if arm in arms
    ]


def manifest_hash(case):
    suffixes, count = CASES[case]
    manifest = {}
    for ext in suffixes.split():
        for i in range(count):
            name = f"f{i}.{ext}"
            raw = f"{case}/{name}".encode()
            manifest[name] = dict(
                bytes=len(raw), sha256=hashlib.sha256(raw).hexdigest()
            )
    return hashlib.sha256(json.dumps(manifest, sort_keys=True).encode()).hexdigest()


PURPOSES = {"react", "boot_intake", "boot_update", "think", "v6_goal", "other"}


def usage(call):
    record = {k: call[k] for k in ("input", "output", "cached", "ms")}
    purpose = call["purpose"]
    record["purpose"] = purpose if purpose in PURPOSES else "other"
    return record


def export(root, model, arms=ARMS):
    result = []
    raw = lines(root / "results.jsonl")
    require(
        [(r["case"], r["arm"]) for r in raw] == expected_order(arms),
        "expected one complete rotated run",
    )
    for r in raw:
        case, arm = r["case"], r["arm"]
        check = audit(root, r, model)
        require(
            not check["issues"], f"{case}/{arm} audit discrepancies: {check['issues']}"
        )
        folder = root / f"{case}-{arm}"
        state = json.loads((folder / "state.json").read_bytes())
        path = folder / "calls.jsonl"
        calls = lines(path) if path.is_file() else []
        plan = r.get("plan", {})
        trace = folder / "driver/trace.jsonl"
        events = lines(trace) if trace.exists() else []
        invalid = any(
            e["event"] == "paused" and "ThinkOutputError" in e["data"].get("reason", "")
            for e in events
        )
        # No paths, free-form errors, replies, prompts or full traces in public data.
        row = {
            k: check[k]
            for k in (
                "files",
                "delivered",
                "calls",
                "tools",
                "input",
                "output",
                "cached",
            )
        }
        row.update(
            missing=sorted(check.get("missing", [])),
            decision_retries=sum(e["event"] == "think.retry" for e in events),
            outcome="done"
            if check["delivered"]
            else ("invalid_decision" if invalid else "undelivered"),
            case=case,
            arm=arm,
            seconds=round(r["seconds"], 6),
            maintenance=round(r["maintenance"], 6),
            usage=[usage(c) for c in calls],
            versions={
                suffix: hit["version"] for suffix, hit in plan.get("hits", {}).items()
            },
            hits=sorted(plan.get("hits", {})),
            gaps=sorted(plan.get("gaps", [])),
            published=r.get("published"),
            recovered=r.get("recovered", False),
            writes=sum(
                len(op["attempts"])
                for op in state.get("operations", {}).values()
                if op["spec"]["asset"] == "files.create@1"
            ),
            manifest_sha256=None,
        )
        if check["delivered"]:
            row["manifest_sha256"] = hashlib.sha256(
                (folder / state["task"]["delivery"]).read_bytes()
            ).hexdigest()
        result.append(row)
    validate(result, arms)
    return result


def validate(rows, arms=ARMS):
    """Public data can check accounting and output digests. A full audit needs the run directory."""
    require(
        [(r["case"], r["arm"]) for r in rows] == expected_order(arms),
        "missing, duplicate or reordered trials",
    )
    allowed = set(
        "case arm files delivered calls tools input output cached seconds maintenance missing decision_retries outcome usage versions hits gaps published recovered writes manifest_sha256".split()
    )
    for r in rows:
        require(set(r) == allowed, "unexpected public fields")
        suffixes, count = CASES[r["case"]]
        groups = set(suffixes.split())
        require(r["files"] == count * len(groups), "input size")
        require(
            r["outcome"] in {"done", "invalid_decision", "undelivered"}
            and (r["outcome"] == "done") == r["delivered"],
            "delivery outcome",
        )
        require(
            set(r["missing"]) <= groups and not (r["delivered"] and r["missing"]),
            "unverified groups",
        )
        require(
            type(r["decision_retries"]) is int
            and 0 <= r["decision_retries"] <= r["calls"],
            "retry count",
        )
        for k in ("calls", "tools", "files", "input", "output", "cached", "writes"):
            require(type(r[k]) is int and r[k] >= 0, k)
        for k in ("delivered", "recovered"):
            require(type(r[k]) is bool, k)
        require(r["calls"] == len(r["usage"]), "call count")
        for c in r["usage"]:
            require(
                set(c) == {"input", "output", "cached", "ms", "purpose"}
                and c["purpose"] in PURPOSES
                and all(
                    type(c[k]) is int and c[k] >= 0
                    for k in ("input", "output", "cached", "ms")
                ),
                "invalid call",
            )
            require(c["cached"] <= c["input"], "cached input")
        for k in ("input", "output", "cached"):
            require(sum(c[k] for c in r["usage"]) == r[k], k)
        require(
            math.isfinite(r["seconds"]) and 0 <= r["maintenance"] <= r["seconds"],
            "timing",
        )
        require(
            r["published"] is None
            or (type(r["published"]) is int and r["published"] > 0),
            "version",
        )
        hits, gaps = set(r["hits"]), set(r["gaps"])
        require(
            sorted(hits) == r["hits"] and sorted(gaps) == r["gaps"],
            "noncanonical profiles",
        )
        require(
            set(r["versions"]) == hits
            and all(type(v) is int and v > 0 for v in r["versions"].values()),
            "hit versions",
        )
        if r["arm"] == "frozen":
            require(not hits, "frozen catalog must start empty")
        if r["arm"] != "learn":
            require(
                r["published"] is None and not r["maintenance"],
                "unexpected publication",
            )
        if r["arm"] in ("learn", "frozen"):
            require(not hits & gaps and hits | gaps == groups, "profile partition")
            if r["delivered"]:
                require(r["calls"] == len(gaps), "only gaps should cause decisions")
        else:
            require(not hits and not gaps, "unexpected plan")
        if r["delivered"]:
            require(
                r["writes"] == 1 and r["manifest_sha256"] == manifest_hash(r["case"]),
                "manifest",
            )
            require(r["recovered"] == (r["case"] == "long"), "recovery")
        else:
            require(r["manifest_sha256"] is None, "failed output")


def totals(rows):
    counts = {
        k: sum(r[k] for r in rows)
        for k in (
            "delivered",
            "calls",
            "input",
            "output",
            "cached",
            "seconds",
            "maintenance",
            "tools",
        )
    }
    counts["tokens"] = counts["input"] + counts["output"]
    return counts


def report(rows):
    validate(rows)
    for subset in [*CASES, "all", "after-first"]:
        print(subset)
        for arm in ARMS:
            part = [
                r
                for r in rows
                if r["arm"] == arm
                and (
                    subset == "all"
                    or r["case"] == subset
                    or (subset == "after-first" and r["case"] != "first")
                )
            ]
            t = totals(part)
            print(
                f"{arm:7} {t['delivered']}/{len(part)} {t['seconds']:.3f}s "
                f"{t['input']}+{t['output']}={t['tokens']} tokens "
                f"({t['cached']} cached) {t['calls']} calls {t['maintenance']:.3f}s upkeep"
            )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("file", type=Path)
    parser.add_argument("--export", type=Path, metavar="RUN_DIR")
    parser.add_argument("--model")
    args = parser.parse_args()
    if args.export:
        if not args.model:
            parser.error("--export requires --model")
        rows = export(args.export, args.model)
        with args.file.open("x", encoding="utf8", newline="\n") as out:
            json.dump(rows, out, indent=2, allow_nan=False)
            out.write("\n")
    else:
        rows = json.loads(args.file.read_bytes())
    report(rows)
