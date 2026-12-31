"""Reproduce the December 2026 Flash measurement tables without model calls."""

import argparse
from datetime import datetime, timedelta, timezone
from decimal import Decimal
import hashlib
import json
import warnings
from pathlib import Path

from m5_public import ARMS, export, lines, require, totals, validate

V6 = ("frozen", "learn")
MODEL = "deepseek-flash"


def cny(row, peak=False):
    """CNY per million, Flash snapshot. Use a new rate card for future prices."""
    hit = row["cached"]
    miss = row["input"] - hit
    return (
        Decimal((hit * 2 + miss * 100 + row["output"] * 400) * (2 if peak else 1))
        / 100_000_000
    )


def evidence(folder):
    state = json.loads((folder / "state.json").read_bytes())
    ops = [e["request"]["op"] for e in state["events"]]
    receipts = [
        m["content"]
        for series in state["windows"].values()
        for w in series
        for m in w["messages"]
        if m["content"].startswith('{"receipt":')
    ]
    require(receipts, "no receipt evidence")
    return hashlib.sha256(
        json.dumps([ops, receipts], sort_keys=True).encode()
    ).hexdigest()


def collect(folder, compact):
    rows = export(folder, MODEL, V6 if compact else ARMS)
    charges = lines(folder / "billing.jsonl")
    delta = Decimal((folder / "settlement.txt").read_text(encoding="utf8"))
    for r, b in zip(rows, charges, strict=True):
        require(
            (r["case"], r["arm"], compact) == (b["case"], b["arm"], b["compact"]),
            "billing order",
        )
        delta += Decimal(b["delta"])
        if r["arm"] in V6:
            r["ledger_digest"] = evidence(folder / (r["case"] + "-" + r["arm"]))
        for c, q in zip(r["usage"], b["requests"], strict=True):
            require(
                q["model"] == MODEL
                and q["hit"] == c["cached"]
                and q["miss"] + q["hit"] == c["input"],
                "cache mismatch",
            )
            dt = datetime.fromisoformat(q["utc"]).astimezone(
                timezone(timedelta(hours=8))
            )
            c["beijing_minute"] = dt.strftime("%Y-%m-%d %H:%M")
            c["projected"] = q["projected"]
    return dict(rows=rows, observed_delta_cny=str(delta))


def verify(data):
    """Validate the public data and pair matching without raw model outputs."""
    base = {}
    outside_window = False
    for key in ("full", "compact"):
        original = data[key]["rows"]
        cleaned = json.loads(json.dumps(original))
        for row in cleaned:
            pair = (row["case"], row["arm"])
            if row["arm"] in V6:
                digest = row.pop("ledger_digest")
                require(
                    len(digest) == 64 and int(digest, 16) >= 0, "invalid ledger digest"
                )
                signature = (
                    digest,
                    row["manifest_sha256"],
                    row["calls"],
                    row["versions"],
                    row["writes"],
                    row["delivered"],
                    row["recovered"],
                )
                if key == "full":
                    base[pair] = signature
                else:
                    require(base[pair] == signature, "paired execution changed")
            for c in row["usage"]:
                projected = c.pop("projected")
                require(
                    type(projected) is int
                    and projected >= 0
                    and (key == "compact" or projected == 0),
                    "unexpected projection",
                )
                dt = datetime.strptime(c.pop("beijing_minute"), "%Y-%m-%d %H:%M")
                if dt.hour != 13 or dt.date().isoformat() != "2026-12-31":
                    outside_window = True
        validate(cleaned, ARMS if key == "full" else V6)
    if outside_window:
        warnings.warn(
            "Outside the study window. CNY is normalized to the study tariff. Check current pricing."
        )


def report(data):
    verify(data)
    print(
        "Costs normalized to study tariff (CNY per million: 0.02 hit, 1 miss, 4 output)"
    )
    combined = Decimal(0)
    for key in ("full", "compact"):
        rows = data[key]["rows"]
        combined += cny(totals(rows))
        print(
            key,
            "immediate CNY decrease (may lag settlement)",
            data[key]["observed_delta_cny"],
        )
        for arm in ARMS if key == "full" else V6:
            group = [r for r in rows if r["arm"] == arm]
            for subset, part in (("all", group), ("long", group[-1:])):
                t = totals(part)
                print(
                    f"{arm:7} {subset:4} {t['delivered']}/{len(part)} {t['seconds']:.3f}s "
                    f"{t['tokens']} tokens {t['calls']} calls CNY {cny(t):.8f}"
                )
        print(f"usage-based CNY {cny(totals(rows)):.8f}")

    print(f"Combined usage-based CNY {combined:.8f}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("file", type=Path)
    parser.add_argument("--export", nargs=2, type=Path, metavar=("FULL", "COMPACT"))
    args = parser.parse_args()
    if args.export:
        data = dict(
            full=collect(args.export[0], False), compact=collect(args.export[1], True)
        )
        verify(data)
        with args.file.open("x", encoding="utf8", newline="\n") as f:
            json.dump(data, f, indent=2, allow_nan=False)
            f.write("\n")
    else:
        data = json.loads(args.file.read_bytes())
    report(data)
