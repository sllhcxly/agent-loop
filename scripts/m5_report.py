"""Summarize a completed, audited local M5 run as Markdown."""
from pathlib import Path
import json
import sys

from m5_audit import ARMS, CASES, lines


def summarize(rows):
    total = {k: sum(row[k] for row in rows)
             for k in ("ok", "seconds", "maintenance", "input", "output", "cached", "calls", "tools")}
    total["tokens"] = total["input"] + total["output"]
    return total


def report(root):
    rows = lines(root / "results.jsonl")
    indexed = {(r["case"], r["arm"]): r for r in rows}
    if len(rows) != len(CASES) * len(ARMS) or set(indexed) != {(c, a) for c in CASES for a in ARMS}:
        raise ValueError("expected one row per scenario and arm")
    print("| 场景 | 组 | 交付 | 秒 | 输入 | 输出 | 合计 | 缓存输入 | 调用 | 操作 | 维护秒 |")
    print("|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|")
    for case in [*CASES, "all"]:
        for arm in ARMS:
            part = [r for r in rows if r["arm"] == arm and case in (r["case"], "all")]
            s = summarize(part)
            print(f"| {case} | {arm} | {s['ok']}/{len(part)} | {s['seconds']:.2f} | "
                  f"{s['input']} | {s['output']} | {s['tokens']} | {s['cached']} | "
                  f"{s['calls']} | {s['tools']} | {s['maintenance']:.3f} |")
    print()
    for arm in ARMS:
        s = summarize([r for r in rows if r["arm"] == arm])
        if s["ok"]:
            print(f"- {arm} 每次成功交付摊入失败后的成本为 {s['seconds']/s['ok']:.2f} 秒、"
                  f"{s['tokens']/s['ok']:.1f} Token、{s['calls']/s['ok']:.2f} 次调用。")
        else:
            print(f"- {arm} 无成功交付，单位成本不可计算。")


if __name__ == "__main__":
    report(Path(sys.argv[1]))
