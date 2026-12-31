"""Offline M1 demo. Only the host fixture can verify evidence and acknowledge delivery."""
import json
from pathlib import Path
import sys

from ..errors import StoreError
from ..llm.fake import ScriptedLLM
from ..loop.machine import RunLockedError
from .goals import Rejected
from .session import Session


def add_parser(sub):
    parser = sub.add_parser("v6", help="V6 M1 离线目标调度演示")
    parser.add_argument("action", choices=["demo", "show", "resume"])
    parser.add_argument("--runs-dir", type=Path, default=Path("runs/v6"))
    parser.add_argument("--run-id", required=True)
    parser.add_argument("--answer", help="演示中选择的输出格式")
    parser.add_argument("--json", action="store_true", dest="as_json")


def _step(session, op, **data):
    task = session.read()["task"]
    revision = task["revision"]
    if task["stack"] and op not in {"select", "reassess", "revise"}:
        key = task["stack"][-1]
        data.update(goal=key, version=task["goals"][key]["version"])
    if op in {"plan", "split", "submit", "block"}:
        model = ScriptedLLM([json.dumps({"op": op, "data": data})])
        return session.apply(f"demo-{revision}", revision, "model", llm=model)
    return session.apply(f"demo-{revision}", revision, op, data)


def _finish(session, check):
    _step(session, "submit", evidence={check: "fixture/" + check})
    _step(session, "verify", verdict={check: True})
    _step(session, "reassess", reason="fixture verified")
    _step(session, "select")


def demo(root, run_id):
    session = Session.create(root, run_id, objective="生成文件清单及报告", checks=["inventory", "report"],
                             constraints=["只读输入"], permissions=["read"])
    _step(session, "start")
    _step(session, "lookup", result="M1 fixture: no saved route")
    _step(session, "plan", goals=[
        dict(id="G1", objective="核对清单", checks=["inventory"], permissions=["read"]),
        dict(id="G2", objective="生成报告", checks=["report"], needs=["G1"])])
    _step(session, "select")
    _step(session, "split", goals=[dict(id="G1.1", objective="核对样本", checks=["inventory"])])
    _step(session, "select")
    _finish(session, "inventory")
    _finish(session, "inventory")
    return _step(session, "block", reason="请选择报告格式（演示）")


def resume_demo(session, answer):
    state = session.read()
    task = state["task"]
    if not answer or not answer.strip() or task["phase"] != "waiting" or task["stack"] != ["G2"]:
        raise Rejected("仅可恢复等待格式选择的演示，请提供 --answer")
    if not state["events"] or state["events"][0]["request"]["id"] != "demo-0":
        raise Rejected("非演示任务，请通过 Session 恢复")
    _step(session, "unblock", answer=answer)
    _step(session, "revise", goal="G2", objective=f"生成 {answer} 报告", reason="用户指定格式")
    _step(session, "select")
    _finish(session, "report")
    _step(session, "accept", checks={"inventory": "fixture/inventory", "report": "fixture/report"})
    return _step(session, "deliver", receipt="fixture/delivery")


def main(args):
    try:
        if args.action == "demo":
            state = demo(args.runs_dir, args.run_id)
        else:
            session = Session.open(args.runs_dir, args.run_id)
            state = resume_demo(session, args.answer) if args.action == "resume" else session.read()
    except (ValueError, StoreError, RunLockedError, OSError) as exc:
        print(str(exc), file=sys.stderr)
        return 2
    if args.as_json:
        print(json.dumps(state, ensure_ascii=False))
    else:
        t = state["task"]
        print(f"V6 M1 离线模拟 | {state['run_id']} | {t['phase']} | rev={t['revision']} "
              f"| steps={t['steps']} | calls={t['calls']}")
        for g in t["goals"].values():
            print(f"{g['parent'] or '任务'} → {g['id']}@{g['version']} {g['status']} {g['objective']}")
        if t["reason"]:
            print(t["reason"])
    return 0
