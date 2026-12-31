"""Local inventory benchmark. No cloud client or user files."""
import argparse
from dataclasses import replace
import hashlib
import json
import os
from pathlib import Path
from threading import Event
from time import perf_counter
from types import SimpleNamespace
from unittest.mock import patch

from agent_loop.adapters.react import run_react
from agent_loop.config import load_config
from agent_loop.llm.client import HttpLLMClient
from agent_loop.loop.stack import run_task
from agent_loop.store.run_store import RunStore
from agent_loop.store.trace import Tracer
from agent_loop.tools.base import Tool, ToolRegistry, ToolResult
from agent_loop.v6 import operations as ops
from agent_loop.v6.assets import Catalog, dispatch, manifest
from agent_loop.v6.session import Session

CFG = None  # The CLI explicitly opts in before creating a live client.
CASES = {"first": ("txt csv", 1), "repeat": ("txt csv", 3),
         "variant": ("txt csv json", 2), "holdout": ("csv json", 4),
         "long": ("txt csv json bin", 15)}
ARMS = ["react", "v5", "frozen", "learn"]


class Meter:
    def __init__(self, root):
        self.client = HttpLLMClient(CFG)
        self.rows = []
        self.root = root
        self.start = perf_counter()

    def complete(self, req):
        if len(self.rows) >= 20 or perf_counter() - self.start > 600:
            raise RuntimeError("budget")
        row = dict(purpose=req.purpose)
        self.rows.append(row)
        response = self.client.complete(replace(req, thinking=False, reasoning_effort="off",
                                                temperature=0, max_tokens=1024, tools=None))
        u = response.usage
        row.update(input=u.prompt_tokens, output=u.completion_tokens, cached=u.cached_prompt_tokens,
                   estimated=u.estimated, model=response.model, ms=response.elapsed_ms, text=response.text, native=response.tool_calls)
        with (self.root / "calls.jsonl").open("a", encoding="utf8") as out:
            print(json.dumps(row), file=out)
        print(req.purpose, u.prompt_tokens, u.completion_tokens, response.text[:70], flush=True)
        if response.text.strip().startswith("```json") and response.text.strip().endswith("```"):
            return replace(response, text=response.text.strip()[7:-3].strip())
        return response


class Driver:
    task_source = "interactive"

    def __init__(self, session, groups):
        self.s, self.groups = session, groups
        self.closed = Event()
        self.answer = ""
        self.initial_message = ("Inventory job. Call digest once for EACH suffix in " + json.dumps(list(groups))
                                + ". Each call hashes all matching files. After all succeed, finalize with "
                                "READY. The host will publish the manifest automatically. No questions needed.")
        self.registry = ToolRegistry()
        self.registry.register(Tool("digest", "Compute SHA256 and size for one suffix group.",
            {"type": "object", "properties": {"suffix": {"type": "string", "enum": list(groups)}},
             "required": ["suffix"]}, self.run, read_only=True))

    def run(self, args, ctx):
        suffix = args.get("suffix")
        if suffix not in self.groups:
            return ToolResult(False, stderr="unknown suffix")
        spec = dict(goal="G", version=1, logical_id="inventory:read:" + suffix,
                    asset=ops.READ, items=self.groups[suffix])
        dispatch(self.s, "asset_run", spec)
        return ToolResult(True, stdout=f"ok Verified {suffix}, {len(self.groups[suffix])} files. Saved in ledger.")

    def call_tool(self, name, args):
        result = self.run(args, None)
        return SimpleNamespace(error=not result.ok, content=result.stdout or result.stderr)

    def send_text(self, *args, **kw):
        return self.initial_message

    def send_final(self, message):
        self.answer = message
        return message

    def reply(self, message):
        return "确认" if "确认" in message else self.initial_message

    final = send_final
    ask_user = send_text

    def execute(self, arm, meter):
        store = RunStore.create(self.s.store.root, "driver")
        if arm == "react":
            store.write_json("l2/grader/source_meta.json", {"task_source": "inventory"})
            result = run_react(self, self.initial_message, self.registry, meter, store,
                               120, 20, 600, inventory=True)
        else:
            port = SimpleNamespace(initial_message=lambda: self.initial_message, reply=self.reply,
                                   task_source="interactive")
            result = run_task(CFG, meter, store, Tracer(store, CFG), port, interaction=self,
                              tools=self.registry, max_transitions=120, max_llm_calls=20,
                              max_wall_sec=600, seed_paths=False)
        if result.stopped_at != "done" or not self.answer:
            raise RuntimeError(str(result))
        entries = self.s.read().get("operations", {})
        rows = {}
        evidence = {}
        for key, entry in entries.items():
            rows.update(entry["items"])
            evidence[entry["spec"]["items"][0].split(".")[-1]] = key
        if set(evidence) != set(self.groups):
            raise RuntimeError("incomplete coverage")
        return dict(evidence=evidence, approval_required=dict(goal="G", version=1,
                    logical_id="inventory:create", asset=ops.WRITE, content=manifest(rows)))


def trial(root, case, arm):
    suffixes, count = CASES[case]
    groups = {ext: [f"f{i}.{ext}" for i in range(count)] for ext in suffixes.split()}
    checks = list(groups) + ["output"]
    scope = ["read", "write"]
    ident = case + "-" + arm
    s = Session.create(root, ident, objective="Inventory SHA256 and byte counts for each suffix. Choose only the operation for each gap. Raw JSON only, no markdown.",
                       checks=checks, constraints=["No overwrite"], permissions=scope, max_calls=20)
    folder = s.store.root / "l2/inputs"
    folder.mkdir()
    expected = {}
    for files in groups.values():
        for name in files:
            data = (case + "/" + name).encode()
            (folder / name).write_bytes(data)
            expected[name] = dict(bytes=len(data), sha256=hashlib.sha256(data).hexdigest())
    meter = Meter(s.store.root)
    row = dict(case=case, arm=arm, files=len(expected), ok=False, maintenance=0,
               binding_protocol="host-pinned-v1")
    print(ident, flush=True)
    try:
        dispatch(s, "start", {})
        dispatch(s, "lookup", {"result": "inventory"})
        dispatch(s, "plan", {"goals": [dict(id="G", objective="Inventory", checks=checks, permissions=scope)]})
        dispatch(s, "select", {})
        catalog = Catalog(root / ("library" if arm == "learn" else "empty"))
        if arm in ("learn", "frozen"):
            row["plan"] = catalog.lookup(groups, True)
            result = catalog.run(s, list(expected), write=True, llm=meter)
        else:
            result = Driver(s, groups).execute(arm, meter)
        spec = result["approval_required"]
        if json.loads(spec["content"]) != expected:
            raise RuntimeError("invalid manifest")
        if case == "long":
            dispatch(s, "compact", dict(goal="G", version=1, reason="handoff"))
            s = Session.open(root, ident)
        dispatch(s, "authorize", spec)
        if case == "long":
            create = ops.create_file

            def interrupt(path, raw):
                create(path, raw)
                raise TimeoutError

            with patch.object(ops, "create_file", interrupt):
                dispatch(s, "asset_run", spec)
            s = Session.open(root, ident)
            row["recovered"] = bool(s.read()["pending"])
            dispatch(s, "reconcile", spec)
        elif arm in ("learn", "frozen"):
            catalog.run(s, list(expected), write=True)
        else:
            dispatch(s, "asset_run", spec)
        key, = [k for k, v in s.read()["operations"].items() if v["spec"]["asset"] == ops.WRITE]
        entry = s.read()["operations"][key]
        output, = (s.store.root / "l2/outputs").iterdir()
        if (entry["status"] != "verified" or len(entry["attempts"]) != 1 or
                json.loads(output.read_bytes()) != expected):
            raise RuntimeError("output verification failed")
        proof = dict(result["evidence"], output=key)
        dispatch(s, "submit", dict(goal="G", version=1, evidence=proof))
        dispatch(s, "verify", dict(goal="G", version=1, verdict=dict.fromkeys(checks, True)))
        dispatch(s, "reassess", {"reason": "verified"})
        dispatch(s, "select", {})
        dispatch(s, "accept", {"checks": proof})
        dispatch(s, "deliver", {"receipt": entry["output"]})
        row["ok"] = s.read()["task"]["phase"] == "done"
        if arm == "learn" and case in ("first", "repeat", "variant"):
            start = perf_counter()
            version = catalog.extract(s, "G")
            if catalog.cards()[version-1]["status"] == "candidate":
                catalog.review(version)
            row.update(maintenance=perf_counter()-start, published=version)
    except Exception as exc:
        row["error"] = repr(exc)[:400]
        import traceback
        traceback.print_exc()
    row.update(seconds=perf_counter()-meter.start, calls=len(meter.rows),
               tools=sum(e["request"]["op"] == "asset_run" or
                         e["outcome"].get("proposal", {}).get("op") == "asset_run" for e in s.read()["events"]),
               **{k: sum(r.get(k, 0) for r in meter.rows) for k in ("input", "output", "cached")})
    print(json.dumps(row), flush=True)
    with (root / "results.jsonl").open("a") as f:
        print(json.dumps(row), file=f)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("tag")
    parser.add_argument("--cases", nargs="+", default=list(CASES), choices=list(CASES))
    parser.add_argument("--arms", nargs="+", default=ARMS, choices=ARMS)
    args = parser.parse_args()
    RunStore.validate_run_id(args.tag)
    if not all(os.environ.get(k) for k in ("AGENT_LOOP_LLM_BASE_URL", "AGENT_LOOP_LLM_MODEL")):
        parser.error("Live benchmark requires AGENT_LOOP_LLM_BASE_URL and AGENT_LOOP_LLM_MODEL")
    CFG = load_config(overrides=dict(thinking=False, temperature=0, max_retries=0, timeout_s=120))
    for i, case in enumerate(args.cases):
        for arm in args.arms[i:] + args.arms[:i]:
            trial(Path("runs") / args.tag, case, arm)
