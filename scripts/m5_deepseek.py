"""Explicit billable M5 run on the official DeepSeek endpoint. No credentials in run data."""

import argparse
import json
import os
import time
import urllib.request
from dataclasses import replace
from datetime import datetime, timezone
from decimal import Decimal
from pathlib import Path

import m5
from agent_loop.config import Config
from agent_loop.llm.client import HttpLLMClient
from agent_loop.store.run_store import RunStore
from agent_loop.v6.context import encode

BASE = "https://api.deepseek.com"
MODEL = "deepseek-flash"


def compact_receipt(message):
    """Project verified digest receipts only; preserve the persisted goal window."""
    if message.role != "user" or not message.content.startswith('{"receipt":'):
        return message
    try:
        value = json.loads(message.content)
    except ValueError:
        return message
    r = value.get("receipt")
    if set(value) != {"receipt"} or not isinstance(r, dict):
        return message
    items = r.get("items")
    if (
        r.get("asset") != "files.digest@1"
        or r.get("status") != "verified"
        or not r.get("intent")
        or not isinstance(items, dict)
        or not items
        or not all(
            isinstance(i, dict) and i.get("status") == "verified"
            for i in items.values()
        )
    ):
        return message
    summary = {k: v for k, v in r.items() if k != "items"}
    summary["verified_items"] = len(items)
    return replace(message, content=encode({"receipt": summary}))


class DeepSeek(HttpLLMClient):
    def __init__(self, config, compact=False):
        if config.base_url != BASE or config.model != MODEL:
            raise ValueError("unexpected provider")
        super().__init__(config)
        self.compact = compact
        self.measurements = []

    def _build_payload(self, req):
        changes = 0
        if self.compact and req.purpose == "v6_goal":
            projected = [compact_receipt(m) for m in req.messages]
            changes = sum(a != b for a, b in zip(req.messages, projected))
            req = replace(req, messages=projected)
        self.measurements.append(
            dict(projected=changes, utc=datetime.now(timezone.utc).isoformat())
        )
        payload = super()._build_payload(req)
        payload.pop("chat_template_kwargs", None)
        payload["thinking"] = {"type": "disabled"}
        return payload

    def _parse_response(self, data, payload, **kwargs):
        usage = data.get("usage", {})
        hit = usage.get("prompt_cache_hit_tokens")
        if hit is not None:
            usage.setdefault("prompt_tokens_details", {})["cached_tokens"] = hit
        self.measurements[-1].update(
            hit=hit,
            miss=usage.get("prompt_cache_miss_tokens"),
            cost=usage.get("cost"),
            model=data.get("model"),
        )
        return super()._parse_response(data, payload, **kwargs)


def balance(key):
    req = urllib.request.Request(
        BASE + "/user/balance", headers={"Authorization": "Bearer " + key}
    )
    with urllib.request.urlopen(req, timeout=15) as response:
        infos = json.load(response)["balance_infos"]
    return Decimal(next(i["total_balance"] for i in infos if i["currency"] == "CNY"))


def run(tag, compact, settlement_wait=3):
    root = Path("runs") / RunStore.validate_run_id(tag)
    key = os.environ["DEEPSEEK_API_KEY"]
    # Keep provider credentials out of controller snapshots.
    m5.CFG = Config(
        base_url=BASE,
        model=MODEL,
        api_key="",
        thinking=False,
        temperature=0,
        max_retries=0,
        timeout_s=120,
    )
    client_config = replace(m5.CFG, api_key=key)
    root.mkdir(parents=True, exist_ok=False)
    arms = ["frozen", "learn"] if compact else m5.ARMS
    before = balance(key)
    with (root / "billing.jsonl").open("x", encoding="utf8") as f:
        for i, case in enumerate(m5.CASES):
            for arm in [a for a in m5.ARMS[i:] + m5.ARMS[:i] if a in arms]:
                client = DeepSeek(client_config, compact)
                m5.trial(root, case, arm, client=client)
                if client.measurements:
                    time.sleep(1)
                after = balance(key)
                row = dict(
                    case=case,
                    arm=arm,
                    compact=compact,
                    delta=str(before - after),
                    requests=client.measurements,
                )
                print(json.dumps(row), file=f, flush=True)
                before = after
                if any(not x.get("model") for x in client.measurements):
                    raise RuntimeError(
                        "No provider response. Stopped before next trial."
                    )
        time.sleep(settlement_wait)
        (root / "settlement.txt").write_text(
            str(before - balance(key)), encoding="utf8"
        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("tag")
    parser.add_argument("--compact", action="store_true")
    parser.add_argument(
        "--settlement-wait",
        type=int,
        default=3,
        help="Seconds to wait before the final balance check",
    )
    args = parser.parse_args()
    if args.settlement_wait < 0:
        parser.error("settlement wait must be nonnegative")
    run(args.tag, args.compact, args.settlement_wait)
