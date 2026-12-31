"""Offline regression tests. Never call a cloud service."""

from decimal import Decimal
import json
from pathlib import Path

import pytest

from agent_loop.llm.client import ChatMessage, LLMRequest
from agent_loop.config import Config


@pytest.fixture
def study(monkeypatch):
    root = Path(__file__).resolve().parents[2]
    monkeypatch.syspath_prepend(str(root / "scripts"))
    import m5_deepseek
    import m5_flash_report

    return (
        m5_deepseek,
        m5_flash_report,
        json.loads((root / "benchmarks/m5/flash-01.json").read_bytes()),
    )


def message(**changes):
    receipt = dict(
        status="verified",
        asset="files.digest@1",
        intent="abc",
        items={"a.txt": dict(status="verified", bytes=1, sha256="digest")},
    )
    receipt.update(changes)
    return ChatMessage("user", json.dumps({"receipt": receipt}))


def test_provider_projection(study):
    runner, _, _ = study
    cfg = Config(base_url=runner.BASE, model=runner.MODEL, thinking=False)
    client = runner.DeepSeek(cfg, True)
    original = message()
    request = LLMRequest([original], purpose="v6_goal")
    payload = client._build_payload(request)
    assert payload["thinking"] == {"type": "disabled"}
    assert "chat_template_kwargs" not in payload
    small = json.loads(payload["messages"][0]["content"])["receipt"]
    assert small["verified_items"] == 1 and small["intent"] == "abc"
    assert "items" not in small and "a.txt" in request.messages[0].content
    assert client._build_payload(LLMRequest([original], purpose="think"))[
        "messages"
    ] == [original.wire()]
    assert [m["projected"] for m in client.measurements] == [1, 0]


@pytest.mark.parametrize(
    "changes",
    [
        dict(asset="files.create@1"),
        dict(status="pending"),
        dict(status="partial"),
        dict(items={}),
        dict(items={"a": dict(status="failed")}),
        dict(intent=None),
    ],
)
def test_keep_incomplete_or_write_evidence(study, changes):
    runner, _, _ = study
    msg = message(**changes)
    assert runner.compact_receipt(msg) is msg


def test_flash_accounting(study):
    _, report, data = study
    report.verify(data)
    assert report.cny(
        dict(cached=1_000_000, input=2_000_000, output=1_000_000)
    ) == Decimal("5.02")
    assert report.cny(
        dict(cached=1_000_000, input=2_000_000, output=1_000_000), True
    ) == Decimal("10.04")
    assert len(data["full"]["rows"]) == 20 and len(data["compact"]["rows"]) == 10
    long = data["compact"]["rows"][-1]
    assert (
        long["usage"][0]["projected"] == 3 and long["writes"] == 1 and long["recovered"]
    )


def test_detect_evidence_change(study):
    _, report, data = study
    data["compact"]["rows"][-1]["ledger_digest"] = "1" * 64
    with pytest.raises(ValueError, match="paired execution"):
        report.verify(data)


def test_reject_other_endpoints(study):
    runner, _, _ = study
    with pytest.raises(ValueError, match="provider"):
        runner.DeepSeek(Config(base_url="https://example.invalid", model=runner.MODEL))
