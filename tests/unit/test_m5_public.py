"""Check the published measurements without a model or private trace files."""

import json
from pathlib import Path

import pytest


@pytest.fixture
def measurements(monkeypatch):
    root = Path(__file__).resolve().parents[2]
    monkeypatch.syspath_prepend(str(root / "scripts"))
    import m5_public

    data = json.loads((root / "benchmarks/m5/local-01.json").read_bytes())
    return m5_public, data


def test_public_accounting(measurements):
    mod, rows = measurements
    mod.validate(rows)
    assert len(rows) == 20
    for arm in mod.ARMS:
        subset = [r for r in rows if r["arm"] == arm]
        assert mod.totals(subset)["calls"] == sum(len(r["usage"]) for r in subset)


@pytest.mark.parametrize(
    "field", ["input", "output", "calls", "writes", "manifest_sha256", "private_text"]
)
def test_tampered_export(measurements, field):
    mod, rows = measurements
    rows[0][field] = -1
    with pytest.raises(ValueError):
        mod.validate(rows)


def test_duplicate_run_is_not_a_replicate(measurements):
    mod, rows = measurements
    rows[-1] = rows[0]
    with pytest.raises(ValueError, match="duplicate"):
        mod.validate(rows)


def test_failed_trial_still_counts(measurements):
    mod, rows = measurements
    full = mod.totals(rows)
    calls = rows[0]["calls"]
    rows[0].update(
        delivered=False, outcome="undelivered", manifest_sha256=None, writes=0
    )
    mod.validate(rows)
    assert mod.totals(rows)["delivered"] == full["delivered"] - 1
    assert mod.totals(rows)["calls"] == full["calls"] and calls > 0
    assert mod.totals(rows)["tokens"] == full["tokens"]


def test_reject_private_call_payload(measurements):
    mod, rows = measurements
    rows[0]["usage"][0]["text"] = "never publish this"
    with pytest.raises(ValueError, match="invalid call"):
        mod.validate(rows)
