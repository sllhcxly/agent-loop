"""Memory file helpers: entries, paths, usage log and certificates."""

from __future__ import annotations

import json
import re
from typing import Any

from ..errors import AgentLoopError, StoreError
from .run_store import RunStore

SCHEMA_VERSION = "0.1"
EXPERIENCES_REL = "memory/experiences.json"
PITFALLS_REL = "memory/pitfalls.json"
PATHS_REL = "memory/paths.json"
USAGE_REL = "memory/usage.jsonl"
CERTS_REL = "memory/certificates.jsonl"

VALID_TYPES = {"tool", "pitfall", "experience"}
VALID_STATUSES = {"candidate", "active", "suspect", "deprecated"}


class MemorySchemaError(AgentLoopError):
    """Existing or produced memory data violates the v0 schema."""


def clean_text(value: Any) -> str:
    if value is None:
        return ""
    return re.sub(r"\s+", " ", str(value)).strip()


def confidence_for(usage: dict[str, Any]) -> float:
    helped = int(usage.get("helped", 0) or 0)
    misled = int(usage.get("misled", 0) or 0)
    raw = 0.5 + 0.15 * helped - 0.30 * misled
    return round(max(0.05, min(0.95, raw)), 2)


def claim_key(claim: Any) -> str:
    return re.sub(r"\s+", "", str(claim or "")).lower()


def normalize_usage(value: Any) -> dict[str, int]:
    if value is None:
        value = {}
    if not isinstance(value, dict):
        raise MemorySchemaError("usage must be an object")
    result: dict[str, int] = {}
    for key in ("used", "helped", "misled"):
        raw = value.get(key, 0)
        if isinstance(raw, bool):
            raise MemorySchemaError(f"usage.{key} must be an integer")
        try:
            result[key] = max(0, int(raw or 0))
        except (TypeError, ValueError) as exc:
            raise MemorySchemaError(f"usage.{key} must be an integer") from exc
    return result


def normalize_evidence(value: Any) -> list[Any]:
    if value is None:
        return []
    if not isinstance(value, list):
        raise MemorySchemaError("evidence must be a list")
    return [dict(item) if isinstance(item, dict) else item for item in value]


def normalize_memory_entry(entry: Any, *, default_type: str | None = None) -> dict[str, Any]:
    if not isinstance(entry, dict):
        raise MemorySchemaError("memory entry must be an object")
    entry_id = entry.get("id")
    if not isinstance(entry_id, str) or not entry_id.strip():
        raise MemorySchemaError("memory entry requires non-empty string id")
    entry_type = entry.get("type", default_type or "experience")
    if entry_type not in VALID_TYPES:
        raise MemorySchemaError(f"invalid memory type: {entry_type!r}")
    claim = clean_text(entry.get("claim"))
    if not claim:
        raise MemorySchemaError(f"memory entry {entry_id} requires non-empty claim")
    status = entry.get("status", "candidate")
    if status not in VALID_STATUSES:
        raise MemorySchemaError(f"invalid memory status: {status!r}")
    applicability = entry.get("applicability", {})
    if applicability is None:
        applicability = {}
    if not isinstance(applicability, dict):
        raise MemorySchemaError("applicability must be an object")
    supersedes_raw = entry.get("supersedes", [])
    if supersedes_raw is None:
        supersedes_raw = []
    if not isinstance(supersedes_raw, list) or not all(isinstance(item, str) for item in supersedes_raw):
        raise MemorySchemaError("supersedes must be a list of strings")

    result = dict(entry)
    usage = normalize_usage(entry.get("usage"))
    confidence_raw = entry.get("confidence")
    if isinstance(confidence_raw, bool):
        confidence_raw = None
    if isinstance(confidence_raw, (int, float)):
        confidence = round(float(confidence_raw), 2)
    else:
        confidence = confidence_for(usage)
    result.update(
        {
            "id": entry_id.strip(),
            "type": entry_type,
            "claim": claim,
            "applicability": dict(applicability),
            "evidence": normalize_evidence(entry.get("evidence")),
            "confidence": confidence,
            "status": status,
            "supersedes": list(supersedes_raw),
            "usage": usage,
        }
    )
    for key in ("created_at", "updated_at"):
        value = result.get(key)
        result[key] = value if isinstance(value, str) else ""
    return result


def _read_entries_file(store: RunStore, rel: str) -> list[Any] | None:
    path = store.path(rel)
    if not path.exists():
        return None
    try:
        data = store.read_json(rel)
    except StoreError as exc:
        raise MemorySchemaError(f"invalid JSON in {rel}: {exc}") from exc
    if isinstance(data, list):
        return data
    if isinstance(data, dict) and isinstance(data.get("entries"), list):
        return data["entries"]
    raise MemorySchemaError(f"{rel} must be a list or an object with entries[]")


def load_memory_entries(store: RunStore, rel: str, *, default_type: str | None = None) -> list[dict[str, Any]]:
    raw = _read_entries_file(store, rel)
    if raw is None:
        return []
    return [normalize_memory_entry(item, default_type=default_type) for item in raw]


def memory_wrapper(entries: list[dict[str, Any]], updated_at: str) -> dict[str, Any]:
    return {
        "schema_version": SCHEMA_VERSION,
        "updated_at": updated_at,
        "entries": entries,
    }


def write_memory_entries(store: RunStore, rel: str, entries: list[dict[str, Any]], updated_at: str) -> str:
    return store.write_json(rel, memory_wrapper(entries, updated_at))


def load_path_entries(store: RunStore, rel: str = PATHS_REL) -> list[dict[str, Any]]:
    raw = _read_entries_file(store, rel)
    if raw is None:
        return []
    result: list[dict[str, Any]] = []
    for item in raw:
        if not isinstance(item, dict):
            raise MemorySchemaError("path entry must be an object")
        result.append(dict(item))
    return result


def write_path_entries(store: RunStore, entries: list[dict[str, Any]], updated_at: str, rel: str = PATHS_REL) -> str:
    return store.write_json(rel, memory_wrapper(entries, updated_at))


def read_usage_events(store: RunStore, *, rel: str = USAGE_REL) -> list[dict[str, Any]]:
    path = store.path(rel)
    if not path.exists():
        return []
    try:
        with open(path, "r", encoding="utf-8") as handle:
            lines = handle.readlines()
    except OSError as exc:
        raise MemorySchemaError(f"failed to read {rel}: {exc}") from exc
    events: list[dict[str, Any]] = []
    for line_no, line in enumerate(lines, start=1):
        if not line.strip():
            continue
        try:
            item = json.loads(line)
        except json.JSONDecodeError as exc:
            raise MemorySchemaError(f"invalid JSONL in {rel}:{line_no}: {exc}") from exc
        if not isinstance(item, dict):
            raise MemorySchemaError(f"JSONL line is not an object in {rel}:{line_no}")
        events.append(item)
    return events


def append_usage_record(store: RunStore, record: dict[str, Any], *, rel: str = USAGE_REL) -> None:
    store.append_jsonl(rel, record)


def load_certificates(store: RunStore, *, rel: str = CERTS_REL) -> list[dict[str, Any]]:
    return store.read_jsonl(rel)


def read_state(store: RunStore) -> dict[str, Any]:
    try:
        data = store.read_json("state.json", default={})
    except StoreError:
        return {}
    return data if isinstance(data, dict) else {}


def read_run_checkpoints(store: RunStore) -> list[dict[str, Any]]:
    directory = store.path("l1/checkpoints")
    if not directory.is_dir():
        return []
    result: list[dict[str, Any]] = []
    for item in sorted(directory.glob("ckpt-*.json")):
        try:
            data = store.read_json(f"l1/checkpoints/{item.name}")
        except StoreError:
            continue
        if isinstance(data, dict):
            result.append(data)
    result.sort(key=lambda ckpt: int(ckpt.get("step", 0) or 0))
    return result


def read_failure_decisions(store: RunStore) -> list[dict[str, Any]]:
    directory = store.path("l2/sources/failures")
    if not directory.is_dir():
        return []
    result: list[dict[str, Any]] = []
    for item in sorted(directory.glob("fail-*.json")):
        try:
            data = store.read_json(f"l2/sources/failures/{item.name}")
        except StoreError:
            continue
        if isinstance(data, dict):
            result.append(data)
    return result
