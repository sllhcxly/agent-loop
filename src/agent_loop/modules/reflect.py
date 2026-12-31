"""Reflect: deterministic memory settlement, merges, replacements and report."""

from __future__ import annotations

import copy
import hashlib
import json
import re
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from ..config import Config
from ..errors import AgentLoopError
from ..llm.client import ChatMessage, LLMRequest
from ..store.memory import (
    EXPERIENCES_REL,
    PITFALLS_REL,
    PATHS_REL,
    USAGE_REL,
    MemorySchemaError,
    append_usage_record,
    claim_key,
    clean_text,
    confidence_for,
    load_certificates,
    load_memory_entries,
    load_path_entries,
    normalize_memory_entry,
    normalize_usage,
    read_failure_decisions,
    read_run_checkpoints,
    read_state,
    read_usage_events,
    write_memory_entries,
    write_path_entries,
)
from ..store.run_store import RunStore
from ..store.trace import Tracer

REPORT_REL = "l2/reflect/reflect-report.json"
BACKUP_DIR = "l2/reflect/backup"
MEMORY_RELS = (EXPERIENCES_REL, PITFALLS_REL, PATHS_REL, USAGE_REL)
VALID_SUGGESTION_KINDS = {"create", "merge", "replace", "reword"}
MAX_CLAIM_CHARS = 200
MAX_RATIONALE_CHARS = 80


class ReflectError(AgentLoopError):
    """Base error for reflect failures."""


@dataclass
class ScoreResult:
    entries: list[dict[str, Any]]
    transitions: list[dict[str, Any]] = field(default_factory=list)
    changed_ids: list[str] = field(default_factory=list)
    transition_counts: dict[str, int] = field(default_factory=dict)
    evidence_truncated: list[dict[str, Any]] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return {
            "entries": self.entries,
            "transitions": self.transitions,
            "changed_ids": list(self.changed_ids),
            "transition_counts": dict(self.transition_counts),
            "evidence_truncated": list(self.evidence_truncated),
        }


@dataclass
class ReflectResult:
    next_state: str
    report_pointer: str | None = None
    changed_ids: list[str] = field(default_factory=list)
    transition_counts: dict[str, int] = field(default_factory=dict)
    report: dict[str, Any] | None = None
    refs: list[str] = field(default_factory=list)
    skipped: bool = False
    error: str | None = None

    def to_dict(self) -> dict[str, Any]:
        data: dict[str, Any] = {
            "next_state": self.next_state,
            "report_pointer": self.report_pointer,
            "changed_ids": list(self.changed_ids),
            "transition_counts": dict(self.transition_counts),
            "refs": list(self.refs),
            "skipped": self.skipped,
        }
        if self.error is not None:
            data["error"] = self.error
        return data

    @property
    def report_pointer_list(self) -> list[str]:
        return [self.report_pointer] if self.report_pointer else []

    def __getitem__(self, key: str) -> Any:
        return getattr(self, key)


def _now_iso() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="milliseconds").replace("+00:00", "Z")


def _get(obj: Any, key: str, default: Any = None) -> Any:
    if obj is None:
        return default
    if isinstance(obj, dict):
        return obj.get(key, default)
    return getattr(obj, key, default)


def _cfg(cfg: Any, key: str, default: Any) -> Any:
    if cfg is None:
        return default
    if isinstance(cfg, dict):
        return cfg.get(key, default)
    return getattr(cfg, key, default)


def _sha256_json(value: Any) -> str:
    payload = json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def _canonical(value: Any) -> str:
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"))


def _is_use_record(event: Any) -> bool:
    if not isinstance(event, dict):
        return False
    record = event.get("record")
    return record in (None, "use", "")


def _verify_dict(value: Any) -> dict[str, Any] | None:
    if value is None:
        return None
    if isinstance(value, dict):
        return dict(value)
    data: dict[str, Any] = {}
    for key in ("verify_id", "action_id", "passed", "observed", "error_signature", "detail"):
        if hasattr(value, key):
            data[key] = getattr(value, key)
    if "passed" not in data and not data.get("verify_id"):
        return None
    return data


def _build_verify_map(inputs: dict[str, Any], checkpoints: list[dict[str, Any]], final_verify: dict[str, Any]) -> dict[str, dict[str, Any]]:
    mapping: dict[str, dict[str, Any]] = {}

    def add(value: Any, *, overwrite: bool = False) -> None:
        item = _verify_dict(value)
        if item is None:
            return
        verify_id = item.get("verify_id") or item.get("id")
        if not isinstance(verify_id, str) or not verify_id:
            return
        item["verify_id"] = verify_id
        if overwrite or verify_id not in mapping:
            mapping[verify_id] = item

    for key in ("verify_results", "verifies", "verify_responses"):
        raw = inputs.get(key)
        if isinstance(raw, dict):
            if raw.get("verify_id") or "passed" in raw:
                add(raw, overwrite=True)
            else:
                for value in raw.values():
                    add(value, overwrite=True)
        elif isinstance(raw, list):
            for value in raw:
                add(value, overwrite=True)
    add(final_verify, overwrite=True)
    for ckpt in checkpoints:
        if not isinstance(ckpt, dict):
            continue
        last_result = ckpt.get("last_result")
        if not isinstance(last_result, dict):
            continue
        verify_id = last_result.get("verify_id")
        if isinstance(verify_id, str) and verify_id:
            add(
                {
                    "verify_id": verify_id,
                    "action_id": last_result.get("action_id"),
                    "passed": last_result.get("passed"),
                    "observed": last_result.get("observed_excerpt", ""),
                    "source": "checkpoint",
                }
            )
    return mapping


def _normalize_decision(raw: Any) -> dict[str, Any] | None:
    if not isinstance(raw, dict):
        return None
    data = dict(raw)
    nested = raw.get("decision")
    if isinstance(nested, dict):
        for key, value in nested.items():
            data.setdefault(key, value)
    return data


def _decision_field(decision: dict[str, Any], key: str, default: Any = None) -> Any:
    if key in decision:
        return decision[key]
    nested = decision.get("decision")
    if isinstance(nested, dict):
        return nested.get(key, default)
    return default


def _misled_refs(entry_id: str, verify_id: str | None, decisions: list[dict[str, Any]]) -> list[str]:
    refs: list[str] = []
    for decision in decisions:
        if not isinstance(decision, dict):
            continue
        ids = _decision_field(decision, "misled_entry_ids") or _decision_field(decision, "misled_ids") or []
        if not isinstance(ids, list) or entry_id not in ids:
            continue
        dv = _decision_field(decision, "verify_id")
        if dv is None and verify_id is not None:
            # A fail decision without verify_id applies to failed verifies in this run.
            pass
        elif dv is not None and verify_id is not None and str(dv) != str(verify_id):
            continue
        ref = (
            _decision_field(decision, "verify_id")
            or _decision_field(decision, "fail_id")
            or _decision_field(decision, "failure_signature")
            or decision.get("fail_id")
            or decision.get("failure_signature")
            or verify_id
            or "misled"
        )
        text = str(ref)
        if text not in refs:
            refs.append(text)
    return refs


def _evidence_ref_of(item: Any) -> str:
    if isinstance(item, dict):
        ref = item.get("ref") or item.get("verify_id") or item.get("evidence_ref") or item.get("path") or item.get("id")
        return str(ref) if ref is not None else _canonical(item)
    return str(item)


def _evidence_key(item: Any) -> str:
    if isinstance(item, dict):
        return "|".join(str(item.get(k, "")) for k in ("kind", "ref", "run_id", "outcome"))
    return f"str|{item}"


def _merge_evidence(lists: list[list[Any]]) -> list[Any]:
    seen: set[str] = set()
    merged: list[Any] = []
    for items in lists:
        for item in items:
            key = _evidence_key(item)
            if key in seen:
                continue
            seen.add(key)
            merged.append(copy.deepcopy(item))
    merged.sort(key=lambda item: (_evidence_ref_of(item), _evidence_key(item)))
    return merged


def _make_pointer(ref: str, run_id: str | None, *, outcome: str) -> dict[str, Any]:
    text = str(ref)
    if text.startswith("fail-") or "|" in text or text.startswith("failure"):
        kind = "fail_decision"
    elif text.startswith("ver-") or text.startswith("verify"):
        kind = "verify"
    elif text.startswith("run_marker") or text.startswith("run:"):
        kind = "run_marker"
    elif text.startswith("ckpt-"):
        kind = "checkpoint"
    else:
        kind = "ref"
    return {"kind": kind, "ref": text, "run_id": run_id, "outcome": outcome}


def _append_evidence(entry: dict[str, Any], refs: list[str], *, run_id: str | None, outcome: str, max_evidence: int) -> tuple[int, list[dict[str, Any]]]:
    evidence = entry.setdefault("evidence", [])
    if not isinstance(evidence, list):
        evidence = []
        entry["evidence"] = evidence
    existing_keys = {_evidence_key(item) for item in evidence}
    added: list[dict[str, Any]] = []
    for ref in refs:
        if not str(ref).strip():
            continue
        pointer = _make_pointer(str(ref), run_id, outcome=outcome)
        key = _evidence_key(pointer)
        if key in existing_keys:
            continue
        existing_keys.add(key)
        evidence.append(pointer)
        added.append(pointer)
    truncated = 0
    if len(evidence) > max_evidence:
        truncated = len(evidence) - max_evidence
        del evidence[:truncated]
    return truncated, added


def _marker_ref(markers: list[tuple[int, dict[str, Any]]], run_id: str | None) -> str:
    if markers:
        last = markers[-1][1]
        ident = last.get("run_id") or last.get("run_seq") or len(markers)
        return f"run_marker:{ident}"
    return f"run_marker:{run_id or 'current'}"


def _current_run_markers(events: list[dict[str, Any]]) -> list[tuple[int, dict[str, Any]]]:
    return [(idx, event) for idx, event in enumerate(events) if isinstance(event, dict) and event.get("record") == "run_marker"]


def _unique_uses(events: list[dict[str, Any]]) -> list[tuple[int, dict[str, Any]]]:
    seen: set[tuple[Any, ...]] = set()
    result: list[tuple[int, dict[str, Any]]] = []
    for index, event in enumerate(events):
        if not _is_use_record(event):
            continue
        entry_id = event.get("entry_id")
        if not entry_id:
            continue
        verify_id = event.get("verify_id")
        if verify_id is not None:
            dedup_key: tuple[Any, ...] = (str(entry_id), str(verify_id))
        else:
            dedup_key = (str(entry_id), "no-verify", index)
        if dedup_key in seen:
            continue
        seen.add(dedup_key)
        result.append((index, event))
    return result


def _runs_since(
    entry: dict[str, Any],
    entry_use_indices: list[int],
    markers: list[tuple[int, dict[str, Any]]],
) -> int:
    if entry_use_indices:
        last_idx = max(entry_use_indices)
        return sum(1 for idx, _ in markers if idx > last_idx)
    created_run_seq = entry.get("created_run_seq")
    if isinstance(created_run_seq, int) and not isinstance(created_run_seq, bool):
        return sum(1 for _, marker in markers if int(marker.get("run_seq", 0) or 0) > created_run_seq)
    created_at = entry.get("created_at")
    if created_at:
        with_ts = [marker for _, marker in markers if marker.get("ts")]
        if with_ts:
            return sum(1 for marker in with_ts if str(marker.get("ts")) > str(created_at))
    return len(markers)


def _existing_evidence_refs(entry: dict[str, Any]) -> list[str]:
    refs: list[str] = []
    for item in entry.get("evidence", []) or []:
        ref = _evidence_ref_of(item)
        if ref and ref not in refs:
            refs.append(ref)
    return refs


def score_entries(
    entries: list[dict[str, Any]],
    events: list[dict[str, Any]],
    decisions: list[dict[str, Any]] | None = None,
    cfg: Any = None,
    *,
    verify_results: Any = None,
    current_events: list[dict[str, Any]] | None = None,
    run_id: str | None = None,
    now: str | None = None,
) -> ScoreResult:
    """Pure deterministic scoring for memory entries (one transition max per entry)."""
    timestamp = now or _now_iso()
    decisions = [item for item in (decisions or []) if isinstance(item, dict)]
    stale_after = int(_cfg(cfg, "reflect_stale_after_runs", 20))
    deprecate_after = int(_cfg(cfg, "reflect_deprecate_after_runs", 10))
    max_evidence = int(_cfg(cfg, "reflect_max_evidence", 10))

    normalized: list[dict[str, Any]] = []
    for item in entries:
        normalized.append(normalize_memory_entry(item))

    verify_map = _build_verify_map({"verify_results": verify_results}, [], {})
    all_events = [event for event in events if isinstance(event, dict)]
    markers = _current_run_markers(all_events)
    unique_uses = _unique_uses(all_events)
    if current_events is None:
        if markers:
            start = markers[-1][0] + 1
            current = all_events[start:]
        else:
            current = all_events
    else:
        current = [event for event in current_events if isinstance(event, dict)]
    current_unique = _unique_uses(current)

    entries_by_id = {entry["id"]: entry for entry in normalized}
    uses_by_entry: dict[str, list[tuple[int, dict[str, Any]]]] = {}
    for index, event in unique_uses:
        if event.get("entry_kind") == "path":
            continue
        entry_id = str(event.get("entry_id"))
        if entry_id in entries_by_id:
            uses_by_entry.setdefault(entry_id, []).append((index, event))
    current_uses_by_entry: dict[str, list[dict[str, Any]]] = {}
    for _, event in current_unique:
        if event.get("entry_kind") == "path":
            continue
        entry_id = str(event.get("entry_id"))
        if entry_id in entries_by_id:
            current_uses_by_entry.setdefault(entry_id, []).append(event)

    transitions: list[dict[str, Any]] = []
    changed_ids: list[str] = []
    transition_counts: dict[str, int] = {}
    evidence_truncated: list[dict[str, Any]] = []
    changed_set: set[str] = set()

    def evaluate_use(event: dict[str, Any]) -> tuple[str, str | None]:
        """Return ('helped'|'misled'|'neutral', ref)."""
        verify_id = event.get("verify_id")
        vid = str(verify_id) if verify_id is not None else None
        result = verify_map.get(vid) if vid else None
        if result is None:
            return "neutral", vid
        passed = result.get("passed")
        entry_id = str(event.get("entry_id"))
        if passed is True:
            return "helped", vid or (str(result.get("action_id")) if result.get("action_id") else None)
        if passed is False:
            misled = _misled_refs(entry_id, vid, decisions)
            if misled:
                return "misled", misled[0]
            return "neutral", vid
        return "neutral", vid

    for entry in normalized:
        entry_id = entry["id"]
        entry_uses = uses_by_entry.get(entry_id, [])
        totals = {"used": 0, "helped": 0, "misled": 0}
        helped_refs: list[str] = []
        misled_refs: list[str] = []
        if entry_uses:
            for _, event in entry_uses:
                totals["used"] += 1
                outcome, ref = evaluate_use(event)
                if outcome == "helped":
                    totals["helped"] += 1
                    if ref:
                        helped_refs.append(ref)
                elif outcome == "misled":
                    totals["misled"] += 1
                    if ref:
                        misled_refs.append(ref)
        else:
            stored = entry.get("usage") or {}
            if any(int(stored.get(k, 0) or 0) > 0 for k in ("used", "helped", "misled")):
                totals = normalize_usage(stored)

        new_helped_refs: list[str] = []
        new_misled_refs: list[str] = []
        new_helped = 0
        new_misled = 0
        for event in current_uses_by_entry.get(entry_id, []):
            outcome, ref = evaluate_use(event)
            if outcome == "helped":
                new_helped += 1
                if ref:
                    new_helped_refs.append(ref)
            elif outcome == "misled":
                new_misled += 1
                if ref:
                    new_misled_refs.append(ref)

        use_indices = [index for index, _ in entry_uses]
        runs_since = _runs_since(entry, use_indices, markers)
        old_status = entry["status"]
        new_status = old_status
        reason = ""
        trigger_refs: list[str] = []
        net = totals["helped"] - 2 * totals["misled"]

        if old_status == "candidate":
            if totals["helped"] >= 2 and totals["misled"] == 0:
                new_status = "active"
                reason = "helped_ge_2"
                trigger_refs = helped_refs
            elif totals["misled"] >= 1 and totals["helped"] == 0:
                new_status = "deprecated"
                reason = "candidate_misled"
                trigger_refs = misled_refs
            elif totals["used"] == 0 and runs_since >= stale_after:
                new_status = "deprecated"
                reason = "never_used_stale"
                trigger_refs = [_marker_ref(markers, run_id)]
        elif old_status == "active":
            if totals["misled"] >= 2 and net <= -2:
                new_status = "deprecated"
                reason = "misled_deprecated"
                trigger_refs = misled_refs
            elif totals["misled"] >= 1 and net <= 0:
                new_status = "suspect"
                reason = "misled_suspect"
                trigger_refs = misled_refs
            elif runs_since >= stale_after:
                new_status = "suspect"
                reason = "stale_suspect"
                trigger_refs = [_marker_ref(markers, run_id)]
        elif old_status == "suspect":
            if new_helped >= 2 and new_misled == 0:
                new_status = "active"
                reason = "suspect_recovered"
                trigger_refs = new_helped_refs or helped_refs
            elif new_misled >= 1:
                new_status = "deprecated"
                reason = "suspect_misled_again"
                trigger_refs = new_misled_refs or misled_refs
            elif runs_since >= stale_after + deprecate_after:
                new_status = "deprecated"
                reason = "stale_deprecated"
                trigger_refs = [_marker_ref(markers, run_id)]
        # deprecated is terminal.

        usage_changed = totals != entry.get("usage")
        status_changed = new_status != old_status
        if not usage_changed and not status_changed:
            continue

        entry["usage"] = dict(totals)
        entry["confidence"] = confidence_for(totals)
        entry["status"] = new_status
        entry["updated_at"] = timestamp
        changed_set.add(entry_id)

        if status_changed:
            if not trigger_refs:
                trigger_refs = _existing_evidence_refs(entry)
            if not trigger_refs:
                trigger_refs = [f"run:{run_id or 'current'}"]
            outcome = "passed" if new_status == "active" else ("rejected" if new_status == "deprecated" else "uncertain")
            truncated, _ = _append_evidence(
                entry,
                trigger_refs,
                run_id=run_id,
                outcome=outcome,
                max_evidence=max_evidence,
            )
            if truncated:
                evidence_truncated.append({"entry_id": entry_id, "dropped": truncated})
            transitions.append(
                {
                    "entry_id": entry_id,
                    "from": old_status,
                    "to": new_status,
                    "reason": reason,
                    "evidence_refs": list(dict.fromkeys(trigger_refs)),
                    "runs_since_last_use": runs_since,
                    "usage": dict(totals),
                }
            )
            transition_counts[new_status] = transition_counts.get(new_status, 0) + 1

    return ScoreResult(
        entries=normalized,
        transitions=transitions,
        changed_ids=[entry["id"] for entry in normalized if entry["id"] in changed_set],
        transition_counts=transition_counts,
        evidence_truncated=evidence_truncated,
    )


def _merge_key(entry: dict[str, Any]) -> tuple[Any, ...]:
    applicability = entry.get("applicability") if isinstance(entry.get("applicability"), dict) else {}
    tools = applicability.get("tools")
    tools_key = tuple(sorted(str(item) for item in tools)) if isinstance(tools, list) else ()
    return (
        entry.get("type"),
        applicability.get("domain", ""),
        tools_key,
        claim_key(entry.get("claim", "")),
    )


def merge_exact_entries(
    entries: list[dict[str, Any]],
    *,
    cfg: Any = None,
    now: str | None = None,
    transitions: list[dict[str, Any]] | None = None,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], list[str]]:
    timestamp = now or _now_iso()
    groups: dict[tuple[Any, ...], list[int]] = {}
    for index, entry in enumerate(entries):
        if entry.get("status") not in {"candidate", "suspect"}:
            continue
        groups.setdefault(_merge_key(entry), []).append(index)
    merges: list[dict[str, Any]] = []
    changed: list[str] = []
    for key, indices in groups.items():
        if len(indices) < 2:
            continue
        ordered = sorted(
            indices,
            key=lambda idx: (str(entries[idx].get("created_at", "")), idx),
        )
        survivor_idx = ordered[0]
        survivor = entries[survivor_idx]
        merged_ids = [entries[idx]["id"] for idx in ordered[1:]]
        usage = {"used": 0, "helped": 0, "misled": 0}
        evidence_lists: list[list[Any]] = []
        for idx in ordered:
            item_usage = normalize_usage(entries[idx].get("usage"))
            for field_name in usage:
                usage[field_name] += item_usage[field_name]
            evidence_lists.append(list(entries[idx].get("evidence", []) or []))
        survivor["usage"] = usage
        survivor["confidence"] = confidence_for(usage)
        merged_evidence = _merge_evidence(evidence_lists)
        max_evidence = int(_cfg(cfg, "reflect_max_evidence", 10))
        if len(merged_evidence) > max_evidence:
            merged_evidence = merged_evidence[-max_evidence:]
        survivor["evidence"] = merged_evidence
        supersedes = list(survivor.get("supersedes", []) or [])
        for other_id in merged_ids:
            if other_id not in supersedes:
                supersedes.append(other_id)
        survivor["supersedes"] = supersedes
        survivor["updated_at"] = timestamp
        changed.append(survivor["id"])
        for idx in ordered[1:]:
            other = entries[idx]
            other["status"] = "deprecated"
            other["updated_at"] = timestamp
            changed.append(other["id"])
        merges.append(
            {
                "survivor_id": survivor["id"],
                "merged_ids": merged_ids,
                "reason": "exact_merge",
                "evidence_refs": [
                    _evidence_ref_of(item)
                    for item in merged_evidence
                    if _evidence_ref_of(item)
                ][:3],
            }
        )
    return entries, merges, list(dict.fromkeys(changed))


def _next_id(entries: list[dict[str, Any]], prefix: str) -> str:
    used = {str(entry.get("id")) for entry in entries}
    max_num = 0
    pattern = re.compile(rf"^{re.escape(prefix)}-(\d+)$")
    for entry_id in used:
        match = pattern.match(entry_id)
        if match:
            max_num = max(max_num, int(match.group(1)))
    number = max_num + 1
    while f"{prefix}-{number:04d}" in used:
        number += 1
    return f"{prefix}-{number:04d}"


def _extract_pitfall_drafts(
    decisions: list[dict[str, Any]],
    entries: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    drafts: list[dict[str, Any]] = []
    for decision in decisions:
        if not isinstance(decision, dict):
            continue
        draft = decision.get("pitfall_draft")
        if not isinstance(draft, dict):
            draft = decision.get("pitfall")
        if not isinstance(draft, dict):
            if decision.get("type") == "pitfall" or (decision.get("claim") and decision.get("status")):
                draft = decision
            else:
                signature = decision.get("failure_signature") or ""
                attribution = decision.get("attribution") or "unknown"
                hint = decision.get("hint") or ""
                if not signature and not hint:
                    continue
                claim = clean_text(f"{attribution}: {hint or signature}")[:200]
                digest = hashlib.sha1(str(signature or claim).encode("utf-8")).hexdigest()[:8]
                draft = {
                    "id": f"pit-{digest}",
                    "type": "pitfall",
                    "claim": claim,
                    "applicability": {},
                    "evidence": [ref for ref in (decision.get("verify_id"), decision.get("fail_id")) if ref],
                    "confidence": 0.4,
                    "status": "candidate",
                    "usage": {"used": 0, "helped": 0, "misled": 0},
                }
        if not isinstance(draft, dict):
            continue
        claim = clean_text(draft.get("claim"))
        if not claim:
            continue
        evidence = draft.get("evidence") if isinstance(draft.get("evidence"), list) else []
        evidence = list(evidence)
        for extra in (decision.get("verify_id"), decision.get("fail_id")):
            if isinstance(extra, str) and extra and extra not in evidence:
                evidence.append(extra)
        drafts.append(
            {
                **draft,
                "type": "pitfall",
                "claim": claim[:200],
                "applicability": dict(draft.get("applicability")) if isinstance(draft.get("applicability"), dict) else {},
                "evidence": evidence,
                "status": "candidate",
                "supersedes": list(draft.get("supersedes", []) or []) if isinstance(draft.get("supersedes"), list) else [],
                "usage": normalize_usage(draft.get("usage")),
            }
        )
    return drafts


def _absorb_failure_drafts(
    entries: list[dict[str, Any]],
    decisions: list[dict[str, Any]],
    *,
    run_seq: int,
    now: str,
    max_evidence: int,
) -> tuple[list[dict[str, Any]], list[str], list[dict[str, Any]]]:
    new_ids: list[str] = []
    discarded: list[dict[str, Any]] = []
    drafts = _extract_pitfall_drafts(decisions, entries)
    for draft in drafts:
        key = _merge_key(draft)
        matches = [
            entry
            for entry in entries
            if _merge_key(entry) == key and entry.get("status") in {"active", "candidate", "suspect"}
        ]
        if matches:
            existing = matches[0]
            if existing.get("status") == "active":
                discarded.append(
                    {
                        "draft_id": draft.get("id"),
                        "existing_id": existing["id"],
                        "action": "discarded_duplicate_of_active",
                    }
                )
                continue
            merged = _merge_evidence([list(existing.get("evidence", []) or []), list(draft.get("evidence", []) or [])])
            if len(merged) > max_evidence:
                merged = merged[-max_evidence:]
            existing["evidence"] = merged
            existing["updated_at"] = now
            discarded.append(
                {
                    "draft_id": draft.get("id"),
                    "existing_id": existing["id"],
                    "action": "merged_into_existing",
                }
            )
            continue
        entry_id = clean_text(draft.get("id"))
        existing_ids = {str(entry.get("id")) for entry in entries}
        if not entry_id or entry_id in existing_ids:
            entry_id = _next_id(entries, "mem-pit")
        entry = normalize_memory_entry(
            {
                **draft,
                "id": entry_id,
                "type": "pitfall",
                "status": "candidate",
                "usage": {"used": 0, "helped": 0, "misled": 0},
                "confidence": draft.get("confidence", 0.4),
                "supersedes": draft.get("supersedes", []),
                "created_at": draft.get("created_at") or now,
                "updated_at": now,
                "created_run_seq": run_seq,
            },
            default_type="pitfall",
        )
        entries.append(entry)
        new_ids.append(entry_id)
    return entries, new_ids, discarded


def _known_refs(
    verify_map: dict[str, dict[str, Any]],
    checkpoints: list[dict[str, Any]],
    decisions: list[dict[str, Any]],
    final_verify: dict[str, Any],
) -> tuple[set[str], set[str]]:
    known: set[str] = set()
    hard: set[str] = set()
    for verify_id, result in verify_map.items():
        known.add(verify_id)
        hard.add(verify_id)
        action_id = result.get("action_id")
        if isinstance(action_id, str) and action_id:
            known.add(action_id)
    if final_verify.get("verify_id"):
        known.add(str(final_verify["verify_id"]))
        hard.add(str(final_verify["verify_id"]))
    for ckpt in checkpoints:
        if not isinstance(ckpt, dict):
            continue
        checkpoint_id = ckpt.get("checkpoint_id")
        if isinstance(checkpoint_id, str) and checkpoint_id:
            known.add(checkpoint_id)
        last_result = ckpt.get("last_result")
        if isinstance(last_result, dict):
            for key in ("verify_id", "action_id"):
                value = last_result.get(key)
                if isinstance(value, str) and value:
                    known.add(value)
                    if key == "verify_id":
                        hard.add(value)
    for decision in decisions:
        if not isinstance(decision, dict):
            continue
        for key in ("fail_id", "failure_signature", "verify_id", "action_id"):
            value = _decision_field(decision, key)
            if isinstance(value, str) and value:
                known.add(value)
                if key in {"fail_id", "failure_signature", "verify_id"}:
                    hard.add(value)
    return known, hard


def _call_llm_suggestions(
    llm: Any,
    *,
    cfg: Any,
    entries: list[dict[str, Any]],
    decisions: list[dict[str, Any]],
    final_verify: dict[str, Any],
    tracer: Any = None,
    step: int = 0,
) -> tuple[list[Any] | None, str | None]:
    if llm is None:
        return None, "llm_unavailable"
    summaries = [
        {
            "id": entry.get("id"),
            "type": entry.get("type"),
            "claim": str(entry.get("claim", ""))[:120],
            "applicability": entry.get("applicability", {}),
            "status": entry.get("status"),
            "usage": entry.get("usage", {}),
        }
        for entry in entries[:10]
    ]
    payload = {
        "entries": summaries,
        "fail_decisions": [
            {
                "fail_id": _decision_field(item, "fail_id"),
                "failure_signature": _decision_field(item, "failure_signature"),
                "attribution": _decision_field(item, "attribution"),
                "hint": str(_decision_field(item, "hint", ""))[:160],
            }
            for item in decisions[:5]
        ],
        "final_verify": {
            "passed": final_verify.get("passed"),
            "verify_id": final_verify.get("verify_id"),
        },
        "output": {
            "suggestions": [
                {
                    "kind": "create|merge|replace|reword",
                    "claim": "...",
                    "applicability": {},
                    "target_ids": [],
                    "evidence_refs": [],
                    "rationale": "<=80字",
                }
            ]
        },
        "max_suggestions": int(_cfg(cfg, "reflect_max_llm_suggestions", 5)),
    }
    req = LLMRequest(
        messages=[
            ChatMessage("system", "你是记忆审查助手，只提出建议，不修改状态。只输出一个 JSON 对象：{\"suggestions\":[...]}。"),
            ChatMessage("user", json.dumps(payload, ensure_ascii=False)),
        ],
        purpose="reflect_assist",
        thinking=False,
        temperature=0.2,
        max_tokens=800,
    )
    try:
        resp = llm.complete(req)
    except Exception as exc:
        return None, f"llm_error:{type(exc).__name__}"
    if tracer is not None:
        log_llm = getattr(tracer, "log_llm", None)
        if callable(log_llm):
            try:
                log_llm(step, req, resp, purpose="reflect_assist", state="reflect", log_raw=False)
            except Exception:
                pass
    try:
        text = str(getattr(resp, "text", "") or "").strip()
        if text.startswith("```"):
            text = re.sub(r"^```[a-zA-Z]*\n?|\n?```$", "", text).strip()
        data = json.loads(text)
    except Exception:
        return None, "llm_non_json"
    if not isinstance(data, dict) or not isinstance(data.get("suggestions"), list):
        return None, "llm_bad_schema"
    return data["suggestions"], None


def _short_applicability_ok(old: dict[str, Any], new: dict[str, Any]) -> bool:
    if not old:
        return True
    if not new:
        return True
    old_domain = old.get("domain")
    new_domain = new.get("domain", old_domain)
    if old_domain and new_domain != old_domain:
        return False
    old_tools = old.get("tools")
    if isinstance(old_tools, list) and old_tools:
        new_tools = new.get("tools", old_tools)
        if not isinstance(new_tools, list) or not set(str(x) for x in new_tools).issubset(set(str(x) for x in old_tools)):
            return False
    return True


def _apply_suggestions(
    suggestions: list[Any],
    entries: list[dict[str, Any]],
    *,
    cfg: Any,
    known_refs: set[str],
    hard_refs: set[str],
    run_id: str | None,
    run_seq: int,
    now: str,
    max_evidence: int,
    transitions: list[dict[str, Any]],
    transition_counts: dict[str, int],
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], list[dict[str, Any]], list[str], list[str]]:
    max_suggestions = int(_cfg(cfg, "reflect_max_llm_suggestions", 5))
    reported: list[dict[str, Any]] = []
    merges: list[dict[str, Any]] = []
    new_ids: list[str] = []
    changed: list[str] = []
    entries_by_id = {entry["id"]: entry for entry in entries}

    def reject(item: dict[str, Any], reason: str) -> None:
        item["applied"] = False
        item["reason"] = reason
        reported.append(item)

    for raw in suggestions[:max_suggestions]:
        suggestion = dict(raw) if isinstance(raw, dict) else {"raw": raw}
        if not isinstance(raw, dict):
            reject(suggestion, "invalid_suggestion")
            continue
        kind = suggestion.get("kind")
        if kind not in VALID_SUGGESTION_KINDS:
            reject(suggestion, "invalid_kind")
            continue
        claim = clean_text(suggestion.get("claim"))
        if kind in {"create", "replace"} and not claim:
            reject(suggestion, "claim_required")
            continue
        if len(claim) > MAX_CLAIM_CHARS:
            reject(suggestion, "claim_too_long")
            continue
        rationale = clean_text(suggestion.get("rationale", ""))
        if len(rationale) > MAX_RATIONALE_CHARS:
            suggestion["rationale"] = rationale[:MAX_RATIONALE_CHARS]
        applicability = suggestion.get("applicability", {})
        if applicability is None:
            applicability = {}
        if not isinstance(applicability, dict):
            reject(suggestion, "applicability_must_be_object")
            continue
        target_ids_raw = suggestion.get("target_ids", [])
        if not isinstance(target_ids_raw, list) or not all(isinstance(item, str) for item in target_ids_raw):
            reject(suggestion, "target_ids_must_be_list")
            continue
        evidence_raw = suggestion.get("evidence_refs", [])
        if not isinstance(evidence_raw, list) or not all(isinstance(item, str) for item in evidence_raw):
            reject(suggestion, "evidence_refs_must_be_list")
            continue
        evidence_refs = [ref for ref in evidence_raw if ref]
        invalid_refs = [ref for ref in evidence_refs if ref not in known_refs]
        if invalid_refs:
            reject(suggestion, "unresolvable_evidence_refs")
            continue

        if kind == "reword":
            reject(suggestion, "reported_only")
            continue
        if kind == "create":
            if not evidence_refs:
                reject(suggestion, "evidence_refs_required")
                continue
            entry_type = suggestion.get("type") if suggestion.get("type") in {"tool", "experience"} else "experience"
            candidate = {
                "id": _next_id(entries, "mem-pit" if entry_type == "pitfall" else "mem-exp"),
                "type": entry_type,
                "claim": claim,
                "applicability": dict(applicability),
                "evidence": [_make_pointer(ref, run_id, outcome="created") for ref in evidence_refs],
                "confidence": 0.5,
                "status": "candidate",
                "supersedes": [],
                "usage": {"used": 0, "helped": 0, "misled": 0},
                "created_at": now,
                "updated_at": now,
                "created_run_seq": run_seq,
            }
            candidate = normalize_memory_entry(candidate, default_type=entry_type)
            entries.append(candidate)
            entries_by_id[candidate["id"]] = candidate
            new_ids.append(candidate["id"])
            changed.append(candidate["id"])
            suggestion["applied"] = True
            suggestion["reason"] = "created"
            suggestion["entry_id"] = candidate["id"]
            reported.append(suggestion)
            continue

        if kind == "replace":
            if not evidence_refs:
                reject(suggestion, "hard_evidence_required")
                continue
            if not any(ref in hard_refs for ref in evidence_refs):
                reject(suggestion, "hard_evidence_required")
                continue
            targets = [entries_by_id[tid] for tid in target_ids_raw if tid in entries_by_id]
            targets = [target for target in targets if target.get("status") in {"active", "suspect", "candidate"}]
            if not targets:
                reject(suggestion, "target_not_replaceable")
                continue
            old = targets[0]
            if not _short_applicability_ok(old.get("applicability", {}) or {}, applicability):
                reject(suggestion, "applicability_broadened")
                continue
            new_applicability = dict(applicability) if applicability else dict(old.get("applicability", {}) or {})
            entry_type = old.get("type") if old.get("type") in {"tool", "experience", "pitfall"} else "experience"
            new_entry = normalize_memory_entry(
                {
                    "id": _next_id(entries, "mem-pit" if entry_type == "pitfall" else "mem-exp"),
                    "type": entry_type,
                    "claim": claim,
                    "applicability": new_applicability,
                    "evidence": [_make_pointer(ref, run_id, outcome="replaced") for ref in evidence_refs],
                    "confidence": 0.5,
                    "status": "candidate",
                    "supersedes": [target["id"] for target in targets],
                    "usage": {"used": 0, "helped": 0, "misled": 0},
                    "created_at": now,
                    "updated_at": now,
                    "created_run_seq": run_seq,
                },
                default_type=entry_type,
            )
            for target in targets:
                old_status = target.get("status")
                target["status"] = "deprecated"
                target["updated_at"] = now
                _append_evidence(target, evidence_refs, run_id=run_id, outcome="replaced", max_evidence=max_evidence)
                transitions.append(
                    {
                        "entry_id": target["id"],
                        "from": old_status,
                        "to": "deprecated",
                        "reason": "replaced_by_suggestion",
                        "evidence_refs": list(dict.fromkeys(evidence_refs)),
                    }
                )
                transition_counts["deprecated"] = transition_counts.get("deprecated", 0) + 1
                changed.append(target["id"])
            entries.append(new_entry)
            entries_by_id[new_entry["id"]] = new_entry
            new_ids.append(new_entry["id"])
            changed.append(new_entry["id"])
            suggestion["applied"] = True
            suggestion["reason"] = "replaced"
            suggestion["entry_id"] = new_entry["id"]
            reported.append(suggestion)
            continue

        if kind == "merge":
            if not evidence_refs:
                reject(suggestion, "evidence_refs_required")
                continue
            targets = [entries_by_id[tid] for tid in target_ids_raw if tid in entries_by_id]
            targets = [target for target in targets if target.get("status") in {"active", "suspect", "candidate"}]
            if len(targets) < 2:
                reject(suggestion, "merge_targets_invalid")
                continue
            ordered = sorted(enumerate(targets), key=lambda pair: (str(pair[1].get("created_at", "")), pair[0]))
            survivor = ordered[0][1]
            others = [entry for _, entry in ordered[1:]]
            usage = normalize_usage(survivor.get("usage"))
            for other in others:
                other_usage = normalize_usage(other.get("usage"))
                for field_name in usage:
                    usage[field_name] += other_usage[field_name]
            survivor["usage"] = usage
            survivor["confidence"] = confidence_for(usage)
            evidence_lists = [list(survivor.get("evidence", []) or [])] + [list(item.get("evidence", []) or []) for item in others]
            evidence_lists.append([_make_pointer(ref, run_id, outcome="merged") for ref in evidence_refs])
            merged_evidence = _merge_evidence(evidence_lists)
            if len(merged_evidence) > max_evidence:
                merged_evidence = merged_evidence[-max_evidence:]
            survivor["evidence"] = merged_evidence
            supersedes = list(survivor.get("supersedes", []) or [])
            for other in others:
                if other["id"] not in supersedes:
                    supersedes.append(other["id"])
                other["status"] = "deprecated"
                other["updated_at"] = now
                changed.append(other["id"])
            survivor["supersedes"] = supersedes
            survivor["updated_at"] = now
            changed.append(survivor["id"])
            merges.append(
                {
                    "survivor_id": survivor["id"],
                    "merged_ids": [item["id"] for item in others],
                    "reason": "llm_merge",
                    "evidence_refs": list(dict.fromkeys(evidence_refs)),
                }
            )
            suggestion["applied"] = True
            suggestion["reason"] = "merged"
            suggestion["survivor_id"] = survivor["id"]
            reported.append(suggestion)

    return entries, reported, merges, new_ids, list(dict.fromkeys(changed))


def _update_paths(
    paths: list[dict[str, Any]],
    events: list[dict[str, Any]],
    verify_map: dict[str, dict[str, Any]],
    decisions: list[dict[str, Any]],
    certificates: list[dict[str, Any]],
    *,
    cfg: Any,
    now: str,
    run_id: str | None,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], list[str], list[dict[str, Any]]]:
    unique_uses = _unique_uses(events)
    changed_ids: list[str] = []
    updated_ids: list[str] = []
    path_transitions: list[dict[str, Any]] = []
    paths_after = [copy.deepcopy(path) for path in paths]
    certs_by_path: dict[str, list[dict[str, Any]]] = {}
    for cert in certificates:
        if isinstance(cert, dict) and cert.get("path_id"):
            certs_by_path.setdefault(str(cert["path_id"]), []).append(cert)
    paths_by_id = {str(item.get("path_id")): item for item in paths_after if isinstance(item, dict)}
    uses_by_path: dict[str, list[tuple[int, dict[str, Any]]]] = {}
    for index, event in unique_uses:
        if event.get("entry_kind") != "path":
            continue
        path_id = str(event.get("entry_id"))
        if path_id in paths_by_id:
            uses_by_path.setdefault(path_id, []).append((index, event))
    for path_id, uses in uses_by_path.items():
        path = paths_by_id[path_id]
        stats = dict(path.get("stats", {}) if isinstance(path.get("stats"), dict) else {})
        old_stats = copy.deepcopy(stats)
        uses_count = int(stats.get("uses", 0) or 0)
        successes = int(stats.get("successes", 0) or 0)
        failures = int(stats.get("failures", 0) or 0)
        last_used = stats.get("last_used")
        for _, event in uses:
            uses_count += 1
            verify_id = event.get("verify_id")
            vid = str(verify_id) if verify_id is not None else None
            result = verify_map.get(vid) if vid else None
            passed = result.get("passed") if isinstance(result, dict) else None
            cert_verified = event.get("certificate_verified")
            helped: bool | None = None
            if isinstance(cert_verified, bool):
                helped = cert_verified
            elif event.get("receipt_hash"):
                helped = any(cert.get("receipt_hash") == event.get("receipt_hash") for cert in certs_by_path.get(path_id, []))
            elif passed is True:
                helped = True
            elif passed is False:
                helped = False
            if helped is True:
                successes += 1
            elif helped is False:
                failures += 1
            if event.get("ts"):
                last_used = event.get("ts")
        stats.update(
            {
                "uses": uses_count,
                "successes": successes,
                "failures": failures,
                "last_used": last_used,
            }
        )
        old_status = path.get("status", "active")
        new_status = old_status
        reason = ""
        refs: list[str] = []
        if old_status == "active" and failures >= 2 and successes == 0:
            new_status = "suspect"
            reason = "path_failures_suspect"
            refs = [str(use.get("verify_id")) for _, use in uses if use.get("verify_id")][:3]
        elif old_status == "suspect" and failures >= 3 and successes == 0:
            new_status = "deprecated"
            reason = "path_failures_deprecated"
            refs = [str(use.get("verify_id")) for _, use in uses if use.get("verify_id")][:3]
        if stats != old_stats or new_status != old_status:
            path["stats"] = stats
            path["updated_at"] = now
            if new_status != old_status:
                path["status"] = new_status
                if not refs:
                    refs = [f"run:{run_id or 'current'}"]
                path_transitions.append(
                    {
                        "entry_id": path_id,
                        "from": old_status,
                        "to": new_status,
                        "reason": reason,
                        "evidence_refs": list(dict.fromkeys(refs)),
                    }
                )
            changed_ids.append(path_id)
            updated_ids.append(path_id)
    paths_report = [
        {
            "path_id": path.get("path_id"),
            "status": path.get("status"),
            "stats": path.get("stats", {}),
        }
        for path in paths_after
        if str(path.get("path_id")) in updated_ids
    ]
    return paths_after, paths_report, changed_ids, path_transitions


def _write_text_atomic_raw(store: RunStore, rel: str, data: bytes) -> None:
    target = store.path(rel)
    target.parent.mkdir(parents=True, exist_ok=True)
    tmp = target.with_name(f".{target.name}.restore.tmp")
    try:
        with open(tmp, "wb") as handle:
            handle.write(data)
            handle.flush()
        tmp.replace(target)
    finally:
        try:
            tmp.unlink(missing_ok=True)
        except OSError:
            pass


def _resolve_store(run_dir: Any) -> RunStore:
    if isinstance(run_dir, RunStore):
        return run_dir
    path = Path(run_dir)
    if not path.exists():
        raise ReflectError(f"run_dir not found: {run_dir}")
    return RunStore(path, path.name)


def _snapshot_files(store: RunStore, rels: tuple[str, ...]) -> dict[str, bytes | None]:
    snapshot: dict[str, bytes | None] = {}
    for rel in rels:
        path = store.path(rel)
        snapshot[rel] = path.read_bytes() if path.exists() else None
    return snapshot


def _failure_result(cfg: Any, error: str) -> ReflectResult:
    on_missing = str(_cfg(cfg, "reflect_on_missing_input", "paused") or "paused")
    next_state = on_missing if on_missing in {"paused", "done"} else "paused"
    return ReflectResult(next_state=next_state, report_pointer=None, error=error)


def _load_existing_report(store: RunStore) -> dict[str, Any] | None:
    try:
        data = store.read_json(REPORT_REL, default=None)
    except Exception:
        return None
    return data if isinstance(data, dict) else None


def _emit_memory_update(store: RunStore, cfg: Any, tracer: Any, *, run_id: str, report: dict[str, Any], refs: list[str], step: int) -> None:
    if tracer is None:
        try:
            tracer = Tracer(store, cfg if isinstance(cfg, Config) else Config())
        except Exception:
            return
    emit = getattr(tracer, "emit", None)
    if not callable(emit):
        return
    try:
        emit(
            "memory_update",
            step=step,
            state_from="reflect",
            state_to="done",
            refs=refs,
            data={
                "report_id": report.get("report_id"),
                "run_id": run_id,
                "changed_count": len(report.get("result", {}).get("changed_ids", [])),
                "transitions": len(report.get("transitions", [])),
                "merges": len(report.get("merges", [])),
                "run_seq": report.get("inputs", {}).get("run_seq"),
            },
        )
    except Exception:
        pass


def _process_reflect(
    store: RunStore,
    inputs: dict[str, Any],
    cfg: Any,
    *,
    llm: Any,
    tracer: Any,
    now: str,
) -> ReflectResult:
    state = read_state(store)
    run_id = str(inputs.get("run_id") or state.get("run_id") or store.run_id)
    task_id = inputs.get("task_id", state.get("task_id"))
    trigger = str(inputs.get("trigger") or "final")
    step = int(state.get("step", 0) or 0)

    try:
        file_events = read_usage_events(store)
    except MemorySchemaError as exc:
        return _failure_result(cfg, f"invalid usage log: {exc}")

    for event in file_events:
        if event.get("record") == "run_marker" and str(event.get("run_id")) == run_id:
            existing = _load_existing_report(store)
            next_state = "done"
            changed_ids: list[str] = []
            transition_counts: dict[str, int] = {}
            if isinstance(existing, dict):
                result = existing.get("result") if isinstance(existing.get("result"), dict) else {}
                next_state = str(result.get("next_state") or "done")
                changed_ids = list(result.get("changed_ids") or [])
                transition_counts = dict(result.get("transition_counts") or {})
            return ReflectResult(
                next_state=next_state,
                report_pointer=REPORT_REL if store.path(REPORT_REL).exists() else None,
                changed_ids=changed_ids,
                transition_counts=transition_counts,
                report=existing,
                refs=[REPORT_REL] if store.path(REPORT_REL).exists() else [],
                skipped=True,
            )

    final_verify_raw = inputs.get("final_verify")
    final_verify = _verify_dict(final_verify_raw)
    if final_verify is None or not isinstance(final_verify.get("passed"), bool):
        return _failure_result(cfg, "final_verify is required and must contain boolean passed")
    final_verify_id = final_verify.get("verify_id") or "final"

    try:
        experiences_before = load_memory_entries(store, EXPERIENCES_REL, default_type="experience")
        pitfalls_before = load_memory_entries(store, PITFALLS_REL, default_type="pitfall")
        paths_before = load_path_entries(store)
        certificates = load_certificates(store)
    except Exception as exc:
        return _failure_result(cfg, f"invalid memory input: {exc}")

    entries_before_snapshot = copy.deepcopy(experiences_before + pitfalls_before)
    entries_sha256_before = _sha256_json(
        {"experiences": experiences_before, "pitfalls": pitfalls_before}
    )
    ids_before = sorted(str(entry["id"]) for entry in experiences_before + pitfalls_before)

    input_events_raw = inputs.get("usage_events")
    if input_events_raw is not None:
        if not isinstance(input_events_raw, list) or not all(isinstance(item, dict) for item in input_events_raw):
            return _failure_result(cfg, "usage_events must be a list of objects")
        input_events = [dict(item) for item in input_events_raw]
        events = list(file_events)
        seen_canon = {_canonical(item) for item in events}
        for event in input_events:
            canon = _canonical(event)
            if canon not in seen_canon:
                events.append(event)
                seen_canon.add(canon)
        current_events = input_events
    else:
        events = list(file_events)
        marker_indices = [idx for idx, item in enumerate(events) if item.get("record") == "run_marker"]
        current_events = events[marker_indices[-1] + 1 :] if marker_indices else list(events)

    checkpoints_raw = inputs.get("checkpoints")
    if isinstance(checkpoints_raw, list):
        checkpoints = [dict(item) for item in checkpoints_raw if isinstance(item, dict)]
    else:
        checkpoints = read_run_checkpoints(store)

    decisions_raw = inputs.get("fail_decisions")
    if isinstance(decisions_raw, list):
        decisions = [item for item in (_normalize_decision(raw) for raw in decisions_raw) if isinstance(item, dict)]
    else:
        decisions = [item for item in (_normalize_decision(raw) for raw in read_failure_decisions(store)) if isinstance(item, dict)]

    verify_map = _build_verify_map(inputs, checkpoints, final_verify)
    max_run_seq = 0
    for event in events:
        try:
            max_run_seq = max(max_run_seq, int(event.get("run_seq", 0) or 0))
        except (TypeError, ValueError):
            continue
    run_seq = max_run_seq + 1

    entries = copy.deepcopy(entries_before_snapshot)
    max_evidence = int(_cfg(cfg, "reflect_max_evidence", 10))
    entries, new_entry_ids, discarded_duplicates = _absorb_failure_drafts(
        entries,
        decisions,
        run_seq=run_seq,
        now=now,
        max_evidence=max_evidence,
    )

    score = score_entries(
        entries,
        events,
        decisions,
        cfg,
        verify_results=verify_map,
        current_events=current_events,
        run_id=run_id,
        now=now,
    )
    entries = score.entries
    transitions = list(score.transitions)
    transition_counts = dict(score.transition_counts)
    changed_ids = list(score.changed_ids)
    evidence_truncated = list(score.evidence_truncated)
    changed_ids.extend(
        item["existing_id"]
        for item in discarded_duplicates
        if item.get("action") == "merged_into_existing" and item.get("existing_id")
    )

    entries, exact_merges, merge_changed = merge_exact_entries(entries, cfg=cfg, now=now)
    changed_ids.extend(merge_changed)
    for entry in entries:
        if entry["id"] in merge_changed:
            entry["confidence"] = confidence_for(entry.get("usage", {}))
    changed_ids.extend(new_entry_ids)

    # LLM suggestions (input-provided or optional LLM assist).
    llm_error: str | None = None
    suggestions_provided = False
    raw_suggestions: list[Any] | None = None
    if isinstance(inputs.get("llm_suggestions"), list):
        raw_suggestions = list(inputs["llm_suggestions"])
        suggestions_provided = True
    elif isinstance(inputs.get("suggestions"), list):
        raw_suggestions = list(inputs["suggestions"])
        suggestions_provided = True
    elif bool(_cfg(cfg, "reflect_llm_assist", False)):
        raw_suggestions, llm_error = _call_llm_suggestions(
            llm if llm is not None else inputs.get("llm"),
            cfg=cfg,
            entries=entries,
            decisions=decisions,
            final_verify=final_verify,
            tracer=tracer,
            step=step,
        )
    suggestions_reported: list[dict[str, Any]] = []
    suggestion_merges: list[dict[str, Any]] = []
    suggestion_new_ids: list[str] = []
    suggestion_changed: list[str] = []
    if raw_suggestions:
        known_refs, hard_refs = _known_refs(verify_map, checkpoints, decisions, final_verify)
        entries, suggestions_reported, suggestion_merges, suggestion_new_ids, suggestion_changed = _apply_suggestions(
            raw_suggestions,
            entries,
            cfg=cfg,
            known_refs=known_refs,
            hard_refs=hard_refs,
            run_id=run_id,
            run_seq=run_seq,
            now=now,
            max_evidence=max_evidence,
            transitions=transitions,
            transition_counts=transition_counts,
        )
    changed_ids.extend(suggestion_changed)
    changed_ids.extend(suggestion_new_ids)
    new_entry_ids.extend(suggestion_new_ids)

    # Re-compute confidence for all entries after merges/replacements and normalize for validation.
    final_entries: list[dict[str, Any]] = []
    for entry in entries:
        normalized = normalize_memory_entry(entry)
        normalized["confidence"] = confidence_for(normalized.get("usage", {}))
        final_entries.append(normalized)
    entries = final_entries

    # Update path stats/status (basic v0 long-term judgement).
    paths_after, paths_report, path_changed, path_transitions = _update_paths(
        paths_before,
        events,
        verify_map,
        decisions,
        certificates,
        cfg=cfg,
        now=now,
        run_id=run_id,
    )
    transitions.extend(path_transitions)
    for transition in path_transitions:
        transition_counts[transition["to"]] = transition_counts.get(transition["to"], 0) + 1
    changed_ids.extend(path_changed)

    issues: list[str] = []
    ids_after = sorted(str(entry["id"]) for entry in entries)
    missing = [entry_id for entry_id in ids_before if entry_id not in set(ids_after)]
    if missing:
        issues.append(f"non-deletion invariant violated: {missing}")
    if any(not transition.get("evidence_refs") for transition in transitions):
        issues.append("transition missing evidence_refs")
    if issues:
        return _failure_result(cfg, "; ".join(issues))

    pitfalls_out = [entry for entry in entries if entry.get("type") == "pitfall"]
    experiences_out = [entry for entry in entries if entry.get("type") != "pitfall"]
    entries_sha256_after = _sha256_json(
        {
            "experiences": experiences_out,
            "pitfalls": pitfalls_out,
        }
    )

    exp_before_normalized = [item for item in entries_before_snapshot if item.get("type") != "pitfall"]
    pit_before_normalized = [item for item in entries_before_snapshot if item.get("type") == "pitfall"]
    experiences_changed = _canonical(exp_before_normalized) != _canonical(experiences_out)
    pitfalls_changed = _canonical(pit_before_normalized) != _canonical(pitfalls_out)
    paths_changed = _canonical(paths_before) != _canonical(paths_after)
    # A missing file with no entries does not need to be created; changes require writing.
    files_written: list[str] = []
    if experiences_changed:
        files_written.append(EXPERIENCES_REL)
    if pitfalls_changed:
        files_written.append(PITFALLS_REL)
    if paths_changed:
        files_written.append(PATHS_REL)
    files_written.append(USAGE_REL)
    files_written.append(REPORT_REL)

    marker_record = {
        "record": "run_marker",
        "run_id": run_id,
        "task_id": task_id,
        "run_seq": run_seq,
        "ts": now,
        "final_passed": bool(final_verify.get("passed")),
        "verify_id": final_verify_id,
    }
    result_summary = {
        "next_state": "done",
        "changed_ids": list(dict.fromkeys(changed_ids)),
        "transition_counts": dict(transition_counts),
    }
    report = {
        "report_id": f"reflect-{run_seq:04d}",
        "run_id": run_id,
        "task_id": task_id,
        "trigger": trigger,
        "created_at": now,
        "final_verify": {"passed": bool(final_verify.get("passed")), "verify_id": final_verify_id},
        "inputs": {
            "entries_sha256_before": entries_sha256_before,
            "usage_events": sum(1 for item in events if _is_use_record(item)),
            "new_entry_ids": list(dict.fromkeys(new_entry_ids)),
            "run_seq": run_seq,
        },
        "transitions": transitions,
        "merges": exact_merges + suggestion_merges,
        "llm_assist": {
            "enabled": bool(suggestions_provided or _cfg(cfg, "reflect_llm_assist", False)),
            "suggestions": suggestions_reported,
            **({"error": llm_error} if llm_error else {}),
        },
        "discarded_duplicates": discarded_duplicates,
        "evidence_truncated": evidence_truncated,
        "paths": paths_report,
        "entries_sha256_after": entries_sha256_after,
        "files_written": files_written,
        "non_deletion_check": {
            "ids_before": ids_before,
            "ids_after": ids_after,
            "missing": missing,
        },
        "result": result_summary,
    }

    # All computation succeeded; backup + write atomically.
    snapshot = _snapshot_files(store, MEMORY_RELS)
    try:
        backup_dir = store.path(BACKUP_DIR.replace("/", "/"))
        backup_dir.mkdir(parents=True, exist_ok=True)
        for rel, raw in snapshot.items():
            if raw is not None:
                backup_path = store.path(f"{BACKUP_DIR}/{Path(rel).name}")
                backup_path.parent.mkdir(parents=True, exist_ok=True)
                backup_path.write_bytes(raw)
        if experiences_changed:
            write_memory_entries(store, EXPERIENCES_REL, experiences_out, now)
        if pitfalls_changed:
            write_memory_entries(store, PITFALLS_REL, pitfalls_out, now)
        if paths_changed:
            write_path_entries(store, paths_after, now)
        append_usage_record(store, marker_record)
        store.write_json(REPORT_REL, report)
    except Exception as exc:
        for rel, raw in snapshot.items():
            try:
                if raw is None:
                    target = store.path(rel)
                    if target.exists():
                        target.unlink()
                else:
                    _write_text_atomic_raw(store, rel, raw)
            except Exception:
                continue
        return _failure_result(cfg, f"reflect write failed: {exc}")

    _emit_memory_update(store, cfg, tracer, run_id=run_id, report=report, refs=files_written, step=step)
    return ReflectResult(
        next_state="done",
        report_pointer=REPORT_REL,
        changed_ids=list(dict.fromkeys(changed_ids)),
        transition_counts=dict(transition_counts),
        report=report,
        refs=files_written,
        skipped=False,
    )


def run_reflect(
    run_dir: Any,
    inputs: dict[str, Any] | None = None,
    cfg: Any = None,
    *,
    llm: Any = None,
    tracer: Any = None,
    now: str | None = None,
) -> ReflectResult:
    """Run deterministic memory settlement on a run directory and return the result."""
    if not bool(_cfg(cfg, "reflect_enabled", True)):
        return ReflectResult(next_state="done", report_pointer=None, skipped=True, error="reflect disabled")
    try:
        store = _resolve_store(run_dir)
    except Exception as exc:
        return _failure_result(cfg, str(exc))
    payload = dict(inputs) if isinstance(inputs, dict) else {}
    timestamp = now or _now_iso()
    try:
        return _process_reflect(store, payload, cfg, llm=llm, tracer=tracer, now=timestamp)
    except Exception as exc:
        return _failure_result(cfg, f"reflect failed: {exc}")
