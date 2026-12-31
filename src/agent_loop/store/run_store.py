"""Run directory storage: safe paths, atomic JSON, JSONL, spill/archive files."""

from __future__ import annotations

import hashlib
import json
import os
import re
import time
import uuid
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Any

from ..errors import StoreError

TOP_LEVEL = {"state.json", "trace.jsonl", "metrics.json", "window", "l1", "l2", "memory"}
_RUN_ID_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{0,63}$")
_RESERVED = {"CON", "PRN", "AUX", "NUL", *(f"COM{i}" for i in range(1, 10)), *(f"LPT{i}" for i in range(1, 10))}
_MISSING = object()
DEFAULT_SLICE_CHARS = 6000
MAX_SLICE_CHARS = 8000
SPILL_THRESHOLD_CHARS = 4000
EXCERPT_HEAD_CHARS = 2000
EXCERPT_TAIL_CHARS = 500


@dataclass(frozen=True)
class ArtifactRef:
    rel: str
    sha256: str
    chars: int


@dataclass(frozen=True)
class SpillResult:
    inline: str
    truncated: bool
    spill_pointer: str | None
    total_chars: int
    sha256: str
    next_read_command: str | None


def _sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def _atomic_replace(tmp: Path, target: Path) -> None:
    last_exc: Exception | None = None
    for attempt in range(3):
        try:
            os.replace(tmp, target)
            return
        except PermissionError as exc:
            last_exc = exc
            if attempt < 2:
                time.sleep(0.05)
    raise StoreError(f"failed to replace {target.name}: {last_exc}")


class RunStore:
    """All file IO for one run lives under runs/<run_id>/."""

    def __init__(self, root: Path, run_id: str) -> None:
        self.root = root.resolve()
        self.run_id = run_id

    @staticmethod
    def validate_run_id(run_id: str) -> str:
        if not _RUN_ID_RE.match(run_id):
            raise StoreError(f"invalid run_id: {run_id!r}")
        return run_id

    @classmethod
    def create(cls, runs_dir: Path | str, run_id: str | None = None) -> "RunStore":
        runs_dir = Path(runs_dir)
        if run_id is None:
            run_id = datetime.now().strftime("%Y%m%d-%H%M%S") + "-" + uuid.uuid4().hex[:4]
        cls.validate_run_id(run_id)
        root = runs_dir / run_id
        if root.exists():
            raise FileExistsError(f"run already exists: {root}")
        runs_dir.mkdir(parents=True, exist_ok=True)
        root.mkdir()
        store = cls(root, run_id)
        for rel in (
            "window",
            "l1/checkpoints",
            "l2/archive",
            "l2/spilled",
            "l2/sources",
            "l2/raw",
            "memory",
        ):
            store.path(rel).mkdir(parents=True, exist_ok=True)
        return store

    @classmethod
    def open(cls, runs_dir: Path | str, run_id: str) -> "RunStore":
        cls.validate_run_id(run_id)
        root = (Path(runs_dir) / run_id).resolve()
        if not root.is_dir():
            raise StoreError(f"run not found: {run_id}")
        return cls(root, run_id)

    def validate_rel(self, rel: str) -> str:
        if not isinstance(rel, str) or not rel:
            raise StoreError("path must be a non-empty relative string")
        if "\\" in rel or rel.startswith("/") or ":" in rel:
            raise StoreError(f"invalid path: {rel!r}")
        if any(ord(ch) < 32 for ch in rel):
            raise StoreError(f"invalid path: {rel!r}")
        parts = rel.split("/")
        for part in parts:
            if part in {"", ".", ".."}:
                raise StoreError(f"invalid path segment in {rel!r}")
            if part != part.rstrip(" ."):
                raise StoreError(f"invalid path segment {part!r}")
            if part.split(".")[0].upper() in _RESERVED:
                raise StoreError(f"reserved path segment {part!r}")
        if parts[0] not in TOP_LEVEL:
            raise StoreError(f"path outside allowed roots: {rel!r}")
        return rel

    def path(self, rel: str) -> Path:
        self.validate_rel(rel)
        target = (self.root / rel).resolve()
        try:
            target.relative_to(self.root)
        except ValueError as exc:
            raise StoreError(f"path escapes run root: {rel!r}") from exc
        return target

    def _atomic_write_text(self, rel: str, text: str) -> None:
        target = self.path(rel)
        target.parent.mkdir(parents=True, exist_ok=True)
        tmp = target.with_name(f".{target.name}.{os.getpid()}.{uuid.uuid4().hex[:8]}.tmp")
        try:
            with open(tmp, "w", encoding="utf-8", newline="\n") as handle:
                handle.write(text)
                handle.flush()
                os.fsync(handle.fileno())
            _atomic_replace(tmp, target)
        except Exception as exc:
            try:
                tmp.unlink(missing_ok=True)
            except OSError:
                pass
            if isinstance(exc, StoreError):
                raise
            raise StoreError(f"failed to write {rel}: {exc}") from exc

    def write_text(self, rel: str, text: str) -> ArtifactRef:
        self._atomic_write_text(rel, text)
        return ArtifactRef(rel=rel, sha256=_sha256_text(text), chars=len(text))

    def write_json(self, rel: str, data: Any) -> str:
        serialized = json.dumps(data, ensure_ascii=False, indent=2) + "\n"
        self._atomic_write_text(rel, serialized)
        return rel

    def read_json(self, rel: str, default: Any = _MISSING) -> Any:
        target = self.path(rel)
        if not target.exists():
            if default is _MISSING:
                raise StoreError(f"file not found: {rel}")
            return default
        try:
            return json.loads(target.read_text(encoding="utf-8"))
        except Exception as exc:
            raise StoreError(f"failed to read JSON {rel}: {exc}") from exc

    def read_text(self, rel: str) -> str:
        target = self.path(rel)
        if not target.exists():
            raise StoreError(f"file not found: {rel}")
        try:
            return target.read_text(encoding="utf-8")
        except Exception as exc:
            raise StoreError(f"failed to read {rel}: {exc}") from exc

    def append_jsonl(self, rel: str, record: dict[str, Any]) -> None:
        target = self.path(rel)
        target.parent.mkdir(parents=True, exist_ok=True)
        line = json.dumps(record, ensure_ascii=False, separators=(",", ":")) + "\n"
        try:
            with open(target, "a", encoding="utf-8", newline="\n") as handle:
                handle.write(line)
                handle.flush()
        except Exception as exc:
            raise StoreError(f"failed to append {rel}: {exc}") from exc

    def read_jsonl(self, rel: str, *, strict: bool = False) -> list[dict[str, Any]]:
        target = self.path(rel)
        if not target.exists():
            return []
        records: list[dict[str, Any]] = []
        try:
            with open(target, "r", encoding="utf-8") as handle:
                for line_no, line in enumerate(handle, start=1):
                    if not line.strip():
                        continue
                    try:
                        item = json.loads(line)
                    except json.JSONDecodeError as exc:
                        if strict:
                            raise StoreError(f"bad JSONL in {rel}:{line_no}: {exc}") from exc
                        continue
                    if isinstance(item, dict):
                        records.append(item)
                    elif strict:
                        raise StoreError(f"JSONL line is not an object in {rel}:{line_no}")
        except StoreError:
            raise
        except Exception as exc:
            raise StoreError(f"failed to read {rel}: {exc}") from exc
        return records

    def _next_spill_seq(self) -> int:
        spill_dir = self.root / "l2" / "spilled"
        spill_dir.mkdir(parents=True, exist_ok=True)
        max_seq = 0
        for item in spill_dir.iterdir():
            match = re.match(r"^(\d{4})-", item.name)
            if match:
                max_seq = max(max_seq, int(match.group(1)))
        return max_seq + 1

    @staticmethod
    def _sanitize_hint(text: str, *, max_len: int = 40) -> str:
        cleaned = re.sub(r"[^A-Za-z0-9._-]+", "-", text).strip("-.")
        return cleaned[:max_len]

    def spill(self, text: str, *, kind: str, name_hint: str = "") -> SpillResult:
        kind = self._sanitize_hint(kind) or "out"
        total = len(text)
        digest = _sha256_text(text)
        if total <= SPILL_THRESHOLD_CHARS:
            return SpillResult(inline=text, truncated=False, spill_pointer=None, total_chars=total, sha256=digest, next_read_command=None)

        seq = self._next_spill_seq()
        hint = self._sanitize_hint(name_hint, max_len=30)
        filename = f"{seq:04d}-{hint}-{kind}.txt" if hint else f"{seq:04d}-{kind}.txt"
        rel = f"l2/spilled/{filename}"
        self._atomic_write_text(rel, text)
        head = text[:EXCERPT_HEAD_CHARS]
        tail = text[-EXCERPT_TAIL_CHARS:] if EXCERPT_TAIL_CHARS else ""
        omitted = max(0, total - len(head) - len(tail))
        inline = f"{head}\n...[truncated {omitted} chars; full: {rel}]...\n{tail}"
        next_cmd = f"uv run python -m agent_loop spill-read {self.run_id} {rel} --offset 0 --limit {DEFAULT_SLICE_CHARS}"
        return SpillResult(inline=inline, truncated=True, spill_pointer=rel, total_chars=total, sha256=digest, next_read_command=next_cmd)

    def archive_window(self, stretch_index: int, payload: dict[str, Any]) -> str:
        rel = f"l2/archive/window-{stretch_index:04d}.json"
        target = self.path(rel)
        if target.exists():
            raise StoreError(f"archive already exists: {rel}")
        return self.write_json(rel, payload)

    def read_text_slice(self, rel: str, offset: int = 0, limit: int | None = None, *, default_chars: int = DEFAULT_SLICE_CHARS, max_chars: int = MAX_SLICE_CHARS) -> tuple[str, bool]:
        text = self.read_text(rel)
        try:
            offset_int = max(0, int(offset))
        except (TypeError, ValueError):
            offset_int = 0
        if limit is None:
            limit_int = default_chars
        else:
            try:
                limit_int = int(limit)
            except (TypeError, ValueError):
                limit_int = default_chars
        if limit_int <= 0:
            limit_int = default_chars
        limit_int = min(limit_int, max_chars)
        chunk = text[offset_int : offset_int + limit_int]
        has_more = offset_int + len(chunk) < len(text)
        return chunk, has_more
