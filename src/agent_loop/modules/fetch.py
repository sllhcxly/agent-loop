"""Fetch: deterministic manifest, grep, bounded read and evidence packs."""

from __future__ import annotations

import hashlib
import json
import os
import re
import time
import uuid
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Mapping

from ..errors import AgentLoopError
from ..tokens import estimate_tokens

DEFAULT_MAX_READS = 2
HARD_MAX_READS = 3
DEFAULT_READ_CHARS = 6000
HARD_READ_CHARS = 8000
DEFAULT_TOTAL_CHARS = 8000
HARD_TOTAL_CHARS = 12000
DEFAULT_DEADLINE_MS = 2000
DEFAULT_MAX_HITS = 20
DEFAULT_MAX_LINE_CHARS = 200
MAX_DOC_BYTES = 5 * 1024 * 1024
ALLOWED_SUFFIXES = {".md", ".txt"}
ATX_RE = re.compile(r"^(#{1,6})\s+(.+?)\s*$")
CJK_RE = re.compile(r"[\u3400-\u9fff]")
_TOKEN_RE = re.compile(r"[A-Za-z][A-Za-z0-9_]+|[\u3400-\u9fff]+")

EN_STOPWORDS = {
    "the", "and", "for", "with", "how", "what", "when", "where", "why", "can", "could",
    "you", "your", "my", "is", "are", "was", "were", "to", "of", "in", "on", "at", "by",
    "it", "this", "that", "i", "me", "do", "does", "did", "please", "a", "an", "or",
    "not", "if", "be", "from", "about", "get", "have", "has", "had", "would", "should",
    "will", "shall", "we", "they", "he", "she", "them", "their", "our", "as", "but",
}
CJK_STOP_CHARS = set("的了是吗呢吧啊和与及或在我想请你他她它们要把给这那个有没不就也都还可为以及之其于怎么什")
CJK_STOP_BIGRAMS = {"什么", "怎么", "这个", "那个", "可以", "一下", "我的", "你的"}


class FetchError(AgentLoopError):
    def __init__(self, code: str, message: str = "") -> None:
        self.code = code
        self.message = message or code
        super().__init__(f"{code}: {self.message}")

    def __str__(self) -> str:
        return f"{self.code}: {self.message}"


class Manifest(dict):
    """Manifest mapping with an attached resolved source root (kept out of JSON)."""

    def __init__(self, data: Mapping[str, Any], sources_root: Path) -> None:
        super().__init__(data)
        self.sources_root = Path(sources_root).resolve()


@dataclass
class FetchRequest:
    request_id: str = "fr-0001"
    question: str = ""
    scope: dict[str, Any] = field(default_factory=dict)
    query: dict[str, Any] | None = None
    max_reads: int = DEFAULT_MAX_READS
    max_chars_per_read: int = DEFAULT_READ_CHARS
    max_total_chars: int = DEFAULT_TOTAL_CHARS
    want_summary: str = "excerpt"
    requested_by: str = "router"
    fetch_count_this_step: int | None = None


@dataclass
class EvidencePack:
    evidence_id: str
    question: str
    query: str
    pointers: list[dict[str, Any]]
    snippets: list[dict[str, Any]]
    summary: str
    applicability: dict[str, Any]
    next_read_command: str | None
    truncated: bool
    est_tokens: int

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    def __getitem__(self, key: str) -> Any:
        return getattr(self, key)


@dataclass
class ReadWindow:
    doc_id: str
    path: str
    start_line: int
    end_line: int
    start_char: int
    end_char: int
    total_lines: int
    chars: int
    text: str
    truncated: bool
    next_command: str | None

    @property
    def max_chars(self) -> int:
        return int(getattr(self, "_max_chars", HARD_READ_CHARS))

    @property
    def header(self) -> str:
        return render_read_header(self)

    def render_header(self) -> str:
        return render_read_header(self)

    def render(self) -> str:
        return render_read_window(self)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def _now_iso() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="milliseconds").replace("+00:00", "Z")


def _sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def _normalize_text(text: str) -> str:
    return text.replace("\r\n", "\n").replace("\r", "\n")


def _atomic_write_json(path: Path, data: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.{os.getpid()}.{uuid.uuid4().hex[:8]}.tmp")
    try:
        with open(tmp, "w", encoding="utf-8", newline="\n") as handle:
            handle.write(json.dumps(data, ensure_ascii=False, indent=2) + "\n")
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(tmp, path)
    except Exception:
        try:
            tmp.unlink(missing_ok=True)
        except OSError:
            pass
        raise


def _manifest_parts(manifest: Any, sources_root: Path | str | None = None) -> tuple[Mapping[str, Any], Path]:
    if isinstance(manifest, (str, Path)):
        path = Path(manifest)
        data = json.loads(path.read_text(encoding="utf-8"))
        root = Path(sources_root) if sources_root is not None else path.parent
    elif isinstance(manifest, Mapping):
        data = manifest
        root_attr = getattr(manifest, "sources_root", None)
        if root_attr is not None:
            root = Path(root_attr)
        elif sources_root is not None:
            root = Path(sources_root)
        else:
            raw_root = data.get("_sources_root") if isinstance(data, Mapping) else None
            if raw_root is None:
                raise FetchError("BAD_ARG", "manifest has no sources_root; pass load_manifest or sources_root")
            root = Path(raw_root)
    else:
        raise FetchError("BAD_ARG", "manifest must be a mapping or manifest path")
    if not isinstance(data, Mapping) or not isinstance(data.get("docs", []), list):
        raise FetchError("BAD_ARG", "invalid manifest structure")
    return data, root.resolve()


def _safe_resolve(root: Path, rel_path: Any) -> Path:
    if not isinstance(rel_path, str) or not rel_path:
        raise FetchError("PATH_OUTSIDE_ROOT", "empty document path")
    if "\x00" in rel_path or "\\" in rel_path:
        raise FetchError("PATH_OUTSIDE_ROOT", "invalid characters in document path")
    if rel_path.startswith("/") or re.match(r"^[A-Za-z]:", rel_path):
        raise FetchError("PATH_OUTSIDE_ROOT", "absolute document path rejected")
    parts = rel_path.split("/")
    if any(part in {"", ".", ".."} for part in parts):
        raise FetchError("PATH_OUTSIDE_ROOT", "path traversal rejected")
    root_res = root.resolve()
    try:
        target = (root_res / rel_path).resolve()
    except OSError as exc:
        raise FetchError("PATH_OUTSIDE_ROOT", f"cannot resolve path: {exc}") from exc
    try:
        target.relative_to(root_res)
    except ValueError as exc:
        raise FetchError("PATH_OUTSIDE_ROOT", "document path escapes sources root") from exc
    try:
        common = os.path.commonpath([os.path.normcase(str(root_res)), os.path.normcase(str(target))])
    except ValueError as exc:
        raise FetchError("PATH_OUTSIDE_ROOT", "document path outside sources root") from exc
    if os.path.normcase(common) != os.path.normcase(str(root_res)):
        raise FetchError("PATH_OUTSIDE_ROOT", "document path outside sources root")
    return target


def _read_doc_text(root: Path, doc: Mapping[str, Any]) -> tuple[str, Path]:
    target = _safe_resolve(root, doc.get("path"))
    if not target.is_file():
        raise FetchError("UNKNOWN_DOC", f"document file missing: {doc.get('doc_id')}")
    size = target.stat().st_size
    if size > MAX_DOC_BYTES:
        raise FetchError("DOC_TOO_LARGE", f"document too large: {size} bytes")
    raw = target.read_bytes()
    if b"\x00" in raw[:1024]:
        raise FetchError("BAD_ARG", f"binary document not supported: {doc.get('doc_id')}")
    text = raw.decode("utf-8", errors="replace")
    return _normalize_text(text), target


def _split_lines_keepends(text: str) -> list[str]:
    if not text:
        return []
    parts = text.split("\n")
    if parts[-1] == "":
        return [part + "\n" for part in parts[:-1]]
    return [part + "\n" for part in parts[:-1]] + [parts[-1]]


def _line_count(text: str) -> int:
    return len(_split_lines_keepends(text))


def _extract_headings(text: str) -> list[dict[str, Any]]:
    headings: list[dict[str, Any]] = []
    for line_no, raw_line in enumerate(text.split("\n"), start=1):
        if len(headings) >= 30:
            break
        match = ATX_RE.match(raw_line)
        if not match:
            continue
        label = re.sub(r"\s+#+\s*$", "", match.group(2)).strip()
        if label:
            headings.append({"line": line_no, "text": label})
    return headings


def _tags_for(tags: Any, doc_id: str, rel_posix: str, stem: str, filename: str) -> list[str]:
    if tags is None:
        return []
    if isinstance(tags, Mapping):
        for key in (doc_id, rel_posix, filename, stem):
            if key in tags:
                value = tags[key]
                if isinstance(value, (list, tuple, set)):
                    return [str(item) for item in value]
                return [str(value)] if value else []
        return []
    if isinstance(tags, (list, tuple, set)):
        return [str(item) for item in tags]
    return []


def build_manifest(docs_dir: Path | str, manifest_path: Path | str, tags: Any = None) -> Manifest:
    root = Path(docs_dir).resolve()
    manifest_file = Path(manifest_path)
    if not root.is_dir():
        raise FetchError("BAD_ARG", f"docs_dir not found: {docs_dir}")
    source_root = root.name or "docs"
    base_root = root.parent
    files = [path for path in root.rglob("*") if path.is_file() and path.suffix.lower() in ALLOWED_SUFFIXES]
    files.sort(key=lambda path: path.relative_to(root).as_posix())
    docs: list[dict[str, Any]] = []
    seen: set[str] = set()
    for path in files:
        rel_posix = path.relative_to(root).as_posix()
        doc_id = path.stem
        if doc_id in seen:
            raise FetchError("BAD_ARG", f"duplicate doc_id: {doc_id}")
        seen.add(doc_id)
        text = _normalize_text(path.read_text(encoding="utf-8-sig", errors="replace"))
        headings = _extract_headings(text)
        title = headings[0]["text"] if headings else doc_id
        lang = "zh" if CJK_RE.search(text) else "en"
        docs.append(
            {
                "doc_id": doc_id,
                "path": f"{source_root}/{rel_posix}",
                "title": title,
                "lang": lang,
                "lines": _line_count(text),
                "chars": len(text),
                "sha256": _sha256_text(text),
                "headings": headings,
                "tags": _tags_for(tags, doc_id, rel_posix, path.stem, path.name),
            }
        )
    data = {
        "schema_version": "0.1",
        "source_root": source_root,
        "built_at": _now_iso(),
        "docs": docs,
    }
    _atomic_write_json(manifest_file, data)
    return Manifest(data, base_root)


def load_manifest(manifest_path: Path | str, sources_root: Path | str | None = None) -> Manifest:
    path = Path(manifest_path)
    data = json.loads(path.read_text(encoding="utf-8"))
    root = Path(sources_root) if sources_root is not None else path.parent
    return Manifest(data, root)


def list_docs(manifest: Any, tag: str | None = None, name_contains: str | None = None) -> list[dict[str, Any]]:
    if isinstance(manifest, Mapping):
        data = manifest
    else:
        data, _ = _manifest_parts(manifest)
    out: list[dict[str, Any]] = []
    for doc in data.get("docs", []):
        doc_tags = doc.get("tags") or []
        if tag is not None:
            wanted = tag if isinstance(tag, (list, tuple, set)) else [tag]
            if not any(item in doc_tags for item in wanted):
                continue
        if name_contains:
            needle = str(name_contains).casefold()
            haystack = f"{doc.get('doc_id', '')} {doc.get('title', '')}".casefold()
            if needle not in haystack:
                continue
        out.append(
            {
                "doc_id": doc.get("doc_id"),
                "title": doc.get("title") or doc.get("doc_id"),
                "lines": int(doc.get("lines", 0)),
                "chars": int(doc.get("chars", 0)),
                "headings": list(doc.get("headings") or []),
            }
        )
    return out


@dataclass
class _QuerySpec:
    terms: list[str]
    pattern: str | None
    ignore_case: bool
    regex: re.Pattern[str] | None


def _as_bool(value: Any, default: bool) -> bool:
    if value is None:
        return default
    if isinstance(value, bool):
        return value
    text = str(value).strip().lower()
    if text in {"1", "true", "yes", "on"}:
        return True
    if text in {"0", "false", "no", "off"}:
        return False
    return default


def _query_raw(query: Any) -> tuple[Any, Any, Any]:
    if query is None:
        return None, None, None
    if isinstance(query, Mapping):
        return query.get("terms"), query.get("pattern"), query.get("ignore_case")
    return getattr(query, "terms", None), getattr(query, "pattern", None), getattr(query, "ignore_case", None)


def _normalize_query(query: Any) -> _QuerySpec:
    raw_terms, raw_pattern, raw_ignore = _query_raw(query)
    terms: list[str] = []
    if raw_terms is not None:
        if isinstance(raw_terms, str):
            terms = [raw_terms] if raw_terms else []
        elif isinstance(raw_terms, (list, tuple)):
            terms = [str(term) for term in raw_terms if str(term)]
        else:
            raise FetchError("BAD_ARG", "query.terms must be a list of strings")
    pattern: str | None = None
    regex: re.Pattern[str] | None = None
    if raw_pattern is not None:
        pattern = str(raw_pattern)
        if len(pattern) > 200:
            raise FetchError("BAD_PATTERN", "pattern longer than 200 characters")
        ignore_case = _as_bool(raw_ignore, True)
        try:
            regex = re.compile(pattern, re.IGNORECASE if ignore_case else 0)
        except re.error as exc:
            raise FetchError("BAD_PATTERN", f"invalid regex: {exc}") from exc
    ignore_case = _as_bool(raw_ignore, True)
    return _QuerySpec(terms=terms, pattern=pattern, ignore_case=ignore_case, regex=regex)


def _query_display(query: _QuerySpec) -> str:
    if query.pattern is not None:
        return f"re:{query.pattern}"
    return "|".join(query.terms)


def derive_terms(question: str, limit: int = 8) -> list[str]:
    terms: list[str] = []
    seen: set[str] = set()
    for match in _TOKEN_RE.finditer(question or ""):
        token = match.group(0)
        candidates: list[str] = []
        if token[0].isascii():
            word = token.lower()
            if len(word) >= 3 and word not in EN_STOPWORDS:
                candidates.append(word)
        elif len(token) >= 2:
            for index in range(len(token) - 1):
                bigram = token[index : index + 2]
                if bigram in CJK_STOP_BIGRAMS:
                    continue
                if bigram[0] in CJK_STOP_CHARS or bigram[1] in CJK_STOP_CHARS:
                    continue
                candidates.append(bigram)
        for candidate in candidates:
            if candidate in seen:
                continue
            seen.add(candidate)
            terms.append(candidate)
            if len(terms) >= limit:
                return terms
    return terms


def _clip_line(line: str, max_line_chars: int) -> str:
    limit = max_line_chars if isinstance(max_line_chars, int) and max_line_chars > 0 else DEFAULT_MAX_LINE_CHARS
    if len(line) <= limit:
        return line
    if limit <= 1:
        return line[:limit]
    return "…" + line[: limit - 2] + "…"


def _line_hit_matches(line: str, query: _QuerySpec) -> bool:
    if query.ignore_case:
        lowered = line.lower()
        if any(term.lower() in lowered for term in query.terms):
            return True
    else:
        if any(term in line for term in query.terms):
            return True
    if query.regex is not None and query.regex.search(line):
        return True
    return False


def _matched_terms_in_line(line: str, terms: list[str], ignore_case: bool) -> set[str]:
    if ignore_case:
        lowered = line.lower()
        return {term for term in terms if term.lower() in lowered}
    return {term for term in terms if term in line}


def _scope_doc_ids(data: Mapping[str, Any], scope: Any) -> tuple[list[str], list[str]]:
    docs = list(data.get("docs", []))
    known = {doc.get("doc_id") for doc in docs}
    scope_tags: list[str] = []
    if scope is None:
        scope = {}
    if not isinstance(scope, Mapping):
        raise FetchError("BAD_ARG", "scope must be an object")
    raw_doc_ids = scope.get("doc_ids")
    raw_tags = scope.get("tags")
    selected = docs
    if raw_doc_ids is not None:
        if not isinstance(raw_doc_ids, list) or not all(isinstance(item, str) for item in raw_doc_ids):
            raise FetchError("BAD_ARG", "scope.doc_ids must be a list of strings")
        for item in raw_doc_ids:
            if item not in known:
                raise FetchError("UNKNOWN_DOC", f"unknown doc_id in scope: {item}")
        wanted = set(raw_doc_ids)
        selected = [doc for doc in selected if doc.get("doc_id") in wanted]
    if raw_tags is not None:
        if not isinstance(raw_tags, list) or not all(isinstance(item, str) for item in raw_tags):
            raise FetchError("BAD_ARG", "scope.tags must be a list of strings")
        scope_tags = list(raw_tags)
        wanted_tags = set(raw_tags)
        selected = [doc for doc in selected if wanted_tags & set(doc.get("tags") or [])]
    return [doc.get("doc_id") for doc in selected], scope_tags


def _scan_docs(
    data: Mapping[str, Any],
    root: Path,
    query: _QuerySpec,
    scope_doc_ids: list[str] | None,
    max_line_chars: int,
    *,
    deadline: float | None = None,
    clock: Callable[[], float] | None = None,
) -> dict[str, Any]:
    now = clock or time.monotonic
    docs = list(data.get("docs", []))
    if scope_doc_ids is not None:
        allowed = set(scope_doc_ids)
        docs = [doc for doc in docs if doc.get("doc_id") in allowed]
    per_doc: list[tuple[dict[str, Any], list[dict[str, Any]], set[str]]] = []
    timed_out = False
    for doc in docs:
        try:
            text, _ = _read_doc_text(root, doc)
        except FetchError:
            raise
        lines = [line[:-1] if line.endswith("\n") else line for line in _split_lines_keepends(text)]
        hits: list[dict[str, Any]] = []
        matched_terms: set[str] = set()
        for line_no, line in enumerate(lines, start=1):
            matched_terms |= _matched_terms_in_line(line, query.terms, query.ignore_case)
            if _line_hit_matches(line, query):
                hits.append(
                    {
                        "doc_id": doc.get("doc_id"),
                        "path": doc.get("path"),
                        "line": line_no,
                        "text": _clip_line(line, max_line_chars),
                    }
                )
        if hits:
            per_doc.append((doc, hits, matched_terms))
        if deadline is not None and now() > deadline:
            timed_out = True
            break
    per_doc.sort(key=lambda item: (-len(item[1]), str(item[0].get("doc_id"))))
    total_hits = sum(len(item[1]) for item in per_doc)
    hits: list[dict[str, Any]] = []
    matched_by_doc: dict[str, set[str]] = {}
    for doc, doc_hits, matched in per_doc:
        hits.extend(doc_hits)
        matched_by_doc[str(doc.get("doc_id"))] = matched
    return {
        "hits": hits,
        "total_hits": total_hits,
        "timed_out": timed_out,
        "matched_by_doc": matched_by_doc,
        "hit_counts": {str(doc.get("doc_id")): len(doc_hits) for doc, doc_hits, _ in per_doc},
    }


def grep_docs(
    manifest: Any,
    query: Any,
    scope: Any = None,
    max_hits: int = DEFAULT_MAX_HITS,
    max_line_chars: int = DEFAULT_MAX_LINE_CHARS,
) -> dict[str, Any]:
    data, root = _manifest_parts(manifest)
    spec = _normalize_query(query)
    doc_ids, _ = _scope_doc_ids(data, scope)
    result = _scan_docs(data, root, spec, doc_ids, max_line_chars)
    limit = max_hits if isinstance(max_hits, int) and not isinstance(max_hits, bool) else DEFAULT_MAX_HITS
    limit = max(0, limit)
    total_hits = int(result["total_hits"])
    truncated = total_hits > limit
    return {"hits": result["hits"][:limit], "total_hits": total_hits, "truncated": truncated}


def _effective_read_max(max_chars: Any) -> int:
    if not isinstance(max_chars, int) or isinstance(max_chars, bool) or max_chars <= 0:
        return DEFAULT_READ_CHARS
    return min(max_chars, HARD_READ_CHARS)


def _render_read_command(doc_id: str, start_line: int, start_char: int, max_chars: int) -> str:
    return (
        f"bounded_read(doc_id={json.dumps(doc_id, ensure_ascii=False)}, "
        f"start_line={start_line}, start_char={start_char}, max_chars={max_chars})"
    )


def render_read_header(window: ReadWindow) -> str:
    if window.end_line < window.start_line:
        range_text = f"none/{window.total_lines}"
    else:
        range_text = f"{window.start_line}-{window.end_line}/{window.total_lines}"
    first = (
        f"[read doc={window.doc_id} lines={range_text} chars={window.chars} "
        f"max={window.max_chars}]"
    )
    second = f"NEXT: {window.next_command if window.next_command else 'none'}"
    return first + "\n" + second


def render_read_window(window: ReadWindow) -> str:
    header = render_read_header(window)
    return header + ("\n" + window.text if window.text else "")


def _bounded_read_impl(
    manifest: Any,
    doc_id: str,
    start_line: int = 1,
    start_char: int = 0,
    end_line: int | None = None,
    max_chars: int = DEFAULT_READ_CHARS,
    *,
    deadline: float | None = None,
    clock: Callable[[], float] | None = None,
) -> tuple[ReadWindow, bool]:
    data, root = _manifest_parts(manifest)
    docs = {doc.get("doc_id"): doc for doc in data.get("docs", [])}
    if not isinstance(doc_id, str) or doc_id not in docs:
        raise FetchError("UNKNOWN_DOC", f"unknown doc_id: {doc_id}")
    doc = docs[doc_id]
    if not isinstance(start_line, int) or isinstance(start_line, bool) or start_line < 1:
        raise FetchError("BAD_ARG", "start_line must be a positive integer")
    if not isinstance(start_char, int) or isinstance(start_char, bool) or start_char < 0:
        raise FetchError("BAD_ARG", "start_char must be a non-negative integer")
    if end_line is not None and (not isinstance(end_line, int) or isinstance(end_line, bool) or end_line < 1):
        raise FetchError("BAD_ARG", "end_line must be a positive integer")
    effective_max = _effective_read_max(max_chars)
    text, target = _read_doc_text(root, doc)
    lines = _split_lines_keepends(text)
    total_lines = len(lines)
    now = clock or time.monotonic

    def empty_window() -> ReadWindow:
        window = ReadWindow(
            doc_id=doc_id,
            path=str(doc.get("path")),
            start_line=start_line,
            end_line=start_line - 1,
            start_char=start_char,
            end_char=start_char,
            total_lines=total_lines,
            chars=0,
            text="",
            truncated=False,
            next_command=None,
        )
        window._max_chars = effective_max
        return window

    if total_lines == 0 or start_line > total_lines:
        return empty_window(), False

    limit_line = total_lines if end_line is None else min(end_line, total_lines)
    if end_line is not None and end_line < start_line:
        return empty_window(), False

    chunks: list[str] = []
    remaining = effective_max
    index = start_line - 1
    current_offset = start_char
    last_line_read = start_line - 1
    end_char_value = start_char
    truncated = False
    timed_out = False
    next_command: str | None = None
    lines_processed = 0

    while index < limit_line:
        if deadline is not None and lines_processed > 0 and lines_processed % 200 == 0 and now() > deadline:
            timed_out = True
            truncated = True
            next_command = _render_read_command(
                doc_id,
                index + 1,
                current_offset if index + 1 == start_line else 0,
                effective_max,
            )
            break
        if remaining <= 0:
            truncated = True
            next_command = _render_read_command(
                doc_id,
                index + 1,
                current_offset if index + 1 == start_line else 0,
                effective_max,
            )
            break
        line_unit = lines[index]
        content_len = len(line_unit) - 1 if line_unit.endswith("\n") else len(line_unit)
        unit = line_unit[current_offset:] if current_offset <= len(line_unit) else ""
        if not unit and current_offset > len(line_unit):
            current_offset = len(line_unit)
            unit = ""
        line_no = index + 1
        if len(unit) <= remaining:
            chunks.append(unit)
            remaining -= len(unit)
            last_line_read = line_no
            end_char_value = content_len
            index += 1
            current_offset = 0
            lines_processed += 1
            continue
        take = remaining
        chunks.append(unit[:take])
        remaining = 0
        last_line_read = line_no
        consumed_in_line = current_offset + take
        end_char_value = min(consumed_in_line, content_len)
        truncated = True
        next_char = consumed_in_line
        if next_char >= len(line_unit):
            next_index = index + 1
            next_start_line = next_index + 1
            next_char = 0
        else:
            next_start_line = line_no
        if next_start_line <= total_lines:
            next_command = _render_read_command(doc_id, next_start_line, next_char, effective_max)
        index = limit_line
        break

    if index >= limit_line and limit_line < total_lines and not truncated:
        truncated = True
        next_command = _render_read_command(doc_id, limit_line + 1, 0, effective_max)

    text_out = "".join(chunks)
    if not text_out and not truncated:
        return empty_window(), timed_out
    if last_line_read < start_line:
        last_line_read = start_line
        end_char_value = start_char
    window = ReadWindow(
        doc_id=doc_id,
        path=str(doc.get("path")),
        start_line=start_line,
        end_line=last_line_read,
        start_char=start_char,
        end_char=end_char_value,
        total_lines=total_lines,
        chars=len(text_out),
        text=text_out,
        truncated=truncated,
        next_command=next_command,
    )
    window._max_chars = effective_max
    window._target = target
    return window, timed_out


def bounded_read_doc(
    manifest: Any,
    doc_id: str,
    start_line: int = 1,
    start_char: int = 0,
    end_line: int | None = None,
    max_chars: int = DEFAULT_READ_CHARS,
) -> ReadWindow:
    window, _ = _bounded_read_impl(
        manifest,
        doc_id,
        start_line=start_line,
        start_char=start_char,
        end_line=end_line,
        max_chars=max_chars,
    )
    return window


def _pointer_path(sources_root: Path, doc_path: str) -> str:
    if sources_root.name.lower() == "sources" and sources_root.parent.name.lower() == "l2":
        return f"l2/sources/{doc_path}"
    return doc_path


def _config_value(config: Any, key: str, default: Any) -> Any:
    if config is None:
        return default
    if isinstance(config, Mapping):
        return config.get(key, default)
    return getattr(config, key, default)


def _as_int(value: Any, default: int) -> int:
    if isinstance(value, bool) or value is None:
        return default
    try:
        return int(value)
    except (TypeError, ValueError):
        return default


def _normalize_request(request: FetchRequest | Mapping[str, Any]) -> FetchRequest:
    if isinstance(request, FetchRequest):
        return request
    if not isinstance(request, Mapping):
        raise FetchError("BAD_ARG", "request must be FetchRequest or mapping")
    known = {key: request.get(key) for key in (
        "request_id", "question", "scope", "query", "max_reads", "max_chars_per_read",
        "max_total_chars", "want_summary", "requested_by", "fetch_count_this_step",
    ) if key in request}
    return FetchRequest(**known)


def _clamp_request(request: FetchRequest) -> tuple[int, int, int, str, str]:
    max_reads = _as_int(request.max_reads, DEFAULT_MAX_READS)
    if max_reads <= 0:
        max_reads = DEFAULT_MAX_READS
    max_reads = min(max_reads, HARD_MAX_READS)
    max_read_chars = _as_int(request.max_chars_per_read, DEFAULT_READ_CHARS)
    if max_read_chars <= 0:
        max_read_chars = DEFAULT_READ_CHARS
    max_read_chars = min(max_read_chars, HARD_READ_CHARS)
    max_total = _as_int(request.max_total_chars, DEFAULT_TOTAL_CHARS)
    if max_total <= 0:
        max_total = DEFAULT_TOTAL_CHARS
    max_total = min(max_total, HARD_TOTAL_CHARS)
    want = str(request.want_summary or "excerpt").strip().lower()
    if want not in {"excerpt", "none", "llm"}:
        raise FetchError("BAD_ARG", f"want_summary invalid: {request.want_summary!r}")
    summary_kind = "none" if want == "none" else "excerpt"
    requested_by = str(request.requested_by or "router").strip().lower()
    if requested_by not in {"router", "think"}:
        raise FetchError("BAD_ARG", f"requested_by invalid: {request.requested_by!r}")
    return max_reads, max_read_chars, max_total, summary_kind, requested_by


def _snapshot_sha(manifest_data: Mapping[str, Any], doc_ids: list[str]) -> dict[str, str]:
    docs = {doc.get("doc_id"): doc for doc in manifest_data.get("docs", [])}
    out: dict[str, str] = {}
    for doc_id in doc_ids:
        doc = docs.get(doc_id)
        if doc and doc.get("sha256"):
            out[doc_id] = str(doc["sha256"])
    return out


class FetchService:
    """Run-scoped fetch service; no LLM calls, deterministic per request_id."""

    def __init__(
        self,
        manifest_path: Path | str,
        sources_root: Path | str,
        config: Any = None,
        *,
        clock: Callable[[], float] | None = None,
        tracer: Any = None,
    ) -> None:
        self.manifest_path = Path(manifest_path)
        self.sources_root = Path(sources_root).resolve()
        self.config = config
        self.manifest = load_manifest(self.manifest_path, self.sources_root)
        self._clock = clock
        self._tracer = tracer
        self.fetch_count_this_step: int | None = None
        self._ev_by_request: dict[str, str] = {}
        self._ev_next = self._scan_evidence_seq() + 1

    def _scan_evidence_seq(self) -> int:
        evidence_dir = self.sources_root / "evidence"
        max_seq = 0
        if evidence_dir.is_dir():
            for item in evidence_dir.iterdir():
                match = re.match(r"^ev-(\d+)\.json$", item.name)
                if match:
                    max_seq = max(max_seq, int(match.group(1)))
        return max_seq

    def _evidence_id(self, request_id: str) -> str:
        match = re.match(r"^fr-(\d+)$", request_id or "")
        if match:
            return f"ev-{int(match.group(1)):04d}"
        if request_id in self._ev_by_request:
            return self._ev_by_request[request_id]
        seq = self._ev_next
        self._ev_next += 1
        evidence_id = f"ev-{seq:04d}"
        self._ev_by_request[request_id] = evidence_id
        return evidence_id

    def _deadline_ms(self) -> int:
        value = _as_int(_config_value(self.config, "fetch_deadline_ms", DEFAULT_DEADLINE_MS), DEFAULT_DEADLINE_MS)
        return max(1, value)

    def _max_fetches(self) -> int:
        value = _config_value(self.config, "max_fetches_per_step", None)
        if value is None:
            value = _config_value(self.config, "max_fetch_per_step", 2)
        return max(0, _as_int(value, 2))

    def _clock_now(self) -> float:
        return self._clock() if self._clock is not None else time.monotonic()

    def _empty_applicability(
        self,
        *,
        doc_ids: list[str],
        scope_tags: list[str],
        matched_terms: list[str] | None = None,
        missed_terms: list[str] | None = None,
        summary_kind: str = "excerpt",
        snapshot_sha256: dict[str, str] | None = None,
        relaxed: bool = False,
        timed_out: bool = False,
        limit_reached: bool = False,
    ) -> dict[str, Any]:
        return {
            "doc_ids": list(doc_ids),
            "scope_tags": list(scope_tags),
            "matched_terms": list(matched_terms or []),
            "missed_terms": list(missed_terms or []),
            "summary_kind": summary_kind,
            "snapshot_sha256": dict(snapshot_sha256 or {}),
            "relaxed": relaxed,
            "timed_out": timed_out,
            "limit_reached": limit_reached,
        }

    def _make_pack(
        self,
        *,
        evidence_id: str,
        question: str,
        query: str,
        pointers: list[dict[str, Any]],
        snippets: list[dict[str, Any]],
        summary: str,
        applicability: dict[str, Any],
        next_read_command: str | None,
        truncated: bool,
    ) -> EvidencePack:
        est = estimate_tokens(summary + "".join(str(item.get("text", "")) for item in snippets))
        return EvidencePack(
            evidence_id=evidence_id,
            question=question,
            query=query,
            pointers=pointers,
            snippets=snippets,
            summary=summary,
            applicability=applicability,
            next_read_command=next_read_command,
            truncated=truncated,
            est_tokens=est,
        )

    def _persist(self, pack: EvidencePack) -> str | None:
        try:
            evidence_dir = self.sources_root / "evidence"
            path = evidence_dir / f"{pack.evidence_id}.json"
            _atomic_write_json(path, pack.to_dict())
            rel = f"evidence/{pack.evidence_id}.json"
            if self.sources_root.name.lower() == "sources" and self.sources_root.parent.name.lower() == "l2":
                rel = f"l2/sources/{rel}"
            return rel
        except OSError:
            return None

    def _emit_done(self, request_id: str, pack: EvidencePack, ref: str | None, error_code: str | None) -> None:
        if self._tracer is None:
            return
        data: dict[str, Any] = {
            "request_id": str(request_id)[:80],
            "evidence_id": pack.evidence_id,
            "query": pack.query[:120],
            "snippet_count": len(pack.snippets),
            "pointer_count": len(pack.pointers),
            "truncated": pack.truncated,
            "relaxed": bool(pack.applicability.get("relaxed")),
            "timed_out": bool(pack.applicability.get("timed_out")),
            "limit_reached": bool(pack.applicability.get("limit_reached")),
            "next_read_command": (pack.next_read_command or "")[:160],
            "est_tokens": pack.est_tokens,
        }
        if error_code:
            data["error_code"] = error_code[:40]
        try:
            self._tracer.emit("fetch.done", step=0, state_from="fetch", state_to="think", refs=[ref] if ref else [], data=data)
        except Exception:
            pass

    def fetch(self, request: FetchRequest | Mapping[str, Any]) -> EvidencePack:
        req: FetchRequest | None = None
        pack: EvidencePack
        error_code: str | None = None
        try:
            req = _normalize_request(request)
            evidence_id = self._evidence_id(req.request_id)
            question = str(req.question or "")
            deadline_ms = self._deadline_ms()
            deadline = self._clock_now() + deadline_ms / 1000.0
            max_fetches = self._max_fetches()
            if req.fetch_count_this_step is not None:
                attempt_count = _as_int(req.fetch_count_this_step, 1)
            elif self.fetch_count_this_step is not None:
                attempt_count = _as_int(self.fetch_count_this_step, 1)
            else:
                attempt_count = 1

            raw_terms = _query_raw(req.query)[0]
            raw_pattern = _query_raw(req.query)[1]
            if req.query is not None:
                original_spec = _normalize_query(req.query)
            else:
                original_spec = _QuerySpec(
                    terms=derive_terms(question),
                    pattern=None,
                    ignore_case=True,
                    regex=None,
                )
            original_terms = list(original_spec.terms)
            query_text = _query_display(original_spec)

            if attempt_count > max_fetches:
                summary = f"LIMIT_REACHED: 已达到单步 fetch 上限（{max_fetches}）"
                pack = self._make_pack(
                    evidence_id=evidence_id,
                    question=question,
                    query=query_text,
                    pointers=[],
                    snippets=[],
                    summary=summary,
                    applicability=self._empty_applicability(
                        doc_ids=[],
                        scope_tags=[],
                        matched_terms=[],
                        missed_terms=original_terms,
                        summary_kind="excerpt",
                        relaxed=False,
                        timed_out=False,
                        limit_reached=True,
                    ),
                    next_read_command=None,
                    truncated=True,
                )
                ref = self._persist(pack)
                self._emit_done(req.request_id, pack, ref, error_code)
                return pack

            max_reads, max_read_chars, max_total_chars, summary_kind, _ = _clamp_request(req)
            data = dict(self.manifest)
            scope_doc_ids, scope_tags = _scope_doc_ids(data, req.scope)

            result = _scan_docs(
                data,
                self.sources_root,
                original_spec,
                scope_doc_ids,
                DEFAULT_MAX_LINE_CHARS,
                deadline=deadline,
                clock=self._clock_now,
            )
            strict_terms = original_terms
            strict_valid_docs: list[str] = []
            strict_hits = result["hits"]
            if strict_terms:
                strict_valid_docs = [
                    doc_id
                    for doc_id in result["matched_by_doc"]
                    if set(strict_terms).issubset(result["matched_by_doc"][doc_id])
                ]
                if strict_valid_docs:
                    allowed = set(strict_valid_docs)
                    strict_hits = [hit for hit in strict_hits if hit["doc_id"] in allowed]
                    # Re-sort valid docs by (-hit_count, doc_id) and flatten.
                    strict_hits.sort(key=lambda hit: (-result["hit_counts"].get(str(hit["doc_id"]), 0), str(hit["doc_id"]), hit["line"]))
                else:
                    strict_hits = []
            relaxed = False
            effective_spec = original_spec
            searched_doc_ids = scope_doc_ids
            matched_by_doc = result["matched_by_doc"]
            timed_out = bool(result["timed_out"])
            hits = strict_hits

            if not hits and not timed_out:
                relaxed = True
                if original_terms:
                    ranked = sorted(
                        [(len(term), index, term) for index, term in enumerate(original_terms)],
                        key=lambda item: (-item[0], item[1]),
                    )
                    kept = {term for _, _, term in ranked[:2]}
                    relaxed_terms = [term for term in original_terms if term in kept]
                    relaxed_pattern = None
                    relaxed_regex = None
                else:
                    relaxed_terms = []
                    relaxed_pattern = original_spec.pattern
                    relaxed_regex = original_spec.regex
                effective_spec = _QuerySpec(
                    terms=relaxed_terms,
                    pattern=relaxed_pattern,
                    ignore_case=original_spec.ignore_case,
                    regex=relaxed_regex,
                )
                all_doc_ids = [str(doc.get("doc_id")) for doc in data.get("docs", [])]
                searched_doc_ids = all_doc_ids
                result2 = _scan_docs(data, self.sources_root, effective_spec, all_doc_ids, DEFAULT_MAX_LINE_CHARS, deadline=deadline, clock=self._clock_now)
                timed_out = timed_out or bool(result2["timed_out"])
                matched_by_doc = result2.get("matched_by_doc", {})
                hits = result2["hits"]
                query_text = _query_display(effective_spec)
            elif not hits and timed_out:
                searched_doc_ids = scope_doc_ids
            else:
                searched_doc_ids = scope_doc_ids

            raw_hit_total = len(hits)
            grep_truncated = raw_hit_total > DEFAULT_MAX_HITS
            if grep_truncated:
                hits = hits[:DEFAULT_MAX_HITS]

            all_original_terms = original_terms
            hit_doc_ids = []
            for hit in hits:
                if hit["doc_id"] not in hit_doc_ids:
                    hit_doc_ids.append(hit["doc_id"])
            matched_terms = [
                term
                for term in all_original_terms
                if any(term in matched_by_doc.get(str(doc_id), set()) for doc_id in hit_doc_ids)
            ]
            missed_terms = [term for term in all_original_terms if term not in matched_terms]

            if not hits:
                doc_label = ", ".join(str(item) for item in searched_doc_ids) if searched_doc_ids else "(none)"
                term_label = ", ".join(all_original_terms) if all_original_terms else (original_spec.pattern or "")
                summary = f"NO_HITS: 未在 {doc_label} 找到 {term_label}；可先 list_docs 确认资料范围"
                pack = self._make_pack(
                    evidence_id=evidence_id,
                    question=question,
                    query=query_text,
                    pointers=[],
                    snippets=[],
                    summary=summary,
                    applicability=self._empty_applicability(
                        doc_ids=searched_doc_ids,
                        scope_tags=scope_tags,
                        matched_terms=[],
                        missed_terms=missed_terms or all_original_terms,
                        summary_kind=summary_kind,
                        snapshot_sha256=_snapshot_sha(data, searched_doc_ids),
                        relaxed=relaxed,
                        timed_out=timed_out,
                        limit_reached=False,
                    ),
                    next_read_command=None,
                    truncated=timed_out,
                )
                ref = self._persist(pack)
                self._emit_done(req.request_id, pack, ref, error_code)
                return pack

            docs_by_id = {doc.get("doc_id"): doc for doc in data.get("docs", [])}
            unique_docs: list[str] = []
            first_hit_by_doc: dict[str, dict[str, Any]] = {}
            for hit in hits:
                doc_id = hit["doc_id"]
                if doc_id not in first_hit_by_doc:
                    first_hit_by_doc[doc_id] = hit
                    unique_docs.append(doc_id)

            pointers: list[dict[str, Any]] = []
            pointer_docs: set[str] = set()
            snippets: list[dict[str, Any]] = []
            read_ranges: list[tuple[str, int, int]] = []
            truncated = grep_truncated or timed_out
            used_chars = 0
            first_truncated_next: str | None = None
            reads_done = 0
            for doc_id in unique_docs:
                if reads_done >= max_reads:
                    truncated = True
                    break
                if timed_out and reads_done > 0:
                    truncated = True
                    break
                hit = first_hit_by_doc[doc_id]
                remaining_budget = max_total_chars - used_chars
                if remaining_budget <= 0:
                    truncated = True
                    break
                read_max = min(max_read_chars, remaining_budget)
                start_line = max(1, int(hit["line"]) - 5)
                try:
                    window, read_timed_out = _bounded_read_impl(
                        self.manifest,
                        doc_id,
                        start_line=start_line,
                        start_char=0,
                        max_chars=read_max,
                        deadline=deadline,
                        clock=self._clock_now,
                    )
                except FetchError:
                    raise
                reads_done += 1
                if read_timed_out:
                    timed_out = True
                    truncated = True
                if window.text:
                    doc = docs_by_id.get(doc_id, {})
                    display_path = _pointer_path(self.sources_root, str(doc.get("path", window.path)))
                    lines_label = f"{window.start_line}-{window.end_line}"
                    snippets.append({"path": display_path, "lines": lines_label, "text": window.text})
                    used_chars += len(window.text)
                    read_ranges.append((doc_id, window.start_line, window.end_line))
                    if doc_id not in pointer_docs:
                        pointer_docs.add(doc_id)
                        pointers.append(
                            {
                                "doc_id": doc_id,
                                "path": display_path,
                                "sha256": str(doc.get("sha256", "")),
                                "lines": lines_label,
                            }
                        )
                if window.truncated:
                    truncated = True
                    if first_truncated_next is None and window.next_command:
                        first_truncated_next = window.next_command
                if window.next_command and not window.text:
                    if first_truncated_next is None:
                        first_truncated_next = window.next_command
                if used_chars >= max_total_chars:
                    truncated = True
                if timed_out:
                    break

            def covered(hit: dict[str, Any]) -> bool:
                for doc_id, start, end in read_ranges:
                    if hit["doc_id"] == doc_id and start <= int(hit["line"]) <= end:
                        return True
                return False

            unread_hits = [hit for hit in hits if not covered(hit)]
            if unread_hits:
                truncated = True
            next_read_command = first_truncated_next
            if next_read_command is None and unread_hits:
                hit = unread_hits[0]
                next_read_command = _render_read_command(
                    str(hit["doc_id"]),
                    int(hit["line"]),
                    0,
                    max_read_chars,
                )

            if summary_kind == "none":
                summary = ""
            elif snippets:
                first_text = str(snippets[0]["text"])
                lines = first_text.split("\n")[:6]
                summary = "\n".join(lines)[:300]
            else:
                summary = f"NO_HITS: 未在 {', '.join(map(str, searched_doc_ids))} 找到 {', '.join(all_original_terms)}；可先 list_docs 确认资料范围"

            pack = self._make_pack(
                evidence_id=evidence_id,
                question=question,
                query=query_text,
                pointers=pointers,
                snippets=snippets,
                summary=summary,
                applicability=self._empty_applicability(
                    doc_ids=searched_doc_ids,
                    scope_tags=scope_tags,
                    matched_terms=matched_terms,
                    missed_terms=missed_terms,
                    summary_kind=summary_kind,
                    snapshot_sha256=_snapshot_sha(data, searched_doc_ids),
                    relaxed=relaxed,
                    timed_out=timed_out,
                    limit_reached=False,
                ),
                next_read_command=next_read_command,
                truncated=truncated,
            )
            ref = self._persist(pack)
            self._emit_done(req.request_id, pack, ref, error_code)
            return pack
        except FetchError as exc:
            error_code = exc.code
            req_id = req.request_id if req is not None else (request.get("request_id", "fr-0001") if isinstance(request, Mapping) else "fr-0001")
            question = req.question if req is not None else (request.get("question", "") if isinstance(request, Mapping) else "")
            try:
                evidence_id = self._evidence_id(str(req_id))
            except Exception:
                evidence_id = "ev-0001"
            raw_terms, raw_pattern, _ = _query_raw(req.query) if req is not None else (None, None, None)
            if raw_pattern is not None:
                query_text = f"re:{raw_pattern}"
            elif isinstance(raw_terms, (list, tuple)):
                query_text = "|".join(str(item) for item in raw_terms)
            else:
                query_text = str(raw_terms or "")
            summary = f"ERROR {exc.code}: {exc.message}"
            pack = self._make_pack(
                evidence_id=evidence_id,
                question=str(question or ""),
                query=query_text,
                pointers=[],
                snippets=[],
                summary=summary,
                applicability=self._empty_applicability(
                    doc_ids=[],
                    scope_tags=[],
                    summary_kind="excerpt",
                    relaxed=False,
                    timed_out=False,
                    limit_reached=False,
                ),
                next_read_command=None,
                truncated=True,
            )
            ref = self._persist(pack)
            self._emit_done(str(req_id), pack, ref, error_code)
            return pack
        except Exception as exc:
            error_code = "INTERNAL"
            req_id = req.request_id if req is not None else (request.get("request_id", "fr-0001") if isinstance(request, Mapping) else "fr-0001")
            question = req.question if req is not None else (request.get("question", "") if isinstance(request, Mapping) else "")
            try:
                evidence_id = self._evidence_id(str(req_id))
            except Exception:
                evidence_id = "ev-0001"
            pack = self._make_pack(
                evidence_id=evidence_id,
                question=str(question or ""),
                query="",
                pointers=[],
                snippets=[],
                summary=f"ERROR INTERNAL: {type(exc).__name__}: {exc}"[:300],
                applicability=self._empty_applicability(doc_ids=[], scope_tags=[]),
                next_read_command=None,
                truncated=True,
            )
            ref = self._persist(pack)
            self._emit_done(str(req_id), pack, ref, error_code)
            return pack


def render_pack(pack: EvidencePack | Mapping[str, Any], max_chars: int = 12000) -> str:
    data = pack.to_dict() if isinstance(pack, EvidencePack) else dict(pack)
    pointers = data.get("pointers") or []
    path_to_doc = {item.get("path"): item.get("doc_id") for item in pointers if isinstance(item, Mapping)}
    lines: list[str] = [
        f"[evidence {data.get('evidence_id', '')}]",
        f"question: {data.get('question', '')}",
        f"query: {data.get('query', '')}",
        "summary:",
        str(data.get("summary", "")),
    ]
    snippets = data.get("snippets") or []
    if snippets:
        lines.append("snippets:")
        for snippet in snippets:
            path = str(snippet.get("path", ""))
            doc_label = path_to_doc.get(path, "")
            header = f"[snippet doc={doc_label} path={path} lines={snippet.get('lines', '')} chars={len(str(snippet.get('text', '')))}]"
            lines.append(header)
            lines.append(str(snippet.get("text", "")))
    else:
        lines.append("snippets: none")
    lines.append(
        "truncated: " + ("true" if data.get("truncated") else "false")
        + " est_tokens: " + str(data.get("est_tokens", 0))
    )
    lines.append(f"next_read_command: {data.get('next_read_command') or 'none'}")
    rendered = "\n".join(lines)
    limit = max_chars if isinstance(max_chars, int) and max_chars > 0 else 12000
    if len(rendered) > limit:
        marker = "\n...[truncated]"
        if limit > len(marker):
            rendered = rendered[: limit - len(marker)] + marker
        else:
            rendered = rendered[:limit]
    return rendered
