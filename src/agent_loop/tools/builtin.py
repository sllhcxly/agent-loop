"""Built-in local tools: bounded fs_read, fs_write and run_shell."""

from __future__ import annotations

import subprocess
from pathlib import Path
from typing import Any

from .base import Tool, ToolContext, ToolRegistry, ToolResult

FS_READ_DEFAULT_CHARS = 6000
FS_READ_HARD_CHARS = 8000


def _work_root(ctx: ToolContext | None) -> Path:
    if ctx is not None and ctx.work_root is not None:
        return Path(ctx.work_root).resolve()
    return Path.cwd().resolve()


def _safe_path(ctx: ToolContext | None, rel: Any) -> tuple[Path, Path]:
    if not isinstance(rel, str) or not rel or "\x00" in rel:
        raise ValueError("path must be a non-empty string")
    root = _work_root(ctx)
    candidate = Path(rel)
    if candidate.is_absolute() or _looks_like_absolute(rel):
        raise ValueError("absolute paths are not allowed")
    target = (root / candidate).resolve()
    try:
        target.relative_to(root)
    except ValueError as exc:
        raise ValueError("path escapes work root") from exc
    return root, target


def _looks_like_absolute(text: str) -> bool:
    if text.startswith(("/", "\\")):
        return True
    return len(text) >= 2 and text[1] == ":" and text[0].isalpha()


def _fs_read(arguments: dict[str, Any], ctx: ToolContext) -> ToolResult:
    try:
        _, target = _safe_path(ctx, arguments.get("path"))
    except ValueError as exc:
        return ToolResult(ok=False, exit_code=1, stderr=str(exc))
    if not target.is_file():
        return ToolResult(ok=False, exit_code=1, stderr=f"file not found: {arguments.get('path')}")
    try:
        offset = int(arguments.get("offset", 0) or 0)
    except (TypeError, ValueError):
        offset = 0
    offset = max(0, offset)
    try:
        limit = int(arguments.get("limit", FS_READ_DEFAULT_CHARS) or FS_READ_DEFAULT_CHARS)
    except (TypeError, ValueError):
        limit = FS_READ_DEFAULT_CHARS
    if limit <= 0:
        limit = FS_READ_DEFAULT_CHARS
    limit = min(limit, FS_READ_HARD_CHARS)
    text = target.read_text(encoding="utf-8", errors="replace")
    chunk = text[offset : offset + limit]
    next_offset = offset + len(chunk) if offset + len(chunk) < len(text) else None
    next_command = (
        f"fs_read path={arguments.get('path')} offset={next_offset} limit={limit}"
        if next_offset is not None
        else None
    )
    header = (
        f"[fs_read path={arguments.get('path')} offset={offset} chars={len(chunk)} limit={limit}]\n"
        f"NEXT: {next_command if next_command else 'none'}"
    )
    return ToolResult(
        ok=True,
        exit_code=0,
        stdout=header + ("\n" + chunk if chunk else ""),
        data={
            "path": arguments.get("path"),
            "offset": offset,
            "limit": limit,
            "chars": len(chunk),
            "next_offset": next_offset,
            "next_read_command": next_command,
            "truncated": next_offset is not None,
        },
    )


def _fs_write(arguments: dict[str, Any], ctx: ToolContext) -> ToolResult:
    try:
        _, target = _safe_path(ctx, arguments.get("path"))
    except ValueError as exc:
        return ToolResult(ok=False, exit_code=1, stderr=str(exc))
    content = arguments.get("content", "")
    if not isinstance(content, str):
        return ToolResult(ok=False, exit_code=1, stderr="content must be a string")
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(content, encoding="utf-8", newline="\n")
    return ToolResult(
        ok=True,
        exit_code=0,
        stdout=f"wrote {len(content)} chars to {arguments.get('path')}",
        data={"path": arguments.get("path"), "chars": len(content)},
    )


def _run_shell(arguments: dict[str, Any], ctx: ToolContext) -> ToolResult:
    command = arguments.get("command")
    if not isinstance(command, str) or not command.strip():
        return ToolResult(ok=False, exit_code=2, stderr="command must be a non-empty string")
    root = _work_root(ctx)
    try:
        completed = subprocess.run(
            command,
            shell=True,
            cwd=str(root),
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=60,
        )
    except subprocess.TimeoutExpired:
        return ToolResult(ok=False, exit_code=124, stderr="timeout after 60s")
    except Exception as exc:
        return ToolResult(ok=False, exit_code=1, stderr=f"{type(exc).__name__}: {exc}")
    return ToolResult(
        ok=completed.returncode == 0,
        exit_code=int(completed.returncode),
        stdout=completed.stdout or "",
        stderr=completed.stderr or "",
        data=None,
    )


fs_read = Tool(
    name="fs_read",
    description="Read a bounded slice of a local text file. Returns a header with NEXT read command.",
    parameters={
        "type": "object",
        "properties": {
            "path": {"type": "string"},
            "offset": {"type": "integer"},
            "limit": {"type": "integer"},
        },
        "required": ["path"],
    },
    run=_fs_read,
    timeout_s=30.0,
    read_only=True,
)

fs_write = Tool(
    name="fs_write",
    description="Write text content to a local file inside the task work root.",
    parameters={
        "type": "object",
        "properties": {"path": {"type": "string"}, "content": {"type": "string"}},
        "required": ["path", "content"],
    },
    run=_fs_write,
    timeout_s=30.0,
    read_only=False,
)

run_shell = Tool(
    name="run_shell",
    description="Execute a shell command in the task work root with a 60s timeout.",
    parameters={
        "type": "object",
        "properties": {"command": {"type": "string"}},
        "required": ["command"],
    },
    run=_run_shell,
    timeout_s=60.0,
    read_only=False,
)


def default_registry() -> ToolRegistry:
    registry = ToolRegistry()
    registry.register(fs_read)
    registry.register(fs_write)
    registry.register(run_shell)
    return registry
