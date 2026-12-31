"""Tool definitions, results, context and registry."""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable


@dataclass
class ToolContext:
    store: Any = None
    step: int = 0
    action_id: str | None = None
    work_root: Path | None = None
    extra: dict[str, Any] = field(default_factory=dict)


@dataclass
class ToolResult:
    ok: bool
    exit_code: int = 0
    stdout: str = ""
    stderr: str = ""
    data: Any = None


@dataclass
class Tool:
    name: str
    description: str
    parameters: dict[str, Any]
    run: Callable[[dict[str, Any], ToolContext], ToolResult]
    timeout_s: float = 30.0
    read_only: bool = False

    def __call__(self, arguments: dict[str, Any], ctx: ToolContext) -> ToolResult:
        return self.run(arguments, ctx)


def _schemas_payload(tools: list[Tool]) -> list[dict[str, Any]]:
    return [
        {
            "name": tool.name,
            "description": tool.description,
            "parameters": tool.parameters,
        }
        for tool in tools
    ]


def _compact_len(items: list[dict[str, Any]]) -> int:
    return len(json.dumps(items, ensure_ascii=False, separators=(",", ":")))


class ToolRegistry:
    def __init__(self) -> None:
        self._tools: dict[str, Tool] = {}

    def register(self, tool: Tool) -> Tool:
        if tool.name in self._tools:
            raise ValueError(f"duplicate tool name: {tool.name}")
        self._tools[tool.name] = tool
        return tool

    def get(self, name: str) -> Tool | None:
        return self._tools.get(name)

    def names(self) -> list[str]:
        return list(self._tools.keys())

    def __contains__(self, name: str) -> bool:
        return name in self._tools

    def __len__(self) -> int:
        return len(self._tools)

    def schemas(self, max_chars: int = 6000) -> list[dict[str, Any]]:
        tools = list(self._tools.values())
        items = _schemas_payload(tools)
        if _compact_len(items) <= max_chars:
            return items
        for desc_cap in (256, 120, 48, 16, 0):
            trimmed = []
            for tool in tools:
                desc = tool.description if desc_cap else ""
                if len(desc) > desc_cap:
                    desc = desc[:desc_cap]
                trimmed.append(
                    {
                        "name": tool.name,
                        "description": desc,
                        "parameters": tool.parameters,
                    }
                )
            if _compact_len(trimmed) <= max_chars:
                return trimmed
        minimal = [
            {
                "name": tool.name,
                "description": "",
                "parameters": tool.parameters if _compact_len(_schemas_payload(tools)) <= max_chars else {"type": "object"},
            }
            for tool in tools
        ]
        return minimal
