"""Deterministic, dependency-free token estimation."""

from __future__ import annotations

import math
from typing import Any, Mapping, Sequence


def _is_cjk(ch: str) -> bool:
    code = ord(ch)
    return (
        0x4E00 <= code <= 0x9FFF
        or 0x3400 <= code <= 0x4DBF
        or 0x3000 <= code <= 0x303F
        or 0xFF00 <= code <= 0xFFEF
        or 0x3040 <= code <= 0x30FF
        or 0xAC00 <= code <= 0xD7AF
    )


def estimate_tokens(text: str | None) -> int:
    """Estimate token count: CJK ~1 char/token, other ~3.5 chars/token."""
    if not text:
        return 0
    cjk = 0
    other = 0
    for ch in text:
        if _is_cjk(ch):
            cjk += 1
        else:
            other += 1
    return math.ceil(cjk * 1.0 + other / 3.5)


def estimate_messages_tokens(messages: Sequence[Any]) -> int:
    """Estimate prompt tokens for chat messages (each message gets overhead)."""
    total = 3
    for msg in messages:
        if isinstance(msg, Mapping):
            role = msg.get("role", "")
            content = msg.get("content", "")
        else:
            role = getattr(msg, "role", "")
            content = getattr(msg, "content", "")
        total += 4 + estimate_tokens(str(role)) + estimate_tokens(str(content or ""))
    return total
