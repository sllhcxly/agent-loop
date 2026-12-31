"""Shared transition type returned by state handlers."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any


@dataclass
class Transition:
    to: str
    state_patch: dict[str, Any] = field(default_factory=dict)
    refs: list[str] = field(default_factory=list)
    event: str = "state_transition"
    aborted: bool = False
