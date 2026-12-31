"""Boot context type (Transition is shared via modules.contracts)."""

from __future__ import annotations

from dataclasses import dataclass

from ...config import Config
from ...llm.client import LLMClient
from ...store.run_store import RunStore
from ...store.trace import Tracer
from ..contracts import Transition
from .port import UserPort


@dataclass
class BootContext:
    store: RunStore
    tracer: Tracer
    llm: LLMClient
    config: Config
    user: UserPort
