"""User input port for boot (synchronous blocking in v0)."""

from __future__ import annotations

import sys
from collections import deque
from typing import Iterable, Protocol, TextIO, runtime_checkable


@runtime_checkable
class UserPort(Protocol):
    task_source: str

    def initial_message(self) -> str: ...

    def reply(self, prompt_text: str) -> str | None: ...


class CliUserPort:
    """Interactive terminal implementation; EOF/KeyboardInterrupt return None on reply()."""

    def __init__(
        self,
        initial: str | None = None,
        *,
        stdin: TextIO | None = None,
        stdout: TextIO | None = None,
        task_source: str = "interactive",
    ) -> None:
        self.task_source = task_source
        self._initial = initial
        self._stdin = stdin if stdin is not None else sys.stdin
        self._stdout = stdout if stdout is not None else sys.stdout

    def _write(self, text: str) -> None:
        self._stdout.write(text)
        self._stdout.flush()

    def _readline(self) -> str | None:
        try:
            line = self._stdin.readline()
        except KeyboardInterrupt:
            return None
        if line == "":
            return None
        return line.rstrip("\r\n")

    def initial_message(self) -> str:
        if self._initial is not None:
            return self._initial
        self._write("task> ")
        line = self._readline()
        return "" if line is None else line

    def reply(self, prompt_text: str) -> str | None:
        self._write(prompt_text + "\n")
        self._write("user> ")
        return self._readline()


class ScriptedUserPort:
    """Deterministic port for tests: pre-recorded replies, None means EOF."""

    def __init__(
        self,
        initial_message: str,
        replies: Iterable[str | None] = (),
        *,
        task_source: str = "interactive",
    ) -> None:
        self.task_source = task_source
        self._initial = initial_message
        self._replies: deque[str | None] = deque(replies)
        self.prompts: list[str] = []
        self.initial_calls = 0

    @property
    def remaining(self) -> int:
        return len(self._replies)

    def initial_message(self) -> str:
        self.initial_calls += 1
        return self._initial

    def reply(self, prompt_text: str) -> str | None:
        self.prompts.append(prompt_text)
        if not self._replies:
            return None
        return self._replies.popleft()
