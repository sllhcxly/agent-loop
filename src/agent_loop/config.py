"""Configuration loading and validation (env vars < CLI overrides)."""

from __future__ import annotations

import os
from dataclasses import asdict, dataclass, replace
from pathlib import Path
from typing import Any, Mapping

from .errors import ConfigError

VALID_EFFORTS = {"", "xhigh", "high", "low", "off"}

ENV_KEYS = {
    "base_url": "AGENT_LOOP_LLM_BASE_URL",
    "model": "AGENT_LOOP_LLM_MODEL",
    "api_key": "AGENT_LOOP_LLM_API_KEY",
    "thinking": "AGENT_LOOP_LLM_THINKING",
    "reasoning_effort": "AGENT_LOOP_LLM_EFFORT",
    "reasoning_budget_tokens": "AGENT_LOOP_LLM_BUDGET_TOKENS",
    "timeout_s": "AGENT_LOOP_LLM_TIMEOUT_S",
    "max_retries": "AGENT_LOOP_LLM_MAX_RETRIES",
    "temperature": "AGENT_LOOP_LLM_TEMPERATURE",
    "max_tokens": "AGENT_LOOP_LLM_MAX_TOKENS",
    "runs_dir": "AGENT_LOOP_RUNS_DIR",
    "log_raw_llm": "AGENT_LOOP_LOG_RAW_LLM",
    "boot_max_clarify_rounds": "AGENT_LOOP_BOOT_MAX_CLARIFY_ROUNDS",
    "boot_max_questions_per_turn": "AGENT_LOOP_BOOT_MAX_QUESTIONS",
    "boot_max_modify_loops": "AGENT_LOOP_BOOT_MAX_MODIFY_LOOPS",
    "boot_max_empty_retries": "AGENT_LOOP_BOOT_MAX_EMPTY_RETRIES",
    "boot_intake_thinking": "AGENT_LOOP_BOOT_INTAKE_THINKING",
    "boot_intake_reasoning_effort": "AGENT_LOOP_BOOT_INTAKE_EFFORT",
    "boot_intake_budget_tokens": "AGENT_LOOP_BOOT_INTAKE_BUDGET_TOKENS",
    "max_input_tokens": "AGENT_LOOP_MAX_INPUT_TOKENS",
    "compact_ratio": "AGENT_LOOP_COMPACT_RATIO",
    "briefing_max_tokens": "AGENT_LOOP_BRIEFING_MAX_TOKENS",
    "max_fetch_per_step": "AGENT_LOOP_MAX_FETCH_PER_STEP",
    "fetch_deadline_ms": "AGENT_LOOP_FETCH_DEADLINE_MS",
    "compact_max_steps_per_stretch": "AGENT_LOOP_COMPACT_MAX_STEPS_PER_STRETCH",
    "compact_max_briefing_tokens": "AGENT_LOOP_COMPACT_MAX_BRIEFING_TOKENS",
    "checkpoints_keep": "AGENT_LOOP_CHECKPOINTS_KEEP",
    "reflect_enabled": "AGENT_LOOP_REFLECT_ENABLED",
    "reflect_llm_assist": "AGENT_LOOP_REFLECT_LLM_ASSIST",
    "reflect_stale_after_runs": "AGENT_LOOP_REFLECT_STALE_AFTER_RUNS",
    "reflect_deprecate_after_runs": "AGENT_LOOP_REFLECT_DEPRECATE_AFTER_RUNS",
    "reflect_max_evidence": "AGENT_LOOP_REFLECT_MAX_EVIDENCE",
    "reflect_max_llm_suggestions": "AGENT_LOOP_REFLECT_MAX_LLM_SUGGESTIONS",
    "reflect_on_missing_input": "AGENT_LOOP_REFLECT_ON_MISSING_INPUT",
}


@dataclass(frozen=True)
class Config:
    base_url: str = "http://127.0.0.1:8000/v1"
    model: str = "local-model"
    api_key: str = "local"
    thinking: bool = True
    reasoning_effort: str = ""
    reasoning_budget_tokens: int | None = None
    timeout_s: float = 1800.0
    connect_timeout_s: float = 5.0
    max_retries: int = 2
    temperature: float | None = None
    max_tokens: int | None = None
    runs_dir: Path = Path("runs")
    log_raw_llm: bool = True

    spill_threshold_chars: int = 4000
    excerpt_head_chars: int = 2000
    excerpt_tail_chars: int = 500
    read_slice_default_chars: int = 6000
    read_slice_max_chars: int = 8000
    error_body_excerpt_chars: int = 500
    trace_data_max_chars: int = 1000

    boot_max_clarify_rounds: int = 3
    boot_max_questions_per_turn: int = 3
    boot_max_modify_loops: int = 5
    boot_max_empty_retries: int = 2
    boot_intake_thinking: bool = True
    boot_intake_reasoning_effort: str = "low"
    boot_intake_budget_tokens: int = 2048

    max_input_tokens: int = 12000
    compact_ratio: float = 0.80
    briefing_max_tokens: int = 1600
    max_fetch_per_step: int = 2
    fetch_deadline_ms: int = 2000
    compact_max_steps_per_stretch: int = 12
    compact_max_briefing_tokens: int = 1600
    checkpoints_keep: int = 5
    reflect_enabled: bool = True
    reflect_llm_assist: bool = False
    reflect_stale_after_runs: int = 20
    reflect_deprecate_after_runs: int = 10
    reflect_max_evidence: int = 10
    reflect_max_llm_suggestions: int = 5
    reflect_on_missing_input: str = "paused"

    def public_dict(self) -> dict[str, Any]:
        data = asdict(self)
        data["api_key"] = "***" if self.api_key else ""
        data["runs_dir"] = str(self.runs_dir)
        return data


def _parse_bool(key: str, raw: Any, errors: list[str]) -> bool:
    if isinstance(raw, bool):
        return raw
    if isinstance(raw, (int, float)) and raw in (0, 1):
        return bool(raw)
    text = str(raw).strip().lower()
    if text in {"1", "true", "yes", "on"}:
        return True
    if text in {"0", "false", "no", "off"}:
        return False
    errors.append(f"{key}: expected boolean, got {raw!r}")
    return False


def _parse_optional_int(key: str, raw: Any, errors: list[str], *, positive: bool = True) -> int | None:
    if raw is None:
        return None
    if isinstance(raw, str) and not raw.strip():
        return None
    try:
        value = int(raw)
    except (TypeError, ValueError):
        errors.append(f"{key}: expected integer, got {raw!r}")
        return None
    if positive and value <= 0:
        errors.append(f"{key}: expected positive integer, got {value}")
        return None
    return value


def _parse_int(key: str, raw: Any, errors: list[str], *, minimum: int) -> int | None:
    if isinstance(raw, bool) or raw is None or (isinstance(raw, str) and not raw.strip()):
        errors.append(f"{key}: expected integer >= {minimum}, got {raw!r}")
        return None
    try:
        value = int(raw)
    except (TypeError, ValueError):
        errors.append(f"{key}: expected integer >= {minimum}, got {raw!r}")
        return None
    if value < minimum:
        errors.append(f"{key}: expected integer >= {minimum}, got {value}")
        return None
    return value


def _parse_float(key: str, raw: Any, errors: list[str]) -> float | None:
    if raw is None:
        return None
    if isinstance(raw, str) and not raw.strip():
        return None
    try:
        return float(raw)
    except (TypeError, ValueError):
        errors.append(f"{key}: expected number, got {raw!r}")
        return None


def load_config(
    env: Mapping[str, str] | None = None,
    overrides: Mapping[str, Any] | None = None,
) -> Config:
    """Build a validated Config from defaults, environment, then overrides."""
    env = os.environ if env is None else env
    overrides = dict(overrides or {})
    unknown = set(overrides) - set(ENV_KEYS)
    if unknown:
        raise ConfigError(f"unknown override key(s): {', '.join(sorted(unknown))}")

    defaults = Config()
    raw: dict[str, Any] = {}
    for field, env_name in ENV_KEYS.items():
        if field in overrides:
            raw[field] = overrides[field]
        elif env_name in env:
            raw[field] = env[env_name]
        else:
            raw[field] = getattr(defaults, field)

    errors: list[str] = []

    base_url = str(raw["base_url"]).strip().rstrip("/")
    if not (base_url.startswith("http://") or base_url.startswith("https://")) or len(base_url) <= len("http://"):
        errors.append("base_url: must start with http:// or https://")

    model = str(raw["model"]).strip()
    if not model:
        errors.append("model: must be non-empty")

    api_key = "" if raw["api_key"] is None else str(raw["api_key"])

    thinking = _parse_bool("thinking", raw["thinking"], errors)

    effort = "" if raw["reasoning_effort"] is None else str(raw["reasoning_effort"]).strip().lower()
    if effort not in VALID_EFFORTS:
        errors.append(f"reasoning_effort: expected one of {sorted(e for e in VALID_EFFORTS if e)}, got {raw['reasoning_effort']!r}")

    budget = _parse_optional_int("reasoning_budget_tokens", raw["reasoning_budget_tokens"], errors, positive=True)

    timeout = _parse_float("timeout_s", raw["timeout_s"], errors)
    if timeout is None or timeout <= 0:
        errors.append("timeout_s: must be > 0")

    max_retries = _parse_optional_int("max_retries", raw["max_retries"], errors, positive=False)
    if max_retries is None or max_retries < 0:
        errors.append("max_retries: must be >= 0")

    temperature = _parse_float("temperature", raw["temperature"], errors)
    max_tokens = _parse_optional_int("max_tokens", raw["max_tokens"], errors, positive=True)

    runs_dir_value = raw["runs_dir"]
    runs_dir = Path(runs_dir_value) if runs_dir_value not in (None, "") else Path("runs")
    if not str(runs_dir).strip():
        errors.append("runs_dir: must be non-empty")

    log_raw_llm = _parse_bool("log_raw_llm", raw["log_raw_llm"], errors)

    boot_clarify_rounds = _parse_int("boot_max_clarify_rounds", raw["boot_max_clarify_rounds"], errors, minimum=0)
    boot_questions = _parse_int("boot_max_questions_per_turn", raw["boot_max_questions_per_turn"], errors, minimum=1)
    boot_modify_loops = _parse_int("boot_max_modify_loops", raw["boot_max_modify_loops"], errors, minimum=1)
    boot_empty_retries = _parse_int("boot_max_empty_retries", raw["boot_max_empty_retries"], errors, minimum=1)
    boot_intake_thinking = _parse_bool("boot_intake_thinking", raw["boot_intake_thinking"], errors)
    boot_intake_effort = "" if raw["boot_intake_reasoning_effort"] is None else str(raw["boot_intake_reasoning_effort"]).strip().lower()
    if boot_intake_effort not in VALID_EFFORTS:
        errors.append(
            f"boot_intake_reasoning_effort: expected one of {sorted(e for e in VALID_EFFORTS if e)}, got {raw['boot_intake_reasoning_effort']!r}"
        )
    boot_intake_budget = _parse_int("boot_intake_budget_tokens", raw["boot_intake_budget_tokens"], errors, minimum=1)

    max_input_tokens = _parse_int("max_input_tokens", raw["max_input_tokens"], errors, minimum=1)
    compact_ratio = _parse_float("compact_ratio", raw["compact_ratio"], errors)
    if compact_ratio is None or not (0.0 < compact_ratio <= 1.0):
        errors.append("compact_ratio: must be in (0, 1]")
    briefing_max_tokens = _parse_int("briefing_max_tokens", raw["briefing_max_tokens"], errors, minimum=1)
    max_fetch_per_step = _parse_int("max_fetch_per_step", raw["max_fetch_per_step"], errors, minimum=0)
    fetch_deadline_ms = _parse_int("fetch_deadline_ms", raw["fetch_deadline_ms"], errors, minimum=1)
    compact_max_steps = _parse_int("compact_max_steps_per_stretch", raw["compact_max_steps_per_stretch"], errors, minimum=1)
    compact_max_briefing_tokens = _parse_int("compact_max_briefing_tokens", raw["compact_max_briefing_tokens"], errors, minimum=1)
    checkpoints_keep = _parse_int("checkpoints_keep", raw["checkpoints_keep"], errors, minimum=1)
    reflect_enabled = _parse_bool("reflect_enabled", raw["reflect_enabled"], errors)
    reflect_llm_assist = _parse_bool("reflect_llm_assist", raw["reflect_llm_assist"], errors)
    reflect_stale_after = _parse_int("reflect_stale_after_runs", raw["reflect_stale_after_runs"], errors, minimum=1)
    reflect_deprecate_after = _parse_int("reflect_deprecate_after_runs", raw["reflect_deprecate_after_runs"], errors, minimum=1)
    reflect_max_evidence = _parse_int("reflect_max_evidence", raw["reflect_max_evidence"], errors, minimum=1)
    reflect_max_suggestions = _parse_int("reflect_max_llm_suggestions", raw["reflect_max_llm_suggestions"], errors, minimum=1)
    reflect_on_missing = str(raw["reflect_on_missing_input"]).strip().lower()
    if reflect_on_missing not in {"paused", "done"}:
        errors.append(f"reflect_on_missing_input: expected one of ['done', 'paused'], got {raw['reflect_on_missing_input']!r}")

    if errors:
        raise ConfigError("; ".join(errors))

    return replace(
        defaults,
        base_url=base_url,
        model=model,
        api_key=api_key,
        thinking=thinking,
        reasoning_effort=effort,
        reasoning_budget_tokens=budget,
        timeout_s=float(timeout or 0.0),
        max_retries=max(0, int(max_retries or 0)),
        temperature=temperature,
        max_tokens=max_tokens,
        runs_dir=runs_dir,
        log_raw_llm=log_raw_llm,
        boot_max_clarify_rounds=int(boot_clarify_rounds if boot_clarify_rounds is not None else 3),
        boot_max_questions_per_turn=int(boot_questions if boot_questions is not None else 3),
        boot_max_modify_loops=int(boot_modify_loops if boot_modify_loops is not None else 5),
        boot_max_empty_retries=int(boot_empty_retries if boot_empty_retries is not None else 2),
        boot_intake_thinking=boot_intake_thinking,
        boot_intake_reasoning_effort=boot_intake_effort,
        boot_intake_budget_tokens=int(boot_intake_budget if boot_intake_budget is not None else 2048),
        max_input_tokens=int(max_input_tokens if max_input_tokens is not None else 12000),
        compact_ratio=float(compact_ratio if compact_ratio is not None else 0.80),
        briefing_max_tokens=int(briefing_max_tokens if briefing_max_tokens is not None else 1600),
        max_fetch_per_step=int(max_fetch_per_step if max_fetch_per_step is not None else 2),
        fetch_deadline_ms=int(fetch_deadline_ms if fetch_deadline_ms is not None else 2000),
        compact_max_steps_per_stretch=int(compact_max_steps if compact_max_steps is not None else 12),
        compact_max_briefing_tokens=int(compact_max_briefing_tokens if compact_max_briefing_tokens is not None else 1600),
        checkpoints_keep=int(checkpoints_keep if checkpoints_keep is not None else 5),
        reflect_enabled=reflect_enabled,
        reflect_llm_assist=reflect_llm_assist,
        reflect_stale_after_runs=int(reflect_stale_after if reflect_stale_after is not None else 20),
        reflect_deprecate_after_runs=int(reflect_deprecate_after if reflect_deprecate_after is not None else 10),
        reflect_max_evidence=int(reflect_max_evidence if reflect_max_evidence is not None else 10),
        reflect_max_llm_suggestions=int(reflect_max_suggestions if reflect_max_suggestions is not None else 5),
        reflect_on_missing_input=reflect_on_missing if reflect_on_missing in {"paused", "done"} else "paused",
    )
