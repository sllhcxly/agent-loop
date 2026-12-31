"""Think state: prompt assembly, DecisionCard parsing/validation and LLM calls."""

from __future__ import annotations

import copy
import json
import re
from dataclasses import asdict, dataclass, field
from typing import Any

from ..errors import AgentLoopError, LLMError
from ..llm.client import ChatMessage, LLMRequest, LLMResponse

THINK_MAX_ATTEMPTS = 3
THINK_REASONING_BUDGET = 4096
THINK_FINAL_REASONING_BUDGET = 8192
THINK_HARD_BUDGET_CAP = 16384
THINK_MAX_TOKENS = 1200
THINK_TEMPERATURE = 0.2
THINK_REASONING_EFFORT = "medium"
RATIONALE_MAX_CHARS = 200
HINT_MAX_CHARS = 300
MEMORY_POINTS_MAX = 5
MEMORY_POINT_MAX_CHARS = 120
MESSAGE_MAX_CHARS = 4000

ACTION_KINDS = {"tool", "reply", "final", "ask_user"}
CRITERION_TYPES = {"exit_code", "stdout_contains", "json_assert", "file_exists", "custom"}
JSON_OPS = {"eq", "ne", "in", "contains", "gt", "lt", "exists", "regex"}
FALLBACK_TYPES = {"retry_with_hint", "rollback", "think"}
NON_TOOL_DEFAULT_CRITERION = {"type": "custom", "name": "non_empty_output"}
NON_TOOL_DEFAULT_FALLBACK = {"type": "think"}


class ThinkOutputError(AgentLoopError):
    def __init__(self, errors: list[str], *, attempts: int = 0, last_text: str = "") -> None:
        self.errors = list(errors)
        self.attempts = attempts
        self.last_text = last_text
        summary = "; ".join(self.errors)[:500]
        super().__init__(f"think output invalid after {attempts} attempt(s): {summary}")


@dataclass
class DecisionCard:
    decision_id: str
    action: dict[str, Any]
    success_criterion: dict[str, Any]
    fallback: dict[str, Any]
    memory_points: list[str] = field(default_factory=list)
    rationale: str = ""
    final: bool = False

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    def __getitem__(self, key: str) -> Any:
        return getattr(self, key)


def _extract_json_object(text: str) -> str:
    if not isinstance(text, str) or not text.strip():
        raise ValueError("empty output")
    s = text.strip()
    leading = s
    if leading.startswith("```"):
        first_newline = leading.find("\n")
        if first_newline != -1:
            leading = leading[first_newline + 1 :]
        else:
            leading = leading.strip("`")
        trailing = leading.rstrip()
        if trailing.endswith("```"):
            leading = trailing[:-3]
    stripped = leading.lstrip()
    if stripped.startswith("["):
        raise ValueError("expected a JSON object, got array")
    start = leading.find("{")
    if start == -1:
        raise ValueError("no JSON object found")
    depth = 0
    in_string = False
    escaped = False
    end = -1
    for index in range(start, len(leading)):
        ch = leading[index]
        if in_string:
            if escaped:
                escaped = False
            elif ch == "\\":
                escaped = True
            elif ch == '"':
                in_string = False
            continue
        if ch == '"':
            in_string = True
        elif ch == "{":
            depth += 1
        elif ch == "}":
            depth -= 1
            if depth == 0:
                end = index
                break
    if end == -1:
        raise ValueError("unbalanced JSON object")
    rest = leading[end + 1 :].strip()
    if rest:
        if rest.startswith("```"):
            tail = rest[3:].strip()
            if tail:
                raise ValueError("trailing non-empty text after JSON object")
        else:
            raise ValueError("trailing non-empty text after JSON object")
    return leading[start : end + 1]


def parse_decision_card(text: str) -> dict[str, Any]:
    payload = _extract_json_object(text)
    try:
        data = json.loads(payload)
    except json.JSONDecodeError as exc:
        raise ValueError(f"invalid JSON: {exc}") from exc
    if not isinstance(data, dict):
        raise ValueError("expected JSON object")
    return data


def _tool_name_set(registry_or_names: Any) -> set[str] | None:
    if registry_or_names is None:
        return None
    names = getattr(registry_or_names, "names", None)
    if callable(names):
        return {str(item) for item in names()}
    if isinstance(registry_or_names, str):
        return {registry_or_names}
    try:
        return {str(item) for item in registry_or_names}
    except TypeError:
        return None


def _validate_criterion(criterion: Any, prefix: str) -> list[str]:
    errors: list[str] = []
    if not isinstance(criterion, dict):
        return [f"{prefix}: must be an object"]
    ctype = criterion.get("type")
    if ctype not in CRITERION_TYPES:
        errors.append(f"{prefix}.type: expected one of {sorted(CRITERION_TYPES)}, got {ctype!r}")
        return errors
    if ctype == "exit_code":
        if "in" in criterion:
            value = criterion.get("in")
            if not isinstance(value, list) or not value:
                errors.append(f"{prefix}.in: must be a non-empty list")
        elif "equals" in criterion:
            value = criterion.get("equals")
            if isinstance(value, bool) or not isinstance(value, int):
                errors.append(f"{prefix}.equals: must be an integer")
    elif ctype == "stdout_contains":
        text = criterion.get("text")
        if not isinstance(text, str) or text == "":
            errors.append(f"{prefix}.text: must be a non-empty string")
        if "case_sensitive" in criterion and not isinstance(criterion.get("case_sensitive"), bool):
            errors.append(f"{prefix}.case_sensitive: must be a boolean")
    elif ctype == "json_assert":
        path = criterion.get("path")
        if not isinstance(path, str) or not path.startswith("$"):
            errors.append(f"{prefix}.path: must be a string starting with '$'")
        op = criterion.get("op")
        if op not in JSON_OPS:
            errors.append(f"{prefix}.op: expected one of {sorted(JSON_OPS)}, got {op!r}")
        if op != "exists" and "value" not in criterion:
            errors.append(f"{prefix}.value: required for op={op!r}")
        if op == "in" and "value" in criterion and not isinstance(criterion.get("value"), list):
            errors.append(f"{prefix}.value: must be a list for op='in'")
        if op == "regex" and "value" in criterion and not isinstance(criterion.get("value"), str):
            errors.append(f"{prefix}.value: must be a string for op='regex'")
    elif ctype == "file_exists":
        path = criterion.get("path")
        if not isinstance(path, str) or not path:
            errors.append(f"{prefix}.path: must be a non-empty string")
        if "non_empty" in criterion and not isinstance(criterion.get("non_empty"), bool):
            errors.append(f"{prefix}.non_empty: must be a boolean")
        if "contains" in criterion and not isinstance(criterion.get("contains"), str):
            errors.append(f"{prefix}.contains: must be a string")
    elif ctype == "custom":
        name = criterion.get("name")
        if not isinstance(name, str) or not name:
            errors.append(f"{prefix}.name: must be a non-empty string")
        if "params" in criterion and not isinstance(criterion.get("params"), dict):
            errors.append(f"{prefix}.params: must be an object")
    return errors


def validate_decision_card(card: Any, registry_or_names: Any = None) -> list[str]:
    errors: list[str] = []
    if not isinstance(card, dict):
        return ["card: must be an object"]
    if "final" not in card:
        errors.append("final: required")
    elif not isinstance(card.get("final"), bool):
        errors.append("final: must be boolean")
    final_flag = card.get("final") if isinstance(card.get("final"), bool) else False

    action = card.get("action")
    kind = None
    if "action" not in card:
        errors.append("action: required")
    elif not isinstance(action, dict):
        errors.append("action: must be an object")
    else:
        kind = action.get("kind")
        if not isinstance(kind, str) or kind not in ACTION_KINDS:
            errors.append(f"action.kind: expected one of {sorted(ACTION_KINDS)}, got {kind!r}")
        elif kind == "tool":
            tool_name = action.get("tool")
            if not isinstance(tool_name, str) or not tool_name:
                errors.append("action.tool: required for kind=tool")
            else:
                names = _tool_name_set(registry_or_names)
                if names is not None and tool_name not in names:
                    errors.append(f"action.tool: unknown tool {tool_name!r}")
            arguments = action.get("arguments", {})
            if not isinstance(arguments, dict):
                errors.append("action.arguments: must be an object")
        else:
            arguments = action.get("arguments")
            if not isinstance(arguments, dict):
                errors.append("action.arguments: must be an object")
            else:
                field_name = "question" if kind == "ask_user" else "message"
                value = arguments.get(field_name)
                if not isinstance(value, str) or not value.strip():
                    errors.append(f"action.arguments.{field_name}: must be a non-empty string")
                elif len(value) > MESSAGE_MAX_CHARS:
                    errors.append(f"action.arguments.{field_name}: must be <= {MESSAGE_MAX_CHARS} characters")

    if final_flag and kind != "final":
        errors.append("final: true is only allowed with action.kind='final'")
    if kind == "final" and not final_flag:
        errors.append("final: false is not allowed with action.kind='final'")

    criterion = card.get("success_criterion")
    if kind == "tool" and "success_criterion" not in card:
        errors.append("success_criterion: required for kind=tool")
    elif "success_criterion" in card:
        errors.extend(_validate_criterion(criterion, "success_criterion"))

    fallback = card.get("fallback")
    if kind == "tool" and "fallback" not in card:
        errors.append("fallback: required for kind=tool")
    elif "fallback" in card:
        if not isinstance(fallback, dict):
            errors.append("fallback: must be an object")
        else:
            ftype = fallback.get("type")
            if ftype not in FALLBACK_TYPES:
                errors.append(f"fallback.type: expected one of {sorted(FALLBACK_TYPES)}, got {ftype!r}")
            hint = fallback.get("hint")
            if hint is not None and not isinstance(hint, str):
                errors.append("fallback.hint: must be a string")

    if "memory_points" in card:
        points = card.get("memory_points")
        if not isinstance(points, list) or not all(isinstance(item, str) for item in points):
            errors.append("memory_points: must be a list of strings")
    if "rationale" in card and not isinstance(card.get("rationale"), str):
        errors.append("rationale: must be a string")
    return errors


def normalize_decision_card(
    card: dict[str, Any],
    registry_or_names: Any = None,
    *,
    step: int = 0,
    seq: int = 1,
) -> DecisionCard:
    errors = validate_decision_card(card, registry_or_names)
    if errors:
        raise ValueError("; ".join(errors))
    action = copy.deepcopy(card["action"])
    if not isinstance(action.get("arguments"), dict):
        action["arguments"] = {}
    kind = action["kind"]
    if kind != "tool" and "success_criterion" not in card:
        criterion = copy.deepcopy(NON_TOOL_DEFAULT_CRITERION)
    else:
        criterion = copy.deepcopy(card.get("success_criterion", NON_TOOL_DEFAULT_CRITERION))
    if kind != "tool" and "fallback" not in card:
        fallback = copy.deepcopy(NON_TOOL_DEFAULT_FALLBACK)
    else:
        fallback = copy.deepcopy(card.get("fallback", NON_TOOL_DEFAULT_FALLBACK))
    if isinstance(fallback.get("hint"), str):
        fallback["hint"] = fallback["hint"][:HINT_MAX_CHARS]
    points_raw = card.get("memory_points") or []
    memory_points = [str(item)[:MEMORY_POINT_MAX_CHARS] for item in points_raw[:MEMORY_POINTS_MAX]]
    rationale = str(card.get("rationale", ""))[:RATIONALE_MAX_CHARS]
    return DecisionCard(
        decision_id=f"dec-{step:04d}-{seq:02d}",
        action=action,
        success_criterion=criterion,
        fallback=fallback,
        memory_points=memory_points,
        rationale=rationale,
        final=bool(card.get("final")),
    )


def _render_evidence(evidence: Any) -> str:
    if evidence is None:
        return ""
    if isinstance(evidence, str):
        return evidence
    data: Any = evidence
    to_dict = getattr(evidence, "to_dict", None)
    if callable(to_dict):
        data = to_dict()
    if isinstance(data, dict) and ("summary" in data or "pointers" in data):
        lines = []
        if data.get("query"):
            lines.append(f"query: {data.get('query')}")
        if data.get("summary"):
            lines.append(f"summary: {data.get('summary')}")
        pointers = data.get("pointers") or []
        if pointers:
            lines.append("pointers:")
            for item in pointers[:8]:
                if isinstance(item, dict):
                    lines.append(f"- {item.get('doc_id')} {item.get('path')} lines={item.get('lines')}")
        return "\n".join(lines)
    if isinstance(data, (dict, list)):
        return json.dumps(data, ensure_ascii=False)
    return str(data)


def _render_failure_hint(hint: Any) -> str:
    if hint is None:
        return ""
    if isinstance(hint, str):
        return hint
    to_dict = getattr(hint, "to_dict", None)
    data = to_dict() if callable(to_dict) else hint
    if not isinstance(data, dict):
        return str(data)
    lines = ["[FailureHint]"]
    for key in ("signature", "repeated_count", "attribution", "switch_route"):
        if key in data:
            lines.append(f"{key}: {data.get(key)}")
    if data.get("hint"):
        lines.append(f"hint: {data.get('hint')}")
    dead_ends = data.get("dead_ends") or []
    if dead_ends:
        lines.append("dead_ends:")
        for item in dead_ends[:5]:
            if isinstance(item, dict):
                lines.append(
                    f"- tool={item.get('tool')} digest={item.get('arguments_digest')} sig={item.get('failure_signature')}"
                )
            else:
                lines.append(f"- {item}")
    env_actions = data.get("env_changed_actions") or []
    if env_actions:
        lines.append("env_changed_actions:")
        for item in env_actions[:8]:
            if isinstance(item, dict):
                lines.append(
                    f"- tool={item.get('tool')} digest={item.get('arguments_digest')} status={item.get('status')}"
                )
            else:
                lines.append(f"- {item}")
    return "\n".join(lines)


def _tool_schemas(registry: Any, tools: Any, max_chars: int) -> list[dict[str, Any]]:
    source = registry if registry is not None else tools
    if source is None:
        return []
    schemas_fn = getattr(source, "schemas", None)
    if callable(schemas_fn):
        try:
            result = schemas_fn(max_chars=max_chars)
        except TypeError:
            result = schemas_fn()
        return list(result) if isinstance(result, list) else []
    if isinstance(source, list):
        items = []
        for item in source:
            if isinstance(item, dict):
                items.append(
                    {
                        "name": item.get("name", ""),
                        "description": str(item.get("description", ""))[:256],
                        "parameters": item.get("parameters", {}),
                    }
                )
        return items
    if isinstance(source, dict):
        return [
            {"name": name, "description": "", "parameters": params}
            for name, params in source.items()
        ]
    return []


def _clean_step(text: str) -> str:
    text = text.strip()
    if text.startswith("```") and text.endswith("```") and "\n" in text:
        text = text.split("\n", 1)[1][:-3].strip()
    return re.sub(r"^(ASK|FINAL|TOOL)\s*[:：]\s*", r"\1 ", text, flags=re.I)


def _parse_step(text: str) -> dict[str, Any]:
    """Keep natural language outside JSON. Never guess incomplete tool arguments."""
    parts = text.strip().split(maxsplit=1)
    if len(parts) == 2 and parts[0].upper() in ("ASK", "FINAL"):
        ask = parts[0].upper() == "ASK"
        action = {"kind": "ask_user" if ask else "final",
                  "arguments": {"question" if ask else "message": parts[1]}}
    elif parts and parts[0].upper() == "TOOL":
        fields = text.strip().split(maxsplit=2)
        if len(fields) != 3:
            raise ValueError("expected TOOL name {arguments}")
        action = {"kind": "tool", "tool": fields[1], "arguments": json.loads(fields[2])}
    elif text.lstrip().startswith("{"):
        # Also accept existing structured actions during a retry.
        action = parse_decision_card(text).get("action")
    else:
        raise ValueError("empty response" if not parts else "missing ASK, FINAL or TOOL prefix")
    kind = action.get("kind") if isinstance(action, dict) else None
    card = {"action": action, "final": kind == "final"}
    if kind == "tool":
        card["success_criterion"] = {"type": "custom", "name": "is_error_false"}
        card["fallback"] = {"type": "think"}
    return card


def build_think_prompt(
    briefing: str | None = None,
    step_context: str | None = None,
    *,
    evidence: Any = None,
    failure_hint: Any = None,
    registry: Any = None,
    tools: Any = None,
    extra_user: str = "",
    max_tool_chars: int = 6000,
    action_only: bool = False,
) -> list[ChatMessage]:
    prefix = (
        "你是 agent loop 的 Think 状态。根据 Briefing、步骤上下文、证据与失败提示，"
        "产出一张可执行的 DecisionCard。\n"
        "只输出一个 JSON 对象，不要输出思考原文、解释或 markdown 围栏。"
        "字符串值内部不要使用英文双引号，需要引用时用中文引号「」；不要在字符串里输出未转义的原始换行。\n"
        "字段：action{kind:tool|reply|final|ask_user, tool?, arguments?}, "
        "success_criterion{type:exit_code|stdout_contains|json_assert|file_exists|custom, ...}, "
        "fallback{type:retry_with_hint|rollback|think, hint?}, memory_points[], rationale, final(bool)。"
        "success_criterion、fallback、memory_points、rationale、final 必须与 action 同级放在顶层，不要放进 action 内部。\n"
        "约束：kind=tool 必须给已注册 tool、arguments 对象、success_criterion 与 fallback；"
        "final=true 仅允许 kind=final；reply/final 需 arguments.message，ask_user 需 arguments.question。\n"
        "success_criterion 优先用 exit_code|stdout_contains|json_assert|file_exists；"
        "custom 仅允许 non_empty_output|always_pass|is_error_false，不要自造 custom 名称。"
        "kind=final/reply/ask_user 时省略 success_criterion 与 fallback，不要自造判据。"
        "验收标准已满足时直接给出 final=true，不要重复验证。\n"
        "示例（工具）：{\"action\":{\"kind\":\"tool\",\"tool\":\"fs_write\",\"arguments\":{\"path\":\"note.txt\",\"content\":\"done\"}},"
        "\"success_criterion\":{\"type\":\"file_exists\",\"path\":\"note.txt\"},"
        "\"fallback\":{\"type\":\"retry_with_hint\",\"hint\":\"检查路径后重试\"},\"memory_points\":[],\"rationale\":\"写入文件\",\"final\":false}\n"
        "示例（终答）：{\"action\":{\"kind\":\"final\",\"arguments\":{\"message\":\"已完成\"}},"
        "\"memory_points\":[],\"rationale\":\"验收标准已满足\",\"final\":true}\n"
        "可用工具（紧凑 schema）："
    )
    if action_only:
        prefix = (
            "You are the retail action selector. Follow retail policy over the initial brief. "
            "Latest customer updates supersede old plans. Authenticate first. Redirect unrelated "
            "openers to retail with ASK. Confirm exact changes before writing. Changed terms require "
            "new confirmation. Check successful receipts and never repeat a completed operation. "
            "If a customer confirmed, run the actual write TOOL before replying. Never treat "
            "a confirmation as a successful operation. Before transfer, explain limits with ASK "
            "and offer supported alternatives unless the customer explicitly wants a human. "
            "After a return or cancellation, check for related requests with ASK once unless "
            "the customer already specified the complete scope. "
            "Choose ONE command. The separate writer handles customer messages.\n"
            "ASK (one word only) for missing information, clarification or confirmation.\n"
            "TOOL name {arguments} with complete JSON matching the schema.\n"
            "FINAL (one word only) when all requests are resolved with evidence.\nTools: "
        )
    budget = max(0, int(max_tool_chars) - len(prefix))
    schemas = _tool_schemas(registry, tools, budget)
    tools_json = json.dumps(schemas, ensure_ascii=False, separators=(",", ":"))
    if len(tools_json) > budget:
        tools_json = tools_json[:budget]
    system = prefix + tools_json
    sections: list[str] = []
    if briefing:
        sections.append(f"[Briefing]\n{briefing}")
    if step_context:
        sections.append(f"[步骤上下文]\n{step_context}")
    evidence_text = _render_evidence(evidence)
    if evidence_text:
        sections.append(f"[证据]\n{evidence_text}")
    hint_text = _render_failure_hint(failure_hint)
    if hint_text:
        sections.append(hint_text)
    if extra_user:
        sections.append(extra_user)
    if action_only:
        sections.append("Output exactly ASK, FINAL, or TOOL name {JSON}. No prose.")
    if not sections:
        sections.append("请给出下一步决策。")
    user = "\n\n".join(sections)
    return [ChatMessage(role="system", content=system), ChatMessage(role="user", content=user)]


def _emit(tracer: Any, event: str, *, step: int = 0, state_from: str | None = None, state_to: str | None = None, refs: list[str] | None = None, data: dict[str, Any] | None = None) -> None:
    if tracer is None:
        return
    emit = getattr(tracer, "emit", None)
    if not callable(emit):
        return
    try:
        emit(event, step=step, state_from=state_from, state_to=state_to, refs=refs or [], data=data)
    except Exception:
        pass


def _write_customer_message(llm, context, command, tracer, step):
    """Render only the selected message. A writer response can never dispatch a tool."""
    goal = ("Ask for the next missing detail or explicit confirmation. Explain pending changes "
            "and that nothing pending has been submitted. Ask them to wait for the result. "
            "Redirect off-topic openers to retail without answering them."
            if command == "ASK" else
            "Give a final answer covering all requests. Summarize completed operations, relevant "
            "amounts and next steps. Distinguish pending requests from completed refunds. "
            "End with a statement, never ask another question.")
    system = ("Write only customer-facing English prose, no analysis, action codes or tools. "
              "Questions must not claim a change was submitted. Do not promise refunds. " + goal +
              " Use actual receipts and latest customer instructions over the initial brief. "
              "Never invent results. Omit internal IDs and full addresses unless requested. Be concise.")
    for attempt in (1, 2):
        req = LLMRequest(messages=[ChatMessage(role="system", content=system), *context],
                         purpose="retail_message", thinking=False, temperature=0.1, max_tokens=1600)
        resp = llm.complete(req)
        if hasattr(tracer, "log_llm"):
            tracer.log_llm(step, req, resp, purpose=req.purpose, state="think", log_raw=False)
        text = (resp.text or "").strip()
        _emit(tracer, "retail.message", step=step, data={"command": command, "attempt": attempt,
              "chars": len(text), "finish": getattr(resp, "finish_reason", None)})
        if (0 < len(text) <= MESSAGE_MAX_CHARS and getattr(resp, "finish_reason", None) != "length"
                and not re.match(r"^(TOOL\b|[{`])", text, re.I) and "###STOP###" not in text):
            return re.sub(r"^(ASK|FINAL)\b[:：]?\s*", "", text).strip()
        system += " Reply in under 150 words using plain text only."
    raise ThinkOutputError(["invalid customer message"], attempts=2)


def run_think(
    llm: Any,
    *,
    registry: Any = None,
    tools: Any = None,
    briefing: str | None = None,
    step_context: str | None = None,
    evidence: Any = None,
    failure_hint: Any = None,
    step: int = 0,
    seq: int = 1,
    tracer: Any = None,
    messages: list[ChatMessage] | None = None,
    prompt: list[ChatMessage] | None = None,
    max_attempts: int = THINK_MAX_ATTEMPTS,
    thinking: bool = True,
    reasoning_effort: str = THINK_REASONING_EFFORT,
    budget_tokens: int = THINK_REASONING_BUDGET,
    final_budget_tokens: int = THINK_FINAL_REASONING_BUDGET,
    hard_budget_cap: int = THINK_HARD_BUDGET_CAP,
    temperature: float = THINK_TEMPERATURE,
    max_tokens: int = THINK_MAX_TOKENS,
    max_tool_chars: int = 6000,
    action_only: bool = False,
    allow_final: bool = True,
    follow_up: bool = False,
    receipts: str = "",
) -> DecisionCard:
    attempts_allowed = max(1, int(max_attempts))
    if messages is not None:
        base_messages = list(messages)
    elif prompt is not None:
        base_messages = list(prompt)
    else:
        base_messages = build_think_prompt(
            briefing,
            step_context,
            evidence=evidence,
            failure_hint=failure_hint,
            registry=registry,
            tools=tools,
            max_tool_chars=max_tool_chars,
            action_only=action_only,
        )
    current_messages = list(base_messages)
    last_errors: list[str] = []
    last_text = ""
    for attempt in range(1, attempts_allowed + 1):
        budget = final_budget_tokens if attempt >= 3 else budget_tokens
        budget = min(max(1, int(budget)), int(hard_budget_cap))
        req = LLMRequest(
            messages=list(current_messages),
            purpose="think",
            thinking=thinking,
            reasoning_effort=reasoning_effort,
            reasoning_budget_tokens=budget,
            temperature=temperature,
            max_tokens=max_tokens,
        )
        _emit(
            tracer,
            "think.request",
            step=step,
            state_from="think",
            state_to=None,
            data={"attempt": attempt, "message_count": len(current_messages), "budget_tokens": budget},
        )
        try:
            resp: LLMResponse = llm.complete(req)
        except LLMError as exc:
            log_error = getattr(tracer, "log_llm_error", None)
            if callable(log_error):
                try:
                    log_error(step, req, exc, purpose="think", state="think")
                except Exception:
                    pass
            raise
        refs: list[str] = []
        log_llm = getattr(tracer, "log_llm", None)
        if callable(log_llm):
            try:
                logged = log_llm(step, req, resp, purpose="think", state="think", log_raw=False)
            except TypeError:
                logged = log_llm(step, req, resp, purpose="think", state="think")
            if isinstance(logged, list):
                refs = [str(item) for item in logged]
        last_text = resp.text or ""
        if action_only:
            last_text = _clean_step(last_text)
            if last_text.upper() in ("ASK", "FINAL"):
                command = last_text.upper()
                if command == "FINAL" and receipts:
                    last_text = "FINAL " + receipts
                elif command == "ASK" or allow_final:
                    context = [ChatMessage(role="user", content=m.content.removesuffix(
                        "Output exactly ASK, FINAL, or TOOL name {JSON}. No prose."))
                        for m in base_messages if m.role == "user"]
                    last_text = command + " " + _write_customer_message(llm, context, command, tracer, step)
                else:
                    last_text = "FINAL blocked"
        parse_error: str | None = None
        raw: dict[str, Any] | None = None
        try:
            raw = _parse_step(last_text) if action_only else parse_decision_card(last_text)
            if action_only:
                from ..adapters.retail import unsafe_question
                action = raw.get("action")
                if isinstance(action, dict) and action.get("kind") in ("ask_user", "reply", "final"):
                    args = action.get("arguments")
                    if action["kind"] == "final" and receipts:
                        raw = _parse_step("FINAL " + receipts)
                    elif isinstance(args, dict) and unsafe_question(str(args.get("question") or args.get("message") or "")):
                        raise ValueError("Unverified execution claim. Use the required TOOL after confirmation or ASK a question.")
            if action_only and raw.get("final") and not allow_final:
                _emit(tracer, "retail.final_blocked", step=step)
                raw = _parse_step("ASK I can help with retail orders. What would you like help with? "
                                  "Please share your account email or your name and ZIP code for verification.")
            elif action_only and raw.get("final") and follow_up:
                # A lookup can be an intermediate answer. Offer one more turn before ending the session.
                args = raw["action"].get("arguments")
                answer = args.get("message") if isinstance(args, dict) else None
                if isinstance(answer, str) and answer.strip():
                    if not answer.rstrip().endswith(("?", "？")):
                        answer += "\nWould you like any further help with this?"
                    raw = _parse_step("ASK " + answer)
                    raw["rationale"] = "retail_follow_up"
                    _emit(tracer, "retail.follow_up", step=step)
        except ValueError as exc:
            parse_error = str(exc)
        if parse_error is not None:
            last_errors = [parse_error]
            repair = (
                f"上一次输出不是合法 JSON：{parse_error}。只输出一个 JSON 对象，不加围栏与解释。"
                "字符串值内部禁止未转义的英文双引号和原始换行，需要引用时用中文引号「」；必要时把长文本精简。"
                "success_criterion、fallback、memory_points、rationale、final 必须与 action 同级放在顶层，不要放进 action 内部。"
                "kind=tool 必须同时包含 action、success_criterion、fallback；kind=final 不要包含 success_criterion 与 fallback。"
            )
        else:
            errors = validate_decision_card(raw, registry or tools)
            if not errors:
                known_top = {
                    "decision_id",
                    "action",
                    "success_criterion",
                    "fallback",
                    "memory_points",
                    "rationale",
                    "final",
                }
                unknown_keys = sorted(key for key in raw if key not in known_top)
                if unknown_keys:
                    _emit(
                        tracer,
                        "think.warning",
                        step=step,
                        state_from="think",
                        data={"unknown_keys": [str(key)[:40] for key in unknown_keys[:10]]},
                    )
                card = normalize_decision_card(raw, registry or tools, step=step, seq=seq)
                _emit(
                    tracer,
                    "think.result",
                    step=step,
                    state_from="think",
                    state_to="action",
                    refs=refs,
                    data={
                        "decision_id": card.decision_id,
                        "kind": card.action.get("kind"),
                        "tool": card.action.get("tool"),
                        "attempts": attempt,
                        "final": card.final,
                        "rationale_chars": len(card.rationale),
                    },
                )
                return card
            last_errors = errors
            listed = "\n".join(f"- {item}" for item in errors)
            repair = (
                "上一次输出未通过校验：\n"
                f"{listed}\n"
                "请只输出修正后的一个 JSON 对象，不加围栏与解释。"
                "success_criterion、fallback、memory_points、rationale、final 必须与 action 同级放在顶层，不要放进 action 内部。"
                "kind=tool 必须同时包含 action、success_criterion、fallback；kind=final 不要包含 success_criterion 与 fallback。"
            )
        if action_only:
            _emit(tracer, "retail.invalid", step=step, data={"attempt": attempt,
                  "chars": len(last_text), "finish": getattr(resp, "finish_reason", None),
                  "stage": "parse" if parse_error else "validation"})
        if attempt < attempts_allowed:
            _emit(tracer, "think.retry", step=step, data={"attempt": attempt, "errors": last_errors})
            if action_only:
                repair = (f"Rejected: {last_errors}. Select one command only: ASK, FINAL or TOOL name "
                          "{JSON arguments}. Never write the actual customer message.")
                current_messages = list(base_messages) + [ChatMessage(role="user", content=repair)]
                continue
            current_messages.append(ChatMessage(role="assistant", content=last_text))
            current_messages.append(ChatMessage(role="user", content=repair))
    raise ThinkOutputError(last_errors, attempts=attempts_allowed, last_text=last_text)
