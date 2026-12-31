"""Single transcript ReAct baseline. Same registered tools and simulator, no state machine."""
import json
import time
from types import SimpleNamespace

from ..llm.client import ChatMessage, LLMRequest
from ..modules.think import _clean_step, _parse_step, validate_decision_card


def run_react(bridge, policy, registry, llm, store, steps, calls, wall, *, inventory=False):
    start = time.monotonic()
    system = (
        "You are a retail agent. Follow the policy. Reason about the transcript and observations, "
        "then output one action only. TOOL name {JSON arguments} calls a tool. ASK text sends a "
        "customer-facing question or intermediate answer and waits. FINAL text sends a final reply "
        "and ends the session only when all requests are resolved. Authenticate and obtain explicit "
        "confirmation before changes. Never claim success without a successful tool result. "
        "Use English. Do not include private reasoning or markdown fences.\nPolicy:\n" + policy +
        "\nTools:\n" + json.dumps(registry.schemas(max_chars=20000), ensure_ascii=False, separators=(",", ":")))
    if inventory:
        system = ("Inventory agent. Output one command only: TOOL name {JSON arguments}, ASK text or "
                  "FINAL text after completing all groups. No markdown. " + policy +
                  "\nTools: " + json.dumps(registry.schemas(max_chars=20000)))
    history = [ChatMessage("system", system), ChatMessage("user", bridge.initial_message)]
    for index in range(min(steps, calls)):
        if bridge.closed.is_set() or time.monotonic() - start >= wall:
            break
        resp = llm.complete(LLMRequest(list(history), purpose="react", thinking=True,
                                      reasoning_effort="medium", reasoning_budget_tokens=4096,
                                      temperature=0.2, max_tokens=8000))
        text = _clean_step(resp.text)
        history.append(ChatMessage("assistant", text))
        try:
            card = _parse_step(text)
            errors = validate_decision_card(card, registry)
            if errors:
                raise ValueError(str(errors))
        except ValueError as exc:
            history.append(ChatMessage("user", f"Invalid action: {exc}. Use TOOL name {{JSON}}, ASK text or FINAL text."))
            continue
        action = card["action"]
        args = action.get("arguments", {})
        kind = action["kind"]
        if kind == "final":
            store.write_json("state.json", {"current_state": "done", "step": index + 1,
                                           "task_source": store.read_json("l2/grader/source_meta.json")["task_source"]})
            bridge.send_final(args["message"])
            return SimpleNamespace(exit_code=0, reason="done", transitions=index + 1, stopped_at="done")
        if kind == "tool":
            result = bridge.call_tool(action["tool"], args)
            observation = ("Tool error: " if result.error else "Observation: ") + result.content
        else:
            observation = bridge.send_text(args.get("question") or args.get("message"), wait_user=True)
            if observation is None:
                break
        history.append(ChatMessage("user", observation))
    return SimpleNamespace(exit_code=2, reason="session closed or budget exceeded", stopped_at="paused")
