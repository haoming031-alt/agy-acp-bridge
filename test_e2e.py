"""End-to-end acceptance test for the ACP bridge (default port 8790).

Run with any Python that has the OpenAI SDK installed:

    python test_e2e.py            # bridge must already be listening
    BASE=http://127.0.0.1:8787/v1 python test_e2e.py

Covers:
  1. plain chat, no tools            -> non-empty answer
  2. tool call + tool-result continuation (non-streaming)
                                     -> finish_reason=tool_calls, name/args sane,
                                        then a final answer that uses the result
  3. the same two legs with stream=True
                                     -> tool_calls arrive as SSE deltas, then text

The real model occasionally forgets to call a tool, so the tool prompt escalates
over up to three attempts before the test gives up.
"""

from __future__ import annotations

import json
import os
import sys
import time

from openai import OpenAI

BASE = os.environ.get("BRIDGE_BASE", "http://127.0.0.1:8790/v1")
MODEL = os.environ.get("E2E_MODEL", "")
TOTAL_TIMEOUT = float(os.environ.get("E2E_TIMEOUT", "420"))

WEATHER_TOOL = {
    "type": "function",
    "function": {
        "name": "get_weather",
        "description": "查询某个城市当前的实时天气。用户询问天气时必须先调用这个工具，不要凭记忆回答。",
        "parameters": {
            "type": "object",
            "properties": {
                "city": {"type": "string", "description": "城市名称，例如：北京"},
            },
            "required": ["city"],
        },
    },
}

TOOL_PROMPTS = [
    "北京今天天气怎么样？请调用工具查。",
    "北京今天天气怎么样？必须先调用 get_weather 工具（参数 city=\"北京\"），拿到结果再回答，不要自己猜。",
    "Use the get_weather tool right now with city=\"北京\". 先调用工具，再说别的。",
]

FAILURES: list[str] = []


def line(title: str) -> None:
    print("\n" + "=" * 72)
    print(title)
    print("=" * 72)


def check(condition: bool, label: str, detail: str = "") -> bool:
    if condition:
        print("  [PASS] " + label + ((" -> " + detail) if detail else ""))
        return True
    print("  [FAIL] " + label + ((" -> " + detail) if detail else ""))
    FAILURES.append(label + ((" -> " + detail) if detail else ""))
    return False


def make_client() -> OpenAI:
    return OpenAI(base_url=BASE, api_key="local-agy", timeout=TOTAL_TIMEOUT)


# --------------------------------------------------------------------------- #
# helpers
# --------------------------------------------------------------------------- #

def tool_calls_from_message(message) -> list[dict]:
    """Normalize ChatCompletionMessage.tool_calls into plain OpenAI dicts."""
    out = []
    for call in message.tool_calls or []:
        out.append({
            "id": call.id,
            "type": "function",
            "function": {"name": call.function.name, "arguments": call.function.arguments},
        })
    return out


def call_name(call: dict) -> str:
    return str((call.get("function") or {}).get("name") or "")


def call_arguments(call: dict) -> str:
    return str((call.get("function") or {}).get("arguments") or "{}")


def stream_turn(client: OpenAI, messages: list[dict], tools: list[dict] | None):
    """Consume one streaming turn: returns (text, tool_calls, finish_reason)."""
    text_parts: list[str] = []
    calls: dict[int, dict] = {}
    finish = ""
    stream = client.chat.completions.create(
        model=MODEL,
        messages=messages,
        tools=tools or None,
        stream=True,
    )
    for event in stream:
        choice = event.choices[0] if event.choices else None
        if choice is None:
            continue
        if choice.finish_reason:
            finish = choice.finish_reason
        delta = choice.delta
        if delta is None:
            continue
        if delta.content:
            text_parts.append(delta.content)
        for tc in (delta.tool_calls or []):
            slot = calls.setdefault(tc.index, {"id": "", "name": "", "arguments": ""})
            if tc.id:
                slot["id"] = tc.id
            if tc.function and tc.function.name:
                slot["name"] = tc.function.name
            if tc.function and tc.function.arguments:
                slot["arguments"] += tc.function.arguments
    ordered = [
        {
            "id": calls[i]["id"] or ("call_stream_%d" % i),
            "type": "function",
            "function": {"name": calls[i]["name"], "arguments": calls[i]["arguments"] or "{}"},
        }
        for i in sorted(calls)
    ]
    return "".join(text_parts), ordered, finish


def blocking_turn(client: OpenAI, messages: list[dict], tools: list[dict] | None):
    """One non-streaming turn: returns (text, tool_calls, finish_reason)."""
    resp = client.chat.completions.create(
        model=MODEL,
        messages=messages,
        tools=tools or None,
        stream=False,
    )
    choice = resp.choices[0]
    return (choice.message.content or ""), tool_calls_from_message(choice.message), (choice.finish_reason or "")


def ask_with_tool(streaming: bool, label: str):
    """Ask the weather question until the model calls get_weather (max 3 tries)."""
    client = make_client()
    for attempt, prompt in enumerate(TOOL_PROMPTS, 1):
        messages = [{"role": "user", "content": prompt}]
        print("\n  attempt %d/%d: %s" % (attempt, len(TOOL_PROMPTS), prompt))
        started = time.time()
        if streaming:
            text, calls, finish = stream_turn(client, messages, [WEATHER_TOOL])
        else:
            text, calls, finish = blocking_turn(client, messages, [WEATHER_TOOL])
        print("  finish_reason=%s calls=%d text=%r (%.1fs)"
              % (finish, len(calls), text[:120], time.time() - started))
        if calls:
            print("  tool_calls=" + json.dumps(calls, ensure_ascii=False))
            check(finish == "tool_calls", label + ": finish_reason is tool_calls", finish)
            name = call_name(calls[0])
            check(name == "get_weather", label + ": tool name is get_weather", name)
            try:
                args = json.loads(call_arguments(calls[0]))
            except ValueError as exc:
                args = {}
                print("  arguments are not JSON: %r" % (exc,))
            check(isinstance(args, dict) and bool(str(args.get("city") or "").strip()),
                  label + ": arguments carry a city", json.dumps(args, ensure_ascii=False))
            return messages, text, calls
        check(False, label + ": model called the tool (attempt %d)" % attempt, finish or "no calls")
    return None, "", []


def continue_with_result(streaming: bool, label: str, messages: list[dict], text: str, calls: list[dict]):
    """Send the tool result back on the same ACP session."""
    assistant = {
        "role": "assistant",
        "content": text or None,
        "tool_calls": calls,
    }
    followup = messages + [
        assistant,
        {"role": "tool", "tool_call_id": calls[0]["id"], "name": call_name(calls[0]),
         "content": "晴，25 度，湿度 40%，西北风 3 级。"},
    ]
    client = make_client()
    started = time.time()
    if streaming:
        final_text, tail_calls, finish = stream_turn(client, followup, [WEATHER_TOOL])
    else:
        final_text, tail_calls, finish = blocking_turn(client, followup, [WEATHER_TOOL])
    print("\n  continuation finish_reason=%s calls=%d (%.1fs)" % (finish, len(tail_calls), time.time() - started))
    print("  continuation text=%r" % final_text[:400])
    ok = bool(final_text.strip()) and (("晴" in final_text) or ("25" in final_text))
    check(ok, label + ": final answer uses the tool result", final_text[:200] or "<empty>")
    return final_text


# --------------------------------------------------------------------------- #
# scenarios
# --------------------------------------------------------------------------- #

def scenario_plain(client: OpenAI) -> None:
    line("STEP 1  plain chat, no tools")
    started = time.time()
    resp = client.chat.completions.create(
        model=MODEL,
        messages=[{"role": "user", "content": "用一句中文回答：勾股定理是什么？"}],
        stream=False,
    )
    text = (resp.choices[0].message.content or "").strip()
    print("  finish_reason=%s chars=%d (%.1fs)"
          % (resp.choices[0].finish_reason, len(text), time.time() - started))
    print("  content=%r" % text[:300])
    check(bool(text), "step1: non-empty answer")
    check(resp.choices[0].finish_reason == "stop", "step1: finish_reason=stop",
          resp.choices[0].finish_reason or "")


def scenario_tools() -> None:
    line("STEP 2  tool call + continuation (non-streaming)")
    messages, text, calls = ask_with_tool(False, "step2")
    if not calls:
        print("  no tool call after all attempts; skipping continuation")
        return
    continue_with_result(False, "step2", messages, text, calls)


def scenario_tools_streaming() -> None:
    line("STEP 3  tool call + continuation (streaming / SSE)")
    messages, text, calls = ask_with_tool(True, "step3")
    if not calls:
        print("  no tool call after all attempts; skipping continuation")
        return
    continue_with_result(True, "step3", messages, text, calls)


def main() -> int:
    global MODEL
    line("BRIDGE  http://127.0.0.1:8790")
    client = make_client()
    try:
        models = [m.id for m in client.models.list().data]
        print("  /v1/models -> %d model(s): %s ..." % (len(models), ", ".join(models[:4])))
        if not MODEL:
            MODEL = models[0] if models else "gemini-4-neon-medium"
        print("  using model: %s" % MODEL)
    except Exception as exc:  # noqa: BLE001
        print("  [FAIL] cannot reach the bridge: %r" % (exc,))
        return 2

    started = time.time()
    try:
        scenario_plain(client)
    except Exception as exc:  # noqa: BLE001
        check(False, "step1 raised", repr(exc))
    try:
        scenario_tools()
    except Exception as exc:  # noqa: BLE001
        check(False, "step2 raised", repr(exc))
    try:
        scenario_tools_streaming()
    except Exception as exc:  # noqa: BLE001
        check(False, "step3 raised", repr(exc))

    line("SUMMARY  %.1fs" % (time.time() - started))
    if FAILURES:
        print("  %d check(s) failed:" % len(FAILURES))
        for item in FAILURES:
            print("   - " + item)
        return 1
    print("  all checks passed")
    return 0


if __name__ == "__main__":
    sys.exit(main())
