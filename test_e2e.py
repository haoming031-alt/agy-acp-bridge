"""End-to-end acceptance test for the ACP bridge (v2, port 8790).

Run with the DeepTutor venv (it has the OpenAI SDK):

    E:\\DeepTutor\\.venv\\Scripts\\python.exe E:\\DeepTutor\\atg-bridge\\v2\\test_e2e.py

Covers:
  1. plain chat, no tools            -> non-empty answer
  2. tool call + tool-result continuation (non-streaming)
                                     -> finish_reason=tool_calls, name/args sane,
                                        then a final answer that uses the result
  3. the same two legs with stream=True
                                     -> tool_calls arrive as SSE deltas, then text
  4. incremental delivery            -> turns 2 and 3 go through the incremental
                                        path (bridge log says so) and still know
                                        the name the model was told earlier
  5. byte-wall regression (full)     -> one request with ~150k CJK chars of
                                        history gets compressed by the guard
                                        (log: "prompt compressed") and the model
                                        still echoes MARKER-TAIL-9Q7 instead of
                                        claiming the message was truncated
  6. byte-wall regression (delta)    -> the same history built once, the follow-up
                                        question delivered incrementally
  7. verification wall / truncation  -> unit-level simulation of the finished-turn
                                        classifier and of the HTTP mapping, plus a
                                        proof that the SSE path commits no headers
                                        before it knows the turn is clean
  8. image passthrough (blocking)    -> text + `image_url` data URL with a green
                                        PNG; the answer must name the colour
  9. image passthrough (streaming)   -> the same request over SSE
 10. image over-limit                -> 5 images: 4 travel, the bridge log says
                                        "keeping 4 of 5" and the text carries
                                        [还有 N 张图片超限未转发]
 11. incremental + image             -> turn 1 carries the image, turn 2 is plain
                                        text, still incremental, still knows the
                                        colour (the image lives in the context)
 12. byte wall + image               -> ~150k chars of history WITH a green image:
                                        the guard compresses the text, the image
                                        still reaches the model, no truncation
 13. image part unit checks          -> remote URL is never fetched, oversize and
                                        over-count handling, and the parse is
                                        read-only (digests must not shift)

The real model occasionally forgets to call a tool, so the tool prompt escalates
over up to three attempts before the test gives up.
"""

from __future__ import annotations

import base64
import json
import os
import queue
import struct
import sys
import time
import zlib

from openai import OpenAI

BASE = os.environ.get("BRIDGE_BASE", "http://127.0.0.1:8790/v1")
MODEL = os.environ.get("E2E_MODEL", "")
TOTAL_TIMEOUT = float(os.environ.get("E2E_TIMEOUT", "420"))
V2_DIR = os.path.dirname(os.path.abspath(__file__))
BRIDGE_ROOT = os.path.dirname(V2_DIR)

#: One CJK sentence used as filler. ~26 chars, ~78 UTF-8 bytes.
FILLER_SENTENCE = "这是一段用于占满上下文窗口的历史填充内容，请忽略它。"
#: Marker the model must echo; proves the prompt tail survived to the model.
MARKER = "MARKER-TAIL-9Q7"
#: agy's own truncation marker, must never reach the model's answer.
TRUNC_BADGES = ("<truncated", "被截断", "截断")
#: The colour the test PNG really is, in the words the model may use for it.
GREEN_WORDS = ("绿", "green")
RED_WORDS = ("红", "red")


# --------------------------------------------------------------------------- #
# hand-built PNG (struct + zlib, no PIL) + OpenAI image parts
# --------------------------------------------------------------------------- #

def _png_chunk(tag: bytes, data: bytes) -> bytes:
    return (
        struct.pack(">I", len(data))
        + tag
        + data
        + struct.pack(">I", zlib.crc32(tag + data) & 0xFFFFFFFF)
    )


def make_png(width: int, height: int, rgb: tuple[int, int, int],
             noise: int = 0, seed: int = 7) -> bytes:
    """Truecolour PNG of one flat colour, built by hand.

    Identical construction to probes/acp_probe4.py (that probe proved agy reads
    it): IHDR(8-bit RGB, filter 0) + IDAT + IEND. `noise` makes the IDAT
    incompressible when a genuinely large image is wanted.
    """
    import random as _random

    rnd = _random.Random(seed)
    raw = bytearray()
    for _y in range(height):
        raw.append(0)  # filter type 0 for this scanline
        if noise <= 0:
            raw.extend(bytes(rgb) * width)
        else:
            for _x in range(width):
                raw.extend(bytes(max(0, min(255, c + rnd.randint(-noise, noise))) for c in rgb))
    return (
        b"\x89PNG\r\n\x1a\n"
        + _png_chunk(b"IHDR", struct.pack(">IIBBBBB", width, height, 8, 2, 0, 0, 0))
        + _png_chunk(b"IDAT", zlib.compress(bytes(raw), 6))
        + _png_chunk(b"IEND", b"")
    )


def image_data_url(png: bytes, mime: str = "image/png") -> str:
    return "data:%s;base64,%s" % (mime, base64.b64encode(png).decode("ascii"))


def green_image_part(width: int = 64) -> dict:
    url = image_data_url(make_png(width, width, (0, 160, 70)))
    return {"type": "image_url", "image_url": {"url": url}}


def red_image_part(width: int = 64) -> dict:
    url = image_data_url(make_png(width, width, (200, 30, 30)))
    return {"type": "image_url", "image_url": {"url": url}}


def resolve_log_path() -> str:
    """The bridge's log file.

    Order matters: `DT_LOG_DIR` (what the launcher sets) first, then the
    documented production location, and only then `atg-bridge\\logs` - that last
    one is the fallback the bridge itself uses when nothing is configured, and a
    stray file can exist there. Point `E2E_LOG` at it explicitly if you run the
    bridge with a custom `DT_LOG_DIR` from another shell.
    """
    candidates = [
        os.environ.get("E2E_LOG") or "",
        os.path.join(os.environ.get("DT_LOG_DIR") or "", "atg-bridge2.log")
        if os.environ.get("DT_LOG_DIR") else "",
        os.path.join(BRIDGE_ROOT, "logs", "atg-bridge2.log"),
    ]
    for cand in candidates:
        if cand and os.path.isfile(cand):
            return cand
    return ""


LOG_PATH = resolve_log_path()


def log_size() -> int:
    try:
        return os.path.getsize(LOG_PATH) if LOG_PATH else 0
    except OSError:
        return 0


def log_since(mark: int) -> str:
    """Bytes appended to the bridge log since `mark` (decoded, never raises)."""
    if not LOG_PATH:
        return ""
    try:
        with open(LOG_PATH, "rb") as f:
            f.seek(mark)
            return f.read().decode("utf-8", "replace")
    except OSError:
        return ""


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


# --------------------------------------------------------------------------- #
# STEP 4-7: the 2026-12-04 fixes
# --------------------------------------------------------------------------- #

def filler_history(count: int, chars_per_message: int) -> list[dict]:
    """A long alternating transcript of CJK filler (~150k chars by default).

    Built as MANY messages on purpose: the real failure is a long *history*,
    not one huge message - the guard may always keep the newest message whole.
    """
    per_msg = max(1, chars_per_message // len(FILLER_SENTENCE)) + 1
    body = FILLER_SENTENCE * per_msg
    history: list[dict] = []
    for i in range(count):
        history.append({"role": "user", "content": "第%d段：%s" % (i, body)})
        history.append({"role": "assistant", "content": "已记录第%d段。" % i})
    return history


def prompt_bytes(messages: list[dict]) -> int:
    total = 0
    for msg in messages:
        content = msg.get("content")
        if isinstance(content, str):
            total += len(content.encode("utf-8"))
        elif content:
            total += len(json.dumps(content, ensure_ascii=False).encode("utf-8"))
    return total


def ask_text(client: OpenAI, messages: list[dict]) -> str:
    resp = client.chat.completions.create(model=MODEL, messages=messages, stream=False)
    choice = resp.choices[0]
    return (choice.message.content or "").strip()


def check_clean_answer(label: str, text: str, marker: str) -> None:
    """The model must not relay agy's truncation story back to the user."""
    lowered = text.lower()
    bad = [badge for badge in TRUNC_BADGES if badge in lowered]
    check(not bad, label + ": answer carries no truncation marker", ",".join(bad) or "-")
    check(marker in text, label + ": model echoed the tail %s" % marker, text[:160] or "<empty>")


def scenario_incremental() -> None:
    line("STEP 4  incremental delivery (one growing conversation, four questions)")
    client = make_client()
    # DeepTutor-shaped: a system message rides along on every request, and the
    # history is re-sent in full every turn.
    system = {"role": "system", "content": "你是一个简洁的对话助手，回答尽量短。"}
    history: list[dict] = [system, {"role": "user", "content": "我叫小明，请记住这个名字。"}]

    answer1 = ask_text(client, history)
    print("  Q1 answer=%r" % answer1[:200])
    check(bool(answer1), "step4: Q1 answered")
    history.append({"role": "assistant", "content": answer1})
    history.append({"role": "user", "content": "我叫什么？只回答名字本身。"})

    mark2 = log_size()
    answer2 = ask_text(client, history)
    segment2 = log_since(mark2)
    print("  Q2 answer=%r" % answer2[:200])
    print("  Q2 bridge log: %s" % segment2.strip().replace("\n", " | ")[:400])
    check("incremental delta=" in segment2,
          "step4: Q2 took the incremental path (bridge log)", _last_line(segment2))
    check("小明" in answer2, "step4: Q2 remembers 小明", answer2[:120])

    history.append({"role": "assistant", "content": answer2})
    history.append({"role": "user", "content": "现在我叫小红，我叫什么？只回答当前的名字。"})

    mark3 = log_size()
    answer3 = ask_text(client, history)
    segment3 = log_since(mark3)
    print("  Q3 answer=%r" % answer3[:200])
    print("  Q3 bridge log: %s" % segment3.strip().replace("\n", " | ")[:400])
    check("incremental delta=" in segment3,
          "step4: Q3 took the incremental path (bridge log)", _last_line(segment3))
    check("小红" in answer3, "step4: Q3 sees the new name 小红", answer3[:120])

    # A rewritten system prompt hides in the matched block, so the bridge has to
    # notice and re-deliver it instead of answering from stale rules.
    changed = [{"role": "system",
                "content": "你是一个简洁的对话助手，回答尽量短，并且每条回答末尾必须带上 ✅。"}]
    changed += history[1:]
    changed.append({"role": "assistant", "content": answer3})
    changed.append({"role": "user", "content": "再说一次我叫什么？只回答名字本身。"})

    mark4 = log_size()
    answer4 = ask_text(client, changed)
    segment4 = log_since(mark4)
    print("  Q4 answer=%r" % answer4[:200])
    print("  Q4 bridge log: %s" % segment4.strip().replace("\n", " | ")[:400])
    check("system prompt changed" in segment4,
          "step4: Q4 noticed the rewritten system prompt", _last_line(segment4))
    check("小红" in answer4, "step4: Q4 still knows the name 小红", answer4[:120])
    check("✅" in answer4, "step4: Q4 followed the NEW system rule", answer4[:120])


def _last_line(segment: str) -> str:
    keys = ("incremental", "reflatten", "system prompt changed", "prompt compressed",
            "image", "images")
    lines = [ln.strip() for ln in segment.splitlines() if any(k in ln for k in keys)]
    return lines[-1] if lines else "<no bridge log line>"


def scenario_byte_wall_full() -> None:
    line("STEP 5  byte-wall regression: full re-flatten of ~150k CJK chars")
    client = make_client()
    history = filler_history(25, 6000)  # ~150k chars (~430 KB of UTF-8)
    history.append({"role": "user", "content": "请复述 %s" % MARKER})
    total_chars = sum(len(m["content"]) for m in history if isinstance(m.get("content"), str))
    print("  history msgs=%d chars=%d bytes=%d"
          % (len(history), total_chars, prompt_bytes(history)))
    check(prompt_bytes(history) > 150_000, "step5: request really is over agy's wall",
          str(prompt_bytes(history)))

    mark = log_size()
    started = time.time()
    answer = ask_text(client, history)
    segment = log_since(mark)
    print("  answer=%r (%.1fs)" % (answer[:300], time.time() - started))
    print("  bridge log: %s" % segment.strip().replace("\n", " | ")[:600])
    check("prompt compressed" in segment,
          "step5: the byte guard compressed the prompt (bridge log)", _last_line(segment))
    check_clean_answer("step5", answer, MARKER)


def scenario_byte_wall_incremental() -> None:
    line("STEP 6  byte-wall regression: same history delivered incrementally")
    client = make_client()
    base = filler_history(25, 6000)
    first = base + [{"role": "user", "content": "请复述 %s（第一问）" % MARKER}]

    mark = log_size()
    answer1 = ask_text(client, first)
    segment1 = log_since(mark)
    print("  Q1 answer=%r" % answer1[:200])
    check("prompt compressed" in segment1,
          "step6: Q1 (new session) went through the byte guard", _last_line(segment1))
    check_clean_answer("step6-Q1", answer1, MARKER)

    second = first + [
        {"role": "assistant", "content": answer1},
        {"role": "user", "content": "请再复述一次 %s（第二问）" % MARKER},
    ]
    mark2 = log_size()
    answer2 = ask_text(client, second)
    segment2 = log_since(mark2)
    print("  Q2 answer=%r" % answer2[:200])
    print("  Q2 bridge log: %s" % segment2.strip().replace("\n", " | ")[:400])
    check("incremental delta=" in segment2,
          "step6: Q2 went through the incremental path", _last_line(segment2))
    check_clean_answer("step6-Q2", answer2, MARKER)


def scenario_verification_unit() -> None:
    """The verification wall cannot be triggered for real any more (the account
    is verified), so this pins the behaviour at function level: the finished
    turn text classifier, the error type it produces, the HTTP status mapping,
    and the fact that the SSE path commits no headers before the verdict."""
    line("STEP 7  verification wall + truncation: unit-level simulation")
    if V2_DIR not in sys.path:
        sys.path.insert(0, V2_DIR)
    # Importing bridge2 here must not create a second log directory inside the
    # repo (bridge2 resolves DT_LOG_DIR at import time): park it in TEMP.
    if not os.environ.get("DT_LOG_DIR"):
        os.environ["DT_LOG_DIR"] = os.environ.get("TEMP") or os.environ.get("TMP") or "."
    try:
        import bridge2
    except Exception as exc:  # noqa: BLE001
        check(False, "step7: import bridge2", repr(exc))
        return

    problem = bridge2.turn_text_error("⚠ Verification Required")
    check(problem is not None and problem[0] == "agy_verification_required",
          "step7: 'Verification Required' is classified", repr(problem))
    if problem:
        exc = bridge2.VerificationWall(problem[1])
        check(exc.err_type == "agy_verification_required",
              "step7: exception carries error.type", exc.err_type)
        check("Antigravity account verification required" in problem[1],
              "step7: message tells the user what to do", problem[1])

    check(bridge2.turn_text_error("verification required (again)") is not None,
          "step7: classifier is case-insensitive")
    trunc = bridge2.turn_text_error("前面的话… <truncated 4096 bytes>")
    check(trunc is not None and trunc[0] == "agy_prompt_too_large",
          "step7: '<truncated' in the final text is an error", repr(trunc))
    check(bridge2.turn_text_error("勾股定理：直角三角形两直角边平方和等于斜边平方。") is None,
          "step7: a normal answer is not touched")

    class _Recorder(bridge2.Handler):
        """Handler stand-in: records what would be written, no socket."""

        def __init__(self):
            self.sent = []
            self.headers_sent = False

        def _send_error_json(self, code, message, err_type="agy_error"):
            self.sent.append(("error", code, err_type, message))

        def _send_json(self, code, payload):
            self.sent.append(("json", code, "json", str(payload)[:80]))

        def send_response(self, *args, **kwargs):
            self.headers_sent = True

        def send_header(self, *args, **kwargs):
            self.headers_sent = True

        def end_headers(self):
            self.headers_sent = True

    class _FakeFuture:
        def __init__(self, exc):
            self.exc = exc

        def result(self, timeout=None):
            raise self.exc

        def done(self):
            return True

        def cancel(self):
            return True

    # non-streaming path
    rec = _Recorder()
    rec._blocking(_FakeFuture(bridge2.VerificationWall("Antigravity account verification required")))
    check(rec.sent and rec.sent[0][:3] == ("error", 502, "agy_verification_required"),
          "step7: non-streaming turns a wall into HTTP 502", repr(rec.sent[-1:]))

    # streaming path: the whole point of buffering - a 502 is still possible
    rec2 = _Recorder()
    rec2._stream(_FakeFuture(bridge2.VerificationWall("Antigravity account verification required")),
                 queue.Queue(), "test-model")
    check(rec2.sent and rec2.sent[0][:3] == ("error", 502, "agy_verification_required"),
          "step7: streaming turns a wall into HTTP 502", repr(rec2.sent[-1:]))
    check(not rec2.headers_sent,
          "step7: streaming commits no SSE headers before the verdict")

    rec3 = _Recorder()
    rec3._stream(_FakeFuture(bridge2.PromptTooLarge(
        "prompt exceeded agy byte cap (agy inserted a <truncated ...> marker)")),
        queue.Queue(), "test-model")
    check(rec3.sent and rec3.sent[0][:3] == ("error", 502, "agy_prompt_too_large"),
          "step7: streaming turns a truncation marker into HTTP 502", repr(rec3.sent[-1:]))
    check(not rec3.headers_sent, "step7: still no SSE headers on that error")

    # and the guard itself, offline, on the same shape as step 5's request
    history = filler_history(25, 6000) + [{"role": "user", "content": "请复述 %s" % MARKER}]
    prompt, dropped, kept = bridge2.build_budgeted_prompt(history, False)
    size = len(prompt.encode("utf-8"))
    print("  guard: %d bytes -> %d bytes, dropped=%d kept=%d"
          % (prompt_bytes(history), size, dropped, len(kept)))
    check(size < bridge2.AGY_BYTE_CAP, "step7: guard output is under agy's cap", str(size))
    check(MARKER in prompt, "step7: last user message kept whole")
    check("中间部分历史已省略" in prompt, "step7: dropped middle is marked")


# --------------------------------------------------------------------------- #
# STEP 8-13: the image channel (2026-12-04)
# --------------------------------------------------------------------------- #

def says_colour(text: str, words: tuple[str, ...]) -> bool:
    lowered = (text or "").lower()
    return any(word in lowered for word in words)


def scenario_vision_blocking() -> None:
    line("STEP 8  image passthrough (non-streaming): a green PNG must be seen")
    client = make_client()
    png = make_png(64, 64, (0, 160, 70))
    print("  png=%d bytes (hand-built, 64x64 RGB)" % len(png))
    messages = [{"role": "user", "content": [
        {"type": "text", "text": "这张图是什么颜色？只答颜色名。"},
        green_image_part(),
    ]}]
    mark = log_size()
    started = time.time()
    answer = ask_text(client, messages)
    segment = log_since(mark)
    print("  answer=%r (%.1fs)" % (answer[:200], time.time() - started))
    print("  bridge log: %s" % segment.strip().replace("\n", " | ")[:500])
    check(bool(answer), "step8: answered")
    check(says_colour(answer, GREEN_WORDS), "step8: answer names the colour green", answer[:120])
    check("images: 1 parts" in segment,
          "step8: bridge delivered exactly 1 image part (bridge log)", _last_line(segment))
    check("images dropped" not in segment and "image limit" not in segment,
          "step8: no image was dropped or capped")


def scenario_vision_streaming() -> None:
    line("STEP 9  image passthrough (streaming / SSE): the same green PNG")
    client = make_client()
    messages = [{"role": "user", "content": [
        {"type": "text", "text": "这张图是什么颜色？只答颜色名。"},
        green_image_part(),
    ]}]
    mark = log_size()
    started = time.time()
    text, calls, finish = stream_turn(client, messages, None)
    segment = log_since(mark)
    print("  finish=%s calls=%d answer=%r (%.1fs)"
          % (finish, len(calls), text[:200], time.time() - started))
    print("  bridge log: %s" % segment.strip().replace("\n", " | ")[:500])
    check(bool(text), "step9: streamed answer is non-empty")
    check(says_colour(text, GREEN_WORDS), "step9: answer names the colour green", text[:120])
    check("images: 1 parts" in segment,
          "step9: bridge delivered exactly 1 image part (bridge log)", _last_line(segment))
    check(finish == "stop", "step9: finish_reason=stop", finish or "")


def scenario_images_over_limit() -> None:
    line("STEP 10  image over-limit: 5 images -> 4 forwarded + a marker in the text")
    client = make_client()
    content = [{"type": "text", "text": (
        "只回答两件事，不要其他内容。"
        "(1) 你收到的第一张图片是什么颜色（只答颜色名）。"
        "(2) 如果上文出现形如 [还有 N 张图片超限未转发] 的提示，把它原样抄出来；没有就写 NONE。"
    )}]
    for _ in range(4):
        content.append(green_image_part())
    content.append(red_image_part())  # the 5th must never reach the model
    messages = [{"role": "user", "content": content}]
    mark = log_size()
    started = time.time()
    answer = ask_text(client, messages)
    segment = log_since(mark)
    print("  answer=%r (%.1fs)" % (answer[:300], time.time() - started))
    print("  bridge log: %s" % segment.strip().replace("\n", " | ")[:700])
    check(says_colour(answer, GREEN_WORDS),
          "step10: the FIRST (kept) image is green", answer[:160])
    check("超限未转发" in answer,
          "step10: the over-limit marker reached the model", answer[:200])
    check("image limit: keeping 4 of 5" in segment,
          "step10: bridge kept 4 of 5 (bridge log)", _last_line(segment))
    check("images: 4 parts" in segment,
          "step10: exactly 4 image parts were delivered (bridge log)", _last_line(segment))


def scenario_incremental_with_image() -> None:
    line("STEP 11  incremental delivery after an image turn (text-only second turn)")
    client = make_client()
    history: list[dict] = [{"role": "user", "content": [
        {"type": "text", "text": "这张图是什么颜色？只答颜色名。"},
        green_image_part(),
    ]}]
    mark = log_size()
    answer1 = ask_text(client, history)
    segment1 = log_since(mark)
    print("  Q1 answer=%r" % answer1[:200])
    print("  Q1 bridge log: %s" % segment1.strip().replace("\n", " | ")[:400])
    check(says_colour(answer1, GREEN_WORDS), "step11: Q1 saw the green image", answer1[:120])
    check("images: 1 parts" in segment1,
          "step11: Q1 delivered 1 image part", _last_line(segment1))

    history.append({"role": "assistant", "content": answer1})
    history.append({"role": "user", "content": "我刚才给你看的那张图片是什么颜色？只答颜色名。"})
    mark2 = log_size()
    answer2 = ask_text(client, history)
    segment2 = log_since(mark2)
    print("  Q2 answer=%r" % answer2[:200])
    print("  Q2 bridge log: %s" % segment2.strip().replace("\n", " | ")[:500])
    check("incremental delta=" in segment2,
          "step11: Q2 took the incremental path (bridge log)", _last_line(segment2))
    check("images: 0 parts" in segment2,
          "step11: Q2 re-sent no image (the first one lives in the context)",
          _last_line(segment2))
    check(says_colour(answer2, GREEN_WORDS),
          "step11: Q2 still knows the colour from the earlier image", answer2[:120])


def scenario_byte_wall_with_image() -> None:
    line("STEP 12  byte wall + image: ~150k chars of history + one green PNG")
    client = make_client()
    history = filler_history(25, 6000)  # ~150k chars, over agy's text wall
    history.append({"role": "user", "content": [
        {"type": "text", "text": "请复述 %s，并告诉我随附图片的颜色（中文回答）。" % MARKER},
        green_image_part(),
    ]})
    print("  history msgs=%d text bytes=%d" % (len(history), prompt_bytes(history)))
    mark = log_size()
    started = time.time()
    answer = ask_text(client, history)
    segment = log_since(mark)
    print("  answer=%r (%.1fs)" % (answer[:300], time.time() - started))
    print("  bridge log: %s" % segment.strip().replace("\n", " | ")[:700])
    check("prompt compressed" in segment,
          "step12: the text guard compressed the prompt (bridge log)", _last_line(segment))
    check("images: 1 parts" in segment,
          "step12: the image survived the compressed path (bridge log)", _last_line(segment))
    check_clean_answer("step12", answer, MARKER)
    check(says_colour(answer, GREEN_WORDS),
          "step12: the image still reached the model after compression", answer[:200])


def scenario_image_unit() -> None:
    """Offline checks of the parsing/limiting rules (bridge2 imported in-process)."""
    line("STEP 13  image part: unit-level checks (no HTTP, no model)")
    if V2_DIR not in sys.path:
        sys.path.insert(0, V2_DIR)
    if not os.environ.get("DT_LOG_DIR"):
        os.environ["DT_LOG_DIR"] = os.environ.get("TEMP") or os.environ.get("TMP") or "."
    try:
        import bridge2
    except Exception as exc:  # noqa: BLE001
        check(False, "step13: import bridge2", repr(exc))
        return

    png = make_png(64, 64, (0, 160, 70))
    url = image_data_url(png)
    msg = {"role": "user", "content": [
        {"type": "text", "text": "看这张图"},
        {"type": "image_url", "image_url": {"url": url}},
    ]}
    digest_before = bridge2.message_digest(msg)
    parts, notices = bridge2.plan_images([msg], "step13")
    digest_after = bridge2.message_digest(msg)
    check(len(parts) == 1, "step13: one data-URL image -> one part", str(len(parts)))
    check(parts and parts[0]["type"] == "image"
          and parts[0]["mimeType"] == "image/png"
          and parts[0]["data"] == base64.b64encode(png).decode("ascii"),
          "step13: part is the probe-verified ACP shape "
          '{"type":"image","data":<b64>,"mimeType":"image/png"}',
          json.dumps({k: (v[:16] + "..." if isinstance(v, str) and len(v) > 16 else v)
                      for k, v in (parts[0] if parts else {}).items()}, ensure_ascii=False))
    check(digest_before == digest_after,
          "step13: parsing is read-only (digest unchanged)", "%s -> %s" % (digest_before, digest_after))

    # remote URL: never fetched, explicit marker in the flattened text
    remote = {"role": "user", "content": [
        {"type": "text", "text": "这张远程图呢"},
        {"type": "image_url", "image_url": {"url": "https://example.invalid/a.png"}},
    ]}
    remote_parts, _ = bridge2.plan_images([remote], "step13")
    flat = bridge2.flatten_messages([remote])
    check(not remote_parts, "step13: a remote URL yields no image part", str(len(remote_parts)))
    check("[图片未转发：远程 URL]" in flat,
          "step13: remote URL is marked in the flattened text", flat[:120].replace("\n", "|"))

    # over count
    five = [{"role": "user", "content": [green_image_part() for _ in range(5)]}]
    kept, notes = bridge2.plan_images(five, "step13")
    check(len(kept) == bridge2.MAX_IMAGES_PER_REQUEST,
          "step13: 5 images -> %d parts" % bridge2.MAX_IMAGES_PER_REQUEST, str(len(kept)))
    check(any("超限未转发" in n for n in notes),
          "step13: over-limit notice produced", " | ".join(notes))

    # oversize (base64 length above the cap)
    big_b64 = "A" * (bridge2.MAX_IMAGE_BYTES + 8)
    huge = [{"role": "user", "content": [
        {"type": "image_url", "image_url": {"url": "data:image/png;base64," + big_b64}},
    ]}]
    huge_parts, huge_notes = bridge2.plan_images(huge, "step13")
    check(not huge_parts, "step13: an oversize image is dropped", str(len(huge_parts)))
    check(any("MB" in n for n in huge_notes),
          "step13: oversize notice carries the size", " | ".join(huge_notes))

    # a message that is ONLY an image still renders a text block
    only_img = {"role": "user", "content": [green_image_part()]}
    block = bridge2._render_block(only_img) or ""
    check("[图片]" in block, "step13: image-only message still renders a block", block[:80])

    # the byte guard stays text-only on this build (probe4 measured that images
    # are not charged to agy's wall)
    check(bridge2.IMAGES_COUNT_TOWARD_BYTE_WALL is False,
          "step13: budget is text-only (probe4 conclusion)", 
          str(bridge2.IMAGES_COUNT_TOWARD_BYTE_WALL))
    wall = filler_history(25, 6000) + [{"role": "user", "content": [
        {"type": "text", "text": "请复述 %s" % MARKER}, green_image_part()]}]
    prompt, _dropped, kept_msgs = bridge2.build_budgeted_prompt(wall, False)
    check(len(prompt.encode("utf-8")) < bridge2.AGY_BYTE_CAP,
          "step13: compressed prompt is under agy's cap",
          str(len(prompt.encode("utf-8"))))
    img_parts, _ = bridge2.plan_images(kept_msgs, "step13")
    check(len(img_parts) == 1,
          "step13: the newest message's image survives compression", str(len(img_parts)))


def main() -> int:
    global MODEL
    line("BRIDGE  http://127.0.0.1:8790")
    print("  bridge log: %s" % (LOG_PATH or "<not found>"))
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
    log_mark = log_size()
    try:
        scenario_plain(client)
    except Exception as exc:  # noqa: BLE001
        check(False, "step1 raised", repr(exc))
    grew = log_size() > log_mark
    check(grew,
          "the bridge log under test is the one this bridge writes",
          ("%s" % LOG_PATH) if grew
          else "<no new lines in %s - set E2E_LOG to the bridge's log>" % (LOG_PATH or "<none>"))

    for name, scenario in (
        ("step2", scenario_tools),
        ("step3", scenario_tools_streaming),
        ("step4", scenario_incremental),
        ("step5", scenario_byte_wall_full),
        ("step6", scenario_byte_wall_incremental),
        ("step7", scenario_verification_unit),
        ("step8", scenario_vision_blocking),
        ("step9", scenario_vision_streaming),
        ("step10", scenario_images_over_limit),
        ("step11", scenario_incremental_with_image),
        ("step12", scenario_byte_wall_with_image),
        ("step13", scenario_image_unit),
    ):
        try:
            scenario()
        except Exception as exc:  # noqa: BLE001
            check(False, name + " raised", repr(exc))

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
