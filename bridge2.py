"""ACP-backed OpenAI-compatible bridge (v2) for the local Antigravity CLI.

Unlike v1 (`bridge.py`, headless `agy -p`, no tools) this drives `agy acp` over
newline-delimited JSON-RPC and lets the *client* inject MCP tools into the
session. That is what makes real function calling work: agy spawns our
`mcp_stub.py` as one of the session's MCP servers, the model calls the injected
tool like a native one, and the stub ends the turn with a sentinel. The caller
executes the tool and sends the result back as an OpenAI `role: "tool"` message,
which this bridge renders into the next `session/prompt`.

Endpoints (port 8790, deliberately not v1's 8787):

    GET  /v1/models            -> `agy models` (5 min cache)
    POST /v1/chat/completions  -> ACP turn; supports tools, stream=true/false

Wire facts taken verbatim from verified transcripts, not invented:
  * handshake: initialize(protocolVersion=1) -> session/new(cwd, mcpServers[],
    modelId) -> session/prompt(sessionId, prompt=[{type:text,text}])
  * updates: `agent_message_chunk` carries answer text; `tool_call` /
    `tool_call_update` carry {toolCallId, name: "mcp__<tool>", args}; the turn
    ends with the *response* to session/prompt (result.stopReason).
  * stderr is merged into stdout and carries non-JSON chatter -> skipped.

Wire facts added after the 2026-12-04 experiments (measured, not guessed):

  * agy hard-caps ONE `session/prompt` at about 170 KB of UTF-8 *bytes*. Past
    that it chops the prompt tail and inserts the literal marker
    `<truncated N bytes>`, so the model ends up telling the user "your message
    was truncated". The ladder that was actually measured: 40k chars fine;
    80k / 120k / 145k / 160k chars all truncated (CJK filler ~2.6 bytes/char).
  * When the Google account behind agy needs verification, agy does not fail
    the turn: it makes the model answer with text containing
    `Verification Required` (e.g. "⚠ Verification Required"). That text used to
    stream out as a normal answer, which is how one user got an account-wall
    reply rendered as "your message was truncated".
  * DeepTutor re-sends the WHOLE message list every turn and trims its own
    window, so two consecutive requests can carry the SAME message count with
    the head shifted (old messages dropped from the front). A "the prefix is
    identical" test therefore never matches; only tail-block matching works.

Three consequences, implemented below:

  A. incremental delivery (`AcpSession.delivered`) - every session remembers
     `(role, sha1(json(content))[:12])` for the messages already living in the
     ACP context. A non-continuation request first tries to find the last
     <= TAIL_BLOCK_MAX of those digests as a *contiguous block* anywhere in the
     new message list; on a hit no new session is created and only the messages
     after that block are flattened into a prompt. This is the real fix for the
     byte wall: a long conversation stops re-flattening itself.
  B. byte guard (`PROMPT_BYTE_LIMIT`) - a full re-flatten above 100 KB is
     compressed (system content + newest messages within ~90 KB, the dropped
     middle becomes one marker line, the last user message always kept whole),
     so the full path can never reach the wall either.
  C. explicit errors - `Verification Required` and `<truncated` in the FINAL
     turn text become HTTP 502 with a machine-readable `error.type` instead of
     a plausible-looking answer.

Image channel (measured 2026-12-04 by probes/acp_probe4.py, not guessed):

  * agy advertises `initialize.result.agentCapabilities.promptCapabilities =
    {"image": true, "audio": false, "embeddedContext": true}`.
  * The accepted image part is exactly ACP v1's reference shape:
        {"type": "image", "data": "<base64>", "mimeType": "image/png"}
    A 64x64 solid-green PNG sent this way is answered "绿色"; the same shape
    with a red PNG answers "红色", so the bytes really reach the model (a
    merely-schema-accepted-but-ignored part would not flip the answer).
  * Image base64 does NOT count toward the ~170 KB text wall: 50 KB of text +
    one 390 KB base64 image (a 300 KB PNG) arrived intact (tail marker echoed,
    no `<truncated`), while 283 KB of text *alone* came back truncated
    (`<truncated 98658 bytes>`). So the prompt budget stays text-only; the
    `IMAGES_COUNT_TOWARD_BYTE_WALL` switch flips it for a build that behaves
    differently, and then the oldest images are dropped first.
  * Only `data:` URLs can be forwarded. A remote `http(s)` image would have to
    be fetched by the bridge, which it deliberately does not do: the flattened
    text gets `[图片未转发：远程 URL]` instead.

Stdlib only. One long-lived asyncio loop owns the single ACP session; HTTP
threads submit coroutines into it and relay SSE for streaming requests.
"""

from __future__ import annotations

import asyncio
import concurrent.futures
import hashlib
import json
import os
import queue
import subprocess
import sys
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

V2_DIR = os.path.dirname(os.path.abspath(__file__))
BRIDGE_ROOT = os.path.dirname(V2_DIR)
AGY = os.path.join(os.environ.get("LOCALAPPDATA", ""), "agy", "bin", "agy.exe")
MCP_STUB = os.path.join(V2_DIR, "mcp_stub.py")
SESSIONS_DIR = os.environ.get("ATG_SESSIONS_DIR") or os.path.join(BRIDGE_ROOT, "sessions")
PORT = int(os.environ.get("ATG_BRIDGE_PORT", "8790"))
LOG_DIR = os.environ.get("DT_LOG_DIR") or os.path.join(BRIDGE_ROOT, "logs")
LOG_PATH = os.path.join(LOG_DIR, "atg-bridge2.log")
DEFAULT_MODEL = "gemini-4-neon-medium"
HANDSHAKE_TIMEOUT = 30.0
TURN_TIMEOUT = 420.0
# Streaming was whole-turn buffered so verification walls can be a real 502,
# but the caller's chunk-idle timeout (measured 90s on DeepTutor's OpenAI
# consumer) aborts and retries any longer turn. Stay silent for a grace
# window (fast failures keep their clean 502), then commit the SSE headers
# and keep the consumer alive with empty-delta heartbeat chunks.
HEARTBEAT_GRACE_SECONDS = 55.0
HEARTBEAT_INTERVAL_SECONDS = 20.0
FAILED_STOP_REASONS = frozenset({"refused", "refusal", "cancelled", "canceled"})
READ_CHUNK_BYTES = 65536
CALLS_FILE_SETTLE_SECONDS = 1.0

#: agy's measured hard cap for one session/prompt, in UTF-8 bytes. Crossing it
#: makes agy cut the tail and insert `<truncated N bytes>` into the prompt.
AGY_BYTE_CAP = 170_000
#: A full re-flatten above this many bytes is compressed before it is sent
#: (well below the cap so the "keep the last user message whole" rule still
#: has room to work).
PROMPT_BYTE_LIMIT = 100_000
#: Budget for the compressed prompt: system blocks + newest messages.
PROMPT_TARGET_BYTES = 90_000
#: Ceiling for what the system messages may eat of that budget.
SYSTEM_BUDGET_BYTES = 20_000
#: How many trailing `delivered` digests are tried as an incremental block.
TAIL_BLOCK_MAX = 6
#: Marker inserted where the middle of a compressed transcript was dropped.
DROPPED_MARKER = "（中间部分历史已省略：此前 %d 条消息）"

# -- images ----------------------------------------------------------------- #

#: How many image parts one `session/prompt` may carry (the rest get a marker).
MAX_IMAGES_PER_REQUEST = 4
#: Per-image ceiling, measured on the base64 payload (the string that actually
#: travels on the wire), so it is conservative by ~4/3 versus the decoded size.
MAX_IMAGE_BYTES = 4_000_000
#: Placeholder for a remote image URL: the bridge never fetches URLs.
REMOTE_IMAGE_NOTE = "[图片未转发：远程 URL]"
#: Placeholder left in the flattened text where a forwarded image sits.
IMAGE_SLOT_MARK = "[图片]"
#: Notice for an image that was rejected for its size.
TOO_BIG_NOTE = "[图片过大未转发：%.1f MB]"
#: Notice for images past MAX_IMAGES_PER_REQUEST.
OVER_LIMIT_NOTE = "[还有 %d 张图片超限未转发]"
#: Whether image base64 counts toward agy's ~170 KB text wall. Measured
#: 2026-12-04 (probes/acp_probe4.py): it does NOT - 50 KB text + 390 KB of
#: base64 arrived intact while 283 KB of text alone was truncated - so the
#: budget below stays text-only. Flip this to True for a build that charges
#: image bytes: the prompt budget then carries `len(base64)`, and the tail walk
#: drops the OLDEST messages (and with them their images) first.
IMAGES_COUNT_TOWARD_BYTE_WALL = False

#: Appended to a fresh-conversation prompt when the request carried tools.
TOOL_NOTE = (
    "工具说明：本会话已挂载你自己的原生工具（见工具列表，例如 get_weather）。"
    "判断需要用工具时，直接调用工具，不要编造结果；工具调用之后本轮会立即结束，"
    "工具的真实执行结果会在下一条消息里给出。如果不需要工具，就直接回答，不要调用任何工具。"
)

#: Appended to a tool-result continuation prompt.
CONTINUATION_NOTE = (
    "（以上是工具的真实执行结果，请据此继续回答用户的问题。"
    "不要用相同参数重复调用刚刚已经拿到结果的工具；"
    "若确实还需要别的工具可以继续调用，否则直接给出最终回答。）"
)

_log_lock = threading.Lock()


def log(msg: str) -> None:
    """v1-style file log: timestamp prefix, never raises, never blocks on errors."""
    try:
        os.makedirs(LOG_DIR, exist_ok=True)
        with _log_lock:
            with open(LOG_PATH, "a", encoding="utf-8") as f:
                f.write(time.strftime("%Y-%m-%d %H:%M:%S ") + msg + "\n")
    except OSError:
        pass


# --------------------------------------------------------------------------- #
# models
# --------------------------------------------------------------------------- #

_models_lock = threading.Lock()
_models_cache = {"at": 0.0, "ids": []}


def load_model_ids() -> list[str]:
    """`agy models` -> model ids, cached for 5 minutes (same shape as v1)."""
    with _models_lock:
        if time.time() - _models_cache["at"] < 300 and _models_cache["ids"]:
            return list(_models_cache["ids"])
    try:
        proc = subprocess.run([AGY, "models"], capture_output=True, timeout=90)
        ids = []
        text = proc.stdout.decode("utf-8", "replace") + "\n" + proc.stderr.decode("utf-8", "replace")
        for raw in text.splitlines():
            line = raw.strip()
            if not line or "\t" not in line:
                continue
            model_id = line.split("\t", 1)[0].strip()
            if model_id and not model_id.startswith("Fetching") and " " not in model_id:
                ids.append(model_id)
        if ids:
            with _models_lock:
                _models_cache["at"] = time.time()
                _models_cache["ids"] = ids
            return list(ids)
    except Exception as exc:  # noqa: BLE001
        log("models refresh failed: " + repr(exc))
    with _models_lock:
        return list(_models_cache["ids"])


def resolve_model(model: str) -> str:
    known = load_model_ids()
    if model:
        if not known or model in known:
            return model
        stripped = model.split("/", 1)[-1]
        if stripped in known:
            return stripped
        log("unknown model %r -> %s" % (model, DEFAULT_MODEL))
    return DEFAULT_MODEL


# --------------------------------------------------------------------------- #
# python used for the injected MCP server
# --------------------------------------------------------------------------- #

def resolve_python() -> str:
    candidates = [
        os.environ.get("DT_PYTHON") or "",
        sys.executable or "",
    ]
    for cand in candidates:
        if not cand or not os.path.isfile(cand):
            continue
        if os.path.basename(cand).lower().startswith("pythonw"):
            continue  # pythonw has no usable stdout for stdio MCP
        return cand
    return sys.executable or "python"


PYTHON_EXE = resolve_python()


def mcp_env(session_dir: str) -> dict:
    """Env for the injected MCP server; keeps the vars Windows needs to start."""
    env = {}
    for key in (
        "SYSTEMROOT", "WINDIR", "PATH", "TEMP", "TMP", "USERPROFILE", "APPDATA",
        "LOCALAPPDATA", "PROGRAMDATA", "COMSPEC", "PATHEXT", "HOMEDRIVE",
        "HOMEPATH", "NUMBER_OF_PROCESSORS", "PROCESSOR_ARCHITECTURE",
    ):
        value = os.environ.get(key)
        if value:
            env[key] = value
    env.update({
        "DT_TOOLS_FILE": os.path.join(session_dir, "tools.json"),
        "DT_CALLS_FILE": os.path.join(session_dir, "tool_calls.jsonl"),
        "DT_SESSION_DIR": session_dir,
        "PYTHONIOENCODING": "utf-8",
        "PYTHONUTF8": "1",
        "PYTHONUNBUFFERED": "1",
    })
    return env


# --------------------------------------------------------------------------- #
# prompt rendering
# --------------------------------------------------------------------------- #

def _content_text(value) -> str:
    """Plain text of an OpenAI content field (str, or list of {type:text,text})."""
    if isinstance(value, str):
        return value
    if isinstance(value, list):
        parts = []
        for entry in value:
            if isinstance(entry, str):
                parts.append(entry)
                continue
            if not isinstance(entry, dict):
                continue
            if entry.get("type") == "text" or "text" in entry:
                text = entry.get("text")
                if isinstance(text, str):
                    parts.append(text)
        return "\n".join(p for p in parts if p)
    if isinstance(value, dict):
        text = value.get("text")
        return text if isinstance(text, str) else ""
    return ""


#: Tail instruction appended to every flattened transcript.
TAIL_NOTE = "（请直接回答最后一个用户消息；上面的对话历史仅供参考。）"


def parse_data_url(url: str) -> tuple[str, str] | None:
    """`data:image/png;base64,AAAA` -> `("image/png", "AAAA")`, else None.

    Only base64 data URLs are image payloads here. `data:` without `;base64`
    (percent-encoded inline text) is not an image we can forward, and a
    http(s) URL is never fetched - see `REMOTE_IMAGE_NOTE`.
    """
    if not isinstance(url, str):
        return None
    head, sep, payload = url.partition(",")
    if not sep or not head.startswith("data:"):
        return None
    meta = head[len("data:"):]
    fields = [f.strip() for f in meta.split(";") if f.strip()]
    if not fields or "base64" not in [f.lower() for f in fields]:
        return None
    mime = fields[0].lower() if "/" in fields[0] else "image/png"
    if not mime.startswith("image/"):
        return None
    payload = payload.strip()
    if not payload:
        return None
    return mime, payload


def _image_field(value) -> list[tuple[str, str, str]]:
    """Images referenced by one OpenAI content field, in order.

    Returns `(kind, payload, mimeType)` tuples where kind is `data` (payload is
    the base64) or `remote` (payload is the URL). Purely read-only: the message
    object is never modified, because `message_digest()` hashes `json(content)`
    and the incremental path matches those digests exactly.
    """
    found: list[tuple[str, str, str]] = []
    if not isinstance(value, list):
        return found
    for entry in value:
        if not isinstance(entry, dict):
            continue
        kind = str(entry.get("type") or "")
        url = ""
        if kind in ("image_url", "input_image"):
            image = entry.get("image_url")
            if isinstance(image, dict):
                url = str(image.get("url") or "")
            elif isinstance(image, str):
                url = image
        elif kind == "image":
            # Already ACP-shaped ({"type":"image","data":...,"mimeType":...}) or
            # an Anthropic-shaped source: accept both, they cost nothing.
            data = entry.get("data")
            if isinstance(data, str):
                url = "data:%s;base64,%s" % (
                    str(entry.get("mimeType") or entry.get("mime_type") or "image/png"),
                    data,
                )
            else:
                source = entry.get("source")
                if isinstance(source, dict) and isinstance(source.get("data"), str):
                    url = "data:%s;base64,%s" % (
                        str(source.get("media_type") or "image/png"), source["data"]
                    )
        if not url:
            continue
        if url.startswith(("http://", "https://", "//")):
            found.append(("remote", url, ""))
            continue
        parsed = parse_data_url(url)
        if parsed is None:
            continue
        found.append(("data", parsed[1], parsed[0]))
    return found


def _image_markers(value) -> list[str]:
    """Text stand-ins for the images of one content field (order preserved).

    A forwarded image becomes `[图片]` so the flattened transcript still shows
    where it sat, and a remote URL becomes the explicit "not forwarded" line.
    """
    marks = []
    for kind, _payload, _mime in _image_field(value):
        marks.append(REMOTE_IMAGE_NOTE if kind == "remote" else IMAGE_SLOT_MARK)
    return marks


def count_images(messages: list[dict]) -> int:
    """How many image parts a request carries (used for the chat log line)."""
    total = 0
    for msg in messages:
        if isinstance(msg, dict):
            total += len(_image_field(msg.get("content")))
    return total


def plan_images(messages: list[dict], where: str) -> tuple[list[dict], list[str]]:
    """ACP image parts to attach for these messages, plus text notices.

    Rules (each one is logged, because a silently dropped image is exactly the
    bug this channel exists to fix):
      * data URL only - a remote URL yields `[图片未转发：远程 URL]` in the text;
      * more than MAX_IMAGE_BYTES (base64 length) -> the image is dropped and
        `[图片过大未转发：X MB]` goes into the text;
      * more than MAX_IMAGES_PER_REQUEST -> the first ones travel and
        `[还有 N 张图片超限未转发]` goes into the text.
    """
    parts: list[dict] = []
    notices: list[str] = []
    remote = 0
    rejected = 0
    for msg in messages:
        if not isinstance(msg, dict):
            continue
        for kind, payload, mime in _image_field(msg.get("content")):
            if kind == "remote":
                remote += 1
                continue
            size = len(payload)
            if size > MAX_IMAGE_BYTES:
                rejected += 1
                notice = TOO_BIG_NOTE % (size / 1_000_000.0)
                notices.append(notice)
                log("%s image dropped (%.1f MB > %.1f MB cap): %s"
                    % (where, size / 1_000_000.0, MAX_IMAGE_BYTES / 1_000_000.0, notice))
                continue
            parts.append({"type": "image", "data": payload, "mimeType": mime})
    over = max(0, len(parts) - MAX_IMAGES_PER_REQUEST)
    if over:
        dropped = parts[MAX_IMAGES_PER_REQUEST:]
        parts = parts[:MAX_IMAGES_PER_REQUEST]
        notices.append(OVER_LIMIT_NOTE % over)
        log("%s image limit: keeping %d of %d, dropped %d (%d b64 bytes each on average)"
            % (where, MAX_IMAGES_PER_REQUEST, MAX_IMAGES_PER_REQUEST + over, over,
               (sum(len(p["data"]) for p in dropped) // len(dropped)) if dropped else 0))
    if remote:
        log("%s %d remote image URL(s) not fetched -> %s" % (where, remote, REMOTE_IMAGE_NOTE))
    if rejected or over:
        log("%s image notices: %s" % (where, " | ".join(notices)))
    return parts, notices


def with_image_notices(text: str, notices: list[str]) -> str:
    """Append the image notices the model must read (no-op when there are none)."""
    if not notices:
        return text
    return text + "\n\n" + "\n".join(notices)


def _render_block(msg: dict) -> str | None:
    """One `[role] text` block, or None when the message carries no text.

    Image stand-ins (`[图片]` / `[图片未转发：远程 URL]`) are appended to the
    text, so a user message that is *only* an image still renders a block - the
    model then knows an image sat there, which is what makes the attached image
    part make sense in the transcript.
    """
    role = str(msg.get("role") or "user")
    if role == "tool":
        return None  # tool results travel on the continuation path only
    content = _content_text(msg.get("content")).strip()
    marks = _image_markers(msg.get("content"))
    if marks:
        content = "\n".join([content] + marks) if content else "\n".join(marks)
    if not content:
        return None
    if role == "system":
        return "[系统指令] " + content
    if role == "assistant":
        return "[助手] " + content
    return "[用户] " + content


def flatten_messages(messages: list[dict]) -> str:
    """v1-style transcript flatten: labelled blocks, history is context only."""
    parts = []
    for msg in messages:
        if not isinstance(msg, dict):
            continue
        block = _render_block(msg)
        if block:
            parts.append(block)
    parts.append(TAIL_NOTE)
    return "\n\n".join(parts)


def build_new_prompt(messages: list[dict], has_tools: bool) -> str:
    prompt = flatten_messages(messages)
    if has_tools:
        prompt += "\n\n" + TOOL_NOTE
    return prompt


def _trim_head(head: list[tuple], budget: int) -> list[tuple]:
    """Keep every system block but shrink them proportionally under `budget`."""
    share = max(200, budget // max(1, len(head)))
    trimmed = []
    for idx, role, block, nbytes in head:
        if nbytes <= share:
            trimmed.append((idx, role, block, nbytes))
            continue
        # Cut on the *character* side of the byte budget so the result stays
        # valid UTF-8; the marker tells the model something was removed.
        cut = share // 3
        short = block[:cut] + "\n…（系统消息过长，其余部分已省略）"
        trimmed.append((idx, role, short, len(short.encode("utf-8"))))
    return trimmed


def build_budgeted_prompt(
    messages: list[dict], has_tools: bool, budget: int = PROMPT_TARGET_BYTES
) -> tuple[str, int, list[dict]]:
    """Last-resort flatten that always fits: head system + newest messages.

    Returns `(prompt, dropped_message_count, kept_messages)`; `kept_messages`
    is exactly what entered the ACP context, so it is also what must go into
    `AcpSession.delivered`.

    Rules (they are what makes the result *correct*, not merely small):
      * system blocks keep their content (they carry the operator's rules);
      * the newest messages win, walked in from the tail;
      * the last user message is always kept whole - truncating the question
        is exactly the bug this function exists to prevent;
      * whatever was dropped in the middle becomes one marker line, so the
        model knows it is reading a window rather than the whole story;
      * images of a KEPT message still travel (their base64 is not charged to
        the budget, per the probe); images of a dropped message go with it. If
        `IMAGES_COUNT_TOWARD_BYTE_WALL` is flipped, each message's weight also
        carries its image base64, and the tail walk therefore drops the OLDEST
        images first - the newest ones survive.
    """
    notes = [TAIL_NOTE]
    if has_tools:
        notes.insert(0, TOOL_NOTE)
    note_text = "\n\n".join(notes)
    reserve = len(note_text.encode("utf-8")) + 240  # marker line + separators

    items: list[tuple[int, str, str, int]] = []
    for idx, msg in enumerate(messages):
        if not isinstance(msg, dict):
            continue
        block = _render_block(msg)
        if not block:
            continue
        weight = len(block.encode("utf-8"))
        if IMAGES_COUNT_TOWARD_BYTE_WALL:
            weight += sum(
                len(payload) for kind, payload, _mime in _image_field(msg.get("content"))
                if kind == "data"
            )
        items.append((idx, str(msg.get("role") or "user"), block, weight))

    head = [it for it in items if it[1] == "system"]
    rest = [it for it in items if it[1] != "system"]
    if sum(it[3] for it in head) > SYSTEM_BUDGET_BYTES:
        head = _trim_head(head, SYSTEM_BUDGET_BYTES)
    used = sum(it[3] for it in head) + reserve

    last_user = max((i for i, it in enumerate(rest) if it[1] == "user"), default=len(rest) - 1)
    window: list[tuple[int, str, str, int]] = []
    for i in range(len(rest) - 1, -1, -1):
        it = rest[i]
        if i >= last_user or used + it[3] <= budget:
            window.append(it)
            used += it[3]
        else:
            break
    window.reverse()

    kept_idx = {it[0] for it in head} | {it[0] for it in window}
    dropped = len(messages) - len(kept_idx)
    pieces = [it[2] for it in head]
    if dropped:
        pieces.append(DROPPED_MARKER % dropped)
    pieces.extend(it[2] for it in window)
    pieces.append(note_text)
    kept_messages = [messages[i] for i in sorted(kept_idx) if isinstance(messages[i], dict)]
    return "\n\n".join(pieces), dropped, kept_messages


def build_continuation_prompt(messages: list[dict], name_for) -> str:
    """Render the trailing run of role=tool messages as tool-result blocks."""
    trailing = []
    for msg in reversed(messages):
        if isinstance(msg, dict) and str(msg.get("role") or "") == "tool":
            trailing.append(msg)
        else:
            break
    trailing.reverse()
    parts = []
    for msg in trailing:
        call_id = str(msg.get("tool_call_id") or "")
        name = name_for(call_id) or str(msg.get("name") or "") or "tool"
        body = _content_text(msg.get("content")).strip() or "(empty result)"
        parts.append("【工具结果：%s】\n%s" % (name, body))
    if not parts:
        parts.append("（上一轮没有任何工具结果。）")
    parts.append(CONTINUATION_NOTE)
    return "\n\n".join(parts)


# --------------------------------------------------------------------------- #
# ACP client
# --------------------------------------------------------------------------- #

class BridgeError(Exception):
    """Anything that must surface to the client as HTTP 502."""

    err_type = "agy_error"


class NoActiveSession(BridgeError):
    """A tool continuation arrived with no ACP session to continue (HTTP 400)."""


class VerificationWall(BridgeError):
    """agy asked for Google-account verification instead of answering."""

    err_type = "agy_verification_required"


class PromptTooLarge(BridgeError):
    """The prompt (or the model's own answer) blew agy's byte cap."""

    err_type = "agy_prompt_too_large"


def turn_text_error(text: str) -> tuple[str, str] | None:
    """Classify a finished turn's final text; None means it is a real answer.

    Both shapes below must become a hard HTTP error, never a normal answer:
    the user cannot tell a verification wall or a truncated prompt from the
    model's own words, and the measured failure was exactly that - the model
    answering "your message was truncated" to an account-verification wall.
    """
    lowered = (text or "").lower()
    if "verification required" in lowered:
        return (
            "agy_verification_required",
            "Antigravity account verification required - open the agy CLI and "
            "complete the verification in the browser",
        )
    if "<truncated" in lowered:
        return (
            "agy_prompt_too_large",
            "prompt exceeded agy byte cap (agy inserted a <truncated ...> marker)",
        )
    return None


# --------------------------------------------------------------------------- #
# incremental delivery: message digests + tail-block matching
# --------------------------------------------------------------------------- #

def message_digest(msg: dict) -> tuple[str, str]:
    """`(role, sha1(json(content))[:12])` for one OpenAI message.

    `tool_calls` is folded into the hashed payload as well: an assistant
    message that only carries tool calls has `content == None`, so a
    content-only digest would hash every such message to the same value and
    make a tail-block match ambiguous.
    """
    role = str(msg.get("role") or "user")
    payload: dict = {"content": msg.get("content")}
    calls = msg.get("tool_calls")
    if calls:
        payload["tool_calls"] = calls
    try:
        raw = json.dumps(payload, ensure_ascii=False, sort_keys=True, default=str)
    except (TypeError, ValueError):
        raw = repr(payload)
    return (role, hashlib.sha1(raw.encode("utf-8", "replace")).hexdigest()[:12])


def digest_messages(messages: list[dict]) -> list[tuple[str, str]]:
    """Digests for a list, keeping positions aligned with `messages`."""
    return [
        message_digest(m) if isinstance(m, dict) else ("?", "?") for m in messages
    ]


def _find_block_last(haystack: list[tuple[str, str]], block: list[tuple[str, str]]) -> int | None:
    """Index of the LAST occurrence of `block` as a contiguous run, or None."""
    k = len(block)
    if k == 0 or k > len(haystack):
        return None
    for start in range(len(haystack) - k, -1, -1):
        if haystack[start:start + k] == block:
            return start
    return None


def _trailing_tool_run(messages: list[dict]) -> list[dict]:
    """The trailing `assistant(tool_calls)` + `tool` run of a continuation."""
    run: list[dict] = []
    for msg in reversed(messages):
        if not isinstance(msg, dict):
            break
        role = str(msg.get("role") or "")
        if role == "tool" or (role == "assistant" and msg.get("tool_calls")):
            run.append(msg)
            continue
        break
    run.reverse()
    return run


def _tool_signature(tools: list[dict]) -> tuple[str, ...]:
    """Sorted tool names; incremental reuse is only safe when they match."""
    names = []
    for item in tools or []:
        if not isinstance(item, dict):
            continue
        fn = item.get("function")
        name = ""
        if isinstance(fn, dict):
            name = str(fn.get("name") or "")
        if not name:
            name = str(item.get("name") or "")
        names.append(name)
    return tuple(sorted(names))


def _is_response(frame: dict, request_id: int) -> bool:
    return "method" not in frame and type(frame.get("id")) is int and frame["id"] == request_id


def _rpc_error_text(frame: dict) -> str:
    error = frame.get("error")
    if isinstance(error, dict):
        message = error.get("message")
        if isinstance(message, str) and message:
            return message
        return json.dumps(error, ensure_ascii=False)
    return "JSON-RPC error"


async def _pump_frames(stream, frames: asyncio.Queue) -> None:
    """Read newline-delimited frames into a queue; raw lines and EOF included."""
    if stream is None:
        await frames.put(("eof", None))
        return

    async def emit(line: bytes) -> None:
        text = line.decode("utf-8", "replace").strip()
        if not text:
            return
        if text[0] == "{":
            try:
                parsed = json.loads(text)
            except ValueError:
                parsed = None
            if isinstance(parsed, dict):
                await frames.put(("frame", parsed))
                return
        await frames.put(("raw", text))

    pending = bytearray()
    try:
        while True:
            raw = await stream.read(READ_CHUNK_BYTES)
            if not raw:
                break
            pending.extend(raw)
            while True:
                boundary = pending.find(b"\n")
                if boundary == -1:
                    break
                line = bytes(pending[:boundary])
                del pending[: boundary + 1]
                await emit(line)
        if pending:
            await emit(bytes(pending))
    except Exception:  # noqa: BLE001 - a broken pipe must not hang a waiter
        pass
    finally:
        await frames.put(("eof", None))


class AcpSession:
    """One live `agy acp` process + its session/mcp wiring."""

    def __init__(self, index: int, model: str, tools: list[dict], cwd: str | None = None):
        self.index = index
        self.model = model
        self.tools = tools
        self.dir = os.path.join(SESSIONS_DIR, "s%d" % index)
        os.makedirs(self.dir, exist_ok=True)
        self.cwd = cwd or self.dir
        self.tools_file = os.path.join(self.dir, "tools.json")
        self.calls_file = os.path.join(self.dir, "tool_calls.jsonl")
        self.proc = None
        self.frames: asyncio.Queue | None = None
        self.pump_task = None
        self._seq = 0
        self.sid = ""
        self.call_names: dict[str, str] = {}
        self._n_calls = 0
        # `agy` re-emits the earlier `tool_call` updates when a new prompt is
        # sent on an existing session, so ids seen in a previous turn must not
        # be reported (and re-executed) again.
        self.seen_call_ids: set[str] = set()
        # Rows of tool_calls.jsonl already handed to the caller in earlier turns.
        self.calls_consumed = 0
        # (role, sha1) digests of the messages that already live in this ACP
        # session's context, in delivery order. The tail of this list is what a
        # follow-up request is matched against, so a growing conversation never
        # has to re-flatten itself (and never hits agy's ~170 KB prompt cap).
        self.delivered: list[tuple[str, str]] = []
        # The system digests the model is currently running on. Kept apart from
        # `delivered` because a client that rewrites its system prompt (a new
        # date, a new tool list) must not be silently ignored - the delta has to
        # carry the new system block, and this is how we notice.
        self.system_sig: list[tuple[str, str]] = []
        self.started_at = 0.0

    # -- plumbing --------------------------------------------------------- #

    def alive(self) -> bool:
        return self.proc is not None and self.proc.returncode is None and bool(self.sid)

    async def _write(self, obj: dict) -> None:
        if self.proc is None or self.proc.stdin is None:
            raise BridgeError("agy stdin is closed")
        try:
            self.proc.stdin.write((json.dumps(obj, ensure_ascii=False) + "\n").encode("utf-8"))
            await self.proc.stdin.drain()
        except (BrokenPipeError, ConnectionResetError) as exc:
            raise BridgeError("agy stdin pipe broke: %r" % (exc,))

    async def _request(self, method: str, params: dict) -> int:
        self._seq += 1
        rid = self._seq
        await self._write({"jsonrpc": "2.0", "id": rid, "method": method, "params": params})
        return rid

    async def _handle_agent_frame(self, frame: dict) -> None:
        """Answer agent-initiated requests so a turn can never stall."""
        method = str(frame.get("method") or "")
        rid = frame.get("id")
        if rid is None:
            return  # notification
        if method == "session/request_permission":
            params = frame.get("params") or {}
            options = params.get("options") if isinstance(params, dict) else None
            pick = None
            if isinstance(options, list):
                for opt in options:
                    if isinstance(opt, dict) and str(opt.get("kind") or "") in ("allow_once", "allow_always"):
                        pick = opt.get("optionId")
                        break
                if pick is None and options and isinstance(options[0], dict):
                    pick = options[0].get("optionId")
            result = (
                {"outcome": {"outcome": "selected", "optionId": pick}}
                if pick
                else {"outcome": {"outcome": "cancelled"}}
            )
            log("s%d answered session/request_permission -> %s"
                % (self.index, json.dumps(result, ensure_ascii=False)))
            await self._write({"jsonrpc": "2.0", "id": rid, "result": result})
            return
        if method == "elicitation/create":
            await self._write({"jsonrpc": "2.0", "id": rid, "result": {"action": "decline"}})
            return
        log("s%d unsupported agent request %r -> method not found" % (self.index, method))
        await self._write({"jsonrpc": "2.0", "id": rid,
                           "error": {"code": -32601, "message": "method not found"}})

    async def _next_frame(self, timeout: float) -> tuple[str, object]:
        if self.frames is None:
            raise BridgeError("session has no frame queue")
        try:
            return await asyncio.wait_for(self.frames.get(), timeout)
        except asyncio.TimeoutError:
            raise BridgeError("agy did not answer within %.0fs" % timeout)

    async def _await_response(self, rid: int, what: str) -> dict:
        while True:
            item = await self._next_frame(HANDSHAKE_TIMEOUT)
            kind, payload = item
            if kind == "eof":
                raise BridgeError("agy closed its output during %s" % what)
            if kind == "raw":
                log("s%d agy-say %s" % (self.index, str(payload)[:300]))
                continue
            frame = payload  # type: ignore[assignment]
            if _is_response(frame, rid):
                if "error" in frame:
                    raise BridgeError("agy rejected %s: %s" % (what, _rpc_error_text(frame)))
                result = frame.get("result")
                return result if isinstance(result, dict) else {}
            if frame.get("method"):
                await self._handle_agent_frame(frame)

    # -- lifecycle -------------------------------------------------------- #

    async def start(self) -> None:
        self.started_at = time.time()
        with open(self.tools_file, "w", encoding="utf-8") as f:
            json.dump(self.tools, f, ensure_ascii=False, indent=1)
        if os.path.exists(self.calls_file):
            try:
                os.remove(self.calls_file)
            except OSError as exc:
                log("s%d could not reset calls file: %r" % (self.index, exc))

        try:
            self.proc = await asyncio.create_subprocess_exec(
                AGY, "acp",
                stdin=asyncio.subprocess.PIPE,
                stdout=asyncio.subprocess.PIPE,
                stderr=asyncio.subprocess.STDOUT,
                cwd=self.cwd,
                env={**os.environ, "PYTHONIOENCODING": "utf-8", "PYTHONUNBUFFERED": "1"},
            )
        except Exception as exc:  # noqa: BLE001
            raise BridgeError("agy acp spawn failed (%s): %r" % (AGY, exc))
        self.frames = asyncio.Queue()
        self.pump_task = asyncio.create_task(_pump_frames(self.proc.stdout, self.frames))
        log("s%d agy acp pid=%s cwd=%s" % (self.index, self.proc.pid, self.cwd))

        async def handshake() -> None:
            rid = await self._request("initialize", {"protocolVersion": 1, "clientCapabilities": {}})
            result = await self._await_response(rid, "initialize")
            version = result.get("protocolVersion")
            if version != 1:
                log("s%d initialize returned protocolVersion=%r (continuing)" % (self.index, version))
            mcp_entry = {
                "command": PYTHON_EXE,
                "args": [MCP_STUB],
                "env": mcp_env(self.dir),
                "cwd": self.dir,
            }
            rid = await self._request("session/new", {
                "cwd": self.cwd,
                "mcpServers": [mcp_entry],
                "modelId": self.model,
            })
            created = await self._await_response(rid, "session/new")
            sid = created.get("sessionId") or created.get("session_id")
            if not sid:
                raise BridgeError("session/new returned no sessionId")
            self.sid = str(sid)
            models = ((created.get("models") or {}).get("availableModels") or [])
            log("s%d session/new ok sid=%s model=%s available=%d tools=%d"
                % (self.index, self.sid, self.model, len(models), len(self.tools)))

            # session/new's modelId is accepted but silently IGNORED (probe3:
            # configOptions.currentValue stays the default after creation).
            # session/set_model is the one that actually switches the model and
            # emits a config_option_update confirming the new value.
            if self.model:
                try:
                    rid2 = await self._request("session/set_model", {
                        "sessionId": self.sid,
                        "modelId": self.model,
                    })
                    await self._await_response(rid2, "session/set_model")
                    log("s%d set_model ok -> %s" % (self.index, self.model))
                except Exception as exc:  # noqa: BLE001
                    log("s%d set_model %s failed: %r (continuing on default)"
                        % (self.index, self.model, exc))

        try:
            await asyncio.wait_for(handshake(), HANDSHAKE_TIMEOUT)
        except asyncio.TimeoutError:
            raise BridgeError("agy acp handshake timed out after %.0fs" % HANDSHAKE_TIMEOUT)

    async def close(self) -> None:
        """Best-effort session/close, then terminate -> kill the process."""
        proc = self.proc
        if proc is None:
            return
        if proc.returncode is None and self.sid:
            try:
                await asyncio.wait_for(
                    self._write({"jsonrpc": "2.0", "id": self._seq + 1,
                                 "method": "session/close", "params": {"sessionId": self.sid}}),
                    2.0,
                )
            except Exception:  # noqa: BLE001
                pass
        if proc.stdin is not None:
            try:
                proc.stdin.close()
            except Exception:  # noqa: BLE001
                pass
        try:
            await asyncio.wait_for(proc.wait(), 3.0)
        except (asyncio.TimeoutError, TimeoutError):
            try:
                proc.terminate()
            except (ProcessLookupError, OSError):
                pass
            try:
                await asyncio.wait_for(proc.wait(), 3.0)
            except (asyncio.TimeoutError, TimeoutError):
                try:
                    proc.kill()
                except (ProcessLookupError, OSError):
                    pass
                try:
                    await asyncio.wait_for(proc.wait(), 3.0)
                except (asyncio.TimeoutError, TimeoutError):
                    pass
        if self.pump_task is not None and not self.pump_task.done():
            self.pump_task.cancel()
        self.proc = None
        self.sid = ""
        log("s%d agy acp closed (rc=%s)" % (self.index, proc.returncode))

    # -- incremental delivery bookkeeping ---------------------------------- #

    def reset_delivered(self, messages: list[dict]) -> None:
        """Context was rebuilt from scratch: remember exactly what was sent."""
        self.delivered = digest_messages(
            [m for m in messages if isinstance(m, dict)]
        )
        self.system_sig = [d for d in self.delivered if d[0] == "system"]

    def extend_delivered(self, messages: list[dict]) -> None:
        """Append messages that just entered the context (delta / tool round).

        A repeated tail is ignored: agy replays `tool_call` updates and a client
        may re-send an identical continuation, and neither adds context.
        """
        new = digest_messages([m for m in messages if isinstance(m, dict)])
        if not new:
            return
        n = len(new)
        if len(self.delivered) >= n and self.delivered[-n:] == new:
            return
        self.delivered.extend(new)
        system_now = [d for d in new if d[0] == "system"]
        if system_now:
            self.system_sig = system_now

    def match_tail(self, messages: list[dict]) -> int | None:
        """Index in `messages` just past the longest delivered tail block.

        DeepTutor re-sends the whole list every turn and trims its own window,
        so the already-delivered block can sit anywhere in the new list (often
        shifted left because older messages fell off the head). We therefore
        search the whole list and take the LAST hit - the smallest delta wins.
        """
        if not self.delivered or not messages:
            return None
        haystack = digest_messages(messages)
        for k in range(min(TAIL_BLOCK_MAX, len(self.delivered)), 0, -1):
            block = self.delivered[-k:]
            pos = _find_block_last(haystack, block)
            if pos is not None:
                return pos + k
        return None

    # -- one turn --------------------------------------------------------- #

    def _record_call(self, update: dict, calls: list[dict], seen: dict) -> None:
        tcid = str(update.get("toolCallId") or update.get("tool_call_id") or "")
        if tcid and tcid in self.seen_call_ids:
            # A replay of an earlier turn's call — already reported to the caller.
            return
        raw_name = str(update.get("name") or update.get("kind") or "")
        name = raw_name[len("mcp__"):] if raw_name.startswith("mcp__") else raw_name
        args = update.get("args")
        if isinstance(args, str):
            try:
                args = json.loads(args)
            except ValueError:
                args = {}
        if not isinstance(args, dict):
            args = {}
        # agy decorates args with its own display fields; they are not tool input.
        args = {k: v for k, v in args.items() if k not in ("toolSummary", "sessionId")}
        if tcid and tcid in seen:
            entry = seen[tcid]
            if args:
                entry["args"] = args
            status = str(update.get("status") or "")
            if status:
                entry["status"] = status
            return
        entry = {
            "toolCallId": tcid,
            "name": name,
            "args": args,
            "status": str(update.get("status") or ""),
        }
        self._n_calls += 1
        entry["call_id"] = "call_%d" % self._n_calls
        if name:
            self.call_names[entry["call_id"]] = name
        if tcid:
            seen[tcid] = entry
            self.seen_call_ids.add(tcid)
        calls.append(entry)
        log("s%d tool_call %s name=%s tcid=%s args=%s"
            % (self.index, entry["call_id"], name, tcid or "-",
               json.dumps(args, ensure_ascii=False)[:400]))

    async def prompt(self, text: str, on_delta=None, images: list[dict] | None = None) -> dict:
        """Send session/prompt and drain updates until the turn ends.

        `images` are ACP image parts (`{"type":"image","data":<b64>,
        "mimeType":...}`, the shape probe4 verified). They are appended AFTER
        the text part: the model reads the instruction first and then looks at
        the picture, and a prompt of text-only parts keeps working exactly as
        before when the list is empty.
        """
        parts: list[dict] = [{"type": "text", "text": text}]
        if images:
            parts.extend(images)
            log("s%d images: %d parts, %d bytes"
                % (self.index, len(images), sum(len(p.get("data") or "") for p in images)))
        else:
            log("s%d images: 0 parts, 0 bytes" % self.index)
        rid = await self._request("session/prompt", {
            "sessionId": self.sid,
            "prompt": parts,
        })
        chunks: list[str] = []
        calls: list[dict] = []
        seen: dict[str, dict] = {}
        stop_reason = ""
        while True:
            kind, payload = await self._next_frame(TURN_TIMEOUT)
            if kind == "eof":
                raise BridgeError("agy closed its output during the prompt")
            if kind == "raw":
                log("s%d agy-say %s" % (self.index, str(payload)[:300]))
                continue
            frame = payload  # type: ignore[assignment]
            if _is_response(frame, rid):
                if "error" in frame:
                    raise BridgeError("agy prompt failed: %s" % _rpc_error_text(frame))
                result = frame.get("result") or {}
                stop_reason = str(result.get("stopReason") or result.get("stop_reason") or "")
                break
            method = str(frame.get("method") or "")
            if method == "session/update":
                params = frame.get("params") or {}
                update = params.get("update") if isinstance(params, dict) else None
                if not isinstance(update, dict):
                    continue
                ukind = str(update.get("sessionUpdate") or update.get("type") or "")
                if ukind == "agent_message_chunk":
                    piece = _content_text(update.get("content"))
                    if piece:
                        chunks.append(piece)
                        if on_delta is not None:
                            on_delta(piece)
                elif ukind in ("tool_call", "tool_call_update"):
                    self._record_call(update, calls, seen)
                continue
            if method:
                await self._handle_agent_frame(frame)
        return {"text": "".join(chunks), "stop_reason": stop_reason, "calls": calls}

    async def finalize_calls(self, calls: list[dict]) -> list[dict]:
        """Prefer DT_CALLS_FILE (written by the stub) over event-derived args."""
        rows_all = await read_calls_file(
            self.calls_file, self.calls_consumed + len(calls), CALLS_FILE_SETTLE_SECONDS
        )
        # Only rows produced after the previous turn belong to this one.
        rows = rows_all[self.calls_consumed:]
        for i, entry in enumerate(calls):
            if i >= len(rows):
                break
            row = rows[i]
            if not isinstance(row, dict):
                continue
            row_name = str(row.get("name") or "")
            row_args = row.get("arguments")
            if isinstance(row_args, dict) and (not row_name or row_name == entry["name"]):
                entry["args"] = row_args
        for row in rows[len(calls):]:
            if not isinstance(row, dict):
                continue
            name = str(row.get("name") or row.get("tool") or "")
            args = row.get("arguments")
            if not isinstance(args, dict):
                args = {}
            self._n_calls += 1
            call_id = "call_%d" % self._n_calls
            if name:
                self.call_names[call_id] = name
            calls.append({"toolCallId": "", "name": name, "args": args,
                          "status": "completed", "call_id": call_id})
        if rows:
            log("s%d calls file rows=%d (+%d new) events=%d"
                % (self.index, len(rows_all), len(rows), len(calls)))
        self.calls_consumed = len(rows_all)
        return calls


async def read_calls_file(path: str, expect: int, timeout: float) -> list[dict]:
    """Read the JSONL call log, waiting up to `timeout` for it to settle."""
    deadline = time.time() + timeout
    while True:
        rows: list[dict] = []
        try:
            with open(path, "r", encoding="utf-8") as f:
                for line in f:
                    line = line.strip()
                    if not line:
                        continue
                    try:
                        parsed = json.loads(line)
                    except ValueError:
                        continue
                    if isinstance(parsed, dict):
                        rows.append(parsed)
        except OSError:
            rows = []
        if len(rows) >= expect or time.time() >= deadline:
            return rows
        await asyncio.sleep(0.05)


# --------------------------------------------------------------------------- #
# session manager (one active ACP session, as ACP requires a single child)
# --------------------------------------------------------------------------- #

class Manager:
    def __init__(self) -> None:
        self.session: AcpSession | None = None
        self.next_index = 1
        try:
            os.makedirs(SESSIONS_DIR, exist_ok=True)
            for name in os.listdir(SESSIONS_DIR):
                if name.startswith("s") and name[1:].isdigit():
                    self.next_index = max(self.next_index, int(name[1:]) + 1)
        except OSError:
            pass

    def _alloc_index(self) -> int:
        index = self.next_index
        self.next_index += 1
        return index

    async def dispose(self) -> None:
        session = self.session
        self.session = None
        if session is not None:
            # The context dies with the process, so its digest list must too.
            session.delivered.clear()
            try:
                await session.close()
            except Exception as exc:  # noqa: BLE001
                log("dispose error: %r" % (exc,))

    async def create(self, model: str, tools: list[dict]) -> AcpSession:
        await self.dispose()
        session = AcpSession(self._alloc_index(), model, tools)
        self.session = session
        try:
            await session.start()
        except Exception:
            self.session = None
            await session.close()
            raise
        return session

    def name_for(self, call_id: str) -> str:
        if self.session is None:
            return ""
        return self.session.call_names.get(call_id, "")


STATE = Manager()


# --------------------------------------------------------------------------- #
# async plumbing
# --------------------------------------------------------------------------- #

_LOOP = asyncio.new_event_loop()
_TURN_LOCK: asyncio.Lock | None = None


def _loop_runner() -> None:
    asyncio.set_event_loop(_LOOP)
    _LOOP.run_forever()


async def _lock() -> asyncio.Lock:
    global _TURN_LOCK
    if _TURN_LOCK is None:
        _TURN_LOCK = asyncio.Lock()
    return _TURN_LOCK


def _submit(coro):
    return asyncio.run_coroutine_threadsafe(coro, _LOOP)


async def _open_turn(
    req: dict, messages: list[dict], has_tools: bool
) -> tuple[AcpSession, str, list[dict]]:
    """Pick incremental delivery or a fresh full re-flatten, and guard bytes.

    Returns the session to run the turn on, the exact prompt text and the image
    parts to attach (already capped and filtered). The `delivered` bookkeeping
    is updated here, because it must reflect what was really sent even if the
    turn later fails (the session is disposed then).
    """
    current = STATE.session
    if current is not None and current.alive():
        if current.model != req["model"]:
            log("s%d model changed (%s -> %s) -> full reflatten"
                % (current.index, current.model, req["model"]))
        elif _tool_signature(current.tools) != _tool_signature(req["tools"]):
            log("s%d tool set changed -> full reflatten" % current.index)
        else:
            base = current.match_tail(messages)
            if base is None:
                log("s%d no-prefix-match -> full reflatten" % current.index)
            else:
                # role:"tool" is deliberately excluded: tool results reach the
                # model through the continuation path, which renders them as
                # 【工具结果：...】 blocks. Assistant text is kept so the model
                # still sees its own previous answer in order.
                delta = [
                    m for m in messages[base:]
                    if isinstance(m, dict) and str(m.get("role") or "") != "tool"
                ]
                if not delta:
                    log("s%d tail block matched but delta is empty -> full reflatten"
                        % current.index)
                else:
                    # A rewritten system prompt (new date, new tool list, edited
                    # rules) would otherwise be lost: the matched block hides it
                    # in the history. Re-deliver it in front of the delta.
                    system_now = [
                        m for m in messages
                        if isinstance(m, dict) and str(m.get("role") or "") == "system"
                    ]
                    if system_now and \
                            [message_digest(m) for m in system_now] != current.system_sig:
                        delta = system_now + delta
                        log("s%d system prompt changed -> re-delivering it with the delta"
                            % current.index)
                    prompt = flatten_messages(delta)
                    img_parts, img_notices = plan_images(
                        delta, "s%d incremental" % current.index)
                    # Images of the delta travel with it (they are new to the
                    # session's context); only when a build charges image bytes
                    # to the wall does the incremental path need to weigh them.
                    pbytes = len(prompt.encode("utf-8"))
                    if IMAGES_COUNT_TOWARD_BYTE_WALL:
                        pbytes += sum(len(p.get("data") or "") for p in img_parts)
                    if pbytes <= PROMPT_BYTE_LIMIT:
                        prompt = with_image_notices(prompt, img_notices)
                        current.extend_delivered(delta)
                        log("s%d incremental delta=%d msgs base=%d prompt_bytes=%d"
                            % (current.index, len(delta), base, pbytes))
                        return current, prompt, img_parts
                    log("s%d incremental delta too big (%d bytes) -> full reflatten"
                        % (current.index, pbytes))

    session = await STATE.create(req["model"], req["tools"])
    prompt = build_new_prompt(messages, has_tools)
    nbytes = len(prompt.encode("utf-8"))
    sent = [m for m in messages
            if isinstance(m, dict) and str(m.get("role") or "") != "tool"]
    if nbytes > PROMPT_BYTE_LIMIT:
        prompt, dropped, sent = build_budgeted_prompt(messages, has_tools)
        log("s%d prompt compressed: %d bytes -> %d bytes (dropped %d msgs)"
            % (session.index, nbytes, len(prompt.encode("utf-8")), dropped))
    # `sent` is exactly what entered the context, so it is also the set whose
    # images travel: an image of a message dropped by the budget guard is gone
    # on purpose, and the model sees the marker line instead.
    img_parts, img_notices = plan_images(sent, "s%d full" % session.index)
    prompt = with_image_notices(prompt, img_notices)
    session.reset_delivered(sent)
    pbytes = len(prompt.encode("utf-8"))
    if IMAGES_COUNT_TOWARD_BYTE_WALL:
        pbytes += sum(len(p.get("data") or "") for p in img_parts)
    if pbytes > AGY_BYTE_CAP:
        # Even after dropping the middle we are over the cap, which means the
        # *newest* message alone is too big. Sending it would only buy a
        # `<truncated N bytes>` marker and a confused user.
        await STATE.dispose()
        raise PromptTooLarge(
            "prompt is %d bytes after compression, above agy's ~%d byte cap; "
            "the newest user message alone is too large" % (pbytes, AGY_BYTE_CAP)
        )
    log("s%d new session prompt_chars=%d bytes=%d tools=%d images=%d"
        % (session.index, len(prompt), pbytes, len(req["tools"]), len(img_parts)))
    return session, prompt, img_parts


async def process_chat(req: dict) -> dict:
    """Serialize one chat request; returns the OpenAI-shaped result payload."""
    lock = await _lock()
    async with lock:
        started = time.time()
        messages = req["messages"]
        has_tools = bool(req["tools"])
        if req["continuation"]:
            session = STATE.session
            if session is None or not session.alive():
                raise NoActiveSession(
                    "no active ACP session for this tool continuation; "
                    "send the tool definitions again with a fresh request"
                )
            prompt = build_continuation_prompt(messages, session.call_names.get)
            # A tool round carries no images in practice, but the parse must be
            # safe: if a client attaches one to a tool result it is forwarded
            # instead of silently vanishing.
            run = _trailing_tool_run(messages)
            img_parts, img_notices = plan_images(
                run, "s%d continuation" % session.index)
            prompt = with_image_notices(prompt, img_notices)
            # The trailing assistant(tool_calls) + tool run has now entered the
            # ACP context, so it belongs in `delivered` for the next matching.
            session.extend_delivered(run)
            log("s%d continuation prompt_chars=%d images=%d"
                % (session.index, len(prompt), len(img_parts)))
        else:
            session, prompt, img_parts = await _open_turn(req, messages, has_tools)

        on_delta = req.get("emit")
        try:
            turn = await session.prompt(prompt, on_delta, img_parts)
        except asyncio.TimeoutError:
            await STATE.dispose()
            raise BridgeError("ACP turn timed out after %.0fs" % TURN_TIMEOUT)
        except BridgeError:
            await STATE.dispose()
            raise
        except Exception as exc:  # noqa: BLE001
            await STATE.dispose()
            raise BridgeError("ACP turn failed: %r" % (exc,))

        stop_reason = turn["stop_reason"]
        if stop_reason in FAILED_STOP_REASONS:
            await STATE.dispose()
            raise BridgeError("agy stopped the turn (%s)" % stop_reason)

        calls = await session.finalize_calls(turn["calls"])
        text = turn["text"]
        log("s%d turn done stop=%s calls=%d text_chars=%d elapsed=%.1fs sid=%s"
            % (session.index, stop_reason or "?", len(calls), len(text),
               time.time() - started, session.sid))

        problem = turn_text_error(text)
        if problem is not None:
            err_type, message = problem
            if err_type == "agy_verification_required":
                log("s%d verification wall detected: final text mentions "
                    "'Verification Required'" % session.index)
                pending_error: BridgeError = VerificationWall(message)
            else:
                log("s%d truncated marker in final text -> prompt exceeded the "
                    "agy byte cap (the guard under-estimated)" % session.index)
                pending_error = PromptTooLarge(message)
            await STATE.dispose()
            raise pending_error

        return {
            "text": text,
            "calls": calls,
            "finish": "tool_calls" if calls else "stop",
            "model": req["model"],
            "session_id": session.sid,
        }


# --------------------------------------------------------------------------- #
# HTTP
# --------------------------------------------------------------------------- #

def _chat_completion_payload(result: dict) -> dict:
    calls = result["calls"]
    message: dict = {"role": "assistant", "content": result["text"] or None}
    if calls:
        message["tool_calls"] = [
            {
                "id": call["call_id"],
                "type": "function",
                "function": {
                    "name": call["name"],
                    "arguments": json.dumps(call["args"], ensure_ascii=False),
                },
            }
            for call in calls
        ]
    return {
        "id": "chatcmpl-agy2-" + str(int(time.time() * 1000)),
        "object": "chat.completion",
        "created": int(time.time()),
        "model": result["model"],
        "choices": [{"index": 0, "message": message, "finish_reason": result["finish"]}],
        "usage": {"prompt_tokens": 0, "completion_tokens": 0, "total_tokens": 0},
    }


class Handler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"

    def log_message(self, fmt, *args):  # silence default stderr chatter
        pass

    # -- helpers ---------------------------------------------------------- #

    def _send_json(self, code: int, payload: dict) -> None:
        body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
        self.send_response(code)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def _send_error_json(self, code: int, message: str, err_type: str = "agy_error") -> None:
        log("http %d %s [%s]" % (code, message[:300], err_type))
        self._send_json(code, {"error": {"message": message, "type": err_type}})

    # -- GET -------------------------------------------------------------- #

    def do_GET(self):
        path = self.path.split("?", 1)[0].rstrip("/")
        if path in ("/v1/models", "/models"):
            ids = load_model_ids() or [DEFAULT_MODEL]
            now = int(time.time())
            self._send_json(200, {
                "object": "list",
                "data": [
                    {"id": m, "object": "model", "created": now, "owned_by": "antigravity"}
                    for m in ids
                ],
            })
            return
        if path in ("/health", "/v1/health"):
            self._send_json(200, {"ok": True, "session": bool(STATE.session and STATE.session.alive())})
            return
        log("404 GET " + self.path)
        self._send_error_json(404, "not found: " + self.path)

    # -- POST ------------------------------------------------------------- #

    def do_POST(self):
        path = self.path.split("?", 1)[0].rstrip("/")
        if path not in ("/v1/chat/completions", "/chat/completions"):
            log("404 POST " + self.path)
            self._send_error_json(404, "not found: " + self.path)
            return
        try:
            length = int(self.headers.get("Content-Length") or 0)
            raw = self.rfile.read(length)
            # utf-8-sig: tolerate a BOM (PowerShell's Set-Content and friends).
            body = json.loads(raw.decode("utf-8-sig"))
        except Exception:  # noqa: BLE001
            self._send_error_json(400, "invalid JSON body")
            return

        messages = body.get("messages") or []
        if not isinstance(messages, list) or not messages:
            self._send_error_json(400, "messages must be a non-empty array")
            return
        raw_tools = body.get("tools") or []
        tools = [t for t in raw_tools if isinstance(t, dict)] if isinstance(raw_tools, list) else []
        stream = bool(body.get("stream"))
        model = resolve_model(str(body.get("model") or ""))
        continuation = str((messages[-1] or {}).get("role") or "") == "tool"
        log("chat kind=%s model=%s stream=%s tools=%d msgs=%d images=%d"
            % ("continuation" if continuation else "new", model, stream, len(tools),
               len(messages), count_images(messages)))

        # Pre-flight so a stale continuation gets a real 400 instead of an SSE
        # frame over an already-committed stream.
        if continuation and (STATE.session is None or not STATE.session.alive()):
            self._send_error_json(
                400,
                "no active ACP session for this tool continuation; "
                "send the tool definitions again with a fresh request",
            )
            return

        out: queue.Queue = queue.Queue()

        def emit(text: str) -> None:
            out.put(("delta", text))

        req = {
            "messages": messages,
            "tools": tools,
            "model": model,
            "continuation": continuation,
            "emit": emit if stream else None,
        }
        future = _submit(process_chat(req))

        if stream:
            self._stream(future, out, model)
        else:
            self._blocking(future)

    # -- non-streaming ---------------------------------------------------- #

    def _blocking(self, future) -> None:
        try:
            result = future.result(timeout=TURN_TIMEOUT + 60)
        except concurrent.futures.TimeoutError:
            future.cancel()
            self._send_error_json(502, "turn timed out in the bridge", "agy_timeout")
            return
        except NoActiveSession as exc:
            self._send_error_json(400, str(exc), "agy_no_session")
            return
        except BridgeError as exc:
            self._send_error_json(502, str(exc), getattr(exc, "err_type", "agy_error"))
            return
        except Exception as exc:  # noqa: BLE001
            self._send_error_json(502, "bridge failure: %r" % (exc,))
            return
        self._send_json(200, _chat_completion_payload(result))

    # -- streaming -------------------------------------------------------- #

    def _stream(self, future, out: queue.Queue, model: str) -> None:
        """Buffer the whole turn, then emit SSE - or a real 502.

        Correctness over latency: a verification wall or a `<truncated` marker
        must become an HTTP error, and an HTTP status cannot be changed once
        the SSE headers are on the wire. So the turn runs silent for the first
        HEARTBEAT_GRACE_SECONDS (fast failures - measured ~5s for the
        verification wall - still get a clean 502). If the turn is still
        running after the grace window - a genuinely long generation - the
        headers are committed and an empty-delta heartbeat chunk is sent every
        HEARTBEAT_INTERVAL_SECONDS so the caller's chunk-idle timeout (90s on
        DeepTutor's OpenAI consumer) never fires mid-turn. Heartbeat deltas
        carry no content and are ignored by every OpenAI parser. A failure
        after commit cannot become a 502 anymore: it is logged and the stream
        is closed without [DONE], which the SDK surfaces as a transport error.
        """
        buffered: list[str] = []
        result = None
        error = None
        err_type = "agy_error"
        code = 502
        committed = False
        started = time.time()
        last_beat = started
        deadline = started + TURN_TIMEOUT + 60

        cid = "chatcmpl-agy2-" + str(int(started * 1000))
        created = int(started)

        def chunk(delta: dict, finish=None) -> bytes:
            # SSE framing REQUIRES the "data: " prefix; the OpenAI SDK's SSE
            # decoder silently drops bare JSON lines.
            return (
                "data: "
                + json.dumps({
                    "id": cid,
                    "object": "chat.completion.chunk",
                    "created": created,
                    "model": model,
                    "choices": [{"index": 0, "delta": delta, "finish_reason": finish}],
                }, ensure_ascii=False)
                + "\n\n"
            ).encode("utf-8")

        def send(payload: bytes) -> None:
            self.wfile.write(("%X\r\n" % len(payload)).encode("ascii") + payload + b"\r\n")
            self.wfile.flush()

        def send_done() -> None:
            send(b"data: [DONE]\n\n")
            self.wfile.write(b"0\r\n\r\n")
            self.wfile.flush()

        try:
            while True:
                try:
                    kind, payload = out.get(timeout=0.25)
                except queue.Empty:
                    if future.done():
                        break
                    now = time.time()
                    if now > deadline:
                        future.cancel()
                        error = "bridge stream timed out"
                        err_type = "agy_timeout"
                        break
                    if not committed and now - started > HEARTBEAT_GRACE_SECONDS:
                        # The turn is long-lived; commit to the success path.
                        self.send_response(200)
                        self.send_header("Content-Type", "text/event-stream; charset=utf-8")
                        self.send_header("Cache-Control", "no-cache")
                        # Learned the hard way (v1): without explicit chunked
                        # framing + Connection: close, httpx/h11 yields zero
                        # frames for an HTTP/1.1 body.
                        self.send_header("Transfer-Encoding", "chunked")
                        self.send_header("Connection", "close")
                        self.close_connection = True
                        self.end_headers()
                        send(chunk({"role": "assistant", "content": ""}))
                        committed = True
                        log("stream: turn >%.0fs, committed SSE early; heartbeats on"
                            % HEARTBEAT_GRACE_SECONDS)
                    if committed and now - last_beat > HEARTBEAT_INTERVAL_SECONDS:
                        send(chunk({}))
                        last_beat = now
                    continue
                if kind == "delta" and payload:
                    buffered.append(payload)
        except (ConnectionAbortedError, BrokenPipeError):
            future.cancel()
            log("stream client aborted while buffering"
                + (" (committed)" if committed else ""))
            return

        if error is None:
            try:
                result = future.result(timeout=30)
            except concurrent.futures.TimeoutError:
                error, err_type = "turn timed out in the bridge", "agy_timeout"
            except NoActiveSession as exc:
                error, err_type, code = str(exc), "agy_no_session", 400
            except BridgeError as exc:
                error = str(exc)
                err_type = getattr(exc, "err_type", "agy_error")
            except Exception as exc:  # noqa: BLE001
                error = "bridge failure: %r" % (exc,)

        if error is not None:
            if committed:
                # Headers are already on the wire; a 502 is impossible now.
                # Close without [DONE]: the SDK raises and the caller surfaces
                # a provider transport error instead of a misleading answer.
                log("stream error after commit: " + error[:300])
                return
            # Nothing has been written yet, so this is still a normal JSON reply.
            self._send_error_json(code, error, err_type)
            log("stream error: " + error[:300])
            return

        if not committed:
            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream; charset=utf-8")
            self.send_header("Cache-Control", "no-cache")
            # Learned the hard way (v1): without explicit chunked framing +
            # Connection: close, httpx/h11 yields zero frames for an HTTP/1.1 body.
            self.send_header("Transfer-Encoding", "chunked")
            self.send_header("Connection", "close")
            self.close_connection = True
            self.end_headers()
            send(chunk({"role": "assistant", "content": ""}))

        try:
            for piece in buffered:
                send(chunk({"content": piece}))
            calls = result["calls"] if result else []
            for index, call in enumerate(calls):
                send(chunk({
                    "tool_calls": [{
                        "index": index,
                        "id": call["call_id"],
                        "type": "function",
                        "function": {
                            "name": call["name"],
                            "arguments": json.dumps(call["args"], ensure_ascii=False),
                        },
                    }],
                }))
            send(chunk({}, finish=result["finish"] if result else "stop"))
            send_done()
            if result:
                log("stream done finish=%s calls=%d text_chars=%d buffered_chunks=%d%s"
                    % (result["finish"], len(result["calls"]), len(result["text"]),
                       len(buffered), " [committed]" if committed else ""))
        except (ConnectionAbortedError, BrokenPipeError):
            log("stream client aborted while writing tail")


# --------------------------------------------------------------------------- #
# main
# --------------------------------------------------------------------------- #

def main() -> None:
    threading.Thread(target=_loop_runner, daemon=True, name="acp-loop").start()

    class _QuietServer(ThreadingHTTPServer):
        # Port probes (connect + close without a request) used to dump a full
        # ConnectionResetError traceback per probe. Log one line instead.
        def handle_error(self, request, client_address):
            log("http handler error: %r from %s"
                % (sys.exc_info()[1], client_address))

    server = _QuietServer(("127.0.0.1", PORT), Handler)
    server.daemon_threads = True
    log("bridge2 listening on 127.0.0.1:%d agy=%s python=%s stub=%s sessions=%s"
        % (PORT, AGY, PYTHON_EXE, MCP_STUB, SESSIONS_DIR))
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        try:
            _submit(STATE.dispose()).result(timeout=20)
        except Exception:  # noqa: BLE001
            pass
        _LOOP.call_soon_threadsafe(_LOOP.stop)
        log("bridge2 stopped")


if __name__ == "__main__":
    main()
