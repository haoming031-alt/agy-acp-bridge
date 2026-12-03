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

Stdlib only. One long-lived asyncio loop owns the single ACP session; HTTP
threads submit coroutines into it and relay SSE for streaming requests.
"""

from __future__ import annotations

import asyncio
import concurrent.futures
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
TURN_TIMEOUT = 300.0
FAILED_STOP_REASONS = frozenset({"refused", "refusal", "cancelled", "canceled"})
READ_CHUNK_BYTES = 65536
CALLS_FILE_SETTLE_SECONDS = 1.0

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


def flatten_messages(messages: list[dict]) -> str:
    """v1-style transcript flatten: labelled blocks, history is context only."""
    parts = []
    for msg in messages:
        if not isinstance(msg, dict):
            continue
        role = str(msg.get("role") or "user")
        if role == "tool":
            continue
        content = _content_text(msg.get("content")).strip()
        if not content:
            continue
        if role == "system":
            parts.append("[系统指令] " + content)
        elif role == "assistant":
            parts.append("[助手] " + content)
        else:
            parts.append("[用户] " + content)
    parts.append("（请直接回答最后一个用户消息；上面的对话历史仅供参考。）")
    return "\n\n".join(parts)


def build_new_prompt(messages: list[dict], has_tools: bool) -> str:
    prompt = flatten_messages(messages)
    if has_tools:
        prompt += "\n\n" + TOOL_NOTE
    return prompt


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


class NoActiveSession(BridgeError):
    """A tool continuation arrived with no ACP session to continue (HTTP 400)."""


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

    async def prompt(self, text: str, on_delta=None) -> dict:
        """Send session/prompt and drain updates until the turn ends."""
        rid = await self._request("session/prompt", {
            "sessionId": self.sid,
            "prompt": [{"type": "text", "text": text}],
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


async def process_chat(req: dict) -> dict:
    """Serialize one chat request; returns the OpenAI-shaped result payload."""
    lock = await _lock()
    async with lock:
        started = time.time()
        messages = req["messages"]
        if req["continuation"]:
            session = STATE.session
            if session is None or not session.alive():
                raise NoActiveSession(
                    "no active ACP session for this tool continuation; "
                    "send the tool definitions again with a fresh request"
                )
            prompt = build_continuation_prompt(messages, session.call_names.get)
            log("s%d continuation prompt_chars=%d" % (session.index, len(prompt)))
        else:
            session = await STATE.create(req["model"], req["tools"])
            prompt = build_new_prompt(messages, bool(req["tools"]))
            log("s%d new session prompt_chars=%d tools=%d"
                % (session.index, len(prompt), len(req["tools"])))

        on_delta = req.get("emit")
        try:
            turn = await session.prompt(prompt, on_delta)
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

    def _send_error_json(self, code: int, message: str) -> None:
        log("http %d %s" % (code, message[:300]))
        self._send_json(code, {"error": {"message": message, "type": "agy_error"}})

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
        log("chat kind=%s model=%s stream=%s tools=%d msgs=%d"
            % ("continuation" if continuation else "new", model, stream, len(tools), len(messages)))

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
            self._send_error_json(502, "turn timed out in the bridge")
            return
        except NoActiveSession as exc:
            self._send_error_json(400, str(exc))
            return
        except BridgeError as exc:
            self._send_error_json(502, str(exc))
            return
        except Exception as exc:  # noqa: BLE001
            self._send_error_json(502, "bridge failure: %r" % (exc,))
            return
        self._send_json(200, _chat_completion_payload(result))

    # -- streaming -------------------------------------------------------- #

    def _stream(self, future, out: queue.Queue, model: str) -> None:
        self.send_response(200)
        self.send_header("Content-Type", "text/event-stream; charset=utf-8")
        self.send_header("Cache-Control", "no-cache")
        # Learned the hard way (v1): without explicit chunked framing +
        # Connection: close, httpx/h11 yields zero frames for an HTTP/1.1 body.
        self.send_header("Transfer-Encoding", "chunked")
        self.send_header("Connection", "close")
        self.close_connection = True
        self.end_headers()

        cid = "chatcmpl-agy2-" + str(int(time.time() * 1000))
        created = int(time.time())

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

        result = None
        error = None
        deadline = time.time() + TURN_TIMEOUT + 60
        try:
            send(chunk({"role": "assistant", "content": ""}))
            # Deltas are pushed by the coroutine; the turn is over once the
            # future is done and nothing is left in the queue.
            while True:
                try:
                    kind, payload = out.get(timeout=0.25)
                except queue.Empty:
                    if future.done():
                        break
                    if time.time() > deadline:
                        error = "bridge stream timed out"
                        break
                    continue
                if kind == "delta":
                    if payload:
                        send(chunk({"content": payload}))
                    continue
            try:
                result = future.result(timeout=30)
            except BridgeError as exc:
                error = str(exc)
            except concurrent.futures.TimeoutError:
                error = "turn timed out in the bridge"
            except Exception as exc:  # noqa: BLE001
                error = "bridge failure: %r" % (exc,)
        except (ConnectionAbortedError, BrokenPipeError):
            future.cancel()
            log("stream client aborted")
            return

        try:
            if error is not None:
                send(("data: "
                      + json.dumps({"error": {"message": error, "type": "agy_error"}},
                                   ensure_ascii=False)
                      + "\n\n").encode("utf-8"))
                send_done()
                log("stream error: " + error[:300])
                return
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
                log("stream done finish=%s calls=%d text_chars=%d"
                    % (result["finish"], len(result["calls"]), len(result["text"])))
        except (ConnectionAbortedError, BrokenPipeError):
            log("stream client aborted while writing tail")


# --------------------------------------------------------------------------- #
# main
# --------------------------------------------------------------------------- #

def main() -> None:
    threading.Thread(target=_loop_runner, daemon=True, name="acp-loop").start()
    server = ThreadingHTTPServer(("127.0.0.1", PORT), Handler)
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
