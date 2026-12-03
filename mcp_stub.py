"""Minimal stdio MCP server injected into one `agy acp` session by bridge2.py.

`agy` launches this process for every ACP session (the entry comes from
``session/new`` -> ``params.mcpServers[]``), so the model sees the tools listed
here as native tools. The server itself never executes anything: it records the
call, then answers with a sentinel that ends the model's turn. The real tool
result is executed by the caller (DeepTutor) and handed back on the next
``session/prompt``.

Configuration is entirely environment-driven (set by bridge2.py):

    DT_TOOLS_FILE   JSON file holding the OpenAI tools array for the session
    DT_CALLS_FILE   JSONL path; one line appended per tools/call
    DT_SESSION_DIR  directory for this server's mcp.log

Wire facts (from the real transcript of a verified probe):
    server/discover            -> {}                      (generic fallback)
    initialize                 -> handshake result below
    notifications/initialized  -> ignored
    tools/list                 -> {"tools": [...]}
    tools/call                 -> {"content": [text], "isError": false}
    any other request          -> {}

Stdlib only. Every write is flushed (agy reads line-delimited JSON).
"""

from __future__ import annotations

import json
import os
import sys
import time

#: Reply handed to the model after a tools/call. It ends the current turn so the
#: caller can execute the tool out-of-band and continue on the next prompt.
SENTINEL_TEXT = (
    "TOOL_CALL_RECORDED. The operator will supply this tool's result in the next "
    "message. Do not call any more tools. End your turn now without answering."
)

SERVER_NAME = "dt-tools"
SERVER_VERSION = "2.0"
PROTOCOL_VERSION = "2025-06-18"

TOOLS_FILE = os.environ.get("DT_TOOLS_FILE", "")
CALLS_FILE = os.environ.get("DT_CALLS_FILE", "")
SESSION_DIR = os.environ.get("DT_SESSION_DIR", "") or os.path.dirname(CALLS_FILE or ".")


def log(msg: str) -> None:
    """Append one timestamped line to <SESSION_DIR>/mcp.log (never raises)."""
    try:
        path = os.path.join(SESSION_DIR, "mcp.log")
        with open(path, "a", encoding="utf-8") as f:
            f.write(time.strftime("%Y-%m-%d %H:%M:%S ") + msg + "\n")
    except OSError:
        pass


def send(obj: dict) -> None:
    """Write one JSON-RPC frame as a single flushed line."""
    sys.stdout.write(json.dumps(obj, ensure_ascii=False) + "\n")
    sys.stdout.flush()


def load_tools() -> list[dict]:
    """Read the session's OpenAI tools array and convert it to MCP shape."""
    if not TOOLS_FILE or not os.path.isfile(TOOLS_FILE):
        return []
    try:
        # utf-8-sig: an operator-edited tools.json may carry a BOM.
        with open(TOOLS_FILE, "r", encoding="utf-8-sig") as f:
            raw = json.load(f)
    except (OSError, ValueError) as exc:
        log("tools file unreadable: %r" % (exc,))
        return []
    if not isinstance(raw, list):
        return []
    tools: list[dict] = []
    for item in raw:
        if not isinstance(item, dict):
            continue
        fn = item.get("function")
        if not isinstance(fn, dict):
            # Tolerate an entry that is already MCP-shaped.
            fn = item if item.get("name") else None
        if not isinstance(fn, dict):
            continue
        name = str(fn.get("name") or "").strip()
        if not name:
            continue
        schema = fn.get("inputSchema") or fn.get("parameters")
        if not isinstance(schema, dict) or not schema:
            schema = {"type": "object", "properties": {}}
        entry: dict = {"name": name, "inputSchema": schema}
        desc = fn.get("description")
        if desc:
            entry["description"] = str(desc)
        tools.append(entry)
    return tools


def record_call(name: str, arguments: dict) -> None:
    """Append one call record to DT_CALLS_FILE (JSONL, flushed + fsynced)."""
    if not CALLS_FILE:
        log("tools/call without DT_CALLS_FILE: %s %s" % (name, json.dumps(arguments, ensure_ascii=False)))
        return
    rec = {
        "name": name,
        "arguments": arguments,
        "received_at": time.time(),
    }
    try:
        parent = os.path.dirname(CALLS_FILE)
        if parent and not os.path.isdir(parent):
            os.makedirs(parent, exist_ok=True)
        with open(CALLS_FILE, "a", encoding="utf-8") as f:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")
            f.flush()
            try:
                os.fsync(f.fileno())
            except OSError:
                pass
    except OSError as exc:
        log("failed to record call: %r" % (exc,))
    log("tools/call %s %s" % (name, json.dumps(arguments, ensure_ascii=False)))


def bare_name(name: str) -> str:
    """`mcp__get_weather` -> `get_weather` (agy prefixes injected tools)."""
    for prefix in ("mcp__", "mcp_", "dt-tools__", "dt-tools/"):
        if name.startswith(prefix):
            return name[len(prefix):]
    return name


def handle(msg: dict) -> None:
    method = str(msg.get("method") or "")
    mid = msg.get("id")
    is_request = mid is not None
    if method == "initialize":
        send({
            "jsonrpc": "2.0",
            "id": mid,
            "result": {
                "protocolVersion": PROTOCOL_VERSION,
                "capabilities": {"tools": {}},
                "serverInfo": {"name": SERVER_NAME, "version": SERVER_VERSION},
            },
        })
        return
    if method.startswith("notifications/") or not is_request:
        return  # notifications/initialized, notifications/roots/list_changed, ...
    if method == "tools/list":
        tools = load_tools()
        log("tools/list -> %d tool(s)" % len(tools))
        send({"jsonrpc": "2.0", "id": mid, "result": {"tools": tools}})
        return
    if method == "tools/call":
        params = msg.get("params") or {}
        name = bare_name(str(params.get("name") or ""))
        args = params.get("arguments")
        if not isinstance(args, dict):
            args = {}
        record_call(name, args)
        send({
            "jsonrpc": "2.0",
            "id": mid,
            "result": {
                "content": [{"type": "text", "text": SENTINEL_TEXT}],
                "isError": False,
            },
        })
        return
    # server/discover, ping, and anything else: an empty result keeps the
    # client happy without pretending to support extra capabilities.
    send({"jsonrpc": "2.0", "id": mid, "result": {}})


def main() -> None:
    try:
        sys.stdout.reconfigure(encoding="utf-8", newline="\n")
        sys.stdin.reconfigure(encoding="utf-8", errors="replace")
    except (AttributeError, ValueError):
        pass
    log("mcp stub started pid=%d tools_file=%s calls_file=%s"
        % (os.getpid(), TOOLS_FILE or "-", CALLS_FILE or "-"))
    for raw in sys.stdin:
        line = raw.strip()
        if not line:
            continue
        try:
            msg = json.loads(line)
        except ValueError:
            log("unparseable line: " + line[:300])
            continue
        if not isinstance(msg, dict):
            continue
        try:
            handle(msg)
        except Exception as exc:  # noqa: BLE001 - a broken frame must not kill the server
            log("handler error on %s: %r" % (msg.get("method"), exc))
            mid = msg.get("id")
            if mid is not None:
                send({"jsonrpc": "2.0", "id": mid, "error": {"code": -32000, "message": str(exc)}})
    log("mcp stub exiting pid=%d" % os.getpid())


if __name__ == "__main__":
    main()
