"""ACP v1 feasibility probe against `agy acp`.

Speaks the same wire as DeepTutor's acp.py: initialize -> session/new (with an
mcpServers entry!) -> session/prompt. Dumps every frame to acp_probe.log so we
can see whether agy accepts client-injected MCP servers and whether the model
calls the injected tool natively.
"""

import asyncio
import json
import os
import sys
import time

AGY = os.path.join(os.environ.get("LOCALAPPDATA", ""), "agy", "bin", "agy.exe")
# The MCP stub must run under an interpreter with a usable stdout; the one
# running this probe always qualifies.
PY = sys.executable
HERE = os.path.dirname(os.path.abspath(__file__))
LOG = os.path.join(HERE, "acp_probe.log")

MCP_ENTRY = {
    "command": PY,
    "args": [os.path.join(HERE, "mcp_probe.py")],
    "env": {},
    "cwd": HERE,
}


def log(msg):
    with open(LOG, "a", encoding="utf-8") as f:
        f.write(time.strftime("%H:%M:%S ") + msg + "\n")


async def run():
    log("=== probe start, spawning agy acp ===")
    proc = await asyncio.create_subprocess_exec(
        AGY, "acp",
        stdin=asyncio.subprocess.PIPE,
        stdout=asyncio.subprocess.PIPE,
        stderr=asyncio.subprocess.STDOUT,
        env={**os.environ, "PYTHONIOENCODING": "utf-8"},
        cwd=HERE,
    )
    seq = 0
    pending = bytearray()

    async def send(obj):
        line = (json.dumps(obj, ensure_ascii=False) + "\n").encode("utf-8")
        proc.stdin.write(line)
        await proc.stdin.drain()

    async def next_frame(timeout=120):
        nonlocal pending
        while True:
            if b"\n" in pending:
                boundary = pending.find(b"\n")
                line = bytes(pending[:boundary])
                del pending[: boundary + 1]
                text = line.decode("utf-8", "replace").strip()
                if not text:
                    continue
                if text[0] == "{":
                    try:
                        return ("frame", json.loads(text))
                    except ValueError:
                        return ("raw", text)
                return ("raw", text)
            chunk = await asyncio.wait_for(proc.stdout.read(65536), timeout)
            if not chunk:
                return ("eof", None)
            pending.extend(chunk)

    # 1. initialize
    seq = 1
    await send({"jsonrpc": "2.0", "id": seq, "method": "initialize",
                "params": {"protocolVersion": 1, "clientCapabilities": {}}})
    caps = None
    while caps is None:
        kind, payload = await next_frame()
        log("recv %s: %s" % (kind, json.dumps(payload, ensure_ascii=False)[:300] if isinstance(payload, dict) else str(payload)[:200]))
        if kind == "eof":
            log("EOF during initialize"); return
        if kind == "raw":
            continue
        if payload.get("id") == seq:
            result = payload.get("result") or {}
            log("initialize ok, protocolVersion=%s caps=%s"
                % (result.get("protocolVersion"), json.dumps(result.get("agentCapabilities") or {})))
            caps = result

    # 2. session/new with our MCP server injected
    seq = 2
    await send({"jsonrpc": "2.0", "id": seq, "method": "session/new",
                "params": {"cwd": HERE, "mcpServers": [MCP_ENTRY]}})
    sid = None
    while sid is None:
        kind, payload = await next_frame()
        log("recv %s: %s" % (kind, json.dumps(payload, ensure_ascii=False)[:300] if isinstance(payload, dict) else str(payload)[:200]))
        if kind == "eof":
            log("EOF during session/new"); return
        if kind == "raw":
            continue
        if payload.get("id") == seq:
            if "error" in payload:
                log("session/new REJECTED: " + json.dumps(payload["error"], ensure_ascii=False))
                return
            result = payload.get("result") or {}
            sid = result.get("sessionId")
            log("session id: %s (cwd=%s, mcpServers accepted=%s)"
                % (sid, result.get("cwd"), "mcpServers" in json.dumps(result)))

    # 3. prompt the model to call the injected tool
    seq = 3
    await send({"jsonrpc": "2.0", "id": seq, "method": "session/prompt",
                "params": {"sessionId": sid,
                           "prompt": [{"type": "text",
                                       "text": "请调用 probe_echo 工具，参数 text 设为 hello-acp。然后告诉我工具返回了什么。"}]}})
    while True:
        kind, payload = await next_frame(timeout=180)
        if kind == "eof":
            log("EOF during prompt"); break
        if kind == "raw":
            log("raw: " + payload[:200]); continue
        method = payload.get("method")
        if payload.get("id") == seq:
            result = payload.get("result") or {}
            log("PROMPT DONE stopReason=%s" % result.get("stopReason"))
            break
        if method == "session/update":
            upd = payload.get("params") or {}
            log("update: %s %s" % (upd.get("update", {}).get("sessionUpdate"),
                                    json.dumps(upd, ensure_ascii=False)[:260]))
            continue
        log("other frame: " + json.dumps(payload, ensure_ascii=False)[:260])
        # answer unknown server requests generically
        if payload.get("method") and payload.get("id") is not None:
            await send({"jsonrpc": "2.0", "id": payload["id"], "result": {}})

    log("=== probe end ===")
    try:
        proc.terminate()
    except Exception:
        pass


if __name__ == "__main__":
    asyncio.run(run())
