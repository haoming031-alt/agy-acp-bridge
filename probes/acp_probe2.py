"""Probe 2: how does agy ACP select the model per session?"""

import asyncio
import json
import os
import time

AGY = os.path.join(os.environ.get("LOCALAPPDATA", ""), "agy", "bin", "agy.exe")
HERE = os.path.dirname(os.path.abspath(__file__))
LOG = os.path.join(HERE, "acp_probe2.log")


def log(msg):
    with open(LOG, "a", encoding="utf-8") as f:
        f.write(time.strftime("%H:%M:%S ") + msg + "\n")


async def run():
    log("=== probe2 start ===")
    proc = await asyncio.create_subprocess_exec(
        AGY, "acp", stdin=asyncio.subprocess.PIPE, stdout=asyncio.subprocess.PIPE,
        stderr=asyncio.subprocess.STDOUT, env={**os.environ, "PYTHONIOENCODING": "utf-8"}, cwd=HERE,
    )
    pending = bytearray()

    async def send(obj):
        proc.stdin.write((json.dumps(obj, ensure_ascii=False) + "\n").encode("utf-8"))
        await proc.stdin.drain()

    async def next_frame(timeout=60):
        nonlocal pending
        while True:
            if b"\n" in pending:
                b = pending.find(b"\n")
                line = bytes(pending[:b]); del pending[: b + 1]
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

    async def wait_response(rid):
        while True:
            kind, payload = await next_frame()
            if kind == "eof":
                return None
            if kind == "raw":
                continue
            if payload.get("id") == rid:
                return payload
            if payload.get("method") == "session/update":
                upd = (payload.get("params") or {}).get("update") or {}
                log("  update: " + str(upd.get("sessionUpdate")))
            elif payload.get("method") and payload.get("id") is not None:
                log("  server req: " + str(payload.get("method")))
                await send({"jsonrpc": "2.0", "id": payload["id"], "result": {}})

    # initialize
    await send({"jsonrpc": "2.0", "id": 1, "method": "initialize",
                "params": {"protocolVersion": 1, "clientCapabilities": {}}})
    r = await wait_response(1)
    log("initialize ok")

    # session/new WITH modelId
    await send({"jsonrpc": "2.0", "id": 2, "method": "session/new",
                "params": {"cwd": HERE, "mcpServers": [], "modelId": "gemini-4-neon-low"}})
    r = await wait_response(2)
    if r and "error" in r:
        log("session/new with modelId REJECTED: " + json.dumps(r["error"], ensure_ascii=False)[:200])
    elif r:
        res = r.get("result") or {}
        log("session/new with modelId ACCEPTED. keys: " + ",".join(res.keys()))
        models = res.get("models") or {}
        log("models block: currentModel=%s available=%d" % (
            models.get("currentModel"), len(models.get("availableModels") or [])))
    else:
        log("no response for session/new")

    # try session/set_model if there is a session
    sid = (r.get("result") or {}).get("sessionId") if r else None
    if sid:
        await send({"jsonrpc": "2.0", "id": 3, "method": "session/set_model",
                    "params": {"sessionId": sid, "modelId": "gemini-4-hydrogen-high"}})
        r2 = await wait_response(3)
        if r2 is None:
            log("no response to set_model")
        elif "error" in r2:
            log("set_model error: " + json.dumps(r2["error"], ensure_ascii=False)[:200])
        else:
            log("set_model ACCEPTED: " + json.dumps(r2.get("result"), ensure_ascii=False)[:200])

    log("=== probe2 end ===")
    try:
        proc.terminate()
    except Exception:
        pass


if __name__ == "__main__":
    asyncio.run(run())
