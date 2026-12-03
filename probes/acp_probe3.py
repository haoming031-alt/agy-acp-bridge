"""Probe 3: does the modelId param actually switch the model?

Part A (headless): agy -p --model X, ask the model its own id; compare.
Part B (ACP): session/new with modelId, dump the full result block
(models.currentModel / modes / configOptions), then set_model, then ask again.
"""

import asyncio
import json
import os
import time

AGY = os.path.join(os.environ.get("LOCALAPPDATA", ""), "agy", "bin", "agy.exe")
HERE = os.path.dirname(os.path.abspath(__file__))
LOG = os.path.join(HERE, "acp_probe3.log")
Q = "请只回答你当前运行的模型ID本身（形如 gemini-4-xxx-xxx），不要任何其他文字、解释或标点。"


def log(msg):
    with open(LOG, "a", encoding="utf-8") as f:
        f.write(time.strftime("%H:%M:%S ") + msg + "\n")


def headless(model):
    import subprocess
    cmd = [AGY, "-p", Q]
    if model:
        cmd += ["--model", model]
    cmd += ["--output-format", "stream-json"]
    p = subprocess.run(cmd, capture_output=True, timeout=180)
    answer = ""
    for line in p.stdout.decode("utf-8", "replace").splitlines():
        try:
            ev = json.loads(line)
        except ValueError:
            continue
        if ev.get("event") == "result":
            answer = str((ev.get("result") or {}).get("response") or "").strip()
    log("headless model=%-28s -> %r" % (model or "(default)", answer[:80]))
    return answer


async def acp_part():
    log("=== ACP part ===")
    proc = await asyncio.create_subprocess_exec(
        AGY, "acp", stdin=asyncio.subprocess.PIPE, stdout=asyncio.subprocess.PIPE,
        stderr=asyncio.subprocess.STDOUT, env={**os.environ, "PYTHONIOENCODING": "utf-8"}, cwd=HERE,
    )
    pending = bytearray()

    async def send(obj):
        proc.stdin.write((json.dumps(obj, ensure_ascii=False) + "\n").encode("utf-8"))
        await proc.stdin.drain()

    async def next_frame(timeout=120):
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
        updates = []
        while True:
            kind, payload = await next_frame()
            if kind == "eof":
                return None, updates
            if kind == "raw":
                continue
            if payload.get("id") == rid:
                return payload, updates
            if payload.get("method") == "session/update":
                upd = (payload.get("params") or {}).get("update") or {}
                updates.append(upd)
            elif payload.get("method") and payload.get("id") is not None:
                await send({"jsonrpc": "2.0", "id": payload["id"], "result": {}})

    await send({"jsonrpc": "2.0", "id": 1, "method": "initialize",
                "params": {"protocolVersion": 1, "clientCapabilities": {}}})
    r, _ = await wait_response(1)
    if not r or "error" in r:
        log("initialize failed"); return

    # session/new with carbon-high
    await send({"jsonrpc": "2.0", "id": 2, "method": "session/new",
                "params": {"cwd": HERE, "mcpServers": [], "modelId": "gemini-4-carbon-high"}})
    r, updates = await wait_response(2)
    res = (r or {}).get("result") or {}
    models = res.get("models") or {}
    log("session/new modelId=carbon-high -> currentModel=%r" % models.get("currentModel"))
    log("modes=%s" % json.dumps(res.get("modes"), ensure_ascii=False)[:400])
    log("configOptions=%s" % json.dumps(res.get("configOptions"), ensure_ascii=False)[:400])
    for u in updates:
        s = json.dumps(u, ensure_ascii=False)
        if "model" in s.lower():
            log("pre-prompt update mentioning model: " + s[:300])
    sid = res.get("sessionId")

    await send({"jsonrpc": "2.0", "id": 3, "method": "session/prompt",
                "params": {"sessionId": sid, "prompt": [{"type": "text", "text": Q}]}})
    r, updates = await wait_response(3)
    text = "".join((u.get("content") or {}).get("text", "")
                   for u in updates if u.get("sessionUpdate") == "agent_message_chunk")
    log("ACP ask after session/new(carbon) -> %r" % text.strip()[:80])

    # set_model to hydrogen-high then ask again
    await send({"jsonrpc": "2.0", "id": 4, "method": "session/set_model",
                "params": {"sessionId": sid, "modelId": "gemini-4-hydrogen-high"}})
    r, _ = await wait_response(4)
    log("set_model hydrogen -> %s" % json.dumps((r or {}).get("result") or (r or {}).get("error"), ensure_ascii=False)[:200])
    await send({"jsonrpc": "2.0", "id": 5, "method": "session/prompt",
                "params": {"sessionId": sid, "prompt": [{"type": "text", "text": Q}]}})
    r, updates = await wait_response(5)
    text = "".join((u.get("content") or {}).get("text", "")
                   for u in updates if u.get("sessionUpdate") == "agent_message_chunk")
    log("ACP ask after set_model(hydrogen) -> %r" % text.strip()[:80])
    for u in updates:
        s = json.dumps(u, ensure_ascii=False)
        if "model" in s.lower():
            log("post-set_model update mentioning model: " + s[:300])

    try:
        proc.terminate()
    except Exception:
        pass


def main():
    log("=== probe3 start ===")
    headless(None)
    headless("gemini-4-carbon-high")
    headless("gemini-4-hydrogen-high")
    asyncio.run(acp_part())
    log("=== probe3 end ===")


if __name__ == "__main__":
    main()
