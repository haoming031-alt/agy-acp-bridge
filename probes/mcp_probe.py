"""Tiny stdio MCP server for the ACP feasibility probe.

Logs every JSON-RPC line it receives to mcp_probe.log and offers one tool:
probe_echo(text). If agy launches this process per session/new(mcpServers=...)
and the model calls the tool, the log proves native client-injected tools work.
"""

import json
import os
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
LOG = os.path.join(HERE, "mcp_probe.log")


def log(msg):
    with open(LOG, "a", encoding="utf-8") as f:
        f.write(time.strftime("%H:%M:%S ") + msg + "\n")


def send(obj):
    sys.stdout.write(json.dumps(obj, ensure_ascii=False) + "\n")
    sys.stdout.flush()


def main():
    log("mcp probe server started, pid=%d" % os.getpid())
    for raw in sys.stdin:
        line = raw.strip()
        if not line:
            continue
        log("recv: " + line[:400])
        try:
            msg = json.loads(line)
        except ValueError:
            log("unparseable line")
            continue
        if not isinstance(msg, dict):
            continue
        method = msg.get("method")
        mid = msg.get("id")
        if method == "initialize":
            send({
                "jsonrpc": "2.0", "id": mid, "result": {
                    "protocolVersion": "2025-06-18",
                    "capabilities": {"tools": {}},
                    "serverInfo": {"name": "dt-tools", "version": "0.1.0"},
                }
            })
        elif method == "notifications/initialized":
            pass
        elif method == "tools/list":
            send({
                "jsonrpc": "2.0", "id": mid, "result": {
                    "tools": [{
                        "name": "probe_echo",
                        "description": "Probe tool: echoes text back. Use to test tool calling.",
                        "inputSchema": {
                            "type": "object",
                            "properties": {"text": {"type": "string"}},
                            "required": ["text"],
                        },
                    }]
                }
            })
        elif method == "tools/call":
            params = msg.get("params") or {}
            name = params.get("name")
            args = params.get("arguments") or {}
            log("TOOLS/CALL name=%s args=%s" % (name, json.dumps(args, ensure_ascii=False)))
            text = str(args.get("text", ""))
            with open(os.path.join(HERE, "mcp_called.json"), "w", encoding="utf-8") as f:
                json.dump({"name": name, "arguments": args, "at": time.time()}, f, ensure_ascii=False)
            send({
                "jsonrpc": "2.0", "id": mid, "result": {
                    "content": [{"type": "text", "text": "PROBE_OK: " + text}],
                    "isError": False,
                }
            })
        elif method == "ping":
            send({"jsonrpc": "2.0", "id": mid, "result": {}})
        elif mid is not None:
            send({"jsonrpc": "2.0", "id": mid, "result": {}})


if __name__ == "__main__":
    main()
