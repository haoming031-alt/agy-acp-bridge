# agy-acp-bridge

An **OpenAI-compatible** local bridge for Google's **Antigravity CLI (`agy`)**, built on the official **Agent Client Protocol (ACP)**.

It lets any OpenAI-API client — e.g. [DeepTutor](https://github.com/HKUDS/DeepTutor) as a custom provider — use the Gemini models behind your logged-in `agy` CLI, **with real function calling**: the client's tools are injected into the ACP session as MCP tools, the model calls them natively, the caller executes them, and results flow back into the same session.

```
OpenAI client ──HTTP──▶ bridge ──ACP (JSON-RPC/stdio)──▶ agy acp ──▶ Gemini
                          │            session/new(mcpServers=[stub])
                          │            model: session/set_model
                          └── tool_calls ◀── native mcp__<tool> calls
                              role:"tool" continuation ──▶ result prompt
```

## What it solves

- No API key needed — reuses the local `agy` login (personal Google account).
- Real tool calling through the ACP session, not prompt emulation for the *call* side.
- `/v1/models` straight from `agy models`; per-request model selection.
- Pure **Python stdlib**. One machine, one user, binds `127.0.0.1` only.

## Requirements

- Windows (tested) with `agy` CLI installed and signed in (`irm https://antigravity.google/cli/install.ps1 | iex`)
- Python 3.10+ (any install; the bridge is stdlib-only)

## Run

```powershell
# defaults: port 8790, sessions/logs next to the script
python bridge2.py

# override port / python / log dir / sessions dir
$env:ATG_BRIDGE_PORT = "8787"
$env:DT_PYTHON = "C:\path\to\python.exe"     # used to spawn the MCP stub
$env:DT_LOG_DIR = "C:\path\to\logs"
$env:ATG_SESSIONS_DIR = "C:\path\to\sessions"
python bridge2.py
```

Use it from any OpenAI client:

```python
from openai import OpenAI
c = OpenAI(base_url="http://127.0.0.1:8790/v1", api_key="local-agy", timeout=420)

r = c.chat.completions.create(
    model="gemini-4-carbon-high",
    messages=[{"role": "user", "content": "北京今天天气怎么样？"}],
    tools=[{"type": "function", "function": {
        "name": "get_weather",
        "description": "Get current weather for a city",
        "parameters": {"type": "object",
                       "properties": {"city": {"type": "string"}},
                       "required": ["city"]},
    }}],
)
# -> finish_reason="tool_calls", function get_weather({"city": "北京"})

r2 = c.chat.completions.create(
    model="gemini-4-carbon-high",
    messages=[
        {"role": "user", "content": "北京今天天气怎么样？"},
        r.choices[0].message,
        {"role": "tool", "tool_call_id": r.choices[0].message.tool_calls[0].id,
         "content": "晴，25 度"},
    ],
)
# -> final answer built on the tool result
```

Streaming (`stream=True`) is supported end-to-end, including `delta.tool_calls`.

## How it works (verified protocol facts)

All facts below were established with the probes in `probes/` against `agy` 1.5.x — see `probes/acp_probe*.py` for the raw transcripts.

1. `initialize` `{protocolVersion: 1, clientCapabilities: {}}`
2. `session/new` `{cwd, mcpServers: [...], modelId}` — agy **launches the injected MCP servers** and the model calls their tools natively (`mcp__<tool>`), with no permission prompt. Model ids come from `agy models` (e.g. `gemini-4-carbon-high`; base ids without the effort suffix also work).
3. ⚠️ **`session/new`'s `modelId` is accepted but silently ignored** — the session stays on the default model. `session/set_model` `{sessionId, modelId}` is what actually switches it (confirmed by the `config_option_update` event and the model's own self-report). The bridge calls `set_model` right after `session/new`.
4. `session/prompt` `{sessionId, prompt: [{type: "text", text}]}` → `session/update` notifications until the request's response arrives with `stopReason` (`end_turn` = ok; `refused`/`cancelled` = failure).
   - `agent_message_chunk` → answer text
   - `tool_call` / `tool_call_update` → `{toolCallId, name: "mcp__<tool>", args}` (args include an agy-injected `toolSummary` field that must be stripped)
   - ⚠️ On continuation prompts agy **replays the previous turn's `tool_call` events** — the bridge dedupes by `toolCallId` and keeps a cursor over the per-session calls file, or the loop ping-pongs forever.
5. Tool execution model: the stub MCP server returns a sentinel ("result comes in the next message, end your turn"), the bridge returns OpenAI `tool_calls`, **the caller executes the real tool**, and the `role: "tool"` messages of the next request are rendered into the continuation `session/prompt`.

## Repository layout

| Path | Purpose |
|---|---|
| `bridge2.py` | The OpenAI-compatible HTTP server + ACP client (stdlib only) |
| `mcp_stub.py` | The stdio MCP server injected into each ACP session |
| `test_e2e.py` | End-to-end acceptance: plain chat, tool call round-trip, streaming (uses `openai`) |
| `probes/` | The one-off protocol probes that established the facts above |
| `legacy/bridge.py` | v1: headless `agy -p` wrapper, no tool calling (kept for reference) |

## Limitations

- One active ACP session at a time (new conversations replace the old one).
- Tool results are delivered as continuation prompts (the sentinel pattern), not as native MCP results.
- `usage` is zero-filled — ACP's `usage_update` only reports `used`/`size`.
- Turns occasionally take 40s+ on high-effort models; give clients a ≥420s timeout.
- Multimodal/image inputs are not forwarded.

## Disclaimer & compliance

This is an unofficial, personal-use community tool. It is not affiliated with or endorsed by Google.

Google's updated Antigravity terms of service (2026-12-01, following the account-ban controversy) explicitly allow calling the unmodified Antigravity harness from third-party interfaces, and their developer advocate summarized the rules for using Antigravity from other tools as:

> - Should not modify the harness or binary
> - Only use ACP or headless CLI -p method
> - Cannot use internal APIs
> - Do not pool quota across accounts

This bridge follows exactly that: it spawns the unmodified `agy acp` binary, speaks only ACP v1 (JSON-RPC) plus the documented `mcpServers` session parameter, never touches or extracts OAuth credentials, and binds to loopback for a single user. Do **not** use it to serve other people or resell access. If you want Google's own words: <https://antigravity.google/terms>.

## License

MIT
