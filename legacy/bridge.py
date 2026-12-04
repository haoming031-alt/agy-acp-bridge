"""Antigravity (agy) -> OpenAI-compatible local bridge.

Wraps the authenticated local ``agy`` CLI (which reuses the Antigravity
Desktop sign-in) as a small OpenAI-compatible HTTP endpoint so DeepTutor can
list it under Settings -> Providers as a custom connection:

    GET  /v1/models            -> agy models (cached 5 min)
    POST /v1/chat/completions  -> agy -p ... --output-format stream-json

Stdlib only. One subprocess per request; streaming relays text_delta chunks
as SSE. Conversation history is flattened into the prompt because agy's
headless mode is single-shot.
"""

from __future__ import annotations

import json
import os
import subprocess
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

AGY = os.path.join(os.environ.get("LOCALAPPDATA", ""), "agy", "bin", "agy.exe")
PORT = 8787
_LEGACY_DIR = os.path.dirname(os.path.abspath(__file__))
LOG_DIR = os.environ.get("DT_LOG_DIR") or os.path.join(_LEGACY_DIR, "logs")
LOG_PATH = os.path.join(LOG_DIR, "atg-bridge.log")
DEFAULT_MODEL = "gemini-4-neon-medium"
REQUEST_TIMEOUT = 300

_models_lock = threading.Lock()
_models_cache = {"at": 0.0, "ids": []}

_log_lock = threading.Lock()


def log(msg: str) -> None:
    try:
        with _log_lock:
            with open(LOG_PATH, "a", encoding="utf-8") as f:
                f.write(time.strftime("%Y-%m-%d %H:%M:%S ") + msg + "\n")
    except OSError:
        pass


def load_model_ids() -> list[str]:
    with _models_lock:
        if time.time() - _models_cache["at"] < 300 and _models_cache["ids"]:
            return list(_models_cache["ids"])
    try:
        proc = subprocess.run(
            [AGY, "models"],
            capture_output=True,
            timeout=90,
        )
        ids = []
        for raw in proc.stdout.decode("utf-8", "replace").splitlines():
            line = raw.strip()
            if not line or "\t" not in line:
                continue
            model_id = line.split("\t", 1)[0].strip()
            if model_id and not model_id.startswith("Fetching"):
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
        # tolerate a prefix like "agy/" and effortless ids mapped to defaults
        stripped = model.split("/", 1)[-1]
        if stripped in known:
            return stripped
    return DEFAULT_MODEL


def flatten_messages(messages: list[dict]) -> str:
    parts = []
    for msg in messages:
        role = str(msg.get("role") or "user")
        content = msg.get("content")
        if isinstance(content, list):
            content = "".join(
                part.get("text", "") for part in content if isinstance(part, dict)
            )
        content = str(content or "").strip()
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


def spawn_agy(prompt: str, model: str):
    return subprocess.Popen(
        [AGY, "-p", prompt, "--model", model, "--output-format", "stream-json"],
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
    )


def iter_events(proc):
    for raw in proc.stdout:
        line = raw.decode("utf-8", "replace").strip()
        if not line:
            continue
        try:
            event = json.loads(line)
        except ValueError:
            continue
        if isinstance(event, dict):
            yield event
    proc.stdout.close()


class Handler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"

    def log_message(self, fmt, *args):  # silence default stderr chatter
        pass

    def _send_json(self, code: int, payload: dict) -> None:
        body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
        self.send_response(code)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self):
        if self.path.rstrip("/") in ("/v1/models", "/models"):
            ids = load_model_ids()
            now = int(time.time())
            self._send_json(
                200,
                {
                    "object": "list",
                    "data": [
                        {"id": m, "object": "model", "created": now, "owned_by": "antigravity"}
                        for m in ids
                    ]
                    or [
                        {"id": DEFAULT_MODEL, "object": "model", "created": now, "owned_by": "antigravity"}
                    ],
                },
            )
        else:
            log("404 GET " + self.path)
            self._send_json(404, {"error": {"message": "not found"}})

    def do_POST(self):
        if self.path.rstrip("/") not in ("/v1/chat/completions", "/chat/completions"):
            log("404 POST " + self.path)
            self._send_json(404, {"error": {"message": "not found"}})
            return
        try:
            length = int(self.headers.get("Content-Length") or 0)
            body = json.loads(self.rfile.read(length).decode("utf-8"))
        except Exception:
            self._send_json(400, {"error": {"message": "invalid JSON body"}})
            return
        model = resolve_model(str(body.get("model") or ""))
        prompt = flatten_messages(body.get("messages") or [])
        stream = bool(body.get("stream"))
        n_tools = len(body.get("tools") or [])
        log("chat model=%s stream=%s tools=%d prompt_chars=%d" % (model, stream, n_tools, len(prompt)))
        try:
            proc = spawn_agy(prompt, model)
        except Exception as exc:  # noqa: BLE001
            self._send_json(502, {"error": {"message": "agy spawn failed: " + repr(exc)}})
            return

        if stream:
            self._stream_response(proc, model)
        else:
            self._blocking_response(proc, model)

    def _blocking_response(self, proc, model: str) -> None:
        text = ""
        usage = {}
        status = ""
        try:
            for event in iter_events(proc):
                if event.get("event") == "result":
                    result = event.get("result") or {}
                    status = str(result.get("status") or "")
                    text = str(result.get("response") or "") or text
                    usage = result.get("usage") or {}
        finally:
            try:
                proc.wait(timeout=15)
            except Exception:  # noqa: BLE001
                proc.kill()
        if status and status not in ("SUCCESS",):
            self._send_json(
                502,
                {"error": {"message": "agy result status " + status, "type": "agy_error"}},
            )
            return
        self._send_json(
            200,
            {
                "id": "chatcmpl-agy-" + str(int(time.time() * 1000)),
                "object": "chat.completion",
                "created": int(time.time()),
                "model": model,
                "choices": [
                    {
                        "index": 0,
                        "message": {"role": "assistant", "content": text},
                        "finish_reason": "stop",
                    }
                ],
                "usage": {
                    "prompt_tokens": usage.get("input_tokens", 0),
                    "completion_tokens": usage.get("output_tokens", 0),
                    "total_tokens": usage.get("input_tokens", 0)
                    + usage.get("output_tokens", 0),
                },
            },
        )

    def _stream_response(self, proc, model: str) -> None:
        self.send_response(200)
        self.send_header("Content-Type", "text/event-stream; charset=utf-8")
        self.send_header("Cache-Control", "no-cache")
        # Proper chunked framing: httpx/h11 (the OpenAI SDK transport) yields
        # nothing from an HTTP/1.1 body that carries neither Content-Length
        # nor Transfer-Encoding, even with Connection: close.
        self.send_header("Transfer-Encoding", "chunked")
        self.send_header("Connection", "close")
        self.close_connection = True
        self.end_headers()
        cid = "chatcmpl-agy-" + str(int(time.time() * 1000))
        created = int(time.time())

        def chunk(delta: dict, finish=None) -> bytes:
            # SSE framing REQUIRES the "data: " prefix — the OpenAI SDK's SSE
            # decoder silently drops bare JSON lines.
            return (
                "data: "
                + json.dumps(
                    {
                        "id": cid,
                        "object": "chat.completion.chunk",
                        "created": created,
                        "model": model,
                        "choices": [{"index": 0, "delta": delta, "finish_reason": finish}],
                    },
                    ensure_ascii=False,
                )
                + "\n\n"
            ).encode("utf-8")

        def send(payload: bytes) -> None:
            self.wfile.write(("%X\r\n" % len(payload)).encode("ascii") + payload + b"\r\n")

        try:
            send(chunk({"role": "assistant", "content": ""}))
            status = ""
            n_chunks = 0
            final_text = ""
            for event in iter_events(proc):
                kind = event.get("event")
                if kind == "step_update":
                    step = event.get("step_update") or {}
                    delta = step.get("text_delta")
                    if isinstance(delta, str) and delta:
                        final_text += delta
                        n_chunks += 1
                        send(chunk({"content": delta}))
                elif kind == "result":
                    result = event.get("result") or {}
                    status = str(result.get("status") or "")
                    final_text = result.get("response") or final_text
                    # The deltas already streamed the full answer; only fall
                    # back to the aggregate response when nothing streamed.
                    if result.get("response") and not n_chunks:
                        send(chunk({"content": str(result["response"])}))
            send(chunk({}, finish="stop"))
            send(b"data: [DONE]\n\n")
            self.wfile.write(b"0\r\n\r\n")
            self.wfile.flush()
            log(
                "stream done status=%s chunks=%d text=%s"
                % (status or "?", n_chunks, repr(final_text[:160]))
            )
        except (ConnectionAbortedError, BrokenPipeError):
            proc.kill()
            log("stream client aborted")
        finally:
            try:
                proc.wait(timeout=10)
            except Exception:  # noqa: BLE001
                proc.kill()


def main() -> None:
    server = ThreadingHTTPServer(("127.0.0.1", PORT), Handler)
    log("bridge listening on 127.0.0.1:%d, agy=%s" % (PORT, AGY))
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass


if __name__ == "__main__":
    main()
