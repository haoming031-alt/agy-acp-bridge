"""Probe 4: does `agy` accept ACP image parts, and in WHICH exact shape?

Background (measured, recorded in v2/README.md):
  * bridge2.py drops every image: `_content_text()` only keeps `{type:"text"}`
    and `session/prompt` only ever sends `[{"type":"text","text":...}]`.
  * agy's `initialize` result advertises
    `promptCapabilities: {"image": true, "audio": false, "embeddedContext": true}`,
    so the protocol claims images are supported - but the *exact* wire shape has
    never been measured, and ACP v1's reference shape
    `{"type":"image","data":<base64>,"mimeType":"image/png"}` is only a
    reference, not a fact about this build.
  * agy hard-caps one `session/prompt` at ~170 KB of UTF-8 text and answers with
    `<truncated N bytes>` in the prompt when you cross it. Whether base64 image
    bytes count toward that cap is unknown and decides how the bridge budgets.

What this probe does (every number below is printed, nothing is assumed):

  1. builds a solid green PNG with struct + zlib by hand (no PIL anywhere);
  2. initialize -> session/new (mcpServers: []) -> session/prompt with one text
     part ("这张图是什么颜色？只答颜色名。") + one image part in candidate shape
     #1; on a JSON-RPC error it walks the usual variants until one is accepted
     AND the model names the colour;
  3. re-runs the winning shape with a RED image: if the answer flips to red the
     image really reached the model (a shape that is merely *accepted* but
     silently ignored would answer "green" again or refuse to look);
  4. byte wall x image: ~50 KB of text + one ~300 KB image in the winning shape,
     and a control turn of ~290 KB of text with NO image. A tail marker sits at
     the very end of the text, so "marker missing" == "tail was truncated".

Usage:

    python E:\\DeepTutor\\atg-bridge\\probes\\acp_probe4.py            # everything
    python ...\\acp_probe4.py --only variants                          # just step 2
    python ...\\acp_probe4.py --shape mimeType                         # pin a shape

Log: probes/acp_probe4.log (append). Stdlib only.
"""

from __future__ import annotations

import asyncio
import base64
import json
import os
import random
import struct
import sys
import time
import zlib

AGY = os.path.join(os.environ.get("LOCALAPPDATA", ""), "agy", "bin", "agy.exe")
HERE = os.path.dirname(os.path.abspath(__file__))
LOG = os.path.join(HERE, "acp_probe4.log")

QUESTION = "这张图是什么颜色？只答颜色名。"
GREEN = (0, 160, 70)
RED = (200, 30, 30)


# --------------------------------------------------------------------------- #
# logging
# --------------------------------------------------------------------------- #

def log(msg: str) -> None:
    line = time.strftime("%H:%M:%S ") + msg
    print(line, flush=True)
    try:
        with open(LOG, "a", encoding="utf-8") as f:
            f.write(line + "\n")
    except OSError:
        pass


# --------------------------------------------------------------------------- #
# hand-built PNG (struct + zlib, no PIL)
# --------------------------------------------------------------------------- #

def _chunk(tag: bytes, data: bytes) -> bytes:
    """One PNG chunk: length + tag + data + crc32(tag+data)."""
    return (
        struct.pack(">I", len(data))
        + tag
        + data
        + struct.pack(">I", zlib.crc32(tag + data) & 0xFFFFFFFF)
    )


def make_png(width: int, height: int, rgb: tuple[int, int, int],
             noise: int = 0, seed: int = 7) -> bytes:
    """A truecolour (8-bit RGB, filter 0) PNG of one flat colour.

    `noise` adds +-N per channel so the IDAT cannot be compressed away: that is
    how a *real* ~300 KB image is produced without padding tricks (a solid
    64x64 green square compresses to ~90 bytes and would not test the byte wall
    at all). The colour stays visually the requested one.
    """
    rnd = random.Random(seed)
    raw = bytearray()
    for _y in range(height):
        raw.append(0)  # filter type 0 (None) for this scanline
        if noise <= 0:
            raw.extend(bytes(rgb) * width)
        else:
            for _x in range(width):
                raw.extend(
                    bytes(max(0, min(255, c + rnd.randint(-noise, noise))) for c in rgb)
                )
    ihdr = struct.pack(">IIBBBBB", width, height, 8, 2, 0, 0, 0)
    idat = zlib.compress(bytes(raw), 6)
    return (
        b"\x89PNG\r\n\x1a\n"
        + _chunk(b"IHDR", ihdr)
        + _chunk(b"IDAT", idat)
        + _chunk(b"IEND", b"")
    )


def png_b64(png: bytes) -> str:
    return base64.b64encode(png).decode("ascii")


# --------------------------------------------------------------------------- #
# candidate image-part shapes
# --------------------------------------------------------------------------- #

def _data_url(b64: str, mime: str = "image/png") -> str:
    return "data:%s;base64,%s" % (mime, b64)


#: (name, part) in the order they are tried. The first entry is ACP v1's
#: reference shape as quoted in the task; the rest are the usual deviations.
SHAPES = [
    ("mimeType", lambda b: {"type": "image", "data": b, "mimeType": "image/png"}),
    ("mime_type", lambda b: {"type": "image", "data": b, "mime_type": "image/png"}),
    ("base64-key", lambda b: {"type": "image", "base64": b, "mimeType": "image/png"}),
    ("data-url", lambda b: {"type": "image", "data": _data_url(b), "mimeType": "image/png"}),
    ("anthropic-source", lambda b: {
        "type": "image",
        "source": {"type": "base64", "media_type": "image/png", "data": b},
    }),
    ("image_url", lambda b: {"type": "image_url", "image_url": {"url": _data_url(b)}}),
]
SHAPE_BY_NAME = {name: fn for name, fn in SHAPES}


# --------------------------------------------------------------------------- #
# minimal ACP client
# --------------------------------------------------------------------------- #

class Acp:
    """One `agy acp` process. `turn()` returns the finished turn's text."""

    def __init__(self, tag: str):
        self.tag = tag
        self.proc = None
        self.pending = bytearray()
        self.seq = 0
        self.sid = ""
        self.init_result: dict = {}

    async def start(self) -> None:
        self.proc = await asyncio.create_subprocess_exec(
            AGY, "acp",
            stdin=asyncio.subprocess.PIPE,
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.STDOUT,
            cwd=HERE,
            env={**os.environ, "PYTHONIOENCODING": "utf-8", "PYTHONUNBUFFERED": "1"},
        )
        self.init_result = await self.rpc("initialize", {
            "protocolVersion": 1, "clientCapabilities": {},
        })
        created = await self.rpc("session/new", {
            "cwd": HERE, "mcpServers": [], "modelId": "",
        })
        self.sid = str(created.get("sessionId") or "")
        caps = self.init_result.get("promptCapabilities")
        if caps is None:
            caps = (self.init_result.get("agentCapabilities") or {}).get("promptCapabilities")
        log("[%s] initialize promptCapabilities=%s" % (self.tag, json.dumps(caps, ensure_ascii=False)))
        log("[%s] initialize result keys=%s" % (
            self.tag, json.dumps(sorted(self.init_result.keys()), ensure_ascii=False)))
        log("[%s] initialize result=%s" % (
            self.tag, json.dumps(self.init_result, ensure_ascii=False)[:900]))
        log("[%s] session/new sid=%s" % (self.tag, self.sid or "<none>"))
        if not self.sid:
            raise RuntimeError("session/new returned no sessionId")

    async def send(self, obj: dict) -> None:
        assert self.proc is not None and self.proc.stdin is not None
        self.proc.stdin.write((json.dumps(obj, ensure_ascii=False) + "\n").encode("utf-8"))
        await self.proc.stdin.drain()

    async def _next(self, timeout: float):
        deadline = time.time() + timeout
        while True:
            if b"\n" in self.pending:
                cut = self.pending.find(b"\n")
                line = bytes(self.pending[:cut])
                del self.pending[: cut + 1]
                text = line.decode("utf-8", "replace").strip()
                if not text:
                    continue
                if text[0] == "{":
                    try:
                        return ("frame", json.loads(text))
                    except ValueError:
                        return ("raw", text)
                return ("raw", text)
            left = deadline - time.time()
            if left <= 0:
                return ("timeout", None)
            try:
                chunk = await asyncio.wait_for(self.proc.stdout.read(65536), left)
            except asyncio.TimeoutError:
                return ("timeout", None)
            if not chunk:
                return ("eof", None)
            self.pending.extend(chunk)

    async def rpc(self, method: str, params: dict, timeout: float = 180.0) -> dict:
        """Send a request, return its result (raises on a JSON-RPC error)."""
        self.seq += 1
        rid = self.seq
        await self.send({"jsonrpc": "2.0", "id": rid, "method": method, "params": params})
        while True:
            kind, payload = await self._next(timeout)
            if kind != "frame":
                raise RuntimeError("no response to %s (%s)" % (method, kind))
            if payload.get("id") == rid and "method" not in payload:
                if "error" in payload:
                    raise RpcError(payload["error"])
                result = payload.get("result")
                return result if isinstance(result, dict) else {}
            if payload.get("method") and payload.get("id") is not None:
                # agent -> client request (permission, elicitation): answer empty.
                await self.send({"jsonrpc": "2.0", "id": payload["id"], "result": {}})

    async def turn(self, parts: list[dict], timeout: float = 240.0) -> dict:
        """session/prompt with `parts`; drains updates until the response."""
        self.seq += 1
        rid = self.seq
        await self.send({
            "jsonrpc": "2.0", "id": rid, "method": "session/prompt",
            "params": {"sessionId": self.sid, "prompt": parts},
        })
        text: list[str] = []
        thoughts: list[str] = []
        raw_say: list[str] = []
        while True:
            kind, payload = await self._next(timeout)
            if kind == "timeout":
                return {"text": "".join(text), "thoughts": "".join(thoughts),
                        "stop": "", "error": "timeout after %.0fs" % timeout,
                        "raw": raw_say}
            if kind in ("eof", "raw"):
                raw_say.append(str(payload)[:300])
                if kind == "eof":
                    return {"text": "".join(text), "thoughts": "".join(thoughts),
                            "stop": "", "error": "agy closed its output", "raw": raw_say}
                continue
            if payload.get("id") == rid and "method" not in payload:
                if "error" in payload:
                    return {"text": "".join(text), "thoughts": "".join(thoughts),
                            "stop": "", "error": "rpc: " + json.dumps(payload["error"], ensure_ascii=False),
                            "raw": raw_say}
                result = payload.get("result") or {}
                stop = str(result.get("stopReason") or result.get("stop_reason") or "")
                return {"text": "".join(text), "thoughts": "".join(thoughts),
                        "stop": stop, "error": "", "raw": raw_say}
            method = str(payload.get("method") or "")
            if method == "session/update":
                update = (payload.get("params") or {}).get("update") or {}
                kind2 = str(update.get("sessionUpdate") or update.get("type") or "")
                piece = ""
                content = update.get("content")
                if isinstance(content, dict):
                    piece = str(content.get("text") or "")
                elif isinstance(content, str):
                    piece = content
                if kind2 == "agent_message_chunk":
                    text.append(piece)
                elif kind2 == "agent_thought_chunk":
                    thoughts.append(piece)
                continue
            if method and payload.get("id") is not None:
                await self.send({"jsonrpc": "2.0", "id": payload["id"], "result": {}})

    async def close(self) -> None:
        proc = self.proc
        self.proc = None
        if proc is None:
            return
        try:
            if proc.stdin is not None:
                proc.stdin.close()
        except Exception:  # noqa: BLE001
            pass
        try:
            await asyncio.wait_for(proc.wait(), 5.0)
        except (asyncio.TimeoutError, TimeoutError):
            try:
                proc.kill()
            except OSError:
                pass
            try:
                await asyncio.wait_for(proc.wait(), 5.0)
            except (asyncio.TimeoutError, TimeoutError):
                pass


class RpcError(Exception):
    def __init__(self, error):
        super().__init__(json.dumps(error, ensure_ascii=False))
        self.error = error


# --------------------------------------------------------------------------- #
# answer classification
# --------------------------------------------------------------------------- #

GREEN_WORDS = ("green", "绿")
RED_WORDS = ("red", "红")
BLIND_WORDS = (
    "无法看到", "看不到", "没有图片", "没有收到图片", "未收到图片", "无法查看",
    "cannot see", "can't see", "no image", "not see an image", "unable to view",
    "no attached", "don't see", "do not see",
)


def classify(text: str) -> str:
    lowered = (text or "").lower()
    if any(word in lowered for word in GREEN_WORDS):
        return "green"
    if any(word in lowered for word in RED_WORDS):
        return "red"
    if any(word in lowered for word in BLIND_WORDS):
        return "blind"
    return "other"


# --------------------------------------------------------------------------- #
# steps
# --------------------------------------------------------------------------- #

def green_png_small() -> bytes:
    return make_png(64, 64, GREEN)


def green_png_big() -> bytes:
    """~300 KB of real (barely compressible) green pixels: 432x432 RGB + noise.

    Measured on this build: 432*432*3 = 559,872 raw bytes of +-6 noise compress
    to ~295 KB, i.e. a genuinely large PNG rather than an inflated header.
    """
    return make_png(432, 432, GREEN, noise=6)


async def try_shape(name: str, builder) -> dict:
    """One fresh agy process: text + image in `builder` shape."""
    png = green_png_small()
    b64 = png_b64(png)
    img_part = builder(b64)
    tag = "shape:" + name
    log("[%s] part=%s (%d b64 chars)" % (tag, json.dumps(
        {k: (v[:24] + "..." if isinstance(v, str) and len(v) > 24 else v)
         for k, v in img_part.items() if k != "source"}, ensure_ascii=False), len(b64)))
    acp = Acp(tag)
    try:
        await acp.start()
        result = await acp.turn([
            {"type": "text", "text": QUESTION},
            img_part,
        ])
    except RpcError as exc:
        log("[%s] initialize/session REJECTED: %s" % (tag, exc))
        return {"shape": name, "accepted": False, "error": str(exc), "answer": "", "verdict": "schema"}
    except Exception as exc:  # noqa: BLE001
        log("[%s] failed: %r" % (tag, exc))
        return {"shape": name, "accepted": False, "error": repr(exc), "answer": "", "verdict": "error"}
    finally:
        await acp.close()

    verdict = classify(result["text"])
    log("[%s] stop=%s err=%s verdict=%s answer=%r"
        % (tag, result["stop"] or "?", result["error"] or "-", verdict, result["text"][:200]))
    if result["thoughts"]:
        log("[%s] thoughts=%r" % (tag, result["thoughts"][:200]))
    return {
        "shape": name,
        "accepted": not result["error"],
        "error": result["error"],
        "answer": result["text"],
        "stop": result["stop"],
        "verdict": verdict,
    }


async def control_red(builder) -> dict:
    """Same shape, RED image: the answer must flip to red."""
    b64 = png_b64(make_png(64, 64, RED))
    tag = "control:red"
    acp = Acp("control-red")
    try:
        await acp.start()
        result = await acp.turn([
            {"type": "text", "text": QUESTION},
            builder(b64),
        ])
    except Exception as exc:  # noqa: BLE001
        log("[%s] failed: %r" % (tag, exc))
        return {"verdict": "error", "answer": "", "error": repr(exc)}
    finally:
        await acp.close()
    verdict = classify(result["text"])
    log("[%s] verdict=%s answer=%r" % (tag, verdict, result["text"][:200]))
    return {"verdict": verdict, "answer": result["text"], "error": result["error"]}


def wall_text(filler_chars: int, tail_marker: str) -> str:
    """Instruction first, filler in the middle, marker as the VERY LAST bytes.

    If agy chops the tail the marker disappears, which is exactly the signal
    this probe needs (the model then cannot echo it).
    """
    sentence = "这是用于占满上下文窗口的历史填充内容，请忽略这一句。"
    body = sentence * (filler_chars // len(sentence) + 1)
    return (
        "指令：只做两件事，不要其他内容。"
        "(1) 原样输出填充内容最末尾的标记（形如 " + tail_marker + "）。"
        "(2) 如果上文出现形如 <truncated ...> 的标记，把它原样抄出来；没有就写 NONE。\n\n"
        + body
        + "\n" + tail_marker
    )


def truncation_seen(text: str, tail_marker: str) -> dict:
    lowered = (text or "").lower()
    return {
        "marker_echoed": tail_marker in (text or ""),
        "truncated_literal": "<truncated" in lowered,
        "mentions_truncation": any(w in lowered for w in ("截断", "truncat")),
    }


async def wall_with_image(builder, text_bytes: int, img_bytes_target: int) -> dict:
    """~N KB of text + one big image, in the winning shape."""
    png = green_png_big()
    b64 = png_b64(png)
    text = wall_text(text_bytes // 3, "END-MARK-2")  # CJK ~3 bytes/char
    tag = "wall:image"
    log("[%s] png=%d bytes b64=%d chars text=%d bytes"
        % (tag, len(png), len(b64), len(text.encode("utf-8"))))
    acp = Acp("wall-image")
    try:
        await acp.start()
        started = time.time()
        result = await acp.turn([
            {"type": "text", "text": text},
            builder(b64),
        ], timeout=300.0)
    except Exception as exc:  # noqa: BLE001
        log("[%s] failed: %r" % (tag, exc))
        return {"error": repr(exc)}
    finally:
        await acp.close()
    flags = truncation_seen(result["text"], "END-MARK-2")
    log("[%s] %.1fs stop=%s err=%s %s answer=%r"
        % (tag, time.time() - started, result["stop"] or "?", result["error"] or "-",
           json.dumps(flags, ensure_ascii=False), result["text"][:300]))
    return {"flags": flags, "answer": result["text"], "error": result["error"],
            "text_bytes": len(text.encode("utf-8")), "b64_bytes": len(b64)}


async def wall_text_only(text_bytes: int) -> dict:
    """Control: the same kind of text with NO image (must hit the wall)."""
    text = wall_text(text_bytes // 3, "END-MARK-3")
    tag = "wall:text-only"
    log("[%s] text=%d bytes (no image)" % (tag, len(text.encode("utf-8"))))
    acp = Acp("wall-text")
    try:
        await acp.start()
        started = time.time()
        result = await acp.turn([{"type": "text", "text": text}], timeout=300.0)
    except Exception as exc:  # noqa: BLE001
        log("[%s] failed: %r" % (tag, exc))
        return {"error": repr(exc)}
    finally:
        await acp.close()
    flags = truncation_seen(result["text"], "END-MARK-3")
    log("[%s] %.1fs stop=%s err=%s %s answer=%r"
        % (tag, time.time() - started, result["stop"] or "?", result["error"] or "-",
           json.dumps(flags, ensure_ascii=False), result["text"][:300]))
    return {"flags": flags, "answer": result["text"], "error": result["error"],
            "text_bytes": len(text.encode("utf-8"))}


# --------------------------------------------------------------------------- #
# main
# --------------------------------------------------------------------------- #

async def main() -> int:
    only = "--only"
    scope = ""
    if only in sys.argv:
        idx = sys.argv.index(only)
        if idx + 1 < len(sys.argv):
            scope = sys.argv[idx + 1]
    pinned = ""
    if "--shape" in sys.argv:
        idx = sys.argv.index("--shape")
        if idx + 1 < len(sys.argv):
            pinned = sys.argv[idx + 1]

    log("=== probe4 start (agy=%s) ===" % AGY)
    if not os.path.isfile(AGY):
        log("agy not found at %s" % AGY)
        return 2

    # -- step 1: the hand-built PNG really is a PNG ------------------------ #
    if not scope or scope == "png":
        png = green_png_small()
        big = green_png_big()
        log("[png] small=%d bytes sig=%r big=%d bytes"
            % (len(png), png[:8], len(big)))
        try:
            import hashlib
            log("[png] sha1 small=%s big=%s"
                % (hashlib.sha1(png).hexdigest()[:12], hashlib.sha1(big).hexdigest()[:12]))
        except Exception:  # noqa: BLE001
            pass
        check = make_png(1, 1, GREEN)
        log("[png] 1x1 sanity=%d bytes (struct layout verified by zlib round-trip below)"
            % len(check))
        raw = zlib.decompress(png[png.index(b"IDAT") + 4: png.index(b"IDAT") + 4
                                  + struct.unpack(">I", png[png.index(b"IDAT") - 4:
                                                            png.index(b"IDAT")])[0]])
        log("[png] 64x64 IDAT inflates to %d bytes (expected %d = 64*(1+64*3))"
            % (len(raw), 64 * (1 + 64 * 3)))

    # -- step 2: which shape does agy accept? ------------------------------ #
    worked = []
    if not scope or scope == "variants":
        candidates = [(pinned, SHAPE_BY_NAME[pinned])] if pinned else SHAPES
        if pinned and pinned not in SHAPE_BY_NAME:
            log("[variants] unknown shape %r; have %s" % (pinned, list(SHAPE_BY_NAME)))
            return 2
        for name, builder in candidates:
            result = await try_shape(name, builder)
            if result["accepted"] and result["verdict"] in ("green", "other"):
                # "other" still means the schema went through; the model may just
                # be chatty. Record it, and keep going only if it did not see green.
                if result["verdict"] == "green":
                    worked.append(name)
                    log("[variants] ACCEPTED + correct colour -> %s" % name)
                    break
                log("[variants] accepted but answer was not 'green' -> %s" % name)
                worked.append(name + "?")
        log("[variants] summary: %s" % (", ".join(worked) if worked else "none accepted"))
        if not worked:
            log("[variants] CONCLUSION: every candidate image part was rejected")
            return 1
    else:
        # follow-up steps need the shape that worked; default to the reference.
        worked = [pinned or "mimeType"]

    winner = pinned or worked[0].rstrip("?")
    builder = SHAPE_BY_NAME[winner]
    log("[step3] using shape %r for the remaining steps" % winner)

    # -- step 3: red control ---------------------------------------------- #
    if not scope or scope == "control":
        red = await control_red(builder)
        if red["verdict"] == "red":
            log("[control] PASS: the image really reaches the model (answer flipped to red)")
        else:
            log("[control] WARN: answer did not flip to red (%s) -> the shape may be "
                "accepted-but-ignored" % red["verdict"])

    # -- step 4a: 50 KB text + ~300 KB image ------------------------------- #
    if not scope or scope == "wall":
        with_img = await wall_with_image(builder, 50_000, 300_000)
        # -- step 4b: control, ~290 KB of text and no image ---------------- #
        text_only = await wall_text_only(290_000)
        log("=== byte wall conclusion ===")
        if with_img.get("flags") and text_only.get("flags"):
            wi = with_img["flags"]
            to = text_only["flags"]
            log("  50KB text + %d KB image : marker_echoed=%s truncated_literal=%s"
                % (with_img.get("b64_bytes", 0) // 1024, wi["marker_echoed"], wi["truncated_literal"]))
            log("  %d KB text, no image      : marker_echoed=%s truncated_literal=%s"
                % (text_only.get("text_bytes", 0) // 1024, to["marker_echoed"], to["truncated_literal"]))
            if wi["marker_echoed"] and not wi["truncated_literal"] and not to["marker_echoed"]:
                log("  VERDICT: image base64 does NOT count toward the 170KB text wall")
            elif wi["truncated_literal"] or not wi["marker_echoed"]:
                log("  VERDICT: image bytes DO count (or the image alone blew the cap)")
            else:
                log("  VERDICT: inconclusive - read the answers above")

    log("=== probe4 end ===")
    return 0


if __name__ == "__main__":
    sys.exit(asyncio.run(main()))
