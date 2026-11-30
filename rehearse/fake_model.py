#!/usr/bin/env python3
"""A fake OpenAI-compatible model endpoint for the rehearsal. Standard library only.

    fake_model.py --port 8399 --log requests.jsonl

Listens on 127.0.0.1 only and answers

    GET  /v1/models
    POST /v1/chat/completions      (streaming SSE and non-streaming)

deterministically: the answer to a request depends on nothing but the request, so two
runs of the same workload give the same transcripts:

    reply <N> to: <last user text>

N is the number of user messages in the request. A build that continues a stored chat sends
the stored history along, so "reply 3 to: ..." in a transcript proves that the build which
wrote that turn had read two earlier user turns from disk. Every request is also appended to
the log (one JSON object per line: the roles and texts the client sent) so the rehearsal can
check exactly which history a build sent.

Requests that are not a conversation turn (Hermes asks an auxiliary model for a session
title, for example) get the same treatment; the echoed text is cut to one short line.
No key is checked and nothing leaves the machine.
"""
from __future__ import annotations

import argparse
import json
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

MODEL = "rehearsal-model"
ECHO_LIMIT = 120
_lock = threading.Lock()
_log_path: str | None = None


def text_of(content) -> str:
    """The plain text of an OpenAI message content (a string or a list of parts)."""
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts = []
        for part in content:
            if isinstance(part, dict) and isinstance(part.get("text"), str):
                parts.append(part["text"])
            elif isinstance(part, str):
                parts.append(part)
        return "\n".join(parts)
    return ""


def one_line(text: str) -> str:
    text = " ".join(text.split())
    return text if len(text) <= ECHO_LIMIT else text[:ECHO_LIMIT] + "…"


def answer(body: dict) -> tuple[str, list[dict]]:
    """The reply text and the (role, text) list the client sent."""
    sent = []
    for message in body.get("messages") or []:
        if isinstance(message, dict):
            sent.append({"role": str(message.get("role")), "text": text_of(message.get("content"))})
    users = [m["text"] for m in sent if m["role"] == "user"]
    return f"reply {len(users)} to: {one_line(users[-1]) if users else '(nothing)'}", sent


def record(entry: dict) -> None:
    if not _log_path:
        return
    with _lock, open(_log_path, "a", encoding="utf-8") as handle:
        handle.write(json.dumps(entry, ensure_ascii=False) + "\n")


class Handler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"
    server_version = "rehearsal-model/1"

    def log_message(self, *_args) -> None:  # the JSONL log is the record
        pass

    def _json(self, status: int, payload: dict) -> None:
        data = json.dumps(payload).encode()
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def _path(self) -> str:
        path = self.path.split("?", 1)[0].rstrip("/")
        return path[3:] if path.startswith("/v1/") or path == "/v1" else path

    def do_GET(self) -> None:
        path = self._path()
        model = {"id": MODEL, "object": "model", "created": 0, "owned_by": "rehearsal",
                 "context_length": 131072, "context_window": 131072}
        if path == "/models":
            self._json(200, {"object": "list", "data": [model]})
        elif path == f"/models/{MODEL}":
            self._json(200, model)
        elif path in ("", "/health"):
            self._json(200, {"status": "ok"})
        else:
            self._json(404, {"error": {"message": f"no such path: {self.path}", "type": "not_found"}})
        record({"at": time.time(), "method": "GET", "path": self.path})

    def do_POST(self) -> None:
        length = int(self.headers.get("Content-Length") or 0)
        raw = self.rfile.read(length) if length else b""
        try:
            body = json.loads(raw or b"{}")
        except ValueError:
            body = None
        if self._path() != "/chat/completions" or not isinstance(body, dict):
            record({"at": time.time(), "method": "POST", "path": self.path, "refused": True})
            self._json(404, {"error": {"message": f"unsupported request: {self.path}", "type": "not_found"}})
            return
        reply, sent = answer(body)
        stream = bool(body.get("stream"))
        record({"at": time.time(), "method": "POST", "path": self.path, "model": body.get("model"),
                "stream": stream, "tools": len(body.get("tools") or []), "messages": sent, "reply": reply})
        prompt_tokens = sum(len(m["text"]) for m in sent) // 4 + 1
        usage = {"prompt_tokens": prompt_tokens, "completion_tokens": len(reply) // 4 + 1,
                 "total_tokens": prompt_tokens + len(reply) // 4 + 1}
        base = {"id": "chatcmpl-rehearsal", "created": int(time.time()), "model": body.get("model") or MODEL}
        if not stream:
            self._json(200, {**base, "object": "chat.completion", "usage": usage, "choices": [
                {"index": 0, "finish_reason": "stop", "message": {"role": "assistant", "content": reply}}]})
            return

        self.send_response(200)
        self.send_header("Content-Type", "text/event-stream")
        self.send_header("Cache-Control", "no-cache")
        self.send_header("Connection", "close")
        self.end_headers()
        self.close_connection = True

        def event(payload) -> None:
            data = payload if isinstance(payload, str) else json.dumps(payload)
            self.wfile.write(f"data: {data}\n\n".encode())
            self.wfile.flush()

        chunk = {**base, "object": "chat.completion.chunk"}
        event({**chunk, "choices": [{"index": 0, "delta": {"role": "assistant", "content": ""}, "finish_reason": None}]})
        half = max(1, len(reply) // 2)
        for piece in (reply[:half], reply[half:]):
            if piece:
                event({**chunk, "choices": [{"index": 0, "delta": {"content": piece}, "finish_reason": None}]})
        event({**chunk, "choices": [{"index": 0, "delta": {}, "finish_reason": "stop"}]})
        if (body.get("stream_options") or {}).get("include_usage"):
            event({**chunk, "choices": [], "usage": usage})
        event("[DONE]")


def main() -> None:
    global _log_path
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--port", type=int, default=8399)
    parser.add_argument("--log", default=None, help="append one JSON line per request to this file")
    args = parser.parse_args()
    _log_path = args.log
    server = ThreadingHTTPServer(("127.0.0.1", args.port), Handler)
    server.daemon_threads = True
    print(f"fake model on http://127.0.0.1:{server.server_address[1]}/v1 (model id: {MODEL})", flush=True)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass


if __name__ == "__main__":
    main()
