"""A chat endpoint that behaves like an engine with a prefix cache, for harness tests and dry runs. **Not an engine.**

It reports ``usage.prompt_tokens_details.cached_tokens`` the way vLLM does with ``--enable-prefix-caching`` and
``--enable-prompt-tokens-details``: the number of prompt tokens (whole blocks of 16) that match the beginning of a
prompt it has seen before. Tokens are whitespace-separated words of the rendered messages: a model of the cache
behaviour, not of any tokenizer. Numbers from this server say something about the *harness* and about how prefix
sharing works in principle; they say nothing about a real engine's prefill time. The report
(``docs/injektion-cachekosten.md``) keeps the two apart.

It answers with the single word ``OK`` (the streamed answer has one content chunk), never limits anything, and binds
127.0.0.1 on an operating-system port (never 18000, 18102 or 18104).
"""

from __future__ import annotations

import json
import threading
import time
from collections import OrderedDict
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any

BLOCK = 16


def render_tokens(messages: list[Any]) -> list[str]:
    words: list[str] = []
    for message in messages:
        if not isinstance(message, dict):
            continue
        words.append(f"<{message.get('role')}>")
        content = message.get("content")
        if isinstance(content, list):
            content = " ".join(p.get("text", "") for p in content if isinstance(p, dict))
        if isinstance(content, str):
            words.extend(content.split())
        for call in message.get("tool_calls") or []:
            words.extend(json.dumps(call, sort_keys=True).split())
    return words


class PrefixCache:
    def __init__(self, capacity: int = 64) -> None:
        self._seen: OrderedDict[int, list[str]] = OrderedDict()
        self._capacity = capacity
        self._n = 0
        self._lock = threading.Lock()

    def lookup_and_store(self, tokens: list[str]) -> int:
        """Tokens of the longest known prefix, in whole blocks."""
        with self._lock:
            best = 0
            for known in self._seen.values():
                n = 0
                for a, b in zip(known, tokens):
                    if a != b:
                        break
                    n += 1
                best = max(best, n)
            self._n += 1
            self._seen[self._n] = tokens
            while len(self._seen) > self._capacity:
                self._seen.popitem(last=False)
        return best // BLOCK * BLOCK


class _Handler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"

    def log_message(self, *args: Any) -> None:  # silence
        return

    def do_GET(self) -> None:
        body = b'{"status":"ok"}'
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_POST(self) -> None:
        raw = self.rfile.read(int(self.headers.get("Content-Length") or 0))
        try:
            data = json.loads(raw)
        except ValueError:
            data = {}
        tokens = render_tokens(data.get("messages") or [])
        cached = self.server.cache.lookup_and_store(tokens)  # type: ignore[attr-defined]
        usage = {
            "prompt_tokens": len(tokens),
            "completion_tokens": 1,
            "total_tokens": len(tokens) + 1,
            "prompt_tokens_details": {"cached_tokens": cached},
        }
        self.server.requests.append({"prompt_tokens": len(tokens), "cached_tokens": cached})  # type: ignore[attr-defined]
        if data.get("stream"):
            self._stream(usage)
        else:
            body = json.dumps(
                {
                    "id": "sim",
                    "object": "chat.completion",
                    "model": data.get("model", "sim"),
                    "choices": [{"index": 0, "message": {"role": "assistant", "content": "OK"}, "finish_reason": "stop"}],
                    "usage": usage,
                }
            ).encode()
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

    def _stream(self, usage: dict[str, Any]) -> None:
        def event(obj: Any) -> bytes:
            return b"data: " + (obj if isinstance(obj, str) else json.dumps(obj)).encode() + b"\n\n"

        chunks = [
            {"id": "sim", "object": "chat.completion.chunk", "choices": [{"index": 0, "delta": {"role": "assistant"}}]},
            {"id": "sim", "object": "chat.completion.chunk", "choices": [{"index": 0, "delta": {"content": "OK"}}]},
            {"id": "sim", "object": "chat.completion.chunk", "choices": [{"index": 0, "delta": {}, "finish_reason": "stop"}]},
            {"id": "sim", "object": "chat.completion.chunk", "choices": [], "usage": usage},
        ]
        payload = b"".join(event(c) for c in chunks) + event("[DONE]")
        self.send_response(200)
        self.send_header("Content-Type", "text/event-stream")
        self.send_header("Content-Length", str(len(payload)))
        self.end_headers()
        self.wfile.write(payload)


class SimEngine:
    """Context manager: ``with SimEngine() as engine: engine.url``."""

    def __init__(self) -> None:
        self._server = ThreadingHTTPServer(("127.0.0.1", 0), _Handler)
        self._server.cache = PrefixCache()  # type: ignore[attr-defined]
        self._server.requests = []  # type: ignore[attr-defined]
        self._thread = threading.Thread(target=self._server.serve_forever, daemon=True, name="sim-engine")

    @property
    def url(self) -> str:
        return f"http://127.0.0.1:{self._server.server_address[1]}"

    @property
    def requests(self) -> list[dict[str, int]]:
        return self._server.requests  # type: ignore[attr-defined,no-any-return]

    def __enter__(self) -> SimEngine:
        self._thread.start()
        deadline = time.monotonic() + 5
        while time.monotonic() < deadline and not self._thread.is_alive():
            time.sleep(0.01)
        return self

    def __exit__(self, *exc: object) -> None:
        self._server.shutdown()
        self._server.server_close()
