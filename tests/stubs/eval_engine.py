"""Scripted engine for the eval harness tests: it answers from a function of the prompt, so tests control right and wrong.

``decide(prompt, headers)`` returns what the stub does with one request:

* a ``str``: the answer text (streamed in two pieces, finish ``stop``, usage included);
* ``Fault("http", 500)``: HTTP error status; ``Fault("rst")`` / ``Fault("fin")``: connection reset / orderly close after the
  first event; ``Fault("nodone")``: the stream ends cleanly without ``finish_reason``; ``Fault("length", text)``: finish
  ``length`` with ``text``; ``Fault("tokens", n, text)``: a normal finish with ``n`` completion tokens (runaway);
  ``Fault("error")``: an SSE error event.

The stub can play the gateway: ``applied`` is sent as ``X-Gateway-Applied``, the request id is echoed, and ``on_request``
(called with the request id, the headers and the prompt) can write lines into a log file, like the gateway does.
"""

from __future__ import annotations

import json
import threading
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

from tests.stubs.common import ClientGone, StubHandler, ThreadedStub


@dataclass(frozen=True)
class Fault:
    kind: str
    arg: Any = None
    text: str = "partial"


Decision = str | Fault


def last_user(body: dict[str, Any]) -> str:
    for message in reversed(body.get("messages") or []):
        if message.get("role") == "user":
            return str(message.get("content"))
    return ""


class EvalHandler(StubHandler):
    stub: "EvalEngine"

    def do_POST(self) -> None:
        data = self.read_body()
        record = self.record(data)
        try:
            body = json.loads(data.decode("utf-8"))
            prompt = last_user(body)
            rid = record.headers.get("x-request-id", "")
            if self.stub.on_request:
                self.stub.on_request(rid, record.headers, prompt)
            decision = self.stub.decide(prompt, record.headers)
            extra = {"X-Request-Id": rid}
            if self.stub.applied is not None:
                extra["X-Gateway-Applied"] = self.stub.applied
            if isinstance(decision, Fault) and decision.kind == "http":
                self.send_json(int(decision.arg or 500), {"error": {"message": "stub", "type": "stub_error"}}, extra)
                return
            self._stream(decision, extra)
        except ClientGone:
            self.close_connection = True

    def _stream(self, decision: Decision, extra: dict[str, str]) -> None:
        head = ["HTTP/1.1 200 OK", "Content-Type: text/event-stream", "Transfer-Encoding: chunked"]
        head += [f"{k}: {v}" for k, v in extra.items()]
        self.write(("\r\n".join(head) + "\r\n\r\n").encode("latin-1"))

        def chunk(delta: dict[str, Any], finish: str | None = None) -> dict[str, Any]:
            return {"id": "x", "object": "chat.completion.chunk", "model": "m",
                    "choices": [{"index": 0, "delta": delta, "finish_reason": finish}]}

        text, finish, tokens = "", "stop", None
        if isinstance(decision, str):
            text = decision
        else:
            text = decision.text
            if decision.kind == "length":
                finish = "length"
            elif decision.kind == "tokens":
                tokens = int(decision.arg)
        half = max(1, len(text) // 2)
        self.sse(chunk({"role": "assistant", "content": text[:half]}))
        if isinstance(decision, Fault):
            if decision.kind == "rst":
                self.rst_close()
                return
            if decision.kind == "fin":
                self.fin_close()
                return
            if decision.kind == "error":
                self.sse({"error": {"message": "upstream_lost", "type": "gateway_error"}})
                self.chunk(b"data: [DONE]\n\n")
                self.end_chunked()
                return
        self.sse(chunk({"content": text[half:]}))
        if not (isinstance(decision, Fault) and decision.kind == "nodone"):
            self.sse(chunk({}, finish))
        usage = {"prompt_tokens": 5, "completion_tokens": tokens if tokens is not None else max(1, len(text) // 4)}
        self.sse({"id": "x", "choices": [], "usage": usage})
        self.chunk(b"data: [DONE]\n\n")
        self.end_chunked()


class EvalEngine(ThreadedStub):
    handler_cls = EvalHandler

    def __init__(self, decide: Callable[[str, dict[str, str]], Decision], *, applied: str | None = None,
                 on_request: Callable[[str, dict[str, str], str], None] | None = None) -> None:
        super().__init__()
        self.decide = decide
        self.applied = applied
        self.on_request = on_request
        self.lock = threading.Lock()
