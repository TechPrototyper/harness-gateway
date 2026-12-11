"""Cloud stub: a stand-in for the cloud model that records everything it receives.

Used to prove that nothing reaches the cloud when it must not (``stub.requests`` stays
empty), and to check exactly what was sent when escalation is allowed (masked text only).

The reply echoes the last user message, so a test can verify that masked text goes out and
that the translation back restores the original. Markers in the last user message steer it:

================  =============================================================================
``slice=N``       streaming: split the echoed text into slices of N characters (default 5), so
                  that placeholders are torn across chunk boundaries
``toolecho``      answer with a tool call whose ``text`` argument is the echoed user text
``error=CODE``    answer with an HTTP error status
``hang``          never answer
================  =============================================================================

Every request is recorded in full (method, path, query, all headers, raw body bytes). The
``Authorization`` header shows which key the gateway used.
"""

from __future__ import annotations

import json
from typing import Any

from tests.stubs.common import ClientGone, StubHandler, ThreadedStub
from tests.stubs.engine_stub import last_user_text, parse_modes


def message_texts(body: dict[str, Any]) -> list[str]:
    """All message texts of one chat request, including tool-call arguments."""
    texts: list[str] = []
    for message in body.get("messages") or []:
        content = message.get("content")
        if isinstance(content, str):
            texts.append(content)
        elif isinstance(content, list):
            texts.extend(str(part.get("text", "")) for part in content if isinstance(part, dict))
        for call in message.get("tool_calls") or []:
            arguments = (call.get("function") or {}).get("arguments")
            if isinstance(arguments, str):
                texts.append(arguments)
    return texts


class CloudHandler(StubHandler):
    stub: "CloudStub"

    def do_GET(self) -> None:
        self.record(b"")
        try:
            self.send_json(200, {"object": "list", "data": [{"id": "stub-cloud", "object": "model"}]})
        except ClientGone:
            return

    def do_POST(self) -> None:
        body_bytes = self.read_body()
        record = self.record(body_bytes)
        try:
            if record.path != "/v1/chat/completions":
                self.send_json(404, {"error": {"message": "stub: not found"}})
                return
            try:
                body = json.loads(body_bytes.decode("utf-8"))
            except ValueError:
                self.send_json(400, {"error": {"message": "stub: invalid JSON"}})
                return
            self._chat(body)
        except ClientGone:
            self.close_connection = True

    def _chat(self, body: dict[str, Any]) -> None:
        text = last_user_text(body)
        modes = parse_modes(text)
        if "error" in modes:
            code = int(modes["error"] or 500)
            self.send_json(code, {"error": {"message": f"stub-cloud: forced HTTP {code}", "code": code}})
            return
        if "hang" in modes:
            self.block()
            raise ClientGone
        model = body.get("model") or "stub-cloud"
        reply = "echo: " + text
        if "toolecho" in modes:
            name = ((body.get("tools") or [{}])[0].get("function") or {}).get("name", "send_text")
            arguments = json.dumps({"text": text})
            if body.get("stream") is True:
                self._stream_tool(model, name, arguments, int(modes.get("slice") or 5))
            else:
                self.send_json(200, self._completion(model, None, [(name, arguments)]))
            return
        if body.get("stream") is True:
            self._stream_text(model, reply, int(modes.get("slice") or 5))
        else:
            self.send_json(200, self._completion(model, reply, []))

    @staticmethod
    def _completion(model: str, content: str | None, calls: list[tuple[str, str]]) -> dict[str, Any]:
        message: dict[str, Any] = {"role": "assistant", "content": content}
        if calls:
            message["tool_calls"] = [
                {"id": f"call_cloud_{i}", "type": "function", "function": {"name": n, "arguments": a}}
                for i, (n, a) in enumerate(calls, 1)
            ]
        return {
            "id": "chatcmpl-cloud-stub",
            "object": "chat.completion",
            "created": 0,
            "model": model,
            "choices": [{"index": 0, "message": message, "finish_reason": "tool_calls" if calls else "stop"}],
            "usage": {"prompt_tokens": 5, "completion_tokens": 5, "total_tokens": 10},
        }

    def _chunk(self, model: str, delta: dict[str, Any], finish: str | None = None) -> dict[str, Any]:
        return {
            "id": "chatcmpl-cloud-stub",
            "object": "chat.completion.chunk",
            "created": 0,
            "model": model,
            "choices": [{"index": 0, "delta": delta, "finish_reason": finish}],
        }

    def _stream_text(self, model: str, reply: str, size: int) -> None:
        self.begin_chunked()
        for start in range(0, len(reply), size):
            self.sse(self._chunk(model, {"content": reply[start : start + size]}))
        self.sse(self._chunk(model, {}, "stop"))
        self.chunk(b"data: [DONE]\n\n")
        self.end_chunked()

    def _stream_tool(self, model: str, name: str, arguments: str, size: int) -> None:
        self.begin_chunked()
        self.sse(
            self._chunk(
                model,
                {
                    "tool_calls": [
                        {"index": 0, "id": "call_cloud_1", "type": "function", "function": {"name": name, "arguments": ""}}
                    ]
                },
            )
        )
        for start in range(0, len(arguments), size):
            self.sse(self._chunk(model, {"tool_calls": [{"index": 0, "function": {"arguments": arguments[start : start + size]}}]}))
        self.sse(self._chunk(model, {}, "tool_calls"))
        self.chunk(b"data: [DONE]\n\n")
        self.end_chunked()


class CloudStub(ThreadedStub):
    handler_cls = CloudHandler

    @property
    def chat_requests(self) -> list[Any]:
        return self.recorder.by_path("/v1/chat/completions")

    def received_texts(self) -> list[str]:
        """Every message text and tool argument of every chat request received so far."""
        texts: list[str] = []
        for request in self.chat_requests:
            try:
                texts.extend(message_texts(request.json))
            except ValueError:
                texts.append(request.body.decode("utf-8", "replace"))
        return texts

    def received_anything(self) -> bool:
        return len(self.recorder) > 0

    def assert_nothing_received(self) -> None:
        received = self.recorder.all()
        assert not received, f"cloud stub received {len(received)} request(s): " + ", ".join(
            f"{r.method} {r.path}" for r in received
        )
