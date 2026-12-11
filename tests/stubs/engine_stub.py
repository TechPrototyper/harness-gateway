"""Engine stub: an OpenAI-compatible chat endpoint with reproducible, steerable faults.

Based on the dummy servers of an earlier private eval harness (marker syntax ``MODE:name[=value]`` in the
last user message), extended with tool calls, broken tool calls, non-streaming replies,
recording of every request and disconnect accounting.

Fault modes (put ``MODE:<name>`` into the last user message, several may be combined):

==================  ===========================================================================
``slow[=S]``        S seconds (default 0.2) between events
``gap=S``           pause of S seconds once, after ``after`` events
``stall``           after ``after`` events, stay silent with the connection open ("verstummen")
``hang``            accept the request and never send a single byte
``fin``             after ``after`` events, orderly TCP close (FIN) without terminating the stream
``rst``             after ``after`` events, TCP reset (RST)
``nodone``          finish the HTTP body cleanly but without ``data: [DONE]``
``http=CODE``       answer with an HTTP error status and a JSON error body, no streaming
``tool``            answer with a valid tool call (args generated from the request's tool schema)
``badtool[=KIND]``  answer with a broken tool call; KIND: json (default), repairable,
                    unknown_tool, missing_arg, wrong_type, empty_name
``until=N``         with ``badtool``: only the first N attempts are broken, then valid
``ntok=N``          number of content tokens (default 3)
``after=N``         number of events sent before ``stall`` / ``fin`` / ``rst`` / ``gap`` act (default 2)
``usage``           always add a usage chunk (default for streams anyway; kept for clarity)
==================  ===========================================================================

Non-streaming requests (``"stream": false`` or absent) get a JSON body; ``fin``, ``rst``,
``stall`` and ``hang`` act on the body in the same way (half of the body is sent first).
Attempts are counted per distinct last-user text, so retries of the same prompt count up.

Other endpoints: ``GET /v1/models``, ``GET /health``, ``GET /metrics`` (vLLM-style gauge for
STALL tests, see ``EngineStub.running_override``), ``POST /v1/echo`` (returns the request body
byte for byte with the same Content-Type, e.g. for multipart pass-through tests).
"""

from __future__ import annotations

import hashlib
import json
import re
import threading
from typing import Any

from tests.stubs.common import ClientGone, StubHandler, ThreadedStub

_MODE_RE = re.compile(r"MODE:([a-z0-9_]+)(?:=([^\s]+))?")

BAD_TOOL_KINDS = ("json", "repairable", "unknown_tool", "missing_arg", "wrong_type", "empty_name")

_DEFAULT_TOOL = {
    "type": "function",
    "function": {
        "name": "get_weather",
        "description": "stub default tool",
        "parameters": {
            "type": "object",
            "properties": {"city": {"type": "string"}},
            "required": ["city"],
        },
    },
}


def parse_modes(text: str) -> dict[str, str]:
    return {name: (value or "") for name, value in _MODE_RE.findall(text)}


def last_user_text(body: dict[str, Any]) -> str:
    for message in reversed(body.get("messages") or []):
        if message.get("role") == "user":
            content = message.get("content")
            if isinstance(content, str):
                return content
            if isinstance(content, list):
                return " ".join(str(part.get("text", "")) for part in content if isinstance(part, dict))
    return ""


def _fill(schema: dict[str, Any]) -> Any:
    kind = schema.get("type", "string")
    if "enum" in schema:
        return schema["enum"][0]
    if kind == "string":
        return "x"
    if kind == "integer":
        return 1
    if kind == "number":
        return 1.5
    if kind == "boolean":
        return True
    if kind == "array":
        return []
    if kind == "object":
        props = schema.get("properties", {})
        required = schema.get("required", list(props))
        return {name: _fill(props.get(name, {})) for name in required}
    return None


def _wrong_value(schema: dict[str, Any]) -> Any:
    return 123 if schema.get("type", "string") == "string" else "not-a-" + str(schema.get("type"))


def build_tool_call(body: dict[str, Any], kind: str | None) -> tuple[str, str]:
    """Return (tool name, arguments JSON text); ``kind`` None means a valid call."""
    tool = (body.get("tools") or [_DEFAULT_TOOL])[0]
    function = tool.get("function", {})
    name = function.get("name", "get_weather")
    schema = function.get("parameters") or {"type": "object", "properties": {}}
    args = _fill(schema)
    valid = json.dumps(args)
    if kind is None:
        return name, valid
    if kind == "json":
        return name, valid[:-1]  # truncated: not parseable
    if kind == "repairable":
        return name, valid.replace('"', "'")[:-1] + ",}"  # single quotes and trailing comma
    if kind == "unknown_tool":
        return "does_not_exist", valid
    if kind == "empty_name":
        return "", valid
    required = schema.get("required", list(schema.get("properties", {})))
    if kind == "missing_arg":
        return name, "{}" if required else json.dumps({"unexpected": 1})
    if kind == "wrong_type":
        if not required:
            return name, json.dumps({"unexpected": 1})
        first = required[0]
        broken = dict(args)
        broken[first] = _wrong_value(schema.get("properties", {}).get(first, {}))
        return name, json.dumps(broken)
    raise ValueError(f"unknown badtool kind {kind!r}")


class EngineHandler(StubHandler):
    stub: "EngineStub"

    # ----- GET -----

    def do_GET(self) -> None:
        self.record(b"")
        path = self.path.split("?", 1)[0]
        try:
            if path in {"/health", "/v1/health"}:
                self.send_json(200, {"status": "ok"})
            elif path == "/v1/models":
                self.send_json(200, {"object": "list", "data": [{"id": "stub-engine", "object": "model"}]})
            elif path == "/metrics":
                self._metrics()
            else:
                self.send_json(404, {"error": {"message": "stub: not found", "type": "not_found"}})
        except ClientGone:
            return

    def _metrics(self) -> None:
        running = self.stub.running()
        text = (
            "# TYPE vllm:num_requests_running gauge\n"
            f'vllm:num_requests_running{{model_name="stub-engine"}} {running}\n'
            "# TYPE vllm:num_requests_waiting gauge\n"
            'vllm:num_requests_waiting{model_name="stub-engine"} 0\n'
        ).encode()
        head = f"HTTP/1.1 200 OK\r\nContent-Type: text/plain; version=0.0.4\r\nContent-Length: {len(text)}\r\n\r\n"
        self.write(head.encode("latin-1") + text)

    # ----- POST -----

    def do_POST(self) -> None:
        body_bytes = self.read_body()
        record = self.record(body_bytes)
        path = record.path
        try:
            if path == "/v1/echo":
                ctype = record.headers.get("content-type", "application/octet-stream")
                head = f"HTTP/1.1 200 OK\r\nContent-Type: {ctype}\r\nContent-Length: {len(body_bytes)}\r\n\r\n"
                self.write(head.encode("latin-1") + body_bytes)
                return
            if path != "/v1/chat/completions":
                self.send_json(404, {"error": {"message": "stub: not found", "type": "not_found"}})
                return
            try:
                body = json.loads(body_bytes.decode("utf-8"))
            except ValueError:
                self.send_json(400, {"error": {"message": "stub: invalid JSON", "type": "invalid_request"}})
                return
            self.stub.enter()
            try:
                self._chat(body, record)
            finally:
                self.stub.leave()
        except ClientGone:
            self.close_connection = True

    # ----- chat -----

    def _pause(self, seconds: float) -> None:
        if not self.wait(seconds):
            raise ClientGone

    def _chat(self, body: dict[str, Any], record: Any) -> None:
        text = last_user_text(body)
        modes = parse_modes(text)
        attempt = self.stub.next_attempt(hashlib.sha1(text.encode("utf-8")).hexdigest())
        record.extra.update(modes=modes, attempt=attempt)

        if "http" in modes:
            code = int(modes["http"] or 500)
            self.send_json(
                code,
                {"error": {"message": f"stub: forced HTTP {code}", "type": "stub_error", "code": code}},
            )
            return
        if "hang" in modes:
            self.block()
            raise ClientGone

        ntok = int(modes.get("ntok") or 3)
        after = int(modes.get("after") or 2)
        delay = float(modes["slow"] or 0.2) if "slow" in modes else 0.0

        tool_kind: str | None = None
        wants_tool = "tool" in modes or "badtool" in modes
        if "badtool" in modes:
            kind = modes["badtool"] or "json"
            if kind not in BAD_TOOL_KINDS:
                self.send_json(400, {"error": {"message": f"stub: unknown badtool kind {kind!r}"}})
                return
            until = int(modes["until"]) if modes.get("until") else None
            if until is None or attempt <= until:
                tool_kind = kind
        model = body.get("model") or "stub-engine"
        chat_id = "chatcmpl-stub"  # fixed: replies are byte-identical for identical prompts

        if body.get("stream") is True:
            events = self._stream_events(chat_id, model, ntok, wants_tool, body, tool_kind)
            self._send_stream(events, modes, after, delay)
        else:
            payload = self._completion(chat_id, model, ntok, wants_tool, body, tool_kind)
            self._send_body(payload, modes, delay)

    # ----- non-streaming -----

    def _completion(
        self, chat_id: str, model: str, ntok: int, wants_tool: bool, body: dict[str, Any], tool_kind: str | None
    ) -> dict[str, Any]:
        if wants_tool:
            name, arguments = build_tool_call(body, tool_kind)
            message: dict[str, Any] = {
                "role": "assistant",
                "content": None,
                "tool_calls": [
                    {"id": "call_stub_1", "type": "function", "function": {"name": name, "arguments": arguments}}
                ],
            }
            finish = "tool_calls"
            completion_tokens = 5
        else:
            message = {"role": "assistant", "content": "".join(f"tok{i} " for i in range(ntok))}
            finish = "stop"
            completion_tokens = ntok
        return {
            "id": chat_id,
            "object": "chat.completion",
            "created": 0,
            "model": model,
            "choices": [{"index": 0, "message": message, "finish_reason": finish}],
            "usage": {
                "prompt_tokens": 5,
                "completion_tokens": completion_tokens,
                "total_tokens": 5 + completion_tokens,
            },
        }

    def _send_body(self, payload: dict[str, Any], modes: dict[str, str], delay: float) -> None:
        data = json.dumps(payload).encode("utf-8")
        head = f"HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: {len(data)}\r\n\r\n".encode(
            "latin-1"
        )
        half = len(data) // 2
        faulty = {"fin", "rst", "stall"} & modes.keys()
        if delay:
            self._pause(delay)
        if "gap" in modes:
            self._pause(float(modes["gap"]))
        if not faulty:
            self.write(head + data)
            return
        self.write(head + data[:half])
        if "stall" in modes:
            self.block()
            raise ClientGone
        if "rst" in modes:
            self.rst_close()
        else:
            self.fin_close()

    # ----- streaming -----

    def _stream_events(
        self, chat_id: str, model: str, ntok: int, wants_tool: bool, body: dict[str, Any], tool_kind: str | None
    ) -> list[dict[str, Any]]:
        def chunk(delta: dict[str, Any], finish: str | None = None) -> dict[str, Any]:
            return {
                "id": chat_id,
                "object": "chat.completion.chunk",
                "created": 0,
                "model": model,
                "choices": [{"index": 0, "delta": delta, "finish_reason": finish}],
            }

        events: list[dict[str, Any]] = []
        if wants_tool:
            name, arguments = build_tool_call(body, tool_kind)
            events.append(chunk({"role": "assistant", "content": None}))
            events.append(
                chunk(
                    {
                        "tool_calls": [
                            {
                                "index": 0,
                                "id": "call_stub_1",
                                "type": "function",
                                "function": {"name": name, "arguments": ""},
                            }
                        ]
                    }
                )
            )
            for start in range(0, len(arguments), 6):
                events.append(
                    chunk({"tool_calls": [{"index": 0, "function": {"arguments": arguments[start : start + 6]}}]})
                )
            events.append(chunk({}, "tool_calls"))
            completion_tokens = 5
        else:
            for i in range(ntok):
                events.append(chunk({"content": f"tok{i} "}))
            events.append(chunk({}, "stop"))
            completion_tokens = ntok
        events.append(
            {
                "id": chat_id,
                "object": "chat.completion.chunk",
                "created": 0,
                "model": model,
                "choices": [],
                "usage": {
                    "prompt_tokens": 5,
                    "completion_tokens": completion_tokens,
                    "total_tokens": 5 + completion_tokens,
                },
            }
        )
        return events

    def _send_stream(self, events: list[dict[str, Any]], modes: dict[str, str], after: int, delay: float) -> None:
        self.begin_chunked()
        for index, event in enumerate(events):
            if index == after:
                if "gap" in modes:
                    self._pause(float(modes["gap"]))
                if "stall" in modes:
                    self.block()
                    raise ClientGone
                if "rst" in modes:
                    self.rst_close()
                    return
                if "fin" in modes:
                    self.fin_close()
                    return
            self.sse(event)
            if delay:
                self._pause(delay)
        if "nodone" not in modes:
            self.chunk(b"data: [DONE]\n\n")
        self.end_chunked()


class EngineStub(ThreadedStub):
    handler_cls = EngineHandler

    def __init__(self, host: str = "127.0.0.1") -> None:
        super().__init__(host)
        self._lock = threading.Lock()
        self._attempts: dict[str, int] = {}
        self._active = 0
        #: When set, ``/metrics`` reports this value instead of the real in-flight count,
        #: so STALL tests can simulate "gateway has requests, engine reports 0 running".
        self.running_override: int | None = None

    def next_attempt(self, key: str) -> int:
        with self._lock:
            self._attempts[key] = self._attempts.get(key, 0) + 1
            return self._attempts[key]

    def reset(self) -> None:
        with self._lock:
            self._attempts.clear()
        self.recorder.clear()

    def enter(self) -> None:
        with self._lock:
            self._active += 1

    def leave(self) -> None:
        with self._lock:
            self._active -= 1

    def running(self) -> int:
        if self.running_override is not None:
            return self.running_override
        with self._lock:
            return self._active

    @property
    def chat_requests(self) -> list[Any]:
        return self.recorder.by_path("/v1/chat/completions")
