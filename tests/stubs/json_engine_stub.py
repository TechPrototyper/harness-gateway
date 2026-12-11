"""Engine stub with scripted replies, for the JSON guard (AP-06).

``engine_stub.py`` makes faults by markers in the prompt. The JSON guard needs the opposite: exact
control over *what text the model says on which attempt*. This stub has a script, one entry per
attempt (the last entry repeats):

* a ``str`` is the reply text (finish reason ``stop``);
* a ``dict`` may carry ``content``, ``reasoning``, ``finish`` (default ``stop``), ``tool_calls``,
  ``first_delay`` (seconds of silence before the first byte), ``piece`` (characters per stream chunk),
  ``reasoning_gap`` (seconds between reasoning chunks) and ``fin_after`` (stream: orderly TCP close after
  that many events, without ``[DONE]``).

Every attempt reports ``prompt_tokens=10`` and ``completion_tokens=4`` (``total_tokens=14``), so the
tests can see that the gateway sums ``usage`` over the attempts. Streams carry the usage chunk when the
request has ``stream_options.include_usage``. All requests are recorded (``stub.chat_requests``).
"""

from __future__ import annotations

import json
import threading
from typing import Any

from tests.stubs.common import ClientGone, StubHandler, ThreadedStub

USAGE = {"prompt_tokens": 10, "completion_tokens": 4, "total_tokens": 14}


def _entry(raw: Any) -> dict[str, Any]:
    if isinstance(raw, str):
        return {"content": raw}
    return dict(raw)


class JsonEngineHandler(StubHandler):
    stub: "JsonEngineStub"

    def do_GET(self) -> None:
        self.record(b"")
        self.send_json(404, {"error": {"message": "stub: not found"}})

    def do_POST(self) -> None:
        body_bytes = self.read_body()
        record = self.record(body_bytes)
        try:
            if record.path != "/v1/chat/completions":
                self.send_json(404, {"error": {"message": "stub: not found"}})
                return
            body = json.loads(body_bytes.decode("utf-8"))
            attempt = self.stub.next_attempt()
            record.extra["attempt"] = attempt
            status = self.stub.status_for(attempt)
            if status != 200:
                self.send_json(status, {"error": {"message": f"stub: forced HTTP {status}", "code": status}})
                return
            entry = _entry(self.stub.script[min(attempt, len(self.stub.script) - 1)])
            if body.get("stream") is True:
                self._stream(body, entry)
            else:
                self._plain(body, entry)
        except ClientGone:
            self.close_connection = True

    # ----- non-stream -----

    def _plain(self, body: dict[str, Any], entry: dict[str, Any]) -> None:
        if entry.get("first_delay"):
            self._pause(float(entry["first_delay"]))
        message: dict[str, Any] = {"role": "assistant", "content": entry.get("content")}
        if entry.get("reasoning"):
            message["reasoning_content"] = entry["reasoning"]
        if entry.get("tool_calls"):
            message["tool_calls"] = entry["tool_calls"]
        payload = {
            "id": "chatcmpl-json",
            "object": "chat.completion",
            "created": 0,
            "model": body.get("model") or "stub-model",
            "choices": [{"index": 0, "message": message, "finish_reason": entry.get("finish", "stop")}],
            "usage": dict(USAGE),
        }
        self.send_json(200, payload)

    # ----- stream -----

    def _pause(self, seconds: float) -> None:
        if not self.wait(seconds):
            raise ClientGone

    def _stream(self, body: dict[str, Any], entry: dict[str, Any]) -> None:
        model = body.get("model") or "stub-model"

        def chunk(delta: dict[str, Any], finish: str | None = None) -> dict[str, Any]:
            return {
                "id": "chatcmpl-json",
                "object": "chat.completion.chunk",
                "created": 0,
                "model": model,
                "choices": [{"index": 0, "delta": delta, "finish_reason": finish}],
            }

        self.begin_chunked()
        if entry.get("first_delay"):
            self._pause(float(entry["first_delay"]))
        fin_after = entry.get("fin_after")
        sent = 0
        raw_sse = self.sse

        def counted(obj: Any) -> None:
            nonlocal sent
            if fin_after is not None and sent >= int(fin_after):
                self.fin_close()
                raise ClientGone
            sent += 1
            raw_sse(obj)

        self.sse = counted  # type: ignore[method-assign]
        self.sse(chunk({"role": "assistant", "content": ""}))
        if entry.get("reasoning"):
            for word in str(entry["reasoning"]).split(" "):
                self.sse(chunk({"reasoning_content": word + " "}))
                self._pause(float(entry.get("reasoning_gap", 0.0)))
        content = entry.get("content")
        if content:
            size = int(entry.get("piece", 7))
            for start in range(0, len(content), size):
                self.sse(chunk({"content": content[start : start + size]}))
        if entry.get("tool_calls"):
            self.sse(chunk({"tool_calls": [{**call, "index": i} for i, call in enumerate(entry["tool_calls"])]}))
        self.sse(chunk({}, entry.get("finish", "stop")))
        if (body.get("stream_options") or {}).get("include_usage"):
            self.sse(
                {
                    "id": "chatcmpl-json",
                    "object": "chat.completion.chunk",
                    "created": 0,
                    "model": model,
                    "choices": [],
                    "usage": dict(USAGE),
                }
            )
        self.chunk(b"data: [DONE]\n\n")
        self.end_chunked()


class JsonEngineStub(ThreadedStub):
    handler_cls = JsonEngineHandler

    def __init__(self, script: list[Any] | None = None, host: str = "127.0.0.1") -> None:
        super().__init__(host)
        self.script: list[Any] = list(script or ['{"ok": true}'])
        #: attempt number -> HTTP status to answer instead of the script (fault injection)
        self.statuses: dict[int, int] = {}
        self._lock = threading.Lock()
        self._attempt = -1

    def next_attempt(self) -> int:
        with self._lock:
            self._attempt += 1
            return self._attempt

    def status_for(self, attempt: int) -> int:
        return self.statuses.get(attempt, 200)

    @property
    def chat_requests(self) -> list[Any]:
        return self.recorder.by_path("/v1/chat/completions")
