"""Server-sent events: incremental parser, heartbeat and error event.

The parser cuts a byte stream into complete events and keeps the exact bytes of every event
(``raw``), so that forwarding the events reproduces the upstream stream byte for byte. Only
complete events are ever handed on. That is what makes the heartbeat comment and the final error
event safe: they can never land in the middle of an event.

Line terminators follow the SSE specification: CRLF, LF or a lone CR. An event ends with a blank
line.
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass
from typing import Final

#: SSE comment sent while the upstream is silent. Lines starting with a colon are ignored by parsers.
HEARTBEAT: Final = b": gw\n\n"

# A lone CR only counts as a line end once the next byte is known (it may be the first half of CRLF).
_LINE_END: Final = re.compile(rb"\r\n|\n|\r(?=[^\n])")
_ANY_LINE_END: Final = re.compile(rb"\r\n|\n|\r")


@dataclass(frozen=True, slots=True)
class SseEvent:
    #: exact bytes of the event including its terminating blank line
    raw: bytes
    #: joined ``data:`` lines, None when the event has none
    data: bytes | None
    event: str | None
    comment_only: bool

    @property
    def is_done(self) -> bool:
        return self.data is not None and self.data.strip() == b"[DONE]"


def _parse_event(raw: bytes, lines: list[bytes]) -> SseEvent:
    data_lines: list[bytes] = []
    event: str | None = None
    saw_field = False
    for line in lines:
        if line.startswith(b":"):
            continue
        name, _, value = line.partition(b":")
        if value.startswith(b" "):
            value = value[1:]
        saw_field = True
        if name == b"data":
            data_lines.append(value)
        elif name == b"event":
            event = value.decode("utf-8", "replace")
    return SseEvent(
        raw=raw,
        data=b"\n".join(data_lines) if data_lines else None,
        event=event,
        comment_only=bool(lines) and not saw_field,
    )


class SseParser:
    def __init__(self) -> None:
        self._buf = bytearray()
        self._pos = 0  # start of the first line that is not yet complete
        self._lines: list[bytes] = []  # complete, non-blank lines of the current event
        self.bytes_fed = 0

    def feed(self, chunk: bytes) -> list[SseEvent]:
        self.bytes_fed += len(chunk)
        self._buf += chunk
        events: list[SseEvent] = []
        while True:
            match = _LINE_END.search(self._buf, self._pos)
            if match is None:
                break
            line = bytes(self._buf[self._pos : match.start()])
            if line:
                self._lines.append(line)
                self._pos = match.end()
                continue
            # blank line: the event is complete
            raw = bytes(self._buf[: match.end()])
            del self._buf[: match.end()]
            events.append(_parse_event(raw, self._lines))
            self._lines = []
            self._pos = 0
        return events

    @property
    def pending(self) -> int:
        """Bytes of an incomplete event held back."""
        return len(self._buf)

    def finish(self) -> SseEvent | None:
        """End of the upstream body: hand on a trailing incomplete event unchanged, if there is one."""
        if not self._buf:
            return None
        raw = bytes(self._buf)
        lines = [part for part in _ANY_LINE_END.split(raw) if part]
        self._buf.clear()
        self._lines = []
        self._pos = 0
        return _parse_event(raw, lines)


def error_event(
    request_id: str,
    message: str,
    *,
    code: str = "upstream_lost",
    error_type: str = "gateway_upstream_error",
    retryable: bool = True,
) -> bytes:
    """The error event of DESIGN.md (b), streaming rule 9. The OpenAI SDKs raise on a data chunk with an ``error`` field."""
    payload = {
        "error": {
            "message": message,
            "type": error_type,
            "code": code,
            "request_id": request_id,
            "retryable": retryable,
        }
    }
    return b"data: " + json.dumps(payload, ensure_ascii=True).encode("ascii") + b"\n\n"


def error_object(
    request_id: str,
    message: str,
    *,
    code: str = "upstream_lost",
    error_type: str = "gateway_upstream_error",
    retryable: bool = True,
) -> dict[str, dict[str, object]]:
    """The same object as a JSON body (HTTP 502 and friends before the first byte)."""
    return {
        "error": {
            "message": message,
            "type": error_type,
            "code": code,
            "request_id": request_id,
            "retryable": retryable,
        }
    }
