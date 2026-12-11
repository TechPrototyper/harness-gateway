"""Registry of running requests.

Each request carries four points in time (DESIGN.md (b), 'Watchdog'): received, forwarded,
first byte and last byte. The in-process watchdog (AP-03) reads them; nothing here ever aborts
a request. Only the event loop and the status endpoint touch it, a lock keeps the counters
consistent anyway.
"""

from __future__ import annotations

import re
import threading
import time
from collections import deque
from dataclasses import dataclass, field
from typing import Any, Final

RECENT_LIMIT: Final = 50

#: Paths that start a generation on the engine. Embeddings, transcription and model lists do not.
_GENERATION_SUFFIXES: Final = ("/completions", "/responses", "/messages")
_COMPLETION_TOKENS: Final = re.compile(rb'"completion_tokens"\s*:\s*(\d+)')


@dataclass
class RequestRecord:
    request_id: str
    method: str
    path: str
    client: str | None
    #: wall clock (seconds since the epoch) and monotonic clock side by side:
    #: wall clock for reporting, monotonic for ages.
    t_recv: float
    m_recv: float
    t_forward: float | None = None
    t_first_byte: float | None = None
    t_last_byte: float | None = None
    m_last_byte: float | None = None
    #: connect | wait_headers | streaming | done
    state: str = "connect"
    upstream_status: int | None = None
    is_sse: bool = False
    bytes_up: int = 0  # request body bytes sent to the upstream
    bytes_in: int = 0  # response bytes received from the upstream
    bytes_out: int = 0  # bytes written to the client (includes heartbeats)
    heartbeats: int = 0
    reason: str | None = None
    status: int | None = None
    headers_sent: bool = False
    #: registry key (the request id, made unique if a client reuses one)
    key: str = ""
    #: the client asked for a stream (``"stream": true``); set for chat bodies only
    stream_requested: bool = False
    #: stream chunks that carry choices (a lower bound of the output tokens: one token per chunk is
    #: what the engines send by default) and the largest ``completion_tokens`` any chunk reported
    stream_chunks: int = 0
    reported_completion_tokens: int = 0

    def mark_forward(self) -> None:
        self.t_forward = time.time()

    def mark_upstream_bytes(self, count: int) -> None:
        now = time.time()
        if self.t_first_byte is None:
            self.t_first_byte = now
        self.t_last_byte = now
        self.m_last_byte = time.monotonic()
        self.bytes_in += count

    def note_sse_event(self, data: bytes | None) -> None:
        """Count output for the RUNAWAY alarm. Looks at bytes only, never keeps or logs any text."""
        if data is None or b'"choices"' not in data:
            return
        self.stream_chunks += 1
        if b"completion_tokens" in data:
            match = _COMPLETION_TOKENS.search(data)
            if match is not None:
                self.reported_completion_tokens = max(self.reported_completion_tokens, int(match.group(1)))

    @property
    def output_tokens_estimate(self) -> int:
        """Output tokens so far: the larger of the chunk count and the count the engine reported."""
        return max(self.stream_chunks, self.reported_completion_tokens)

    @property
    def is_generation(self) -> bool:
        """A request that makes an engine generate and was already handed to the upstream."""
        path = self.path.split("?", 1)[0].rstrip("/")
        return self.method == "POST" and path.endswith(_GENERATION_SUFFIXES) and self.t_forward is not None

    def seconds_since_last_byte(self) -> float:
        reference = self.m_last_byte if self.m_last_byte is not None else self.m_recv
        return time.monotonic() - reference

    def summary(self) -> dict[str, Any]:
        def rel(value: float | None) -> float | None:
            return None if value is None else round(value - self.t_recv, 3)

        return {
            "request_id": self.request_id,
            "method": self.method,
            "path": self.path,
            "client": self.client,
            "state": self.state,
            "status": self.status,
            "upstream_status": self.upstream_status,
            "sse": self.is_sse,
            "reason": self.reason,
            "age_s": round(time.monotonic() - self.m_recv, 3),
            "forward_after_s": rel(self.t_forward),
            "first_byte_after_s": rel(self.t_first_byte),
            "last_byte_after_s": rel(self.t_last_byte),
            "bytes_up": self.bytes_up,
            "bytes_in": self.bytes_in,
            "bytes_out": self.bytes_out,
            "heartbeats": self.heartbeats,
            "output_tokens_est": self.output_tokens_estimate,
            "stream_requested": self.stream_requested,
            "since_last_byte_s": round(self.seconds_since_last_byte(), 1),
        }


@dataclass
class Registry:
    draining: bool = False
    totals: dict[str, int] = field(
        default_factory=lambda: {
            "requests": 0,
            "ok": 0,
            "upstream_errors": 0,
            #: finished normally, but the upstream itself answered with a 5xx status
            "upstream_5xx": 0,
            "client_gone": 0,
            "rejected": 0,
        }
    )
    #: last observed upstream socket options (read back from a live socket)
    upstream_socket: dict[str, Any] | None = None

    def __post_init__(self) -> None:
        self._lock = threading.Lock()
        self._active: dict[str, RequestRecord] = {}
        self._recent: deque[dict[str, Any]] = deque(maxlen=RECENT_LIMIT)
        self._serial = 0

    def begin(self, request_id: str, method: str, path: str, client: str | None) -> RequestRecord:
        record = RequestRecord(
            request_id=request_id,
            method=method,
            path=path,
            client=client,
            t_recv=time.time(),
            m_recv=time.monotonic(),
        )
        with self._lock:
            self.totals["requests"] += 1
            # Two requests may carry the same client-supplied id; keep both visible.
            key = request_id
            while key in self._active:
                self._serial += 1
                key = f"{request_id}#{self._serial}"
            record.key = key
            self._active[key] = record
        return record

    def finish(self, record: RequestRecord, reason: str) -> None:
        record.reason = reason
        record.state = "done"
        with self._lock:
            self._active.pop(record.key or record.request_id, None)
            if reason == "ok":
                self.totals["ok"] += 1
                if record.upstream_status is not None and record.upstream_status >= 500:
                    self.totals["upstream_5xx"] += 1
            elif reason == "client_gone":
                self.totals["client_gone"] += 1
            elif reason == "rejected_draining":
                self.totals["rejected"] += 1
            elif reason.startswith("upstream"):
                self.totals["upstream_errors"] += 1
            self._recent.appendleft(record.summary())

    def active(self) -> list[RequestRecord]:
        with self._lock:
            return list(self._active.values())

    def inflight(self) -> int:
        with self._lock:
            return len(self._active)

    def max_idle_seconds(self) -> float:
        with self._lock:
            records = [r for r in self._active.values() if r.state == "streaming"]
        return max((r.seconds_since_last_byte() for r in records), default=0.0)

    def generating(self) -> int:
        """Requests the upstream is working on right now (generation paths, forwarded, not finished)."""
        with self._lock:
            return sum(1 for r in self._active.values() if r.is_generation)

    def max_stream_tokens(self) -> int:
        with self._lock:
            records = [r for r in self._active.values() if r.state == "streaming"]
        return max((r.output_tokens_estimate for r in records), default=0)

    def upstream_outcomes(self) -> tuple[int, int]:
        """(finished requests that reached the upstream, of those: upstream failures). Cumulative."""
        with self._lock:
            errors = self.totals["upstream_errors"] + self.totals["upstream_5xx"]
            return self.totals["ok"] + self.totals["upstream_errors"], errors

    def recent(self) -> list[dict[str, Any]]:
        with self._lock:
            return list(self._recent)

    def begin_drain(self) -> None:
        self.draining = True

    def snapshot(self) -> dict[str, Any]:
        records = self.active()
        return {
            "inflight": len(records),
            "draining": self.draining,
            "totals": dict(self.totals),
            "upstream_socket": self.upstream_socket,
            "active": [r.summary() for r in records],
            "recent": self.recent()[:20],
        }
