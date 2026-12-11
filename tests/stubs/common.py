"""Shared plumbing for the stub servers: threaded HTTP server, request recording, fault helpers.

The stubs run in daemon threads on 127.0.0.1 with an OS-assigned port. They never bind the
ports that belong to the eval proxies (see ``gateway.config.RESERVED_PORTS``).
Time limits inside the stubs exist only so that a broken test cannot hang forever.
"""

from __future__ import annotations

import json
import select
import socket
import struct
import threading
import time
from dataclasses import dataclass, field
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any
from urllib.parse import urlsplit

from gateway.config import RESERVED_PORTS


@dataclass
class RecordedRequest:
    index: int
    method: str
    path: str
    query: str
    #: header names lower-cased, last value wins
    headers: dict[str, str]
    #: header names as received, in order, duplicates kept
    raw_headers: list[tuple[str, str]]
    body: bytes
    received_at: float
    #: stub-specific facts (applied modes, attempt number, ...)
    extra: dict[str, Any] = field(default_factory=dict)

    @property
    def json(self) -> Any:
        return json.loads(self.body.decode("utf-8"))


class Recorder:
    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._items: list[RecordedRequest] = []

    def add(self, record: RecordedRequest) -> RecordedRequest:
        with self._lock:
            self._items.append(record)
        return record

    def next_index(self) -> int:
        with self._lock:
            return len(self._items)

    def all(self) -> list[RecordedRequest]:
        with self._lock:
            return list(self._items)

    def by_path(self, path: str) -> list[RecordedRequest]:
        return [r for r in self.all() if r.path == path]

    def clear(self) -> None:
        with self._lock:
            self._items.clear()

    def __len__(self) -> int:
        with self._lock:
            return len(self._items)


class ClientGone(Exception):
    """The peer closed or reset the connection while the stub was talking to it."""


class StubHandler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"
    stub: "ThreadedStub"  # bound per server in ThreadedStub.start()

    def log_message(self, *args: Any) -> None:  # never write to the terminal
        pass

    # ----- request intake -----

    def read_body(self) -> bytes:
        length = int(self.headers.get("Content-Length") or 0)
        return self.rfile.read(length) if length else b""

    def record(self, body: bytes) -> RecordedRequest:
        parts = urlsplit(self.path)
        raw = [(k, v) for k, v in self.headers.items()]
        record = RecordedRequest(
            index=self.stub.recorder.next_index(),
            method=self.command,
            path=parts.path,
            query=parts.query,
            headers={k.lower(): v for k, v in raw},
            raw_headers=raw,
            body=body,
            received_at=time.time(),
        )
        return self.stub.recorder.add(record)

    # ----- connection state -----

    def client_gone(self) -> bool:
        try:
            readable, _, _ = select.select([self.connection], [], [], 0)
            if not readable:
                return False
            return self.connection.recv(1, socket.MSG_PEEK) == b""
        except (OSError, ValueError):
            return True

    def wait(self, seconds: float) -> bool:
        """Sleep, but wake early. Returns False if the client left or the stub is stopping."""
        deadline = time.monotonic() + seconds
        while True:
            if self.stub.stopping.is_set():
                return False
            if self.client_gone():
                self.stub.note_disconnect(self)
                return False
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                return True
            time.sleep(min(0.02, remaining))

    def block(self) -> None:
        """Hold the connection open without sending a byte, until the client leaves or the stub stops."""
        while self.wait(0.5):
            pass

    # ----- writing -----

    def write(self, data: bytes) -> None:
        try:
            self.wfile.write(data)
            self.wfile.flush()
        except (BrokenPipeError, ConnectionResetError, OSError) as exc:
            self.stub.note_disconnect(self)
            self.close_connection = True
            raise ClientGone from exc

    def send_json(self, status: int, obj: Any, headers: dict[str, str] | None = None) -> None:
        data = json.dumps(obj).encode("utf-8")
        head = [f"HTTP/1.1 {status} {self.responses.get(status, ('',))[0]}"]
        head.append("Content-Type: application/json")
        head.append(f"Content-Length: {len(data)}")
        for key, value in (headers or {}).items():
            head.append(f"{key}: {value}")
        self.write(("\r\n".join(head) + "\r\n\r\n").encode("latin-1") + data)

    def begin_chunked(self, content_type: str = "text/event-stream") -> None:
        head = [
            "HTTP/1.1 200 OK",
            f"Content-Type: {content_type}",
            "Cache-Control: no-cache",
            "Transfer-Encoding: chunked",
        ]
        self.write(("\r\n".join(head) + "\r\n\r\n").encode("latin-1"))

    def chunk(self, data: bytes) -> None:
        self.write(b"%x\r\n%s\r\n" % (len(data), data))

    def end_chunked(self) -> None:
        self.write(b"0\r\n\r\n")

    def sse(self, obj: Any) -> None:
        self.chunk(b"data: " + json.dumps(obj).encode("utf-8") + b"\n\n")

    # ----- faults -----

    def fin_close(self) -> None:
        """Orderly TCP close (FIN) in the middle of a response."""
        self.close_connection = True
        try:
            self.connection.shutdown(socket.SHUT_RDWR)
        except OSError:
            pass
        self.connection.close()

    def rst_close(self) -> None:
        """Abortive close (RST) in the middle of a response."""
        self.close_connection = True
        try:
            self.connection.setsockopt(socket.SOL_SOCKET, socket.SO_LINGER, struct.pack("ii", 1, 0))
        except OSError:
            pass
        try:
            self.rfile.close()
        except OSError:
            pass
        self.connection.close()


class _Server(ThreadingHTTPServer):
    daemon_threads = True
    allow_reuse_address = True
    request_queue_size = 64


class ThreadedStub:
    handler_cls: type[StubHandler]

    def __init__(self, host: str = "127.0.0.1") -> None:
        self.host = host
        self.recorder = Recorder()
        self.stopping = threading.Event()
        self._server: _Server | None = None
        self._thread: threading.Thread | None = None
        self._cond = threading.Condition()
        self._disconnects = 0

    # ----- lifecycle -----

    def start(self) -> "ThreadedStub":
        handler = type("BoundHandler", (self.handler_cls,), {"stub": self})
        self._server = _Server((self.host, 0), handler)
        port = self._server.server_address[1]
        if port in RESERVED_PORTS:  # cannot happen with ephemeral ports, but never risk it
            self._server.server_close()
            raise RuntimeError(f"stub got reserved port {port}")
        self._thread = threading.Thread(
            target=self._server.serve_forever, kwargs={"poll_interval": 0.05}, daemon=True, name=type(self).__name__
        )
        self._thread.start()
        return self

    def stop(self) -> None:
        self.stopping.set()
        if self._server is not None:
            self._server.shutdown()
            self._server.server_close()
        if self._thread is not None:
            self._thread.join(5)

    def __enter__(self) -> "ThreadedStub":
        return self.start()

    def __exit__(self, *exc: object) -> None:
        self.stop()

    @property
    def port(self) -> int:
        assert self._server is not None, "stub not started"
        return int(self._server.server_address[1])

    @property
    def url(self) -> str:
        return f"http://{self.host}:{self.port}"

    @property
    def requests(self) -> list[RecordedRequest]:
        return self.recorder.all()

    # ----- disconnect accounting -----

    def note_disconnect(self, handler: StubHandler) -> None:
        with self._cond:
            self._disconnects += 1
            self._cond.notify_all()

    @property
    def disconnects(self) -> int:
        with self._cond:
            return self._disconnects

    def wait_for_disconnect(self, count: int = 1, timeout: float = 5.0) -> bool:
        """Block until at least ``count`` client disconnects were observed."""
        deadline = time.monotonic() + timeout
        with self._cond:
            while self._disconnects < count:
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    return False
                self._cond.wait(remaining)
            return True
