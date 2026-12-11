"""T2: reliability, the lessons of 10 December (DESIGN.md (b) and (h), T2).

Every failure ends visibly: an SSE error event (stream) or HTTP 502 (before the first byte), and
exactly one ``*_error`` line in the JSONL log with request id, stage, class and errno.
"""

from __future__ import annotations

import asyncio
import errno
import json
import socket
import time

import httpcore
import httpx
import pytest

from gateway.transport.netbackend import AsyncioNetworkBackend, _wrap
from gateway.transport.sse import SseParser
from tests.test_transport_passthrough import chat_body

ERROR_EVENT_KEYS = {"message", "type", "code", "request_id", "retryable"}


def stream_events(url: str, text: str, rid: str, **extra):
    """POST a streaming chat request, return (response bytes, parsed events)."""
    body = chat_body(text, stream=True, **extra)
    response = httpx.post(
        url + "/v1/chat/completions",
        content=body,
        headers={"Content-Type": "application/json", "X-Request-Id": rid},
        timeout=60,
    )
    parser = SseParser()
    events = parser.feed(response.content)
    tail = parser.finish()
    return response, events + ([tail] if tail else [])


def error_events(events):
    return [json.loads(e.data) for e in events if e.data and b'"error"' in e.data and e.data != b"[DONE]"]


def error_lines(gateway, rid):
    return [line for line in gateway.events(rid) if line["ev"].endswith("error")]


# --------------------------------------------------------------------------- mid-stream failures


@pytest.mark.parametrize(
    ("mode", "kinds"),
    [("fin", {"closed_mid_message"}), ("rst", {"reset", "closed_mid_message"})],
)
def test_upstream_dies_mid_stream(gateway, engine_stub, mode, kinds):
    rid = f"t2-{mode}"
    response, events = stream_events(gateway.url, f"x MODE:{mode} MODE:after=2 MODE:ntok=6", rid)
    assert response.status_code == 200
    assert all(not e.is_done for e in events), "no [DONE] after a transport failure"
    errors = error_events(events)
    assert len(errors) == 1 and set(errors[0]["error"]) == ERROR_EVENT_KEYS
    assert errors[0]["error"]["request_id"] == rid and errors[0]["error"]["code"] == "upstream_lost"
    assert errors[0]["error"]["retryable"] is True
    assert events[-1].data is not None and b'"error"' in events[-1].data  # the error event is the last one
    if mode == "fin":
        assert len(events) == 3  # two real events, then the error
    else:
        # after a TCP reset the kernel may drop what the gateway had not read yet (macOS does): the two
        # real events are then lost, and the error event stands alone
        assert 1 <= len(events) <= 3
    assert gateway.wait_for_event(rid, "end")
    lines = error_lines(gateway, rid)
    assert len(lines) == 1
    line = lines[0]
    assert line["ev"] == "upstream_error" and line["stage"] == "read" and line["kind"] in kinds
    # (after a reset the kernel may have dropped everything unread, so only a FIN guarantees bytes)
    assert (line["bytes"] > 0 or mode == "rst") and "since_last_byte_s" in line and line["sse"] is True
    end = [e for e in gateway.events(rid) if e["ev"] == "end"][0]
    assert end["reason"] == "upstream_read_error"
    assert gateway.wait_idle()


def test_clean_end_without_done_gets_an_explicit_error_event(gateway):
    rid = "t2-nodone"
    response, events = stream_events(gateway.url, "x MODE:nodone", rid)
    errors = error_events(events)
    assert len(errors) == 1 and errors[0]["error"]["code"] == "upstream_incomplete"
    assert all(not e.is_done for e in events)
    assert response.content.endswith(b"\n\n")
    (line,) = error_lines(gateway, rid)
    assert line["kind"] == "no_done"


def test_openai_sdk_raises_on_the_error_event(gateway):
    openai = pytest.importorskip("openai")
    client = openai.OpenAI(base_url=gateway.url + "/v1", api_key="x", max_retries=0, timeout=30)
    stream = client.chat.completions.create(
        model="m", stream=True, messages=[{"role": "user", "content": "go MODE:fin MODE:after=3 MODE:ntok=6"}]
    )
    received = []
    with pytest.raises(openai.APIError) as caught:
        for chunk in stream:
            received.append(chunk)
    assert received, "the first chunks arrive before the error"
    assert "upstream connection lost" in str(caught.value)


def test_a_raw_parser_sees_a_valid_data_line_for_the_error(gateway):
    response, _ = stream_events(gateway.url, "x MODE:fin MODE:after=1", "t2-raw")
    last = [line for line in response.content.decode().split("\n\n") if line.strip()][-1]
    assert last.startswith("data: ") and "upstream_lost" in last and json.loads(last[6:])["error"]["request_id"] == "t2-raw"


# --------------------------------------------------------------------------- ETIMEDOUT (what the kernel reports after keepalive gave up)


class _FailingStream(httpcore.AsyncNetworkStream):
    """Real socket underneath; from read number N on, read raises the given OS-level error."""

    def __init__(self, inner: httpcore.AsyncNetworkStream, after_reads: int, exc: OSError) -> None:
        self._inner, self._after, self._exc, self._reads = inner, after_reads, exc, 0

    async def read(self, max_bytes: int, timeout: float | None = None) -> bytes:
        if self._reads >= self._after:
            raise _wrap(httpcore.ReadError, self._exc) from self._exc
        self._reads += 1
        return await self._inner.read(max_bytes, timeout)

    async def write(self, buffer: bytes, timeout: float | None = None) -> None:
        await self._inner.write(buffer, timeout)

    async def aclose(self) -> None:
        await self._inner.aclose()

    def get_extra_info(self, info: str):
        return self._inner.get_extra_info(info)


class FaultyBackend(httpcore.AsyncNetworkBackend):
    def __init__(self, after_reads: int, exc: OSError) -> None:
        self._inner = AsyncioNetworkBackend(10)
        self._after, self._exc = after_reads, exc

    async def connect_tcp(self, host, port, timeout=None, local_address=None, socket_options=None):
        stream = await self._inner.connect_tcp(host, port, timeout, local_address, socket_options)
        return _FailingStream(stream, self._after, self._exc)

    async def sleep(self, seconds: float) -> None:
        await asyncio.sleep(seconds)


def etimedout() -> OSError:
    return TimeoutError(errno.ETIMEDOUT, "Connection timed out")


def test_etimedout_mid_stream_is_logged_with_errno_and_sent_as_error_event(make_gateway):
    gateway = make_gateway(upstream_backend=FaultyBackend(2, etimedout()))
    rid = "t2-etimedout"
    response, events = stream_events(gateway.url, "x MODE:slow=0.05 MODE:ntok=6", rid)
    errors = error_events(events)
    assert len(errors) == 1 and "ReadError" in errors[0]["error"]["message"]
    assert "ETIMEDOUT" in errors[0]["error"]["message"]
    assert all(not e.is_done for e in events)
    assert gateway.wait_for_event(rid, "end")
    (line,) = error_lines(gateway, rid)
    assert line["errno"] == errno.ETIMEDOUT and line["kind"] == "timed_out" and line["cls"] == "ReadError"


def test_failure_before_the_first_body_byte_of_a_stream_is_an_error_event(make_gateway):
    gateway = make_gateway(upstream_backend=FaultyBackend(1, etimedout()))
    # the engine sends the headers at once and the first event only after 0.4 s: the second read fails
    response, events = stream_events(gateway.url, "x MODE:gap=0.4 MODE:after=0", "t2-first")
    assert response.status_code == 200
    errors = error_events(events)
    assert len(events) == 1 and len(errors) == 1


def test_failure_before_the_first_byte_of_a_plain_answer_is_http_502(make_gateway):
    gateway = make_gateway(upstream_backend=FaultyBackend(0, etimedout()))
    body = chat_body("x", stream=False)
    response = httpx.post(
        gateway.url + "/v1/chat/completions",
        content=body,
        headers={"Content-Type": "application/json", "X-Request-Id": "t2-502"},
        timeout=30,
    )
    assert response.status_code == 502
    error = response.json()["error"]
    assert set(error) == ERROR_EVENT_KEYS and error["request_id"] == "t2-502" and error["type"] == "gateway_upstream_error"
    assert response.headers["x-request-id"] == "t2-502"
    assert gateway.wait_for_event("t2-502", "end")
    assert len(error_lines(gateway, "t2-502")) == 1


# --------------------------------------------------------------------------- before any response


def _closed_port() -> int:
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        return sock.getsockname()[1]


def test_upstream_not_reachable_is_http_502_with_the_error_object(make_gateway):
    gateway = make_gateway(upstream_url=f"http://127.0.0.1:{_closed_port()}")
    response = httpx.post(
        gateway.url + "/v1/chat/completions",
        content=chat_body("x", stream=True),
        headers={"Content-Type": "application/json", "X-Request-Id": "t2-refused"},
        timeout=30,
    )
    assert response.status_code == 502
    error = response.json()["error"]
    assert error["request_id"] == "t2-refused" and error["code"] == "upstream_lost" and error["retryable"] is True
    assert gateway.wait_for_event("t2-refused", "end")
    (line,) = error_lines(gateway, "t2-refused")
    assert line["stage"] == "connect/request/headers" and line["kind"] == "refused" and line["errno"] == errno.ECONNREFUSED
    end = [e for e in gateway.events("t2-refused") if e["ev"] == "end"][0]
    assert end["reason"] == "upstream_connect_error" and end["status"] == 502 and end["headers_sent"] is True


def read_request(conn: socket.socket) -> bool:
    """Read one complete request (headers and Content-Length body) so that closing later is a clean FIN."""
    data = b""
    while b"\r\n\r\n" not in data:
        chunk = conn.recv(65536)
        if not chunk:
            return False
        data += chunk
    head, _, body = data.partition(b"\r\n\r\n")
    length = 0
    for line in head.split(b"\r\n")[1:]:
        name, _, value = line.partition(b":")
        if name.strip().lower() == b"content-length":
            length = int(value)
    while len(body) < length:
        chunk = conn.recv(65536)
        if not chunk:
            return False
        body += chunk
    return True


class RawUpstream:
    """One-shot upstream that sends canned bytes and then closes (FIN) or resets (RST)."""

    def __init__(self, payload: bytes, *, reset: bool = False) -> None:
        import struct
        import threading

        self._server = socket.socket()
        self._server.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        self._server.bind(("127.0.0.1", 0))
        self._server.listen(4)
        self.port = self._server.getsockname()[1]
        self.payload, self.reset = payload, reset

        def serve() -> None:
            try:
                conn, _ = self._server.accept()
            except OSError:
                return
            with conn:
                if not read_request(conn):
                    return
                conn.sendall(self.payload)
                time.sleep(0.1)
                if self.reset:
                    conn.setsockopt(socket.SOL_SOCKET, socket.SO_LINGER, struct.pack("ii", 1, 0))

        self._thread = threading.Thread(target=serve, daemon=True)
        self._thread.start()

    def close(self) -> None:
        self._server.close()


def test_headers_then_close_before_any_body_byte_is_http_502(make_gateway):
    upstream = RawUpstream(b"HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: 100\r\n\r\n")
    try:
        gateway = make_gateway(upstream_url=f"http://127.0.0.1:{upstream.port}")
        response = httpx.post(
            gateway.url + "/v1/chat/completions",
            content=chat_body("x", stream=False),
            headers={"Content-Type": "application/json", "X-Request-Id": "t2-nobody"},
            timeout=30,
        )
    finally:
        upstream.close()
    assert response.status_code == 502 and response.json()["error"]["request_id"] == "t2-nobody"
    assert gateway.wait_for_event("t2-nobody", "end")
    (line,) = error_lines(gateway, "t2-nobody")
    assert line["stage"] == "read" and line["kind"] == "closed_mid_message"


# Streamed untouched under Bypass: a chat answer that gets the gateway field is read whole first (see test_wiring.py).
def test_reset_in_the_middle_of_a_plain_body_keeps_the_errno(make_gateway):
    head = b"HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: 100\r\n\r\n"
    upstream = RawUpstream(head + b"x" * 30, reset=True)
    try:
        gateway = make_gateway(upstream_url=f"http://127.0.0.1:{upstream.port}")
        with pytest.raises(httpx.HTTPError):
            httpx.post(
                gateway.url + "/v1/chat/completions",
                content=chat_body("x", stream=False),
                headers={"Content-Type": "application/json", "X-Request-Id": "t2-rstbody", "X-Gateway-Bypass": "all"},
                timeout=30,
            )
    finally:
        upstream.close()
    assert gateway.wait_for_event("t2-rstbody", "end")
    (line,) = error_lines(gateway, "t2-rstbody")
    assert line["kind"] == "reset" and line["errno"] in {errno.ECONNRESET, errno.EPIPE}


# --------------------------------------------------------------------------- truncated plain body


def test_truncated_plain_body_is_an_incomplete_message_for_the_client(gateway):
    rid = "t2-trunc"
    with pytest.raises(httpx.RemoteProtocolError):
        httpx.post(
            gateway.url + "/v1/chat/completions",
            content=chat_body("x MODE:fin MODE:ntok=40", stream=False),
            headers={"Content-Type": "application/json", "X-Request-Id": rid, "X-Gateway-Bypass": "all"},
            timeout=30,
        )
    assert gateway.wait_for_event(rid, "end")
    (line,) = error_lines(gateway, rid)
    assert line["sse"] is False and line["stage"] == "read"
    # the gateway keeps serving
    assert httpx.get(gateway.url + "/_gw/health", timeout=5).status_code == 200


# --------------------------------------------------------------------------- the client leaves


def test_client_abort_closes_the_upstream_within_a_second_and_frees_the_slot(gateway, engine_stub):
    rid = "t2-abort"
    body = chat_body("x MODE:slow=0.2 MODE:ntok=200", stream=True)
    with httpx.Client(timeout=30) as client:
        with client.stream(
            "POST",
            gateway.url + "/v1/chat/completions",
            content=body,
            headers={"Content-Type": "application/json", "X-Request-Id": rid},
        ) as response:
            iterator = response.iter_raw()
            assert next(iterator)  # first bytes arrived
            assert engine_stub.running() == 1
            left = time.monotonic()
        # leaving the with-block closed the connection
    assert engine_stub.wait_for_disconnect(1, timeout=1.0), "upstream not closed within 1 s"
    assert time.monotonic() - left < 1.5
    deadline = time.monotonic() + 1.0
    while engine_stub.running() and time.monotonic() < deadline:
        time.sleep(0.02)
    assert engine_stub.running() == 0
    assert gateway.wait_for_event(rid, "client_gone")
    end = gateway.wait_for_event(rid, "end")
    assert end is not None and end["reason"] == "client_gone"
    assert gateway.wait_idle()


def test_client_abort_while_the_engine_is_silent(gateway, engine_stub):
    """The upstream sends nothing at all (before the response headers). The abort still reaches it."""
    rid = "t2-abort-hang"
    body = chat_body("x MODE:hang", stream=True)
    host, port = "127.0.0.1", gateway.port
    with socket.create_connection((host, port), timeout=5) as sock:
        head = (
            f"POST /v1/chat/completions HTTP/1.1\r\nHost: {host}\r\nContent-Type: application/json\r\n"
            f"Content-Length: {len(body)}\r\nX-Request-Id: {rid}\r\n\r\n"
        ).encode()
        sock.sendall(head + body)
        deadline = time.monotonic() + 3
        while not engine_stub.requests and time.monotonic() < deadline:
            time.sleep(0.02)
        assert engine_stub.requests, "the request must have reached the engine"
        assert gateway.gw.registry.inflight() == 1
    assert engine_stub.wait_for_disconnect(1, timeout=1.0)
    end = gateway.wait_for_event(rid, "end")
    assert end is not None and end["reason"] == "client_gone"
    assert gateway.wait_idle()


# --------------------------------------------------------------------------- no limit on silence


def test_a_long_silent_stretch_is_not_cut_and_heartbeats_keep_the_stream_alive(make_gateway):
    gateway = make_gateway(heartbeat_interval_s=1)
    rid = "t2-heartbeat"
    response, events = stream_events(gateway.url, "x MODE:gap=3.5 MODE:after=2 MODE:ntok=3", rid)
    comments = [e for e in events if e.comment_only]
    assert len(comments) >= 2, "heartbeats expected during the 3.5 s gap"
    assert all(e.raw == b": gw\n\n" for e in comments)
    assert events[-1].is_done and not error_events(events)
    # events are intact: heartbeats sit between events only
    real = [e for e in events if not e.comment_only]
    assert all(e.data is not None and (e.is_done or json.loads(e.data)) is not None for e in real)
    # the heartbeat comes between the second and the third real event
    kinds = ["h" if e.comment_only else "e" for e in events]
    first_h = kinds.index("h")
    assert kinds[:first_h] == ["e", "e"]
    end = gateway.wait_for_event(rid, "end")
    assert end is not None and end["reason"] == "ok" and end["heartbeats"] >= 2
    assert gateway.gw.metrics.total("gw_heartbeats_total") >= 2


def test_heartbeat_never_lands_inside_an_event(make_gateway):
    """The upstream sends one event in two pieces with a pause in between. The heartbeat must wait for the second piece."""
    first = b'data: {"part":"one-'
    second = b'two"}\n\ndata: [DONE]\n\n'
    head = b"HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\nTransfer-Encoding: chunked\r\n\r\n"

    def chunk(data: bytes) -> bytes:
        return b"%x\r\n%s\r\n" % (len(data), data)

    upstream = PausingUpstream([head + chunk(first), chunk(second) + b"0\r\n\r\n"], pause=2.6)
    try:
        gateway = make_gateway(heartbeat_interval_s=1, upstream_url=f"http://127.0.0.1:{upstream.port}")
        response, events = stream_events(gateway.url, "x", "t2-split")
    finally:
        upstream.close()
    assert [e.raw for e in events if not e.comment_only] == [b'data: {"part":"one-two"}\n\n', b"data: [DONE]\n\n"]
    assert not error_events(events)
    # the held-back half event is not visible before it is complete, and no heartbeat was written into it
    assert response.content.count(b'data: {"part":"one-two"}\n\n') == 1
    assert gateway.wait_for_event("t2-split", "end")["reason"] == "ok"


class PausingUpstream:
    def __init__(self, parts: list[bytes], pause: float) -> None:
        import threading

        self._server = socket.socket()
        self._server.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        self._server.bind(("127.0.0.1", 0))
        self._server.listen(4)
        self.port = self._server.getsockname()[1]

        def serve() -> None:
            try:
                conn, _ = self._server.accept()
            except OSError:
                return
            with conn:
                if not read_request(conn):
                    return
                for index, part in enumerate(parts):
                    if index:
                        time.sleep(pause)
                    conn.sendall(part)

        threading.Thread(target=serve, daemon=True).start()

    def close(self) -> None:
        self._server.close()
