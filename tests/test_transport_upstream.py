"""Outgoing side: socket options, no limits on reading, failure classes."""

from __future__ import annotations

import asyncio
import errno
import socket
import sys

import httpcore
import pytest

from gateway.config import Settings
from gateway.transport.upstream import (
    UpstreamClient,
    classify_upstream_error,
    expected_keepalive,
    keepalive_socket_options,
    read_keepalive,
    socket_of,
)

IDLE_OPTION = socket.TCP_KEEPALIVE if sys.platform == "darwin" else getattr(socket, "TCP_KEEPIDLE", None)


def test_socket_options_follow_the_settings():
    options = keepalive_socket_options(30, 10, 6)
    assert (socket.SOL_SOCKET, socket.SO_KEEPALIVE, 1) in options
    assert (socket.IPPROTO_TCP, IDLE_OPTION, 30) in options
    assert (socket.IPPROTO_TCP, socket.TCP_KEEPINTVL, 10) in options
    assert (socket.IPPROTO_TCP, socket.TCP_KEEPCNT, 6) in options


def test_detection_time_of_the_defaults_is_90_seconds():
    settings = Settings()
    assert settings.keepalive_idle_s + settings.keepalive_interval_s * settings.keepalive_probes == 90


def test_pool_has_no_connection_limit_and_keeps_no_idle_connections():
    pool = UpstreamClient(Settings(upstream_url="http://127.0.0.1:9")).pool
    assert pool._max_connections == sys.maxsize  # None means unlimited  # noqa: SLF001
    assert pool._max_keepalive_connections == 0  # noqa: SLF001
    assert pool._retries == 0  # noqa: SLF001


async def test_the_stream_never_applies_a_read_limit(engine_stub):
    """httpcore hands a ``timeout`` to every read. The stream ignores it: a silent peer is waited for."""
    from gateway.transport.netbackend import AsyncioNetworkBackend

    backend = AsyncioNetworkBackend(connect_timeout=5)
    stream = await backend.connect_tcp("127.0.0.1", engine_stub.port, socket_options=[])
    task = asyncio.ensure_future(stream.read(1024, timeout=0.01))
    try:
        done, _ = await asyncio.wait({task}, timeout=0.5)
        assert not done, "a read limit of 10 ms must not apply"
    finally:
        task.cancel()
        await asyncio.gather(task, return_exceptions=True)
        await stream.aclose()


async def test_connection_setup_is_the_only_time_limit():
    from gateway.transport.netbackend import AsyncioNetworkBackend

    backend = AsyncioNetworkBackend(connect_timeout=0.2)
    # 192.0.2.1 is a documentation address (TEST-NET-1): nothing answers, connect cannot finish
    with pytest.raises((httpcore.ConnectTimeout, httpcore.ConnectError)):
        await backend.connect_tcp("192.0.2.1", 9, socket_options=[])


async def test_every_outgoing_socket_has_keepalive(engine_stub):
    """Read the options back from the live socket of a streamed response."""
    settings = Settings(upstream_url=engine_stub.url, keepalive_idle_s=31, keepalive_interval_s=11, keepalive_probes=5)
    client = UpstreamClient(settings)
    try:
        response = await client.open("GET", "/v1/models", [], None)
        try:
            found = read_keepalive(socket_of(response))
        finally:
            await response.aclose()
    finally:
        await client.aclose()
    assert found == expected_keepalive(settings)
    assert found["enabled"] is True and found["idle_s"] == 31 and found["interval_s"] == 11 and found["probes"] == 5


async def test_connections_are_not_reused(engine_stub):
    client = UpstreamClient(Settings(upstream_url=engine_stub.url))
    try:
        for _ in range(3):
            response = await client.open("GET", "/v1/models", [], None)
            await response.aread()
            await response.aclose()
        assert len(client.pool.connections) == 0  # every request had its own socket, none is kept
    finally:
        await client.aclose()


async def test_a_silent_upstream_is_waited_for_without_limit(engine_stub):
    """The engine accepts and never answers; the client must still be waiting after a while."""
    client = UpstreamClient(Settings(upstream_url=engine_stub.url))
    body = b'{"messages":[{"role":"user","content":"MODE:hang"}]}'
    headers = [(b"content-type", b"application/json"), (b"content-length", str(len(body)).encode())]
    task = asyncio.ensure_future(client.open("POST", "/v1/chat/completions", headers, _one(body)))
    try:
        done, _ = await asyncio.wait({task}, timeout=1.5)
        assert not done
    finally:
        task.cancel()
        await asyncio.gather(task, return_exceptions=True)
        await client.aclose()


async def _one(body: bytes):
    yield body


@pytest.mark.parametrize(
    ("exc", "kind", "code"),
    [
        (TimeoutError(errno.ETIMEDOUT, "Connection timed out"), "timed_out", errno.ETIMEDOUT),
        (ConnectionResetError(errno.ECONNRESET, "Connection reset by peer"), "reset", errno.ECONNRESET),
        (BrokenPipeError(errno.EPIPE, "Broken pipe"), "reset", errno.EPIPE),
        (ConnectionRefusedError(errno.ECONNREFUSED, "refused"), "refused", errno.ECONNREFUSED),
        (OSError(errno.EHOSTUNREACH, "No route to host"), "unreachable", errno.EHOSTUNREACH),
    ],
)
def test_os_errors_survive_the_wrapper_and_are_classified(exc, kind, code):
    try:
        raise httpcore.ReadError(str(exc)) from exc
    except httpcore.ReadError as wrapped:
        failure = classify_upstream_error(wrapped)
    assert failure.kind == kind and failure.errno == code and failure.cls == "ReadError"
    assert "upstream connection lost" in failure.message


def test_a_peer_that_closes_mid_message_is_its_own_class():
    failure = classify_upstream_error(
        httpcore.RemoteProtocolError("peer closed connection without sending complete message body (incomplete chunked read)")
    )
    assert failure.kind == "closed_mid_message" and failure.errno is None


def test_connect_timeout_and_unknown_errors():
    assert classify_upstream_error(httpcore.ConnectTimeout("t")).kind == "connect_timeout"
    assert classify_upstream_error(RuntimeError("boom")).kind == "other"
