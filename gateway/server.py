"""Server side: uvicorn with keepalive on every accepted socket, drain on SIGTERM.

* Every accepted connection gets TCP keepalive (same timers as the outgoing side). Dead clients
  therefore do not hold an upstream stream open forever.
* SIGTERM starts the drain: ``/_gw/health`` turns 503, new requests get 503, running requests
  end regularly. There is no grace limit in the code. The outer limit is the pod's
  ``terminationGracePeriodSeconds`` (DESIGN.md (b), Betrieb).
* No access log (one JSONL line per request comes from the gateway itself); server errors stay on.
"""

from __future__ import annotations

import contextlib
import logging
import signal
import socket
import threading
from collections.abc import Iterator
from typing import Any

import uvicorn
from uvicorn.protocols.http.h11_impl import H11Protocol
from uvicorn.server import HANDLED_SIGNALS

from gateway.config import Settings
from gateway.runtime import GatewayState
from gateway.transport.proxy import GatewayAbort
from gateway.transport.upstream import expected_keepalive, keepalive_socket_options, read_keepalive


class _QuietAbort(logging.Filter):
    """The abort of a truncated body is already in the JSONL log; keep it out of the traceback log."""

    def filter(self, record: logging.LogRecord) -> bool:
        info = record.exc_info
        return not (info and isinstance(info[1], GatewayAbort))


def make_protocol(gw: GatewayState) -> type[H11Protocol]:
    options = keepalive_socket_options(
        gw.settings.keepalive_idle_s, gw.settings.keepalive_interval_s, gw.settings.keepalive_probes
    )
    expected = expected_keepalive(gw.settings)

    class GatewayProtocol(H11Protocol):  # type: ignore[misc]
        def connection_made(self, transport: Any) -> None:  # type: ignore[override]
            super().connection_made(transport)
            sock = transport.get_extra_info("socket")
            if sock is None or sock.family not in (socket.AF_INET, socket.AF_INET6):
                return  # not a TCP socket (unix socket in a test): nothing to set
            try:
                for option in options:
                    sock.setsockopt(*option)
            except OSError as exc:
                gw.inbound.record(None, ok=False)
                gw.log.emit("keepalive_setup_failed", "-", side="inbound", err=repr(exc)[:200])
                return
            found = read_keepalive(sock)
            gw.inbound.record(found, ok=found is not None and found == {**found, **expected})

    return GatewayProtocol


class GatewayServer(uvicorn.Server):
    """uvicorn server whose SIGTERM/SIGINT first flips the gateway into the draining state."""

    def __init__(self, config: uvicorn.Config, gw: GatewayState) -> None:
        super().__init__(config)
        self._gw = gw

    def handle_exit(self, sig: int, frame: Any) -> None:
        self._gw.registry.begin_drain()
        self._gw.log.emit("drain", "-", signal=int(sig), inflight=self._gw.registry.inflight())
        super().handle_exit(sig, frame)

    @contextlib.contextmanager
    def capture_signals(self) -> Iterator[None]:
        """Like uvicorn's, but without re-raising the signal at the end: a drained gateway exits with status 0."""
        if threading.current_thread() is not threading.main_thread():
            yield
            return
        original = {sig: signal.signal(sig, self.handle_exit) for sig in HANDLED_SIGNALS}
        try:
            yield
        finally:
            for sig, handler in original.items():
                signal.signal(sig, handler)


def create_server(app: Any, settings: Settings | None = None, *, log_level: str = "info") -> GatewayServer:
    gw: GatewayState = app.state.gw
    settings = settings or gw.settings
    config = uvicorn.Config(
        app,
        host=settings.host,
        port=settings.port,
        http=make_protocol(gw),
        ws="none",
        lifespan="on",
        log_level=log_level,
        access_log=False,
        server_header=False,
        proxy_headers=False,
        # Idle connections between two requests only. Never applies to a request in flight.
        timeout_keep_alive=75,
        # None: wait for running requests without limit (the pod's grace period is the outer limit).
        timeout_graceful_shutdown=None,
    )
    logging.getLogger("uvicorn.error").addFilter(_QuietAbort())
    return GatewayServer(config, gw)
