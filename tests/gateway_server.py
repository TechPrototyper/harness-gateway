"""A real gateway (uvicorn on 127.0.0.1, ephemeral port) in a thread, for tests that need real sockets."""

from __future__ import annotations

import asyncio
import json
import signal
import socket
import threading
import time
from pathlib import Path
from typing import Any

import httpcore

from gateway.app import create_app
from gateway.config import RESERVED_PORTS, Settings
from gateway.policy import PolicyConfig
from gateway.server import create_server
from gateway.runtime import GatewayState


class GatewayThread:
    def __init__(
        self,
        settings: Settings,
        policy: PolicyConfig | None = None,
        *,
        upstream_backend: httpcore.AsyncNetworkBackend | None = None,
    ) -> None:
        self.settings = settings
        self.app = create_app(settings, policy or PolicyConfig(version=1), upstream_backend=upstream_backend)
        self.gw: GatewayState = self.app.state.gw
        self._sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        self._sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        self._sock.bind(("127.0.0.1", 0))
        self._sock.listen(128)
        self.port: int = self._sock.getsockname()[1]
        assert self.port not in RESERVED_PORTS
        self.server = create_server(self.app, settings, log_level="warning")
        self._thread: threading.Thread | None = None
        self.stopped = threading.Event()

    @property
    def url(self) -> str:
        return f"http://127.0.0.1:{self.port}"

    def start(self) -> GatewayThread:
        def run() -> None:
            try:
                asyncio.run(self.server.serve(sockets=[self._sock]))
            finally:
                self.stopped.set()

        self._thread = threading.Thread(target=run, name="gateway-under-test", daemon=True)
        self._thread.start()
        deadline = time.monotonic() + 10
        while not self.server.started:
            if time.monotonic() > deadline or self.stopped.is_set():
                raise RuntimeError("gateway did not start")
            time.sleep(0.01)
        return self

    def sigterm(self) -> None:
        """What SIGTERM does: drain first, then the server shuts down once the last request has ended."""
        self.server.handle_exit(signal.SIGTERM, None)

    def stop(self, timeout: float = 10.0) -> None:
        if self._thread is None:
            return
        if not self.stopped.is_set():
            self.server.should_exit = True
        self._thread.join(timeout)
        self._sock.close()

    def __enter__(self) -> GatewayThread:
        return self.start()

    def __exit__(self, *exc: object) -> None:
        self.stop()

    # ----- helpers for assertions -----

    def log_lines(self) -> list[dict[str, Any]]:
        path = self.gw.log.path
        if path is None or not Path(path).exists():
            return []
        return [json.loads(line) for line in Path(path).read_text(encoding="utf-8").splitlines() if line.strip()]

    def events(self, rid: str) -> list[dict[str, Any]]:
        return [line for line in self.log_lines() if line["rid"] == rid]

    def wait_idle(self, timeout: float = 5.0) -> bool:
        deadline = time.monotonic() + timeout
        while time.monotonic() < deadline:
            if self.gw.registry.inflight() == 0:
                return True
            time.sleep(0.01)
        return False

    def wait_for_event(self, rid: str, event: str, timeout: float = 5.0) -> dict[str, Any] | None:
        deadline = time.monotonic() + timeout
        while time.monotonic() < deadline:
            for line in self.events(rid):
                if line["ev"] == event:
                    return line
            time.sleep(0.02)
        return None
