"""Outgoing side: the HTTP client towards LiteLLM, socket options and failure classification.

Rules from DESIGN.md (b), streaming rules 1 and 2:

* No read limit, no write limit, no pool limit. The only time limit is connection setup.
* TCP keepalive on every outgoing socket (``SO_KEEPALIVE`` plus idle, interval and probe count).
  A dead or one-sidedly blocked peer shows up after ``idle + interval * probes`` seconds
  (default 90 s). That is detection, not a limit on generation.
* No reuse of connections. Every request opens its own socket, so no request can fail on a
  stale pooled connection, and every socket gets its keepalive options at connect time. Hop
  latency on the node-local path is negligible.
* Never retry. A POST is not idempotent.
* The operating system's error survives (``netbackend``): ETIMEDOUT stays ETIMEDOUT in the log.
"""

from __future__ import annotations

import errno
import socket
import sys
from collections.abc import AsyncIterator
from dataclasses import dataclass
from typing import Any, Final
from urllib.parse import urlsplit

import httpcore

from gateway.config import Settings
from gateway.transport.netbackend import AsyncioNetworkBackend

SocketOption = tuple[int, int, int]


def keepalive_socket_options(idle_s: int, interval_s: int, probes: int) -> list[SocketOption]:
    """Socket options for TCP keepalive. macOS calls the idle time TCP_KEEPALIVE, Linux TCP_KEEPIDLE."""
    options: list[SocketOption] = [(socket.SOL_SOCKET, socket.SO_KEEPALIVE, 1)]
    if sys.platform == "darwin":
        options.append((socket.IPPROTO_TCP, socket.TCP_KEEPALIVE, idle_s))
    elif hasattr(socket, "TCP_KEEPIDLE"):
        options.append((socket.IPPROTO_TCP, socket.TCP_KEEPIDLE, idle_s))
    if hasattr(socket, "TCP_KEEPINTVL"):
        options.append((socket.IPPROTO_TCP, socket.TCP_KEEPINTVL, interval_s))
    if hasattr(socket, "TCP_KEEPCNT"):
        options.append((socket.IPPROTO_TCP, socket.TCP_KEEPCNT, probes))
    return options


def read_keepalive(sock: Any) -> dict[str, Any] | None:
    """Read the keepalive options back from a live socket. None for sockets without TCP options."""
    try:
        enabled = bool(sock.getsockopt(socket.SOL_SOCKET, socket.SO_KEEPALIVE))
        idle_name = "TCP_KEEPALIVE" if sys.platform == "darwin" else "TCP_KEEPIDLE"
        result: dict[str, Any] = {"enabled": enabled}
        if hasattr(socket, idle_name):
            result["idle_s"] = sock.getsockopt(socket.IPPROTO_TCP, getattr(socket, idle_name))
        if hasattr(socket, "TCP_KEEPINTVL"):
            result["interval_s"] = sock.getsockopt(socket.IPPROTO_TCP, socket.TCP_KEEPINTVL)
        if hasattr(socket, "TCP_KEEPCNT"):
            result["probes"] = sock.getsockopt(socket.IPPROTO_TCP, socket.TCP_KEEPCNT)
        return result
    except (OSError, AttributeError):
        return None


def expected_keepalive(settings: Settings) -> dict[str, Any]:
    expected: dict[str, Any] = {"enabled": True, "idle_s": settings.keepalive_idle_s}
    if hasattr(socket, "TCP_KEEPINTVL"):
        expected["interval_s"] = settings.keepalive_interval_s
    if hasattr(socket, "TCP_KEEPCNT"):
        expected["probes"] = settings.keepalive_probes
    return expected


# --------------------------------------------------------------------------- failures


@dataclass(frozen=True, slots=True)
class UpstreamFailure:
    """A classified upstream failure. ``kind`` is what the log distinguishes."""

    kind: str  # timed_out | reset | closed_mid_message | refused | unreachable | connect_timeout | no_done | other
    cls: str  # exception class name
    errno: int | None
    detail: str

    @property
    def message(self) -> str:
        suffix = f"{self.cls}: {self.detail}" if self.detail else self.cls
        return f"gateway: upstream connection lost ({suffix})"

    @property
    def message_before_response(self) -> str:
        suffix = f"{self.cls}: {self.detail}" if self.detail else self.cls
        return f"gateway: upstream failed before response ({suffix})"


_RESET_ERRNOS: Final = frozenset({errno.ECONNRESET, errno.EPIPE, errno.ECONNABORTED})
_UNREACHABLE_ERRNOS: Final = frozenset({errno.EHOSTUNREACH, errno.ENETUNREACH, errno.EHOSTDOWN, errno.ENETDOWN})


def _chain(exc: BaseException) -> list[BaseException]:
    seen: list[BaseException] = []
    current: BaseException | None = exc
    while current is not None and all(current is not other for other in seen) and len(seen) < 8:
        seen.append(current)
        # ``os_error``: the OS error that the network backend attached (httpcore drops __cause__ on the way up)
        current = getattr(current, "os_error", None) or current.__cause__ or current.__context__
    return seen


def classify_upstream_error(exc: BaseException) -> UpstreamFailure:
    chain = _chain(exc)
    code: int | None = None
    for item in chain:
        if isinstance(item, OSError) and item.errno is not None:
            code = item.errno
            break
    if code == errno.ETIMEDOUT:
        kind = "timed_out"
    elif code in _RESET_ERRNOS or any(isinstance(item, ConnectionResetError) for item in chain):
        kind = "reset"
    elif code == errno.ECONNREFUSED:
        kind = "refused"
    elif code in _UNREACHABLE_ERRNOS:
        kind = "unreachable"
    elif isinstance(exc, httpcore.ConnectTimeout):
        kind = "connect_timeout"
    elif isinstance(exc, httpcore.RemoteProtocolError):
        kind = "closed_mid_message"
    else:
        kind = "other"
    text = str(exc).strip().replace("\n", " ")
    name = errno.errorcode.get(code, "") if code is not None else ""
    detail = f"{name} {text}".strip() if name and name not in text else text
    return UpstreamFailure(kind=kind, cls=type(exc).__name__, errno=code, detail=detail[:160])


# --------------------------------------------------------------------------- client


def _encode_host(host: str) -> bytes:
    try:
        return host.encode("idna")
    except UnicodeError:  # IPv6 literal and the like
        return host.encode("ascii")


class UpstreamClient:
    """The connection pool towards LiteLLM with the transport rules above."""

    def __init__(self, settings: Settings, backend: httpcore.AsyncNetworkBackend | None = None) -> None:
        self._settings = settings
        self._backend = backend
        self._pool: httpcore.AsyncConnectionPool | None = None
        self.socket_options = keepalive_socket_options(
            settings.keepalive_idle_s, settings.keepalive_interval_s, settings.keepalive_probes
        )
        parts = urlsplit(settings.upstream_url)
        self._scheme = parts.scheme.encode("ascii")
        self._host = _encode_host(parts.hostname or "")
        self._port = parts.port
        default = 443 if parts.scheme == "https" else 80
        host_header = parts.hostname or ""
        if ":" in host_header:
            host_header = f"[{host_header}]"
        self._host_header = (host_header if parts.port in (None, default) else f"{host_header}:{parts.port}").encode("ascii")
        self._base_path = parts.path.rstrip("/")

    @property
    def pool(self) -> httpcore.AsyncConnectionPool:
        if self._pool is None:
            self._pool = httpcore.AsyncConnectionPool(
                max_connections=None,
                max_keepalive_connections=0,
                http1=True,
                http2=False,
                retries=0,
                socket_options=self.socket_options,
                network_backend=self._backend or AsyncioNetworkBackend(self._settings.connect_timeout_s),
            )
        return self._pool

    async def open(
        self,
        method: str,
        target: str,
        headers: list[tuple[bytes, bytes]],
        content: AsyncIterator[bytes] | None,
    ) -> httpcore.Response:
        """Send the request and return as soon as the response headers are in. The caller must ``aclose`` it."""
        out = [(b"host", self._host_header), *headers]
        if content is not None and not any(name == b"content-length" for name, _ in headers):
            out.append((b"transfer-encoding", b"chunked"))
        url = httpcore.URL(scheme=self._scheme, host=self._host, port=self._port, target=(self._base_path + target).encode("latin-1"))
        request = httpcore.Request(method, url, headers=out, content=content)
        return await self.pool.handle_async_request(request)

    async def aclose(self) -> None:
        if self._pool is not None:
            await self._pool.aclose()
            self._pool = None


def socket_of(response: httpcore.Response) -> Any | None:
    """The live socket behind a streamed response, if the transport exposes one."""
    stream = response.extensions.get("network_stream")
    if stream is None:
        return None
    try:
        return stream.get_extra_info("socket")
    except Exception:  # noqa: BLE001 - diagnostics only
        return None


def header_value(response: httpcore.Response, name: str, default: str = "") -> str:
    wanted = name.lower().encode("latin-1")
    for key, value in response.headers:
        if key.lower() == wanted:
            return value.decode("latin-1")
    return default
