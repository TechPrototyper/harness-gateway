"""Network backend for httpcore on plain asyncio streams.

Why not the default backend (anyio): on a lost connection it raises ``BrokenResourceError`` and
drops the operating system's error. The incident of 10 December ended with the kernel reporting
ETIMEDOUT after keepalive gave up. The log must say ETIMEDOUT, not "broken resource". asyncio
streams keep the original ``OSError`` (``ETIMEDOUT``, ``ECONNRESET`` ...), and this backend hands
it on as the ``__cause__`` of the httpcore exception.

Time limits: none on reading and writing. The argument ``timeout`` that httpcore passes is
ignored on purpose. Only the connection setup is bounded (``connect_timeout``).
"""

from __future__ import annotations

import asyncio
import errno
import ssl
from collections.abc import Iterable
from typing import Any

import httpcore
from httpcore import SOCKET_OPTION


def _wrap(kind: type[httpcore.ConnectError] | type[httpcore.ReadError] | type[httpcore.WriteError], exc: OSError) -> Exception:
    """httpcore exception that carries the OS error as ``os_error``.

    httpcore re-raises stream errors with ``raise exc from None`` and thereby drops ``__cause__``.
    An attribute survives that; the failure classification reads it.
    """
    wrapped = kind(str(exc) or type(exc).__name__)
    wrapped.os_error = exc  # type: ignore[attr-defined]
    return wrapped


class AsyncioNetworkStream(httpcore.AsyncNetworkStream):
    def __init__(self, reader: asyncio.StreamReader, writer: asyncio.StreamWriter) -> None:
        self._reader = reader
        self._writer = writer

    async def read(self, max_bytes: int, timeout: float | None = None) -> bytes:
        try:
            return await self._reader.read(max_bytes)
        except OSError as exc:
            raise _wrap(httpcore.ReadError, exc) from exc

    async def write(self, buffer: bytes, timeout: float | None = None) -> None:
        if not buffer:
            return
        try:
            self._writer.write(buffer)
            await self._writer.drain()
        except OSError as exc:
            raise _wrap(httpcore.WriteError, exc) from exc

    async def aclose(self) -> None:
        self._writer.close()
        try:
            await self._writer.wait_closed()
        except OSError:
            pass  # the peer is gone already; nothing left to close

    async def start_tls(
        self,
        ssl_context: ssl.SSLContext,
        server_hostname: str | None = None,
        timeout: float | None = None,
    ) -> httpcore.AsyncNetworkStream:
        try:
            await self._writer.start_tls(ssl_context, server_hostname=server_hostname)
        except (OSError, ssl.SSLError) as exc:
            raise httpcore.ConnectError(str(exc) or type(exc).__name__) from exc
        return self

    def get_extra_info(self, info: str) -> Any:
        if info == "ssl_object":
            return self._writer.get_extra_info("ssl_object")
        if info == "client_addr":
            return self._writer.get_extra_info("sockname")
        if info == "server_addr":
            return self._writer.get_extra_info("peername")
        if info == "socket":
            return self._writer.get_extra_info("socket")
        if info == "is_readable":
            return not self._reader.at_eof()
        return None


class AsyncioNetworkBackend(httpcore.AsyncNetworkBackend):
    def __init__(self, connect_timeout: float) -> None:
        self._connect_timeout = connect_timeout

    async def connect_tcp(
        self,
        host: str,
        port: int,
        timeout: float | None = None,
        local_address: str | None = None,
        socket_options: Iterable[SOCKET_OPTION] | None = None,
    ) -> httpcore.AsyncNetworkStream:
        try:
            # connect-only: the one time limit in the data path (DESIGN.md (b), streaming rule 1)
            async with asyncio.timeout(self._connect_timeout):
                reader, writer = await asyncio.open_connection(
                    host, port, local_addr=(local_address, 0) if local_address else None
                )
        except TimeoutError as exc:
            if exc.errno == errno.ETIMEDOUT:  # the kernel gave up connecting, not our connect limit
                raise _wrap(httpcore.ConnectError, exc) from exc
            raise httpcore.ConnectTimeout(f"connect to {host}:{port} did not finish in {self._connect_timeout:g} s") from exc
        except OSError as exc:
            raise _wrap(httpcore.ConnectError, exc) from exc
        sock = writer.get_extra_info("socket")
        for option in socket_options or ():
            try:
                sock.setsockopt(*option)
            except OSError:
                pass  # not silent: the audit after the connect reads the options back and logs a mismatch
        return AsyncioNetworkStream(reader, writer)

    async def connect_unix_socket(
        self,
        path: str,
        timeout: float | None = None,
        socket_options: Iterable[SOCKET_OPTION] | None = None,
    ) -> httpcore.AsyncNetworkStream:
        raise httpcore.ConnectError("unix sockets are not used by the gateway")

    async def sleep(self, seconds: float) -> None:
        await asyncio.sleep(seconds)
