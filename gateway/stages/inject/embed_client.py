"""HTTP client of the local embedding service (AP-09, DESIGN.md (c) R2).

One OpenAI-compatible ``POST /v1/embeddings`` against one configured address. What this module guarantees:

* **One local target.** ``validate_local_url`` (as for the knowledge adapter) rejects every address that is not
  loopback, private or a cluster/local name; a request to any other host is refused. No redirects, no
  environment proxy, no retry.
* **No limits on the data path.** Only the connection setup has a time limit (the transport core's network
  stack, httpcore on the asyncio backend); there is no read, write or pool limit. TCP keepalive detects dead
  peers and limits nothing.
* **Failures are ``EmbeddingError``.** The redundancy check turns that into "undecided, inject". The message
  never holds prompt text, and the key (if any) is only ever sent as the bearer header.
"""

from __future__ import annotations

import json
from collections.abc import Sequence
from typing import Any
from urllib.parse import urlsplit

import httpcore

from gateway.config import Settings
from gateway.stages.inject.embed_cache import EmbeddingError
from gateway.stages.inject.retrieve import ExternalTargetError, validate_local_url
from gateway.transport.netbackend import AsyncioNetworkBackend
from gateway.transport.upstream import keepalive_socket_options

_TRANSPORT_ERRORS = (
    httpcore.NetworkError,
    httpcore.TimeoutException,
    httpcore.ProtocolError,
    httpcore.ConnectionNotAvailable,
    httpcore.UnsupportedProtocol,
    OSError,
)


class HttpEmbedder:
    """OpenAI-compatible ``POST /v1/embeddings`` against one local service (the embedding model behind LiteLLM or the engine)."""

    def __init__(
        self,
        base_url: str,
        model: str,
        *,
        api_key: str | None = None,
        settings: Settings | None = None,
        network_backend: httpcore.AsyncNetworkBackend | None = None,
    ) -> None:
        self.base_url = validate_local_url(base_url)
        self.model = model
        parts = urlsplit(self.base_url)
        self._host = (parts.hostname or "").lower()
        self._netloc = parts.netloc
        self._api_key = api_key
        cfg = settings or Settings()
        self._pool = httpcore.AsyncConnectionPool(
            max_connections=None,
            max_keepalive_connections=0,
            http1=True,
            http2=False,
            retries=0,
            socket_options=keepalive_socket_options(cfg.keepalive_idle_s, cfg.keepalive_interval_s, cfg.keepalive_probes),
            network_backend=network_backend or AsyncioNetworkBackend(cfg.connect_timeout_s),
        )

    async def embed(self, texts: Sequence[str]) -> list[Sequence[float]]:
        if not texts:
            return []
        url = self.base_url.rstrip("/") + "/v1/embeddings"
        if (urlsplit(url).hostname or "").lower() != self._host:
            raise ExternalTargetError("request host differs from the configured embedding service")
        headers = [
            (b"host", self._netloc.encode("idna")),
            (b"accept", b"application/json"),
            (b"content-type", b"application/json"),
        ]
        if self._api_key:
            headers.append((b"authorization", f"Bearer {self._api_key}".encode("latin-1")))
        payload = json.dumps({"model": self.model, "input": list(texts)}, ensure_ascii=False).encode("utf-8")
        try:
            response = await self._pool.request("POST", url, headers=headers, content=payload)
        except _TRANSPORT_ERRORS as exc:
            raise EmbeddingError(f"embedding service unreachable ({type(exc).__name__})") from exc
        if response.status != 200:
            raise EmbeddingError(f"embedding service answered http-{response.status}")
        try:
            data: Any = json.loads(response.content)
            items = sorted(data["data"], key=lambda item: item["index"])
            vectors = [item["embedding"] for item in items]
        except (ValueError, KeyError, TypeError) as exc:
            raise EmbeddingError("embedding service answered something unusable") from exc
        if len(vectors) != len(texts) or not all(isinstance(v, list) and v for v in vectors):
            raise EmbeddingError("embedding service returned an unusable number of vectors")
        return vectors

    async def aclose(self) -> None:
        await self._pool.aclose()

    async def __aenter__(self) -> HttpEmbedder:
        return self

    async def __aexit__(self, *exc: object) -> None:
        await self.aclose()


__all__ = ["HttpEmbedder"]
