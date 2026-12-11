"""Client of the knowledge adapter (AP-07, DESIGN.md (c) "Quellenklassen", (f) "restricted-Sperre").

The contract is ``docs/wissensadapter-vertrag.md``. What this module guarantees:

* **One local target.** The client talks to the one configured adapter address and nothing
  else. ``validate_local_url`` rejects every address that is not loopback, private or a
  cluster/local name. Redirects are not followed, the environment proxy is ignored, and a request
  hook refuses any request whose host differs from the configured one. There is no code path that
  knows an external address, and the fetch service for ``extern-gecacht`` is not known here at all.
* **Rights come from the policy.** ``allowed_classes`` derives the permitted source classes from
  the client policy; ``extern-gecacht`` only survives ``ClientPolicy.external_fetch_permitted``
  (never for confidential/restricted clients, never for a tainted session). The adapter is told, and the
  client filters the answer again: a chunk of a class that was not allowed is dropped.
* **Strict reading.** A chunk whose provenance mark contradicts its class counts as the stricter
  class. Unreadable chunks are dropped. Whatever cannot be verified is not injected.
* **Taint.** A kept chunk of class ``lokal-lizenziert`` taints the session (``restricted``).
  ``taint_check`` turns every failure into ``unknown``; callers must treat ``unknown`` like ``hit``.
* **Title export.** ``GET /titles`` (AP-10, contract section 6a) hands the gateway the titles and aliases of the
  local corpora for the concept extractor. Only ``lokal-offen`` and ``lokal-lizenziert`` can be asked for; the
  gateway never asks for ``extern-gecacht`` titles (what the cache holds is not a corpus), and an entry of a class
  that was not asked for is dropped.
* **No limits on the data path.** Only the connection setup has a time limit. TCP keepalive
  detects dead peers; it limits nothing.
* **No content in logs.** Only chunk IDs, source IDs, classes, counts and error classes are logged.
"""

from __future__ import annotations

import ipaddress
import json
import logging
import re
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass, field
from types import MappingProxyType
from typing import Any, Final, Literal, get_args
from urllib.parse import quote, urlsplit

import httpcore

from gateway.config import RESERVED_PORTS, Settings
from gateway.policy import ClientPolicy, SourceClass
from gateway.stages.inject.concepts import MemoryTitleIndex, TitleEntry
from gateway.transport.netbackend import AsyncioNetworkBackend
from gateway.transport.upstream import keepalive_socket_options

log = logging.getLogger("gateway.knowledge")

CONTRACT_VERSION: Final = 1
CONTRACT_HEADER: Final = "X-Knowledge-Contract"

SOURCE_CLASSES: Final[tuple[str, ...]] = get_args(SourceClass)
#: Provenance mark prefix -> class. The mark is the ground truth when it contradicts the class.
MARK_PREFIXES: Final[dict[str, str]] = {
    "offen:": "lokal-offen",
    "lizenziert:": "lokal-lizenziert",
    "extern:": "extern-gecacht",
}
#: Strictness order for conflicts between declared class and provenance mark.
_STRICTNESS: Final[dict[str, int]] = {"lokal-offen": 0, "extern-gecacht": 1, "lokal-lizenziert": 2}

TAINT_RESTRICTED: Final = "restricted"
MAX_QUERY_CHARS: Final = 8_000
MAX_K: Final = 50
#: Classes whose titles the gateway may load for the concept extractor.
TITLE_CLASSES: Final[tuple[str, ...]] = ("lokal-offen", "lokal-lizenziert")
MAX_TITLE_PAGE: Final = 10_000
#: A guard against an adapter that never stops paging (memory), not a limit on any generation.
MAX_TITLE_ENTRIES: Final = 20_000_000
MAX_ALIASES: Final = 64

TaintVerdict = Literal["clean", "hit", "unknown"]
_VERDICTS: Final = frozenset({"clean", "hit", "unknown"})
_AS_OF_RE: Final = re.compile(r"^\d{4}(-\d{2}(-\d{2})?)?$")

#: Host name suffixes that mean "inside our own network".
_LOCAL_SUFFIXES: Final[tuple[str, ...]] = (
    ".svc.cluster.local",
    ".cluster.local",
    ".svc",
    ".local",
    ".internal",
)


class KnowledgeError(Exception):
    """Base class of the errors of this module."""


class ExternalTargetError(ValueError):
    """The configured or requested target is not a local address."""


class KnowledgeUnavailable(KnowledgeError):
    """The adapter did not deliver a usable answer. Injection is skipped for this request."""

    def __init__(self, reason: str) -> None:
        super().__init__(reason)
        self.reason = reason


# --------------------------------------------------------------------------- target validation


def _is_local_ip(host: str) -> bool:
    try:
        ip = ipaddress.ip_address(host)
    except ValueError:
        return False
    return not ip.is_unspecified and (ip.is_loopback or ip.is_private or ip.is_link_local)


def validate_local_url(url: str) -> str:
    """Return ``url`` without trailing slash, or raise ``ExternalTargetError``.

    Accepted hosts: ``localhost``, loopback and private IP addresses, names under the local
    suffixes (``.svc``, ``.svc.cluster.local``, ``.cluster.local``, ``.local``, ``.internal``) and
    names without a dot (Kubernetes short names). Everything else, including every public IP
    address and every public DNS name, is rejected.
    """
    parts = urlsplit(url)
    if parts.scheme not in {"http", "https"} or not parts.hostname:
        raise ExternalTargetError("knowledge url must be an http(s) URL with a host")
    if parts.username or parts.password:
        raise ExternalTargetError("knowledge url must not contain credentials")
    if parts.query or parts.fragment:
        raise ExternalTargetError("knowledge url must not contain a query or fragment")
    host = parts.hostname.lower().rstrip(".")
    if ":" in host:  # IPv6 literal: only loopback and private ranges
        local = _is_local_ip(host)
    else:
        local = (
            host == "localhost"
            or _is_local_ip(host)
            or ("." not in host and not _looks_numeric(host))
            or any(host.endswith(suffix) for suffix in _LOCAL_SUFFIXES)
        )
    if not local:
        raise ExternalTargetError(f"knowledge url host '{host}' is not a local address")
    try:
        port = parts.port
    except ValueError as exc:
        raise ExternalTargetError("knowledge url has an invalid port") from exc
    if port in RESERVED_PORTS:
        raise ExternalTargetError(f"knowledge url port {port} is reserved for the local eval proxies")
    return url.rstrip("/")


def _looks_numeric(host: str) -> bool:
    """``2130706433`` and ``0x7f000001`` are single-label names to a resolver, but they are addresses."""
    return host.isdigit() or host.startswith("0x")


# --------------------------------------------------------------------------- rights from the policy

#: Wire names of the sensitivity classes in contract version 1 (``docs/wissensadapter-vertrag.md``, section 4). The class
#: ``confidential`` was called ``mandat`` when contract 1 was fixed, and adapters of contract 1 accept only that name
#: (an unknown name is a 400, which would silently switch injection off). The gateway therefore keeps sending ``mandat``
#: for ``confidential`` until a contract version changes the name. Only the name differs; the adapter's rules for the
#: class (no ``extern-gecacht``, no fetch) are the same.
CONTRACT_SENSITIVITY: Final[Mapping[str, str]] = MappingProxyType({"confidential": "mandat"})


def contract_sensitivity(value: str) -> str:
    """Wire name of a sensitivity class for the adapter (contract 1)."""
    return CONTRACT_SENSITIVITY.get(value, value)


def allowed_classes(
    policy: ClientPolicy,
    *,
    requested_sensitivity: str | None = None,
    taints: Iterable[str] = (),
) -> tuple[str, ...]:
    """Source classes this request may use, in the order of the policy.

    ``extern-gecacht`` is removed unless ``external_fetch_permitted`` says yes, which excludes confidential
    and restricted clients and every tainted session even if the policy object bypassed validation.
    """
    tainted = bool(tuple(taints))
    out = []
    for cls in policy.inject.sources:
        if cls == "extern-gecacht" and not policy.external_fetch_permitted(
            requested_sensitivity=requested_sensitivity, tainted=tainted
        ):
            continue
        out.append(cls)
    return tuple(out)


# --------------------------------------------------------------------------- result types


@dataclass(frozen=True)
class Chunk:
    chunk_id: str
    source: str
    #: effective class (the stricter reading when class and mark disagree)
    source_class: str
    declared_class: str
    provenance: str
    as_of: str | None
    title: str
    text: str
    vector_model: str | None
    vector: tuple[float, ...] | None
    score: float

    def vector_compatible(self, model: str | None) -> bool:
        """True if the chunk vector may be compared with vectors of ``model``."""
        return bool(self.vector) and self.vector_model is not None and self.vector_model == model


@dataclass(frozen=True)
class Violation:
    chunk_id: str | None
    reason: str
    dropped: bool


@dataclass(frozen=True)
class SearchResult:
    hits: tuple[Chunk, ...]
    classes: tuple[str, ...]
    #: taint labels these hits impose on the session (``("restricted",)`` when a licensed chunk is kept)
    taints: tuple[str, ...] = ()
    violations: tuple[Violation, ...] = ()
    diagnostics: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class TaintResult:
    verdict: TaintVerdict
    overlap: float = 0.0
    threshold: float = 0.0
    matched_sources: tuple[str, ...] = ()
    index_version: str | None = None
    #: why the verdict is ``unknown`` (error class), else None
    reason: str | None = None

    @property
    def blocks(self) -> bool:
        """Only ``clean`` lets text pass; ``hit`` and ``unknown`` block."""
        return self.verdict != "clean"


@dataclass(frozen=True)
class TitleExport:
    """The title index as the adapter exported it."""

    entries: tuple[TitleEntry, ...]
    classes: tuple[str, ...]
    index_version: str | None = None
    #: Entries that were not usable (wrong class, missing field); counted, never logged with content.
    dropped: int = 0
    pages: int = 1

    def index(self, *, max_words: int = 6) -> MemoryTitleIndex:
        return MemoryTitleIndex(self.entries, max_words=max_words)


@dataclass(frozen=True)
class SourceInfo:
    id: str
    name: str
    source_class: str
    provenance: str
    as_of: str | None
    chunks: int
    vector_model: str | None
    vector_dim: int | None
    index: str
    licence: str
    status: str


def usable_classes(sources: Iterable[SourceInfo]) -> frozenset[str]:
    """Classes for which at least one source has status ``ok``."""
    return frozenset(s.source_class for s in sources if s.status == "ok")


# --------------------------------------------------------------------------- parsing helpers


def _classify(declared: str, provenance: str) -> tuple[str, str | None] | None:
    """Return (effective class, note) or None if the mark is unreadable."""
    marked = next((cls for prefix, cls in MARK_PREFIXES.items() if provenance.startswith(prefix)), None)
    if marked is None:
        return None
    if marked == declared:
        return declared, None
    effective = max((declared, marked), key=lambda c: _STRICTNESS[c])
    return effective, "class-mark-mismatch"


def _number(value: Any) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool)


def parse_chunk(raw: Any) -> tuple[Chunk | None, list[Violation]]:
    """Validate one hit. Returns the chunk (or None if it must be dropped) and the findings."""
    if not isinstance(raw, dict):
        return None, [Violation(None, "not-an-object", True)]
    cid = raw.get("chunk_id")
    chunk_id = cid if isinstance(cid, str) and cid else None
    drop = lambda reason: (None, [Violation(chunk_id, reason, True)])  # noqa: E731

    for name in ("chunk_id", "source", "class", "provenance", "title", "text"):
        if not isinstance(raw.get(name), str) or not raw[name]:
            if name == "text" and isinstance(raw.get(name), str):
                continue  # an empty passage is useless but harmless; filtered by the caller
            return drop(f"missing-{name}")
    if not _number(raw.get("score")):
        return drop("missing-score")
    declared = raw["class"]
    if declared not in SOURCE_CLASSES:
        return drop("unknown-class")
    classified = _classify(declared, raw["provenance"])
    if classified is None:
        return drop("bad-provenance")
    effective, note = classified
    as_of = raw.get("as_of")
    if as_of is not None and (not isinstance(as_of, str) or not _AS_OF_RE.match(as_of)):
        return drop("bad-as-of")

    findings: list[Violation] = []
    if note:
        findings.append(Violation(chunk_id, note, False))
    vector_model = raw.get("vector_model")
    if vector_model is not None and not isinstance(vector_model, str):
        return drop("bad-vector-model")
    vector = raw.get("vector")
    parsed_vector: tuple[float, ...] | None = None
    if vector is not None:
        if vector_model and isinstance(vector, list) and vector and all(_number(v) for v in vector):
            parsed_vector = tuple(float(v) for v in vector)
        else:
            findings.append(Violation(chunk_id, "bad-vector", False))
    chunk = Chunk(
        chunk_id=raw["chunk_id"],
        source=raw["source"],
        source_class=effective,
        declared_class=declared,
        provenance=raw["provenance"],
        as_of=as_of,
        title=raw["title"],
        text=raw["text"],
        vector_model=vector_model,
        vector=parsed_vector,
        score=float(raw["score"]),
    )
    return chunk, findings


# --------------------------------------------------------------------------- the client

#: Everything httpcore (and the socket layer below it) can raise on the way to an answer.
_TRANSPORT_ERRORS = (
    httpcore.NetworkError,
    httpcore.TimeoutException,
    httpcore.ProtocolError,
    httpcore.ConnectionNotAvailable,
    httpcore.UnsupportedProtocol,
    OSError,
)


class KnowledgeClient:
    """Async client for ``POST /search``, ``POST /taint/check`` and ``GET /sources``."""

    def __init__(
        self,
        base_url: str,
        *,
        settings: Settings | None = None,
        network_backend: httpcore.AsyncNetworkBackend | None = None,
    ) -> None:
        self.base_url = validate_local_url(base_url)
        parts = urlsplit(self.base_url)
        self._host = (parts.hostname or "").lower()
        self._netloc = parts.netloc
        cfg = settings or Settings()
        self.connect_timeout_s = cfg.connect_timeout_s
        # Same network stack as the transport core (AP-02): httpcore on the asyncio backend. Only the
        # connection setup is limited. No read, write or pool limit on the data path; no reuse of
        # connections; no retry; no redirect; the environment proxy is never read.
        self._pool = httpcore.AsyncConnectionPool(
            max_connections=None,
            max_keepalive_connections=0,
            http1=True,
            http2=False,
            retries=0,
            socket_options=keepalive_socket_options(
                cfg.keepalive_idle_s, cfg.keepalive_interval_s, cfg.keepalive_probes
            ),
            network_backend=network_backend or AsyncioNetworkBackend(cfg.connect_timeout_s),
        )

    async def _send(
        self, method: str, url: str, body: dict[str, Any] | None = None, headers: dict[str, str] | None = None
    ) -> httpcore.Response:
        """Send one request. A request to any host but the configured adapter is refused."""
        target = urlsplit(url)
        if (target.hostname or "").lower() != self._host:
            raise ExternalTargetError("request host differs from the configured knowledge adapter")
        out = [(b"host", self._netloc.encode("idna")), (b"accept", b"application/json")]
        out.extend((k.encode("latin-1"), v.encode("latin-1")) for k, v in (headers or {}).items())
        content = None
        if body is not None:
            content = json.dumps(body, ensure_ascii=False).encode("utf-8")
            out.append((b"content-type", b"application/json"))
        return await self._pool.request(method, url, headers=out, content=content)

    async def aclose(self) -> None:
        await self._pool.aclose()

    async def __aenter__(self) -> KnowledgeClient:
        return self

    async def __aexit__(self, *exc: object) -> None:
        await self.aclose()

    # ----- transport -----

    async def _call(self, method: str, path: str, body: dict[str, Any] | None, request_id: str | None) -> dict[str, Any]:
        headers = {"X-Request-Id": request_id} if request_id else {}
        try:
            response = await self._send(method, self.base_url + path, body, headers)
        except ExternalTargetError:
            raise
        except _TRANSPORT_ERRORS as exc:
            raise KnowledgeUnavailable(type(exc).__name__) from exc
        if 300 <= response.status < 400:
            raise KnowledgeUnavailable("redirect-not-followed")
        if response.status != 200:
            raise KnowledgeUnavailable(f"http-{response.status}")
        contract = next(
            (v.decode("latin-1") for k, v in response.headers if k.lower() == CONTRACT_HEADER.lower().encode("latin-1")),
            None,
        )
        if contract != str(CONTRACT_VERSION):
            raise KnowledgeUnavailable("contract-header")
        try:
            data = json.loads(response.content)
        except ValueError as exc:
            raise KnowledgeUnavailable("bad-json") from exc
        if not isinstance(data, dict) or data.get("contract") != CONTRACT_VERSION:
            raise KnowledgeUnavailable("bad-contract-body")
        return data

    # ----- search -----

    async def search(
        self,
        query: str,
        *,
        policy: ClientPolicy,
        k: int = 8,
        sources: Sequence[str] | None = None,
        requested_sensitivity: str | None = None,
        taints: Iterable[str] = (),
        with_vectors: bool = False,
        request_id: str | None = None,
    ) -> SearchResult:
        """Search the permitted classes. No permitted class means no call at all."""
        taint_labels = tuple(sorted({str(t) for t in taints}))
        classes = allowed_classes(policy, requested_sensitivity=requested_sensitivity, taints=taint_labels)
        if not classes or not query.strip():
            return SearchResult(hits=(), classes=classes)
        k = max(1, min(int(k), MAX_K))
        body: dict[str, Any] = {
            "query": query[:MAX_QUERY_CHARS],
            "k": k,
            "classes": list(classes),
            "allow_external": "extern-gecacht" in classes,
            "taint": list(taint_labels),
            "sensitivity": contract_sensitivity(policy.effective_sensitivity(requested_sensitivity)),
            "with_vectors": bool(with_vectors),
        }
        if sources:
            body["sources"] = list(sources)
        data = await self._call("POST", "/search", body, request_id)
        raw_hits = data.get("hits")
        if not isinstance(raw_hits, list):
            raise KnowledgeUnavailable("bad-hits")

        hits: list[Chunk] = []
        violations: list[Violation] = []
        seen: set[str] = set()
        for raw in raw_hits:
            chunk, findings = parse_chunk(raw)
            violations.extend(findings)
            if chunk is None:
                continue
            if chunk.source_class not in classes:
                violations.append(Violation(chunk.chunk_id, "class-not-allowed", True))
                continue
            if chunk.chunk_id in seen:
                continue
            if len(hits) >= k:
                violations.append(Violation(chunk.chunk_id, "too-many-hits", True))
                continue
            seen.add(chunk.chunk_id)
            hits.append(chunk)
        for violation in violations:
            log.warning(
                "knowledge_violation chunk=%s reason=%s dropped=%s request=%s",
                violation.chunk_id, violation.reason, violation.dropped, request_id,
            )
        imposed = (TAINT_RESTRICTED,) if any(h.source_class == "lokal-lizenziert" for h in hits) else ()
        diagnostics = data.get("diagnostics")
        return SearchResult(
            hits=tuple(hits),
            classes=classes,
            taints=imposed,
            violations=tuple(violations),
            diagnostics=diagnostics if isinstance(diagnostics, dict) else {},
        )

    # ----- taint check -----

    async def taint_check(
        self, text: str, *, stage: Literal["original", "masked"] = "original", request_id: str | None = None
    ) -> TaintResult:
        """Fingerprint check of outgoing text. Every failure is ``unknown``, which blocks."""
        if stage not in ("original", "masked"):
            raise ValueError("stage must be 'original' or 'masked'")
        try:
            data = await self._call("POST", "/taint/check", {"text": text, "stage": stage}, request_id)
        except KnowledgeUnavailable as exc:
            log.warning("taint_check_unknown reason=%s request=%s", exc.reason, request_id)
            return TaintResult("unknown", reason=exc.reason)
        verdict = data.get("verdict")
        overlap, threshold = data.get("overlap"), data.get("threshold")
        matched = data.get("matched_sources", [])
        if (
            verdict not in _VERDICTS
            or not _number(overlap)
            or not _number(threshold)
            or not isinstance(matched, list)
            or not all(isinstance(m, str) for m in matched)
        ):
            log.warning("taint_check_unknown reason=bad-body request=%s", request_id)
            return TaintResult("unknown", reason="bad-body")
        index_version = data.get("index_version")
        return TaintResult(
            verdict=verdict,
            overlap=float(overlap),
            threshold=float(threshold),
            matched_sources=tuple(matched),
            index_version=index_version if isinstance(index_version, str) else None,
        )

    # ----- sources -----

    async def sources(self, *, request_id: str | None = None) -> tuple[SourceInfo, ...]:
        data = await self._call("GET", "/sources", None, request_id)
        raw_sources = data.get("sources")
        if not isinstance(raw_sources, list):
            raise KnowledgeUnavailable("bad-sources")
        out: list[SourceInfo] = []
        for raw in raw_sources:
            if not isinstance(raw, dict) or raw.get("class") not in SOURCE_CLASSES:
                raise KnowledgeUnavailable("bad-source-entry")
            try:
                out.append(
                    SourceInfo(
                        id=str(raw["id"]),
                        name=str(raw["name"]),
                        source_class=raw["class"],
                        provenance=str(raw["provenance"]),
                        as_of=raw.get("as_of"),
                        chunks=int(raw["chunks"]),
                        vector_model=raw.get("vector_model"),
                        vector_dim=raw.get("vector_dim"),
                        index=str(raw["index"]),
                        licence=str(raw["licence"]),
                        status=str(raw["status"]),
                    )
                )
            except (KeyError, TypeError, ValueError) as exc:
                raise KnowledgeUnavailable("bad-source-entry") from exc
        return tuple(out)

    # ----- title export (AP-10) -----

    async def titles(
        self,
        classes: Iterable[str],
        *,
        page_size: int = 5_000,
        request_id: str | None = None,
    ) -> TitleExport:
        """All titles and aliases of the named classes, page by page (``GET /titles``).

        Raises ``KnowledgeUnavailable`` when the adapter cannot deliver the whole export (a missing endpoint
        answers 404, which is how an adapter of the first contract revision says it has no title index): a
        half index would make the extractor's picture of the corpus depend on where the export broke off.
        """
        wanted = tuple(sorted({c for c in classes}))
        bad = [c for c in wanted if c not in TITLE_CLASSES]
        if bad or not wanted:
            raise ValueError(f"titles can only be loaded for {', '.join(TITLE_CLASSES)}")
        page_size = max(1, min(int(page_size), MAX_TITLE_PAGE))
        entries: list[TitleEntry] = []
        dropped = pages = 0
        cursor: str | None = None
        seen_cursors: set[str] = set()
        version: str | None = None
        while True:
            query = f"classes={quote(','.join(wanted), safe=',')}&limit={page_size}"
            if cursor is not None:
                query += f"&cursor={quote(cursor, safe='')}"
            data = await self._call("GET", f"/titles?{query}", None, request_id)
            pages += 1
            raw_entries = data.get("entries")
            if not isinstance(raw_entries, list):
                raise KnowledgeUnavailable("bad-titles")
            for raw in raw_entries:
                entry = _parse_title(raw, wanted)
                if entry is None:
                    dropped += 1
                else:
                    entries.append(entry)
            if len(entries) > MAX_TITLE_ENTRIES:
                raise KnowledgeUnavailable("too-many-titles")
            if isinstance(data.get("index_version"), str):
                version = data["index_version"]
            nxt = data.get("next")
            if nxt is None:
                break
            if not isinstance(nxt, str) or not nxt or nxt in seen_cursors:
                raise KnowledgeUnavailable("bad-title-cursor")
            seen_cursors.add(nxt)
            cursor = nxt
        if dropped:
            log.warning("knowledge_titles_dropped count=%d request=%s", dropped, request_id)
        return TitleExport(tuple(entries), wanted, version, dropped, pages)


def _parse_title(raw: Any, wanted: tuple[str, ...]) -> TitleEntry | None:
    if not isinstance(raw, dict):
        return None
    title, source, cls = raw.get("title"), raw.get("source"), raw.get("class")
    if not (isinstance(title, str) and title.strip() and isinstance(source, str) and source and cls in wanted):
        return None
    aliases = raw.get("aliases", [])
    if not isinstance(aliases, list) or not all(isinstance(a, str) for a in aliases):
        return None
    return TitleEntry(title=title, source=source, source_class=cls, aliases=tuple(a for a in aliases if a.strip())[:MAX_ALIASES])
