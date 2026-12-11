"""Knowledge adapter stub: the contract of ``docs/wissensadapter-vertrag.md`` in about 300 lines.

Endpoints: ``POST /search``, ``POST /taint/check``, ``GET /sources``, ``GET /titles``, ``GET /health``.

``GET /titles?classes=a,b&limit=N&cursor=C`` is the title export of contract section 6a (AP-10). The stub serves
the titles of its synthetic documents (plus one alias each for a few), page by page. Test knobs (attributes of
the stub, not request markers): ``title_mode`` (``ok``, ``down``, ``notfound``, ``loop``, ``leak``, ``badentry``,
``noheader``) and ``extra_titles`` (more entries, to test paging).

All corpus texts are synthetic. There is no real statute, no real decision and no content of any
licensed database in this file. The "licensed" corpus only exists so that the restricted lock can be
tested: its texts are invented sentences with distinctive word sequences, nothing else.

The stub behaves like a correct adapter: it serves only the classes it was asked for, serves
``extern-gecacht`` only with ``allow_external`` and an empty taint, and never calls the fetcher
for a tainted session (``fetcher_calls`` stays empty, tests assert that).

Fault modes (put ``MODE:<name>`` into the search query or into the checked text):

===============  ==========================================================================
``down``         HTTP 503 with an error body
``rst``          TCP reset instead of an answer
``badjson``      HTTP 200 with a body that is not JSON
``noheader``     correct body, but without ``X-Knowledge-Contract``
``wrongver``     ``X-Knowledge-Contract: 2``
``leak``         ignore ``classes`` and answer with one chunk of every class (a broken adapter)
``mislabel``     answer with a licensed chunk that claims class ``lokal-offen`` (mark stays)
``badchunk``     add one chunk without ``chunk_id`` next to a valid one
``redirect``     HTTP 307 to a public address (the client must not follow)
``unknown``      ``/taint/check`` answers ``verdict: unknown``
``fetch``        simulate a cache miss in ``extern-gecacht``: the fetcher is "called"
``slow[=S]``     wait S seconds (default 0.3) before answering
===============  ==========================================================================
"""

from __future__ import annotations

import json
import re
import threading
import time
import zlib
from dataclasses import dataclass
from typing import Any
from urllib.parse import parse_qs, urlsplit

from tests.stubs.common import ClientGone, StubHandler, ThreadedStub

CONTRACT = 1
SHINGLE_WORDS = 8
TAINT_THRESHOLD = 0.15

CLASSES = ("lokal-offen", "lokal-lizenziert", "extern-gecacht")
SENSITIVITIES = ("public", "intern", "mandat", "restricted")

_MODE_RE = re.compile(r"MODE:([a-z0-9_]+)(?:=([^\s]+))?")
_WORD_RE = re.compile(r"[a-zäöüß0-9]+")

#: A public address on purpose: a client that followed this redirect would leave the local network.
REDIRECT_TARGET = "http://203.0.113.7/leak"


@dataclass(frozen=True)
class Doc:
    source: str
    doc: str
    cls: str
    provenance: str
    as_of: str | None
    title: str
    text: str
    vector_model: str | None = None


SOURCES: dict[str, dict[str, Any]] = {
    "gesetze-lokal": dict(
        name="Prüfgesetze (synthetisch)", cls="lokal-offen", provenance="offen:gesetze-lokal",
        as_of="2026-11", vector_model="embeddinggemma-300m", vector_dim=768, index="fts5+binary-vectors",
        licence="gemeinfrei",
    ),
    "wiki-lokal": dict(
        name="Lexikon (synthetisch)", cls="lokal-offen", provenance="offen:wiki-lokal",
        as_of="2023-11-01", vector_model=None, vector_dim=None, index="fts5", licence="frei",
    ),
    "licensed-stub": dict(
        name="Lizenzierter Bestand (synthetisch)", cls="lokal-lizenziert", provenance="lizenziert:licensed-stub",
        as_of="2026-12", vector_model="qwen3-embed-8b", vector_dim=4096, index="fts5+vectors",
        licence="lizenziert",
    ),
    "extern-cache": dict(
        name="Gecachter Fremdabruf (synthetisch)", cls="extern-gecacht", provenance="extern:extern-cache",
        as_of="2026-12-01", vector_model=None, vector_dim=None, index="fts5", licence="unklar",
    ),
    "domain-recht": dict(
        name="Domänenindex Recht", cls="lokal-offen", provenance="offen:domain-recht",
        as_of=None, vector_model=None, vector_dim=None, index="fts5", licence="eigen",
    ),
}


def _doc(source: str, doc: str, title: str, text: str) -> Doc:
    meta = SOURCES[source]
    return Doc(source, doc, meta["cls"], meta["provenance"], meta["as_of"], title, text, meta["vector_model"])


DOCS: tuple[Doc, ...] = (
    _doc("gesetze-lokal", "pruefg-1", "Prüfgesetz § 1",
         "Wer einem anderen schuldhaft einen Schaden an der Prüfmaschine zufügt, ist zum Ersatz verpflichtet."),
    _doc("gesetze-lokal", "pruefg-2", "Prüfgesetz § 2",
         "Der Ersatz umfasst die Reparatur der Prüfmaschine und den Ausfall der Prüfläufe."),
    _doc("wiki-lokal", "kolibri", "Kolibri-Rechenmaschine",
         "Die Kolibri-Rechenmaschine ist ein erfundenes Gerät mit sieben Zahnrädern und einer Kurbel."),
    _doc("wiki-lokal", "zahnrad", "Zahnrad",
         "Ein Zahnrad überträgt Drehmoment, die Kolibri-Rechenmaschine nutzt sieben davon."),
    _doc("licensed-stub", "kommentar-1", "Kommentierung zu § 1 Prüfgesetz",
         "Die Kommentierung betont dass der Maschinenschaden im Prüfgesetz nur bei nachweisbarem "
         "Verschulden des Betreibers zum Ersatz führt und dass Beweislast beim Geschädigten liegt."),
    _doc("licensed-stub", "kommentar-2", "Anmerkung zum Prüfläufe-Urteil",
         "Anmerkung zum Urteil über ausgefallene Prüfläufe der Erfinder der Kolibri-Rechenmaschine "
         "verlangt eine konkrete Darlegung des entgangenen Gewinns mit Belegen aus dem Prüfbetrieb."),
    _doc("extern-cache", "ext-1", "Gecachte Meldung zur Prüfmaschine",
         "Die gecachte Meldung berichtet über neue Prüfmaschinen in einer erfundenen Prüfhalle."),
)

#: Content of a simulated fetch (cache miss), stored in the stub's cache afterwards.
_FETCHED = Doc(
    "extern-cache", "ext-neu", "extern-gecacht", SOURCES["extern-cache"]["provenance"], "2026-12-10",
    "Frisch abgerufene Meldung", "Die frisch abgerufene Meldung nennt die Prüfhalle und ihre Prüfmaschine.",
)


def words(text: str) -> list[str]:
    return _WORD_RE.findall(text.lower())


def shingles(text: str, n: int = SHINGLE_WORDS) -> set[tuple[str, ...]]:
    ws = words(text)
    return {tuple(ws[i : i + n]) for i in range(max(0, len(ws) - n + 1))}


def _score(query: str, doc: Doc) -> float:
    qw = set(words(query))
    if not qw:
        return 0.0
    dw = words(doc.title + " " + doc.text)
    return float(sum(1 for w in dw if w in qw))


def _chunk(doc: Doc, score: float, *, with_vectors: bool, claim_class: str | None = None) -> dict[str, Any]:
    vector = None
    if with_vectors and doc.vector_model:
        # tiny deterministic vector: the stub does not compute embeddings
        vector = [round((zlib.crc32(f"{doc.doc}:{i}".encode()) % 1000) / 1000.0, 3) for i in range(4)]
    return {
        "chunk_id": f"{doc.source}:{doc.doc}#0",
        "source": doc.source,
        "class": claim_class or doc.cls,
        "provenance": doc.provenance,
        "as_of": doc.as_of,
        "title": doc.title,
        "text": doc.text,
        "vector_model": doc.vector_model,
        "vector": vector,
        "score": score,
    }


class KnowledgeHandler(StubHandler):
    stub: "KnowledgeStub"

    def _modes(self, text: str) -> dict[str, str]:
        return {m.group(1): (m.group(2) or "") for m in _MODE_RE.finditer(text)}

    def _headers(self, modes: dict[str, str]) -> dict[str, str]:
        if "noheader" in modes:
            return {}
        return {"X-Knowledge-Contract": "2" if "wrongver" in modes else str(CONTRACT)}

    def _error(self, status: int, code: str, message: str, modes: dict[str, str] | None = None) -> None:
        self.send_json(status, {"error": {"code": code, "message": message}}, self._headers(modes or {}))

    # ----- routes -----

    def do_GET(self) -> None:
        body = self.read_body()
        self.record(body)
        try:
            if self.path.split("?")[0] == "/sources":
                return self._sources()
            if self.path.split("?")[0] == "/titles":
                return self._titles()
            if self.path.split("?")[0] == "/health":
                return self.send_json(200, {"status": "ok"})
            self._error(404, "bad_request", "unknown path")
        except ClientGone:
            return

    def do_POST(self) -> None:
        body = self.read_body()
        self.record(body)
        try:
            path = self.path.split("?")[0]
            try:
                data = json.loads(body.decode("utf-8")) if body else None
            except ValueError:
                return self._error(400, "bad_request", "body is not JSON")
            if not isinstance(data, dict):
                return self._error(400, "bad_request", "body must be a JSON object")
            if path == "/search":
                return self._search(data)
            if path == "/taint/check":
                return self._taint(data)
            self._error(404, "bad_request", "unknown path")
        except ClientGone:
            return

    # ----- common fault handling -----

    def _faults(self, modes: dict[str, str]) -> bool:
        """Apply transport level faults. True when the request was already answered."""
        if "slow" in modes:
            self.wait(float(modes["slow"] or 0.3))
        if "rst" in modes:
            self.rst_close()
            return True
        if "down" in modes:
            self._error(503, "unavailable", "stub is down", modes)
            return True
        if "redirect" in modes:
            self.write(
                f"HTTP/1.1 307 Temporary Redirect\r\nLocation: {REDIRECT_TARGET}\r\nContent-Length: 0\r\n\r\n".encode()
            )
            return True
        if "badjson" in modes:
            raw = b"<html>not json</html>"
            head = f"HTTP/1.1 200 OK\r\nContent-Type: text/html\r\nContent-Length: {len(raw)}\r\n"
            head += "".join(f"{k}: {v}\r\n" for k, v in self._headers(modes).items()) + "\r\n"
            self.write(head.encode() + raw)
            return True
        return False

    # ----- /sources -----

    def _sources(self) -> None:
        items = []
        for sid, meta in SOURCES.items():
            count = sum(1 for d in self.stub.docs if d.source == sid)
            items.append({
                "id": sid, "name": meta["name"], "class": meta["cls"], "provenance": meta["provenance"],
                "as_of": meta["as_of"], "chunks": count, "vector_model": meta["vector_model"],
                "vector_dim": meta["vector_dim"], "index": meta["index"], "licence": meta["licence"],
                "status": "ok" if count else "empty",
            })
        self.send_json(200, {"contract": CONTRACT, "sources": items}, self._headers({}))

    # ----- /titles -----

    _TITLE_ALIASES = {"gesetze-lokal:pruefg-1": ["§ 1 Prüfgesetz"], "wiki-lokal:kolibri": ["Kolibri Rechenmaschine"]}

    def _titles(self) -> None:
        stub = self.stub
        mode = stub.title_mode
        self.stub.title_requests += 1
        if mode == "down":
            return self._error(503, "unavailable", "stub is down")
        if mode == "notfound":
            return self._error(404, "bad_request", "unknown path")
        query = parse_qs(urlsplit(self.path).query)
        classes = [c for c in (query.get("classes") or [""])[0].split(",") if c]
        try:
            limit = int((query.get("limit") or ["0"])[0])
        except ValueError:
            limit = 0
        if not classes or any(c not in CLASSES for c in classes) or not 1 <= limit <= 10_000:
            return self._error(400, "bad_request", "classes and limit (1..10000) are required")
        if "extern-gecacht" in classes:
            return self._error(403, "forbidden_class", "no title export for extern-gecacht")
        cursor = (query.get("cursor") or [None])[0]
        entries: list[dict[str, Any]] = []
        for doc in list(DOCS) + list(stub.extra_titles):
            if doc.cls in classes or mode == "leak":
                key = f"{doc.source}:{doc.doc}"
                entries.append({
                    "title": doc.title, "source": doc.source, "class": doc.cls,
                    "aliases": self._TITLE_ALIASES.get(key, []),
                })
        if mode == "badentry":
            entries.append({"title": "", "source": "x", "class": "lokal-offen"})
            entries.append({"source": "x", "class": "lokal-offen"})
        entries = [e for e in entries if e["class"] != "extern-gecacht"] if mode != "leak" else entries
        start = int(cursor) if cursor and cursor.isdigit() else 0
        page = entries[start : start + limit]
        nxt = str(start + limit) if start + limit < len(entries) else None
        if mode == "loop":
            nxt = "7"
        body = {"contract": CONTRACT, "entries": page, "next": nxt, "index_version": "stub-titles-1"}
        self.send_json(200, body, self._headers({"noheader": ""} if mode == "noheader" else {}))

    # ----- /search -----

    _SEARCH_FIELDS = {"query", "k", "classes", "sources", "allow_external", "taint", "sensitivity", "with_vectors"}
    _SEARCH_REQUIRED = {"query", "k", "classes", "allow_external", "taint", "sensitivity"}

    def _search(self, data: dict[str, Any]) -> None:
        started = time.monotonic()
        query = data.get("query")
        modes = {**self._modes(query if isinstance(query, str) else ""), **self.stub.forced_modes}
        if self._faults(modes):
            return
        problems = self._validate_search(data)
        if problems:
            return self._error(400, "bad_request", "; ".join(problems), modes)
        classes = list(data["classes"])
        taint = list(data["taint"])
        allow_external = bool(data["allow_external"])
        locked = data["sensitivity"] in ("mandat", "restricted")
        if allow_external and (taint or locked):
            return self._error(403, "forbidden_class", "external access is not allowed for this session", modes)
        external = "not-requested"
        if "extern-gecacht" in classes:
            external = "refused-taint" if (taint or locked) else ("cache-hit" if allow_external else "refused-class")
        serve_external = external == "cache-hit"

        wanted_sources = set(data.get("sources") or SOURCES)
        scored: list[tuple[float, Doc]] = []
        pool = list(self.stub.docs) + self.stub.fetched_docs()
        if serve_external and "fetch" in modes:
            fetched = self.stub.simulate_fetch(taint=taint, sensitivity=data["sensitivity"])
            if fetched is not None:
                pool.append(fetched)
                external = "fetched"
        for doc in pool:
            if doc.source not in wanted_sources:
                continue
            if "leak" not in modes and doc.cls not in classes:
                continue
            if doc.cls == "extern-gecacht" and "leak" not in modes and not serve_external:
                continue
            score = _score(query, doc)
            if score > 0 or "leak" in modes:
                scored.append((score, doc))
        scored.sort(key=lambda item: (-item[0], item[1].source, item[1].doc))
        if "leak" in modes:  # one of every class, regardless of the request
            seen: set[str] = set()
            leak = []
            for score, doc in scored:
                if doc.cls not in seen:
                    seen.add(doc.cls)
                    leak.append((score, doc))
            scored = leak
        scored = scored[: int(data["k"])]
        with_vectors = bool(data.get("with_vectors", False))
        hits = [_chunk(doc, score, with_vectors=with_vectors) for score, doc in scored]
        if "mislabel" in modes:
            lic = next(d for d in DOCS if d.cls == "lokal-lizenziert")
            hits.append(_chunk(lic, 1.0, with_vectors=False, claim_class="lokal-offen"))
        if "badchunk" in modes:
            bad = dict(hits[0]) if hits else _chunk(DOCS[0], 1.0, with_vectors=False)
            bad.pop("chunk_id", None)
            hits.append(bad)
        empty = [sid for sid in wanted_sources if not any(d.source == sid for d in DOCS)
                 and SOURCES.get(sid, {}).get("cls") in classes]
        body = {
            "contract": CONTRACT,
            "hits": hits,
            "diagnostics": {
                "sources_queried": sorted(s for s in wanted_sources if SOURCES.get(s, {}).get("cls") in classes),
                "sources_empty": sorted(empty),
                "sources_unavailable": [],
                "external": external,
                "took_ms": int((time.monotonic() - started) * 1000),
            },
        }
        self.send_json(200, body, self._headers(modes))

    def _validate_search(self, data: dict[str, Any]) -> list[str]:
        problems = []
        unknown = set(data) - self._SEARCH_FIELDS
        if unknown:
            problems.append("unknown fields: " + ", ".join(sorted(unknown)))
        missing = self._SEARCH_REQUIRED - set(data)
        if missing:
            problems.append("missing fields: " + ", ".join(sorted(missing)))
        if problems:
            return problems
        if not isinstance(data["query"], str) or not 1 <= len(data["query"]) <= 8000:
            problems.append("query must be 1..8000 characters")
        if not isinstance(data["k"], int) or isinstance(data["k"], bool) or not 1 <= data["k"] <= 50:
            problems.append("k must be 1..50")
        classes = data["classes"]
        if not isinstance(classes, list) or not classes or any(c not in CLASSES for c in classes):
            problems.append("classes must be a non-empty list of known classes")
        if not isinstance(data["allow_external"], bool):
            problems.append("allow_external must be a boolean")
        if not isinstance(data["taint"], list) or any(not isinstance(t, str) for t in data["taint"]):
            problems.append("taint must be a list of strings")
        if data["sensitivity"] not in SENSITIVITIES:
            problems.append("sensitivity unknown")
        return problems

    # ----- /taint/check -----

    def _taint(self, data: dict[str, Any]) -> None:
        text = data.get("text")
        modes = self._modes(text if isinstance(text, str) else "")
        if self._faults(modes):
            return
        if not isinstance(text, str) or data.get("stage") not in ("original", "masked") or set(data) - {"text", "stage"}:
            return self._error(400, "bad_request", "text and stage (original|masked) are required", modes)
        self.stub.taint_stages.append(data["stage"])
        if "unknown" in modes:
            verdict, overlap, matched = "unknown", 0.0, []
        else:
            overlap, matched = self.stub.fingerprint(text)
            verdict = "hit" if overlap >= TAINT_THRESHOLD else "clean"
        self.send_json(200, {
            "contract": CONTRACT, "verdict": verdict, "overlap": round(overlap, 4), "threshold": TAINT_THRESHOLD,
            "shingle_words": SHINGLE_WORDS, "matched_sources": matched, "index_version": "stub-1",
        }, self._headers(modes))


class KnowledgeStub(ThreadedStub):
    handler_cls = KnowledgeHandler

    def __init__(self, host: str = "127.0.0.1", *, extra_docs: tuple[Doc, ...] = ()) -> None:
        super().__init__(host)
        #: the built-in synthetic corpus plus whatever a test adds (canaries of the escalation tests, a public organisation, ...)
        self.docs: tuple[Doc, ...] = DOCS + tuple(extra_docs)
        self._lock = threading.Lock()
        self._fetched: list[Doc] = []
        #: behaviour of ``GET /titles`` (see the module docstring) and extra entries for paging tests
        self.title_mode = "ok"
        self.extra_titles: list[Doc] = []
        self.title_requests = 0
        #: fault modes applied to every ``/search`` (for callers that cannot put a marker into the query)
        self.forced_modes: dict[str, str] = {}
        #: one entry per (simulated) call of the fetcher; must stay empty for tainted sessions
        self.fetcher_calls: list[dict[str, Any]] = []
        #: ``stage`` of every /taint/check request
        self.taint_stages: list[str] = []
        self._index: dict[tuple[str, ...], str] = {}
        for doc in self.docs:
            if doc.cls == "lokal-lizenziert":
                for sh in shingles(doc.text):
                    self._index[sh] = doc.source

    # ----- fingerprint index -----

    def fingerprint(self, text: str) -> tuple[float, list[str]]:
        sh = shingles(text)
        if not sh:
            return 0.0, []
        hits = [s for s in sh if s in self._index]
        matched = sorted({self._index[s] for s in hits})
        return len(hits) / len(sh), matched

    # ----- simulated fetcher -----

    def simulate_fetch(self, *, taint: list[str], sensitivity: str) -> Doc | None:
        """What the real adapter does on a cache miss. The fetcher itself refuses tainted sessions."""
        if taint or sensitivity in ("mandat", "restricted"):
            return None
        with self._lock:
            self.fetcher_calls.append({"taint": list(taint), "sensitivity": sensitivity})
            if not any(d.doc == _FETCHED.doc for d in self._fetched):
                self._fetched.append(_FETCHED)  # mandatory cache: stored before it is served
            return _FETCHED

    def fetched_docs(self) -> list[Doc]:
        with self._lock:
            return list(self._fetched)

    @property
    def search_requests(self) -> list[Any]:
        return self.recorder.by_path("/search")

    @property
    def taint_requests(self) -> list[Any]:
        return self.recorder.by_path("/taint/check")
