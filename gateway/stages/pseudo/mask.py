"""Masking of an escalated request (DESIGN.md (f), steps 3, 5 and 6) and the stage object the transport core calls.

Scope of AP-15: *detect, replace, check the rest, translate back.* The decisions that come before
(client token, restricted and confidential lock, carrying-entity test, ``unmaskable``) belong to AP-04 and AP-16;
this stage only ever receives a request that has been granted an escalation. By itself it replaces
everything. The only exception is the ``keep`` argument of :meth:`PseudoStage.prepare`: organisations that the
escalation guard (``escalate.py``, AP-16) has proven public and carrying under ``allow-public`` stay in clear;
natural persons never can (the guard never puts one into ``keep``).

What happens to a request (``PseudoStage.prepare``):

1. **Every string that would leave the building is a text unit:** message contents (also list parts of
   type ``text``), participant names, reasoning and refusal text of earlier assistant turns, tool-call
   arguments of the history (parsed as JSON, only the string values are units), and the descriptions and
   titles inside tool and response schemas. Content that cannot be masked (images, audio, files) is
   refused with 422 ``escalation_unmaskable_content``. The fields ``user`` and ``metadata`` are removed.
2. **Detection** (local service, ``pii/service.py``) over every unit, then one table lookup per distinct
   surface (``mapping.Table``): same entity, same replacement, in every turn. The whole history is masked
   again on every call, so a lost table only changes the replacement names, never the correctness.
3. **Sweep.** Every known original form of the table is replaced everywhere, also where the detector
   stayed silent (the second mention of a surname the model missed).
4. **Rest check** (step 6): the detector runs again over the masked text. Whatever is found outside the
   inserted replacements is masked in another round; after ``MAX_ROUNDS`` rounds a remainder means 422
   ``escalation_masking_incomplete`` (types and counts, never content). A detector that cannot be reached
   means 503 ``pii_unavailable``: **nothing is ever sent unmasked**.
5. The model field is set to the escalation target, so the cloud name is the only one the upstream sees.

Fail-closed is the rule everywhere. Logs carry types and numbers only.
"""

from __future__ import annotations

import copy
import hashlib
import json
import re
import time
from collections import Counter, OrderedDict
from collections.abc import Awaitable, Callable
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any, Final, Protocol
from urllib.parse import urlsplit

import anyio
import httpcore

from gateway.config import Settings
from gateway.stages.inject.retrieve import ExternalTargetError, validate_local_url
from gateway.stages.pseudo.mapping import Table
from gateway.stages.pseudo.surrogates import Forbidden, SurrogateFactory
from gateway.stages.pseudo.unmask import (
    ChatStreamUnmasker,
    UnmaskIndex,
    UnmaskStats,
    unmask_completion,
)
from gateway.state import StateStore
from gateway.transport.netbackend import AsyncioNetworkBackend
from gateway.transport.upstream import keepalive_socket_options

if TYPE_CHECKING:
    from gateway.optout import Resolution

MIN_SCORE: Final = 0.5
MAX_ROUNDS: Final = 3
#: Message keys that carry no content.
_PLAIN_KEYS: Final = frozenset({"role", "tool_call_id", "type", "id", "index"})
#: Schema keys whose strings are prose and may be masked; everything else in a schema is structure.
_PROSE_KEYS: Final = frozenset({"description", "title"})
_DROPPED_FIELDS: Final = ("user", "metadata")
_DETECT_CACHE_SIZE: Final = 4096


class PseudoError(Exception):
    """The request cannot be pseudonymised. Never a reason to send it unmasked."""

    def __init__(self, status: int, code: str, message: str, *, counts: dict[str, int] | None = None, retryable: bool = False) -> None:
        super().__init__(message)
        self.status = status
        self.code = code
        self.message = message
        self.counts = counts or {}
        self.retryable = retryable


class PiiUnavailable(Exception):
    """The detection service did not answer."""


@dataclass(frozen=True, slots=True)
class Detected:
    start: int
    end: int
    type: str
    score: float


class PiiClient(Protocol):
    async def analyze(self, text: str, min_score: float) -> list[Detected]: ...

    async def aclose(self) -> None: ...


_TRANSPORT_ERRORS: Final = (httpcore.NetworkError, httpcore.TimeoutException, httpcore.ProtocolError, OSError)


class HttpPiiClient:
    """Client of ``pii/service.py``. One local target, no read limit (a long text takes as long as it takes),
    no retry, no redirect. Only the connection setup is bounded."""

    def __init__(self, base_url: str, *, settings: Settings | None = None, network_backend: httpcore.AsyncNetworkBackend | None = None) -> None:
        self.base_url = validate_local_url(base_url)
        parts = urlsplit(self.base_url)
        self._netloc = parts.netloc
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

    async def analyze(self, text: str, min_score: float) -> list[Detected]:
        body = json.dumps({"text": text, "min_score": min_score}, ensure_ascii=False).encode("utf-8")
        headers = [
            (b"host", self._netloc.encode("idna")),
            (b"content-type", b"application/json"),
            (b"accept", b"application/json"),
        ]
        try:
            response = await self._pool.request("POST", self.base_url + "/analyze", headers=headers, content=body)
        except ExternalTargetError:
            raise
        except _TRANSPORT_ERRORS as exc:
            raise PiiUnavailable(type(exc).__name__) from exc
        if response.status != 200:
            raise PiiUnavailable(f"http-{response.status}")
        try:
            data = json.loads(response.content)
            return [Detected(int(e["start"]), int(e["end"]), str(e["type"]), float(e["score"])) for e in data["entities"]]
        except (ValueError, KeyError, TypeError) as exc:
            raise PiiUnavailable("bad-response") from exc

    async def aclose(self) -> None:
        await self._pool.aclose()


class DetectorPiiClient:
    """The detector in this process, run in a worker thread. For tests and one-process set-ups; production
    uses the service so that CPU load cannot slow the streams (DESIGN.md (f), end of 'PII-Erkennung')."""

    def __init__(self, detector: Any) -> None:
        self.detector = detector

    async def analyze(self, text: str, min_score: float) -> list[Detected]:
        found = await anyio.to_thread.run_sync(lambda: self.detector.analyze(text, None, min_score))
        return [Detected(e.start, e.end, e.type, e.score) for e in found]

    async def aclose(self) -> None:
        return None


# --------------------------------------------------------------------------- text units


@dataclass(slots=True)
class _Unit:
    container: Any
    key: Any
    text: str
    masked: str = ""
    protected: list[tuple[int, int]] = field(default_factory=list)
    entities: list[Detected] = field(default_factory=list)
    #: role of the message the unit came from (``None`` for schema prose); the guard reads it, masking does not
    role: str | None = None


@dataclass(slots=True)
class _Collected:
    units: list[_Unit] = field(default_factory=list)
    #: JSON tool arguments that were parsed: (container, key, parsed object, original string)
    arguments: list[tuple[Any, str, Any, str]] = field(default_factory=list)


def _leaves(container: Any, out: list[_Unit], *, only_keys: frozenset[str] | None = None, under: bool = False) -> None:
    """Every string value inside a JSON structure becomes a unit (keys never do)."""
    if isinstance(container, dict):
        for key, value in container.items():
            if isinstance(value, str):
                if (only_keys is None or key in only_keys) and key not in _PLAIN_KEYS and value:
                    out.append(_Unit(container, key, value))
            else:
                _leaves(value, out, only_keys=only_keys)
    elif isinstance(container, list):
        for i, value in enumerate(container):
            if isinstance(value, str):
                if only_keys is None and value:
                    out.append(_Unit(container, i, value))
            else:
                _leaves(value, out, only_keys=only_keys)


def _arguments(fn: dict[str, Any], found: _Collected) -> None:
    arguments = fn.get("arguments")
    if not isinstance(arguments, str) or not arguments:
        return
    try:
        parsed = json.loads(arguments)
    except ValueError:
        found.units.append(_Unit(fn, "arguments", arguments))
        return
    if isinstance(parsed, str):
        found.units.append(_Unit(fn, "arguments", arguments))  # a bare JSON string: mask the raw text, it stays a valid string
        return
    before = len(found.units)
    _leaves(parsed, found.units)
    if len(found.units) > before:
        found.arguments.append((fn, "arguments", parsed, arguments))


def _content(msg: dict[str, Any], found: _Collected) -> None:
    content = msg.get("content")
    if isinstance(content, str):
        if content:
            found.units.append(_Unit(msg, "content", content))
        return
    if isinstance(content, list):
        for part in content:
            if isinstance(part, str):
                raise PseudoError(422, "escalation_unmaskable_content", "message content parts must be objects")
            kind = part.get("type") if isinstance(part, dict) else None
            if isinstance(part, dict) and kind in (None, "text") and isinstance(part.get("text"), str):
                if part["text"]:
                    found.units.append(_Unit(part, "text", part["text"]))
                continue
            label = kind if isinstance(kind, str) and re.fullmatch(r"[A-Za-z0-9_.-]{1,32}", kind) else "unknown"
            raise PseudoError(
                422,
                "escalation_unmaskable_content",
                f"content of type '{label}' cannot be pseudonymised, so it is not sent to the cloud",
            )


def collect_units(body: dict[str, Any]) -> _Collected:
    found = _Collected()
    for msg in body.get("messages") or []:
        if not isinstance(msg, dict):
            raise PseudoError(422, "escalation_unmaskable_content", "messages must be objects")
        first = len(found.units)
        for key, value in msg.items():
            if key in _PLAIN_KEYS or value is None:
                continue
            if key == "content":
                _content(msg, found)
            elif key == "tool_calls":
                for call in value if isinstance(value, list) else []:
                    fn = call.get("function") if isinstance(call, dict) else None
                    if isinstance(fn, dict):
                        _arguments(fn, found)
            elif key == "function_call":
                if isinstance(value, dict):
                    _arguments(value, found)
            elif isinstance(value, str):
                if value:
                    found.units.append(_Unit(msg, key, value))
            elif isinstance(value, (list, dict)):
                _leaves(value, found.units)
        role = msg.get("role") if isinstance(msg.get("role"), str) else None
        for unit in found.units[first:]:
            unit.role = role
    for key in ("tools", "functions", "response_format"):
        if key in body:
            _leaves(body[key], found.units, only_keys=_PROSE_KEYS)
    if isinstance(body.get("prediction"), dict):
        _leaves(body["prediction"], found.units)
    return found


# --------------------------------------------------------------------------- the stage


@dataclass(slots=True)
class MaskStats:
    """Numbers about one masking run, for the audit line and the ``gateway`` field. No content."""

    replaced: Counter[str] = field(default_factory=Counter)
    created: Counter[str] = field(default_factory=Counter)
    reused: Counter[str] = field(default_factory=Counter)
    units: int = 0
    rounds: int = 0
    recollided: int = 0
    degraded: bool = False
    seconds: float = 0.0

    def as_log(self) -> dict[str, Any]:
        return {
            "replaced": dict(sorted(self.replaced.items())),
            "entities_created": dict(sorted(self.created.items())),
            "entities_reused": dict(sorted(self.reused.items())),
            "units": self.units,
            "rest_rounds": self.rounds,
            "recollided": self.recollided,
            "state_degraded": self.degraded,
            "seconds": round(self.seconds, 3),
        }


@dataclass(slots=True)
class Prepared:
    """A masked request and everything needed to translate its answer back."""

    body: bytes
    stats: MaskStats
    table: Table
    index: UnmaskIndex
    unmask_stats: UnmaskStats = field(default_factory=UnmaskStats)

    def stream_unmasker(self) -> ChatStreamUnmasker:
        return ChatStreamUnmasker(self.index, self.unmask_stats)

    def unmask_body(self, payload: bytes) -> bytes:
        """A finished answer. Bytes stay as the cloud wrote them when nothing had to be translated."""
        try:
            parsed = json.loads(payload)
        except ValueError:
            return payload
        if not isinstance(parsed, dict):
            return payload
        before = self.unmask_stats.replaced
        translated = unmask_completion(parsed, self.index, self.unmask_stats)
        if self.unmask_stats.replaced == before:
            return payload
        return json.dumps(translated, ensure_ascii=False).encode("utf-8")

    def annotation(self) -> dict[str, Any]:
        """Content-free summary for the ``gateway`` extension field (replacements per type, translated, ambiguous)."""
        return {
            "masked": dict(sorted(self.stats.replaced.items())),
            "unmasked": self.unmask_stats.replaced,
            "ambiguous": self.unmask_stats.ambiguous,
        }

    async def finish(self) -> None:
        """After the answer: record surface forms and use, for the state store. Failures never matter here."""
        await self.table.persist_variants()
        await self.table.touch(self.unmask_stats.used)


StoreOpener = Callable[[], Awaitable[StateStore | None]]


class PseudoStage:
    """K8, the pseudonymiser: masks escalated requests, translates their answers."""

    def __init__(
        self,
        pii: PiiClient,
        *,
        store: StoreOpener | None = None,
        min_score: float = MIN_SCORE,
        factory: SurrogateFactory | None = None,
        concurrency: int = 8,
    ) -> None:
        self.pii = pii
        self._open_store = store
        self.min_score = min_score
        self.factory = factory or SurrogateFactory()
        self._limit = anyio.Semaphore(concurrency)
        self._cache: OrderedDict[str, tuple[Detected, ...]] = OrderedDict()
        self._store: StateStore | None = None
        self._store_tried = False

    async def aclose(self) -> None:
        await self.pii.aclose()

    async def _state(self) -> StateStore | None:
        if not self._store_tried:
            self._store_tried = True
            if self._open_store is not None:
                try:
                    self._store = await self._open_store()
                except Exception:  # noqa: BLE001 - the state is an optimisation: no store means a table in memory
                    self._store = None
        return self._store

    # ------------------------------------------------------------------ detection

    async def _detect(self, text: str) -> list[Detected]:
        key = hashlib.sha256(f"{self.min_score}\x00{text}".encode()).hexdigest()
        hit = self._cache.get(key)
        if hit is not None:
            self._cache.move_to_end(key)
            return list(hit)
        try:
            async with self._limit:
                found = await self.pii.analyze(text, self.min_score)
        except PiiUnavailable as exc:
            raise PseudoError(
                503, "pii_unavailable", "the local PII detection is not available, so nothing is sent to the cloud", retryable=True
            ) from exc
        self._cache[key] = tuple(found)
        if len(self._cache) > _DETECT_CACHE_SIZE:
            self._cache.popitem(last=False)
        return found

    # ------------------------------------------------------------------ the request

    async def survey(self, upstream_body: bytes) -> list[SurveyUnit]:
        """Detect over every text unit without changing anything (for the guard's carrying-entity test, AP-16).

        Same units, same detector, same cache as :meth:`prepare`, so a request that is surveyed first costs
        the detector nothing twice. Raises :class:`PseudoError` like ``prepare`` does.
        """
        body = _parse_chat_body(upstream_body)
        found = collect_units(body)
        results: list[list[Detected]] = [[] for _ in found.units]
        failures: list[PseudoError] = []

        async def detect(i: int) -> None:
            try:
                results[i] = await self._detect(found.units[i].text)
            except PseudoError as exc:
                failures.append(exc)

        async with anyio.create_task_group() as group:
            for i in range(len(found.units)):
                group.start_soon(detect, i)
        if failures:
            raise failures[0]
        return [SurveyUnit(u.role, u.text, tuple(r)) for u, r in zip(found.units, results, strict=True)]

    async def prepare(self, upstream_body: bytes, resolution: Resolution, *, keep: frozenset[str] = frozenset()) -> Prepared:
        """Mask the body of a granted escalation. Raises :class:`PseudoError`; the caller answers it, nothing is forwarded.

        ``keep``: organisation names (any spelling, compared case-insensitively) that stay in clear. Only the
        escalation guard fills it, and only under ``allow-public`` with organisations it has proven public.
        """
        started = time.monotonic()
        body = _parse_chat_body(upstream_body)
        assert resolution.escalation is not None
        body = copy.deepcopy(body)
        found = collect_units(body)
        texts = [u.text for u in found.units]
        forbidden = Forbidden()
        for text in texts:
            forbidden.add_text(text)
        session = session_key(resolution.client_id, resolution.session, body)
        table = Table(session, await self._state(), self.factory, forbidden)
        await table.load()
        stats = MaskStats(units=len(texts))
        run = _Run(self, table, stats, frozenset(_fold(k) for k in keep))
        await run.mask(found)
        for key in _DROPPED_FIELDS:
            body.pop(key, None)
        body["model"] = resolution.escalation.model
        stats.created, stats.reused = table.created, table.reused
        stats.recollided, stats.degraded = table.recollided, table.degraded
        stats.seconds = time.monotonic() - started
        index = UnmaskIndex(table.forms())
        try:
            encoded = json.dumps(body, ensure_ascii=False).encode("utf-8")
        except UnicodeEncodeError:  # a lone surrogate from an escape sequence in the client's JSON: send it escaped
            encoded = json.dumps(body, ensure_ascii=True).encode("ascii")
        return Prepared(encoded, stats, table, index)


@dataclass(frozen=True, slots=True)
class SurveyUnit:
    """One text unit of a request with what the detector found in it (offsets into ``text``)."""

    role: str | None
    text: str
    entities: tuple[Detected, ...]


def _parse_chat_body(upstream_body: bytes) -> dict[str, Any]:
    try:
        body = json.loads(upstream_body)
    except ValueError as exc:
        raise PseudoError(422, "escalation_unmaskable_content", "the request body is not JSON") from exc
    if not isinstance(body, dict) or not isinstance(body.get("messages"), list):
        raise PseudoError(422, "escalation_unmaskable_content", "the request has no message list")
    return body


def _fold(text: str) -> str:
    """Comparison form of a name: case-folded, whitespace collapsed."""
    return " ".join(text.casefold().split())


def session_key(client_id: str | None, session: str | None, body: dict[str, Any]) -> str:
    """``X-Gateway-Session`` (per client), else derived from the client and the messages up to the first user turn.

    The derived key is stable over a conversation as long as the client resends its history.
    """
    if session:
        return f"{client_id or '-'}:{session}"
    digest = hashlib.sha256((client_id or "-").encode())
    for msg in body.get("messages") or []:
        if not isinstance(msg, dict):
            continue
        digest.update(b"\x00" + str(msg.get("role")).encode() + b"\x00")
        digest.update(json.dumps(msg.get("content"), sort_keys=True, ensure_ascii=False).encode("utf-8"))
        if msg.get("role") == "user":
            break
    return f"{client_id or '-'}:derived:{digest.hexdigest()[:40]}"


# --------------------------------------------------------------------------- one masking run


class _Run:
    def __init__(self, stage: PseudoStage, table: Table, stats: MaskStats, keep: frozenset[str] = frozenset()) -> None:
        self.stage = stage
        self.table = table
        self.stats = stats
        self.keep = keep
        self._sweep_version = -1
        self._sweep_re: re.Pattern[str] | None = None
        self._sweep_types: dict[str, str] = {}

    # ----- sweep over known original forms

    def _sweep(self) -> tuple[re.Pattern[str] | None, dict[str, str]]:
        """Pattern over every original form the table knows, and the type of each."""
        if self._sweep_version != self.table.version:
            types = {surface: type_ for surface, type_ in self.table.sweep_surfaces() if len(surface) >= 3}
            ordered = sorted(types, key=lambda s: (-len(s), s))
            self._sweep_types = types
            self._sweep_re = re.compile(r"(?<!\w)(?:" + "|".join(map(re.escape, ordered)) + r")(?!\w)") if ordered else None
            self._sweep_version = self.table.version
        return self._sweep_re, self._sweep_types

    def _kept(self, type_: str, surface: str) -> bool:
        """An organisation span that is (part of) a name the guard cleared for clear text."""
        if type_ != "ORG":
            return False
        folded = _fold(surface)
        return any(folded == k or (len(folded) >= 3 and folded in k) or (len(k) >= 3 and k in folded) for k in self.keep)

    # ----- the passes

    async def mask(self, found: _Collected) -> None:
        units = found.units
        results: list[list[Detected]] = [[] for _ in units]

        failures: list[PseudoError] = []

        async def detect(i: int) -> None:
            try:
                results[i] = await self.stage._detect(units[i].text)
            except PseudoError as exc:  # kept out of the task group: no exception groups for the caller
                failures.append(exc)

        async with anyio.create_task_group() as group:
            for i in range(len(units)):
                group.start_soon(detect, i)
        if failures:
            raise failures[0]
        # pass A: every distinct surface gets its entity, in the order of appearance
        for unit, detections in zip(units, results, strict=True):
            if self.keep:  # allow-public: a proven public organisation stays as it is
                detections = [d for d in detections if not self._kept(d.type, unit.text[d.start : d.end])]
            unit.entities = detections
            for ent in detections:
                await self.table.resolve(ent.type, unit.text[ent.start : ent.end])
        # pass B: replace detected spans and known forms
        for unit in units:
            unit.masked, unit.protected = self._apply(unit.text, self._plan(unit.text, unit.entities), [])
        # pass C: rest check, units one after the other (they share the table)
        for unit in units:
            await self._rest(unit)
        for unit in units:
            unit.container[unit.key] = unit.masked
        for container, key, parsed, original in found.arguments:
            container[key] = json.dumps(parsed, ensure_ascii=False) if parsed is not None else original

    def _plan(
        self, text: str, detections: list[Detected], protected: list[tuple[int, int]] | None = None
    ) -> list[tuple[int, int, str, str]]:
        """Replacements ``(start, end, form, type)`` without overlaps: detected spans first, then the sweep."""
        planned: list[tuple[int, int, str, str]] = []
        taken: list[tuple[int, int]] = list(protected or [])  # replacements already in the text are never touched again
        for ent in sorted(detections, key=lambda e: (e.start, -e.end)):
            if any(ent.start < b and a < ent.end for a, b in taken):
                continue
            surface = text[ent.start : ent.end]
            hit = self.table.lookup(ent.type, surface)
            if hit is None:  # cannot happen after pass A; never skip a detection silently
                raise PseudoError(500, "internal_error", "pseudonym table has no entry for a detected span")
            planned.append((ent.start, ent.end, hit[1], ent.type))
            taken.append((ent.start, ent.end))
        regex, types = self._sweep()
        if regex is not None:
            for m in regex.finditer(text):
                if any(m.start() < b and a < m.end() for a, b in taken):
                    continue
                type_ = types[m.group(0)]
                hit = self.table.try_known(type_, m.group(0))
                if hit is None:
                    continue
                planned.append((m.start(), m.end(), hit[1], type_))
                taken.append((m.start(), m.end()))
        planned.sort()
        return planned

    def _apply(
        self, text: str, planned: list[tuple[int, int, str, str]], protected: list[tuple[int, int]]
    ) -> tuple[str, list[tuple[int, int]]]:
        out: list[str] = []
        new_protected: list[tuple[int, int]] = []
        pos = 0
        shift = 0
        shifts: list[tuple[int, int]] = []  # (old end, cumulative shift after it)
        for start, end, form, type_ in planned:
            out.append(text[pos:start])
            new_start = start + shift
            out.append(form)
            new_protected.append((new_start, new_start + len(form)))
            shift += len(form) - (end - start)
            shifts.append((end, shift))
            pos = end
            self.stats.replaced[type_] += 1
        out.append(text[pos:])
        for a, b in protected:
            moved = 0
            for end, cumulative in shifts:
                if end <= a:
                    moved = cumulative
                else:
                    break
            new_protected.append((a + moved, b + moved))
        return "".join(out), sorted(new_protected)

    async def _rest(self, unit: _Unit) -> None:
        """Detect again over the masked text; mask what remains outside our replacements; no remainder, no send."""
        for round_no in range(MAX_ROUNDS + 1):
            candidates = await self._remainder(unit)
            if not candidates:
                self.stats.rounds = max(self.stats.rounds, round_no)
                return
            if round_no == MAX_ROUNDS:
                counts = Counter(c.type for c in candidates)
                raise PseudoError(
                    422,
                    "escalation_masking_incomplete",
                    "the text still contains personal data after masking (types: "
                    + ", ".join(f"{t} x{n}" for t, n in sorted(counts.items()))
                    + "); nothing was sent to the cloud. Use the local models for this task",
                    counts=dict(counts),
                )
            for cand in candidates:
                await self.table.resolve(cand.type, unit.masked[cand.start : cand.end])
            plan = self._plan(unit.masked, candidates, unit.protected)
            # replacements inside protected spans cannot occur (candidates were cut), so the spans stay valid
            unit.masked, unit.protected = self._apply(unit.masked, plan, unit.protected)

    async def _remainder(self, unit: _Unit) -> list[Detected]:
        text = unit.masked
        found: list[Detected] = []
        for ent in await self.stage._detect(text):
            if self.keep and self._kept(ent.type, text[ent.start : ent.end]):
                continue
            for start, end in _outside(ent.start, ent.end, unit.protected):
                piece = text[start:end]
                stripped = piece.strip(" \t\r\n.,;:!?()[]{}\"'„“”«»")
                if sum(c.isalnum() for c in stripped) < 2:
                    continue
                offset = piece.index(stripped)
                found.append(Detected(start + offset, start + offset + len(stripped), ent.type, ent.score))
        regex, types = self._sweep()
        if regex is not None:
            for m in regex.finditer(text):
                if any(m.start() < b and a < m.end() for a, b in unit.protected):
                    continue
                found.append(Detected(m.start(), m.end(), types[m.group(0)], 1.0))
        found.sort(key=lambda e: (e.start, -e.end))
        merged: list[Detected] = []
        for ent in found:
            if merged and ent.start < merged[-1].end:
                continue
            merged.append(ent)
        return merged


def _outside(start: int, end: int, protected: list[tuple[int, int]]) -> list[tuple[int, int]]:
    """The parts of ``[start, end)`` that are not inside a protected span."""
    pieces = [(start, end)]
    for a, b in protected:
        nxt: list[tuple[int, int]] = []
        for s, e in pieces:
            if b <= s or e <= a:
                nxt.append((s, e))
                continue
            if s < a:
                nxt.append((s, a))
            if b < e:
                nxt.append((b, e))
        pieces = nxt
    return pieces
