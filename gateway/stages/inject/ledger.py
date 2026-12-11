"""Ledger of the injection stage (AP-10, DESIGN.md (b) K4/K10 and (c)).

What it remembers, per session:

* **Turn records**, key = session + hash of the user turn (``insert.turn_key``): the exact text of the block that
  was put in front of that turn (or the fact that there was none), the passages' chunk ids and source classes.
  This is what makes the block byte-identical at every step of a tool loop: the stage does not search again, it
  puts the stored text back.
* **One session record**: the concept keys that were searched and the chunk ids that were injected (rules R0 and
  "new concept" in ``novelty.py``).
* **The taint** ``restricted`` once a licensed passage was injected (DESIGN.md (f)). It is never removed.

Storage is the state store (AP-11, encrypted, expiring) when the gateway has a state key; otherwise a bounded
in-memory store with the same interface. **Neither is ever a precondition for a correct answer:** a lost or failing
store means "search again" (``get_turn`` answers None, ``put_turn`` answers False, nothing is raised). The one
exception is the taint, which fails closed: ``is_tainted`` answers True when the store cannot say, and
``add_taint`` reports failure so that the caller does not inject the licensed passage at all.

Content: a turn record holds passage text. In the state store it is sealed like every other value; in memory it
lives for the idle time of the session. It is never logged.
"""

from __future__ import annotations

import time
from collections import OrderedDict
from collections.abc import Awaitable, Callable
from dataclasses import dataclass, field
from typing import Any, Final, Protocol

from gateway.state import StateError

TAINT_KIND: Final = "restricted"
TAINT_REASON: Final = "restricted_injected"  # same code as ``REASON_INJECTED`` of the escalation guard
SESSION_KEY: Final = "session"
TURN_PREFIX: Final = "turn:"
#: Concept keys and chunk ids kept per session; the oldest fall out first (a bound on the record, not on any text).
MAX_SESSION_ITEMS: Final = 2_000


# --------------------------------------------------------------------------- records


@dataclass(frozen=True, slots=True)
class TurnRecord:
    """The decision for one user turn. ``block`` None: the stage looked and had nothing to add."""

    block: str | None = None
    #: Number of passages in the block (what ``X-Gateway-Applied`` reports).
    passages: int = 0
    #: Passages that were left out because the session or the context already had them.
    skipped: int = 0
    chunk_ids: tuple[str, ...] = ()
    #: Source classes of the passages in the block; a replay checks them against the rights of the request.
    classes: tuple[str, ...] = ()

    def as_json(self) -> dict[str, Any]:
        return {
            "v": 1,
            "block": self.block,
            "passages": self.passages,
            "skipped": self.skipped,
            "chunks": list(self.chunk_ids),
            "classes": list(self.classes),
        }

    @classmethod
    def from_json(cls, raw: Any) -> TurnRecord | None:
        """None for anything that is not a version 1 record: it is treated as lost."""
        if not isinstance(raw, dict) or raw.get("v") != 1:
            return None
        block = raw.get("block")
        chunks, classes = raw.get("chunks", []), raw.get("classes", [])
        if (
            not (block is None or isinstance(block, str))
            or not isinstance(chunks, list)
            or not isinstance(classes, list)
            or not all(isinstance(x, str) for x in (*chunks, *classes))
        ):
            return None
        try:
            return cls(block, int(raw.get("passages", 0)), int(raw.get("skipped", 0)), tuple(chunks), tuple(classes))
        except (TypeError, ValueError):
            return None


@dataclass(frozen=True, slots=True)
class SessionRecord:
    concepts: tuple[str, ...] = ()
    chunks: tuple[str, ...] = ()

    def merged(self, concepts: tuple[str, ...], chunks: tuple[str, ...]) -> SessionRecord:
        return SessionRecord(_merge(self.concepts, concepts), _merge(self.chunks, chunks))

    def as_json(self) -> dict[str, Any]:
        return {"v": 1, "concepts": list(self.concepts), "chunks": list(self.chunks)}

    @classmethod
    def from_json(cls, raw: Any) -> SessionRecord:
        if isinstance(raw, dict) and raw.get("v") == 1:
            concepts, chunks = raw.get("concepts", []), raw.get("chunks", [])
            if isinstance(concepts, list) and isinstance(chunks, list) and all(isinstance(x, str) for x in (*concepts, *chunks)):
                return cls(tuple(concepts), tuple(chunks))
        return cls()


def _merge(old: tuple[str, ...], new: tuple[str, ...]) -> tuple[str, ...]:
    seen = dict.fromkeys(old)
    for item in new:
        seen.pop(item, None)
        seen[item] = None
    items = tuple(seen)
    return items[-MAX_SESSION_ITEMS:]


# --------------------------------------------------------------------------- backends


class LedgerBackend(Protocol):
    """The part of ``StateStore`` the ledger uses (and what ``MemoryBackend`` offers in its place)."""

    async def ledger_put(self, session: str, turn_key: str, value: Any) -> None: ...

    async def ledger_get(self, session: str, turn_key: str) -> Any | None: ...

    async def taint_add(self, session: str, kind: str, reason: str) -> bool: ...

    async def is_tainted(self, session: str, kind: str | None = None) -> bool: ...


class MemoryBackend:
    """Bounded in-process fallback: least recently used out, idle sessions expire. Same semantics as the state store."""

    def __init__(self, *, max_entries: int = 10_000, ttl_s: float = 86_400.0, clock: Callable[[], float] = time.monotonic) -> None:
        self._max = max_entries
        self._ttl = ttl_s
        self._clock = clock
        self._items: OrderedDict[tuple[str, str], tuple[float, Any]] = OrderedDict()
        self._taints: dict[str, tuple[float, set[str]]] = {}

    def _expired(self, stamp: float, now: float) -> bool:
        return now - stamp > self._ttl

    async def ledger_put(self, session: str, turn_key: str, value: Any) -> None:
        self._items[(session, turn_key)] = (self._clock(), value)
        self._items.move_to_end((session, turn_key))
        while len(self._items) > self._max:
            self._items.popitem(last=False)

    async def ledger_get(self, session: str, turn_key: str) -> Any | None:
        item = self._items.get((session, turn_key))
        if item is None:
            return None
        now = self._clock()
        if self._expired(item[0], now):
            del self._items[(session, turn_key)]
            return None
        self._items[(session, turn_key)] = (now, item[1])
        self._items.move_to_end((session, turn_key))
        return item[1]

    async def taint_add(self, session: str, kind: str, reason: str) -> bool:
        now = self._clock()
        stamp, kinds = self._taints.get(session, (now, set()))
        new = kind not in kinds
        kinds.add(kind)
        self._taints[session] = (now, kinds)
        # a taint outlives the ledger entries of its session in memory just as it outlives them in the store:
        # it is kept for the idle time of the session and refreshed by every use
        if len(self._taints) > self._max:
            oldest = min(self._taints, key=lambda s: self._taints[s][0])
            del self._taints[oldest]
        return new

    async def is_tainted(self, session: str, kind: str | None = None) -> bool:
        item = self._taints.get(session)
        if item is None:
            return False
        now = self._clock()
        if self._expired(item[0], now):
            del self._taints[session]
            return False
        self._taints[session] = (now, item[1])
        return kind is None or kind in item[1]


StoreProvider = Callable[[], Awaitable[Any]]


# --------------------------------------------------------------------------- the ledger


@dataclass
class Ledger:
    """Turn and session records plus the taint, over the state store when there is one."""

    #: Awaitable that yields the ``StateStore`` (or None); called for every operation, so it should be cached.
    provider: StoreProvider | None = None
    memory: MemoryBackend = field(default_factory=MemoryBackend)
    #: Operations that failed on the store since the start (for ``/_gw/status``); never content.
    failures: int = 0
    #: ``state`` or ``memory``: what the last operation used.
    backend: str = "memory"

    async def _backend(self) -> LedgerBackend:
        if self.provider is not None:
            try:
                store = await self.provider()
            except Exception:  # noqa: BLE001 - no store: the in-memory ledger takes over
                store = None
            if store is not None:
                self.backend = "state"
                return store
        self.backend = "memory"
        return self.memory

    # ----- turns -----

    async def get_turn(self, session: str, key: str) -> TurnRecord | None:
        try:
            raw = await (await self._backend()).ledger_get(session, TURN_PREFIX + key)
        except (StateError, OSError):
            self.failures += 1
            return None
        return TurnRecord.from_json(raw) if raw is not None else None

    async def put_turn(self, session: str, key: str, record: TurnRecord) -> bool:
        try:
            await (await self._backend()).ledger_put(session, TURN_PREFIX + key, record.as_json())
        except (StateError, OSError):
            self.failures += 1
            return False
        return True

    # ----- session -----

    async def get_session(self, session: str) -> SessionRecord:
        try:
            raw = await (await self._backend()).ledger_get(session, SESSION_KEY)
        except (StateError, OSError):
            self.failures += 1
            return SessionRecord()
        return SessionRecord.from_json(raw)

    async def note_session(self, session: str, *, concepts: tuple[str, ...], chunks: tuple[str, ...]) -> bool:
        """Add concept keys and chunk ids to the session record (read, merge, write; a lost update only costs a search)."""
        current = await self.get_session(session)
        try:
            await (await self._backend()).ledger_put(session, SESSION_KEY, current.merged(concepts, chunks).as_json())
        except (StateError, OSError):
            self.failures += 1
            return False
        return True

    # ----- taint (fails closed) -----

    async def is_tainted(self, session: str) -> bool:
        """True when the session carries the taint, **and when that cannot be found out**."""
        try:
            return await (await self._backend()).is_tainted(session, TAINT_KIND)
        except (StateError, OSError):
            self.failures += 1
            return True

    async def add_taint(self, session: str) -> bool:
        """Record the taint. False means it is not recorded and the licensed passage must not be injected."""
        try:
            await (await self._backend()).taint_add(session, TAINT_KIND, TAINT_REASON)
        except (StateError, OSError):
            self.failures += 1
            return False
        return True

    def snapshot(self) -> dict[str, Any]:
        return {"backend": self.backend, "failures": self.failures}


__all__ = [
    "Ledger",
    "LedgerBackend",
    "MAX_SESSION_ITEMS",
    "MemoryBackend",
    "SessionRecord",
    "TAINT_KIND",
    "TAINT_REASON",
    "TurnRecord",
]
