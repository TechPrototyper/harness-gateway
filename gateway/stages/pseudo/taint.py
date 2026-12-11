"""Session taint (DESIGN.md (f), "restricted-Sperre und confidential-Sperre", barriers 2 and 3).

A session carries the taint ``restricted`` as soon as one of these happened in it: a source of the class
``lokal-lizenziert`` was injected, a tool of a restricted source (legal-database tool) appears in the request, or a
provenance mark, source id or fingerprint hit of the restricted configuration shows up in the text. The taint is
permanent. There is no way to remove it, and no header, policy field or parameter reaches this module.

Two ways to know about it, and the guard uses both:

* **Derived from the request** (:func:`derive_request_taint`), always, without any state. The request carries its own
  history, so a lost state store never opens the lock. This extends ``RestrictedSources.request_taint`` (AP-04) by the
  generic provenance prefix of the knowledge-adapter contract (``lizenziert:``) and by a scan of everything else a
  request can carry (tool descriptions, response schemas), not only the messages.
* **Remembered in the state store** (:class:`TaintTracker`), so that a later request of the same session without the
  telltale text is still locked. If the state is configured but cannot answer, the answer is *unknown*, and unknown
  means refusal (never "no taint").

Reasons are short content-free codes. The unusable-configuration reason is never stored: it describes the gateway,
not the session, and must not lock a session for good after the operator repairs the file.
"""

from __future__ import annotations

import json
import re
from collections.abc import Awaitable, Callable, Iterable, Mapping
from dataclasses import dataclass
from typing import Any, Final, Literal

from gateway.restricted_sources import REASON_MARK, REASON_TOOL, REASON_UNAVAILABLE, RestrictedSources
from gateway.state import StateStore

TAINT_KIND: Final = "restricted"

REASON_PROVENANCE_PREFIX: Final = "restricted_provenance_prefix"
REASON_FINGERPRINT: Final = "restricted_fingerprint"
REASON_INJECTED: Final = "restricted_injected"
REASON_SESSION: Final = "restricted_session"
#: Reasons that describe the session and are stored. Everything else is a condition of the gateway.
PERSISTENT_REASONS: Final = frozenset(
    {REASON_TOOL, REASON_MARK, REASON_PROVENANCE_PREFIX, REASON_FINGERPRINT, REASON_INJECTED}
)

#: Provenance prefix of the knowledge-adapter contract (``docs/wissensadapter-vertrag.md``, section 3): a mark of the
#: form ``lizenziert:<source>[@<as-of>]``. The prefix is part of the public contract, no concrete source name.
_LICENSED_PREFIX: Final = re.compile(r"(?<![\w])lizenziert:[^\s\"'\]\)>,;]{1,64}", re.IGNORECASE)

#: Top-level keys whose strings are not content that could carry a mark.
_SKIPPED_KEYS: Final = frozenset({"model"})


def _strings(value: Any, *, depth: int = 0) -> Iterable[str]:
    if depth > 12:
        return
    if isinstance(value, str):
        yield value
    elif isinstance(value, Mapping):
        for item in value.values():
            yield from _strings(item, depth=depth + 1)
    elif isinstance(value, (list, tuple)):
        for item in value:
            yield from _strings(item, depth=depth + 1)


def derive_request_taint(restricted: RestrictedSources, body: bytes | Mapping[str, Any] | None) -> str | None:
    """Content-free reason when the request itself shows the restricted taint, else ``None``.

    Strictly more than ``RestrictedSources.request_taint``: that one reads tool names and the message texts;
    this one also reads every other string of the request and the generic provenance prefix. Fail-closed like the
    original (unusable configuration, unreadable body).
    """
    if restricted.fail_closed:
        return REASON_UNAVAILABLE
    if body is None:
        return None
    doc: Any = body
    if isinstance(body, (bytes, bytearray)):
        try:
            doc = json.loads(body)
        except (ValueError, UnicodeDecodeError):
            return REASON_UNAVAILABLE
    if not isinstance(doc, Mapping):
        return REASON_UNAVAILABLE
    reason = restricted.request_taint(doc)
    if reason is not None:
        return reason
    needles = tuple(sorted({s.casefold() for s in (*restricted.source_ids, *restricted.provenance_marks)}))
    for key, value in doc.items():
        if key in _SKIPPED_KEYS:
            continue
        for text in _strings(value):
            if _LICENSED_PREFIX.search(text):
                return REASON_PROVENANCE_PREFIX
            if needles:
                folded = text.casefold()
                if any(needle in folded for needle in needles):
                    return REASON_MARK
    return None


@dataclass(frozen=True, slots=True)
class SessionTaint:
    """What the state knows about a session."""

    #: ``tainted``: a stored taint exists. ``clean``: the store answered, none. ``absent``: no state configured,
    #: nothing to ask (the request-derived taint is then the only source). ``unknown``: state configured, cannot answer.
    status: Literal["tainted", "clean", "absent", "unknown"]
    reason: str | None = None

    @property
    def blocks(self) -> bool:
        return self.status in ("tainted", "unknown")


StoreOpener = Callable[[], Awaitable[StateStore | None]]


class TaintTracker:
    """Reads and writes the session taint in the state store (K10). Never raises into the data path."""

    def __init__(self, opener: StoreOpener | None, *, required: bool | None = None, ledger: Any = None) -> None:
        self._opener = opener
        #: the injection ledger (AP-10): it sets the taint when a licensed passage goes into a block, in the same store when
        #: there is one and in memory when there is none. ``is_tainted`` of the ledger fails closed (True if it cannot say).
        self._ledger = ledger
        #: True when the operator configured a state store. Then "cannot ask" is "unknown", not "absent".
        self.required = (opener is not None) if required is None else required

    async def _store(self) -> StateStore | None:
        if self._opener is None:
            return None
        try:
            return await self._opener()
        except Exception:  # noqa: BLE001 - an unusable store is a state of its own, never an exception for the caller
            return None

    async def lookup(self, session: str) -> SessionTaint:
        if self._ledger is not None:
            try:
                injected = await self._ledger.is_tainted(session)
            except Exception:  # noqa: BLE001 - cannot say means tainted, as in the ledger itself
                injected = True
            if injected:
                return SessionTaint("tainted", REASON_INJECTED)
        if not self.required:
            return SessionTaint("absent")
        store = await self._store()
        if store is None:
            return SessionTaint("unknown", "state_unavailable")
        try:
            found = [t for t in await store.taints(session) if t.kind == TAINT_KIND]
        except Exception:  # noqa: BLE001 - a failing taint lookup is "unknown", never "no taint"
            return SessionTaint("unknown", "state_lookup_failed")
        if found:
            return SessionTaint("tainted", found[0].reason)
        return SessionTaint("clean")

    async def record(self, session: str, reason: str) -> bool:
        """Remember the taint. Only reasons that describe the session are stored. True if the taint is stored now or already was."""
        if reason not in PERSISTENT_REASONS:
            return False
        store = await self._store()
        if store is None:
            return False
        try:
            await store.taint_add(session, TAINT_KIND, reason)
        except Exception:  # noqa: BLE001 - the request-derived taint still holds
            return False
        return True

    async def record_injection(self, session: str, source_classes: Iterable[str]) -> bool:
        """For the injection stage: a chunk of the class ``lokal-lizenziert`` was inserted, so the session is tainted for good.

        Also usable with ``SearchResult.taints`` (``("restricted",)``) by passing ``("lokal-lizenziert",)``.
        """
        if "lokal-lizenziert" not in set(source_classes):
            return False
        return await self.record(session, REASON_INJECTED)
