"""The injection stage as the transport core calls it (AP-10, DESIGN.md (b) step 7 and (c)).

Order for one chat request (the last user turn is ``U``):

1. **Ledger.** Look up the record for (session, hash of ``U``). A hit puts the stored block back, byte for byte, with no
   concept extraction, no search and no state write: this is the tool-loop path (< 2 ms). A record without a block is
   a hit as well ("the stage looked and had nothing to add"), so the block does not appear in the middle of a loop.
2. **Novelty** (AP-08, ``InjectStage.evaluate``): concepts of ``U`` minus those in the earlier messages and in the
   ledger of the session. Nothing new ends the stage here; the record "no block" is stored.
3. **Retrieval** (AP-07 client): one search for the new concepts, only in the classes the policy allows, with the
   session taint passed on. An adapter that is down means: no block for this request, nothing stored (the next step
   may try again). The request is never failed because of that.
4. **Filters.** Passages the session already received (R0, by chunk id), passages of general-knowledge sources on a
   model that has that switch off (``ModelRules``), then the redundancy check of AP-09 (``RedundancyCheck``; the default
   keeps everything).
5. **Budget and taint.** The block is limited in characters (a bound on the inserted block, not on generation). A
   licensed passage in the block sets the session taint **first**; if the taint cannot be recorded, the block is not
   inserted at all.
6. **Insert and remember.** The block goes in front of ``U`` (``insert.py``), the record is stored, concept keys and chunk ids
   are added to the session record.

``history: drop`` (default, J-6) leaves earlier user turns as the client sent them; ``keep`` puts each earlier turn's
stored block back, so that the prefix up to the previous turn stays as the engine has cached it (more cache, a growing
context). The choice is a setting (``GATEWAY_INJECT_HISTORY``) and can be set per client (``inject.history``).

Nothing here logs text. Log fields are counts, source ids and classes.
"""

from __future__ import annotations

import asyncio
import time
from collections.abc import AsyncIterator, Callable, Iterable, Sequence
from contextlib import asynccontextmanager
from dataclasses import dataclass, field, replace
from typing import Any, Final, Protocol

from gateway.optout import InjectOutcome, Resolution
from gateway.stages.inject.concepts import Concept
from gateway.stages.inject.insert import (
    Passage,
    insert_block,
    last_user_index,
    render_block,
    turn_key,
    user_indices,
    with_block,
)
from gateway.stages.inject.ledger import Ledger, TurnRecord
from gateway.stages.inject.novelty import InjectStage
from gateway.stages.inject.retrieve import Chunk, ExternalTargetError, KnowledgeClient, KnowledgeError, allowed_classes

TAINT_LABEL: Final = "restricted"
LICENSED_CLASS: Final = "lokal-lizenziert"
QUERY_SEPARATOR: Final = " ; "


class RedundancyCheck(Protocol):
    """What AP-09 plugs in (stages R1 to R3): drop the passages the context already holds.

    ``messages`` is the request as the client sent it (no gateway block), ``user_index`` the position of the last
    user turn. The answer is the subset of ``chunks`` to inject, in the order given. R0 (ledger) is done by the
    stage itself before this call.
    """

    async def check(self, chunks: Sequence[Chunk], messages: Sequence[Any], *, user_index: int) -> Sequence[Chunk]: ...


class KeepAll:
    """Default until AP-09 is wired in: every passage that survived R0 is injected (the safe direction)."""

    async def check(self, chunks: Sequence[Chunk], messages: Sequence[Any], *, user_index: int) -> Sequence[Chunk]:
        return tuple(chunks)


@dataclass(frozen=True, slots=True)
class InjectConfig:
    history: str = "drop"
    #: Passages asked for per search.
    k: int = 8
    #: Budgets of the inserted block in characters (DESIGN.md (c) "Kostenrahmen"): specialist and general sources.
    budget_chars: int = 6_000
    budget_general_chars: int = 4_000
    #: Sources that count as general knowledge (budget, model switch).
    general_sources: frozenset[str] = frozenset({"wiki-lokal"})


@dataclass(frozen=True, slots=True)
class InjectResult:
    """What ``apply`` did. ``outcome`` is for ``X-Gateway-Applied``; ``fields`` go into the log line."""

    outcome: InjectOutcome | None
    changed: bool = False
    fields: dict[str, Any] = field(default_factory=dict)


def fit_budget(
    chunks: Iterable[Chunk], *, budget: int, budget_general: int, general_sources: frozenset[str]
) -> list[Chunk]:
    """Chunks in order that fit the two budgets. A chunk that does not fit is skipped; the first chunk of a pool is cut
    to the budget rather than lost (cut at a word boundary, marked with an ellipsis)."""
    left = {"fach": budget, "allgemein": budget_general}
    taken = {"fach": 0, "allgemein": 0}
    out: list[Chunk] = []
    for chunk in chunks:
        pool = "allgemein" if chunk.source in general_sources else "fach"
        size = len(chunk.text.strip())
        if size <= left[pool]:
            out.append(chunk)
            left[pool] -= size
            taken[pool] += 1
        elif taken[pool] == 0 and left[pool] > 0:
            cut = chunk.text.strip()[: left[pool]]
            if len(cut.split()) > 1:
                cut = cut.rsplit(None, 1)[0]
            out.append(replace(chunk, text=cut + " …"))
            left[pool] = 0
            taken[pool] += 1
    return out


def build_query(concepts: Iterable[Concept]) -> str:
    seen: dict[str, None] = {}
    for concept in concepts:
        label = (concept.label or concept.surface).strip()
        if label:
            seen.setdefault(label)
    return QUERY_SEPARATOR.join(seen)


def to_passage(chunk: Chunk) -> Passage:
    return Passage(
        source=chunk.source,
        title=chunk.title,
        text=chunk.text,
        as_of=chunk.as_of,
        chunk_id=chunk.chunk_id,
        source_class=chunk.source_class,
    )


class InjectionStage:
    """Novelty, retrieval, ledger and insertion for one parsed chat body."""

    def __init__(
        self,
        stage: InjectStage,
        knowledge: KnowledgeClient | None,
        ledger: Ledger,
        *,
        config: InjectConfig | None = None,
        redundancy: RedundancyCheck | None = None,
        general_knowledge: Callable[[str | None], bool] = lambda model: True,
    ) -> None:
        self.stage = stage
        self.knowledge = knowledge
        self.ledger = ledger
        self.config = config or InjectConfig()
        self.redundancy: RedundancyCheck = redundancy or KeepAll()
        self._general_knowledge = general_knowledge
        self._locks: dict[tuple[str, str], list[Any]] = {}

    @asynccontextmanager
    async def _locked(self, key: tuple[str, str]) -> AsyncIterator[None]:
        """One computation per (session, turn): two simultaneous copies of a turn get the same block."""
        entry = self._locks.setdefault(key, [asyncio.Lock(), 0])
        entry[1] += 1
        try:
            async with entry[0]:
                yield
        finally:
            entry[1] -= 1
            if entry[1] == 0:
                self._locks.pop(key, None)

    def _history(self, resolution: Resolution) -> str:
        return resolution.policy.inject.history or self.config.history

    # ------------------------------------------------------------------ the request

    async def apply(
        self,
        resolution: Resolution,
        data: dict[str, Any],
        *,
        session: str,
        request_id: str,
        tainted: bool = False,
    ) -> InjectResult:
        """Put the block into ``data["messages"]`` in place (when there is one). Never raises on what the client sent."""
        started = time.perf_counter()
        messages = data.get("messages")
        if not isinstance(messages, list):
            return InjectResult(InjectOutcome(blocks=0), fields={"inject_stage": "no-messages"})
        index = last_user_index(messages)
        if index is None:
            return InjectResult(InjectOutcome(blocks=0), fields={"inject_stage": "no-user-turn"})
        if with_block(messages[index], "x") is None:
            return InjectResult(InjectOutcome(blocks=0), fields={"inject_stage": "no-content"})
        classes = allowed_classes(
            resolution.policy,
            requested_sensitivity=resolution.sensitivity,
            taints=(TAINT_LABEL,) if tainted else (),
        )
        key = turn_key(messages[index])
        model = data.get("model") if isinstance(data.get("model"), str) else None
        async with self._locked((session, key)):
            record = await self.ledger.get_turn(session, key)
            fields: dict[str, Any]
            if record is not None and _replayable(record, classes):
                fields = {"inject_stage": "ledger-hit", "ledger": "hit"}
            else:
                computed = await self._compute(
                    resolution, data, messages, index, session, key, model, request_id, tainted
                )
                record, fields = computed
        changed = False
        if record is not None and record.block:
            changed = insert_block(messages, index, record.block)
        if self._history(resolution) == "keep":
            changed = await self._replay_earlier(messages, index, session, classes) or changed
        fields["inject_ms"] = round((time.perf_counter() - started) * 1000, 2)
        if record is None:
            return InjectResult(InjectOutcome(blocks=0), changed, fields)
        fields["block_chars"] = len(record.block) if record.block else 0
        return InjectResult(InjectOutcome(blocks=record.passages if changed else 0, skipped_redundant=record.skipped), changed, fields)

    async def _replay_earlier(self, messages: list[Any], last: int, session: str, classes: Sequence[str]) -> bool:
        earlier = [i for i in user_indices(messages) if i != last]
        if not earlier:
            return False
        keys = [turn_key(messages[i]) for i in earlier]  # before any insertion: the key is the client's text
        records = await asyncio.gather(*(self.ledger.get_turn(session, k) for k in keys))
        changed = False
        for i, record in zip(earlier, records, strict=True):
            if record is not None and record.block and _replayable(record, classes):
                changed = insert_block(messages, i, record.block) or changed
        return changed

    # ------------------------------------------------------------------ miss: decide, retrieve, store

    async def _compute(
        self,
        resolution: Resolution,
        data: dict[str, Any],
        messages: list[Any],
        index: int,
        session: str,
        key: str,
        model: str | None,
        request_id: str,
        tainted: bool,
    ) -> tuple[TurnRecord | None, dict[str, Any]]:
        session_tainted = tainted or await self.ledger.is_tainted(session)  # fails closed
        known = await self.ledger.get_session(session)
        decision = self.stage.evaluate(resolution, data, ledger_keys=known.concepts, tainted=session_tainted)
        fields: dict[str, Any] = {**decision.log_fields(), "ledger": "miss"}
        if not decision.retrieve:
            record = TurnRecord()
            await self.ledger.put_turn(session, key, record)
            return record, fields
        if self.knowledge is None:
            fields["search"] = "no-adapter"
            return None, fields

        search_started = time.perf_counter()
        try:
            result = await self.knowledge.search(
                build_query(decision.new),
                policy=resolution.policy,
                k=self.config.k,
                requested_sensitivity=resolution.sensitivity,
                taints=(TAINT_LABEL,) if session_tainted else (),
                request_id=request_id,
            )
        except (KnowledgeError, ExternalTargetError) as exc:
            fields["search"] = "unavailable"
            fields["search_error"] = getattr(exc, "reason", type(exc).__name__)
            return None, fields
        fields["search"] = "ok"
        fields["search_ms"] = round((time.perf_counter() - search_started) * 1000, 2)
        fields["hits"] = len(result.hits)
        fields["violations"] = len(result.violations)

        # R0: what this session already received. Then the model switch, then AP-09's checks.
        seen = set(known.chunks)
        fresh = [h for h in result.hits if h.chunk_id not in seen]
        skipped = len(result.hits) - len(fresh)
        if not self._general_knowledge(model):
            general = [h for h in fresh if h.source in self.config.general_sources]
            if general:
                fresh = [h for h in fresh if h.source not in self.config.general_sources]
                fields["general_filtered"] = len(general)
        kept = list(await self.redundancy.check(fresh, messages, user_index=index))
        skipped += len(fresh) - len(kept)
        fields["skipped_redundant"] = skipped
        chosen = fit_budget(
            kept,
            budget=self.config.budget_chars,
            budget_general=self.config.budget_general_chars,
            general_sources=self.config.general_sources,
        )

        concept_keys = tuple(c.key for c in decision.new)
        if not chosen:
            record = TurnRecord(skipped=skipped)
            await self.ledger.put_turn(session, key, record)
            await self.ledger.note_session(session, concepts=concept_keys, chunks=())
            return record, fields

        licensed = any(c.source_class == LICENSED_CLASS for c in chosen)
        if licensed:
            # The taint goes in before the passage does; without it the licensed text must not reach the model.
            if not await self.ledger.add_taint(session):
                fields["taint"] = "unrecorded"
                return None, fields
            fields["taint"] = "set"
        block = render_block(to_passage(c) for c in chosen)
        record = TurnRecord(
            block=block,
            passages=len(chosen),
            skipped=skipped,
            chunk_ids=tuple(c.chunk_id for c in chosen),
            classes=tuple(sorted({c.source_class for c in chosen})),
        )
        await self.ledger.put_turn(session, key, record)
        await self.ledger.note_session(session, concepts=concept_keys, chunks=record.chunk_ids)
        fields["sources"] = _count_by(c.source for c in chosen)
        fields["classes"] = list(record.classes)
        return record, fields


def _replayable(record: TurnRecord, classes: Sequence[str]) -> bool:
    """A stored block may be put back only if the request may read every class in it (rights are checked again)."""
    return all(c in classes for c in record.classes)


def _count_by(items: Iterable[str]) -> dict[str, int]:
    out: dict[str, int] = {}
    for item in items:
        out[item] = out.get(item, 0) + 1
    return dict(sorted(out.items()))


__all__ = [
    "InjectConfig",
    "InjectResult",
    "InjectionStage",
    "KeepAll",
    "RedundancyCheck",
    "build_query",
    "fit_budget",
    "to_passage",
]
