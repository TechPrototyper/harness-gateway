"""The pseudonym table of one session, as the masking and unmasking stages see it (DESIGN.md (f), "State und Rückübersetzung").

What this module does:

* **Entities.** One entity per (type, normalised original). The same entity keeps the same replacement
  in every turn. Surface forms that differ in letter case, spacing or inflection ("SCHNEIDER",
  "Schneiders", "Schneider" for "Maria Schneider") are recorded as *variants* with a derived
  replacement form, so that the back-translation restores each mention character for character.
  A single word of a person or organisation name resolves to an entity only when exactly one entity
  carries that word; otherwise it becomes an entity of its own (never a guess).
* **State is an optimisation, not a precondition.** The table is loaded from the state store when the
  store works. If the store is missing, fails or lost the session, the table starts empty and fills
  again from the (fully re-masked) history. Only the replacement names then differ.
* **No stale replacements.** Before a request is masked, every stored replacement that now collides with
  the request's original text is replaced for this request (in memory only), so that the back-translation
  can never turn a word the user really wrote into another entity.
* **No content in logs.** The table never logs; counters carry types and numbers only.
"""

from __future__ import annotations

import logging
import unicodedata
from collections import Counter
from dataclasses import dataclass, field
from typing import Final

from gateway.stages.pseudo.surrogates import Forbidden, SurrogateFactory
from gateway.stages.pseudo.words import (
    ENDINGS,
    PASSTHROUGH,
    apply_style,
    join_words,
    split_words,
)
from gateway.state import StateError, StateStore, SurrogateTaken

log = logging.getLogger("gateway.pseudo")

TEXT_TYPES: Final[frozenset[str]] = frozenset({"PERSON", "ORG", "ORT"})
#: Types whose single words resolve to an entity (a surname alone, a place name alone).
WORD_TYPES: Final[frozenset[str]] = TEXT_TYPES


def normalise(text: str) -> str:
    """Equality key, the same rule the state store uses: NFC, case-folded, whitespace collapsed."""
    return " ".join(unicodedata.normalize("NFC", text).casefold().split())


@dataclass(slots=True)
class Entry:
    """One entity of the session table, decrypted, with the replacement forms of its variants."""

    entity_id: int | None
    type: str
    canonical: str
    surrogate: str
    #: surface form (exact string as it appeared) -> replacement form
    variants: dict[str, str] = field(default_factory=dict)
    #: variants the state store does not know yet
    pending: set[str] = field(default_factory=set)
    #: replacement valid for this request only (the stored one collided with the request text)
    ephemeral: bool = False

    @property
    def key(self) -> int:
        return id(self)


@dataclass(frozen=True, slots=True)
class Form:
    """One way the cloud can write an entity: ``surrogate`` form back to its ``original`` form."""

    surrogate: str
    original: str
    entry: Entry
    #: True for a single word of a multi-word name
    word: bool


def derive_form(type_: str, canonical: str, surrogate: str, surface: str) -> str | None:
    """Replacement form for a variant ``surface`` of the entity, or None if it cannot be derived exactly.

    Text types are aligned word by word (letter case, separators and the closed list of German endings
    are carried over). Everything else only follows letter case. None means: the caller must not
    treat the surface as a known variant.
    """
    if surface == canonical:
        return surrogate
    cw, _ = split_words(canonical)
    sw, _ = split_words(surrogate)
    xw, xs = split_words(surface)
    if not (cw and xw and len(cw) == len(sw)):
        return None
    if type_ in TEXT_TYPES:
        out: list[str] = []
        for x in xw:
            piece = _derive_word(x, cw, sw)
            if piece is None:
                return None
            out.append(piece)
        return join_words(out, xs)
    if len(xw) == len(cw) and all(x.casefold() == c.casefold() for x, c in zip(xw, cw, strict=True)):
        styled = [apply_style(x, c, s) for x, c, s in zip(xw, cw, sw, strict=True)]
        if all(v is not None for v in styled):
            return join_words([v for v in styled if v is not None], xs)
    return None


def _derive_word(x: str, cw: list[str], sw: list[str]) -> str | None:
    for i, c in enumerate(cw):
        if c.casefold() == x.casefold():
            return apply_style(x, c, sw[i])
    for ending in ENDINGS:
        if len(x) > len(ending) + 1 and x.endswith(ending):
            base = x[: -len(ending)]
            for i, c in enumerate(cw):
                if c.casefold() == base.casefold():
                    styled = apply_style(base, c, sw[i])
                    return None if styled is None else styled + ending
    if x in PASSTHROUGH:
        return x
    return None


def name_words(text: str) -> list[str]:
    """The words of a name that identify it (no honorifics, particles, digits)."""
    return [w for w in split_words(text)[0] if w not in PASSTHROUGH and not w.isdigit() and len(w) > 1]


class Table:
    """The pseudonym table of one session for the duration of one request."""

    def __init__(
        self,
        session: str,
        store: StateStore | None,
        factory: SurrogateFactory,
        forbidden: Forbidden,
    ) -> None:
        self.session = session
        self.store = store
        self.factory = factory
        self.forbidden = forbidden
        self.entries: list[Entry] = []
        self._by_key: dict[tuple[str, str], Entry] = {}
        self._by_surface: dict[tuple[str, str], tuple[Entry, str]] = {}
        self._by_word: dict[tuple[str, str], list[Entry]] = {}
        self._taken: set[str] = set()
        #: words of the replacement names in use (a preference: single words stay unique while the lists last)
        self._taken_words: set[str] = set()
        #: number of entities per type created in this request / reused from the table
        self.created: Counter[str] = Counter()
        self.reused: Counter[str] = Counter()
        self.recollided = 0
        #: the store failed or was absent: the table lives in memory for this request only
        self.degraded = store is None
        #: grows with every change of the known original forms (lets callers cache what they derive from them)
        self.version = 0

    # ------------------------------------------------------------------ loading

    async def load(self) -> None:
        """Read the session's table from the store. A failing store degrades to an empty in-memory table."""
        if self.store is None:
            return
        try:
            stored = await self.store.pseudonym_list(self.session)
        except StateError as exc:
            self.degraded = True
            log.warning("pseudo: state store unavailable, table kept in memory (%s)", type(exc).__name__)
            return
        for ent in stored:
            entry = Entry(ent.entity_id, ent.type, ent.canonical, ent.surrogate)
            self._add(entry)
            for variant in ent.variants:
                form = derive_form(entry.type, entry.canonical, entry.surrogate, variant)
                if form is not None:
                    self._record_variant(entry, variant, form, pending=False)
        self._retire_collisions()

    def _retire_collisions(self) -> None:
        """Replace, for this request, stored replacements that now occur in the request's original text."""
        for entry in list(self.entries):
            word_level = entry.type in TEXT_TYPES
            if self.forbidden.hits(entry.surrogate, word_level=word_level):
                self._reassign(entry)

    def _reassign(self, entry: Entry) -> None:
        old = entry.surrogate
        new = self.factory.make(
            entry.type, entry.canonical, forbidden=self.forbidden, taken=self._is_taken,
            soft_taken=self._word_taken if entry.type in TEXT_TYPES else None,
        )
        self._taken.discard(old.casefold())
        entry.surrogate = new
        entry.ephemeral = True
        self._taken.add(new.casefold())
        self._taken_words.update(w.casefold() for w in name_words(new))
        self.version += 1
        entry.variants = {}
        for key in [k for k in self._by_surface if self._by_surface[k][0] is entry]:
            del self._by_surface[key]
        self._by_surface[(entry.type, entry.canonical)] = (entry, new)
        self.recollided += 1

    # ------------------------------------------------------------------ bookkeeping

    def _add(self, entry: Entry) -> None:
        self.version += 1
        self.entries.append(entry)
        self._by_key[(entry.type, normalise(entry.canonical))] = entry
        self._by_surface[(entry.type, entry.canonical)] = (entry, entry.surrogate)
        self._taken.add(entry.surrogate.casefold())
        self._taken_words.update(w.casefold() for w in name_words(entry.surrogate))
        self.forbidden.add_text(entry.canonical)
        if entry.type in WORD_TYPES:
            for word in name_words(entry.canonical):
                self._by_word.setdefault((entry.type, word.casefold()), []).append(entry)

    def _record_variant(self, entry: Entry, surface: str, form: str, *, pending: bool) -> None:
        self.version += 1
        entry.variants[surface] = form
        self._by_surface[(entry.type, surface)] = (entry, form)
        if pending and not entry.ephemeral:
            entry.pending.add(surface)

    def _is_taken(self, candidate: str) -> bool:
        return candidate.casefold() in self._taken

    def _word_taken(self, candidate: str) -> bool:
        return any(w.casefold() in self._taken_words for w in name_words(candidate))

    # ------------------------------------------------------------------ resolution

    def lookup(self, type_: str, surface: str) -> tuple[Entry, str] | None:
        hit = self._by_surface.get((type_, surface))
        if hit is not None:
            return hit
        entry = self._by_key.get((type_, normalise(surface)))
        if entry is None:
            return None
        form = derive_form(entry.type, entry.canonical, entry.surrogate, surface)
        if form is None:
            return entry, entry.surrogate  # same entity, form not derivable: the primary replacement (rare: odd mixed case)
        self._record_variant(entry, surface, form, pending=True)
        return entry, form

    def _word_candidate(self, type_: str, surface: str) -> Entry | None:
        """The single entity that carries every identifying word of ``surface``, else None."""
        if type_ not in WORD_TYPES:
            return None
        words = name_words(surface)
        if not words:
            return None
        found: list[Entry] | None = None
        for word in words:
            matches = self._by_word.get((type_, word.casefold()))
            if not matches:
                base = next(
                    (word[: -len(e)] for e in ENDINGS if len(word) > len(e) + 1 and word.endswith(e) and (type_, word[: -len(e)].casefold()) in self._by_word),
                    None,
                )
                matches = self._by_word.get((type_, base.casefold())) if base else None
            if not matches:
                return None
            found = matches if found is None else [e for e in found if e in matches]
        if found and len({id(e) for e in found}) == 1:
            return found[0]
        return None

    def try_known(self, type_: str, surface: str) -> tuple[Entry, str] | None:
        """The entity and replacement form for a surface the table already knows (exact, normalised, or one unique name word)."""
        known = self.lookup(type_, surface)
        if known is not None:
            return known
        candidate = self._word_candidate(type_, surface)
        if candidate is not None:
            form = derive_form(candidate.type, candidate.canonical, candidate.surrogate, surface)
            if form is not None:
                self._record_variant(candidate, surface, form, pending=True)
                return candidate, form
        return None

    async def resolve(self, type_: str, surface: str) -> tuple[Entry, str]:
        """The entity and the replacement form for one detected surface. Creates the entity when new."""
        known = self.try_known(type_, surface)
        if known is not None:
            self.reused[type_] += 1
            return known
        entry = await self._create(type_, surface)
        return entry, entry.surrogate

    async def _create(self, type_: str, surface: str) -> Entry:
        blocked: set[str] = set()
        while True:
            surrogate = self.factory.make(
                type_, surface, forbidden=self.forbidden,
                taken=lambda c: self._is_taken(c) or c.casefold() in blocked,
                soft_taken=self._word_taken if type_ in TEXT_TYPES else None,
            )
            if self.store is None or self.degraded:
                break
            try:
                stored = await self.store.pseudonym_put(self.session, type_, surface, surrogate)
            except SurrogateTaken:
                blocked.add(surrogate.casefold())
                continue
            except StateError as exc:
                self.degraded = True
                log.warning("pseudo: state store failed while saving, table kept in memory (%s)", type(exc).__name__)
                break
            entry = Entry(stored.entity_id, type_, stored.canonical, stored.surrogate)
            if stored.canonical != surface or stored.surrogate != surrogate:  # another request created it first
                known = self._by_key.get((type_, normalise(stored.canonical)))
                if known is None:
                    self._add(entry)
                    self.created[type_] += 1
                    return entry
                return known
            self._add(entry)
            self.created[type_] += 1
            return entry
        entry = Entry(None, type_, surface, surrogate)
        self._add(entry)
        self.created[type_] += 1
        return entry

    async def persist_variants(self) -> None:
        """Hand the surface forms found in this request to the store (consistency only; failures are not errors)."""
        if self.store is None or self.degraded:
            return
        for entry in self.entries:
            if entry.entity_id is None or entry.ephemeral or not entry.pending:
                continue
            try:
                await self.store.pseudonym_add_variants(self.session, entry.entity_id, sorted(entry.pending))
            except StateError:
                self.degraded = True
                return
            entry.pending.clear()

    async def touch(self, entries: set[int]) -> None:
        if self.store is None or self.degraded or not entries:
            return
        ids = [e.entity_id for e in self.entries if e.entity_id is not None and e.key in entries]
        if not ids:
            return
        try:
            await self.store.pseudonym_touch(self.session, ids)
        except StateError:
            self.degraded = True

    # ------------------------------------------------------------------ views for masking and unmasking

    def sweep_surfaces(self) -> list[tuple[str, str]]:
        """``(original surface, type)`` for everything the sweep looks for, longest first.

        Besides every exact form the table knows, a person's single name words (with the inflection
        endings) count, as long as exactly one person carries the word: the detector often misses the
        second mention of a surname, and a lone surname that stays in the text is a leak.
        """
        seen: dict[str, str] = {}
        for type_, surface in self._by_surface:
            seen.setdefault(surface, type_)
        for (type_, word), entries in self._by_word.items():
            if type_ != "PERSON" or len(entries) != 1 or len(word) < 4:
                continue
            original = next((w for w in name_words(entries[0].canonical) if w.casefold() == word), None)
            if original is None:
                continue
            for ending in ("", *ENDINGS):
                seen.setdefault(original + ending, type_)
        return sorted(((surface, type_) for surface, type_ in seen.items()), key=lambda t: (-len(t[0]), t[0]))

    def forms(self) -> list[Form]:
        """Every replacement form the cloud may write, for the back-translation."""
        out: list[Form] = []
        for entry in self.entries:
            out.append(Form(entry.surrogate, entry.canonical, entry, False))
            for surface, form in entry.variants.items():
                if form != entry.surrogate or surface != entry.canonical:
                    out.append(Form(form, surface, entry, False))
            if entry.type in WORD_TYPES:
                cw, _ = split_words(entry.canonical)
                sw, _ = split_words(entry.surrogate)
                if len(cw) == len(sw) and len(cw) > 1:
                    for c, s in zip(cw, sw, strict=True):
                        if c != s and c not in PASSTHROUGH and not c.isdigit() and len(s) > 1:
                            out.append(Form(s, c, entry, True))
        return out
