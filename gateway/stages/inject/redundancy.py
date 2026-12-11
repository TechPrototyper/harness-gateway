"""Redundancy check of the injection stage (AP-09, DESIGN.md (c) "Die Redundanzprüfung").

Every retrieval candidate (chunk) is checked against the context that is already there: system message, all
turns, tool results. Four stages, each may decide for good:

====  =========================================================  ==========================================
R0    ledger / chunk mark in the context                         redundant
R1    IDF-weighted coverage, longest verbatim run                >= redundant_at: redundant; <= new_at: new
R2    embedding windows of the context vs. the chunk vector      >= redundant_at: redundant; <= new_at: new
R3    cross-encoder (optional)                                   >= redundant_at: redundant
====  =========================================================  ==========================================

Everything between the thresholds goes on to the next stage. **Whatever no stage settles is injected** (the
design's default: a needless block costs tokens, a wrongly suppressed one costs answer quality). All
thresholds come from ``redundancy.yaml`` (``RedundancyConfig``); none is a constant of the code.

Decisions that the design leaves open and that this module fixes:

* **R0 mark.** A bare source mark (``offen:gesetze-lokal``) says which source, not which passage. It would
  silence a whole source after one block. R0 therefore reads the *chunk id* in the context as the mark
  (``[gesetze-lokal:bgb#823-2]`` in an earlier block); the session ledger is the other R0 input.
* **The client brings retrieval.** A tool result of a tool whose name matches ``client_retrieval.tools``, or
  a recognisable RAG block, lowers the R1 threshold ``redundant_at`` and (switch ``skip_same_class``) skips
  chunks of the classes the rule names. The gateway's own block is never read as the client's retrieval.
* **R1 weights.** Informative terms are stems that are neither stop nor generic words and have an IDF of at
  least ``min_idf``; a word missing from the IDF table (not in the corpus) gets ``unknown_idf``, a number
  ``number_weight``, a norm citation / file number / ECLI ``citation_weight``. German capitalises every noun,
  so capitals are no signal for proper names; the IDF carries them. Without an IDF table, words of at least
  ``fallback_min_chars`` letters count with weight 1 (a degraded mode that the log reports).
* **R2 needs matching vectors.** The chunk vector is used only when ``Chunk.vector_compatible(model)``;
  otherwise R2 does not run for that chunk (contract: fall back to R1), and the chunk is injected unless R3
  or an earlier stage decided. R2 or R3 failing (service down) is never an error for the request: the
  chunks concerned count as undecided and are injected.
* **Content-free.** Results carry numbers, stage names and reason codes; ``log_fields`` never has text.

This module never writes state (the ledger is the caller's) and never changes a chunk or its class: it only
answers "inject or skip" per chunk, so it cannot lift a restricted or confidential lock.
"""

from __future__ import annotations

import hashlib
import re
import threading
import time
from collections import OrderedDict
from collections.abc import Callable, Collection, Iterable, Mapping, Sequence
from dataclasses import dataclass, field
from importlib import resources
from pathlib import Path
from typing import Any, Final, Literal

import yaml
from pydantic import BaseModel, ConfigDict, Field, ValidationError, field_validator, model_validator

from gateway.stages.inject.concepts import (
    GENERIC_STEMS,
    STOP_STEMS,
    WORD_RE,
    IdfTable,
    extract_patterns,
    prepare,
    stem,
)
from gateway.stages.inject.embed_cache import (
    Embedder,
    EmbeddingCache,
    EmbeddingError,
    Reranker,
    Window,
    cosine,
    normalize,
)
from gateway.stages.inject.novelty import message_text, strip_reference_block
from gateway.stages.inject.retrieve import Chunk

Stage = Literal["R0", "CLIENT", "R1", "R2", "R3", "DEFAULT"]

_UNINFORMATIVE: Final[frozenset[str]] = STOP_STEMS | GENERIC_STEMS
_CITATION_KINDS: Final = ("norm", "az", "ecli")
CONFIG_FILE: Final = "redundancy.yaml"


class RedundancyConfigError(ValueError):
    """The redundancy configuration is invalid. The message is meant for the operator."""


# --------------------------------------------------------------------------- configuration


class _Model(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)


class R1Config(_Model):
    redundant_at: float = Field(ge=0.0, le=1.0)
    new_at: float = Field(ge=0.0, le=1.0)
    min_idf: float = Field(ge=0.0)
    unknown_idf: float = Field(gt=0.0)
    number_weight: float = Field(gt=0.0)
    citation_weight: float = Field(gt=0.0)
    min_terms: int = Field(ge=1)
    fallback_min_chars: int = Field(ge=1)
    verbatim_shingle_words: int = Field(ge=2)
    verbatim_min_words: int = Field(ge=2)
    verbatim_share: float = Field(gt=0.0, le=1.0)

    @model_validator(mode="after")
    def _ordered(self) -> R1Config:
        if self.new_at >= self.redundant_at:
            raise ValueError("r1.new_at must be below r1.redundant_at")
        return self


class R2Config(_Model):
    redundant_at: float = Field(ge=-1.0, le=1.0)
    new_at: float = Field(ge=-1.0, le=1.0)
    window_tokens: int = Field(ge=10)
    tokens_per_word: float = Field(gt=0.0)
    overlap: float = Field(ge=0.0, lt=1.0)
    min_window_words: int = Field(ge=1)
    cache_entries: int = Field(ge=1)

    @model_validator(mode="after")
    def _ordered(self) -> R2Config:
        if self.new_at >= self.redundant_at:
            raise ValueError("r2.new_at must be below r2.redundant_at")
        return self

    @property
    def window_words(self) -> int:
        return max(2, round(self.window_tokens / self.tokens_per_word))

    @property
    def hop_words(self) -> int:
        return max(1, round(self.window_words * (1.0 - self.overlap)))


class R3Config(_Model):
    enabled: bool
    redundant_at: float


class ClientRule(_Model):
    match: str
    classes: tuple[str, ...] = Field(min_length=1)

    @field_validator("match")
    @classmethod
    def _regex(cls, value: str) -> str:
        try:
            re.compile(value)
        except re.error as exc:
            raise ValueError(f"not a regular expression: {exc}") from exc
        return value


class ClientRetrievalConfig(_Model):
    enabled: bool
    r1_redundant_delta: float = Field(le=0.0, ge=-1.0)
    skip_same_class: bool
    tools: tuple[ClientRule, ...] = ()
    blocks: tuple[ClientRule, ...] = ()


class RedundancyConfig(_Model):
    """Every number comes from the file; the models have no defaults on purpose (no threshold lives in the code)."""

    version: Literal[1]
    status: Literal["startwerte", "kalibriert"]
    calibrated_on: str | None = None
    r1: R1Config
    r2: R2Config
    r3: R3Config
    client_retrieval: ClientRetrievalConfig

    @model_validator(mode="after")
    def _calibrated_has_a_basis(self) -> RedundancyConfig:
        if self.status == "kalibriert" and not self.calibrated_on:
            raise ValueError("status 'kalibriert' needs calibrated_on (what the numbers were calibrated on)")
        return self


def parse_config(text: str, *, source: str = "<string>") -> RedundancyConfig:
    try:
        raw = yaml.safe_load(text)
    except yaml.YAMLError as exc:
        raise RedundancyConfigError(f"{source}: not valid YAML ({type(exc).__name__})") from exc
    if not isinstance(raw, Mapping):
        raise RedundancyConfigError(f"{source}: the top level must be a mapping")
    try:
        return RedundancyConfig.model_validate(dict(raw))
    except ValidationError as exc:
        problems = "; ".join(f"{'.'.join(str(p) for p in e['loc'])}: {e['msg']}" for e in exc.errors())
        raise RedundancyConfigError(f"{source}: {problems}") from exc


def load_config(path: str | Path | None = None) -> RedundancyConfig:
    """The configuration from ``path``, or the file shipped with the package (the design's start values)."""
    if path is None:
        text = resources.files("gateway.stages.inject").joinpath(CONFIG_FILE).read_text(encoding="utf-8")
        return parse_config(text, source=CONFIG_FILE)
    file = Path(path)
    try:
        return parse_config(file.read_text(encoding="utf-8"), source=str(file))
    except OSError as exc:
        raise RedundancyConfigError(f"{file}: cannot be read ({type(exc).__name__})") from exc


# --------------------------------------------------------------------------- results


@dataclass(frozen=True, slots=True)
class ChunkVerdict:
    """The decision for one chunk. Numbers and codes only, no text."""

    chunk_id: str
    inject: bool
    stage: Stage
    reason: str
    r1: float | None = None
    run_share: float | None = None
    r2: float | None = None
    r3: float | None = None


@dataclass(frozen=True, slots=True)
class RedundancyResult:
    verdicts: tuple[ChunkVerdict, ...]
    #: milliseconds per stage: r0, client, r1, r2_embed (service call), r2 (computation), r3
    timings_ms: Mapping[str, float]
    #: source classes the client's own retrieval was recognised for (empty: none)
    client_classes: tuple[str, ...] = ()
    #: "idf" or "fallback" (no IDF table)
    r1_mode: str = "idf"
    embedded: int = 0
    reused: int = 0
    #: class name of an R2/R3 failure; the chunks concerned were injected
    errors: tuple[str, ...] = ()

    def inject(self, chunks: Sequence[Chunk]) -> list[Chunk]:
        """The chunks to inject, in the order they came in."""
        keep = {v.chunk_id for v in self.verdicts if v.inject}
        return [c for c in chunks if c.chunk_id in keep]

    @property
    def total_ms(self) -> float:
        return sum(self.timings_ms.values())

    def log_fields(self) -> dict[str, Any]:
        """Counts and stage names only; never text."""
        by_stage: dict[str, int] = {}
        for v in self.verdicts:
            key = f"{v.stage}:{'inject' if v.inject else 'skip'}"
            by_stage[key] = by_stage.get(key, 0) + 1
        fields: dict[str, Any] = {
            "redundancy_chunks": len(self.verdicts),
            "redundancy_inject": sum(1 for v in self.verdicts if v.inject),
            "redundancy_skip": sum(1 for v in self.verdicts if not v.inject),
            "redundancy_stages": by_stage,
            "redundancy_ms": {k: round(v, 3) for k, v in self.timings_ms.items()},
            "redundancy_total_ms": round(self.total_ms, 3),
            "redundancy_r1_mode": self.r1_mode,
            "redundancy_embedded": self.embedded,
            "redundancy_reused": self.reused,
        }
        if self.client_classes:
            fields["redundancy_client_retrieval"] = list(self.client_classes)
        if self.errors:
            fields["redundancy_errors"] = list(self.errors)
        return fields


# --------------------------------------------------------------------------- context digests


_SHINGLE_SEP = "\x1f"


def _words(text: str) -> list[str]:
    return [w.casefold() for w in WORD_RE.findall(prepare(text))]


def _with_unqualified(keys: Iterable[str]) -> set[str]:
    """Keys plus the forms a weaker mention would have (``norm:?:...`` for a norm, ``law:...`` for its statute)."""
    out: set[str] = set()
    for key in keys:
        out.add(key)
        if key.startswith("norm:"):
            _, law, rest = key.split(":", 2)
            out.add(f"norm:?:{rest}")
            if law != "?":
                out.add(f"law:{law}")
    return out


class _Digest:
    """What R1 needs from one message of the context. Every part is lazy and the digest is cached by content hash."""

    __slots__ = ("_keys", "_shingles", "_stems", "_words", "text")

    def __init__(self, text: str) -> None:
        self.text = text
        self._stems: frozenset[str] | None = None
        self._keys: frozenset[str] | None = None
        self._words: list[str] | None = None
        self._shingles: dict[int, frozenset[int]] = {}

    @property
    def words(self) -> list[str]:
        if self._words is None:
            self._words = _words(self.text)
        return self._words

    @property
    def stems(self) -> frozenset[str]:
        if self._stems is None:
            self._stems = frozenset(stem(w) for w in set(self.words))
        return self._stems

    @property
    def keys(self) -> frozenset[str]:
        if self._keys is None:
            concepts, _ = extract_patterns(self.text, kinds=_CITATION_KINDS)
            self._keys = frozenset(_with_unqualified(c.key for c in concepts))
        return self._keys

    def shingles(self, k: int) -> frozenset[int]:
        found = self._shingles.get(k)
        if found is None:
            words = self.words
            found = self._shingles[k] = frozenset(
                hash(_SHINGLE_SEP.join(words[i : i + k])) for i in range(len(words) - k + 1)
            )
        return found


class _DigestCache:
    """Small LRU of digests by content hash; in a tool loop the earlier messages come back unchanged."""

    def __init__(self, size: int = 512) -> None:
        self._size = size
        self._items: OrderedDict[bytes, _Digest] = OrderedDict()
        self._lock = threading.Lock()

    def get(self, text: str) -> _Digest:
        key = hashlib.blake2b(text.encode("utf-8", "surrogatepass"), digest_size=16).digest()
        with self._lock:
            digest = self._items.get(key)
            if digest is not None:
                self._items.move_to_end(key)
                return digest
        digest = _Digest(text)
        with self._lock:
            self._items[key] = digest
            while len(self._items) > self._size:
                self._items.popitem(last=False)
        return digest


# --------------------------------------------------------------------------- client retrieval


class _CompiledRule:
    __slots__ = ("classes", "regex")

    def __init__(self, rule: ClientRule) -> None:
        self.regex = re.compile(rule.match)
        self.classes = rule.classes


def _tool_names(messages: Sequence[Any]) -> dict[str, str]:
    """``tool_call_id`` to function name, from the assistant messages that made the calls."""
    names: dict[str, str] = {}
    for message in messages:
        if not isinstance(message, Mapping) or message.get("role") != "assistant":
            continue
        calls = message.get("tool_calls")
        if not isinstance(calls, list):
            continue
        for call in calls:
            if not isinstance(call, Mapping):
                continue
            function = call.get("function")
            name = function.get("name") if isinstance(function, Mapping) else None
            if isinstance(call.get("id"), str) and isinstance(name, str):
                names[call["id"]] = name
    return names


# --------------------------------------------------------------------------- R1 helpers


def _chunk_terms(text: str, cfg: R1Config, idf: IdfTable | None) -> tuple[dict[str, float], dict[str, float]]:
    """Weights of the informative terms and of the citations of a chunk: ``(terms, citations)``."""
    terms: dict[str, float] = {}
    for word in set(_words(text)):
        root = stem(word)
        if root in _UNINFORMATIVE:
            continue
        if word.isdigit():
            terms[root] = cfg.number_weight
            continue
        if idf is None:
            if len(word) >= cfg.fallback_min_chars:
                terms[root] = 1.0
            continue
        value = idf.get(root)
        if value is None:
            terms[root] = cfg.unknown_idf
        elif value >= cfg.min_idf:
            terms[root] = value
    citations: dict[str, float] = {}
    concepts, _ = extract_patterns(text, kinds=_CITATION_KINDS)
    for concept in concepts:
        citations[concept.key] = cfg.citation_weight
    return terms, citations


def _longest_run(words: list[str], context: Sequence[frozenset[int]], k: int) -> int:
    """Longest run of chunk words that stands verbatim (in k-word shingles) in one message of the context."""
    if len(words) < k or not context:
        return 0
    hashes = [hash(_SHINGLE_SEP.join(words[i : i + k])) for i in range(len(words) - k + 1)]
    best = run = 0
    for h in hashes:
        if any(h in shingles for shingles in context):
            run += 1
            best = max(best, run)
        else:
            run = 0
    return best + k - 1 if best else 0


# --------------------------------------------------------------------------- the checker


@dataclass(slots=True)
class Features:
    """Everything the stages measured for one chunk. ``None`` means the stage did not run (or could not)."""

    chunk: Chunk
    #: R0 reason ("ledger", "mark-in-context"); the chunk is settled before R1
    early: tuple[Stage, str] | None = None
    #: the client brought retrieval for this chunk's class (acts only while ``skip_same_class`` is on)
    client_skip: bool = False
    r1: float | None = None
    run_words: int = 0
    run_share: float | None = None
    r2: float | None = None
    r3: float | None = None
    best_window: str | None = None


def r1_step(f: Features, cfg: RedundancyConfig, *, client: bool) -> tuple[bool, str] | None:
    """R1 verdict ``(inject, reason)`` from measured numbers, or None for the grey zone. Pure."""
    c = cfg.r1
    if f.run_words >= c.verbatim_min_words and f.run_share is not None and f.run_share >= c.verbatim_share:
        return False, "verbatim"
    if f.r1 is None:
        return None
    redundant_at = c.redundant_at + (cfg.client_retrieval.r1_redundant_delta if client else 0.0)
    redundant_at = max(redundant_at, c.new_at + 1e-6)
    if f.r1 >= redundant_at:
        return False, "covered"
    if f.r1 <= c.new_at:
        return True, "novel"
    return None


def r2_step(f: Features, cfg: RedundancyConfig) -> tuple[bool, str] | None:
    if f.r2 is None:
        return None
    if f.r2 >= cfg.r2.redundant_at:
        return False, "similar"
    if f.r2 <= cfg.r2.new_at:
        return True, "novel"
    return None


def r3_step(f: Features, cfg: RedundancyConfig) -> tuple[bool, str] | None:
    if f.r3 is not None and f.r3 >= cfg.r3.redundant_at:
        return False, "reranked"
    return None


def decide(f: Features, cfg: RedundancyConfig, *, client: bool = False, r3_available: bool = False) -> ChunkVerdict:
    """The verdict for measured features: R0/client rule, R1, R2, R3 in turn, then the default (inject). Pure."""
    chunk_id = f.chunk.chunk_id
    if f.early is not None:
        return ChunkVerdict(chunk_id, False, f.early[0], f.early[1])
    if f.client_skip and cfg.client_retrieval.skip_same_class:
        return ChunkVerdict(chunk_id, False, "CLIENT", "client-retrieval-class")
    for stage, step in (("R1", r1_step(f, cfg, client=client)), ("R2", r2_step(f, cfg))):
        if step is not None:
            return ChunkVerdict(chunk_id, step[0], stage, step[1], f.r1, f.run_share, f.r2)  # type: ignore[arg-type]
    if r3_available and cfg.r3.enabled:
        step = r3_step(f, cfg)
        if step is not None:
            return ChunkVerdict(chunk_id, step[0], "R3", step[1], f.r1, f.run_share, f.r2, f.r3)
    return ChunkVerdict(chunk_id, True, "DEFAULT", "grey-inject", f.r1, f.run_share, f.r2, f.r3)


class RedundancyChecker:
    """Stages R0 to R3 for the candidates of one request.

    ``idf`` is the IDF table of the corpus (the one of the concept extractor); ``embedder`` and ``reranker``
    are optional. Without an embedder R2 never runs; without a reranker (or with ``r3.enabled: false``) R3
    never runs. Both ends of the pipeline stay usable: R0 and R1 alone work with no service at all.
    """

    def __init__(
        self,
        config: RedundancyConfig | None = None,
        *,
        idf: IdfTable | None = None,
        embedder: Embedder | None = None,
        reranker: Reranker | None = None,
        cache: EmbeddingCache | None = None,
        digest_cache_size: int = 512,
    ) -> None:
        self.config = config if config is not None else load_config()
        self.idf = idf
        self.embedder = embedder
        self.reranker = reranker
        self.cache = cache or EmbeddingCache(self.config.r2.cache_entries)
        self._digests = _DigestCache(digest_cache_size)
        cr = self.config.client_retrieval
        self._tool_rules = tuple(_CompiledRule(r) for r in cr.tools)
        self._block_rules = tuple(_CompiledRule(r) for r in cr.blocks)

    # -- client retrieval --------------------------------------------------------------------

    def client_classes(self, messages: Sequence[Any]) -> tuple[str, ...]:
        """Classes for which the request carries the client's own retrieval (tool result or RAG block)."""
        cfg = self.config.client_retrieval
        if not cfg.enabled or not (self._tool_rules or self._block_rules):
            return ()
        found: set[str] = set()
        names = _tool_names(messages) if self._tool_rules else {}
        for message in messages:
            if not isinstance(message, Mapping):
                continue
            role = message.get("role")
            if role == "tool" and self._tool_rules:
                name = message.get("name")
                if not isinstance(name, str):
                    name = names.get(message.get("tool_call_id", ""), "")
                if name and message_text(message).strip():
                    for rule in self._tool_rules:
                        if rule.regex.search(name):
                            found.update(rule.classes)
            elif role in ("system", "user", "developer") and self._block_rules:
                text = strip_reference_block(message_text(message))
                if text:
                    for rule in self._block_rules:
                        if rule.regex.search(text):
                            found.update(rule.classes)
        return tuple(sorted(found))

    # -- the check ---------------------------------------------------------------------------

    async def check(
        self,
        messages: Sequence[Any],
        chunks: Sequence[Chunk],
        *,
        ledger: Collection[str] = (),
    ) -> RedundancyResult:
        """Verdicts for ``chunks`` against all of ``messages``. Never raises on a service failure."""
        feats, ctx = await self.measure(messages, chunks, ledger=ledger, exhaustive=False)
        client = bool(ctx.client_classes)
        r3_available = self.reranker is not None
        verdicts = tuple(decide(f, self.config, client=client, r3_available=r3_available) for f in feats)
        return RedundancyResult(
            verdicts=verdicts,
            timings_ms=ctx.timings,
            client_classes=ctx.client_classes,
            r1_mode="idf" if self.idf is not None else "fallback",
            embedded=ctx.embedded,
            reused=ctx.reused,
            errors=tuple(ctx.errors),
        )

    async def measure(
        self,
        messages: Sequence[Any],
        chunks: Sequence[Chunk],
        *,
        ledger: Collection[str] = (),
        exhaustive: bool = False,
    ) -> tuple[list[Features], _Context]:
        """Run the stages and return what they measured, in the order of ``chunks``.

        Normally a stage only runs for chunks the stages before it left open (that is the cost model of the
        design). ``exhaustive`` measures R1, R2 and R3 for every chunk that is not settled by R0 or the
        client rule; the calibration needs that to sweep thresholds without running the stages again.
        """
        cfg = self.config
        ctx = _Context({"r0": 0.0, "client": 0.0, "r1": 0.0, "r2_embed": 0.0, "r2": 0.0, "r3": 0.0})
        embedded0, reused0, _ = self.cache.stats.snapshot()
        texts = [t for m in messages if isinstance(m, Mapping) and (t := message_text(m))]
        feats = [Features(chunk) for chunk in chunks]

        # R0: ledger, chunk mark in the context
        started = time.perf_counter()
        for f in feats:
            if f.chunk.chunk_id in ledger:
                f.early = ("R0", "ledger")
            elif f.chunk.chunk_id and any(f.chunk.chunk_id in t for t in texts):
                f.early = ("R0", "mark-in-context")
        ctx.timings["r0"] = _ms(started)

        # the client brings retrieval
        started = time.perf_counter()
        ctx.client_classes = self.client_classes(messages)
        if ctx.client_classes:
            for f in feats:
                f.client_skip = f.chunk.source_class in ctx.client_classes
        ctx.timings["client"] = _ms(started)
        client = bool(ctx.client_classes)
        skip_on = cfg.client_retrieval.skip_same_class

        open_feats = [f for f in feats if f.early is None and (exhaustive or not (f.client_skip and skip_on))]

        # R1
        started = time.perf_counter()
        if open_feats:
            digests = [self._digests.get(t) for t in texts]
            union_stems: frozenset[str] = frozenset().union(*(d.stems for d in digests)) if digests else frozenset()
            shingle_sets = [d.shingles(cfg.r1.verbatim_shingle_words) for d in digests]
            weighed = [(f, *_chunk_terms(f.chunk.text, cfg.r1, self.idf)) for f in open_feats]
            # citation keys of the context are only worth extracting when some chunk cites something
            need_keys = any(citations for _, _, citations in weighed)
            union_keys: frozenset[str] = (
                frozenset().union(*(d.keys for d in digests)) if need_keys and digests else frozenset()
            )
            for f, terms, citations in weighed:
                self._measure_r1(f, terms, citations, union_stems, union_keys, shingle_sets)
        ctx.timings["r1"] = _ms(started)

        grey = [f for f in open_feats if exhaustive or r1_step(f, cfg, client=client) is None]
        # R2
        if grey:
            await self._measure_r2(grey, texts, ctx)
        # R3
        if self.reranker is not None and cfg.r3.enabled:
            grey3 = [f for f in grey if exhaustive or (r2_step(f, cfg) is None and r1_step(f, cfg, client=client) is None)]
            if grey3:
                await self._measure_r3(grey3, texts, ctx)

        embedded1, reused1, _ = self.cache.stats.snapshot()
        ctx.embedded = embedded1 - embedded0
        ctx.reused = reused1 - reused0
        return feats, ctx

    # -- R1 ----------------------------------------------------------------------------------

    def _measure_r1(
        self,
        f: Features,
        terms: dict[str, float],
        citations: dict[str, float],
        union_stems: frozenset[str],
        union_keys: frozenset[str],
        shingle_sets: list[frozenset[int]],
    ) -> None:
        c = self.config.r1
        total = sum(terms.values()) + sum(citations.values())
        if len(terms) + len(citations) >= c.min_terms and total > 0:
            covered = sum(w for t, w in terms.items() if t in union_stems)
            covered += sum(w for k, w in citations.items() if k in union_keys)
            f.r1 = covered / total
        words = _words(f.chunk.text)
        f.run_words = _longest_run(words, shingle_sets, c.verbatim_shingle_words)
        if words:
            f.run_share = f.run_words / len(words)

    # -- R2 ----------------------------------------------------------------------------------

    async def _measure_r2(self, grey: list[Features], texts: list[str], ctx: _Context) -> None:
        embedder = self.embedder
        if embedder is None:
            return
        usable = [f for f in grey if f.chunk.vector_compatible(embedder.model)]
        if not usable:
            return
        cfg = self.config.r2
        try:
            windows: list[Window] = []
            for text in texts:
                windows.extend(
                    self.cache.windows_of(
                        text, window_words=cfg.window_words, hop_words=cfg.hop_words, min_words=cfg.min_window_words
                    )
                )
            started = time.perf_counter()
            vectors = await self.cache.vectors_for(embedder, windows)
            ctx.timings["r2_embed"] = _ms(started)
        except (EmbeddingError, OSError, ValueError) as exc:
            ctx.errors.append(type(exc).__name__)
            return
        started = time.perf_counter()
        for f in usable:
            if not vectors or f.chunk.vector is None:
                continue
            chunk_vec = normalize(f.chunk.vector)
            best, best_index = -1.0, -1
            for index, vec in enumerate(vectors):
                value = cosine(chunk_vec, vec)
                if value > best:
                    best, best_index = value, index
            if best_index >= 0:
                f.r2 = best
                f.best_window = windows[best_index].text
        ctx.timings["r2"] = _ms(started)

    # -- R3 ----------------------------------------------------------------------------------

    async def _measure_r3(self, grey: list[Features], texts: list[str], ctx: _Context) -> None:
        reranker = self.reranker
        assert reranker is not None
        started = time.perf_counter()
        pairs = [(f.best_window or self._best_lexical_window(f.chunk, texts), f.chunk.text) for f in grey]
        try:
            scores = await reranker.score(pairs)
            if len(scores) != len(pairs):
                raise ValueError("reranker returned a different number of scores than pairs")
        except (EmbeddingError, OSError, ValueError) as exc:
            ctx.errors.append(type(exc).__name__)
        else:
            for f, score in zip(grey, scores, strict=True):
                f.r3 = float(score)
        ctx.timings["r3"] = _ms(started)

    def _best_lexical_window(self, chunk: Chunk, texts: list[str]) -> str:
        """The context window (as R2 cuts them) that shares the most stems with the chunk; for R3 without R2."""
        cfg = self.config.r2
        wanted = {stem(w) for w in _words(chunk.text)} - _UNINFORMATIVE
        best, best_text = -1, ""
        for text in texts:
            for window in self.cache.windows_of(
                text, window_words=cfg.window_words, hop_words=cfg.hop_words, min_words=cfg.min_window_words
            ):
                shared = len(wanted & {stem(w) for w in _words(window.text)})
                if shared > best:
                    best, best_text = shared, window.text
        return best_text


@dataclass(slots=True)
class _Context:
    """What one measurement learned about the request as a whole."""

    timings: dict[str, float]
    client_classes: tuple[str, ...] = ()
    embedded: int = 0
    reused: int = 0
    errors: list[str] = field(default_factory=list)


def _ms(started: float) -> float:
    return (time.perf_counter() - started) * 1000.0


class StageRedundancy:
    """The ``RedundancyCheck`` of the injection stage (AP-10) over :class:`RedundancyChecker`.

    The pipeline has done R0 against its ledger by the time it calls this; the checker repeats R0 against the
    messages (a chunk mark in the context), then runs R1 to R3. ``idf`` is read per call from ``idf_source`` (the
    concept extractor's table), so a table loaded later is picked up. The check never raises: whatever goes wrong,
    every passage is injected (the safe direction; redundancy only ever removes text).
    """

    def __init__(self, checker: RedundancyChecker, *, idf_source: Callable[[], IdfTable | None] | None = None) -> None:
        self.checker = checker
        self._idf_source = idf_source

    async def check(self, chunks: Sequence[Chunk], messages: Sequence[Any], *, user_index: int) -> Sequence[Chunk]:
        del user_index  # the whole request is the context; the last turn can hold a pasted document too
        if not chunks:
            return ()
        try:
            if self._idf_source is not None:
                self.checker.idf = self._idf_source()
            result = await self.checker.check(messages, chunks)
        except Exception:  # noqa: BLE001 - fail open toward more context, never toward less
            return tuple(chunks)
        return tuple(result.inject(chunks))


__all__ = [
    "CONFIG_FILE",
    "ChunkVerdict",
    "ClientRetrievalConfig",
    "Features",
    "R1Config",
    "R2Config",
    "R3Config",
    "RedundancyChecker",
    "RedundancyConfig",
    "RedundancyConfigError",
    "RedundancyResult",
    "Stage",
    "StageRedundancy",
    "decide",
    "load_config",
    "parse_config",
    "r1_step",
    "r2_step",
    "r3_step",
]
