"""Novelty check of the injection stage (AP-08, DESIGN.md (c) "Wann überhaupt injiziert wird" and "Konzepte und Neuheit").

"New" means: the normalised concept appears in no earlier message of the request and is not in the ledger
of the session. If nothing is left, the stage ends here, without retrieval; that is the most frequent case and
costs a few milliseconds.

Decisions that the design leaves open and that this module fixes:

* **The last user turn** is the last message with role ``user``, not necessarily the last message. In a tool
  loop the client sends the same user turn again and again, followed by assistant and tool messages.
* **Earlier means before that user turn.** Messages after it (assistant, tool results) are not read. Otherwise
  the verdict would change from step to step of a tool loop (a tool result may mention the concept) and the
  block would disappear in the middle of the loop. The redundancy check (AP-09) looks at the whole context.
* **The gateway's own block** in the last turn (``[Referenzwissen, automatisch beigefügt ...]`` up to
  ``[Ende Referenzwissen]``) is cut out before extraction: it must not feed back into concept extraction. In
  earlier messages it stays, as it is knowledge the model has.
* **Unknown statute.** A citation without a statute (``§ 823 Abs. 2``) counts as known when the context has
  that paragraph with any statute. The other way round it does not: when in doubt, inject (over-injection
  costs tokens, a wrongly suppressed block costs answer quality).
* **Content-free.** ``NoveltyResult`` and ``InjectDecision.log_fields`` carry counts and kinds, never text.

Wiring: ``InjectStage.evaluate(resolution, body)`` takes what ``optout.process_request`` returned (the
``Resolution`` and the upstream body) and answers with an ``InjectDecision``. ``decision.outcome()`` is the
``InjectOutcome`` for ``X-Gateway-Applied`` (``blocks=0`` when the stage ended without retrieval, None while the
retrieval stages are still to run). The caller records ``decision.new`` in the ledger after an actual injection;
this module never writes state.
"""

from __future__ import annotations

import hashlib
import json
import re
import threading
import time
from collections import OrderedDict
from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from typing import Any, Final, Literal

from gateway.optout import InjectOutcome, Resolution
from gateway.stages.inject.concepts import (
    WORD_RE,
    Concept,
    ConceptExtractor,
    KindCounts,
    extract_patterns,
    norm_words,
    split_clauses,
    stem,
)
from gateway.stages.inject.retrieve import allowed_classes

NoveltyReason = Literal["no-user-turn", "no-candidates", "no-new", "new"]
DecisionReason = Literal["stage-off", "bypass", "no-messages", "no-user-turn", "no-candidates", "no-new", "new"]

REFERENCE_BLOCK_RE: Final = re.compile(r"\[Referenzwissen, automatisch beigefügt.*?\[Ende Referenzwissen\][ \t]*\n*", re.DOTALL)
_TAINT_RESTRICTED: Final = "restricted"


# --------------------------------------------------------------------------- messages


def message_text(message: Mapping[str, Any]) -> str:
    """Text of one chat message: string content, text parts, and the arguments of assistant tool calls."""
    pieces: list[str] = []
    content = message.get("content")
    if isinstance(content, str):
        pieces.append(content)
    elif isinstance(content, list):
        for part in content:
            if isinstance(part, str):
                pieces.append(part)
            elif isinstance(part, Mapping) and isinstance(part.get("text"), str):
                pieces.append(part["text"])
    calls = message.get("tool_calls")
    if isinstance(calls, list):
        for call in calls:
            function = call.get("function") if isinstance(call, Mapping) else None
            arguments = function.get("arguments") if isinstance(function, Mapping) else None
            if isinstance(arguments, str):
                pieces.append(arguments)
    return "\n".join(pieces)


def last_user_index(messages: list[Any]) -> int | None:
    for index in range(len(messages) - 1, -1, -1):
        message = messages[index]
        if isinstance(message, Mapping) and message.get("role") == "user":
            return index
    return None


def strip_reference_block(text: str) -> str:
    return REFERENCE_BLOCK_RE.sub("", text) if "[Referenzwissen" in text else text


# --------------------------------------------------------------------------- context digest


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
    """What is needed from one earlier message to answer "is this concept in it?". Every part is lazy."""

    __slots__ = ("_keys", "_norm", "_stems", "text")

    def __init__(self, text: str) -> None:
        self.text = text
        self._keys: dict[frozenset[str], frozenset[str]] = {}
        self._stems: frozenset[str] | None = None
        self._norm: str | None = None

    def keys(self, kinds: frozenset[str]) -> frozenset[str]:
        """Keys of the pattern concepts of these kinds, plus the weaker forms a citation implies."""
        found = self._keys.get(kinds)
        if found is None:
            concepts, _ = extract_patterns(self.text, kinds=kinds)
            found = self._keys[kinds] = frozenset(_with_unqualified(c.key for c in concepts))
        return found

    @property
    def stems(self) -> frozenset[str]:
        if self._stems is None:
            self._stems = frozenset(stem(w) for w in set(WORD_RE.findall(self.text)))
        return self._stems

    @property
    def norm(self) -> str:
        """Stemmed words, clauses separated by `` | ``, with a space at both ends (for whole-phrase look-ups)."""
        if self._norm is None:
            clauses = split_clauses(self.text)
            self._norm = " " + " | ".join(" ".join(stem(w) for w in words) for words in clauses) + " "
        return self._norm

    def has_phrase(self, phrase: str) -> bool:
        """The stemmed ``phrase`` stands in this message, as whole words of one clause."""
        words = phrase.split(" ")
        if not all(w in self.stems for w in words):
            return False
        return len(words) == 1 or f" {phrase} " in self.norm


class _DigestCache:
    """Small LRU of digests by content hash; in a tool loop the earlier messages come back unchanged."""

    def __init__(self, size: int) -> None:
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

    def clear(self) -> None:
        with self._lock:
            self._items.clear()

    def __len__(self) -> int:
        return len(self._items)


# --------------------------------------------------------------------------- result types


@dataclass(frozen=True, slots=True)
class NoveltyResult:
    reason: NoveltyReason
    #: Concepts of the last user turn.
    candidates: tuple[Concept, ...] = ()
    #: Candidates that are neither in an earlier message nor in the ledger, strongest kinds first.
    new: tuple[Concept, ...] = ()
    in_context: int = 0
    in_ledger: int = 0
    elapsed_ms: float = 0.0

    @property
    def proceed(self) -> bool:
        """True when retrieval has something to look for."""
        return bool(self.new)

    def log_fields(self) -> dict[str, Any]:
        """Counts and kinds only; no concept text."""
        return {
            "novelty": self.reason,
            "concepts": len(self.candidates),
            "concepts_new": len(self.new),
            "concepts_in_context": self.in_context,
            "concepts_in_ledger": self.in_ledger,
            "new_kinds": KindCounts.of(self.new).as_dict(),
            "novelty_ms": round(self.elapsed_ms, 2),
        }


@dataclass(frozen=True, slots=True)
class InjectDecision:
    """What the concept and novelty stage tells the rest of the injection chain."""

    reason: DecisionReason
    novelty: NoveltyResult | None = None
    #: Source classes the request may read (rights of the client policy), as handed to the title look-up.
    classes: tuple[str, ...] = ()

    @property
    def active(self) -> bool:
        return self.reason not in ("stage-off", "bypass")

    @property
    def retrieve(self) -> bool:
        """True only when there is a new concept. False ends the stage: no retrieval, no block."""
        return self.novelty is not None and self.novelty.proceed

    @property
    def new(self) -> tuple[Concept, ...]:
        return self.novelty.new if self.novelty is not None else ()

    def outcome(self) -> InjectOutcome | None:
        """For ``X-Gateway-Applied``: ``blocks=0`` once the stage has ended without retrieval; None while it is open."""
        if not self.active or self.retrieve:
            return None
        return InjectOutcome(blocks=0)

    def log_fields(self) -> dict[str, Any]:
        fields: dict[str, Any] = {"inject_stage": self.reason}
        if self.novelty is not None:
            fields.update(self.novelty.log_fields())
        return fields


# --------------------------------------------------------------------------- the checker


class NoveltyChecker:
    """Extracts the concepts of the last user turn and removes what the request or the ledger already has."""

    def __init__(self, extractor: ConceptExtractor, *, cache_size: int = 256) -> None:
        self.extractor = extractor
        self._cache = _DigestCache(cache_size)

    def clear_cache(self) -> None:
        self._cache.clear()

    def assess(
        self,
        messages: list[Any],
        *,
        allowed_classes: Iterable[str] = (),
        ledger_keys: Iterable[str] = (),
    ) -> NoveltyResult:
        started = time.perf_counter()
        index = last_user_index(messages)
        if index is None:
            return NoveltyResult("no-user-turn", elapsed_ms=(time.perf_counter() - started) * 1000)
        turn = strip_reference_block(message_text(messages[index]))
        candidates = self.extractor.extract(turn, allowed_classes=allowed_classes)
        if not candidates:
            return NoveltyResult("no-candidates", elapsed_ms=(time.perf_counter() - started) * 1000)

        ledger = _with_unqualified(ledger_keys)
        digests = [self._cache.get(t) for m in messages[:index] if isinstance(m, Mapping) and (t := message_text(m))]
        kinds = frozenset(c.kind for c in candidates if c.kind not in ("title", "phrase"))
        context_keys: frozenset[str] = frozenset().union(*(d.keys(kinds) for d in digests)) if kinds and digests else frozenset()
        new: list[Concept] = []
        in_context = in_ledger = 0
        for concept in candidates:
            if concept.key in ledger:
                in_ledger += 1
                continue
            if concept.kind in ("title", "phrase"):
                present = self._words_in_context(concept, digests)
            else:
                present = concept.key in context_keys
            if present:
                in_context += 1
            else:
                new.append(concept)
        elapsed = (time.perf_counter() - started) * 1000
        return NoveltyResult(
            "new" if new else "no-new", candidates, tuple(new), in_context, in_ledger, elapsed
        )

    @staticmethod
    def _words_in_context(concept: Concept, digests: list[_Digest]) -> bool:
        phrases = [concept.key.split(":", 1)[1]]
        if concept.kind == "title":
            label = norm_words(concept.label)
            if label:
                phrases.append(label)
        return any(d.has_phrase(p) for d in digests for p in phrases)


class InjectStage:
    """The concept and novelty stage as the transport core meets it: ``Resolution`` and body in, decision out."""

    def __init__(self, checker: NoveltyChecker) -> None:
        self.checker = checker

    def evaluate(
        self,
        resolution: Resolution,
        body: bytes | bytearray | Mapping[str, Any],
        *,
        ledger_keys: Iterable[str] = (),
        tainted: bool = False,
    ) -> InjectDecision:
        """Decide for one chat request. ``body`` is what ``process_request`` returned (no ``gateway`` field).

        Never raises on a body it cannot use; such a request simply has nothing to inject.
        """
        if resolution.bypass:
            return InjectDecision("bypass")
        if not resolution.stages.inject:
            return InjectDecision("stage-off")
        messages = _messages_of(body)
        if messages is None:
            return InjectDecision("no-messages")
        classes = allowed_classes(
            resolution.policy,
            requested_sensitivity=resolution.sensitivity,
            taints=(_TAINT_RESTRICTED,) if tainted else (),
        )
        result = self.checker.assess(messages, allowed_classes=classes, ledger_keys=ledger_keys)
        return InjectDecision(result.reason, result, classes)


def _messages_of(body: bytes | bytearray | Mapping[str, Any]) -> list[Any] | None:
    if isinstance(body, Mapping):
        data: Any = body
    else:
        try:
            data = json.loads(bytes(body))
        except (ValueError, UnicodeDecodeError):
            return None
    messages = data.get("messages") if isinstance(data, Mapping) else None
    return messages if isinstance(messages, list) else None


__all__ = [
    "InjectDecision",
    "InjectStage",
    "NoveltyChecker",
    "NoveltyResult",
    "REFERENCE_BLOCK_RE",
    "last_user_index",
    "message_text",
    "strip_reference_block",
]
