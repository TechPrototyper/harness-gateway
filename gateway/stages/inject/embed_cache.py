"""Embedding cache and context windows of the redundancy check (AP-09, DESIGN.md (c) R2).

What this module guarantees:

* **Only new messages are embedded.** A context window is keyed by ``(model, hash of its text)``. In a tool
  loop the earlier messages come back unchanged, so their windows are found in the cache and only the new
  ones go to the embedding service, in one call. ``CacheStats`` counts both, so the saving is measurable.
* **Vectors stay compact.** Vectors are kept L2-normalised as ``array('f')`` (4 bytes per component), so a
  cosine similarity is one dot product. The cache is an LRU with a bounded entry count; the bound limits
  memory, never text length.
* **Models do not mix.** The model name is part of the key. Vectors of another model are never compared.
* **No network code here.** The HTTP client for the embedding service is ``embed_client.py``; this module only
  holds the interfaces, the windows and the cache.
* **No content in logs.** Nothing here logs; the counters carry numbers only.
"""

from __future__ import annotations

import hashlib
import math
import threading
from array import array
from collections import OrderedDict
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Protocol, runtime_checkable

Vector = array  # array('f'), L2-normalised


class EmbeddingError(Exception):
    """The embedding service failed or answered something unusable. The message never holds prompt text."""


@runtime_checkable
class Embedder(Protocol):
    """An embedding service. ``model`` names the model and version; vectors of different models never mix."""

    model: str

    async def embed(self, texts: Sequence[str]) -> list[Sequence[float]]: ...


@runtime_checkable
class Reranker(Protocol):
    """A cross-encoder: one score per ``(context window, chunk)`` pair, higher means "the window covers the chunk"."""

    async def score(self, pairs: Sequence[tuple[str, str]]) -> list[float]: ...


# --------------------------------------------------------------------------- vectors


def content_hash(text: str) -> bytes:
    return hashlib.blake2b(text.encode("utf-8", "surrogatepass"), digest_size=16).digest()


def normalize(values: Sequence[float]) -> Vector:
    """L2-normalised copy as ``array('f')``. A zero vector stays zero (it is similar to nothing)."""
    vec = array("f", values)
    norm = math.sqrt(math.sumprod(vec, vec))
    if norm > 0.0:
        scale = 1.0 / norm
        vec = array("f", (x * scale for x in vec))
    return vec


def cosine(a: Vector, b: Vector) -> float:
    """Dot product of two normalised vectors; 0.0 for different dimensions (never compare what does not fit)."""
    if len(a) != len(b) or not a:
        return 0.0
    return math.sumprod(a, b)


# --------------------------------------------------------------------------- windows


@dataclass(frozen=True, slots=True)
class Window:
    text: str
    key: bytes


def split_windows(text: str, *, window_words: int, hop_words: int, min_words: int) -> list[str]:
    """Windows of about ``window_words`` words with ``hop_words`` between starts; the last one ends at the text end."""
    words = text.split()
    if len(words) < max(1, min_words):
        return []
    if len(words) <= window_words:
        return [" ".join(words)]
    out: list[str] = []
    start = 0
    while True:
        end = start + window_words
        if end >= len(words):
            out.append(" ".join(words[len(words) - window_words :]))
            break
        out.append(" ".join(words[start:end]))
        start += max(1, hop_words)
    return out


@dataclass(slots=True)
class CacheStats:
    """Counters since creation. ``embedded`` counts texts sent to the service, ``reused`` those served from the cache."""

    embedded: int = 0
    reused: int = 0
    calls: int = 0

    def snapshot(self) -> tuple[int, int, int]:
        return self.embedded, self.reused, self.calls


class EmbeddingCache:
    """LRU of normalised vectors by ``(model, content hash)``, plus a memo of the windows of each message."""

    def __init__(self, max_entries: int = 8192, *, max_messages: int = 2048) -> None:
        if max_entries < 1 or max_messages < 1:
            raise ValueError("cache sizes must be positive")
        self.max_entries = max_entries
        self.max_messages = max_messages
        self._vectors: OrderedDict[tuple[str, bytes], Vector] = OrderedDict()
        self._messages: OrderedDict[tuple[bytes, int, int, int], tuple[Window, ...]] = OrderedDict()
        self._lock = threading.Lock()
        self.stats = CacheStats()

    # -- vectors

    def get(self, model: str, key: bytes) -> Vector | None:
        with self._lock:
            vec = self._vectors.get((model, key))
            if vec is not None:
                self._vectors.move_to_end((model, key))
            return vec

    def put(self, model: str, key: bytes, vector: Vector) -> None:
        with self._lock:
            self._vectors[(model, key)] = vector
            self._vectors.move_to_end((model, key))
            while len(self._vectors) > self.max_entries:
                self._vectors.popitem(last=False)

    # -- windows of one message

    def windows_of(self, text: str, *, window_words: int, hop_words: int, min_words: int) -> tuple[Window, ...]:
        """Windows of one message text, memoised by the hash of the message (not re-split in a tool loop)."""
        memo_key = (content_hash(text), window_words, hop_words, min_words)
        with self._lock:
            hit = self._messages.get(memo_key)
            if hit is not None:
                self._messages.move_to_end(memo_key)
                return hit
        windows = tuple(
            Window(w, content_hash(w))
            for w in split_windows(text, window_words=window_words, hop_words=hop_words, min_words=min_words)
        )
        with self._lock:
            self._messages[memo_key] = windows
            while len(self._messages) > self.max_messages:
                self._messages.popitem(last=False)
        return windows

    # -- embedding with cache

    async def vectors_for(self, embedder: Embedder, windows: Sequence[Window]) -> list[Vector]:
        """Vectors for ``windows``, in order. Only windows that are not cached go to the service, in one call."""
        model = embedder.model
        found: dict[bytes, Vector] = {}
        missing: dict[bytes, str] = {}
        for window in windows:
            if window.key in found or window.key in missing:
                continue
            vec = self.get(model, window.key)
            if vec is None:
                missing[window.key] = window.text
            else:
                found[window.key] = vec
        if missing:
            keys = list(missing)
            raw = await embedder.embed([missing[k] for k in keys])
            if len(raw) != len(keys):
                raise EmbeddingError("embedder returned a different number of vectors than texts")
            for key, values in zip(keys, raw, strict=True):
                vec = normalize(values)
                found[key] = vec
                self.put(model, key, vec)
            self.stats.calls += 1
            self.stats.embedded += len(keys)
        self.stats.reused += sum(1 for w in windows if w.key not in missing)
        return [found[w.key] for w in windows]

    async def vector_for_text(self, embedder: Embedder, text: str) -> Vector:
        (vec,) = await self.vectors_for(embedder, [Window(text, content_hash(text))])
        return vec

    def clear(self) -> None:
        with self._lock:
            self._vectors.clear()
            self._messages.clear()

    def __len__(self) -> int:
        return len(self._vectors)


__all__ = [
    "CacheStats",
    "Embedder",
    "EmbeddingCache",
    "EmbeddingError",
    "Reranker",
    "Vector",
    "Window",
    "content_hash",
    "cosine",
    "normalize",
    "split_windows",
]
