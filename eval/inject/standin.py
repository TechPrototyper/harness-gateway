"""Stand-ins for the embedding service and the reranker (AP-09 harness self-test only).

**These are not models.** ``HashingEmbedder`` hashes stems of content words into a small vector;
``OverlapReranker`` scores the share of the chunk's content stems that a window contains. They are lexical, they
know nothing about meaning, and numbers calibrated with them say nothing about the real embedding model. They
exist so that the harness (label set, check, sweep, report, latency) runs end to end without a service. A run
with a stand-in is marked as such in every report it writes.
"""

from __future__ import annotations

import math
import zlib
from collections.abc import Sequence

from gateway.stages.inject.concepts import GENERIC_STEMS, STOP_STEMS, WORD_RE, prepare, stem

_UNINFORMATIVE = STOP_STEMS | GENERIC_STEMS


def _content_stems(text: str) -> list[str]:
    return [s for w in WORD_RE.findall(prepare(text)) if (s := stem(w.casefold())) not in _UNINFORMATIVE]


class HashingEmbedder:
    """Signed feature hashing of content stems and stem bigrams into ``dim`` components. Deterministic."""

    def __init__(self, dim: int = 256) -> None:
        self.dim = dim
        self.model = f"standin-hash-{dim}"
        self.calls = 0

    async def embed(self, texts: Sequence[str]) -> list[Sequence[float]]:
        self.calls += 1
        return [self._one(t) for t in texts]

    def _one(self, text: str) -> list[float]:
        vec = [0.0] * self.dim
        stems = _content_stems(text)
        for token, weight in [(s, 1.0) for s in stems] + [(f"{a} {b}", 0.5) for a, b in zip(stems, stems[1:], strict=False)]:
            h = zlib.crc32(token.encode("utf-8"))
            vec[h % self.dim] += weight if (h >> 16) & 1 else -weight
        norm = math.sqrt(sum(x * x for x in vec))
        return [x / norm for x in vec] if norm else vec


class OverlapReranker:
    """Score = share of the chunk's content stems that stand in the window (0 to 1)."""

    async def score(self, pairs: Sequence[tuple[str, str]]) -> list[float]:
        out: list[float] = []
        for window, chunk in pairs:
            wanted = set(_content_stems(chunk))
            have = set(_content_stems(window))
            out.append(len(wanted & have) / len(wanted) if wanted else 0.0)
        return out
