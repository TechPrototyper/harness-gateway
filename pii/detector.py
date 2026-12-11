"""Detector: pattern recognizers plus NER backends, merged into one non-overlapping entity list."""

from __future__ import annotations

from collections.abc import Iterable, Sequence

from pii.ner import LexiconNer, NameList, NerBackend, RuleNer
from pii.recognizers_de import Recognizer, default_recognizers
from pii.types import ENTITY_TYPES, Entity, resolve_overlaps


class Detector:
    def __init__(
        self,
        recognizers: Sequence[Recognizer] | None = None,
        backends: Sequence[NerBackend] | None = None,
    ) -> None:
        self.recognizers = list(recognizers) if recognizers is not None else default_recognizers()
        self.backends = list(backends) if backends is not None else []

    @property
    def backend_names(self) -> list[str]:
        return [b.name for b in self.backends]

    def analyze(self, text: str, types: Iterable[str] | None = None, min_score: float = 0.0) -> list[Entity]:
        wanted = set(types) if types is not None else set(ENTITY_TYPES)
        found: list[Entity] = []
        for rec in self.recognizers:
            found.extend(rec.analyze(text))
        for backend in self.backends:
            found.extend(backend.predict(text))
        merged = resolve_overlaps([e for e in found if e.score >= min_score])
        return [e for e in merged if e.type in wanted]


def default_detector(names: NameList | None = None) -> Detector:
    """Patterns plus the two offline NER backends (rules and gazetteers)."""
    shared = names or NameList()
    return Detector(backends=[RuleNer(shared), LexiconNer(shared)])
