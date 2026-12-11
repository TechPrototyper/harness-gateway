"""Optional bridge to Microsoft Presidio (DESIGN.md (f): 'Presidio dient als Rahmen').

The recognizers of this package are framework-free. If the ``presidio-analyzer`` package is
installed, ``register_all`` adds them (and any NER backend) to a Presidio ``RecognizerRegistry``,
so that Presidio's context enhancement, thresholds and anonymiser can be used on top.

Status: written against the public Presidio API (``EntityRecognizer``, ``RecognizerResult``)
but **not executed in the AP-14 environment**, where Presidio is not installed. The test in
``tests/test_pii_presidio_adapter.py`` is skipped without the package. Treat this file as a
starting point and verify it once Presidio is available (open item in docs/pii-erkennung.md).
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

from pii.ner import NerBackend
from pii.recognizers_de import Recognizer, default_recognizers


def _import_presidio() -> tuple[Any, Any]:
    try:
        from presidio_analyzer import EntityRecognizer, RecognizerResult  # type: ignore[import-not-found]
    except ImportError as exc:  # pragma: no cover - depends on the environment
        raise RuntimeError("presidio-analyzer is not installed") from exc
    return EntityRecognizer, RecognizerResult


def wrap(source: Recognizer | NerBackend, entity_types: Sequence[str], language: str = "de") -> Any:
    """Wrap one of our recognizers or NER backends as a Presidio ``EntityRecognizer``."""
    entity_recognizer, recognizer_result = _import_presidio()
    name = getattr(source, "name", type(source).__name__)

    class _Wrapped(entity_recognizer):  # type: ignore[misc, valid-type]
        def load(self) -> None:  # nothing to load, the models are already in memory
            return None

        def analyze(self, text: str, entities: list[str], nlp_artifacts: Any = None) -> list[Any]:
            produce = source.analyze if hasattr(source, "analyze") else source.predict  # type: ignore[union-attr]
            return [
                recognizer_result(entity_type=e.type, start=e.start, end=e.end, score=e.score)
                for e in produce(text)
                if not entities or e.type in entities
            ]

    return _Wrapped(supported_entities=list(entity_types), name=name, supported_language=language)


def register_all(registry: Any, backends: Sequence[NerBackend] = (), language: str = "de") -> None:
    """Add all pattern recognizers and the given NER backends to ``registry``."""
    from pii.types import ENTITY_TYPES

    for rec in default_recognizers():
        registry.add_recognizer(wrap(rec, ENTITY_TYPES, language))
    for backend in backends:
        registry.add_recognizer(wrap(backend, ("PERSON", "ORG", "ORT"), language))
