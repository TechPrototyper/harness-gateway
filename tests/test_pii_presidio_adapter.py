"""The optional Presidio bridge. Skipped when ``presidio-analyzer`` is not installed (as in the AP-14 environment)."""

from __future__ import annotations

import pytest

pytest.importorskip("presidio_analyzer")

from presidio_analyzer import RecognizerRegistry  # noqa: E402

from pii.ner import RuleNer  # noqa: E402
from pii.presidio_adapter import register_all  # noqa: E402


def test_registered_recognizers_report_offsets():
    registry = RecognizerRegistry()
    register_all(registry, [RuleNer()])
    iban = next(r for r in registry.recognizers if r.name == "iban")
    out = iban.analyze("IBAN DE89 3704 0044 0532 0130 00", ["IBAN"])
    assert [(o.entity_type, o.start, o.end) for o in out] == [("IBAN", 5, 32)]
