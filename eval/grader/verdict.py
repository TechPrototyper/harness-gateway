"""Urteil über ein Item. ``score is None`` heißt: nicht bewertbar (zählt weder richtig noch falsch)."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any


@dataclass(frozen=True)
class Verdict:
    score: int | None
    reason: str
    detail: dict[str, Any] = field(default_factory=dict)
