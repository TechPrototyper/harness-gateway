"""Entity model of the PII detection service (DESIGN.md (f), table 'State und Rückübersetzung').

Offsets are character offsets into the analysed text (Python ``str`` indices). An entity
never carries the matched text itself: callers hold the text, and the service must not
echo prompt content back or into logs.
"""

from __future__ import annotations

import bisect
from dataclasses import dataclass
from typing import Final

#: Types from the pseudonymiser table (DESIGN.md (f)).
PERSON: Final = "PERSON"
ORG: Final = "ORG"
ORT: Final = "ORT"
ADRESSE: Final = "ADRESSE"
DATUM: Final = "DATUM"
AKTENZEICHEN: Final = "AKTENZEICHEN"
IBAN: Final = "IBAN"
TELEFON: Final = "TELEFON"
EMAIL: Final = "EMAIL"
KENNZEICHEN: Final = "KENNZEICHEN"
SONST: Final = "SONST"

ENTITY_TYPES: Final[tuple[str, ...]] = (
    PERSON, ORG, ORT, ADRESSE, DATUM, AKTENZEICHEN, IBAN, TELEFON, EMAIL, KENNZEICHEN, SONST,
)

#: T6 groups (DESIGN.md (h)): 'Personen und Organisationen' and 'strukturierte Kennungen'.
GROUP_NAMES: Final[frozenset[str]] = frozenset({PERSON, ORG})
GROUP_STRUCTURED: Final[frozenset[str]] = frozenset({IBAN, TELEFON, EMAIL, KENNZEICHEN, AKTENZEICHEN, SONST})

#: Sub-types of SONST and DATUM, informational (never required by callers).
SUB_STEUER_ID: Final = "steuer_id"
SUB_SVNR: Final = "svnr"
SUB_STEUERNR: Final = "steuernummer"
SUB_GEBURTSDATUM: Final = "geburtsdatum"


@dataclass(frozen=True, slots=True)
class Entity:
    start: int
    end: int
    type: str
    score: float
    source: str
    subtype: str | None = None

    def __post_init__(self) -> None:
        if self.type not in ENTITY_TYPES:
            raise ValueError(f"unknown entity type {self.type!r}")
        if not 0 <= self.start < self.end:
            raise ValueError(f"invalid span {self.start}:{self.end}")

    @property
    def length(self) -> int:
        return self.end - self.start

    def to_dict(self) -> dict[str, object]:
        out: dict[str, object] = {
            "start": self.start,
            "end": self.end,
            "type": self.type,
            "score": round(self.score, 4),
            "source": self.source,
        }
        if self.subtype:
            out["subtype"] = self.subtype
        return out


def overlaps(a: Entity, b: Entity) -> bool:
    return a.start < b.end and b.start < a.end


def resolve_overlaps(entities: list[Entity]) -> list[Entity]:
    """Greedy non-overlapping selection: higher score first, then longer span, then earlier.

    The result is sorted by position. Chosen spans never overlap, so only the two neighbours of a
    candidate need a check (binary search), which keeps long texts linear-ish.
    """
    starts: list[int] = []
    chosen: list[Entity] = []
    for ent in sorted(entities, key=lambda e: (-e.score, -e.length, e.start, e.type)):
        k = bisect.bisect_left(starts, ent.start)
        if k > 0 and chosen[k - 1].end > ent.start:
            continue
        if k < len(chosen) and chosen[k].start < ent.end:
            continue
        starts.insert(k, ent.start)
        chosen.insert(k, ent)
    return chosen
