"""Word handling shared by the pseudonymiser modules (no state, no I/O)."""

from __future__ import annotations

import re
from typing import Final

#: A word: letters (with inner hyphen or apostrophe) or a digit run. Dots and commas are separators.
WORD_RE: Final = re.compile(r"[^\W\d_]+(?:[-'’][^\W\d_]+)*|\d+", re.UNICODE)

#: Honorifics, titles and particles: kept as they are when a name is replaced, never replaced themselves.
PASSTHROUGH: Final[frozenset[str]] = frozenset(
    {
        "Herr", "Herrn", "Frau", "Fräulein", "Dr", "Prof", "Dipl", "Ing", "med", "jur", "rer", "nat", "Mag", "Fa",
        "von", "van", "vom", "zu", "zur", "zum", "de", "der", "den", "des", "di", "da", "la", "le", "ten", "ter", "und",
    }
)

#: Inflection endings that may follow a name in German text (genitive, dative plural). A closed list on purpose.
#: Used to recognise variants of an original name while masking ("Schneiders").
ENDINGS: Final[tuple[str, ...]] = ("ens", "es", "en", "ns", "s", "n")
#: Endings the back-translation infers on its own for a replacement name the cloud inflected: the genitive
#: family only. "-n" and "-en" are left out because a replacement word plus "-en" is too often another word.
UNMASK_ENDINGS: Final[tuple[str, ...]] = ("ens", "es", "ns", "s")


def split_words(text: str) -> tuple[list[str], list[str]]:
    """Words and the separators around them: ``len(seps) == len(words) + 1``; joining reproduces ``text``."""
    words: list[str] = []
    seps: list[str] = []
    pos = 0
    for m in WORD_RE.finditer(text):
        seps.append(text[pos : m.start()])
        words.append(m.group())
        pos = m.end()
    seps.append(text[pos:])
    return words, seps


def join_words(words: list[str], seps: list[str]) -> str:
    out = [seps[0]]
    for i, w in enumerate(words):
        out.append(w)
        out.append(seps[i + 1])
    return "".join(out)


def apply_style(sample: str, reference: str, value: str) -> str | None:
    """Give ``value`` the letter case that ``sample`` has relative to ``reference``.

    ``sample == reference`` keeps ``value``; an all-upper or all-lower sample converts it. Anything
    else (mixed case that differs from the reference) cannot be transferred: None.
    """
    if sample == reference:
        return value
    if sample.casefold() != reference.casefold():
        return None
    if sample.isupper() and (len(sample) > 1 or reference.islower()):
        return value.upper()
    if sample.islower():
        return value.lower()
    return None


#: Legal-form words of organisation names: kept when a name is replaced, never a collision.
LEGAL_FORMS: Final[frozenset[str]] = frozenset(
    {"GmbH", "AG", "KG", "OHG", "UG", "GbR", "mbH", "SE", "eG", "e", "V", "Co", "KGaA", "PartG", "gGmbH", "haftungsbeschränkt", "Stiftung"}
)
