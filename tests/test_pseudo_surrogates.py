"""AP-15: replacement values are typed, format-preserving, unique and collision-free (T6: Kollisionsprüfung der Ersatzwerte)."""

from __future__ import annotations

import random
import re

import pytest

from gateway.stages.pseudo.surrogates import (
    FIRST_NAMES,
    LAST_NAMES,
    Forbidden,
    SurrogateFactory,
    iban_is_valid,
)
from gateway.stages.pseudo.words import WORD_RE


def make(factory: SurrogateFactory, type_: str, surface: str, forbidden: Forbidden | None = None, taken=lambda c: False) -> str:
    return factory.make(type_, surface, forbidden=forbidden or Forbidden(), taken=taken)


@pytest.fixture
def factory() -> SurrogateFactory:
    return SurrogateFactory(random.Random(11))


def test_person_names_keep_their_shape(factory):
    assert len(make(factory, "PERSON", "Maria Schneider").split()) == 2
    assert len(make(factory, "PERSON", "Schneider").split()) == 1
    three = make(factory, "PERSON", "Maria Anna Schneider")
    assert len(three.split()) == 3
    # titles and particles stay, the names change
    titled = make(factory, "PERSON", "Dr. Hans von Berg")
    assert titled.startswith("Dr. ") and " von " in titled and "Berg" not in titled and "Hans" not in titled
    # "Surname, First name" keeps its order: the first word is a surname from the surname list
    surname_first = make(factory, "PERSON", "Müller, Anna")
    first, second = [w.strip(",") for w in surname_first.split()]
    assert first in LAST_NAMES or first not in FIRST_NAMES
    assert second in FIRST_NAMES or second not in LAST_NAMES


def test_organisations_keep_the_legal_form(factory):
    for surface in ("Nordlicht Metallbau OHG", "Hansa Transporte mbH", "Steinfurt Holding AG", "Sonnenhof Textil e. V."):
        out = make(factory, "ORG", surface)
        assert out != surface
        legal = surface.split()[-1]
        assert out.endswith(legal)
        assert len(out.split()) == len(surface.split())


def test_structured_values_preserve_their_format(factory):
    iban = make(factory, "IBAN", "DE89 3704 0044 0532 0130 00")
    assert re.fullmatch(r"DE\d\d( \d{4}){4} \d\d", iban)
    compact = make(factory, "IBAN", "DE89370400440532013000")
    assert re.fullmatch(r"DE\d{20}", compact)
    assert re.fullmatch(r"\+49 \d{3} \d{7,8}", make(factory, "TELEFON", "+49 221 4298945"))
    assert re.fullmatch(r"\d{4} \d{7}", make(factory, "TELEFON", "0421 6871023"))
    assert re.fullmatch(r"[A-Z]{1,3}-[A-Z]{1,2} \d{1,4}[EH]?", make(factory, "KENNZEICHEN", "B-AB 1234"))
    assert re.fullmatch(r"\d+ [A-Za-z]+ \d+/\d\d", make(factory, "AKTENZEICHEN", "35 Cs 9851/23"))
    assert re.fullmatch(r"\d{1,2}\.\d{1,2}\.\d{4}", make(factory, "DATUM", "9.5.2026"))
    assert re.fullmatch(r"\d{4}-\d\d-\d\d", make(factory, "DATUM", "1985-03-12"))
    assert re.fullmatch(r"\d{1,2}\. [A-Za-zä]+ \d{4}", make(factory, "DATUM", "9. Mai 2026"))
    assert re.fullmatch(r"\d{2} \d{3} \d{3} \d{3}", make(factory, "SONST", "12 345 678 901"))
    address = make(factory, "ADRESSE", "Lessingweg 19a, 76559 Bamberg")
    assert re.fullmatch(r"[^,\d]+ \d+[a-c]?, \d{5} \S+", address)
    spoken = make(factory, "TELEFON", "null zwei sechs null vier")
    assert spoken.split()[0] == "null" and len(spoken.split()) == 5 and spoken != "null zwei sechs null vier"


def test_an_iban_replacement_never_has_a_valid_check_digit(factory):
    assert iban_is_valid("DE89 3704 0044 0532 0130 00")
    for _ in range(300):
        assert not iban_is_valid(make(factory, "IBAN", "DE89 3704 0044 0532 0130 00"))
        assert not iban_is_valid(make(factory, "IBAN", "DE89370400440532013000"))


def test_an_email_replacement_lives_under_a_reserved_domain(factory):
    for _ in range(100):
        out = make(factory, "EMAIL", "anna.berg@kanzlei-berg.de")
        assert re.fullmatch(r"[a-z.]+\d*@example\.(org|net|com)", out)


def test_a_replacement_never_equals_or_contains_the_original_text(factory):
    forbidden = Forbidden()
    original = "Anselm Ahrendt und Berta Bergmeier schreiben an Carsten Clausnitzer in Auenbach."
    forbidden.add_text(original)
    for _ in range(300):
        for surface in ("Anselm Ahrendt", "Berta Bergmeier", "Carsten Clausnitzer"):
            out = make(factory, "PERSON", surface, forbidden)
            words = {w.casefold() for w in WORD_RE.findall(original)}
            assert out.casefold() not in original.casefold()
            assert not ({w.casefold() for w in WORD_RE.findall(out)} & words), out
        assert make(factory, "ORT", "Auenbach", forbidden) != "Auenbach"


def test_hyphenated_words_forbid_their_parts(factory):
    forbidden = Forbidden()
    forbidden.add_text("Zora Oswald-Wulff")
    for _ in range(400):
        assert "oswald" not in make(factory, "PERSON", "Hanna Ritter", forbidden).casefold()


def test_taken_replacements_are_never_returned_again(factory):
    taken: set[str] = set()
    for _ in range(150):
        out = make(factory, "PERSON", "Maria Schneider", taken=lambda c: c.casefold() in taken)
        assert out.casefold() not in taken
        taken.add(out.casefold())


def test_generation_ends_even_when_the_curated_lists_are_used_up(factory):
    """Hundreds of persons in one session: the generator invents names instead of looping."""
    taken: set[str] = set()
    for i in range(700):
        out = make(factory, "PERSON", f"Person{i} Nachname{i}", taken=lambda c: c.casefold() in taken)
        taken.add(out.casefold())
    assert len(taken) == 700


def test_single_name_words_stay_unique_while_the_lists_last(factory):
    used_words: set[str] = set()
    for _ in range(40):
        out = factory.make(
            "PERSON", "Maria Schneider", forbidden=Forbidden(), taken=lambda c: False,
            soft_taken=lambda c, used=used_words: any(w.casefold() in used for w in c.split()),
        )
        words = {w.casefold() for w in out.split()}
        assert not (words & used_words)
        used_words |= words
