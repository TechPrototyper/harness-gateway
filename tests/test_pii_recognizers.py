"""Pattern recognizers and check digits (DESIGN.md (f), AP-14). All values are synthetic."""

from __future__ import annotations

import pytest

from pii.recognizers_de import (
    analyze_patterns,
    date_valid,
    iban_valid,
    steuer_id_valid,
    svnr_valid,
)
from pii.types import Entity, overlaps, resolve_overlaps


def found(text: str) -> list[tuple[str, str]]:
    return [(e.type, text[e.start:e.end]) for e in analyze_patterns(text)]


def test_check_digit_examples():
    assert iban_valid("DE89370400440532013000")  # published example IBAN
    assert not iban_valid("DE89370400440532013001")
    assert not iban_valid("DE8937040044053201300")  # wrong length for DE
    assert steuer_id_valid("86095742719")  # published example Steuer-ID
    assert not steuer_id_valid("86095742718")
    assert not steuer_id_valid("08609574271")  # leading zero
    assert svnr_valid("15070649C103")  # published example
    assert not svnr_valid("15070649C104")
    assert date_valid(29, 2, 2024) and not date_valid(29, 2, 2023) and not date_valid(31, 4, 2024)


def test_iban_spaced_compact_and_trailing_words_not_swallowed():
    text = "Konto DE89 3704 0044 0532 0130 00 bei der Bank, oder DE89370400440532013000."
    assert found(text) == [("IBAN", "DE89 3704 0044 0532 0130 00"), ("IBAN", "DE89370400440532013000")]


def test_iban_with_wrong_check_digits_is_still_masked_with_low_score():
    text = "IBAN DE00 3704 0044 0532 0130 00"
    ents = analyze_patterns(text)
    assert [(e.type, e.subtype) for e in ents] == [("IBAN", "checksum_invalid")]
    assert ents[0].score < 0.9


def test_steuer_id_and_svnr_with_and_without_grouping():
    text = "Steuer-ID 86 095 742 719, SVNR 15 070649 C 103 und 15070649C103."
    assert found(text) == [("SONST", "86 095 742 719"), ("SONST", "15 070649 C 103"), ("SONST", "15070649C103")]
    assert found("Nummer 86095742718 stimmt nicht") == []


@pytest.mark.parametrize("phone", ["030 1234567", "030/1234567", "+49 171 1234567", "0049 30 1234567", "(0221) 123456-0", "0171-1234567"])
def test_phone_formats(phone):
    assert ("TELEFON", phone) in found(f"Erreichbar unter {phone}.")


def test_phone_ignores_dates_amounts_and_page_numbers():
    text = "Am 01.02.2024 zahlte er 1.234,56 EUR, siehe Seite 3/12 und Anlage K 4, Version 2.3.1."
    types = {t for t, _ in found(text)}
    assert "TELEFON" not in types
    assert "AKTENZEICHEN" not in types


def test_spoken_phone_digits():
    assert ("TELEFON", "null eins sieben eins zwei drei vier fünf sechs sieben") in found(
        "Rückruf unter null eins sieben eins zwei drei vier fünf sechs sieben bitte."
    )
    assert found("Ich habe eins zwei drei Äpfel") == []


def test_email_and_plates():
    text = "Mail an max.muster@kanzlei-muster.example, Kennzeichen K-AB 1234 und B-XY 99E, Fahrzeug M AB 123."
    got = found(text)
    assert ("EMAIL", "max.muster@kanzlei-muster.example") in got
    assert ("KENNZEICHEN", "K-AB 1234") in got and ("KENNZEICHEN", "B-XY 99E") in got
    assert ("KENNZEICHEN", "M AB 123") in got  # spaced form only with a context word
    assert [t for t, s in found("Urteil VI ZR 123/20") if t == "KENNZEICHEN"] == []


@pytest.mark.parametrize("az", ["12 O 345/23", "3 Ca 123/24", "412 Js 18847/25", "VIII ZR 113/19", "2024/0815-KM", "AB-4711/24"])
def test_aktenzeichen_forms(az):
    assert ("AKTENZEICHEN", az) in found(f"in der Sache {az} entschieden")


def test_aktenzeichen_with_context_word():
    assert ("AKTENZEICHEN", "Sch 4711/24") in found("Unser Zeichen: Sch 4711/24 X und weiter")  # trimmed to the identifying part
    assert ("AKTENZEICHEN", "77-A/2024") in found("Az.: 77-A/2024 Termin bestimmt")
    # a context word without a value is no entity
    assert found("Aktenzeichen folgt später") == []
    assert found("Ihr Zeichen: Meier Termin 2024") == []


def test_dates_numeric_long_and_birthdate_subtype():
    text = "geb. am 12.03.1980, Urteil vom 3. März 2021, Frist 31.02.2024 und 1.1.2025"
    ents = analyze_patterns(text)
    kinds = [(e.type, text[e.start:e.end], e.subtype) for e in ents]
    assert ("DATUM", "12.03.1980", "geburtsdatum") in kinds
    assert ("DATUM", "3. März 2021", None) in kinds
    assert ("DATUM", "1.1.2025", None) in kinds
    assert all(s != "31.02.2024" for _, s, _ in kinds)  # impossible date


def test_addresses_and_plz_ort():
    text = "Musterstraße 12, 50667 Köln. Am Markt 3, 10115 Berlin. Rudolf-Breitscheid-Straße 20. Sitz: 30159 Hannover."
    got = found(text)
    assert ("ADRESSE", "Musterstraße 12, 50667 Köln") in got
    assert ("ADRESSE", "Am Markt 3, 10115 Berlin") in got
    assert ("ADRESSE", "Rudolf-Breitscheid-Straße 20") in got
    assert ("ADRESSE", "30159 Hannover") in got


def test_steuernummer():
    assert ("SONST", "21/815/08150") in found("Steuernummer 21/815/08150")


def test_overlap_resolution_prefers_score_then_length():
    a = Entity(0, 10, "PERSON", 0.6, "x")
    b = Entity(5, 15, "ORG", 0.9, "y")
    c = Entity(20, 25, "ORT", 0.5, "z")
    assert resolve_overlaps([a, b, c]) == [b, c]
    assert overlaps(a, b) and not overlaps(a, c)


def test_entity_validation_and_serialisation_never_carry_text():
    ent = Entity(1, 4, "IBAN", 0.98765, "iban")
    assert ent.to_dict() == {"start": 1, "end": 4, "type": "IBAN", "score": 0.9877, "source": "iban"}
    with pytest.raises(ValueError):
        Entity(1, 4, "NOPE", 0.5, "x")
    with pytest.raises(ValueError):
        Entity(4, 4, "IBAN", 0.5, "x")
