"""NER backends: rules, gazetteers, hashed name list, and the local-only guard for neural backends."""

from __future__ import annotations

import hashlib
import os

import pytest

from pii.detector import default_detector
from pii.ner import (
    BackendUnavailable,
    LexiconNer,
    NameList,
    RuleNer,
    hash_name,
    load_backend,
    require_local_dir,
)


def spans(text: str, backend) -> list[tuple[str, str]]:
    return [(e.type, text[e.start:e.end]) for e in sorted(backend.predict(text), key=lambda e: e.start)]


def detect(text: str) -> list[tuple[str, str]]:
    return [(e.type, text[e.start:e.end]) for e in default_detector().analyze(text)]


@pytest.mark.parametrize(
    "text, person",
    [
        ("Sehr geehrter Herr Quirin Hollbach, ...", "Quirin Hollbach"),
        ("Wir vertreten Frau Dr. Sabine Wiesenthal in dieser Sache.", "Sabine Wiesenthal"),
        ("Der Zeuge Ismail Karaca gab an", "Ismail Karaca"),
        ("Frau Meier-Lüdenscheidt ist erreichbar", "Meier-Lüdenscheidt"),
        ("Herrn von Hohenstein wurde mitgeteilt", "von Hohenstein"),
        ("Ihre Tochter Corinna Thormählen-Lutz ist bevollmächtigt", "Corinna Thormählen-Lutz"),
        ("Hiermit kündige ich, Ludwig Fehrenbach, wohnhaft in Hildesheim", "Ludwig Fehrenbach"),
        ("Verkäufer ist die Fa. X GmbH, vertreten durch Hinnerk Lührs.", "Hinnerk Lührs"),
        ("Bitte überweisen an Kontoinhaber M. Oelkers auf das Konto", "M. Oelkers"),
        ("Mit freundlichen Grüßen\nKatja Lindemann\n", "Katja Lindemann"),
        ("Anna Braun, geb. 3.4.1970, Köln", "Anna Braun"),
    ],
)
def test_rules_find_person_after_context(text, person):
    assert ("PERSON", person) in spans(text, RuleNer())


def test_rules_exclude_address_forms_titles_and_roles_from_the_span():
    text = "Herrn Rechtsanwalt Dr. Peters liegt der Schriftsatz vor."
    assert spans(text, RuleNer()) == [("PERSON", "Peters")]


def test_rules_do_not_treat_ordinary_nouns_as_names():
    for text in [
        "Der Kläger beantragt die Abweisung.",
        "Die Beklagte Partei erwidert nicht.",
        "Herr Vorsitzender, es geht um die Kündigung.",
        "Frau Rechtsanwältin hat das Wort.",
    ]:
        assert [s for t, s in spans(text, RuleNer()) if t == "PERSON"] == [], text


def test_rules_propagate_a_found_surname_to_later_bare_mentions():
    text = "Herr Hollbach erschien nicht. Später sagte Hollbach, er habe die Ladung nie erhalten. Hollbachs Anwalt schwieg."
    assert [s for t, s in spans(text, RuleNer()) if t == "PERSON"] == ["Hollbach", "Hollbach", "Hollbachs"]  # a genitive -s belongs to the span


def test_rules_organisations():
    text = (
        "Die Brandt & Söhne Bau GmbH und die Nordlicht Verwaltungs-AG klagen vor dem Amtsgericht Köln, "
        "Rechtsmittel beim Bundesgerichtshof. Ingenieurbüro Tiedje & Partner und Autohaus Pohlmann liefern. "
        "Das Finanzamt ist zuständig."
    )
    got = [s for t, s in spans(text, RuleNer()) if t == "ORG"]
    assert got == [
        "Brandt & Söhne Bau GmbH",
        "Nordlicht Verwaltungs-AG",
        "Amtsgericht Köln",
        "Bundesgerichtshof",
        "Ingenieurbüro Tiedje & Partner",
        "Autohaus Pohlmann",
    ]  # 'Das Finanzamt' without a name is a generic mention and no entity


def test_rules_place_only_with_context():
    got = spans("Er wohnt in Wildeshausen, die Sache liegt in Betracht.", RuleNer())
    assert got == [("ORT", "Wildeshausen")]


def test_lexicon_names_and_cities():
    got = spans("Thomas Weber fährt nach Ulm. Anna kommt später. Der Richter schweigt.", LexiconNer())
    assert ("PERSON", "Thomas Weber") in got
    assert ("ORT", "Ulm") in got
    assert ("PERSON", "Anna") in got
    assert ("PERSON", "Richter") not in got  # directly after a determiner


def test_hashed_name_list_matches_without_plain_names_on_disk(tmp_path):
    digest = hash_name("Vandermeulen", salt="s")
    assert digest == hashlib.sha256(b"svandermeulen").hexdigest()
    f = tmp_path / "names.sha256"
    f.write_text("# hashed known parties\n" + digest + "\n", encoding="utf-8")
    names = NameList.from_hash_file(f, salt="s")
    assert "Vandermeulen" not in f.read_text(encoding="utf-8")
    assert ("PERSON", "Vandermeulen") in spans("Der Akte liegt Vandermeulen bei.", LexiconNer(names))
    assert spans("Der Akte liegt Vandermeulen bei.", LexiconNer(NameList())) == []


def test_detector_merges_patterns_and_names_without_overlap():
    text = "Herr Hollbach (geb. 12.03.1980) wohnt Musterstraße 12, 50667 Köln, Tel. 030 1234567."
    got = detect(text)
    assert ("PERSON", "Hollbach") in got
    assert ("DATUM", "12.03.1980") in got
    assert ("ADRESSE", "Musterstraße 12, 50667 Köln") in got
    assert ("TELEFON", "030 1234567") in got
    assert not any(t == "ORT" for t, _ in got)  # the city lives inside the address


# --- local-only guard for neural backends ---------------------------------------------


@pytest.mark.parametrize("bad", [None, "", "urchade/gliner_multi", "https://example.org/model", "relative/dir", "/does/not/exist"])
def test_require_local_dir_refuses_hub_ids_urls_and_missing_dirs(bad):
    with pytest.raises(BackendUnavailable):
        require_local_dir(bad, "gliner")


def test_require_local_dir_accepts_a_directory_and_switches_libraries_offline(tmp_path, monkeypatch):
    for key in ("HF_HUB_OFFLINE", "TRANSFORMERS_OFFLINE", "HF_DATASETS_OFFLINE"):
        monkeypatch.delenv(key, raising=False)
    assert require_local_dir(str(tmp_path), "spacy") == tmp_path
    assert os.environ["HF_HUB_OFFLINE"] == os.environ["TRANSFORMERS_OFFLINE"] == "1"
    monkeypatch.delenv("HF_HUB_OFFLINE")
    monkeypatch.delenv("TRANSFORMERS_OFFLINE")
    monkeypatch.delenv("HF_DATASETS_OFFLINE")


def test_neural_backends_fail_cleanly_when_library_or_model_is_missing(tmp_path):
    with pytest.raises(BackendUnavailable):
        load_backend("gliner", None)
    with pytest.raises(BackendUnavailable):
        load_backend("nonsense")
    # an existing directory but no installed library (or no model inside) must not fall back to the network
    for kind in ("gliner", "spacy"):
        with pytest.raises(Exception):  # noqa: B017 - BackendUnavailable here, a loader error where the library exists
            load_backend(kind, str(tmp_path))
