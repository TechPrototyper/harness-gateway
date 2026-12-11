"""The synthetic corpus and the scorer (DESIGN.md T6, AP-14)."""

from __future__ import annotations

import json
import re
from collections import Counter
from pathlib import Path

import pytest

from eval.pii import build_corpus as bc
from eval.pii.freehand import load_freehand, parse_marked
from eval.pii.score import (
    T6,
    load_jsonl,
    make_text,
    offline_configs,
    score_docs,
    t6_verdict,
)
from pii import lexicon_de as lex
from pii.recognizers_de import iban_valid, steuer_id_valid, svnr_valid
from pii.types import ENTITY_TYPES, Entity

CORPUS = Path(bc.__file__).with_name("corpus.jsonl")
FREEHAND = Path(bc.__file__).with_name("freehand.txt")


@pytest.fixture(scope="module")
def docs():
    return load_jsonl(CORPUS)


def test_corpus_has_500_texts_in_five_genres(docs):
    assert len(docs) == 500
    assert Counter(d["genre"] for d in docs) == {g: 100 for g in bc.GENRES}
    assert len({d["id"] for d in docs}) == 500


def test_corpus_is_reproducible_from_the_generator(docs):
    rebuilt = bc.build_corpus(bc.DEFAULT_SEED, bc.DEFAULT_COUNT)
    assert rebuilt == docs
    assert bc.corpus_digest(rebuilt) == bc.corpus_digest(docs)


def test_annotations_are_exact_ordered_and_disjoint(docs):
    for d in docs:
        text, last_end = d["text"], 0
        for e in d["entities"]:
            assert e["type"] in ENTITY_TYPES
            assert last_end <= e["start"] < e["end"] <= len(text), (d["id"], e)
            surface = text[e["start"]:e["end"]]
            assert surface == surface.strip() and "\n" not in surface, (d["id"], surface)
            last_end = e["end"]


def test_every_type_is_well_represented(docs):
    counts = Counter(e["type"] for d in docs for e in d["entities"])
    assert set(counts) == set(ENTITY_TYPES)
    assert all(n >= 150 for n in counts.values()), counts
    lex_counts = Counter((e["type"], e["lex"]) for d in docs for e in d["entities"] if "lex" in e)
    for kind in ("PERSON", "ORT"):
        assert lex_counts[(kind, "known")] >= 300 and lex_counts[(kind, "unseen")] >= 100, lex_counts


def test_identifiers_are_synthetic_with_valid_check_digits(docs):
    for d in docs:
        for e in d["entities"]:
            surface = d["text"][e["start"]:e["end"]]
            compact = re.sub(r"[\s]", "", surface)
            if e["type"] == "IBAN":
                assert iban_valid(compact), surface
            elif e.get("subtype") == "steuer_id":
                assert steuer_id_valid(compact), surface
            elif e.get("subtype") == "svnr":
                assert svnr_valid(compact), surface
            elif e["type"] == "EMAIL":
                host = surface.split("@", 1)[1]
                assert host.endswith((".example", "example.com", "example.org", "example.net")), surface


def test_name_pools_do_not_overlap_the_gazetteers():
    assert not set(bc.UNSEEN_SURNAMES) & lex.SURNAMES
    assert not (set(bc.UNSEEN_FIRST_M) | set(bc.UNSEEN_FIRST_F)) & lex.FIRST_NAMES
    assert not set(bc.UNSEEN_TOWNS) & lex.CITIES


def test_known_only_mode_never_uses_unseen_names():
    docs = bc.build_corpus(1001, 50, known_only=True)
    assert all(e.get("lex") != "unseen" for d in docs for e in d["entities"])


def test_no_file_in_the_corpus_directory_lives_under_tmp():
    assert not str(CORPUS.resolve()).startswith(("/" + "tmp", "/private/" + "tmp"))


# --- freehand set ------------------------------------------------------------------------


def test_freehand_markup_parser():
    text, ents = parse_marked("Hallo [[PERSON|Anna Berg]], Tel. [[TELEFON|030 1234567]].")
    assert text == "Hallo Anna Berg, Tel. 030 1234567."
    assert [(text[e["start"]:e["end"]], e["type"]) for e in ents] == [("Anna Berg", "PERSON"), ("030 1234567", "TELEFON")]
    with pytest.raises(ValueError):
        parse_marked("[[NOPE|x]]")


def test_freehand_set_is_consistent():
    docs = load_freehand(FREEHAND)
    assert len(docs) >= 25
    for d in docs:
        for e in d["entities"]:
            assert d["text"][e["start"]:e["end"]]
    for d in docs:
        for e in d["entities"]:
            s = d["text"][e["start"]:e["end"]]
            if e["type"] == "IBAN":
                assert iban_valid(re.sub(r"\s", "", s)), s
            if e["type"] == "SONST" and re.fullmatch(r"[\d ]{11,14}", s):
                assert steuer_id_valid(re.sub(r"\D", "", s)), s
            if e["type"] == "SONST" and re.fullmatch(r"\d{2} ?\d{6} ?[A-Z] ?\d{3}", s):
                assert svnr_valid(re.sub(r"\s", "", s)), s


# --- scorer ------------------------------------------------------------------------------


def test_scorer_counts_hits_misses_and_false_positives():
    doc = {"id": "t", "genre": "brief", "text": "Anna Berg wohnt in Köln.", "entities": [
        {"start": 0, "end": 9, "type": "PERSON"}, {"start": 19, "end": 23, "type": "ORT"}]}
    preds = [Entity(0, 9, "PERSON", 0.9, "x"), Entity(10, 15, "ORG", 0.9, "x")]
    res = score_docs([doc], lambda text: preds)
    assert res["by_type"]["PERSON"]["recall"] == 1.0 and res["by_type"]["PERSON"]["precision"] == 1.0
    assert res["by_type"]["ORT"]["recall"] == 0.0
    assert res["by_type"]["ORG"]["precision"] == 0.0
    assert [m["type"] for m in res["misses"]] == ["ORT"]
    assert [f["type"] for f in res["false_positives"]] == ["ORG"]


def test_scorer_distinguishes_typed_match_from_coverage():
    doc = {"id": "t", "genre": "brief", "text": "Anna Berg", "entities": [{"start": 0, "end": 9, "type": "PERSON"}]}
    wrong_type = score_docs([doc], lambda text: [Entity(0, 9, "ORG", 0.9, "x")])
    assert wrong_type["by_type"]["PERSON"]["recall"] == 0.0 and wrong_type["by_type"]["PERSON"]["leak_recall"] == 1.0
    partial = score_docs([doc], lambda text: [Entity(0, 4, "PERSON", 0.9, "x")])
    assert partial["by_type"]["PERSON"]["recall"] == 0.0 and partial["by_type"]["PERSON"]["leak_recall"] == 0.0


def test_make_text_has_the_requested_length(docs):
    for size in (2000, 50000):
        assert len(make_text(docs, size)) == size


# --- T6 detection criteria (regression floors for the shipped offline detector) -----------


@pytest.fixture(scope="module")
def result(docs):
    detector = offline_configs()["patterns+rules+lexicon"]
    return score_docs(docs, lambda text: detector.analyze(text))


def test_structured_identifiers_meet_the_t6_threshold_on_the_corpus(result):
    verdict = t6_verdict(result)["structured"]
    assert verdict["threshold"] == T6["structured"] == 0.995
    assert verdict["pass_typed"] and verdict["pass_leak"], verdict


def test_name_recall_floors_do_not_regress(result):
    # Measured 0.913 on this corpus. The T6 threshold is 0.98 and is NOT met by the offline detector;
    # the gap is the reason for the neural backends (see docs/pii-erkennung.md). This guards against regressions only.
    names = result["by_group"]["names"]
    assert names["recall"] >= 0.90 and names["precision"] >= 0.93
    assert result["by_lex"]["PERSON:known"]["recall"] >= 0.99
    assert result["by_group"]["all"]["recall"] >= 0.95


def test_freehand_floor_does_not_regress():
    freehand = load_freehand(FREEHAND)
    detector = offline_configs()["patterns+rules+lexicon"]
    res = score_docs(freehand, lambda text: detector.analyze(text))
    assert res["by_group"]["all"]["recall"] >= 0.85
    assert res["by_group"]["all"]["precision"] >= 0.95


def test_learned_baseline_smoke():
    pytest.importorskip("sklearn")
    from eval.pii.learned_ner import LearnedNer

    model = LearnedNer().train(bc.build_corpus(5, 100, known_only=True))
    text = "Sehr geehrter Herr Hollbach, die Brandt Bau GmbH aus Wildeshausen meldet sich."
    kinds = {(e.type, text[e.start:e.end]) for e in model.predict(text)}
    assert ("PERSON", "Hollbach") in kinds
    assert any(t == "ORG" for t, _ in kinds)


def test_corpus_file_is_valid_jsonl_with_sorted_keys():
    first = CORPUS.read_text(encoding="utf-8").splitlines()[0]
    assert list(json.loads(first)) == sorted(json.loads(first))
