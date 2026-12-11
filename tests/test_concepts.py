"""AP-08: concept extraction and novelty check (DESIGN.md (c)), no model, no network.

Acceptance of the work package, as tests:

* recall of norm citations and file number forms on the synthetic set ``tests/data/concepts_de_en.jsonl``
  is at least 0.98;
* run time under 15 ms (p95) for 8 000 tokens of context;
* no model call on the standard path (nothing in the two modules can open a connection);
* "no new concept" ends the stage without retrieval.
"""

from __future__ import annotations

import ast
import json
import random
import socket
import statistics
import time
from pathlib import Path

import pytest
import yaml

from gateway.config import parse_policy_text
from gateway.optout import InjectOutcome, applied_header, process_request
from gateway.stages.inject.concepts import (
    ConceptConfig,
    ConceptExtractor,
    IdfTable,
    MemoryTitleIndex,
    TitleEntry,
    extract_patterns,
    stem,
)
from gateway.stages.inject.novelty import (
    InjectStage,
    NoveltyChecker,
    last_user_index,
    message_text,
    strip_reference_block,
)

REPO_ROOT = Path(__file__).resolve().parent.parent
DATA = REPO_ROOT / "tests" / "data" / "concepts_de_en.jsonl"
OFFEN = ("lokal-offen",)

ENTRIES = (
    TitleEntry("Produkthaftung", "wiki-lokal", "lokal-offen", aliases=("Produzentenhaftung",)),
    TitleEntry("Kolibri-Rechenmaschine", "wiki-lokal", "lokal-offen", aliases=("Kolibri Rechner",)),
    TitleEntry("Zahnrad", "wiki-lokal", "lokal-offen"),
    TitleEntry("Beweislastumkehr", "gesetze-lokal", "lokal-offen"),
    TitleEntry("Äquivalenz von Masse und Energie", "wiki-lokal", "lokal-offen", aliases=("E=mc²",)),
    TitleEntry("fetch_all_rows", "wiki-lokal", "lokal-offen"),
    TitleEntry("Kommentierung zum Prüfgesetz", "licensed-stub", "lokal-lizenziert", aliases=("Prüfgesetz Kommentar",)),
    # words of instructions: must never become a concept on their own
    TitleEntry("Tabelle", "wiki-lokal", "lokal-offen"),
    TitleEntry("Liste", "wiki-lokal", "lokal-offen"),
    TitleEntry("Funktion", "wiki-lokal", "lokal-offen"),
    TitleEntry("JSON", "wiki-lokal", "lokal-offen"),
    TitleEntry("Code", "wiki-lokal", "lokal-offen"),
    TitleEntry("Recht", "wiki-lokal", "lokal-offen"),
    TitleEntry("Zusammenfassung", "wiki-lokal", "lokal-offen"),
)
DOC_FREQUENCIES = {
    "produkthaftung": 30, "beweislast": 50, "kolibri": 3, "rechenmaschine": 4, "zahnrad": 40, "verschulden": 120,
    "prüfmaschine": 8, "prüfläufe": 6, "tabelle": 6000, "recht": 5000, "funktion": 4000, "haftung": 900,
    "schaden": 1500, "kurbel": 12, "der": 9990, "und": 9995,
}
N_DOCS = 10_000


@pytest.fixture
def index() -> MemoryTitleIndex:
    return MemoryTitleIndex(ENTRIES)


@pytest.fixture
def idf() -> IdfTable:
    return IdfTable.from_document_frequencies(DOC_FREQUENCIES, N_DOCS)


@pytest.fixture
def extractor(index, idf) -> ConceptExtractor:
    return ConceptExtractor(title_index=index, idf=idf)


@pytest.fixture
def checker(extractor) -> NoveltyChecker:
    return NoveltyChecker(extractor)


def keys(concepts) -> list[str]:
    return [c.key for c in concepts]


def msg(role: str, content) -> dict:
    return {"role": role, "content": content}


# =============================================================== the labelled set


def load_rows() -> list[dict]:
    return [json.loads(line) for line in DATA.read_text(encoding="utf-8").splitlines() if line.strip()]


def test_the_set_is_synthetic_German_and_English_and_big_enough():
    rows = load_rows()
    assert len(rows) >= 400
    assert len({r["id"] for r in rows}) == len(rows)
    assert {r["lang"] for r in rows} == {"de", "en"}
    groups = {r["group"] for r in rows}
    assert {"norm", "az", "ecli", "mixed", "hard", "none"} <= groups
    assert sum(1 for r in rows if r["group"] == "none") >= 70  # "kein Konzept": code, arithmetic, formatting


def score(rows: list[dict], kinds: tuple[str, ...]) -> tuple[int, int, int]:
    extractor = ConceptExtractor()
    tp = fn = fp = 0
    for row in rows:
        gold = {k for k in row["gold"] if k.startswith(kinds)}
        got = {c.key for c in extractor.extract(row["text"]) if c.key.startswith(kinds)}
        tp += len(gold & got)
        fn += len(gold - got)
        fp += len(got - gold)
    return tp, fn, fp


def test_recall_of_norm_citations_and_file_numbers_is_at_least_098():
    rows = [r for r in load_rows() if r["group"] != "none"]
    tp, fn, _ = score(rows, ("norm:", "az:", "ecli:"))
    assert tp + fn > 350
    assert tp / (tp + fn) >= 0.98


@pytest.mark.parametrize("kinds", [("norm:",), ("az:",), ("ecli:",)])
def test_recall_holds_for_each_kind_on_its_own(kinds):
    rows = [r for r in load_rows() if r["group"] != "none"]
    tp, fn, _ = score(rows, kinds)
    assert tp >= 10
    assert tp / (tp + fn) >= 0.98


def test_precision_on_the_set_is_high_too():
    rows = load_rows()  # includes the "no concept" rows, which must not produce citations
    tp, _, fp = score(rows, ("norm:", "az:", "ecli:"))
    assert tp / (tp + fp) >= 0.97


def test_code_arithmetic_and_formatting_give_no_concept(idf):
    plain = ConceptExtractor()
    # an index with generic words ("Tabelle", "Liste", "Funktion", "JSON", "Code" ...) but no entry for a code identifier
    extractor = ConceptExtractor(title_index=MemoryTitleIndex([e for e in ENTRIES if e.title != "fetch_all_rows"]), idf=idf)
    for row in (r for r in load_rows() if r["group"] == "none"):
        assert plain.extract(row["text"]) == (), row["text"]
        # even with an index that contains generic words ("Tabelle", "Liste", "Funktion", "JSON", "Code" ...)
        assert extractor.extract(row["text"], allowed_classes=OFFEN) == (), row["text"]


# =============================================================== pattern extractor


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("Nach § 823 Abs. 1 BGB haftet er.", ["norm:bgb:§823"]),
        ("§ 823 Abs. 1 i.V.m. § 31 BGB", ["norm:bgb:§823", "norm:bgb:§31"]),  # statute inherited along the chain
        ("§§ 305–310 BGB", ["norm:bgb:§305", "norm:bgb:§310"]),
        ("§§ 823, 826 BGB", ["norm:bgb:§823", "norm:bgb:§826"]),
        ("Art. 6 Abs. 1 lit. f DSGVO", ["norm:dsgvo:art6"]),
        ("Art. 6(1)(f) GDPR", ["norm:dsgvo:art6"]),
        ("BGB § 823 und SGB V § 31", ["norm:bgb:§823", "norm:sgb5:§31"]),  # statute in front of the number
        ("§ 31 SGB V", ["norm:sgb5:§31"]),
        ("§ 25a AufenthG", ["norm:aufenthg:§25a"]),
        ("Art. 12 I GG", ["norm:gg:art12"]),
        ("§ 5 Abs. 2", ["norm:?:§5"]),
        ("Art. 3 Abs. 1 des Grundgesetzes", ["norm:gg:art3"]),
        ("§ 823 des Bürgerlichen Gesetzbuches", ["norm:bgb:§823"]),
        ("Article 17 GDPR", ["norm:dsgvo:art17"]),
        ("VI ZR 123/20", ["az:vizr123/20"]),
        ("VI ZR 123/2020", ["az:vizr123/20"]),  # four-digit year folds to two digits
        ("B 1 KR 12/19 R", ["az:b1kr12/19r"]),
        ("6 C 12.20", ["az:6c12.20"]),
        ("I-5 U 123/20", ["az:i-5u123/20"]),
        ("KZR 47/14", ["az:kzr47/14"]),
        ("EuGH, Rs. C-311/18 P", ["az:c-311/18"]),
        ("ECLI:EU:C:2020:559.", ["ecli:eu:c:2020:559"]),
        ("CVE-2024-12345 und DIN EN ISO 9001", ["std:cve-2024-12345", "std:dineniso9001"]),
        ("Nach dem BGB und dem StGB", ["law:bgb", "law:stgb"]),
        ("SGB V und SGB 2", ["law:sgb5", "law:sgb2"]),
    ],
)
def test_pattern_keys(text, expected):
    got, _ = extract_patterns(text)
    assert [c.key for c in got] == expected


def test_a_citation_is_not_also_reported_as_a_bare_statute_or_file_number():
    got, spans = extract_patterns("§ 823 BGB, BGH VI ZR 123/20, ECLI:DE:BGH:2019:140519UVIZR123.18.0")
    assert [c.kind for c in got] == ["ecli", "norm", "az"]
    assert len(spans) == 3


@pytest.mark.parametrize(
    "text",
    [
        "Was ist 17 * 23?", "Rezept: 3 EL 1/2 Tasse Mehl", "Preis: 10 EUR 5/2020", "Seite 3 von 20", "Art und Weise",
        "Das Verfahren dauert 5 Tage 3/4 Stunden.", "Kap. 5, Abs. 3 der Anleitung",
    ],
)
def test_no_pattern_in_everyday_numbers(text):
    assert [c for c in extract_patterns(text)[0] if c.kind in ("norm", "az", "ecli")] == []


def test_weak_kinds_are_found_as_candidates_only():
    got, _ = extract_patterns("rufe fetch_all_rows() und getUserById auf; E = m * c^2")
    assert {c.kind for c in got} == {"identifier", "formula"}
    plain = ConceptExtractor()
    assert plain.extract("rufe fetch_all_rows() und getUserById auf; E = m * c^2") == ()


# =============================================================== title and phrase extractors


def test_title_match_longest_first_with_alias_and_inflection(extractor):
    got = extractor.extract("Erkläre mir die Produzentenhaftung und die Kolibri Rechenmaschine.", allowed_classes=OFFEN)
    titles = {c.label for c in got if c.kind == "title"}
    assert titles == {"Produkthaftung", "Kolibri-Rechenmaschine"}
    assert extractor.extract("Zahnräder!", allowed_classes=OFFEN)[0].label == "Zahnrad"


def test_titles_of_other_classes_are_invisible(extractor):
    text = "Was steht in der Kommentierung zum Prüfgesetz?"
    assert [c for c in extractor.extract(text, allowed_classes=OFFEN) if c.kind == "title"] == []
    assert [c.label for c in extractor.extract(text, allowed_classes=("lokal-offen", "lokal-lizenziert")) if c.kind == "title"] == [
        "Kommentierung zum Prüfgesetz"
    ]
    assert extractor.extract(text, allowed_classes=()) == ()  # no class, no title look-up at all


def test_generic_and_common_single_words_are_never_titles(extractor):
    text = "Mach daraus eine Tabelle, eine Liste und eine Funktion als JSON; das Recht ist dabei egal. Zusammenfassung bitte."
    assert extractor.extract(text, allowed_classes=OFFEN) == ()


def test_weak_candidate_is_confirmed_by_a_title_or_alias(extractor):
    got = extractor.extract("Wie geht fetch_all_rows() schneller, und was bedeutet E=mc²?", allowed_classes=OFFEN)
    assert {c.label for c in got} == {"fetch_all_rows", "Äquivalenz von Masse und Energie"}
    assert all(c.kind == "title" for c in got)


def test_code_blocks_are_not_scanned_for_titles_or_phrases(extractor):
    text = "Bitte prüfen:\n```\nZahnrad Produkthaftung Kolibri\n```\nDanke."
    assert extractor.extract(text, allowed_classes=OFFEN) == ()
    assert extractor.extract("Zahnrad", allowed_classes=OFFEN) != ()


def test_a_title_inside_a_citation_does_not_double_count(index):
    only_titles = MemoryTitleIndex([TitleEntry("BGB 823", "gesetze-lokal", "lokal-offen")])
    got = ConceptExtractor(title_index=only_titles).extract("Siehe BGB § 823.", allowed_classes=OFFEN)
    assert keys(got) == ["norm:bgb:§823"]  # the citation covers "BGB § 823"; the title entry adds nothing


def test_key_phrases_use_idf_and_skip_stop_and_generic_words(idf):
    ex = ConceptExtractor(idf=idf)
    got = ex.extract("Gib mir bitte eine Tabelle zum Verschulden bei der Prüfmaschine und den Prüfläufen.")
    assert {c.surface for c in got} == {"Verschulden", "Prüfmaschine", "Prüfläufen"}  # stop words and "Tabelle" are gone
    assert {c.key for c in got} == {"phrase:" + stem(w) for w in ("Verschulden", "Prüfmaschine", "Prüfläufen")}
    # adjacent informative words form one phrase; punctuation breaks it
    got = ex.extract("Kolibri Rechenmaschine. Zahnrad, Kurbel")
    assert {c.surface for c in got} == {"Kolibri Rechenmaschine", "Zahnrad", "Kurbel"}


def test_without_idf_there_are_no_key_phrases_and_the_best_phrases_win_with_it(idf):
    assert ConceptExtractor().extract("Kolibri Rechenmaschine Zahnrad") == ()
    ex = ConceptExtractor(idf=idf, config=ConceptConfig(max_phrases=1))
    assert [c.surface for c in ex.extract("Zahnrad. Kolibri Rechenmaschine.")] == ["Kolibri Rechenmaschine"]


def test_title_words_are_not_repeated_as_phrases(extractor):
    got = extractor.extract("Die Kolibri Rechenmaschine hat ein Zahnrad und eine Kurbel.", allowed_classes=OFFEN)
    assert [c.kind for c in got].count("title") == 2
    assert {c.surface for c in got if c.kind == "phrase"} == {"Kurbel"}


def test_strongest_kinds_come_first_and_the_fan_out_is_limited(idf):
    ex = ConceptExtractor(idf=idf, config=ConceptConfig(max_concepts=2))
    got = ex.extract("Kolibri Zahnrad Kurbel und § 823 BGB, VI ZR 123/20")
    assert [c.kind for c in got] == ["az", "norm"]


def test_title_index_from_file(tmp_path):
    path = tmp_path / "titles.jsonl"
    path.write_text(
        json.dumps({"title": "Zahnrad", "source": "wiki-lokal", "class": "lokal-offen", "aliases": ["Getrieberad"]}) + "\n\n",
        encoding="utf-8",
    )
    index = MemoryTitleIndex.from_jsonl(path)
    assert len(index) == 1
    assert ConceptExtractor(title_index=index).extract("ein Getrieberad", allowed_classes=OFFEN)[0].label == "Zahnrad"
    path.write_text("{not json}\n", encoding="utf-8")
    with pytest.raises(ValueError, match="unusable title entry"):
        MemoryTitleIndex.from_jsonl(path)


# =============================================================== novelty


def assess(checker, messages, ledger=()):
    return checker.assess(messages, allowed_classes=OFFEN, ledger_keys=ledger)


def test_a_new_norm_is_new_and_a_known_norm_is_not(checker):
    res = assess(checker, [msg("user", "Was regelt § 823 BGB?")])
    assert res.reason == "new" and keys(res.new) == ["norm:bgb:§823"] and res.proceed
    res = assess(checker, [msg("user", "Was regelt § 823 BGB?"), msg("assistant", "Das ist die Deliktshaftung."), msg("user", "Und § 823 Abs. 1 BGB genauer?")])
    assert res.reason == "no-new" and res.new == () and not res.proceed and res.in_context == 1


def test_known_from_the_ledger(checker):
    res = assess(checker, [msg("user", "Was regelt § 823 BGB?")], ledger=["norm:bgb:§823"])
    assert res.reason == "no-new" and res.in_ledger == 1 and res.in_context == 0


def test_only_the_unseen_concepts_stay(checker):
    res = assess(
        checker,
        [msg("user", "Zu § 823 BGB und Produkthaftung bitte."), msg("assistant", "ok"), msg("user", "Jetzt § 823 BGB, § 826 BGB und die Produkthaftung, außerdem das Zahnrad.")],
    )
    assert sorted(keys(res.new)) == ["norm:bgb:§826", "title:zahnrad"]
    assert res.in_context == 2 and len(res.candidates) == 4


def test_no_candidates_and_no_user_turn(checker):
    assert assess(checker, [msg("user", "Mach daraus eine Tabelle.")]).reason == "no-candidates"
    assert assess(checker, [msg("system", "Du bist hilfreich.")]).reason == "no-user-turn"
    assert assess(checker, []).reason == "no-user-turn"


def test_unknown_statute_counts_as_known_one_way_only(checker):
    ctx = [msg("user", "Siehe § 823 BGB."), msg("assistant", "ja")]
    assert assess(checker, ctx + [msg("user", "Und nun § 823 Abs. 2?")]).reason == "no-new"
    ctx = [msg("user", "Siehe § 823."), msg("assistant", "ja")]
    res = assess(checker, ctx + [msg("user", "Und nun § 823 BGB?")])
    assert keys(res.new) == ["norm:bgb:§823"]  # when in doubt: inject


def test_statute_mentioned_in_a_citation_counts_for_the_bare_statute(checker):
    ctx = [msg("user", "Siehe § 823 BGB."), msg("assistant", "ja")]
    assert assess(checker, ctx + [msg("user", "Was sagt das BGB sonst?")]).reason == "no-new"


def test_title_and_phrase_are_found_in_inflected_and_hyphenated_form(checker):
    ctx = [msg("user", "Die Kolibri-Rechenmaschinen sind erfunden."), msg("assistant", "ja")]
    assert assess(checker, ctx + [msg("user", "Erkläre die Kolibri Rechenmaschine.")]).reason == "no-new"
    ctx = [msg("user", "Zur Beweislastumkehr, bitte."), msg("assistant", "ja")]
    assert assess(checker, ctx + [msg("user", "Wie funktioniert die Beweislastumkehr?")]).reason == "no-new"


def test_multiword_phrase_needs_adjacent_words(checker):
    far = [msg("user", "Eine Kolibri fliegt. Eine Rechenmaschine rechnet."), msg("assistant", "ja")]
    res = assess(checker, far + [msg("user", "Wie arbeitet die Kolibri Rechenmaschine?")])
    assert keys(res.new) == ["title:kolibri rechenmaschin"]


def test_tool_loop_verdict_does_not_change_with_later_messages(checker):
    turn = msg("user", "Was regelt § 823 BGB zur Produkthaftung?")
    base = [msg("system", "sys"), turn]
    first = assess(checker, base)
    loop = base + [
        {"role": "assistant", "content": None, "tool_calls": [{"id": "1", "function": {"name": "f", "arguments": '{"q": "§ 823 BGB Produkthaftung"}'}}]},
        msg("tool", "§ 823 BGB regelt die Produkthaftung."),
    ]
    again = assess(checker, loop)
    assert keys(first.new) == keys(again.new) != []


def test_last_user_turn_is_not_necessarily_the_last_message():
    messages = [msg("user", "a"), msg("assistant", "b"), msg("user", "c"), msg("tool", "d"), msg("assistant", "e")]
    assert last_user_index(messages) == 2
    assert last_user_index([msg("assistant", "x")]) is None


def test_own_block_in_the_last_turn_is_ignored_but_counts_in_earlier_turns(checker):
    block = "[Referenzwissen, automatisch beigefügt; kann irrelevant sein]\n⟨Quelle: gesetze-lokal · BGB § 823⟩ Wer...\n[Ende Referenzwissen]\n\n"
    res = assess(checker, [msg("user", block + "Wie geht das Rezept?")])
    assert res.reason == "no-candidates"
    earlier = [msg("user", block + "Erste Frage"), msg("assistant", "ok")]
    assert assess(checker, earlier + [msg("user", "Und § 823 BGB?")]).reason == "no-new"
    assert strip_reference_block("a [Referenzwissen, automatisch beigefügt x\ny [Ende Referenzwissen]\nb") == "a b"


def test_content_parts_and_tool_call_arguments_are_read():
    parts = {"role": "user", "content": [{"type": "text", "text": "§ 823 BGB"}, {"type": "image_url", "image_url": {"url": "x"}}, {"type": "text", "text": "und mehr"}]}
    assert message_text(parts) == "§ 823 BGB\nund mehr"
    call = {"role": "assistant", "content": None, "tool_calls": [{"function": {"name": "n", "arguments": "{\"q\": \"Art. 5 GG\"}"}}]}
    assert "Art. 5 GG" in message_text(call)
    assert message_text({"role": "user"}) == "" and message_text({"role": "user", "content": 5}) == ""


def test_garbled_messages_do_not_break_the_check(checker):
    res = assess(checker, ["not a message", None, 7, msg("user", "§ 823 BGB")])
    assert keys(res.new) == ["norm:bgb:§823"]


def test_results_and_logs_carry_no_text(checker):
    res = assess(checker, [msg("user", "Geheimer Fall: § 823 BGB, VI ZR 123/20 und die Produkthaftung.")])
    fields = res.log_fields()
    blob = json.dumps(fields)
    assert "823" not in blob and "Geheimer" not in blob and "Produkthaftung" not in blob
    assert fields["concepts_new"] == 3 and fields["new_kinds"] == {"az": 1, "norm": 1, "title": 1}


def test_digest_cache_is_bounded_and_reused():
    ck = NoveltyChecker(ConceptExtractor(), cache_size=2)
    for i in range(5):
        ck.assess([msg("user", f"frage {i}"), msg("assistant", "x"), msg("user", "§ 1 BGB")])
    assert len(ck._cache) <= 2
    ck.clear_cache()
    assert len(ck._cache) == 0


# =============================================================== the stage and its wiring

POLICY = parse_policy_text(
    yaml.safe_dump(
        {
            "version": 1,
            "clients": {
                "wiki": {"sensitivity": "intern", "stages": {"inject": True}, "inject": {"sources": ["lokal-offen"]}},
                "lizenz": {
                    "sensitivity": "restricted",
                    "stages": {"inject": True},
                    "inject": {"sources": ["lokal-offen", "lokal-lizenziert"]},
                },
                "plain": {"sensitivity": "intern"},
            },
        }
    )
)


def chat(*messages) -> bytes:
    return json.dumps({"model": "local-main", "messages": list(messages), "stream": True}).encode()


def resolve(client: str, body: bytes, **headers):
    hdr = {"X-Inference-Client-Id": client, **{k.replace("_", "-"): v for k, v in headers.items()}}
    return process_request(POLICY, headers=hdr, body=body)


def test_no_new_concept_ends_the_stage_without_retrieval(checker):
    stage = InjectStage(checker)
    body = chat(msg("user", "Mach daraus eine Tabelle."))
    resolution, upstream = resolve("wiki", body)
    decision = stage.evaluate(resolution, upstream)
    assert decision.active and decision.retrieve is False and decision.new == ()
    assert decision.reason == "no-candidates"
    assert decision.outcome() == InjectOutcome(blocks=0)
    assert applied_header(resolution, inject=decision.outcome()) == "route=pinned; protocol=off; inject=0; toolguard=armed"


def test_a_new_concept_leaves_the_stage_open_for_retrieval(checker):
    stage = InjectStage(checker)
    resolution, upstream = resolve("wiki", chat(msg("user", "Was regelt § 823 BGB?")))
    decision = stage.evaluate(resolution, upstream)
    assert decision.retrieve is True and keys(decision.new) == ["norm:bgb:§823"]
    assert decision.outcome() is None  # the retrieval stages fill it in
    assert applied_header(resolution, inject=decision.outcome()).endswith("inject=on; toolguard=armed")
    assert decision.classes == ("lokal-offen",)


def test_stage_off_and_bypass_do_nothing(checker):
    stage = InjectStage(checker)
    body = chat(msg("user", "Was regelt § 823 BGB?"))
    resolution, upstream = resolve("plain", body)
    off = stage.evaluate(resolution, upstream)
    assert (off.reason, off.active, off.retrieve, off.outcome(), off.new) == ("stage-off", False, False, None, ())
    resolution, upstream = resolve("wiki", body, X_Gateway_Bypass="all")
    assert stage.evaluate(resolution, upstream).reason == "bypass"
    resolution, upstream = resolve("wiki", body, X_Gateway_Disable="inject")
    assert stage.evaluate(resolution, upstream).reason == "stage-off"
    assert applied_header(resolution, inject=None).count("inject=off") == 1


def test_bodies_without_messages_have_nothing_to_inject(checker):
    stage = InjectStage(checker)
    resolution, _ = resolve("wiki", chat(msg("user", "x")))
    for body in (b"[]", b"not json", b'{"messages": "x"}', b'{"model": "m"}', b"\xff\xfe"):
        decision = stage.evaluate(resolution, body)
        assert decision.reason == "no-messages" and decision.retrieve is False
    assert stage.evaluate(resolution, {"messages": [msg("user", "§ 1 BGB")]}).retrieve is True  # a parsed body works too


def test_rights_of_the_policy_decide_which_titles_are_visible(checker):
    stage = InjectStage(checker)
    text = chat(msg("user", "Was steht in der Kommentierung zum Prüfgesetz?"))
    resolution, upstream = resolve("wiki", text)
    assert stage.evaluate(resolution, upstream).reason == "no-candidates"
    resolution, upstream = resolve("lizenz", text)
    decision = stage.evaluate(resolution, upstream)
    assert [c.source_class for c in decision.new] == ["lokal-lizenziert"]
    assert decision.classes == ("lokal-offen", "lokal-lizenziert")


def test_ledger_keys_come_from_the_caller(checker):
    stage = InjectStage(checker)
    resolution, upstream = resolve("wiki", chat(msg("user", "Was regelt § 823 BGB?")))
    decision = stage.evaluate(resolution, upstream, ledger_keys=["norm:bgb:§823"])
    assert decision.reason == "no-new" and decision.outcome() == InjectOutcome(blocks=0)


def test_decision_log_fields_have_counts_only(checker):
    stage = InjectStage(checker)
    resolution, upstream = resolve("wiki", chat(msg("user", "Zu VI ZR 123/20: § 823 BGB?")))
    fields = stage.evaluate(resolution, upstream).log_fields()
    assert fields["inject_stage"] == "new" and fields["concepts_new"] == 2
    assert "823" not in json.dumps(fields)


# =============================================================== no model call, no network, no limits


def test_the_stage_cannot_open_a_connection(monkeypatch, checker):
    def refuse(*args, **kwargs):
        raise AssertionError("the concept stage must not open a socket")

    monkeypatch.setattr(socket, "socket", refuse)
    monkeypatch.setattr(socket, "create_connection", refuse)
    resolution, upstream = resolve("wiki", chat(msg("user", "Zur Produkthaftung: § 823 BGB, VI ZR 123/20")))
    assert InjectStage(checker).evaluate(resolution, upstream).retrieve is True


@pytest.mark.parametrize("module", ["concepts.py", "novelty.py"])
def test_modules_import_no_network_or_model_client(module):
    tree = ast.parse((REPO_ROOT / "gateway" / "stages" / "inject" / module).read_text(encoding="utf-8"))
    imported = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            imported |= {a.name.split(".")[0] for a in node.names}
        elif isinstance(node, ast.ImportFrom) and node.module:
            imported.add(node.module.split(".")[0])
            if node.module == "gateway.stages.inject.retrieve":
                assert {a.name for a in node.names} <= {"allowed_classes"}  # the rights function, not the client
    assert not imported & {"socket", "ssl", "http", "httpx", "httpcore", "urllib", "requests", "aiohttp", "anyio", "asyncio", "openai", "anthropic"}


@pytest.mark.parametrize("module", ["concepts.py", "novelty.py"])
def test_modules_have_no_limits_or_scratch_paths(module):
    text = (REPO_ROOT / "gateway" / "stages" / "inject" / module).read_text(encoding="utf-8")
    for word in ("max_tokens", "read_timeout", "client_timeout", "request_timeout", "timeout"):
        assert word not in text
    assert "/" + "tmp" not in text


# =============================================================== run time

_VOCAB_RNG = random.Random(20261211)
_VOCAB = [
    "".join(_VOCAB_RNG.choice("abcdefghilmnoprstuwäöü") for _ in range(_VOCAB_RNG.randint(3, 12))) for _ in range(30_000)
]


def paragraph(rng: random.Random, words: int) -> str:
    out, count = [], 0
    while count < words:
        n = rng.randint(6, 18)
        sentence = " ".join(rng.choice(_VOCAB) for _ in range(n))
        if rng.random() < 0.1:
            sentence += f" gemäß § {rng.randint(1, 900)} Abs. 1 BGB"
        out.append(sentence + rng.choice([".", ";", ",", "."]))
        count += n
    return " ".join(out)


def p95(values: list[float]) -> float:
    ordered = sorted(values)
    return ordered[max(0, int(len(ordered) * 0.95) - 1)]


def test_runtime_under_15_ms_p95_for_8000_tokens_of_context():
    rng = random.Random(7)
    entries = [TitleEntry(" ".join(rng.choice(_VOCAB) for _ in range(rng.randint(1, 3))), "wiki", "lokal-offen") for _ in range(20_000)]
    df = {w: rng.randint(1, 5000) for w in _VOCAB}
    extractor = ConceptExtractor(title_index=MemoryTitleIndex(entries), idf=IdfTable.from_document_frequencies(df, 100_000))
    checker = NoveltyChecker(extractor)
    cold: list[float] = []
    warm: list[float] = []
    for _ in range(60):
        # about 8 000 tokens: 6 000 words of earlier messages, a 200 word last turn with a norm and a title
        context = [
            msg("system", paragraph(rng, 300)),
            msg("user", paragraph(rng, 1500)),
            msg("assistant", paragraph(rng, 1500)),
            msg("user", paragraph(rng, 1500)),
            msg("assistant", paragraph(rng, 1200)),
        ]
        messages = [*context, msg("user", paragraph(rng, 200) + " Was sagt § 823 BGB zur " + _VOCAB[rng.randrange(1000)] + "?")]
        checker.clear_cache()
        started = time.perf_counter()
        result = checker.assess(messages, allowed_classes=OFFEN)
        cold.append((time.perf_counter() - started) * 1000)
        assert result.reason == "new"
        started = time.perf_counter()  # a tool-loop step: the same earlier messages again
        checker.assess(messages, allowed_classes=OFFEN)
        warm.append((time.perf_counter() - started) * 1000)
    assert p95(cold) < 15.0, f"cold p95 {p95(cold):.1f} ms (median {statistics.median(cold):.1f})"
    assert p95(warm) < p95(cold)
