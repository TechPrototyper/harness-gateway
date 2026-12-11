"""AP-15: the pseudonym table. Consistency over turns, variants, ambiguity, state loss and state failure (T6)."""

from __future__ import annotations

import os

import pytest

from gateway.stages.pseudo.mapping import Table, derive_form, name_words
from gateway.stages.pseudo.surrogates import Forbidden, SurrogateFactory
from gateway.state import StateCrypto, StateError, StateStore
from tests.pseudo_support import RegexPii, chat, contents, resolution, stage_for

PERSONS = r"(?:(?:Maria|Peter|Anna) )?(?:Schneider|Mertens|Hofmeister)(?:s|n)?|SCHNEIDER"


@pytest.fixture
async def store(tmp_path):
    opened = await StateStore.open(tmp_path / "state" / "state.sqlite3", StateCrypto(os.urandom(32)))
    yield opened
    await opened.close()


def person_pii() -> RegexPii:
    return RegexPii({"PERSON": PERSONS})


async def mask(stage, text: str, *, session: str = "s-1", history: tuple[tuple[str, str], ...] = ()) -> str:
    prepared = await stage.prepare(chat(*history, ("user", text)), resolution(session=session))
    return contents(prepared.body)[-1]


async def test_the_same_entity_gets_the_same_replacement_over_twenty_turns(store):
    stage = stage_for(person_pii(), store=store)
    history: list[tuple[str, str]] = []
    pairs: set[tuple[str, str]] = set()
    for turn in range(20):
        text = f"Turn {turn}: Maria Schneider und Peter Mertens besprechen Punkt {turn}."
        prepared = await stage.prepare(chat(*history, ("user", text)), resolution(session="long"))
        by_canonical = {e.canonical: e.surrogate for e in prepared.table.entries}
        pairs.add((by_canonical["Maria Schneider"], by_canonical["Peter Mertens"]))
        masked = " ".join(contents(prepared.body))
        assert "Schneider" not in masked and "Mertens" not in masked
        assert by_canonical["Maria Schneider"] in contents(prepared.body)[-1]
        history += [("user", text), ("assistant", f"Antwort {turn} zu Maria Schneider.")]
    assert len(pairs) == 1  # one replacement pair in all 20 turns (the state carries it)


async def test_the_whole_history_is_masked_again_on_every_call(store):
    stage = stage_for(person_pii(), store=store)
    history = (("user", "Maria Schneider ruft an."), ("assistant", "Soll ich Maria Schneider zurückrufen?"))
    prepared = await stage.prepare(chat(*history, ("user", "Ja, bitte Maria Schneider anrufen.")), resolution(session="h"))
    (entry,) = prepared.table.entries
    out = contents(prepared.body)
    assert all("Schneider" not in text and entry.surrogate in text for text in out)


async def test_variants_of_one_name_share_one_entity():
    stage = stage_for(person_pii())
    masked = await mask(stage, "Maria Schneider schrieb. Frau Schneider schrieb wieder, Schneiders Brief liegt bei. SCHNEIDER!")
    prepared = await stage.prepare(chat(("user", "Maria Schneider schrieb. Frau Schneider schrieb wieder, Schneiders Brief liegt bei. SCHNEIDER!")), resolution(session="v"))
    (entry,) = prepared.table.entries
    assert entry.type == "PERSON" and entry.canonical == "Maria Schneider"
    last = entry.surrogate.split()[1]
    text = contents(prepared.body)[0]
    assert f"Frau {last} " in text            # a lone surname maps to the surname replacement
    assert f"{last}s Brief" in text           # inflection is carried over
    assert last.upper() + "!" in text         # letter case too
    assert "Schneider" not in text and "SCHNEIDER" not in text
    assert masked  # sanity: the first call also masked


async def test_a_lone_surname_with_two_candidates_becomes_an_entity_of_its_own():
    stage = stage_for(person_pii())
    prepared = await stage.prepare(chat(("user", "Maria Schneider und Peter Schneider sind da. Schneider sagt nichts.")), resolution(session="amb"))
    types = [(e.type, e.canonical) for e in prepared.table.entries]
    assert types == [("PERSON", "Maria Schneider"), ("PERSON", "Peter Schneider"), ("PERSON", "Schneider")]
    surrogates = [e.surrogate for e in prepared.table.entries]
    assert len({s.casefold() for s in surrogates}) == 3


async def test_a_lost_table_changes_the_names_but_not_the_answer(store):
    stage = stage_for(person_pii(), store=store)
    text = "Maria Schneider verlangt eine Antwort."
    first = await mask(stage, text, session="loss")
    assert await store.forget_session("x:loss") is False  # session keys are namespaced by client: this is not it
    assert await store.forget_session("cloudy:loss") is True
    second = await mask(stage, text, session="loss")
    assert first != second  # new table, new replacement names
    prepared = await stage.prepare(chat(("user", text)), resolution(session="loss"))
    assert prepared.index.apply(contents(prepared.body)[0], prepared.unmask_stats) == text  # but the round trip is exact


async def test_a_session_without_state_still_round_trips():
    stage = stage_for(person_pii(), store=None)
    text = "Peter Mertens und Anna Hofmeister."
    prepared = await stage.prepare(chat(("user", text)), resolution(session="nostate"))
    assert prepared.stats.degraded is True
    assert prepared.index.apply(contents(prepared.body)[0], prepared.unmask_stats) == text


class BrokenStore:
    """A store whose every call fails: the table must fall back to memory, the request must go on."""

    async def pseudonym_list(self, session):
        raise StateError("boom")

    async def pseudonym_put(self, *a, **k):
        raise StateError("boom")

    async def pseudonym_add_variants(self, *a, **k):
        raise StateError("boom")

    async def pseudonym_touch(self, *a, **k):
        raise StateError("boom")


async def test_a_failing_store_degrades_to_memory_and_never_fails_the_request():
    stage = stage_for(person_pii(), store=BrokenStore())
    text = "Maria Schneider fragt."
    prepared = await stage.prepare(chat(("user", text)), resolution(session="broken"))
    assert prepared.stats.degraded is True and "Schneider" not in contents(prepared.body)[0]
    await prepared.finish()  # bookkeeping failures are swallowed
    assert prepared.index.apply(contents(prepared.body)[0], prepared.unmask_stats) == text


async def test_the_state_file_holds_no_clear_text(store, tmp_path):
    stage = stage_for(person_pii(), store=store)
    prepared = await stage.prepare(chat(("user", "Maria Schneider und SCHNEIDER und Schneiders Brief")), resolution(session="enc"))
    await prepared.finish()
    surrogate = prepared.table.entries[0].surrogate
    blob = b"".join(p.read_bytes() for p in (tmp_path / "state").iterdir())
    for secret in ("Schneider", "SCHNEIDER", "Maria", surrogate, surrogate.split()[1]):
        assert secret.encode() not in blob, secret


async def test_variants_survive_in_the_store_between_requests(store):
    stage = stage_for(person_pii(), store=store)
    first = await stage.prepare(chat(("user", "Maria Schneider, später Schneiders Brief.")), resolution(session="persist"))
    await first.finish()
    again = await stage.prepare(chat(("user", "Schneiders Brief")), resolution(session="persist"))
    (entry,) = again.table.entries
    assert entry.entity_id == first.table.entries[0].entity_id and entry.surrogate == first.table.entries[0].surrogate
    assert "Schneiders" in entry.variants
    assert contents(again.body)[0] == f"{entry.surrogate.split()[1]}s Brief"


async def test_a_stored_replacement_that_collides_with_the_request_text_is_replaced_for_that_request(store):
    pre = await store.pseudonym_put("cloudy:coll", "PERSON", "Maria Schneider", "Anna Berger")
    stage = stage_for(person_pii(), store=store)
    # the user really writes "Berger" now (the detector knows only the Schneider names)
    prepared = await stage.prepare(chat(("user", "Anna Berger ist mein Chef. Maria Schneider fragt.")), resolution(session="coll"))
    (entry,) = prepared.table.entries
    assert entry.ephemeral and entry.surrogate not in ("Anna Berger",) and "Berger" not in entry.surrogate
    assert prepared.table.recollided == 1
    stored = await store.pseudonym_lookup("cloudy:coll", "PERSON", "Maria Schneider")
    assert stored is not None and stored.surrogate == pre.surrogate  # the store keeps its row
    # the cloud may now write "Berger" about the boss: it must not turn into Maria Schneider
    out = prepared.index.apply("Anna Berger lacht.", prepared.unmask_stats)
    assert out == "Anna Berger lacht."


def test_derive_form_follows_case_whitespace_and_endings():
    assert derive_form("PERSON", "Maria Schneider", "Anna Berger", "Maria Schneider") == "Anna Berger"
    assert derive_form("PERSON", "Maria Schneider", "Anna Berger", "Schneiders") == "Bergers"
    assert derive_form("PERSON", "Maria Schneider", "Anna Berger", "SCHNEIDER") == "BERGER"
    assert derive_form("PERSON", "Maria Schneider", "Anna Berger", "Schneider, Maria") == "Berger, Anna"
    assert derive_form("PERSON", "Maria Schneider", "Anna Berger", "Frau Dr. Schneider") == "Frau Dr. Berger"
    assert derive_form("PERSON", "Maria Schneider", "Anna Berger", "Meier") is None
    assert derive_form("IBAN", "DE89 3704 0044 0532 0130 00", "DE12 1111 2222 3333 4444 55", "DE89  3704 0044 0532 0130 00") == "DE12  1111 2222 3333 4444 55"
    assert derive_form("EMAIL", "a@b.example", "x@y.example", "A@B.EXAMPLE") == "X@Y.EXAMPLE"
    assert derive_form("EMAIL", "a@b.example", "x@y.example", "A@b.example") == "X@y.example"
    assert derive_form("EMAIL", "ab@b.example", "xy@y.example", "aB@b.example") is None  # odd mixed case cannot be carried over


def test_name_words_leave_out_titles_and_particles():
    assert name_words("Dr. Hans von Berg") == ["Hans", "Berg"]


async def test_the_table_never_hands_out_one_replacement_twice():
    table = Table("s", None, SurrogateFactory(__import__("random").Random(3)), Forbidden())
    forms = [(await table.resolve("PERSON", f"Name{i} Fam{i}"))[1] for i in range(120)]
    assert len({f.casefold() for f in forms}) == 120
