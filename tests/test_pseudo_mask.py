"""AP-15: masking of an escalated request (T6: Restleck, Rundreise, Kollisionsprüfung) and the cases that must refuse."""

from __future__ import annotations

import json
import os
import re

import pytest

from gateway.stages.pseudo import DetectorPiiClient, PseudoError
from gateway.stages.pseudo import mask as mask_module
from gateway.state import StateCrypto, StateStore
from pii.detector import default_detector
from tests.pseudo_support import (
    DownPii,
    GoldPii,
    LateFindingPii,
    RegexPii,
    chat,
    contents,
    load_corpus,
    resolution,
    stage_for,
)


@pytest.fixture
async def store(tmp_path):
    opened = await StateStore.open(tmp_path / "state" / "state.sqlite3", StateCrypto(os.urandom(32)))
    yield opened
    await opened.close()


# --------------------------------------------------------------------------- the corpus (T6: Restleck, Rundreise)


def corpus_surfaces(record: dict) -> set[str]:
    return {record["text"][e["start"] : e["end"]] for e in record["entities"]}


async def test_no_gold_original_survives_masking_and_the_round_trip_is_exact_on_the_whole_corpus():
    """500 synthetic texts: with the gold annotation as detector, nothing annotated is left in the masked text,
    and translating the unchanged masked text back gives the original character for character."""
    records = load_corpus()
    assert len(records) == 500
    stage = stage_for(GoldPii(records), seed=1)
    leaks = []
    for record in records:
        prepared = await stage.prepare(chat(("user", record["text"])), resolution(session=record["id"]))
        masked = contents(prepared.body)[0]
        for surface in corpus_surfaces(record):
            if re.search(r"(?<!\w)" + re.escape(surface) + r"(?!\w)", masked):
                leaks.append((record["id"], len(surface)))
        assert prepared.index.apply(masked, prepared.unmask_stats) == record["text"], record["id"]
        assert prepared.unmask_stats.ambiguous == 0, record["id"]
    assert not leaks, leaks[:10]


async def test_the_round_trip_is_exact_with_the_real_detector_too():
    """Whatever the detector finds or misses, translating back restores the text exactly. (Recall is AP-14's measure.)"""
    records = load_corpus()
    stage = stage_for(DetectorPiiClient(default_detector()), seed=2)
    for record in records:
        prepared = await stage.prepare(chat(("user", record["text"])), resolution(session=record["id"]))
        masked = contents(prepared.body)[0]
        assert prepared.index.apply(masked, prepared.unmask_stats) == record["text"], record["id"]


async def test_a_session_over_many_texts_keeps_one_table_consistent(store):
    """Texts of one session share a table: entities that recur in several texts keep one replacement."""
    records = [r for r in load_corpus() if r["genre"] == "brief"][:20]
    stage = stage_for(GoldPii(records), seed=3, store=store)
    seen: dict[tuple[str, str], str] = {}
    for record in records:
        prepared = await stage.prepare(chat(("user", record["text"])), resolution(session="one-session"))
        for entry in prepared.table.entries:
            key = (entry.type, entry.canonical)
            if entry.ephemeral:  # the stored replacement occurs in this very text and is retired for this request only
                assert key in seen and entry.surrogate != seen[key]
                continue
            assert seen.setdefault(key, entry.surrogate) == entry.surrogate
        masked = contents(prepared.body)[0]
        assert prepared.index.apply(masked, prepared.unmask_stats) == record["text"]


# --------------------------------------------------------------------------- what is masked


async def test_every_string_that_leaves_is_masked_and_the_model_and_private_fields_are_handled():
    pii = RegexPii({"PERSON": r"Maria Schneider|Peter Mertens", "IBAN": r"DE\d{20}"})
    stage = stage_for(pii)
    body = {
        "model": "stub-model",
        "user": "Maria Schneider",
        "metadata": {"who": "Maria Schneider"},
        "messages": [
            {"role": "system", "content": "Du hilfst Peter Mertens."},
            {"role": "user", "content": [{"type": "text", "text": "IBAN DE89370400440532013000 von Maria Schneider"}], "name": "Peter Mertens"},
            {
                "role": "assistant",
                "content": None,
                "reasoning_content": "Maria Schneider fragt nach Geld",
                "tool_calls": [
                    {
                        "id": "call_1",
                        "type": "function",
                        "function": {"name": "send_mail", "arguments": json.dumps({"to": "Maria Schneider", "n": 3, "cc": ["Peter Mertens"]})},
                    }
                ],
            },
            {"role": "tool", "tool_call_id": "call_1", "content": "gesendet an Maria Schneider"},
        ],
        "tools": [
            {
                "type": "function",
                "function": {
                    "name": "send_mail",
                    "description": "Schreibt an Peter Mertens.",
                    "parameters": {"type": "object", "properties": {"to": {"type": "string", "description": "Empfänger, z. B. Maria Schneider", "enum": ["Maria Schneider"]}}},
                },
            }
        ],
        "response_format": {"type": "json_schema", "json_schema": {"name": "r", "schema": {"type": "object", "description": "Antwort für Maria Schneider"}}},
    }
    prepared = await stage.prepare(json.dumps(body).encode(), resolution(model="cloud-a"))
    sent = json.loads(prepared.body)
    wire = json.dumps(sent, ensure_ascii=False)
    # everything that is prose or content is masked; structure (names, enums, ids) is untouched
    for secret in ("Schneider", "Mertens", "DE89370400440532013000"):
        assert secret not in wire.replace('"enum": ["Maria Schneider"]', ""), secret
    assert sent["model"] == "cloud-a" and "user" not in sent and "metadata" not in sent
    assert sent["tools"][0]["function"]["name"] == "send_mail"
    assert sent["tools"][0]["function"]["parameters"]["properties"]["to"]["enum"] == ["Maria Schneider"]  # values the client must send stay as they are
    args = json.loads(sent["messages"][2]["tool_calls"][0]["function"]["arguments"])
    assert args["n"] == 3 and "Schneider" not in args["to"] and "Mertens" not in args["cc"][0]
    assert sent["messages"][1]["name"] != "Peter Mertens"
    assert sent["messages"][3]["tool_call_id"] == "call_1" and sent["messages"][2]["tool_calls"][0]["id"] == "call_1"
    assert prepared.stats.replaced["PERSON"] >= 9 and prepared.stats.replaced["IBAN"] == 1


async def test_a_second_mention_the_detector_missed_is_swept_up():
    """The detector finds "Maria Schneider" once; the lone surname and its inflection later in the text are caught by the sweep."""
    stage = stage_for(RegexPii({"PERSON": r"Maria Schneider"}))
    text = "Maria Schneider schrieb. Später sagte Schneider nichts mehr, und Schneiders Brief fehlt."
    prepared = await stage.prepare(chat(("user", text)), resolution(session="sweep"))
    masked = contents(prepared.body)[0]
    assert "Schneider" not in masked and "Maria" not in masked
    assert prepared.index.apply(masked, prepared.unmask_stats) == text


async def test_the_masked_text_is_what_the_cloud_gets_and_the_original_is_in_no_sent_field():
    pii = RegexPii({"EMAIL": r"[\w.-]+@[\w.-]+\.\w+", "TELEFON": r"\+49 \d+ \d+"})
    stage = stage_for(pii)
    prepared = await stage.prepare(
        chat(("user", "Schreib an anna.berg@kanzlei-berg.de oder ruf +49 221 4298945 an.")), resolution()
    )
    text = contents(prepared.body)[0]
    assert "anna.berg" not in text and "4298945" not in text
    assert re.search(r"[a-z.]+\d*@example\.(org|net|com)", text) and re.search(r"\+49 \d+ \d+", text)


# --------------------------------------------------------------------------- what must refuse


@pytest.mark.parametrize(
    "part",
    [
        {"type": "image_url", "image_url": {"url": "data:image/png;base64,AAAA"}},
        {"type": "input_audio", "input_audio": {"data": "AAAA", "format": "wav"}},
        {"type": "file", "file": {"file_id": "f1"}},
    ],
)
async def test_content_that_cannot_be_masked_is_refused(part):
    stage = stage_for(RegexPii({}))
    body = json.dumps({"model": "m", "messages": [{"role": "user", "content": [{"type": "text", "text": "hi"}, part]}]}).encode()
    with pytest.raises(PseudoError) as caught:
        await stage.prepare(body, resolution())
    assert caught.value.status == 422 and caught.value.code == "escalation_unmaskable_content"
    assert "AAAA" not in caught.value.message


@pytest.mark.parametrize("body", [b"not json", b"[]", b'{"model":"m"}', b'{"model":"m","messages":"x"}'])
async def test_a_body_that_is_not_a_chat_request_is_refused(body):
    with pytest.raises(PseudoError) as caught:
        await stage_for(RegexPii({})).prepare(body, resolution())
    assert caught.value.status == 422


async def test_a_detector_that_cannot_be_reached_means_nothing_is_sent():
    with pytest.raises(PseudoError) as caught:
        await stage_for(DownPii()).prepare(chat(("user", "irgendein Text")), resolution())
    assert caught.value.status == 503 and caught.value.code == "pii_unavailable" and caught.value.retryable


async def test_what_the_second_look_still_finds_is_masked_in_another_round():
    pii = LateFindingPii(r"Geheimname")
    stage = stage_for(pii)
    prepared = await stage.prepare(chat(("user", "Der Geheimname steht hier, Post an anna.berg@kanzlei-berg.de.")), resolution())
    assert "Geheimname" not in contents(prepared.body)[0]
    assert prepared.stats.rounds == 1 and prepared.stats.replaced["PERSON"] == 1


async def test_a_remainder_that_survives_all_rounds_means_422_with_types_only(monkeypatch):
    monkeypatch.setattr(mask_module, "MAX_ROUNDS", 0)
    stage = stage_for(LateFindingPii(r"Geheimname"))
    with pytest.raises(PseudoError) as caught:
        await stage.prepare(chat(("user", "Der Geheimname steht hier, Post an anna.berg@kanzlei-berg.de.")), resolution())
    error = caught.value
    assert error.status == 422 and error.code == "escalation_masking_incomplete"
    assert error.counts == {"PERSON": 1} and "Geheimname" not in error.message


async def test_the_detector_is_asked_once_per_distinct_text():
    """History is masked again on every call, but a text the detector has seen is not analysed a second time."""
    pii = RegexPii({"PERSON": r"Maria Schneider"})
    stage = stage_for(pii)
    history = (("user", "Maria Schneider ruft an."), ("assistant", "Verstanden."))
    await stage.prepare(chat(*history, ("user", "Weiter.")), resolution(session="c"))
    first = pii.calls
    await stage.prepare(chat(*history, ("user", "Weiter.")), resolution(session="c"))
    # only the masked texts are analysed again (the rest check): the originals come from the cache
    originals = [t for t in pii.seen[first:] if "Schneider" in t]
    assert originals == []


async def test_the_derived_session_is_stable_over_a_conversation_and_separate_per_client():
    from gateway.stages.pseudo.mask import session_key

    first = json.loads(chat(("system", "Regeln"), ("user", "Frage 1")))
    longer = json.loads(chat(("system", "Regeln"), ("user", "Frage 1"), ("assistant", "A1"), ("user", "Frage 2")))
    other = json.loads(chat(("system", "Regeln"), ("user", "Ganz andere Frage")))
    assert session_key("c", None, first) == session_key("c", None, longer)
    assert session_key("c", None, first) != session_key("c", None, other)
    assert session_key("c", None, first) != session_key("d", None, first)
    assert session_key("c", "mine", first) == "c:mine"
