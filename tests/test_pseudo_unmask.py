"""AP-15: back-translation. Round trip, inflection, ambiguity, stream splitting at every boundary, tool arguments (T6)."""

from __future__ import annotations

import json
import random

import pytest

from gateway.stages.pseudo.mapping import Entry, Table
from gateway.stages.pseudo.surrogates import Forbidden, SurrogateFactory
from gateway.stages.pseudo.unmask import (
    ChatStreamUnmasker,
    TextUnmasker,
    UnmaskIndex,
    UnmaskStats,
    unmask_arguments,
    unmask_completion,
)
from tests.pseudo_support import (
    GoldPii,
    RegexPii,
    chat,
    load_corpus,
    resolution,
    stage_for,
)


def table_of(*pairs: tuple[str, str, str]) -> Table:
    """A table with the given ``(type, original, replacement)`` entities and no state."""
    table = Table("s", None, SurrogateFactory(random.Random(1)), Forbidden())
    for type_, original, replacement in pairs:
        table._add(Entry(None, type_, original, replacement))
    return table


def index_of(*pairs: tuple[str, str, str]) -> UnmaskIndex:
    return UnmaskIndex(table_of(*pairs).forms())


def apply(index: UnmaskIndex, text: str) -> tuple[str, UnmaskStats]:
    stats = UnmaskStats()
    return index.apply(text, stats), stats


PAIRS = (
    ("PERSON", "Maria Schneider", "Anna Berger"),
    ("PERSON", "Peter Mertens", "Paul Haselbach"),
    ("ORG", "Nordlicht Metallbau OHG", "Rotbuche Druckerei OHG"),
    ("ORT", "Bamberg", "Kirschenau"),
    ("IBAN", "DE89 3704 0044 0532 0130 00", "DE12 1111 2222 3333 4444 55"),
    ("EMAIL", "m.schneider@kanzlei.example", "x.y@example.org"),
)


# --------------------------------------------------------------------------- plain text


def test_full_names_surnames_first_names_and_other_types_are_translated_back():
    index = index_of(*PAIRS)
    text, stats = apply(
        index,
        "Anna Berger (Rotbuche Druckerei OHG, Kirschenau) schrieb an x.y@example.org; IBAN DE12 1111 2222 3333 4444 55. "
        "Berger sagt, Anna kommt, Haselbach auch.",
    )
    assert text == (
        "Maria Schneider (Nordlicht Metallbau OHG, Bamberg) schrieb an m.schneider@kanzlei.example; IBAN DE89 3704 0044 0532 0130 00. "
        "Schneider sagt, Maria kommt, Mertens auch."
    )
    assert stats.replaced == 8 and stats.ambiguous == 0


def test_inflected_replacement_names_are_translated_with_their_ending():
    index = index_of(*PAIRS)
    text, _ = apply(index, "Bergers Brief, Annas Antwort, Kirschenaus Gericht, Haselbachs Akte.")
    assert text == "Schneiders Brief, Marias Antwort, Bambergs Gericht, Mertens' Akte."


def test_only_whole_words_are_translated():
    index = index_of(*PAIRS)
    text, stats = apply(index, "Bergerac, Annabel, Bergmann und Kirschenauer bleiben.")
    assert text == "Bergerac, Annabel, Bergmann und Kirschenauer bleiben." and stats.replaced == 0


def test_a_form_that_two_entities_share_is_never_translated_and_is_reported():
    index = index_of(("PERSON", "Maria Schneider", "Anna Berger"), ("PERSON", "Peter Schneider", "Paul Berger"))
    text, stats = apply(index, "Berger meldet sich. Anna Berger und Paul Berger auch; Anna allein, Paul allein.")
    # "Berger" alone could be either: it stays, and it is counted. Full names and the unique first names are fine.
    assert text == "Berger meldet sich. Maria Schneider und Peter Schneider auch; Maria allein, Peter allein."
    assert stats.ambiguous == 1 and stats.replaced == 4


def test_an_ambiguous_form_never_becomes_the_wrong_entity_even_with_an_ending():
    index = index_of(("PERSON", "Maria Schneider", "Anna Berger"), ("PERSON", "Peter Schneider", "Paul Berger"))
    text, stats = apply(index, "Bergers Auto")
    assert text == "Bergers Auto" and stats.replaced == 0


def test_translation_without_replacements_is_a_no_op():
    index = UnmaskIndex([])
    assert index.empty and apply(index, "irgendein Text")[0] == "irgendein Text"


def test_200_constructed_answers_with_inflected_names_come_back_right_and_never_as_the_wrong_person():
    """T6: flektierte Ersatznamen in 200 konstruierten Antworten zu >= 95 % korrekt, Fehler nie mit falscher Person."""
    rng = random.Random(5)
    templates = [
        ("{full} hat zugesagt.", "{ofull} hat zugesagt."),
        ("Der Brief von {sur} liegt vor.", "Der Brief von {osur} liegt vor."),
        ("{sur}s Antwort ist klar.", "{gosur} Antwort ist klar."),
        ("Wir danken {first}.", "Wir danken {ofirst}."),
        ("Die Akte von {full} ist da.", "Die Akte von {ofull} ist da."),
        ("Ruf {first}s Büro an.", "Ruf {gofirst} Büro an."),
        ("{sur}: Ja.", "{osur}: Ja."),
        ("Bitte {full}s Nachricht lesen.", "Bitte {gofull} Nachricht lesen."),
    ]
    people = [
        ("Maria Schneider", "Anna Berger"), ("Peter Mertens", "Paul Haselbach"), ("Hans Peters", "Kuno Ahrendt"),
        ("Susanne Brandt", "Veronika Illner"), ("Detlef Rossmann", "Egbert Zollinger"), ("Frank Horn", "Joachim Lohfeld"),
    ]
    index = index_of(*[("PERSON", o, r) for o, r in people])
    total = right = wrong_person = 0
    for _ in range(200):
        original, replacement = rng.choice(people)
        template, expected = rng.choice(templates)
        first, sur = replacement.split()
        ofirst, osur = original.split()
        def genitive(name: str) -> str:
            return name + ("'" if name[-1] in "sßxzSXZ" else "s")

        values = {
            "full": replacement, "sur": sur, "first": first, "ofull": original, "osur": osur, "ofirst": ofirst,
            "gosur": genitive(osur), "gofirst": genitive(ofirst), "gofull": original[: -len(osur)] + genitive(osur),
        }
        # "Bergers" style endings: the template adds the "s" itself; for a full name the ending sits on the last word
        out, _ = apply(index, template.format(**values))
        want = expected.format(**values)
        total += 1
        if out == want:
            right += 1
        elif any(o in out for o, _ in people if o != original):
            wrong_person += 1
    assert total == 200 and wrong_person == 0
    assert right / total >= 0.95, (right, total)


# --------------------------------------------------------------------------- stream: text channel


def stream_text(index: UnmaskIndex, text: str, size: int) -> str:
    stats = UnmaskStats()
    unmasker = TextUnmasker(index, stats)
    out = [unmasker.feed(text[i : i + size]) for i in range(0, len(text), size)]
    out.append(unmasker.finish())
    return "".join(out)


@pytest.mark.parametrize("size", list(range(1, 14)) + [40, 1000])
def test_text_is_identical_in_the_stream_whatever_the_chunk_size(size):
    index = index_of(*PAIRS)
    text = (
        "Gruß von Anna Berger! Annas Mann, Paul Haselbach, kennt Rotbuche Druckerei OHG. "
        "Bergers Akte liegt in Kirschenau; Kirschenaus Gericht und x.y@example.org sowie DE12 1111 2222 3333 4444 55."
        " Annabel und Bergerac bleiben. Endet auf Berger"
    )
    assert stream_text(index, text, size) == apply(index, text)[0]


def test_a_replacement_split_at_every_possible_position_is_translated_whole():
    index = index_of(*PAIRS)
    text = "Dank an Anna Berger und Bergers Kollegin."
    for cut in range(1, len(text)):
        stats = UnmaskStats()
        unmasker = TextUnmasker(index, stats)
        out = unmasker.feed(text[:cut]) + unmasker.feed(text[cut:]) + unmasker.finish()
        assert out == "Dank an Maria Schneider und Schneiders Kollegin.", cut


def test_the_window_holds_back_at_most_the_longest_replacement_plus_an_ending():
    index = index_of(*PAIRS)
    unmasker = TextUnmasker(index, UnmaskStats())
    longest = max(len(f) for f in list(index.clean) + list(index.ambiguous))
    peak = 0
    for i in range(0, 4000, 7):
        unmasker.feed("lorem ipsum, ")
        peak = max(peak, unmasker.held)
    assert peak <= longest + 4 + 1
    assert unmasker.finish() != "" or unmasker.held == 0


def test_random_text_round_trips_in_the_stream():
    rng = random.Random(9)
    index = index_of(*PAIRS)
    atoms = ["Anna Berger", "Berger", "Annas", "Kirschenau", "und", "Haselbach,", "x.y@example.org", "irgendwas", "Rotbuche Druckerei OHG", "ä", "\n", "Bergers", "Anna-Maria"]
    for _ in range(200):
        text = " ".join(rng.choice(atoms) for _ in range(rng.randint(1, 40)))
        size = rng.randint(1, 25)
        assert stream_text(index, text, size) == apply(index, text)[0]


# --------------------------------------------------------------------------- stream: chat chunks


def chunk(delta: dict, finish: str | None = None, **extra) -> dict:
    return {"id": "c1", "object": "chat.completion.chunk", "created": 1, "model": "cloud-a", "choices": [{"index": 0, "delta": delta, "finish_reason": finish}], **extra}


def run_stream(index: UnmaskIndex, chunks: list[dict]) -> tuple[list[dict], UnmaskStats]:
    stats = UnmaskStats()
    unmasker = ChatStreamUnmasker(index, stats)
    out: list[dict] = []
    for item in chunks:
        out += unmasker.feed(item)
    out += unmasker.finish()
    return out, stats


def content_of(chunks: list[dict]) -> str:
    return "".join((c["choices"][0]["delta"].get("content") or "") for c in chunks if c.get("choices"))


@pytest.mark.parametrize("size", [1, 2, 3, 5, 8, 13])
def test_a_chat_stream_is_translated_like_the_whole_answer_and_ends_in_the_right_order(size):
    index = index_of(*PAIRS)
    reply = "Anna Berger bestätigt: Bergers Termin in Kirschenau, Rotbuche Druckerei OHG zahlt auf DE12 1111 2222 3333 4444 55."
    chunks = [chunk({"role": "assistant", "content": ""})]
    chunks += [chunk({"content": reply[i : i + size]}) for i in range(0, len(reply), size)]
    chunks += [chunk({}, "stop"), {"id": "c1", "object": "chat.completion.chunk", "choices": [], "usage": {"total_tokens": 9}}]
    out, stats = run_stream(index, chunks)
    assert content_of(out) == apply(index, reply)[0]
    finish_at = next(i for i, c in enumerate(out) if c["choices"] and c["choices"][0]["finish_reason"] == "stop")
    # all text is out before the finish chunk, nothing after it except the usage chunk
    assert content_of(out[finish_at:]) == ""
    assert out[-1]["usage"] == {"total_tokens": 9} and finish_at == len(out) - 2
    assert out[0]["choices"][0]["delta"]["role"] == "assistant"
    assert all(c["choices"][0]["delta"] != {} or c["choices"][0]["finish_reason"] for c in out if c["choices"])  # no empty chunks
    assert stats.replaced >= 5


def test_a_chunk_nothing_happens_to_is_returned_as_the_same_object():
    index = index_of(*PAIRS)
    unmasker = ChatStreamUnmasker(index, UnmaskStats())
    usage = {"id": "c", "choices": [], "usage": {"total_tokens": 1}}
    error = {"error": {"message": "x"}}
    assert unmasker.feed(usage)[0] is usage and unmasker.feed(error)[0] is error


def test_a_stream_that_ends_without_a_finish_reason_still_releases_the_held_tail():
    index = index_of(*PAIRS)
    out, _ = run_stream(index, [chunk({"content": "Das war Anna Be"}), chunk({"content": "rger"})])
    assert content_of(out) == "Das war Maria Schneider"


def test_reasoning_text_is_translated_in_its_own_channel():
    index = index_of(*PAIRS)
    chunks = [chunk({"reasoning_content": "Ich denke an Anna Be"}), chunk({"reasoning_content": "rger."}), chunk({"content": "Hallo Anna"}), chunk({"content": " Berger"}), chunk({}, "stop")]
    out, _ = run_stream(index, chunks)
    reasoning = "".join(c["choices"][0]["delta"].get("reasoning_content") or "" for c in out)
    assert reasoning == "Ich denke an Maria Schneider." and content_of(out) == "Hallo Maria Schneider"


def test_tool_call_arguments_are_held_until_complete_and_translated_inside_the_json():
    index = index_of(*PAIRS)
    args = json.dumps({"to": "Anna Berger", "note": 'sie sagte "Hallo"\nund Tschüss', "cc": ["Paul Haselbach"], "n": 2})
    chunks = [chunk({"role": "assistant", "content": None})]
    chunks.append(chunk({"tool_calls": [{"index": 0, "id": "call_9", "type": "function", "function": {"name": "send_mail", "arguments": ""}}]}))
    chunks += [chunk({"tool_calls": [{"index": 0, "function": {"arguments": args[i : i + 4]}}]}) for i in range(0, len(args), 4)]
    chunks.append(chunk({}, "tool_calls"))
    out, _ = run_stream(index, chunks)
    carriers = [c for c in out if c["choices"] and c["choices"][0]["delta"].get("tool_calls")]
    assert len(carriers) == 1  # one complete call, not the fragments
    (call,) = carriers[0]["choices"][0]["delta"]["tool_calls"]
    assert call["id"] == "call_9" and call["function"]["name"] == "send_mail"
    parsed = json.loads(call["function"]["arguments"])
    assert parsed == {"to": "Maria Schneider", "note": 'sie sagte "Hallo"\nund Tschüss', "cc": ["Peter Mertens"], "n": 2}
    assert out.index(carriers[0]) < next(i for i, c in enumerate(out) if c["choices"] and c["choices"][0]["finish_reason"] == "tool_calls")


def test_an_original_with_quotes_cannot_break_the_json_of_an_argument():
    index = index_of(("PERSON", 'Anna "Annie" B\\mann', "Maria Konrad"))
    out = unmask_arguments(json.dumps({"who": "Maria Konrad"}), index, UnmaskStats())
    assert json.loads(out) == {"who": 'Anna "Annie" B\\mann'}


def test_arguments_without_a_replacement_keep_their_exact_bytes():
    index = index_of(*PAIRS)
    raw = '{"a":    1,"b":"nichts"}'
    assert unmask_arguments(raw, index, UnmaskStats()) == raw
    assert unmask_arguments("kein json: Anna Berger", index, UnmaskStats()) == "kein json: Maria Schneider"


def test_a_finished_answer_is_translated_in_text_reasoning_and_tool_calls():
    index = index_of(*PAIRS)
    body = {
        "id": "x",
        "choices": [
            {
                "index": 0,
                "finish_reason": "tool_calls",
                "message": {
                    "role": "assistant",
                    "content": "Anna Berger meldet sich.",
                    "reasoning_content": "Kirschenau!",
                    "tool_calls": [{"id": "c", "type": "function", "function": {"name": "f", "arguments": '{"x": "Anna Berger"}'}}],
                },
            }
        ],
        "usage": {"total_tokens": 3},
    }
    out = unmask_completion(body, index, UnmaskStats())
    message = out["choices"][0]["message"]
    assert message["content"] == "Maria Schneider meldet sich." and message["reasoning_content"] == "Bamberg!"
    assert json.loads(message["tool_calls"][0]["function"]["arguments"]) == {"x": "Maria Schneider"}
    assert out["usage"] == {"total_tokens": 3}


# --------------------------------------------------------------------------- with real masking in front


async def test_a_stream_of_a_masked_corpus_text_comes_back_identical_at_every_chunk_size():
    records = [r for r in load_corpus() if r["genre"] in ("brief", "email")][:25]
    stage = stage_for(GoldPii(records), seed=4)
    for record in records:
        prepared = await stage.prepare(chat(("user", record["text"])), resolution(session=record["id"]))
        masked = json.loads(prepared.body)["messages"][0]["content"]
        for size in (1, 3, 7, 29):
            stats = UnmaskStats()
            unmasker = TextUnmasker(prepared.index, stats)
            out = "".join([unmasker.feed(masked[i : i + size]) for i in range(0, len(masked), size)] + [unmasker.finish()])
            assert out == record["text"], (record["id"], size)
            assert stats.ambiguous == 0


async def test_the_translation_after_a_masked_round_trip_never_introduces_another_entity():
    """The cloud echoes a masked text with a different sentence structure: every translated mention is its own entity."""
    stage = stage_for(RegexPii({"PERSON": r"Maria Schneider|Peter Mertens"}), seed=6)
    prepared = await stage.prepare(chat(("user", "Maria Schneider und Peter Mertens treffen sich.")), resolution())
    by_original = {e.canonical: e.surrogate for e in prepared.table.entries}
    answer = f"{by_original['Peter Mertens']} meldet: {by_original['Maria Schneider'].split()[1]}s Antrag und {by_original['Maria Schneider']}."
    out = prepared.index.apply(answer, prepared.unmask_stats)
    assert out == "Peter Mertens meldet: Schneiders Antrag und Maria Schneider."
