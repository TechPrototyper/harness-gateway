"""AP-10: the injection stage (novelty, retrieval, ledger, insertion) against the knowledge stub. No gateway process."""

from __future__ import annotations

import asyncio
import json
from collections.abc import Iterator

import pytest
import yaml

from gateway.config import parse_policy_text
from gateway.optout import process_request
from gateway.stages.inject.concepts import ConceptExtractor
from gateway.stages.inject.insert import BLOCK_HEAD, BLOCK_TAIL, turn_key
from gateway.stages.inject.ledger import Ledger, TurnRecord
from gateway.stages.inject.novelty import InjectStage, NoveltyChecker
from gateway.stages.inject.pipeline import (
    InjectConfig,
    InjectionStage,
    KeepAll,
    build_query,
    fit_budget,
)
from gateway.stages.inject.retrieve import Chunk, KnowledgeClient
from tests.stubs.knowledge_stub import KnowledgeStub

POLICY = parse_policy_text(
    yaml.safe_dump(
        {
            "version": 1,
            "clients": {
                "wiki": {"sensitivity": "intern", "stages": {"inject": True}, "inject": {"sources": ["lokal-offen"]}},
                "keeper": {
                    "sensitivity": "intern",
                    "stages": {"inject": True},
                    "inject": {"sources": ["lokal-offen"], "history": "keep"},
                },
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

KOLIBRI = "Erkläre bitte die Kolibri-Rechenmaschine."
PRUEF = "Was sagt das Prüfgesetz § 1 zum Ersatz?"
LICENSED = "Was sagt die Kommentierung zu § 1 Prüfgesetz?"
FORMAT = "Mach daraus eine Tabelle."


@pytest.fixture
def knowledge_stub() -> Iterator[KnowledgeStub]:
    with KnowledgeStub() as stub:
        yield stub  # type: ignore[misc]


@pytest.fixture
async def client(knowledge_stub) -> Iterator[KnowledgeClient]:
    async with KnowledgeClient(knowledge_stub.url) as c:
        yield c  # type: ignore[misc]


@pytest.fixture
async def extractor(client) -> ConceptExtractor:
    export = await client.titles(["lokal-offen", "lokal-lizenziert"])
    return ConceptExtractor(title_index=export.index())


def make_stage(extractor, client, ledger=None, **kwargs) -> InjectionStage:
    return InjectionStage(
        InjectStage(NoveltyChecker(extractor)), client, ledger or Ledger(), config=kwargs.pop("config", InjectConfig()), **kwargs
    )


def user(text):
    return {"role": "user", "content": text}


def request(*messages, model="local-main"):
    return {"model": model, "stream": True, "messages": list(messages)}


async def run(stage, who, messages, *, session="s1", tainted=False, model="local-main", **headers):
    body = json.dumps(request(*messages, model=model)).encode()
    hdr = {"X-Inference-Client-Id": who, **{k.replace("_", "-"): v for k, v in headers.items()}}
    resolution, upstream = process_request(POLICY, headers=hdr, body=body)
    data = json.loads(upstream)
    result = await stage.apply(resolution, data, session=session, request_id="r-1", tainted=tainted)
    return result, data


def last_user(data):
    return next(m for m in reversed(data["messages"]) if m["role"] == "user")


def tool_step(i):
    return [
        {"role": "assistant", "content": None, "tool_calls": [{"id": f"c{i}", "type": "function", "function": {"name": "f", "arguments": "{}"}}]},
        {"role": "tool", "tool_call_id": f"c{i}", "content": f"Ergebnis {i}"},
    ]


# =============================================================== insertion


async def test_a_new_concept_puts_a_block_in_front_of_the_last_user_turn(extractor, client, knowledge_stub):
    stage = make_stage(extractor, client)
    result, data = await run(stage, "wiki", [{"role": "system", "content": "S"}, user(KOLIBRI)])
    content = last_user(data)["content"]
    assert content.startswith(BLOCK_HEAD + "\n⟨Quelle: ") and content.endswith(BLOCK_TAIL + "\n\n" + KOLIBRI)
    assert "Kolibri-Rechenmaschine" in content and "sieben Zahnrädern" in content
    assert result.changed and result.outcome.blocks >= 1
    assert data["messages"][0] == {"role": "system", "content": "S"}  # the system message is not touched here
    (search,) = knowledge_stub.search_requests
    body = search.json
    assert body["query"] == "Kolibri-Rechenmaschine"  # concepts, not the conversation
    assert body["classes"] == ["lokal-offen"] and body["taint"] == [] and body["allow_external"] is False
    assert body["sensitivity"] == "intern"
    assert result.fields["search"] == "ok" and result.fields["ledger"] == "miss"


async def test_parts_content_gets_the_block_as_its_own_first_part(extractor, client):
    stage = make_stage(extractor, client)
    image = {"type": "image_url", "image_url": {"url": "data:image/png;base64,AAAA"}}
    text = {"type": "text", "text": KOLIBRI}
    _, data = await run(stage, "wiki", [{"role": "user", "content": [image, text]}])
    parts = last_user(data)["content"]
    assert parts[0]["type"] == "text" and parts[0]["text"].startswith(BLOCK_HEAD)
    assert parts[1:] == [image, text]


async def test_a_prompt_without_concepts_ends_the_stage_without_a_search(extractor, client, knowledge_stub):
    stage = make_stage(extractor, client)
    result, data = await run(stage, "wiki", [user(FORMAT)])
    assert last_user(data)["content"] == FORMAT and not result.changed
    assert result.outcome.blocks == 0 and knowledge_stub.search_requests == []
    assert result.fields["inject_stage"] == "no-candidates"


async def test_what_the_stage_does_not_cover_is_left_alone(extractor, client, knowledge_stub):
    stage = make_stage(extractor, client)
    resolution, upstream = process_request(
        POLICY, headers={"X-Inference-Client-Id": "wiki"}, body=json.dumps(request(user(KOLIBRI))).encode()
    )
    for data in ({"messages": "x"}, {"model": "m"}, {"messages": [{"role": "assistant", "content": "a"}]}, {"messages": [{"role": "user", "content": None}]}):
        before = json.dumps(data)
        result = await stage.apply(resolution, data, session="s", request_id="r")
        assert json.dumps(data) == before and not result.changed and result.outcome.blocks == 0
    assert knowledge_stub.search_requests == []


# =============================================================== tool loop and ledger


async def test_tool_loop_keeps_the_prefix_up_to_the_user_turn_byte_identical_and_searches_once(extractor, client, knowledge_stub):
    stage = make_stage(extractor, client)
    prefixes, stages = [], []
    messages = [{"role": "system", "content": "S"}, user(KOLIBRI)]
    for step in range(10):
        result, data = await run(stage, "wiki", messages)
        prefixes.append(json.dumps(data["messages"][:2], ensure_ascii=False).encode())
        stages.append(result.fields["inject_stage"] if "inject_stage" in result.fields else result.fields["ledger"])
        assert last_user(data)["content"].startswith(BLOCK_HEAD)
        messages = messages + tool_step(step)
    assert len(set(prefixes)) == 1
    assert len(knowledge_stub.search_requests) == 1  # the other nine steps came from the ledger
    assert stages[1:] == ["ledger-hit"] * 9


async def test_the_block_of_a_tool_loop_is_the_stored_text_not_a_new_search_result(extractor, client, knowledge_stub):
    ledger = Ledger()
    stage = make_stage(extractor, client, ledger)
    messages = [user(KOLIBRI)]
    _, first = await run(stage, "wiki", messages)
    block = last_user(first)["content"][: -len(KOLIBRI)]
    # the corpus changes between the steps; the loop must not notice
    knowledge_stub.extra_titles = []
    record = await ledger.get_turn("s1", turn_key(user(KOLIBRI)))
    assert record.block == block
    stored = TurnRecord(record.block.replace("Kurbel", "KURBEL"), record.passages, record.skipped, record.chunk_ids, record.classes)
    await ledger.put_turn("s1", turn_key(user(KOLIBRI)), stored)
    _, again = await run(stage, "wiki", messages + tool_step(0))
    assert last_user(again)["content"] == stored.block + KOLIBRI


async def test_an_empty_decision_is_remembered_so_a_block_does_not_appear_in_the_middle_of_a_loop(extractor, client, knowledge_stub):
    stage = make_stage(extractor, client)
    messages = [user(FORMAT)]
    for step in range(3):
        result, data = await run(stage, "wiki", messages)
        messages = messages + tool_step(step)
        assert last_user(data)["content"] == FORMAT
    assert result.fields["inject_stage"] == "ledger-hit"
    assert knowledge_stub.search_requests == []


async def test_after_a_loss_of_state_the_stage_searches_again_without_an_error(extractor, client, knowledge_stub):
    messages = [user(KOLIBRI)] + tool_step(0)
    first = make_stage(extractor, client, Ledger())
    _, before = await run(first, "wiki", messages)
    reborn = make_stage(extractor, client, Ledger())  # a new, empty ledger: the state is gone
    result, after = await run(reborn, "wiki", messages)
    assert len(knowledge_stub.search_requests) == 2
    assert result.fields["ledger"] == "miss" and result.outcome.blocks >= 1
    assert last_user(after)["content"] == last_user(before)["content"]  # same corpus, same block


async def test_concepts_of_an_earlier_turn_are_not_searched_again(extractor, client, knowledge_stub):
    stage = make_stage(extractor, client)
    _, _ = await run(stage, "wiki", [user(KOLIBRI)])
    # a new turn that mentions the same concept: it is in the ledger of the session
    result, data = await run(stage, "wiki", [user(KOLIBRI), {"role": "assistant", "content": "ok"}, user("Und noch einmal die Kolibri-Rechenmaschine?")])
    assert len(knowledge_stub.search_requests) == 1
    assert result.fields["concepts_in_ledger"] == 1 and last_user(data)["content"] == "Und noch einmal die Kolibri-Rechenmaschine?"


async def test_sessions_do_not_share_ledger_entries(extractor, client, knowledge_stub):
    stage = make_stage(extractor, client)
    await run(stage, "wiki", [user(KOLIBRI)], session="a")
    await run(stage, "wiki", [user(KOLIBRI)], session="b")
    assert len(knowledge_stub.search_requests) == 2


async def test_two_copies_of_the_same_turn_at_the_same_time_get_one_search_and_one_block(extractor, client, knowledge_stub):
    stage = make_stage(extractor, client)
    results = await asyncio.gather(*(run(stage, "wiki", [user(KOLIBRI)]) for _ in range(6)))
    assert len(knowledge_stub.search_requests) == 1
    assert len({last_user(data)["content"] for _, data in results}) == 1


# =============================================================== history


async def conversation(stage, who):
    turn1 = [user(KOLIBRI)]
    _, sent1 = await run(stage, who, turn1)
    messages = turn1 + [{"role": "assistant", "content": "Antwort eins"}, user(PRUEF)]
    _, sent2 = await run(stage, who, messages)
    return sent1, sent2


async def test_history_drop_removes_the_block_of_the_earlier_turn(extractor, client):
    sent1, sent2 = await conversation(make_stage(extractor, client), "wiki")
    users = [m for m in sent2["messages"] if m["role"] == "user"]
    assert users[0]["content"] == KOLIBRI  # as the client sent it
    assert users[1]["content"].startswith(BLOCK_HEAD) and users[1]["content"].endswith(PRUEF)
    assert last_user(sent1)["content"].startswith(BLOCK_HEAD)


async def test_history_keep_puts_the_stored_block_of_the_earlier_turn_back(extractor, client):
    sent1, sent2 = await conversation(make_stage(extractor, client), "keeper")
    users = [m for m in sent2["messages"] if m["role"] == "user"]
    assert users[0] == last_user(sent1)  # byte for byte what the engine saw in turn 1: its cache stays valid
    assert users[1]["content"].startswith(BLOCK_HEAD) and users[1]["content"].endswith(PRUEF)
    assert json.dumps(sent2["messages"][:2]) == json.dumps(sent1["messages"][:1] + [sent2["messages"][1]])


async def test_the_gateway_setting_decides_when_the_client_policy_does_not(extractor, client):
    stage = make_stage(extractor, client, config=InjectConfig(history="keep"))
    _, sent2 = await conversation(stage, "wiki")
    assert sent2["messages"][0]["content"].startswith(BLOCK_HEAD)


# =============================================================== failures and rights


async def test_a_dead_adapter_means_no_block_and_nothing_stored(extractor):
    dead = KnowledgeClient("http://127.0.0.1:9")  # nothing listens there
    try:
        ledger = Ledger()
        stage = make_stage(extractor, dead, ledger)
        result, data = await run(stage, "wiki", [user(KOLIBRI)])
    finally:
        await dead.aclose()
    assert last_user(data)["content"] == KOLIBRI and not result.changed
    assert result.fields["search"] == "unavailable" and result.outcome.blocks == 0
    assert await ledger.get_turn("s1", turn_key(user(KOLIBRI))) is None  # the next step may try again
    assert (await ledger.get_session("s1")).concepts == ()


async def test_a_request_the_adapter_answers_with_garbage_is_not_failed(extractor, client, knowledge_stub):
    knowledge_stub.forced_modes = {"badjson": ""}
    ledger = Ledger()
    stage = make_stage(extractor, client, ledger)
    result, data = await run(stage, "wiki", [user(KOLIBRI)])
    assert result.fields["search"] == "unavailable" and not result.changed
    assert last_user(data)["content"] == KOLIBRI and await ledger.get_turn("s1", turn_key(user(KOLIBRI))) is None
    knowledge_stub.forced_modes = {"mislabel": ""}  # a licensed chunk that claims to be open: dropped, never injected
    result, data = await run(stage, "wiki", [user(KOLIBRI)], session="s2")
    assert "Kommentierung" not in last_user(data)["content"] and result.fields["violations"] >= 1


async def test_without_a_client_the_stage_cannot_search_and_says_so(extractor):
    stage = InjectionStage(InjectStage(NoveltyChecker(extractor)), None, Ledger())
    result, data = await run(stage, "wiki", [user(KOLIBRI)])
    assert not result.changed and result.fields["search"] == "no-adapter"


async def test_a_licensed_passage_sets_the_session_taint_before_it_is_injected(extractor, client, knowledge_stub):
    ledger = Ledger()
    stage = make_stage(extractor, client, ledger)
    result, data = await run(stage, "lizenz", [user(LICENSED)])
    assert "Kommentierung" in last_user(data)["content"] and result.fields["taint"] == "set"
    assert "lokal-lizenziert" in result.fields["classes"]
    assert await ledger.is_tainted("s1") is True
    assert knowledge_stub.search_requests[0].json["classes"] == ["lokal-offen", "lokal-lizenziert"]
    assert (await ledger.get_turn("s1", turn_key(user(LICENSED)))).classes.count("lokal-lizenziert") == 1


async def test_a_client_without_the_licensed_class_never_gets_the_passage_and_no_taint(extractor, client, knowledge_stub):
    ledger = Ledger()
    stage = make_stage(extractor, client, ledger)
    result, data = await run(stage, "wiki", [user(LICENSED)])
    assert "Kommentierung" not in last_user(data)["content"].replace(LICENSED, "")
    assert await ledger.is_tainted("s1") is False
    assert "taint" not in result.fields


async def test_when_the_taint_cannot_be_recorded_the_licensed_passage_is_not_injected(extractor, client):
    class NoTaint(Ledger):
        async def add_taint(self, session):
            return False

    ledger = NoTaint()
    stage = make_stage(extractor, client, ledger)
    result, data = await run(stage, "lizenz", [user(LICENSED)])
    assert last_user(data)["content"] == LICENSED and not result.changed
    assert result.fields["taint"] == "unrecorded" and result.outcome.blocks == 0
    assert await ledger.get_turn("s1", turn_key(user(LICENSED))) is None


async def test_a_tainted_session_searches_with_the_taint_and_without_external_classes(extractor, client, knowledge_stub):
    ledger = Ledger()
    await ledger.add_taint("s1")
    stage = make_stage(extractor, client, ledger)
    await run(stage, "wiki", [user(KOLIBRI)])
    assert knowledge_stub.search_requests[0].json["taint"] == ["restricted"]
    # a taint that cannot be read counts as set
    class Unreadable(Ledger):
        async def is_tainted(self, session):
            return True

    stage = make_stage(extractor, client, Unreadable())
    await run(stage, "wiki", [user(KOLIBRI)], session="s2")
    assert knowledge_stub.search_requests[1].json["taint"] == ["restricted"]


async def test_a_stored_block_is_only_replayed_where_the_request_may_read_every_class_in_it(extractor, client, knowledge_stub):
    ledger = Ledger()
    stage = make_stage(extractor, client, ledger)
    licensed_block = BLOCK_HEAD + "\n⟨Quelle: x · y⟩ z\n" + BLOCK_TAIL + "\n\n"
    await ledger.put_turn("s1", turn_key(user(KOLIBRI)), TurnRecord(licensed_block, 1, 0, ("x:y#0",), ("lokal-lizenziert",)))
    result, data = await run(stage, "wiki", [user(KOLIBRI)])  # this client has no licensed class
    assert "⟨Quelle: x · y⟩" not in last_user(data)["content"]
    assert result.fields["ledger"] == "miss" and len(knowledge_stub.search_requests) == 1


# =============================================================== filters, budget, plug-in


class Recorder:
    def __init__(self, keep=lambda chunks: chunks):
        self.calls = []
        self.keep = keep

    async def check(self, chunks, messages, *, user_index):
        self.calls.append((tuple(c.chunk_id for c in chunks), json.dumps(messages, ensure_ascii=False), user_index))
        return self.keep(chunks)


async def test_the_redundancy_check_of_ap09_gets_the_client_context_and_decides(extractor, client):
    check = Recorder(keep=lambda chunks: [])
    stage = make_stage(extractor, client, redundancy=check)
    result, data = await run(stage, "wiki", [{"role": "system", "content": "S"}, user(KOLIBRI)])
    (chunk_ids, messages, index), = check.calls
    assert index == 1 and BLOCK_HEAD not in messages and KOLIBRI in messages
    assert chunk_ids and not result.changed
    assert result.outcome.blocks == 0 and result.outcome.skipped_redundant == len(chunk_ids)
    assert last_user(data)["content"] == KOLIBRI


async def test_chunks_the_session_already_received_are_not_injected_again(extractor, client):
    ledger = Ledger()
    stage = make_stage(extractor, client, ledger)
    _, first = await run(stage, "wiki", [user(KOLIBRI)])
    record = await ledger.get_turn("s1", turn_key(user(KOLIBRI)))
    # a different turn that finds the same passages through another concept
    second_text = "Und was ist ein Zahnrad?"
    result, data = await run(stage, "wiki", [user(KOLIBRI), {"role": "assistant", "content": "x"}, user(second_text)])
    again = await ledger.get_turn("s1", turn_key(user(second_text)))
    assert set(again.chunk_ids).isdisjoint(record.chunk_ids)
    assert result.outcome.skipped_redundant >= 1 or again.block is None


async def test_general_knowledge_can_be_switched_off_per_model(extractor, client, knowledge_stub):
    stage = make_stage(extractor, client, general_knowledge=lambda model: model != "gpu-b")
    result, data = await run(stage, "wiki", [user(KOLIBRI)], model="gpu-b")
    assert last_user(data)["content"] == KOLIBRI and not result.changed
    assert result.fields["general_filtered"] >= 1
    result, data = await run(stage, "wiki", [user(KOLIBRI)], session="s2", model="gpu-a")
    assert result.changed and "wiki-lokal" in last_user(data)["content"]


def chunk(cid, source, text, cls="lokal-offen"):
    return Chunk(cid, source, cls, cls, f"offen:{source}", None, "T", text, None, None, 1.0)


def test_budget_has_two_pools_and_skips_what_does_not_fit():
    chunks = [chunk("a", "gesetze-lokal", "x" * 50), chunk("b", "wiki-lokal", "y" * 30), chunk("c", "gesetze-lokal", "z" * 80), chunk("d", "wiki-lokal", "w" * 10)]
    got = fit_budget(chunks, budget=100, budget_general=40, general_sources=frozenset({"wiki-lokal"}))
    assert [c.chunk_id for c in got] == ["a", "b", "d"]  # c would pass 100; d fits what is left of 40


def test_the_first_chunk_of_a_pool_is_cut_instead_of_lost():
    got = fit_budget([chunk("a", "gesetze-lokal", "wort " * 100), chunk("b", "gesetze-lokal", "eins")], budget=50, budget_general=10, general_sources=frozenset())
    assert len(got) == 1 and got[0].chunk_id == "a" and got[0].text.endswith(" …") and len(got[0].text) <= 53
    assert got[0].text[:-2].split()[-1] == "wort"  # cut at a word boundary


def test_the_query_names_the_concepts_once():
    from gateway.stages.inject.concepts import Concept

    concepts = [Concept("k1", "title", "Zahnrad", "Zahnräder", "title"), Concept("k2", "norm", "§ 823 BGB", "§ 823", "pattern"), Concept("k3", "title", "Zahnrad", "Zahnrad", "title")]
    assert build_query(concepts) == "Zahnrad ; § 823 BGB"


async def test_the_budget_bounds_the_inserted_block_not_the_answer(extractor, client):
    stage = make_stage(extractor, client, config=InjectConfig(budget_chars=200, budget_general_chars=200, general_sources=frozenset({"wiki-lokal"})))
    result, data = await run(stage, "wiki", [user(KOLIBRI)])
    block = last_user(data)["content"][: -len(KOLIBRI)]
    passages = [line for line in block.splitlines() if line.startswith("⟨Quelle")]
    assert passages and sum(len(line.split("⟩ ", 1)[1]) for line in passages) <= 200 + 2 * len(passages)


# =============================================================== no content in what the stage reports


async def test_log_fields_and_outcome_carry_counts_but_no_text(extractor, client):
    stage = make_stage(extractor, client)
    result, data = await run(stage, "wiki", [user(KOLIBRI)])
    dumped = json.dumps(result.fields, ensure_ascii=False) + repr(result.outcome)
    for text in ("Kolibri", "Zahnrad", "Kurbel", "Rechenmaschine", "sieben"):
        assert text not in dumped
    assert result.fields["sources"] and result.fields["block_chars"] > 0


def test_keepall_is_the_default_until_ap09_is_wired_in():
    assert isinstance(InjectionStage(InjectStage(NoveltyChecker(ConceptExtractor())), None, Ledger()).redundancy, KeepAll)
