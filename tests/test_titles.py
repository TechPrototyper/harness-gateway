"""AP-10: the title export of the knowledge adapter (``GET /titles``) and the keeper that feeds the concept extractor."""

from __future__ import annotations

import asyncio
from collections.abc import Iterator

import pytest
import yaml

from gateway.config import parse_policy_text
from gateway.obs.log import EventLog
from gateway.stages.inject.concepts import ConceptExtractor
from gateway.stages.inject.retrieve import KnowledgeClient, KnowledgeUnavailable
from gateway.stages.inject.titles import TitleIndexKeeper, title_classes_for
from tests.stubs.knowledge_stub import DOCS, SOURCES, Doc, KnowledgeStub

OFFEN = ("lokal-offen",)


@pytest.fixture
def knowledge_stub() -> Iterator[KnowledgeStub]:
    with KnowledgeStub() as stub:
        yield stub  # type: ignore[misc]


@pytest.fixture
async def client(knowledge_stub) -> Iterator[KnowledgeClient]:
    async with KnowledgeClient(knowledge_stub.url) as c:
        yield c  # type: ignore[misc]


def titles_of(export):
    return sorted(e.title for e in export.entries)


# =============================================================== the client


async def test_titles_of_the_open_class_with_aliases(client):
    export = await client.titles(OFFEN)
    open_docs = [d for d in DOCS if d.cls == "lokal-offen"]
    assert titles_of(export) == sorted(d.title for d in open_docs)
    assert {e.source_class for e in export.entries} == {"lokal-offen"}
    assert export.index_version == "stub-titles-1" and export.dropped == 0 and export.classes == OFFEN
    aliased = next(e for e in export.entries if e.title == "Prüfgesetz § 1")
    assert aliased.aliases == ("§ 1 Prüfgesetz",) and aliased.source == "gesetze-lokal"
    index = export.index()
    assert len(index) == len(open_docs)


async def test_licensed_titles_only_when_the_class_is_named(client):
    both = await client.titles(["lokal-lizenziert", "lokal-offen"])
    assert {e.source_class for e in both.entries} == {"lokal-offen", "lokal-lizenziert"}
    only = await client.titles(["lokal-lizenziert"])
    assert {e.source_class for e in only.entries} == {"lokal-lizenziert"} and len(only.entries) == 2


async def test_the_gateway_cannot_ask_for_titles_of_the_external_class(client, knowledge_stub):
    with pytest.raises(ValueError):
        await client.titles(["extern-gecacht"])
    with pytest.raises(ValueError):
        await client.titles(["lokal-offen", "extern-gecacht"])
    with pytest.raises(ValueError):
        await client.titles([])
    assert knowledge_stub.title_requests == 0


async def test_paging_collects_everything_and_counts_pages(client, knowledge_stub):
    extra = [
        Doc("wiki-lokal", f"extra-{i}", "lokal-offen", SOURCES["wiki-lokal"]["provenance"], None, f"Zusatzartikel {i}", "t")
        for i in range(23)
    ]
    knowledge_stub.extra_titles = extra
    export = await client.titles(OFFEN, page_size=10)
    base = len([d for d in DOCS if d.cls == "lokal-offen"])
    assert len(export.entries) == base + 23 and export.pages == 3 and knowledge_stub.title_requests == 3
    assert len({e.title for e in export.entries}) == len(export.entries)


@pytest.mark.parametrize(
    ("mode", "reason"),
    [("down", "http-503"), ("notfound", "http-404"), ("loop", "bad-title-cursor"), ("noheader", "contract-header")],
)
async def test_an_export_that_cannot_be_completed_is_an_error_not_a_half_index(client, knowledge_stub, mode, reason):
    knowledge_stub.title_mode = mode
    if mode == "loop":
        knowledge_stub.extra_titles = [
            Doc("wiki-lokal", f"e{i}", "lokal-offen", SOURCES["wiki-lokal"]["provenance"], None, f"A{i}", "t") for i in range(12)
        ]
    with pytest.raises(KnowledgeUnavailable) as caught:
        await client.titles(OFFEN, page_size=5)
    assert caught.value.reason == reason


async def test_entries_of_a_class_that_was_not_asked_for_and_unusable_entries_are_dropped(client, knowledge_stub):
    knowledge_stub.title_mode = "leak"
    export = await client.titles(OFFEN)
    assert {e.source_class for e in export.entries} == {"lokal-offen"} and export.dropped >= 1
    knowledge_stub.title_mode = "badentry"
    export = await client.titles(OFFEN)
    assert export.dropped == 2 and all(e.title.strip() for e in export.entries)


# =============================================================== the keeper


class Log(EventLog):
    def __init__(self) -> None:  # noqa: D107 - records instead of writing
        self.lines: list[tuple[str, dict]] = []

    def emit(self, event, request_id="-", **fields):
        self.lines.append((event, fields))


def policy(**clients):
    return parse_policy_text(yaml.safe_dump({"version": 1, "clients": clients}))


def test_classes_come_from_the_clients_that_can_inject():
    cfg = policy(
        a={"sensitivity": "intern", "stages": {"inject": True}, "inject": {"sources": ["lokal-offen"]}},
        b={"sensitivity": "restricted", "stages": {"inject": True}, "inject": {"sources": ["lokal-offen", "lokal-lizenziert"]}},
        off={"sensitivity": "restricted", "inject": {"sources": ["lokal-lizenziert"]}},
        later={"sensitivity": "intern", "may_enable": ["inject"], "inject": {"sources": ["lokal-offen"]}},
        ext={"sensitivity": "intern", "token_secret": "t", "external_fetch": True, "stages": {"inject": True}, "inject": {"sources": ["extern-gecacht"]}},
    )
    assert title_classes_for(cfg) == ("lokal-lizenziert", "lokal-offen")
    only_offen = policy(a={"sensitivity": "intern", "stages": {"inject": True}})
    assert title_classes_for(only_offen) == ("lokal-offen",)
    assert title_classes_for(policy(a={"sensitivity": "intern"})) == ()


async def test_the_keeper_swaps_the_index_into_the_extractor_and_keeps_the_old_one_on_failure(client, knowledge_stub):
    extractor = ConceptExtractor()
    log = Log()
    keeper = TitleIndexKeeper(client, extractor, OFFEN, log, refresh_s=0)
    text = "Erkläre bitte die Kolibri-Rechenmaschine."
    assert extractor.extract(text, allowed_classes=OFFEN) == ()  # patterns only until the export has arrived
    assert await keeper.load_once() is True
    first = extractor.title_index
    assert [c.kind for c in extractor.extract(text, allowed_classes=OFFEN)] == ["title"]
    assert keeper.snapshot()["loaded"] and keeper.snapshot()["entries"] == len(first)

    knowledge_stub.title_mode = "down"
    assert await keeper.load_once() is False
    assert extractor.title_index is first  # what there was stays
    assert keeper.failures == 1 and keeper.snapshot()["last_error"] == "http-503"
    events = [e for e, _ in log.lines]
    assert events == ["titles_loaded", "titles_unavailable"]
    loaded = log.lines[0][1]
    assert loaded["entries"] == len(first) and "Kolibri" not in repr(log.lines)


async def test_the_keeper_loads_in_the_background_retries_and_refreshes(client, knowledge_stub):
    extractor = ConceptExtractor()
    keeper = TitleIndexKeeper(client, extractor, OFFEN, Log(), refresh_s=0.05, retry_s=0.02)
    knowledge_stub.title_mode = "down"
    keeper.start()
    try:
        for _ in range(100):
            if keeper.failures >= 2:
                break
            await asyncio.sleep(0.02)
        assert keeper.failures >= 2 and extractor.title_index is None  # no request waited for it
        knowledge_stub.title_mode = "ok"
        for _ in range(100):
            if keeper.loaded_at is not None:
                break
            await asyncio.sleep(0.02)
        assert extractor.title_index is not None
        before = knowledge_stub.title_requests
        for _ in range(100):
            if knowledge_stub.title_requests > before:
                break
            await asyncio.sleep(0.02)
        assert knowledge_stub.title_requests > before  # refreshed on schedule
    finally:
        await keeper.stop()
    count = knowledge_stub.title_requests
    await asyncio.sleep(0.15)
    assert knowledge_stub.title_requests == count  # stopped


async def test_a_keeper_without_classes_does_nothing(client, knowledge_stub):
    keeper = TitleIndexKeeper(client, ConceptExtractor(), (), Log())
    assert await keeper.load_once() is False
    keeper.start()
    await keeper.stop()
    assert knowledge_stub.title_requests == 0
