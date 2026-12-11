"""Wiring between the stages after the merge of AP-09, AP-10 and AP-16 (redundancy check, ledger, escalation taint)."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

import pytest

from gateway.config import ConfigError, Settings
from gateway.stages.inject.ledger import Ledger
from gateway.stages.inject.redundancy import RedundancyChecker, StageRedundancy, load_config
from gateway.stages.inject.retrieve import Chunk
from gateway.stages.pseudo.taint import REASON_INJECTED, TaintTracker


def _chunk(chunk_id: str, text: str) -> Chunk:
    return Chunk(
        chunk_id=chunk_id, source="s", source_class="lokal-offen", declared_class="lokal-offen", provenance="offen:s", as_of=None,
        title="t", text=text, vector_model=None, vector=None, score=1.0,
    )


NOVEL = "Kolibri Rechenmaschine Lochkartenleser Walzenspeicher Taktgeber Sprungbefehl Registerbank Akkumulator"
COVERED = "Zeppelin Gasventil Ballonhülle Gondelaufhängung Ankertau Steuerruder Höhenflosse Ballastsack Stabilisator"


async def test_the_redundancy_check_drops_what_the_context_holds_and_keeps_the_rest() -> None:
    check = StageRedundancy(RedundancyChecker(load_config()))
    messages = [{"role": "user", "content": f"Hier der Text: {COVERED} {COVERED}"}]
    kept = await check.check([_chunk("kb-7f3a-0001", COVERED), _chunk("kb-7f3a-0002", NOVEL)], messages, user_index=0)
    assert [c.chunk_id for c in kept] == ["kb-7f3a-0002"]


async def test_the_redundancy_check_never_raises_and_then_keeps_everything() -> None:
    class Broken(RedundancyChecker):
        async def check(self, messages: Sequence[Any], chunks: Sequence[Chunk], *, ledger: Any = ()) -> Any:  # type: ignore[override]
            raise RuntimeError("boom")

    check = StageRedundancy(Broken(load_config()))
    chunks = [_chunk("kb-7f3a-0001", COVERED), _chunk("kb-7f3a-0002", NOVEL)]
    kept = await check.check(chunks, [{"role": "user", "content": COVERED}], user_index=0)
    assert [c.chunk_id for c in kept] == ["kb-7f3a-0001", "kb-7f3a-0002"]


async def test_the_escalation_taint_sees_a_licensed_injection_even_without_a_state_store() -> None:
    ledger = Ledger()
    tracker = TaintTracker(None, ledger=ledger)
    assert (await tracker.lookup("c:s")).status == "absent"
    assert await ledger.add_taint("c:s")
    found = await tracker.lookup("c:s")
    assert found.status == "tainted" and found.blocks and found.reason == REASON_INJECTED
    assert (await tracker.lookup("c:other")).status == "absent"


async def test_a_ledger_that_cannot_say_blocks_the_escalation() -> None:
    class Unsure:
        async def is_tainted(self, session: str) -> bool:
            raise OSError("store gone")

    found = await TaintTracker(None, ledger=Unsure()).lookup("c:s")
    assert found.blocks


def test_the_embedding_service_must_be_a_local_target() -> None:
    assert Settings(embed_url="http://127.0.0.1:8081").embed_url == "http://127.0.0.1:8081"
    with pytest.raises(Exception):  # noqa: B017 - pydantic wraps the validator error
        Settings(embed_url="https://api.example.com")


def test_the_embed_settings_come_from_the_environment() -> None:
    s = Settings.from_env({"GATEWAY_EMBED_URL": "http://127.0.0.1:8081", "GATEWAY_EMBED_MODEL": "embed-x"})
    assert s.embed_model == "embed-x"
    assert Settings.from_env({"GATEWAY_EMBED_URL": ""}).embed_url is None
    with pytest.raises(ConfigError):
        Settings.from_env({"GATEWAY_EMBED_URL": "https://api.example.com"})


# --------------------------------------------------------------------------- one repair for both guards (AP-05, AP-06)


def test_the_tool_profile_stays_strict_and_the_answer_profile_completes_the_end() -> None:
    from gateway.stages.repair import repair_json

    for text in ('{"a": [1, 2', '{"a": "x', '{"a": 1,'):
        assert repair_json(text) is None  # a cut-off argument that parses would be a wrong call
        assert repair_json(text, lenient=True) is not None  # the engine said it was done
        assert repair_json(text, allow_close=False, lenient=True) is None  # ... unless it said "length"
    assert repair_json('{"re": "\\d+"}') is None
    assert repair_json('{"re": "\\d+"}', lenient=True).value == {"re": "\\d+"}


def test_the_json_guard_uses_the_shared_repair() -> None:
    from gateway.stages import jsonguard, repair

    assert jsonguard.repair is repair
    value, _text, steps = jsonguard.parse_or_repair('Sure! ```json\n{"a": [1, 2,],}\n``` Anything else?')
    assert value == {"a": [1, 2]} and jsonguard.STEP_PROSE in steps and jsonguard.STEP_TRAILING_COMMA in steps
    assert jsonguard.parse_or_repair('{"a": 1', complete=False) is None
