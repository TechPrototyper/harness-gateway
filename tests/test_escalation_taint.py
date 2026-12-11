"""Session taint (AP-16, DESIGN.md (f) barriers 2 and 3): derived from the request, remembered in the state, unknown means refusal."""

from __future__ import annotations

import json

import pytest

from gateway.restricted_sources import REASON_MARK, REASON_TOOL, REASON_UNAVAILABLE, RestrictedSources, parse_restricted_sources
from gateway.state import StateCrypto, StateStore, load_key_file
from gateway.stages.pseudo.taint import (
    PERSISTENT_REASONS,
    REASON_INJECTED,
    REASON_PROVENANCE_PREFIX,
    SessionTaint,
    TaintTracker,
    derive_request_taint,
)
from tests.conftest import SYNTHETIC_RESTRICTED_SOURCES
from tests.escalation_support import ESCALATE, chat, make_secrets, make_state_key, post, user


@pytest.fixture
def restricted() -> RestrictedSources:
    return parse_restricted_sources(SYNTHETIC_RESTRICTED_SOURCES)


def body(**fields) -> bytes:
    return json.dumps({"model": "m", "messages": [{"role": "user", "content": "Hallo"}], **fields}).encode()


# --------------------------------------------------------------------------- derived from the request


def test_a_clean_request_has_no_taint(restricted):
    assert derive_request_taint(restricted, body()) is None


@pytest.mark.parametrize(
    ("fields", "reason"),
    [
        ({"tools": [{"type": "function", "function": {"name": "synthetic_restricted_search", "parameters": {}}}]}, REASON_TOOL),
        (
            {"messages": [{"role": "assistant", "content": None, "tool_calls": [{"id": "1", "type": "function", "function": {"name": "synthetic_restricted_lookup", "arguments": "{}"}}]}]},
            REASON_TOOL,
        ),
        ({"messages": [{"role": "tool", "name": "synthetic_restricted_x", "content": "x", "tool_call_id": "1"}]}, REASON_TOOL),
        ({"messages": [{"role": "user", "content": "siehe SYNTHETIC-RESTRICTED-MARK im Text"}]}, REASON_MARK),
        ({"messages": [{"role": "user", "content": [{"type": "text", "text": "aus Synthetic-Restricted-Source"}]}]}, REASON_MARK),
        ({"messages": [{"role": "user", "content": "Quelle: lizenziert:irgendeine-quelle@2026"}]}, REASON_PROVENANCE_PREFIX),
    ],
)
def test_the_request_shows_its_own_taint(restricted, fields, reason):
    assert derive_request_taint(restricted, body(**fields)) == reason


def test_the_taint_is_also_found_outside_the_messages(restricted):
    """AP-04 reads tool names and message text; the guard also reads tool descriptions and schemas."""
    tool = {"type": "function", "function": {"name": "lookup", "description": "Sucht in synthetic-restricted-source", "parameters": {}}}
    assert restricted.request_taint(json.loads(body(tools=[tool]))) is None  # the old reading misses it
    assert derive_request_taint(restricted, body(tools=[tool])) == REASON_MARK
    schema = {"type": "json_schema", "json_schema": {"name": "x", "schema": {"type": "object", "description": "lizenziert:quelle"}}}
    assert derive_request_taint(restricted, body(response_format=schema)) == REASON_PROVENANCE_PREFIX


def test_the_model_name_is_not_content(restricted):
    assert derive_request_taint(restricted, body(model="synthetic-restricted-source")) is None


def test_an_unreadable_body_and_an_unusable_configuration_count_as_taint(restricted, tmp_path):
    assert derive_request_taint(restricted, b"not json") == REASON_UNAVAILABLE
    assert derive_request_taint(restricted, b"[1, 2]") == REASON_UNAVAILABLE
    missing = RestrictedSources(status="missing", detail="file not found")
    assert derive_request_taint(missing, body()) == REASON_UNAVAILABLE


# --------------------------------------------------------------------------- remembered in the state


@pytest.fixture
async def store(tmp_path):
    crypto = StateCrypto(load_key_file(str(make_state_key(tmp_path))))
    async with await StateStore.open(tmp_path / "state.sqlite3", crypto) as opened:
        yield opened


def tracker_for(store: StateStore | None, *, required: bool = True) -> TaintTracker:
    async def opener():
        return store

    return TaintTracker(opener, required=required)


async def test_a_recorded_taint_blocks_the_session_for_good(store):
    tracker = tracker_for(store)
    assert (await tracker.lookup("s1")).status == "clean"
    assert await tracker.record("s1", REASON_TOOL) is True
    found = await tracker.lookup("s1")
    assert found == SessionTaint("tainted", REASON_TOOL) and found.blocks
    assert (await tracker.lookup("s2")).status == "clean"  # other sessions are not touched
    assert await tracker.record("s1", REASON_MARK) is True  # idempotent, the first reason stays
    assert (await tracker.lookup("s1")).reason == REASON_TOOL


async def test_the_unusable_configuration_is_never_stored(store):
    tracker = tracker_for(store)
    assert REASON_UNAVAILABLE not in PERSISTENT_REASONS
    assert await tracker.record("s1", REASON_UNAVAILABLE) is False
    assert (await tracker.lookup("s1")).status == "clean"  # repairing the file frees the session


async def test_an_injected_licensed_chunk_taints_the_session(store):
    tracker = tracker_for(store)
    assert await tracker.record_injection("s1", ["lokal-offen"]) is False
    assert (await tracker.lookup("s1")).status == "clean"
    assert await tracker.record_injection("s1", ["lokal-offen", "lokal-lizenziert"]) is True
    assert await tracker.lookup("s1") == SessionTaint("tainted", REASON_INJECTED)


async def test_state_that_is_configured_but_cannot_answer_is_unknown_never_clean(store, monkeypatch):
    assert (await tracker_for(None).lookup("s1")) == SessionTaint("unknown", "state_unavailable")

    async def broken(session):
        raise RuntimeError("database is gone")

    monkeypatch.setattr(store, "taints", broken)
    found = await tracker_for(store).lookup("s1")
    assert found.status == "unknown" and found.blocks

    async def failing_opener():
        raise OSError("no key")

    assert (await TaintTracker(failing_opener).lookup("s1")).status == "unknown"


async def test_without_any_state_the_request_is_the_only_source():
    tracker = TaintTracker(None)
    found = await tracker.lookup("s1")
    assert found.status == "absent" and not found.blocks
    assert await tracker.record("s1", REASON_TOOL) is False


# --------------------------------------------------------------------------- in the gateway


def test_a_session_tainted_by_an_ordinary_request_cannot_escalate_later_without_any_telltale_text(escalation_gateway, cloud_stub):
    headers = {**ESCALATE, "X-Gateway-Session": "s-taint"}
    ordinary = {"X-Inference-Client-Id": "cloudy", "X-Gateway-Session": "s-taint"}
    # 1. a normal request touches a restricted tool: nothing is escalated, but the session is marked
    tainting = chat(("user", "Suche etwas."), tools=[{"type": "function", "function": {"name": "synthetic_restricted_search", "parameters": {"type": "object"}}}])
    assert post(escalation_gateway, tainting, ordinary).status_code == 200
    # 2. a later request of the same session is clean text, yet it may not leave
    response = post(escalation_gateway, user("Formuliere eine höfliche Absage an Maria Schneider."), headers)
    assert response.status_code == 403 and response.json()["error"]["code"] == "escalation_blocked_licensed"
    assert not [r for r in cloud_stub.chat_requests if r.json.get("model") == "cloud-a"]
    # 3. another session of the same client is not affected
    other = post(escalation_gateway, user("Formuliere eine höfliche Absage an Maria Schneider."), {**ESCALATE, "X-Gateway-Session": "s-other"})
    assert other.status_code == 200


async def test_an_injection_recorded_in_the_state_locks_the_session(escalation_gateway, cloud_stub):
    """What the injection stage (AP-10) will call after it inserted a chunk of class lokal-lizenziert: the taint is in the state
    file (written here by a second connection with the gateway's key), the request of the session shows nothing."""
    from gateway.stages.pseudo.mask import session_key
    from gateway.state import resolve_state_path

    settings = escalation_gateway.settings
    crypto = StateCrypto(load_key_file(settings.state_key_file))
    async with await StateStore.open(resolve_state_path(None, settings.data_dir), crypto) as store:
        assert await TaintTracker(lambda: _opened(store)).record_injection(session_key("cloudy", "s-inject", {}), ["lokal-lizenziert"])
    headers = {**ESCALATE, "X-Gateway-Session": "s-inject"}
    response = post(escalation_gateway, user("Formuliere eine höfliche Absage an Maria Schneider."), headers)
    assert response.status_code == 403 and response.json()["error"]["code"] == "escalation_blocked_licensed"
    assert not [r for r in cloud_stub.chat_requests if r.json.get("model") == "cloud-a"]


async def _opened(store):
    return store
