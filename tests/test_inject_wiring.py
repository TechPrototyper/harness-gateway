"""AP-10 in the transport core: working protocol and knowledge block on real sockets (gateway, engine stub, knowledge stub)."""

from __future__ import annotations

import json
import time
from collections.abc import Callable, Iterator
from pathlib import Path

import httpx
import pytest
import yaml

from gateway.config import parse_policy_text
from gateway.optout import process_request
from gateway.stages.inject.insert import BLOCK_HEAD, BLOCK_TAIL
from gateway.state import StateCrypto, StateStore, generate_key_file, load_key_file, resolve_state_path
from tests.gateway_server import GatewayThread
from tests.stubs.knowledge_stub import KnowledgeStub

POLICY = parse_policy_text(
    yaml.safe_dump(
        {
            "version": 1,
            "clients": {
                "agent": {
                    "sensitivity": "intern",
                    "stages": {"inject": True, "protocol": True, "toolguard": False},
                    "inject": {"sources": ["lokal-offen"]},
                },
                "inject-only": {"sensitivity": "intern", "stages": {"inject": True, "toolguard": False}},
                "protocol-only": {"sensitivity": "intern", "stages": {"protocol": True, "toolguard": False}},
                "keeper": {
                    "sensitivity": "intern",
                    "stages": {"inject": True, "toolguard": False},
                    "inject": {"sources": ["lokal-offen"], "history": "keep"},
                },
                "lizenz": {
                    "sensitivity": "restricted",
                    "stages": {"inject": True, "toolguard": False},
                    "inject": {"sources": ["lokal-offen", "lokal-lizenziert"]},
                },
                "plain": {"sensitivity": "intern", "stages": {"toolguard": False}},
                "cloudy": {
                    "sensitivity": "intern",
                    "token_secret": "wiring-secret",
                    "stages": {"inject": True, "protocol": True, "toolguard": False},
                    "cloud": {"mode": "on-request", "models": ["cloud-a"], "allow_public": False},
                },
            },
        }
    )
)
KOLIBRI = "Erkläre bitte die Kolibri-Rechenmaschine."
LICENSED = "Was sagt die Kommentierung zu § 1 Prüfgesetz?"


@pytest.fixture
def knowledge_stub() -> Iterator[KnowledgeStub]:
    with KnowledgeStub() as stub:
        yield stub  # type: ignore[misc]


@pytest.fixture
def inject_gateway(make_gateway: Callable[..., GatewayThread], knowledge_stub: KnowledgeStub) -> Callable[..., GatewayThread]:
    def factory(**overrides) -> GatewayThread:
        gateway = make_gateway(policy=POLICY, knowledge_url=knowledge_stub.url, titles_refresh_s=0, **overrides)
        wait_for_titles(gateway)
        return gateway

    return factory


def wait_for_titles(gateway: GatewayThread, timeout: float = 10.0) -> None:
    deadline = time.monotonic() + timeout
    while gateway.gw.titles is None or gateway.gw.titles.loaded_at is None:
        if time.monotonic() > deadline:
            raise AssertionError("the title index was not loaded")
        time.sleep(0.02)


def chat(url: str, messages: list, client: str, *, stream: bool = False, headers: dict | None = None, model: str = "stub-model") -> httpx.Response:
    body = json.dumps({"model": model, "stream": stream, "messages": messages}).encode()
    hdr = {"Content-Type": "application/json", "X-Inference-Client-Id": client, **(headers or {})}
    return httpx.post(url + "/v1/chat/completions", content=body, headers=hdr, timeout=30)


def user(text: str) -> dict:
    return {"role": "user", "content": text}


def tool_step(i: int) -> list[dict]:
    return [
        {"role": "assistant", "content": None, "tool_calls": [{"id": f"c{i}", "type": "function", "function": {"name": "f", "arguments": "{}"}}]},
        {"role": "tool", "tool_call_id": f"c{i}", "content": f"Ergebnis {i}"},
    ]


def upstream_messages(engine_stub, index: int = -1) -> list:
    return engine_stub.chat_requests[index].json["messages"]


# =============================================================== the request as the engine sees it


def test_protocol_and_knowledge_block_reach_the_engine_and_the_client_is_told(inject_gateway, engine_stub):
    gateway = inject_gateway()
    response = chat(gateway.url, [{"role": "system", "content": "Du bist Hermes."}, user(KOLIBRI)], "agent")
    assert response.status_code == 200
    messages = upstream_messages(engine_stub)
    assert messages[0]["role"] == "system" and messages[0]["content"].startswith("Du bist Hermes.\n\nWorking protocol (applies to every task):")
    content = messages[1]["content"]
    assert content.startswith(BLOCK_HEAD) and content.endswith(BLOCK_TAIL + "\n\n" + KOLIBRI) and "Kolibri-Rechenmaschine" in content
    applied = response.headers["x-gateway-applied"]
    assert "protocol=on" in applied and "inject=on" not in applied and "inject=0" not in applied
    assert any(part.startswith("inject=") and part != "inject=0" for part in applied.split("; "))
    # the extension field is unchanged by all of this, and the engine got a body it could parse (Content-Length)
    assert response.json()["gateway"]["escalated"] is False


def test_the_knowledge_block_alone_and_the_protocol_alone(inject_gateway, engine_stub):
    gateway = inject_gateway()
    chat(gateway.url, [{"role": "system", "content": "S"}, user(KOLIBRI)], "inject-only")
    messages = upstream_messages(engine_stub)
    assert messages[0]["content"] == "S" and messages[1]["content"].startswith(BLOCK_HEAD)
    chat(gateway.url, [{"role": "system", "content": "S"}, user(KOLIBRI)], "protocol-only")
    messages = upstream_messages(engine_stub)
    assert "Working protocol" in messages[0]["content"] and messages[1]["content"] == KOLIBRI


def test_a_client_without_the_stages_is_forwarded_byte_for_byte(inject_gateway, engine_stub, knowledge_stub):
    gateway = inject_gateway()
    body = json.dumps({"model": "stub-model", "messages": [{"role": "system", "content": "S"}, user(KOLIBRI)]}).encode()
    httpx.post(gateway.url + "/v1/chat/completions", content=body, headers={"Content-Type": "application/json", "X-Inference-Client-Id": "plain"}, timeout=30)
    assert engine_stub.chat_requests[-1].body == body
    assert knowledge_stub.search_requests == []


@pytest.mark.parametrize("headers", [{"X-Gateway-Bypass": "all"}, {"X-Gateway-Disable": "inject, protocol"}])
def test_bypass_and_disable_leave_the_body_untouched(inject_gateway, engine_stub, knowledge_stub, headers):
    gateway = inject_gateway()
    body = json.dumps({"model": "stub-model", "messages": [{"role": "system", "content": "S"}, user(KOLIBRI)]}).encode()
    response = httpx.post(
        gateway.url + "/v1/chat/completions",
        content=body,
        headers={"Content-Type": "application/json", "X-Inference-Client-Id": "agent", **headers},
        timeout=30,
    )
    assert response.status_code == 200 and engine_stub.chat_requests[-1].body == body
    assert knowledge_stub.search_requests == []


def test_an_escalation_is_neither_routed_nor_enriched():
    resolution, _ = process_request(
        POLICY,
        headers={"X-Inference-Client-Id": "cloudy", "X-Gateway-Escalate": "cloud-a", "Authorization": "Bearer t"},
        body=json.dumps({"model": "m", "messages": [user(KOLIBRI)]}).encode(),
        tokens=_Tokens(),
    )
    assert resolution.escalation is not None and resolution.stages.inject and resolution.stages.protocol
    from gateway.stages.enrich import ChatEnricher
    from gateway.stages.protocol import ProtocolStage

    assert ChatEnricher(ProtocolStage(), object()).wants(resolution) == (False, False)  # type: ignore[arg-type]


class _Tokens:
    def verify(self, secret, presented):
        return True


# =============================================================== tool loop, loss of state


def test_tool_loop_through_the_gateway_has_a_byte_identical_prefix_and_one_search(inject_gateway, engine_stub, knowledge_stub):
    gateway = inject_gateway()
    messages = [{"role": "system", "content": "S"}, user(KOLIBRI)]
    sent = []
    for step in range(10):
        response = chat(gateway.url, messages, "agent", stream=True)
        assert response.status_code == 200
        sent.append(engine_stub.chat_requests[-1].body)
        messages = messages + tool_step(step)
    first_user = json.dumps(upstream_messages(engine_stub, -10)[1], ensure_ascii=False).encode()
    prefix_end = sent[0].index(first_user) + len(first_user)
    prefix = sent[0][:prefix_end]
    assert prefix.count(BLOCK_HEAD.encode()) == 1
    for body in sent:
        assert body.startswith(prefix)  # model, system message (with the protocol) and the user turn, byte for byte
    assert len(knowledge_stub.search_requests) == 1
    # every later step is a ledger hit: the log says so, with counts only
    lines = [json.loads(line) for line in Path(gateway.gw.log.path).read_text().splitlines()]
    enrich = [line for line in lines if line.get("ev") == "enrich"]
    assert [e["ledger"] for e in enrich] == ["miss"] + ["hit"] * 9


def test_the_ledger_survives_a_restart_and_a_lost_state_file_only_costs_a_search(
    inject_gateway, engine_stub, knowledge_stub, tmp_path
):
    key_file = tmp_path / "keys" / "state.key"
    generate_key_file(key_file)
    options = {"state_key_file": str(key_file), "data_dir": str(tmp_path / "data")}
    messages = [{"role": "system", "content": "S"}, user(KOLIBRI)] + tool_step(0)

    first = inject_gateway(**options)
    chat(first.url, messages, "agent", headers={"X-Gateway-Session": "s-1"})
    before = upstream_messages(engine_stub)[1]
    first.stop()
    assert len(knowledge_stub.search_requests) == 1

    second = inject_gateway(**options)  # a new process: the ledger comes from the sealed state file
    chat(second.url, messages, "agent", headers={"X-Gateway-Session": "s-1"})
    assert upstream_messages(engine_stub)[1] == before
    assert len(knowledge_stub.search_requests) == 1
    second.stop()

    state_dir = tmp_path / "data"
    for file in state_dir.iterdir():
        file.unlink()  # the state is gone
    third = inject_gateway(**options)
    response = chat(third.url, messages, "agent", headers={"X-Gateway-Session": "s-1"})
    assert response.status_code == 200 and upstream_messages(engine_stub)[1] == before
    assert len(knowledge_stub.search_requests) == 2


def test_without_a_state_key_the_ledger_lives_in_memory(inject_gateway, engine_stub, knowledge_stub):
    gateway = inject_gateway()
    messages = [user(KOLIBRI)]
    chat(gateway.url, messages, "agent")
    chat(gateway.url, messages + tool_step(0), "agent")
    assert len(knowledge_stub.search_requests) == 1
    status = httpx.get(gateway.url + "/_gw/status").json()
    assert status["inject"]["ledger"]["backend"] == "memory" and status["inject"]["titles"]["loaded"] is True


# =============================================================== history, taint


def test_history_keep_per_client_and_drop_by_default(inject_gateway, engine_stub):
    gateway = inject_gateway()
    for who, kept in (("inject-only", False), ("keeper", True)):
        turn1 = [user(KOLIBRI)]
        chat(gateway.url, turn1, who, headers={"X-Gateway-Session": who})
        first = upstream_messages(engine_stub)[0]
        chat(gateway.url, turn1 + [{"role": "assistant", "content": "ok"}, user("Was sagt das Prüfgesetz § 1 zum Ersatz?")], who, headers={"X-Gateway-Session": who})
        second = upstream_messages(engine_stub)
        assert (second[0] == first) is kept
        assert second[2]["content"].startswith(BLOCK_HEAD)


def test_a_licensed_passage_taints_the_session_in_the_sealed_state(inject_gateway, engine_stub, tmp_path):
    key_file = tmp_path / "keys" / "state.key"
    generate_key_file(key_file)
    options = {"state_key_file": str(key_file), "data_dir": str(tmp_path / "data")}
    gateway = inject_gateway(**options)
    chat(gateway.url, [user(LICENSED)], "lizenz", headers={"X-Gateway-Session": "s-9"})
    content = upstream_messages(engine_stub)[0]["content"]
    assert "Kommentierung" in content and content.startswith(BLOCK_HEAD)
    gateway.stop()

    async def check() -> bool:
        store = await StateStore.open(resolve_state_path(None, options["data_dir"]), StateCrypto(load_key_file(key_file)))
        try:
            return await store.is_tainted("lizenz:s-9", "restricted")
        finally:
            await store.close()

    import asyncio

    assert asyncio.run(check()) is True


# =============================================================== failures never fail the request


def test_a_dead_adapter_does_not_fail_the_request_and_is_visible_in_the_log(inject_gateway, engine_stub, knowledge_stub):
    gateway = inject_gateway()
    knowledge_stub.forced_modes = {"down": ""}
    response = chat(gateway.url, [user(KOLIBRI)], "agent")
    assert response.status_code == 200 and upstream_messages(engine_stub)[-1]["content"] == KOLIBRI
    assert "protocol=on" in response.headers["x-gateway-applied"] and "inject=0" in response.headers["x-gateway-applied"]
    lines = [json.loads(line) for line in Path(gateway.gw.log.path).read_text().splitlines()]
    enrich = [line for line in lines if line.get("ev") == "enrich"]
    assert enrich[-1]["search"] == "unavailable" and enrich[-1]["search_error"] == "http-503"
    assert httpx.get(gateway.url + "/_gw/metrics").text.count('gw_inject_total{outcome="unavailable"} 1') == 1


def test_without_a_title_index_the_gateway_still_serves_with_patterns_only(inject_gateway, engine_stub, knowledge_stub, make_gateway):
    knowledge_stub.title_mode = "notfound"  # an adapter of the first contract revision
    gateway = make_gateway(policy=POLICY, knowledge_url=knowledge_stub.url, titles_refresh_s=0)
    deadline = time.monotonic() + 10
    while gateway.gw.titles.failures == 0 and time.monotonic() < deadline:
        time.sleep(0.02)
    response = chat(gateway.url, [user(KOLIBRI)], "agent")
    assert response.status_code == 200 and upstream_messages(engine_stub)[-1]["content"] == KOLIBRI  # a title needs the index
    titles = httpx.get(gateway.url + "/_gw/status").json()["inject"]["titles"]
    assert titles["loaded"] is False and titles["last_error"] == "http-404"
    chat(gateway.url, [user("Was regelt § 823 BGB?")], "agent")  # a norm is a pattern: searched without titles
    assert knowledge_stub.search_requests and knowledge_stub.search_requests[-1].json["query"] == "§ 823 BGB"


def test_no_text_in_the_log_or_in_the_metrics(inject_gateway, engine_stub):
    gateway = inject_gateway()
    chat(gateway.url, [{"role": "system", "content": "Streng geheimer Systemtext"}, user(KOLIBRI)], "agent")
    log = Path(gateway.gw.log.path).read_text()
    metrics = httpx.get(gateway.url + "/_gw/metrics").text + httpx.get(gateway.url + "/_gw/status").text
    for needle in ("Kolibri", "Zahnrad", "Kurbel", "Rechenmaschine", "geheimer", "Working protocol", "Referenzwissen"):
        assert needle not in log and needle not in metrics, needle
    assert '"ev": "enrich"' in log
