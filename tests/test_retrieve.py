"""AP-07: knowledge adapter client, tested against the contract stub (no cluster, no network)."""

from __future__ import annotations

import ast
import ipaddress
import json
import logging
import re
import socket
from collections.abc import Iterator
from pathlib import Path

import httpcore
import httpx
import pytest

from gateway.config import Settings
from gateway.policy import ClientPolicy, InjectPolicy
from gateway.stages.inject.retrieve import (
    ExternalTargetError,
    KnowledgeClient,
    KnowledgeUnavailable,
    TaintResult,
    allowed_classes,
    contract_sensitivity,
    parse_chunk,
    usable_classes,
    validate_local_url,
)
from tests.stubs.knowledge_stub import DOCS, REDIRECT_TARGET, KnowledgeStub

REPO_ROOT = Path(__file__).resolve().parent.parent

OFFEN = ClientPolicy(sensitivity="intern", inject=InjectPolicy(sources=("lokal-offen",)))
LIZENZIERT = ClientPolicy(sensitivity="restricted", inject=InjectPolicy(sources=("lokal-offen", "lokal-lizenziert")))
EXTERN = ClientPolicy(
    sensitivity="intern",
    inject=InjectPolicy(sources=("lokal-offen", "extern-gecacht")),
    external_fetch=True,
    token_secret="extern-token",
)
ALLE = ClientPolicy(
    sensitivity="intern",
    inject=InjectPolicy(sources=("lokal-offen", "lokal-lizenziert", "extern-gecacht")),
    external_fetch=True,
    token_secret="extern-token",
)

Q_GESETZ = "Prüfmaschine Schaden Ersatz Prüfläufe"
Q_KOLIBRI = "Kolibri-Rechenmaschine Zahnrad Kommentierung Prüfgesetz Erfinder"
Q_EXTERN = "Prüfhalle gecachte Meldung Prüfmaschine"
LICENSED_TEXT = next(d.text for d in DOCS if d.doc == "kommentar-1")


@pytest.fixture
def knowledge_stub() -> Iterator[KnowledgeStub]:
    with KnowledgeStub() as stub:
        yield stub  # type: ignore[misc]


@pytest.fixture
async def client(knowledge_stub: KnowledgeStub) -> Iterator[KnowledgeClient]:
    async with KnowledgeClient(knowledge_stub.url) as c:
        yield c  # type: ignore[misc]


@pytest.fixture
def connects(monkeypatch: pytest.MonkeyPatch) -> list[object]:
    """Every address a socket connects to while the test runs."""
    seen: list[object] = []
    real = socket.socket.connect

    def spy(self: socket.socket, address: object) -> None:
        seen.append(address)
        return real(self, address)  # type: ignore[arg-type]

    monkeypatch.setattr(socket.socket, "connect", spy)
    return seen


def assert_only_loopback(seen: list[object]) -> None:
    assert seen, "expected at least one connection to the stub"
    for address in seen:
        host = address[0] if isinstance(address, tuple) else str(address)
        assert ipaddress.ip_address(host).is_loopback, f"connection left the loopback network: {address!r}"


# --------------------------------------------------------------------------- target validation


@pytest.mark.parametrize(
    "url",
    [
        "http://127.0.0.1:8300",
        "http://[::1]:8300/",
        "http://localhost",
        "http://10.0.0.246:8300",
        "http://192.168.1.5",
        "http://knowledge-adapter:8300",
        "http://knowledge-adapter.llm.svc.cluster.local:8300",
        "http://knowledge-adapter.llm.svc",
        "https://litellm.example.internal",
    ],
)
def test_local_urls_are_accepted(url: str) -> None:
    assert validate_local_url(url) == url.rstrip("/")


@pytest.mark.parametrize(
    "url",
    [
        "http://8.8.8.8",
        "http://example.com",
        "https://api.openai.com/v1",
        "http://[2606:4700::1111]/",
        "http://10.0.0.1.evil.com",
        "http://localhost.evil.com",
        "http://2130706433",  # decimal spelling of 127.0.0.1: refuse what a reader cannot classify
        "http://0.0.0.0:8300",
        "http://127.0.0.1:18000",  # reserved: eval proxy
        "http://127.0.0.1:18102",
        "http://127.0.0.1:18104",
        "ftp://localhost",
        "http://user:secret@localhost",
        "http://localhost?x=1",
        "localhost:8300",
        "",
    ],
)
def test_external_or_unclassifiable_urls_are_rejected(url: str) -> None:
    with pytest.raises(ExternalTargetError):
        validate_local_url(url)


def test_client_construction_rejects_external_target() -> None:
    with pytest.raises(ExternalTargetError):
        KnowledgeClient("https://example.com")


async def test_request_to_another_host_is_refused(client: KnowledgeClient) -> None:
    # even if some code asked the underlying client for another host, the hook refuses it
    with pytest.raises(ExternalTargetError):
        await client._send("GET", "http://203.0.113.9/x")


# --------------------------------------------------------------------------- rights from the policy


def test_allowed_classes_follow_the_policy() -> None:
    assert allowed_classes(OFFEN) == ("lokal-offen",)
    assert allowed_classes(LIZENZIERT) == ("lokal-offen", "lokal-lizenziert")
    assert allowed_classes(EXTERN) == ("lokal-offen", "extern-gecacht")


def test_taint_removes_external_class() -> None:
    assert allowed_classes(EXTERN, taints=("restricted",)) == ("lokal-offen",)
    assert allowed_classes(EXTERN, taints=("confidential",)) == ("lokal-offen",)


def test_header_can_only_tighten_and_then_removes_external_class() -> None:
    assert allowed_classes(EXTERN, requested_sensitivity="confidential") == ("lokal-offen",)
    assert allowed_classes(EXTERN, requested_sensitivity="restricted") == ("lokal-offen",)
    assert allowed_classes(EXTERN, requested_sensitivity="public") == ("lokal-offen", "extern-gecacht")


def test_confidential_lock_holds_even_for_unvalidated_policy_objects() -> None:
    # model_construct skips validation: the lock must still hold (enforced at the effective-rights method)
    bypass = ClientPolicy.model_construct(
        sensitivity="confidential",
        inject=InjectPolicy(sources=("lokal-offen", "extern-gecacht")),
        external_fetch=True,
        token_secret="x",
    )
    assert allowed_classes(bypass) == ("lokal-offen",)
    restricted = ClientPolicy.model_construct(
        sensitivity="restricted",
        inject=InjectPolicy(sources=("extern-gecacht",)),
        external_fetch=True,
        token_secret="x",
    )
    assert allowed_classes(restricted) == ()


# --------------------------------------------------------------------------- contract against the stub


async def test_search_returns_only_permitted_classes(client: KnowledgeClient, knowledge_stub: KnowledgeStub) -> None:
    result = await client.search(Q_KOLIBRI, policy=OFFEN, k=10, request_id="req-1")
    assert result.hits
    assert {h.source_class for h in result.hits} == {"lokal-offen"}
    assert result.taints == ()
    assert result.violations == ()
    sent = knowledge_stub.search_requests[0]
    assert sent.json["classes"] == ["lokal-offen"]
    assert sent.json["allow_external"] is False
    assert sent.json["sensitivity"] == "intern"
    assert sent.headers["x-request-id"] == "req-1"
    assert result.diagnostics["external"] == "not-requested"


async def test_hits_are_sorted_and_carry_all_contract_fields(client: KnowledgeClient) -> None:
    result = await client.search(Q_GESETZ, policy=OFFEN, k=5)
    scores = [h.score for h in result.hits]
    assert scores == sorted(scores, reverse=True)
    top = result.hits[0]
    assert top.chunk_id.startswith("gesetze-lokal:")
    assert top.provenance.startswith("offen:")
    assert top.as_of == "2026-11"
    assert top.source == "gesetze-lokal" and top.title and top.text


async def test_k_limits_the_hits(client: KnowledgeClient) -> None:
    result = await client.search(Q_KOLIBRI, policy=ALLE, k=1)
    assert len(result.hits) == 1


async def test_licensed_hit_taints_the_session(client: KnowledgeClient) -> None:
    result = await client.search(Q_KOLIBRI, policy=LIZENZIERT, k=10)
    assert any(h.source_class == "lokal-lizenziert" for h in result.hits)
    assert result.taints == ("restricted",)
    assert all(h.provenance.startswith("lizenziert:") for h in result.hits if h.source_class == "lokal-lizenziert")


async def test_policy_without_licensed_class_never_sees_licensed_chunks(
    client: KnowledgeClient, knowledge_stub: KnowledgeStub
) -> None:
    result = await client.search(Q_KOLIBRI, policy=OFFEN, k=10)
    assert all(h.source != "licensed-stub" for h in result.hits)
    assert "lokal-lizenziert" not in knowledge_stub.search_requests[0].json["classes"]


async def test_vectors_only_on_request_and_model_bound(client: KnowledgeClient) -> None:
    without = await client.search(Q_GESETZ, policy=OFFEN, k=3)
    assert all(h.vector is None for h in without.hits)
    with_vec = await client.search(Q_GESETZ, policy=OFFEN, k=3, with_vectors=True)
    top = with_vec.hits[0]
    assert top.vector is not None and top.vector_model == "embeddinggemma-300m"
    assert top.vector_compatible("embeddinggemma-300m")
    assert not top.vector_compatible("qwen3-embed-8b")
    assert not top.vector_compatible(None)
    # a corpus without vectors never claims compatibility
    wiki = next(h for h in (await client.search("Kolibri Zahnrad", policy=OFFEN, k=5, with_vectors=True)).hits
                if h.source == "wiki-lokal")
    assert wiki.vector is None and wiki.vector_model is None and not wiki.vector_compatible("embeddinggemma-300m")


async def test_source_filter(client: KnowledgeClient) -> None:
    result = await client.search(Q_KOLIBRI, policy=OFFEN, k=10, sources=["wiki-lokal"])
    assert result.hits and {h.source for h in result.hits} == {"wiki-lokal"}


async def test_empty_domain_index_is_reported_not_an_error(client: KnowledgeClient) -> None:
    result = await client.search("Prüfgesetz Schaden", policy=OFFEN, k=5)
    assert "domain-recht" in result.diagnostics["sources_empty"]
    infos = {s.id: s for s in await client.sources()}
    assert infos["domain-recht"].status == "empty" and infos["domain-recht"].chunks == 0


async def test_no_permitted_class_means_no_call(client: KnowledgeClient, knowledge_stub: KnowledgeStub) -> None:
    nothing = ClientPolicy.model_construct(
        sensitivity="restricted", inject=InjectPolicy(sources=("extern-gecacht",)), external_fetch=True, token_secret="x"
    )
    result = await client.search(Q_EXTERN, policy=nothing)
    assert result.hits == () and result.classes == ()
    blank = await client.search("   ", policy=OFFEN)
    assert blank.hits == ()
    assert len(knowledge_stub.search_requests) == 0


async def test_sources_listing(client: KnowledgeClient) -> None:
    infos = await client.sources()
    by_id = {s.id: s for s in infos}
    assert by_id["gesetze-lokal"].vector_dim == 768 and by_id["gesetze-lokal"].status == "ok"
    assert by_id["licensed-stub"].source_class == "lokal-lizenziert"
    assert usable_classes(infos) == {"lokal-offen", "lokal-lizenziert", "extern-gecacht"}


# --------------------------------------------------------------------------- restricted lock and external access


async def test_external_class_needs_policy_and_no_taint(client: KnowledgeClient, knowledge_stub: KnowledgeStub) -> None:
    allowed = await client.search(Q_EXTERN, policy=EXTERN, k=5)
    assert any(h.source_class == "extern-gecacht" for h in allowed.hits)
    assert knowledge_stub.search_requests[-1].json["allow_external"] is True
    assert allowed.diagnostics["external"] == "cache-hit"


@pytest.mark.parametrize("taints", [("restricted",), ("confidential",), ("restricted", "confidential")])
async def test_tainted_session_never_reaches_the_fetcher(
    client: KnowledgeClient, knowledge_stub: KnowledgeStub, taints: tuple[str, ...]
) -> None:
    result = await client.search(Q_EXTERN + " MODE:fetch", policy=EXTERN, k=5, taints=taints)
    sent = knowledge_stub.search_requests[-1].json
    assert sent["allow_external"] is False and "extern-gecacht" not in sent["classes"]
    assert sent["taint"] == sorted(taints)
    assert all(h.source_class != "extern-gecacht" for h in result.hits)
    assert knowledge_stub.fetcher_calls == []


@pytest.mark.parametrize(
    ("sensitivity", "wire"), [("confidential", "mandat"), ("mandat", "mandat"), ("restricted", "restricted")]
)
async def test_locked_sensitivity_never_reaches_the_fetcher(
    client: KnowledgeClient, knowledge_stub: KnowledgeStub, sensitivity: str, wire: str
) -> None:
    # Contract 1 names the class ``confidential`` ``mandat`` on the wire (adapters of contract 1 know only that name).
    await client.search(Q_EXTERN + " MODE:fetch", policy=EXTERN, k=5, requested_sensitivity=sensitivity)
    sent = knowledge_stub.search_requests[-1].json
    assert sent["allow_external"] is False and sent["sensitivity"] == wire
    assert knowledge_stub.fetcher_calls == []


@pytest.mark.parametrize(("sensitivity", "wire"), [("public", "public"), ("intern", "intern"), ("confidential", "mandat")])
async def test_the_wire_name_of_a_policy_sensitivity_follows_contract_1(
    knowledge_stub: KnowledgeStub, sensitivity: str, wire: str
) -> None:
    policy = ClientPolicy(sensitivity=sensitivity, inject=InjectPolicy(sources=("lokal-offen",)))
    async with KnowledgeClient(knowledge_stub.url) as client:
        await client.search(Q_EXTERN, policy=policy, k=5)
    assert knowledge_stub.search_requests[-1].json["sensitivity"] == wire
    assert contract_sensitivity(sensitivity) == wire


async def test_fetch_on_cache_miss_is_cached_and_recorded(client: KnowledgeClient, knowledge_stub: KnowledgeStub) -> None:
    first = await client.search("Prüfhalle frisch abgerufene Meldung MODE:fetch", policy=EXTERN, k=5)
    assert first.diagnostics["external"] == "fetched"
    assert len(knowledge_stub.fetcher_calls) == 1
    again = await client.search("Prüfhalle frisch abgerufene Meldung", policy=EXTERN, k=5)
    assert any(h.chunk_id == "extern-cache:ext-neu#0" for h in again.hits)
    assert again.diagnostics["external"] == "cache-hit"
    assert len(knowledge_stub.fetcher_calls) == 1  # served from the cache, no second fetch


async def test_the_stub_adapter_itself_refuses_external_for_tainted_requests(knowledge_stub: KnowledgeStub) -> None:
    body = {
        "query": "Prüfhalle", "k": 3, "classes": ["extern-gecacht"], "allow_external": True,
        "taint": ["restricted"], "sensitivity": "intern",
    }
    async with httpx.AsyncClient(base_url=knowledge_stub.url) as raw:
        response = await raw.post("/search", json=body)
    assert response.status_code == 403
    assert response.json()["error"]["code"] == "forbidden_class"
    assert knowledge_stub.fetcher_calls == []


async def test_stub_rejects_unknown_and_missing_fields(knowledge_stub: KnowledgeStub) -> None:
    async with httpx.AsyncClient(base_url=knowledge_stub.url) as raw:
        extra = await raw.post("/search", json={"query": "x", "k": 1, "classes": ["lokal-offen"], "allow_external": False,
                                                "taint": [], "sensitivity": "intern", "surprise": 1})
        missing = await raw.post("/search", json={"query": "x"})
    assert extra.status_code == 400 and missing.status_code == 400


# --------------------------------------------------------------------------- strict reading of answers


async def test_adapter_that_ignores_classes_is_filtered_by_the_client(client: KnowledgeClient) -> None:
    result = await client.search(Q_KOLIBRI + " Prüfhalle MODE:leak", policy=OFFEN, k=10)
    assert {h.source_class for h in result.hits} == {"lokal-offen"}
    dropped = {v.reason for v in result.violations if v.dropped}
    assert dropped == {"class-not-allowed"}
    assert result.taints == ()


async def test_mislabelled_licensed_chunk_is_treated_as_licensed(client: KnowledgeClient) -> None:
    only_open = await client.search("Reparatur Prüfmaschine MODE:mislabel", policy=OFFEN, k=10)
    assert all(h.source != "licensed-stub" for h in only_open.hits)
    assert any(v.chunk_id and v.chunk_id.startswith("licensed-stub:") and v.dropped for v in only_open.violations)
    licensed = await client.search("Reparatur Prüfmaschine MODE:mislabel", policy=LIZENZIERT, k=10)
    mislabelled = [h for h in licensed.hits if h.source == "licensed-stub" and h.declared_class == "lokal-offen"]
    assert mislabelled and mislabelled[0].source_class == "lokal-lizenziert"
    assert licensed.taints == ("restricted",)


async def test_chunk_without_required_field_is_dropped(client: KnowledgeClient) -> None:
    result = await client.search(Q_GESETZ + " MODE:badchunk", policy=OFFEN, k=10)
    assert any(v.reason == "missing-chunk_id" and v.dropped for v in result.violations)
    assert result.hits and all(h.chunk_id for h in result.hits)


def _raw_chunk(**overrides: object) -> dict[str, object]:
    chunk: dict[str, object] = {
        "chunk_id": "q:d#0", "source": "q", "class": "lokal-offen", "provenance": "offen:q@2026-11",
        "as_of": "2026-11", "title": "t", "text": "x", "vector_model": None, "vector": None, "score": 1.0,
    }
    chunk.update(overrides)
    return chunk


@pytest.mark.parametrize(
    ("overrides", "reason"),
    [
        ({"provenance": "unbekannt:q"}, "bad-provenance"),
        ({"provenance": ""}, "missing-provenance"),
        ({"class": "geheim"}, "unknown-class"),
        ({"as_of": "gestern"}, "bad-as-of"),
        ({"score": "hoch"}, "missing-score"),
        ({"vector_model": 7}, "bad-vector-model"),
    ],
)
def test_parse_chunk_drops_unreadable_chunks(overrides: dict[str, object], reason: str) -> None:
    chunk, findings = parse_chunk(_raw_chunk(**overrides))
    assert chunk is None
    assert findings and findings[0].reason == reason and findings[0].dropped


def test_parse_chunk_keeps_valid_and_discards_bad_vectors() -> None:
    ok, findings = parse_chunk(_raw_chunk())
    assert ok is not None and findings == []
    bad_vec, findings = parse_chunk(_raw_chunk(vector=[1.0, "x"], vector_model="m"))
    assert bad_vec is not None and bad_vec.vector is None
    assert [f.reason for f in findings] == ["bad-vector"] and not findings[0].dropped
    no_model, _ = parse_chunk(_raw_chunk(vector=[1.0, 2.0], vector_model=None))
    assert no_model is not None and no_model.vector is None
    assert parse_chunk("not a dict")[0] is None
    extern_mark, _ = parse_chunk(_raw_chunk(provenance="extern:q"))
    assert extern_mark is not None and extern_mark.source_class == "extern-gecacht"


# --------------------------------------------------------------------------- failures degrade, never open up


@pytest.mark.parametrize("mode", ["down", "rst", "badjson", "noheader", "wrongver"])
async def test_search_failures_raise_unavailable(client: KnowledgeClient, mode: str) -> None:
    with pytest.raises(KnowledgeUnavailable):
        await client.search(f"{Q_GESETZ} MODE:{mode}", policy=OFFEN)


@pytest.mark.parametrize("mode", ["down", "rst", "badjson", "noheader", "wrongver", "unknown", "redirect"])
async def test_every_taint_check_failure_is_unknown_and_blocks(client: KnowledgeClient, mode: str) -> None:
    result = await client.taint_check(f"Ein beliebiger harmloser Satz mit genügend Wörtern für die Prüfung MODE:{mode}")
    assert result.verdict == "unknown" and result.blocks


async def test_connection_refused_is_unknown_for_taint_and_unavailable_for_search() -> None:
    with KnowledgeStub() as stub:
        url = stub.url
    # the stub is stopped: nothing listens on that port any more
    async with KnowledgeClient(url) as dead:
        with pytest.raises(KnowledgeUnavailable):
            await dead.search(Q_GESETZ, policy=OFFEN)
        result = await dead.taint_check("irgendein Text")
    assert result == TaintResult("unknown", reason="ConnectError")
    assert result.blocks


async def test_redirect_is_not_followed(client: KnowledgeClient, connects: list[object]) -> None:
    with pytest.raises(KnowledgeUnavailable) as err:
        await client.search(Q_GESETZ + " MODE:redirect", policy=OFFEN)
    assert err.value.reason == "redirect-not-followed"
    assert REDIRECT_TARGET.split("//")[1].split("/")[0] not in {a[0] for a in connects if isinstance(a, tuple)}
    assert_only_loopback(connects)


async def test_proxy_environment_is_ignored(monkeypatch: pytest.MonkeyPatch, knowledge_stub: KnowledgeStub,
                                            connects: list[object]) -> None:
    monkeypatch.setenv("HTTP_PROXY", "http://203.0.113.50:3128")
    monkeypatch.setenv("ALL_PROXY", "http://203.0.113.50:3128")
    async with KnowledgeClient(knowledge_stub.url) as c:
        result = await c.search(Q_GESETZ, policy=OFFEN)
    assert result.hits
    assert_only_loopback(connects)


# --------------------------------------------------------------------------- taint check


async def test_taint_check_clean_and_hit(client: KnowledgeClient, knowledge_stub: KnowledgeStub) -> None:
    clean = await client.taint_check("Dies ist ein völlig anderer Satz ohne jede Übereinstimmung mit dem Bestand.")
    assert clean.verdict == "clean" and not clean.blocks and clean.matched_sources == ()
    copied = await client.taint_check(f"Bitte fasse zusammen: {LICENSED_TEXT}", stage="masked")
    assert copied.verdict == "hit" and copied.blocks
    assert copied.matched_sources == ("licensed-stub",)
    assert copied.overlap >= copied.threshold > 0
    # the verdict carries source IDs only, never passage text
    assert LICENSED_TEXT[:30] not in json.dumps(copied.__dict__, default=str)
    assert knowledge_stub.taint_stages == ["original", "masked"]


async def test_taint_check_short_text_is_clean(client: KnowledgeClient) -> None:
    assert (await client.taint_check("zu kurz")).verdict == "clean"


async def test_taint_check_rejects_unknown_stage(client: KnowledgeClient) -> None:
    with pytest.raises(ValueError):
        await client.taint_check("x", stage="later")  # type: ignore[arg-type]


async def test_taint_check_with_unexpected_body_is_unknown() -> None:
    payload = json.dumps({"contract": 1, "verdict": "fine", "overlap": 0, "threshold": 0.1}).encode()
    answer = (
        b"HTTP/1.1 200 OK\r\nX-Knowledge-Contract: 1\r\nContent-Type: application/json\r\n"
        + b"Content-Length: %d\r\n\r\n" % len(payload)
        + payload
    )
    backend = httpcore.AsyncMockBackend([answer])
    async with KnowledgeClient("http://knowledge-adapter:8300", network_backend=backend) as c:
        result = await c.taint_check("text")
    assert result.verdict == "unknown" and result.reason == "bad-body"


# --------------------------------------------------------------------------- no limits on the data path


async def test_no_read_limit_slow_adapter_is_waited_for(client: KnowledgeClient) -> None:
    # only the connection setup is bounded: the network backend ignores every read/write limit
    assert client.connect_timeout_s == Settings().connect_timeout_s
    result = await client.search(Q_GESETZ + " MODE:slow=0.6", policy=OFFEN)
    assert result.hits


def test_keepalive_is_set_on_the_default_transport() -> None:
    from gateway.stages.inject.retrieve import keepalive_socket_options

    options = keepalive_socket_options(30, 10, 6)
    assert (socket.SOL_SOCKET, socket.SO_KEEPALIVE, 1) in options
    assert any(value == 30 for _, _, value in options)


# --------------------------------------------------------------------------- logs carry no content


async def test_logs_contain_no_query_or_passage_text(client: KnowledgeClient, caplog: pytest.LogCaptureFixture) -> None:
    caplog.set_level(logging.DEBUG)
    secret_query = "Geheimwort Schwarzwaldkirsche Prüfmaschine MODE:leak"
    await client.search(secret_query, policy=OFFEN, k=10, request_id="req-log")
    await client.taint_check(f"Geheimwort Schwarzwaldkirsche {LICENSED_TEXT} MODE:down", request_id="req-log")
    text = "\n".join(record.getMessage() for record in caplog.records)
    assert "knowledge_violation" in text and "taint_check_unknown" in text
    assert "Schwarzwaldkirsche" not in text
    assert LICENSED_TEXT[:40] not in text
    for doc in DOCS:
        assert doc.text[:40] not in text


# --------------------------------------------------------------------------- nothing leaves the local network


#: Modules that can open a connection. Only the files named here may import them; a new network
#: module in the gateway needs an entry here and a review of its target (DESIGN.md (b): no internet egress).
NETWORK_MODULES = {
    "socket", "ssl", "http.client", "urllib.request", "urllib3", "requests", "aiohttp", "httpx", "httpcore",
    "websockets", "ftplib", "smtplib", "telnetlib", "imaplib", "poplib", "xmlrpc.client", "grpc",
    "asyncssh", "paramiko",
}
NETWORK_CALLS = {"open_connection", "create_connection", "create_datagram_endpoint", "getaddrinfo", "gethostbyname"}
ALLOWED_NETWORK_MODULES: dict[str, set[str]] = {
    # The knowledge adapter client: one validated local target (validate_local_url). It shares the
    # transport core's network stack (httpcore on the asyncio backend, AP-02) and opens no socket itself.
    "gateway/stages/inject/retrieve.py": {"httpcore"},
    # The client of the local embedding service (AP-09): one validated local target, same stack, no socket of its own.
    "gateway/stages/inject/embed_client.py": {"httpcore"},
    # The client of the local PII detection service (AP-15): one validated local target, same stack, no socket of its own.
    "gateway/stages/pseudo/mask.py": {"httpcore"},
    # The client of the local judge model of the carrying-entity test (AP-16): one validated local target, same stack, no socket of its own.
    "gateway/stages/pseudo/essential.py": {"httpcore"},
    # The transport core (AP-02): inbound listener and the outgoing httpcore pool towards LiteLLM.
    "gateway/server.py": {"socket"},
    "gateway/transport/netbackend.py": {"httpcore", "ssl"},
    "gateway/transport/upstream.py": {"httpcore", "socket"},
    "gateway/runtime.py": {"httpcore"},
    "gateway/app.py": {"httpcore"},
    "gateway/transport/proxy.py": {"httpcore"},
}


def _gateway_files() -> list[Path]:
    return sorted((REPO_ROOT / "gateway").rglob("*.py"))


def test_only_allowed_modules_can_open_connections() -> None:
    offenders = []
    for path in _gateway_files():
        rel = path.relative_to(REPO_ROOT).as_posix()
        allowed = ALLOWED_NETWORK_MODULES.get(rel, set())
        tree = ast.parse(path.read_text(encoding="utf-8"))
        for node in ast.walk(tree):
            names: list[str] = []
            if isinstance(node, ast.Import):
                names = [alias.name for alias in node.names]
            elif isinstance(node, ast.ImportFrom) and node.module:
                names = [node.module] + [f"{node.module}.{alias.name}" for alias in node.names]
            for name in names:
                if any(name == mod or name.startswith(mod + ".") for mod in NETWORK_MODULES):
                    root = next(mod for mod in NETWORK_MODULES if name == mod or name.startswith(mod + "."))
                    if root not in allowed:
                        offenders.append(f"{rel}:{node.lineno}: imports {name}")
            if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute) and node.func.attr in NETWORK_CALLS:
                if rel not in ALLOWED_NETWORK_MODULES:
                    offenders.append(f"{rel}:{node.lineno}: calls {node.func.attr}")
    assert not offenders, "network-capable code outside the allow-list:\n" + "\n".join(offenders)


_URL_RE = re.compile(r"""https?://([^/\s"'`)>\]:]+|\[[0-9a-fA-F:]+\])""")


def test_gateway_sources_name_no_external_address() -> None:
    offenders = []
    for path in _gateway_files():
        for number, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
            for match in _URL_RE.finditer(line):
                host = match.group(1)
                try:
                    validate_local_url(f"http://{host}")
                except ExternalTargetError:
                    offenders.append(f"{path.relative_to(REPO_ROOT)}:{number}: {host}")
    assert not offenders, offenders


async def test_a_full_session_only_connects_to_the_loopback_stub(
    knowledge_stub: KnowledgeStub, connects: list[object]
) -> None:
    async with KnowledgeClient(knowledge_stub.url) as c:
        await c.sources()
        for policy in (OFFEN, LIZENZIERT, EXTERN, ALLE):
            await c.search(Q_KOLIBRI + " " + Q_EXTERN, policy=policy, k=10)
            await c.search(Q_KOLIBRI, policy=policy, taints=("restricted",))
        await c.taint_check(LICENSED_TEXT)
        for mode in ("down", "redirect", "badjson", "rst"):
            with pytest.raises(KnowledgeUnavailable):
                await c.search(f"{Q_GESETZ} MODE:{mode}", policy=OFFEN)
    assert_only_loopback(connects)
