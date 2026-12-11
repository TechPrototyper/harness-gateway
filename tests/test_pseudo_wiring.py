"""AP-15 in the gateway: an escalated request is masked before it leaves and its answer is translated back
(T6 against the cloud stub: Restleck, Rundreise, Stream, Tool-Argumente). Nothing here touches a real cloud:
the upstream of these gateways is ``cloud_stub``, and no cloud key exists in the test run."""

from __future__ import annotations

import json
import os
import random
import re
import socket
import threading
import time
from pathlib import Path

import httpx
import pytest
import uvicorn
import yaml

from gateway.config import ConfigError, Settings, parse_policy_text
from gateway.stages.pseudo import HttpPiiClient, PseudoStage
from gateway.stages.pseudo import mask as mask_module
from gateway.stages.pseudo.surrogates import SurrogateFactory
from gateway.transport.sse import SseParser
from pii.detector import default_detector
from pii.service import create_app as create_pii_app
from tests.pseudo_support import (
    DownPii,
    GoldPii,
    LateFindingPii,
    RegexPii,
    load_corpus,
    stage_for,
)
from tests.test_transport_passthrough import chat_body

TOKEN = "pseudo-wiring-token-0123456789"
POLICY = parse_policy_text(
    yaml.safe_dump(
        {
            "version": 1,
            "clients": {
                "cloudy": {
                    "sensitivity": "intern",
                    "token_secret": "pseudo-secret",
                    "cloud": {"mode": "on-request", "models": ["cloud-a"], "allow_public": False},
                },
                "plain": {"sensitivity": "intern"},
                "mandant": {"sensitivity": "confidential"},
            },
        }
    )
)
PERSONS = {"PERSON": r"Maria Schneider|Peter Mertens", "EMAIL": r"[\w.-]+@(?!example\.)[\w.-]+\.\w+", "IBAN": r"DE\d{20}"}
ESCALATE = {
    "X-Inference-Client-Id": "cloudy",
    "Authorization": f"Bearer {TOKEN}",
    "X-Gateway-Escalate": "cloud-a",
    "X-Gateway-Session": "wire-1",
}


@pytest.fixture
def make_gateway(make_gateway, knowledge_stub, judge_stub):
    """Since AP-16 a granted escalation passes the guard: the licensed-source check needs the adapter, the carrying-entity test the judge."""

    def factory(**overrides):
        overrides.setdefault("knowledge_url", knowledge_stub.url)
        overrides.setdefault("essential_url", judge_stub.url)
        return make_gateway(**overrides)

    return factory


@pytest.fixture
def secrets(tmp_path: Path) -> Path:
    directory = tmp_path / "secrets"
    directory.mkdir()
    token = directory / "pseudo-secret"
    token.write_text(TOKEN + "\n", encoding="utf-8")
    token.chmod(0o600)
    return directory


@pytest.fixture
def state_key(tmp_path: Path) -> Path:
    key = tmp_path / "state-key"
    key.write_text(os.urandom(32).hex() + "\n", encoding="utf-8")
    key.chmod(0o600)
    return key


def stage_in(gateway, pii, seed: int = 7) -> PseudoStage:
    """A pseudonymiser that uses the state store of this gateway (opened lazily inside the gateway's own loop)."""
    return PseudoStage(pii, store=gateway.gw._open_state, factory=SurrogateFactory(random.Random(seed)))


@pytest.fixture
def cloud_gateway(make_gateway, cloud_stub, secrets, state_key, tmp_path, knowledge_stub, judge_stub):
    """A gateway whose upstream is the cloud stub, with a state store and a pseudonymiser that finds the PERSONS patterns."""
    gateway = make_gateway(
        policy=POLICY, upstream_url=cloud_stub.url, secrets_dir=str(secrets), state_key_file=str(state_key),
        data_dir=str(tmp_path / "state-data"), knowledge_url=knowledge_stub.url, essential_url=judge_stub.url,
    )
    gateway.gw.pseudo = stage_in(gateway, RegexPii(PERSONS))
    return gateway


def post(gateway, body: dict | bytes, headers: dict[str, str] | None = None) -> httpx.Response:
    content = body if isinstance(body, bytes) else json.dumps(body, ensure_ascii=False).encode()
    return httpx.post(
        gateway.url + "/v1/chat/completions", content=content, headers={"Content-Type": "application/json", **(headers or {})}, timeout=30
    )


def request_body(text: str, *, stream: bool = False, **extra) -> dict:
    return json.loads(chat_body(text, stream=stream, **extra))


def sse_chunks(content: bytes) -> list[dict]:
    parser = SseParser()
    events = parser.feed(content)
    tail = parser.finish()
    events += [tail] if tail else []
    return [json.loads(e.data) for e in events if e.data and not e.is_done]


TEXT = "Maria Schneider schreibt an anna.berg@kanzlei-berg.de wegen DE89370400440532013000."


# --------------------------------------------------------------------------- the main path


def test_an_escalated_answer_is_masked_outbound_and_translated_back(cloud_gateway, cloud_stub):
    response = post(cloud_gateway, request_body(TEXT), ESCALATE)
    assert response.status_code == 200, response.text
    answer = response.json()["choices"][0]["message"]["content"]
    assert answer == "echo: " + TEXT  # the cloud echoed the masked text; the client got the original back
    sent = cloud_stub.chat_requests[-1]
    wire = sent.body.decode("utf-8")
    for secret in ("Schneider", "anna.berg", "kanzlei-berg", "DE89370400440532013000"):
        assert secret not in wire, secret
    assert sent.json["model"] == "cloud-a"
    assert "authorization" not in sent.headers  # the client token never travels towards the cloud
    assert not [h for h in sent.headers if h.startswith("x-gateway-")]
    assert response.headers["x-gateway-model"] == "cloud-a"
    assert "escalate=cloud-a" in response.headers["x-gateway-applied"]
    extension = response.json()["gateway"]
    assert extension["escalated"] is True
    assert extension["pseudonym"] == {"masked": {"EMAIL": 1, "IBAN": 1, "PERSON": 1}, "unmasked": 3, "ambiguous": 0}


def test_an_unescalated_request_is_not_touched_by_the_pseudonymiser(cloud_gateway, cloud_stub):
    response = post(cloud_gateway, request_body(TEXT), {"X-Inference-Client-Id": "plain", "Authorization": "Bearer litellm-key"})
    assert response.status_code == 200
    sent = cloud_stub.chat_requests[-1]
    assert json.loads(sent.body)["messages"][0]["content"] == TEXT and sent.headers["authorization"] == "Bearer litellm-key"
    assert "pseudonym" not in response.json()["gateway"]
    assert response.json()["choices"][0]["message"]["content"] == "echo: " + TEXT


@pytest.mark.parametrize("slice_size", [1, 2, 3, 5, 11])
def test_a_stream_arrives_translated_whatever_the_slicing(cloud_gateway, cloud_stub, slice_size):
    body = request_body(f"{TEXT} MODE:slice={slice_size}", stream=True, stream_options={"include_usage": True})
    response = post(cloud_gateway, body, ESCALATE)
    assert response.status_code == 200 and response.content.rstrip().endswith(b"data: [DONE]")
    chunks = sse_chunks(response.content)
    text = "".join((c["choices"][0]["delta"].get("content") or "") for c in chunks if c["choices"])
    assert text == f"echo: {TEXT} MODE:slice={slice_size}"
    assert "Schneider" not in cloud_stub.chat_requests[-1].body.decode()
    last = chunks[-1]
    assert last["gateway"]["escalated"] is True and last["gateway"]["pseudonym"]["unmasked"] == 3
    assert all("gateway" not in c for c in chunks[:-1])
    finish = [i for i, c in enumerate(chunks) if c["choices"] and c["choices"][0]["finish_reason"]]
    assert finish and all(not (c["choices"] and c["choices"][0]["delta"].get("content")) for c in chunks[finish[0] + 1 :])


TOOLS = [{"type": "function", "function": {"name": "send_text", "parameters": {"type": "object", "properties": {"text": {"type": "string"}}}}}]


@pytest.mark.parametrize("stream", [False, True])
def test_tool_call_arguments_are_translated_before_the_client_sees_them(cloud_gateway, cloud_stub, stream):
    body = request_body(f"{TEXT} MODE:toolecho MODE:slice=4", stream=stream, tools=TOOLS)
    response = post(cloud_gateway, body, ESCALATE)
    assert response.status_code == 200
    if stream:
        chunks = sse_chunks(response.content)
        calls = [c["choices"][0]["delta"]["tool_calls"] for c in chunks if c["choices"] and c["choices"][0]["delta"].get("tool_calls")]
        assert len(calls) == 1  # one complete call, never fragments
        arguments = calls[0][0]["function"]["arguments"]
    else:
        arguments = response.json()["choices"][0]["message"]["tool_calls"][0]["function"]["arguments"]
    assert json.loads(arguments) == {"text": f"{TEXT} MODE:toolecho MODE:slice=4"}
    assert "Schneider" not in cloud_stub.chat_requests[-1].body.decode()


def test_three_turns_of_one_conversation_send_the_same_replacements(cloud_gateway, cloud_stub):
    history: list[dict] = []
    wires = []
    for turn in range(3):
        user = {"role": "user", "content": f"Frage {turn}: Was meint Peter Mertens zu Maria Schneider?"}
        body = {"model": "stub-model", "stream": False, "messages": [*history, user]}
        response = post(cloud_gateway, body, ESCALATE)
        assert response.status_code == 200
        answer = response.json()["choices"][0]["message"]["content"]
        assert "Mertens" in answer and "Schneider" in answer  # the client works with real names throughout
        wires.append(cloud_stub.chat_requests[-1].json["messages"])
        history += [user, {"role": "assistant", "content": answer}]
    surnames = [re.findall(r"zu (\w+ \w+)\?", m[-1]["content"])[0] for m in wires]
    assert len(set(surnames)) == 1  # state: one replacement for Maria Schneider in every turn
    # earlier turns are re-masked in later requests, consistently
    assert all("Schneider" not in json.dumps(m, ensure_ascii=False) for m in wires)


# --------------------------------------------------------------------------- nothing leaves without masking


def assert_refused(response: httpx.Response, status: int, code: str, cloud_stub) -> None:
    assert response.status_code == status, response.text
    error = response.json()["error"]
    assert error["code"] == code and error["request_id"] == response.headers["x-request-id"]
    assert "Schneider" not in response.text
    cloud_stub.assert_nothing_received()


def test_without_a_pseudonymiser_a_granted_escalation_is_refused_and_nothing_is_sent(make_gateway, cloud_stub, secrets):
    gateway = make_gateway(policy=POLICY, upstream_url=cloud_stub.url, secrets_dir=str(secrets))
    assert gateway.gw.pseudo is None
    assert_refused(post(gateway, request_body(TEXT), ESCALATE), 503, "pseudonymiser_unavailable", cloud_stub)


def test_an_unreachable_detector_refuses_the_escalation(cloud_gateway, cloud_stub):
    cloud_gateway.gw.pseudo = stage_in(cloud_gateway, DownPii())
    response = post(cloud_gateway, request_body(TEXT), ESCALATE)
    assert_refused(response, 503, "pii_unavailable", cloud_stub)
    assert response.json()["error"]["retryable"] is True


def test_content_that_cannot_be_masked_is_refused(cloud_gateway, cloud_stub):
    body = {"model": "stub-model", "messages": [{"role": "user", "content": [{"type": "image_url", "image_url": {"url": "data:image/png;base64,AAAA"}}]}]}
    assert_refused(post(cloud_gateway, body, ESCALATE), 422, "escalation_unmaskable_content", cloud_stub)


def test_an_incomplete_masking_is_refused_without_naming_the_content(cloud_gateway, cloud_stub, monkeypatch):
    monkeypatch.setattr(mask_module, "MAX_ROUNDS", 0)
    cloud_gateway.gw.pseudo = stage_in(cloud_gateway, LateFindingPii(r"Geheimname"))
    response = post(cloud_gateway, request_body("Der Geheimname, Post an anna.berg@kanzlei-berg.de"), ESCALATE)
    assert_refused(response, 422, "escalation_masking_incomplete", cloud_stub)
    assert "Geheimname" not in response.text and "PERSON" in response.json()["error"]["message"]


def test_the_locks_still_come_first_and_the_pseudonymiser_is_never_reached(cloud_gateway, cloud_stub):
    pii = cloud_gateway.gw.pseudo.pii
    for headers in (
        {"X-Inference-Client-Id": "mandant", "Authorization": f"Bearer {TOKEN}", "X-Gateway-Escalate": "cloud-a"},  # confidential lock
        {"X-Inference-Client-Id": "plain", "X-Gateway-Escalate": "cloud-a"},  # no right
        {"X-Inference-Client-Id": "cloudy", "X-Gateway-Escalate": "cloud-a"},  # no token
        {**ESCALATE, "X-Gateway-Sensitivity": "restricted"},  # tightened to the restricted lock
    ):
        response = post(cloud_gateway, request_body(TEXT), headers)
        assert response.status_code == 403, headers
    cloud_stub.assert_nothing_received()
    assert pii.calls == 0


def test_bypass_switches_the_escalation_off_and_nothing_masked_goes_to_the_cloud(cloud_gateway, cloud_stub):
    response = post(cloud_gateway, request_body(TEXT), {**ESCALATE, "X-Gateway-Bypass": "all"})
    # bypass suppresses the escalation: the request is an ordinary one for the engine (here the stub) and is not masked
    assert response.status_code == 200 and "escalate" not in response.headers["x-gateway-applied"]
    assert json.loads(cloud_stub.chat_requests[-1].body)["model"] == "stub-model"


# --------------------------------------------------------------------------- the audit trail and the logs


def test_the_log_carries_counts_and_never_content_or_replacements(cloud_gateway, cloud_stub):
    rid = "pseudo-log-1"
    response = post(cloud_gateway, request_body(TEXT), {**ESCALATE, "X-Request-Id": rid})
    assert response.status_code == 200
    assert cloud_gateway.wait_for_event(rid, "pseudo_unmask") and cloud_gateway.wait_for_event(rid, "end")
    events = {e["ev"]: e for e in cloud_gateway.events(rid)}
    assert events["pseudo_mask"]["replaced"] == {"EMAIL": 1, "IBAN": 1, "PERSON": 1} and events["pseudo_mask"]["target"] == "cloud-a"
    assert events["pseudo_unmask"]["replaced"] == 3 and events["pseudo_unmask"]["ambiguous"] == 0
    log_text = Path(cloud_gateway.gw.log.path).read_text(encoding="utf-8")
    wire = cloud_stub.chat_requests[-1].body.decode()
    masked_text = json.loads(wire)["messages"][0]["content"]
    for fragment in ("Schneider", "anna.berg", "DE89370400440532013000", masked_text, TOKEN):
        assert fragment not in log_text
    assert "wire-1" not in log_text  # not even the session name


def test_a_rejection_is_logged_with_status_code_and_counts_only(cloud_gateway, cloud_stub):
    cloud_gateway.gw.pseudo = stage_in(cloud_gateway, DownPii())
    rid = "pseudo-log-2"
    post(cloud_gateway, request_body(TEXT), {**ESCALATE, "X-Request-Id": rid})
    assert cloud_gateway.wait_for_event(rid, "end")
    (line,) = [e for e in cloud_gateway.events(rid) if e["ev"] == "pseudo_rejected"]
    assert line["status"] == 503 and line["code"] == "pii_unavailable"
    assert "Schneider" not in Path(cloud_gateway.gw.log.path).read_text(encoding="utf-8")


# --------------------------------------------------------------------------- T6 against the cloud stub, with the corpus


def corpus_surfaces(record: dict) -> set[str]:
    return {record["text"][e["start"] : e["end"]] for e in record["entities"]}


def test_the_cloud_stub_records_no_gold_original_and_every_answer_comes_back_exact(make_gateway, cloud_stub, secrets, monkeypatch):
    # This test is about masking, not about the carrying-entity test (AP-16 has its own tests): every corpus text counts as a prop here.
    from gateway.stages.pseudo import essential as essential_module

    async def props_only(units, judge, **_):
        return essential_module.Assessment(False, (), ("prop",))

    monkeypatch.setattr(essential_module, "assess", props_only)
    records = [r for r in load_corpus() if r["genre"] in ("brief", "email", "sprachmemo")][:45]
    gateway = make_gateway(policy=POLICY, upstream_url=cloud_stub.url, secrets_dir=str(secrets))
    gateway.gw.pseudo = stage_for(GoldPii(records), seed=8)
    for record in records:
        stream = len(record["text"]) % 2 == 0
        body = request_body(record["text"], stream=stream)
        response = post(gateway, body, {**ESCALATE, "X-Gateway-Session": record["id"]})
        assert response.status_code == 200, (record["id"], response.text[:200])
        if stream:
            chunks = sse_chunks(response.content)
            answer = "".join((c["choices"][0]["delta"].get("content") or "") for c in chunks if c["choices"])
        else:
            answer = response.json()["choices"][0]["message"]["content"]
        assert answer == "echo: " + record["text"], record["id"]
        received = "\n".join(cloud_stub.received_texts()[-1:])  # what this request put on the wire
        assert received
        leaks = [s for s in corpus_surfaces(record) if re.search(r"(?<!\w)" + re.escape(s) + r"(?!\w)", received)]
        assert not leaks, (record["id"], [len(s) for s in leaks])


# --------------------------------------------------------------------------- the real detector service and the settings


@pytest.fixture
def pii_service():
    sock = socket.socket()
    sock.bind(("127.0.0.1", 0))
    port = sock.getsockname()[1]
    server = uvicorn.Server(uvicorn.Config(create_pii_app(default_detector()), log_level="warning", access_log=False))
    thread = threading.Thread(target=lambda: server.run(sockets=[sock]), daemon=True)
    thread.start()
    deadline = time.monotonic() + 10  # startup guard of the test only
    while not server.started and time.monotonic() < deadline:
        time.sleep(0.02)
    assert server.started
    yield f"http://127.0.0.1:{port}"
    server.should_exit = True
    thread.join(timeout=10)
    sock.close()


def test_the_gateway_builds_its_pseudonymiser_from_the_pii_url_and_talks_to_the_real_service(make_gateway, cloud_stub, secrets, pii_service):
    gateway = make_gateway(policy=POLICY, upstream_url=cloud_stub.url, secrets_dir=str(secrets), pii_url=pii_service)
    assert isinstance(gateway.gw.pseudo, PseudoStage) and isinstance(gateway.gw.pseudo.pii, HttpPiiClient)
    text = "Sehr geehrte Frau Susanne Neumann, bitte überweisen Sie an DE89370400440532013000 (Telefon 0221 4298945)."
    response = post(gateway, request_body(text), ESCALATE)
    assert response.status_code == 200, response.text
    assert response.json()["choices"][0]["message"]["content"] == "echo: " + text
    wire = cloud_stub.chat_requests[-1].body.decode()
    assert "DE89370400440532013000" not in wire and "4298945" not in wire and "Neumann" not in wire


def test_pii_url_is_a_local_setting():
    assert Settings().pii_url is None
    assert Settings.from_env({"GATEWAY_PII_URL": "http://pii-service:8765/"}).pii_url == "http://pii-service:8765"
    for bad in ("https://example.com", "http://8.8.8.8:8765", "ftp://localhost", "http://user:pw@localhost:8765"):
        with pytest.raises(ConfigError):
            Settings.from_env({"GATEWAY_PII_URL": bad})
    assert Settings.from_env({"GATEWAY_STATE_KEY_FILE": ""}).state_key_file is None


def test_the_pseudonymiser_uses_the_state_store_when_a_key_file_is_configured(make_gateway, cloud_stub, secrets, state_key, tmp_path):
    gateway = make_gateway(
        policy=POLICY, upstream_url=cloud_stub.url, secrets_dir=str(secrets), pii_url="http://127.0.0.1:9",
        state_key_file=str(state_key), data_dir=str(tmp_path / "state-data"),
    )
    gateway.gw.pseudo = stage_in(gateway, RegexPii(PERSONS))
    first = post(gateway, request_body("Maria Schneider fragt."), ESCALATE)
    second = post(gateway, request_body("Maria Schneider fragt erneut."), ESCALATE)
    assert first.status_code == second.status_code == 200
    names = [re.match(r"(\w+ \w+) fragt", cloud_stub.chat_requests[i].json["messages"][0]["content"]).group(1) for i in (-2, -1)]
    assert names[0] == names[1] and "Schneider" not in names[0]
    assert gateway.gw.state_store is not None
    blob = b"".join(p.read_bytes() for p in (tmp_path / "state-data").iterdir())
    assert b"Schneider" not in blob


def test_without_a_state_store_the_table_lives_in_memory_and_the_taint_is_derived_from_the_request(make_gateway, cloud_stub, secrets, tmp_path):
    gateway = make_gateway(policy=POLICY, upstream_url=cloud_stub.url, secrets_dir=str(secrets), pii_url="http://127.0.0.1:9")
    gateway.gw.pseudo = stage_in(gateway, RegexPii(PERSONS))
    response = post(gateway, request_body("Maria Schneider fragt."), ESCALATE)
    assert response.status_code == 200 and response.json()["choices"][0]["message"]["content"] == "echo: Maria Schneider fragt."
    assert gateway.gw.state_store is None


def test_a_configured_but_unusable_state_store_blocks_the_escalation_instead_of_forgetting_the_taint(make_gateway, cloud_stub, secrets, tmp_path):
    """AP-16: a missing key file used to mean "table in memory". Now the guard cannot ask the state about a session taint,
    and an unanswered question is a refusal (503), never "no taint". Ordinary requests are not affected."""
    gateway = make_gateway(
        policy=POLICY, upstream_url=cloud_stub.url, secrets_dir=str(secrets), pii_url="http://127.0.0.1:9",
        state_key_file=str(tmp_path / "no-such-key"), data_dir=str(tmp_path / "state-data"),
    )
    gateway.gw.pseudo = stage_in(gateway, RegexPii(PERSONS))
    response = post(gateway, request_body("Maria Schneider fragt."), ESCALATE)
    assert response.status_code == 503 and response.json()["error"]["code"] == "escalation_check_unavailable"
    cloud_stub.assert_nothing_received()
    assert post(gateway, request_body("Eine gewöhnliche Anfrage."), {"X-Inference-Client-Id": "plain"}).status_code == 200
