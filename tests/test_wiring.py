"""Wave 2 integration: the opt-out protocol (AP-04) inside the transport core (AP-02), token audit, knowledge address.

What is checked here and not in ``test_optout.py`` (pure functions) or ``test_transport_*.py`` (bytes):
the two together, on real sockets.
"""

from __future__ import annotations

import json
from pathlib import Path

import httpx
import pytest
import yaml

from gateway.app import create_app
from gateway.config import ConfigError, Settings, parse_policy_text
from gateway.policy import PolicyConfig
from gateway.transport.proxy import _Flow
from gateway.transport.sse import SseParser
from tests.test_transport_passthrough import BYPASS, chat_body, post

POLICY = parse_policy_text(
    yaml.safe_dump(
        {
            "version": 1,
            "clients": {
                "agent": {"sensitivity": "intern", "stages": {"toolguard": True}},
                "quiet": {"sensitivity": "intern", "stages": {"heartbeat": False}},
                "cloudy": {
                    "sensitivity": "intern",
                    "token_secret": "wiring-secret",
                    "cloud": {"mode": "on-request", "models": ["cloud-a"], "allow_public": False},
                },
            },
        }
    )
)
AGENT = {"X-Inference-Client-Id": "agent"}


def events_of(content: bytes):
    parser = SseParser()
    events = parser.feed(content)
    tail = parser.finish()
    return events + ([tail] if tail else [])


def data_events(content: bytes):
    return [json.loads(e.data) for e in events_of(content) if e.data and not e.is_done]


# --------------------------------------------------------------------------- response feedback


def test_headers_and_gateway_field_in_a_plain_answer(make_gateway, engine_stub):
    gateway = make_gateway(policy=POLICY)
    response = post(gateway.url, chat_body("hi MODE:ntok=4", stream=False), AGENT)
    assert response.status_code == 200
    assert response.headers["x-gateway-applied"].startswith("route=pinned; protocol=off; inject=off; toolguard=armed")
    assert response.headers["x-gateway-model"] == "stub-model"
    body = response.json()
    assert body["gateway"] == {"toolguard": {"repairs": 0, "retries": 0}, "attempts": 1, "escalated": False}
    assert body["usage"]["total_tokens"] == 9
    assert int(response.headers["content-length"]) == len(response.content)
    # the field is the only difference from what the engine answered
    direct = post(engine_stub.url, chat_body("hi MODE:ntok=4", stream=False)).json()
    assert {k: v for k, v in body.items() if k != "gateway"} == direct


def test_gateway_field_sits_in_the_last_chunk_next_to_usage_and_nowhere_else(make_gateway):
    gateway = make_gateway(policy=POLICY)
    body = chat_body("hi MODE:ntok=6", stream=True, stream_options={"include_usage": True})
    response = post(gateway.url, body, AGENT)
    chunks = data_events(response.content)
    assert response.content.rstrip().endswith(b"data: [DONE]")
    assert "gateway" in chunks[-1] and "usage" in chunks[-1]
    assert chunks[-1]["gateway"]["attempts"] == 1 and chunks[-1]["gateway"]["escalated"] is False
    assert all("gateway" not in chunk for chunk in chunks[:-1])
    # never in the text
    text = "".join(c["delta"].get("content", "") for chunk in chunks for c in chunk["choices"] if "delta" in c)
    assert "gateway" not in text and "attempts" not in text
    assert response.headers["x-gateway-applied"].startswith("route=pinned")


def test_ordinary_chunks_are_not_delayed_only_the_last_one_waits(make_gateway):
    gateway = make_gateway(policy=POLICY)
    body = chat_body("x MODE:ntok=5 MODE:slow=0.15", stream=True)
    arrivals = []
    import time

    with httpx.Client(timeout=30) as client:
        with client.stream(
            "POST", gateway.url + "/v1/chat/completions", content=body,
            headers={"Content-Type": "application/json", **AGENT},
        ) as response:
            for line in response.iter_lines():
                if line.startswith("data: {") and '"content"' in line and "tok" in line:
                    arrivals.append(time.monotonic())
    assert len(arrivals) == 5
    gaps = [b - a for a, b in zip(arrivals, arrivals[1:])]
    # chunks arrive as the engine produces them (about 0.15 s apart), none is held back by one position
    assert all(0.08 < gap < 0.6 for gap in gaps), gaps


def test_bypass_leaves_the_answer_untouched(make_gateway, engine_stub):
    gateway = make_gateway(policy=POLICY)
    body = chat_body("hi MODE:ntok=3", stream=False)
    response = post(gateway.url, body, {**AGENT, **BYPASS})
    assert response.content == post(engine_stub.url, body).content
    assert response.headers["x-gateway-applied"].startswith("bypass=all")


def test_upstream_error_answers_carry_the_headers_but_no_field(make_gateway):
    gateway = make_gateway(policy=POLICY)
    response = post(gateway.url, chat_body("MODE:http=429", stream=False), AGENT)
    assert response.status_code == 429 and "gateway" not in response.json()
    assert "x-gateway-applied" in response.headers


# --------------------------------------------------------------------------- request side


def test_gateway_field_and_protocol_headers_never_reach_the_upstream(make_gateway, engine_stub):
    gateway = make_gateway(policy=POLICY)
    raw = json.dumps(
        {"model": "stub-model", "stream": False, "messages": [{"role": "user", "content": "x"}],
         "gateway": {"disable": ["toolguard"], "session": "s-1"}}
    ).encode()
    response = post(
        gateway.url, raw,
        {**AGENT, "X-Gateway-Sensitivity": "confidential", "Authorization": "Bearer litellm-key"},
    )
    assert response.status_code == 200
    sent = engine_stub.chat_requests[-1]
    assert b'"gateway"' not in sent.body
    assert json.loads(sent.body) == {"model": "stub-model", "stream": False, "messages": [{"role": "user", "content": "x"}]}
    assert not [name for name in sent.headers if name.startswith("x-gateway-")]
    assert sent.headers["authorization"] == "Bearer litellm-key"  # the LiteLLM key goes on
    assert int(sent.headers["content-length"]) == len(sent.body)
    # the body field switched the toolguard off: it is not armed and reports no counters
    assert "toolguard=off" in response.headers["x-gateway-applied"]
    assert "toolguard" not in response.json()["gateway"]


@pytest.mark.parametrize(
    ("headers", "body_extra", "status", "code"),
    [
        ({"X-Gateway-Disable": "nonsense"}, {}, 400, None),
        ({}, {"gateway": {"surprise": 1}}, 400, None),
        ({"X-Gateway-Disable": "mandate-lock"}, {}, 400, None),
        ({"X-Gateway-Escalate": "cloud-a"}, {}, 403, None),
    ],
)
def test_protocol_errors_are_answered_by_the_gateway_and_never_forwarded(
    make_gateway, engine_stub, headers, body_extra, status, code
):
    gateway = make_gateway(policy=POLICY)
    payload = {"model": "stub-model", "stream": False, "messages": [{"role": "user", "content": "x"}], **body_extra}
    response = post(gateway.url, json.dumps(payload).encode(), {**AGENT, **headers, "X-Request-Id": "wire-err"})
    assert response.status_code == status
    error = response.json()["error"]
    assert error["request_id"] == "wire-err" and error["type"].startswith("gateway_")
    assert response.headers["x-request-id"] == "wire-err"
    assert engine_stub.chat_requests == []
    assert gateway.wait_for_event("wire-err", "end")
    assert [e for e in gateway.events("wire-err") if e["ev"] == "optout_rejected"]


def test_a_body_that_is_not_json_is_a_400_on_the_chat_path_only(make_gateway, engine_stub):
    gateway = make_gateway(policy=POLICY)
    assert post(gateway.url, b"not json", AGENT).status_code == 400
    assert engine_stub.chat_requests == []
    echoed = httpx.post(gateway.url + "/v1/echo", content=b"not json", timeout=10)
    assert echoed.status_code == 200 and echoed.content == b"not json"


def test_the_restricted_and_confidential_locks_hold_through_the_gateway(make_gateway, engine_stub):
    gateway = make_gateway(policy=POLICY)
    # unknown client: strictest policy, no cloud model name gets through, bypass or not
    for headers in ({}, BYPASS):
        response = post(gateway.url, chat_body("x", stream=False).replace(b"stub-model", b"cloud-a"), headers)
        assert response.status_code == 403
    assert engine_stub.chat_requests == []


def test_the_log_line_of_the_decision_carries_no_content(make_gateway):
    gateway = make_gateway(policy=POLICY)
    secret = "Mandantengeheimnis-4711"
    post(gateway.url, chat_body(secret, stream=False), {**AGENT, "X-Request-Id": "wire-log", "X-Gateway-Session": "geheim-sitzung"})
    assert gateway.wait_for_event("wire-log", "end")
    (line,) = [e for e in gateway.events("wire-log") if e["ev"] == "resolve"]
    assert line["client_id"] == "agent" and line["stages"]["heartbeat"] is True
    text = Path(gateway.gw.log.path).read_text(encoding="utf-8")
    assert secret not in text and "geheim-sitzung" not in text


# --------------------------------------------------------------------------- heartbeat per client


def _heartbeats(gateway, client: str, rid: str) -> int:
    body = chat_body("x MODE:gap=2.6 MODE:ntok=4", stream=True)
    response = post(gateway.url, body, {"X-Inference-Client-Id": client, "X-Request-Id": rid})
    assert response.content.rstrip().endswith(b"data: [DONE]")
    return response.content.count(b": gw\n\n")


def test_heartbeat_follows_the_client_policy(make_gateway):
    gateway = make_gateway(policy=POLICY, heartbeat_interval_s=1)
    assert _heartbeats(gateway, "agent", "wire-hb-on") >= 2
    assert _heartbeats(gateway, "quiet", "wire-hb-off") == 0
    assert "heartbeat=off" in post(gateway.url, chat_body("x", stream=False), {"X-Inference-Client-Id": "quiet"}).headers["x-gateway-applied"]


def test_heartbeat_switch_for_paths_without_the_protocol(settings):
    app = create_app(settings, POLICY)
    flow = object.__new__(_Flow)
    flow.gw = app.state.gw
    for client, expected in (("agent", True), ("quiet", False), ("stranger", True), ("Bad Id!", True), (None, True)):
        flow.req_headers = [(b"x-inference-client-id", client.encode())] if client else []
        assert flow._client_heartbeat() is expected, client


# --------------------------------------------------------------------------- startup: tokens and knowledge


def test_token_audit_is_part_of_the_start_report(tmp_path, engine_stub):
    secrets = tmp_path / "secrets"
    secrets.mkdir()
    settings = Settings(
        upstream_url=engine_stub.url, log_dir=str(tmp_path / "log"), data_dir=str(tmp_path / "data"), secrets_dir=str(secrets)
    )
    from starlette.testclient import TestClient

    with TestClient(create_app(settings, POLICY)) as client:
        status = client.get("/_gw/status").text
        log_path = client.app.state.gw.log.path
    start = [json.loads(line) for line in Path(log_path).read_text(encoding="utf-8").splitlines() if '"ev": "start"' in line]
    assert start[0]["token_problems"] == ["wiring-secret: secret file not found or not readable"]
    assert "wiring-secret" not in status and json.loads(status)["tokens"] == {"unusable_secrets": 1}


def test_a_usable_secret_leaves_the_audit_empty(tmp_path, engine_stub):
    secrets = tmp_path / "secrets"
    secrets.mkdir()
    token = secrets / "wiring-secret"
    token.write_text("0123456789abcdef-token\n", encoding="utf-8")
    token.chmod(0o600)
    settings = Settings(upstream_url=engine_stub.url, log_dir=str(tmp_path / "log"), secrets_dir=str(secrets))
    assert create_app(settings, POLICY).state.gw.token_problems == []


def test_knowledge_url_is_a_local_setting():
    assert Settings().knowledge_url is None
    assert Settings.from_env({"GATEWAY_KNOWLEDGE_URL": "http://knowledge-adapter:8300/"}).knowledge_url == "http://knowledge-adapter:8300"
    for bad in ("https://example.com", "http://127.0.0.1:18000", "ftp://localhost", "http://user:pw@localhost:8300"):
        with pytest.raises(ConfigError):
            Settings.from_env({"GATEWAY_KNOWLEDGE_URL": bad})


def test_the_knowledge_client_exists_only_when_the_address_is_set(tmp_path, engine_stub):
    base = {"upstream_url": engine_stub.url, "log_dir": str(tmp_path / "log")}
    assert create_app(Settings(**base), PolicyConfig(version=1)).state.gw.knowledge is None
    app = create_app(Settings(**base, knowledge_url="http://127.0.0.1:8300"), PolicyConfig(version=1))
    assert app.state.gw.knowledge is not None and app.state.gw.knowledge.base_url == "http://127.0.0.1:8300"


# --------------------------------------------------------------------------- a buffered answer fails cleanly


def test_a_truncated_answer_that_would_get_the_field_is_a_clean_502(make_gateway):
    """Nothing has gone out yet when the upstream dies, so the client gets a proper error (under Bypass it gets a cut message)."""
    gateway = make_gateway(policy=POLICY)
    response = post(
        gateway.url, chat_body("x MODE:fin MODE:ntok=40", stream=False), {**AGENT, "X-Request-Id": "wire-502"}
    )
    assert response.status_code == 502
    assert response.json()["error"]["request_id"] == "wire-502"
    assert "x-gateway-applied" in response.headers
    assert gateway.wait_for_event("wire-502", "end")
