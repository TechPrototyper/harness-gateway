from __future__ import annotations

import json

import httpx

from gateway.config import RESERVED_PORTS

CHAT = "/v1/chat/completions"


def body(text: str, **extra) -> dict:
    return {"model": "cloud-default", "messages": [{"role": "user", "content": text}], **extra}


def test_fresh_stub_has_received_nothing(cloud_stub):
    assert not cloud_stub.received_anything()
    assert cloud_stub.requests == []
    cloud_stub.assert_nothing_received()


def test_records_everything_it_receives(cloud_stub):
    raw = json.dumps(body("Hallo Welt", stream=False)).encode()
    httpx.post(
        cloud_stub.url + CHAT + "?api-version=1",
        content=raw,
        headers={"Authorization": "Bearer service-key", "Content-Type": "application/json", "X-Custom": "1"},
    )
    (record,) = cloud_stub.requests
    assert record.method == "POST" and record.path == CHAT and record.query == "api-version=1"
    assert record.body == raw
    assert record.headers["authorization"] == "Bearer service-key"
    assert ("X-Custom", "1") in record.raw_headers
    assert cloud_stub.received_texts() == ["Hallo Welt"]
    assert cloud_stub.received_anything()


def test_assert_nothing_received_fails_after_a_request(cloud_stub):
    httpx.post(cloud_stub.url + CHAT, json=body("x", stream=False))
    try:
        cloud_stub.assert_nothing_received()
    except AssertionError as exc:
        assert "POST /v1/chat/completions" in str(exc)
    else:
        raise AssertionError("expected the assertion to fail")


def test_get_requests_are_recorded_too(cloud_stub):
    httpx.get(cloud_stub.url + "/v1/models")
    assert [(r.method, r.path) for r in cloud_stub.requests] == [("GET", "/v1/models")]
    assert cloud_stub.received_texts() == []


def test_echo_non_stream(cloud_stub):
    reply = httpx.post(cloud_stub.url + CHAT, json=body("Anna Beispiel", stream=False)).json()
    assert reply["choices"][0]["message"]["content"] == "echo: Anna Beispiel"


def test_echo_stream_is_sliced_so_that_tokens_tear(cloud_stub):
    with httpx.Client() as client:
        with client.stream("POST", cloud_stub.url + CHAT, json=body("PERSON_0001 wohnt in ORT_0002", stream=True, )) as r:
            lines = [line for line in r.iter_lines() if line]
    assert lines[-1] == "data: [DONE]"
    pieces = [
        json.loads(line[6:])["choices"][0]["delta"].get("content", "")
        for line in lines[:-1]
    ]
    pieces = [p for p in pieces if p]
    assert "".join(pieces) == "echo: PERSON_0001 wohnt in ORT_0002"
    assert all(len(p) <= 5 for p in pieces)
    assert not any("PERSON_0001" in p for p in pieces)  # torn across chunk boundaries


def test_toolecho_returns_tool_arguments(cloud_stub):
    tools = [{"type": "function", "function": {"name": "send_text", "parameters": {"type": "object"}}}]
    reply = httpx.post(cloud_stub.url + CHAT, json=body("secret-ish MODE:toolecho", stream=False, tools=tools)).json()
    call = reply["choices"][0]["message"]["tool_calls"][0]["function"]
    assert call["name"] == "send_text"
    assert json.loads(call["arguments"]) == {"text": "secret-ish MODE:toolecho"}


def test_forced_error(cloud_stub):
    response = httpx.post(cloud_stub.url + CHAT, json=body("x MODE:error=503", stream=False))
    assert response.status_code == 503


def test_cloud_stub_binds_loopback_on_an_ephemeral_port(cloud_stub, engine_stub):
    assert cloud_stub.host == "127.0.0.1"
    assert cloud_stub.port not in RESERVED_PORTS and engine_stub.port not in RESERVED_PORTS
    assert cloud_stub.port != engine_stub.port
