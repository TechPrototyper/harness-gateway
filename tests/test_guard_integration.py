"""Integration of the guard stages (wave 3): who relays an answer when several stages could, and what each stage reports.

Synthetic data only; runs the real gateway against the scripted JSON engine stub.
"""

from __future__ import annotations

import json

import httpx

from tests.test_jsonguard import DMS, JSON_OBJECT, chat, start, stub  # noqa: F401  (fixtures)

TOOLS = [{"type": "function", "function": {"name": "f", "parameters": {"type": "object", "properties": {}}}}]


def test_tools_and_json_format_together_the_tool_guard_relays_and_jsonguard_says_it_stayed_out(start, stub):
    stub.script = ['{"a": 1}']
    for stream in (False, True):
        response = chat(start().url, stream=stream, response_format=JSON_OBJECT, tools=TOOLS)
        assert response.status_code == 200
        applied = response.headers["x-gateway-applied"]
        assert "toolguard=armed" in applied and "jsonguard=skipped (tools offered)" in applied, applied


def test_json_format_without_tools_still_goes_through_the_json_guard(start, stub):
    stub.script = ['```json\n{"a": 1}\n```']
    response = chat(start().url, response_format=JSON_OBJECT)
    assert "jsonguard=armed" in response.headers["x-gateway-applied"]
    assert json.loads(response.json()["choices"][0]["message"]["content"]) == {"a": 1}


def test_tools_without_json_format_do_not_mention_jsonguard(start, stub):
    stub.script = ["plain"]
    response = chat(start().url, response_format=None, tools=TOOLS)
    assert "jsonguard" not in response.headers["x-gateway-applied"]
    assert isinstance(response, httpx.Response)


def test_a_tool_guarded_stream_counts_output_chunks_for_the_watchdog(start, stub):
    """The guarded relay must feed the RUNAWAY counter like the plain relay does (AP-03 x AP-05)."""
    stub.script = ["plain words here"]
    gateway = start()
    chat(gateway.url, stream=True, response_format=None, tools=TOOLS)
    recent = gateway.gw.registry.recent()
    assert recent and recent[-1].get("output_tokens_est", 0) >= 1, recent[-1:]


def test_a_json_guarded_stream_counts_output_chunks_for_the_watchdog(start, stub):
    stub.script = ['{"a": 1}']
    gateway = start()
    chat(gateway.url, stream=True, response_format=JSON_OBJECT)
    recent = gateway.gw.registry.recent()
    assert recent and recent[-1].get("output_tokens_est", 0) >= 1, recent[-1:]


# --------------------------------------------------------------------------- guards x pseudonymiser (AP-05/06 x AP-15)

from tests.test_pseudo_wiring import (  # noqa: E402,F401  (fixtures and helpers)
    ESCALATE,
    TEXT,
    cloud_gateway,
    post,
    request_body,
    secrets,
    sse_chunks,
    state_key,
)

SECRETS = ("Schneider", "anna.berg", "kanzlei-berg", "DE89370400440532013000")
SEND_TEXT = [
    {
        "type": "function",
        "function": {
            "name": "send_text",
            "parameters": {"type": "object", "properties": {"text": {"type": "string"}}, "required": ["text"]},
        },
    }
]


def _tool_arguments(message: dict) -> dict:
    return json.loads(message["tool_calls"][0]["function"]["arguments"])


def test_escalated_tool_call_is_translated_back_after_the_tool_guard_judged_it(cloud_gateway, cloud_stub):
    body = request_body(TEXT + " MODE:toolecho", tools=SEND_TEXT)
    response = post(cloud_gateway, body, ESCALATE)
    assert response.status_code == 200, response.text
    arguments = _tool_arguments(response.json()["choices"][0]["message"])
    assert arguments["text"] == TEXT + " MODE:toolecho"  # the client sees its own words, not the surrogates
    wire = cloud_stub.chat_requests[-1].body.decode("utf-8")
    assert not [s for s in SECRETS if s in wire]
    assert "toolguard" in response.json()["gateway"]
    assert "pseudonym" in response.json()["gateway"]


def test_escalated_tool_call_stream_is_translated_back_through_the_tool_guard(cloud_gateway, cloud_stub):
    body = request_body(TEXT + " MODE:toolecho MODE:slice=3", stream=True, tools=SEND_TEXT)
    response = post(cloud_gateway, body, ESCALATE)
    assert response.status_code == 200, response.text
    pieces = [
        call["function"].get("arguments", "")
        for chunk in sse_chunks(response.content)
        for choice in chunk.get("choices", [])
        for call in (choice.get("delta") or {}).get("tool_calls") or []
    ]
    assert json.loads("".join(pieces))["text"] == TEXT + " MODE:toolecho MODE:slice=3"
    assert not [s for s in SECRETS if s in cloud_stub.chat_requests[-1].body.decode("utf-8")]


def test_escalated_plain_stream_through_the_tool_guard_is_translated_back(cloud_gateway, cloud_stub):
    body = request_body(TEXT + " MODE:slice=4", stream=True, tools=SEND_TEXT)
    response = post(cloud_gateway, body, ESCALATE)
    text = "".join(
        (choice.get("delta") or {}).get("content") or ""
        for chunk in sse_chunks(response.content)
        for choice in chunk.get("choices", [])
    )
    assert text == "echo: " + TEXT + " MODE:slice=4"


def test_a_json_guard_retry_of_an_escalated_request_stays_masked_and_without_the_client_token(cloud_gateway, cloud_stub):
    """The cloud stub answers with prose (not JSON), so the JSON guard asks again. Every try is masked and unauthenticated."""
    before = len(cloud_stub.chat_requests)
    response = post(cloud_gateway, request_body(TEXT, response_format=JSON_OBJECT), ESCALATE)
    assert response.status_code == 422, response.text  # the stub never produces JSON: retries run out
    sent = cloud_stub.chat_requests[before:]
    assert len(sent) >= 2, "the guard should have asked again"
    for request in sent:
        wire = request.body.decode("utf-8")
        assert not [s for s in SECRETS if s in wire], "an unmasked text reached the cloud on a retry"
        assert "authorization" not in request.headers, "the client token reached the cloud on a retry"
        assert "guided_json" not in wire and "structured_outputs" not in wire


def test_a_tool_guard_retry_of_an_escalated_request_stays_masked_and_without_the_client_token(cloud_gateway, cloud_stub):
    """A tool call that fails the schema makes the tool guard ask again; the retry must be masked and unauthenticated."""
    strict = [
        {
            "type": "function",
            "function": {
                "name": "send_text",
                "parameters": {
                    "type": "object",
                    "properties": {"text": {"type": "string"}, "must_have": {"type": "integer"}},
                    "required": ["text", "must_have"],
                    "additionalProperties": False,
                },
            },
        }
    ]
    before = len(cloud_stub.chat_requests)
    response = post(cloud_gateway, request_body(TEXT + " MODE:toolecho", tools=strict), ESCALATE)
    sent = cloud_stub.chat_requests[before:]
    assert len(sent) >= 2, (response.status_code, response.text[:300])
    for request in sent:
        assert not [s for s in SECRETS if s in request.body.decode("utf-8")]
        assert "authorization" not in request.headers


def test_the_router_does_not_look_at_an_escalated_request(cloud_gateway, cloud_stub):
    calls: list[object] = []

    async def spy(resolution, *args, **kwargs):
        calls.append(resolution)
        return resolution

    cloud_gateway.gw.route.observe = spy  # DESIGN.md (b), step 5: not on an escalation
    assert post(cloud_gateway, request_body(TEXT), ESCALATE).status_code == 200
    assert calls == []
    # the same stub is consulted for an ordinary request
    local = {k: v for k, v in ESCALATE.items() if k != "X-Gateway-Escalate"}
    assert post(cloud_gateway, request_body("hallo"), local).status_code == 200
    assert len(calls) == 1


def test_an_escalation_carries_the_litellm_service_key_and_never_the_client_key(cloud_gateway, cloud_stub, secrets):
    service = secrets / "gateway-service-key"
    service.write_text("s" * 40 + "\n", encoding="utf-8")
    service.chmod(0o600)
    object.__setattr__(cloud_gateway.gw.settings, "service_key_secret", "gateway-service-key")
    response = post(cloud_gateway, request_body(TEXT), ESCALATE)
    assert response.status_code == 200, response.text
    sent = cloud_stub.chat_requests[-1]
    assert sent.headers["authorization"] == "Bearer " + "s" * 40
    assert "pseudo-wiring-token" not in json.dumps(sent.headers)


def test_without_a_service_key_the_escalation_goes_out_unauthenticated(cloud_gateway, cloud_stub):
    assert post(cloud_gateway, request_body(TEXT), ESCALATE).status_code == 200
    assert "authorization" not in cloud_stub.chat_requests[-1].headers
