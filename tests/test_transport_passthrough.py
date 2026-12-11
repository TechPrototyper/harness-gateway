"""T1: the transport core is neutral. What goes in comes out, byte for byte (DESIGN.md (h), T1)."""

from __future__ import annotations

import json

import httpx

from tests.stubs.engine_stub import EngineStub


def chat_body(text: str, *, stream: bool, **extra) -> bytes:
    body = {"model": "stub-model", "stream": stream, "messages": [{"role": "user", "content": text}], **extra}
    return json.dumps(body).encode()


#: Under ``Bypass: all`` the gateway adds nothing to the answer: the transport core is then byte-neutral.
#: (Without it the answer carries the ``gateway`` extension field, see ``tests/test_wiring.py``.)
BYPASS = {"X-Gateway-Bypass": "all"}


def post(url: str, body: bytes, headers: dict[str, str] | None = None) -> httpx.Response:
    all_headers = {"Content-Type": "application/json", **(headers or {})}
    return httpx.post(url + "/v1/chat/completions", content=body, headers=all_headers, timeout=30)


def test_stream_bytes_are_identical_to_the_direct_path(gateway, engine_stub):
    body = chat_body("hello MODE:ntok=12", stream=True, stream_options={"include_usage": True})
    direct = post(engine_stub.url, body)
    via_gateway = post(gateway.url, body, BYPASS)
    assert via_gateway.status_code == direct.status_code == 200
    assert via_gateway.content == direct.content
    assert via_gateway.content.rstrip().endswith(b"data: [DONE]")
    assert via_gateway.headers["content-type"] == direct.headers["content-type"]
    # the upstream saw exactly the same body in both cases
    first, second = engine_stub.chat_requests
    assert first.body == second.body == body


def test_non_streaming_answer_is_identical_including_length(gateway, engine_stub):
    body = chat_body("plain MODE:ntok=40", stream=False)
    direct = post(engine_stub.url, body)
    via_gateway = post(gateway.url, body, BYPASS)
    assert via_gateway.content == direct.content
    assert via_gateway.headers["content-length"] == direct.headers["content-length"]
    assert engine_stub.chat_requests[0].body == engine_stub.chat_requests[1].body == body


def test_tool_call_stream_passes_unchanged(gateway, engine_stub):
    tools = [
        {
            "type": "function",
            "function": {
                "name": "lookup",
                "parameters": {"type": "object", "properties": {"q": {"type": "string"}}, "required": ["q"]},
            },
        }
    ]
    body = chat_body("call it MODE:tool", stream=True, tools=tools)
    assert post(gateway.url, body, BYPASS).content == post(engine_stub.url, body).content


def test_headers_of_the_client_reach_the_upstream_and_hop_by_hop_headers_do_not(gateway, engine_stub):
    body = chat_body("x", stream=False)
    response = post(
        gateway.url,
        body,
        {
            "Authorization": "Bearer test-token",
            "X-Inference-Client-Id": "unit-test",
            "X-Gateway-Bypass": "all",
            "Accept-Encoding": "gzip, br",
            "TE": "trailers",
            "X-Request-Id": "client-supplied-1",
        },
    )
    seen = engine_stub.chat_requests[0].headers
    assert seen["authorization"] == "Bearer test-token"
    assert seen["x-inference-client-id"] == "unit-test"
    assert "x-gateway-bypass" not in seen  # protocol headers are consumed by the gateway
    assert response.headers["x-gateway-applied"].startswith("bypass=all")
    assert seen["accept-encoding"] == "identity"
    assert "te" not in seen
    assert seen["x-request-id"] == "client-supplied-1"
    assert response.headers["x-request-id"] == "client-supplied-1"
    assert int(seen["content-length"]) == len(body)


def test_request_id_is_generated_when_missing_and_cleaned_when_odd(gateway, engine_stub):
    generated = post(gateway.url, chat_body("a", stream=False))
    assert generated.headers["x-request-id"].startswith("gw-")
    assert engine_stub.chat_requests[0].headers["x-request-id"] == generated.headers["x-request-id"]
    odd = post(gateway.url, chat_body("b", stream=False), {"X-Request-Id": b"a b/../c\xe4;d"})
    assert odd.headers["x-request-id"] == "ab..cd"


def test_get_paths_and_query_strings_pass_through(gateway, engine_stub):
    response = httpx.get(gateway.url + "/v1/models?limit=3&x=%C3%A4", timeout=10)
    assert response.status_code == 200 and response.json()["data"][0]["id"] == "stub-engine"
    recorded = engine_stub.requests[-1]
    assert recorded.path == "/v1/models" and recorded.query == "limit=3&x=%C3%A4"


def test_multipart_upload_is_passed_on_unchanged(gateway, engine_stub):
    boundary = "----gwboundary"
    audio = bytes(range(256)) * 400 + b"\r\n--" + boundary.encode() + b"-notend\r\n"
    body = (
        f"--{boundary}\r\nContent-Disposition: form-data; name=\"model\"\r\n\r\nwhisper\r\n"
        f"--{boundary}\r\nContent-Disposition: form-data; name=\"file\"; filename=\"a.wav\"\r\n"
        "Content-Type: audio/wav\r\n\r\n"
    ).encode() + audio + f"\r\n--{boundary}--\r\n".encode()
    content_type = f"multipart/form-data; boundary={boundary}"
    response = httpx.post(
        gateway.url + "/v1/echo", content=body, headers={"Content-Type": content_type}, timeout=30
    )
    assert response.content == body
    assert response.headers["content-type"] == content_type
    recorded = engine_stub.requests[-1]
    assert recorded.body == body and recorded.headers["content-type"] == content_type


def test_upstream_error_status_and_body_are_passed_on(gateway, engine_stub):
    response = post(gateway.url, chat_body("MODE:http=429", stream=False))
    direct = post(engine_stub.url, chat_body("MODE:http=429", stream=False))
    assert response.status_code == 429
    assert response.content == direct.content


def test_unknown_upstream_path_is_the_upstreams_404(gateway):
    response = httpx.get(gateway.url + "/v1/does-not-exist", timeout=10)
    assert response.status_code == 404 and response.json()["error"]["type"] == "not_found"


def test_paths_outside_v1_are_not_proxied(gateway, engine_stub):
    assert httpx.get(gateway.url + "/chat/completions", timeout=10).status_code == 404
    assert engine_stub.requests == []


def test_many_parallel_streams(gateway, engine_stub: EngineStub):
    import concurrent.futures

    body = chat_body("parallel MODE:ntok=20 MODE:slow=0.01", stream=True)
    expected = post(engine_stub.url, body).content
    with concurrent.futures.ThreadPoolExecutor(16) as pool:
        results = list(pool.map(lambda _: post(gateway.url, body, BYPASS).content, range(32)))
    assert all(content == expected for content in results)
    assert gateway.wait_idle()
