"""The engine stub must produce every fault reproducibly. Client-side timeouts below exist
only in tests (to notice a silent stub); the gateway code has none."""

from __future__ import annotations

import json
import time

import httpx
import pytest

from tests.stubs.engine_stub import BAD_TOOL_KINDS, build_tool_call, parse_modes

CHAT = "/v1/chat/completions"
TOOLS = [
    {
        "type": "function",
        "function": {
            "name": "search",
            "parameters": {
                "type": "object",
                "properties": {"query": {"type": "string"}, "limit": {"type": "integer"}, "note": {"type": "string"}},
                "required": ["query", "limit"],
            },
        },
    }
]
FAST = httpx.Timeout(connect=2.0, read=5.0, write=2.0, pool=2.0)
IMPATIENT = httpx.Timeout(connect=2.0, read=0.6, write=2.0, pool=2.0)


def payload(text: str, *, stream: bool = True, tools: list | None = None) -> dict:
    body: dict = {"model": "local-main", "messages": [{"role": "user", "content": text}], "stream": stream}
    if tools:
        body["tools"] = tools
    return body


def sse_lines(response: httpx.Response) -> list[str]:
    return [line for line in response.iter_lines() if line]


def stream_raw(stub, text: str, *, timeout=FAST, tools=None) -> list[str]:
    with httpx.Client(timeout=timeout) as client:
        with client.stream("POST", stub.url + CHAT, json=payload(text, tools=tools)) as response:
            assert response.status_code == 200
            return sse_lines(response)


def events_of(lines: list[str]) -> list[dict]:
    return [json.loads(line[6:]) for line in lines if line.startswith("data: ") and line != "data: [DONE]"]


def post(stub, text: str, *, stream: bool = False, tools=None, timeout=FAST) -> httpx.Response:
    return httpx.post(stub.url + CHAT, json=payload(text, stream=stream, tools=tools), timeout=timeout)


# ----------------------------------------------------------------- happy paths


def test_parse_modes():
    assert parse_modes("hello MODE:gap=2.5 MODE:fin and MODE:badtool=json") == {
        "gap": "2.5",
        "fin": "",
        "badtool": "json",
    }


def test_stream_ends_with_done(engine_stub):
    lines = stream_raw(engine_stub, "hello")
    assert lines[-1] == "data: [DONE]"
    events = events_of(lines)
    content = "".join(e["choices"][0]["delta"].get("content", "") for e in events if e["choices"])
    assert content == "tok0 tok1 tok2 "
    assert events[-1]["usage"]["completion_tokens"] == 3
    assert any(e["choices"] and e["choices"][0]["finish_reason"] == "stop" for e in events)


def test_non_stream_json(engine_stub):
    response = post(engine_stub, "hello MODE:ntok=5")
    body = response.json()
    assert body["choices"][0]["message"]["content"] == "".join(f"tok{i} " for i in range(5))
    assert body["usage"]["completion_tokens"] == 5


def test_models_health_and_unknown_path(engine_stub):
    assert httpx.get(engine_stub.url + "/v1/models").json()["data"][0]["id"] == "stub-engine"
    assert httpx.get(engine_stub.url + "/health").status_code == 200
    assert httpx.get(engine_stub.url + "/nope").status_code == 404


def test_echo_returns_bytes_unchanged(engine_stub):
    raw = b"--b\r\nContent-Disposition: form-data; name=x\r\n\r\n\x00\x01\xff\r\n--b--\r\n"
    response = httpx.post(
        engine_stub.url + "/v1/echo", content=raw, headers={"Content-Type": "multipart/form-data; boundary=b"}
    )
    assert response.content == raw
    assert response.headers["content-type"] == "multipart/form-data; boundary=b"


def test_requests_are_recorded_with_headers_and_body(engine_stub):
    httpx.post(
        engine_stub.url + CHAT + "?x=1",
        json=payload("hi", stream=False),
        headers={"X-Gateway-Session": "s1", "X-Request-Id": "rid-1"},
    )
    (record,) = engine_stub.chat_requests
    assert record.method == "POST" and record.query == "x=1"
    assert record.headers["x-gateway-session"] == "s1" and record.headers["x-request-id"] == "rid-1"
    assert record.json["messages"][0]["content"] == "hi"
    assert record.extra["attempt"] == 1


def test_metrics_report_running_requests(engine_stub):
    assert "vllm:num_requests_running" in httpx.get(engine_stub.url + "/metrics").text
    engine_stub.running_override = 0
    assert httpx.get(engine_stub.url + "/metrics").text.count('} 0\n') >= 1


def test_streams_are_byte_identical_across_runs(engine_stub):
    first = stream_raw(engine_stub, "same prompt MODE:ntok=4")
    second = stream_raw(engine_stub, "same prompt MODE:ntok=4")
    assert first == second


# ----------------------------------------------------------------- transport faults (stream)


@pytest.mark.parametrize("run", range(3))
def test_fin_mid_stream_is_reproducible(engine_stub, run):
    with pytest.raises(httpx.RemoteProtocolError):
        stream_raw(engine_stub, "x MODE:fin")


@pytest.mark.parametrize("run", range(3))
def test_rst_mid_stream_is_reproducible(engine_stub, run):
    with pytest.raises((httpx.ReadError, httpx.RemoteProtocolError)):
        stream_raw(engine_stub, "x MODE:rst")


def collect_until_failure(stub, text: str) -> list[str]:
    received: list[str] = []
    with httpx.Client(timeout=FAST) as client:
        with client.stream("POST", stub.url + CHAT, json=payload(text)) as response:
            with pytest.raises(httpx.TransportError):
                for line in response.iter_lines():
                    received.append(line)
    return [line for line in received if line.startswith("data: ")]


def test_fin_delivers_exactly_the_events_before_the_fault(engine_stub):
    for _ in range(3):
        events = collect_until_failure(engine_stub, "x MODE:fin MODE:after=2")
        assert len(events) == 2 and "[DONE]" not in "".join(events)


def test_rst_never_delivers_more_than_the_events_before_the_fault(engine_stub):
    # A reset may discard data that the peer has not read yet, so only an upper bound is stable.
    for _ in range(3):
        events = collect_until_failure(engine_stub, "x MODE:rst MODE:after=2")
        assert len(events) <= 2 and "[DONE]" not in "".join(events)


def test_stall_goes_silent_with_the_connection_open(engine_stub):
    received: list[str] = []
    started = time.monotonic()
    with httpx.Client(timeout=IMPATIENT) as client:
        with client.stream("POST", engine_stub.url + CHAT, json=payload("x MODE:stall")) as response:
            assert response.status_code == 200
            with pytest.raises(httpx.ReadTimeout):
                for line in response.iter_lines():
                    received.append(line)
    assert len([line for line in received if line.startswith("data: ")]) == 2
    assert time.monotonic() - started < 5


def test_hang_sends_nothing_at_all(engine_stub):
    with pytest.raises(httpx.ReadTimeout):
        post(engine_stub, "x MODE:hang", stream=True, timeout=IMPATIENT)


def test_gap_pauses_once_then_finishes(engine_stub):
    started = time.monotonic()
    lines = stream_raw(engine_stub, "x MODE:gap=0.5")
    assert time.monotonic() - started >= 0.5
    assert lines[-1] == "data: [DONE]"


def test_nodone_ends_cleanly_without_done(engine_stub):
    lines = stream_raw(engine_stub, "x MODE:nodone")
    assert "data: [DONE]" not in lines
    assert events_of(lines)[-1]["usage"]["prompt_tokens"] == 5


def test_slow_spaces_events(engine_stub):
    started = time.monotonic()
    stream_raw(engine_stub, "x MODE:slow=0.1 MODE:ntok=2")
    assert time.monotonic() - started >= 0.4


@pytest.mark.parametrize("code", [429, 500, 503])
def test_forced_http_errors(engine_stub, code):
    response = post(engine_stub, f"x MODE:http={code}", stream=True)
    assert response.status_code == code
    assert response.json()["error"]["code"] == code


# ----------------------------------------------------------------- transport faults (non-stream)


def test_non_stream_fin_gives_incomplete_body(engine_stub):
    with pytest.raises(httpx.RemoteProtocolError):
        post(engine_stub, "x MODE:fin")


def test_non_stream_rst(engine_stub):
    with pytest.raises((httpx.ReadError, httpx.RemoteProtocolError)):
        post(engine_stub, "x MODE:rst")


def test_non_stream_stall_and_hang(engine_stub):
    with pytest.raises(httpx.ReadTimeout):
        post(engine_stub, "x MODE:stall", timeout=IMPATIENT)
    with pytest.raises(httpx.ReadTimeout):
        post(engine_stub, "x MODE:hang", timeout=IMPATIENT)


# ----------------------------------------------------------------- client disconnect accounting


def test_client_abort_during_stall_is_observed_quickly(engine_stub):
    with httpx.Client(timeout=FAST) as client:
        with client.stream("POST", engine_stub.url + CHAT, json=payload("x MODE:stall")) as response:
            next(response.iter_lines())
        # leaving the context closes the socket
    assert engine_stub.wait_for_disconnect(1, timeout=1.0)


def test_client_abort_during_hang_is_observed(engine_stub):
    with pytest.raises(httpx.ReadTimeout):
        post(engine_stub, "x MODE:hang", stream=True, timeout=IMPATIENT)
    assert engine_stub.wait_for_disconnect(1, timeout=1.0)


def test_in_flight_count_is_visible_and_released(engine_stub):
    with httpx.Client(timeout=FAST) as client:
        with client.stream("POST", engine_stub.url + CHAT, json=payload("x MODE:stall")) as response:
            next(response.iter_lines())
            assert engine_stub.running() == 1
    # generous: this checks the stub, not the gateway, and the suite runs other threads in parallel
    assert engine_stub.wait_for_disconnect(1, timeout=5.0)
    deadline = time.monotonic() + 5.0
    while engine_stub.running() and time.monotonic() < deadline:
        time.sleep(0.02)
    assert engine_stub.running() == 0


# ----------------------------------------------------------------- tool calls


def accumulate_tool_call(events: list[dict]) -> tuple[str, str]:
    name, args = "", ""
    for event in events:
        for choice in event["choices"]:
            for call in choice["delta"].get("tool_calls", []):
                name += call.get("function", {}).get("name", "")
                args += call.get("function", {}).get("arguments", "")
    return name, args


def test_valid_tool_call_matches_request_schema_non_stream(engine_stub):
    message = post(engine_stub, "x MODE:tool", tools=TOOLS).json()["choices"][0]
    assert message["finish_reason"] == "tool_calls"
    call = message["message"]["tool_calls"][0]
    assert call["function"]["name"] == "search"
    assert json.loads(call["function"]["arguments"]) == {"query": "x", "limit": 1}


def test_valid_tool_call_streams_in_fragments(engine_stub):
    events = events_of(stream_raw(engine_stub, "x MODE:tool", tools=TOOLS))
    fragments = [
        c["delta"]["tool_calls"][0]["function"].get("arguments", "")
        for e in events
        for c in e["choices"]
        if c["delta"].get("tool_calls")
    ]
    assert len(fragments) > 2  # header plus several argument pieces
    name, args = accumulate_tool_call(events)
    assert name == "search" and json.loads(args) == {"query": "x", "limit": 1}
    finishes = [c["finish_reason"] for e in events for c in e["choices"] if c["finish_reason"]]
    assert finishes == ["tool_calls"]


def test_default_tool_without_tools_in_request(engine_stub):
    name, args = accumulate_tool_call(events_of(stream_raw(engine_stub, "x MODE:tool")))
    assert name == "get_weather" and json.loads(args) == {"city": "x"}


@pytest.mark.parametrize("kind", BAD_TOOL_KINDS)
@pytest.mark.parametrize("stream", [False, True])
def test_every_bad_tool_kind_is_broken_in_its_own_way(engine_stub, kind, stream):
    text = f"x MODE:badtool={kind}"
    if stream:
        name, args = accumulate_tool_call(events_of(stream_raw(engine_stub, text, tools=TOOLS)))
    else:
        call = post(engine_stub, text, tools=TOOLS).json()["choices"][0]["message"]["tool_calls"][0]
        name, args = call["function"]["name"], call["function"]["arguments"]

    if kind == "json":
        with pytest.raises(ValueError):
            json.loads(args)
    elif kind == "repairable":
        with pytest.raises(ValueError):
            json.loads(args)
        assert "'" in args and args.endswith(",}")
    elif kind == "unknown_tool":
        assert name == "does_not_exist" and json.loads(args)
    elif kind == "empty_name":
        assert name == ""
    elif kind == "missing_arg":
        assert name == "search" and json.loads(args) == {}
    elif kind == "wrong_type":
        parsed = json.loads(args)
        assert name == "search" and not isinstance(parsed["query"], str)


def test_badtool_until_n_recovers_on_the_next_attempt(engine_stub):
    text = "same prompt MODE:badtool=json MODE:until=2"
    results = []
    for _ in range(4):
        call = post(engine_stub, text, tools=TOOLS).json()["choices"][0]["message"]["tool_calls"][0]
        try:
            json.loads(call["function"]["arguments"])
            results.append("valid")
        except ValueError:
            results.append("broken")
    assert results == ["broken", "broken", "valid", "valid"]
    assert [r.extra["attempt"] for r in engine_stub.chat_requests] == [1, 2, 3, 4]


def test_unknown_badtool_kind_is_a_400(engine_stub):
    assert post(engine_stub, "x MODE:badtool=banana").status_code == 400


def test_build_tool_call_is_deterministic():
    body = {"tools": TOOLS}
    assert build_tool_call(body, None) == build_tool_call(body, None)
    assert build_tool_call(body, "wrong_type") == build_tool_call(body, "wrong_type")
