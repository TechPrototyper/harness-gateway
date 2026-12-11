"""The local-only chat client (eval/gepa/lm.py) against a small HTTP server on 127.0.0.1 (ephemeral port)."""

from __future__ import annotations

import json
import threading
from collections.abc import Iterator
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any

import pytest

from eval.gepa import lm

ALLOWED = ["gpu-a"]


def sse(*events: dict[str, Any]) -> bytes:
    return b"".join(b"data: " + json.dumps(e).encode() + b"\n\n" for e in events) + b"data: [DONE]\n\n"


class Server:
    def __init__(self) -> None:
        self.bodies: list[dict[str, Any]] = []
        self.headers: list[dict[str, str]] = []
        self.reply: tuple[int, bytes] = (200, b"")
        outer = self

        class Handler(BaseHTTPRequestHandler):
            def do_POST(self) -> None:
                length = int(self.headers["Content-Length"])
                outer.bodies.append(json.loads(self.rfile.read(length)))
                outer.headers.append(dict(self.headers))
                status, payload = outer.reply
                self.send_response(status)
                self.send_header("Content-Type", "text/event-stream")
                self.end_headers()
                self.wfile.write(payload)

            def log_message(self, *args: Any) -> None:
                pass

        self.httpd = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        self.url = f"http://127.0.0.1:{self.httpd.server_address[1]}"
        threading.Thread(target=self.httpd.serve_forever, daemon=True).start()


@pytest.fixture()
def server() -> Iterator[Server]:
    s = Server()
    yield s
    s.httpd.shutdown()


@pytest.fixture(autouse=True)
def no_sleep(monkeypatch):
    monkeypatch.setattr(lm.time, "sleep", lambda s: None)


def chunk(delta: dict[str, Any], finish: str | None = None) -> dict[str, Any]:
    return {"choices": [{"delta": delta, "finish_reason": finish}]}


def test_models_must_be_on_the_allow_list_and_not_cloud_names():
    assert lm.assert_local_model("gpu-a", ALLOWED) == "gpu-a"
    for name in ("gpt-5", "openai/gpt-5", "anthropic/claude", "azure/x", "vendor-cloud-model", ""):
        with pytest.raises(lm.RefusedTarget):
            lm.assert_local_model(name, ALLOWED + ["openai/gpt-5", "vendor-cloud-model"])
    with pytest.raises(lm.RefusedTarget):
        lm.assert_local_model("gpu-a", [])


@pytest.mark.parametrize("url", ["http://127.0.0.1:4000", "http://10.1.2.3:4000", "http://192.168.1.5", "http://localhost:4000",
                                 "http://litellm:4000", "http://litellm.llm.svc.cluster.local:4000", "http://box.local:4000"])
def test_local_targets_are_accepted(url):
    assert lm.assert_local_url(url).host


@pytest.mark.parametrize("url", ["https://127.0.0.1:4000", "http://api.openai.com", "http://8.8.8.8:4000", "http://example.org",
                                 "http://127.0.0.1:18000", "http://10.0.0.1:18102", "http://localhost:18104"])
def test_other_targets_and_reserved_ports_are_refused(url):
    with pytest.raises(lm.RefusedTarget):
        lm.assert_local_url(url)


def test_a_cloud_model_or_url_cannot_even_construct_a_client():
    with pytest.raises(lm.RefusedTarget):
        lm.LocalChat("http://127.0.0.1:4000", "openai/gpt-5", ALLOWED)
    with pytest.raises(lm.RefusedTarget):
        lm.LocalChat("http://api.example.org", "gpu-a", ALLOWED)


def test_body_has_no_token_limit_and_refuses_one_in_extra():
    chat = lm.LocalChat("http://127.0.0.1:4000", "gpu-a", ALLOWED, extra={"chat_template_kwargs": {"reasoning_effort": "low"}})
    body = chat.build_body([{"role": "user", "content": "x"}])
    assert body["stream"] is True and body["temperature"] == 0.0 and "max_tokens" not in json.dumps(body)
    limited = lm.LocalChat("http://127.0.0.1:4000", "gpu-a", ALLOWED, extra={"chat_template_kwargs": {"max" + "_tokens": 5}})
    with pytest.raises(ValueError):
        limited.build_body([{"role": "user", "content": "x"}])


def test_streamed_text_is_assembled_and_the_key_is_sent(server):
    server.reply = (200, sse(chunk({"content": "Hallo "}), chunk({"content": "Welt"}, "stop"), {"usage": {"prompt_tokens": 3, "completion_tokens": 2}}))
    chat = lm.LocalChat(server.url, "gpu-a", ALLOWED, key="schluessel-nur-im-test")
    assert chat("Hi") == "Hallo Welt"
    assert server.bodies[0]["messages"] == [{"role": "user", "content": "Hi"}]
    assert server.headers[0]["Authorization"] == "Bearer schluessel-nur-im-test"
    assert (chat.counters.calls, chat.counters.prompt_tokens, chat.counters.completion_tokens) == (1, 3, 2)


def test_tool_calls_are_assembled_from_deltas(server):
    server.reply = (200, sse(
        chunk({"tool_calls": [{"index": 0, "id": "c1", "function": {"name": "get_wea", "arguments": '{"ci'}}]}),
        chunk({"tool_calls": [{"index": 0, "function": {"name": "ther", "arguments": 'ty": "Kiel"}'}}]}, "tool_calls")))
    result = lm.LocalChat(server.url, "gpu-a", ALLOWED).chat([{"role": "user", "content": "?"}], [{"type": "function"}])
    call = result.message["tool_calls"][0]
    assert call["id"] == "c1" and call["function"] == {"name": "get_weather", "arguments": '{"city": "Kiel"}'}
    assert server.bodies[0]["tool_choice"] == "auto"


@pytest.mark.parametrize("reply, kind", [
    ((500, b""), "http_500"), ((401, b""), "http_401"),
    ((200, sse(chunk({"content": "abgeschnitten"}, "length"))), "finish_length"),
    ((200, sse(chunk({"content": "kein Ende"}))), "no_finish_reason"),
    ((200, b"data: {kaputt\n\n"), "stream_garbled"),
])
def test_every_way_of_not_getting_an_answer_is_a_transport_error(server, reply, kind):
    server.reply = reply
    with pytest.raises(lm.TransportError) as caught:
        lm.LocalChat(server.url, "gpu-a", ALLOWED).chat([{"role": "user", "content": "?"}])
    assert caught.value.kind == kind


def test_gateway_errors_are_retried_and_then_raised(server):
    server.reply = (503, b"")
    with pytest.raises(lm.TransportError):
        lm.LocalChat(server.url, "gpu-a", ALLOWED).chat([{"role": "user", "content": "?"}])
    assert len(server.bodies) == lm.RETRIES


def test_no_server_is_a_transport_error():
    with pytest.raises(lm.TransportError) as caught:
        lm.LocalChat("http://127.0.0.1:9", "gpu-a", ALLOWED).chat([{"role": "user", "content": "?"}])
    assert caught.value.kind == "connect_or_send"


def test_key_file_is_read_stripped_and_missing_means_none(tmp_path):
    path = tmp_path / "key"
    path.write_text("abc\n", encoding="utf-8")
    assert lm.read_key(path) == "abc" and lm.read_key(None) == "none"
