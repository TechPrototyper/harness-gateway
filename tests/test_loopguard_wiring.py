"""Loop guard inside a real gateway (docs/loop-waechter.md): what the client sees, what the log says, what the upstream gets.

Runs the gateway against the scripted engine stub (``tests/stubs/json_engine_stub.py``), which says exactly the text
the test gives it. All data is synthetic. The pure logic is in ``tests/test_loopguard.py``.
"""

from __future__ import annotations

import json
from collections.abc import Callable, Iterator
from pathlib import Path
from typing import Any

import httpx
import pytest

from gateway.config import Settings, parse_policy_text
from tests.gateway_server import GatewayThread
from tests.stubs.json_engine_stub import JsonEngineStub
from tests.test_jsonguard import chunks_of, events_of, log_lines, streamed_content

POLICY = parse_policy_text(
    """
version: 1
clients:
  enforcer: {sensitivity: intern, loopguard: {mode: enforce}}
  dropper: {sensitivity: intern, loopguard: {mode: enforce, final_turn_tools: drop}}
  quiet-enforcer: {sensitivity: intern, stages: {heartbeat: false}, loopguard: {mode: enforce}}
  observer: {sensitivity: intern}
  without: {sensitivity: intern, stages: {loopguard: false}}
""",
    "loopguard-wiring",
)

BLOCK = "Also sind es 5 Äpfel und 3 Äpfel, zusammen 8 Äpfel im Korb, und das ist die Antwort.\n"
INTRO = "Die Aufgabe fragt nach der Zahl der Äpfel im Korb.\n"
LOOP = INTRO + BLOCK * 1500
TOOLS = [{"type": "function", "function": {"name": "f", "parameters": {"type": "object", "properties": {}}}}]
JSON_OBJECT = {"type": "json_object"}


@pytest.fixture
def stub() -> Iterator[JsonEngineStub]:
    with JsonEngineStub() as running:
        yield running  # type: ignore[misc]


@pytest.fixture
def start(stub: JsonEngineStub, tmp_path: Path) -> Iterator[Callable[..., GatewayThread]]:
    started: list[GatewayThread] = []

    def factory(**overrides: Any) -> GatewayThread:
        settings = Settings(upstream_url=stub.url, data_dir=str(tmp_path / "data"), log_dir=str(tmp_path / "log"), **overrides)
        gateway = GatewayThread(settings, POLICY).start()
        started.append(gateway)
        return gateway

    yield factory
    for gateway in started:
        gateway.stop()


def ask(gateway: GatewayThread, client: str | None = "enforcer", *, stream: bool = True, headers: dict[str, str] | None = None, **body: Any) -> httpx.Response:
    payload: dict[str, Any] = {"model": "stub-model", "stream": stream, "messages": [{"role": "user", "content": "q"}], **body}
    sent = {"Content-Type": "application/json", **(headers or {})}
    if client is not None:
        sent["X-Inference-Client-Id"] = client
    return httpx.post(gateway.url + "/v1/chat/completions", content=json.dumps(payload).encode(), headers=sent, timeout=120)


def last_chunk(response: httpx.Response) -> dict[str, Any]:
    return chunks_of(response.content)[-1]


def ended_with_done(response: httpx.Response) -> bool:
    events = [e for e in events_of(response.content) if not e.comment_only]
    return bool(events) and events[-1].is_done


def loop_lines(gateway: GatewayThread) -> list[dict[str, Any]]:
    return [line for line in log_lines(gateway) if line["ev"] == "loopguard"]


def end_line(gateway: GatewayThread) -> dict[str, Any]:
    assert gateway.wait_idle()
    return [line for line in log_lines(gateway) if line["ev"] == "end"][-1]


# =========================================================================== text level, mode enforce


def test_enforce_ends_a_looping_stream_with_finish_reason_gateway_field_and_done(start, stub):
    stub.script = [{"content": LOOP, "piece": 24}]
    gateway = start()
    response = ask(gateway)
    assert response.status_code == 200
    assert "loopguard=enforce" in response.headers["x-gateway-applied"]

    # the client got the beginning of the answer, a regular last chunk and [DONE]: no error event, no abrupt end
    text = streamed_content(response.content)
    assert text.startswith(INTRO + BLOCK) and len(text) < len(LOOP) // 10
    final = last_chunk(response)
    assert final["choices"] == [{"index": 0, "delta": {}, "finish_reason": "stop"}]
    assert final["id"] == "chatcmpl-json" and final["model"] == "stub-model" and final["object"] == "chat.completion.chunk"
    note = final["gateway"]["loop_break"]
    assert note["rule"] == "text_period" and note["period"] == 22 and note["repeats"] >= 3 and note["channel"] == "content"
    assert note["action"] == "end_stream"
    assert final["gateway"]["attempts"] == 1 and final["gateway"]["escalated"] is False
    assert "usage" not in final  # the upstream's usage chunk never came, and the gateway invents none
    assert ended_with_done(response)
    assert not [c for c in chunks_of(response.content) if "error" in c]
    assert sum(1 for c in chunks_of(response.content) for choice in c.get("choices", []) if choice.get("finish_reason")) == 1

    # log and metric were written, and they carry no content
    (line,) = loop_lines(gateway)
    assert line["decision"] == "break" and line["mode"] == "enforce" and line["rule"] == "text_period"
    assert line["action"] == "end_stream"
    assert line["period"] == 22 and line["repeats"] == note["repeats"] and line["channel"] == "content"
    assert line["tokens"] > 0 and line["text_tokens"] >= 500 and line["rid"] == response.headers["x-request-id"]
    assert gateway.gw.metrics.value("gw_loopguard_breaks_total", rule="text_period") == 1
    assert gateway.gw.metrics.value("gw_loopguard_detections_total", rule="text_period", mode="enforce") == 1
    assert end_line(gateway)["reason"] == "loopguard_break"
    whole_log = (Path(gateway.settings.log_dir) / "gateway.log").read_text(encoding="utf-8")
    assert "Äpfel" not in whole_log and "Korb" not in whole_log
    assert "gw_loopguard_breaks_total" in httpx.get(gateway.url + "/_gw/metrics").text


def test_enforce_ends_a_loop_in_the_reasoning_field(start, stub):
    stub.script = [{"reasoning": BLOCK * 300, "content": "Die Antwort ist 8."}]
    gateway = start()
    response = ask(gateway)
    final = last_chunk(response)
    assert final["gateway"]["loop_break"]["channel"] == "reasoning"
    assert final["choices"][0]["finish_reason"] == "stop" and ended_with_done(response)
    assert streamed_content(response.content) == ""  # the answer itself never started
    reasoning = "".join(c["choices"][0]["delta"].get("reasoning_content") or "" for c in chunks_of(response.content) if c.get("choices"))
    assert 0 < len(reasoning) < len(BLOCK) * 60


def test_enforce_through_the_tool_guard_relay(start, stub):
    """A request that offers tools is relayed by the tool guard: the loop guard works there as well."""
    stub.script = [{"content": LOOP, "piece": 24}]
    gateway = start()
    response = ask(gateway, tools=TOOLS)
    assert "toolguard=armed" in response.headers["x-gateway-applied"] and "loopguard=enforce" in response.headers["x-gateway-applied"]
    final = last_chunk(response)
    assert final["choices"][0]["finish_reason"] == "stop" and ended_with_done(response)
    assert final["gateway"]["loop_break"]["rule"] == "text_period"
    assert final["gateway"]["toolguard"] == {"repairs": 0, "retries": 0}
    assert len(streamed_content(response.content)) < len(LOOP) // 10
    assert len(stub.chat_requests) == 1  # the guard ends, it does not ask again
    assert end_line(gateway)["reason"] == "loopguard_break"


def test_enforce_under_the_json_guard_is_an_error_event_because_no_document_can_be_delivered(start, stub):
    element = '{"id": 1, "name": "Eintrag", "tags": ["a", "b"], "note": "immer dasselbe Element"}, '
    stub.script = [{"content": '{"items": [' + element * 1500, "piece": 24}]
    gateway = start()
    response = ask(gateway, response_format=JSON_OBJECT)
    assert response.status_code == 200  # the heartbeat had started the answer
    payloads = chunks_of(response.content)
    error = payloads[-1]
    assert error["error"]["type"] == "gateway_loop_detected" and error["error"]["code"] == "loop_detected"
    assert error["error"]["retryable"] is False and error["error"]["message"].startswith("Fehler: Schleife erkannt (text_period)")
    assert error["gateway"]["loop_break"]["rule"] == "text_period" and error["gateway"]["loop_break"]["action"] == "reject"
    assert loop_lines(gateway)[0]["action"] == "reject"
    assert not ended_with_done(response) and streamed_content(response.content) == ""
    assert len(stub.chat_requests) == 1
    assert gateway.gw.metrics.value("gw_loopguard_breaks_total", rule="text_period") == 1


def test_enforce_under_the_json_guard_without_heartbeat_is_a_real_422(start, stub):
    element = '{"id": 1, "name": "Eintrag", "tags": ["a", "b"], "note": "immer dasselbe Element"}, '
    stub.script = [{"content": '{"items": [' + element * 1500, "piece": 24}]
    gateway = start()
    response = ask(gateway, "quiet-enforcer", response_format=JSON_OBJECT)
    assert response.status_code == 422
    body = response.json()
    assert body["error"]["type"] == "gateway_loop_detected" and body["gateway"]["loop_break"]["channel"] == "content"
    assert end_line(gateway)["reason"] == "loopguard_break"


# =========================================================================== text level, other modes


def test_observe_reports_and_lets_the_stream_run_to_its_end(start, stub):
    stub.script = [{"content": LOOP, "piece": 24}]
    gateway = start()
    for client in ("observer", None, "nicht-gelistet"):
        response = ask(gateway, client)
        assert "loopguard=observe" in response.headers["x-gateway-applied"], client
        assert streamed_content(response.content) == LOOP and ended_with_done(response)
        noted = [c["gateway"] for c in chunks_of(response.content) if "gateway" in c]
        assert len(noted) == 1 and noted[0]["loop_observed"]["rule"] == "text_period" and "loop_break" not in noted[0]
    lines = loop_lines(gateway)
    assert [line["decision"] for line in lines] == ["observe"] * 3  # one line per stream, not one per window
    assert gateway.gw.metrics.value("gw_loopguard_detections_total", rule="text_period", mode="observe") == 3
    assert gateway.gw.metrics.total("gw_loopguard_breaks_total") == 0
    assert end_line(gateway)["reason"] == "ok"


@pytest.mark.parametrize(
    ("client", "headers", "applied"),
    [
        ("without", {}, "loopguard=off"),
        ("enforcer", {"X-Gateway-Disable": "loopguard"}, "loopguard=off"),
        ("enforcer", {"X-Gateway-Bypass": "all"}, "bypass=all"),
    ],
)
def test_switched_off_the_guard_does_nothing(start, stub, client, headers, applied):
    stub.script = [{"content": LOOP, "piece": 24}]
    gateway = start()
    response = ask(gateway, client, headers=headers)
    assert applied in response.headers["x-gateway-applied"] and "loopguard=enforce" not in response.headers["x-gateway-applied"]
    assert streamed_content(response.content) == LOOP and ended_with_done(response)
    assert "loop_" not in response.text
    assert loop_lines(gateway) == [] and gateway.gw.metrics.total("gw_loopguard_detections_total") == 0


def test_a_raw_model_is_not_watched_unless_the_client_asks(start, stub):
    stub.script = [{"content": LOOP, "piece": 24}]
    gateway = start()
    untouched = ask(gateway, model="raw-stub")
    assert streamed_content(untouched.content) == LOOP
    watched = ask(gateway, model="raw-stub", headers={"X-Gateway-Enable": "loopguard"})
    assert "loop_break" in last_chunk(watched)["gateway"]


# =========================================================================== text level, what must never be cut


def test_long_legitimate_answers_pass_untouched_in_enforce(start, stub):
    table = "| Nr. | Wert | Quadrat |\n|---|---|---|\n" + "".join(f"| {n} | {n * 7 % 97} | {n * n} |\n" for n in range(1, 3001))
    code = "def test_squares():\n" + "".join(f"    assert square({n}) == {n * n}\n" for n in range(2500))
    sums = "".join(f"Schritt {n}: {n} * 13 = {n * 13}, plus {n + 2} ergibt {n * 13 + n + 2}.\n" for n in range(1, 2501))
    gateway = start()
    for text in (table, code, sums):
        stub.script = [{"content": text, "piece": 40}]
        response = ask(gateway, stream_options={"include_usage": True})
        assert streamed_content(response.content) == text and ended_with_done(response)
        assert "loop_" not in response.text
        assert [c["usage"] for c in chunks_of(response.content) if c.get("usage")]  # the upstream's own end came through
    assert loop_lines(gateway) == [] and end_line(gateway)["reason"] == "ok"


def test_the_size_of_an_answer_never_ends_it(start, stub):
    """Far past the RUNAWAY alarm level of the watchdog, in mode enforce: the stream runs to its end. Only a loop ends one."""
    text = "".join(f"Zeile {n}: Wert {n * 31} und Kennung k{n}.\n" for n in range(6000))
    stub.script = [{"content": text, "piece": 6}]
    gateway = start(watchdog_runaway_tokens=50)
    response = ask(gateway)
    assert streamed_content(response.content) == text and ended_with_done(response)
    assert "loop_" not in response.text
    assert gateway.gw.registry.recent()[0]["output_tokens_est"] > 50 * 100
    assert end_line(gateway)["reason"] == "ok" and loop_lines(gateway) == []


def test_text_without_a_stream_is_not_judged(start, stub):
    """The whole answer arrives at once: there is nothing left to end, and the guard does not rewrite a finished answer."""
    stub.script = [{"content": LOOP}]
    gateway = start()
    response = ask(gateway, stream=False)
    assert response.status_code == 200 and response.json()["choices"][0]["message"]["content"] == LOOP
    assert "loop_break" not in response.json()["gateway"] and loop_lines(gateway) == []


# =========================================================================== tool level

SECRET_TOOL = "geheimes_werkzeug_4711"
SECRET_VALUE = "streng-vertraulicher-wert"


def tool_history(results: list[str], *, name: str = SECRET_TOOL) -> list[dict[str, Any]]:
    messages: list[dict[str, Any]] = [{"role": "user", "content": "Lies die Datei."}]
    for number, outcome in enumerate(results):
        call = {"id": f"c{number}", "type": "function", "function": {"name": name, "arguments": json.dumps({"q": SECRET_VALUE})}}
        messages += [{"role": "assistant", "content": "", "tool_calls": [call]}, {"role": "tool", "tool_call_id": f"c{number}", "content": outcome}]
    return messages


OFFERED = [{"type": "function", "function": {"name": SECRET_TOOL, "parameters": {"type": "object", "properties": {"q": {"type": "string"}}}}}]


def answer_of(response: httpx.Response, stream: bool) -> tuple[str, str, dict[str, Any], bool]:
    """Text, finish reason and ``gateway`` field of an answer, and whether it carries any tool call."""
    if not stream:
        body = response.json()
        choice = body["choices"][0]
        return choice["message"].get("content") or "", choice["finish_reason"], body["gateway"], "tool_calls" in choice["message"]
    chunks = chunks_of(response.content)
    finishes = [choice["finish_reason"] for c in chunks for choice in c.get("choices", []) if choice.get("finish_reason")]
    carried = any("tool_calls" in choice.get("delta", {}) for c in chunks for choice in c.get("choices", []))
    (field,) = [c["gateway"] for c in chunks if "gateway" in c]
    assert ended_with_done(response) and len(finishes) == 1
    return streamed_content(response.content), finishes[0], field, carried


SUMMARY = "Stand: Die Datei ließ sich nicht lesen. Es blockiert der fehlende Zugriff."
REMOVED_CALL = {"id": "neu1", "type": "function", "function": {"name": SECRET_TOOL, "arguments": json.dumps({"q": SECRET_VALUE})}}


@pytest.mark.parametrize("stream", [False, True])
def test_enforce_turns_a_tool_loop_into_one_final_turn_without_tools(start, stub, stream):
    stub.script = [SUMMARY]
    gateway = start()
    messages = tool_history(["Ergebnis " + SECRET_VALUE] * 3)
    response = ask(gateway, stream=stream, tools=OFFERED, tool_choice="auto", messages=messages)
    assert response.status_code == 200, response.text
    assert "loopguard=enforce" in response.headers["x-gateway-applied"] and response.headers["x-request-id"]

    # the model was asked once more, without a way to call a tool, and with the note as the last message
    (sent,) = stub.chat_requests
    assert sent.json["tool_choice"] == "none" and sent.json["tools"] == OFFERED
    assert sent.json["messages"][:-1] == messages  # the client's history, as it came
    note = sent.json["messages"][-1]
    assert note["role"] == "user" and note["content"].startswith("Hinweis des Gateways: Schleife erkannt (tool_repeat). Derselbe Werkzeugaufruf hat 3-mal in Folge")
    assert "keine weiteren Werkzeugaufrufe" in note["content"] and "Fasse den erreichten Stand zusammen" in note["content"]
    assert SECRET_TOOL not in note["content"] and SECRET_VALUE not in note["content"]

    # the client gets the model's text as a regular answer, and the gateway field says what happened
    text, finish, field, carried = answer_of(response, stream)
    assert text == SUMMARY and finish == "stop" and carried is False
    assert field["loop_break"] == {"rule": "tool_repeat", "period": 1, "repeats": 3, "channel": "tools", "action": "final_turn"}
    assert field["attempts"] == 1

    # log and metric as before, content-free
    (line,) = loop_lines(gateway)
    assert (line["decision"], line["action"], line["rule"], line["period"], line["repeats"], line["channel"]) == (
        "break", "final_turn", "tool_repeat", 1, 3, "tools",
    )
    assert gateway.gw.metrics.value("gw_loopguard_breaks_total", rule="tool_repeat") == 1
    assert gateway.gw.metrics.total("gw_loopguard_final_turn_calls_removed_total") == 0
    end = end_line(gateway)
    assert end["reason"] == "ok" and end["status"] == 200
    whole_log = (Path(gateway.settings.log_dir) / "gateway.log").read_text(encoding="utf-8")
    assert SECRET_TOOL not in whole_log and SECRET_VALUE not in whole_log and "Zugriff" not in whole_log
    assert not [line for line in log_lines(gateway) if line["ev"] == "loopguard_final_turn"]


@pytest.mark.parametrize("stream", [False, True])
def test_a_tool_call_in_the_final_turn_is_removed_and_nothing_is_asked_again(start, stub, stream):
    """An engine that calls a tool in spite of ``tool_choice: none``: the call never reaches the client. No retry."""
    stub.script = [{"content": "Ich versuche es noch einmal.", "tool_calls": [REMOVED_CALL], "finish": "tool_calls"}]
    gateway = start()
    response = ask(gateway, stream=stream, tools=OFFERED, messages=tool_history(["gleich"] * 3))
    assert response.status_code == 200
    text, finish, field, carried = answer_of(response, stream)
    assert text == "Ich versuche es noch einmal." and finish == "stop" and carried is False
    assert field["loop_break"]["action"] == "final_turn" and field["loop_break"]["tool_calls_removed"] == 1
    assert SECRET_TOOL not in response.text and SECRET_VALUE not in response.text and "neu1" not in response.text
    assert len(stub.chat_requests) == 1
    (line,) = [line for line in log_lines(gateway) if line["ev"] == "loopguard_final_turn"]
    assert line["tool_calls_removed"] == 1 and line["fallback_text"] is False
    assert gateway.gw.metrics.total("gw_loopguard_final_turn_calls_removed_total") == 1
    assert gateway.gw.metrics.total("gw_toolguard_total") == 0  # the tool guard judged nothing: no repair, no retry
    assert end_line(gateway)["reason"] == "ok"


@pytest.mark.parametrize("stream", [False, True])
def test_a_final_turn_that_is_only_a_tool_call_ends_as_text_all_the_same(start, stub, stream):
    # an unknown tool with broken arguments: outside a final turn the tool guard would send this back to the model
    broken = {"id": "neu2", "type": "function", "function": {"name": "gibt_es_nicht", "arguments": '{"q": '}}
    stub.script = [{"content": None, "tool_calls": [broken], "finish": "tool_calls"}]
    gateway = start()
    response = ask(gateway, stream=stream, tools=OFFERED, messages=tool_history(["Error: nein"] * 3))
    text, finish, field, carried = answer_of(response, stream)
    assert text.startswith("Fehler: Schleife erkannt (tool_error_repeat).") and "nicht zugestellt" in text
    assert finish == "stop" and carried is False and "gibt_es_nicht" not in response.text
    assert field["loop_break"]["rule"] == "tool_error_repeat" and field["loop_break"]["tool_calls_removed"] == 1
    assert len(stub.chat_requests) == 1 and field["toolguard"] == {"repairs": 0, "retries": 0}
    (line,) = [line for line in log_lines(gateway) if line["ev"] == "loopguard_final_turn"]
    assert line["fallback_text"] is True


def test_final_turn_tools_drop_takes_the_tools_out_of_the_request(start, stub):
    stub.script = [SUMMARY]
    gateway = start()
    messages = tool_history(["gleich"] * 3)
    response = ask(gateway, "dropper", stream=False, tools=OFFERED, tool_choice="auto", parallel_tool_calls=False, messages=messages)
    assert response.status_code == 200 and response.json()["choices"][0]["message"]["content"] == SUMMARY
    (sent,) = stub.chat_requests
    assert not {"tools", "tool_choice", "parallel_tool_calls"} & set(sent.json)
    assert sent.json["messages"][:-1] == messages and sent.json["messages"][-1]["role"] == "user"
    assert response.json()["gateway"]["loop_break"]["action"] == "final_turn"


def test_enforce_tool_rules_error_repeat_and_cycle(start, stub):
    stub.script = [SUMMARY]
    gateway = start()
    failing = tool_history([f"Error: Versuch {n} gescheitert" for n in range(3)])
    assert ask(gateway, stream=False, messages=failing, tools=OFFERED).json()["gateway"]["loop_break"]["rule"] == "tool_error_repeat"
    cycle: list[dict[str, Any]] = [{"role": "user", "content": "q"}]
    for n in range(3):
        for name in ("edit", "test"):
            call = {"id": f"{name}{n}", "type": "function", "function": {"name": name, "arguments": "{}"}}
            cycle += [{"role": "assistant", "content": None, "tool_calls": [call]}, {"role": "tool", "tool_call_id": f"{name}{n}", "content": "wie zuvor"}]
    note = ask(gateway, stream=False, messages=cycle).json()["gateway"]["loop_break"]
    assert (note["rule"], note["period"], note["repeats"], note["action"]) == ("tool_cycle", 2, 3, "final_turn")
    # a history of tool calls without tools on offer: the note goes in, no tool_choice is invented
    assert len(stub.chat_requests) == 2 and "tool_choice" not in stub.chat_requests[1].json
    assert stub.chat_requests[1].json["messages"][-1]["content"].startswith("Hinweis des Gateways: Schleife erkannt (tool_cycle).")


def test_the_json_guard_stays_out_of_a_final_turn(start, stub):
    """The answer of a final turn is the model's summary in plain text: nothing a JSON guard could repair or retry."""
    stub.script = ["Das ist kein JSON, sondern der Stand."]
    gateway = start()
    response = ask(gateway, stream=False, tools=OFFERED, response_format=JSON_OBJECT, messages=tool_history(["gleich"] * 3))
    assert response.status_code == 200 and "jsonguard=skipped (loop final turn)" in response.headers["x-gateway-applied"]
    assert response.json()["choices"][0]["message"]["content"] == "Das ist kein JSON, sondern der Stand."
    assert len(stub.chat_requests) == 1 and "jsonguard" not in response.json()["gateway"]
    assert [line["reason"] for line in log_lines(gateway) if line["ev"] == "jsonguard_skipped"] == ["loop_final_turn"]


def test_a_final_turn_that_loops_in_its_text_is_ended_by_the_text_level(start, stub):
    """No second loop: the final turn is watched like every other stream."""
    stub.script = [{"content": LOOP, "piece": 24}]
    gateway = start()
    response = ask(gateway, tools=OFFERED, messages=tool_history(["gleich"] * 3))
    final = last_chunk(response)
    assert final["choices"][0]["finish_reason"] == "stop" and ended_with_done(response)
    assert final["gateway"]["loop_break"]["rule"] == "text_period" and final["gateway"]["loop_break"]["action"] == "end_stream"
    assert [(line["rule"], line["action"]) for line in loop_lines(gateway)] == [("tool_repeat", "final_turn"), ("text_period", "end_stream")]
    assert len(stub.chat_requests) == 1 and end_line(gateway)["reason"] == "loopguard_break"


def test_the_turn_after_a_final_turn_is_an_ordinary_one(start, stub):
    """The client takes the summary into its history: the loop is over, tools are back."""
    stub.script = ["weiter"]
    gateway = start()
    after = tool_history(["gleich"] * 3) + [{"role": "assistant", "content": SUMMARY}, {"role": "user", "content": "Dann lies die andere Datei."}]
    response = ask(gateway, stream=False, tools=OFFERED, tool_choice="auto", messages=after)
    assert response.status_code == 200 and "loop_break" not in response.json()["gateway"]
    (sent,) = stub.chat_requests
    assert sent.json["tool_choice"] == "auto" and sent.json["messages"] == after and loop_lines(gateway) == []


def test_polling_and_ordinary_tool_use_go_through_in_enforce(start, stub):
    stub.script = ["weiter"]
    gateway = start()
    polling = tool_history([f"läuft, {n} %" for n in range(0, 100, 5)])
    twice = tool_history(["gleich", "gleich"])
    after_user = tool_history(["gleich"] * 3) + [{"role": "user", "content": "Bitte anders."}]
    for messages in (polling, twice, after_user):
        response = ask(gateway, stream=False, tools=OFFERED, messages=messages)
        assert response.status_code == 200, response.text
        assert response.json()["choices"][0]["message"]["content"] == "weiter"
        assert "loop_break" not in response.json()["gateway"] and "loop_observed" not in response.json()["gateway"]
    assert len(stub.chat_requests) == 3 and loop_lines(gateway) == []
    # the upstream got the history as the client sent it
    assert stub.chat_requests[0].json["messages"] == polling


@pytest.mark.parametrize("stream", [False, True])
def test_observe_reports_a_tool_loop_and_forwards_the_request(start, stub, stream):
    stub.script = ["weiter"]
    gateway = start()
    messages = tool_history(["gleich"] * 4)
    response = ask(gateway, "observer", stream=stream, tools=OFFERED, messages=messages)
    assert response.status_code == 200 and len(stub.chat_requests) == 1
    assert stub.chat_requests[0].json["messages"] == messages
    note = (last_chunk(response) if stream else response.json())["gateway"]["loop_observed"]
    assert note == {"rule": "tool_repeat", "period": 1, "repeats": 4, "channel": "tools"}
    (line,) = loop_lines(gateway)
    assert line["decision"] == "observe" and gateway.gw.metrics.total("gw_loopguard_breaks_total") == 0
    assert end_line(gateway)["reason"] == "ok"
