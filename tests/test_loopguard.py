"""Loop guard, pure logic (``gateway.stages.loopguard``, docs/loop-waechter.md): both detectors, positive and negative.

No gateway, no socket. All data is synthetic. The gateway side is in ``tests/test_loopguard_wiring.py``.
"""

from __future__ import annotations

import json
import random
from typing import Any

import pytest

from gateway.config import parse_policy_text
from gateway.optout import applied_header, resolve_request
from gateway.policy import STAGE_NAMES, ClientPolicy, PolicyConfig, PolicyError
from gateway.stages import loopguard as lg
from gateway.stages.toolguard import SIBLING_NOTE

# =========================================================================== tool level


def call(name: str, arguments: Any, call_id: str) -> dict[str, Any]:
    text = arguments if isinstance(arguments, str) else json.dumps(arguments)
    return {"id": call_id, "type": "function", "function": {"name": name, "arguments": text}}


def turn(*calls: dict[str, Any], content: str = "") -> dict[str, Any]:
    return {"role": "assistant", "content": content, "tool_calls": list(calls)}


def result(call_id: str, content: Any) -> dict[str, Any]:
    return {"role": "tool", "tool_call_id": call_id, "content": content}


def user(text: str = "Bitte erledige die Aufgabe.") -> dict[str, Any]:
    return {"role": "user", "content": text}


def history(*steps: tuple[str, Any, Any], start: int = 0) -> list[dict[str, Any]]:
    """A history after one user message: one call and its result per step."""
    messages: list[dict[str, Any]] = [{"role": "system", "content": "Du bist ein Agent."}, user()]
    for number, (name, arguments, outcome) in enumerate(steps, start):
        messages += [turn(call(name, arguments, f"c{number}")), result(f"c{number}", outcome)]
    return messages


READ = ("read_file", {"path": "a.txt"}, "Inhalt der Datei")


def test_the_same_call_with_the_same_result_three_times_is_a_loop():
    hit = lg.detect_tool_loop(history(READ, READ, READ))
    assert hit == lg.LoopHit(lg.R_TOOL_REPEAT, period=1, repeats=3, channel="tools")


def test_twice_is_not_yet_a_loop_and_the_count_reports_what_is_there():
    assert lg.detect_tool_loop(history(READ, READ)) is None
    hit = lg.detect_tool_loop(history(READ, READ, READ, READ, READ))
    assert hit is not None and hit.repeats == 5


def test_argument_key_order_and_json_whitespace_do_not_hide_a_loop():
    steps = [
        ("search", '{"q": "x", "limit": 5}', "nichts"),
        ("search", '{"limit":5,"q":"x"}', "nichts"),
        ("search", '{\n  "q": "x",\n  "limit": 5\n}', "nichts"),
    ]
    hit = lg.detect_tool_loop(history(*steps))
    assert hit is not None and hit.rule == lg.R_TOOL_REPEAT


def test_polling_with_a_changing_result_never_triggers():
    """The same call again and again is legitimate as long as the answer moves."""
    steps = [("job_status", {"id": 7}, f"läuft, {percent} %") for percent in range(0, 100, 2)]
    assert lg.detect_tool_loop(history(*steps)) is None
    # also when the result alternates between two values without settling into one
    steps = [("job_status", {"id": 7}, f"Stand {n}") for n in range(40)]
    assert lg.detect_tool_loop(history(*steps), lg.ToolLoopConfig(repeats=2, error_repeats=2)) is None


def test_polling_that_settles_is_a_loop_only_once_the_result_has_stopped_changing():
    moving = [("job_status", {"id": 7}, f"läuft, {n} %") for n in (10, 50, 90)]
    done = ("job_status", {"id": 7}, "fertig")
    assert lg.detect_tool_loop(history(*moving, done, done)) is None
    assert lg.detect_tool_loop(history(*moving, done, done, done)) is not None


def test_different_arguments_are_different_calls():
    steps = [("read_file", {"path": f"{n}.txt"}, "Inhalt") for n in range(10)]
    assert lg.detect_tool_loop(history(*steps)) is None


def test_the_same_failing_call_after_an_error_answer():
    steps = [("run", {"cmd": "make"}, f"Error: Ziel nicht gefunden (Versuch {n})") for n in range(3)]
    hit = lg.detect_tool_loop(history(*steps))
    # the error texts differ, so this is not "same result": it is the error rule
    assert hit == lg.LoopHit(lg.R_TOOL_ERROR, period=1, repeats=3, channel="tools")
    assert lg.detect_tool_loop(history(*steps[:2])) is None


def test_the_error_threshold_is_its_own_setting():
    steps = [("run", {"cmd": "make"}, f"Fehler: Versuch {n} gescheitert") for n in range(2)]
    strict = lg.ToolLoopConfig(error_repeats=2)
    assert lg.detect_tool_loop(history(*steps), strict) == lg.LoopHit(lg.R_TOOL_ERROR, 1, 2)
    # two equal successful steps are not touched by it
    assert lg.detect_tool_loop(history(READ, READ), strict) is None


def test_an_error_that_the_model_reacts_to_is_not_a_loop():
    steps = [
        ("run", {"cmd": "make"}, "Error: Ziel nicht gefunden"),
        ("run", {"cmd": "make all"}, "Error: Ziel nicht gefunden"),
        ("run", {"cmd": "make build"}, "Error: Ziel nicht gefunden"),
        ("list", {"dir": "."}, "Makefile fehlt"),
    ]
    assert lg.detect_tool_loop(history(*steps)) is None
    assert lg.detect_tool_loop(history(*steps[:3])) is None  # three different calls that all fail


def test_a_failing_call_that_succeeds_in_between_is_not_the_error_rule():
    steps = [
        ("fetch", {"url": "u"}, "Error: 503"),
        ("fetch", {"url": "u"}, "ok: 12 Zeilen"),
        ("fetch", {"url": "u"}, "Error: 503"),
    ]
    assert lg.detect_tool_loop(history(*steps)) is None


def test_a_cycle_of_two_steps_with_identical_results():
    a = ("edit", {"file": "x", "text": "1"}, "gespeichert")
    b = ("test", {}, "1 Test fehlgeschlagen")
    hit = lg.detect_tool_loop(history(a, b, a, b, a, b))
    assert hit == lg.LoopHit(lg.R_TOOL_CYCLE, period=2, repeats=3, channel="tools")
    assert lg.detect_tool_loop(history(a, b, a, b)) is None


def test_a_cycle_of_three_steps_and_the_limit_on_the_period():
    steps = [(f"t{n}", {"n": n}, f"r{n}") for n in range(3)]
    hit = lg.detect_tool_loop(history(*(steps * 3)))
    assert hit is not None and (hit.rule, hit.period, hit.repeats) == (lg.R_TOOL_CYCLE, 3, 3)
    long = [(f"t{n}", {"n": n}, f"r{n}") for n in range(5)]
    assert lg.detect_tool_loop(history(*(long * 3)), lg.ToolLoopConfig(max_period=4)) is None
    assert lg.detect_tool_loop(history(*(long * 3)), lg.ToolLoopConfig(max_period=5)) is not None


def test_a_cycle_whose_state_changes_is_not_a_loop():
    """Edit, test, edit, test: the usual way of working. The test result moves, so nothing repeats."""
    steps: list[tuple[str, Any, Any]] = []
    for n in range(12):
        steps.append(("edit", {"file": "x", "text": f"Fassung {n}"}, "gespeichert"))
        steps.append(("test", {}, f"{12 - n} Tests fehlgeschlagen"))
    assert lg.detect_tool_loop(history(*steps)) is None
    # the same edit each time, but the test result still changes
    steps = []
    for n in range(12):
        steps += [("edit", {"file": "x"}, "gespeichert"), ("test", {}, f"Lauf {n}")]
    assert lg.detect_tool_loop(history(*steps)) is None


def test_only_the_end_of_the_history_counts():
    other = ("list", {"dir": "."}, "a.txt")
    assert lg.detect_tool_loop(history(READ, READ, READ, other)) is None
    assert lg.detect_tool_loop(history(other, READ, READ, READ)) is not None


def test_a_user_message_is_new_input_and_no_pattern_reaches_across_it():
    messages = history(READ, READ)
    messages.append(user("Versuch es noch einmal."))
    messages += [turn(call(READ[0], READ[1], "c9")), result("c9", READ[2])]
    assert lg.detect_tool_loop(messages) is None
    # a history that ends in a user message is not in a tool loop, whatever came before
    messages = history(READ, READ, READ) + [user("Und jetzt?")]
    assert lg.detect_tool_loop(messages) is None


def test_an_assistant_text_turn_between_the_calls_breaks_the_run():
    messages = history(READ, READ)
    messages.append({"role": "assistant", "content": "Ich fasse zusammen."})
    messages += [turn(call(READ[0], READ[1], "c9")), result("c9", READ[2])]
    assert lg.detect_tool_loop(messages) is None


def test_parallel_calls_of_one_turn_are_one_step():
    def step(n: int) -> list[dict[str, Any]]:
        return [
            turn(call("read_file", {"path": "a"}, f"a{n}"), call("read_file", {"path": "b"}, f"b{n}")),
            result(f"a{n}", "A"),
            result(f"b{n}", "B"),
        ]

    messages = [user(), *step(0), *step(1)]
    assert lg.detect_tool_loop(messages) is None
    hit = lg.detect_tool_loop([*messages, *step(2)])
    assert hit is not None and (hit.rule, hit.period, hit.repeats) == (lg.R_TOOL_REPEAT, 1, 3)
    # three equal calls inside one turn are one step, not three
    one = [user(), turn(*(call("read_file", {"path": "a"}, f"x{n}") for n in range(3))), *(result(f"x{n}", "A") for n in range(3))]
    assert lg.detect_tool_loop(one) is None


def test_results_without_ids_are_matched_in_order():
    messages = [user()]
    for _ in range(3):
        messages += [
            {"role": "assistant", "content": None, "tool_calls": [{"type": "function", "function": {"name": "f", "arguments": "{}"}}]},
            {"role": "tool", "content": "gleich"},
        ]
    assert lg.detect_tool_loop(messages) is not None


def test_a_call_that_still_waits_for_its_result_is_not_part_of_a_pattern():
    messages = history(READ, READ) + [turn(call(READ[0], READ[1], "c9"))]
    assert lg.detect_tool_loop(messages) is None
    messages = history(READ, READ, READ) + [turn(call("other", {}, "c9"))]
    assert lg.detect_tool_loop(messages) is not None  # the pending call is ignored, the loop before it stands


def test_results_as_content_parts_and_as_objects():
    parts = [{"type": "text", "text": "Zeile 1"}, {"type": "text", "text": "Zeile 2"}]
    steps = [("read_file", {"path": "a"}, parts)] * 3
    assert lg.detect_tool_loop(history(*steps)) is not None
    varied = [("read_file", {"path": "a"}, [{"type": "text", "text": f"Zeile {n}"}]) for n in range(5)]
    assert lg.detect_tool_loop(history(*varied)) is None


@pytest.mark.parametrize("messages", [None, "x", [], [1, 2, 3], [{"role": "tool"}], [{"role": "assistant", "tool_calls": "x"}]])
def test_odd_histories_are_no_loop_and_no_crash(messages):
    assert lg.detect_tool_loop(messages) is None


@pytest.mark.parametrize(
    "content",
    [
        "Fehler: Werkzeug `x` existiert nicht. Verfügbar sind: a, b.",
        "Fehler: Argumente sind kein gültiges JSON.",
        SIBLING_NOTE,
        "Error: file not found",
        "error: permission denied",
        "Traceback (most recent call last):\n  File ...",
        '{"error": "not found"}',
        '{"is_error": true, "content": "x"}',
        '{"isError": true}',
        '{"success": false}',
        '{"status": "failed", "detail": "x"}',
        "Command: make\nStdout: \nStderr: no rule\nError: (none)\nExit Code: 2\n",
        [{"type": "text", "text": "Error: kaputt"}],
    ],
)
def test_error_answers_are_recognised(content):
    assert lg.looks_like_error(content) is True


@pytest.mark.parametrize(
    "content",
    [
        "",
        None,
        "42 Zeilen geschrieben",
        "Der Begriff error kommt im Text vor, ist aber kein Fehler.",
        '{"error": null, "rows": 3}',
        '{"success": true}',
        '{"status": "ok"}',
        "Command: make\nStdout: fertig\nStderr: \nError: (none)\nExit Code: 0\n",
        "{kein json",
    ],
)
def test_ordinary_results_are_not_errors(content):
    assert lg.looks_like_error(content) is False


def test_hit_and_message_carry_numbers_and_rule_names_only():
    secret_tool, secret_arg = "geheimes_werkzeug_4711", "streng-vertraulicher-wert"
    steps = [(secret_tool, {"q": secret_arg}, "Error: " + secret_arg)] * 3
    hit = lg.detect_tool_loop(history(*steps))
    assert hit is not None
    blob = json.dumps(hit.as_dict()) + lg.describe(hit) + json.dumps(lg.error_body("rid-1", hit), ensure_ascii=False)
    assert secret_tool not in blob and secret_arg not in blob
    assert set(hit.as_dict()) == {"rule", "period", "repeats", "channel"}


@pytest.mark.parametrize("rule", lg.RULES)
def test_every_rule_has_a_message_in_the_style_of_the_tool_guard(rule):
    text = lg.describe(lg.LoopHit(rule, 2, 3, "content"))
    assert text.startswith("Fehler: Schleife erkannt (" + rule + ").") and text.endswith(".")
    body = lg.error_body("rid-1", lg.LoopHit(rule, 2, 3, "content"))
    assert body["error"]["type"] == "gateway_loop_detected" and body["error"]["code"] == "loop_detected"
    assert body["error"]["retryable"] is False and body["error"]["request_id"] == "rid-1"
    assert body["gateway"] == {"loop_break": {"rule": rule, "period": 2, "repeats": 3, "channel": "content", "action": "reject"}}


# =========================================================================== final turn after a tool loop

HIT = lg.LoopHit(lg.R_TOOL_REPEAT, 1, 3)
OFFER = [{"type": "function", "function": {"name": "geheimes_werkzeug_4711", "parameters": {"type": "object"}}}]


def final_request(**extra):
    return json.dumps({"model": "m", "messages": history(READ, READ, READ), **extra}, ensure_ascii=False).encode()


@pytest.mark.parametrize("rule", [lg.R_TOOL_ERROR, lg.R_TOOL_REPEAT, lg.R_TOOL_CYCLE])
def test_the_note_of_the_final_turn_says_what_was_found_and_what_to_do_now(rule):
    note = lg.final_turn_note(lg.LoopHit(rule, 2, 3))
    assert note.startswith(f"Hinweis des Gateways: Schleife erkannt ({rule}).")
    assert "keine weiteren Werkzeugaufrufe" in note and "Fasse den erreichten Stand zusammen" in note
    assert "was dich blockiert" in note and "3-mal" in note
    fallback = lg.final_turn_fallback(lg.LoopHit(rule, 2, 3))
    assert fallback.startswith(f"Fehler: Schleife erkannt ({rule}).") and "nicht zugestellt" in fallback


def test_final_turn_keeps_tools_sets_tool_choice_none_and_appends_the_note():
    original = json.loads(final_request(tools=OFFER, tool_choice="auto", temperature=0))
    out = json.loads(lg.final_turn_body(final_request(tools=OFFER, tool_choice="auto", temperature=0), HIT))
    assert out["tool_choice"] == "none" and out["tools"] == OFFER and out["temperature"] == 0 and out["model"] == "m"
    assert out["messages"][:-1] == original["messages"]  # the history is the client's, untouched
    assert out["messages"][-1] == {"role": "user", "content": lg.final_turn_note(HIT)}
    # a forced tool is no longer forced
    forced = {"type": "function", "function": {"name": "geheimes_werkzeug_4711"}}
    assert json.loads(lg.final_turn_body(final_request(tools=OFFER, tool_choice=forced), HIT))["tool_choice"] == "none"
    assert json.loads(lg.final_turn_body(final_request(tools=OFFER, tool_choice="required"), HIT))["tool_choice"] == "none"
    # no tools offered (only a history of calls): no tool_choice is invented
    assert "tool_choice" not in json.loads(lg.final_turn_body(final_request(), HIT))
    # the predecessor of tools
    old = json.loads(lg.final_turn_body(final_request(functions=[{"name": "f"}], function_call="auto"), HIT))
    assert old["function_call"] == "none" and old["functions"] == [{"name": "f"}]


def test_final_turn_drop_removes_every_tool_key_because_tool_choice_needs_tools():
    out = json.loads(
        lg.final_turn_body(final_request(tools=OFFER, tool_choice="auto", parallel_tool_calls=True, functions=[], function_call="auto"), HIT, tools="drop")
    )
    assert not {"tools", "tool_choice", "parallel_tool_calls", "functions", "function_call"} & set(out)
    assert out["messages"][-1]["role"] == "user" and len(out["messages"]) == len(history(READ, READ, READ)) + 1


@pytest.mark.parametrize("body", [b"not json", b"[1, 2]", b'{"messages": "text"}', b'{"model": "m"}'])
def test_a_body_that_is_no_chat_request_cannot_become_a_final_turn(body):
    assert lg.final_turn_body(body, HIT) is None


def test_the_note_and_the_rewritten_request_name_no_tool_argument_or_result_of_their_own():
    secret_tool, secret_arg = "geheimes_werkzeug_4711", "streng-vertraulicher-wert"
    steps = [(secret_tool, {"q": secret_arg}, "Error: " + secret_arg)] * 3
    hit = lg.detect_tool_loop(history(*steps))
    assert hit is not None
    assert secret_tool not in lg.final_turn_note(hit) + lg.final_turn_fallback(hit)
    assert secret_arg not in lg.final_turn_note(hit) + lg.final_turn_fallback(hit)


def stream_chunk(delta, finish=None, **extra):
    return json.dumps({"id": "c", "choices": [{"index": 0, "delta": delta, "finish_reason": finish}], **extra}).encode()


CALL_DELTA = {"tool_calls": [{"index": 0, "id": "x1", "type": "function", "function": {"name": "f", "arguments": "{}"}}]}


def test_the_filter_leaves_an_answer_without_tool_calls_byte_for_byte():
    flt = lg.FinalTurnFilter(HIT)
    for data in (
        stream_chunk({"role": "assistant", "content": ""}),
        stream_chunk({"content": "Stand: nichts gefunden."}),
        stream_chunk({"reasoning_content": "denke"}),
        stream_chunk({}, "stop"),
        json.dumps({"id": "c", "choices": [], "usage": {"total_tokens": 3}}).encode(),
        b"keine json zeile",
        b'{"error": {"message": "x"}}',
    ):
        assert flt.chunk(data) is data
    assert flt.removed == 0 and flt.fallback_used is False
    body = json.dumps({"choices": [{"index": 0, "message": {"role": "assistant", "content": "ok"}, "finish_reason": "stop"}]}).encode()
    assert flt.body(body) is body


def test_the_filter_removes_streamed_tool_calls_and_the_turn_ends_as_text():
    flt = lg.FinalTurnFilter(HIT)
    assert flt.chunk(stream_chunk({"content": "Ich fasse zusammen. "})) is not None
    assert flt.chunk(stream_chunk(CALL_DELTA)) is None  # nothing of the chunk is left
    assert flt.chunk(stream_chunk({"tool_calls": [{"index": 0, "function": {"arguments": '{"a": 1}'}}]})) is None
    assert flt.chunk(stream_chunk({"tool_calls": [{"index": 1, "id": "x2", "function": {"name": "g", "arguments": ""}}]})) is None
    mixed = flt.chunk(stream_chunk({"content": "weiter", **CALL_DELTA}))
    assert mixed["choices"][0]["delta"] == {"content": "weiter"}
    last = flt.chunk(stream_chunk({}, "tool_calls"))
    assert last["choices"][0] == {"index": 0, "delta": {}, "finish_reason": "stop"}
    assert flt.removed == 2 and flt.fallback_used is False  # two calls (by index), however many chunks they came in


def test_an_answer_that_is_only_a_tool_call_gets_the_fallback_text():
    flt = lg.FinalTurnFilter(HIT)
    assert flt.chunk(stream_chunk({"role": "assistant", "content": ""})) is not None
    assert flt.chunk(stream_chunk(CALL_DELTA)) is None
    last = flt.chunk(stream_chunk({}, "tool_calls"))
    assert last["choices"][0]["finish_reason"] == "stop"
    assert last["choices"][0]["delta"]["content"] == lg.final_turn_fallback(HIT)
    assert flt.removed == 1 and flt.fallback_used is True
    # a call in the very chunk that ends the answer
    one = lg.FinalTurnFilter(HIT)
    only = one.chunk(stream_chunk(CALL_DELTA, "tool_calls"))
    assert only["choices"][0]["delta"] == {"content": lg.final_turn_fallback(HIT)} and only["choices"][0]["finish_reason"] == "stop"


def test_the_filter_on_a_finished_answer():
    def answer(content, finish="tool_calls", **message):
        return json.dumps(
            {"id": "c", "choices": [{"index": 0, "message": {"role": "assistant", "content": content, **message}, "finish_reason": finish}], "usage": {"total_tokens": 9}},
            ensure_ascii=False,
        ).encode()

    calls = [{"id": "x1", "type": "function", "function": {"name": "f", "arguments": "{}"}}, {"id": "x2", "type": "function", "function": {"name": "g", "arguments": "{}"}}]
    flt = lg.FinalTurnFilter(HIT)
    out = json.loads(flt.body(answer("Stand: zwei Dateien gelesen.", tool_calls=calls)))
    assert out["choices"][0] == {"index": 0, "message": {"role": "assistant", "content": "Stand: zwei Dateien gelesen."}, "finish_reason": "stop"}
    assert out["usage"] == {"total_tokens": 9} and flt.removed == 2 and flt.fallback_used is False
    for empty in (None, "", "  \n"):
        lone = lg.FinalTurnFilter(HIT)
        out = json.loads(lone.body(answer(empty, tool_calls=calls[:1])))
        assert out["choices"][0]["message"] == {"role": "assistant", "content": lg.final_turn_fallback(HIT)}
        assert out["choices"][0]["finish_reason"] == "stop" and lone.removed == 1 and lone.fallback_used is True
    legacy = lg.FinalTurnFilter(HIT)
    out = json.loads(legacy.body(answer(None, "function_call", function_call={"name": "f", "arguments": "{}"})))
    assert "function_call" not in out["choices"][0]["message"] and out["choices"][0]["finish_reason"] == "stop" and legacy.removed == 1


def test_the_plan_carries_the_tools_switch_of_the_policy():
    from types import SimpleNamespace

    from gateway.policy import LoopguardPolicy

    def plan(**config):
        policy = SimpleNamespace(loopguard=LoopguardPolicy(mode="enforce", **config))
        return lg.plan_for(SimpleNamespace(bypass=False, stages=SimpleNamespace(loopguard=True), policy=policy))

    assert plan().final_turn_tools == "keep" == lg.DEFAULT_FINAL_TURN_TOOLS
    assert plan(final_turn_tools="drop").final_turn_tools == "drop"
    assert lg.FINAL_TURN_TOOLS == ("keep", "drop")
    with pytest.raises(ValueError):
        LoopguardPolicy(final_turn_tools="maybe")
    assert lg.ACTIONS == ("final_turn", "end_stream", "reject")


def test_check_request_does_not_parse_a_history_that_cannot_hold_a_loop():
    plan = lg.LoopGuardPlan("enforce", lg.ToolLoopConfig(), lg.TextLoopConfig())
    assert plan.check_request(b"this is not json but has no tool calls") is None
    assert plan.check_request(b'{"messages": [], "x": ["tool_calls", "tool_calls"]} trailing garbage "tool_calls"') is None
    body = json.dumps({"model": "m", "messages": history(READ, READ, READ)}).encode()
    assert plan.check_request(body) == lg.LoopHit(lg.R_TOOL_REPEAT, 1, 3)
    assert plan.check_request(json.dumps({"model": "m", "messages": history(READ, READ)}).encode()) is None
    assert plan.check_request(b'["tool_calls", "tool_calls", "tool_calls"]') is None


# =========================================================================== text level

BLOCK = "Also sind es 5 Äpfel und 3 Äpfel, zusammen 8 Äpfel im Korb, und das ist die Antwort.\n"
INTRO = "Die Aufgabe fragt nach der Zahl der Äpfel im Korb. Zuerst lese ich die Angaben genau.\n"


def feed(text: str, *, piece: int = 5, config: lg.TextLoopConfig | None = None) -> tuple[lg.LoopHit | None, lg.TextLoopDetector]:
    detector = lg.TextLoopDetector(config)
    for start in range(0, len(text), piece):
        if detector.feed(text[start : start + piece]) is not None:
            return detector.hit, detector
    detector.flush()
    return detector.hit, detector


def test_a_block_that_repeats_word_for_word_is_found():
    hit, detector = feed(INTRO + BLOCK * 400)
    assert hit is not None and hit.rule == lg.R_TEXT_PERIOD and hit.channel == "content"
    assert hit.period == 22 and hit.repeats >= 3  # the block has 22 tokens (words, numbers, punctuation, line break)
    # found after a few hundred tokens, not after the whole runaway
    assert detector.tokens <= 800


def test_the_hit_comes_at_the_same_token_whatever_the_chunking():
    text = INTRO + BLOCK * 200
    positions = set()
    for piece in (1, 2, 3, 7, 16, 64, 1000):
        hit, detector = feed(text, piece=piece)
        assert hit is not None
        positions.add((detector.tokens, hit.period, hit.repeats))
    assert len(positions) == 1, positions


def test_short_periods_and_runs_without_any_break():
    hit, _ = feed("x = x + 1\n" * 2000)
    assert hit is not None and hit.period == 6
    hit, detector = feed("a" * 400_000, piece=64)
    assert hit is not None and hit.period == 1  # cut into pieces: a poor block, found later than a rich one
    assert detector.tokens * 16 < 200_000
    hit, _ = feed("\n" * 20_000)
    assert hit is not None and hit.period == 1


def test_a_long_block_is_found_as_well():
    rng = random.Random(11)
    words = [f"wort{n}" for n in range(400)]
    block = " ".join(rng.choice(words) for _ in range(900)) + ".\n"
    hit, _ = feed(block * 6, piece=40)
    assert hit is not None and hit.rule == lg.R_TEXT_PERIOD and hit.period == 902 and hit.repeats >= 3


def test_a_loop_after_a_long_ordinary_answer_is_found():
    rng = random.Random(5)
    words = [f"w{n}" for n in range(5000)]
    prose = " ".join(rng.choice(words) for _ in range(60_000))
    hit, detector = feed(prose + "\n" + BLOCK * 300, piece=50)
    assert hit is not None and hit.rule == lg.R_TEXT_PERIOD
    assert detector.tokens < 60_000 + 1500


def test_loose_repetition_is_found_by_the_frequent_ngram_rule():
    """Three long sentences in random order: no exact period, but nothing new and every 30-gram many times over."""
    rng = random.Random(3)
    sentences = [
        "Der erste Kandidat erfüllt die Bedingung nicht, weil die Quersumme gleich dem Produkt der beiden Primzahlen sein muss und der Rest in diesem Fall nicht null ist, was ich schon weiter oben gezeigt habe.",
        "Ich lese die Aufgabenstellung noch einmal von vorn und prüfe jeden der Zwischenwerte, die ich bisher berechnet habe, bevor ich mich auf eine endgültige Antwort für diese Frage festlege und sie hinschreibe.",
        "Moment, die vorige Rechnung könnte falsch sein, also sollte ich den Multiplikationsschritt und den Übertrag der Zehnerstelle noch ein weiteres Mal nachrechnen, um ganz sicher zu sein, dass alles stimmt.",
    ]
    text = " ".join(rng.choice(sentences) for _ in range(600))
    hit, _ = feed(text, piece=30)
    assert hit is not None and hit.rule == lg.R_TEXT_NGRAM and hit.period == 30 and hit.repeats >= 20


# ----- negative cases: nothing of this may ever end a stream


def test_ordinary_prose_is_not_a_loop():
    rng = random.Random(1)
    words = [f"w{n}" for n in range(3000)]
    assert feed(" ".join(rng.choice(words) for _ in range(40_000)), piece=9)[0] is None
    # a small vocabulary: every word has been seen long ago, but nothing repeats as a block
    small = [f"w{n}" for n in range(60)]
    assert feed(" ".join(rng.choice(small) for _ in range(40_000)), piece=9)[0] is None


def test_a_long_list_is_not_a_loop():
    rng = random.Random(2)
    nouns = ["Vertrag", "Rechnung", "Frist", "Antrag", "Bescheid", "Vermerk", "Entwurf", "Anlage", "Auszug", "Protokoll"]
    verbs = ["prüfen", "ablegen", "weiterleiten", "freigeben", "ergänzen", "abgleichen", "unterschreiben"]
    lines = [f"- [ ] {rng.choice(nouns)} {n}: {rng.choice(verbs)} und {rng.choice(verbs)}\n" for n in range(1, 4001)]
    assert feed("".join(lines), piece=11)[0] is None
    # the same list without any number: lines recur, but never as one block
    lines = [f"- [ ] {rng.choice(nouns)}: {rng.choice(verbs)} und {rng.choice(verbs)}\n" for _ in range(4000)]
    assert feed("".join(lines), piece=11)[0] is None


def test_a_long_table_with_new_numbers_is_not_a_loop():
    rows = ["| Nr. | Wert | Quadrat | Status |\n", "|---|---|---|---|\n"]
    rows += [f"| {n} | {n * 7 % 97} | {n * n} | ok |\n" for n in range(1, 5001)]
    assert feed("".join(rows), piece=13)[0] is None
    # a table whose values come from a small set and repeat, in no fixed order
    rng = random.Random(4)
    rows = [f"| {rng.choice('ABCDEFGH')} | {rng.randint(10, 99)} | {rng.choice(['ok', 'offen', 'Fehler'])} |\n" for _ in range(6000)]
    assert feed("".join(rows), piece=13)[0] is None


def test_code_with_a_repeating_structure_is_not_a_loop():
    cases = "".join(f"        case {n}:\n            return handle_{n}(request, context);\n" for n in range(1500))
    assert feed("switch (kind) {\n" + cases + "}\n", piece=17)[0] is None
    asserts = "".join(f"    assert square({n}) == {n * n}\n" for n in range(3000))
    assert feed("def test_squares():\n" + asserts, piece=17)[0] is None
    fields = "".join(f"    field_{n}: int = 0\n" for n in range(3000))
    assert feed("@dataclass\nclass Row:\n" + fields, piece=17)[0] is None


def test_arithmetic_with_similar_lines_and_new_numbers_is_not_a_loop():
    lines = [f"Schritt {n}: {n} * 13 = {n * 13}, plus {n + 2} ergibt {n * 13 + n + 2}.\n" for n in range(1, 4001)]
    assert feed("".join(lines), piece=8)[0] is None
    # a long sum, one term per line
    total, lines = 0, []
    for n in range(1, 3001):
        total += n * 3
        lines.append(f"Zwischensumme nach {n} Summanden: {total}\n")
    assert feed("".join(lines), piece=8)[0] is None


def test_a_few_identical_lines_rulers_and_small_matrices_are_not_a_loop():
    assert feed(INTRO + BLOCK * 10 + INTRO * 3, piece=6)[0] is None
    assert feed(("-" * 120 + "\n") * 8 + "=" * 400, piece=6)[0] is None
    zeros = ("[" + ", ".join(["0"] * 20) + "],\n") * 20
    assert feed("grid = [\n" + zeros + "]\n", piece=6)[0] is None
    separator = "|" + "---|" * 40 + "\n"
    assert feed(separator * 5, piece=6)[0] is None


def test_a_repetition_that_ends_is_forgiven():
    """A block quoted a couple of times, then new text: the score falls back and nothing triggers later on."""
    rng = random.Random(8)
    words = [f"neu{n}" for n in range(4000)]
    fresh = " ".join(rng.choice(words) for _ in range(3000))
    text = INTRO + BLOCK * 14 + fresh + BLOCK * 14 + fresh
    hit, detector = feed(text, piece=10)
    assert hit is None and detector.score == 0


def test_persistence_one_odd_window_neither_triggers_nor_resets():
    config = lg.TextLoopConfig(check_tokens=50, persist=8)
    detector = lg.TextLoopDetector(config)
    scores = []
    seen = 0
    for piece in [BLOCK] * 14 + ["Ein Einschub mit ganz neuen Wörtern: Zebra Quitte Yacht Xylophon.\n"] + [BLOCK] * 40:
        if detector.feed(piece) is not None:
            break
        if detector.tokens // 50 != seen:
            seen = detector.tokens // 50
            scores.append(detector.score)
    assert detector.hit is not None
    # up window by window, down for the insert and for the window in which the period has to be found again
    # (not back to zero), then up again until the evidence is there
    assert scores == [0, 8, 16, 24, 32, 40, 32, 24, 32, 40, 48, 56], scores
    # with the insert after every block there is never a run of looping windows
    detector = lg.TextLoopDetector(config)
    for n in range(400):
        assert detector.feed(BLOCK + f"Einschub {n} mit neuem Wort neu{n}.\n") is None


def test_thresholds_are_settings():
    text = INTRO + BLOCK * 20
    assert feed(text)[0] is None  # 20 blocks (440 tokens) are under the default evidence of five looping windows
    assert feed(text, config=lg.TextLoopConfig(check_tokens=50, persist=2))[0] is not None
    # with the period rule out of reach the frequent n-gram rule still sees the loop; with both out of reach nothing does
    hit = feed(INTRO + BLOCK * 400, config=lg.TextLoopConfig(repeats=500))[0]
    assert hit is not None and hit.rule == lg.R_TEXT_NGRAM
    assert feed(INTRO + BLOCK * 400, config=lg.TextLoopConfig(repeats=500, ngram_count=1000))[0] is None


def test_memory_stays_bounded_over_a_very_long_stream():
    config = lg.TextLoopConfig(window=1024)
    detector = lg.TextLoopDetector(config)
    rng = random.Random(9)
    for n in range(300_000 // 20):
        detector.feed(" ".join(f"t{rng.randrange(10**9)}" for _ in range(20)) + " ")
    assert detector.tokens >= 300_000
    for table in (detector._types, detector._gram_count, detector._gram_last):
        assert len(table) <= config.window
    assert len(detector._ring) == len(detector._grams) == config.window
    assert len(detector._word) <= 16


def test_a_detector_reports_once_and_then_stays_silent():
    detector = lg.TextLoopDetector()
    hits = [detector.feed(BLOCK) for _ in range(400)]
    assert sum(h is not None for h in hits) == 1
    assert detector.hit is not None and detector.feed(BLOCK) is None


def test_bad_thresholds_are_refused():
    with pytest.raises(ValueError):
        lg.TextLoopConfig(repeats=1)
    with pytest.raises(ValueError):
        lg.TextLoopConfig(window=64)


# ----- stream chunks


def chunk(delta: dict[str, Any], finish: str | None = None, index: int = 0) -> bytes:
    return json.dumps(
        {
            "id": "chatcmpl-1",
            "object": "chat.completion.chunk",
            "created": 17,
            "model": "stub-model",
            "choices": [{"index": index, "delta": delta, "finish_reason": finish}],
        }
    ).encode()


def test_the_watch_reads_content_and_reasoning_as_separate_channels():
    watch = lg.StreamWatch(lg.TextLoopConfig())
    hit = None
    for n in range(400):
        # the visible answer keeps moving, the reasoning goes round in circles
        assert watch.feed(chunk({"content": f"Punkt {n}: neu{n}. "})) is None
        hit = watch.feed(chunk({"reasoning_content": BLOCK}))
        if hit is not None:
            break
    assert hit is not None and hit.channel == "reasoning" and hit.rule == lg.R_TEXT_PERIOD
    assert watch.hit == hit and watch.feed(chunk({"reasoning_content": BLOCK})) is None
    other = lg.StreamWatch(lg.TextLoopConfig())
    hits = [other.feed(chunk({"reasoning": BLOCK})) for _ in range(400)]
    assert any(h is not None and h.channel == "reasoning" for h in hits)


def test_the_watch_never_cuts_an_answer_that_is_ending_and_stays_out_of_several_choices():
    watch = lg.StreamWatch(lg.TextLoopConfig(check_tokens=10, persist=1))
    for _ in range(3):
        assert watch.feed(chunk({"content": BLOCK})) is None
    assert watch.feed(chunk({"content": BLOCK * 50}, finish="stop")) is None and watch.closed
    assert watch.feed(chunk({"content": BLOCK * 50})) is None
    several = lg.StreamWatch(lg.TextLoopConfig(check_tokens=10, persist=1))
    assert several.feed(chunk({"content": BLOCK * 50}, index=1)) is None and several.closed


def test_the_watch_ignores_what_is_not_a_text_chunk():
    watch = lg.StreamWatch(lg.TextLoopConfig())
    for data in (None, b"", b"[DONE]", b"not json", b'"content"', b'{"choices": [], "usage": {"completion_tokens": 5}}', b'{"content": 1}'):
        assert watch.feed(data) is None
    assert watch.tokens == 0 and not watch.closed
    assert watch.feed(chunk({"tool_calls": [{"index": 0, "function": {"arguments": BLOCK * 400}}]})) is None


def test_the_final_event_is_one_complete_chunk_with_finish_reason_and_gateway_field():
    watch = lg.StreamWatch(lg.TextLoopConfig())
    watch.feed(chunk({"role": "assistant", "content": "Hallo"}))
    note = {"attempts": 1, "escalated": False, "loop_break": {"rule": "text_period", "period": 22, "repeats": 30, "channel": "content"}}
    raw = watch.final_event(note)
    assert raw.startswith(b"data: ") and raw.endswith(b"\n\n") and raw.count(b"\n") == 2
    payload = json.loads(raw[6:])
    assert payload["id"] == "chatcmpl-1" and payload["model"] == "stub-model" and payload["object"] == "chat.completion.chunk"
    assert payload["choices"] == [{"index": 0, "delta": {}, "finish_reason": "stop"}]
    assert payload["gateway"] == note
    assert "usage" not in payload  # the gateway invents no usage


# =========================================================================== policy, stage switch, feedback


def policy(text: str) -> PolicyConfig:
    return parse_policy_text(text, "test")


POLICY = policy(
    """
version: 1
clients:
  enforcer: {sensitivity: intern, loopguard: {mode: enforce}}
  tuned: {sensitivity: intern, loopguard: {mode: enforce, tool_repeats: 4, tool_error_repeats: 2, tool_max_period: 3, text_persist: 9}}
  plain: {sensitivity: intern}
  without: {sensitivity: intern, stages: {loopguard: false}, loopguard: {mode: "off"}}
  optional: {sensitivity: intern, stages: {loopguard: false}, may_enable: [loopguard]}
"""
)


def resolve(client: str | None, model: str = "local-main", **headers: str):
    pairs = [(k.replace("_", "-"), v) for k, v in headers.items()]
    if client is not None:
        pairs.append(("X-Inference-Client-Id", client))
    return resolve_request(POLICY, headers=pairs, model=model)


def test_the_stage_is_part_of_the_vocabulary_and_on_by_default():
    assert "loopguard" in STAGE_NAMES
    assert ClientPolicy().stages.loopguard is True and ClientPolicy().loopguard.mode == "observe"


def test_unknown_clients_observe_and_listed_clients_follow_their_policy():
    unknown = lg.plan_for(resolve(None))
    assert unknown is not None and unknown.mode == "observe" and not unknown.enforce
    assert lg.plan_for(resolve("nicht-gelistet")).mode == "observe"
    assert lg.plan_for(resolve("plain")).mode == "observe"
    enforcer = lg.plan_for(resolve("enforcer"))
    assert enforcer.mode == "enforce" and enforcer.enforce
    assert enforcer.tools == lg.ToolLoopConfig(3, 3, 8) and enforcer.text == lg.TextLoopConfig(3, 30, 20, 100, 5)
    tuned = lg.plan_for(resolve("tuned"))
    assert tuned.tools == lg.ToolLoopConfig(4, 2, 3) and tuned.text.persist == 9


def test_the_guard_is_off_under_bypass_when_disabled_and_for_raw_models():
    assert lg.plan_for(resolve("enforcer", X_Gateway_Bypass="all")) is None
    assert lg.plan_for(resolve("enforcer", X_Gateway_Disable="loopguard")) is None
    assert lg.plan_for(resolve("without")) is None
    assert lg.plan_for(resolve("enforcer", model="raw-gpu-a")) is None
    assert lg.plan_for(resolve("enforcer", model="raw-gpu-a", X_Gateway_Enable="loopguard")).mode == "enforce"
    assert lg.plan_for(resolve("optional")) is None
    assert lg.plan_for(resolve("optional", X_Gateway_Enable="loopguard")).mode == "observe"


def test_the_applied_header_names_the_mode_or_that_the_stage_is_off():
    watched = resolve("enforcer")
    assert applied_header(watched, loopguard="enforce").endswith("toolguard=armed; loopguard=enforce")
    assert "loopguard" not in applied_header(watched)  # only a request the guard watches is labelled
    assert applied_header(resolve("without")).endswith("loopguard=off")
    assert applied_header(resolve("enforcer", X_Gateway_Disable="loopguard"), loopguard="enforce").endswith("loopguard=off")
    assert applied_header(resolve("enforcer", X_Gateway_Bypass="all"), loopguard="enforce") == "bypass=all"
    assert watched.log_fields()["stages"]["loopguard"] is True


@pytest.mark.parametrize(
    "client",
    [
        '{stages: {loopguard: true}, loopguard: {mode: "off"}}',
        '{loopguard: {mode: "off"}}',
        '{stages: {loopguard: false}, may_enable: [loopguard], loopguard: {mode: "off"}}',
        "{loopguard: {mode: abort}}",
        "{loopguard: {tool_repeats: 1}}",
        "{loopguard: {tool_error_repeats: 1}}",
        "{loopguard: {text_ngram: 2}}",
        "{loopguard: {token_limit: 80000}}",
        '{loopguard: {tool_repeats: "3"}}',
    ],
)
def test_contradictory_or_unknown_loopguard_settings_are_startup_errors(client):
    with pytest.raises(PolicyError):
        policy(f"version: 1\nclients:\n  x: {client}\n")


def test_the_example_policy_enforces_for_the_two_agents_and_observes_for_the_rest(example_policy_path):
    config = parse_policy_text(example_policy_path.read_text(encoding="utf-8"), "example")
    assert config.clients["codeagent"].loopguard.mode == "enforce"
    assert config.clients["hermes-gateway"].loopguard.mode == "enforce"
    for name, client in config.clients.items():
        if name not in {"codeagent", "hermes-gateway"}:
            assert client.loopguard.mode == "observe", name
        assert client.stages.loopguard is True, name
    assert config.policy_for("irgendwer").loopguard.mode == "observe"


def test_no_threshold_of_the_guard_is_a_size_limit():
    """Every number the guard knows counts repetitions or a look-back. None of them bounds the size of an answer."""
    from gateway.policy import LoopguardPolicy

    # ``final_turn_tools`` is a switch (keep or drop), not a number
    names = set(LoopguardPolicy.model_fields) - {"mode", "final_turn_tools"}
    assert names == {
        "tool_repeats", "tool_error_repeats", "tool_max_period",
        "text_repeats", "text_ngram", "text_ngram_count", "text_check_tokens", "text_persist",
    }
    # a stream of any length passes as long as it keeps saying something new
    detector = lg.TextLoopDetector()
    for n in range(200_000 // 10):
        assert detector.feed(f"Zeile {n}: Wert {n * 31} und Kennung k{n}.\n") is None
    assert detector.tokens >= 200_000


# =========================================================================== the documentation stays true

SOURCES = (
    "https://arxiv.org/abs/2512.12895",
    "https://arxiv.org/abs/2601.05693",
    "https://arxiv.org/abs/2511.00536",
    "https://arxiv.org/pdf/2603.05344",
    "https://arxiv.org/pdf/2606.24937",
    "https://pydantic.dev/docs/ai/harness/detect-loops/index.md",
    "https://www.jetbrains.com/pages/ai-agents/architecture/ai-agent-loops/",
)


def test_the_document_names_every_rule_mode_threshold_and_source(repo_root):
    from gateway.policy import LOOPGUARD_MODES, LoopguardPolicy

    text = (repo_root / "docs" / "loop-waechter.md").read_text(encoding="utf-8")
    for rule in lg.RULES:
        assert f"`{rule}`" in text, rule
    assert LOOPGUARD_MODES == lg.MODES
    for mode in lg.MODES:
        assert f"`{mode}`" in text, mode
    defaults = LoopguardPolicy()
    for name in LoopguardPolicy.model_fields:
        assert f"`{name}`" in text, name
    table = {
        "| `tool_repeats` | 3 |": defaults.tool_repeats == 3,
        "| `tool_error_repeats` | 3 |": defaults.tool_error_repeats == 3,
        "| `tool_max_period` | 8 |": defaults.tool_max_period == 8,
        "| `text_repeats` | 3 |": defaults.text_repeats == 3,
        "| `text_ngram`, `text_ngram_count` | 30, 20 |": (defaults.text_ngram, defaults.text_ngram_count) == (30, 20),
        "| `text_check_tokens`, `text_persist` | 100, 5 |": (defaults.text_check_tokens, defaults.text_persist) == (100, 5),
    }
    for row, holds in table.items():
        assert row in text and holds, row
    assert defaults.mode == lg.DEFAULT_MODE == "observe"
    assert (lg.DEFAULT_TEXT_WINDOW, lg._MAX_WORD, lg._MIN_DISTINCT, lg._RICH) == (8192, 16, 8, 8)
    assert "8 192" in text and "16 Zeichen" in text and "weniger als 8 verschiedenen Token-Typen" in text
    for name in ("gw_loopguard_breaks_total", "gw_loopguard_detections_total", lg.ERROR_TYPE, lg.ERROR_CODE, "loop_break", "loop_observed"):
        assert name in text, name
    # what enforce does about a tool loop: the final turn, in the words of the code
    assert "| `final_turn_tools` | `keep` |" in text and defaults.final_turn_tools == lg.DEFAULT_FINAL_TURN_TOOLS == "keep"
    for action in lg.ACTIONS:
        assert f"`{action}`" in text, action
    for name in ('`tool_choice: "none"`', "`tool_calls_removed`", "gw_loopguard_final_turn_calls_removed_total", "`loopguard_final_turn`"):
        assert name in text, name
    assert "Hinweis des Gateways: Schleife erkannt" in text
    assert f'"finish_reason":"{lg.FINISH_REASON}"' in text
    assert "## Forschung und Quellen" in text
    for url in SOURCES:
        assert url in text, url
    # German with real umlauts, and the principle in so many words
    assert "Wächter" in text and "Schleife" in text and "Es gibt keine Token-Limits" in text


def test_readme_watchdog_docstring_and_metrics_page_say_who_decides(repo_root):
    from gateway.obs import watchdog
    from gateway.obs.metrics import _HELP

    doc = watchdog.__doc__ or ""
    assert "never a reason to end a stream" in doc and "loop guard" in doc and "no token limit" in doc
    overview = (repo_root / "docs" / "ueberblick.md").read_text(encoding="utf-8")
    assert "`loopguard`" in overview and "docs/loop-waechter.md" in overview and "kein Abbruchkriterium" in overview
    assert {"gw_loopguard_breaks_total", "gw_loopguard_detections_total"} <= set(_HELP)
