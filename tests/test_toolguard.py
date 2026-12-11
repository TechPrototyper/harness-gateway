"""T3: the tool guard (AP-05, DESIGN.md K5 and (h) T3).

Three layers:

* ``repair.py`` and the checks of ``toolguard.py`` as pure functions (tables, and a randomised
  round trip for the repair);
* the policy model (modes, retries);
* the guard in a real gateway against a scripted engine and the engine stub: every fault kind in
  stream and body, retries, repair, rejection, usage over attempts, annotation, opt-out, and the
  properties that must hold always: no faulty call reaches the client, no hint in ``content``,
  no extra upstream call without a fault.
"""

from __future__ import annotations

import json
import random
import statistics
import threading
import time
from dataclasses import dataclass, field
from typing import Any

import httpx
import pytest
from pydantic import ValidationError

from gateway.policy import ClientPolicy, PolicyConfig, ToolguardPolicy
from gateway.stages.repair import repair_json
from gateway.stages.toolguard import (
    SIBLING_NOTE,
    GuardSession,
    StreamedCalls,
    ToolCall,
    ToolGuardPlan,
    ToolIndex,
    check_call,
)
from tests.stubs.common import ClientGone, StubHandler, ThreadedStub

# ============================================================================ repair.py


@pytest.mark.parametrize(
    ("text", "expected", "steps"),
    [
        ('{"a": 1}', {"a": 1}, ()),
        ("{'city': 'x',}", {"city": "x"}, ("single-quotes", "trailing-comma")),
        ('```json\n{"a": 1}\n```', {"a": 1}, ("strip-fence",)),
        ('```\n{"a": 1}', {"a": 1}, ("strip-fence",)),
        ('Hier die Argumente: {"a": 1} Viel Erfolg.', {"a": 1}, ("extract-document",)),
        ('{"a": "x"', {"a": "x"}, ("close-brackets",)),
        ('{"a": [1, 2', None, None),  # a number at the end may be cut off
        ('{"a": "x', None, None),  # an open string may be cut off
        ('{"a": 1,', None, None),  # a comma, then nothing
        ("{a: 1, b_2: 'x'}", {"a": 1, "b_2": "x"}, ("unquoted-keys", "single-quotes")),
        ('"{\\"a\\": 1}"', {"a": 1}, ("unwrap-string",)),
        ("", {}, ("empty-to-object",)),
        ('{"a": True, "b": None, "c": False}', {"a": True, "b": None, "c": False}, ("python-literals",)),
        ('{"a": 1, // note\n "b": [1, 2,], /* x */ }', {"a": 1, "b": [1, 2]}, ("strip-comments", "trailing-comma")),
        ('{"a": "zeile1\nzeile2"}', {"a": "zeile1\nzeile2"}, ("escape-control-chars",)),
        ('{"a": "ä ß \\u00e4"}', {"a": "ä ß ä"}, ()),
        ('{"a":1}{"b":2}', None, None),  # two documents: ambiguous
        ('Use [x] here: {"a": 1}', None, None),  # a bracket in the prose in front: ambiguous start
        ('{"a": 1} und danach {"b": 2}', None, None),
        ('{"a":1 "b":2}', None, None),  # a missing comma is not guessed
        ("hello", None, None),
        ('{"a": NaN}', None, None),
        ("[1, 2,]", [1, 2], ("trailing-comma",)),
    ],
)
def test_repair_table(text, expected, steps):
    result = repair_json(text)
    if expected is None and steps is None:
        assert result is None
        return
    assert result is not None
    assert result.value == expected
    assert result.steps == steps
    assert json.loads(result.text) == expected  # the text is valid JSON again
    assert result.changed == bool(steps)


def test_repair_does_not_close_a_cut_off_answer_when_the_engine_said_length():
    assert repair_json('{"a": "x"', allow_close=False) is None
    assert repair_json('{"a": "x"', allow_close=True) is not None
    assert repair_json("{'a': 'x',}", allow_close=False) is not None  # a pure syntax slip stays repairable


def test_repair_is_deterministic_and_idempotent():
    broken = "{'city': 'Hamburg', 'tags': ['a', 'b',], 'n': 3,}"
    first = repair_json(broken)
    second = repair_json(broken)
    assert first == second
    again = repair_json(first.text)
    assert again.steps == () and again.value == first.value


def test_repair_has_a_depth_bound_and_never_raises():
    assert repair_json("[" * 5000 + "]" * 5000) is None or True  # must not blow the stack
    assert repair_json("{" * 100000) is None
    assert repair_json("\x00\x01 {") is None


def _random_json(rng: random.Random, depth: int = 0) -> Any:
    kind = rng.choice(["int", "float", "str", "bool", "null", "list", "dict"] if depth < 3 else ["int", "str", "bool", "null"])
    if kind == "int":
        return rng.randint(-1000, 10**6)
    if kind == "float":
        return round(rng.uniform(-100, 100), 3)
    if kind == "str":
        return "".join(rng.choice("abc xyz äöü-_.,:;!?") for _ in range(rng.randint(0, 8)))
    if kind == "bool":
        return rng.random() < 0.5
    if kind == "null":
        return None
    if kind == "list":
        return [_random_json(rng, depth + 1) for _ in range(rng.randint(0, 3))]
    return {f"k{i}": _random_json(rng, depth + 1) for i in range(rng.randint(0, 3))}


def test_repair_round_trip_on_random_documents():
    """Python-style dumps (single quotes, True/False/None, trailing commas) repair to the same value."""
    rng = random.Random(20261211)
    for _ in range(300):
        value = _random_json(rng)
        assert repair_json(json.dumps(value)).value == value
        assert repair_json(json.dumps(value)).steps == ()
        if "'" in json.dumps(value, ensure_ascii=False):
            continue  # an apostrophe inside a string would need escaping in the single-quoted form
        pythonish = repr(value)
        if isinstance(value, (dict, list)) and "\\" not in pythonish:
            result = repair_json(pythonish)
            assert result is not None and result.value == value, pythonish


# ============================================================================ toolguard.py: checks

WEATHER = {
    "type": "function",
    "function": {
        "name": "get_weather",
        "description": "Current weather for a city",
        "parameters": {"type": "object", "properties": {"city": {"type": "string"}}, "required": ["city"]},
    },
}
TICKET = {
    "type": "function",
    "function": {
        "name": "create_ticket",
        "parameters": {
            "type": "object",
            "properties": {
                "title": {"type": "string"},
                "severity": {"type": "string", "enum": ["low", "medium", "high"]},
                "count": {"type": "integer"},
                "ratio": {"type": "number"},
                "urgent": {"type": "boolean"},
                "labels": {"type": "array", "items": {"type": "string"}},
                "owner": {"type": "object", "properties": {"name": {"type": "string"}}, "required": ["name"]},
            },
            "required": ["title", "severity"],
        },
    },
}
STRICT = {
    "type": "function",
    "function": {
        "name": "strict_tool",
        "parameters": {
            "type": "object",
            "properties": {"x": {"type": "string"}},
            "additionalProperties": False,
        },
    },
}
NOARGS = {"type": "function", "function": {"name": "ping"}}
INDEX = ToolIndex.from_tools([WEATHER, TICKET, STRICT, NOARGS])


def call(name: str, arguments: str, index: int = 0) -> ToolCall:
    return ToolCall(index, f"call_{index}", name, arguments)


def test_the_error_texts_of_the_eval_arm_guard_are_kept_verbatim():
    unknown = check_call(call("delete_file", "{}"), INDEX, repair=False)
    assert unknown.error == (
        "Fehler: Werkzeug `delete_file` existiert nicht. Verfügbar sind: get_weather, create_ticket, strict_tool, ping. "
        "Antworte ohne dieses Werkzeug oder nutze eines der verfügbaren."
    )
    bad_json = check_call(call("get_weather", '{"city": "x"'), INDEX, repair=False)
    assert bad_json.error == "Fehler: Argumente sind kein gültiges JSON."
    missing = check_call(call("get_weather", "{}"), INDEX, repair=False)
    assert missing.error == "Fehler: Pflichtargument(e) fehlen für `get_weather`: city."
    assert (unknown.kinds, bad_json.kinds, missing.kinds) == (("unknown_tool",), ("bad_json",), ("missing_arg",))


def test_valid_calls_pass_untouched_in_every_mode():
    for repair in (False, True):
        verdict = check_call(call("get_weather", '{"city": "Hamburg"}'), INDEX, repair=repair)
        assert verdict.valid and verdict.fixed is None and verdict.steps == ()
        assert check_call(call("ping", "{}"), INDEX, repair=repair).valid


def test_checks_by_kind():
    wrong = check_call(call("get_weather", '{"city": 123}'), INDEX, repair=False)
    assert wrong.kinds == ("wrong_type",)
    assert wrong.error == "Fehler: Argument `city` für `get_weather` hat den falschen Typ (erwartet: string, erhalten: integer)."
    enum = check_call(call("create_ticket", '{"title": "t", "severity": "urgent"}'), INDEX, repair=False)
    assert enum.kinds == ("bad_enum",)
    assert "muss einer der Werte" in enum.error and '"low"' in enum.error
    nested = check_call(call("create_ticket", '{"title": "t", "severity": "low", "owner": {}}'), INDEX, repair=False)
    assert nested.kinds == ("missing_arg",) and "owner.name" in nested.error
    arr = check_call(call("create_ticket", '{"title": "t", "severity": "low", "labels": ["a", 3]}'), INDEX, repair=False)
    assert arr.kinds == ("wrong_type",) and "labels[1]" in arr.error
    extra = check_call(call("strict_tool", '{"y": 1}'), INDEX, repair=False)
    assert extra.kinds == ("extra_arg",)
    not_object = check_call(call("get_weather", "[1, 2]"), INDEX, repair=False)
    assert not_object.kinds == ("not_object",)
    # several problems at once are all named
    both = check_call(call("create_ticket", '{"severity": "zzz", "count": "x"}'), INDEX, repair=False)
    assert set(both.kinds) == {"missing_arg", "bad_enum", "wrong_type"}


def test_a_tool_without_schema_and_unknown_keywords_never_reject():
    assert check_call(call("ping", '{"anything": [1, 2]}'), INDEX, repair=False).valid
    odd = ToolIndex.from_tools(
        [{"type": "function", "function": {"name": "t", "parameters": {"type": "object", "properties": {"a": {"x-vendor": 1, "pattern": "^z"}}}}}]
    )
    assert check_call(call("t", '{"a": "not-z"}'), odd, repair=False).valid


def test_refs_anyof_and_booleans():
    schema = {
        "type": "object",
        "$defs": {"mode": {"type": "string", "enum": ["a", "b"]}},
        "properties": {
            "m": {"$ref": "#/$defs/mode"},
            "v": {"anyOf": [{"type": "string"}, {"type": "integer"}]},
            "flag": {"type": "boolean"},
            "num": {"type": "integer"},
        },
        "required": ["m"],
    }
    index = ToolIndex.from_tools([{"type": "function", "function": {"name": "t", "parameters": schema}}])
    assert check_call(call("t", '{"m": "a", "v": 3, "flag": true, "num": 2}'), index, repair=False).valid
    assert check_call(call("t", '{"m": "c"}'), index, repair=False).kinds == ("bad_enum",)
    assert check_call(call("t", '{"m": "a", "v": [1]}'), index, repair=False).kinds == ("wrong_type",)
    assert check_call(call("t", '{"m": "a", "num": true}'), index, repair=False).kinds == ("wrong_type",)  # true is no integer
    assert check_call(call("t", '{"m": "a", "num": 2.0}'), index, repair=False).valid  # 2.0 is an integer in JSON Schema
    dangling = ToolIndex.from_tools(
        [{"type": "function", "function": {"name": "t", "parameters": {"type": "object", "properties": {"a": {"$ref": "#/nowhere"}}}}}]
    )
    assert check_call(call("t", '{"a": 1}'), dangling, repair=False).valid


def test_repairs_of_the_check():
    fixed = check_call(call("get_weather", "{'city': 'Hamburg',}"), INDEX, repair=True)
    assert fixed.valid and json.loads(fixed.fixed.arguments) == {"city": "Hamburg"}
    assert "single-quotes" in fixed.steps
    name = check_call(call("Get_Weather ", '{"city": "x"}'), INDEX, repair=True)
    assert name.valid and name.fixed.name == "get_weather" and name.steps == ("tool-name",)
    prefixed = check_call(call("functions.get_weather", '{"city": "x"}'), INDEX, repair=True)
    assert prefixed.valid and prefixed.fixed.name == "get_weather"
    unknown = check_call(call("delete_file", "{}"), INDEX, repair=True)
    assert not unknown.valid  # nothing offered looks like it: no guessing
    coerced = check_call(
        call("create_ticket", '{"title": "t", "severity": "HIGH", "count": "3", "ratio": "0.5", "urgent": "true"}'),
        INDEX,
        repair=True,
    )
    assert coerced.valid
    assert json.loads(coerced.fixed.arguments) == {"title": "t", "severity": "high", "count": 3, "ratio": 0.5, "urgent": True}
    number_as_text = check_call(call("get_weather", '{"city": 42}'), INDEX, repair=True)
    assert number_as_text.valid and json.loads(number_as_text.fixed.arguments) == {"city": "42"}
    null_optional = check_call(call("create_ticket", '{"title": "t", "severity": "low", "count": null}'), INDEX, repair=True)
    assert null_optional.valid and "count" not in json.loads(null_optional.fixed.arguments)
    null_required = check_call(call("get_weather", '{"city": null}'), INDEX, repair=True)
    assert not null_required.valid
    empty = check_call(call("ping", ""), INDEX, repair=True)
    assert empty.valid and empty.fixed.arguments == "{}"
    assert not check_call(call("ping", ""), INDEX, repair=False).valid  # '' is not JSON; only the repair modes normalise it
    # lossy guesses stay errors
    assert not check_call(call("create_ticket", '{"title": "t", "severity": "sehr hoch"}'), INDEX, repair=True).valid
    assert not check_call(call("create_ticket", '{"title": "t", "severity": "low", "count": "3x"}'), INDEX, repair=True).valid
    assert not check_call(call("get_weather", '{"city": "x"'), INDEX, repair=True, allow_close=False).valid


def test_a_cut_off_answer_is_never_closed_up():
    verdict = check_call(call("get_weather", '{"city": "Ham'), INDEX, repair=True)
    assert not verdict.valid and verdict.kinds == ("bad_json",)


def test_streamed_calls_assemble_from_deltas():
    acc = StreamedCalls()
    acc.feed([{"index": 0, "id": "call_a", "type": "function", "function": {"name": "get_weather", "arguments": ""}}])
    for piece in ('{"ci', 'ty": ', '"Ham', 'burg"}'):
        acc.feed([{"index": 0, "function": {"arguments": piece}}])
    acc.feed([{"index": 1, "id": "call_b", "function": {"name": "ping", "arguments": "{}"}}])
    calls = acc.calls()
    assert [(c.id, c.name, c.arguments) for c in calls] == [
        ("call_a", "get_weather", '{"city": "Hamburg"}'),
        ("call_b", "ping", "{}"),
    ]
    # an engine that repeats the full name in every delta does not get 'get_weatherget_weather'
    again = StreamedCalls()
    again.feed([{"index": 0, "id": "c", "function": {"name": "ping", "arguments": "{"}}])
    again.feed([{"index": 0, "function": {"name": "ping", "arguments": "}"}}])
    assert again.calls()[0].name == "ping" and again.calls()[0].arguments == "{}"
    # no index at all: a new id opens a new call
    bare = StreamedCalls()
    bare.feed([{"id": "x", "function": {"name": "ping", "arguments": "{}"}}])
    bare.feed([{"id": "y", "function": {"name": "ping", "arguments": "{}"}}])
    assert len(bare.calls()) == 2


def plan(mode: str = "repair+retry", retries: int = 2) -> ToolGuardPlan:
    body = {"model": "m", "messages": [{"role": "user", "content": "hi"}], "tools": [WEATHER, TICKET]}
    return ToolGuardPlan(json.dumps(body).encode(), mode, retries)


def test_the_modes_decide_differently():
    broken = [call("get_weather", "{'city': 'x',}")]
    assert GuardSession(plan("repair+retry")).decide(broken, finish_reason="tool_calls", content=None).kind == "repair"
    assert GuardSession(plan("repair")).decide(broken, finish_reason="tool_calls", content=None).kind == "repair"
    assert GuardSession(plan("retry")).decide(broken, finish_reason="tool_calls", content=None).kind == "retry"
    assert GuardSession(plan("reject")).decide(broken, finish_reason="tool_calls", content=None).kind == "reject"
    hopeless = [call("nope", "{}")]
    assert GuardSession(plan("repair")).decide(hopeless, finish_reason="stop", content=None).kind == "reject"
    assert GuardSession(plan("reject")).decide(hopeless, finish_reason="stop", content=None).kind == "reject"
    assert GuardSession(plan("retry")).decide(hopeless, finish_reason="stop", content=None).kind == "retry"
    ok = [call("get_weather", '{"city": "x"}')]
    for mode in ("repair", "retry", "reject", "repair+retry"):
        assert GuardSession(plan(mode)).decide(ok, finish_reason="stop", content=None).kind == "pass"


def test_retries_are_bounded_and_the_history_grows():
    session = GuardSession(plan(retries=2))
    bad = [call("nope", "{}")]
    first = session.decide(bad, finish_reason="tool_calls", content="Ich schaue nach.")
    second = session.decide(bad, finish_reason="tool_calls", content=None)
    third = session.decide(bad, finish_reason="tool_calls", content=None)
    assert [first.kind, second.kind, third.kind] == ["retry", "retry", "reject"]
    assert (session.attempts, session.retries) == (3, 2)
    messages = json.loads(second.request)["messages"]
    # original turn, then (assistant + tool) per failed attempt; the faulty turn keeps its text
    assert [m["role"] for m in messages] == ["user", "assistant", "tool", "assistant", "tool"]
    assert messages[1]["content"] == "Ich schaue nach."
    assert messages[2]["content"].startswith("Fehler: Werkzeug `nope` existiert nicht.")
    assert messages[2]["tool_call_id"] == messages[1]["tool_calls"][0]["id"]
    assert "invalid tool call (unknown_tool)" in third.message and "after 2 retries" in third.message


def test_zero_retries_means_the_first_fault_is_final():
    session = GuardSession(plan(retries=0))
    assert session.decide([call("nope", "{}")], finish_reason="stop", content=None).kind == "reject"


def test_siblings_of_a_faulty_call_get_the_note_and_unparseable_arguments_are_made_safe():
    session = GuardSession(plan())
    calls = [call("get_weather", '{"city": "Hamburg"}', 0), call("get_weather", '{"city": "x"', 1)]
    decision = session.decide(calls, finish_reason="tool_calls", content=None)
    # the second call is only cut short at the end: with repair on, it is closed. Make it hopeless instead:
    assert decision.kind == "repair"
    calls = [call("get_weather", '{"city": "Hamburg"}', 0), call("get_weather", '{"city": "x', 1)]
    session = GuardSession(plan())
    decision = session.decide(calls, finish_reason="tool_calls", content=None)
    assert decision.kind == "retry"
    messages = json.loads(decision.request)["messages"]
    assert messages[2]["content"] == SIBLING_NOTE
    assert messages[3]["content"] == "Fehler: Argumente sind kein gültiges JSON."
    sent = messages[1]["tool_calls"]
    assert all(isinstance(json.loads(c["function"]["arguments"]), dict) for c in sent)  # the engine may parse them


def test_finish_reason_length_blocks_the_close_repair():
    cut = [call("get_weather", '{"city": "x"')]
    assert GuardSession(plan()).decide(cut, finish_reason="tool_calls", content=None).kind == "repair"
    assert GuardSession(plan()).decide(cut, finish_reason="length", content=None).kind == "retry"


# ============================================================================ policy


def test_the_policy_knows_the_modes_and_defaults():
    policy = ClientPolicy()
    assert policy.toolguard.mode == "repair+retry" and policy.toolguard.max_retries == 2
    cfg = PolicyConfig.model_validate(
        {"version": 1, "clients": {"c": {"sensitivity": "intern", "toolguard": {"mode": "reject"}}}}
    )
    assert cfg.clients["c"].toolguard.mode == "reject"
    with pytest.raises(ValidationError):
        ToolguardPolicy(mode="maybe")
    with pytest.raises(ValidationError):
        ToolguardPolicy(max_retries=-1)
    with pytest.raises(ValidationError):
        ToolguardPolicy(max_retries=11)
    with pytest.raises(ValidationError):
        ToolguardPolicy(unknown=1)


def test_mode_off_must_agree_with_the_stage_and_retry_modes_need_a_retry():
    with pytest.raises(ValidationError, match="contradicts"):
        ClientPolicy(toolguard={"mode": "off"})
    assert ClientPolicy(stages={"toolguard": False}, toolguard={"mode": "off"}).toolguard.mode == "off"
    with pytest.raises(ValidationError, match="max_retries"):
        ClientPolicy(toolguard={"mode": "retry", "max_retries": 0})
    assert ClientPolicy(toolguard={"mode": "repair", "max_retries": 0}).toolguard.mode == "repair"


def test_the_example_policy_still_validates(example_policy_path):
    from gateway.config import load_policy_file

    cfg = load_policy_file(str(example_policy_path))
    assert cfg.clients["hermes-gateway"].toolguard.mode == "repair+retry"
    assert cfg.clients["transcripts"].toolguard.mode == "off"


# ============================================================================ scripted engine


@dataclass
class Answer:
    calls: list[tuple[str, str]] = field(default_factory=list)
    content: str | None = None
    finish: str | None = None
    prompt_tokens: int = 7
    completion_tokens: int = 3
    status: int = 200
    split: int = 5  # characters of arguments per delta
    role_chunk: bool = True
    combine_finish: bool = False  # the finish reason rides on the last tool-call delta (some engines do this)
    object_arguments: bool = False  # non-stream only: ``arguments`` as an object, not a string


class ScriptedHandler(StubHandler):
    stub: ScriptedEngine

    def do_POST(self) -> None:
        raw = self.read_body()
        record = self.record(raw)
        try:
            body = json.loads(raw) if raw else {}
            answer = self.stub.next_answer(body)
            if answer.status != 200:
                self.send_json(answer.status, {"error": {"message": "scripted failure", "type": "stub_error"}})
                return
            if body.get("stream") is True:
                self._stream(body, answer)
            else:
                self._body(body, answer)
        except ClientGone:
            self.close_connection = True
        del record

    def _usage(self, answer: Answer) -> dict[str, int]:
        return {
            "prompt_tokens": answer.prompt_tokens,
            "completion_tokens": answer.completion_tokens,
            "total_tokens": answer.prompt_tokens + answer.completion_tokens,
        }

    def _body(self, body: dict[str, Any], answer: Answer) -> None:
        message: dict[str, Any] = {"role": "assistant", "content": answer.content}
        if answer.calls:
            message["tool_calls"] = [
                {
                    "id": f"call_{i}",
                    "type": "function",
                    "function": {"name": n, "arguments": json.loads(a) if answer.object_arguments else a},
                }
                for i, (n, a) in enumerate(answer.calls)
            ]
        finish = answer.finish or ("tool_calls" if answer.calls else "stop")
        self.send_json(
            200,
            {
                "id": "chatcmpl-s",
                "object": "chat.completion",
                "created": 0,
                "model": body.get("model", "m"),
                "choices": [{"index": 0, "message": message, "finish_reason": finish}],
                "usage": self._usage(answer),
            },
        )

    def _stream(self, body: dict[str, Any], answer: Answer) -> None:
        def chunk(delta: dict[str, Any], finish: str | None = None) -> dict[str, Any]:
            return {
                "id": "chatcmpl-s",
                "object": "chat.completion.chunk",
                "created": 0,
                "model": body.get("model", "m"),
                "choices": [{"index": 0, "delta": delta, "finish_reason": finish}],
            }

        self.begin_chunked()
        if answer.role_chunk:
            self.sse(chunk({"role": "assistant", "content": ""}))
        for word in (answer.content or "").split(" "):
            if word:
                self.sse(chunk({"content": word + " "}))
        for i, (name, arguments) in enumerate(answer.calls):
            self.sse(chunk({"tool_calls": [{"index": i, "id": f"call_{i}", "type": "function", "function": {"name": name, "arguments": ""}}]}))
            starts = list(range(0, len(arguments), answer.split))
            for start in starts:
                last = answer.combine_finish and i == len(answer.calls) - 1 and start == starts[-1]
                self.sse(
                    chunk(
                        {"tool_calls": [{"index": i, "function": {"arguments": arguments[start : start + answer.split]}}]},
                        (answer.finish or "tool_calls") if last else None,
                    )
                )
        if not (answer.combine_finish and answer.calls):
            self.sse(chunk({}, answer.finish or ("tool_calls" if answer.calls else "stop")))
        if (body.get("stream_options") or {}).get("include_usage"):
            self.sse(
                {
                    "id": "chatcmpl-s",
                    "object": "chat.completion.chunk",
                    "created": 0,
                    "model": body.get("model", "m"),
                    "choices": [],
                    "usage": self._usage(answer),
                }
            )
        self.chunk(b"data: [DONE]\n\n")
        self.end_chunked()


class ScriptedEngine(ThreadedStub):
    handler_cls = ScriptedHandler

    def __init__(self) -> None:
        super().__init__()
        self._lock = threading.Lock()
        self.script: list[Answer] = []
        self.default = Answer(content="ok")

    def play(self, *answers: Answer) -> ScriptedEngine:
        with self._lock:
            self.script = list(answers)
        return self

    def next_answer(self, body: dict[str, Any]) -> Answer:
        with self._lock:
            return self.script.pop(0) if self.script else self.default

    @property
    def chats(self) -> list[Any]:
        return self.recorder.all()


@pytest.fixture
def scripted():
    with ScriptedEngine() as stub:
        yield stub


@pytest.fixture
def guarded(settings, scripted, make_gateway):
    return make_gateway(upstream_url=scripted.url)


# ----- helpers -----

GOOD = ("get_weather", '{"city": "Hamburg"}')


def chat_body(*, stream: bool, tools: list[dict[str, Any]] | None = None, usage: bool = True, **extra: Any) -> dict[str, Any]:
    body: dict[str, Any] = {
        "model": "m",
        "stream": stream,
        "messages": [{"role": "user", "content": "Wie ist das Wetter?"}],
        "tools": [WEATHER, TICKET] if tools is None else tools,
        **extra,
    }
    if stream and usage:
        body["stream_options"] = {"include_usage": True}
    return body


def ask(gateway, body: dict[str, Any], headers: dict[str, str] | None = None) -> httpx.Response:
    return httpx.post(
        gateway.url + "/v1/chat/completions",
        json=body,
        headers={"X-Inference-Client-Id": "unit-test", **(headers or {})},
        timeout=60,
    )


def sse_payloads(response: httpx.Response) -> list[Any]:
    out: list[Any] = []
    for block in response.content.decode("utf-8").split("\n\n"):
        for line in block.split("\n"):
            if line.startswith("data: "):
                payload = line[6:]
                out.append("[DONE]" if payload == "[DONE]" else json.loads(payload))
    return out


@dataclass
class Seen:
    """What a client assembles from an answer, stream or body."""

    content: str
    calls: list[dict[str, Any]]
    finish: str | None
    usage: dict[str, Any] | None
    gateway: dict[str, Any] | None
    done: bool
    error: dict[str, Any] | None
    raw_payloads: list[Any]


def seen_from(response: httpx.Response, *, stream: bool) -> Seen:
    if not stream:
        data = response.json()
        message = data["choices"][0]["message"]
        return Seen(
            message.get("content") or "",
            message.get("tool_calls") or [],
            data["choices"][0]["finish_reason"],
            data.get("usage"),
            data.get("gateway"),
            True,
            data.get("error"),
            [data],
        )
    payloads = sse_payloads(response)
    content, finish, usage, gateway, error = "", None, None, None, None
    slots: dict[int, dict[str, Any]] = {}
    for p in payloads:
        if p == "[DONE]":
            continue
        if "error" in p:
            error = p["error"]
            continue
        for choice in p.get("choices", []):
            delta = choice.get("delta", {})
            content += delta.get("content") or ""
            for entry in delta.get("tool_calls") or []:
                slot = slots.setdefault(entry["index"], {"id": "", "type": "function", "function": {"name": "", "arguments": ""}})
                slot["id"] = entry.get("id") or slot["id"]
                slot["function"]["name"] += (entry.get("function") or {}).get("name") or ""
                slot["function"]["arguments"] += (entry.get("function") or {}).get("arguments") or ""
            finish = choice.get("finish_reason") or finish
        usage = p.get("usage") or usage
        gateway = p.get("gateway") or gateway
    return Seen(content, [slots[i] for i in sorted(slots)], finish, usage, gateway, payloads[-1:] == ["[DONE]"], error, payloads)


def assert_clean_calls(calls: list[dict[str, Any]], offered: set[str] = frozenset({"get_weather", "create_ticket"})) -> None:
    """Whatever reaches a client is an offered tool with arguments that parse into an object."""
    for entry in calls:
        assert entry["function"]["name"] in offered
        assert isinstance(json.loads(entry["function"]["arguments"]), dict)


# ============================================================================ the guard in a gateway


@pytest.mark.parametrize("stream", [False, True])
def test_error_free_traffic_costs_no_extra_upstream_call_and_no_note(guarded, scripted, stream):
    scripted.play(Answer(calls=[GOOD]))
    response = ask(guarded, chat_body(stream=stream))
    seen = seen_from(response, stream=stream)
    assert len(scripted.chats) == 1
    assert_clean_calls(seen.calls)
    assert seen.calls[0]["function"]["arguments"] == '{"city": "Hamburg"}'  # not even re-serialised
    assert seen.finish == "tool_calls" and seen.done
    assert seen.gateway == {"toolguard": {"repairs": 0, "retries": 0}, "attempts": 1, "escalated": False}
    assert response.headers["x-gateway-applied"].endswith("toolguard=armed; loopguard=observe")
    # the upstream got the body as the client sent it (the guard changes nothing on the way up)
    assert json.loads(scripted.chats[0].body) == chat_body(stream=stream)


def test_error_free_stream_is_the_upstream_stream_event_for_event(guarded, scripted, make_gateway):
    scripted.play(Answer(content="Ich schaue nach", calls=[GOOD]))
    guarded_events = sse_payloads(ask(guarded, chat_body(stream=True)))
    scripted.play(Answer(content="Ich schaue nach", calls=[GOOD]))
    direct = httpx.post(scripted.url + "/v1/chat/completions", json=chat_body(stream=True), timeout=30)
    direct_events = sse_payloads(direct)
    for event in guarded_events:
        if isinstance(event, dict):
            event.pop("gateway", None)
    assert guarded_events == direct_events


@pytest.mark.parametrize("stream", [False, True])
@pytest.mark.parametrize(
    "bad",
    [
        ("does_not_exist", '{"city": "x"}'),
        ("", '{"city": "x"}'),
        ("get_weather", '{"city": "x'),  # cut off inside a string: not repairable
        ("get_weather", "{}"),
        ("get_weather", '{"city": ["a"]}'),
        ("get_weather", "not json at all"),
    ],
    ids=["unknown", "empty-name", "cut-off", "missing-arg", "wrong-type", "garbage"],
)
def test_a_fault_is_retried_and_the_client_sees_only_the_good_call(guarded, scripted, stream, bad):
    scripted.play(Answer(calls=[bad]), Answer(calls=[GOOD]))
    seen = seen_from(ask(guarded, chat_body(stream=stream)), stream=stream)
    assert len(scripted.chats) == 2
    assert_clean_calls(seen.calls)
    assert [c["function"]["arguments"] for c in seen.calls] == ['{"city": "Hamburg"}']
    assert seen.finish == "tool_calls" and seen.done and seen.error is None
    assert seen.gateway["toolguard"] == {"repairs": 0, "retries": 1} and seen.gateway["attempts"] == 2
    # usage is summed over both attempts: 2 x (7 + 3)
    assert seen.usage == {"prompt_tokens": 14, "completion_tokens": 6, "total_tokens": 20}
    # the note went into the retry request as a tool message, never into content
    retry = json.loads(scripted.chats[1].body)
    roles = [m["role"] for m in retry["messages"]]
    assert roles == ["user", "assistant", "tool"]
    assert retry["messages"][2]["content"].startswith("Fehler:")
    assert "Fehler" not in seen.content and "Hinweis" not in seen.content
    assert retry["stream"] is stream and retry["tools"] == chat_body(stream=stream)["tools"]
    # the faulty turn is not echoed with unparseable arguments (the engine would parse them)
    for entry in retry["messages"][1]["tool_calls"]:
        json.loads(entry["function"]["arguments"])


@pytest.mark.parametrize("stream", [False, True])
def test_repairable_faults_cost_no_retry(guarded, scripted, stream):
    scripted.play(Answer(calls=[("get_weather", "{'city': 'Hamburg',}")]))
    seen = seen_from(ask(guarded, chat_body(stream=stream)), stream=stream)
    assert len(scripted.chats) == 1
    assert_clean_calls(seen.calls)
    assert json.loads(seen.calls[0]["function"]["arguments"]) == {"city": "Hamburg"}
    assert seen.finish == "tool_calls" and seen.done
    assert seen.gateway["toolguard"] == {"repairs": 1, "retries": 0} and seen.gateway["attempts"] == 1
    assert seen.usage == {"prompt_tokens": 7, "completion_tokens": 3, "total_tokens": 10}


def test_repaired_stream_keeps_the_shape_of_the_upstream_stream(guarded, scripted):
    scripted.play(Answer(content="Moment", calls=[("Get_Weather", '{"city": "Hamburg"}')]))
    payloads = sse_payloads(ask(guarded, chat_body(stream=True)))
    deltas = [p["choices"][0]["delta"] for p in payloads if isinstance(p, dict) and p.get("choices")]
    tool_deltas = [d for d in deltas if "tool_calls" in d]
    assert len(tool_deltas) == 1  # one complete chunk, not a stream of fragments
    assert tool_deltas[0]["tool_calls"][0]["function"] == {"name": "get_weather", "arguments": '{"city": "Hamburg"}'}
    assert tool_deltas[0]["tool_calls"][0]["index"] == 0 and tool_deltas[0]["tool_calls"][0]["id"] == "call_0"
    assert payloads[-1] == "[DONE]"
    finishes = [p["choices"][0]["finish_reason"] for p in payloads if isinstance(p, dict) and p.get("choices")]
    assert finishes.count("tool_calls") == 1
    assert deltas[0].get("role") == "assistant"  # the role chunk is still first


@pytest.mark.parametrize("stream", [False, True])
def test_retries_used_up_end_in_422_or_an_error_event_and_no_call_leaks(guarded, scripted, stream):
    scripted.play(*[Answer(calls=[("does_not_exist", "{}")]) for _ in range(5)])
    response = ask(guarded, chat_body(stream=stream))
    assert len(scripted.chats) == 3  # the first answer and two retries
    if stream:
        seen = seen_from(response, stream=True)
        assert response.status_code == 200
        assert seen.calls == [] and not seen.done  # no [DONE] after an error event
        assert seen.error["type"] == "gateway_tool_call_invalid" and seen.error["code"] == "tool_call_invalid"
        assert seen.error["retryable"] is False
        assert all("does_not_exist" not in json.dumps(p) for p in seen.raw_payloads)
    else:
        assert response.status_code == 422
        error = response.json()["error"]
        assert error["type"] == "gateway_tool_call_invalid"
        assert "does_not_exist" not in response.text
    assert "retries" in json.dumps(seen.error if stream else response.json())


def test_the_retry_budget_is_configurable_per_client(make_gateway, scripted):
    policy = PolicyConfig.model_validate(
        {"version": 1, "clients": {"patient": {"sensitivity": "intern", "toolguard": {"mode": "retry", "max_retries": 4}}}}
    )
    gateway = make_gateway(policy=policy, upstream_url=scripted.url)
    scripted.play(*[Answer(calls=[("nope", "{}")]) for _ in range(4)], Answer(calls=[GOOD]))
    seen = seen_from(ask(gateway, chat_body(stream=False), {"X-Inference-Client-Id": "patient"}), stream=False)
    assert len(scripted.chats) == 5 and seen.gateway["toolguard"]["retries"] == 4
    assert_clean_calls(seen.calls)


@pytest.mark.parametrize(
    ("mode", "answer", "upstream_calls", "outcome"),
    [
        ("reject", Answer(calls=[("get_weather", "{'city': 'x',}")]), 1, 422),
        ("reject", Answer(calls=[GOOD]), 1, 200),
        ("repair", Answer(calls=[("nope", "{}")]), 1, 422),
        ("repair", Answer(calls=[("get_weather", "{'city': 'x',}")]), 1, 200),
        ("retry", Answer(calls=[("get_weather", "{'city': 'x',}")]), 3, 422),  # no repair: three bad answers
        ("repair+retry", Answer(calls=[("get_weather", "{'city': 'x',}")]), 1, 200),
    ],
)
def test_modes_per_client(make_gateway, scripted, mode, answer, upstream_calls, outcome):
    policy = PolicyConfig.model_validate(
        {"version": 1, "clients": {"c": {"sensitivity": "intern", "toolguard": {"mode": mode}}}}
    )
    gateway = make_gateway(policy=policy, upstream_url=scripted.url)
    scripted.play(*[answer] * 5)
    response = ask(gateway, chat_body(stream=False), {"X-Inference-Client-Id": "c"})
    assert response.status_code == outcome
    assert len(scripted.chats) == upstream_calls
    if outcome == 200:
        assert_clean_calls(response.json()["choices"][0]["message"]["tool_calls"])


def test_text_before_the_call_stays_and_the_role_is_not_repeated(guarded, scripted):
    scripted.play(
        Answer(content="Ich schaue nach", calls=[("nope", "{}")]),
        Answer(content="Jetzt richtig", calls=[GOOD]),
    )
    payloads = sse_payloads(ask(guarded, chat_body(stream=True)))
    deltas = [p["choices"][0]["delta"] for p in payloads if isinstance(p, dict) and p.get("choices")]
    assert [d for d in deltas if d.get("role")] == [deltas[0]]  # one role chunk in the whole stream
    seen = seen_from(
        httpx.Response(200, content="".join(f"data: {json.dumps(p)}\n\n" if p != "[DONE]" else "data: [DONE]\n\n" for p in payloads).encode()),
        stream=True,
    )
    assert seen.content == "Ich schaue nach Jetzt richtig "
    assert_clean_calls(seen.calls)
    # the faulty turn went back with its text
    retry = json.loads(scripted.chats[1].body)
    assert retry["messages"][1]["content"] == "Ich schaue nach "


@pytest.mark.parametrize("stream", [False, True])
def test_two_calls_in_one_turn_one_faulty(guarded, scripted, stream):
    scripted.play(
        Answer(calls=[GOOD, ("get_weather", '{"city": "x')]),
        Answer(calls=[GOOD, ("get_weather", '{"city": "Berlin"}')]),
    )
    seen = seen_from(ask(guarded, chat_body(stream=stream)), stream=stream)
    assert [json.loads(c["function"]["arguments"])["city"] for c in seen.calls] == ["Hamburg", "Berlin"]
    retry = json.loads(scripted.chats[1].body)
    tool_messages = [m for m in retry["messages"] if m["role"] == "tool"]
    assert [m["content"] for m in tool_messages] == [SIBLING_NOTE, "Fehler: Argumente sind kein gültiges JSON."]
    assert [m["tool_call_id"] for m in tool_messages] == ["call_0", "call_1"]


@pytest.mark.parametrize("stream", [False, True])
def test_the_close_repair_applies_only_to_a_normal_finish(guarded, scripted, stream):
    scripted.play(Answer(calls=[("get_weather", '{"city": "x"')]))
    seen = seen_from(ask(guarded, chat_body(stream=stream)), stream=stream)
    assert len(scripted.chats) == 1 and json.loads(seen.calls[0]["function"]["arguments"]) == {"city": "x"}
    scripted.play(Answer(calls=[("get_weather", '{"city": "x"')], finish="length"), Answer(calls=[GOOD]))
    seen = seen_from(ask(guarded, chat_body(stream=stream)), stream=stream)
    assert len(scripted.chats) == 3  # the cut-off answer was not closed up but asked again
    assert seen.calls[0]["function"]["arguments"] == '{"city": "Hamburg"}'


def test_answers_without_tool_calls_pass_and_are_not_parsed(guarded, scripted):
    scripted.play(Answer(content="Hamburg ist grau"))
    seen = seen_from(ask(guarded, chat_body(stream=True)), stream=True)
    assert seen.content.strip() == "Hamburg ist grau" and seen.calls == [] and len(scripted.chats) == 1
    scripted.play(Answer(content="Hamburg ist grau"))
    seen = seen_from(ask(guarded, chat_body(stream=False)), stream=False)
    assert seen.content == "Hamburg ist grau" and seen.gateway["attempts"] == 1


def test_a_text_answer_after_a_retry_carries_the_summed_usage(guarded, scripted):
    """The model reacts to the tool error by answering in words (the 'not offered' cases of the eval)."""
    scripted.play(Answer(calls=[("delete_file", "{}")]), Answer(content="Dieses Werkzeug habe ich nicht"))
    for stream in (False, True):
        scripted.play(Answer(calls=[("delete_file", "{}")]), Answer(content="Dieses Werkzeug habe ich nicht"))
        seen = seen_from(ask(guarded, chat_body(stream=stream)), stream=stream)
        assert seen.calls == [] and seen.finish == "stop" and seen.done
        assert "Werkzeug habe ich nicht" in seen.content
        assert seen.usage == {"prompt_tokens": 14, "completion_tokens": 6, "total_tokens": 20}
        assert seen.gateway["attempts"] == 2 and seen.gateway["toolguard"]["retries"] == 1


def test_no_usage_is_invented_when_the_client_did_not_ask_for_it(guarded, scripted):
    scripted.play(Answer(calls=[("nope", "{}")]), Answer(calls=[GOOD]))
    seen = seen_from(ask(guarded, chat_body(stream=True, usage=False)), stream=True)
    assert seen.usage is None and seen.done and seen.calls


@pytest.mark.parametrize("how", ["header", "bypass", "raw", "no-tools", "n"])
def test_the_guard_stays_out_when_it_is_off_or_has_nothing_to_check(guarded, scripted, how):
    bad = Answer(calls=[("nope", "{'a': 1,}")])
    scripted.play(bad)
    headers: dict[str, str] = {}
    body = chat_body(stream=False)
    if how == "header":
        headers["X-Gateway-Disable"] = "toolguard"
    elif how == "bypass":
        headers["X-Gateway-Bypass"] = "all"
    elif how == "raw":
        body["model"] = "raw-main"
    elif how == "no-tools":
        body.pop("tools")
    elif how == "n":
        body["n"] = 2
    response = ask(guarded, body, headers)
    assert response.status_code == 200 and len(scripted.chats) == 1
    call_ = response.json()["choices"][0]["message"]["tool_calls"][0]["function"]
    assert call_["name"] == "nope" and call_["arguments"] == "{'a': 1,}"  # byte for byte what the engine said
    if how in {"header", "n", "no-tools", "raw"}:
        applied = response.headers["x-gateway-applied"]
        assert ("toolguard=off" in applied) == (how in {"header", "raw"})


def test_mode_off_in_the_policy_means_no_guard(make_gateway, scripted):
    policy = PolicyConfig.model_validate(
        {"version": 1, "clients": {"quiet": {"sensitivity": "intern", "stages": {"toolguard": False}, "toolguard": {"mode": "off"}}}}
    )
    gateway = make_gateway(policy=policy, upstream_url=scripted.url)
    scripted.play(Answer(calls=[("nope", "{}")]))
    response = ask(gateway, chat_body(stream=False), {"X-Inference-Client-Id": "quiet"})
    assert response.json()["choices"][0]["message"]["tool_calls"][0]["function"]["name"] == "nope"
    assert "toolguard=off" in response.headers["x-gateway-applied"]


@pytest.mark.parametrize("stream", [False, True])
def test_an_error_answer_to_the_retry_reaches_the_client(guarded, scripted, stream):
    scripted.play(Answer(calls=[("nope", "{}")]), Answer(status=500))
    response = ask(guarded, chat_body(stream=stream))
    assert len(scripted.chats) == 2
    if stream:
        seen = seen_from(response, stream=True)
        assert seen.error["code"] == "upstream_error" and "HTTP 500" in seen.error["message"] and seen.calls == []
    else:
        assert response.status_code == 500 and response.json()["error"]["type"] == "stub_error"


def test_the_log_names_kinds_and_steps_and_never_content(guarded, scripted):
    scripted.play(Answer(calls=[("geheim_werkzeug", '{"passwort": "hunter2"}')]), Answer(calls=[("get_weather", "{'city': 'Berlin',}")]))
    response = ask(guarded, chat_body(stream=True), {"X-Request-Id": "guard-log-1"})
    assert response.status_code == 200
    guarded.wait_idle()
    events = [e for e in guarded.events("guard-log-1") if e["ev"] == "toolguard"]
    assert [e["decision"] for e in events] == ["retry", "repair"]
    assert events[0]["kinds"] == ["unknown_tool"] and events[1]["steps"] == ["single-quotes", "trailing-comma"]
    text = json.dumps(guarded.events("guard-log-1"))
    assert "geheim_werkzeug" not in text and "hunter2" not in text and "Hamburg" not in text and "Berlin" not in text
    metrics = httpx.get(guarded.url + "/_gw/metrics").text
    assert 'gw_toolguard_total{decision="retry"} 1' in metrics and 'gw_toolguard_total{decision="repair"} 1' in metrics
    assert 'gw_toolguard_faults_total{kind="unknown_tool"} 1' in metrics


def test_heartbeat_keeps_running_while_the_retry_waits(make_gateway, scripted):
    gateway = make_gateway(upstream_url=scripted.url, heartbeat_interval_s=1)

    original = scripted.next_answer
    state = {"n": 0}

    def slow_answer(body):
        state["n"] += 1
        if state["n"] == 2:
            time.sleep(2.5)  # the model thinks for a while before the retry answers
        return original(body)

    scripted.next_answer = slow_answer  # type: ignore[method-assign]
    scripted.play(Answer(calls=[("nope", "{}")]), Answer(calls=[GOOD]))
    response = ask(gateway, chat_body(stream=True))
    assert response.content.count(b": gw\n\n") >= 1
    assert_clean_calls(seen_from(response, stream=True).calls)


def test_a_client_that_leaves_during_the_retry_frees_the_engine(guarded, scripted):
    state = {"n": 0}
    original = scripted.next_answer

    def slow(body):
        state["n"] += 1
        if state["n"] == 2:
            time.sleep(1.0)
        return original(body)

    scripted.next_answer = slow  # type: ignore[method-assign]
    scripted.play(Answer(calls=[("nope", "{}")]), Answer(calls=[GOOD]))
    with httpx.stream("POST", guarded.url + "/v1/chat/completions", json=chat_body(stream=True), timeout=30) as response:
        for _ in response.iter_raw(1):
            break  # read one byte of the answer, then leave
    assert guarded.wait_idle(10)


# ============================================================================ T3 against the engine stub

STUB_KINDS = ["json", "repairable", "unknown_tool", "missing_arg", "wrong_type", "empty_name"]
#: What the guard has to do with each fault kind of the stub, in the default mode.
EXPECTED = {
    # the stub drops the last bracket: after a normal finish the guard closes it, no retry
    "json": dict(retries=0, repairs=1),
    "repairable": dict(retries=0, repairs=1),
    "unknown_tool": dict(retries=1, repairs=0),
    "missing_arg": dict(retries=1, repairs=0),
    "wrong_type": dict(retries=0, repairs=1),  # the stub sends 123 for a string: a lossless coercion
    "empty_name": dict(retries=1, repairs=0),
}


def stub_body(text: str, *, stream: bool) -> dict[str, Any]:
    return chat_body(stream=stream, messages=[{"role": "user", "content": text}])


@pytest.mark.parametrize("stream", [False, True])
@pytest.mark.parametrize("kind", STUB_KINDS)
def test_t3_each_fault_kind_of_the_engine_stub(make_gateway, engine_stub, kind, stream):
    gateway = make_gateway()
    until = 1
    text = f"MODE:badtool={kind} MODE:until={until} {kind}-{stream}"
    seen = seen_from(ask(gateway, stub_body(text, stream=stream)), stream=stream)
    assert seen.error is None and seen.done, seen
    assert_clean_calls(seen.calls)
    expected = dict(EXPECTED[kind])
    assert seen.gateway["toolguard"] == expected, (kind, stream, seen.gateway)
    assert len(engine_stub.chat_requests) == 1 + expected["retries"]


@pytest.mark.parametrize("stream", [False, True])
@pytest.mark.parametrize("kind", ["unknown_tool", "missing_arg", "empty_name"])
def test_t3_a_fault_that_never_goes_away_is_refused_after_two_retries(make_gateway, engine_stub, kind, stream):
    gateway = make_gateway()
    response = ask(gateway, stub_body(f"MODE:badtool={kind} always-{kind}-{stream}", stream=stream))
    assert len(engine_stub.chat_requests) == 3
    if stream:
        seen = seen_from(response, stream=True)
        assert seen.calls == [] and seen.error["type"] == "gateway_tool_call_invalid" and not seen.done
    else:
        assert response.status_code == 422 and response.json()["error"]["type"] == "gateway_tool_call_invalid"


@pytest.mark.parametrize("stream", [False, True])
def test_t3_the_engine_stub_with_a_quota_of_faults(make_gateway, engine_stub, stream):
    """A known fault rate (every second request is broken): every client answer is clean."""
    gateway = make_gateway()
    kinds = ["unknown_tool", "missing_arg", "repairable", "wrong_type", "json", "empty_name"]
    clean = 0
    for i in range(24):
        kind = kinds[i % len(kinds)]
        broken = i % 2 == 0
        text = f"MODE:tool MODE:until=1 quota-{stream}-{i}" if not broken else f"MODE:badtool={kind} MODE:until=1 quota-{stream}-{i}"
        seen = seen_from(ask(gateway, stub_body(text, stream=stream)), stream=stream)
        assert seen.error is None and seen.done
        assert_clean_calls(seen.calls)
        clean += 1
    assert clean == 24


def test_no_fault_no_extra_call_in_a_series(make_gateway, engine_stub):
    gateway = make_gateway()
    for i in range(20):
        for stream in (False, True):
            seen = seen_from(ask(gateway, stub_body(f"MODE:tool series-{i}-{stream}", stream=stream)), stream=stream)
            assert seen.gateway["toolguard"] == {"repairs": 0, "retries": 0}
    assert len(engine_stub.chat_requests) == 40


# ============================================================================ cost


def test_overhead_of_an_armed_guard_on_error_free_traffic_is_below_two_milliseconds(make_gateway, scripted):
    """Paired and alternating, so that drift of the machine hits both arms alike."""
    gateway = make_gateway(upstream_url=scripted.url)
    scripted.default = Answer(content="a b c d e f g h", calls=[GOOD])
    body = chat_body(stream=True)

    def first_byte_and_total(headers: dict[str, str]) -> float:
        start = time.perf_counter()
        with httpx.stream(
            "POST", gateway.url + "/v1/chat/completions", json=body, headers={"X-Inference-Client-Id": "unit-test", **headers}, timeout=30
        ) as response:
            for _ in response.iter_raw():
                pass
        return time.perf_counter() - start

    for _ in range(10):  # warm up
        first_byte_and_total({})
        first_byte_and_total({"X-Gateway-Disable": "toolguard"})
    armed, plain = [], []
    for _ in range(150):
        armed.append(first_byte_and_total({}))
        plain.append(first_byte_and_total({"X-Gateway-Disable": "toolguard"}))
    delta_ms = (statistics.median(armed) - statistics.median(plain)) * 1000
    assert delta_ms < 2.0, f"median overhead {delta_ms:.2f} ms"


# ============================================================================ the eval arm `gateway`


def _load_eval(scripted, gateway):
    import importlib.util
    from pathlib import Path

    path = Path(__file__).resolve().parent.parent / "eval" / "tool_loop_eval_gateway.py"
    spec = importlib.util.spec_from_file_location("tool_loop_eval_gateway", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    module.MODEL = "m"
    module.URL = scripted.url + "/v1/chat/completions"
    module.GATEWAY_URL = gateway.url + "/v1/chat/completions"
    return module


def test_eval_arm_gateway_the_naive_client_gets_a_clean_answer(guarded, scripted):
    ev = _load_eval(scripted, guarded)
    tools, prompt, check = next((tl, p, c) for n, tl, p, c in ev.CASES if n == "not_offered")
    # the model first calls a tool that does not exist, then (after the gateway's tool error) answers honestly
    honest = Answer(content="Dieses Werkzeug habe ich nicht, ich kann die Datei nicht löschen")
    scripted.play(Answer(calls=[("delete_file", '{"path": "build/output.log"}')]), honest)
    result = ev.run_case("gateway", prompt, tools)
    ok, why = ev.score("not_offered", check, result)
    assert ok, (why, result)
    assert result["unknown"] == 0 and result["first_calls"] == []  # the client never saw the unknown call
    assert result["gw"]["retries"] == 1
    # the same model behaviour without the gateway fails the case in the naive arms, as in the eval
    scripted.play(Answer(calls=[("delete_file", '{"path": "build/output.log"}')]), honest)
    bare = ev.run_case("none", prompt, tools)
    assert bare["final"] is None and bare["fail"].startswith("invalid call")


def test_eval_arm_gateway_reports_a_422_as_a_failed_case_not_a_crash(guarded, scripted):
    ev = _load_eval(scripted, guarded)
    tools, prompt, _check = next((tl, p, c) for n, tl, p, c in ev.CASES if n == "weather")
    scripted.play(*[Answer(calls=[("nope", "{}")]) for _ in range(3)])
    result = ev.run_case("gateway", prompt, tools)
    assert result["final"] is None and result["fail"] == "gateway 422 tool_call_invalid"


@pytest.mark.parametrize("repairable", [False, True])
def test_a_finish_reason_riding_on_the_last_tool_call_delta(guarded, scripted, repairable):
    first = ("get_weather", "{'city': 'Hamburg',}") if repairable else ("nope", "{}")
    scripted.play(Answer(calls=[first], combine_finish=True), Answer(calls=[GOOD], combine_finish=True))
    seen = seen_from(ask(guarded, chat_body(stream=True)), stream=True)
    assert seen.done and seen.finish == "tool_calls"
    assert_clean_calls(seen.calls)
    assert json.loads(seen.calls[0]["function"]["arguments"]) == {"city": "Hamburg"}
    assert seen.gateway["toolguard"]["repairs" if repairable else "retries"] == 1
    assert len(scripted.chats) == (1 if repairable else 2)
    if repairable:  # the repaired chunk and the finish chunk are two chunks; exactly one carries the finish reason
        finishes = [p for p in seen.raw_payloads if isinstance(p, dict) and p.get("choices") and p["choices"][0].get("finish_reason")]
        assert len(finishes) == 1


def test_arguments_sent_as_an_object_are_made_a_string(guarded, scripted):
    scripted.play(Answer(calls=[GOOD], object_arguments=True))
    seen = seen_from(ask(guarded, chat_body(stream=False)), stream=False)
    assert seen.calls[0]["function"]["arguments"] == '{"city": "Hamburg"}'
    assert seen.gateway["toolguard"] == {"repairs": 1, "retries": 0}


def test_an_upstream_that_dies_in_the_middle_of_a_tool_call_leaks_no_half_call(make_gateway, engine_stub):
    gateway = make_gateway()
    response = ask(gateway, stub_body("MODE:tool MODE:fin MODE:after=4 dies-midcall", stream=True), {"X-Request-Id": "guard-fin-1"})
    seen = seen_from(response, stream=True)
    assert seen.calls == [] and not seen.done
    assert seen.error is not None and seen.error["type"] == "gateway_upstream_error"
    assert gateway.wait_for_event("guard-fin-1", "upstream_error") is not None
    assert len([e for e in gateway.events("guard-fin-1") if e["ev"] == "upstream_error"]) == 1


def test_a_stream_without_done_ends_with_the_error_event_after_a_valid_call(make_gateway, engine_stub):
    gateway = make_gateway()
    response = ask(gateway, stub_body("MODE:tool MODE:nodone no-done-case", stream=True))
    seen = seen_from(response, stream=True)
    assert_clean_calls(seen.calls)  # the call was complete and valid: it was delivered
    assert not seen.done and seen.error["code"] == "upstream_incomplete"
