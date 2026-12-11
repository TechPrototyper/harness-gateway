"""AP-06, JSON guard: repair, validation, retry, 422, stream buffering (DESIGN.md (b), (h) T3).

Part 1 tests the pure logic of ``gateway.stages.jsonguard``; part 2 runs it inside a real gateway
against a scripted engine stub (``tests/stubs/json_engine_stub.py``). All data is synthetic.
"""

from __future__ import annotations

import json
import random
import time
from collections.abc import Callable, Iterator
from pathlib import Path
from typing import Any

import httpx
import pytest
import yaml

from gateway.config import ConfigError, Settings, parse_policy_text
from gateway.policy import PolicyError
from gateway.stages import jsonguard as jg
from gateway.transport.sse import SseEvent, SseParser
from tests.gateway_server import GatewayThread
from tests.stubs.json_engine_stub import USAGE, JsonEngineStub

OBJECT = jg.make_spec("object")
SCHEMA = {
    "type": "object",
    "properties": {
        "name": {"type": "string"},
        "count": {"type": "integer"},
        "tags": {"type": "array", "items": {"type": "string"}},
    },
    "required": ["name", "count"],
    "additionalProperties": False,
}
SCHEMA_SPEC = jg.make_spec("schema", SCHEMA)


# =========================================================================== part 1: pure logic

# (broken text, the value the model meant)
REPAIR_PAIRS: list[tuple[str, Any]] = [
    ('```json\n{"a": 1}\n```', {"a": 1}),
    ('```\n{"a": [1, 2]}\n```', {"a": [1, 2]}),
    ('```JSON\r\n{"a": "x"}\r\n```', {"a": "x"}),
    ('```json\n{"a": 1}', {"a": 1}),  # the fence was never closed
    ('Here is the result:\n{"a": 1}\nHope this helps!', {"a": 1}),
    ('Sure! ```json\n{"a": 1}\n``` Anything else?', {"a": 1}),
    ('{"a": 1,}', {"a": 1}),
    ('{"a": [1, 2, 3,],}', {"a": [1, 2, 3]}),
    ('{"a": {"b": 1,}, "c": [ {"d": 2,}, ], }', {"a": {"b": 1}, "c": [{"d": 2}]}),
    ('{"a": 1', {"a": 1}),
    ('{"a": [1, 2', {"a": [1, 2]}),
    ('{"a": {"b": [1, {"c": 2', {"a": {"b": [1, {"c": 2}]}}),
    ('{"a": 1, "b": 2,', {"a": 1, "b": 2}),
    ('{"name": "Müller", "list": ["a", "b"', {"name": "Müller", "list": ["a", "b"]}),
    ("{'a': 'x', 'b': [1, 2]}", {"a": "x", "b": [1, 2]}),
    ("{'quote': 'say \"hi\"'}", {"quote": 'say "hi"'}),
    ('{"a": True, "b": False, "c": None}', {"a": True, "b": False, "c": None}),
    ('{"text": "line one\nline two"}', {"text": "line one\nline two"}),
    ('{"text": "tab\there"}', {"text": "tab\there"}),
    ("{name: 1, other: [true]}", {"name": 1, "other": [True]}),
    ('[{"a": 1}, {"a": 2},]', [{"a": 1}, {"a": 2}]),
    ('\ufeff{"a": 1}', {"a": 1}),
    # several faults at once
    ('Result:\n```json\n{"items": [{"id": 1,}, {"id": 2},\n```', {"items": [{"id": 1}, {"id": 2}]}),
    ("```json\n{'a': True, 'b': [1, 2,],\n```", {"a": True, "b": [1, 2]}),
    ('{"path": "C:\\\\dir", "re": "\\d+"}', {"path": "C:\\dir", "re": "\\d+"}),
    ('{"a": 1}}', {"a": 1}),  # a stray closing brace after a complete document
]


@pytest.mark.parametrize(("broken", "meant"), REPAIR_PAIRS)
def test_repair_gives_the_value_the_model_meant(broken, meant):
    verdict = jg.check_text(broken, jg.make_spec("schema"))
    assert verdict.status == "repaired", verdict
    assert verdict.steps
    assert json.loads(verdict.text) == meant


@pytest.mark.parametrize(
    "text",
    [
        '{"a": 1}',
        '  {"a": 1}  \n',
        '{"a": [1, 2, {"b": null}], "c": "x"}',
        '[1, 2, 3]',
        '{"url": "http://x/y?a=1,b=2", "s": "}{"}',
        '{"quote": "say \\"hi\\"", "uni": "\\u00e4"}',
    ],
)
def test_valid_text_is_returned_untouched(text):
    verdict = jg.check_text(text, jg.make_spec("schema"))
    assert verdict.status == "valid"
    assert verdict.text is text and verdict.steps == ()


@pytest.mark.parametrize(
    "text",
    [
        "",
        "   ",
        "Sorry, I cannot do that.",
        '{"a": }',
        '{"a": 1 "b": 2}',
        '{"a": 1} {"b": 2}',  # two documents: one of them would be lost
        '{"a": 1.',
        '{"a":',
        '{"a": tru',
        '{"a": NaN}',
        '{"a": Infinity}',
        '{"a": 1]',
        '{"a": [1, 2}',
    ],
)
def test_unrepairable_text_is_invalid(text):
    verdict = jg.check_text(text, jg.make_spec("schema"))
    assert verdict.status == "invalid"
    assert verdict.parse_error


def test_a_reply_cut_off_by_the_engine_is_not_completed_by_guesswork():
    text = '{"a": [1, 2, 3'
    assert jg.check_text(text, OBJECT, complete=True).status == "repaired"
    cut = jg.check_text(text, OBJECT, complete=False)
    assert cut.status == "invalid" and cut.parse_error
    guard = jg.JsonGuard(OBJECT, {"messages": []}, max_retries=1)
    assert guard.evaluate(text, "length").status == "invalid"
    assert guard.evaluate(text, "stop").status == "repaired"


def test_cosmetic_repairs_still_apply_to_a_cut_off_reply():
    verdict = jg.check_text('```json\n{"a": 1,}\n```', OBJECT, complete=False)
    assert verdict.status == "repaired" and json.loads(verdict.text) == {"a": 1}


def _random_value(rng: random.Random, depth: int = 0) -> Any:
    kinds = ["str", "int", "float", "bool", "null"] + (["list", "dict"] if depth < 3 else [])
    kind = rng.choice(kinds)
    if kind == "str":
        return "".join(rng.choice("abc xyzäöü\"\\/,:{}[]'") for _ in range(rng.randint(0, 8)))
    if kind == "int":
        return rng.randint(-1000, 1000)
    if kind == "float":
        return rng.choice([0.5, -2.25, 1e-3, 3.0])
    if kind == "bool":
        return rng.random() < 0.5
    if kind == "null":
        return None
    if kind == "list":
        return [_random_value(rng, depth + 1) for _ in range(rng.randint(0, 4))]
    return {f"k{i}": _random_value(rng, depth + 1) for i in range(rng.randint(0, 4))}


def _random_document(rng: random.Random) -> Any:
    return {"root": _random_value(rng), "n": rng.randint(0, 9)}


def test_property_valid_documents_are_never_changed_and_damaged_ones_come_back_equal():
    """Random documents: as written they stay valid and untouched; with typical faults the value is the same."""
    rng = random.Random(20261211)
    for _ in range(300):
        value = _random_document(rng)
        pretty = json.dumps(value, indent=rng.choice([None, 1, 2]), ensure_ascii=rng.random() < 0.5)
        verdict = jg.check_text(pretty, OBJECT)
        assert verdict.status == "valid" and verdict.text is pretty

        fenced = f"```json\n{pretty}\n```"
        v = jg.check_text(fenced, OBJECT)
        assert v.status == "repaired" and json.loads(v.text) == value

        prose = f"Here you go:\n{pretty}\nLet me know."
        v = jg.check_text(prose, OBJECT)
        assert v.status == "repaired" and json.loads(v.text) == value

        # lose the final closing brace (the typical small-model stop)
        truncated = pretty.rstrip()[:-1]
        v = jg.check_text(truncated, OBJECT)
        assert v.status == "repaired" and json.loads(v.text) == value, truncated

        # a trailing comma before every closing bracket, outside strings
        compact = json.dumps(value)
        with_commas = _add_trailing_commas(compact)
        v = jg.check_text(with_commas, OBJECT)
        assert json.loads(v.text) == value, with_commas


def _add_trailing_commas(compact: str) -> str:
    out: list[str] = []
    in_string = False
    escaped = False
    previous = ""
    for ch in compact:
        if in_string:
            out.append(ch)
            if escaped:
                escaped = False
            elif ch == "\\":
                escaped = True
            elif ch == '"':
                in_string = False
            previous = ch
            continue
        if ch == '"':
            in_string = True
        elif ch in "}]" and previous not in "{[,":
            out.append(",")
        out.append(ch)
        previous = ch
    return "".join(out)


def test_json_object_needs_an_object():
    verdict = jg.check_text("[1, 2]", OBJECT)
    assert verdict.status == "invalid"
    assert [(v.path, v.rule) for v in verdict.violations] == [("$", "type")]
    assert jg.check_text("[1, 2]", jg.make_spec("schema")).status == "valid"


def test_schema_violations_name_path_and_rule():
    text = json.dumps({"name": "x", "count": "three", "tags": ["a", 7], "extra": 1})
    verdict = jg.check_text(text, SCHEMA_SPEC)
    assert verdict.status == "invalid"
    found = {(v.path, v.rule) for v in verdict.violations}
    assert ("$.count", "type") in found and ("$.tags[1]", "type") in found and ("$", "additionalProperties") in found
    ok = jg.check_text('{"name": "x", "count": 3}', SCHEMA_SPEC)
    assert ok.status == "valid"


def test_a_repaired_document_must_still_fit_the_schema():
    verdict = jg.check_text('```json\n{"name": "x", "count": "3",}\n```', SCHEMA_SPEC)
    assert verdict.status == "invalid" and verdict.steps and verdict.violations[0].path == "$.count"
    good = jg.check_text('```json\n{"name": "x", "count": 3,}\n```', SCHEMA_SPEC)
    assert good.status == "repaired" and json.loads(good.text) == {"name": "x", "count": 3}


def test_only_the_first_violations_are_reported():
    schema = {"type": "object", "properties": {f"p{i}": {"type": "integer"} for i in range(12)}}
    text = json.dumps({f"p{i}": "x" for i in range(12)})
    verdict = jg.check_text(text, jg.make_spec("schema", schema))
    assert len(verdict.violations) == jg.MAX_REPORTED_VIOLATIONS


def test_a_schema_with_a_remote_reference_is_not_enforced_and_never_fetched(engine_stub):
    schema = {"type": "object", "properties": {"x": {"$ref": f"{engine_stub.url}/schema.json"}}}
    spec = jg.make_spec("schema", schema)
    assert spec.schema is None and spec.schema_note == "remote_ref" and spec.validator is None
    assert jg.check_text('{"x": 1}', spec).status == "valid"  # plain JSON check only
    assert engine_stub.requests == []  # nothing was fetched


def test_a_local_reference_works_and_a_broken_schema_degrades_to_plain_json():
    schema = {"$defs": {"n": {"type": "integer"}}, "type": "object", "properties": {"x": {"$ref": "#/$defs/n"}}}
    spec = jg.make_spec("schema", schema)
    assert jg.check_text('{"x": "a"}', spec).status == "invalid"
    assert jg.check_text('{"x": 1}', spec).status == "valid"
    broken = jg.make_spec("schema", {"type": 12})
    assert broken.schema_note == "invalid_schema"
    assert jg.check_text('{"x": 1}', broken).status == "valid"


def test_unresolvable_local_reference_does_not_reach_the_network(engine_stub):
    schema = {"type": "object", "properties": {"x": {"$ref": "#/$defs/missing"}}}
    spec = jg.make_spec("schema", schema)
    try:
        jg.check_text('{"x": 1}', spec)
    except Exception:  # noqa: BLE001 - what happens to a dangling reference is not the point here
        pass
    assert engine_stub.requests == []


def test_spec_from_body():
    assert jg.spec_from_body({"messages": []}) is None
    assert jg.spec_from_body({"response_format": {"type": "text"}}) is None
    assert jg.spec_from_body({"response_format": {"type": "something_else"}}) is None
    assert jg.spec_from_body({"response_format": "json"}) is None
    assert jg.spec_from_body({"response_format": {"type": "json_object"}}).kind == "object"
    rf = {"type": "json_schema", "json_schema": {"name": "r", "schema": SCHEMA, "strict": True}}
    spec = jg.spec_from_body({"response_format": rf})
    assert spec.kind == "schema" and spec.schema == SCHEMA
    assert jg.spec_from_body({"response_format": {"type": "json_schema", "schema": SCHEMA}}).schema == SCHEMA
    assert jg.spec_from_body({"response_format": {"type": "json_schema"}}).schema is None
    # several choices cannot be retried one by one: the guard stands down
    assert jg.spec_from_body({"response_format": {"type": "json_object"}, "n": 2}) is None
    assert jg.spec_from_body({"response_format": {"type": "json_object"}, "n": 1}) is not None


def test_arm_leaves_the_body_alone_and_parses_only_when_needed():
    plain = json.dumps({"model": "m", "messages": []}).encode()
    assert jg.arm(plain, max_retries=2) == (plain, None)
    with_format = json.dumps({"model": "m", "response_format": {"type": "json_object"}}).encode()
    body, guard = jg.arm(with_format, max_retries=2)
    assert body is with_format and guard is not None and guard.max_retries == 2
    assert jg.arm(b"not json response_format", max_retries=2) == (b"not json response_format", None)
    assert jg.arm(b'["response_format"]', max_retries=2)[1] is None


def test_guided_decoding_adds_the_schema_only_when_asked_and_only_with_a_schema():
    rf = {"type": "json_schema", "json_schema": {"name": "r", "schema": SCHEMA}}
    raw = json.dumps({"model": "m", "messages": [], "response_format": rf}).encode()
    body, guard = jg.arm(raw, max_retries=1, guided=False)
    assert body == raw and guard is not None and not guard.guided
    body, guard = jg.arm(raw, max_retries=1, guided=True)
    assert json.loads(body)["guided_json"] == SCHEMA and guard.guided
    body, _ = jg.arm(raw, max_retries=1, guided=True, guided_style="structured_outputs")
    assert json.loads(body)["structured_outputs"] == {"json": SCHEMA}
    # no schema, nothing to hand over
    plain = json.dumps({"model": "m", "response_format": {"type": "json_object"}}).encode()
    body, guard = jg.arm(plain, max_retries=1, guided=True)
    assert body == plain and not guard.guided
    # a client that sets the parameter itself keeps its value
    own = json.dumps({"model": "m", "response_format": rf, "guided_json": {"type": "object"}}).encode()
    body, _ = jg.arm(own, max_retries=1, guided=True)
    assert body == own


def test_retry_body_adds_the_faulty_turn_and_the_correction_and_changes_nothing_else():
    original = {
        "model": "m",
        "stream": True,
        "temperature": 0.2,
        "messages": [{"role": "user", "content": "give me JSON"}],
        "response_format": {"type": "json_object"},
    }
    guard = jg.JsonGuard(OBJECT, original, max_retries=2)
    verdict = jg.check_text("this is not json", OBJECT)
    body = json.loads(guard.retry_body("this is not json", verdict))
    assert body["messages"][:1] == original["messages"]
    assert body["messages"][1] == {"role": "assistant", "content": "this is not json"}
    note = body["messages"][2]
    assert note["role"] == "user" and "not valid JSON" in note["content"] and "no code fences" in note["content"]
    assert {k: v for k, v in body.items() if k != "messages"} == {k: v for k, v in original.items() if k != "messages"}
    assert len(original["messages"]) == 1  # the input is not modified
    assert (guard.retries, guard.attempts) == (1, 2)
    # a second retry starts again from the original, not from the first correction
    again = json.loads(guard.retry_body("still bad", verdict))
    assert len(again["messages"]) == 3 and again["messages"][1]["content"] == "still bad"
    assert (guard.retries, guard.attempts) == (2, 3) and not guard.can_retry


def test_correction_note_for_schema_errors_names_the_paths():
    verdict = jg.check_text('{"name": "x", "count": "three"}', SCHEMA_SPEC)
    note = jg.correction_note(verdict)
    assert "$.count" in note and "'three' is not of type 'integer'" in note


def test_empty_reply_gets_no_assistant_turn():
    guard = jg.JsonGuard(OBJECT, {"messages": [{"role": "user", "content": "q"}]}, max_retries=1)
    body = json.loads(guard.retry_body("", jg.check_text("", OBJECT)))
    assert [m["role"] for m in body["messages"]] == ["user", "user"]


def test_usage_is_summed_over_attempts_including_nested_objects():
    total = None
    for usage in (
        {"prompt_tokens": 10, "completion_tokens": 4, "total_tokens": 14, "completion_tokens_details": {"reasoning_tokens": 2}},
        {"prompt_tokens": 12, "completion_tokens": 6, "total_tokens": 18, "completion_tokens_details": {"reasoning_tokens": 3}},
        None,
    ):
        total = jg.add_usage(total, usage)
    assert total == {
        "prompt_tokens": 22,
        "completion_tokens": 10,
        "total_tokens": 32,
        "completion_tokens_details": {"reasoning_tokens": 5},
    }


def test_inspect_completion_stands_down_for_tool_calls_refusals_and_other_shapes():
    ok = {"choices": [{"message": {"role": "assistant", "content": "{}"}, "finish_reason": "stop"}]}
    assert jg.inspect_completion(ok).content == "{}"
    tool = {"choices": [{"message": {"content": None, "tool_calls": [{"id": "x"}]}, "finish_reason": "tool_calls"}]}
    assert jg.inspect_completion(tool) is None
    assert jg.inspect_completion({"choices": [{"message": {"content": None, "refusal": "no"}}]}) is None
    assert jg.inspect_completion({"choices": [{"message": {}}, {"message": {}}]}) is None
    assert jg.inspect_completion({"choices": [{"message": {"content": [{"type": "text"}]}}]}) is None
    assert jg.inspect_completion([1]) is None and jg.inspect_completion({"error": {}}) is None


# ----- the stream state machine, without sockets


def _sse(obj: Any) -> SseEvent:
    data = json.dumps(obj).encode()
    return SseEvent(raw=b"data: " + data + b"\n\n", data=data, event=None, comment_only=False)


def _delta(delta: dict, finish: str | None = None) -> SseEvent:
    return _sse(
        {"id": "c1", "object": "chat.completion.chunk", "created": 5, "model": "m",
         "choices": [{"index": 0, "delta": delta, "finish_reason": finish}]}
    )


def _usage_event(usage: dict) -> SseEvent:
    return _sse({"id": "c1", "object": "chat.completion.chunk", "created": 5, "model": "m", "choices": [], "usage": usage})


DONE = SseEvent(raw=b"data: [DONE]\n\n", data=b"[DONE]", event=None, comment_only=False)


def _payloads(events: list[SseEvent]) -> list[dict]:
    return [json.loads(e.data) for e in events if e.data and not e.is_done]


def _attempt(machine: jg.StreamGuard, text_pieces: list[str], *, reasoning: str | None = None, finish="stop"):
    out: list[SseEvent] = []
    out += machine.feed(_delta({"role": "assistant", "content": ""}))
    if reasoning:
        out += machine.feed(_delta({"reasoning_content": reasoning}))
    for piece in text_pieces:
        out += machine.feed(_delta({"content": piece}))
    out += machine.feed(_delta({}, finish))
    out += machine.feed(_usage_event({"prompt_tokens": 10, "completion_tokens": 4, "total_tokens": 14}))
    assert machine.feed(DONE) == []
    return out, machine.finish()


def test_stream_machine_holds_content_and_lets_everything_else_through():
    machine = jg.StreamGuard(jg.JsonGuard(OBJECT, {"messages": []}, max_retries=1))
    immediate, result = _attempt(machine, ['{"a"', ": 1}"], reasoning="thinking")
    sent = _payloads(immediate)
    assert [p["choices"][0]["delta"] for p in sent] == [{"role": "assistant"}, {"reasoning_content": "thinking"}]
    assert result.kind == "ok" and result.verdict.status == "valid"
    final = _payloads(result.events)
    assert final[0]["choices"][0]["delta"] == {"content": '{"a": 1}'}
    assert final[1]["choices"][0]["finish_reason"] == "stop"
    assert final[2]["choices"] == [] and final[2]["usage"]["total_tokens"] == 14
    assert final[0]["id"] == "c1" and final[0]["model"] == "m" and final[0]["created"] == 5


def test_stream_machine_repairs_before_delivery():
    machine = jg.StreamGuard(jg.JsonGuard(OBJECT, {"messages": []}, max_retries=1))
    _, result = _attempt(machine, ["```json\n", '{"a": 1,}', "\n```"])
    assert result.kind == "ok" and result.verdict.status == "repaired"
    content = [p for p in _payloads(result.events) if p["choices"] and p["choices"][0]["delta"].get("content")]
    assert len(content) == 1 and json.loads(content[0]["choices"][0]["delta"]["content"]) == {"a": 1}
    assert _payloads(result.events)[0]["choices"][0]["delta"] == {"role": "assistant"}  # held role goes out first
    assert machine.guard.repairs == 1


def test_stream_machine_retry_then_ok_sums_usage_and_sends_the_role_once():
    guard = jg.JsonGuard(OBJECT, {"messages": []}, max_retries=2)
    machine = jg.StreamGuard(guard)
    first, result = _attempt(machine, ["not json"], reasoning="hmm")
    assert result.kind == "retry" and result.bad_text == "not json" and result.events == []
    guard.retry_body(result.bad_text, result.verdict)
    machine.new_attempt()
    second, result = _attempt(machine, ['{"ok": true}'], reasoning="better")
    deltas = [p["choices"][0]["delta"] for p in _payloads(second)]
    assert deltas == [{"reasoning_content": "better"}]  # no second role chunk
    assert result.kind == "ok"
    assert _payloads(result.events)[-1]["usage"] == {"prompt_tokens": 20, "completion_tokens": 8, "total_tokens": 28}


def test_stream_machine_gives_up_after_the_last_retry():
    guard = jg.JsonGuard(OBJECT, {"messages": []}, max_retries=0)
    _, result = _attempt(jg.StreamGuard(guard), ["nope"])
    assert result.kind == "fail" and result.verdict.status == "invalid"


def test_stream_machine_usage_on_the_finish_chunk_stays_there():
    guard = jg.JsonGuard(OBJECT, {"messages": []}, max_retries=1)
    machine = jg.StreamGuard(guard)
    machine.feed(_delta({"content": "{}"}))
    finish = _sse({"id": "c1", "object": "chat.completion.chunk", "created": 5, "model": "m",
                   "choices": [{"index": 0, "delta": {}, "finish_reason": "stop"}],
                   "usage": {"prompt_tokens": 1, "completion_tokens": 2, "total_tokens": 3}})
    assert machine.feed(finish) == []
    result = machine.finish()
    payloads = _payloads(result.events)
    assert len(payloads) == 2 and payloads[1]["usage"]["total_tokens"] == 3 and "usage" not in payloads[0]


def test_stream_machine_passes_tool_calls_and_does_not_judge_them():
    guard = jg.JsonGuard(OBJECT, {"messages": []}, max_retries=1)
    machine = jg.StreamGuard(guard)
    out = machine.feed(_delta({"tool_calls": [{"index": 0, "id": "t", "function": {"name": "f", "arguments": "{}"}}]}))
    assert len(out) == 1 and machine.saw_tool_calls
    machine.feed(_delta({}, "tool_calls"))
    assert machine.finish().kind == "ok"
    assert guard.retries == 0


def test_stream_machine_forwards_comments_unknown_and_error_events_unchanged():
    machine = jg.StreamGuard(jg.JsonGuard(OBJECT, {"messages": []}, max_retries=1))
    comment = SseEvent(raw=b": hi\n\n", data=None, event=None, comment_only=True)
    junk = SseEvent(raw=b"data: not json\n\n", data=b"not json", event=None, comment_only=False)
    error = _sse({"error": {"message": "boom"}})
    assert machine.feed(comment) == [comment] and machine.feed(junk) == [junk]
    assert machine.feed(error) == [error] and machine.upstream_error


# =========================================================================== part 2: in a real gateway

POLICY = parse_policy_text(
    yaml.safe_dump(
        {
            "version": 1,
            "clients": {
                "dms": {"sensitivity": "confidential", "stages": {"jsonguard": True}},
                "quiet": {"sensitivity": "confidential", "stages": {"heartbeat": False}},
                "guided": {"sensitivity": "confidential", "jsonguard": {"guided": True}},
                "nojson": {"sensitivity": "confidential", "stages": {"jsonguard": False}},
            },
        }
    )
)
DMS = {"X-Inference-Client-Id": "dms"}
JSON_OBJECT = {"type": "json_object"}
JSON_SCHEMA = {"type": "json_schema", "json_schema": {"name": "r", "schema": SCHEMA, "strict": True}}


@pytest.fixture
def stub() -> Iterator[JsonEngineStub]:
    with JsonEngineStub() as running:
        yield running  # type: ignore[misc]


@pytest.fixture
def start(stub: JsonEngineStub, tmp_path: Path) -> Iterator[Callable[..., GatewayThread]]:
    started: list[GatewayThread] = []

    def factory(**overrides: Any) -> GatewayThread:
        settings = Settings(
            upstream_url=stub.url, data_dir=str(tmp_path / "data"), log_dir=str(tmp_path / "log"), **overrides
        )
        gateway = GatewayThread(settings, POLICY).start()
        started.append(gateway)
        return gateway

    yield factory
    for gateway in started:
        gateway.stop()


def chat(url: str, *, stream: bool = False, response_format: Any = JSON_OBJECT, headers=None, **extra) -> httpx.Response:
    body: dict[str, Any] = {"model": "stub-model", "stream": stream, "messages": [{"role": "user", "content": "q"}], **extra}
    if response_format is not None:
        body["response_format"] = response_format
    if stream:
        body.setdefault("stream_options", {"include_usage": True})
    return httpx.post(
        url + "/v1/chat/completions",
        content=json.dumps(body).encode(),
        headers={"Content-Type": "application/json", **(headers or DMS)},
        timeout=60,
    )


def events_of(content: bytes) -> list[SseEvent]:
    parser = SseParser()
    events = parser.feed(content)
    tail = parser.finish()
    return events + ([tail] if tail else [])


def chunks_of(content: bytes) -> list[dict]:
    return [json.loads(e.data) for e in events_of(content) if e.data and not e.is_done]


def streamed_content(content: bytes) -> str:
    return "".join(
        c["delta"].get("content") or "" for chunk in chunks_of(content) for c in chunk.get("choices", []) if "delta" in c
    )


def log_lines(gateway: GatewayThread) -> list[dict]:
    path = Path(gateway.settings.log_dir) / "gateway.log"
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


# ----- valid output: nothing happens

def test_valid_answer_goes_through_unchanged_with_no_extra_call(start, stub):
    stub.script = ['{"ok": true, "n": 3}']
    gateway = start()
    response = chat(gateway.url)
    assert response.status_code == 200
    body = response.json()
    assert body["choices"][0]["message"]["content"] == '{"ok": true, "n": 3}'
    assert body["usage"] == USAGE
    assert body["gateway"]["jsonguard"] == {"repairs": 0, "retries": 0} and body["gateway"]["attempts"] == 1
    assert len(stub.chat_requests) == 1  # no retry
    assert "jsonguard=armed" in response.headers["x-gateway-applied"]
    # the request reached the engine exactly as the client sent it
    sent = json.loads(stub.chat_requests[0].body)
    assert sent["response_format"] == JSON_OBJECT and len(sent["messages"]) == 1
    # byte-level: apart from the added field the engine's body is what the client gets
    raw = stub.chat_requests[0]
    assert raw.body == json.dumps({"model": "stub-model", "stream": False, "messages": [{"role": "user", "content": "q"}],
                                   "response_format": JSON_OBJECT}).encode()
    assert {k: v for k, v in body.items() if k != "gateway"} == {
        "id": "chatcmpl-json", "object": "chat.completion", "created": 0, "model": "stub-model",
        "choices": [{"index": 0, "message": {"role": "assistant", "content": '{"ok": true, "n": 3}'}, "finish_reason": "stop"}],
        "usage": USAGE,
    }


def test_requests_without_json_format_are_not_touched(start, stub):
    stub.script = ["plain words, no JSON"]
    gateway = start()
    for rf in (None, {"type": "text"}):
        response = chat(gateway.url, response_format=rf)
        assert response.json()["choices"][0]["message"]["content"] == "plain words, no JSON"
        assert "jsonguard" not in response.headers["x-gateway-applied"]
        assert "jsonguard" not in response.json()["gateway"]
    assert len(stub.chat_requests) == 2


def test_many_choices_are_not_guarded(start, stub):
    stub.script = ["not json at all"]
    response = chat(start().url, n=2)
    assert response.json()["choices"][0]["message"]["content"] == "not json at all"
    assert len(stub.chat_requests) == 1 and "jsonguard" not in response.headers["x-gateway-applied"]


def test_tool_call_answers_pass_the_guard(start, stub):
    call = [{"id": "c1", "type": "function", "function": {"name": "f", "arguments": "{}"}}]
    stub.script = [{"content": None, "tool_calls": call, "finish": "tool_calls"}]
    response = chat(start().url)
    assert response.json()["choices"][0]["message"]["tool_calls"] == call
    assert len(stub.chat_requests) == 1


# ----- repair

@pytest.mark.parametrize(("broken", "meant"), REPAIR_PAIRS[:12])
def test_repaired_answer_is_semantically_equal_and_costs_no_retry(start, stub, broken, meant):
    stub.script = [broken]
    response = chat(start().url, response_format={"type": "json_schema", "json_schema": {"name": "x", "schema": {}}})
    body = response.json()
    assert json.loads(body["choices"][0]["message"]["content"]) == meant
    assert body["gateway"]["jsonguard"] == {"repairs": 1, "retries": 0}
    assert len(stub.chat_requests) == 1
    assert body["usage"] == USAGE


# ----- retry

def test_invalid_answer_is_asked_again_with_the_error_and_the_client_sees_one_answer(start, stub):
    stub.script = ["I think the answer is yes", '{"answer": "yes"}']
    response = chat(start().url)
    body = response.json()
    assert response.status_code == 200 and json.loads(body["choices"][0]["message"]["content"]) == {"answer": "yes"}
    assert len(stub.chat_requests) == 2
    retry = json.loads(stub.chat_requests[1].body)
    assert [m["role"] for m in retry["messages"]] == ["user", "assistant", "user"]
    assert retry["messages"][1]["content"] == "I think the answer is yes"
    assert "not valid JSON" in retry["messages"][2]["content"]
    assert retry["response_format"] == JSON_OBJECT and retry["stream"] is False
    assert body["usage"] == {"prompt_tokens": 20, "completion_tokens": 8, "total_tokens": 28}
    assert body["gateway"]["jsonguard"] == {"repairs": 0, "retries": 1} and body["gateway"]["attempts"] == 2
    assert int(response.headers["content-length"]) == len(response.content)
    assert response.headers["x-request-id"]
    # the retry carried the same request id, the engine got no gateway headers
    assert stub.chat_requests[0].headers["x-request-id"] == stub.chat_requests[1].headers["x-request-id"]
    assert not [h for h in stub.chat_requests[1].headers if h.startswith("x-gateway")]
    assert int(stub.chat_requests[1].headers["content-length"]) == len(stub.chat_requests[1].body)


def test_schema_violation_is_asked_again_with_the_path(start, stub):
    stub.script = ['{"name": "x", "count": "many"}', '{"name": "x", "count": 5}']
    response = chat(start().url, response_format=JSON_SCHEMA)
    assert json.loads(response.json()["choices"][0]["message"]["content"]) == {"name": "x", "count": 5}
    note = json.loads(stub.chat_requests[1].body)["messages"][-1]["content"]
    assert "$.count" in note and "integer" in note
    assert response.json()["gateway"]["jsonguard"]["retries"] == 1


def test_a_cut_off_answer_is_asked_again_not_completed(start, stub):
    stub.script = [{"content": '{"a": [1, 2, 3', "finish": "length"}, '{"a": [1, 2, 3]}']
    response = chat(start().url)
    assert json.loads(response.json()["choices"][0]["message"]["content"]) == {"a": [1, 2, 3]}
    assert len(stub.chat_requests) == 2


def test_empty_answer_is_asked_again(start, stub):
    stub.script = ["", '{"a": 1}']
    response = chat(start().url)
    assert json.loads(response.json()["choices"][0]["message"]["content"]) == {"a": 1}
    assert [m["role"] for m in json.loads(stub.chat_requests[1].body)["messages"]] == ["user", "user"]


def test_retries_are_bounded_then_422_without_content(start, stub):
    stub.script = ["SECRET-MARKER-ONE this is never JSON"]
    gateway = start()
    response = chat(gateway.url)
    assert response.status_code == 422
    error = response.json()["error"]
    assert error["code"] == "json_invalid" and error["type"] == "gateway_json_error" and not error["retryable"]
    assert error["request_id"] == response.headers["x-request-id"]
    assert "SECRET-MARKER-ONE" not in response.text
    assert len(stub.chat_requests) == 3  # the first try and two retries (default)
    assert "x-gateway-applied" in response.headers


def test_retry_limit_is_a_setting(start, stub):
    stub.script = ["bad"]
    assert chat(start(jsonguard_max_retries=0).url).status_code == 422
    assert len(stub.chat_requests) == 1
    stub.recorder.clear()
    stub._attempt = -1
    assert chat(start(jsonguard_max_retries=4).url).status_code == 422
    assert len(stub.chat_requests) == 5


def test_422_names_the_failing_paths_but_no_values(start, stub):
    stub.script = ['{"name": "TOPSECRETNAME", "count": "x"}']
    response = chat(start(jsonguard_max_retries=0).url, response_format=JSON_SCHEMA)
    assert response.status_code == 422
    assert {"path": "$.count", "rule": "type"} in response.json()["error"]["details"]
    assert "TOPSECRETNAME" not in response.text


def test_engine_error_during_the_retry_is_passed_on(start, stub):
    stub.script = ["bad"]
    stub.statuses = {1: 500}
    response = chat(start().url)
    assert response.status_code == 500 and "forced HTTP 500" in response.text
    assert len(stub.chat_requests) == 2


# ----- stream

def timed_chunks(gateway: GatewayThread, headers=None, **extra) -> tuple[httpx.Response, bytes, list[tuple[float, dict]]]:
    body = {"model": "stub-model", "stream": True, "stream_options": {"include_usage": True},
            "messages": [{"role": "user", "content": "q"}], "response_format": JSON_OBJECT, **extra}
    parser = SseParser()
    arrivals: list[tuple[float, dict]] = []
    raw = b""
    with httpx.Client(timeout=60) as client:
        with client.stream(
            "POST", gateway.url + "/v1/chat/completions", content=json.dumps(body).encode(),
            headers={"Content-Type": "application/json", **(headers or DMS)},
        ) as response:
            for piece in response.iter_raw():
                raw += piece
                for event in parser.feed(piece):
                    if event.data and not event.is_done:
                        arrivals.append((time.monotonic(), json.loads(event.data)))
            status = response
    return status, raw, arrivals


def test_stream_valid_content_arrives_whole_after_reasoning_which_is_not_held(start, stub):
    stub.script = [{"content": '{"answer": "yes", "n": 12345}', "reasoning": "let me think about it", "reasoning_gap": 0.2, "piece": 5}]
    response, raw, arrivals = timed_chunks(start())
    assert response.status_code == 200 and raw.rstrip().endswith(b"data: [DONE]")
    reasoning = [(t, c) for t, c in arrivals if c["choices"] and c["choices"][0]["delta"].get("reasoning_content")]
    content = [(t, c) for t, c in arrivals if c["choices"] and c["choices"][0]["delta"].get("content")]
    assert len(reasoning) == 5 and len(content) == 1  # content in one piece, reasoning word by word
    assert content[0][1]["choices"][0]["delta"]["content"] == '{"answer": "yes", "n": 12345}'
    assert reasoning[0][0] < content[0][0] - 0.5  # reasoning was not held back until the end
    assert streamed_content(raw) == '{"answer": "yes", "n": 12345}'
    chunks = [c for _, c in arrivals]
    assert chunks[-1]["usage"] == USAGE and chunks[-1]["gateway"]["jsonguard"] == {"repairs": 0, "retries": 1 - 1}
    assert all("gateway" not in c for c in chunks[:-1])
    assert "gateway" not in streamed_content(raw)
    assert len(stub.chat_requests) == 1
    assert "jsonguard=armed" in response.headers["x-gateway-applied"]
    finish = [c for c in chunks if c["choices"] and c["choices"][0]["finish_reason"]]
    assert [c["choices"][0]["finish_reason"] for c in finish] == ["stop"]


def test_stream_with_a_broken_document_is_repaired_before_it_is_sent(start, stub):
    stub.script = ['```json\n{"a": [1, 2,],}\n```']
    _, raw, arrivals = timed_chunks(start())
    assert json.loads(streamed_content(raw)) == {"a": [1, 2]}
    assert arrivals[-1][1]["gateway"]["jsonguard"] == {"repairs": 1, "retries": 0}
    assert len(stub.chat_requests) == 1


def test_stream_retry_continues_in_the_same_client_stream(start, stub):
    stub.script = [
        {"content": "no json here", "reasoning": "first thoughts"},
        {"content": '{"fixed": true}', "reasoning": "second thoughts"},
    ]
    response, raw, arrivals = timed_chunks(start())
    assert response.status_code == 200
    assert raw.count(b"data: [DONE]") == 1 and raw.rstrip().endswith(b"data: [DONE]")
    assert json.loads(streamed_content(raw)) == {"fixed": True}
    assert "no json here" not in raw.decode()  # the faulty text never reached the client
    reasoning = "".join(c["choices"][0]["delta"].get("reasoning_content", "") for _, c in arrivals if c["choices"])
    assert "first thoughts" in reasoning and "second thoughts" in reasoning  # reasoning stays visible
    roles = [c for _, c in arrivals if c["choices"] and c["choices"][0]["delta"].get("role")]
    assert len(roles) == 1
    last = arrivals[-1][1]
    assert last["usage"] == {"prompt_tokens": 20, "completion_tokens": 8, "total_tokens": 28}
    assert last["gateway"]["jsonguard"] == {"repairs": 0, "retries": 1} and last["gateway"]["attempts"] == 2
    retry_body = json.loads(stub.chat_requests[1].body)
    assert retry_body["stream"] is True and retry_body["stream_options"] == {"include_usage": True}
    assert [m["role"] for m in retry_body["messages"]] == ["user", "assistant", "user"]
    assert [c["choices"][0]["finish_reason"] for _, c in arrivals if c["choices"] and c["choices"][0]["finish_reason"]] == ["stop"]


def test_stream_that_stays_invalid_ends_with_an_error_event_and_no_done(start, stub):
    stub.script = ["never json"]
    response, raw, _ = timed_chunks(start())
    assert response.status_code == 200  # the heartbeat starts the answer, so the status is already out
    events = events_of(raw)
    assert b"[DONE]" not in raw
    error = json.loads(events[-1].data)["error"]
    assert error["code"] == "json_invalid" and error["type"] == "gateway_json_error" and not error["retryable"]
    assert "never json" not in raw.decode()
    assert len(stub.chat_requests) == 3


def test_stream_without_heartbeat_ends_with_a_real_422_when_nothing_was_sent(start, stub):
    stub.script = ["never json"]
    response, raw, _ = timed_chunks(start(), headers={"X-Inference-Client-Id": "quiet"})
    assert response.status_code == 422
    assert json.loads(raw)["error"]["code"] == "json_invalid"
    assert response.headers["content-type"].startswith("application/json")


def test_stream_without_heartbeat_still_works_when_valid(start, stub):
    stub.script = ['{"a": 1}']
    response, raw, _ = timed_chunks(start(), headers={"X-Inference-Client-Id": "quiet"})
    assert response.status_code == 200 and streamed_content(raw) == '{"a": 1}' and raw.rstrip().endswith(b"[DONE]")


def test_heartbeat_keeps_running_while_the_guard_waits(start, stub):
    stub.script = [{"content": '{"a": 1}', "first_delay": 2.6}]
    response, raw, _ = timed_chunks(start(heartbeat_interval_s=1))
    assert raw.count(b": gw\n\n") >= 2
    assert streamed_content(raw) == '{"a": 1}'


def test_heartbeat_also_runs_during_a_retry(start, stub):
    stub.script = ["bad", {"content": '{"a": 1}', "first_delay": 2.5}]
    _, raw, _ = timed_chunks(start(heartbeat_interval_s=1))
    assert raw.count(b": gw\n\n") >= 2 and json.loads(streamed_content(raw)) == {"a": 1}


def test_stream_engine_failure_during_the_retry_is_an_error_event(start, stub):
    stub.script = ["bad"]
    stub.statuses = {1: 503}
    _, raw, _ = timed_chunks(start())
    assert json.loads(events_of(raw)[-1].data)["error"]["code"] == "upstream_retry_failed"
    assert b"[DONE]" not in raw


def test_stream_schema_check(start, stub):
    stub.script = ['{"name": "x", "count": "bad"}', '{"name": "x", "count": 2}']
    _, raw, _ = timed_chunks(start(), response_format=JSON_SCHEMA)
    assert json.loads(streamed_content(raw)) == {"name": "x", "count": 2}


def test_upstream_cut_during_a_guarded_stream_is_an_error_event_and_no_retry(start, stub):
    stub.script = [{"content": '{"a": "a long enough document"}', "fin_after": 3}]
    gateway = start()
    _, raw, _ = timed_chunks(gateway)
    assert json.loads(events_of(raw)[-1].data)["error"]["code"] == "upstream_lost"
    assert b"[DONE]" not in raw and len(stub.chat_requests) == 1
    assert [line for line in log_lines(gateway) if line["ev"] == "upstream_error"]


def test_client_leaving_while_the_guard_waits_closes_the_engine_connection(start, stub):
    stub.script = [{"content": '{"a": 1}', "first_delay": 30}]
    gateway = start()
    body = {"model": "stub-model", "stream": True, "messages": [{"role": "user", "content": "q"}], "response_format": JSON_OBJECT}
    with httpx.Client(timeout=30) as client:
        with client.stream("POST", gateway.url + "/v1/chat/completions", content=json.dumps(body).encode(),
                           headers={"Content-Type": "application/json", **DMS}) as response:
            assert response.status_code == 200  # headers are out, the engine is still silent
    assert stub.wait_for_disconnect(1, timeout=3.0), "engine connection stayed open after the client left"


def test_client_leaving_during_a_retry_closes_the_retry_connection(start, stub):
    stub.script = ["bad", {"content": '{"a": 1}', "first_delay": 30}]
    gateway = start()
    body = {"model": "stub-model", "stream": True, "messages": [{"role": "user", "content": "q"}], "response_format": JSON_OBJECT}
    with httpx.Client(timeout=30) as client:
        with client.stream("POST", gateway.url + "/v1/chat/completions", content=json.dumps(body).encode(),
                           headers={"Content-Type": "application/json", **DMS}) as response:
            deadline = time.monotonic() + 5
            while len(stub.chat_requests) < 2 and time.monotonic() < deadline:
                time.sleep(0.05)
            assert len(stub.chat_requests) == 2
    assert stub.wait_for_disconnect(1, timeout=3.0)


# ----- opt-out

def test_disable_header_switches_the_guard_off(start, stub):
    stub.script = ["```json\n{broken"]
    response = chat(start().url, headers={**DMS, "X-Gateway-Disable": "jsonguard"})
    assert response.json()["choices"][0]["message"]["content"] == "```json\n{broken"
    assert "jsonguard=off" in response.headers["x-gateway-applied"]
    assert "jsonguard" not in response.json()["gateway"]
    assert len(stub.chat_requests) == 1


def test_client_policy_can_switch_the_guard_off(start, stub):
    stub.script = ["not json"]
    response = chat(start().url, headers={"X-Inference-Client-Id": "nojson"})
    assert response.json()["choices"][0]["message"]["content"] == "not json" and len(stub.chat_requests) == 1


def test_bypass_leaves_everything_alone(start, stub):
    stub.script = ["not json"]
    response = chat(start().url, headers={**DMS, "X-Gateway-Bypass": "all"})
    assert response.json()["choices"][0]["message"]["content"] == "not json"
    assert "gateway" not in response.json() and response.headers["x-gateway-applied"].startswith("bypass=all")
    assert len(stub.chat_requests) == 1


def test_raw_models_are_not_guarded_unless_enabled(start, stub):
    stub.script = ["not json"]
    gateway = start()
    body = json.dumps({"model": "raw-gpu-b", "messages": [{"role": "user", "content": "q"}], "response_format": JSON_OBJECT})
    plain = httpx.post(gateway.url + "/v1/chat/completions", content=body, headers={"Content-Type": "application/json", **DMS}, timeout=30)
    assert plain.json()["choices"][0]["message"]["content"] == "not json" and len(stub.chat_requests) == 1
    guarded = httpx.post(
        gateway.url + "/v1/chat/completions", content=body,
        headers={"Content-Type": "application/json", **DMS, "X-Gateway-Enable": "jsonguard"}, timeout=30,
    )
    assert guarded.status_code == 422


# ----- guided decoding option

def test_guided_decoding_is_a_per_client_option_and_is_off_by_default(start, stub):
    stub.script = ['{"name": "x", "count": 1}']
    gateway = start()
    chat(gateway.url, response_format=JSON_SCHEMA)
    assert "guided_json" not in json.loads(stub.chat_requests[0].body)
    response = chat(gateway.url, response_format=JSON_SCHEMA, headers={"X-Inference-Client-Id": "guided"})
    sent = json.loads(stub.chat_requests[1].body)
    assert sent["guided_json"] == SCHEMA and sent["response_format"] == JSON_SCHEMA
    assert "jsonguard=armed (guided)" in response.headers["x-gateway-applied"]
    assert int(stub.chat_requests[1].headers["content-length"]) == len(stub.chat_requests[1].body)


def test_guided_style_follows_the_setting(start, stub):
    stub.script = ['{"name": "x", "count": 1}']
    chat(start(jsonguard_guided_style="structured_outputs").url, response_format=JSON_SCHEMA,
         headers={"X-Inference-Client-Id": "guided"})
    assert json.loads(stub.chat_requests[0].body)["structured_outputs"] == {"json": SCHEMA}


# ----- no content in the log

def test_log_and_metrics_hold_no_content(start, stub):
    stub.script = ['LEAKCHECK-ONE not json {"x": "LEAKCHECK-TWO"', '{"name": "LEAKCHECK-THREE", "count": "bad"}']
    gateway = start()
    chat(gateway.url, response_format=JSON_SCHEMA)
    timed_chunks(gateway, response_format=JSON_SCHEMA)
    text = (Path(gateway.settings.log_dir) / "gateway.log").read_text(encoding="utf-8")
    assert "LEAKCHECK" not in text
    lines = [line for line in log_lines(gateway) if line["ev"] == "jsonguard"]
    assert lines and all({"attempt", "verdict", "steps", "rules", "retries"} <= set(line) for line in lines)
    metrics = httpx.get(gateway.url + "/_gw/metrics", timeout=10).text
    assert "LEAKCHECK" not in metrics and "gw_jsonguard_total" in metrics


def test_guard_counts_outcomes(start, stub):
    gateway = start()
    stub.script = ['{"a": 1}']
    chat(gateway.url)
    stub.script = ["```json\n{}\n```"]
    chat(gateway.url)
    stub.script = ["bad", '{"a": 1}']
    stub._attempt = -1
    chat(gateway.url)
    metrics = gateway.gw.metrics
    assert metrics.value("gw_jsonguard_total", outcome="valid") == 1
    assert metrics.value("gw_jsonguard_total", outcome="repaired") == 1
    assert metrics.value("gw_jsonguard_total", outcome="retried") == 1
    assert metrics.value("gw_jsonguard_retries_total") == 1


# ----- cost of fault-free traffic

def test_fault_free_traffic_costs_no_extra_call_and_almost_no_time(start, stub):
    stub.script = ['{"a": 1}']
    gateway = start()
    chat(gateway.url)  # warm up
    stub.recorder.clear()
    count = 20
    for _ in range(count):
        assert chat(gateway.url).status_code == 200
    assert len(stub.chat_requests) == count
    guard = jg.JsonGuard(OBJECT, {"messages": []}, max_retries=2)
    begin = time.perf_counter()
    for _ in range(1000):
        guard.evaluate('{"a": 1, "b": [1, 2, 3], "c": {"d": "e"}}', "stop")
    per_call_ms = (time.perf_counter() - begin) * 1000 / 1000
    assert per_call_ms < 2


# ----- configuration

def test_settings_and_policy_carry_the_new_options(example_policy_path):
    settings = Settings.from_env({"GATEWAY_JSONGUARD_MAX_RETRIES": "3", "GATEWAY_JSONGUARD_GUIDED_STYLE": "structured_outputs"})
    assert settings.jsonguard_max_retries == 3 and settings.jsonguard_guided_style == "structured_outputs"
    assert Settings().jsonguard_max_retries == 2 and Settings().jsonguard_guided_style == "guided_json"
    with pytest.raises(ConfigError):
        Settings.from_env({"GATEWAY_JSONGUARD_MAX_RETRIES": "11"})
    with pytest.raises(ConfigError):
        Settings.from_env({"GATEWAY_JSONGUARD_GUIDED_STYLE": "magic"})
    policy = parse_policy_text("version: 1\nclients:\n  a:\n    jsonguard: {guided: true}\n")
    assert policy.clients["a"].jsonguard.guided is True
    assert parse_policy_text("version: 1\nclients:\n  a: {}\n").clients["a"].jsonguard.guided is False
    with pytest.raises(PolicyError):
        parse_policy_text("version: 1\nclients:\n  a:\n    jsonguard: {guided: true, other: 1}\n")
    with pytest.raises(PolicyError):
        parse_policy_text("version: 1\nclients:\n  a:\n    jsonguard: {guided: maybe}\n")
    assert Settings.model_fields["jsonguard_max_retries"].default == 2
