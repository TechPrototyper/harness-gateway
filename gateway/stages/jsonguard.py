"""JSON guard (K6, DESIGN.md (b) and AP-06): valid JSON for requests with ``response_format``.

A request that asks for ``json_object`` or ``json_schema`` gets its answer checked before the client
sees it. The order of measures is fixed:

1. **valid** output goes out as the engine wrote it, no extra call, no rewrite;
2. **repairable** output (code fences, text around the document, trailing commas, missing closing
   brackets, single quotes, Python literals, raw control characters in strings) is repaired
   deterministically. The repaired value is the value the model meant, nothing is invented;
3. otherwise the guard **retries**: the faulty turn and a correction note go back to the engine
   (``retries`` is bounded by ``Settings.jsonguard_max_retries``; that bounds the number of attempts,
   not tokens or time), the client sees one answer; ``usage`` is summed over the attempts;
4. after the last retry the answer is **422** (stream: error event ``json_invalid``).

Streams: ``content`` deltas are held back until the document is complete (a half JSON document is
of no use to anyone); ``reasoning_content`` and every other delta pass through at once; the heartbeat
keeps running while the guard waits. Gateway notes never go into ``content``.

This module holds the logic and no I/O: repair, validation, the retry request, the ``usage`` sum and
the stream state machine. ``gateway.transport.proxy`` drives it (it owns the sockets).

The repair is the one of ``gateway/stages/repair.py`` (shared with the tool guard, AP-05). This guard uses its
answer profile: when the engine ended normally (``finish_reason: stop``) a number, an open string or a comma at the
very end counts as complete, and a backslash that starts no JSON escape (``"\\d+"``) stays a backslash.

No content is ever logged: callers get counts, repair step names and rule keywords, never values.
"""

from __future__ import annotations

import json
from collections.abc import Iterable, Mapping
from dataclasses import dataclass, field
from typing import Any, Final, Literal

import jsonschema
import referencing
import referencing.exceptions
from jsonschema import validators

from gateway.optout import JsonguardStats
from gateway.stages import repair
from gateway.transport.sse import SseEvent

# --------------------------------------------------------------------------- vocabulary

SpecKind = Literal["object", "schema"]
VerdictStatus = Literal["valid", "repaired", "invalid"]

#: Repair steps, as reported in the log (names only).
STEP_BOM: Final = "bom"
STEP_WHITESPACE: Final = "whitespace"
STEP_FENCE: Final = "fence"
STEP_PROSE: Final = "prose"
STEP_TRAILING_TEXT: Final = "trailing_text"
STEP_TRAILING_COMMA: Final = "trailing_comma"
STEP_CLOSERS: Final = "closers"
STEP_UNTERMINATED: Final = "unterminated_string"
STEP_QUOTES: Final = "quotes"
STEP_LITERALS: Final = "literals"
STEP_CONTROL: Final = "control_chars"
STEP_ESCAPES: Final = "escapes"
STEP_UNQUOTED_KEYS: Final = "unquoted_keys"
STEP_COMMENTS: Final = "comments"

#: How many violations go into the correction note and into the 422 body.
MAX_REPORTED_VIOLATIONS: Final = 5
#: Longest text of one violation in the correction note (the note goes back to the same local model).
_NOTE_ITEM_LIMIT: Final = 300

GUIDED_STYLES: Final = ("guided_json", "structured_outputs")


# --------------------------------------------------------------------------- strict parsing


def _reject_constant(name: str) -> Any:
    raise ValueError(f"{name} is not valid JSON")


def strict_loads(text: str) -> Any:
    """``json.loads`` without the non-standard ``NaN`` / ``Infinity`` / ``-Infinity``."""
    return json.loads(text, parse_constant=_reject_constant)


# --------------------------------------------------------------------------- repair

#: The step names of ``gateway/stages/repair.py`` in the vocabulary of the JSON guard's log (names only).
_STEP_NAMES: Final = {
    repair.STEP_BOM: STEP_BOM,
    repair.STEP_WHITESPACE: STEP_WHITESPACE,
    repair.STEP_FENCE: STEP_FENCE,
    repair.STEP_EXTRACT: STEP_PROSE,
    repair.STEP_COMMA: STEP_TRAILING_COMMA,
    repair.STEP_CLOSE: STEP_CLOSERS,
    repair.STEP_UNTERMINATED: STEP_UNTERMINATED,
    repair.STEP_QUOTES: STEP_QUOTES,
    repair.STEP_LITERALS: STEP_LITERALS,
    repair.STEP_NEWLINES: STEP_CONTROL,
    repair.STEP_ESCAPES: STEP_ESCAPES,
    repair.STEP_KEYS: STEP_UNQUOTED_KEYS,
    repair.STEP_COMMENTS: STEP_COMMENTS,
}


def parse_or_repair(text: str, *, complete: bool = True) -> tuple[Any, str, tuple[str, ...]] | None:
    """Parse ``text`` as JSON, repairing it if needed.

    Returns ``(value, text_of_the_document, steps)``; ``steps`` is empty for text that already was valid
    JSON (the text is then returned untouched). None means: not repairable.

    The repair is the one of ``gateway/stages/repair.py`` in its answer profile (``lenient``): ``complete`` says the engine
    ended normally, so a number, an open string or a comma at the very end counts as complete. When the model was cut off
    (``finish_reason: length``) nothing is closed, because then the missing part is data, not syntax.
    """
    try:
        return strict_loads(text), text, ()
    except ValueError:
        pass
    fixed = repair.repair_json(text, allow_close=complete, empty_as_object=False, lenient=True)
    if fixed is None or not isinstance(fixed.value, (dict, list)):
        return None
    try:
        value = strict_loads(fixed.text)
    except ValueError:
        return None
    return value, fixed.text, tuple(_STEP_NAMES.get(step, step) for step in fixed.steps)


# --------------------------------------------------------------------------- the request side


def _no_retrieve(uri: str) -> Any:
    raise referencing.exceptions.NoSuchResource(ref=uri)


def _local_refs_only(node: Any) -> bool:
    """Every ``$ref`` of the schema points into the schema itself. A remote reference would mean a fetch."""
    if isinstance(node, Mapping):
        for key, value in node.items():
            if key in {"$ref", "$dynamicRef", "$recursiveRef"} and not (isinstance(value, str) and value.startswith("#")):
                return False
            if not _local_refs_only(value):
                return False
    elif isinstance(node, (list, tuple)):
        return all(_local_refs_only(item) for item in node)
    return True


@dataclass(frozen=True)
class JsonSpec:
    """What the request asked for."""

    kind: SpecKind
    #: schema of ``json_schema`` (None for ``json_object`` and for a schema the guard cannot use)
    schema: dict[str, Any] | None = None
    #: why a given schema is not enforced (``remote_ref``, ``invalid_schema``), None otherwise
    schema_note: str | None = None
    validator: Any = field(default=None, repr=False, compare=False)


def make_spec(kind: SpecKind, schema: Any = None) -> JsonSpec:
    """Build a spec; an unusable schema degrades to 'valid JSON' and says so in ``schema_note``."""
    if kind == "object" or not isinstance(schema, dict) or not schema:
        return JsonSpec("object" if kind == "object" else "schema")
    if not _local_refs_only(schema):
        return JsonSpec("schema", schema_note="remote_ref")
    try:
        cls = validators.validator_for(schema, default=jsonschema.Draft202012Validator)
        cls.check_schema(schema)
        validator = cls(schema, registry=referencing.Registry(retrieve=_no_retrieve))  # type: ignore[call-arg]
    except Exception:  # noqa: BLE001 - a broken schema is the client's problem; the guard falls back to plain JSON
        return JsonSpec("schema", schema_note="invalid_schema")
    return JsonSpec("schema", schema=schema, validator=validator)


def spec_from_body(body: Mapping[str, Any]) -> JsonSpec | None:
    """The JSON requirement of a chat request, or None when the guard has nothing to do.

    Not guarded: no ``response_format``, ``text``, unknown types, and ``n`` above 1 (one retry request
    cannot replace single choices).
    """
    rf = body.get("response_format")
    if not isinstance(rf, Mapping):
        return None
    n = body.get("n")
    if isinstance(n, int) and not isinstance(n, bool) and n > 1:
        return None
    kind = rf.get("type")
    if kind == "json_object":
        return make_spec("object")
    if kind == "json_schema":
        holder = rf.get("json_schema")
        schema = holder.get("schema") if isinstance(holder, Mapping) else rf.get("schema")
        return make_spec("schema", schema)
    return None


# --------------------------------------------------------------------------- verdicts


@dataclass(frozen=True)
class Violation:
    """One thing that is wrong with the document. ``path`` and ``rule`` carry no values."""

    path: str
    rule: str
    message: str = field(default="", repr=False)


@dataclass(frozen=True)
class Verdict:
    status: VerdictStatus
    #: text to hand on: the original for ``valid`` and ``invalid``, the repaired document for ``repaired``
    text: str
    steps: tuple[str, ...] = ()
    violations: tuple[Violation, ...] = ()
    #: why the text is not JSON at all (position only), None when it parsed
    parse_error: str | None = None


def _json_path(parts: Iterable[Any]) -> str:
    out = "$"
    for part in parts:
        out += f"[{part}]" if isinstance(part, int) else f".{part}"
    return out


def _describe_parse_error(text: str) -> str:
    stripped = text.strip()
    if not stripped:
        return "the reply is empty"
    try:
        strict_loads(stripped)
    except json.JSONDecodeError as exc:
        return f"{exc.msg} at line {exc.lineno} column {exc.colno}"
    except ValueError as exc:
        return str(exc)
    return "the reply is not a JSON document"


def check_text(text: str, spec: JsonSpec, *, complete: bool = True) -> Verdict:
    """Judge one reply: valid, repaired, or invalid with the reasons."""
    found = parse_or_repair(text, complete=complete)
    if found is None:
        return Verdict("invalid", text, parse_error=_describe_parse_error(text))
    value, document, steps = found
    problems: list[Violation] = []
    if spec.kind == "object" and not isinstance(value, dict):
        problems.append(Violation("$", "type", "the document must be a JSON object"))
    elif spec.validator is not None:
        errors = sorted(spec.validator.iter_errors(value), key=lambda e: (len(list(e.absolute_path)), str(e.validator)))
        for error in errors[:MAX_REPORTED_VIOLATIONS]:
            problems.append(Violation(_json_path(error.absolute_path), str(error.validator), error.message))
    if problems:
        return Verdict("invalid", text, steps=steps, violations=tuple(problems))
    if steps:
        return Verdict("repaired", document, steps=steps)
    return Verdict("valid", text)


# --------------------------------------------------------------------------- usage


def add_usage(total: dict[str, Any] | None, usage: Any) -> dict[str, Any] | None:
    """Sum two ``usage`` objects (numbers add up, nested objects are summed key by key)."""
    if not isinstance(usage, Mapping):
        return total
    if total is None:
        return json.loads(json.dumps(usage))  # a copy
    result: dict[str, Any] = dict(total)
    for key, value in usage.items():
        current = result.get(key)
        if isinstance(value, bool) or isinstance(current, bool):
            result[key] = value if current is None else current
        elif isinstance(value, (int, float)) and isinstance(current, (int, float)):
            result[key] = current + value
        elif isinstance(value, Mapping) and isinstance(current, Mapping):
            result[key] = add_usage(dict(current), value)
        elif current is None:
            result[key] = json.loads(json.dumps(value))
    return result


# --------------------------------------------------------------------------- per-request guard


def correction_note(verdict: Verdict) -> str:
    """The message that goes back to the model after an invalid reply."""
    lines = ["Your previous reply was not acceptable as the requested JSON document."]
    if verdict.parse_error is not None:
        lines.append(f"It is not valid JSON: {verdict.parse_error}.")
    for violation in verdict.violations:
        detail = violation.message[:_NOTE_ITEM_LIMIT]
        lines.append(f"At {violation.path}: {detail}")
    lines.append(
        "Reply again with only the corrected JSON document: no code fences, no comments, no text around it."
    )
    return "\n".join(lines)


class JsonGuard:
    """State of one guarded request: the spec, the attempts and the sums for ``usage`` and the annotation."""

    def __init__(self, spec: JsonSpec, body: Mapping[str, Any], *, max_retries: int, guided: bool = False) -> None:
        self.spec = spec
        self.guided = guided
        self._body = dict(body)
        self.max_retries = max_retries
        self.attempts = 1
        self.repairs = 0
        self.retries = 0
        self.usage_total: dict[str, Any] | None = None
        self.last_verdict: Verdict | None = None

    # ----- judging -----

    def evaluate(self, text: str | None, finish_reason: str | None) -> Verdict:
        """Check one reply. A reply cut off by the engine (``length``) is never completed by guesswork."""
        verdict = check_text(text or "", self.spec, complete=finish_reason != "length")
        self.last_verdict = verdict
        if verdict.status == "repaired":
            self.repairs += 1
        return verdict

    def add_usage(self, usage: Any) -> None:
        self.usage_total = add_usage(self.usage_total, usage)

    @property
    def can_retry(self) -> bool:
        return self.retries < self.max_retries

    def retry_body(self, bad_text: str, verdict: Verdict) -> bytes:
        """The next request: the original, plus the faulty turn and the correction note. Counts the retry."""
        self.retries += 1
        self.attempts += 1
        messages = list(self._body.get("messages") or [])
        if bad_text.strip():
            messages.append({"role": "assistant", "content": bad_text})
        messages.append({"role": "user", "content": correction_note(verdict)})
        body = dict(self._body)
        body["messages"] = messages
        return json.dumps(body, ensure_ascii=False).encode("utf-8")

    # ----- reporting -----

    def stats(self) -> JsonguardStats:
        return JsonguardStats(self.repairs, self.retries)

    def outcome(self) -> str:
        if self.retries:
            return "retried"
        return "repaired" if self.repairs else "valid"

    def error_body(self, request_id: str, verdict: Verdict) -> dict[str, Any]:
        """HTTP 422 body (and the payload of the stream error event). Paths and rules, no values."""
        error: dict[str, Any] = {
            "message": (
                "gateway: the model did not produce the requested JSON"
                f" (attempts: {self.attempts}, retries: {self.retries})"
            ),
            "type": "gateway_json_error",
            "code": "json_invalid",
            "request_id": request_id,
            "retryable": False,
            "details": [{"path": v.path, "rule": v.rule} for v in verdict.violations],
        }
        if verdict.parse_error is not None:
            error["details"].append({"path": "$", "rule": "json"})
        return {"error": error}


def guided_params(schema: Mapping[str, Any], style: str) -> dict[str, Any]:
    """Request parameter that hands the schema to the engine as guided decoding **[V]** (engine dependent)."""
    if style == "structured_outputs":
        return {"structured_outputs": {"json": schema}}
    return {"guided_json": schema}


def arm(
    body: bytes,
    *,
    max_retries: int,
    guided: bool = False,
    guided_style: str = "guided_json",
) -> tuple[bytes, JsonGuard | None]:
    """Decide whether the guard has work for this request body. Returns the (maybe extended) body and the guard.

    The body is parsed only if it mentions ``response_format``; fault-free traffic without it costs one
    substring search. The body stays byte for byte as it came, except when the client's policy asks for
    guided decoding and a schema is present.
    """
    if b"response_format" not in body:
        return body, None
    try:
        parsed = json.loads(body)
    except ValueError:
        return body, None
    if not isinstance(parsed, dict):
        return body, None
    spec = spec_from_body(parsed)
    if spec is None:
        return body, None
    use_guided = guided and spec.schema is not None
    if use_guided:
        extra = guided_params(spec.schema or {}, guided_style)
        if not any(key in parsed for key in extra):
            parsed.update(extra)
            body = json.dumps(parsed, ensure_ascii=False).encode("utf-8")
    return body, JsonGuard(spec, parsed, max_retries=max_retries, guided=use_guided)


# --------------------------------------------------------------------------- non-stream answer


@dataclass
class MessageView:
    """The one choice of a non-stream answer that the guard looks at."""

    payload: dict[str, Any]
    message: dict[str, Any]
    content: str | None
    finish_reason: str | None


def inspect_completion(payload: Any) -> MessageView | None:
    """The message to guard, or None when this answer is not the guard's business (tool call, refusal, other shape)."""
    if not isinstance(payload, dict):
        return None
    choices = payload.get("choices")
    if not isinstance(choices, list) or len(choices) != 1 or not isinstance(choices[0], dict):
        return None
    choice = choices[0]
    message = choice.get("message")
    if not isinstance(message, dict):
        return None
    if message.get("tool_calls") or message.get("function_call") or message.get("refusal"):
        return None
    content = message.get("content")
    if content is not None and not isinstance(content, str):
        return None
    finish = choice.get("finish_reason")
    return MessageView(payload, message, content, finish if isinstance(finish, str) else None)


# --------------------------------------------------------------------------- stream answer


def _chunk_event(chunk: Mapping[str, Any]) -> SseEvent:
    data = json.dumps(chunk, separators=(",", ":"), ensure_ascii=False).encode("utf-8")
    return SseEvent(raw=b"data: " + data + b"\n\n", data=data, event=None, comment_only=False)


@dataclass
class StreamResult:
    """What the state machine decided at the end of one attempt."""

    kind: Literal["ok", "retry", "fail"]
    verdict: Verdict
    #: events to send now (``ok``): the content chunk, the finish chunk, the usage chunk
    events: list[SseEvent] = field(default_factory=list)
    #: the faulty text (``retry``), for the correction turn
    bad_text: str = ""


class StreamGuard:
    """Chunk-level state machine for a guarded stream.

    ``feed`` takes the events of one attempt in order and returns what may go out at once: reasoning,
    role and every other delta (with ``content`` removed). Content, the finish chunk and the usage are
    kept. ``finish`` is called at ``[DONE]`` and says: send (``ok``), ask again (``retry``) or give up
    (``fail``). ``new_attempt`` resets the per-attempt state after a retry.
    """

    def __init__(self, guard: JsonGuard) -> None:
        self.guard = guard
        self.attempt = 0
        self._meta: dict[str, Any] = {}
        self._reset()

    def _reset(self) -> None:
        self._content: list[str] = []
        self._finish_chunk: dict[str, Any] | None = None
        self._finish_reason: str | None = None
        self._usage_chunk: dict[str, Any] | None = None
        self._usage: Any = None
        self._usage_in_finish = False
        self.saw_tool_calls = False
        self.upstream_error = False
        self._role: SseEvent | None = None  # the first role-only chunk, kept until something else is sent

    def new_attempt(self) -> None:
        self.attempt += 1
        role = self._role  # not yet sent if the first attempt failed before anything went out
        self._reset()
        self._role = role

    @property
    def buffered_text(self) -> str:
        return "".join(self._content)

    # ----- one event in -----

    def feed(self, event: SseEvent) -> list[SseEvent]:
        out = self._feed(event)
        if out and self._role is not None:
            out.insert(0, self._role)  # the role chunk goes first, as soon as anything goes out
            self._role = None
        return out

    def _feed(self, event: SseEvent) -> list[SseEvent]:
        if event.is_done:
            return []
        if event.comment_only or event.data is None:
            return [event]
        try:
            chunk = json.loads(event.data)
        except ValueError:
            return [event]
        if not isinstance(chunk, dict):
            return [event]
        if "error" in chunk:
            self.upstream_error = True
            return [event]
        for key in ("id", "object", "created", "model", "system_fingerprint"):
            if key in chunk and key not in self._meta:
                self._meta[key] = chunk[key]
        choices = chunk.get("choices")
        usage = chunk.get("usage")
        if isinstance(usage, dict):
            self._usage = usage
        if not isinstance(choices, list) or not choices:
            if isinstance(usage, dict):  # a pure usage chunk
                self._usage_chunk = {k: v for k, v in chunk.items() if k != "usage"}
                return []
            return [event]
        choice = choices[0]
        if not isinstance(choice, dict):
            return [event]
        delta = choice.get("delta")
        delta = dict(delta) if isinstance(delta, dict) else {}
        modified = False
        content = delta.get("content")
        if isinstance(content, str) and "content" in delta:
            if content:
                self._content.append(content)
            del delta["content"]
            modified = True
        if delta.get("tool_calls"):
            self.saw_tool_calls = True
        finish = choice.get("finish_reason")
        if finish:
            self._finish_reason = finish
            held = {k: v for k, v in chunk.items() if k != "usage"}
            held["choices"] = [{**choice, "delta": delta}, *choices[1:]]
            if isinstance(usage, dict):
                self._usage_in_finish = True
            self._finish_chunk = held
            return []
        role_only = bool(delta) and set(delta) <= {"role"}
        if role_only:
            if self.attempt > 0:
                return []  # the client got the role from the first attempt
            if self._role is None and not self._content:
                # Nothing but the role: keep it back too, so that an answer that ends up invalid can still be a plain 422.
                self._role = _chunk_event(self._with_delta(chunk, choice, choices, delta)) if modified else event
                return []
        if not modified:
            return [event]
        if not delta and not choice.get("logprobs"):
            return []  # nothing left of this chunk
        return [_chunk_event(self._with_delta(chunk, choice, choices, delta))]

    @staticmethod
    def _with_delta(chunk: dict[str, Any], choice: dict[str, Any], choices: list[Any], delta: dict[str, Any]) -> dict[str, Any]:
        out = dict(chunk)
        out["choices"] = [{**choice, "delta": delta}, *choices[1:]]
        return out

    # ----- end of an attempt -----

    def finish(self) -> StreamResult:
        guard = self.guard
        guard.add_usage(self._usage)
        text = self.buffered_text
        if self.saw_tool_calls:
            verdict = Verdict("valid", text)  # a tool call is not the guard's business
        else:
            verdict = guard.evaluate(text, self._finish_reason)
        if verdict.status == "invalid":
            if guard.can_retry:
                return StreamResult("retry", verdict, bad_text=text)
            return StreamResult("fail", verdict)
        return StreamResult("ok", verdict, events=self._deliver(verdict.text))

    def _deliver(self, text: str) -> list[SseEvent]:
        events: list[SseEvent] = []
        if self._role is not None:
            events.append(self._role)
            self._role = None
        meta = dict(self._meta)
        meta.setdefault("object", "chat.completion.chunk")
        if text:
            events.append(
                _chunk_event(
                    {**meta, "choices": [{"index": 0, "delta": {"content": text}, "finish_reason": None}]}
                )
            )
        total = self.guard.usage_total
        if self._finish_chunk is not None:
            held = dict(self._finish_chunk)
            if self._usage_in_finish and total is not None:
                held["usage"] = total
            events.append(_chunk_event(held))
        if self._usage_chunk is not None and total is not None:
            events.append(_chunk_event({**self._usage_chunk, "usage": total}))
        return events
