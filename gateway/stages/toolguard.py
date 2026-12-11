"""Tool guard (AP-05, DESIGN.md K5 and T3): validate, repair, retry and reject tool calls.

Model template of the checks and of the error texts: ``guard_errors`` and the arm ``guard`` of
``tool_loop_eval.py`` (retry 2 of the model-ablation plan). This module is the pure part: no I/O,
no HTTP, no clock. The transport glue (stream and body handling, the retry upstream calls) is
``gateway.transport.guardrelay``.

What a call is checked for (in this order, one verdict per call):

1. the tool is offered in the request's ``tools``;
2. the arguments are valid JSON and a JSON object;
3. all required arguments are present;
4. types and enums follow the tool's JSON schema (``type``, ``enum``, ``items``, nested
   ``properties``, ``additionalProperties: false``; ``$ref`` into the same document, ``anyOf``,
   ``oneOf`` and ``allOf`` are followed; unknown keywords are ignored, so the guard never rejects
   what it does not understand).

Modes per client (``ClientPolicy.toolguard.mode``):

====================  =====================================================================
``off``               the guard does not run (equivalent to the stage switched off)
``repair``            deterministic repair only (``repair.py`` plus lossless coercions)
``retry``             no repair; a bad call goes back to the model with a tool error message
``reject``            no repair, no retry; a bad call is answered with 422 / an error event
``repair+retry``      default: repair first, retry what stays invalid
====================  =====================================================================

A retry appends the faulty assistant turn and one tool message per call to the conversation and
asks the model again (at most ``max_retries`` times, default 2; that is a limit on attempts, not on
tokens). Retry notes live in tool messages of the *upstream request*; they never go into
``content`` of the answer. After the last retry an invalid call ends in 422 (``gateway_tool_call_invalid``)
or, in a stream that has already started, in an error event of the same type.

A repair never guesses (see ``repair.py``). Coercions are limited to lossless ones: a numeric string
where the schema says number or integer, ``"true"``/``"false"`` for booleans, a number where the
schema says string, the case of an enum value (when exactly one member matches), a ``null`` for an
optional argument (the key is dropped), and the case or decoration of a tool name when exactly one
offered tool matches.
"""

from __future__ import annotations

import json
import re
from collections.abc import Iterable, Mapping
from dataclasses import dataclass, field
from typing import Any, Final, Literal

from gateway.stages.repair import parse_strict, repair_json

# --------------------------------------------------------------------------- vocabulary

MODES: Final = ("off", "repair", "retry", "reject", "repair+retry")
DEFAULT_MODE: Final = "repair+retry"
DEFAULT_MAX_RETRIES: Final = 2

ERROR_TYPE: Final = "gateway_tool_call_invalid"
ERROR_CODE: Final = "tool_call_invalid"

K_UNKNOWN: Final = "unknown_tool"
K_JSON: Final = "bad_json"
K_NOT_OBJECT: Final = "not_object"
K_MISSING: Final = "missing_arg"
K_TYPE: Final = "wrong_type"
K_ENUM: Final = "bad_enum"
K_EXTRA: Final = "extra_arg"

STEP_NAME: Final = "tool-name"
STEP_ARGS_OBJECT: Final = "args-object-to-string"
STEP_COERCE: Final = "coerce-type"
STEP_ENUM: Final = "enum-case"
STEP_DROP_NULL: Final = "drop-null-optional"

#: tool message for a call that was fine itself but belongs to a step with a faulty call
SIBLING_NOTE: Final = (
    "Hinweis: Dieser Aufruf wurde nicht ausgeführt, weil ein anderer Aufruf desselben Schritts "
    "fehlerhaft war. Sende alle Aufrufe dieses Schritts erneut, den fehlerhaften korrigiert."
)

_MAX_REF_DEPTH: Final = 16
_MAX_SCHEMA_DEPTH: Final = 32
_NUMBER_TEXT: Final = re.compile(r"-?(?:0|[1-9][0-9]*)(?:\.[0-9]+)?(?:[eE][+-]?[0-9]+)?")
_INTEGER_TEXT: Final = re.compile(r"-?(?:0|[1-9][0-9]*)")
_NAME_PREFIXES: Final = ("functions.", "functions/", "tools.", "tool.")


# --------------------------------------------------------------------------- tools of a request


@dataclass(frozen=True)
class ToolIndex:
    """The function tools a request offers: name to parameter schema (None when the tool has none)."""

    schemas: Mapping[str, dict[str, Any] | None]

    @property
    def names(self) -> tuple[str, ...]:
        return tuple(self.schemas)

    @classmethod
    def from_tools(cls, tools: Any) -> ToolIndex | None:
        """Index of ``tools`` (chat completions format), or None when no function tool is offered."""
        if not isinstance(tools, list):
            return None
        schemas: dict[str, dict[str, Any] | None] = {}
        for tool in tools:
            if not isinstance(tool, dict):
                continue
            function = tool.get("function")
            if tool.get("type", "function") != "function" or not isinstance(function, dict):
                continue
            name = function.get("name")
            if not isinstance(name, str) or not name:
                continue
            params = function.get("parameters")
            schemas[name] = params if isinstance(params, dict) else None
        return cls(schemas) if schemas else None


# --------------------------------------------------------------------------- schema check


@dataclass(frozen=True)
class Problem:
    kind: str
    path: str
    detail: str = ""
    names: tuple[str, ...] = ()


def _json_type(value: Any) -> str:
    if value is None:
        return "null"
    if isinstance(value, bool):
        return "boolean"
    if isinstance(value, int):
        return "integer"
    if isinstance(value, float):
        return "number"
    if isinstance(value, str):
        return "string"
    if isinstance(value, list):
        return "array"
    return "object"


def _is_type(value: Any, expected: str) -> bool:
    actual = _json_type(value)
    if expected == "number":
        return actual in {"integer", "number"}
    if expected == "integer":
        return actual == "integer" or (actual == "number" and float(value).is_integer())
    return actual == expected


def _declared_types(schema: Mapping[str, Any]) -> list[str] | None:
    declared = schema.get("type")
    if isinstance(declared, str):
        return [declared]
    if isinstance(declared, list) and all(isinstance(t, str) for t in declared):
        return list(declared)
    if "properties" in schema or "required" in schema:
        return ["object"]
    return None


def _resolve_ref(root: Mapping[str, Any], ref: str) -> dict[str, Any] | None:
    if not ref.startswith("#"):
        return None
    node: Any = root
    for part in [p for p in ref[1:].split("/") if p]:
        part = part.replace("~1", "/").replace("~0", "~")
        if isinstance(node, dict) and part in node:
            node = node[part]
        else:
            return None
    return node if isinstance(node, dict) else None


def _coerce(value: Any, expected: list[str]) -> tuple[bool, Any]:
    """A lossless conversion of ``value`` to one of the ``expected`` types, if there is one."""
    if isinstance(value, str):
        text = value.strip()
        if "integer" in expected and _INTEGER_TEXT.fullmatch(text):
            return True, int(text)
        if ("number" in expected or "integer" in expected) and _NUMBER_TEXT.fullmatch(text):
            number = float(text)
            if "integer" in expected and "number" not in expected:
                return (True, int(number)) if number.is_integer() else (False, value)
            return True, number
        if "boolean" in expected and text.lower() in {"true", "false"}:
            return True, text.lower() == "true"
    elif isinstance(value, (int, float)) and not isinstance(value, bool) and "string" in expected:
        return True, json.dumps(value)
    return False, value


def _check(
    value: Any, schema: Any, root: Mapping[str, Any], path: str, repair: bool, steps: list[str], depth: int
) -> tuple[Any, list[Problem]]:
    if not isinstance(schema, dict) or depth > _MAX_SCHEMA_DEPTH:
        return value, []
    ref_depth = 0
    while "$ref" in schema and isinstance(schema["$ref"], str) and ref_depth < _MAX_REF_DEPTH:
        target = _resolve_ref(root, schema["$ref"])
        if target is None:
            return value, []  # a reference the guard cannot follow: no constraint
        schema = target
        ref_depth += 1

    problems: list[Problem] = []
    for key in ("anyOf", "oneOf"):
        branches = schema.get(key)
        if isinstance(branches, list) and branches:
            return _check_branches(value, branches, root, path, repair, steps, depth)
    all_of = schema.get("allOf")
    if isinstance(all_of, list):
        for branch in all_of:
            value, found = _check(value, branch, root, path, repair, steps, depth + 1)
            problems.extend(found)

    expected = _declared_types(schema)
    if expected is not None and not any(_is_type(value, t) for t in expected):
        coerced = False
        if repair:
            coerced, new_value = _coerce(value, expected)
            if coerced:
                value = new_value
                steps.append(STEP_COERCE)
        if not coerced:
            problems.append(Problem(K_TYPE, path, f"{'|'.join(expected)}|{_json_type(value)}"))
            return value, problems

    enum = schema.get("enum")
    if isinstance(enum, list) and enum and not any(_same(value, member) for member in enum):
        fixed = False
        if repair and isinstance(value, str):
            matches = [m for m in enum if isinstance(m, str) and m.lower() == value.strip().lower()]
            if len(matches) == 1:
                value = matches[0]
                steps.append(STEP_ENUM)
                fixed = True
        if not fixed:
            problems.append(Problem(K_ENUM, path, json.dumps(enum[:12], ensure_ascii=False)))

    if isinstance(value, dict):
        value, found = _check_object(value, schema, root, path, repair, steps, depth)
        problems.extend(found)
    elif isinstance(value, list):
        items = schema.get("items")
        if isinstance(items, dict):
            rebuilt = []
            for i, element in enumerate(value):
                element, found = _check(element, items, root, f"{path}[{i}]", repair, steps, depth + 1)
                rebuilt.append(element)
                problems.extend(found)
            value = rebuilt
    return value, problems


def _same(value: Any, member: Any) -> bool:
    """JSON equality: ``true`` is not ``1``."""
    if isinstance(value, bool) or isinstance(member, bool):
        return value is member
    return bool(value == member)


def _check_branches(
    value: Any, branches: list[Any], root: Mapping[str, Any], path: str, repair: bool, steps: list[str], depth: int
) -> tuple[Any, list[Problem]]:
    for attempt_repair in (False, True) if repair else (False,):
        for branch in branches:
            trial_steps: list[str] = []
            result, found = _check(value, branch, root, path, attempt_repair, trial_steps, depth + 1)
            if not found:
                steps.extend(trial_steps)
                return result, []
    return value, [Problem(K_TYPE, path, "keine der erlaubten Varianten")]


def _check_object(
    value: dict[str, Any], schema: Mapping[str, Any], root: Mapping[str, Any], path: str, repair: bool,
    steps: list[str], depth: int,
) -> tuple[dict[str, Any], list[Problem]]:
    problems: list[Problem] = []
    properties = schema.get("properties") if isinstance(schema.get("properties"), dict) else {}
    required = [r for r in schema.get("required", []) if isinstance(r, str)] if isinstance(schema.get("required"), list) else []
    result: dict[str, Any] = {}
    for key, item in value.items():
        child = properties.get(key)
        if isinstance(child, dict):
            if item is None and repair and key not in required and not _allows_null(child, root):
                steps.append(STEP_DROP_NULL)
                continue
            item, found = _check(item, child, root, f"{path}.{key}" if path else key, repair, steps, depth + 1)
            problems.extend(found)
        result[key] = item
    missing = tuple((f"{path}.{k}" if path else k) for k in required if k not in result)
    if missing:
        problems.insert(0, Problem(K_MISSING, path, names=missing))
    if schema.get("additionalProperties") is False:
        extra = tuple(k for k in result if k not in properties)
        if extra:
            problems.append(Problem(K_EXTRA, path, names=extra))
    return result, problems


def _allows_null(schema: Mapping[str, Any], root: Mapping[str, Any]) -> bool:
    if "$ref" in schema and isinstance(schema["$ref"], str):
        target = _resolve_ref(root, schema["$ref"])
        if target is not None:
            return _allows_null(target, root)
    declared = _declared_types(schema)
    if declared is not None and "null" in declared:
        return True
    for key in ("anyOf", "oneOf"):
        branches = schema.get(key)
        if isinstance(branches, list) and any(isinstance(b, dict) and _allows_null(b, root) for b in branches):
            return True
    enum = schema.get("enum")
    return isinstance(enum, list) and None in enum


def check_arguments(
    schema: dict[str, Any] | None, value: Any, *, repair: bool
) -> tuple[Any, list[Problem], list[str]]:
    """Check ``value`` against the tool's parameter schema. Returns the (possibly coerced) value, problems, repair steps."""
    steps: list[str] = []
    if not isinstance(value, dict):
        return value, [Problem(K_NOT_OBJECT, "")], steps
    if schema is None:
        return value, [], steps
    result, problems = _check(value, schema, schema, "", repair, steps, 0)
    return result, problems, steps


# --------------------------------------------------------------------------- one call


@dataclass(frozen=True)
class ToolCall:
    """A tool call as the model made it (``arguments`` is the text as received)."""

    index: int
    id: str
    name: str
    arguments: str
    #: extra members of the call object (``type`` and friends), kept when the call is rewritten
    extra: Mapping[str, Any] = field(default_factory=dict)
    #: the engine sent ``arguments`` as a JSON object instead of a string (the text above is its dump)
    from_object: bool = False

    @property
    def call_id(self) -> str:
        return self.id or f"call_gw_{self.index}"


@dataclass(frozen=True)
class CallVerdict:
    call: ToolCall
    #: the call after repair (None when it needed none or when it stays invalid)
    fixed: ToolCall | None
    #: message for the model; None when the call is valid (possibly after repair)
    error: str | None
    kinds: tuple[str, ...] = ()
    steps: tuple[str, ...] = ()

    @property
    def valid(self) -> bool:
        return self.error is None

    @property
    def delivered(self) -> ToolCall:
        return self.fixed if self.fixed is not None else self.call


def _normalise_name(name: str, offered: Iterable[str]) -> str | None:
    """The offered tool name that ``name`` clearly means, or None."""
    candidate = name.strip().strip("`'\"").strip()
    for prefix in _NAME_PREFIXES:
        if candidate.startswith(prefix):
            candidate = candidate[len(prefix) :]
            break
    candidate = candidate.removesuffix("()").strip()
    names = list(offered)
    if candidate in names:
        return candidate
    folded = [n for n in names if n.lower() == candidate.lower()]
    return folded[0] if len(folded) == 1 else None


def _problem_text(problem: Problem, tool: str) -> str:
    if problem.kind == K_MISSING:
        return f"Fehler: Pflichtargument(e) fehlen für `{tool}`: {', '.join(problem.names)}."
    if problem.kind == K_TYPE:
        *expected, got = problem.detail.split("|")
        wanted = " oder ".join(expected) if expected else problem.detail
        where = f"Argument `{problem.path}`" if problem.path else "Argumente"
        return f"Fehler: {where} für `{tool}` hat den falschen Typ (erwartet: {wanted}, erhalten: {got})."
    if problem.kind == K_ENUM:
        return f"Fehler: Argument `{problem.path}` für `{tool}` muss einer der Werte {problem.detail} sein."
    if problem.kind == K_EXTRA:
        return f"Fehler: Unbekannte(s) Argument(e) für `{tool}`: {', '.join(problem.names)}."
    return f"Fehler: Argumente für `{tool}` sind ungültig."


def check_call(call: ToolCall, index: ToolIndex, *, repair: bool, allow_close: bool = True) -> CallVerdict:
    """Verdict for one call. ``repair`` allows the repairs listed in the module docstring."""
    steps: list[str] = []
    name = call.name
    if name not in index.schemas:
        fixed_name = _normalise_name(name, index.names) if repair else None
        if fixed_name is None:
            text = (
                f"Fehler: Werkzeug `{name}` existiert nicht. Verfügbar sind: {', '.join(index.names)}. "
                "Antworte ohne dieses Werkzeug oder nutze eines der verfügbaren."
            )
            return CallVerdict(call, None, text, (K_UNKNOWN,))
        name = fixed_name
        steps.append(STEP_NAME)

    raw = call.arguments
    if repair:
        fixed_json = repair_json(raw, allow_close=allow_close)
        if fixed_json is None:
            return CallVerdict(call, None, "Fehler: Argumente sind kein gültiges JSON.", (K_JSON,))
        value, text = fixed_json.value, fixed_json.text
        steps.extend(fixed_json.steps)
    else:
        ok, value = parse_strict(raw)
        if not ok:
            return CallVerdict(call, None, "Fehler: Argumente sind kein gültiges JSON.", (K_JSON,))
        text = raw
    if not isinstance(value, dict):
        return CallVerdict(call, None, "Fehler: Argumente müssen ein JSON-Objekt sein.", (K_NOT_OBJECT,))

    value, problems, schema_steps = check_arguments(index.schemas[name], value, repair=repair)
    if problems:
        messages = " ".join(_problem_text(p, name) for p in problems)
        kinds = tuple(dict.fromkeys(p.kind for p in problems))
        return CallVerdict(call, None, messages, kinds)
    if schema_steps:
        text = json.dumps(value, ensure_ascii=False)
        steps.extend(schema_steps)
    if call.from_object and repair:
        steps.append(STEP_ARGS_OBJECT)
    if steps:
        fixed = ToolCall(call.index, call.id, name, text, call.extra)
        return CallVerdict(call, fixed, None, (), tuple(dict.fromkeys(steps)))
    return CallVerdict(call, None, None)


# --------------------------------------------------------------------------- what the model said


class StreamedCalls:
    """Assembles the tool calls of one answer from stream deltas."""

    def __init__(self) -> None:
        self._slots: dict[int, dict[str, Any]] = {}
        self._last = -1

    def __bool__(self) -> bool:
        return bool(self._slots)

    def feed(self, entries: Any) -> None:
        if not isinstance(entries, list):
            return
        for entry in entries:
            if not isinstance(entry, dict):
                continue
            index = entry.get("index")
            function = entry.get("function") if isinstance(entry.get("function"), dict) else {}
            if not isinstance(index, int):
                index = len(self._slots) if (entry.get("id") or not self._slots) else self._last
            self._last = index
            slot = self._slots.setdefault(index, {"id": "", "name": "", "arguments": "", "extra": {}})
            if isinstance(entry.get("id"), str) and entry["id"]:
                slot["id"] = entry["id"]
            for key, val in entry.items():
                if key not in {"index", "id", "function"}:
                    slot["extra"][key] = val
            name = function.get("name")
            if isinstance(name, str) and name and name != slot["name"]:
                slot["name"] += name
            arguments = function.get("arguments")
            if isinstance(arguments, str):
                slot["arguments"] += arguments
            elif isinstance(arguments, (dict, list)):
                slot["arguments"] += json.dumps(arguments, ensure_ascii=False)

    def calls(self) -> list[ToolCall]:
        return [
            ToolCall(position, slot["id"], slot["name"], slot["arguments"], dict(slot["extra"]))
            for position, (_, slot) in enumerate(sorted(self._slots.items()))
        ]


def calls_from_message(message: Any) -> list[ToolCall]:
    """Tool calls of a non-streamed assistant message."""
    raw = message.get("tool_calls") if isinstance(message, dict) else None
    if not isinstance(raw, list):
        return []
    calls: list[ToolCall] = []
    for position, entry in enumerate(raw):
        if not isinstance(entry, dict):
            continue
        function = entry.get("function") if isinstance(entry.get("function"), dict) else {}
        arguments = function.get("arguments")
        from_object = isinstance(arguments, (dict, list))
        if from_object:
            arguments = json.dumps(arguments, ensure_ascii=False)
        calls.append(
            ToolCall(
                position,
                entry.get("id") if isinstance(entry.get("id"), str) else "",
                function.get("name") if isinstance(function.get("name"), str) else "",
                arguments if isinstance(arguments, str) else "",
                {k: v for k, v in entry.items() if k not in {"id", "function"}},
                from_object,
            )
        )
    return calls


def call_to_json(call: ToolCall, *, stream_index: bool = False) -> dict[str, Any]:
    """The call as an object of ``tool_calls`` (``index`` is added for stream deltas)."""
    entry: dict[str, Any] = {}
    if stream_index:
        entry["index"] = call.index
    entry["id"] = call.call_id
    entry.update({k: v for k, v in call.extra.items() if k not in {"index", "id", "function"}})
    entry.setdefault("type", "function")
    entry["function"] = {"name": call.name, "arguments": call.arguments}
    return entry


# --------------------------------------------------------------------------- decisions and the session

DecisionKind = Literal["pass", "repair", "retry", "reject"]


@dataclass(frozen=True)
class Decision:
    kind: DecisionKind
    #: the calls to deliver (``pass``, ``repair``); the faulty calls (``retry``, ``reject``)
    calls: tuple[ToolCall, ...] = ()
    #: number of calls that were repaired in a delivered answer
    repaired: int = 0
    kinds: tuple[str, ...] = ()
    steps: tuple[str, ...] = ()
    #: upstream request body for the next attempt (``retry``)
    request: bytes = b""
    #: text for the client (``reject``)
    message: str = ""


@dataclass
class ToolGuardPlan:
    """What the guard knows about one request. The request body is parsed lazily, at the first tool call.

    Requests without tool calls in the answer never pay for the parse, so error-free traffic costs
    nothing beyond a substring test per stream chunk.
    """

    body_bytes: bytes
    mode: str = DEFAULT_MODE
    max_retries: int = DEFAULT_MAX_RETRIES
    _parsed: bool = field(default=False, init=False, repr=False)
    _body: dict[str, Any] | None = field(default=None, init=False, repr=False)
    _index: ToolIndex | None = field(default=None, init=False, repr=False)

    @property
    def repair_on(self) -> bool:
        return self.mode in {"repair", "repair+retry"}

    @property
    def retry_on(self) -> bool:
        return self.mode in {"retry", "repair+retry"} and self.max_retries > 0

    def _parse(self) -> None:
        if self._parsed:
            return
        self._parsed = True
        ok, body = parse_strict(self.body_bytes.decode("utf-8", "replace"))
        if not ok or not isinstance(body, dict):
            return
        index = ToolIndex.from_tools(body.get("tools"))
        n = body.get("n")
        if index is None or (isinstance(n, int) and not isinstance(n, bool) and n > 1):
            return  # nothing offered, or several choices: the guard stays out of it
        self._body, self._index = body, index

    @property
    def active(self) -> bool:
        """Is there anything to check? (False when the request offers no function tool or asks for n > 1.)"""
        self._parse()
        return self._index is not None

    @property
    def index(self) -> ToolIndex:
        self._parse()
        assert self._index is not None
        return self._index

    @property
    def body(self) -> dict[str, Any]:
        self._parse()
        assert self._body is not None
        return self._body

    def session(self) -> GuardSession:
        return GuardSession(self)


def plan_for(resolution: Any, body: bytes) -> ToolGuardPlan | None:
    """A plan for this request, or None when the guard is off (stage off, bypass, raw model, mode ``off``)."""
    if resolution.bypass or not resolution.stages.toolguard:
        return None
    config = resolution.policy.toolguard
    if config.mode == "off":
        return None
    if b'"tools"' not in body:
        return None
    return ToolGuardPlan(body, config.mode, config.max_retries)


def sum_usage(total: dict[str, Any], usage: Any) -> dict[str, Any]:
    """Add the numbers of ``usage`` (recursively, nested detail objects included) to ``total``."""
    if not isinstance(usage, dict):
        return total
    for key, value in usage.items():
        if isinstance(value, bool):
            total[key] = value
        elif isinstance(value, (int, float)):
            current = total.get(key)
            total[key] = (current if isinstance(current, (int, float)) else 0) + value
        elif isinstance(value, dict):
            current = total.get(key)
            total[key] = sum_usage(current if isinstance(current, dict) else {}, value)
        elif value is not None:
            total[key] = value
    return total


class GuardSession:
    """State of one request across its attempts."""

    def __init__(self, plan: ToolGuardPlan) -> None:
        self.plan = plan
        self.attempts = 1
        self.retries = 0
        #: calls repaired in the answer that was finally delivered
        self.repairs = 0
        self.usage: dict[str, Any] = {}
        self._history: list[dict[str, Any]] = []

    def add_usage(self, usage: Any) -> None:
        sum_usage(self.usage, usage)

    def decide(self, calls: list[ToolCall], *, finish_reason: str | None, content: str | None) -> Decision:
        if not calls:
            return Decision("pass")
        plan = self.plan
        # an answer that the engine cut off (finish_reason length) is never closed up
        allow_close = finish_reason != "length"
        verdicts = [check_call(c, plan.index, repair=plan.repair_on, allow_close=allow_close) for c in calls]
        if all(v.valid for v in verdicts):
            repaired = sum(1 for v in verdicts if v.fixed is not None)
            if not repaired:
                return Decision("pass", tuple(calls))
            steps = tuple(dict.fromkeys(s for v in verdicts for s in v.steps))
            self.repairs = repaired
            return Decision("repair", tuple(v.delivered for v in verdicts), repaired, steps=steps)

        kinds = tuple(dict.fromkeys(k for v in verdicts for k in v.kinds))
        if plan.retry_on and self.retries < plan.max_retries:
            self.retries += 1
            self.attempts += 1
            self._history.append(self._assistant_turn(calls, content))
            self._history.extend(self._tool_messages(calls, verdicts))
            return Decision("retry", tuple(calls), kinds=kinds, request=self._retry_body())
        return Decision("reject", tuple(calls), kinds=kinds, message=self._reject_message(kinds))

    # --- retry request

    def _assistant_turn(self, calls: list[ToolCall], content: str | None) -> dict[str, Any]:
        entries = []
        for call in calls:
            arguments = call.arguments
            ok, value = parse_strict(arguments)
            if not ok or not isinstance(value, dict):
                fixed = repair_json(arguments, allow_close=False) if arguments.strip() else None
                value = fixed.value if fixed is not None and isinstance(fixed.value, dict) else {}
                arguments = json.dumps(value, ensure_ascii=False)
            entry = call_to_json(ToolCall(call.index, call.id, call.name, arguments, call.extra))
            entries.append(entry)
        return {"role": "assistant", "content": content or "", "tool_calls": entries}

    def _tool_messages(self, calls: list[ToolCall], verdicts: list[CallVerdict]) -> list[dict[str, Any]]:
        return [
            {
                "role": "tool",
                "tool_call_id": call.call_id,
                "name": call.name,
                "content": verdict.error or SIBLING_NOTE,
            }
            for call, verdict in zip(calls, verdicts, strict=True)
        ]

    def _retry_body(self) -> bytes:
        body = dict(self.plan.body)
        body["messages"] = [*list(self.plan.body.get("messages") or []), *self._history]
        return json.dumps(body, ensure_ascii=False).encode("utf-8")

    def _reject_message(self, kinds: tuple[str, ...]) -> str:
        used = f"{self.retries} retr{'y' if self.retries == 1 else 'ies'}"
        return (
            f"gateway: the model produced an invalid tool call ({', '.join(kinds)}) "
            f"and it stayed invalid after {used} (mode {self.plan.mode})"
        )

    # --- delivered answer

    def usage_for_client(self) -> dict[str, Any] | None:
        """Usage summed over all attempts, or None when no attempt reported any."""
        return self.usage or None


# --------------------------------------------------------------------------- stream chunks


@dataclass(frozen=True)
class ChunkInfo:
    obj: dict[str, Any]
    tool_calls: list[Any] | None
    content: str | None
    finish_reason: str | None
    usage: Any
    role_only: bool


def inspect_chunk(data: bytes) -> ChunkInfo | None:
    """Parse one stream chunk (the first choice only); None when it is not a JSON object."""
    ok, obj = parse_strict(data.decode("utf-8", "replace"))
    if not ok or not isinstance(obj, dict):
        return None
    choices = obj.get("choices")
    choice = choices[0] if isinstance(choices, list) and choices and isinstance(choices[0], dict) else {}
    delta = choice.get("delta") if isinstance(choice.get("delta"), dict) else {}
    calls = delta.get("tool_calls") if isinstance(delta.get("tool_calls"), list) else None
    content = delta.get("content") if isinstance(delta.get("content"), str) else None
    finish = choice.get("finish_reason") if isinstance(choice.get("finish_reason"), str) else None
    others = {k for k in delta if k not in {"role", "content"}}
    role_only = "role" in delta and not content and not others and finish is None and obj.get("usage") in (None, {})
    return ChunkInfo(obj, calls, content, finish, obj.get("usage"), role_only)


def _delta_of(obj: dict[str, Any]) -> dict[str, Any]:
    choices = obj.get("choices")
    if isinstance(choices, list) and choices and isinstance(choices[0], dict):
        delta = choices[0].get("delta")
        if isinstance(delta, dict):
            return delta
    return {}


def _event(obj: dict[str, Any]) -> bytes:
    return b"data: " + json.dumps(obj, ensure_ascii=False).encode("utf-8") + b"\n\n"


def strip_tool_calls(obj: dict[str, Any]) -> dict[str, Any] | None:
    """The chunk without its tool-call delta; None when nothing of the chunk is left."""
    clone = json.loads(json.dumps(obj))
    choices = clone.get("choices")
    if isinstance(choices, list) and choices and isinstance(choices[0], dict):
        delta = choices[0].get("delta")
        if isinstance(delta, dict):
            delta.pop("tool_calls", None)
            keep = {k: v for k, v in delta.items() if k != "role" and v not in (None, "")}
            if not keep and choices[0].get("finish_reason") is None and not clone.get("usage"):
                return None
    elif not clone.get("usage"):
        return None
    return clone


def repaired_stream_events(chunks: list[ChunkInfo], calls: Iterable[ToolCall], usage: dict[str, Any] | None) -> list[bytes]:
    """Events for an answer whose tool calls were repaired: one complete tool-call chunk, then what was left of the held chunks."""
    template = chunks[0].obj
    base = {k: template[k] for k in ("id", "object", "created", "model", "system_fingerprint") if k in template}
    delta: dict[str, Any] = {}
    if any(_delta_of(c.obj).get("role") for c in chunks):
        delta["role"] = "assistant"
    delta["tool_calls"] = [call_to_json(c, stream_index=True) for c in calls]
    events = [_event({**base, "choices": [{"index": 0, "delta": delta, "finish_reason": None}]})]
    for chunk in chunks:
        rest = strip_tool_calls(chunk.obj)
        if rest is None:
            continue
        if usage is not None and rest.get("usage"):
            rest["usage"] = usage
        events.append(_event(rest))
    return events


def with_usage(data: bytes, usage: dict[str, Any]) -> bytes | None:
    """The chunk with ``usage`` replaced by the sum over all attempts; None when it has no usage."""
    info = inspect_chunk(data)
    if info is None or not info.usage:
        return None
    info.obj["usage"] = usage
    return _event(info.obj)
