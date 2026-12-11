"""Deterministic JSON repair (AP-05; reused by the JSON guard, AP-06).

Models that call tools or answer under ``response_format`` break JSON in a small number of
recurring ways: a code fence around the object, prose before or after it, single quotes, Python
literals, unquoted keys, trailing commas, comments, raw line breaks inside strings, a document
that was encoded twice, a closing bracket that is missing. This module repairs exactly these,
with a hand-written lenient parser: no regular-expression patching, no guessing, no model call.
The same input always gives the same output.

Rules that keep a repair honest:

* A repair never invents content. Everything it drops is syntax (quotes, commas, comments,
  fence lines, prose around the document); everything it adds is a closing bracket.
* **Closing brackets are added only after a complete value** (``{"a": 1`` becomes ``{"a": 1}``),
  and only if the caller says the text was not cut off (``allow_close``). A string that is not
  terminated, a key without a value and a number at the very end can all be the stump of a longer
  value, so they are never closed. The tool guard passes ``allow_close=False`` when the engine
  reported ``finish_reason: length``.
* Two documents in one text, or prose that itself contains a bracket after the document, make the
  text ambiguous: not repairable.
* Ambiguity is a failure, never a guess. ``repair_json`` returns ``None`` for what it cannot fix.

The step names in ``Repaired.steps`` are stable; the gateway logs them (names only, never content).

Two profiles share this one rule set (AP-05 and AP-06 had written their own repairs, which the merge replaced by this
module). The default profile is for **tool arguments**: whatever could be the stump of a longer value (a number, an open
string or a comma at the very end) is never completed, because a cut-off argument that happens to parse is a wrong call
with side effects. ``lenient=True`` is for **answers under** ``response_format`` (JSON guard): the caller states that the
engine ended normally (``allow_close``), so a number, an open string or a comma at the very end counts as complete, and a
backslash that starts no JSON escape (``"\\d+"``) stays a backslash. A schema check follows in that case anyway.
"""

from __future__ import annotations

import json
import math
import re
from dataclasses import dataclass
from typing import Any, Final

#: Hard bound on the nesting depth of the parser, so that hostile input cannot exhaust the stack.
MAX_DEPTH: Final = 64

STEP_EMPTY: Final = "empty-to-object"
STEP_UNWRAP: Final = "unwrap-string"
STEP_FENCE: Final = "strip-fence"
STEP_EXTRACT: Final = "extract-document"
STEP_QUOTES: Final = "single-quotes"
STEP_KEYS: Final = "unquoted-keys"
STEP_COMMA: Final = "trailing-comma"
STEP_LITERALS: Final = "python-literals"
STEP_COMMENTS: Final = "strip-comments"
STEP_NEWLINES: Final = "escape-control-chars"
STEP_CLOSE: Final = "close-brackets"
STEP_BOM: Final = "strip-bom"
STEP_WHITESPACE: Final = "strip-whitespace"
STEP_UNTERMINATED: Final = "close-string"
STEP_ESCAPES: Final = "invalid-escapes"


@dataclass(frozen=True)
class Repaired:
    """A repaired document. ``changed`` is False when the text was valid as it came."""

    value: Any
    text: str
    steps: tuple[str, ...]

    @property
    def changed(self) -> bool:
        return bool(self.steps)


class _Unrepairable(Exception):
    """Internal: the text cannot be repaired without guessing."""


_FENCE_OPEN: Final = re.compile(r"^\s*```[A-Za-z0-9_+-]*[ \t]*\r?\n")
_FENCE_CLOSE: Final = re.compile(r"\r?\n[ \t]*```[ \t]*\s*$")
_IDENT: Final = re.compile(r"[A-Za-z_$][A-Za-z0-9_$]*")
_NUMBER: Final = re.compile(r"-?(?:0|[1-9][0-9]*)(?:\.[0-9]+)?(?:[eE][+-]?[0-9]+)?")
_LITERALS: Final = {
    "true": True,
    "false": False,
    "null": None,
    "True": True,
    "False": False,
    "None": None,
}
_PYTHON_ONLY: Final = frozenset({"True", "False", "None"})
_ESCAPES: Final = {'"': '"', "\\": "\\", "/": "/", "b": "\b", "f": "\f", "n": "\n", "r": "\r", "t": "\t"}


def _dump(value: Any) -> str:
    return json.dumps(value, ensure_ascii=False)


class _Parser:
    """Lenient recursive-descent parser for one JSON value."""

    def __init__(self, text: str, *, allow_close: bool, lenient: bool = False) -> None:
        self.text = text
        self.pos = 0
        self.allow_close = allow_close
        #: the profile for answers (see the module docstring); only meaningful together with ``allow_close``
        self.lenient = lenient and allow_close
        self.steps: list[str] = []

    # --- helpers

    def note(self, step: str) -> None:
        if step not in self.steps:
            self.steps.append(step)

    def at_end(self) -> bool:
        return self.pos >= len(self.text)

    def peek(self) -> str:
        return self.text[self.pos] if self.pos < len(self.text) else ""

    def skip_space(self) -> None:
        text = self.text
        while self.pos < len(text):
            ch = text[self.pos]
            if ch in " \t\r\n﻿":
                self.pos += 1
            elif text.startswith("//", self.pos):
                end = text.find("\n", self.pos)
                self.pos = len(text) if end < 0 else end + 1
                self.note(STEP_COMMENTS)
            elif text.startswith("/*", self.pos):
                end = text.find("*/", self.pos + 2)
                if end < 0:
                    raise _Unrepairable("unterminated comment")
                self.pos = end + 2
                self.note(STEP_COMMENTS)
            else:
                return

    def truncated(self) -> _Unrepairable:
        return _Unrepairable("document ends inside a value")

    # --- values

    def value(self, depth: int) -> Any:
        if depth > MAX_DEPTH:
            raise _Unrepairable("nesting too deep")
        self.skip_space()
        ch = self.peek()
        if ch == "":
            raise self.truncated()
        if ch == "{":
            return self.obj(depth)
        if ch == "[":
            return self.arr(depth)
        if ch in "\"'":
            return self.string()
        if ch == "-" or ch.isdigit():
            return self.number()
        match = _IDENT.match(self.text, self.pos)
        if match is not None and match.group() in _LITERALS:
            word = match.group()
            self.pos = match.end()
            if word in _PYTHON_ONLY:
                self.note(STEP_LITERALS)
            return _LITERALS[word]
        raise _Unrepairable(f"unexpected character {ch!r}")

    def number(self) -> int | float:
        match = _NUMBER.match(self.text, self.pos)
        if match is None:
            raise _Unrepairable("bad number")
        token = match.group()
        end = match.end()
        # a number that runs into the end of the text may be the stump of a longer one
        if end >= len(self.text):
            if not self.lenient:
                raise self.truncated()
        else:
            nxt = self.text[end]
            if nxt.isalnum() or nxt in "._":
                raise _Unrepairable("bad number")
        self.pos = end
        if re.fullmatch(r"-?[0-9]+", token):
            try:
                return int(token)
            except ValueError as exc:  # more digits than Python converts
                raise _Unrepairable("number out of range") from exc
        number = float(token)
        if math.isinf(number):
            raise _Unrepairable("number out of range")
        return number

    def string(self) -> str:
        text = self.text
        quote = text[self.pos]
        i = self.pos + 1
        out: list[str] = []
        while True:
            if i >= len(text):
                return self.open_string(out)
            ch = text[i]
            if ch == quote:
                self.pos = i + 1
                if quote == "'":
                    self.note(STEP_QUOTES)
                return "".join(out)
            if ch == "\\":
                i += 1
                if i >= len(text):
                    return self.open_string(out)
                esc = text[i]
                if esc == "u":
                    code = text[i + 1 : i + 5]
                    if len(code) < 4 or not re.fullmatch(r"[0-9a-fA-F]{4}", code):
                        if not self.lenient:
                            raise _Unrepairable("bad unicode escape")
                        out.append("\\")
                        self.note(STEP_ESCAPES)
                        continue  # the backslash is a character; ``u`` and what follows are read as ordinary text
                    out.append(chr(int(code, 16)))
                    i += 5
                    continue
                if esc == "'" and (quote == "'" or self.lenient):
                    out.append("'")
                elif esc in _ESCAPES:
                    out.append(_ESCAPES[esc])
                elif self.lenient:
                    out.append("\\")
                    self.note(STEP_ESCAPES)
                    continue  # the character after the stray backslash is read again as ordinary text
                else:
                    raise _Unrepairable("bad escape")
                i += 1
                continue
            if ch in "\r\n\t" or ord(ch) < 0x20:
                self.note(STEP_NEWLINES)
            out.append(ch)
            i += 1

    def open_string(self, out: list[str]) -> str:
        """The text ended inside a string. Only the answer profile completes it (the engine said it was done)."""
        if not self.lenient:
            raise self.truncated()
        self.note(STEP_UNTERMINATED)
        self.pos = len(self.text)
        return "".join(out)

    def key(self) -> str:
        self.skip_space()
        ch = self.peek()
        if ch == "":
            raise self.truncated()
        if ch in "\"'":
            return self.string()
        match = _IDENT.match(self.text, self.pos)
        if match is None:
            raise _Unrepairable("object key expected")
        self.pos = match.end()
        self.note(STEP_KEYS)
        return match.group()

    def obj(self, depth: int) -> dict[str, Any]:
        self.pos += 1  # {
        result: dict[str, Any] = {}
        while True:
            self.skip_space()
            ch = self.peek()
            if ch == "":
                return self.close(result)
            if ch == "}":
                self.pos += 1
                return result
            key = self.key()
            self.skip_space()
            if self.peek() == "":
                raise self.truncated()
            if self.peek() != ":":
                raise _Unrepairable("':' expected")
            self.pos += 1
            result[key] = self.value(depth + 1)
            self.skip_space()
            ch = self.peek()
            if ch == ",":
                self.pos += 1
                self.skip_space()
                if self.peek() == "}":
                    self.note(STEP_COMMA)
                elif self.peek() == "" and not self.lenient:
                    raise self.truncated()  # a comma, then nothing: the next member may have been cut off
                elif self.peek() == "":
                    self.note(STEP_COMMA)
                continue
            if ch == "}":
                self.pos += 1
                return result
            if ch == "":
                return self.close(result)
            raise _Unrepairable("',' or '}' expected")

    def arr(self, depth: int) -> list[Any]:
        self.pos += 1  # [
        result: list[Any] = []
        while True:
            self.skip_space()
            ch = self.peek()
            if ch == "":
                return self.close(result)
            if ch == "]":
                self.pos += 1
                return result
            result.append(self.value(depth + 1))
            self.skip_space()
            ch = self.peek()
            if ch == ",":
                self.pos += 1
                self.skip_space()
                if self.peek() == "]":
                    self.note(STEP_COMMA)
                elif self.peek() == "" and not self.lenient:
                    raise self.truncated()
                elif self.peek() == "":
                    self.note(STEP_COMMA)
                continue
            if ch == "]":
                self.pos += 1
                return result
            if ch == "":
                return self.close(result)
            raise _Unrepairable("',' or ']' expected")

    def close(self, container: Any) -> Any:
        """The text ended where a closing bracket belongs, directly after a complete value.

        An empty container (``{`` or ``[`` and nothing else) is the stump of anything: never closed.
        """
        if not self.allow_close or (not container and not self.lenient):
            raise self.truncated()
        self.note(STEP_CLOSE)
        return container


def _strip_fence(text: str) -> tuple[str, bool]:
    opened = _FENCE_OPEN.match(text)
    if opened is None:
        return text, False
    body = text[opened.end() :]
    closed = _FENCE_CLOSE.search(body)
    if closed is not None:
        body = body[: closed.start()]
    elif body.rstrip().endswith("```"):
        body = body.rstrip()[:-3]
    return body, True


def _find_start(text: str) -> int:
    """Index of the first ``{`` or ``[`` outside of prose quotes, or -1."""
    positions = [i for i in (text.find("{"), text.find("[")) if i >= 0]
    return min(positions) if positions else -1


def _parse_document(text: str, *, allow_close: bool, lenient: bool = False) -> tuple[Any, list[str]]:
    parser = _Parser(text, allow_close=allow_close, lenient=lenient)
    value = parser.value(0)
    parser.skip_space()
    rest = text[parser.pos :]
    if rest.strip():
        raise _Unrepairable("text after the document")
    return value, parser.steps


def parse_strict(text: str) -> tuple[bool, Any]:
    """``(True, value)`` for valid JSON, ``(False, None)`` otherwise. NaN and Infinity do not count as valid."""

    def refuse(token: str) -> Any:
        raise ValueError(token)

    try:
        return True, json.loads(text, parse_constant=refuse)
    except (ValueError, RecursionError):
        return False, None


_FENCE_ANYWHERE: Final = re.compile(r"```[ \t]*[A-Za-z0-9_+.-]*[ \t]*\r?\n")


def repair_json(
    text: str, *, allow_close: bool = True, empty_as_object: bool = True, lenient: bool = False
) -> Repaired | None:
    """Repair ``text`` into a JSON value, or return None when that is not possible without guessing.

    Valid JSON comes back unchanged (``steps`` empty, ``text`` is the input). ``allow_close``: may
    missing closing brackets be added (see the module docstring). ``empty_as_object``: an empty
    string becomes ``{}``, which is what an empty ``arguments`` field of a tool call means.
    ``lenient``: the profile for answers under ``response_format`` (module docstring); it only has an effect together
    with ``allow_close``.
    """
    if not isinstance(text, str):
        return None
    ok, value = parse_strict(text)
    if ok:
        if isinstance(value, str):
            inner = _unwrap_string(value, allow_close=allow_close, lenient=lenient)
            if inner is not None:
                return Repaired(inner.value, inner.text, (STEP_UNWRAP, *inner.steps))
        return Repaired(value, text, ())
    stripped = text.strip()
    if not stripped:
        if empty_as_object:
            return Repaired({}, "{}", (STEP_EMPTY,))
        return None
    pre: list[str] = []
    if stripped.startswith("\ufeff"):
        stripped = stripped.lstrip("\ufeff").strip()
        pre.append(STEP_BOM)
    result = _repair_body(stripped, pre, allow_close=allow_close, lenient=lenient)
    if result is None and "```" in stripped:
        # a fenced block somewhere inside prose: the block alone is the candidate (the plain reading above came first,
        # so a fence inside a string value never gets in the way)
        for opened in _FENCE_ANYWHERE.finditer(stripped):
            body = stripped[opened.end() :]
            closed = body.find("```")
            if closed >= 0:
                body = body[:closed]
            result = _repair_body(body.strip(), [*pre, STEP_FENCE], allow_close=allow_close, lenient=lenient, fenced=True)
            if result is not None:
                break
    if result is not None and not result.steps and stripped != text:
        return Repaired(result.value, result.text, (STEP_WHITESPACE,))
    return result


def _repair_body(
    stripped: str, pre: list[str], *, allow_close: bool, lenient: bool, fenced: bool = False
) -> Repaired | None:
    steps: list[str] = list(pre)
    body = stripped
    if not fenced:
        body, was_fenced = _strip_fence(body)
        if was_fenced:
            steps.append(STEP_FENCE)
        body = body.strip()
    ok, value = parse_strict(body)
    if ok:
        return Repaired(value, _dump(value), tuple(steps))

    start = _find_start(body)
    if start < 0:
        return None
    if start > 0:
        # prose in front: a bracket in the prose would make the start ambiguous
        steps.append(STEP_EXTRACT)
    candidate = body[start:]
    try:
        value, parsed_steps = _parse_document(candidate, allow_close=allow_close, lenient=lenient)
    except _Unrepairable:
        extracted = _extract_balanced(candidate)
        if extracted is None:
            return None
        document, tail = extracted
        if tail.strip() and _find_start(tail) >= 0:
            return None  # a second document or a bracket in the trailing prose: ambiguous
        try:
            value, parsed_steps = _parse_document(document, allow_close=allow_close, lenient=lenient)
        except _Unrepairable:
            return None
        if STEP_EXTRACT not in steps:
            steps.append(STEP_EXTRACT)
    except RecursionError:
        return None
    for step in parsed_steps:
        if step not in steps:
            steps.append(step)
    return Repaired(value, _dump(value), tuple(steps))


def _unwrap_string(value: str, *, allow_close: bool, lenient: bool = False) -> Repaired | None:
    """A JSON string that holds a JSON object or array (encoded twice)."""
    inner = value.strip()
    if not inner or inner[0] not in "{[":
        return None
    result = repair_json(inner, allow_close=allow_close, empty_as_object=False, lenient=lenient)
    if result is None or not isinstance(result.value, (dict, list)):
        return None
    return result


def _extract_balanced(text: str) -> tuple[str, str] | None:
    """Split ``text`` (which starts with ``{`` or ``[``) into the first balanced document and the rest.

    String- and comment-aware. Returns None when the brackets never balance.
    """
    stack: list[str] = []
    i = 0
    quote = ""
    pairs = {"{": "}", "[": "]"}
    while i < len(text):
        ch = text[i]
        if quote:
            if ch == "\\":
                i += 2
                continue
            if ch == quote:
                quote = ""
        elif ch in "\"'":
            quote = ch
        elif ch in pairs:
            stack.append(pairs[ch])
        elif ch in "}]":
            if not stack or stack.pop() != ch:
                return None
            if not stack:
                return text[: i + 1], text[i + 1 :]
        i += 1
    return None
