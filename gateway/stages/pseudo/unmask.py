"""Back-translation of the cloud answer (DESIGN.md (f) steps 8, properties 4 to 6; (b) streaming rule 7).

The cloud saw replacement values; the client must get the originals. This module turns replacement
forms back into the original forms in

* plain text and complete answers (``unmask_completion``),
* the stream, with a hold-back window so that no replacement is cut by a chunk boundary
  (``ChatStreamUnmasker``, ``TextUnmasker``): the output is identical to the non-stream result,
* tool-call arguments, which are held until the call is complete and then translated value by value
  inside the JSON (so that quotes or line breaks in an original cannot break the JSON).

Rules that keep it correct:

* **Never a wrong entity.** A form that more than one entity could have produced (or that maps to two
  different originals) is *not* translated. It stays as the cloud wrote it and is counted as ambiguous,
  and the count goes into the ``gateway`` extension field. A translated mention always belongs to the
  entity that owns exactly that replacement.
* **Inflection.** If the cloud inflects a replacement name ("Annas", "Berger-s"), the stem is translated and
  the ending is kept (after a name that ends in s, ß, x or z the genitive "-s" becomes an apostrophe).
  Only the genitive family is inferred (``UNMASK_ENDINGS``). Whatever is not recognised
  stays untouched, which is visible and harmless, never wrong.
* **Window.** The stream holds back at most the longest replacement form plus the longest ending plus
  one character (the ending and the word boundary must be visible to decide).
* **No content in logs, no state.** Counters only.
"""

from __future__ import annotations

import json
import re
from collections import Counter
from collections.abc import Iterable
from dataclasses import dataclass, field
from typing import Any, Final

from gateway.stages.pseudo.mapping import TEXT_TYPES, Form
from gateway.stages.pseudo.words import UNMASK_ENDINGS


@dataclass(slots=True)
class UnmaskStats:
    """What the back-translation did. Numbers only."""

    replaced: int = 0
    ambiguous: int = 0
    by_type: Counter[str] = field(default_factory=Counter)
    #: entries whose replacement came back (for ``last_used``)
    used: set[int] = field(default_factory=set)


class UnmaskIndex:
    """All replacement forms of a session table, compiled into one pattern."""

    def __init__(self, forms: Iterable[Form]) -> None:
        grouped: dict[str, list[Form]] = {}
        for form in forms:
            grouped.setdefault(form.surrogate, []).append(form)
        self.clean: dict[str, Form] = {}
        self.ambiguous: set[str] = set()
        for text, items in grouped.items():
            entities = {id(f.entry) for f in items}
            originals = {f.original for f in items}
            if len(entities) == 1 and len(originals) == 1:
                self.clean[text] = items[0]
            else:
                self.ambiguous.add(text)
        text_forms = sorted((t for t, f in self.clean.items() if f.entry.type in TEXT_TYPES), key=lambda t: (-len(t), t))
        other_forms = sorted((t for t, f in self.clean.items() if f.entry.type not in TEXT_TYPES), key=lambda t: (-len(t), t))
        amb_forms = sorted(self.ambiguous, key=lambda t: (-len(t), t))
        longest = max((len(t) for t in (*text_forms, *other_forms, *amb_forms)), default=0)
        self.window = longest + max(len(e) for e in UNMASK_ENDINGS) + 1 if longest else 0
        alternatives: list[str] = []
        if text_forms:
            endings = "|".join(sorted(UNMASK_ENDINGS, key=lambda e: -len(e)))
            alternatives.append(r"(?P<t>" + "|".join(map(re.escape, text_forms)) + r")(?P<s>" + endings + r")?")
        if other_forms:
            alternatives.append(r"(?P<x>" + "|".join(map(re.escape, other_forms)) + r")")
        if amb_forms:
            alternatives.append(r"(?P<a>" + "|".join(map(re.escape, amb_forms)) + r")")
        self.regex: re.Pattern[str] | None = (
            re.compile(r"(?<!\w)(?:" + "|".join(alternatives) + r")(?!\w)") if alternatives else None
        )
        self.empty = self.regex is None

    def _replacement(self, match: re.Match[str], stats: UnmaskStats) -> str:
        groups = match.re.groupindex
        if "a" in groups and match.group("a") is not None:
            stats.ambiguous += 1  # more than one entity could have produced this: stays as written, is reported
            return match.group(0)
        if "t" in groups and match.group("t") is not None:
            form = self.clean[match.group("t")]
            suffix = match.group("s") or ""
        else:
            form = self.clean[match.group("x")]
            suffix = ""
        stats.replaced += 1
        stats.by_type[form.entry.type] += 1
        stats.used.add(form.entry.key)
        if suffix == "s" and form.original[-1:] in "sßxzSXZ":
            return form.original + "'"  # German genitive of a name ending in a sibilant: "Mertens'"
        return form.original + suffix

    def apply(self, text: str, stats: UnmaskStats) -> str:
        if self.regex is None or not text:
            return text
        return self.regex.sub(lambda m: self._replacement(m, stats), text)


class TextUnmasker:
    """Incremental translation of one text channel. ``feed`` returns what is safe to release."""

    def __init__(self, index: UnmaskIndex, stats: UnmaskStats) -> None:
        self.index = index
        self.stats = stats
        self._buf = ""
        self._prev = ""

    @property
    def held(self) -> int:
        return len(self._buf)

    def feed(self, text: str) -> str:
        if self.index.empty:
            return text
        self._buf += text
        return self._drain(final=False)

    def finish(self) -> str:
        if self.index.empty:
            return ""
        return self._drain(final=True)

    def _drain(self, *, final: bool) -> str:
        buf = self._buf
        if not buf:
            return ""
        limit = len(buf) if final else len(buf) - self.index.window
        if limit <= 0:
            return ""
        text = self._prev + buf
        off = len(self._prev)
        end_limit = off + limit
        out: list[str] = []
        emitted = off
        assert self.index.regex is not None
        for match in self.index.regex.finditer(text, off):
            if match.start() >= end_limit:
                break
            out.append(text[emitted : match.start()])
            out.append(self.index._replacement(match, self.stats))
            emitted = match.end()
        target = max(emitted, end_limit)
        out.append(text[emitted:target])
        self._prev = text[target - 1] if target > 0 else ""
        self._buf = text[target:]
        return "".join(out)


# --------------------------------------------------------------------------- JSON values and tool arguments


def unmask_json(value: Any, index: UnmaskIndex, stats: UnmaskStats) -> Any:
    """Translate every string value inside a JSON structure (keys stay)."""
    if isinstance(value, str):
        return index.apply(value, stats)
    if isinstance(value, list):
        return [unmask_json(v, index, stats) for v in value]
    if isinstance(value, dict):
        return {k: unmask_json(v, index, stats) for k, v in value.items()}
    return value


def unmask_arguments(arguments: str, index: UnmaskIndex, stats: UnmaskStats) -> str:
    """Tool-call arguments: parsed, translated value by value, written again only if something changed."""
    if index.empty or not arguments:
        return arguments
    try:
        parsed = json.loads(arguments)
    except ValueError:
        return index.apply(arguments, stats)  # not JSON (yet): plain text translation is the best that can be done
    before = stats.replaced
    translated = unmask_json(parsed, index, stats)
    if stats.replaced == before:
        return arguments
    return json.dumps(translated, ensure_ascii=False)


def _unmask_content(content: Any, index: UnmaskIndex, stats: UnmaskStats) -> Any:
    if isinstance(content, str):
        return index.apply(content, stats)
    if isinstance(content, list):
        out = []
        for part in content:
            if isinstance(part, dict) and isinstance(part.get("text"), str):
                part = {**part, "text": index.apply(part["text"], stats)}
            out.append(part)
        return out
    return content


def unmask_completion(body: dict[str, Any], index: UnmaskIndex, stats: UnmaskStats) -> dict[str, Any]:
    """A finished (non-stream) chat completion: text, reasoning, refusal, tool calls and the legacy function call."""
    choices = body.get("choices")
    if not isinstance(choices, list):
        return body
    new_choices = []
    for choice in choices:
        if isinstance(choice, dict) and isinstance(choice.get("message"), dict):
            message = dict(choice["message"])
            for key in ("content", "reasoning_content", "reasoning", "refusal"):
                if key in message:
                    message[key] = _unmask_content(message[key], index, stats)
            if isinstance(message.get("tool_calls"), list):
                calls = []
                for call in message["tool_calls"]:
                    fn = call.get("function") if isinstance(call, dict) else None
                    if isinstance(fn, dict) and isinstance(fn.get("arguments"), str):
                        call = {**call, "function": {**fn, "arguments": unmask_arguments(fn["arguments"], index, stats)}}
                    calls.append(call)
                message["tool_calls"] = calls
            fc = message.get("function_call")
            if isinstance(fc, dict) and isinstance(fc.get("arguments"), str):
                message["function_call"] = {**fc, "arguments": unmask_arguments(fc["arguments"], index, stats)}
            choice = {**choice, "message": message}
        new_choices.append(choice)
    return {**body, "choices": new_choices}


# --------------------------------------------------------------------------- the stream


@dataclass(slots=True)
class _Call:
    index: int
    id: str | None = None
    type: str | None = None
    name: str = ""
    arguments: str = ""


@dataclass(slots=True)
class _ChoiceState:
    content: TextUnmasker
    reasoning: TextUnmasker
    reasoning_key: str = "reasoning_content"
    calls: dict[int, _Call] = field(default_factory=dict)
    function_call: _Call | None = None
    finished: bool = False


_TEXT_KEYS: Final = ("content", "reasoning_content", "reasoning")


class ChatStreamUnmasker:
    """Transforms the JSON chunks of a chat stream. Text goes through the hold-back window, tool calls are
    held until their choice finishes and then sent complete and translated.

    ``feed`` takes one parsed chunk and returns the chunks to send in its place (none, one, or a flush
    chunk followed by the chunk itself). ``finish`` returns a last chunk with whatever is still held
    (the stream ended without a finish reason).
    """

    def __init__(self, index: UnmaskIndex, stats: UnmaskStats) -> None:
        self.index = index
        self.stats = stats
        self._choices: dict[int, _ChoiceState] = {}
        self._meta: dict[str, Any] = {}
        self.max_held = 0

    def _state(self, i: int) -> _ChoiceState:
        st = self._choices.get(i)
        if st is None:
            st = self._choices[i] = _ChoiceState(
                TextUnmasker(self.index, self.stats), TextUnmasker(self.index, self.stats)
            )
        return st

    def feed(self, chunk: dict[str, Any]) -> list[dict[str, Any]]:
        choices = chunk.get("choices")
        if not isinstance(choices, list) or not choices or "error" in chunk:
            return [chunk]
        self._meta = {k: v for k, v in chunk.items() if k in ("id", "object", "created", "model", "system_fingerprint")}
        pre: list[dict[str, Any]] = []  # flushes of finishing choices: a chunk of their own, sent first
        post: list[Any] = []
        for choice in choices:
            if not isinstance(choice, dict):
                post.append(choice)
                continue
            i = int(choice.get("index", 0) or 0)
            st = self._state(i)
            original = choice.get("delta") or {}
            delta = dict(original)
            texts = [k for k in _TEXT_KEYS if isinstance(delta.get(k), str)]
            for key in texts:
                if key != "content":
                    st.reasoning_key = key
                delta[key] = (st.content if key == "content" else st.reasoning).feed(delta[key])
            self.max_held = max(self.max_held, st.content.held, st.reasoning.held)
            for part in delta.pop("tool_calls", None) or []:
                self._collect(st, part)
            fc = delta.pop("function_call", None)
            if isinstance(fc, dict):
                st.function_call = st.function_call or _Call(0)
                st.function_call.name += fc.get("name") or ""
                st.function_call.arguments += fc.get("arguments") or ""
            finish = choice.get("finish_reason")
            if finish is not None:
                flushed = self._flush_delta(st)
                for key in texts:  # the text this very chunk released comes before the flushed tail
                    if delta[key]:
                        flushed[key] = delta[key] + flushed.get(key, "")
                        delta[key] = ""
                if flushed:
                    pre.append({"index": i, "delta": flushed, "finish_reason": None})
            for key in texts:  # a text key that only had held-back text left in it disappears; an empty one the upstream sent stays
                if delta[key] == "" and original[key] != "":
                    del delta[key]
            if delta or finish is not None or any(k in choice for k in ("logprobs",)):
                post.append({**choice, "delta": delta})
        result: list[dict[str, Any]] = []
        if pre:
            result.append({**self._meta, "choices": pre})
        extras = any(k not in ("choices", *self._meta) for k in chunk)
        if post or extras:
            result.append({**chunk, "choices": post})
        return result

    def finish(self) -> list[dict[str, Any]]:
        flush_choices = []
        for i, st in sorted(self._choices.items()):
            flushed = self._flush_delta(st)
            if flushed:
                flush_choices.append({"index": i, "delta": flushed, "finish_reason": None})
        return [{**self._meta, "choices": flush_choices}] if flush_choices else []

    # --- helpers

    @staticmethod
    def _collect(st: _ChoiceState, part: Any) -> None:
        if not isinstance(part, dict):
            return
        idx = int(part.get("index", 0) or 0)
        call = st.calls.setdefault(idx, _Call(idx))
        if part.get("id"):
            call.id = part["id"]
        if part.get("type"):
            call.type = part["type"]
        fn = part.get("function") or {}
        call.name += fn.get("name") or ""
        call.arguments += fn.get("arguments") or ""

    def _flush_delta(self, st: _ChoiceState) -> dict[str, Any]:
        delta: dict[str, Any] = {}
        text = st.content.finish()
        if text:
            delta["content"] = text
        reasoning = st.reasoning.finish()
        if reasoning:
            delta[st.reasoning_key] = reasoning
        if st.calls:
            calls = []
            for idx in sorted(st.calls):
                call = st.calls[idx]
                entry: dict[str, Any] = {"index": idx, "function": {"name": call.name, "arguments": unmask_arguments(call.arguments, self.index, self.stats)}}
                if call.id:
                    entry["id"] = call.id
                entry["type"] = call.type or "function"
                calls.append(entry)
            delta["tool_calls"] = calls
            st.calls = {}
        if st.function_call is not None:
            delta["function_call"] = {
                "name": st.function_call.name,
                "arguments": unmask_arguments(st.function_call.arguments, self.index, self.stats),
            }
            st.function_call = None
        return delta
