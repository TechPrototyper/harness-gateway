"""Loop guard (docs/loop-waechter.md): rule-based detection of destructive loops.

The gateway has no token ceiling. A generation is either ended for a reason or not at all, and the reason is a
rule about *what* is being produced, never a count of how much. This module is the pure part: no I/O, no HTTP,
no clock, no log. The transport glue is in ``gateway.transport.proxy`` and ``gateway.transport.guardrelay``.

Two detectors.

**Tool level** (``detect_tool_loop``). Works on the message history of one request: the loop shows in the
sequence of assistant tool calls and tool results over several turns. Every turn with tool calls becomes one
step, fingerprinted from tool name, normalised arguments and the digest of each result. Only the steps after
the last user message count: a user message is new input, and no pattern reaches across it. An assistant turn
without tool calls is a step of its own, so it breaks a run unless it repeats as well. Rules, checked on the end
of the history only:

``tool_error_repeat``  the same call was sent again after an error answer, ``error_repeats`` times in a row
                       (the results need not be equal, they only all have to be errors);
``tool_repeat``        the same call with the same result, ``repeats`` times in a row;
``tool_cycle``         a pattern of 2 to ``max_period`` steps repeated ``repeats`` times with identical results.

Polling (the same call with a changing result) never matches: the digest of the result is part of the step.

**Text level** (``TextLoopDetector``). Streamed text (``content`` and the reasoning field) is checked as it
passes. A check window counts as looping when all of this holds:

* the text is literally periodic (the block at the end has repeated directly at least ``repeats`` times and the
  whole window lies in that run), or most of the window consists of long n-grams that have each occurred very
  often (30-gram, 20 times: the criterion of arXiv 2512.12895);
* no progress: no token type in the window that the look-back window has not seen (a new number is a new type);
* persistence: the verdicts of the windows are added up CUSUM-fashion (+1 looping, -1 not, never below 0) and
  only a score of ``persist`` ends the stream. One odd window does not trigger and does not reset everything.
  A window with fewer than 8 different token types (a matrix of zeros, a ruler, blank lines) counts one eighth:
  what can be legitimate filler needs eight times the evidence.

Memory is bounded whatever the length of the stream: a ring of ``window`` token ids, one rolling hash, and three
tables that never hold more entries than the ring.

**What mode ``enforce`` does.** A looping stream (text level) is closed with a finish reason. A tool loop (tool
level) gets one *final turn*: the request goes on with ``tool_choice: "none"`` and a short note as its last message
(``final_turn_body``), and whatever tool call the answer may carry all the same is removed (``FinalTurnFilter``),
so the turn ends as text. No retry, no second loop.

Nothing in here limits a generation by size. The thresholds count repetitions of the same thing.
"""

from __future__ import annotations

import hashlib
import json
import re
from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any, Final

from gateway.stages.toolguard import SIBLING_NOTE

# --------------------------------------------------------------------------- vocabulary

MODES: Final = ("off", "observe", "enforce")
DEFAULT_MODE: Final = "observe"

R_TOOL_ERROR: Final = "tool_error_repeat"
R_TOOL_REPEAT: Final = "tool_repeat"
R_TOOL_CYCLE: Final = "tool_cycle"
R_TEXT_PERIOD: Final = "text_period"
R_TEXT_NGRAM: Final = "text_ngram"
RULES: Final = (R_TOOL_ERROR, R_TOOL_REPEAT, R_TOOL_CYCLE, R_TEXT_PERIOD, R_TEXT_NGRAM)

CH_TOOLS: Final = "tools"
CH_CONTENT: Final = "content"
CH_REASONING: Final = "reasoning"

#: what the guard did about a loop in mode ``enforce`` (``gateway.loop_break.action``)
ACTION_FINAL_TURN: Final = "final_turn"  # tool level: one more turn, without tools
ACTION_END_STREAM: Final = "end_stream"  # text level: the stream was closed with a finish reason
ACTION_REJECT: Final = "reject"  # no regular answer is possible: an error (see ``error_body``)
ACTIONS: Final = (ACTION_FINAL_TURN, ACTION_END_STREAM, ACTION_REJECT)

#: what happens to ``tools`` in the request of a final turn (``LoopguardPolicy.final_turn_tools``)
FINAL_TURN_TOOLS: Final = ("keep", "drop")
DEFAULT_FINAL_TURN_TOOLS: Final = "keep"

ERROR_TYPE: Final = "gateway_loop_detected"
ERROR_CODE: Final = "loop_detected"
#: Finish reason of the chunk that ends a stream the guard cut. A standard value on purpose: every client ends
#: the turn on it, and none continues on its own (as some do on ``length``). The reason is in ``gateway.loop_break``.
FINISH_REASON: Final = "stop"

#: Defaults, with their sources in docs/loop-waechter.md.
DEFAULT_TOOL_REPEATS: Final = 3
DEFAULT_TOOL_ERROR_REPEATS: Final = 3
DEFAULT_TOOL_MAX_PERIOD: Final = 8
DEFAULT_TEXT_REPEATS: Final = 3
DEFAULT_TEXT_NGRAM: Final = 30
DEFAULT_TEXT_NGRAM_COUNT: Final = 20
DEFAULT_TEXT_CHECK_TOKENS: Final = 100
DEFAULT_TEXT_PERSIST: Final = 5
DEFAULT_TEXT_WINDOW: Final = 8192


@dataclass(frozen=True)
class LoopHit:
    """One detected loop. Carries numbers and names only, never text, a tool name or an argument."""

    rule: str
    #: steps per cycle (tool rules), tokens per repeated block (``text_period``), n of the n-gram (``text_ngram``)
    period: int
    #: how often the cycle or block has been seen (``text_ngram``: occurrences of the most frequent n-gram)
    repeats: int
    channel: str = CH_TOOLS

    def as_dict(self) -> dict[str, Any]:
        return {"rule": self.rule, "period": self.period, "repeats": self.repeats, "channel": self.channel}


# --------------------------------------------------------------------------- tool level


@dataclass(frozen=True)
class ToolLoopConfig:
    #: ``tool_repeat`` and ``tool_cycle``: the step or cycle has occurred this often in a row
    repeats: int = DEFAULT_TOOL_REPEATS
    #: ``tool_error_repeat``: the same failing call this often in a row (3: it was re-sent twice after the first error)
    error_repeats: int = DEFAULT_TOOL_ERROR_REPEATS
    #: longest cycle in steps
    max_period: int = DEFAULT_TOOL_MAX_PERIOD

    @property
    def span(self) -> int:
        """Steps at the end of the history that the rules can look at."""
        return max(self.repeats * self.max_period, self.error_repeats)


_ERROR_PREFIXES: Final = (
    "fehler",
    "error",
    "traceback",
    "exception",
    "fatal",
    "failed",
    "command failed",
    SIBLING_NOTE.split(",", 1)[0].lower(),  # the tool guard's note for a call that was not executed
)
_EXIT_CODE: Final = re.compile(r"(?im)^\s*exit[ _]?code\s*[:=]?\s*(-?\d+)\s*$")
_ERROR_STATUS: Final = frozenset({"error", "failed", "failure"})


def looks_like_error(content: Any) -> bool:
    """Is this tool result an error answer? Conventions only; an unknown shape is not an error.

    Recognised: the texts of the tool guard and of the eval arm (``Fehler: ...``), a result that starts with
    ``Error``, ``Traceback`` and the like, a JSON object that says so (``error``, ``is_error``, ``isError``,
    ``success: false``, ``ok: false``, ``status: error``), and a line ``Exit Code: N`` with N other than 0.
    """
    text = _text_of(content).strip()
    if not text:
        return False
    head = text[:64].lower()
    if head.startswith(_ERROR_PREFIXES):
        return True
    if text[0] == "{":
        try:
            obj = json.loads(text)
        except ValueError:
            obj = None
        if isinstance(obj, dict):
            if obj.get("error") or obj.get("is_error") is True or obj.get("isError") is True:
                return True
            if obj.get("success") is False or obj.get("ok") is False:
                return True
            status = obj.get("status")
            if isinstance(status, str) and status.lower() in _ERROR_STATUS:
                return True
    match = _EXIT_CODE.search(text)
    return match is not None and int(match.group(1)) != 0


def _text_of(content: Any) -> str:
    """The text of a message ``content``: a string, a list of parts, or anything else as canonical JSON."""
    if isinstance(content, str):
        return content
    if content is None:
        return ""
    if isinstance(content, list):
        parts = []
        for part in content:
            if isinstance(part, dict) and isinstance(part.get("text"), str):
                parts.append(part["text"])
            else:
                parts.append(_canonical(part))
        return "\n".join(parts)
    return _canonical(content)


def _canonical(value: Any) -> str:
    try:
        return json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=False)
    except (TypeError, ValueError):
        return repr(value)


def normalise_arguments(arguments: Any) -> str:
    """Arguments in a form that ignores key order and JSON whitespace (and nothing else)."""
    if isinstance(arguments, str):
        try:
            return _canonical(json.loads(arguments))
        except ValueError:
            return " ".join(arguments.split())
    return _canonical(arguments)


def _digest(*parts: str) -> bytes:
    h = hashlib.blake2b(digest_size=16)
    for part in parts:
        h.update(part.encode("utf-8", "surrogatepass"))
        h.update(b"\x00")
    return h.digest()


@dataclass(frozen=True)
class _Step:
    #: digest over calls and results (tool step) or over role and content (any other message)
    state: bytes
    #: digest over the calls only; None for a step that is not a tool step
    calls: bytes | None = None
    #: at least one result of the step is an error answer
    error: bool = False


def _tool_step(message: Mapping[str, Any], results: Mapping[str, tuple[bytes, bool]], unmatched: list[tuple[bytes, bool]]) -> _Step | None:
    """The step of an assistant turn with tool calls, or None when a call has no result yet."""
    calls: list[bytes] = []
    outcome: list[bytes] = []
    error = False
    for entry in message.get("tool_calls") or []:
        if not isinstance(entry, dict):
            continue
        function = entry.get("function") if isinstance(entry.get("function"), dict) else {}
        calls.append(_digest(str(function.get("name") or ""), normalise_arguments(function.get("arguments"))))
        call_id = entry.get("id")
        result = results.get(call_id) if isinstance(call_id, str) else None
        if result is None and unmatched:
            result = unmatched.pop(0)  # a client without ids: results follow in the order of the calls
        if result is None:
            return None
        outcome.append(result[0])
        error = error or result[1]
    if not calls:
        return None
    fingerprint = hashlib.blake2b(b"".join(calls), digest_size=16).digest()
    state = hashlib.blake2b(fingerprint + b"".join(outcome), digest_size=16).digest()
    return _Step(state, fingerprint, error)


def _steps(messages: list[Any], limit: int) -> list[_Step]:
    """The last ``limit`` steps of the history, oldest first. Walks backwards and stops as soon as it has them."""
    steps: list[_Step] = []
    results: dict[str, tuple[bytes, bool]] = {}
    unmatched: list[tuple[bytes, bool]] = []
    for message in reversed(messages):
        if len(steps) >= limit:
            break
        if not isinstance(message, dict):
            continue
        role = message.get("role")
        if role == "tool":
            content = message.get("content")
            result = (_digest(_text_of(content)), looks_like_error(content))
            call_id = message.get("tool_call_id")
            if isinstance(call_id, str) and call_id:
                results[call_id] = result
            else:
                unmatched.insert(0, result)
            continue
        if role == "assistant" and message.get("tool_calls"):
            step = _tool_step(message, results, unmatched)
            results, unmatched = {}, []
            if step is None:
                if steps:
                    break  # a call without a result in the middle of the history: nothing before it is comparable
                continue  # calls still waiting for their results at the very end: not part of any pattern yet
            steps.append(step)
            continue
        if role in {"system", "developer"}:
            continue  # the standing instructions are not an event in the conversation
        if role != "assistant":
            break  # a user message (or anything unknown) is new input: no pattern reaches across it
        results, unmatched = {}, []
        steps.append(_Step(_digest(str(role), _text_of(message.get("content")))))
    steps.reverse()
    return steps


def detect_tool_loop(messages: Any, config: ToolLoopConfig | None = None) -> LoopHit | None:
    """The destructive tool loop at the end of ``messages`` (chat completions format), or None."""
    cfg = config or ToolLoopConfig()
    if not isinstance(messages, list):
        return None
    steps = _steps(messages, cfg.span)
    if not steps or steps[-1].calls is None:
        return None  # the history does not end in an executed tool step: the model is not in a tool loop now

    # (a) the same failing call again after an error answer
    need = cfg.error_repeats
    if need >= 2 and len(steps) >= need:
        tail = steps[-need:]
        if all(s.calls == tail[0].calls and s.error for s in tail):
            return LoopHit(R_TOOL_ERROR, 1, _run_length(steps, lambda s: s.calls == tail[0].calls and s.error))

    # (b) and (c): the end of the history is a block of ``period`` steps, ``repeats`` times, results included
    need = cfg.repeats
    if need < 2:
        return None
    for period in range(1, cfg.max_period + 1):
        span = period * need
        if len(steps) < span:
            break
        tail = steps[-span:]
        if any(tail[i].state != tail[i % period].state for i in range(period, span)):
            continue
        if not any(s.calls is not None for s in tail[:period]):
            continue
        repeats = need
        while len(steps) >= (repeats + 1) * period and all(
            steps[-(repeats + 1) * period + i].state == tail[i].state for i in range(period)
        ):
            repeats += 1
        return LoopHit(R_TOOL_REPEAT if period == 1 else R_TOOL_CYCLE, period, repeats)
    return None


def _run_length(steps: list[_Step], same: Any) -> int:
    count = 0
    for step in reversed(steps):
        if not same(step):
            break
        count += 1
    return count


# --------------------------------------------------------------------------- text level


@dataclass(frozen=True)
class TextLoopConfig:
    #: the block at the end has repeated directly at least this often
    repeats: int = DEFAULT_TEXT_REPEATS
    #: n of the frequent n-gram and how often it must have occurred (arXiv 2512.12895: 30 and 20)
    ngram: int = DEFAULT_TEXT_NGRAM
    ngram_count: int = DEFAULT_TEXT_NGRAM_COUNT
    #: length of one check window in tokens
    check_tokens: int = DEFAULT_TEXT_CHECK_TOKENS
    #: net number of looping windows at which the stream counts as looping (eight times as many for poor windows)
    persist: int = DEFAULT_TEXT_PERSIST
    #: look-back in tokens: bounds memory, the longest detectable block (``window // repeats``) and what "new" means
    window: int = DEFAULT_TEXT_WINDOW

    def __post_init__(self) -> None:
        if self.repeats < 2 or self.ngram < 2 or self.ngram_count < 2 or self.check_tokens < 1 or self.persist < 1:
            raise ValueError("text loop thresholds must be positive (repeats, ngram and ngram_count at least 2)")
        if self.window < max(4 * self.ngram, 2 * self.check_tokens):
            raise ValueError("the look-back window is too small for the n-gram and the check window")


#: Longest piece of one word that counts as a single token. A run without any break (``aaaa...``, a blob) is cut
#: into pieces of this length, always counted from the start of the run, so the cut does not depend on chunking.
_MAX_WORD: Final = 16
#: a word (letters, digits, underscore) or a single other character; blanks and tabs separate and are dropped
_TOKEN: Final = re.compile(r"(\w+)|\n|[^\w\s]")
_MOD: Final = (1 << 61) - 1
_BASE: Final = 1_000_003
#: share of a check window that must consist of frequent n-grams for the n-gram criterion
_HOT_SHARE: Final = 0.5
#: A looping window with fewer different token types than this is "poor" (zeros, rulers, blank lines) and adds 1 to
#: the score; any other looping window adds ``_RICH``, and the score that ends a stream is ``persist * _RICH``.
_MIN_DISTINCT: Final = 8
_RICH: Final = 8


class TextLoopDetector:
    """Incremental detector for one text channel of one answer. ``feed`` returns the hit once, then stays silent."""

    def __init__(self, config: TextLoopConfig | None = None, channel: str = CH_CONTENT) -> None:
        self.cfg = config or TextLoopConfig()
        self.channel = channel
        size = self.cfg.window
        self._size = size
        self._ring: list[int] = [0] * size
        self._grams: list[int] = [0] * size  # hash of the n-gram that ends at the same position; 0: none yet
        self._types: dict[int, int] = {}
        self._gram_count: dict[int, int] = {}
        self._gram_last: dict[int, int] = {}
        self._hash = 0
        self._power = pow(_BASE, self.cfg.ngram, _MOD)
        self._word = ""  # the unfinished word at the end of what was fed
        self._period = 0
        self._run = 0
        self._in_window = 0
        self._novel = 0
        self._hot = 0
        self._peak = 0
        self.score = 0
        #: tokens seen so far (words, numbers, punctuation marks, line breaks; not model tokens)
        self.tokens = 0
        self.hit: LoopHit | None = None

    # ----- tokens

    def feed(self, text: str) -> LoopHit | None:
        """Take the next piece of text. Returns the hit when this piece completes the evidence, else None."""
        if self.hit is not None or not text:
            return None
        data = self._word + text
        end = len(data)
        word = ""
        found: LoopHit | None = None
        for match in _TOKEN.finditer(data):
            token = match.group()
            if match.lastindex != 1:
                found = found or self._token(token)
            elif match.end() == end:
                word = token  # may go on in the next piece
            elif len(token) <= _MAX_WORD:
                found = found or self._token(token)
            else:
                for start in range(0, len(token), _MAX_WORD):
                    found = found or self._token(token[start : start + _MAX_WORD])
        while len(word) >= _MAX_WORD:
            found = found or self._token(word[:_MAX_WORD])
            word = word[_MAX_WORD:]
        self._word = word
        if found is not None:
            self.hit = found
        return found

    def flush(self) -> LoopHit | None:
        """End of the text: the unfinished word counts as a token."""
        if self.hit is None and self._word:
            word, self._word = self._word, ""
            self.hit = self._token(word)
            return self.hit
        return None

    def _token(self, token: str) -> LoopHit | None:
        cfg = self.cfg
        size = self._size
        position = self.tokens
        slot = position % size
        ident = hash(token) & 0xFFFFFFFFFFFF or 1

        # the oldest token and the n-gram that ended there leave the look-back window
        if position >= size:
            old = self._ring[slot]
            left = self._types[old] - 1
            if left:
                self._types[old] = left
            else:
                del self._types[old]
            old_gram = self._grams[slot]
            if old_gram:
                left = self._gram_count[old_gram] - 1
                if left:
                    self._gram_count[old_gram] = left
                else:
                    del self._gram_count[old_gram]
                    del self._gram_last[old_gram]

        seen = self._types.get(ident, 0)
        if not seen:
            self._novel += 1
        self._types[ident] = seen + 1

        # rolling hash over the last n tokens
        n = cfg.ngram
        value = (self._hash * _BASE + ident) % _MOD
        if position >= n:
            value = (value - self._ring[(position - n) % size] * self._power) % _MOD
        self._hash = value
        self._ring[slot] = ident
        gram = 0
        previous: int | None = None
        if position >= n - 1:
            gram = value or 1
            count = self._gram_count.get(gram, 0) + 1
            self._gram_count[gram] = count
            previous = self._gram_last.get(gram)
            self._gram_last[gram] = position
            if count >= cfg.ngram_count:
                self._hot += 1
                self._peak = max(self._peak, count)
        self._grams[slot] = gram

        # periodicity: keep comparing with the token one period back; a mismatch looks for a new period
        period = self._period
        if period and self._ring[(position - period) % size] == ident:
            self._run += 1
        elif previous is not None and 0 < position - previous < size - n:
            self._period = position - previous
            self._run = n  # equal n-grams: the last n tokens match the ones one period back
        else:
            self._period = 0
            self._run = 0

        self.tokens = position + 1
        self._in_window += 1
        if self._in_window < cfg.check_tokens:
            return None
        return self._check()

    def _distinct(self, span: int) -> int:
        """Different token types among the last ``span`` tokens (counting stops at ``_MIN_DISTINCT``)."""
        seen: set[int] = set()
        last = self.tokens - 1
        for back in range(min(span, self.tokens)):
            seen.add(self._ring[(last - back) % self._size])
            if len(seen) >= _MIN_DISTINCT:
                break
        return len(seen)

    # ----- one check window

    def _check(self) -> LoopHit | None:
        cfg = self.cfg
        period, run = self._period, self._run
        repeats = (run + period) // period if period else 0
        periodic = bool(period) and run >= cfg.check_tokens and repeats >= cfg.repeats
        frequent = self._hot >= _HOT_SHARE * self._in_window
        looping = (periodic or frequent) and self._novel == 0
        peak = self._peak
        self._in_window = self._novel = self._hot = self._peak = 0
        if not looping:
            self.score = max(0, self.score - _RICH)
            return None
        self.score += _RICH if self._distinct(cfg.check_tokens) >= _MIN_DISTINCT else 1
        if self.score < cfg.persist * _RICH:
            return None
        if periodic:
            return LoopHit(R_TEXT_PERIOD, period, repeats, self.channel)
        return LoopHit(R_TEXT_NGRAM, cfg.ngram, peak, self.channel)


# --------------------------------------------------------------------------- one request


_REASONING_KEYS: Final = ("reasoning_content", "reasoning")
_TEMPLATE_KEYS: Final = ("id", "object", "created", "model", "system_fingerprint")


class StreamWatch:
    """The text detectors of one upstream answer (one per channel), fed with the stream chunks as they pass."""

    def __init__(self, config: TextLoopConfig) -> None:
        self._config = config
        self._detectors: dict[str, TextLoopDetector] = {}
        self._template: dict[str, Any] = {}
        #: the answer is ending on its own (a finish reason was seen) or is none of the guard's business (n > 1)
        self.closed = False
        self.hit: LoopHit | None = None

    @property
    def tokens(self) -> int:
        """Text tokens seen over all channels (the guard's own count, not the engine's)."""
        return sum(d.tokens for d in self._detectors.values())

    def feed(self, data: bytes | None) -> LoopHit | None:
        """Look at one stream chunk (the ``data`` of an SSE event). Returns the hit once."""
        if data is None or self.closed or self.hit is not None:
            return None
        if b'"content"' not in data and b'"reasoning' not in data and b'"finish_reason"' not in data:
            return None
        try:
            obj = json.loads(data)
        except ValueError:
            return None
        choices = obj.get("choices") if isinstance(obj, dict) else None
        if not isinstance(choices, list) or not choices:
            return None
        choice = choices[0]
        if len(choices) > 1 or not isinstance(choice, dict) or choice.get("index") not in (None, 0):
            self.closed = True  # several choices interleave their texts: not judged
            return None
        if not self._template:
            self._template = {k: obj[k] for k in _TEMPLATE_KEYS if k in obj}
        delta = choice.get("delta")
        if not isinstance(delta, dict):
            delta = {}
        found: LoopHit | None = None
        content = delta.get("content")
        if isinstance(content, str) and content:
            found = self._detector(CH_CONTENT).feed(content)
        for key in _REASONING_KEYS:
            reasoning = delta.get(key)
            if isinstance(reasoning, str) and reasoning:
                found = found or self._detector(CH_REASONING).feed(reasoning)
                break
        if choice.get("finish_reason") is not None:
            self.closed = True  # the answer ends anyway; nothing is cut on its last chunk
            return None
        self.hit = found
        return found

    def _detector(self, channel: str) -> TextLoopDetector:
        detector = self._detectors.get(channel)
        if detector is None:
            detector = self._detectors[channel] = TextLoopDetector(self._config, channel)
        return detector

    def final_event(self, gateway_field: Mapping[str, Any] | None) -> bytes:
        """The SSE event that ends a stream the guard cut: an empty delta with a finish reason and the ``gateway`` field."""
        base = dict(self._template)
        base.setdefault("object", "chat.completion.chunk")
        chunk: dict[str, Any] = {**base, "choices": [{"index": 0, "delta": {}, "finish_reason": FINISH_REASON}]}
        if gateway_field is not None:
            chunk["gateway"] = dict(gateway_field)
        return b"data: " + json.dumps(chunk, ensure_ascii=False, separators=(",", ":")).encode("utf-8") + b"\n\n"


@dataclass(frozen=True)
class LoopGuardPlan:
    """What the loop guard does for one request."""

    mode: str
    tools: ToolLoopConfig
    text: TextLoopConfig
    #: final turn after a tool loop: ``keep`` leaves ``tools`` in the request, ``drop`` removes them
    final_turn_tools: str = DEFAULT_FINAL_TURN_TOOLS

    @property
    def enforce(self) -> bool:
        return self.mode == "enforce"

    def check_request(self, body: bytes) -> LoopHit | None:
        """Tool level: the destructive loop in the history of this request, or None.

        A history too short to hold a loop is not parsed (a count of bytes decides).
        """
        if body.count(b'"tool_calls"') < min(self.tools.repeats, self.tools.error_repeats):
            return None
        try:
            parsed = json.loads(body)
        except ValueError:
            return None
        if not isinstance(parsed, dict):
            return None
        return detect_tool_loop(parsed.get("messages"), self.tools)

    def watch(self) -> StreamWatch:
        return StreamWatch(self.text)


def plan_for(resolution: Any) -> LoopGuardPlan | None:
    """A plan for this request, or None when the guard is off (stage off, bypass, raw model, mode ``off``)."""
    if resolution.bypass or not resolution.stages.loopguard:
        return None
    config = resolution.policy.loopguard
    if config.mode == "off":
        return None
    return LoopGuardPlan(
        config.mode,
        ToolLoopConfig(config.tool_repeats, config.tool_error_repeats, config.tool_max_period),
        TextLoopConfig(
            config.text_repeats, config.text_ngram, config.text_ngram_count, config.text_check_tokens, config.text_persist
        ),
        config.final_turn_tools,
    )


# --------------------------------------------------------------------------- what the client is told


def _what(hit: LoopHit) -> str:
    """One sentence on what was found: the rule's numbers. Never a tool name, an argument, a result or a piece of text."""
    if hit.rule == R_TOOL_ERROR:
        return (
            f"Derselbe Werkzeugaufruf wurde {hit.repeats}-mal in Folge unverändert gesendet, obwohl er jedes Mal mit "
            "einem Fehler beantwortet wurde."
        )
    if hit.rule == R_TOOL_REPEAT:
        return f"Derselbe Werkzeugaufruf hat {hit.repeats}-mal in Folge dasselbe Ergebnis geliefert."
    if hit.rule == R_TOOL_CYCLE:
        return (
            f"Eine Folge von {hit.period} Schritten wurde {hit.repeats}-mal mit denselben Ergebnissen wiederholt, "
            "ohne dass sich der Zustand geändert hat."
        )
    if hit.rule == R_TEXT_PERIOD:
        return f"Die Ausgabe ({hit.channel}) wiederholt wörtlich denselben Block ({hit.repeats} Wiederholungen)."
    return f"Die Ausgabe ({hit.channel}) besteht nur noch aus bereits vielfach wiederholten Passagen."


def describe(hit: LoopHit) -> str:
    """The message for the client. In the style of the tool guard's texts.

    Names the rule and the numbers. Never a tool name, an argument, a result or a piece of the text.
    """
    if hit.rule == R_TOOL_ERROR:
        advice = "Ändere den Aufruf, nutze ein anderes Werkzeug oder antworte ohne Werkzeug und nenne das Hindernis."
    elif hit.rule == R_TOOL_REPEAT:
        advice = "Das Ergebnis ändert sich nicht mehr. Arbeite mit dem vorhandenen Ergebnis weiter oder ändere das Vorgehen."
    elif hit.rule == R_TOOL_CYCLE:
        advice = "Brich den Kreis ab: ändere das Vorgehen oder antworte ohne Werkzeug und nenne das Hindernis."
    else:
        advice = "Die Generierung wurde beendet. Stelle die Anfrage neu oder ändere sie."
    return f"Fehler: Schleife erkannt ({hit.rule}). {_what(hit)} {advice}"


# --------------------------------------------------------------------------- final turn after a tool loop


def final_turn_note(hit: LoopHit) -> str:
    """What the model is told in the final turn (last message of the upstream request). Rule and numbers only."""
    return (
        f"Hinweis des Gateways: Schleife erkannt ({hit.rule}). {_what(hit)} "
        "Es werden keine weiteren Werkzeugaufrufe ausgeführt. Rufe kein Werkzeug mehr auf. "
        "Antworte jetzt als Text: Fasse den erreichten Stand zusammen und nenne, was dich blockiert."
    )


def final_turn_fallback(hit: LoopHit) -> str:
    """The text of a final turn in which the model said nothing and only called a tool again (the call is removed)."""
    return (
        f"Fehler: Schleife erkannt ({hit.rule}). {_what(hit)} "
        "Das Modell hat auch im abschließenden Zug ohne Werkzeuge keinen Text geliefert, sondern erneut ein Werkzeug "
        "aufgerufen. Der Aufruf wurde nicht zugestellt."
    )


_TOOL_KEYS: Final = ("tools", "tool_choice", "parallel_tool_calls", "functions", "function_call")


def final_turn_body(body: bytes, hit: LoopHit, *, tools: str = DEFAULT_FINAL_TURN_TOOLS) -> bytes | None:
    """The upstream request of the final turn, or None when ``body`` is not a chat request that can be rewritten.

    ``keep``: ``tool_choice`` becomes ``"none"`` and ``tools`` stay. vLLM and SGLang parse no tool call under ``none``;
    vLLM keeps the tool definitions in the prompt, so its prefix cache stays valid. ``drop``: ``tools`` go, and ``tool_choice``
    with them, because a ``tool_choice`` without ``tools`` is a request error for strict servers. In both cases the
    history stays as the client sent it and the note is appended as the last message, with the role ``user``: a
    ``system`` message in the middle of a conversation is rejected or moved by several chat templates.
    """
    try:
        parsed = json.loads(body)
    except ValueError:
        return None
    if not isinstance(parsed, dict) or not isinstance(parsed.get("messages"), list):
        return None
    if tools == "drop":
        for key in _TOOL_KEYS:
            parsed.pop(key, None)
    else:
        if "tools" in parsed:
            parsed["tool_choice"] = "none"
        if "functions" in parsed:  # the predecessor of ``tools``
            parsed["function_call"] = "none"
    parsed["messages"] = [*parsed["messages"], {"role": "user", "content": final_turn_note(hit)}]
    return json.dumps(parsed, ensure_ascii=False).encode("utf-8")


_CALL_FINISH: Final = ("tool_calls", "function_call")


class FinalTurnFilter:
    """The answer of a final turn on its way to the client: no tool call gets through, the turn ends as text.

    With ``tool_choice: "none"`` an engine that honours it sends none, and this filter changes nothing (the bytes
    stay as they came). It is the safeguard for an engine that does not. A removed call is counted (``removed``);
    nothing is repaired, nothing is asked again. Should the answer consist of the call alone, the fallback text
    takes its place, so the client never gets an empty turn.
    """

    def __init__(self, hit: LoopHit) -> None:
        self.removed = 0
        self.fallback_used = False
        self._fallback = final_turn_fallback(hit)
        self._seen: set[tuple[int, int]] = set()
        self._text = False

    def _strip(self, holder: dict[str, Any], choice_index: int) -> bool:
        """Remove the tool calls of a ``delta`` or ``message``. True when there was something to remove."""
        found = False
        calls = holder.pop("tool_calls", None)
        if isinstance(calls, list):
            for position, call in enumerate(calls):
                index = call.get("index") if isinstance(call, dict) else None
                self._seen.add((choice_index, index if isinstance(index, int) else position))
            found = bool(calls)
        if holder.pop("function_call", None) is not None:
            self._seen.add((choice_index, -1))
            found = True
        self.removed = len(self._seen)
        return found

    def chunk(self, data: bytes) -> dict[str, Any] | bytes | None:
        """One stream chunk. The same bytes when nothing changed, the rewritten chunk, or None when nothing is left."""
        try:
            obj = json.loads(data)
        except ValueError:
            return data
        choices = obj.get("choices") if isinstance(obj, dict) else None
        if not isinstance(choices, list):
            return data
        changed = False
        left = bool(obj.get("usage"))
        for position, choice in enumerate(choices):
            if not isinstance(choice, dict):
                continue
            delta = choice.get("delta")
            if not isinstance(delta, dict):
                delta = {}
            changed = self._strip(delta, position) or changed
            if isinstance(delta.get("content"), str) and delta["content"]:
                self._text = True
            finish = choice.get("finish_reason")
            if finish in _CALL_FINISH:
                choice["finish_reason"] = FINISH_REASON
                changed = True
            if finish is not None and self.removed and not self._text:
                choice["delta"] = {**delta, "content": self._fallback}
                self._text = self.fallback_used = changed = True
            left = left or finish is not None or any(v not in (None, "") for k, v in delta.items() if k != "role")
        if not changed:
            return data
        return obj if left else None

    def body(self, raw: bytes) -> bytes:
        """A finished answer (non-stream). The same bytes when it carries no tool call."""
        if b'"tool_calls"' not in raw and b'"function_call"' not in raw:
            return raw
        try:
            obj = json.loads(raw)
        except ValueError:
            return raw
        choices = obj.get("choices") if isinstance(obj, dict) else None
        if not isinstance(choices, list):
            return raw
        changed = False
        for position, choice in enumerate(choices):
            message = choice.get("message") if isinstance(choice, dict) else None
            if not isinstance(message, dict):
                continue
            stripped = self._strip(message, position)
            if choice.get("finish_reason") in _CALL_FINISH:
                choice["finish_reason"] = FINISH_REASON
                stripped = True
            content = message.get("content")
            if stripped and self.removed and not (isinstance(content, str) and content.strip()):
                message["content"] = self._fallback
                self.fallback_used = True
            changed = changed or stripped
        return json.dumps(obj, ensure_ascii=False).encode("utf-8") if changed else raw


def error_body(request_id: str, hit: LoopHit) -> dict[str, Any]:
    """The error answer for a loop that cannot end as a regular answer (HTTP 422, or an error event in a stream):
    a looping text under the JSON guard, where no document can be delivered, and a tool loop whose request cannot
    be rewritten into a final turn."""
    return {
        "error": {
            "message": describe(hit),
            "type": ERROR_TYPE,
            "code": ERROR_CODE,
            "request_id": request_id,
            "retryable": False,
        },
        "gateway": {"loop_break": {**hit.as_dict(), "action": ACTION_REJECT}},
    }
