"""SSE parser, heartbeat and error event (DESIGN.md (b), streaming rules 8 and 9)."""

from __future__ import annotations

import json
import random

import pytest

from gateway.transport.sse import HEARTBEAT, SseParser, error_event, error_object

STREAM = (
    b'data: {"a":1}\n\n'
    b": comment\n\n"
    b'event: ping\ndata: {"b":2}\n\n'
    b"data: line one\ndata: line two\n\n"
    b"data: [DONE]\n\n"
)


def parse_all(chunks: list[bytes]):
    parser = SseParser()
    events = []
    for chunk in chunks:
        events.extend(parser.feed(chunk))
    tail = parser.finish()
    return events, tail, parser


def test_events_are_complete_and_keep_their_exact_bytes():
    events, tail, _ = parse_all([STREAM])
    assert tail is None
    assert [e.raw for e in events] == [
        b'data: {"a":1}\n\n',
        b": comment\n\n",
        b'event: ping\ndata: {"b":2}\n\n',
        b"data: line one\ndata: line two\n\n",
        b"data: [DONE]\n\n",
    ]
    assert events[0].data == b'{"a":1}'
    assert events[1].comment_only and events[1].data is None
    assert events[2].event == "ping"
    assert events[3].data == b"line one\nline two"
    assert [e.is_done for e in events] == [False, False, False, False, True]


@pytest.mark.parametrize("newline", [b"\n", b"\r\n", b"\r"])
def test_all_three_line_terminators(newline):
    stream = b"data: x" + newline + newline + b"data: [DONE]" + newline + newline
    events, tail, _ = parse_all([stream])
    # a lone CR at the very end could still be the first half of CRLF: that last event comes with the end of the body
    last = tail if tail is not None else events[-1]
    assert last.is_done
    assert b"".join(e.raw for e in [*events, *([tail] if tail else [])]) == stream


def test_an_event_is_held_back_until_it_is_complete():
    parser = SseParser()
    assert parser.feed(b'data: {"a"') == []
    assert parser.pending == len(b'data: {"a"')
    assert parser.feed(b":1}\n") == []
    events = parser.feed(b"\n")
    assert [e.raw for e in events] == [b'data: {"a":1}\n\n'] and parser.pending == 0


def test_crlf_split_across_chunks_is_one_terminator():
    events, _, _ = parse_all([b"data: x\r", b"\n\r", b"\ndata: y\r\n\r\n"])
    assert [e.raw for e in events] == [b"data: x\r\n\r\n", b"data: y\r\n\r\n"]


def test_concatenated_events_equal_the_input_for_any_chunking():
    rng = random.Random(7)
    for _ in range(200):
        cuts = sorted(rng.sample(range(1, len(STREAM)), rng.randint(1, 12)))
        pieces = [STREAM[a:b] for a, b in zip([0, *cuts], [*cuts, len(STREAM)])]
        events, tail, _ = parse_all(pieces)
        assert tail is None
        assert b"".join(e.raw for e in events) == STREAM
        assert len(events) == 5


def test_trailing_incomplete_event_is_handed_on_at_the_end():
    events, tail, parser = parse_all([b"data: a\n\ndata: [DONE]"])
    assert len(events) == 1
    assert tail is not None and tail.raw == b"data: [DONE]" and tail.is_done
    assert parser.pending == 0


def test_blank_lines_between_events_do_not_break_anything():
    events, tail, _ = parse_all([b"\n\ndata: a\n\n\n"])
    assert b"".join(e.raw for e in events) == b"\n\ndata: a\n\n\n"
    assert [e.data for e in events if e.data is not None] == [b"a"]
    assert tail is None


def test_done_marker_needs_the_data_field():
    events, _, _ = parse_all([b'data: {"x":"[DONE]"}\n\n', b": [DONE]\n\n", b"data:[DONE]\n\n"])
    assert [e.is_done for e in events] == [False, False, True]


def test_heartbeat_is_a_comment_event():
    events, _, _ = parse_all([HEARTBEAT])
    assert len(events) == 1 and events[0].comment_only and events[0].raw == HEARTBEAT


def test_error_event_has_the_documented_shape():
    raw = error_event("req-1", "gateway: upstream connection lost (TimeoutError: ETIMEDOUT)")
    assert raw.startswith(b"data: ") and raw.endswith(b"\n\n") and raw.isascii()
    payload = json.loads(raw[len(b"data: ") :])
    assert payload == {
        "error": {
            "message": "gateway: upstream connection lost (TimeoutError: ETIMEDOUT)",
            "type": "gateway_upstream_error",
            "code": "upstream_lost",
            "request_id": "req-1",
            "retryable": True,
        }
    }
    assert error_object("req-1", "x")["error"]["code"] == "upstream_lost"
    # the parser sees one complete event
    events, _, _ = parse_all([raw])
    assert len(events) == 1 and events[0].data is not None


def test_non_ascii_text_cannot_break_the_event_framing():
    raw = error_event("r", "umlaut ä and a newline\nin the message")
    assert raw.count(b"\n\n") == 1 and raw.endswith(b"\n\n")
