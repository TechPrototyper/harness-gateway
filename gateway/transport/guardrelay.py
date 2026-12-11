"""Transport glue of the tool guard (AP-05, DESIGN.md (b) streaming rules 4 and 5, 11).

``GuardRelayMixin`` is mixed into the request flow of ``gateway.transport.proxy``. It takes over
the relaying of an answer when a ``ToolGuardPlan`` is armed (stage on, request offers tools) and the
upstream answered 200. Everything that decides about a call lives in ``gateway.stages.toolguard``;
this module only moves bytes:

* **Stream.** Text, reasoning and heartbeat go through at once, exactly as without the guard.
  From the first tool-call delta on, the deltas and the chunks that follow (finish reason, usage)
  are held. At the end of the answer the guard decides:

  - valid: the held events go out unchanged (byte for byte), then ``[DONE]``;
  - repairable: one complete, repaired tool-call chunk replaces the held deltas;
  - invalid, retries left: the held events are dropped, the faulty turn and a tool error message
    are appended to the request, the model is asked again and its stream continues in the same
    client stream (text already sent stays; a repeated role chunk is dropped);
  - invalid, retries used up: an error event ``gateway_tool_call_invalid`` ends the stream
    (without ``[DONE]``). Before the first byte, in the non-stream case, it is HTTP 422.

  A faulty call never leaves the gateway. Heartbeats keep running while the retry waits.
* **Body (no stream).** The answer is read whole (small), checked, and sent corrected or unchanged
  with the ``gateway`` annotation.
* ``usage`` is summed over all attempts. Notes about retries and repairs go into the ``gateway``
  extension field and the log, never into ``content``.
* With error-free traffic the guard costs no upstream call and no body parse: chunks without a
  tool-call delta are not parsed at all.
"""

from __future__ import annotations

import json
import re
import time
from collections.abc import AsyncIterator
from typing import TYPE_CHECKING, Any, Final

import anyio

from gateway.optout import build_annotation, insert_gateway_field
from gateway.stages.toolguard import (
    ERROR_CODE,
    ERROR_TYPE,
    ChunkInfo,
    Decision,
    GuardSession,
    StreamedCalls,
    ToolGuardPlan,
    call_to_json,
    calls_from_message,
    inspect_chunk,
    repaired_stream_events,
    with_usage,
)
from gateway.transport.sse import SseEvent, SseParser, error_event
from gateway.transport.upstream import (
    UpstreamFailure,
    classify_upstream_error,
    header_value,
)

if TYPE_CHECKING:  # pragma: no cover
    from gateway.optout import Annotation, Resolution
    from gateway.runtime import GatewayState
    from gateway.transport.registry import RequestRecord

#: An httpcore response (``gateway.transport.upstream``). Not imported here: only the transport modules
#: on the allow-list of ``tests/test_retrieve.py`` may import a network library.
_Response = Any
_TERMINAL: Final = re.compile(rb'"finish_reason"\s*:\s*"|"usage"\s*:\s*\{')
#: Text sent to the client before a faulty call is remembered (unparsed) so that the retry request can
#: carry it in the assistant turn. This bounds a note in memory, not the generation: past the bound the
#: retry turn simply carries less of the earlier text.
_REMEMBER_BYTES: Final = 2_000_000
_DONE_RAW: Final = b"data: [DONE]\n\n"


async def _one(data: bytes) -> AsyncIterator[bytes]:
    yield data


def _event_of(raw: bytes) -> SseEvent:
    """An SSE event for bytes the guard built itself (``data: ...`` plus blank line)."""
    return SseEvent(raw=raw, data=raw[len(b"data: ") : -2], event=None, comment_only=False)


class _Attempt:
    """What one upstream answer has shown so far."""

    def __init__(self) -> None:
        self.calls = StreamedCalls()
        self.held: list[tuple[SseEvent, ChunkInfo | None]] = []
        self.content: list[str] = []
        self.finish: str | None = None
        self.usage: Any = None
        self.done: SseEvent | None = None
        self.holding = False  # from the first tool-call delta (or in a retry) on, terminal chunks wait
        self.sent: list[bytes] = []  # chunks forwarded at once (not parsed), kept for the retry turn
        self._sent_bytes = 0

    def remember(self, data: bytes) -> None:
        if self._sent_bytes < _REMEMBER_BYTES:
            self.sent.append(data)
            self._sent_bytes += len(data)

    def text(self) -> str | None:
        """The ``content`` already sent to the client in this answer, plus what was parsed while holding."""
        parts: list[str] = []
        for data in self.sent:
            if b'"content"' in data:
                info = inspect_chunk(data)
                if info is not None and info.content:
                    parts.append(info.content)
        parts.extend(self.content)
        return "".join(parts) or None

    def absorb(self, info: ChunkInfo | None) -> None:
        if info is None:
            return
        if info.finish_reason:
            self.finish = info.finish_reason
        if info.usage:
            self.usage = info.usage
        if info.content:
            self.content.append(info.content)


class GuardRelayMixin:
    """Relay methods of ``_Flow`` for an armed tool guard. Attributes come from ``_Flow``."""

    gw: GatewayState
    rec: RequestRecord
    rid: str
    resolution: Resolution | None
    annotation: Annotation | None
    heartbeat_enabled: bool
    guard: ToolGuardPlan | None
    reason: str
    _chunks: int

    # ------------------------------------------------------------------ shared

    async def _open_attempt(self, body: bytes) -> _Response:
        headers = self._upstream_headers(content_length=len(body))  # type: ignore[attr-defined]
        return await self.gw.upstream.open(
            self.rec.method, self._target(), headers, _one(body)  # type: ignore[attr-defined]
        )

    def _log_guard(self, session: GuardSession, decision: Decision, *, stream: bool) -> None:
        if decision.kind == "pass" and not decision.calls:
            return  # an answer without tool calls is not the guard's business
        self.gw.metrics.inc("gw_toolguard_total", decision=decision.kind)
        for kind in decision.kinds:
            self.gw.metrics.inc("gw_toolguard_faults_total", kind=kind)
        if decision.kind == "pass":
            return
        # names of kinds and repair steps only: never a tool name, an argument or a text
        self.gw.log.emit(
            "toolguard",
            self.rid,
            decision=decision.kind,
            attempt=session.attempts,
            retries=session.retries,
            calls=len(decision.calls),
            repaired=decision.repaired,
            kinds=list(decision.kinds),
            steps=list(decision.steps),
            mode=session.plan.mode,
            stream=stream,
        )

    def _finish_annotation(self, session: GuardSession) -> None:
        if self.annotation is not None and self.resolution is not None:
            self.annotation = build_annotation(
                self.resolution, attempts=session.attempts, repairs=session.repairs, retries=session.retries
            )

    def _retry_failed(self, failure: UpstreamFailure, stage: str) -> None:
        self.reason = "upstream_connect_error" if stage.startswith("retry/connect") else "upstream_read_error"
        self._log_upstream_error(stage, failure)  # type: ignore[attr-defined]

    # ------------------------------------------------------------------ stream

    async def _relay_guarded_stream(self, resp: _Response) -> None:
        assert self.guard is not None
        await self._start(resp.status, self._response_headers(resp, keep_length=False))  # type: ignore[attr-defined]
        session = self.guard.session()
        async with anyio.create_task_group() as group:
            ticker = anyio.CancelScope()
            if self.heartbeat_enabled:
                group.start_soon(self._heartbeat, ticker)  # type: ignore[attr-defined]
            try:
                await self._guard_stream_attempts(resp, session)
            finally:
                ticker.cancel()
        await self._end_body()  # type: ignore[attr-defined]

    async def _guard_stream_attempts(self, first: _Response, session: GuardSession) -> None:
        current = first
        owned: _Response | None = None
        try:
            while True:
                attempt = await self._consume_stream(current, session)
                if attempt is None:
                    return  # upstream failed: the error event is out
                session.add_usage(attempt.usage)
                decision = session.decide(
                    attempt.calls.calls(), finish_reason=attempt.finish, content=attempt.text() if attempt.calls else None
                )
                self._log_guard(session, decision, stream=True)
                if decision.kind in {"pass", "repair"}:
                    await self._deliver_stream(attempt, decision, session)
                    return
                if decision.kind == "reject":
                    self.reason = "toolguard_rejected"
                    await self._flush_held(annotate=False)  # type: ignore[attr-defined]
                    await self._write(  # type: ignore[attr-defined]
                        error_event(self.rid, decision.message, code=ERROR_CODE, error_type=ERROR_TYPE, retryable=False)
                    )
                    return
                # retry: the held events of the faulty answer are dropped
                if owned is not None:
                    await owned.aclose()
                    owned = None
                try:
                    current = owned = await self._open_attempt(decision.request)
                except anyio.get_cancelled_exc_class():
                    raise
                except Exception as exc:  # noqa: BLE001 - reported to the client as an error event
                    failure = classify_upstream_error(exc)
                    self._retry_failed(failure, "retry/connect")
                    await self._write(error_event(self.rid, failure.message))  # type: ignore[attr-defined]
                    return
                if current.status != 200 or "text/event-stream" not in header_value(current, "content-type").lower():
                    self.reason = "toolguard_retry_failed"
                    self.gw.log.emit("toolguard_retry_failed", self.rid, upstream_status=current.status)
                    await self._write(  # type: ignore[attr-defined]
                        error_event(
                            self.rid,
                            f"gateway: the upstream answered the tool-call retry with HTTP {current.status}",
                            code="upstream_error",
                        )
                    )
                    return
        finally:
            if owned is not None:
                with anyio.CancelScope(shield=True):
                    try:
                        await owned.aclose()
                    except Exception as exc:  # noqa: BLE001
                        self.gw.log.emit("close_error", self.rid, cls=type(exc).__name__, err=repr(exc)[:200])

    async def _consume_stream(self, resp: _Response, session: GuardSession) -> _Attempt | None:
        """Read one upstream stream to its end.

        None: the client has its end already. Either the upstream failed (error event), or the loop guard closed the
        stream (finish reason, ``gateway.loop_break``, ``[DONE]``); tool-call deltas held at that moment are dropped.
        """
        rec = self.rec
        watch = self._loop_watch()  # type: ignore[attr-defined]
        attempt = _Attempt()
        attempt.holding = session.attempts > 1  # a retry's terminal chunks carry the summed usage: they wait too
        parser = SseParser()
        try:
            async for chunk in resp.stream:
                self._chunks += 1
                if rec.t_first_byte is None:
                    self.gw.log.emit("first_byte", self.rid, status=resp.status, ttfb_s=round(time.time() - rec.t_recv, 3))
                rec.mark_upstream_bytes(len(chunk))
                for event in parser.feed(chunk):
                    rec.note_sse_event(event.data)  # watchdog RUNAWAY count (AP-03): bytes only, never text
                    if self._loop_text(watch, event):  # type: ignore[attr-defined]
                        self._finish_annotation(session)
                        await self._loop_end_stream(watch)  # type: ignore[attr-defined]
                        return None
                    await self._guard_event(event, attempt, session)
                if attempt.done is not None:
                    break
            else:
                tail = parser.finish()
                if tail is not None:
                    rec.note_sse_event(tail.data)
                    await self._guard_event(tail, attempt, session)
        except anyio.get_cancelled_exc_class():
            raise
        except Exception as exc:  # noqa: BLE001 - upstream died, was reset, or hit the kernel keepalive limit
            failure = classify_upstream_error(exc)
            self.reason = "upstream_read_error"
            self._log_upstream_error("read", failure, pending=parser.pending)  # type: ignore[attr-defined]
            await self._flush_held(annotate=False)  # type: ignore[attr-defined]
            await self._write(error_event(self.rid, failure.message))  # type: ignore[attr-defined]
            return None
        return attempt

    async def _guard_event(self, event: SseEvent, attempt: _Attempt, session: GuardSession) -> None:
        assert self.guard is not None
        if event.comment_only or event.data is None:
            await self._write(event.raw)  # type: ignore[attr-defined]
            return
        if event.is_done:
            attempt.done = event
            return
        data = event.data
        if not attempt.holding and b'"tool_calls"' in data:
            if not self.guard.active:
                await self._emit(event)  # type: ignore[attr-defined]
                return
            info = inspect_chunk(data)
            if info is not None and info.tool_calls:
                attempt.holding = True
                attempt.calls.feed(info.tool_calls)
                attempt.held.append((event, info))
                attempt.absorb(info)
                return
        if attempt.holding:
            info = inspect_chunk(data)
            if info is not None and info.tool_calls:
                attempt.calls.feed(info.tool_calls)
                attempt.held.append((event, info))
                attempt.absorb(info)
                return
            if _TERMINAL.search(data):
                attempt.held.append((event, info))
                attempt.absorb(info)
                return
            if session.attempts > 1:
                if info is not None and info.role_only:
                    return  # the first chunk of a retry repeats the role: the client has it already
                attempt.absorb(info)
        else:
            attempt.remember(data)
        await self._emit(event)  # type: ignore[attr-defined]

    async def _deliver_stream(self, attempt: _Attempt, decision: Decision, session: GuardSession) -> None:
        total = session.usage_for_client() if session.attempts > 1 else None
        outgoing: list[SseEvent] = []
        if decision.kind == "repair":
            chunks = [info for _, info in attempt.held if info is not None]
            assert chunks, "a repair needs the held tool-call chunks"
            outgoing = [_event_of(raw) for raw in repaired_stream_events(chunks, decision.calls, total)]
        else:
            for event, _info in attempt.held:
                raw = event.raw
                if total is not None and event.data is not None:
                    replaced = with_usage(event.data, total)
                    if replaced is not None:
                        raw = replaced
                outgoing.append(event if raw is event.raw else _event_of(raw))
        for event in outgoing:
            await self._emit(event)  # type: ignore[attr-defined]
        self._finish_annotation(session)
        if attempt.done is not None:
            await self._emit(attempt.done)  # type: ignore[attr-defined]
            return
        # The body ended cleanly but without [DONE]: same rule as without the guard.
        await self._flush_held(annotate=False)  # type: ignore[attr-defined]
        failure = UpstreamFailure("no_done", "IncompleteStream", None, "stream ended without [DONE]")
        self.reason = "upstream_no_done"
        self._log_upstream_error("read", failure, pending=0)  # type: ignore[attr-defined]
        await self._write(  # type: ignore[attr-defined]
            error_event(self.rid, "gateway: upstream ended the stream without [DONE]", code="upstream_incomplete")
        )

    # ------------------------------------------------------------------ body

    async def _read_json_body(self, resp: _Response, *, retry: bool) -> bytes | None:
        """The whole body of an answer. None: the upstream failed and the client has been answered."""
        rec = self.rec
        parts: list[bytes] = []
        try:
            async for chunk in resp.stream:
                self._chunks += 1
                if rec.t_first_byte is None:
                    self.gw.log.emit("first_byte", self.rid, status=resp.status, ttfb_s=round(time.time() - rec.t_recv, 3))
                rec.mark_upstream_bytes(len(chunk))
                parts.append(chunk)
        except anyio.get_cancelled_exc_class():
            raise
        except Exception as exc:  # noqa: BLE001 - nothing sent yet: a clean 502 is still possible
            failure = classify_upstream_error(exc)
            self.reason = "upstream_read_error"
            self._log_upstream_error("retry/read" if retry else "read", failure)  # type: ignore[attr-defined]
            await self._send_error_json(502, failure.message_before_response)  # type: ignore[attr-defined]
            return None
        return b"".join(parts)

    async def _send_buffered(self, resp: _Response, body: bytes) -> None:
        headers = list(self._response_headers(resp, keep_length=False))  # type: ignore[attr-defined]
        headers.append((b"content-length", str(len(body)).encode("ascii")))
        await self._start(resp.status, headers)  # type: ignore[attr-defined]
        await self._write(body)  # type: ignore[attr-defined]
        await self._end_body()  # type: ignore[attr-defined]

    async def _relay_guarded_json(self, resp: _Response) -> None:
        assert self.guard is not None
        session = self.guard.session()
        current = resp
        owned: _Response | None = None
        try:
            while True:
                body = await self._read_json_body(current, retry=owned is not None)
                if body is None:
                    return
                outcome = await self._judge_body(body, session)
                if isinstance(outcome, bytes):
                    self._finish_annotation(session)
                    if self.pseudo is not None:  # type: ignore[attr-defined]
                        outcome = self.pseudo.unmask_body(outcome)  # type: ignore[attr-defined]
                    try:
                        outcome = (
                            insert_gateway_field(outcome, self._annotation_value())  # type: ignore[attr-defined]
                            if self.annotation is not None
                            else outcome
                        )
                    except ValueError:
                        pass  # not a JSON object: forwarded as it came
                    await self._send_buffered(current, outcome)
                    return
                if outcome.kind == "reject":
                    self.reason = "toolguard_rejected"
                    await self._send_error_json(  # type: ignore[attr-defined]
                        422, outcome.message, code=ERROR_CODE, error_type=ERROR_TYPE, retryable=False
                    )
                    return
                if owned is not None:
                    await owned.aclose()
                    owned = None
                try:
                    current = owned = await self._open_attempt(outcome.request)
                except anyio.get_cancelled_exc_class():
                    raise
                except Exception as exc:  # noqa: BLE001 - nothing sent yet: a clean 502
                    failure = classify_upstream_error(exc)
                    self._retry_failed(failure, "retry/connect")
                    await self._send_error_json(502, failure.message_before_response)  # type: ignore[attr-defined]
                    return
                if current.status != 200:
                    # an error answer to the retry: tell the client what the upstream said
                    self.reason = "toolguard_retry_failed"
                    self.gw.log.emit("toolguard_retry_failed", self.rid, upstream_status=current.status)
                    error_body = await self._read_json_body(current, retry=True)
                    if error_body is not None:
                        await self._send_buffered(current, error_body)
                    return
        finally:
            if owned is not None:
                with anyio.CancelScope(shield=True):
                    try:
                        await owned.aclose()
                    except Exception as exc:  # noqa: BLE001
                        self.gw.log.emit("close_error", self.rid, cls=type(exc).__name__, err=repr(exc)[:200])

    async def _judge_body(self, body: bytes, session: GuardSession) -> bytes | Decision:
        """The body to deliver (bytes), or the decision to retry or reject."""
        assert self.guard is not None
        if b'"tool_calls"' not in body and session.attempts == 1:
            return body  # error-free traffic without tool calls: not parsed, not touched
        try:
            obj = json.loads(body)
        except ValueError:
            return body
        choices = obj.get("choices") if isinstance(obj, dict) else None
        choice = choices[0] if isinstance(choices, list) and choices and isinstance(choices[0], dict) else None
        if choice is None:
            return body
        session.add_usage(obj.get("usage"))
        message = choice.get("message") if isinstance(choice.get("message"), dict) else {}
        calls = calls_from_message(message) if self.guard.active else []
        decision = session.decide(
            calls,
            finish_reason=choice.get("finish_reason") if isinstance(choice.get("finish_reason"), str) else None,
            content=message.get("content") if isinstance(message.get("content"), str) else None,
        )
        self._log_guard(session, decision, stream=False)
        if decision.kind in {"retry", "reject"}:
            return decision
        changed = False
        if decision.kind == "repair":
            raw_calls = message.get("tool_calls")
            if isinstance(raw_calls, list):
                for fixed in decision.calls:
                    if fixed.index < len(raw_calls) and isinstance(raw_calls[fixed.index], dict):
                        entry = call_to_json(fixed)
                        target = raw_calls[fixed.index]
                        target["function"] = {**(target.get("function") or {}), **entry["function"]}
                        if not target.get("id"):
                            target["id"] = entry["id"]
                changed = True
        if session.attempts > 1:
            total = session.usage_for_client()
            if total is not None:
                obj["usage"] = total
            changed = True
        return json.dumps(obj, ensure_ascii=False).encode("utf-8") if changed else body
