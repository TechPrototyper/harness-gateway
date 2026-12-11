"""Pass-through of ``/v1/*`` (DESIGN.md (b), 'Streaming').

This is the transport core. Apart from one hook it contains no policy, no guards, no injection: a
request goes to LiteLLM as it came, the answer comes back as it came. The hook is the opt-out
protocol (AP-04, ``gateway.optout``) on ``POST /v1/chat/completions``: the body is read as a whole
(a chat body is a small JSON document), the ``gateway`` member is cut out, headers and field are
resolved against the client policy, and the answer carries ``X-Gateway-Applied`` / ``X-Gateway-Model``
plus, next to ``usage``, the ``gateway`` extension field (last stream chunk or response body).
``X-Gateway-*`` request headers are consumed here and never reach the upstream. ``Authorization``
goes on unchanged unless the service-key mode is on (``Settings.service_key_secret``): then every request must
authenticate at the gateway first (401), and every request goes upstream with the gateway's service key instead of
the client's (503 when that key is unusable); see ``docs/dienstschluessel.md``. All other
``/v1/*`` requests are streamed through untouched. The transport properties:

* request and response bodies are streamed, never buffered as a whole (multipart uploads and
  chat bodies pass byte for byte);
* no time limit on reading or writing; only the connection setup is bounded;
* an SSE answer is cut into complete events, sent on immediately, and always ends explicitly:
  with ``data: [DONE]`` or with an error event. A heartbeat comment is sent while the upstream
  is silent. Gateway notes never go into ``content``;
* no answer is ever ended because of its size. The one stage that ends a generation is the loop guard
  (``gateway.stages.loopguard``, mode ``enforce``: a looping stream is closed, a tool loop gets one final turn
  without tools), and it does so for a rule about what is produced:
  the same tool step again and again, or text that repeats itself word for word;
* before the first response byte an upstream failure becomes HTTP 502 with the error object;
* a client that leaves closes the upstream connection at once (frees the engine slot);
* every failure leaves exactly one ``*_error`` line in the log, with request id, stage, class,
  errno, bytes and seconds since the last byte;
* while draining (SIGTERM) new requests get 503, running ones end regularly.
"""

from __future__ import annotations

import dataclasses
import json
import re
import time
import uuid
from collections.abc import AsyncIterator
from typing import TYPE_CHECKING, Any, Final
from urllib.parse import quote

import anyio
import httpcore

from gateway.auth import bearer_token
from gateway.optout import (
    GATEWAY_REQUEST_HEADERS,
    H_CLIENT_ID,
    InjectOutcome,
    JsonguardStats,
    OptOutError,
    Resolution,
    build_annotation,
    insert_gateway_field,
    process_request,
    response_headers,
)
from gateway.policy import CLIENT_ID_PATTERN
from gateway.stages import jsonguard, loopguard
from gateway.stages.pseudo import Prepared, PseudoError
from gateway.stages.pseudo.mask import session_key
from gateway.stages.pseudo.taint import PERSISTENT_REASONS, derive_request_taint
from gateway.stages.toolguard import ToolGuardPlan, plan_for
from gateway.transport.guardrelay import GuardRelayMixin
from gateway.transport.registry import RequestRecord
from gateway.transport.sse import HEARTBEAT, SseEvent, SseParser, error_event, error_object
from gateway.transport.upstream import (
    UpstreamFailure,
    classify_upstream_error,
    expected_keepalive,
    header_value,
    read_keepalive,
    socket_of,
)

if TYPE_CHECKING:
    from gateway.runtime import GatewayState

#: Hop-by-hop headers never travel (RFC 9110, 7.6.1).
HOP_BY_HOP: Final = frozenset(
    {
        "connection",
        "keep-alive",
        "proxy-authenticate",
        "proxy-authorization",
        "proxy-connection",
        "te",
        "trailer",
        "trailers",
        "transfer-encoding",
        "upgrade",
    }
)
#: Dropped on the way up: Host (the client sets its own), Expect, Accept-Encoding (replaced by
#: ``identity`` so that SSE can be parsed), X-Request-Id (replaced by the gateway's id).
REQUEST_DROP: Final = HOP_BY_HOP | {"host", "expect", "accept-encoding", "x-request-id"}
#: Dropped on the way down: the server frames the answer itself and sets its own date.
RESPONSE_DROP: Final = HOP_BY_HOP | {"date", "server", "x-request-id"}

PROXIED_METHODS: Final = ["GET", "POST", "PUT", "PATCH", "DELETE", "OPTIONS", "HEAD"]

_RID_BAD: Final = re.compile(r"[^A-Za-z0-9._:-]")
_CLIENT_ID: Final = re.compile(CLIENT_ID_PATTERN)
#: A stream chunk that can be the last one: it carries a finish reason or the usage object.
_TERMINAL_CHUNK: Final = re.compile(rb'"finish_reason"\s*:\s*"|"usage"\s*:\s*\{')
CHAT_COMPLETIONS_PATH: Final = "/v1/chat/completions"


class GatewayAbort(Exception):
    """Raised to cut the client connection after a failure in the middle of a non-SSE body.

    The failure is already logged. The server logger filter (gateway.server) keeps this exception
    out of the traceback log, since the JSONL line is the record.
    """


class _ClientGone(Exception):
    """The client disconnected while its request body was still being read."""


def request_id_from(headers: list[tuple[bytes, bytes]]) -> str:
    for name, value in headers:
        if name == b"x-request-id":
            cleaned = _RID_BAD.sub("", value.decode("latin-1").strip())[:64]
            if cleaned:
                return cleaned
    return "gw-" + time.strftime("%H%M%S") + "-" + uuid.uuid4().hex[:8]


def expects_done_marker(path: str) -> bool:
    """OpenAI-style completion streams end with ``data: [DONE]``. Other SSE APIs (responses, messages) do not."""
    return path.rstrip("/").endswith("/completions")


async def _single(data: bytes) -> AsyncIterator[bytes]:
    yield data


def _model_of(body: bytes) -> str | None:
    """The ``model`` the client named (pinned routing: that is the model that answers)."""
    try:
        value = json.loads(body).get("model")
    except (ValueError, AttributeError):
        return None
    return value if isinstance(value, str) else None


def _stream_of(body: bytes) -> bool:
    """Did the client ask for a stream? (The watchdog treats a silent stream request differently.)"""
    try:
        return json.loads(body).get("stream") is True
    except (ValueError, AttributeError):
        return False


def _body_dict(body: bytes) -> dict[str, Any]:
    try:
        parsed = json.loads(body)
    except ValueError:
        return {}
    return parsed if isinstance(parsed, dict) else {}


def _json_bytes(obj: Any) -> bytes:
    return json.dumps(obj, ensure_ascii=True).encode("ascii")


def _event_of(chunk: dict[str, Any]) -> SseEvent:
    """A stream event made from a chunk the gateway rewrote (back-translation)."""
    data = json.dumps(chunk, ensure_ascii=False).encode("utf-8")
    return SseEvent(raw=b"data: " + data + b"\n\n", data=data, event=None, comment_only=False)


class ProxyApp:
    """ASGI application mounted on ``/v1/{path}``."""

    async def __call__(self, scope: dict[str, Any], receive: Any, send: Any) -> None:
        assert scope["type"] == "http"
        gw: GatewayState = scope["app"].state.gw
        headers: list[tuple[bytes, bytes]] = list(scope.get("headers") or [])
        rid = request_id_from(headers)
        client = (scope.get("client") or (None, None))[0]
        record = gw.registry.begin(rid, scope["method"], scope["path"], client)
        gw.log.emit("recv", rid, method=scope["method"], path=scope["path"], client=client)
        flow = _Flow(gw, scope, receive, send, record, headers)
        await flow.run()


class _Flow(GuardRelayMixin):
    """State of one proxied request."""

    def __init__(
        self,
        gw: GatewayState,
        scope: dict[str, Any],
        receive: Any,
        send: Any,
        record: RequestRecord,
        headers: list[tuple[bytes, bytes]],
    ) -> None:
        self.gw = gw
        self.scope = scope
        self.receive = receive
        self.send = send
        self.rec = record
        self.rid = record.request_id
        self.req_headers = headers
        self.reason = "ok"
        self.client_gone = False
        self.exc: BaseException | None = None
        self.heartbeat_enabled = True
        #: service-key mode (``Settings.service_key_secret``): the gateway's key for LiteLLM, set by ``_authenticate``
        #: once the client has passed. In this mode it is the only ``Authorization`` that ever goes upstream.
        self._service_key: bytes | None = None
        #: opt-out decision for ``POST /v1/chat/completions`` (None on every other path)
        self.resolution: Resolution | None = None
        self.annotation: Any = None
        #: armed tool guard (AP-05, ``gateway.transport.guardrelay``); None: answers are relayed as they come
        self.guard: ToolGuardPlan | None = None
        #: JSON guard (AP-06): set for a chat request with a JSON ``response_format`` while the stage is on
        self.json_guard: jsonguard.JsonGuard | None = None
        #: loop guard (``gateway.stages.loopguard``): set for a chat request while the stage is on and the mode is not ``off``
        self.loop: loopguard.LoopGuardPlan | None = None
        #: what the loop guard found, for the ``gateway`` field: ``loop_break`` (it ended the loop) or ``loop_observed``
        self._loop_note: dict[str, Any] | None = None
        #: set for the final turn after a tool loop (mode ``enforce``): the answer passes this filter, which lets no
        #: tool call through. The tool guard and the JSON guard are not armed for such a turn.
        self._final_turn: loopguard.FinalTurnFilter | None = None
        #: masked request of a granted cloud escalation (AP-15); its answer is translated back
        self.pseudo: Prepared | None = None
        self._unmasker: Any = None
        #: what the injection stage did (AP-10), for ``X-Gateway-Applied``; ``blocks=0`` until it has run
        self.inject_outcome: InjectOutcome = InjectOutcome(blocks=0)
        self.feedback_headers: list[tuple[bytes, bytes]] = []
        self._held: SseEvent | None = None
        self._lock = anyio.Lock()
        self._started = False
        self._closed = False
        self._last_write = time.monotonic()
        self._chunks = 0

    # ------------------------------------------------------------------ orchestration

    async def run(self) -> None:
        if self.gw.registry.draining:
            await self._reject_draining()
            return
        if not await self._authenticate():
            self._finalize()
            return
        if not self._is_chat():
            self.heartbeat_enabled = self._client_heartbeat()
        body_done = anyio.Event()
        async with anyio.create_task_group() as group:
            group.start_soon(self._watch_client, group.cancel_scope, body_done)
            group.start_soon(self._guarded_main, group.cancel_scope, body_done)
        if self.exc is not None:
            raise self.exc

    async def _guarded_main(self, scope: anyio.CancelScope, body_done: anyio.Event) -> None:
        """Run the request; keep exceptions out of the task group (no exception groups) and stop the watcher at the end."""
        resp: httpcore.Response | None = None
        try:
            resp = await self._open_upstream(body_done)
            if resp is not None:
                await self._relay(resp)
        except anyio.get_cancelled_exc_class():
            if not self.client_gone:
                self.reason = "cancelled"
            raise
        except GatewayAbort as exc:
            self.exc = exc
        except BaseException as exc:  # noqa: BLE001 - logged, then reported to the client or re-raised
            self.reason = "proxy_exception"
            self.gw.log.emit(
                "proxy_error", self.rid, stage="relay", cls=type(exc).__name__, err=repr(exc)[:300], bytes=self.rec.bytes_in
            )
            if not self._started:
                await self._send_error_json(
                    500,
                    "gateway: internal error",
                    code="internal_error",
                    error_type="gateway_internal_error",
                    retryable=False,
                )
            else:
                self.exc = GatewayAbort("internal error after the response started")
        finally:
            with anyio.CancelScope(shield=True):
                await self._finish_pseudo()
                if resp is not None:
                    try:
                        await resp.aclose()
                    except Exception as exc:  # noqa: BLE001
                        self.gw.log.emit("close_error", self.rid, cls=type(exc).__name__, err=repr(exc)[:200])
                self._finalize()
            scope.cancel()

    def _finalize(self) -> None:
        rec = self.rec
        if self.client_gone and self.reason in {"ok", "cancelled"}:
            self.reason = "client_gone"
        self.gw.registry.finish(rec, self.reason)
        status = rec.status or 0
        self.gw.metrics.inc("gw_requests_total", status=f"{status // 100}xx" if status else "none", outcome=self.reason)
        self.gw.metrics.inc("gw_bytes_total", rec.bytes_up, direction="up")
        self.gw.metrics.inc("gw_bytes_total", rec.bytes_out, direction="down")
        self.gw.log.emit(
            "end",
            self.rid,
            reason=self.reason,
            status=rec.status,
            upstream_status=rec.upstream_status,
            bytes_up=rec.bytes_up,
            bytes=rec.bytes_in,
            bytes_out=rec.bytes_out,
            chunks=self._chunks,
            heartbeats=rec.heartbeats,
            dur_s=round(time.time() - rec.t_recv, 2),
            sse=rec.is_sse,
            headers_sent=self._started,
        )

    # ------------------------------------------------------------------ client side

    async def _watch_client(self, scope: anyio.CancelScope, body_done: anyio.Event) -> None:
        """After the request body is in, wait for the client to leave. Then stop everything and let the cleanup close the upstream."""
        await body_done.wait()
        while True:
            message = await self.receive()
            if message["type"] == "http.disconnect":
                if not self._closed:  # after the last byte the server reports the end of the connection too
                    self._note_client_gone("waiting")
                    scope.cancel()
                return

    def _note_client_gone(self, stage: str, **extra: Any) -> None:
        if self.client_gone:
            return
        self.client_gone = True
        self.gw.metrics.inc("gw_client_gone_total")
        self.gw.log.emit(
            "client_gone",
            self.rid,
            stage=stage,
            **extra,
            bytes=self.rec.bytes_in,
            since_last_byte_s=round(self.rec.seconds_since_last_byte(), 1),
        )

    async def _request_body(self, body_done: anyio.Event) -> AsyncIterator[bytes]:
        while True:
            message = await self.receive()
            if message["type"] == "http.disconnect":
                self._note_client_gone("request_body")
                raise _ClientGone
            chunk = message.get("body", b"")
            if chunk:
                self.rec.bytes_up += len(chunk)
                yield chunk
            if not message.get("more_body", False):
                break
        body_done.set()

    def _has_body(self) -> bool:
        for name, value in self.req_headers:
            if name == b"transfer-encoding":
                return True
            if name == b"content-length":
                try:
                    return int(value) > 0
                except ValueError:
                    return True
        return False

    # ------------------------------------------------------------------ upstream request

    def _is_chat(self) -> bool:
        return self.rec.method == "POST" and self.scope["path"].rstrip("/") == CHAT_COMPLETIONS_PATH

    def _client_id(self) -> str | None:
        """The well-formed ``X-Inference-Client-Id`` of the request, if any."""
        for name, value in self.req_headers:
            if name.decode("latin-1").lower() == H_CLIENT_ID:
                candidate = value.decode("latin-1").strip()
                return candidate if _CLIENT_ID.match(candidate) else None
        return None

    def _request_header(self, name: str) -> str | None:
        for key, value in self.req_headers:
            if key.decode("latin-1").lower() == name:
                return value.decode("latin-1")
        return None

    def _client_heartbeat(self) -> bool:
        """Heartbeat switch of the client policy, for the paths that do not run the opt-out protocol."""
        return self.gw.policy.policy_for(self._client_id()).stages.heartbeat

    def _upstream_headers(self, *, content_length: int | None = None, escalated: bool | None = None) -> list[tuple[bytes, bytes]]:
        drop = REQUEST_DROP | set(GATEWAY_REQUEST_HEADERS)
        if escalated is None:
            escalated = self.pseudo is not None  # a guard retry of an escalated request goes the same way as the first try
        if escalated or self.gw.settings.service_key_secret is not None:
            # the client's key or token is for this gateway; it never travels on (service-key mode: not even to LiteLLM)
            drop = drop | {"authorization"}
        if content_length is not None:
            drop = drop | {"content-length"}
        headers = [(n, v) for n, v in self.req_headers if n.decode("latin-1").lower() not in drop]
        if content_length is not None:
            headers.append((b"content-length", str(content_length).encode("ascii")))
        headers.append((b"accept-encoding", b"identity"))
        headers.append((b"x-request-id", self.rid.encode("latin-1")))
        if self.gw.settings.service_key_secret is not None:
            # Service-key mode: every request to LiteLLM carries the gateway's key, and only it. LiteLLM recognises
            # gateway traffic by it (no token ceilings, cloud allowlist). ``_authenticate`` has put it here; if that
            # step was skipped the request fails (500) rather than going out without or with the wrong key.
            if self._service_key is None:
                raise RuntimeError("service-key mode without an authenticated request")
            headers.append((b"authorization", b"Bearer " + self._service_key))
        return headers

    def _target(self) -> str:
        raw = self.scope.get("raw_path")
        path = raw.decode("latin-1") if raw else quote(self.scope["path"])
        query = self.scope.get("query_string", b"")
        return path + ("?" + query.decode("latin-1") if query else "")

    async def _open_upstream(self, body_done: anyio.Event) -> httpcore.Response | None:
        rec = self.rec
        content: AsyncIterator[bytes] | None = None
        headers: list[tuple[bytes, bytes]] | None = None
        if self._is_chat():
            try:
                prepared = await self._prepare_chat(body_done)
            except _ClientGone:
                self.reason = "client_gone"
                return None
            if prepared is None:
                return None
            upstream_body, headers = prepared
            content = _single(upstream_body)
        elif self._has_body():
            content = self._request_body(body_done)
        else:
            body_done.set()
        rec.state = "wait_headers"
        rec.mark_forward()
        self.gw.log.emit(
            "forward", self.rid, method=rec.method, path=rec.path, upstream=self.gw.settings.upstream_url
        )
        try:
            resp = await self.gw.upstream.open(
                rec.method, self._target(), headers if headers is not None else self._upstream_headers(), content
            )
        except _ClientGone:
            self.reason = "client_gone"
            return None
        except anyio.get_cancelled_exc_class():
            raise
        except Exception as exc:  # noqa: BLE001 - every failure before the response becomes a logged 502
            failure = classify_upstream_error(exc)
            self.reason = "upstream_connect_error"
            self._log_upstream_error("connect/request/headers", failure)
            await self._send_error_json(502, failure.message_before_response)
            return None
        self._audit_upstream_socket(resp)
        return resp

    async def _prepare_chat(self, body_done: anyio.Event) -> tuple[bytes, list[tuple[bytes, bytes]]] | None:
        """Read the chat body, run the opt-out protocol. None: the request was answered (400/403)."""
        parts: list[bytes] = []
        while True:
            message = await self.receive()
            if message["type"] == "http.disconnect":
                self._note_client_gone("request_body")
                raise _ClientGone
            chunk = message.get("body", b"")
            if chunk:
                self.rec.bytes_up += len(chunk)
                parts.append(chunk)
            if not message.get("more_body", False):
                break
        body_done.set()
        # the gateway's request id is the one the resolution reports (same rules, one id everywhere)
        headers = [
            (n.decode("latin-1"), v.decode("latin-1")) for n, v in self.req_headers if n != b"x-request-id"
        ] + [("x-request-id", self.rid)]
        raw_body = b"".join(parts)
        # restricted lock: tool names, source ids and provenance marks from the private configuration, and fail closed
        # when that configuration is unusable. A tainted request can neither escalate nor fetch externally.
        taint_reason = derive_request_taint(self.gw.restricted, raw_body)
        if taint_reason is not None:
            self.gw.log.emit("restricted_taint", self.rid, reason=taint_reason)
        try:
            resolution, upstream_body = process_request(
                self.gw.policy, headers=headers, body=raw_body, tokens=self.gw.tokens, tainted=taint_reason is not None
            )
        except OptOutError as exc:
            self.reason = "optout_rejected"
            self.gw.log.emit("optout_rejected", self.rid, status=exc.status, code=exc.code)
            if exc.escalation:  # every decision about the cloud leaves an audit line, also the ones taken before the guard (AP-16)
                self.gw.escalation.audit_denied(self.rid, self._client_id(), exc.code, status=exc.status)
            await self._send_optout_error(exc)
            return None
        # router v0 (AP-12): observes only. What leaves it is the resolution to report, the body is untouched.
        # DESIGN.md (b), step 5: not on an escalation, whose target is fixed.
        if resolution.escalation is None:
            resolution = await self.gw.route.observe(
                resolution, upstream_body, log=self.gw.log, metrics=self.gw.metrics, request_id=self.rid
            )
        self.resolution = resolution
        self.loop = loopguard.plan_for(resolution)
        if taint_reason in PERSISTENT_REASONS:
            # The session carries the taint for good, also for later requests that no longer show the telltale text (AP-16).
            await self.gw.taint.record(session_key(resolution.client_id, resolution.session, _body_dict(upstream_body)), taint_reason)
        self.rec.stream_requested = _stream_of(upstream_body)
        self.heartbeat_enabled = resolution.stages.heartbeat
        self.annotation = build_annotation(resolution)
        self._set_feedback(resolution, upstream_body)
        fields = {k: v for k, v in resolution.log_fields().items() if k != "request_id"}
        self.gw.log.emit("resolve", self.rid, **fields)
        final_hit: loopguard.LoopHit | None = None
        if self.loop is not None:
            # Tool level of the loop guard: the loop shows in the history the client sends, so it is judged on the body
            # as it came. In mode ``enforce`` the request becomes the final turn (below, on the body that goes out).
            hit = self.loop.check_request(upstream_body)
            if hit is not None and self._loop_report(hit, action=loopguard.ACTION_FINAL_TURN):
                final_hit = hit
        escalated = resolution.escalation is not None
        if not escalated:
            # Working protocol and knowledge block (AP-10, DESIGN.md (b) steps 6 and 7): local-model stages, so a granted
            # escalation (whose target is fixed and which takes no local corpus content) and Bypass skip them.
            enriched = await self.gw.enrich.apply(
                resolution,
                upstream_body,
                request_id=self.rid,
                tainted=taint_reason is not None,
                log=self.gw.log,
                metrics=self.gw.metrics,
            )
            upstream_body = enriched.body
            if enriched.outcome is not None:
                self.inject_outcome = enriched.outcome
                self._set_feedback(resolution, upstream_body)
        if escalated:
            # A granted escalation never goes out as it came: it is masked, or it is not sent at all (AP-15).
            try:
                upstream_body = await self._mask_for_cloud(resolution, upstream_body)
            except PseudoError as exc:
                self.reason = "pseudo_rejected"
                self.gw.log.emit("pseudo_rejected", self.rid, status=exc.status, code=exc.code, counts=exc.counts)
                self.gw.metrics.inc("gw_pseudo_total", outcome="rejected")
                error_type = "gateway_pseudo_unavailable" if exc.status >= 500 else "gateway_escalation_rejected"
                await self._send_error_json(
                    exc.status, f"gateway: {exc.message}", code=exc.code, error_type=error_type, retryable=exc.retryable
                )
                return None
        if final_hit is not None:
            # Final turn after a tool loop: no tools any more, and a note to the model as the last message. Rewritten
            # last, so the note stands behind everything the stages added and is never part of a lookup or of masking.
            assert self.loop is not None
            rewritten = loopguard.final_turn_body(upstream_body, final_hit, tools=self.loop.final_turn_tools)
            if rewritten is None:
                # Cannot happen for a body the detector could read. If it does, nothing is forwarded.
                self.reason = "loopguard_break"
                error = loopguard.error_body(self.rid, final_hit)
                self._loop_note = error["gateway"]
                await self._send_error_json(422, error["error"]["message"], error=error)
                return None
            upstream_body = rewritten
            self._final_turn = loopguard.FinalTurnFilter(final_hit)
        final = self._final_turn is not None
        # The guards are armed on the body that really goes out (masked on an escalation): their retry
        # requests are built from it, so a retry can never carry the unmasked text to the cloud.
        # Not in a final turn: there a tool call is removed, never repaired or asked for again (no retry), and the
        # answer is the model's summary in plain text, which no JSON guard can judge.
        self.guard = None if final else plan_for(resolution, upstream_body)
        guard_label: str | None = None
        if resolution.stages.jsonguard and not resolution.bypass:
            if final:
                if b"response_format" in upstream_body:
                    guard_label = "skipped (loop final turn)"
                    self.gw.log.emit("jsonguard_skipped", self.rid, reason="loop_final_turn")
            elif self.guard is not None and b"response_format" in upstream_body:
                # Both guards would want the same answer. The tool guard relays whenever tools are offered
                # (DESIGN.md (b), step 9: one guard per answer); the JSON guard stays out and says so.
                guard_label = "skipped (tools offered)"
                self.gw.log.emit("jsonguard_skipped", self.rid, reason="tool_guard_active")
            else:
                upstream_body, self.json_guard = jsonguard.arm(
                    upstream_body,
                    max_retries=self.gw.settings.jsonguard_max_retries,
                    # guided decoding parameters are engine dialects: they never go to the cloud
                    guided=resolution.policy.jsonguard.guided and not escalated,
                    guided_style=self.gw.settings.jsonguard_guided_style,
                )
                if self.json_guard is not None:
                    guard_label = "armed (guided)" if self.json_guard.guided else "armed"
        if self.json_guard is not None:
            self.annotation = build_annotation(resolution, jsonguard=JsonguardStats())
        if escalated or guard_label is not None:
            self._set_feedback(resolution, upstream_body, jsonguard=guard_label)
        return upstream_body, self._upstream_headers(content_length=len(upstream_body), escalated=escalated)

    def _set_feedback(self, resolution: Resolution, upstream_body: bytes, *, jsonguard: str | None = None) -> None:
        feedback = response_headers(
            resolution,
            model=_model_of(upstream_body),
            inject=self.inject_outcome,
            jsonguard=jsonguard,
            loopguard=self.loop.mode if self.loop is not None else None,
        )
        self.feedback_headers = [
            (k.lower().encode("latin-1"), v.encode("latin-1")) for k, v in feedback.items() if k.lower() != "x-request-id"
        ]

    async def _mask_for_cloud(self, resolution: Resolution, body: bytes) -> bytes:
        """The escalation guard (AP-16): rights, restricted lock, carrying-entity test, masking. Raises a refusal, sends nothing."""
        prepared = await self.gw.escalation.run(body, resolution, request_id=self.rid)
        self.pseudo = prepared
        self._unmasker = prepared.stream_unmasker()
        assert resolution.escalation is not None
        self.gw.log.emit("pseudo_mask", self.rid, target=resolution.escalation.model, **prepared.stats.as_log())
        self.gw.metrics.inc("gw_pseudo_total", outcome="masked")
        return prepared.body

    def _annotation_value(self) -> Any:
        """The ``gateway`` extension field: the annotation, plus the content-free pseudonymiser summary on escalation
        and the loop guard's note (``loop_break`` or ``loop_observed``) when it found a loop."""
        if self.annotation is None or (self.pseudo is None and self._loop_note is None):
            return self.annotation
        value: dict[str, Any] = self.annotation.as_dict()
        if self.pseudo is not None:
            value["pseudonym"] = self.pseudo.annotation()
        if self._loop_note is not None:
            value.update(self._loop_note)
            removed = self._final_turn.removed if self._final_turn is not None else 0
            if removed and "loop_break" in value:
                value["loop_break"] = {**value["loop_break"], "tool_calls_removed": removed}
        return value

    # ------------------------------------------------------------------ loop guard

    def _loop_report(self, hit: loopguard.LoopHit, *, text_tokens: int = 0, action: str = loopguard.ACTION_END_STREAM) -> bool:
        """Log line and metrics for a loop the guard found. True: the guard ends the loop (mode ``enforce``).

        This runs before anything is ended or rewritten. ``action`` is what ``enforce`` does about it (a final turn
        for a tool loop, the end of the stream for a looping text). The line is content-free like every other: rule,
        period, repeats, counts. Never a tool name, an argument, a result or a piece of the text.
        """
        plan = self.loop
        assert plan is not None
        breaking = plan.enforce
        self.gw.log.emit(
            "loopguard",
            self.rid,
            decision="break" if breaking else "observe",
            action=action if breaking else "none",
            mode=plan.mode,
            rule=hit.rule,
            period=hit.period,
            repeats=hit.repeats,
            channel=hit.channel,
            tokens=self.rec.output_tokens_estimate,
            text_tokens=text_tokens,
            bytes=self.rec.bytes_in,
        )
        self.gw.metrics.inc("gw_loopguard_detections_total", rule=hit.rule, mode=plan.mode)
        if breaking:
            self.gw.metrics.inc("gw_loopguard_breaks_total", rule=hit.rule)
        self._loop_note = {"loop_break": {**hit.as_dict(), "action": action}} if breaking else {"loop_observed": hit.as_dict()}
        return breaking

    def _loop_watch(self) -> loopguard.StreamWatch | None:
        """Text level of the loop guard for one upstream answer (a retry is a new answer)."""
        return self.loop.watch() if self.loop is not None else None

    def _loop_text(
        self, watch: loopguard.StreamWatch | None, event: SseEvent, *, action: str = loopguard.ACTION_END_STREAM
    ) -> bool:
        """Show one upstream event to the loop guard. True: the stream has to end here (a loop, mode ``enforce``)."""
        if watch is None or event.data is None:
            return False
        hit = watch.feed(event.data)
        return hit is not None and self._loop_report(hit, text_tokens=watch.tokens, action=action)

    async def _loop_end_stream(self, watch: loopguard.StreamWatch) -> None:
        """End a stream the loop guard cut: what is held goes out, then a chunk with a finish reason and the
        ``gateway`` field, then ``[DONE]``. The caller stops reading; closing the upstream frees the engine slot."""
        self.reason = "loopguard_break"
        await self._drain_unmasker()
        await self._flush_held(annotate=False)
        value = self._annotation_value()
        field = value.as_dict() if hasattr(value, "as_dict") else value
        await self._write(watch.final_event(field if field is not None else self._loop_note))
        await self._write(b"data: [DONE]\n\n")

    def _loop_error(self) -> dict[str, Any]:
        assert self._loop_note is not None
        note = self._loop_note["loop_break"]
        hit = loopguard.LoopHit(note["rule"], note["period"], note["repeats"], note["channel"])
        return loopguard.error_body(self.rid, hit)

    def _final_turn_event(self, event: SseEvent) -> SseEvent | None:
        """One stream event of a final turn through its filter. None: nothing of the event is left (it was a tool call)."""
        if self._final_turn is None or event.data is None or event.comment_only or event.is_done:
            return event
        out = self._final_turn.chunk(event.data)
        if out is None:
            return None
        return event if out is event.data else _event_of(out)  # type: ignore[arg-type]

    def _final_turn_log(self) -> None:
        """One content-free line when the model called a tool in the final turn all the same: a count, nothing else."""
        final = self._final_turn
        if final is None or not final.removed:
            return
        self.gw.log.emit("loopguard_final_turn", self.rid, tool_calls_removed=final.removed, fallback_text=final.fallback_used)
        self.gw.metrics.inc("gw_loopguard_final_turn_calls_removed_total", final.removed)

    async def _relay_json_final_turn(self, resp: httpcore.Response) -> None:
        """The finished answer (non-stream) of a final turn: without tool calls, with the ``gateway`` field."""
        assert self._final_turn is not None
        body = await self._read_whole(resp)
        if body is None:
            return
        body = self._final_turn.body(body)
        self._final_turn_log()
        await self._send_annotated(resp, body)

    async def _finish_pseudo(self) -> None:
        if self.pseudo is None:
            return
        stats = self.pseudo.unmask_stats
        self.gw.log.emit(
            "pseudo_unmask", self.rid, replaced=stats.replaced, ambiguous=stats.ambiguous, by_type=dict(sorted(stats.by_type.items()))
        )
        try:
            await self.pseudo.finish()
        except Exception as exc:  # noqa: BLE001 - bookkeeping for the state store must never fail a request
            self.gw.log.emit("pseudo_state_error", self.rid, cls=type(exc).__name__)

    async def _send_optout_error(self, exc: OptOutError) -> None:
        body = _json_bytes(exc.body(self.rid))
        headers = [
            (b"content-type", b"application/json"),
            (b"content-length", str(len(body)).encode()),
            *((k.lower().encode("latin-1"), v.encode("latin-1")) for k, v in exc.headers(self.rid).items()),
        ]
        try:
            await self._start(exc.status, headers)
            self._closed = True
            await self.send({"type": "http.response.body", "body": body, "more_body": False})
            self.rec.bytes_out += len(body)
        except OSError as err:
            self._note_client_gone("error_response", err=repr(err)[:200])

    def _audit_upstream_socket(self, resp: httpcore.Response) -> None:
        sock = socket_of(resp)
        if sock is None:
            return
        found = read_keepalive(sock)
        self.gw.registry.upstream_socket = found
        if found is None or found != {**found, **expected_keepalive(self.gw.settings)}:
            self.gw.log.emit("keepalive_missing", self.rid, expected=expected_keepalive(self.gw.settings), found=found)

    def _log_upstream_error(self, stage: str, failure: UpstreamFailure, **extra: Any) -> None:
        self.gw.metrics.inc("gw_upstream_errors_total", stage=stage.split("/")[0], kind=failure.kind)
        self.gw.log.emit(
            "upstream_error",
            self.rid,
            stage=stage,
            kind=failure.kind,
            cls=failure.cls,
            err=failure.detail,
            errno=failure.errno,
            bytes=self.rec.bytes_in,
            chunks=self._chunks,
            since_last_byte_s=round(self.rec.seconds_since_last_byte(), 1),
            sse=self.rec.is_sse,
            **extra,
        )

    # ------------------------------------------------------------------ gateway-owned answers

    async def _start(self, status: int, headers: list[tuple[bytes, bytes]]) -> None:
        self.rec.status = status
        self.rec.headers_sent = True
        self._started = True
        self._last_write = time.monotonic()  # the heartbeat clock starts with the response
        await self.send({"type": "http.response.start", "status": status, "headers": headers})

    async def _send_error_json(
        self,
        status: int,
        message: str,
        *,
        code: str = "upstream_lost",
        error_type: str = "gateway_upstream_error",
        retryable: bool = True,
        extra_headers: list[tuple[bytes, bytes]] | None = None,
        error: dict[str, Any] | None = None,
    ) -> None:
        body = _json_bytes(
            error
            if error is not None
            else error_object(self.rid, message, code=code, error_type=error_type, retryable=retryable)
        )
        headers = [
            (b"content-type", b"application/json"),
            (b"content-length", str(len(body)).encode()),
            (b"x-request-id", self.rid.encode("latin-1")),
            *self.feedback_headers,
            *(extra_headers or []),
        ]
        try:
            await self._start(status, headers)
            self._closed = True
            await self.send({"type": "http.response.body", "body": body, "more_body": False})
            self.rec.bytes_out += len(body)
        except OSError as exc:
            self._note_client_gone("error_response", err=repr(exc)[:200])

    async def _authenticate(self) -> bool:
        """Service-key mode, step 1 of every proxied request: who is asking, and does the gateway have its key for LiteLLM.

        Returns False when the request was answered here (401, 503) and must go nowhere. Without ``service_key_secret``
        the mode is off and this is a no-op.

        The client proves itself with the key it holds today (``Authorization: Bearer``), found in the key list
        ``client_keys_secret``, or with the policy token of the client named in ``X-Inference-Client-Id`` (what an
        escalating client sends). ``X-Inference-Client-Id`` alone authenticates nothing. The key is only checked here,
        never asked of LiteLLM: LiteLLM without a database accepts any key as a guest, so its answer would prove
        nothing (see docs/dienstschluessel.md). An unusable service key blocks everything with 503 instead of letting
        the client's own key through (that would put gateway traffic back under LiteLLM's token ceilings unseen).
        """
        cfg = self.gw.settings
        if cfg.service_key_secret is None:
            return True
        tokens = self.gw.tokens
        presented = bearer_token(self._request_header("authorization"))
        authenticated = presented is not None and (
            tokens.verify_listed(cfg.client_keys_secret, presented)
            or tokens.verify(self.gw.policy.policy_for(self._client_id()).token_secret, presented)
        )
        if not authenticated:
            outcome = "no_key" if presented is None else "unknown_key"
            self.reason = "auth_rejected"
            self.gw.metrics.inc("gw_auth_rejected_total", reason=outcome)
            self.gw.log.emit("auth_rejected", self.rid, reason=outcome, path=self.rec.path, client_id=self._client_id())
            await self._send_error_json(
                401,
                "gateway: a valid client key is required (Authorization: Bearer <key>)",
                code="client_key_required",
                error_type="gateway_auth_error",
                retryable=False,
                extra_headers=[(b"www-authenticate", b"Bearer")],
            )
            return False
        self._service_key = tokens.service_key(cfg.service_key_secret)
        if self._service_key is None:
            self.reason = "service_key_unavailable"
            self.gw.metrics.inc("gw_auth_rejected_total", reason="service_key_unavailable")
            self.gw.log.emit("service_key_unavailable", self.rid, path=self.rec.path)
            await self._send_error_json(
                503,
                "gateway: the service key for the upstream is not available",
                code="service_key_unavailable",
                error_type="gateway_unavailable",
                retryable=True,
                extra_headers=[(b"retry-after", b"30")],
            )
            return False
        return True

    async def _reject_draining(self) -> None:
        self.reason = "rejected_draining"
        self.gw.log.emit("rejected_draining", self.rid, path=self.rec.path)
        await self._send_error_json(
            503,
            "gateway: draining, no new requests are accepted",
            code="draining",
            error_type="gateway_draining",
            retryable=True,
            extra_headers=[(b"retry-after", b"5")],
        )
        self._finalize()

    # ------------------------------------------------------------------ relaying the answer

    async def _write(self, data: bytes, *, heartbeat: bool = False) -> None:
        async with self._lock:
            if self._closed:
                return
            try:
                await self.send({"type": "http.response.body", "body": data, "more_body": True})
            except OSError as exc:
                self._closed = True
                self._note_client_gone("write", err=repr(exc)[:200])
                return
            self.rec.bytes_out += len(data)
            self._last_write = time.monotonic()
            if heartbeat:
                self.rec.heartbeats += 1
                self.gw.metrics.inc("gw_heartbeats_total")

    async def _end_body(self) -> None:
        async with self._lock:
            if self._closed:
                return
            self._closed = True
            try:
                await self.send({"type": "http.response.body", "body": b"", "more_body": False})
            except OSError as exc:
                self._note_client_gone("terminator", err=repr(exc)[:200])

    def _response_headers(self, resp: httpcore.Response, *, keep_length: bool) -> list[tuple[bytes, bytes]]:
        out: list[tuple[bytes, bytes]] = []
        for name, value in resp.headers:
            lowered = name.decode("latin-1").lower()
            if lowered in RESPONSE_DROP or (lowered == "content-length" and not keep_length):
                continue
            if self.feedback_headers and lowered in {"x-gateway-applied", "x-gateway-model"}:
                continue  # the gateway's own statement replaces anything the upstream may say
            out.append((lowered.encode("latin-1"), value))
        out.append((b"x-request-id", self.rid.encode("latin-1")))
        out.extend(self.feedback_headers)
        return out

    async def _relay(self, resp: httpcore.Response) -> None:
        rec = self.rec
        rec.upstream_status = resp.status
        content_type = header_value(resp, "content-type").lower()
        encoding = header_value(resp, "content-encoding", "identity").lower()
        rec.is_sse = "text/event-stream" in content_type
        event_mode = rec.is_sse and encoding in {"identity", ""}
        rec.state = "streaming"
        if self.guard is not None and resp.status == 200 and encoding in {"identity", ""}:
            if event_mode:
                await self._relay_guarded_stream(resp)
                return
            if "json" in content_type:
                await self._relay_guarded_json(resp)
                return
        if self.json_guard is not None and resp.status == 200 and encoding in {"identity", ""}:
            if event_mode:
                await self._relay_events_json_guarded(resp)
                return
            if "json" in content_type:
                await self._relay_json_guarded(resp)
                return
        if self._final_turn is not None and not event_mode and resp.status == 200 and "json" in content_type and encoding in {"identity", ""}:
            await self._relay_json_final_turn(resp)
            return
        if event_mode:
            await self._relay_events(resp)
        elif (
            self.annotation is not None
            and resp.status == 200
            and "json" in content_type
            and encoding in {"identity", ""}
        ):
            await self._relay_json_annotated(resp)
        else:
            await self._relay_raw(resp)

    # --- SSE: complete events, heartbeat, explicit end

    async def _relay_events(self, resp: httpcore.Response) -> None:
        rec = self.rec
        await self._start(resp.status, self._response_headers(resp, keep_length=False))
        parser = SseParser()
        done = False
        failure: UpstreamFailure | None = None
        watch = self._loop_watch()
        cut = False  # the loop guard ended the stream
        async with anyio.create_task_group() as group:
            ticker_scope = anyio.CancelScope()
            if self.heartbeat_enabled:
                group.start_soon(self._heartbeat, ticker_scope)
            try:
                try:
                    async for chunk in resp.stream:
                        self._chunks += 1
                        if rec.t_first_byte is None:
                            self.gw.log.emit(
                                "first_byte", self.rid, status=resp.status, ttfb_s=round(time.time() - rec.t_recv, 3)
                            )
                        rec.mark_upstream_bytes(len(chunk))
                        for event in parser.feed(chunk):
                            rec.note_sse_event(event.data)
                            if self._loop_text(watch, event):
                                cut = True
                                break
                            out = self._final_turn_event(event)
                            if out is not None:
                                await self._emit(out)
                            done = done or event.is_done
                        if done or cut:
                            break
                    else:
                        tail = parser.finish()
                        if tail is not None:
                            out = self._final_turn_event(tail)
                            if out is not None:
                                await self._emit(out)
                            done = done or tail.is_done
                except anyio.get_cancelled_exc_class():
                    raise
                except Exception as exc:  # noqa: BLE001 - upstream died, was reset, or hit the kernel keepalive limit
                    failure = classify_upstream_error(exc)
                    self.reason = "upstream_read_error"
                    self._log_upstream_error("read", failure, pending=parser.pending)
                    await self._drain_unmasker()
                    await self._flush_held(annotate=False)
                    await self._write(error_event(self.rid, failure.message))
                self._final_turn_log()
                if cut and watch is not None:
                    await self._loop_end_stream(watch)  # drains and flushes itself, then ends with [DONE]
                    done = True
                else:
                    await self._drain_unmasker()
                    await self._flush_held(annotate=False)  # a held chunk never outlives its stream
                if failure is None and not done and expects_done_marker(rec.path):
                    # The body ended cleanly but the stream never said it was complete.
                    failure = UpstreamFailure("no_done", "IncompleteStream", None, "stream ended without [DONE]")
                    self.reason = "upstream_no_done"
                    self._log_upstream_error("read", failure, pending=parser.pending)
                    await self._write(
                        error_event(self.rid, "gateway: upstream ended the stream without [DONE]", code="upstream_incomplete")
                    )
            finally:
                ticker_scope.cancel()
        await self._end_body()

    async def _emit(self, event: SseEvent) -> None:
        """One upstream event on its way out: translated back first when the request was a masked escalation."""
        if self._unmasker is None or event.comment_only:
            await self._forward_event(event)
            return
        if event.is_done:
            await self._drain_unmasker()
            await self._forward_event(event)
            return
        chunk: Any = None
        if event.data is not None:
            try:
                chunk = json.loads(event.data)
            except ValueError:
                chunk = None
        if not isinstance(chunk, dict):
            await self._forward_event(event)
            return
        out = self._unmasker.feed(chunk)
        if len(out) == 1 and out[0] is chunk:
            await self._forward_event(event)  # nothing to translate: the bytes stay as they came
            return
        for item in out:
            await self._forward_event(_event_of(item))

    async def _drain_unmasker(self) -> None:
        """Release what the hold-back window still keeps (end of the stream, finish reason, failure)."""
        if self._unmasker is None:
            return
        for item in self._unmasker.finish():
            await self._forward_event(_event_of(item))

    async def _forward_event(self, event: SseEvent) -> None:
        """Send an event on. With an annotation pending, the last chunk (finish reason or usage) is held until ``[DONE]``."""
        if self.annotation is None or event.comment_only:
            await self._write(event.raw)
            return
        if event.is_done:
            await self._flush_held(annotate=True)
            await self._write(event.raw)
            return
        await self._flush_held(annotate=False)
        if event.data is not None and _TERMINAL_CHUNK.search(event.data):
            self._held = event  # only chunks that can be the last one wait; every other chunk goes out at once
        else:
            await self._write(event.raw)

    async def _flush_held(self, *, annotate: bool) -> None:
        event, self._held = self._held, None
        if event is None:
            return
        raw = event.raw
        if annotate and self.annotation is not None and event.data is not None:
            body = raw.rstrip(b"\r\n")
            if body.startswith(b"data:") and b"\n" not in body:  # exactly one data line, nothing else
                try:
                    raw = b"data: " + insert_gateway_field(event.data, self._annotation_value()) + b"\n\n"
                except ValueError:
                    pass  # not a JSON object: forwarded as it came
        await self._write(raw)

    async def _read_whole(self, resp: httpcore.Response) -> bytes | None:
        """Read a finished JSON answer. None: the upstream failed first and the client got a clean 502."""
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
            self._log_upstream_error("read", failure)
            await self._send_error_json(502, failure.message_before_response)
            return None
        return b"".join(parts)

    async def _send_annotated(self, resp: httpcore.Response, body: bytes) -> None:
        """Send a finished JSON answer with the ``gateway`` field next to ``usage``.

        On a masked escalation the answer is translated back here, after the guards have judged it
        (DESIGN.md (b), step 9: guard, then back-translation).
        """
        if self.pseudo is not None:
            body = self.pseudo.unmask_body(body)
        try:
            body = insert_gateway_field(body, self._annotation_value())
        except ValueError:
            pass  # not a JSON object: forwarded as it came
        headers = [h for h in self._response_headers(resp, keep_length=False)]
        headers.append((b"content-length", str(len(body)).encode("ascii")))
        await self._start(resp.status, headers)
        await self._write(body)
        await self._end_body()

    async def _relay_json_annotated(self, resp: httpcore.Response) -> None:
        """A finished JSON answer (non-stream): read it whole, add the ``gateway`` field next to ``usage``, send."""
        body = await self._read_whole(resp)
        if body is not None:
            await self._send_annotated(resp, body)

    # --- JSON guard (AP-06): the decisions live in gateway.stages.jsonguard, the sockets here

    def _sync_annotation(self) -> None:
        guard = self.json_guard
        if guard is not None and self.annotation is not None:
            stats = guard.stats()
            self.annotation = dataclasses.replace(
                self.annotation, attempts=guard.attempts, jsonguard=JsonguardStats(stats.repairs, stats.retries)
            )

    def _log_json_guard(self, verdict: jsonguard.Verdict) -> None:
        """One content-free line per judged attempt: counts, step names and rule keywords, never values."""
        guard = self.json_guard
        assert guard is not None
        self.gw.log.emit(
            "jsonguard",
            self.rid,
            attempt=guard.attempts,
            verdict=verdict.status,
            steps=list(verdict.steps),
            rules=sorted({v.rule for v in verdict.violations}),
            not_json=verdict.parse_error is not None,
            retries=guard.retries,
        )

    def _count_guard(self, outcome: str) -> None:
        guard = self.json_guard
        self.gw.metrics.inc("gw_jsonguard_total", outcome=outcome)
        if guard is not None and guard.retries:
            self.gw.metrics.inc("gw_jsonguard_retries_total", guard.retries)

    async def _open_retry(self, body: bytes) -> httpcore.Response:
        """Another upstream request for the same client request: same path and headers, new body."""
        guard = self.json_guard
        self.gw.log.emit(
            "forward_retry", self.rid, method=self.rec.method, path=self.rec.path, attempt=guard.attempts if guard else None
        )
        resp = await self.gw.upstream.open(
            self.rec.method, self._target(), self._upstream_headers(content_length=len(body)), _single(body)
        )
        self._audit_upstream_socket(resp)
        self.rec.upstream_status = resp.status
        return resp

    async def _close_quietly(self, resp: httpcore.Response | None) -> None:
        if resp is None:
            return
        with anyio.CancelScope(shield=True):
            try:
                await resp.aclose()
            except Exception as exc:  # noqa: BLE001
                self.gw.log.emit("close_error", self.rid, cls=type(exc).__name__, err=repr(exc)[:200])

    async def _send_json_invalid(self, verdict: jsonguard.Verdict) -> None:
        guard = self.json_guard
        assert guard is not None
        self.reason = "json_invalid"
        self._count_guard("failed")
        error = guard.error_body(self.rid, verdict)
        await self._send_error_json(422, error["error"]["message"], error=error)

    async def _relay_json_guarded(self, resp: httpcore.Response) -> None:
        """Non-stream answer of a request with a JSON ``response_format``: judge, repair, ask again, or 422."""
        guard = self.json_guard
        assert guard is not None
        current = resp
        try:
            while True:
                body = await self._read_whole(current)
                if body is None:
                    return
                try:
                    payload = json.loads(body)
                except ValueError:
                    payload = None
                view = jsonguard.inspect_completion(payload)
                if view is None:  # a tool call, a refusal or an unexpected shape: not the guard's business
                    self._sync_annotation()
                    await self._send_annotated(current, body)
                    return
                guard.add_usage(payload.get("usage"))
                verdict = guard.evaluate(view.content, view.finish_reason)
                self._log_json_guard(verdict)
                if verdict.status != "invalid":
                    changed = guard.attempts > 1
                    if verdict.status == "repaired":
                        view.message["content"] = verdict.text
                        changed = True
                    if guard.attempts > 1 and guard.usage_total is not None:
                        payload["usage"] = guard.usage_total
                    out = json.dumps(payload, ensure_ascii=False).encode("utf-8") if changed else body
                    self._count_guard(guard.outcome())
                    self._sync_annotation()
                    await self._send_annotated(current, out)
                    return
                if not guard.can_retry:
                    await self._send_json_invalid(verdict)
                    return
                next_body = guard.retry_body(view.content or "", verdict)
                if current is not resp:
                    await self._close_quietly(current)
                try:
                    current = await self._open_retry(next_body)
                except anyio.get_cancelled_exc_class():
                    raise
                except Exception as exc:  # noqa: BLE001 - nothing sent yet: a clean 502 is still possible
                    failure = classify_upstream_error(exc)
                    self.reason = "upstream_connect_error"
                    self._log_upstream_error("retry/connect", failure)
                    await self._send_error_json(502, failure.message_before_response)
                    return
                content_type = header_value(current, "content-type").lower()
                if current.status != 200 or "json" not in content_type:
                    self._count_guard("failed")
                    await self._relay_raw(current)  # the engine's own error answer, as it came
                    return
        finally:
            if current is not resp:
                await self._close_quietly(current)

    async def _ensure_started(self, resp: httpcore.Response, started_with: list[tuple[bytes, bytes]]) -> None:
        if not self._started:
            await self._start(resp.status, started_with)

    async def _relay_events_json_guarded(self, resp: httpcore.Response) -> None:
        """Stream answer of a request with a JSON ``response_format``.

        ``content`` is held until the document is complete and judged; reasoning and all other deltas go
        out at once; the heartbeat runs while the guard waits (also during a retry). With the heartbeat on,
        the status line goes out first, so a final failure becomes an error event; without it, nothing has
        been sent before the verdict and a final failure is a real HTTP 422.
        """
        guard = self.json_guard
        assert guard is not None
        machine = jsonguard.StreamGuard(guard)
        head = self._response_headers(resp, keep_length=False)
        current = resp
        if self.heartbeat_enabled:
            await self._start(resp.status, head)

        async def emit(event: SseEvent) -> None:
            await self._ensure_started(resp, head)
            await self._emit(event)

        async with anyio.create_task_group() as group:
            ticker_scope = anyio.CancelScope()
            if self.heartbeat_enabled:
                group.start_soon(self._heartbeat, ticker_scope)
            try:
                while True:
                    done = await self._consume_guarded_attempt(current, machine, emit, ensure=lambda: self._ensure_started(resp, head))
                    if done is None:
                        break
                    if machine.upstream_error:
                        await emit(done)
                        self.reason = "upstream_error_event"
                        self._count_guard("failed")
                        break
                    result = machine.finish()
                    self._log_json_guard(result.verdict)
                    if result.kind == "ok":
                        for event in result.events:
                            await emit(event)
                        self._count_guard(guard.outcome())
                        self._sync_annotation()
                        await emit(done)
                        break
                    if result.kind == "fail":
                        if self._started:
                            self.reason = "json_invalid"
                            self._count_guard("failed")
                            message = guard.error_body(self.rid, result.verdict)["error"]["message"]
                            await self._flush_held(annotate=False)
                            await self._write(
                                error_event(
                                    self.rid, message, code="json_invalid", error_type="gateway_json_error", retryable=False
                                )
                            )
                        else:
                            await self._send_json_invalid(result.verdict)
                        break
                    next_body = guard.retry_body(result.bad_text, result.verdict)
                    if current is not resp:
                        await self._close_quietly(current)
                    try:
                        current = await self._open_retry(next_body)
                    except anyio.get_cancelled_exc_class():
                        raise
                    except Exception as exc:  # noqa: BLE001
                        failure = classify_upstream_error(exc)
                        self.reason = "upstream_connect_error"
                        self._log_upstream_error("retry/connect", failure)
                        self._count_guard("failed")
                        if self._started:
                            await self._write(error_event(self.rid, failure.message))
                        else:
                            await self._send_error_json(502, failure.message_before_response)
                        break
                    if current.status != 200:
                        self.reason = "upstream_retry_failed"
                        self._count_guard("failed")
                        message = f"gateway: the engine answered {current.status} to the retry"
                        if self._started:
                            await self._write(error_event(self.rid, message, code="upstream_retry_failed"))
                        else:
                            await self._send_error_json(502, message, code="upstream_retry_failed")
                        break
                    machine.new_attempt()
            finally:
                ticker_scope.cancel()
                if current is not resp:
                    await self._close_quietly(current)
        if self._started:
            await self._end_body()

    async def _consume_guarded_attempt(
        self, resp: httpcore.Response, machine: jsonguard.StreamGuard, emit: Any, *, ensure: Any
    ) -> SseEvent | None:
        """Read one upstream stream through the guard. The ``[DONE]`` event, or None when the stream failed (already reported)."""
        rec = self.rec
        parser = SseParser()
        done: SseEvent | None = None
        watch = self._loop_watch()
        cut = False  # the loop guard ended the attempt

        async def take(event: SseEvent) -> bool:
            nonlocal done, cut
            if event.is_done:
                done = event
                return True
            rec.note_sse_event(event.data)  # watchdog RUNAWAY count (AP-03): bytes only, never text
            if self._loop_text(watch, event, action=loopguard.ACTION_REJECT):
                cut = True
                return True
            for out in machine.feed(event):
                await emit(out)
            return False

        try:
            async for chunk in resp.stream:
                self._chunks += 1
                if rec.t_first_byte is None:
                    self.gw.log.emit("first_byte", self.rid, status=resp.status, ttfb_s=round(time.time() - rec.t_recv, 3))
                rec.mark_upstream_bytes(len(chunk))
                for event in parser.feed(chunk):
                    if await take(event):
                        break
                if done is not None or cut:
                    break
            else:
                tail = parser.finish()
                if tail is not None:
                    await take(tail)
        except anyio.get_cancelled_exc_class():
            raise
        except Exception as exc:  # noqa: BLE001 - upstream died, was reset, or hit the kernel keepalive limit
            failure = classify_upstream_error(exc)
            self.reason = "upstream_read_error"
            self._log_upstream_error("read", failure, pending=parser.pending)
            self._count_guard("failed")
            await ensure()
            await self._flush_held(annotate=False)
            await self._write(error_event(self.rid, failure.message))
            return None
        if cut:
            # The document the client waits for is held back and will never be complete: there is no clean answer to
            # end. Same contract as an answer that stays invalid: an error event, or a real 422 while nothing was sent.
            self.reason = "loopguard_break"
            self._count_guard("failed")
            error = self._loop_error()
            if self._started:
                await self._flush_held(annotate=False)
                await self._write(b"data: " + _json_bytes(error) + b"\n\n")
            else:
                await self._send_error_json(422, error["error"]["message"], error=error)
            return None
        if done is None:
            failure = UpstreamFailure("no_done", "IncompleteStream", None, "stream ended without [DONE]")
            self.reason = "upstream_no_done"
            self._log_upstream_error("read", failure, pending=parser.pending)
            self._count_guard("failed")
            await ensure()
            await self._write(
                error_event(self.rid, "gateway: upstream ended the stream without [DONE]", code="upstream_incomplete")
            )
            return None
        return done

    async def _heartbeat(self, scope: anyio.CancelScope) -> None:
        interval = float(self.gw.settings.heartbeat_interval_s)
        with scope:
            while True:
                wait = self._last_write + interval - time.monotonic()
                if wait > 0:
                    await anyio.sleep(wait)
                    continue
                await self._write(HEARTBEAT, heartbeat=True)
                if self._closed:
                    return

    # --- everything else: bytes as they come

    async def _relay_raw(self, resp: httpcore.Response) -> None:
        rec = self.rec
        iterator = resp.stream.__aiter__()
        first: bytes | None = None
        try:
            first = await iterator.__anext__()
        except StopAsyncIteration:
            first = None
        except anyio.get_cancelled_exc_class():
            raise
        except Exception as exc:  # noqa: BLE001 - nothing sent yet: a clean 502 is still possible
            failure = classify_upstream_error(exc)
            self.reason = "upstream_read_error"
            self._log_upstream_error("read", failure)
            await self._send_error_json(502, failure.message_before_response)
            return
        await self._start(resp.status, self._response_headers(resp, keep_length=True))
        if first is not None:
            self._chunks += 1
            self.gw.log.emit("first_byte", self.rid, status=resp.status, ttfb_s=round(time.time() - rec.t_recv, 3))
            rec.mark_upstream_bytes(len(first))
            await self._write(first)
        try:
            async for chunk in iterator:
                self._chunks += 1
                rec.mark_upstream_bytes(len(chunk))
                await self._write(chunk)
        except anyio.get_cancelled_exc_class():
            raise
        except Exception as exc:  # noqa: BLE001
            failure = classify_upstream_error(exc)
            self.reason = "upstream_read_error"
            self._log_upstream_error("read", failure)
            # A truncated body cannot be repaired. Cut the connection so that the client sees an incomplete message.
            raise GatewayAbort(failure.message) from exc
        await self._end_body()
