"""The router as a stage of the transport core: shadow protocol (DESIGN.md (e), evaluation plan 3).

``RouteStage.observe`` is the one call the transport core makes, right after the opt-out
resolution (``process_request``). It runs for clients whose resolved ``stages.route`` is
``shadow`` or ``auto``, computes the router's decision, writes one ``route_decision`` line to
the JSONL log and counts it. **It changes nothing about the request**: not the body, not the
model name, not a header. The traffic keeps following the role assignment of the
role router in LiteLLM. What the router *would* have done is in the log (``chosen``,
``would_redirect``), and what the evidence favours but does not prove is in ``preferred_unproven``.

Applying a decision to the model name is not part of this package version. A client whose
policy says ``route: auto`` is therefore observed like a shadow client, and the resolution that
leaves this stage says ``shadow``, so that ``X-Gateway-Applied`` reports what happens
(``route=shadow``) and not what the policy wished for. The resolution carries the note
``route-auto-observed-only``.

The log line has no text. It carries the structural features (numbers, flags, short enums), the
decision and its rule, and nothing that a client wrote. A failure inside the stage is logged
(``route_error``, class name only) and the request goes on unchanged.

Router v1 (AP-13). With a trained model (``model=``), every observed request is also classified by
the decision model. That runs **off the request path** (a background task, the encoder in a worker
thread) and writes a second line, ``route_model``, next to ``route_decision``: the class the model
sees, its confidence or abstention, the refusal risk, knowledge need and domain, and what the cascade
would choose with the model's class (``chosen``, ``would_redirect``). It never touches the
request, the stickiness record or a header, and a failure (``route_model_error``, class name only) is
logged and forgotten. The request text is read in the task and dropped; nothing of it is logged. The
model decides only among the content classes: a class that follows from structure (video or long
context, review, tools) stays as v0 determined it, and an abstaining model leaves v0's class alone.

Stickiness lives in a store with ``stickiness_get``/``stickiness_set`` (the ``StateStore`` of
AP-11 fits as it is). Without one, a bounded in-memory store is used. The key includes the client:
two clients that happen to use the same session name do not share a choice.
"""

from __future__ import annotations

import asyncio
import re
import time
from collections import OrderedDict
from dataclasses import replace
from typing import TYPE_CHECKING, Any, Final, Protocol

import anyio

from gateway.policy import MODEL_NAME_PATTERN
from gateway.stages.route.dominance import DominanceTable, load_dominance
from gateway.stages.route.features import Features, extract_features
from gateway.stages.route.rules import (
    DEFAULT_READINESS,
    Decision,
    Readiness,
    Rights,
    RouteConfig,
    StickyRecord,
    decide,
)

if TYPE_CHECKING:
    from gateway.obs.log import EventLog
    from gateway.stages.route.model import RouterModel
    from gateway.obs.metrics import Metrics
    from gateway.optout import Resolution

#: Bodies above this size are parsed in a worker thread; smaller ones inline (well under 1 ms).
OFFLOAD_BYTES: Final = 64 * 1024
AUTO_NOTE: Final = "route-auto-observed-only"
_MODEL_RE: Final = re.compile(MODEL_NAME_PATTERN)


class Stickiness(Protocol):
    async def stickiness_get(self, session: str) -> Any | None: ...

    async def stickiness_set(self, session: str, value: Any) -> None: ...


class MemoryStickiness:
    """Bounded in-memory stickiness (least recently used out, idle sessions expire)."""

    def __init__(self, *, max_sessions: int = 10_000, ttl_s: float = 86_400.0, clock: Any = time.monotonic) -> None:
        self._max = max_sessions
        self._ttl = ttl_s
        self._clock = clock
        self._items: OrderedDict[str, tuple[float, Any]] = OrderedDict()

    async def stickiness_get(self, session: str) -> Any | None:
        item = self._items.get(session)
        if item is None:
            return None
        stamp, value = item
        now = self._clock()
        if now - stamp > self._ttl:
            del self._items[session]
            return None
        self._items[session] = (now, value)
        self._items.move_to_end(session)
        return value

    async def stickiness_set(self, session: str, value: Any) -> None:
        self._items[session] = (self._clock(), value)
        self._items.move_to_end(session)
        while len(self._items) > self._max:
            self._items.popitem(last=False)

    def __len__(self) -> int:
        return len(self._items)


def _safe_model(name: str | None) -> str | None:
    if name is None:
        return None
    return name if len(name) <= 64 and _MODEL_RE.match(name) else "<invalid>"


class RouteStage:
    def __init__(
        self,
        table: DominanceTable | None = None,
        *,
        config: RouteConfig | None = None,
        readiness: Readiness = DEFAULT_READINESS,
        stickiness: Stickiness | None = None,
        offload_bytes: int = OFFLOAD_BYTES,
        model: RouterModel | None = None,
    ) -> None:
        self.table = table if table is not None else load_dominance()
        self.config = config or RouteConfig()
        self.readiness = readiness
        self.stickiness: Stickiness = stickiness if stickiness is not None else MemoryStickiness()
        self._offload = offload_bytes
        #: router v1 (AP-13): observes in the shadow only; None means v0 alone
        self.model = model
        self._tasks: set[asyncio.Task[None]] = set()

    async def drain(self) -> None:
        """Wait for the background classifications (shutdown, tests)."""
        while self._tasks:
            await asyncio.gather(*list(self._tasks), return_exceptions=True)

    # ------------------------------------------------------------------ the call of the transport core

    async def observe(
        self, resolution: Resolution, body: bytes, *, log: EventLog, metrics: Metrics, request_id: str
    ) -> Resolution:
        """Decide in the shadow and log. Returns the resolution to use (``auto`` reported as ``shadow``)."""
        mode = resolution.stages.route
        if resolution.bypass or mode == "pinned":
            return resolution
        try:
            return await self._observe(resolution, body, mode, log, metrics, request_id)
        except Exception as exc:  # noqa: BLE001 - the router must never break a request
            metrics.inc("gw_route_decisions_total", mode=mode, scope="error", stage="error", redirect="no")
            log.emit("route_error", request_id, cls=type(exc).__name__)
            return self._reported(resolution, mode)

    async def _observe(
        self, resolution: Resolution, body: bytes, mode: str, log: EventLog, metrics: Metrics, request_id: str
    ) -> Resolution:
        started = time.perf_counter_ns()
        if len(body) > self._offload:
            features = await anyio.to_thread.run_sync(extract_features, body)
        else:
            features = extract_features(body)
        key = self._session_key(resolution)
        record = await self._read_sticky(key, log, request_id)
        decision = decide(
            features,
            table=self.table,
            config=self.config,
            readiness=self.readiness,
            rights=Rights(abliterated=resolution.abliterated_allowed),
            sticky=record,
        )
        await self._write_sticky(key, decision, log, request_id)
        micros = (time.perf_counter_ns() - started) // 1_000
        log.emit("route_decision", request_id, **self.log_fields(mode, features, decision, micros))
        if self.model is not None and decision.scope == "routed":
            self._spawn(self._model_decision(resolution, body, features, decision, mode, log, metrics, request_id))
        metrics.inc(
            "gw_route_decisions_total",
            mode=mode, scope=decision.scope, stage=decision.stage, redirect="yes" if decision.would_redirect else "no",
        )
        return self._reported(resolution, mode)

    # ------------------------------------------------------------------ router v1 in the shadow

    def _spawn(self, coroutine: Any) -> None:
        task = asyncio.ensure_future(coroutine)
        self._tasks.add(task)
        task.add_done_callback(self._tasks.discard)

    async def _model_decision(
        self,
        resolution: Resolution,
        body: bytes,
        features: Features,
        v0: Decision,
        mode: str,
        log: EventLog,
        metrics: Metrics,
        request_id: str,
    ) -> None:
        """Classify with the decision model and log what the cascade would do. Never raises, changes nothing."""
        from gateway.stages.route.model import merge_class  # noqa: PLC0415 - numpy only when a model is configured

        assert self.model is not None
        try:
            prediction = await anyio.to_thread.run_sync(self.model.predict_body, body)
            cls = merge_class(v0.cls, prediction)
            decision = decide(
                features,
                table=self.table,
                config=self.config,
                readiness=self.readiness,
                rights=Rights(abliterated=resolution.abliterated_allowed),
                refusal_risk_high=prediction.refusal_high,
                cls_override=cls,
            )
            log.emit(
                "route_model", request_id,
                mode=mode, applied=False, model_version=self.model.meta.version,
                class_v0=v0.cls, class_v1=cls, **prediction.log_view(),
                chosen=decision.chosen, rule=decision.rule, stage=decision.stage,
                would_redirect=decision.would_redirect, forced=decision.forced,
                preferred_unproven=decision.preferred_unproven, blocked=decision.blocked,
                differs_from_v0=decision.chosen != v0.chosen,
            )
            metrics.inc(
                "gw_route_model_total",
                outcome="abstain" if prediction.abstained else "class",
                redirect="yes" if decision.would_redirect else "no",
            )
        except Exception as exc:  # noqa: BLE001 - the shadow model must never break anything
            metrics.inc("gw_route_model_total", outcome="error", redirect="no")
            log.emit("route_model_error", request_id, cls=type(exc).__name__)

    # ------------------------------------------------------------------ helpers

    @staticmethod
    def _reported(resolution: Resolution, mode: str) -> Resolution:
        """Active routing is not built: what the header says must be what happens."""
        if mode != "auto":
            return resolution
        return replace(
            resolution,
            stages=replace(resolution.stages, route="shadow"),
            notes=resolution.notes + (AUTO_NOTE,),
        )

    @staticmethod
    def _session_key(resolution: Resolution) -> str | None:
        if not resolution.session:
            return None
        return f"{resolution.client_id or '-'}:{resolution.session}"

    async def _read_sticky(self, key: str | None, log: EventLog, request_id: str) -> StickyRecord | None:
        if key is None:
            return None
        try:
            value = await self.stickiness.stickiness_get(key)
        except Exception as exc:  # noqa: BLE001 - a lost choice is a miss (state is never a precondition)
            log.emit("route_state_error", request_id, op="get", cls=type(exc).__name__)
            return None
        if isinstance(value, dict) and isinstance(value.get("model"), str) and isinstance(value.get("role"), str):
            return StickyRecord(value["model"], value["role"])
        return None

    async def _write_sticky(self, key: str | None, decision: Decision, log: EventLog, request_id: str) -> None:
        if key is None or decision.scope != "routed" or decision.chosen is None or decision.sticky == "hit":
            return
        try:
            await self.stickiness.stickiness_set(key, {"model": decision.chosen, "role": decision.role})
        except Exception as exc:  # noqa: BLE001
            log.emit("route_state_error", request_id, op="set", cls=type(exc).__name__)

    @staticmethod
    def log_fields(mode: str, features: Features, decision: Decision, micros: int) -> dict[str, Any]:
        """Everything of the ``route_decision`` line except time and request id. No text."""
        return {
            "mode": mode,
            "applied": False,
            "scope": decision.scope,
            "model": _safe_model(features.model),
            "role": decision.role,
            "class": decision.cls,
            "incumbent": decision.incumbent,
            "chosen": decision.chosen,
            "stage": decision.stage,
            "rule": decision.rule,
            "basis": decision.basis,
            "would_redirect": decision.would_redirect,
            "forced": decision.forced,
            "abstained": decision.abstained,
            "preferred_unproven": decision.preferred_unproven,
            "blocked": decision.blocked,
            "excluded": dict(decision.excluded),
            "sticky": decision.sticky,
            "features": features.log_view(),
            "us": micros,
        }
