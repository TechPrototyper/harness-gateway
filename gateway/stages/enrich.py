"""Protocol and injection in one pass over the request body (AP-10, DESIGN.md (b) steps 6 and 7).

The body is parsed once; the session key is taken from the body **as the client sent it** (before the protocol block
or a knowledge block is added), so that every stage that keys state by session (this one, the pseudonymiser, the taint)
derives the same key. Nothing is serialised again unless something was added: a request that gets neither block goes
out byte for byte as it came.

Both stages are local-model stages. A granted cloud escalation skips them ("Die Eskalation umgeht Router und lokale
Injektion", DESIGN.md (b)), and so does ``Bypass: all``. A failure in here never fails the request: the original body
goes out and one content-free line says why.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from typing import Any

from gateway.obs.log import EventLog
from gateway.obs.metrics import Metrics
from gateway.optout import InjectOutcome, Resolution
from gateway.stages.inject.insert import dump_body
from gateway.stages.inject.pipeline import InjectionStage
from gateway.stages.protocol import ProtocolStage
from gateway.stages.pseudo.mask import session_key


@dataclass(frozen=True, slots=True)
class Enriched:
    body: bytes
    #: For ``X-Gateway-Applied``; None when the injection stage did not run for this request.
    outcome: InjectOutcome | None = None
    protocol: bool = False
    changed: bool = False


class ChatEnricher:
    def __init__(self, protocol: ProtocolStage, inject: InjectionStage | None) -> None:
        self.protocol = protocol
        self.inject = inject

    def wants(self, resolution: Resolution) -> tuple[bool, bool]:
        """(protocol, injection) switches that are on for this request and have a stage behind them."""
        if resolution.bypass or resolution.escalation is not None:
            return False, False
        return resolution.stages.protocol, resolution.stages.inject and self.inject is not None

    async def apply(
        self,
        resolution: Resolution,
        body: bytes,
        *,
        request_id: str,
        tainted: bool,
        log: EventLog,
        metrics: Metrics,
    ) -> Enriched:
        want_protocol, want_inject = self.wants(resolution)
        if not (want_protocol or want_inject):
            return Enriched(body)
        try:
            data = json.loads(body)
        except ValueError:
            return Enriched(body)
        if not isinstance(data, dict) or not isinstance(data.get("messages"), list):
            return Enriched(body)
        outcome: InjectOutcome | None = None
        fields: dict[str, Any] = {}
        changed = False
        added_protocol = False
        try:
            session = session_key(resolution.client_id, resolution.session, data)
            if want_inject:
                assert self.inject is not None
                result = await self.inject.apply(resolution, data, session=session, request_id=request_id, tainted=tainted)
                outcome, fields, changed = result.outcome, result.fields, result.changed
            if want_protocol:
                added_protocol = self.protocol.apply(data)
                changed = changed or added_protocol
        except Exception as exc:  # noqa: BLE001 - enrichment is an optimisation: the request goes out as it came
            log.emit("inject_error", request_id, cls=type(exc).__name__)
            metrics.inc("gw_inject_total", outcome="error")
            return Enriched(body, InjectOutcome(blocks=0) if want_inject else None)
        if want_inject:
            metrics.inc("gw_inject_total", outcome=_label(fields, outcome))
        if added_protocol:
            metrics.inc("gw_protocol_total")
        log.emit("enrich", request_id, protocol=added_protocol, **fields)
        return Enriched(dump_body(data) if changed else body, outcome, added_protocol, changed)


def _label(fields: dict[str, Any], outcome: InjectOutcome | None) -> str:
    if fields.get("ledger") == "hit":
        return "ledger_hit"
    if fields.get("taint") == "unrecorded":
        return "taint_unrecorded"
    if fields.get("search") in ("unavailable", "no-adapter"):
        return "unavailable"
    if outcome is not None and outcome.blocks > 0:
        return "injected"
    return "none"


__all__ = ["ChatEnricher", "Enriched"]
