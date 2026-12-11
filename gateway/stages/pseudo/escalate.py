"""The escalation guard (K7, DESIGN.md (f) "Ablauf" and "restricted-Sperre und confidential-Sperre", AP-16).

One entry point, :meth:`EscalationGuard.run`, for a request that ``process_request`` (AP-04) has granted an escalation.
It walks the steps of (f) in this order and stops at the first refusal. **Nothing is sent before the last step passed,
and no parameter lifts any refusal.**

====  ==========================================  =============================================================
Step  What                                        Refusal
====  ==========================================  =============================================================
1     Right (again, independent of AP-04)         403 ``escalation_not_permitted``
2a    Taint derived from the request              403 ``escalation_blocked_licensed``
2b    Taint remembered in the session             403 ``escalation_blocked_licensed`` (state cannot answer: 503)
2c    Fingerprint check on the original text      403 ``escalation_blocked_licensed`` (``hit``)
                                                  503 ``escalation_check_unavailable`` (``unknown``)
3     PII detection (``PseudoStage.survey``)      503 ``pii_unavailable``
3b    Entities the detector missed by shape       422 ``escalation_masking_incomplete``
4     Carrying-entity test                        422 ``escalation_rejected_unmaskable`` (judge down: 503)
5, 6  Replace, check the rest                     422 ``escalation_masking_incomplete`` and friends (AP-15)
6b    Fingerprint check on the masked text        like 2c
====  ==========================================  =============================================================

``unmaskable: allow-public`` only changes step 4: carrying **organisations** that occur in the local open corpus as
public entities stay in clear, everything else is replaced. A carrying natural person, place or identifier is still a
refusal. Steps 1 to 3b do not know the parameter at all.

Every decision, granted or refused, leaves one audit line (``escalation_audit``): time, request id, client, target model,
number of replacements per type, the reason. No content, no table value, no session name, no source name.
"""

from __future__ import annotations

import json
from collections import Counter
from collections.abc import Sequence
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, Final, Protocol

import anyio

from gateway.obs.log import EventLog
from gateway.obs.metrics import Metrics
from gateway.policy import ClientPolicy, PolicyConfig, locked_sensitivity
from gateway.restricted_sources import RestrictedSources
from gateway.stages.inject.retrieve import KnowledgeClient, KnowledgeUnavailable, TaintResult
from gateway.stages.pseudo import essential as essential_module
from gateway.stages.pseudo.essential import Assessment, EssentialJudge, EssentialUnavailable, Occurrence
from gateway.stages.pseudo.mask import (
    Prepared,
    PseudoError,
    PseudoStage,
    SurveyUnit,
    collect_units,
    session_key,
)
from gateway.stages.pseudo.taint import (
    REASON_FINGERPRINT,
    REASON_SESSION,
    SessionTaint,
    TaintTracker,
    derive_request_taint,
)

if TYPE_CHECKING:
    from gateway.optout import Resolution

#: Words per text window of the fingerprint check, and how far the next window moves on. A passage shorter than the
#: difference of the two lies completely inside one window, so a quotation is not diluted by a long text around it.
WINDOW_WORDS: Final = 200
WINDOW_STRIDE: Final = 100
#: Parallel calls to the knowledge adapter for one check.
CHECK_CONCURRENCY: Final = 4

LOCAL_ALTERNATIVE: Final = "Run the task on a local model instead (for example the role local-main)."


class EscalationRefused(PseudoError):
    """A refusal of the guard. ``reason`` is the content-free code for the audit line; ``types`` the entity types that carried the task."""

    def __init__(
        self,
        status: int,
        code: str,
        message: str,
        *,
        reason: str,
        types: Sequence[str] = (),
        retryable: bool = False,
    ) -> None:
        super().__init__(status, code, message, counts=dict(Counter(types)), retryable=retryable)
        self.reason = reason
        self.types = tuple(types)


class GuardEnvironment(Protocol):
    """What the guard reads from the running gateway. Read at every request, so tests and operators may swap parts."""

    policy: PolicyConfig
    log: EventLog
    metrics: Metrics
    restricted: RestrictedSources
    pseudo: PseudoStage | None
    knowledge: KnowledgeClient | None
    taint: TaintTracker
    judge: EssentialJudge | None


@dataclass(slots=True)
class _Audit:
    request_id: str
    client: str | None
    target: str
    unmaskable: str
    sensitivity: str
    checks: dict[str, str]
    essential_types: tuple[str, ...] = ()
    judged: bool = False
    risk: float = 0.0
    kept_orgs: int = 0


def _words(text: str) -> list[str]:
    return text.split()


def windows(text: str, size: int = WINDOW_WORDS, stride: int = WINDOW_STRIDE) -> list[str]:
    """The text, or overlapping windows of ``size`` words when it is longer."""
    words = _words(text)
    if len(words) <= size:
        return [text]
    out: list[str] = []
    i = 0
    while True:
        out.append(" ".join(words[i : i + size]))
        if i + size >= len(words):
            return out
        i += stride


def check_targets(texts: Sequence[str]) -> list[str]:
    """What goes to ``/taint/check``: the whole request (windowed), and every unit on its own (windowed) if there are several.

    At least one target always exists, so that an adapter that cannot be reached is noticed even for a short request.
    """
    joined = "\n".join(texts)
    targets: list[str] = windows(joined)
    if len(texts) > 1:
        for text in texts:
            if len(_words(text)) >= 8:
                targets.extend(windows(text))
    return list(dict.fromkeys(targets))


class EscalationGuard:
    def __init__(self, env: GuardEnvironment) -> None:
        self.env = env

    # ------------------------------------------------------------------ entry point

    async def run(self, body: bytes, resolution: Resolution, *, request_id: str) -> Prepared:
        """Admit the request and mask it, or raise :class:`PseudoError` (usually :class:`EscalationRefused`). Nothing was sent either way."""
        assert resolution.escalation is not None
        audit = _Audit(
            request_id=request_id,
            client=resolution.client_id,
            target=resolution.escalation.model,
            unmaskable=resolution.escalation.unmaskable,
            sensitivity=resolution.sensitivity,
            checks={},
        )
        try:
            prepared = await self._run(body, resolution, audit)
        except EscalationRefused as exc:
            self._audit("rejected", exc.reason, audit, status=exc.status, code=exc.code)
            raise
        except PseudoError as exc:  # detector down, unmaskable content, masking incomplete (AP-15)
            self._audit("rejected", exc.code, audit, status=exc.status, code=exc.code, counts=exc.counts)
            raise
        self._audit("granted", "masked", audit, replaced=dict(sorted(prepared.stats.replaced.items())))
        return prepared

    # ------------------------------------------------------------------ the steps

    async def _run(self, body: bytes, resolution: Resolution, audit: _Audit) -> Prepared:
        env = self.env
        self._step1_right(resolution)
        await self._step2_licensed(body, resolution, audit)
        stage = env.pseudo
        if stage is None:
            raise EscalationRefused(
                503,
                "pseudonymiser_unavailable",
                "the pseudonymiser is not configured (GATEWAY_PII_URL), so nothing is sent to the cloud",
                reason="pseudonymiser_unavailable",
            )
        units = await stage.survey(body)  # step 3
        self._step3b_uncovered(units)
        keep = await self._step4_carrying(units, resolution, audit)
        prepared = await stage.prepare(body, resolution, keep=keep)  # steps 5 and 6
        audit.kept_orgs = len(keep)
        await self._fingerprint(prepared.body, audit, stage_label="masked")
        return prepared

    def _step1_right(self, resolution: Resolution) -> None:
        """The right to escalate, checked again here and without trusting the resolution: a locked class, a bypass or a
        missing token end the matter. ``process_request`` should have stopped these already; this is the second lock."""
        policy: ClientPolicy = resolution.policy
        esc = resolution.escalation
        refused = (
            esc is None
            or resolution.bypass
            or not resolution.authenticated
            or locked_sensitivity(resolution.sensitivity)
            or not policy.cloud_permitted(requested_sensitivity=resolution.sensitivity, tainted=False)
            or policy.cloud_target(esc.model) is None
            or (esc.unmaskable == "allow-public" and not policy.allow_public_permitted(requested_sensitivity=resolution.sensitivity))
        )
        if refused:
            raise EscalationRefused(
                403,
                "escalation_not_permitted",
                "this client or request may not use the cloud escalation",
                reason="not_permitted",
            )

    async def _step2_licensed(self, body: bytes, resolution: Resolution, audit: _Audit) -> None:
        env = self.env
        blocked = derive_request_taint(env.restricted, body)
        key = session_key(resolution.client_id, resolution.session, _json_or_empty(body))
        if blocked is not None:
            await env.taint.record(key, blocked)
            audit.checks["taint"] = blocked
            raise self._blocked(blocked)
        session = await env.taint.lookup(key)
        audit.checks["session_taint"] = session.status
        self._session_verdict(session)
        await self._fingerprint(body, audit, stage_label="original", session_key=key)

    def _session_verdict(self, session: SessionTaint) -> None:
        if session.status == "tainted":
            raise self._blocked(REASON_SESSION)
        if session.status == "unknown":
            raise EscalationRefused(
                503,
                "escalation_check_unavailable",
                "the session state cannot say whether the session carries a restricted taint, so nothing is sent to the cloud",
                reason=session.reason or "state_unavailable",
                retryable=True,
            )

    @staticmethod
    def _blocked(reason: str) -> EscalationRefused:
        return EscalationRefused(
            403,
            "escalation_blocked_licensed",
            "the request or its session touches a restricted (licensed) source; it is never sent to the cloud, whatever the parameters",
            reason=reason,
        )

    async def _fingerprint(self, body: bytes, audit: _Audit, *, stage_label: str, session_key: str | None = None) -> None:
        """Fingerprint check over all text that would leave. ``hit`` and ``unknown`` refuse. A hit taints the session for good."""
        env = self.env
        knowledge = env.knowledge
        if knowledge is None:
            audit.checks[f"fingerprint_{stage_label}"] = "unknown"
            raise self._unknown("knowledge_not_configured")
        parsed = _json_or_empty(body)
        texts = [u.text for u in collect_units(parsed).units] if parsed else []
        results = await _run_checks(knowledge, check_targets(texts), stage_label, audit.request_id)
        verdict = _combine(results)
        audit.checks[f"fingerprint_{stage_label}"] = verdict
        if verdict == "hit":
            if session_key is not None:
                await env.taint.record(session_key, REASON_FINGERPRINT)
            raise self._blocked(REASON_FINGERPRINT)
        if verdict == "unknown":
            reasons = sorted({r.reason or "unknown" for r in results if r.verdict == "unknown"})
            raise self._unknown(reasons[0] if reasons else "unknown")

    @staticmethod
    def _unknown(reason: str) -> EscalationRefused:
        return EscalationRefused(
            503,
            "escalation_check_unavailable",
            "the check against licensed sources could not be completed, so nothing is sent to the cloud (unknown means refusal)",
            reason=f"unknown:{reason}",
            retryable=True,
        )

    @staticmethod
    def _step3b_uncovered(units: Sequence[SurveyUnit]) -> None:
        missed = essential_module.uncovered(units)
        if missed:
            counts = Counter(o.type for o in missed)
            raise EscalationRefused(
                422,
                "escalation_masking_incomplete",
                "the text names persons or organisations that the detection did not recognise (types: "
                + ", ".join(f"{t} x{n}" for t, n in sorted(counts.items()))
                + "); nothing was sent to the cloud. " + LOCAL_ALTERNATIVE,
                reason="uncovered_entity",
                types=[o.type for o in missed],
            )

    async def _step4_carrying(self, units: Sequence[SurveyUnit], resolution: Resolution, audit: _Audit) -> frozenset[str]:
        """The carrying-entity test. Returns the organisation names that may stay in clear (empty unless ``allow-public`` applies)."""
        env = self.env
        try:
            result: Assessment = await essential_module.assess(units, env.judge)
        except EssentialUnavailable as exc:
            raise EscalationRefused(
                503,
                "escalation_check_unavailable",
                "the check whether the task depends on a real identity is not available, so nothing is sent to the cloud",
                reason=f"essential_unavailable:{exc.reason}",
                retryable=True,
            ) from exc
        audit.judged, audit.risk = result.judged, result.risk
        audit.checks["carrying"] = "yes" if result.essential else "no"
        if not result.essential:
            return frozenset()
        audit.essential_types = result.types
        carrying = result.entities or tuple(essential_module.occurrences(units)) + tuple(essential_module.shape_occurrences(units))
        if resolution.escalation is not None and resolution.escalation.unmaskable == "allow-public":
            keep = await self._public_organisations(carrying, resolution, audit)
            if keep is not None:
                return keep
        types = result.types or tuple(sorted({o.type for o in carrying}))
        raise EscalationRefused(
            422,
            "escalation_rejected_unmaskable",
            "the task depends on the real identity of a recognised entity (types: "
            + (", ".join(types) or "unknown")
            + "), which pseudonymisation would destroy; nothing was sent to the cloud. " + LOCAL_ALTERNATIVE,
            reason="carrying:" + ",".join(result.reasons),
            types=list(types),
        )

    async def _public_organisations(self, carrying: Sequence[Occurrence], resolution: Resolution, audit: _Audit) -> frozenset[str] | None:
        """``allow-public``: all carrying entities must be organisations that the local open corpus knows as public entities.

        None means "not applicable" (refuse as under ``reject``). Natural persons never qualify, nor do places or identifiers.
        """
        knowledge = self.env.knowledge
        if knowledge is None or not carrying:
            return None
        if any(o.type != "ORG" for o in carrying):
            return None
        names = list(dict.fromkeys(o.surface.strip() for o in carrying))
        for name in names:
            if not await _is_public_organisation(knowledge, name, audit.request_id):
                return None
        audit.checks["allow_public"] = "applied"
        return frozenset(names)

    # ------------------------------------------------------------------ audit

    def audit_denied(self, request_id: str, client: str | None, code: str, *, status: int) -> None:
        """The audit line of a refusal that the opt-out protocol (AP-04) spoke before the guard was entered: rights, locks, token."""
        self.env.log.emit(
            "escalation_audit", request_id, decision="rejected", reason=code, client=client, target=None, stage="optout", status=status, checks={}
        )
        self.env.metrics.inc("gw_escalation_total", decision="rejected", reason=code)

    def _audit(self, decision: str, reason: str, audit: _Audit, **extra: Any) -> None:
        env = self.env
        env.log.emit(
            "escalation_audit",
            audit.request_id,
            decision=decision,
            reason=reason,
            client=audit.client,
            target=audit.target,
            unmaskable=audit.unmaskable,
            sensitivity=audit.sensitivity,
            checks=dict(sorted(audit.checks.items())),
            carrying_types=list(audit.essential_types),
            judged=audit.judged,
            risk=audit.risk,
            kept_orgs=audit.kept_orgs,
            **extra,
        )
        env.metrics.inc("gw_escalation_total", decision=decision, reason=reason.split(":")[0])


# --------------------------------------------------------------------------- helpers


def _json_or_empty(body: bytes) -> dict[str, Any]:
    try:
        parsed = json.loads(body)
    except ValueError:
        return {}
    return parsed if isinstance(parsed, dict) else {}


def _combine(results: Sequence[TaintResult]) -> str:
    """``hit`` beats ``unknown`` beats ``clean``: one hit anywhere blocks, one unanswered question blocks."""
    verdicts = {r.verdict for r in results}
    if "hit" in verdicts:
        return "hit"
    if "unknown" in verdicts or not results:
        return "unknown"
    return "clean"


async def _run_checks(knowledge: KnowledgeClient, targets: Sequence[str], stage_label: str, request_id: str) -> list[TaintResult]:
    results: list[TaintResult | None] = [None] * len(targets)
    limit = anyio.Semaphore(CHECK_CONCURRENCY)

    async def one(i: int) -> None:
        async with limit:
            try:
                results[i] = await knowledge.taint_check(targets[i], stage=stage_label, request_id=request_id)  # type: ignore[arg-type]
            except Exception:  # noqa: BLE001 - whatever goes wrong is an unanswered question, and that blocks
                results[i] = TaintResult("unknown", reason="client-error")

    async with anyio.create_task_group() as group:
        for i in range(len(targets)):
            group.start_soon(one, i)
    return [r for r in results if r is not None]


async def _is_public_organisation(knowledge: KnowledgeClient, name: str, request_id: str) -> bool:
    """The name occurs in the title or text of a hit of the local *open* corpus. The adapter answers with open sources only."""
    if len(name) < 3:
        return False
    try:
        found = await knowledge.search(name, policy=ClientPolicy(), k=5, requested_sensitivity="public", request_id=request_id)
    except KnowledgeUnavailable:
        return False
    except Exception:  # noqa: BLE001 - not provable means not public
        return False
    needle = " ".join(name.casefold().split())
    for hit in found.hits:
        if hit.source_class != "lokal-offen":
            continue
        if needle in " ".join(f"{hit.title} {hit.text}".casefold().split()):
            return True
    return False
