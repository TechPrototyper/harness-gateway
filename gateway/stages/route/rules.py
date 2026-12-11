"""Router cascade (DESIGN.md (e)): hard rules, then the dominance table, then abstention.

``decide`` is a pure function. It reads the structural features, the client's rights, the
readiness of the candidates and the session's stickiness record, and returns a ``Decision``.
It never touches a model name; applying a decision is not part of this package version (see
``shadow.py``).

The cascade, in order:

1. **Scope.** An explicitly named model is respected (``explicit``); only ``auto`` and the known
   roles are routed. Everything else is out of scope (embeddings, transcription, new names).
2. **Hard rules (stage 1).** A candidate drops out if it is not ready, if the client lacks the
   right to it, if it would be judge or reviewer while being the abliterated model, if the
   prompt does not fit its context (estimated tokens over the limit minus a reserve), if the
   request carries a video and it cannot take one, if a table row excludes it for the class, or
   if it may only be chosen for another class (``abl-model`` for ``refusal_risk``). A judge is
   never from the author's model family while a second family is available.
3. **Stickiness.** The session's earlier choice stays while it is still eligible. A hard rule
   breaks it.
4. **Dominance table (stage 2).** Only for requests whose incumbent is the table's incumbent
   (GPU-B, the ``auto`` default and the main roles). A row redirects only with
   ``redirect: true`` (proven non-inferiority). A preference that is not proven is reported as
   ``preferred_unproven`` and changes nothing.
5. **Abstention.** The incumbent stays, i.e. the current role assignment of the
   role router of LiteLLM. If the incumbent itself is not available the router abstains with
   ``chosen = None`` and leaves the fallbacks to LiteLLM. It never picks a candidate that is not
   ready.

A redirect that is *forced* by a capability (context length, video) is not a quality decision
and needs no table row: the incumbent cannot serve the request at all.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field
from typing import Final, Protocol

from gateway.stages.route.dominance import CLASSES, DominanceTable, Row
from gateway.stages.route.features import Features

AUTO_MODEL: Final = "auto"

#: How v0 recognises each class. ``v1`` classes stay without effect until the decision model of AP-13.
CLASS_DETECTION: Final[dict[str, str]] = {
    "strict_format": "v0: response_format is json_object or json_schema (a subset of what the benchmark measured)",
    "science_reasoning": "v1: needs the content encoder (AP-13)",
    "function_code": "v0: role with the code flag, or at least a quarter of the text in fenced code blocks, no tools",
    "review": "v0: role with the review flag (local-judge, local-review)",
    "refusal_risk": "v1: head of the decision model (AP-13)",
    "tool_calls": "v0: the request offers tools",
    "long_context_video": "v0: hard rule, estimated prompt over the context limit minus reserve, or a video part",
    "general": "default",
}
assert set(CLASS_DETECTION) == set(CLASSES)

#: Share of fenced code in the text from which a request counts as function code.
CODE_SHARE_THRESHOLD: Final = 0.25
#: Tokens kept free below the context limit of a candidate (hard rule for long prompts).
CONTEXT_RESERVE_TOKENS: Final = 16_384

#: Reasons that make a replacement necessary rather than merely unavailable: the incumbent cannot serve
#: the request (capability) or must not (a judge from the author's family). Everything else
#: (not ready, no right) leaves the fallbacks to LiteLLM.
CAPABILITY_REASONS: Final = frozenset({"context", "video"})
FORCING_REASONS: Final = CAPABILITY_REASONS | {"author_family"}
REASON_ORDER: Final = ("not_ready", "no_right", "review", "author_family", "context", "video", "excluded_by_row", "class")


# --------------------------------------------------------------------------- configuration


@dataclass(frozen=True)
class Candidate:
    name: str
    #: model family; a judge must not come from the author's family (second family permitting)
    family: str
    context_limit: int
    video: bool
    abliterated: bool = False
    #: classes for which the router may choose this candidate on its own (None: any)
    selectable_for: frozenset[str] | None = None


@dataclass(frozen=True)
class Role:
    name: str
    #: the model the functional router uses for this role today
    incumbent: str
    review: bool = False
    code: bool = False


#: Snapshot of the live ConfigMap of 10.12.2026 (DESIGN.md 1.4): main roles on gpu-b, all
#: reviewer, writing and helper roles on gpu-a. [V] The mapping must follow LiteLLM's.
DEFAULT_CANDIDATES: Final[tuple[Candidate, ...]] = (
    Candidate("gpu-b", "gpu-b", context_limit=262_144, video=False),
    Candidate("gpu-a", "gpu-a", context_limit=860_160, video=True),
    Candidate(
        "abl-model", "gpu-a", context_limit=860_160, video=True, abliterated=True,
        selectable_for=frozenset({"refusal_risk"}),
    ),
)
DEFAULT_ROLES: Final[tuple[Role, ...]] = (
    Role("auto", "gpu-b"),
    Role("local-main", "gpu-b"),
    Role("local-code", "gpu-b", code=True),
    Role("local-judge", "gpu-a", review=True),
    Role("local-review", "gpu-a", review=True),
    Role("local-fast", "gpu-a"),
    Role("local-counterpart", "gpu-a"),
    Role("local-summary", "gpu-a"),
    Role("prosa", "gpu-a"),
)
#: Order in which a forced choice looks for a replacement. The abliterated model is never a fallback.
FORCED_PRIORITY: Final = ("gpu-b", "gpu-a")


@dataclass(frozen=True)
class RouteConfig:
    candidates: tuple[Candidate, ...] = DEFAULT_CANDIDATES
    roles: Mapping[str, Role] = field(default_factory=lambda: {r.name: r for r in DEFAULT_ROLES})
    context_reserve: int = CONTEXT_RESERVE_TOKENS
    code_share_threshold: float = CODE_SHARE_THRESHOLD

    def candidate(self, name: str) -> Candidate | None:
        return next((c for c in self.candidates if c.name == name), None)


class Readiness(Protocol):
    """Is the candidate able to serve right now? Fed by LiteLLM's readiness and maintenance flags."""

    def is_ready(self, name: str) -> bool: ...


class StaticReadiness:
    """Fixed answers. ``abl-model`` is not ready until J-4 is decided (DESIGN.md (e))."""

    def __init__(self, ready: Mapping[str, bool] | None = None, *, default: bool = True) -> None:
        self._ready = dict(ready or {})
        self._default = default

    def is_ready(self, name: str) -> bool:
        return self._ready.get(name, self._default)


DEFAULT_READINESS: Final = StaticReadiness({"abl-model": False})


@dataclass(frozen=True)
class Rights:
    """What this request is entitled to (from the opt-out resolution)."""

    abliterated: bool = False


@dataclass(frozen=True)
class StickyRecord:
    model: str
    role: str


# --------------------------------------------------------------------------- decision


@dataclass(frozen=True)
class Decision:
    #: ``routed``, ``explicit``, ``unknown_model`` or ``unparsable``
    scope: str
    role: str | None
    cls: str
    incumbent: str | None
    #: where the router stands: a candidate name, or None (abstained without a usable incumbent)
    chosen: str | None
    #: ``hard_rule``, ``sticky``, ``dominance``, ``abstain`` or ``scope``
    stage: str
    #: machine-readable reason, e.g. ``context``, ``dominance:strict-format``, ``incumbent``
    rule: str
    #: ``capability``, ``rule``, ``evidence``, ``sticky`` or ``none``
    basis: str
    abstained: bool
    forced: bool = False
    excluded: Mapping[str, str] = field(default_factory=dict)
    #: a model the evidence favours but does not prove (never acted on)
    preferred_unproven: str | None = None
    blocked: str | None = None
    sticky: str = "none"

    @property
    def would_redirect(self) -> bool:
        return self.chosen is not None and self.incumbent is not None and self.chosen != self.incumbent


def classify(features: Features, role: Role | None, config: RouteConfig, *, over_limit: bool) -> str:
    """Task class from structure and role (v0)."""
    if features.videos or over_limit:
        return "long_context_video"
    if role is not None and role.review:
        return "review"
    if features.tools:
        return "tool_calls"
    if features.response_format in ("json_object", "json_schema"):
        return "strict_format"
    if (role is not None and role.code) or features.code_share >= config.code_share_threshold:
        return "function_code"
    return "general"


def _reasons(
    cand: Candidate,
    features: Features,
    role: Role | None,
    cls: str,
    config: RouteConfig,
    readiness: Readiness,
    rights: Rights,
    table: DominanceTable,
) -> list[str]:
    reasons: list[str] = []
    try:
        ready = bool(readiness.is_ready(cand.name))
    except Exception:  # noqa: BLE001 - an unreadable readiness is "not ready": never choose blindly
        ready = False
    if not ready:
        reasons.append("not_ready")
    if cand.abliterated and not rights.abliterated:
        reasons.append("no_right")
    if cand.abliterated and ((role is not None and role.review) or cls == "review"):
        reasons.append("review")
    if features.tokens_est > cand.context_limit - config.context_reserve:
        reasons.append("context")
    if features.videos and not cand.video:
        reasons.append("video")
    if any(cand.name in row.excludes for row in table.rows_for(cls)):
        reasons.append("excluded_by_row")
    if cand.selectable_for is not None and cls not in cand.selectable_for:
        reasons.append("class")
    return reasons


def _first_reason(reasons: list[str]) -> str:
    return min(reasons, key=REASON_ORDER.index)


def _evaluated_requirements_met(
    row: Row, *, rights: Rights, role: Role | None, cls: str, eligible: set[str], refusal_risk_high: bool
) -> str | None:
    """None if every evaluated requirement holds, else the first one that does not."""
    checks = {
        "abliterated-right": rights.abliterated,
        "refusal-risk-high": refusal_risk_high,
        "not-review": not ((role is not None and role.review) or cls == "review"),
        "candidate-ready": row.prefer in eligible if row.prefer else False,
    }
    for name in row.requires:
        if name in checks and not checks[name]:
            return name
    return None


def decide(
    features: Features,
    *,
    table: DominanceTable,
    config: RouteConfig | None = None,
    readiness: Readiness = DEFAULT_READINESS,
    rights: Rights = Rights(),
    sticky: StickyRecord | None = None,
    author_family: str | None = None,
    refusal_risk_high: bool = False,
    cls_override: str | None = None,
) -> Decision:
    """The router cascade for one request. Pure; never raises for any ``Features``."""
    cfg = config or RouteConfig()
    if not features.parsed:
        return Decision("unparsable", None, "general", None, None, "scope", "unparsable", "none", abstained=True)
    model = features.model
    if model is None:
        return Decision("unknown_model", None, "general", None, None, "scope", "no_model", "none", abstained=True)
    role = cfg.roles.get(model)
    if role is None:
        if cfg.candidate(model) is not None:
            # a model the client named on purpose is respected, whatever the router would think
            return Decision("explicit", None, "general", model, model, "scope", "explicit_model", "none", abstained=True)
        return Decision("unknown_model", None, "general", None, None, "scope", "unknown_model", "none", abstained=True)

    incumbent = role.incumbent
    flash_limit = (cfg.candidate(table.incumbent).context_limit if cfg.candidate(table.incumbent) else 0) - cfg.context_reserve
    over_limit = bool(flash_limit) and features.tokens_est > flash_limit
    cls = cls_override or classify(features, role, cfg, over_limit=over_limit)

    excluded: dict[str, str] = {}
    all_reasons: dict[str, list[str]] = {}
    eligible: set[str] = set()
    for cand in cfg.candidates:
        reasons = _reasons(cand, features, role, cls, cfg, readiness, rights, table)
        if reasons:
            all_reasons[cand.name] = reasons
            excluded[cand.name] = _first_reason(reasons)
        else:
            eligible.add(cand.name)
    if role.review and author_family is not None:
        other_family = {n for n in eligible if cfg.candidate(n) is not None and cfg.candidate(n).family != author_family}
        if other_family and other_family != eligible:
            for name in sorted(eligible - other_family):
                excluded[name] = "author_family"
                all_reasons.setdefault(name, []).append("author_family")
            eligible = other_family

    def result(chosen: str | None, stage: str, rule: str, basis: str, **extra: object) -> Decision:
        return Decision(
            "routed", role.name, cls, incumbent, chosen, stage, rule, basis,
            abstained=bool(extra.pop("abstained", False)),
            excluded=dict(sorted(excluded.items())),
            **extra,  # type: ignore[arg-type]
        )

    # ---- stickiness: the choice of the first turn stays until a hard rule breaks it
    sticky_state = "none"
    if sticky is not None:
        if sticky.role != role.name:
            sticky_state = "broken:role_changed"
        elif sticky.model in eligible:
            return result(sticky.model, "sticky", "sticky", "sticky", sticky="hit")
        else:
            sticky_state = "broken:" + excluded.get(sticky.model, "not_eligible")

    incumbent_ok = incumbent in eligible
    incumbent_reasons = all_reasons.get(incumbent, [])

    # ---- the incumbent cannot or must not serve the request: a hard rule decides, not quality
    if not incumbent_ok and set(incumbent_reasons) & FORCING_REASONS:
        why = _first_reason([r for r in incumbent_reasons if r in FORCING_REASONS])
        for name in FORCED_PRIORITY:
            if name in eligible:
                return result(
                    name, "hard_rule", "forced:" + why, "capability" if why in CAPABILITY_REASONS else "rule",
                    forced=True, sticky=sticky_state,
                )
        return result(None, "hard_rule", "no_candidate", "none", abstained=True, sticky=sticky_state)

    # ---- stage 2: the dominance table, only where the incumbent is the table's incumbent
    preferred_unproven: str | None = None
    blocked: str | None = None
    if incumbent == table.incumbent:
        for row in table.rows_for(cls):
            if row.prefer is None:
                continue
            if row.prefer == incumbent:
                if row.verdict == "incumbent" and incumbent_ok:
                    return result(incumbent, "dominance", "dominance:" + row.id, "evidence", sticky=sticky_state)
                continue
            if row.redirect:
                missing = _evaluated_requirements_met(
                    row, rights=rights, role=role, cls=cls, eligible=eligible, refusal_risk_high=refusal_risk_high
                )
                if missing is None and row.prefer in eligible:
                    return result(row.prefer, "dominance", "dominance:" + row.id, "evidence", sticky=sticky_state)
                preferred_unproven, blocked = row.prefer, missing or "candidate_not_eligible"
            else:
                preferred_unproven = row.prefer
                blocked = "unproven" if not row.requires else "unproven+" + "+".join(row.requires)
                break

    # ---- abstention: whatever the role assignment says today
    if incumbent_ok:
        return result(
            incumbent, "abstain", "incumbent", "none", abstained=True,
            preferred_unproven=preferred_unproven, blocked=blocked, sticky=sticky_state,
        )
    return result(
        None, "abstain", "incumbent_unavailable", "none", abstained=True,
        preferred_unproven=preferred_unproven, blocked=blocked, sticky=sticky_state,
    )


def choose_for_class(
    table: DominanceTable,
    cls: str,
    *,
    config: RouteConfig | None = None,
    readiness: Readiness = DEFAULT_READINESS,
    rights: Rights = Rights(),
    role: str = AUTO_MODEL,
) -> Decision:
    """The decision for a request of known class with no structural constraints (offline replay)."""
    return decide(
        Features(parsed=True, model=role),
        table=table, config=config, readiness=readiness, rights=rights, cls_override=cls,
    )
