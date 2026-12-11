"""Policy data model (AP-01: data model only; the opt-out protocol itself is AP-04).

Design rules encoded here (DESIGN.md (d), (e), (f)):

* Every field default is the *restrictive* choice. A client that is not listed, and a
  listed client that omits a field, gets no cloud escalation, no external fetches, no
  abliterated model and the highest sensitivity class.
* Cloud escalation defaults to "never" and, when a request would escalate, the handling of
  unmaskable entities defaults to "reject".
* Four things are *invariants* and cannot be expressed in a policy file: the transport
  core, content-free logging, the restricted lock and the confidential lock. The schema has no field
  for them, the loader rejects any attempt to configure them with a dedicated message, and
  the effective-rights methods below enforce the locks even on objects that bypassed
  validation (``model_construct``).
* A client of sensitivity ``confidential`` or ``restricted`` can never escalate and never trigger an
  external fetch. The former name of ``confidential`` was ``mandat``; it is still accepted wherever a
  sensitivity is read (policy file, header, body field) and normalised to ``confidential``. A session carrying a taint (licensed source injected, rechtsdatenbank
  tool result seen, DMS tools present) can never escalate or fetch either.
* Switching a stage off can only remove processing, never widen rights. The model offers
  no way to express the opposite.
"""

from __future__ import annotations

from collections.abc import Mapping
from types import MappingProxyType
from typing import Annotated, Any, Final, Literal, get_args

from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    StrictBool,
    StrictInt,
    StringConstraints,
    ValidationError,
    model_validator,
)

# --------------------------------------------------------------------------- vocabulary

Sensitivity = Literal["public", "intern", "confidential", "restricted"]
SENSITIVITY_ORDER: Final[tuple[str, ...]] = get_args(Sensitivity)
#: Former names of sensitivity classes, accepted on input and normalised. ``mandat`` was renamed to
#: ``confidential``; the running policies and older clients may still send it.
SENSITIVITY_ALIASES: Final[Mapping[str, str]] = MappingProxyType({"mandat": "confidential"})

CloudMode = Literal["never", "on-request"]
RouteMode = Literal["pinned", "shadow", "auto"]
SourceClass = Literal["lokal-offen", "lokal-lizenziert", "extern-gecacht"]
PlannerMode = Literal["none", "llm"]
InjectHistory = Literal["drop", "keep"]
StageName = Literal["inject", "protocol", "route", "toolguard", "jsonguard", "loopguard", "heartbeat"]
STAGE_NAMES: Final[tuple[str, ...]] = get_args(StageName)
#: Per-client mode of the tool guard (AP-05, gateway/stages/toolguard.py).
ToolguardMode = Literal["off", "repair", "retry", "reject", "repair+retry"]
TOOLGUARD_MODES: Final[tuple[str, ...]] = get_args(ToolguardMode)
#: Per-client mode of the loop guard (gateway/stages/loopguard.py, docs/loop-waechter.md).
LoopguardMode = Literal["off", "observe", "enforce"]
LOOPGUARD_MODES: Final[tuple[str, ...]] = get_args(LoopguardMode)
#: Retries of the tool guard: a limit on attempts, never on tokens (DESIGN.md J-14).
DEFAULT_TOOLGUARD_RETRIES: Final = 2
MAX_TOOLGUARD_RETRIES: Final = 10

#: Value of ``X-Gateway-Unmaskable`` when the client sends none. Never configurable.
DEFAULT_UNMASKABLE: Final = "reject"
UNMASKABLE_VALUES: Final[tuple[str, ...]] = ("reject", "allow-public")

#: Pass-through model names: the caller owns all parameters (DESIGN.md (d), rule 4).
RAW_MODEL_PREFIX: Final = "raw-"
#: Escalation target alias for ``X-Gateway-Escalate: default``: the first model of the
#: client's ``cloud.models``.
ESCALATE_DEFAULT: Final = "default"
#: Abliterated models known to the gateway unless the policy lists others (DESIGN.md (e), J-4, J-10).
DEFAULT_ABLITERATED_MODELS: Final[tuple[str, ...]] = ("abl-model",)

CLIENT_ID_PATTERN: Final = r"^[a-z0-9][a-z0-9._-]{0,62}$"
SECRET_NAME_PATTERN: Final = r"^[A-Za-z0-9][A-Za-z0-9._-]{0,62}$"
MODEL_NAME_PATTERN: Final = r"^[A-Za-z0-9][A-Za-z0-9._:/-]{0,127}$"

ClientId = Annotated[str, StringConstraints(pattern=CLIENT_ID_PATTERN)]
#: Name of a secret (file name or Kubernetes key). The token itself never goes into the policy.
SecretName = Annotated[str, StringConstraints(pattern=SECRET_NAME_PATTERN)]
ModelName = Annotated[str, StringConstraints(pattern=MODEL_NAME_PATTERN)]
ToolPattern = Annotated[str, StringConstraints(min_length=1, max_length=128)]

#: Things that no policy, header or body field may switch off (DESIGN.md (d), rule 3).
INVARIANTS: Final[Mapping[str, str]] = MappingProxyType(
    {
        "transport": "transport core (keepalive, no read timeout, SSE error events)",
        "content_free_logging": "logging without prompt or response content",
        "restricted_lock": "restricted lock (client class, session taint, provenance marks, fingerprint)",
        "confidential_lock": "confidential lock (no cloud, no external fetch for confidential clients)",
    }
)

#: Spellings that people may try in order to configure an invariant. Used only to give a
#: precise error message; the schema (``extra="forbid"``) would reject them anyway.
_PROTECTED_KEYS: Final[frozenset[str]] = frozenset(
    {
        "invariant",
        "invariants",
        "transport",
        "logging",
        "log_content",
        "content_logging",
        "content_free_logging",
        "restricted",
        "restricted_lock",
        "restricted_sperre",
        "restricted_block",
        "disable_restricted",
        "confidential_lock",
        "confidential_sperre",
        "disable_confidential_lock",
        # former names of the confidential lock
        "mandate_lock",
        "mandat_lock",
        "mandatssperre",
        "mandats_sperre",
        "disable_mandate_lock",
        "fingerprint",
        "fingerprint_check",
        "taint_check",
        "disable_taint",
    }
)


class PolicyError(ValueError):
    """The policy document is invalid. The message is meant for the operator."""


def normalise_sensitivity(value: str) -> str:
    """Canonical name of a sensitivity class: former names (``mandat``) become the current one (``confidential``).

    Only the name changes; rank and protection are those of the canonical class. Unknown names are returned
    unchanged, so the caller's own validation rejects them.
    """
    return SENSITIVITY_ALIASES.get(value, value)


def sensitivity_rank(value: str) -> int:
    """Position in the order public < intern < confidential < restricted (``mandat`` counts as ``confidential``)."""
    return SENSITIVITY_ORDER.index(normalise_sensitivity(value))


def tighten(base: str, requested: str | None) -> str:
    """Combine the client's sensitivity with a requested one: result is never below ``base``."""
    base = normalise_sensitivity(base)
    if requested is None:
        return base
    requested = normalise_sensitivity(requested)
    return requested if sensitivity_rank(requested) > sensitivity_rank(base) else base


_CONFIDENTIAL_RANK: Final = sensitivity_rank("confidential")


def locked_sensitivity(value: str) -> bool:
    """True for the classes covered by the confidential lock and the restricted lock."""
    return sensitivity_rank(value) >= _CONFIDENTIAL_RANK


def _normalise_key(name: str) -> str:
    return name.strip().lower().replace("-", "_")


def is_invariant_name(name: str) -> bool:
    """True if ``name`` is a spelling of a non-switchable invariant (restricted lock, confidential lock, ...).

    Used by the opt-out protocol to answer ``Disable: restricted_lock`` with a dedicated message
    instead of the generic "unknown value".
    """
    return isinstance(name, str) and _normalise_key(name) in _PROTECTED_KEYS


def is_raw_model(name: str | None) -> bool:
    """``raw-*`` model names are pass-through names (DESIGN.md (d), rule 4)."""
    return isinstance(name, str) and name.startswith(RAW_MODEL_PREFIX)


# --------------------------------------------------------------------------- models


class _Model(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)


class StageSwitches(_Model):
    """Default state of the processing stages for a client (``X-Gateway-Disable`` removes)."""

    inject: StrictBool = False
    protocol: StrictBool = False
    toolguard: StrictBool = True
    jsonguard: StrictBool = True
    #: Loop guard: on for every client, also for one without an entry. What it does is ``loopguard.mode``.
    loopguard: StrictBool = True
    heartbeat: StrictBool = True
    route: RouteMode = "pinned"


class ToolguardPolicy(_Model):
    """How the tool guard treats a faulty tool call of this client (``stages.toolguard`` switches it on)."""

    mode: ToolguardMode = "repair+retry"
    #: Upper bound on extra upstream attempts per request (modes ``retry`` and ``repair+retry``).
    max_retries: Annotated[StrictInt, Field(ge=0, le=MAX_TOOLGUARD_RETRIES)] = DEFAULT_TOOLGUARD_RETRIES


class LoopguardPolicy(_Model):
    """What the loop guard does for this client when it finds a destructive loop (``stages.loopguard`` switches it on).

    ``observe`` (the default, also for clients without an entry) reports: log line, metric, a note in the ``gateway``
    field. ``enforce`` ends the loop: a tool loop gets one final turn without tools (``tool_choice: "none"`` and a note
    to the model, so it ends as text), a looping stream is closed with a finish reason; both say so in
    ``gateway.loop_break``. Every threshold counts repetitions of the same thing. None of them is a ceiling on the size
    of an answer; the gateway has none.
    """

    mode: LoopguardMode = "observe"
    #: Final turn after a tool loop (mode ``enforce``): ``keep`` sends ``tool_choice: "none"`` and leaves ``tools`` in
    #: the request; ``drop`` removes ``tools`` and ``tool_choice``, for an engine that calls tools in spite of ``none``.
    final_turn_tools: Literal["keep", "drop"] = "keep"
    #: Tool level: the same call with the same result (or the same cycle of calls) this often in a row.
    tool_repeats: Annotated[StrictInt, Field(ge=2, le=50)] = 3
    #: Tool level: the same failing call this often in a row (3: sent again twice after the first error answer).
    tool_error_repeats: Annotated[StrictInt, Field(ge=2, le=50)] = 3
    #: Tool level: longest cycle, in steps.
    tool_max_period: Annotated[StrictInt, Field(ge=2, le=32)] = 8
    #: Text level: the block at the end of the stream has repeated directly at least this often.
    text_repeats: Annotated[StrictInt, Field(ge=2, le=1000)] = 3
    #: Text level: length of the frequent n-gram and how often it must have occurred (30 and 20, arXiv 2512.12895).
    text_ngram: Annotated[StrictInt, Field(ge=4, le=200)] = 30
    text_ngram_count: Annotated[StrictInt, Field(ge=2, le=1000)] = 20
    #: Text level: length of one check window in text tokens, and the score (net number of looping windows) that ends
    #: the stream.
    text_check_tokens: Annotated[StrictInt, Field(ge=10, le=2000)] = 100
    text_persist: Annotated[StrictInt, Field(ge=1, le=100)] = 5


class JsonguardPolicy(_Model):
    """Options of the JSON guard for a client (the on/off switch is ``stages.jsonguard``)."""

    #: Also hand the ``json_schema`` of a request to the engine as guided decoding (parameter style:
    #: ``Settings.jsonguard_guided_style``). Off by default: whether the engine offers it is open **[V]**.
    guided: StrictBool = False


class InjectPolicy(_Model):
    sources: tuple[SourceClass, ...] = ("lokal-offen",)
    planner: PlannerMode = "none"
    #: What happens to the knowledge block of an earlier user turn (AP-10, DESIGN.md (c), J-6): ``drop`` removes it
    #: (the context stays small), ``keep`` puts it back (the engine's prefix cache survives). None: the gateway setting.
    history: InjectHistory | None = None

    @model_validator(mode="after")
    def _unique(self) -> InjectPolicy:
        if len(set(self.sources)) != len(self.sources):
            raise ValueError("inject.sources contains duplicates")
        return self


class CloudPolicy(_Model):
    """Cloud escalation rights. ``mode: never`` is the default and the only value for locked clients."""

    mode: CloudMode = "never"
    models: tuple[ModelName, ...] = ()
    #: Client may ask for ``X-Gateway-Unmaskable: allow-public``. The default per request
    #: stays ``reject`` either way.
    allow_public: StrictBool = False


class TaintTools(_Model):
    """Tool-name patterns (fnmatch) that taint a session, see DESIGN.md (f)."""

    confidential_tools: tuple[ToolPattern, ...] = ()
    restricted_tools: tuple[ToolPattern, ...] = ()

    @model_validator(mode="before")
    @classmethod
    def _former_names(cls, data: Any) -> Any:
        # ``mandat_tools`` is the former name of ``confidential_tools``; both at once is ambiguous.
        if isinstance(data, Mapping) and "mandat_tools" in data:
            if "confidential_tools" in data:
                raise ValueError("taint: 'mandat_tools' is the former name of 'confidential_tools'; give only one")
            data = {("confidential_tools" if k == "mandat_tools" else k): v for k, v in data.items()}
        return data


class ClientPolicy(_Model):
    description: Annotated[str, StringConstraints(max_length=200)] = ""
    sensitivity: Sensitivity = "restricted"
    stages: StageSwitches = Field(default_factory=StageSwitches)
    jsonguard: JsonguardPolicy = Field(default_factory=JsonguardPolicy)
    #: Stages that ``X-Gateway-Enable`` may switch on for this client.
    may_enable: tuple[StageName, ...] = ()
    inject: InjectPolicy = Field(default_factory=InjectPolicy)
    toolguard: ToolguardPolicy = Field(default_factory=ToolguardPolicy)
    loopguard: LoopguardPolicy = Field(default_factory=LoopguardPolicy)
    cloud: CloudPolicy = Field(default_factory=CloudPolicy)
    external_fetch: StrictBool = False
    abliterated_model: StrictBool = False
    #: Name of the secret that holds this client's token. Rights need a token.
    token_secret: SecretName | None = None
    taint: TaintTools = Field(default_factory=TaintTools)

    @model_validator(mode="before")
    @classmethod
    def _former_sensitivity(cls, data: Any) -> Any:
        # ``sensitivity: mandat`` (former name) loads as ``confidential``, with the same protection.
        if isinstance(data, Mapping) and isinstance(data.get("sensitivity"), str):
            value = normalise_sensitivity(data["sensitivity"])
            if value != data["sensitivity"]:
                data = {**data, "sensitivity": value}
        return data

    @model_validator(mode="after")
    def _consistent(self) -> ClientPolicy:
        errors: list[str] = []
        locked = locked_sensitivity(self.sensitivity)
        sources = set(self.inject.sources)

        if locked:
            if self.cloud.mode != "never":
                errors.append(
                    f"sensitivity '{self.sensitivity}' requires cloud.mode 'never' "
                    "(confidential lock / restricted lock)"
                )
            if self.external_fetch:
                errors.append(
                    f"sensitivity '{self.sensitivity}' must not trigger external fetches "
                    "(external_fetch must be false)"
                )
            if self.cloud.allow_public:
                errors.append(
                    f"sensitivity '{self.sensitivity}' has no allow-public path "
                    "(cloud.allow_public must be false)"
                )
            if "extern-gecacht" in sources:
                errors.append(
                    f"sensitivity '{self.sensitivity}' must not use source class 'extern-gecacht'"
                )

        if "lokal-lizenziert" in sources and self.cloud.mode != "never":
            errors.append("source class 'lokal-lizenziert' taints sessions: cloud.mode must be 'never'")
        if "extern-gecacht" in sources and not self.external_fetch:
            errors.append("source class 'extern-gecacht' requires external_fetch: true")

        if self.cloud.mode == "on-request":
            if not self.cloud.models:
                errors.append("cloud.mode 'on-request' requires a non-empty cloud.models list")
        elif self.cloud.models:
            errors.append("cloud.models is only allowed with cloud.mode 'on-request'")
        if self.cloud.allow_public and self.cloud.mode != "on-request":
            errors.append("cloud.allow_public requires cloud.mode 'on-request'")

        wants_rights = (
            self.cloud.mode == "on-request" or self.external_fetch or self.abliterated_model
        )
        if wants_rights and self.token_secret is None:
            errors.append(
                "rights (cloud, external_fetch, abliterated_model) require token_secret"
            )
        if len(set(self.may_enable)) != len(self.may_enable):
            errors.append("may_enable contains duplicates")
        if self.toolguard.mode == "off" and (self.stages.toolguard or "toolguard" in self.may_enable):
            errors.append(
                "toolguard.mode 'off' contradicts stages.toolguard: true and may_enable: [toolguard]; "
                "switch the stage off instead"
            )
        if self.loopguard.mode == "off" and (self.stages.loopguard or "loopguard" in self.may_enable):
            errors.append(
                "loopguard.mode 'off' contradicts stages.loopguard: true and may_enable: [loopguard]; "
                "switch the stage off instead"
            )
        if self.toolguard.mode in {"retry", "repair+retry"} and self.toolguard.max_retries < 1:
            errors.append(f"toolguard.mode '{self.toolguard.mode}' needs toolguard.max_retries of at least 1")

        if errors:
            raise ValueError("; ".join(errors))
        return self

    # ----- stage defaults and Enable permission -----

    def stage_on_by_default(self, stage: str) -> bool:
        """Is ``stage`` on for this client when no header or body field says otherwise?"""
        if stage == "route":
            return self.stages.route != "pinned"
        return bool(getattr(self.stages, stage))

    def may_enable_stage(self, stage: str) -> bool:
        """``X-Gateway-Enable`` works for stages that are on by default or listed in ``may_enable``."""
        return self.stage_on_by_default(stage) or stage in self.may_enable

    def cloud_target(self, requested: str) -> str | None:
        """Resolve the requested escalation model against ``cloud.models`` (``default`` = first entry)."""
        if not self.cloud.models:
            return None
        if requested == ESCALATE_DEFAULT:
            return self.cloud.models[0]
        return requested if requested in self.cloud.models else None

    # ----- effective rights: these methods are the enforcement point of the locks -----

    def effective_sensitivity(self, requested: str | None = None) -> str:
        """Sensitivity for one request: a header can only tighten, never lower."""
        return tighten(self.sensitivity, requested)

    def cloud_permitted(self, *, requested_sensitivity: str | None = None, tainted: bool = False) -> bool:
        """May a request of this client be escalated to the cloud at all?

        Independent of the stored ``cloud.mode`` for locked classes and tainted sessions, so
        an instance built with ``model_construct`` cannot bypass the locks.
        """
        if tainted:
            return False
        if locked_sensitivity(self.effective_sensitivity(requested_sensitivity)):
            return False
        return self.cloud.mode == "on-request"

    def external_fetch_permitted(
        self, *, requested_sensitivity: str | None = None, tainted: bool = False
    ) -> bool:
        """May a request trigger an external fetch? Never for confidential/restricted clients or tainted sessions."""
        if tainted:
            return False
        if locked_sensitivity(self.effective_sensitivity(requested_sensitivity)):
            return False
        return bool(self.external_fetch)

    def allow_public_permitted(
        self, *, requested_sensitivity: str | None = None, tainted: bool = False
    ) -> bool:
        """May the client ask for ``allow-public`` (still requires an escalation permit)?"""
        return bool(self.cloud.allow_public) and self.cloud_permitted(
            requested_sensitivity=requested_sensitivity, tainted=tainted
        )


#: Policy for clients without an entry. All field defaults are restrictive, so the empty
#: policy *is* the most restrictive one.
RESTRICTIVE_POLICY: Final = ClientPolicy()


class PolicyConfig(_Model):
    version: Literal[1]
    clients: dict[ClientId, ClientPolicy] = Field(default_factory=dict)
    #: Cloud model names that are not listed by any client but must still never be reachable
    #: through the ``model`` field without an escalation path (DESIGN.md (d), rule 2).
    cloud_models: tuple[ModelName, ...] = ()
    #: Model names that need the abliterated-model right (and a token).
    abliterated_models: tuple[ModelName, ...] = DEFAULT_ABLITERATED_MODELS

    @model_validator(mode="after")
    def _model_catalogue(self) -> PolicyConfig:
        errors: list[str] = []
        for label, names in (("cloud_models", self.cloud_models), ("abliterated_models", self.abliterated_models)):
            if len(set(names)) != len(names):
                errors.append(f"{label} contains duplicates")
            if any(is_raw_model(name) for name in names):
                errors.append(f"{label} must not contain pass-through names ('{RAW_MODEL_PREFIX}*')")
        clash = self.cloud_model_names() & set(self.abliterated_models)
        if clash:
            errors.append("a model cannot be both cloud and abliterated: " + ", ".join(sorted(clash)))
        if errors:
            raise ValueError("; ".join(errors))
        return self

    def cloud_model_names(self) -> frozenset[str]:
        """Every name that counts as a cloud model: the top-level list plus all ``cloud.models``."""
        names = set(self.cloud_models)
        for client in self.clients.values():
            names.update(client.cloud.models)
        return frozenset(names)

    def is_cloud_model(self, name: str | None) -> bool:
        return name is not None and name in self.cloud_model_names()

    def is_abliterated_model(self, name: str | None) -> bool:
        return name is not None and name in self.abliterated_models

    @model_validator(mode="before")
    @classmethod
    def _reject_invariant_keys(cls, data: Any) -> Any:
        _scan_for_protected_keys(data, "")
        return data

    def policy_for(self, client_id: str | None) -> ClientPolicy:
        """Policy of a client; unknown or missing ids get the most restrictive policy."""
        if client_id is None:
            return RESTRICTIVE_POLICY
        return self.clients.get(client_id, RESTRICTIVE_POLICY)

    @property
    def unknown_client_policy(self) -> ClientPolicy:
        return RESTRICTIVE_POLICY


def _scan_for_protected_keys(node: Any, path: str) -> None:
    if isinstance(node, Mapping):
        for key, value in node.items():
            here = f"{path}.{key}" if path else str(key)
            if isinstance(key, str) and key.strip().lower().replace("-", "_") in _PROTECTED_KEYS:
                raise ValueError(
                    f"'{here}': transport core, content-free logging, restricted lock and confidential "
                    "lock are invariants. They cannot be configured, disabled or tuned"
                )
            _scan_for_protected_keys(value, here)
    elif isinstance(node, (list, tuple)):
        for index, item in enumerate(node):
            _scan_for_protected_keys(item, f"{path}[{index}]")


def format_validation_error(exc: ValidationError) -> str:
    """One line per problem, with the location in the document."""
    lines = []
    for err in exc.errors():
        where = ".".join(str(part) for part in err["loc"]) or "<document>"
        message = err["msg"].removeprefix("Value error, ")
        if err["type"] == "extra_forbidden":
            message = "unknown key"
        lines.append(f"{where}: {message}")
    return "\n".join(lines)
