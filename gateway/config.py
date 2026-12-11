"""Service settings (from the environment) and policy file loading.

Everything is validated completely at startup. Unknown keys are errors, both in the
policy file and in ``GATEWAY_*`` environment variables.

There is deliberately no setting for a read timeout, a client timeout or a token cap: the
data path has none (DESIGN.md (b), streaming rule 1). The only time limit is the
connection setup timeout.
"""

from __future__ import annotations

import os
from collections.abc import Mapping
from pathlib import Path
from typing import Annotated, Any, Final, Literal
from urllib.parse import urlsplit

import yaml
from pydantic import BaseModel, ConfigDict, Field, StrictInt, StringConstraints, ValidationError, field_validator, model_validator

from gateway.policy import PolicyConfig, PolicyError, format_validation_error

#: Local eval proxies on the iMac. The gateway must never bind these.
RESERVED_PORTS: Final[frozenset[int]] = frozenset({18000, 18102, 18104})

#: Directories that are wiped by the OS (macOS tmp_cleaner). Nothing long-lived goes there.
_FORBIDDEN_DIRS: Final[tuple[str, ...]] = tuple(
    sorted({"/" + "tmp", "/private/" + "tmp", "/var/" + "tmp", "/private/var/" + "tmp"})
)

ENV_PREFIX: Final = "GATEWAY_"


class ConfigError(ValueError):
    """Configuration is invalid. The message is meant for the operator."""


def forbidden_location(path: str | os.PathLike[str]) -> str | None:
    """Return the forbidden directory that contains ``path`` (symlinks resolved), or None."""
    real = os.path.realpath(os.path.expanduser(os.fspath(path)))
    for base in _FORBIDDEN_DIRS:
        base_real = os.path.realpath(base)
        for candidate in {base, base_real}:
            if real == candidate or real.startswith(candidate + os.sep):
                return candidate
    return None


def _checked_dir(value: str | None, name: str) -> str | None:
    if value is None:
        return None
    expanded = os.path.expanduser(value)
    if not os.path.isabs(expanded):
        raise ValueError(f"{name} must be an absolute path")
    bad = forbidden_location(expanded)
    if bad is not None:
        raise ValueError(f"{name} must not be under {bad} (cleaned by the OS)")
    return expanded


PositiveInt = Annotated[StrictInt, Field(gt=0, le=86_400)]


class Settings(BaseModel):
    """Service settings. Defaults follow DESIGN.md (b), streaming rules 1, 2 and 8."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    host: str = "127.0.0.1"
    port: Annotated[StrictInt, Field(ge=1, le=65_535)] = 8080
    upstream_url: str = "http://litellm.llm.svc.cluster.local:4000"
    #: Connection setup only. It never limits a generation.
    connect_timeout_s: Annotated[float, Field(gt=0, le=600)] = 10.0
    #: TCP keepalive on every socket: detection of dead peers, not a limit.
    keepalive_idle_s: PositiveInt = 30
    keepalive_interval_s: PositiveInt = 10
    keepalive_probes: Annotated[StrictInt, Field(gt=0, le=100)] = 6
    heartbeat_interval_s: PositiveInt = 20
    policy_file: str | None = None
    data_dir: str | None = None
    log_dir: str | None = None
    secrets_dir: str = "~/.config/harness-gateway/secrets"
    #: JSON guard (AP-06): how often an invalid answer is asked for again before the client gets 422.
    #: This bounds attempts, not tokens or time.
    jsonguard_max_retries: Annotated[StrictInt, Field(ge=0, le=10)] = 2
    #: Parameter style for guided decoding when a client policy asks for it **[V]**: ``guided_json``
    #: (vLLM, top-level) or ``structured_outputs`` (newer vLLM).
    jsonguard_guided_style: Literal["guided_json", "structured_outputs"] = "guided_json"
    #: Address of the knowledge adapter (AP-07). Local targets only; unset means no knowledge access.
    knowledge_url: str | None = None
    #: Injection (AP-10). ``drop`` removes the knowledge block of an earlier user turn, ``keep`` leaves it (J-6);
    #: a client policy can override this with ``inject.history``.
    inject_history: Literal["drop", "keep"] = "drop"
    #: Passages asked for per search, and the budgets of the inserted block in characters (DESIGN.md (c)):
    #: a bound on the block, not on generation.
    inject_k: Annotated[StrictInt, Field(ge=1, le=50)] = 8
    inject_budget_chars: Annotated[StrictInt, Field(ge=200, le=200_000)] = 6_000
    inject_budget_general_chars: Annotated[StrictInt, Field(ge=200, le=200_000)] = 4_000
    #: Comma-separated source ids that count as general knowledge (smaller budget, switch per model).
    inject_general_sources: str = "wiki-lokal"
    #: How often the title index is fetched again from the adapter (seconds); 0 loads it once.
    titles_refresh_s: Annotated[float, Field(ge=0, le=604_800)] = 3_600.0
    titles_page_size: Annotated[StrictInt, Field(ge=1, le=10_000)] = 5_000
    #: Optional model policy file for the working protocol and the general-knowledge switch (AP-10, ``gateway/stages/protocol.py``).
    protocol_file: str | None = None
    #: Redundancy check of the injection stage (AP-09): optional replacement for the thresholds shipped in
    #: ``gateway/stages/inject/redundancy.yaml`` (the design's start values, not yet calibrated against the real embedding service).
    redundancy_file: str | None = None
    #: Local embedding service for stage R2 of the redundancy check (OpenAI-compatible ``/v1/embeddings``, local targets only).
    #: Unset: R2 does not run (R0 and R1 need no service); the grey zone is injected.
    embed_url: str | None = None
    #: Model (role) name of the embedding service.
    embed_model: Annotated[str, StringConstraints(min_length=1, max_length=128, pattern=r"^[A-Za-z0-9][A-Za-z0-9._:/-]*$")] = "embeddinggemma-300m"
    #: Watchdog (AP-03). Thresholds only trigger alarms; nothing here ever ends a request.
    watchdog_poll_s: Annotated[float, Field(gt=0, le=3_600)] = 30.0
    #: STALL: requests in flight, engine reports 0 running for this long (DESIGN.md (b): 10 min)
    watchdog_stall_s: Annotated[float, Field(gt=0, le=86_400)] = 600.0
    #: NOBYTES: an open stream delivers no byte for this long (15 min)
    watchdog_nobytes_s: Annotated[float, Field(gt=0, le=86_400)] = 900.0
    #: RUNAWAY: one stream passes this many output tokens (150 000). An alarm level, not a cap: it ends nothing.
    #: Destructive loops are ended by the loop guard (per client, ``loopguard`` in the policy), by rule.
    watchdog_runaway_tokens: Annotated[StrictInt, Field(gt=0)] = 150_000
    #: UPSTREAM: window for the failure rate (10 min); the rate is fixed at 5 %
    watchdog_upstream_window_s: Annotated[float, Field(gt=0, le=86_400)] = 600.0
    #: a firing alarm repeats after this long
    watchdog_realert_s: Annotated[float, Field(gt=0, le=604_800)] = 1_800.0
    #: Metrics page of the engine (``vllm:num_requests_running``). Without it STALL is not evaluated
    #: in the process (the alarm rules in ``deploy/alerts`` cover it).
    engine_metrics_url: str | None = None
    #: Name of a file in ``secrets_dir`` with a bearer key for the engine metrics page (never logged)
    engine_metrics_key: str | None = None
    #: Name of a file in ``secrets_dir`` with the gateway's service key for LiteLLM (AP-17, secret
    #: ``gateway-service-key``). Set: service-key mode. Every proxied request carries it as ``Authorization``
    #: towards LiteLLM (that is what exempts gateway traffic from LiteLLM's token ceilings), the client's own key never
    #: travels on, and every request must first authenticate at the gateway (``client_keys_secret`` or the client's
    #: policy token). A secret that is missing or unusable then blocks all requests with 503 (fail closed, never a
    #: silent fall back to forwarding the client's key). Unset: the mode is off and requests go on as they came
    #: (an escalation then carries no key and LiteLLM refuses it). Never logged, never the client's key.
    service_key_secret: str | None = None
    #: Name of a file in ``secrets_dir`` with the keys the gateway accepts from its clients in service-key mode: the
    #: LiteLLM keys they hold today, one per line (``#`` starts a comment; a line ``sha256:<hex digest>`` stands for a
    #: key stored as its digest). Without this file only the policy tokens of the clients authenticate. Never logged.
    client_keys_secret: str | None = None
    #: Address of the local PII detection service (AP-14/AP-15). Local targets only. Unset: no pseudonymiser, so a
    #: granted cloud escalation is refused with 503 (nothing is ever sent unmasked).
    pii_url: str | None = None
    #: Address of the local chat endpoint that judges the carrying-entity test (AP-16): an OpenAI-compatible LiteLLM role of the
    #: local model. Local targets only. Unset: the test cannot be completed for a request that needs the judge, and that request
    #: is refused with 503 (rule hits and requests without entities do not need it).
    essential_url: str | None = None
    #: Model (role) name that answers the carrying-entity test.
    essential_model: Annotated[str, StringConstraints(min_length=1, max_length=128, pattern=r"^[A-Za-z0-9][A-Za-z0-9._:/-]*$")] = "gpu-a"
    #: Master key file of the state store (AP-11). Unset: the pseudonym table lives in memory for one request only.
    state_key_file: str | None = None
    #: Private file with the tool patterns, source ids, provenance marks and fingerprint index of restricted sources
    #: (licensed sources with a usage restriction). Unset: ``~/.config/harness-gateway/restricted-sources.yaml``. The values
    #: are not part of the repository. Missing, insecure (not 0600) or invalid means fail closed (gateway/restricted_sources.py).
    restricted_sources_file: str | None = None
    #: Router v1 (AP-13): trained decision model (``.npz``). Unset: the router runs v0 only. The model only observes in the
    #: shadow (extra log line ``route_model``); an unusable file is logged and the router carries on with v0.
    route_model_file: str | None = None
    #: Encoder spec for a model that cannot load its own (``onnx:<directory>``, local files only). Unset: the model's own.
    route_encoder: str | None = None

    @field_validator("port")
    @classmethod
    def _port_not_reserved(cls, value: int) -> int:
        if value in RESERVED_PORTS:
            raise ValueError(f"port {value} is reserved for the local eval proxies")
        return value

    @field_validator("upstream_url")
    @classmethod
    def _upstream_url(cls, value: str) -> str:
        parts = urlsplit(value)
        if parts.scheme not in {"http", "https"} or not parts.hostname:
            raise ValueError("upstream_url must be an http(s) URL with a host")
        if parts.username or parts.password:
            raise ValueError("upstream_url must not contain credentials")
        if parts.port in RESERVED_PORTS:
            raise ValueError(f"upstream_url port {parts.port} is reserved for the local eval proxies")
        return value.rstrip("/")

    @field_validator("engine_metrics_url")
    @classmethod
    def _engine_metrics_url(cls, value: str | None) -> str | None:
        if value is None:
            return None
        parts = urlsplit(value)
        if parts.scheme not in {"http", "https"} or not parts.hostname:
            raise ValueError("engine_metrics_url must be an http(s) URL with a host")
        if parts.username or parts.password:
            raise ValueError("engine_metrics_url must not contain credentials")
        if parts.port in RESERVED_PORTS:
            raise ValueError(f"engine_metrics_url port {parts.port} is reserved for the local eval proxies")
        return value

    @field_validator("engine_metrics_key", "service_key_secret", "client_keys_secret")
    @classmethod
    def _secret_file_name(cls, value: str | None, info: Any) -> str | None:
        if value is not None and (not value or "/" in value or value.startswith(".")):
            raise ValueError(f"{info.field_name} is the name of a file in secrets_dir, not a path")
        return value

    @model_validator(mode="after")
    def _client_keys_need_service_key_mode(self) -> Settings:
        if self.client_keys_secret is not None and self.service_key_secret is None:
            raise ValueError("client_keys_secret only applies in service-key mode: set service_key_secret as well")
        return self

    @field_validator("knowledge_url")
    @classmethod
    def _knowledge_url(cls, value: str | None) -> str | None:
        if value is None:
            return None
        # Imported here: the client module itself reads Settings. Rejects every non-local address.
        from gateway.stages.inject.retrieve import ExternalTargetError, validate_local_url

        try:
            return validate_local_url(value)
        except ExternalTargetError as exc:
            raise ValueError(str(exc)) from exc

    @field_validator("pii_url")
    @classmethod
    def _pii_url(cls, value: str | None) -> str | None:
        if value is None:
            return None
        from gateway.stages.inject.retrieve import ExternalTargetError, validate_local_url

        try:
            return validate_local_url(value)
        except ExternalTargetError as exc:
            raise ValueError(str(exc).replace("knowledge url", "pii url")) from exc

    @field_validator("embed_url")
    @classmethod
    def _embed_url(cls, value: str | None) -> str | None:
        if value is None:
            return None
        from gateway.stages.inject.retrieve import ExternalTargetError, validate_local_url

        try:
            return validate_local_url(value)
        except ExternalTargetError as exc:
            raise ValueError(str(exc).replace("knowledge url", "embed url")) from exc

    @field_validator("essential_url")
    @classmethod
    def _essential_url(cls, value: str | None) -> str | None:
        if value is None:
            return None
        from gateway.stages.inject.retrieve import ExternalTargetError, validate_local_url

        try:
            return validate_local_url(value)
        except ExternalTargetError as exc:
            raise ValueError(str(exc).replace("knowledge url", "essential url")) from exc

    @field_validator("policy_file", "data_dir", "log_dir", "state_key_file", "restricted_sources_file", "protocol_file", "route_model_file", "redundancy_file")
    @classmethod
    def _paths(cls, value: str | None, info: Any) -> str | None:
        return _checked_dir(value, info.field_name)

    @field_validator("inject_general_sources")
    @classmethod
    def _general_sources(cls, value: str) -> str:
        items = [item.strip() for item in value.split(",") if item.strip()]
        for item in items:
            if not all(ch.isalnum() or ch in "._-" for ch in item):
                raise ValueError(f"inject_general_sources: '{item}' is not a source id")
        return ",".join(items)

    def general_sources(self) -> frozenset[str]:
        return frozenset(item for item in self.inject_general_sources.split(",") if item)

    @field_validator("secrets_dir")
    @classmethod
    def _secrets_dir(cls, value: str) -> str:
        checked = _checked_dir(value, "secrets_dir")
        assert checked is not None
        return checked

    @classmethod
    def from_env(cls, environ: Mapping[str, str] | None = None) -> Settings:
        env = os.environ if environ is None else environ
        known = {name.upper(): name for name in cls.model_fields}
        raw: dict[str, Any] = {}
        unknown: list[str] = []
        for key, text in env.items():
            if not key.startswith(ENV_PREFIX):
                continue
            field = known.get(key[len(ENV_PREFIX):])
            if field is None:
                unknown.append(key)
                continue
            raw[field] = _parse_env_value(field, key, text)
        if unknown:
            raise ConfigError("unknown settings: " + ", ".join(sorted(unknown)))
        try:
            return cls(**raw)
        except ValidationError as exc:
            raise ConfigError(format_validation_error(exc)) from exc


_INT_FIELDS: Final = frozenset(
    {
        "port",
        "keepalive_idle_s",
        "keepalive_interval_s",
        "keepalive_probes",
        "heartbeat_interval_s",
        "watchdog_runaway_tokens",
        "jsonguard_max_retries",
        "inject_k",
        "inject_budget_chars",
        "inject_budget_general_chars",
        "titles_page_size",
    }
)
_FLOAT_FIELDS: Final = frozenset(
    {
        "connect_timeout_s",
        "watchdog_poll_s",
        "watchdog_stall_s",
        "watchdog_nobytes_s",
        "watchdog_upstream_window_s",
        "watchdog_realert_s",
        "titles_refresh_s",
    }
)
_OPTIONAL_PATH_FIELDS: Final = frozenset(
    {"policy_file", "data_dir", "log_dir", "state_key_file", "restricted_sources_file", "protocol_file", "route_model_file", "route_encoder", "redundancy_file"}
)


def _parse_env_value(field: str, key: str, text: str) -> Any:
    text = text.strip()
    if field in _OPTIONAL_PATH_FIELDS and text == "":
        return None
    if field in {"engine_metrics_url", "engine_metrics_key", "essential_url", "embed_url", "service_key_secret", "client_keys_secret"} and text == "":
        return None
    try:
        if field in _INT_FIELDS:
            return int(text)
        if field in _FLOAT_FIELDS:
            return float(text)
    except ValueError as exc:
        raise ConfigError(f"{key}: not a number: {text!r}") from exc
    return text


# --------------------------------------------------------------------------- policy file


class _StrictLoader(yaml.SafeLoader):
    """SafeLoader that rejects duplicate mapping keys (a silent override would be a policy bug)."""


def _construct_unique_mapping(loader: _StrictLoader, node: yaml.MappingNode, deep: bool = False) -> dict[Any, Any]:
    loader.flatten_mapping(node)
    mapping: dict[Any, Any] = {}
    for key_node, value_node in node.value:
        key = loader.construct_object(key_node, deep=deep)
        if key in mapping:
            raise ConfigError(f"duplicate key {key!r} (line {key_node.start_mark.line + 1})")
        mapping[key] = loader.construct_object(value_node, deep=deep)
    return mapping


_StrictLoader.add_constructor(yaml.resolver.BaseResolver.DEFAULT_MAPPING_TAG, _construct_unique_mapping)
#: Public name for the other loaders of private configuration files (same duplicate-key rule).
StrictLoader = _StrictLoader


def parse_policy_text(text: str, source: str = "<policy>") -> PolicyConfig:
    """Parse and fully validate a policy document."""
    try:
        raw = yaml.load(text, Loader=_StrictLoader)  # noqa: S506 - SafeLoader subclass
    except ConfigError as exc:
        raise PolicyError(f"{source}: {exc}") from exc
    except yaml.YAMLError as exc:
        raise PolicyError(f"{source}: invalid YAML: {exc}") from exc
    if not isinstance(raw, dict):
        raise PolicyError(f"{source}: the document must be a mapping with 'version' and 'clients'")
    try:
        return PolicyConfig.model_validate(raw)
    except ValidationError as exc:
        raise PolicyError(f"{source}:\n{format_validation_error(exc)}") from exc


def load_policy_file(path: str | os.PathLike[str]) -> PolicyConfig:
    location = forbidden_location(path)
    if location is not None:
        raise PolicyError(f"{path}: policy files must not live under {location}")
    try:
        text = Path(path).read_text(encoding="utf-8")
    except OSError as exc:
        raise PolicyError(f"{path}: cannot read policy file: {exc.strerror or exc}") from exc
    return parse_policy_text(text, str(path))


def empty_policy() -> PolicyConfig:
    """No policy file configured: every client gets the most restrictive policy."""
    return PolicyConfig(version=1)
