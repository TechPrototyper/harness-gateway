"""Opt-out protocol (DESIGN.md (d)): headers and the ``gateway`` body field.

What this module does, in the order of the processing chain (step 3, "Policy"):

1. ``split_gateway_field`` takes the ``gateway`` member out of the request body. It cuts the
   bytes of that one member and touches nothing else, so a body without the field stays
   byte-identical and a body with it becomes the same bytes minus the member. The field never
   reaches the upstream.
2. ``resolve_request`` combines headers, body field, client policy and token into one
   immutable ``Resolution``: which stages run, whether escalation was granted, which
   sensitivity applies. Unknown values are 400, rights without a token or policy are 403.
3. ``response_headers`` and ``Annotation`` / ``insert_gateway_field`` produce the feedback:
   ``X-Request-Id``, ``X-Gateway-Applied``, ``X-Gateway-Model`` and the ``gateway`` extension
   field next to ``usage``.

Rules that the code enforces (DESIGN.md (d), "Regeln"):

* Precedence per option: header, then body field, then client policy, then global default.
  For stages this is decided per stage; a header that says nothing about a stage leaves the
  decision to the body field. ``X-Gateway-Sensitivity`` is the exception: the strictest of
  header, body and policy wins, because it can only tighten.
* Switching off never widens rights. ``Bypass: all`` also switches off escalation, and a
  cloud model name in ``model`` without a granted escalation path is a 403, bypass or not.
* Transport core, content-free logging, restricted lock and confidential lock are not stages. Naming
  them in ``Disable`` or in the body field is a 400 with a dedicated message.
* ``raw-*`` model names imply ``disable: inject, protocol, route``. The guards (``toolguard``,
  ``jsonguard``, ``loopguard``) stay off there as well, unless ``Enable`` asks for them.
* Unknown values and unknown keys are 400 with a plain message, never silently ignored.

No I/O, no clock, no network. The only secret-dependent call is the injected token verifier.
"""

from __future__ import annotations

import json
import re
import uuid
from collections.abc import Iterable, Mapping
from dataclasses import dataclass, field
from typing import Any, Final

from gateway.auth import TokenVerifier, bearer_token
from gateway.policy import (
    CLIENT_ID_PATTERN,
    DEFAULT_UNMASKABLE,
    ESCALATE_DEFAULT,
    MODEL_NAME_PATTERN,
    SENSITIVITY_ALIASES,
    SENSITIVITY_ORDER,
    STAGE_NAMES,
    UNMASKABLE_VALUES,
    ClientPolicy,
    PolicyConfig,
    is_invariant_name,
    is_raw_model,
    locked_sensitivity,
    normalise_sensitivity,
    sensitivity_rank,
    tighten,
)

# --------------------------------------------------------------------------- vocabulary

H_BYPASS: Final = "x-gateway-bypass"
H_DISABLE: Final = "x-gateway-disable"
H_ENABLE: Final = "x-gateway-enable"
H_SESSION: Final = "x-gateway-session"
H_ESCALATE: Final = "x-gateway-escalate"
H_UNMASKABLE: Final = "x-gateway-unmaskable"
H_SENSITIVITY: Final = "x-gateway-sensitivity"
H_REQUEST_ID: Final = "x-request-id"
H_CLIENT_ID: Final = "x-inference-client-id"
H_AUTHORIZATION: Final = "authorization"

#: Request headers that belong to the protocol. The transport layer must not forward them
#: to the upstream (``Authorization`` is a separate decision of the transport layer).
GATEWAY_REQUEST_HEADERS: Final[tuple[str, ...]] = (
    H_BYPASS, H_DISABLE, H_ENABLE, H_SESSION, H_ESCALATE, H_UNMASKABLE, H_SENSITIVITY,
)

#: Name of the body field and of the response extension field.
FIELD_NAME: Final = "gateway"
BYPASS_ALL: Final = "all"
MAX_SESSION_LENGTH: Final = 128
MAX_REQUEST_ID_LENGTH: Final = 128

_BODY_KEYS: Final = ("bypass", "disable", "enable", "session", "escalate", "sensitivity")
_ESCALATE_KEYS: Final = ("model", "unmaskable")

#: Stages that a ``raw-*`` model name switches off. Guards are included, see module docstring.
_RAW_IMPLIED_OFF: Final = frozenset({"inject", "protocol", "route", "toolguard", "jsonguard", "loopguard"})

_MODEL_RE: Final = re.compile(MODEL_NAME_PATTERN)
_CLIENT_ID_RE: Final = re.compile(CLIENT_ID_PATTERN)
_REQUEST_ID_RE: Final = re.compile(r"^[A-Za-z0-9._:/=+-]{1,128}$")


# --------------------------------------------------------------------------- errors


class OptOutError(Exception):
    """A request that the protocol rejects. ``status`` is 400 or 403."""

    def __init__(self, status: int, code: str, message: str) -> None:
        super().__init__(message)
        self.status = status
        self.code = code
        self.message = message
        self.request_id: str | None = None
        #: The refusal concerns the cloud (an escalation request or a cloud model name): the escalation guard audits it (AP-16).
        self.escalation = False

    @property
    def error_type(self) -> str:
        return "gateway_invalid_option" if self.status == 400 else "gateway_forbidden"

    def body(self, request_id: str | None = None) -> dict[str, Any]:
        """Error object in the same shape as every other gateway error."""
        return {
            "error": {
                "message": f"gateway: {self.message}",
                "type": self.error_type,
                "code": self.code,
                "request_id": request_id or self.request_id,
                "retryable": False,
            }
        }

    def headers(self, request_id: str | None = None) -> dict[str, str]:
        rid = request_id or self.request_id
        return {"X-Request-Id": rid} if rid else {}


def _bad(code: str, message: str) -> OptOutError:
    return OptOutError(400, code, message)


def _forbidden(code: str, message: str) -> OptOutError:
    return OptOutError(403, code, message)


# --------------------------------------------------------------------------- body field


@dataclass(frozen=True)
class BodySplit:
    """Result of ``split_gateway_field``."""

    #: Body for the upstream. The very same object as the input if no field was present.
    body: bytes
    gateway_present: bool
    #: Decoded value of the field (meaningful only if ``gateway_present``).
    gateway: Any
    #: Value of the top-level ``model`` member if it is a string.
    model: str | None


@dataclass(frozen=True)
class _Member:
    key: str
    key_start: int
    value_start: int
    value_end: int
    value: Any


_JSON_WS = " \t\n\r"
_DECODER = json.JSONDecoder()
#: Members whose decoded value the scanner keeps; everything else is only measured.
_KEPT_KEYS = frozenset({FIELD_NAME, "model"})


def _skip_ws(text: str, i: int) -> int:
    n = len(text)
    while i < n and text[i] in _JSON_WS:
        i += 1
    return i


def _scan_object(text: str) -> tuple[int, int, list[_Member]]:
    """Positions of a top-level JSON object. Raises ValueError for anything else.

    Returns (index of ``{``, index of ``}``, members). Only the structure of the top level is
    walked by hand; every value is decoded with the standard decoder.
    """
    n = len(text)
    i = _skip_ws(text, 0)
    if i >= n or text[i] != "{":
        raise ValueError("the top level is not a JSON object")
    open_idx = i
    i = _skip_ws(text, i + 1)
    members: list[_Member] = []
    if text[i : i + 1] == "}":
        close_idx = i
    else:
        while True:
            if text[i : i + 1] != '"':
                raise ValueError("expected a member name")
            key_start = i
            key, i = _DECODER.raw_decode(text, i)
            i = _skip_ws(text, i)
            if text[i : i + 1] != ":":
                raise ValueError("expected ':'")
            i = _skip_ws(text, i + 1)
            value_start = i
            value, i = _DECODER.raw_decode(text, i)
            members.append(
                _Member(key, key_start, value_start, i, value if key in _KEPT_KEYS else None)
            )
            i = _skip_ws(text, i)
            char = text[i : i + 1]
            if char == ",":
                i = _skip_ws(text, i + 1)
                continue
            if char == "}":
                close_idx = i
                break
            raise ValueError("expected ',' or '}'")
    if _skip_ws(text, close_idx + 1) != n:
        raise ValueError("data after the JSON object")
    return open_idx, close_idx, members


def _decode_utf8(data: bytes) -> str:
    try:
        text = data.decode("utf-8")
    except UnicodeDecodeError as exc:
        raise ValueError("not valid UTF-8") from exc
    if text.startswith("﻿"):
        raise ValueError("byte order mark")
    return text


def _without_member(text: str, open_idx: int, close_idx: int, members: list[_Member], index: int) -> str:
    """``text`` with member ``index`` cut out, including exactly one adjacent comma."""
    member = members[index]
    if index > 0:
        start, end = members[index - 1].value_end, member.value_end
    elif len(members) > 1:
        start, end = member.key_start, members[1].key_start
    else:
        start, end = open_idx + 1, close_idx
    return text[:start] + text[end:]


def split_gateway_field(body: bytes) -> BodySplit:
    """Cut the ``gateway`` member out of a JSON request body, byte for byte.

    Raises ``OptOutError`` (400) if the body is not a JSON object, or if ``gateway`` or
    ``model`` occurs twice. A duplicate would let the gateway and the upstream disagree about
    which value counts; for ``gateway`` that could smuggle the field through, for ``model`` it
    could bypass the cloud-model check.
    """
    try:
        text = _decode_utf8(body)
        open_idx, close_idx, members = _scan_object(text)
    except ValueError as exc:  # json.JSONDecodeError is a ValueError
        raise _bad("invalid_json", f"request body is not a valid JSON object ({exc})") from exc

    model: str | None = None
    gateway_index: int | None = None
    seen_model = False
    for position, member in enumerate(members):
        if member.key == FIELD_NAME:
            if gateway_index is not None:
                raise _bad("duplicate_key", f"the body contains the member '{FIELD_NAME}' more than once")
            gateway_index = position
        elif member.key == "model":
            if seen_model:
                raise _bad("duplicate_key", "the body contains the member 'model' more than once")
            seen_model = True
            model = member.value if isinstance(member.value, str) else None

    if gateway_index is None:
        return BodySplit(body=body, gateway_present=False, gateway=None, model=model)
    stripped = _without_member(text, open_idx, close_idx, members, gateway_index)
    return BodySplit(
        body=stripped.encode("utf-8"),
        gateway_present=True,
        gateway=members[gateway_index].value,
        model=model,
    )


# --------------------------------------------------------------------------- option layers


@dataclass(frozen=True)
class OptionLayer:
    """What one source (headers or body field) asks for. Parsed and validated, not yet judged."""

    source: str
    bypass: bool = False
    disable: tuple[str, ...] = ()
    enable: tuple[str, ...] = ()
    session: str | None = None
    escalate_model: str | None = None
    unmaskable: str | None = None
    sensitivity: str | None = None


def _check_stage_names(names: Iterable[str], where: str, verb: str) -> tuple[str, ...]:
    result: list[str] = []
    for name in names:
        if name in STAGE_NAMES:
            if name not in result:
                result.append(name)
            continue
        if is_invariant_name(name):
            raise _bad(
                "invariant_not_configurable",
                f"{where}: '{name}' is an invariant (transport core, content-free logging, restricted lock, "
                f"confidential lock) and cannot be {verb}",
            )
        hint = "; use X-Gateway-Bypass: all to switch everything off" if name == "all" else ""
        raise _bad(
            "unknown_value",
            f"{where}: unknown stage '{name}'; valid stages: {', '.join(STAGE_NAMES)}{hint}",
        )
    return tuple(result)


def _split_list(values: list[str], where: str) -> list[str]:
    names: list[str] = []
    for raw in values:
        for part in raw.split(","):
            name = part.strip().lower()
            if not name:
                raise _bad("invalid_value", f"{where}: empty entry in the list")
            names.append(name)
    return names


def _check_session(value: str, where: str) -> str:
    if not value:
        raise _bad("invalid_value", f"{where}: the session identifier is empty")
    if len(value) > MAX_SESSION_LENGTH:
        raise _bad("invalid_value", f"{where}: the session identifier is longer than {MAX_SESSION_LENGTH} characters")
    if any(ord(ch) < 32 or ord(ch) == 127 for ch in value):
        raise _bad("invalid_value", f"{where}: the session identifier contains control characters")
    return value


def _check_model(value: str, where: str) -> str:
    name = value.strip()
    if name == ESCALATE_DEFAULT or _MODEL_RE.match(name):
        return name
    raise _bad("invalid_value", f"{where}: '{value}' is not a valid model name")


def _check_sensitivity(value: str, where: str) -> str:
    # Former names (``mandat``) are accepted from older clients and normalised (``confidential``).
    name = value.strip().lower()
    if name in SENSITIVITY_ORDER or name in SENSITIVITY_ALIASES:
        return normalise_sensitivity(name)
    raise _bad("unknown_value", f"{where}: unknown sensitivity '{value}'; valid: {', '.join(SENSITIVITY_ORDER)}")


def _check_unmaskable(value: str, where: str) -> str:
    name = value.strip().lower()
    if name in UNMASKABLE_VALUES:
        return name
    raise _bad("unknown_value", f"{where}: unknown value '{value}'; valid: {', '.join(UNMASKABLE_VALUES)}")


def _check_bypass(value: str, where: str) -> bool:
    if value.strip().lower() == BYPASS_ALL:
        return True
    raise _bad("unknown_value", f"{where}: unknown value '{value}'; the only valid value is '{BYPASS_ALL}'")


def _finish_layer(layer: OptionLayer) -> OptionLayer:
    both = set(layer.disable) & set(layer.enable)
    if both:
        raise _bad(
            "conflicting_options",
            f"{layer.source}: stage(s) {', '.join(sorted(both))} are both disabled and enabled",
        )
    return layer


def _header_map(headers: Any) -> dict[str, list[str]]:
    if hasattr(headers, "multi_items"):
        items: Iterable[tuple[Any, Any]] = headers.multi_items()
    elif isinstance(headers, Mapping):
        items = headers.items()
    else:
        items = headers
    result: dict[str, list[str]] = {}
    for key, value in items:
        name = key.decode("latin-1") if isinstance(key, bytes) else str(key)
        text = value.decode("latin-1") if isinstance(value, bytes) else str(value)
        result.setdefault(name.lower(), []).append(text.strip())
    return result


def _single(headers: dict[str, list[str]], name: str) -> str | None:
    values = headers.get(name)
    if not values:
        return None
    if len(values) > 1:
        raise _bad("duplicate_header", f"header {name} was sent more than once")
    return values[0]


def parse_header_layer(headers: Any) -> OptionLayer:
    """Validate the ``X-Gateway-*`` headers. ``headers`` may be a mapping or ``(name, value)`` pairs."""
    h = _header_map(headers)
    bypass = False
    value = _single(h, H_BYPASS)
    if value is not None:
        bypass = _check_bypass(value, "X-Gateway-Bypass")
    disable = (
        _check_stage_names(_split_list(h[H_DISABLE], "X-Gateway-Disable"), "X-Gateway-Disable", "switched off")
        if H_DISABLE in h
        else ()
    )
    enable = (
        _check_stage_names(_split_list(h[H_ENABLE], "X-Gateway-Enable"), "X-Gateway-Enable", "enabled")
        if H_ENABLE in h
        else ()
    )
    session = _single(h, H_SESSION)
    if session is not None:
        session = _check_session(session, "X-Gateway-Session")
    escalate = _single(h, H_ESCALATE)
    if escalate is not None:
        escalate = _check_model(escalate, "X-Gateway-Escalate")
    unmaskable = _single(h, H_UNMASKABLE)
    if unmaskable is not None:
        unmaskable = _check_unmaskable(unmaskable, "X-Gateway-Unmaskable")
    sensitivity = _single(h, H_SENSITIVITY)
    if sensitivity is not None:
        sensitivity = _check_sensitivity(sensitivity, "X-Gateway-Sensitivity")
    return _finish_layer(
        OptionLayer(
            source="headers",
            bypass=bypass,
            disable=disable,
            enable=enable,
            session=session,
            escalate_model=escalate,
            unmaskable=unmaskable,
            sensitivity=sensitivity,
        )
    )


def _require_str(value: Any, where: str) -> str:
    if not isinstance(value, str):
        raise _bad("invalid_value", f"{where} must be a string")
    return value


def _require_str_list(value: Any, where: str) -> list[str]:
    if not isinstance(value, list) or not all(isinstance(item, str) for item in value):
        raise _bad("invalid_value", f"{where} must be a list of strings")
    names = []
    for item in value:
        name = item.strip().lower()
        if not name:
            raise _bad("invalid_value", f"{where}: empty entry in the list")
        names.append(name)
    return names


def _unknown_key(key: str, where: str, valid: tuple[str, ...]) -> OptOutError:
    if is_invariant_name(key):
        return _bad(
            "invariant_not_configurable",
            f"{where}.{key}: transport core, content-free logging, restricted lock and confidential lock are "
            "invariants and cannot be configured",
        )
    return _bad("unknown_key", f"{where}: unknown key '{key}'; valid keys: {', '.join(valid)}")


def parse_body_layer(value: Any) -> OptionLayer:
    """Validate the decoded ``gateway`` body field."""
    where = FIELD_NAME
    if not isinstance(value, dict):
        raise _bad("invalid_value", f"'{FIELD_NAME}' must be a JSON object")
    for key in value:
        if key not in _BODY_KEYS:
            raise _unknown_key(str(key), where, _BODY_KEYS)

    bypass = False
    if "bypass" in value:
        bypass = _check_bypass(_require_str(value["bypass"], "gateway.bypass"), "gateway.bypass")
    disable = (
        _check_stage_names(_require_str_list(value["disable"], "gateway.disable"), "gateway.disable", "switched off")
        if "disable" in value
        else ()
    )
    enable = (
        _check_stage_names(_require_str_list(value["enable"], "gateway.enable"), "gateway.enable", "enabled")
        if "enable" in value
        else ()
    )
    session = None
    if "session" in value:
        session = _check_session(_require_str(value["session"], "gateway.session"), "gateway.session")
    sensitivity = None
    if "sensitivity" in value:
        sensitivity = _check_sensitivity(_require_str(value["sensitivity"], "gateway.sensitivity"), "gateway.sensitivity")

    escalate_model = unmaskable = None
    if "escalate" in value:
        esc = value["escalate"]
        if not isinstance(esc, dict):
            raise _bad("invalid_value", 'gateway.escalate must be an object like {"model": "default", "unmaskable": "reject"}')
        for key in esc:
            if key not in _ESCALATE_KEYS:
                raise _unknown_key(str(key), "gateway.escalate", _ESCALATE_KEYS)
        if "model" not in esc:
            raise _bad("invalid_value", "gateway.escalate needs a 'model' (a cloud model name or 'default')")
        escalate_model = _check_model(_require_str(esc["model"], "gateway.escalate.model"), "gateway.escalate.model")
        if "unmaskable" in esc:
            unmaskable = _check_unmaskable(
                _require_str(esc["unmaskable"], "gateway.escalate.unmaskable"), "gateway.escalate.unmaskable"
            )
    return _finish_layer(
        OptionLayer(
            source="gateway body field",
            bypass=bypass,
            disable=disable,
            enable=enable,
            session=session,
            escalate_model=escalate_model,
            unmaskable=unmaskable,
            sensitivity=sensitivity,
        )
    )


# --------------------------------------------------------------------------- resolution


@dataclass(frozen=True)
class StageStates:
    """Effective state of the stages for one request."""

    inject: bool
    protocol: bool
    toolguard: bool
    jsonguard: bool
    heartbeat: bool
    #: ``pinned`` means no routing: the model the client named is used.
    route: str
    #: loop guard (gateway/stages/loopguard.py); what it does when it finds a loop is the client's ``loopguard.mode``
    loopguard: bool = False

    def as_dict(self) -> dict[str, Any]:
        return {
            "inject": self.inject,
            "protocol": self.protocol,
            "toolguard": self.toolguard,
            "jsonguard": self.jsonguard,
            "loopguard": self.loopguard,
            "heartbeat": self.heartbeat,
            "route": self.route,
        }


@dataclass(frozen=True)
class Escalation:
    """A granted cloud escalation request."""

    model: str
    unmaskable: str = DEFAULT_UNMASKABLE


@dataclass(frozen=True)
class Resolution:
    """Everything the later stages need to know about the opt-out decision of one request."""

    request_id: str
    #: Client id from ``X-Inference-Client-Id`` if it is well-formed, else None.
    client_id: str | None
    #: False for missing, malformed or unlisted client ids: they run under the strictest policy.
    known_client: bool
    policy: ClientPolicy
    #: A valid client token for this client's ``token_secret`` was presented.
    authenticated: bool
    bypass: bool
    stages: StageStates
    session: str | None
    #: Sensitivity for this request: client policy, tightened by header or body field.
    sensitivity: str
    #: Granted escalation, or None. Never set under bypass.
    escalation: Escalation | None
    #: Rights that this request actually holds (policy permits AND a valid token AND not bypass).
    external_fetch_allowed: bool
    abliterated_allowed: bool
    #: The model field names a ``raw-*`` pass-through model.
    raw_model: bool
    #: Observations that are not errors (ignored lowering of sensitivity, suppressed escalation, ...).
    notes: tuple[str, ...] = field(default_factory=tuple)

    def log_fields(self) -> dict[str, Any]:
        """Content-free summary for the JSONL log. No session id, no token, no text."""
        return {
            "request_id": self.request_id,
            "client_id": self.client_id,
            "known_client": self.known_client,
            "authenticated": self.authenticated,
            "bypass": self.bypass,
            "stages": self.stages.as_dict(),
            "sensitivity": self.sensitivity,
            "escalate": self.escalation.model if self.escalation else None,
            "unmaskable": self.escalation.unmaskable if self.escalation else None,
            "raw_model": self.raw_model,
            "notes": list(self.notes),
        }


def extract_request_id(headers: Any) -> tuple[str, bool]:
    """``X-Request-Id`` if it is usable, else a fresh id. Second value: the sent id was replaced."""
    values = _header_map(headers).get(H_REQUEST_ID)
    if values:
        candidate = values[0]
        if _REQUEST_ID_RE.match(candidate):
            return candidate, False
        return uuid.uuid4().hex, True
    return uuid.uuid4().hex, False


def _stage_enabled_by(layers: list[OptionLayer], stage: str) -> bool | None:
    for layer in layers:
        if stage in layer.disable:
            return False
        if stage in layer.enable:
            return True
    return None


def _resolve_stages(policy: ClientPolicy, layers: list[OptionLayer], raw: bool) -> StageStates:
    state: dict[str, bool] = {}
    for stage in STAGE_NAMES:
        decision = _stage_enabled_by(layers, stage)
        if decision is None and raw and stage in _RAW_IMPLIED_OFF:
            decision = False
        if decision is None:
            decision = policy.stage_on_by_default(stage)
        state[stage] = decision
    if not state["route"]:
        route = "pinned"
    else:
        # ``Enable: route`` for a pinned client yields the observing mode, never active routing.
        route = policy.stages.route if policy.stages.route != "pinned" else "shadow"
    return StageStates(
        inject=state["inject"],
        protocol=state["protocol"],
        toolguard=state["toolguard"],
        jsonguard=state["jsonguard"],
        heartbeat=state["heartbeat"],
        route=route,
        loopguard=state["loopguard"],
    )


def resolve_request(
    config: PolicyConfig,
    *,
    headers: Any,
    gateway_field: Any = None,
    gateway_present: bool = False,
    model: str | None = None,
    tokens: TokenVerifier | None = None,
    tainted: bool = False,
    extra_cloud_models: Iterable[str] = (),
) -> Resolution:
    """Judge one request. Raises ``OptOutError`` (400 or 403).

    ``tainted``: the session already carries a taint (licensed source, rechtsdatenbank tool),
    as derived by the stage that owns the taint rules. A tainted session cannot escalate or
    fetch externally, whatever the client asks for.

    ``extra_cloud_models``: further names that must be treated as cloud models (for example the
    catalogue that LiteLLM reports), on top of the names in the policy.
    """
    request_id, replaced = extract_request_id(headers)
    try:
        return _resolve(
            config,
            request_id=request_id,
            id_replaced=replaced,
            headers=headers,
            gateway_field=gateway_field,
            gateway_present=gateway_present,
            model=model,
            tokens=tokens,
            tainted=tainted,
            extra_cloud_models=frozenset(extra_cloud_models),
        )
    except OptOutError as exc:
        exc.request_id = request_id
        raise


def _resolve(
    config: PolicyConfig,
    *,
    request_id: str,
    id_replaced: bool,
    headers: Any,
    gateway_field: Any,
    gateway_present: bool,
    model: str | None,
    tokens: TokenVerifier | None,
    tainted: bool,
    extra_cloud_models: frozenset[str],
) -> Resolution:
    header_map = _header_map(headers)
    header_layer = parse_header_layer(headers)
    body_layer = parse_body_layer(gateway_field) if gateway_present else OptionLayer(source="gateway body field")
    layers = [header_layer, body_layer]  # precedence: header before body field
    notes: list[str] = []
    if id_replaced:
        notes.append("request-id-replaced")

    # ---- who is asking
    raw_client = (header_map.get(H_CLIENT_ID) or [None])[0]
    client_id = raw_client if raw_client and _CLIENT_ID_RE.match(raw_client) else None
    known = client_id is not None and client_id in config.clients
    policy = config.policy_for(client_id)
    presented = bearer_token((header_map.get(H_AUTHORIZATION) or [None])[0])
    authenticated = bool(
        tokens is not None and policy.token_secret and tokens.verify(policy.token_secret, presented)
    )

    # ---- sensitivity: only tightening counts
    requested_sensitivity: str | None = None
    for layer in layers:
        if layer.sensitivity is not None:
            requested_sensitivity = tighten(requested_sensitivity or layer.sensitivity, layer.sensitivity)
    sensitivity = policy.effective_sensitivity(requested_sensitivity)
    if any(
        layer.sensitivity is not None and sensitivity_rank(layer.sensitivity) < sensitivity_rank(policy.sensitivity)
        for layer in layers
    ):
        notes.append("sensitivity-lowering-ignored")

    # ---- enabling a stage is a right the policy has to grant (checked for every mention)
    for layer in layers:
        for stage in layer.enable:
            if not policy.may_enable_stage(stage):
                raise _forbidden(
                    "stage_not_enableable",
                    f"{layer.source}: the policy of this client does not allow enabling '{stage}'",
                )

    # ---- escalation
    escalate_model = next((l.escalate_model for l in layers if l.escalate_model is not None), None)
    unmaskable_values = [l.unmaskable for l in layers if l.unmaskable is not None]
    if unmaskable_values and escalate_model is None:
        raise _bad(
            "unmaskable_without_escalation",
            "X-Gateway-Unmaskable / escalate.unmaskable only make sense together with an escalation request",
        )
    escalation: Escalation | None = None
    if escalate_model is not None:
        try:
            target = _check_escalation_rights(
                policy,
                authenticated=authenticated,
                tainted=tainted,
                requested_sensitivity=requested_sensitivity,
                model_name=escalate_model,
                unmaskable_values=unmaskable_values,
            )
        except OptOutError as exc:
            exc.escalation = True
            raise
        unmaskable = unmaskable_values[0] if unmaskable_values else DEFAULT_UNMASKABLE
        escalation = Escalation(model=target, unmaskable=unmaskable)

    bypass = any(layer.bypass for layer in layers)
    if bypass and escalation is not None:
        escalation = None
        notes.append("escalation-suppressed-by-bypass")

    # ---- the model field: cloud names need an escalation path, abliterated names need the right
    cloud_names = config.cloud_model_names() | extra_cloud_models
    if model is not None and model in cloud_names:
        if escalation is None or escalation.model != model:
            refusal = _forbidden(
                "cloud_model_without_escalation",
                f"model '{model}' is a cloud model; it is only reachable through a granted escalation "
                "(X-Gateway-Escalate), never by naming it",
            )
            refusal.escalation = True
            raise refusal
    abliterated_right = bool(policy.abliterated_model and authenticated)
    if config.is_abliterated_model(model) and not abliterated_right:
        if not authenticated and policy.abliterated_model:
            raise _forbidden("token_required", f"model '{model}' needs the abliterated-model right: send the client token")
        raise _forbidden("right_not_granted", f"the policy of this client does not allow model '{model}'")

    # ---- stages
    raw = is_raw_model(model)
    stages = _resolve_stages(policy, layers, raw)
    if bypass:
        stages = StageStates(
            inject=False,
            protocol=False,
            toolguard=False,
            jsonguard=False,
            heartbeat=stages.heartbeat,  # liveness of the stream, part of the transport behaviour (T1)
            route="pinned",
            loopguard=False,
        )

    session = next((l.session for l in layers if l.session is not None), None)
    external = bool(
        authenticated
        and not bypass
        and policy.external_fetch_permitted(requested_sensitivity=requested_sensitivity, tainted=tainted)
    )
    return Resolution(
        request_id=request_id,
        client_id=client_id,
        known_client=known,
        policy=policy,
        authenticated=authenticated,
        bypass=bypass,
        stages=stages,
        session=session,
        sensitivity=sensitivity,
        escalation=escalation,
        external_fetch_allowed=external,
        abliterated_allowed=abliterated_right,
        raw_model=raw,
        notes=tuple(notes),
    )


def _check_escalation_rights(
    policy: ClientPolicy,
    *,
    authenticated: bool,
    tainted: bool,
    requested_sensitivity: str | None,
    model_name: str,
    unmaskable_values: list[str],
) -> str:
    """Return the concrete cloud model or raise 403. The locks come first."""
    if tainted:
        raise _forbidden(
            "escalation_locked",
            "this session carries a taint (licensed source or legal-database tool): no escalation (restricted lock)",
        )
    effective = policy.effective_sensitivity(requested_sensitivity)
    if locked_sensitivity(effective):
        raise _forbidden(
            "escalation_locked",
            f"sensitivity '{effective}' never escalates to the cloud (confidential lock / restricted lock)",
        )
    if not policy.cloud_permitted(requested_sensitivity=requested_sensitivity, tainted=tainted):
        raise _forbidden("right_not_granted", "the policy of this client does not allow cloud escalation")
    target = policy.cloud_target(model_name)
    if target is None:
        raise _forbidden(
            "right_not_granted",
            f"'{model_name}' is not one of the cloud models the policy grants to this client",
        )
    wants_public = "allow-public" in unmaskable_values
    if wants_public and not policy.allow_public_permitted(
        requested_sensitivity=requested_sensitivity, tainted=tainted
    ):
        raise _forbidden("right_not_granted", "the policy of this client does not allow 'allow-public'")
    if not authenticated:
        raise _forbidden("token_required", "cloud escalation needs the client token (Authorization: Bearer ...)")
    return target


def process_request(
    config: PolicyConfig,
    *,
    headers: Any,
    body: bytes,
    tokens: TokenVerifier | None = None,
    tainted: bool = False,
    extra_cloud_models: Iterable[str] = (),
) -> tuple[Resolution, bytes]:
    """Split the body and resolve the request. Returns the resolution and the upstream body.

    Meant for ``POST /v1/chat/completions``. On ``OptOutError`` the request id is attached, so
    the transport layer can answer with ``error.body()`` and ``error.headers()``.
    """
    try:
        split = split_gateway_field(body)
    except OptOutError as exc:
        exc.request_id = extract_request_id(headers)[0]
        raise
    resolution = resolve_request(
        config,
        headers=headers,
        gateway_field=split.gateway,
        gateway_present=split.gateway_present,
        model=split.model,
        tokens=tokens,
        tainted=tainted,
        extra_cloud_models=extra_cloud_models,
    )
    return resolution, split.body


def strip_protocol_headers(headers: Iterable[tuple[str, str]]) -> list[tuple[str, str]]:
    """Request headers without the ``X-Gateway-*`` protocol headers (the upstream never sees them)."""
    return [(k, v) for k, v in headers if k.lower() not in GATEWAY_REQUEST_HEADERS]


# --------------------------------------------------------------------------- feedback


@dataclass(frozen=True)
class InjectOutcome:
    """What the injection stage did, for ``X-Gateway-Applied`` (known before the stream starts)."""

    blocks: int
    skipped_redundant: int = 0


def _on_off(value: bool) -> str:
    return "on" if value else "off"


def applied_header(
    resolution: Resolution,
    *,
    inject: InjectOutcome | None = None,
    jsonguard: str | None = None,
    loopguard: str | None = None,
) -> str:
    """Value of ``X-Gateway-Applied``.

    Normal case, as in DESIGN.md (d): ``route=pinned; protocol=on; inject=2 (skip-redundant=1);
    toolguard=armed``. ``heartbeat`` is mentioned only when it is off (it is on for almost every
    client); ``jsonguard`` when it is off, or as ``armed`` (``armed (guided)``) for a request that
    carries a JSON ``response_format`` (``jsonguard`` argument, AP-06); ``loopguard`` when it is off, or
    with its mode (``observe``, ``enforce``; ``loopguard`` argument) for a request it watches;
    ``escalate=<model>`` only for a granted escalation. Under bypass the value is ``bypass=all``.
    """
    s = resolution.stages
    parts: list[str]
    if resolution.bypass:
        parts = [f"bypass={BYPASS_ALL}"]
    else:
        parts = [f"route={s.route}", f"protocol={_on_off(s.protocol)}"]
        if not s.inject:
            parts.append("inject=off")
        elif inject is None:
            parts.append("inject=on")
        elif inject.skipped_redundant:
            parts.append(f"inject={inject.blocks} (skip-redundant={inject.skipped_redundant})")
        else:
            parts.append(f"inject={inject.blocks}")
        parts.append(f"toolguard={'armed' if s.toolguard else 'off'}")
        if not s.jsonguard:
            parts.append("jsonguard=off")
        elif jsonguard is not None:
            parts.append(f"jsonguard={jsonguard}")
        if not s.loopguard:
            parts.append("loopguard=off")
        elif loopguard is not None:
            parts.append(f"loopguard={loopguard}")
    if not s.heartbeat:
        parts.append("heartbeat=off")
    if resolution.escalation is not None:
        parts.append(f"escalate={resolution.escalation.model}")
    return "; ".join(parts)


def response_headers(
    resolution: Resolution,
    *,
    model: str | None = None,
    inject: InjectOutcome | None = None,
    jsonguard: str | None = None,
    loopguard: str | None = None,
) -> dict[str, str]:
    """``X-Request-Id``, ``X-Gateway-Applied`` and, if known, ``X-Gateway-Model``."""
    headers = {
        "X-Request-Id": resolution.request_id,
        "X-Gateway-Applied": applied_header(resolution, inject=inject, jsonguard=jsonguard, loopguard=loopguard),
    }
    if model is not None and _MODEL_RE.match(model):
        headers["X-Gateway-Model"] = model
    return headers


@dataclass(frozen=True)
class ToolguardStats:
    repairs: int = 0
    retries: int = 0


@dataclass(frozen=True)
class JsonguardStats:
    repairs: int = 0
    retries: int = 0


@dataclass(frozen=True)
class Annotation:
    """The ``gateway`` extension field next to ``usage``: facts that are only known afterwards."""

    attempts: int = 1
    escalated: bool = False
    toolguard: ToolguardStats | None = None
    #: only for requests the JSON guard worked on (JSON ``response_format``), else None and absent
    jsonguard: JsonguardStats | None = None

    def __post_init__(self) -> None:
        if self.attempts < 1:
            raise ValueError("attempts must be at least 1")
        if self.toolguard is not None and (self.toolguard.repairs < 0 or self.toolguard.retries < 0):
            raise ValueError("toolguard counters must not be negative")
        if self.jsonguard is not None and (self.jsonguard.repairs < 0 or self.jsonguard.retries < 0):
            raise ValueError("jsonguard counters must not be negative")

    def as_dict(self) -> dict[str, Any]:
        data: dict[str, Any] = {}
        if self.toolguard is not None:
            data["toolguard"] = {"repairs": self.toolguard.repairs, "retries": self.toolguard.retries}
        if self.jsonguard is not None:
            data["jsonguard"] = {"repairs": self.jsonguard.repairs, "retries": self.jsonguard.retries}
        data["attempts"] = self.attempts
        data["escalated"] = self.escalated
        return data


def build_annotation(
    resolution: Resolution,
    *,
    attempts: int = 1,
    repairs: int = 0,
    retries: int = 0,
    jsonguard: JsonguardStats | None = None,
) -> Annotation | None:
    """Annotation for a finished response, or None under bypass (the body stays untouched there)."""
    if resolution.bypass:
        return None
    return Annotation(
        attempts=attempts,
        escalated=resolution.escalation is not None,
        toolguard=ToolguardStats(repairs, retries) if resolution.stages.toolguard else None,
        jsonguard=jsonguard,
    )


def insert_gateway_field(payload: bytes, annotation: Annotation | Mapping[str, Any]) -> bytes:
    """Add the ``gateway`` field to a JSON object (response body or last stream chunk).

    Edits the bytes minimally: the new member is appended after the last member, everything
    else stays as the upstream wrote it. An existing top-level ``gateway`` member is replaced.
    """
    data = annotation.as_dict() if isinstance(annotation, Annotation) else dict(annotation)
    encoded = json.dumps(data, separators=(",", ":"), ensure_ascii=False)
    try:
        text = _decode_utf8(payload)
        open_idx, close_idx, members = _scan_object(text)
        while any(m.key == FIELD_NAME for m in members):
            index = next(i for i, m in enumerate(members) if m.key == FIELD_NAME)
            text = _without_member(text, open_idx, close_idx, members, index)
            open_idx, close_idx, members = _scan_object(text)
    except ValueError as exc:
        raise ValueError(f"cannot annotate: payload is not a JSON object ({exc})") from exc
    member = f'"{FIELD_NAME}":{encoded}'
    if members:
        end = members[-1].value_end
        text = text[:end] + "," + member + text[end:]
    else:
        text = text[: open_idx + 1] + member + text[close_idx:]
    return text.encode("utf-8")
