"""AP-04: opt-out protocol, client tokens and feedback (DESIGN.md (d)).

Acceptance (DESIGN.md (i), AP-04), each with its own tests below:

* precedence rules proven by a table test            -> ``test_precedence_table``
* ``Bypass: all`` gives a byte-identical upstream body -> ``test_bypass_*``
* the ``gateway`` field never reaches the upstream     -> ``test_field_never_survives_*``
* unknown values -> 400                                -> ``test_unknown_*``, ``test_invariants_*``
* rights without a token -> 403                        -> ``test_*_needs_token``
* ``raw-*`` implies the switch-offs                    -> ``test_raw_*``
* sensitivity can only be tightened by header          -> ``test_sensitivity_*``
* response headers and extension field as specified    -> ``test_applied_*``, ``test_annotation_*``
"""

from __future__ import annotations

import json
import os
import stat
from pathlib import Path

import pytest
import yaml

from gateway.auth import MIN_TOKEN_LENGTH, TokenStore, bearer_token
from gateway.config import parse_policy_text
from gateway.optout import (
    Annotation,
    InjectOutcome,
    OptOutError,
    ToolguardStats,
    applied_header,
    build_annotation,
    extract_request_id,
    insert_gateway_field,
    parse_body_layer,
    parse_header_layer,
    process_request,
    resolve_request,
    response_headers,
    split_gateway_field,
    strip_protocol_headers,
)
from gateway.policy import PolicyConfig, PolicyError

TOKENS = {
    "cloud-secret": "cloud-token-0123456789abcdef",
    "abl-secret": "abl-token-0123456789abcdef",
    "fetch-secret": "fetch-token-0123456789abcdef",
}

POLICY_DOC = {
    "version": 1,
    "cloud_models": ["cloud-z"],
    "clients": {
        # plain intern client: inject on, route observed, may switch on the protocol block
        "agent": {
            "sensitivity": "intern",
            "stages": {"inject": True, "route": "shadow", "toolguard": True, "jsonguard": True},
            "may_enable": ["protocol"],
        },
        # nothing on, nothing enableable
        "quiet": {
            "sensitivity": "intern",
            "stages": {"toolguard": False, "jsonguard": False, "heartbeat": False},
        },
        "router": {
            "sensitivity": "intern",
            "stages": {"route": "auto", "inject": True},
            "may_enable": ["protocol", "toolguard"],
        },
        "pinned": {"sensitivity": "intern", "may_enable": ["route"]},
        "cloudy": {
            "sensitivity": "intern",
            "token_secret": "cloud-secret",
            "cloud": {"mode": "on-request", "models": ["cloud-a", "cloud-b"], "allow_public": False},
        },
        "cloudy-public": {
            "sensitivity": "public",
            "token_secret": "cloud-secret",
            "cloud": {"mode": "on-request", "models": ["cloud-a"], "allow_public": True},
        },
        "abl": {"sensitivity": "intern", "token_secret": "abl-secret", "abliterated_model": True},
        "mandant": {"sensitivity": "confidential"},
        "fetcher": {
            "sensitivity": "public",
            "stages": {"inject": True},
            "inject": {"sources": ["lokal-offen", "extern-gecacht"]},
            "external_fetch": True,
            "token_secret": "fetch-secret",
        },
    },
}


@pytest.fixture
def config() -> PolicyConfig:
    return parse_policy_text(yaml.safe_dump(POLICY_DOC))


@pytest.fixture
def secrets_dir(tmp_path: Path) -> Path:
    directory = tmp_path / "secrets"
    directory.mkdir()
    for name, token in TOKENS.items():
        path = directory / name
        path.write_text(token + "\n", encoding="utf-8")
        path.chmod(0o600)
    return directory


@pytest.fixture
def store(secrets_dir: Path) -> TokenStore:
    return TokenStore(secrets_dir)


def hdr(client: str | None = None, token: str | None = None, **extra: str) -> dict[str, str]:
    """Headers for a test request. ``extra`` uses underscores for dashes."""
    headers = {k.replace("_", "-"): v for k, v in extra.items()}
    if client is not None:
        headers["X-Inference-Client-Id"] = client
    if token is not None:
        headers["Authorization"] = f"Bearer {token}"
    return headers


def resolve(config, headers=None, body=None, model=None, store=None, **kwargs):
    return resolve_request(
        config,
        headers=headers or {},
        gateway_field=body,
        gateway_present=body is not None,
        model=model,
        tokens=store,
        **kwargs,
    )


def fails(config, status, code=None, headers=None, body=None, model=None, store=None, **kwargs) -> OptOutError:
    with pytest.raises(OptOutError) as info:
        resolve(config, headers, body, model, store, **kwargs)
    assert info.value.status == status, info.value.message
    if code is not None:
        assert info.value.code == code
    return info.value


# =============================================================== body field: byte-exact removal

CHAT = {"model": "local-main", "messages": [{"role": "user", "content": "Hallo Wörld ✓"}], "stream": True}


def test_body_without_field_is_the_same_object():
    raw = b'{"model": "m",  "messages": []}\n'
    split = split_gateway_field(raw)
    assert split.body is raw
    assert split.gateway_present is False
    assert split.model == "m"


@pytest.mark.parametrize("separators", [(",", ":"), (", ", ": ")])
@pytest.mark.parametrize("position", [0, 1, 2, 3])
def test_removal_equals_serialisation_without_the_field(position, separators):
    """Cutting the member gives exactly the bytes of the same body that never had the field."""
    items = list(CHAT.items())
    with_field = items[:position] + [("gateway", {"bypass": "all", "disable": ["inject"]})] + items[position:]
    original = json.dumps(dict(with_field), separators=separators, ensure_ascii=False).encode("utf-8")
    expected = json.dumps(dict(items), separators=separators, ensure_ascii=False).encode("utf-8")
    split = split_gateway_field(original)
    assert split.body == expected
    assert split.gateway == {"bypass": "all", "disable": ["inject"]}
    assert split.gateway_present is True
    assert split.model == "local-main"


def test_removal_keeps_pretty_printing_of_the_rest():
    original = b'{\n  "model": "m",\n  "gateway": {"bypass": "all"},\n  "messages": []\n}\n'
    assert split_gateway_field(original).body == b'{\n  "model": "m",\n  "messages": []\n}\n'


def test_removal_of_the_only_member():
    assert split_gateway_field(b'{"gateway": {"bypass": "all"}}').body == b"{}"
    assert split_gateway_field(b'{ "gateway" : {} }').body == b"{}"


def test_unicode_and_escapes_survive_unchanged():
    original = '{"messages":[{"content":"Größe ß \\u00e4 \\ud83d\\ude00 😀"}],"gateway":{"bypass":"all"}}'.encode()
    assert split_gateway_field(original).body == '{"messages":[{"content":"Größe ß \\u00e4 \\ud83d\\ude00 😀"}]}'.encode()


def test_escaped_spelling_of_the_key_is_still_removed():
    split = split_gateway_field(b'{"model":"m","gatew\\u0061y":{"bypass":"all"}}')
    assert split.body == b'{"model":"m"}'
    assert split.gateway == {"bypass": "all"}


def test_nested_gateway_members_are_not_touched():
    raw = b'{"model":"m","messages":[{"role":"user","content":"x","gateway":1}],"extra":{"gateway":2}}'
    assert split_gateway_field(raw).body is raw


@pytest.mark.parametrize(
    "raw",
    [
        b'{"model":"a","model":"b"}',
        b'{"gateway":{},"gateway":{}}',
        b'{"gateway":{},"x":1,"gatew\\u0061y":{}}',
    ],
)
def test_duplicate_members_are_rejected(raw):
    """A duplicate would let gateway and upstream disagree (cloud-model check, smuggled field)."""
    with pytest.raises(OptOutError) as info:
        split_gateway_field(raw)
    assert info.value.status == 400 and info.value.code == "duplicate_key"


@pytest.mark.parametrize(
    "raw",
    [
        b"",
        b"[]",
        b'"text"',
        b"null",
        b'{"model":',
        b'{"model":"m",}',
        b'{"model":"m"} trailing',
        b"\xef\xbb\xbf{}",
        '{"gateway":{}}'.encode("utf-16"),
        '{"gateway":{}}'.encode("utf-16-be"),
        b'{"a":"\xff"}',
    ],
)
def test_bodies_that_are_not_json_objects_are_rejected(raw):
    with pytest.raises(OptOutError) as info:
        split_gateway_field(raw)
    assert info.value.status == 400 and info.value.code == "invalid_json"


@pytest.mark.parametrize("value", ['{"bypass":"all"}', "null", "7", '"x"', "[]", '{"unknown":1}'])
def test_field_never_survives_whatever_it_contains(value):
    raw = f'{{"model":"m","gateway":{value},"messages":[]}}'.encode()
    split = split_gateway_field(raw)
    assert split.body == b'{"model":"m","messages":[]}'
    assert b"gateway" not in split.body


def test_field_never_survives_process_request(config, store):
    body = json.dumps({**CHAT, "gateway": {"disable": ["inject"], "session": "s1"}}).encode()
    resolution, upstream = process_request(config, headers=hdr("agent"), body=body, tokens=store)
    assert b"gateway" not in upstream
    assert json.loads(upstream) == CHAT
    assert resolution.stages.inject is False
    assert resolution.session == "s1"


# =============================================================== bypass

def test_bypass_header_gives_a_byte_identical_body(config, store):
    body = b'{ "model" : "local-main",\n "messages":[{"role":"user","content":"x"}] , "temperature": 0.7e0 }'
    resolution, upstream = process_request(config, headers=hdr("agent", X_Gateway_Bypass="all"), body=body, tokens=store)
    assert upstream is body
    assert resolution.bypass is True


def test_bypass_in_body_field_leaves_exactly_the_other_bytes(config, store):
    body = b'{ "model" : "local-main",\n "gateway": {"bypass": "all"}, "messages":[] }'
    resolution, upstream = process_request(config, headers=hdr("agent"), body=body, tokens=store)
    assert upstream == b'{ "model" : "local-main", "messages":[] }'
    assert resolution.bypass is True


def test_bypass_switches_off_the_whole_chain(config):
    res = resolve(config, hdr("router", X_Gateway_Bypass="all"))
    s = res.stages
    assert (s.inject, s.protocol, s.toolguard, s.jsonguard) == (False, False, False, False)
    assert s.route == "pinned"
    assert res.external_fetch_allowed is False


def test_bypass_keeps_the_heartbeat_as_configured(config):
    """The heartbeat is part of the stream behaviour that T1 compares 'up to heartbeat comments'."""
    assert resolve(config, hdr("agent", X_Gateway_Bypass="all")).stages.heartbeat is True
    assert resolve(config, hdr("quiet", X_Gateway_Bypass="all")).stages.heartbeat is False


def test_bypass_also_switches_off_escalation(config, store):
    res = resolve(
        config,
        hdr("cloudy", TOKENS["cloud-secret"], X_Gateway_Bypass="all", X_Gateway_Escalate="cloud-a"),
        store=store,
    )
    assert res.escalation is None
    assert "escalation-suppressed-by-bypass" in res.notes


def test_bypass_never_widens_rights_an_unentitled_escalation_request_is_still_403(config, store):
    fails(config, 403, headers=hdr("agent", X_Gateway_Bypass="all", X_Gateway_Escalate="cloud-a"), store=store)


def test_bypass_does_not_open_cloud_model_names(config, store):
    fails(config, 403, "cloud_model_without_escalation", hdr("agent", X_Gateway_Bypass="all"), model="cloud-a", store=store)


def test_bypass_does_not_open_the_abliterated_model(config, store):
    fails(config, 403, headers=hdr("agent", X_Gateway_Bypass="all"), model="abl-model", store=store)


@pytest.mark.parametrize("value", ["none", "ALL ", "true", "", "1"])
def test_bypass_value_must_be_all(config, value):
    if value.strip().lower() == "all":
        assert resolve(config, {"X-Gateway-Bypass": value}).bypass
        return
    fails(config, 400, "unknown_value", {"X-Gateway-Bypass": value})


def test_bypass_body_value_must_be_the_string_all(config):
    fails(config, 400, "invalid_value", body={"bypass": True})
    fails(config, 400, "unknown_value", body={"bypass": "everything"})


# =============================================================== precedence

# (id, client, header dict, body field, model, expectation as {stage: value})
PRECEDENCE = [
    ("policy only", "agent", {}, None, None, {"inject": True, "protocol": False, "toolguard": True, "route": "shadow"}),
    ("header disable beats body enable", "agent", {"X-Gateway-Disable": "inject"}, {"enable": ["inject"]}, None, {"inject": False}),
    ("header enable beats body disable", "router", {"X-Gateway-Enable": "protocol"}, {"disable": ["protocol"]}, None, {"protocol": True}),
    ("body disable beats policy", "agent", {}, {"disable": ["inject", "toolguard"]}, None, {"inject": False, "toolguard": False}),
    ("body enable beats policy default off", "agent", {}, {"enable": ["protocol"]}, None, {"protocol": True}),
    ("header silent about a stage: body decides", "agent", {"X-Gateway-Disable": "inject"}, {"disable": ["toolguard"]}, None, {"inject": False, "toolguard": False, "jsonguard": True}),
    ("stages are decided one by one", "agent", {"X-Gateway-Disable": "toolguard"}, {"enable": ["protocol"], "disable": ["inject"]}, None, {"toolguard": False, "protocol": True, "inject": False}),
    ("disable route pins the model", "router", {"X-Gateway-Disable": "route"}, None, None, {"route": "pinned"}),
    ("route keeps the policy mode when not disabled", "router", {}, None, None, {"route": "auto"}),
    ("enable route on a pinned client only observes", "pinned", {"X-Gateway-Enable": "route"}, None, None, {"route": "shadow"}),
    ("enable of a stage that is already on is a no-op", "agent", {"X-Gateway-Enable": "inject"}, None, None, {"inject": True}),
    ("heartbeat can be switched off", "agent", {"X-Gateway-Disable": "heartbeat"}, None, None, {"heartbeat": False}),
    ("list syntax with blanks and case", "agent", {"X-Gateway-Disable": " Inject , TOOLGUARD"}, None, None, {"inject": False, "toolguard": False}),
    # raw-* sits between the explicit request and the policy
    ("raw switches off inject, protocol, route", "router", {"X-Gateway-Enable": "protocol"}, None, "raw-gpu-a", {"protocol": True, "inject": False, "route": "pinned"}),
    ("raw switches off the guards", "agent", {}, None, "raw-gpu-a", {"toolguard": False, "jsonguard": False, "inject": False}),
    ("explicit enable beats raw for the guards", "agent", {"X-Gateway-Enable": "toolguard"}, None, "raw-gpu-a", {"toolguard": True, "jsonguard": False}),
    ("explicit enable beats raw for inject", "agent", {}, {"enable": ["inject"]}, "raw-gpu-a", {"inject": True, "route": "pinned"}),
    ("raw does not touch the heartbeat", "agent", {}, None, "raw-gpu-a", {"heartbeat": True}),
    ("explicit disable of the heartbeat still works with raw", "agent", {"X-Gateway-Disable": "heartbeat"}, None, "raw-gpu-a", {"heartbeat": False}),
    ("a model that merely contains raw is not raw", "agent", {}, None, "my-raw-model", {"inject": True, "toolguard": True}),
]


@pytest.mark.parametrize("case", PRECEDENCE, ids=[c[0] for c in PRECEDENCE])
def test_precedence_table(config, case):
    _name, client, headers, body, model, expected = case
    res = resolve(config, hdr(client, **{k.replace("-", "_"): v for k, v in headers.items()}), body, model)
    actual = res.stages.as_dict()
    for stage, value in expected.items():
        assert actual[stage] == value, f"{stage}: {actual}"


def test_precedence_session_header_over_body(config):
    assert resolve(config, {"X-Gateway-Session": "from-header"}, {"session": "from-body"}).session == "from-header"
    assert resolve(config, {}, {"session": "from-body"}).session == "from-body"
    assert resolve(config, {}).session is None


def test_precedence_escalation_model_header_over_body(config, store):
    res = resolve(
        config,
        hdr("cloudy", TOKENS["cloud-secret"], X_Gateway_Escalate="cloud-b"),
        {"escalate": {"model": "cloud-a"}},
        store=store,
    )
    assert res.escalation.model == "cloud-b"


def test_precedence_unmaskable_header_over_body(config, store):
    res = resolve(
        config,
        hdr("cloudy-public", TOKENS["cloud-secret"], X_Gateway_Unmaskable="reject"),
        {"escalate": {"model": "default", "unmaskable": "allow-public"}},
        store=store,
    )
    assert res.escalation.unmaskable == "reject"


def test_precedence_rights_of_overridden_requests_are_still_checked(config):
    """A header cannot launder a request that the body made illegally: nothing is silently ignored."""
    fails(config, 403, "stage_not_enableable", hdr("quiet", X_Gateway_Disable="toolguard"), {"enable": ["toolguard"]})


def test_precedence_conflict_inside_one_source_is_a_400(config):
    fails(config, 400, "conflicting_options", {"X-Gateway-Disable": "inject", "X-Gateway-Enable": "inject"})
    fails(config, 400, "conflicting_options", body={"disable": ["inject"], "enable": ["inject"]})


def test_precedence_policy_beats_global_default(config):
    assert resolve(config, hdr("quiet")).stages.toolguard is False  # global default is on
    assert resolve(config, hdr("agent")).stages.inject is True  # global default is off
    unknown = resolve(config, hdr("not-listed"))
    assert unknown.stages.toolguard is True and unknown.stages.inject is False
    assert unknown.known_client is False


# =============================================================== 400: unknown values

@pytest.mark.parametrize(
    "headers",
    [
        {"X-Gateway-Disable": "inject,frobnicate"},
        {"X-Gateway-Enable": "all"},
        {"X-Gateway-Disable": "all"},
        {"X-Gateway-Disable": ""},
        {"X-Gateway-Disable": "inject,,route"},
        {"X-Gateway-Session": ""},
        {"X-Gateway-Session": "x" * 129},
        {"X-Gateway-Session": "bad\x01id"},
        {"X-Gateway-Sensitivity": "secret"},
        {"X-Gateway-Escalate": "not a model"},
        {"X-Gateway-Escalate": "../etc"},
    ],
)
def test_unknown_header_values_are_400(config, headers):
    fails(config, 400, headers=headers)


def test_unknown_stage_message_names_the_valid_ones(config):
    err = fails(config, 400, "unknown_value", {"X-Gateway-Disable": "frobnicate"})
    for stage in ("inject", "protocol", "route", "toolguard", "jsonguard", "heartbeat"):
        assert stage in err.message
    assert "frobnicate" in err.message


def test_disable_all_points_to_bypass(config):
    assert "X-Gateway-Bypass" in fails(config, 400, headers={"X-Gateway-Disable": "all"}).message


@pytest.mark.parametrize(
    "body",
    [
        {"nonsense": 1},
        {"bypass": "all", "other": True},
        {"disable": "inject"},
        {"disable": [1]},
        {"enable": ["frobnicate"]},
        {"session": 5},
        {"session": ""},
        {"sensitivity": "top-secret"},
        {"escalate": "default"},
        {"escalate": {}},
        {"escalate": {"model": "default", "unmaskable": "maybe"}},
        {"escalate": {"model": "default", "extra": 1}},
        {"escalate": {"model": 5}},
    ],
)
def test_unknown_body_values_are_400(config, body):
    fails(config, 400, body=body)


@pytest.mark.parametrize("value", [None, 5, "all", ["bypass"]])
def test_body_field_must_be_an_object(config, value):
    with pytest.raises(OptOutError) as info:
        resolve_request(config, headers={}, gateway_field=value, gateway_present=True)
    assert info.value.status == 400 and info.value.code == "invalid_value"


def test_unmaskable_alone_is_a_400(config):
    fails(config, 400, "unmaskable_without_escalation", {"X-Gateway-Unmaskable": "reject"})
    fails(config, 400, "unmaskable_without_escalation", {"X-Gateway-Unmaskable": "allow-public"}, {"sensitivity": "intern"})


def test_repeated_single_value_header_is_a_400(config):
    fails(config, 400, "duplicate_header", [("X-Gateway-Session", "a"), ("X-Gateway-Session", "b")])


def test_list_headers_may_repeat(config):
    res = resolve(config, [("X-Gateway-Disable", "inject"), ("x-gateway-disable", "toolguard"), ("X-Inference-Client-Id", "agent")])
    assert res.stages.inject is False and res.stages.toolguard is False


def test_header_names_are_case_insensitive(config):
    assert resolve(config, {"x-gateway-session": "abc", "X-GATEWAY-BYPASS": "all"}).bypass


# =============================================================== invariants are not stages

@pytest.mark.parametrize(
    "name",
    ["restricted_lock", "restricted-lock", "restricted", "confidential_lock", "mandate_lock", "mandatssperre", "transport", "logging", "content_free_logging", "fingerprint", "taint_check"],
)
def test_invariants_cannot_be_disabled_or_enabled(config, name):
    err = fails(config, 400, "invariant_not_configurable", {"X-Gateway-Disable": f"inject, {name}"})
    assert "invariant" in err.message
    fails(config, 400, "invariant_not_configurable", {"X-Gateway-Enable": name})
    fails(config, 400, "invariant_not_configurable", body={"disable": [name]})
    fails(config, 400, "invariant_not_configurable", body={name: False})
    fails(config, 400, "invariant_not_configurable", body={"escalate": {"model": "default", name: True}})


def test_bypass_does_not_mention_or_switch_off_any_invariant(config):
    """The locks are not part of the Resolution at all: there is no flag that bypass could clear."""
    fields = {f for f in resolve(config, {"X-Gateway-Bypass": "all"}).__dataclass_fields__}
    assert not {f for f in fields if "restricted" in f or "confidential" in f or "lock" in f or "taint" in f}


# =============================================================== rights need a token (403)

def test_escalation_needs_the_token(config, store):
    headers = hdr("cloudy", X_Gateway_Escalate="cloud-a")
    assert fails(config, 403, "token_required", headers, store=store)
    fails(config, 403, "token_required", hdr("cloudy", "wrong-token-0123456789", X_Gateway_Escalate="cloud-a"), store=store)
    fails(config, 403, "token_required", hdr("cloudy", TOKENS["abl-secret"], X_Gateway_Escalate="cloud-a"), store=store)
    fails(config, 403, "token_required", headers, store=None)  # no store configured: nobody holds a token
    res = resolve(config, hdr("cloudy", TOKENS["cloud-secret"], X_Gateway_Escalate="cloud-a"), store=store)
    assert res.authenticated and res.escalation.model == "cloud-a"
    assert res.escalation.unmaskable == "reject"


def test_escalation_through_the_body_field_needs_the_token_too(config, store):
    fails(config, 403, "token_required", hdr("cloudy"), {"escalate": {"model": "cloud-a"}}, store=store)
    res = resolve(config, hdr("cloudy", TOKENS["cloud-secret"]), {"escalate": {"model": "cloud-a", "unmaskable": "reject"}}, store=store)
    assert res.escalation.model == "cloud-a"


def test_a_token_of_another_client_does_not_help(config, store):
    fails(config, 403, "token_required", hdr("abl", TOKENS["cloud-secret"]), model="abl-model", store=store)


def test_default_means_the_first_model_of_the_policy(config, store):
    res = resolve(config, hdr("cloudy", TOKENS["cloud-secret"], X_Gateway_Escalate="default"), store=store)
    assert res.escalation.model == "cloud-a"


def test_a_model_outside_the_policy_list_is_refused(config, store):
    fails(config, 403, "right_not_granted", hdr("cloudy", TOKENS["cloud-secret"], X_Gateway_Escalate="cloud-z"), store=store)


def test_a_client_without_the_cloud_right_is_refused_even_with_a_token(config, store):
    fails(config, 403, "right_not_granted", hdr("abl", TOKENS["abl-secret"], X_Gateway_Escalate="default"), store=store)


def test_unknown_clients_cannot_escalate(config, store):
    fails(config, 403, headers=hdr("nobody", TOKENS["cloud-secret"], X_Gateway_Escalate="default"), store=store)
    fails(config, 403, headers={"X-Gateway-Escalate": "default"}, store=store)


def test_allow_public_needs_the_policy_and_the_token(config, store):
    ok = hdr("cloudy-public", TOKENS["cloud-secret"], X_Gateway_Escalate="default", X_Gateway_Unmaskable="allow-public")
    assert resolve(config, ok, store=store).escalation.unmaskable == "allow-public"
    fails(config, 403, "token_required", hdr("cloudy-public", X_Gateway_Escalate="default", X_Gateway_Unmaskable="allow-public"), store=store)
    fails(config, 403, "right_not_granted", hdr("cloudy", TOKENS["cloud-secret"], X_Gateway_Escalate="default", X_Gateway_Unmaskable="allow-public"), store=store)
    # reject is always allowed together with an escalation right
    assert resolve(config, hdr("cloudy", TOKENS["cloud-secret"], X_Gateway_Escalate="default", X_Gateway_Unmaskable="reject"), store=store).escalation


def test_the_abliterated_model_needs_the_token_and_the_policy(config, store):
    fails(config, 403, "token_required", hdr("abl"), model="abl-model", store=store)
    fails(config, 403, "right_not_granted", hdr("agent", TOKENS["abl-secret"]), model="abl-model", store=store)
    res = resolve(config, hdr("abl", TOKENS["abl-secret"]), model="abl-model", store=store)
    assert res.abliterated_allowed
    assert resolve(config, hdr("abl"), model="local-main", store=store).abliterated_allowed is False


def test_external_fetch_is_a_right_that_needs_the_token(config, store):
    assert resolve(config, hdr("fetcher", TOKENS["fetch-secret"]), store=store).external_fetch_allowed is True
    assert resolve(config, hdr("fetcher"), store=store).external_fetch_allowed is False
    assert resolve(config, hdr("fetcher", "wrong-token-0123456789"), store=store).external_fetch_allowed is False
    assert resolve(config, hdr("agent"), store=store).external_fetch_allowed is False


def test_enabling_a_stage_beyond_the_policy_is_403(config):
    fails(config, 403, "stage_not_enableable", hdr("quiet", X_Gateway_Enable="toolguard"))
    fails(config, 403, "stage_not_enableable", hdr("quiet", X_Gateway_Enable="jsonguard,heartbeat"))
    fails(config, 403, "stage_not_enableable", hdr("pinned", X_Gateway_Enable="protocol"))
    fails(config, 403, "stage_not_enableable", body={"enable": ["inject"]})
    assert resolve(config, hdr("agent", X_Gateway_Enable="protocol")).stages.protocol is True


# =============================================================== cloud model names

def test_cloud_model_name_in_the_model_field_without_escalation_is_403(config, store):
    for name in ("cloud-a", "cloud-b", "cloud-z"):  # cloud-z is only in the top-level list
        fails(config, 403, "cloud_model_without_escalation", hdr("cloudy", TOKENS["cloud-secret"]), model=name, store=store)
        fails(config, 403, "cloud_model_without_escalation", hdr("agent"), model=name, store=store)


def test_cloud_model_name_is_fine_with_a_matching_granted_escalation(config, store):
    headers = hdr("cloudy", TOKENS["cloud-secret"], X_Gateway_Escalate="cloud-a")
    assert resolve(config, headers, model="cloud-a", store=store).escalation.model == "cloud-a"
    fails(config, 403, "cloud_model_without_escalation", headers, model="cloud-b", store=store)
    default = hdr("cloudy", TOKENS["cloud-secret"], X_Gateway_Escalate="default")
    assert resolve(config, default, model="cloud-a", store=store).escalation.model == "cloud-a"


def test_extra_cloud_catalogue_names_are_refused_too(config):
    fails(config, 403, "cloud_model_without_escalation", model="litellm-cloud-x", extra_cloud_models=["litellm-cloud-x"])
    assert resolve(config, model="local-main", extra_cloud_models=["litellm-cloud-x"])


# =============================================================== locks: sensitivity and taint

@pytest.mark.parametrize("client", ["mandant", "nobody"])
def test_locked_clients_never_escalate(config, store, client):
    err = fails(config, 403, "escalation_locked", hdr(client, TOKENS["cloud-secret"], X_Gateway_Escalate="default"), store=store)
    assert "lock" in err.message


@pytest.mark.parametrize("level", ["confidential", "restricted"])
def test_header_can_tighten_into_the_lock(config, store, level):
    fails(config, 403, "escalation_locked", hdr("cloudy", TOKENS["cloud-secret"], X_Gateway_Escalate="cloud-a", X_Gateway_Sensitivity=level), store=store)
    fails(config, 403, "escalation_locked", hdr("cloudy", TOKENS["cloud-secret"]), {"escalate": {"model": "cloud-a"}, "sensitivity": level}, store=store)


def test_tainted_sessions_never_escalate_or_fetch(config, store):
    fails(config, 403, "escalation_locked", hdr("cloudy", TOKENS["cloud-secret"], X_Gateway_Escalate="cloud-a"), store=store, tainted=True)
    res = resolve(config, hdr("fetcher", TOKENS["fetch-secret"]), store=store, tainted=True)
    assert res.external_fetch_allowed is False


def test_sensitivity_header_can_only_tighten(config):
    assert resolve(config, hdr("agent")).sensitivity == "intern"
    assert resolve(config, hdr("agent", X_Gateway_Sensitivity="confidential")).sensitivity == "confidential"
    assert resolve(config, hdr("agent", X_Gateway_Sensitivity="restricted")).sensitivity == "restricted"
    lowered = resolve(config, hdr("agent", X_Gateway_Sensitivity="public"))
    assert lowered.sensitivity == "intern"
    assert "sensitivity-lowering-ignored" in lowered.notes
    assert resolve(config, hdr("mandant", X_Gateway_Sensitivity="intern")).sensitivity == "confidential"


def test_sensitivity_takes_the_strictest_of_header_body_and_policy(config):
    assert resolve(config, hdr("agent", X_Gateway_Sensitivity="public"), {"sensitivity": "restricted"}).sensitivity == "restricted"
    assert resolve(config, hdr("agent", X_Gateway_Sensitivity="confidential"), {"sensitivity": "public"}).sensitivity == "confidential"


def test_tightened_sensitivity_removes_the_fetch_right(config, store):
    headers = hdr("fetcher", TOKENS["fetch-secret"], X_Gateway_Sensitivity="confidential")
    assert resolve(config, headers, store=store).external_fetch_allowed is False


@pytest.mark.parametrize("spelling", ["mandat", "Mandat", " MANDAT "])
def test_former_name_mandat_from_older_clients_means_confidential(config, store, spelling):
    assert resolve(config, hdr("agent", X_Gateway_Sensitivity=spelling)).sensitivity == "confidential"
    assert resolve(config, hdr("agent"), {"sensitivity": spelling}).sensitivity == "confidential"
    fails(config, 403, "escalation_locked", hdr("cloudy", TOKENS["cloud-secret"], X_Gateway_Escalate="cloud-a", X_Gateway_Sensitivity=spelling), store=store)
    assert resolve(config, hdr("fetcher", TOKENS["fetch-secret"], X_Gateway_Sensitivity=spelling), store=store).external_fetch_allowed is False


def test_confidential_client_never_gets_fetch_or_cloud_rights(config, store):
    res = resolve(config, hdr("mandant", TOKENS["fetch-secret"]), store=store)
    assert res.external_fetch_allowed is False and res.escalation is None


# =============================================================== request id and client id

def test_request_id_is_taken_over_or_created():
    assert extract_request_id({"X-Request-Id": "abc-123"}) == ("abc-123", False)
    created, replaced = extract_request_id({})
    assert len(created) == 32 and replaced is False
    swapped, replaced = extract_request_id({"X-Request-Id": "bad id\twith spaces"})
    assert replaced is True and swapped != "bad id\twith spaces"
    assert extract_request_id({"X-Request-Id": "x" * 129})[1] is True


def test_malformed_client_ids_get_the_strictest_policy(config):
    for value in ("AGENT", "agent; drop", "", "../agent", "a" * 80):
        res = resolve(config, {"X-Inference-Client-Id": value})
        assert res.client_id is None and res.known_client is False
        assert res.sensitivity == "restricted"


# =============================================================== errors carry a request id

def test_error_body_shape_and_request_id(config):
    with pytest.raises(OptOutError) as info:
        resolve_request(config, headers={"X-Request-Id": "req-1", "X-Gateway-Disable": "nope"})
    err = info.value
    assert err.status == 400
    body = err.body()
    assert body["error"]["type"] == "gateway_invalid_option"
    assert body["error"]["code"] == "unknown_value"
    assert body["error"]["request_id"] == "req-1"
    assert body["error"]["retryable"] is False
    assert body["error"]["message"].startswith("gateway: ")
    assert err.headers() == {"X-Request-Id": "req-1"}


def test_forbidden_errors_have_their_own_type(config):
    err = fails(config, 403, headers={"X-Gateway-Escalate": "default"})
    assert err.body()["error"]["type"] == "gateway_forbidden"


def test_process_request_attaches_the_request_id_to_body_errors(config):
    with pytest.raises(OptOutError) as info:
        process_request(config, headers={"X-Request-Id": "req-2"}, body=b"not json")
    assert info.value.request_id == "req-2" and info.value.code == "invalid_json"


def test_errors_never_echo_tokens(config, store):
    secret = "super-secret-token-value-123456"
    err = fails(config, 403, headers=hdr("cloudy", secret, X_Gateway_Escalate="cloud-a"), store=store)
    assert secret not in json.dumps(err.body())


# =============================================================== feedback

def test_applied_header_matches_the_specified_example(config):
    # reproduce the example of DESIGN.md (d): route=pinned; protocol=on; inject=2 (skip-redundant=1); toolguard=armed
    res = resolve(config, hdr("agent", X_Gateway_Enable="protocol", X_Gateway_Disable="route"))
    assert applied_header(res, inject=InjectOutcome(blocks=2, skipped_redundant=1)) == (
        "route=pinned; protocol=on; inject=2 (skip-redundant=1); toolguard=armed"
    )


def test_applied_header_variants(config, store):
    agent = resolve(config, hdr("agent"))
    assert applied_header(agent) == "route=shadow; protocol=off; inject=on; toolguard=armed"
    assert applied_header(agent, inject=InjectOutcome(blocks=0)) == "route=shadow; protocol=off; inject=0; toolguard=armed"
    assert applied_header(agent, inject=InjectOutcome(blocks=3)) == "route=shadow; protocol=off; inject=3; toolguard=armed"
    quiet = resolve(config, hdr("quiet"))
    assert applied_header(quiet) == "route=pinned; protocol=off; inject=off; toolguard=off; jsonguard=off; heartbeat=off"
    assert applied_header(resolve(config, hdr("agent", X_Gateway_Bypass="all"))) == "bypass=all"
    assert applied_header(resolve(config, hdr("quiet", X_Gateway_Bypass="all"))) == "bypass=all; heartbeat=off"
    esc = resolve(config, hdr("cloudy", TOKENS["cloud-secret"], X_Gateway_Escalate="default"), store=store)
    assert applied_header(esc).endswith("; escalate=cloud-a")


def test_response_headers(config):
    res = resolve(config, hdr("agent", X_Request_Id="r-42"))
    headers = response_headers(res, model="local-backend-gpu-b-high", inject=InjectOutcome(2, 1))
    assert headers["X-Request-Id"] == "r-42"
    assert headers["X-Gateway-Model"] == "local-backend-gpu-b-high"
    assert headers["X-Gateway-Applied"].startswith("route=shadow; protocol=off; inject=2 (skip-redundant=1)")
    assert "X-Gateway-Model" not in response_headers(res)
    assert "X-Gateway-Model" not in response_headers(res, model="bad name\r\nX: y")


def test_annotation_has_the_specified_shape():
    note = Annotation(attempts=1, escalated=False, toolguard=ToolguardStats(repairs=1, retries=0))
    assert json.dumps(note.as_dict(), separators=(",", ":")) == '{"toolguard":{"repairs":1,"retries":0},"attempts":1,"escalated":false}'
    assert Annotation().as_dict() == {"attempts": 1, "escalated": False}
    with pytest.raises(ValueError):
        Annotation(attempts=0)
    with pytest.raises(ValueError):
        Annotation(toolguard=ToolguardStats(repairs=-1))


def test_build_annotation_follows_the_resolution(config, store):
    agent = resolve(config, hdr("agent"))
    note = build_annotation(agent, attempts=2, repairs=1, retries=1)
    assert note.as_dict() == {"toolguard": {"repairs": 1, "retries": 1}, "attempts": 2, "escalated": False}
    assert "toolguard" not in build_annotation(resolve(config, hdr("quiet"))).as_dict()
    assert build_annotation(resolve(config, hdr("agent", X_Gateway_Bypass="all"))) is None
    esc = resolve(config, hdr("cloudy", TOKENS["cloud-secret"], X_Gateway_Escalate="default"), store=store)
    assert build_annotation(esc).escalated is True


def test_insert_gateway_field_next_to_usage():
    upstream = b'{"id":"c1","object":"chat.completion","choices":[],"usage":{"prompt_tokens":3,"completion_tokens":4}}'
    note = Annotation(toolguard=ToolguardStats(1, 0))
    out = insert_gateway_field(upstream, note)
    assert out == upstream[:-1] + b',"gateway":{"toolguard":{"repairs":1,"retries":0},"attempts":1,"escalated":false}}'
    parsed = json.loads(out)
    assert parsed["usage"] == {"prompt_tokens": 3, "completion_tokens": 4}
    assert parsed["gateway"]["attempts"] == 1


def test_insert_gateway_field_keeps_formatting_and_unicode():
    upstream = '{\n  "choices": [{"message": {"content": "Grüße ✓"}}],\n  "usage": {}\n}\n'.encode()
    out = insert_gateway_field(upstream, Annotation())
    expected = '{\n  "choices": [{"message": {"content": "Grüße ✓"}}],\n  "usage": {},"gateway":{"attempts":1,"escalated":false}\n}\n'
    assert out == expected.encode()
    assert json.loads(out)["choices"][0]["message"]["content"] == "Grüße ✓"


def test_insert_gateway_field_replaces_an_existing_member():
    out = insert_gateway_field(b'{"gateway":{"x":1},"usage":{}}', Annotation())
    assert json.loads(out) == {"usage": {}, "gateway": {"attempts": 1, "escalated": False}}
    assert insert_gateway_field(b"{}", Annotation()) == b'{"gateway":{"attempts":1,"escalated":false}}'


@pytest.mark.parametrize("payload", [b"[]", b"[DONE]", b"not json", b""])
def test_insert_gateway_field_needs_a_json_object(payload):
    with pytest.raises(ValueError):
        insert_gateway_field(payload, Annotation())


def test_strip_protocol_headers():
    headers = [("X-Gateway-Bypass", "all"), ("x-gateway-session", "s"), ("X-Request-Id", "r"), ("Content-Type", "application/json")]
    assert strip_protocol_headers(headers) == [("X-Request-Id", "r"), ("Content-Type", "application/json")]


def test_log_fields_hold_no_content(config, store):
    res = resolve(config, hdr("cloudy", TOKENS["cloud-secret"], X_Gateway_Escalate="default", X_Gateway_Session="private-session-id"), store=store)
    text = json.dumps(res.log_fields())
    assert "private-session-id" not in text
    assert TOKENS["cloud-secret"] not in text
    assert res.log_fields()["escalate"] == "cloud-a"


# =============================================================== parsing helpers directly

def test_parse_header_layer_accepts_pairs_and_mappings():
    assert parse_header_layer([("X-Gateway-Disable", "route")]).disable == ("route",)
    assert parse_header_layer({"x-gateway-disable": "route, inject"}).disable == ("route", "inject")
    assert parse_header_layer({}).bypass is False


def test_parse_body_layer_full_example():
    layer = parse_body_layer(
        {"bypass": "all", "disable": ["inject", "route"], "enable": ["protocol"], "session": "flow-4711", "sensitivity": "confidential",
         "escalate": {"model": "default", "unmaskable": "reject"}}
    )
    assert layer.bypass and layer.disable == ("inject", "route") and layer.enable == ("protocol",)
    assert layer.session == "flow-4711" and layer.sensitivity == "confidential"
    assert (layer.escalate_model, layer.unmaskable) == ("default", "reject")


def test_session_may_have_exactly_128_characters(config):
    assert len(resolve(config, {"X-Gateway-Session": "s" * 128}).session) == 128
    assert resolve(config, {}, {"session": "Sitzung für Wörter ✓"}).session == "Sitzung für Wörter ✓"


# =============================================================== client tokens (auth.py)

def test_bearer_token_parsing():
    assert bearer_token("Bearer abc") == "abc"
    assert bearer_token("bearer   abc  ") == "abc"
    assert bearer_token("Basic abc") is None
    assert bearer_token("Bearer") is None
    assert bearer_token("Bearer a b") is None
    assert bearer_token(None) is None
    assert bearer_token("Bearer " + "x" * 513) is None


def test_token_store_verifies_in_the_normal_case(store):
    assert store.verify("cloud-secret", TOKENS["cloud-secret"])
    assert not store.verify("cloud-secret", TOKENS["cloud-secret"] + "x")
    assert not store.verify("cloud-secret", TOKENS["cloud-secret"][:-1])
    assert not store.verify("cloud-secret", "")
    assert not store.verify("cloud-secret", None)
    assert not store.verify(None, TOKENS["cloud-secret"])
    assert not store.verify("missing", TOKENS["cloud-secret"])


def test_token_store_fails_closed_for_unusable_files(secrets_dir, store):
    loose = secrets_dir / "loose"
    loose.write_text("l" * 32, encoding="utf-8")
    loose.chmod(0o644)
    assert not store.verify("loose", "l" * 32)
    assert "group or others" in store.problem("loose")

    short = secrets_dir / "short"
    short.write_text("x" * (MIN_TOKEN_LENGTH - 1), encoding="utf-8")
    short.chmod(0o600)
    assert not store.verify("short", "x" * (MIN_TOKEN_LENGTH - 1))

    empty = secrets_dir / "empty"
    empty.write_text("\n", encoding="utf-8")
    empty.chmod(0o600)
    assert not store.verify("empty", "")
    assert store.problem("empty") is not None

    huge = secrets_dir / "huge"
    huge.write_text("h" * 10_000, encoding="utf-8")
    huge.chmod(0o600)
    assert not store.verify("huge", "h" * 10_000)

    (secrets_dir / "adir").mkdir()
    assert not store.verify("adir", "anything-at-all-123456")
    assert not store.verify("../secrets/cloud-secret", TOKENS["cloud-secret"])
    assert not store.verify("a/b", TOKENS["cloud-secret"])


def test_token_store_picks_up_a_rotated_secret(secrets_dir, store):
    assert store.verify("cloud-secret", TOKENS["cloud-secret"])
    path = secrets_dir / "cloud-secret"
    path.write_text("rotated-token-0123456789ab\n", encoding="utf-8")
    path.chmod(0o600)
    os.utime(path, ns=(1, 2))  # different mtime even on coarse file systems
    assert not store.verify("cloud-secret", TOKENS["cloud-secret"])
    assert store.verify("cloud-secret", "rotated-token-0123456789ab")
    path.chmod(0o666)
    assert not store.verify("cloud-secret", "rotated-token-0123456789ab")


def test_token_store_audit(config, secrets_dir, store):
    assert store.audit(config) == []
    (secrets_dir / "abl-secret").unlink()
    (secrets_dir / "fetch-secret").chmod(0o640)
    problems = store.audit(config)
    assert len(problems) == 2
    assert any(p.startswith("abl-secret:") for p in problems)
    assert any(p.startswith("fetch-secret:") and "group or others" in p for p in problems)
    assert store.audit(["cloud-secret", "nothing"]) == ["nothing: secret file not found or not readable"]


def test_token_store_repr_hides_secrets(store):
    store.verify("cloud-secret", TOKENS["cloud-secret"])
    assert TOKENS["cloud-secret"] not in repr(store)
    assert stat.S_IMODE(os.stat(store._dir / "cloud-secret").st_mode) == 0o600


def test_non_matching_token_is_no_error_without_rights(config, store):
    """Clients today send the LiteLLM key in Authorization. That must not break plain requests."""
    res = resolve(config, hdr("agent", "litellm-key-0123456789abcdef"), store=store)
    assert res.authenticated is False and res.stages.inject is True


# =============================================================== policy additions

def test_policy_catalogue_validation():
    def parse(**top):
        return parse_policy_text(yaml.safe_dump({"version": 1, **top}))

    assert parse().abliterated_models == ("abl-model",)
    assert parse(abliterated_models=[]).abliterated_models == ()
    with pytest.raises(PolicyError, match="both cloud and abliterated"):
        parse(cloud_models=["m1"], abliterated_models=["m1"])
    with pytest.raises(PolicyError, match="duplicates"):
        parse(cloud_models=["m1", "m1"])
    with pytest.raises(PolicyError, match="pass-through"):
        parse(cloud_models=["raw-x"])
    with pytest.raises(PolicyError):
        parse(cloud_models=["not a name"])


def test_cloud_names_are_collected_from_all_clients(config):
    assert config.cloud_model_names() == {"cloud-a", "cloud-b", "cloud-z"}
    assert config.is_cloud_model("cloud-b") and not config.is_cloud_model("local-main")
    assert config.is_abliterated_model("abl-model") and not config.is_abliterated_model(None)


def test_example_policy_still_validates(example_policy_path):
    from gateway.config import load_policy_file

    assert load_policy_file(example_policy_path).abliterated_models == ("abl-model",)
