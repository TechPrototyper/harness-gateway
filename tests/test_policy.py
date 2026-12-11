from __future__ import annotations

import copy

import pytest
import yaml
from pydantic import ValidationError

from gateway.config import load_policy_file, parse_policy_text
from gateway.policy import (
    DEFAULT_UNMASKABLE,
    RESTRICTIVE_POLICY,
    STAGE_NAMES,
    ClientPolicy,
    PolicyConfig,
    PolicyError,
    sensitivity_rank,
    tighten,
)


def doc(**client) -> str:
    return yaml.safe_dump({"version": 1, "clients": {"c1": client}})


# ----------------------------------------------------------------- loading and validation


def test_example_policy_validates(example_policy_path):
    config = load_policy_file(example_policy_path)
    assert config.version == 1
    assert {"hermes-gateway", "dms-ocr", "transcripts", "eval-harness"} <= set(config.clients)


def test_example_policy_grants_no_cloud_anywhere(example_policy_path):
    config = load_policy_file(example_policy_path)
    for name, policy in config.clients.items():
        assert policy.cloud.mode == "never", name
        assert not policy.cloud_permitted(), name


def test_example_confidential_clients_never_fetch_externally(example_policy_path):
    config = load_policy_file(example_policy_path)
    for name, policy in config.clients.items():
        if sensitivity_rank(policy.sensitivity) >= sensitivity_rank("confidential"):
            assert not policy.external_fetch_permitted(), name
            assert "extern-gecacht" not in policy.inject.sources, name


def test_empty_file_is_an_error():
    with pytest.raises(PolicyError, match="mapping"):
        parse_policy_text("")


def test_invalid_yaml_is_an_error():
    with pytest.raises(PolicyError, match="invalid YAML"):
        parse_policy_text("version: 1\nclients: [unclosed")


def test_missing_version_is_an_error():
    with pytest.raises(PolicyError, match="version"):
        parse_policy_text("clients: {}")


def test_duplicate_keys_are_an_error():
    text = "version: 1\nclients:\n  a: {sensitivity: intern}\n  a: {sensitivity: public}\n"
    with pytest.raises(PolicyError, match="duplicate key 'a'"):
        parse_policy_text(text)


def test_missing_file_is_a_policy_error(tmp_path):
    with pytest.raises(PolicyError, match="cannot read"):
        load_policy_file(tmp_path / "nope.yaml")


@pytest.mark.parametrize(
    "mutate",
    [
        lambda d: d.update(max_tokens=1),
        lambda d: d["clients"]["hermes-gateway"].update(read_timeout=5),
        lambda d: d["clients"]["hermes-gateway"].update(max_tokens=65536),
        lambda d: d["clients"]["hermes-gateway"]["stages"].update(turbo=True),
        lambda d: d["clients"]["hermes-gateway"]["inject"].update(budget=1),
        lambda d: d["clients"]["hermes-gateway"]["cloud"].update(timeout=1),
        lambda d: d["clients"]["hermes-gateway"]["taint"].update(extra=[]),
        lambda d: d["clients"]["hermes-gateway"].update(cloud_mode="never"),
    ],
)
def test_unknown_keys_are_errors_at_every_level(example_policy_path, mutate):
    raw = yaml.safe_load(example_policy_path.read_text(encoding="utf-8"))
    mutate(raw)
    with pytest.raises(PolicyError, match="unknown key"):
        parse_policy_text(yaml.safe_dump(raw))


@pytest.mark.parametrize(
    "client",
    [
        {"sensitivity": "secret"},
        {"stages": {"route": "fast"}},
        {"stages": {"inject": "yes please"}},
        {"stages": {"toolguard": "false"}},
        {"cloud": {"mode": "always"}},
        {"inject": {"sources": ["wikipedia"]}},
        {"inject": {"planner": "gpt"}},
        {"may_enable": ["restricted"]},
        {"may_enable": ["inject", "inject"]},
        {"token_secret": "has space"},
        {"token_secret": "../escape"},
    ],
)
def test_invalid_values_are_errors(client):
    with pytest.raises(PolicyError):
        parse_policy_text(doc(**client))


@pytest.mark.parametrize("client_id", ["Hermes", "", "-x", "a b", "x" * 80])
def test_invalid_client_ids_are_errors(client_id):
    text = yaml.safe_dump({"version": 1, "clients": {client_id: {}}})
    with pytest.raises(PolicyError):
        parse_policy_text(text)


# ----------------------------------------------------------------- restrictive defaults


def test_defaults_are_restrictive():
    p = ClientPolicy()
    assert p.sensitivity == "restricted"
    assert p.cloud.mode == "never" and not p.cloud.models and not p.cloud.allow_public
    assert p.external_fetch is False and p.abliterated_model is False
    assert p.token_secret is None
    assert p.stages.inject is False and p.stages.route == "pinned"
    assert not p.cloud_permitted() and not p.external_fetch_permitted()
    assert RESTRICTIVE_POLICY == p


def test_cloud_escalation_default_is_reject_not_allow():
    assert DEFAULT_UNMASKABLE == "reject"
    assert ClientPolicy().cloud.allow_public is False


def test_unknown_and_missing_clients_get_the_restrictive_policy(example_policy_path):
    config = load_policy_file(example_policy_path)
    assert config.policy_for("nobody") is RESTRICTIVE_POLICY
    assert config.policy_for(None) is RESTRICTIVE_POLICY
    assert config.policy_for("HERMES-GATEWAY") is RESTRICTIVE_POLICY  # lookup is exact
    assert config.unknown_client_policy is RESTRICTIVE_POLICY
    assert config.policy_for("hermes-gateway") is config.clients["hermes-gateway"]


def test_omitted_fields_fall_back_to_restrictive_values():
    config = parse_policy_text(doc(description="only a description"))
    p = config.clients["c1"]
    assert p == ClientPolicy(description="only a description")
    assert p.sensitivity == "restricted"


def test_policy_objects_are_immutable():
    p = ClientPolicy(sensitivity="intern")
    with pytest.raises(ValidationError):
        p.sensitivity = "public"
    with pytest.raises(ValidationError):
        p.cloud.mode = "on-request"
    with pytest.raises(ValidationError):
        RESTRICTIVE_POLICY.external_fetch = True


# ----------------------------------------------------------------- sensitivity


def test_sensitivity_order():
    assert [sensitivity_rank(s) for s in ("public", "intern", "confidential", "restricted")] == [0, 1, 2, 3]


@pytest.mark.parametrize(
    ("base", "requested", "expected"),
    [
        ("intern", None, "intern"),
        ("intern", "public", "intern"),  # cannot lower
        ("intern", "intern", "intern"),
        ("intern", "confidential", "confidential"),  # can tighten
        ("intern", "restricted", "restricted"),
        ("restricted", "public", "restricted"),
        ("confidential", "intern", "confidential"),
        ("public", "restricted", "restricted"),
    ],
)
def test_header_can_only_tighten_sensitivity(base, requested, expected):
    assert tighten(base, requested) == expected
    assert ClientPolicy(sensitivity=base).effective_sensitivity(requested) == expected


def test_tightening_to_confidential_revokes_escalation():
    p = ClientPolicy(
        sensitivity="intern", token_secret="t", cloud={"mode": "on-request", "models": ["cloud-default"]}
    )
    assert p.cloud_permitted()
    assert not p.cloud_permitted(requested_sensitivity="confidential")
    assert not p.cloud_permitted(requested_sensitivity="restricted")
    assert p.cloud_permitted(requested_sensitivity="public")  # lowering has no effect, still intern


# ----------------------------------------------------------------- rights need tokens and consistency


def test_cloud_on_request_needs_token_and_models():
    with pytest.raises(PolicyError, match="token_secret"):
        parse_policy_text(doc(sensitivity="intern", cloud={"mode": "on-request", "models": ["m"]}))
    with pytest.raises(PolicyError, match="non-empty cloud.models"):
        parse_policy_text(doc(sensitivity="intern", token_secret="t", cloud={"mode": "on-request"}))
    cfg = parse_policy_text(
        doc(sensitivity="intern", token_secret="t", cloud={"mode": "on-request", "models": ["m"]})
    )
    assert cfg.clients["c1"].cloud_permitted()


def test_cloud_models_without_on_request_is_an_error():
    with pytest.raises(PolicyError, match="only allowed with cloud.mode 'on-request'"):
        parse_policy_text(doc(sensitivity="intern", cloud={"mode": "never", "models": ["m"]}))


def test_allow_public_needs_on_request():
    with pytest.raises(PolicyError, match="allow_public requires"):
        parse_policy_text(doc(sensitivity="intern", cloud={"allow_public": True}))


@pytest.mark.parametrize("right", [{"external_fetch": True}, {"abliterated_model": True}])
def test_other_rights_need_token(right):
    with pytest.raises(PolicyError, match="token_secret"):
        parse_policy_text(doc(sensitivity="public", **right))
    cfg = parse_policy_text(doc(sensitivity="public", token_secret="tok", inject={"sources": ["lokal-offen"]}, **right))
    assert cfg.clients["c1"].token_secret == "tok"


def test_extern_gecacht_requires_external_fetch():
    with pytest.raises(PolicyError, match="requires external_fetch"):
        parse_policy_text(doc(sensitivity="public", inject={"sources": ["extern-gecacht"]}))


def test_licensed_sources_force_cloud_never():
    with pytest.raises(PolicyError, match="taints sessions"):
        parse_policy_text(
            doc(
                sensitivity="intern",
                token_secret="t",
                inject={"sources": ["lokal-lizenziert"]},
                cloud={"mode": "on-request", "models": ["m"]},
            )
        )


# ----------------------------------------------------------------- confidential clients: never external


@pytest.mark.parametrize("sensitivity", ["confidential", "restricted"])
def test_locked_clients_cannot_fetch_externally(sensitivity):
    with pytest.raises(PolicyError, match="must not trigger external fetches"):
        parse_policy_text(doc(sensitivity=sensitivity, token_secret="t", external_fetch=True))
    with pytest.raises(PolicyError, match="extern-gecacht"):
        parse_policy_text(
            doc(sensitivity=sensitivity, token_secret="t", external_fetch=True, inject={"sources": ["extern-gecacht"]})
        )


@pytest.mark.parametrize("sensitivity", ["public", "intern", "confidential", "restricted"])
def test_tainted_sessions_never_fetch_or_escalate(sensitivity):
    p = ClientPolicy.model_construct(
        sensitivity=sensitivity,
        external_fetch=True,
        cloud=ClientPolicy().cloud.model_copy(update={"mode": "on-request"}),
    )
    assert not p.external_fetch_permitted(tainted=True)
    assert not p.cloud_permitted(tainted=True)


def test_external_fetch_header_cannot_lower_below_confidential():
    p = ClientPolicy(sensitivity="confidential")
    assert not p.external_fetch_permitted(requested_sensitivity="public")
    q = ClientPolicy(sensitivity="public", token_secret="t", external_fetch=True)
    assert q.external_fetch_permitted()
    assert not q.external_fetch_permitted(requested_sensitivity="confidential")


# ----------------------------------------------------------------- stage vocabulary


def test_stage_vocabulary_matches_design():
    assert set(STAGE_NAMES) == {"inject", "protocol", "route", "toolguard", "jsonguard", "loopguard", "heartbeat"}


def test_policy_cannot_widen_rights_by_switching_stages_off():
    base = ClientPolicy(sensitivity="confidential")
    off = ClientPolicy(
        sensitivity="confidential",
        stages={"inject": False, "protocol": False, "toolguard": False, "jsonguard": False, "heartbeat": False},
    )
    for policy in (base, off):
        assert not policy.cloud_permitted() and not policy.external_fetch_permitted()


def test_policy_config_roundtrip_is_stable(example_policy_path):
    config = load_policy_file(example_policy_path)
    dumped = copy.deepcopy(config.model_dump(mode="json"))
    assert PolicyConfig.model_validate(dumped) == config


# ----------------------------------------------------------------- former name ``mandat`` of ``confidential``


def test_former_name_mandat_loads_as_confidential_with_the_same_lock():
    """The running policies and older clients still say ``mandat``: same class, same protection, new name."""
    config = parse_policy_text(doc(sensitivity="mandat"))
    policy = config.clients["c1"]
    assert policy.sensitivity == "confidential"
    assert not policy.cloud_permitted() and not policy.external_fetch_permitted()
    with pytest.raises(PolicyError, match="requires cloud.mode 'never'"):
        parse_policy_text(doc(sensitivity="mandat", token_secret="t", cloud={"mode": "on-request", "models": ["cloud-default"]}))
    with pytest.raises(PolicyError, match="must not trigger external fetches"):
        parse_policy_text(doc(sensitivity="mandat", token_secret="t", external_fetch=True))


def test_former_name_counts_like_the_new_one_everywhere():
    assert sensitivity_rank("mandat") == sensitivity_rank("confidential") == 2
    assert tighten("intern", "mandat") == "confidential"
    assert tighten("mandat", "public") == "confidential"
    assert ClientPolicy(sensitivity="intern").effective_sensitivity("mandat") == "confidential"
    forged = ClientPolicy.model_construct(sensitivity="mandat", external_fetch=True)
    assert not forged.external_fetch_permitted() and not forged.cloud_permitted()


def test_former_taint_field_name_is_accepted_but_not_together_with_the_new_one():
    policy = parse_policy_text(doc(taint={"mandat_tools": ["dms_*"]})).clients["c1"]
    assert policy.taint.confidential_tools == ("dms_*",)
    with pytest.raises(PolicyError, match="former name"):
        parse_policy_text(doc(taint={"mandat_tools": ["dms_*"], "confidential_tools": ["x"]}))


def test_unknown_sensitivity_names_stay_errors():
    with pytest.raises(PolicyError):
        parse_policy_text(doc(sensitivity="mandatory"))
