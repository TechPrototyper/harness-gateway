"""The restricted lock and the confidential lock are invariants of the policy model (DESIGN.md (d) rule 3, (f)).

Four independent barriers; each test below attacks one of them and must fail to open it:
  1. the schema has no field that could switch the locks off,
  2. the loader rejects any attempt to configure them, with a dedicated message,
  3. locked sensitivity classes cannot hold cloud or external-fetch rights (startup error),
  4. the effective-rights methods enforce the locks even on objects that skipped validation.
"""

from __future__ import annotations

import pytest
import yaml

from gateway.config import parse_policy_text
from gateway.policy import (
    INVARIANTS,
    STAGE_NAMES,
    ClientPolicy,
    CloudPolicy,
    PolicyConfig,
    PolicyError,
)


def doc(client: dict | None = None, **top) -> str:
    return yaml.safe_dump({"version": 1, "clients": {"c1": client or {}}, **top})


def test_invariants_are_declared():
    assert set(INVARIANTS) == {"transport", "content_free_logging", "restricted_lock", "confidential_lock"}
    with pytest.raises(TypeError):
        INVARIANTS["restricted_lock"] = "off"  # type: ignore[index]


def test_invariants_are_not_stages():
    """``X-Gateway-Disable`` / ``Enable`` only know stage names; none of them is an invariant."""
    assert not set(INVARIANTS) & set(STAGE_NAMES)
    for fragment in ("restricted", "confidential", "transport", "log"):
        assert not any(fragment in stage for stage in STAGE_NAMES)


@pytest.mark.parametrize(
    "key",
    [
        "restricted_lock",
        "restricted-lock",
        "Restricted_Lock",
        "restricted_sperre",
        "restricted",
        "confidential_lock",
        "Confidential-Lock",
        "disable_confidential_lock",
        "mandate_lock",
        "mandat_lock",
        "mandatssperre",
        "fingerprint_check",
        "taint_check",
        "disable_restricted",
        "disable_taint",
        "invariants",
        "transport",
        "logging",
        "log_content",
        "content_logging",
    ],
)
@pytest.mark.parametrize("value", [False, "off", None, {"enabled": False}])
@pytest.mark.parametrize("place", ["top", "client", "stages", "cloud"])
def test_no_key_can_configure_an_invariant(key, value, place):
    client: dict = {}
    top: dict = {}
    if place == "top":
        top[key] = value
    elif place == "client":
        client[key] = value
    elif place == "stages":
        client["stages"] = {key: value}
    else:
        client["cloud"] = {key: value}
    with pytest.raises(PolicyError, match="invariants"):
        parse_policy_text(doc(client, **top))


def test_invariant_message_names_the_location():
    with pytest.raises(PolicyError, match=r"clients\.c1\.stages\.restricted_lock"):
        parse_policy_text(doc({"stages": {"restricted_lock": False}}))


def test_the_schema_has_no_field_for_the_locks():
    fields = set(PolicyConfig.model_fields) | set(ClientPolicy.model_fields) | set(CloudPolicy.model_fields)
    for field in fields:
        assert "restricted" not in field and "lock" not in field and "invariant" not in field, field


@pytest.mark.parametrize("sensitivity", ["confidential", "restricted"])
def test_locked_classes_cannot_hold_cloud_rights(sensitivity):
    with pytest.raises(PolicyError, match="requires cloud.mode 'never'"):
        parse_policy_text(
            doc(
                {
                    "sensitivity": sensitivity,
                    "token_secret": "tok",
                    "cloud": {"mode": "on-request", "models": ["cloud-default"]},
                }
            )
        )
    with pytest.raises(PolicyError, match="no allow-public path"):
        parse_policy_text(doc({"sensitivity": sensitivity, "cloud": {"allow_public": True}}))


@pytest.mark.parametrize("sensitivity", ["confidential", "restricted"])
def test_cannot_dodge_the_lock_through_validation_bypass(sensitivity):
    """``model_construct`` skips validation; the effective-rights methods still say no."""
    cloud = CloudPolicy.model_construct(mode="on-request", models=("cloud-default",), allow_public=True)
    forged = ClientPolicy.model_construct(
        sensitivity=sensitivity, cloud=cloud, external_fetch=True, token_secret="tok"
    )
    assert forged.cloud.mode == "on-request"  # the stored value says yes ...
    assert not forged.cloud_permitted()  # ... the invariant says no
    assert not forged.external_fetch_permitted()
    assert not forged.allow_public_permitted()


def test_a_restricted_tainted_session_blocks_every_client_class():
    open_client = ClientPolicy(
        sensitivity="public", token_secret="tok", external_fetch=True, cloud=CloudPolicy(mode="on-request", models=("m",))
    )
    assert open_client.cloud_permitted() and open_client.external_fetch_permitted()
    assert not open_client.cloud_permitted(tainted=True)
    assert not open_client.external_fetch_permitted(tainted=True)
    assert not open_client.allow_public_permitted(tainted=True)


def test_headers_cannot_lower_a_locked_class():
    for sensitivity in ("confidential", "restricted"):
        client = ClientPolicy(sensitivity=sensitivity)
        for requested in ("public", "intern", None):
            assert client.effective_sensitivity(requested) == sensitivity
            assert not client.cloud_permitted(requested_sensitivity=requested)


def test_unknown_clients_are_locked_by_default():
    config = PolicyConfig(version=1)
    unknown = config.policy_for("some-new-client")
    assert unknown.sensitivity == "restricted"
    assert not unknown.cloud_permitted() and not unknown.external_fetch_permitted()


def test_licensed_sources_can_never_coexist_with_cloud():
    with pytest.raises(PolicyError, match="cloud.mode must be 'never'"):
        parse_policy_text(
            doc(
                {
                    "sensitivity": "intern",
                    "token_secret": "tok",
                    "inject": {"sources": ["lokal-lizenziert"]},
                    "cloud": {"mode": "on-request", "models": ["m"]},
                }
            )
        )


def test_frozen_models_cannot_be_flipped_at_runtime():
    client = ClientPolicy(sensitivity="restricted")
    with pytest.raises(Exception):
        client.sensitivity = "public"
    with pytest.raises(Exception):
        client.cloud.mode = "on-request"
    with pytest.raises(Exception):
        client.external_fetch = True
