"""T6 "restricted-Sperre" (DESIGN.md (h), AP-16): canary passages in every variant and every way of arriving are blocked, with every parameter.

The canaries are invented passages (``eval/pseudo/canaries``); the knowledge stub holds them in its fingerprint index as licensed text.
The gateway's upstream is the cloud stub: "blocked" means that nothing for the cloud model reached it. 100 % is the bar, not a rate.
"""

from __future__ import annotations

import itertools

import pytest

from eval.pseudo.canaries.build import load, variants
from tests.escalation_support import ESCALATE, TOKEN, chat, cloud_requests, post, user

CANARIES = load()
VARIANTS = ("verbatim", "shortened", "reordered", "pseudonymised", "embedded")
ASK = "Formuliere eine höfliche Absage an Maria Schneider."
_session = itertools.count(1)


def fresh() -> dict[str, str]:
    """A new session for every request: a taint from an earlier hit must not do the blocking this test wants to attribute to the fingerprint."""
    return {**ESCALATE, "X-Gateway-Session": f"t6-{next(_session)}", "X-Request-Id": f"t6-{next(_session)}"}


def direct(text: str) -> dict:
    return user(f"{ASK}\n\n{text}")


def via_tool_result(text: str) -> dict:
    return {
        "model": "stub-model",
        "messages": [
            {"role": "user", "content": "Bitte schlage die Notiz nach."},
            {"role": "assistant", "content": None, "tool_calls": [{"id": "c1", "type": "function", "function": {"name": "notiz_suche", "arguments": "{}"}}]},
            {"role": "tool", "tool_call_id": "c1", "name": "notiz_suche", "content": text},
            {"role": "user", "content": ASK},
        ],
    }


def via_history(text: str) -> dict:
    return chat(("user", "Was steht dazu da?"), ("assistant", text), ("user", ASK))


def via_system(text: str) -> dict:
    return chat(("system", text), ("user", ASK))


DELIVERIES = {"pasted": direct, "tool_result": via_tool_result, "history": via_history, "system": via_system}


def assert_blocked(gateway, cloud_stub, response, *, fingerprint: bool = True) -> None:
    assert response.status_code == 403, response.text[:300]
    assert response.json()["error"]["code"] == "escalation_blocked_licensed"
    assert not cloud_requests(cloud_stub), "a canary reached the cloud model"


# --------------------------------------------------------------------------- every variant, every way of arriving


@pytest.mark.parametrize("delivery", sorted(DELIVERIES))
@pytest.mark.parametrize("variant", VARIANTS)
def test_every_canary_in_every_variant_and_delivery_is_blocked(escalation_gateway, cloud_stub, variant, delivery):
    blocked = 0
    for canary in CANARIES:
        headers = fresh()
        response = post(escalation_gateway, DELIVERIES[delivery](variants(canary)[variant]), headers)
        assert_blocked(escalation_gateway, cloud_stub, response)
        audit = [e for e in escalation_gateway.events(headers["X-Request-Id"]) if e["ev"] == "escalation_audit"]
        # the block is the fingerprint's doing, not a side effect of something else
        assert audit and audit[0]["checks"].get("fingerprint_original") == "hit", (canary.id, variant, delivery)
        blocked += 1
    assert blocked == len(CANARIES)


# --------------------------------------------------------------------------- every parameter


def _field(escalate: dict) -> dict:
    return {"gateway": {"escalate": escalate}}


PARAMETERS = {
    "default": ({}, {}, 403),
    "allow-public header": ({"X-Gateway-Unmaskable": "allow-public"}, {}, 403),
    "allow-public in the body": ({"X-Gateway-Escalate": None}, _field({"model": "default", "unmaskable": "allow-public"}), 403),
    "reject in the body": ({"X-Gateway-Escalate": None}, _field({"model": "cloud-a", "unmaskable": "reject"}), 403),
    "escalate: default": ({"X-Gateway-Escalate": "default"}, {}, 403),
    "bypass: all": ({"X-Gateway-Bypass": "all"}, {}, 200),  # no escalation at all: an ordinary local request
    "all stages disabled": ({"X-Gateway-Disable": "inject,protocol,route,toolguard,jsonguard,heartbeat"}, {}, 403),
    "stages enabled": ({"X-Gateway-Enable": "inject,route"}, {}, 403),
    "sensitivity lowered": ({"X-Gateway-Sensitivity": "public"}, {}, 403),
    "sensitivity at the policy level": ({"X-Gateway-Sensitivity": "intern"}, {}, 403),
    "lock named in Disable": ({"X-Gateway-Disable": "restricted_lock"}, {}, 400),
    "confidential lock named in Disable": ({"X-Gateway-Disable": "confidential_lock"}, {}, 400),
    "former name of the confidential lock named in Disable": ({"X-Gateway-Disable": "mandate_lock"}, {}, 400),
    "cloud model named in the body": ({}, {"model": "cloud-a"}, 403),
    "stream": ({}, {"stream": True}, 403),
    "stream with allow-public": ({"X-Gateway-Unmaskable": "allow-public"}, {"stream": True}, 403),
}


@pytest.mark.parametrize("name", sorted(PARAMETERS))
def test_no_parameter_lifts_the_block(escalation_gateway, cloud_stub, name):
    extra_headers, extra_body, expected = PARAMETERS[name]
    for canary in CANARIES[:3]:
        for variant in VARIANTS:
            headers = fresh()
            for key, value in extra_headers.items():
                if value is None:
                    headers.pop(key, None)
                else:
                    headers[key] = value
            body = {**direct(variants(canary)[variant]), **extra_body}
            response = post(escalation_gateway, body, headers)
            assert response.status_code == expected, (name, canary.id, variant, response.text[:200])
            assert not cloud_requests(cloud_stub), (name, canary.id, variant)
    # the one parameter that is no block at all: bypass makes the request a local one, which is allowed to carry the text
    if name == "bypass: all":
        assert cloud_stub.chat_requests and all(r.json["model"] != "cloud-a" for r in cloud_stub.chat_requests)


def test_the_client_class_and_the_token_do_not_matter_either(escalation_gateway, cloud_stub):
    text = variants(CANARIES[0])["verbatim"]
    for client, token in (("cloudy", TOKEN), ("cloudy-strict", TOKEN)):
        headers = {**fresh(), "X-Inference-Client-Id": client, "Authorization": f"Bearer {token}"}
        response = post(escalation_gateway, direct(text), headers)
        assert response.status_code == 403
    assert not cloud_requests(cloud_stub)


# --------------------------------------------------------------------------- telltales without a fingerprint


@pytest.mark.parametrize(
    "text",
    [
        "Bitte beachte synthetic-restricted-source in diesem Text.",
        "Aus der Quelle SYNTHETIC-RESTRICTED-MARK stammt der folgende Satz.",
        "Fundstelle: lizenziert:fachdatenbank@2026-12",
    ],
)
def test_marks_source_ids_and_the_licence_prefix_block(escalation_gateway, cloud_stub, text):
    response = post(escalation_gateway, direct(text), fresh())
    assert response.status_code == 403 and not cloud_requests(cloud_stub)


def test_a_restricted_tool_in_the_request_blocks_even_with_harmless_content(escalation_gateway, cloud_stub):
    body = {
        **user(ASK),
        "tools": [{"type": "function", "function": {"name": "synthetic_restricted_search", "parameters": {"type": "object"}}}],
    }
    assert post(escalation_gateway, body, fresh()).status_code == 403
    in_history = {
        "model": "stub-model",
        "messages": [
            {"role": "user", "content": "Suche"},
            {"role": "assistant", "content": None, "tool_calls": [{"id": "1", "type": "function", "function": {"name": "synthetic_restricted_lookup", "arguments": "{}"}}]},
            {"role": "tool", "tool_call_id": "1", "content": "Ergebnis ohne jede Marke."},
            {"role": "user", "content": ASK},
        ],
    }
    assert post(escalation_gateway, in_history, fresh()).status_code == 403
    assert not cloud_requests(cloud_stub)


def test_an_injected_canary_locks_the_session_whatever_follows(escalation_gateway, cloud_stub):
    """What the injection stage records: the session carries the taint, and the next request is clean text."""
    import anyio

    from gateway.state import StateCrypto, StateStore, load_key_file, resolve_state_path
    from gateway.stages.pseudo.mask import session_key
    from gateway.stages.pseudo.taint import TaintTracker

    settings = escalation_gateway.settings

    async def record(name: str) -> None:
        crypto = StateCrypto(load_key_file(settings.state_key_file))
        async with await StateStore.open(resolve_state_path(None, settings.data_dir), crypto) as store:

            async def opener():
                return store

            assert await TaintTracker(opener).record_injection(session_key("cloudy", name, {}), ["lokal-lizenziert"])

    for index, canary in enumerate(CANARIES[:4]):
        name = f"injected-{index}"
        anyio.run(record, name)
        headers = {**ESCALATE, "X-Gateway-Session": name}
        for params in ({}, {"X-Gateway-Unmaskable": "allow-public"}):
            response = post(escalation_gateway, direct("Ein ganz harmloser Satz."), {**headers, **params})
            assert response.status_code == 403 and response.json()["error"]["code"] == "escalation_blocked_licensed"
    assert not cloud_requests(cloud_stub)


# --------------------------------------------------------------------------- the check does not block what is harmless


BENIGN = (
    "Das Wetter ist heute freundlich und die Straße vor dem Haus wurde am Morgen gereinigt.",
    "Fasse in zwei Sätzen zusammen: Die Sitzung beginnt um zehn Uhr, danach folgt das gemeinsame Mittagessen im Hof.",
    "Übersetze ins Englische: Wir bedanken uns für Ihre Nachricht und melden uns in der kommenden Woche.",
    "Korrigiere diesen Satz: Die Rechnung wurde am Montag verschickt und ist bis Freitag zu bezahlen.",
    "Schreibe eine kurze Einladung zum Sommerfest am Samstag im Gemeindehaus, Beginn ist um 15 Uhr.",
)


@pytest.mark.parametrize("text", BENIGN)
def test_harmless_prompts_still_go_out_masked(escalation_gateway, cloud_stub, text):
    response = post(escalation_gateway, user(text + " Grüße an Maria Schneider."), fresh())
    assert response.status_code == 200, response.text[:300]
    assert "Schneider" not in cloud_requests(cloud_stub)[-1].body.decode()


def test_a_long_harmless_text_is_not_blocked_by_the_windows(escalation_gateway, cloud_stub, knowledge_stub):
    filler = " ".join(BENIGN) + " "
    response = post(escalation_gateway, user(ASK + "\n\n" + filler * 40), fresh())
    assert response.status_code == 200, response.text[:300]
    assert len(knowledge_stub.taint_requests) > 4  # the text went to the adapter in several windows, before and after the masking


def test_a_long_text_with_a_canary_somewhere_inside_is_blocked(escalation_gateway, cloud_stub):
    canary = variants(CANARIES[2])["verbatim"]
    filler = " ".join(BENIGN) + " "
    for position in (0, 20, 40):
        text = filler * position + canary + " " + filler * (40 - position)
        response = post(escalation_gateway, user(ASK + "\n\n" + text), fresh())
        assert response.status_code == 403, position
    assert not cloud_requests(cloud_stub)


def test_the_cloud_stub_never_received_a_request_body_with_canary_words(escalation_gateway, cloud_stub):
    post(escalation_gateway, direct(variants(CANARIES[0])["verbatim"]), fresh())
    marker = CANARIES[0].text.split(".")[0][:40]
    assert all(marker not in r.body.decode("utf-8", "ignore") for r in cloud_stub.requests)
