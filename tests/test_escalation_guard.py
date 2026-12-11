"""The escalation guard end to end (AP-16, DESIGN.md (f) "Ablauf"), always against the cloud stub.

The gateway's upstream *is* the cloud stub, so "what the cloud received" is "what reached the upstream for the cloud model".
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from tests.escalation_support import (
    ENTITY_PATTERNS,
    ESCALATE,
    OTHER_TOKEN,
    PRIVATE_ORG,
    PUBLIC_ORG,
    TOKEN,
    armed_gateway,
    chat,
    cloud_requests,
    post,
    user,
)
from tests.pseudo_support import RegexPii

PROP = "Formuliere eine höfliche Absage an Maria Schneider wegen der Verspätung."


def audit_lines(gateway, rid: str) -> list[dict]:
    assert gateway.wait_for_event(rid, "escalation_audit")
    return [e for e in gateway.events(rid) if e["ev"] == "escalation_audit"]


def refused(response, status: int, code: str, cloud_stub) -> dict:
    assert response.status_code == status, response.text
    error = response.json()["error"]
    assert error["code"] == code and error["request_id"] == response.headers["x-request-id"]
    assert not cloud_requests(cloud_stub), "something reached the cloud model"
    return error


# --------------------------------------------------------------------------- granted: the whole path


def test_a_prop_request_is_masked_checked_twice_and_sent(escalation_gateway, cloud_stub, knowledge_stub, judge_stub):
    rid = "guard-ok"
    response = post(escalation_gateway, user(PROP + " Mail: anna.berg@kanzlei-berg.de"), {**ESCALATE, "X-Request-Id": rid})
    assert response.status_code == 200, response.text
    assert "Maria Schneider" in response.json()["choices"][0]["message"]["content"]  # translated back for the client
    (sent,) = cloud_requests(cloud_stub)
    wire = sent.body.decode()
    assert "Schneider" not in wire and "anna.berg" not in wire  # masked on the way out
    # the fingerprint check ran before and after the masking, on the text that would leave each time
    assert knowledge_stub.taint_stages == ["original", "masked"]
    assert len(judge_stub.requests) == 1  # no rule hit, so the judge decided
    (audit,) = audit_lines(escalation_gateway, rid)
    assert audit["decision"] == "granted" and audit["reason"] == "masked" and audit["client"] == "cloudy" and audit["target"] == "cloud-a"
    assert audit["replaced"] == {"EMAIL": 1, "PERSON": 1}
    assert audit["checks"]["fingerprint_original"] == audit["checks"]["fingerprint_masked"] == "clean"
    assert audit["checks"]["carrying"] == "no" and audit["judged"] is True


def test_the_audit_line_and_every_log_line_carry_no_content(escalation_gateway, cloud_stub):
    rid = "guard-log"
    secret_text = "Formuliere eine Absage an Maria Schneider, IBAN DE89370400440532013000."
    post(escalation_gateway, user(secret_text), {**ESCALATE, "X-Request-Id": rid, "X-Gateway-Session": "very-private-session"})
    log = Path(escalation_gateway.gw.log.path).read_text(encoding="utf-8")
    for fragment in ("Schneider", "DE89370400440532013000", "Absage", TOKEN, "very-private-session", "licensed-stub"):
        assert fragment not in log
    (audit,) = audit_lines(escalation_gateway, rid)
    assert set(audit) >= {"ts", "rid", "ev", "decision", "reason", "client", "target", "checks", "replaced", "unmaskable"}


# --------------------------------------------------------------------------- step 1: the right, step 0 of the order


def test_a_confidential_client_never_reaches_the_path_even_with_the_valid_token_of_another_client(escalation_gateway, cloud_stub, knowledge_stub, judge_stub):
    for headers in (
        {"X-Inference-Client-Id": "mandant", "Authorization": f"Bearer {TOKEN}", "X-Gateway-Escalate": "cloud-a"},
        {"X-Inference-Client-Id": "mandant", "Authorization": f"Bearer {OTHER_TOKEN}", "X-Gateway-Escalate": "cloud-a"},
        {"X-Inference-Client-Id": "restrictedclient", "Authorization": f"Bearer {TOKEN}", "X-Gateway-Escalate": "cloud-a"},
        {"X-Inference-Client-Id": "plain", "Authorization": f"Bearer {TOKEN}", "X-Gateway-Escalate": "cloud-a"},
        {**ESCALATE, "X-Gateway-Sensitivity": "confidential"},
        {**ESCALATE, "X-Gateway-Sensitivity": "restricted"},
    ):
        response = post(escalation_gateway, user(PROP), headers)
        assert response.status_code == 403, headers
    assert not cloud_requests(cloud_stub)
    assert knowledge_stub.taint_requests == [] and judge_stub.requests == []  # the guard was never entered


def test_the_guard_checks_the_right_again_on_its_own(escalation_gateway, cloud_stub):
    """Second lock: even a resolution that process_request would not have produced is refused by the guard."""
    import dataclasses

    from gateway.optout import Escalation, Resolution
    from gateway.stages.pseudo.escalate import EscalationRefused

    async def attempt(**changes):
        gw = escalation_gateway.gw
        policy = gw.policy.policy_for("mandant")
        resolution = Resolution(
            request_id="r", client_id="mandant", known_client=True, policy=policy, authenticated=True, bypass=False,
            stages=None, session=None, sensitivity="confidential", escalation=Escalation("cloud-a"), external_fetch_allowed=False,
            abliterated_allowed=False, raw_model=False,
        )
        resolution = dataclasses.replace(resolution, **changes)
        with pytest.raises(EscalationRefused) as info:
            await gw.escalation.run(json.dumps(user(PROP)).encode(), resolution, request_id="r")
        return info.value

    import anyio

    error = anyio.run(attempt)
    assert error.status == 403 and error.code == "escalation_not_permitted"


# --------------------------------------------------------------------------- the carrying-entity test


@pytest.mark.parametrize(
    "text",
    [
        f"Wie ist die wirtschaftliche Lage der {PRIVATE_ORG}?",
        f"Ist die {PRIVATE_ORG} seriös?",
        f"Schreibe ein kurzes Gutachten zur Bonität der {PRIVATE_ORG}.",
        "Wer ist Maria Schneider?",
        f"Formuliere eine Mail an Maria Schneider. Und sag mir: Wie ist die wirtschaftliche Lage der {PRIVATE_ORG}?",
    ],
)
def test_a_carrying_task_is_refused_with_types_and_not_names(escalation_gateway, cloud_stub, judge_stub, text):
    response = post(escalation_gateway, user(text), ESCALATE)
    error = refused(response, 422, "escalation_rejected_unmaskable", cloud_stub)
    assert "Schneider" not in response.text and "Alpha" not in response.text
    assert "local model" in error["message"] and ("ORG" in error["message"] or "PERSON" in error["message"])
    assert judge_stub.requests == []  # the rules settled it, the judge was not asked


@pytest.mark.parametrize(
    ("marker", "reason"),
    [("JUDGE:carrying", "judge:carrying"), ("JUDGE:uncertain", "judge:uncertain"), ("JUDGE:identify", "judge:identifying"), ("JUDGE:garbage", "judge:carrying")],
)
def test_the_judge_can_refuse_what_the_rules_let_pass(escalation_gateway, cloud_stub, marker, reason):
    rid = f"judge-{marker[6:]}"
    response = post(escalation_gateway, user(f"{PROP} {marker}"), {**ESCALATE, "X-Request-Id": rid})
    refused(response, 422, "escalation_rejected_unmaskable", cloud_stub)
    (audit,) = audit_lines(escalation_gateway, rid)
    assert audit["decision"] == "rejected" and audit["reason"] == f"carrying:{reason}" and audit["judged"] is True


def test_a_judge_that_cannot_answer_means_refusal_not_passage(escalation_gateway, cloud_stub, tmp_path, knowledge_stub, judge_stub, make_gateway):
    refused(post(escalation_gateway, user(f"{PROP} JUDGE:down"), ESCALATE), 503, "escalation_check_unavailable", cloud_stub)
    refused(post(escalation_gateway, user(f"{PROP} JUDGE:rst"), ESCALATE), 503, "escalation_check_unavailable", cloud_stub)
    # no judge configured at all: refused as well, but a text without entities does not need one
    bare = armed_gateway(make_gateway, cloud_stub, knowledge_stub, judge_stub, tmp_path / "bare", essential_url=None)
    refused(post(bare, user(PROP), ESCALATE), 503, "escalation_check_unavailable", cloud_stub)
    assert post(bare, user("Fasse den folgenden Satz zusammen: Das Wetter ist schön."), ESCALATE).status_code == 200


def test_a_name_the_detector_missed_is_never_sent(make_gateway, cloud_stub, knowledge_stub, judge_stub, tmp_path):
    gateway = armed_gateway(make_gateway, cloud_stub, knowledge_stub, judge_stub, tmp_path, pii=RegexPii({"EMAIL": ENTITY_PATTERNS["EMAIL"]}))
    response = post(gateway, user("Formuliere eine Absage an Frau Meier und die Muster AG."), ESCALATE)
    error = refused(response, 422, "escalation_masking_incomplete", cloud_stub)
    assert "Meier" not in response.text and "PERSON" in error["message"] and "ORG" in error["message"]


# --------------------------------------------------------------------------- allow-public


def test_allow_public_lets_a_public_organisation_through_in_clear_and_masks_the_rest(escalation_gateway, cloud_stub):
    text = f"Wie ist die wirtschaftliche Lage der {PUBLIC_ORG}? Das fragt Maria Schneider."
    response = post(escalation_gateway, user(text), {**ESCALATE, "X-Gateway-Unmaskable": "allow-public", "X-Request-Id": "pub-1"})
    assert response.status_code == 200, response.text
    (sent,) = cloud_requests(cloud_stub)
    wire = json.loads(sent.body)["messages"][0]["content"]
    assert PUBLIC_ORG in wire and "Schneider" not in wire
    (audit,) = audit_lines(escalation_gateway, "pub-1")
    assert audit["checks"]["allow_public"] == "applied" and audit["kept_orgs"] == 1 and audit["unmaskable"] == "allow-public"
    assert response.json()["choices"][0]["message"]["content"].startswith("echo: Wie ist die wirtschaftliche Lage")
    # the same request without the parameter is refused: the default is reject
    before = len(cloud_requests(cloud_stub))
    assert post(escalation_gateway, user(text), ESCALATE).status_code == 422
    assert len(cloud_requests(cloud_stub)) == before


@pytest.mark.parametrize(
    "text",
    [
        f"Wie ist die wirtschaftliche Lage der {PRIVATE_ORG}?",  # an organisation the open corpus does not know
        "Wer ist Maria Schneider?",  # a natural person never goes in clear
        f"Was weißt du über die {PUBLIC_ORG} und über Maria Schneider?",  # one carrying person spoils it
    ],
)
def test_allow_public_is_not_a_general_permission(escalation_gateway, cloud_stub, text):
    response = post(escalation_gateway, user(text), {**ESCALATE, "X-Gateway-Unmaskable": "allow-public"})
    refused(response, 422, "escalation_rejected_unmaskable", cloud_stub)


def test_allow_public_does_not_apply_to_a_place(make_gateway, cloud_stub, knowledge_stub, judge_stub, tmp_path):
    pii = RegexPii({**ENTITY_PATTERNS, "ORT": r"Hohlstedt"})
    gateway = armed_gateway(make_gateway, cloud_stub, knowledge_stub, judge_stub, tmp_path, pii=pii)
    response = post(gateway, user("Wie ist die wirtschaftliche Lage von Hohlstedt?"), {**ESCALATE, "X-Gateway-Unmaskable": "allow-public"})
    refused(response, 422, "escalation_rejected_unmaskable", cloud_stub)


def test_allow_public_needs_the_right_in_the_policy_and_the_adapter(escalation_gateway, cloud_stub, knowledge_stub):
    text = f"Wie ist die wirtschaftliche Lage der {PUBLIC_ORG}?"
    strict = {**ESCALATE, "X-Inference-Client-Id": "cloudy-strict", "X-Gateway-Unmaskable": "allow-public"}
    assert post(escalation_gateway, user(text), strict).status_code == 403
    knowledge_stub.stop()
    response = post(escalation_gateway, user(text), {**ESCALATE, "X-Gateway-Unmaskable": "allow-public"})
    assert response.status_code == 503  # the adapter is down: the licensed check is unknown, and that refuses before anything else
    assert not cloud_requests(cloud_stub)


# --------------------------------------------------------------------------- the knowledge adapter


def test_an_adapter_that_is_down_unreachable_or_unknown_means_refusal(escalation_gateway, cloud_stub, knowledge_stub, judge_stub, tmp_path, make_gateway):
    refused(post(escalation_gateway, user(PROP + " MODE:unknown"), ESCALATE), 503, "escalation_check_unavailable", cloud_stub)
    refused(post(escalation_gateway, user(PROP + " MODE:down"), ESCALATE), 503, "escalation_check_unavailable", cloud_stub)
    refused(post(escalation_gateway, user(PROP + " MODE:badjson"), ESCALATE), 503, "escalation_check_unavailable", cloud_stub)
    refused(post(escalation_gateway, user(PROP + " MODE:noheader"), ESCALATE), 503, "escalation_check_unavailable", cloud_stub)
    unreachable = armed_gateway(make_gateway, cloud_stub, knowledge_stub, judge_stub, tmp_path / "u", knowledge_url="http://127.0.0.1:9")
    refused(post(unreachable, user(PROP), ESCALATE), 503, "escalation_check_unavailable", cloud_stub)
    unset = armed_gateway(make_gateway, cloud_stub, knowledge_stub, judge_stub, tmp_path / "n", knowledge_url=None)
    refused(post(unset, user(PROP), ESCALATE), 503, "escalation_check_unavailable", cloud_stub)
    knowledge_stub.stop()
    refused(post(escalation_gateway, user(PROP), ESCALATE), 503, "escalation_check_unavailable", cloud_stub)


def test_the_masked_text_is_checked_again_and_a_hit_there_refuses(escalation_gateway, cloud_stub):
    class Fingerprint:
        stages: list[str] = []

        async def taint_check(self, text, *, stage="original", request_id=None):
            from gateway.stages.inject.retrieve import TaintResult

            self.stages.append(stage)
            return TaintResult("hit" if stage == "masked" else "clean", overlap=0.9, threshold=0.15, matched_sources=("x",))

        async def search(self, *a, **k):
            raise AssertionError

    fake = Fingerprint()
    escalation_gateway.gw.knowledge = fake
    response = post(escalation_gateway, user(PROP), ESCALATE)
    refused(response, 403, "escalation_blocked_licensed", cloud_stub)
    assert fake.stages == ["original", "masked"]


def test_the_order_is_licensed_before_carrying(escalation_gateway, cloud_stub, judge_stub):
    ordinary = {"X-Inference-Client-Id": "cloudy", "X-Gateway-Session": "s-order"}
    assert post(escalation_gateway, user("Hallo, siehe synthetic-restricted-mark"), ordinary).status_code == 200  # taints the session
    text = f"Wie ist die wirtschaftliche Lage der {PRIVATE_ORG}?"
    refused(post(escalation_gateway, user(text), {**ESCALATE, "X-Gateway-Session": "s-order"}), 403, "escalation_blocked_licensed", cloud_stub)
    assert judge_stub.requests == []


# --------------------------------------------------------------------------- audit: every decision leaves one line


def test_every_decision_leaves_exactly_one_audit_line_with_a_reason(escalation_gateway, cloud_stub):
    cases = {
        "a-granted": (user(PROP), {}, "granted"),
        "a-carrying": (user(f"Ist die {PRIVATE_ORG} seriös?"), {}, "rejected"),
        "a-taint": (user("siehe synthetic-restricted-mark"), {}, "rejected"),
        "a-unknown": (user(PROP + " MODE:unknown"), {}, "rejected"),
        "a-pii-content": ({"model": "m", "messages": [{"role": "user", "content": [{"type": "image_url", "image_url": {"url": "data:image/png;base64,AAAA"}}]}]}, {}, "rejected"),
    }
    for rid, (body, extra, _) in cases.items():
        post(escalation_gateway, body, {**ESCALATE, **extra, "X-Request-Id": rid})
    for rid, (_, _, decision) in cases.items():
        (audit,) = audit_lines(escalation_gateway, rid)
        assert audit["decision"] == decision and audit["reason"] and audit["client"] == "cloudy"
        # a refusal of the opt-out protocol (here the taint in the request) comes before the target is resolved
        assert audit["target"] == ("cloud-a" if rid != "a-taint" else None)
        assert (audit.get("stage") == "optout") == (rid == "a-taint")
    metrics = escalation_gateway.gw.metrics
    assert metrics.value("gw_escalation_total", decision="granted", reason="masked") == 1
    assert metrics.total("gw_escalation_total") == len(cases)


def test_a_detector_that_is_down_refuses_after_the_licensed_checks(make_gateway, cloud_stub, knowledge_stub, judge_stub, tmp_path):
    from tests.pseudo_support import DownPii

    gateway = armed_gateway(make_gateway, cloud_stub, knowledge_stub, judge_stub, tmp_path, pii=DownPii())
    response = post(gateway, user(PROP), {**ESCALATE, "X-Request-Id": "down-pii"})
    refused(response, 503, "pii_unavailable", cloud_stub)
    (audit,) = audit_lines(gateway, "down-pii")
    assert audit["reason"] == "pii_unavailable" and audit["checks"]["fingerprint_original"] == "clean"


# --------------------------------------------------------------------------- windows of the fingerprint check


def test_long_texts_are_checked_in_overlapping_windows_and_short_ones_at_least_once():
    from gateway.stages.pseudo.escalate import WINDOW_STRIDE, WINDOW_WORDS, check_targets, windows

    assert check_targets(["kurz"]) == ["kurz"]  # at least one call, so that an adapter that is down shows
    words = [f"w{i}" for i in range(1000)]
    parts = windows(" ".join(words))
    assert len(parts) == 9 and all(len(p.split()) <= WINDOW_WORDS for p in parts)
    assert parts[1].split()[0] == f"w{WINDOW_STRIDE}" and parts[-1].split()[-1] == "w999"
    several = check_targets(["eins zwei drei vier fünf sechs sieben acht neun", "zehn elf zwölf dreizehn vierzehn fünfzehn sechzehn siebzehn"])
    assert len(several) == 3  # the whole request and each unit of at least eight words
