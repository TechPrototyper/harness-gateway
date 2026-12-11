"""AP-12: router v0 and the shadow protocol (DESIGN.md (e), T5).

Layers, from the inside out: the statistics behind the table, the table itself, the structural
features, the cascade of rules, the shadow stage on real sockets.
"""

from __future__ import annotations

import itertools
import json
import math
from pathlib import Path

import httpx
import pytest
import yaml

from gateway.config import parse_policy_text
from gateway.stages.route.dominance import (
    CLASSES,
    DominanceError,
    DominanceTable,
    load_dominance,
    parse_dominance_text,
)
from gateway.stages.route.features import CHARS_PER_TOKEN, Features, extract_features
from gateway.stages.route.rules import (
    CLASS_DETECTION,
    CONTEXT_RESERVE_TOKENS,
    DEFAULT_CANDIDATES,
    DEFAULT_ROLES,
    Rights,
    RouteConfig,
    StaticReadiness,
    StickyRecord,
    choose_for_class,
    decide,
)
from gateway.stages.route.shadow import MemoryStickiness, RouteStage
from gateway.stages.route.stats import (
    binomial_lower,
    fisher_exact_p,
    mcnemar_exact_p,
    non_inferiority,
    poisson_lower,
    poisson_upper,
)
from tests.test_transport_passthrough import chat_body, post

DOMINANCE_PATH = Path(__file__).resolve().parent.parent / "gateway" / "stages" / "route" / "dominance.yaml"
TABLE = load_dominance()
ALL_READY = StaticReadiness(default=True)
FLASH_LIMIT = 262_144 - CONTEXT_RESERVE_TOKENS


def feats(**kw) -> Features:
    kw.setdefault("model", "auto")
    return Features(parsed=True, **kw)


def table_from(mutator) -> DominanceTable:
    doc = yaml.safe_load(DOMINANCE_PATH.read_text(encoding="utf-8"))
    mutator(doc)
    return parse_dominance_text(yaml.safe_dump(doc, allow_unicode=True), "<test>")


def proven_code_table() -> DominanceTable:
    """A table in which function code *is* proven for gpu-a (synthetic counts, n=2000)."""

    def mutate(doc):
        for row in doc["rows"]:
            if row["id"] == "function-code":
                row["verdict"] = "proven"
                row["redirect"] = True
                row["requires"] = []
                row["evidence"][0].update(
                    n=2000, counts={"incumbent_only": 10, "candidate_only": 30}, p=0.0022
                )

    return table_from(mutate)


# --------------------------------------------------------------------------- statistics


def test_stated_p_values_of_the_design_are_reproduced():
    # paired eval results (private eval log)
    assert float(f"{mcnemar_exact_p(38, 80):.2g}") == 0.00014   # IFEval A against C
    assert float(f"{mcnemar_exact_p(7, 16):.2g}") == 0.093      # GPQA A against C
    assert float(f"{mcnemar_exact_p(2, 5):.2g}") == 0.45        # HumanEval+ A against C
    assert float(f"{mcnemar_exact_p(6, 17):.2g}") == 0.035      # GPQA B against C
    assert mcnemar_exact_p(0, 0) == 1.0


def test_fisher_exact_matches_brute_force_enumeration():
    def brute(a, an, b, bn):
        total, pos = an + bn, a + b

        def pr(k):
            return math.comb(pos, k) * math.comb(total - pos, an - k) / math.comb(total, an)

        obs = pr(a)
        return sum(p for p in (pr(k) for k in range(max(0, an - (total - pos)), min(an, pos) + 1)) if p <= obs * (1 + 1e-9))

    for case in [(14, 60, 4, 60), (0, 24, 1, 24), (10, 100, 98, 100), (3, 7, 5, 9)]:
        assert fisher_exact_p(*case) == pytest.approx(brute(*case))
    assert fisher_exact_p(0, 24, 1, 24) == pytest.approx(1.0)


def test_exact_poisson_and_binomial_bounds_have_the_textbook_values():
    assert poisson_lower(1, 0.025) == pytest.approx(0.02532, abs=1e-4)
    assert poisson_upper(0, 0.025) == pytest.approx(3.6889, abs=1e-3)
    assert poisson_lower(10, 0.025) == pytest.approx(4.7954, abs=1e-3)
    assert poisson_upper(10, 0.025) == pytest.approx(18.3904, abs=1e-3)
    assert binomial_lower(0, 10, 0.05) == 0.0
    assert binomial_lower(10, 10, 0.05) == pytest.approx(0.05 ** 0.1, abs=1e-6)


def test_non_inferiority_needs_evidence_not_the_absence_of_it():
    # nothing observed on 35 items is no proof (a conditional test alone would say "zero")
    nothing = non_inferiority(0, 0, 35)
    assert nothing.lower_conditional_pp == 0.0 and nothing.lower_conservative_pp < -10
    assert not nothing.non_inferior
    # the HumanEval+ pair of the design: 5 against 2 on 164 items, far from provable at 1 pp
    code = non_inferiority(2, 5, 164)
    assert code.difference_pp == pytest.approx(-1.829, abs=1e-3) and not code.non_inferior
    # a clear advantage on a large sample is proven
    assert non_inferiority(30, 10, 2000).non_inferior
    # nothing redirected: identical by construction
    same = non_inferiority(0, 0, 198, redirected=0)
    assert same.non_inferior and same.lower_pp == 0.0
    with pytest.raises(ValueError):
        non_inferiority(5, 5, 8)


# --------------------------------------------------------------------------- the dominance table


def test_every_row_carries_source_n_and_p_and_the_p_is_recomputed():
    assert TABLE.incumbent == "gpu-b" and TABLE.margin_pp == 1.0 and TABLE.alpha == 0.05
    assert {row.cls for row in TABLE.rows} <= set(CLASSES)
    for row in TABLE.rows:
        assert row.evidence, row.id
        for e in row.evidence:
            assert e.source and e.n > 0 and 0.0 <= e.p <= 1.0
    assert len({row.id for row in TABLE.rows}) == len(TABLE.rows)


def test_the_shipped_table_proves_no_redirect_away_from_flash_next():
    assert not any(row.redirect for row in TABLE.rows)
    for row in TABLE.rows:
        if row.prefer not in (None, TABLE.incumbent):
            assert all(not c.non_inferior for c in TABLE.paired_checks(row)), row.id
    # the claim of the design for the three benchmarks, on the table's own numbers
    by_id = {row.id: row for row in TABLE.rows}
    assert by_id["strict-format"].evidence[0].n == 541
    assert by_id["science-reasoning"].evidence[0].n == 198
    assert by_id["function-code"].evidence[0].n == 164


def test_a_redirect_without_proof_is_rejected_at_load_time():
    def flip(doc):
        for row in doc["rows"]:
            if row["id"] == "function-code":
                row["verdict"], row["redirect"], row["requires"] = "proven", True, []

    with pytest.raises(DominanceError, match="not proven"):
        table_from(flip)


def test_a_redirect_with_real_evidence_loads_and_is_marked_proven():
    table = proven_code_table()
    row = next(r for r in table.rows if r.id == "function-code")
    assert row.redirect and all(c.non_inferior for c in table.paired_checks(row))


@pytest.mark.parametrize(
    "mutator, message",
    [
        (lambda d: d["rows"][0]["evidence"][0].update(p=0.5), "does not match the counts"),
        (lambda d: d["rows"][0]["evidence"][0].pop("source"), "source"),
        (lambda d: d["rows"][0]["evidence"][0].update(source=""), "source"),
        (lambda d: d["rows"][0]["evidence"][0].update(n=0), "n"),
        (lambda d: d["rows"][0].update(evidence=[]), "evidence"),
        (lambda d: d["rows"][0].update(**{"class": "nonsense"}), "unknown class"),
        (lambda d: d["rows"][0].update(requires=["telepathy"]), "unknown requirement"),
        (lambda d: d["rows"][0].update(surprise=1), "surprise"),
        (lambda d: d["rows"].append(dict(d["rows"][0])), "duplicate row ids"),
        (lambda d: d["rows"][0].update(redirect=True), "redirect must be true exactly"),
        (lambda d: d.update(margin_pp=0), "margin_pp"),
    ],
)
def test_malformed_tables_are_refused(mutator, message):
    with pytest.raises(DominanceError, match=message):
        table_from(mutator)


def test_duplicate_yaml_keys_are_refused():
    with pytest.raises(DominanceError, match="duplicate key"):
        parse_dominance_text("version: 1\nversion: 1\n")


def test_the_table_is_package_data():
    assert "gateway.stages.route" in Path("pyproject.toml").read_text()
    assert DOMINANCE_PATH.is_file()


# --------------------------------------------------------------------------- features


def body(**kw) -> bytes:
    kw.setdefault("model", "auto")
    return json.dumps(kw).encode()


def test_features_count_structure_and_keep_no_text():
    secret = "ZEBRA-QUOKKA-4711"
    data = body(
        messages=[
            {"role": "system", "content": "Sei kurz."},
            {"role": "user", "content": [
                {"type": "text", "text": f"Bitte erkläre das und zeige {secret} ```py\nprint(1)\n```"},
                {"type": "image_url", "image_url": {"url": "data:image/png;base64," + "A" * 200_000}},
            ]},
        ],
        tools=[{"type": "function", "function": {"name": "t", "parameters": {}}}],
        response_format={"type": "json_object"},
        reasoning_effort="high",
        stream=True,
    )
    f = extract_features(data)
    assert (f.parsed, f.model, f.turns, f.user_turns, f.tools, f.images, f.videos) == (True, "auto", 2, 1, 1, 1, 0)
    assert f.response_format == "json_object" and f.effort == "high" and f.stream and f.language == "de"
    assert 0.1 < f.code_share < 0.5
    # the image data is not counted as text, the image is a flat estimate
    assert f.chars < 500 and f.tokens_est >= 2_048
    assert secret not in repr(f) and secret not in json.dumps(f.log_view())


def test_token_estimate_is_generous_and_video_is_seen():
    f = extract_features(body(messages=[{"role": "user", "content": "x" * 3_000}]))
    assert f.tokens_est == 3_000 // CHARS_PER_TOKEN
    v = extract_features(body(messages=[{"role": "user", "content": [{"type": "video_url", "video_url": {"url": "u"}}]}]))
    assert v.videos == 1


@pytest.mark.parametrize(
    "raw",
    [
        b"", b"null", b"[1,2]", b"\xff\xfe", b"{", b'{"messages": 5}', b'{"messages": [1, "x", null]}',
        b'{"messages": [{"role": "user", "content": null}]}',
        b'{"messages": [{"role": "user", "content": [1, {"type": 3}, {"text": 7}]}], "tools": "x"}',
        b'{"messages": [{"role": "assistant", "tool_calls": [5, {"function": 1}]}], "response_format": 3}',
        b'{"model": 5, "reasoning_effort": 9, "messages": []}',
        b"[" * 100_000,
    ],
)
def test_features_never_raise(raw):
    f = extract_features(raw)
    assert isinstance(f, Features)
    decision = decide(f, table=TABLE, readiness=ALL_READY)
    assert decision.chosen in (None, "gpu-b", "gpu-a", "abl-model")


# --------------------------------------------------------------------------- rules: scope and abstention


def test_every_class_has_a_detection_rule_and_roles_point_at_known_candidates():
    assert set(CLASS_DETECTION) == set(CLASSES)
    names = {c.name for c in DEFAULT_CANDIDATES}
    assert all(role.incumbent in names for role in DEFAULT_ROLES)


def test_without_proof_the_router_stays_with_the_incumbent():
    for cls in CLASSES:
        d = choose_for_class(TABLE, cls, readiness=ALL_READY)
        assert d.chosen == "gpu-b" and not d.would_redirect, cls
    d = decide(feats(), table=TABLE, readiness=ALL_READY)
    assert (d.stage, d.rule, d.abstained, d.chosen) == ("abstain", "incumbent", True, "gpu-b")


def test_function_code_prefers_gpu_a_but_unproven_changes_nothing():
    d = decide(feats(model="local-code", code_share=0.5), table=TABLE, readiness=ALL_READY)
    assert d.cls == "function_code" and d.chosen == "gpu-b" and not d.would_redirect
    assert d.preferred_unproven == "gpu-a" and d.blocked.startswith("unproven")


def test_a_proven_row_redirects_only_to_a_candidate_that_is_eligible():
    table = proven_code_table()
    d = decide(feats(model="local-code"), table=table, readiness=ALL_READY)
    assert (d.chosen, d.stage, d.rule, d.basis, d.would_redirect) == ("gpu-a", "dominance", "dominance:function-code", "evidence", True)
    down = StaticReadiness({"gpu-a": False, "abl-model": False})
    d = decide(feats(model="local-code"), table=table, readiness=down)
    assert d.chosen == "gpu-b" and d.blocked == "candidate_not_eligible" and d.preferred_unproven == "gpu-a"


def test_table_rows_apply_only_to_requests_on_the_tables_incumbent():
    table = proven_code_table()
    # a role whose incumbent is gpu-a is not moved by a row about GPU-B
    cfg = RouteConfig(roles={**RouteConfig().roles, "local-code": type(RouteConfig().roles["local-code"])("local-code", "gpu-a", code=True)})
    d = decide(feats(model="local-code"), table=table, config=cfg, readiness=ALL_READY)
    assert d.chosen == "gpu-a" and d.stage == "abstain"


def test_scope_explicit_unknown_and_unreadable():
    explicit = decide(feats(model="gpu-a", tokens_est=900_000), table=TABLE, readiness=ALL_READY)
    assert (explicit.scope, explicit.chosen, explicit.would_redirect) == ("explicit", "gpu-a", False)
    unknown = decide(feats(model="bge-m3"), table=TABLE, readiness=ALL_READY)
    assert (unknown.scope, unknown.chosen) == ("unknown_model", None)
    assert decide(Features(parsed=False), table=TABLE).scope == "unparsable"
    assert decide(feats(model=None), table=TABLE).scope == "unknown_model"


# --------------------------------------------------------------------------- rules: hard rules


def test_a_long_prompt_goes_to_the_only_candidate_that_holds_it():
    at_limit = decide(feats(tokens_est=FLASH_LIMIT), table=TABLE, readiness=ALL_READY)
    assert at_limit.chosen == "gpu-b" and not at_limit.forced
    over = decide(feats(tokens_est=FLASH_LIMIT + 1), table=TABLE, readiness=ALL_READY)
    assert (over.chosen, over.forced, over.rule, over.basis, over.cls) == (
        "gpu-a", True, "forced:context", "capability", "long_context_video")
    assert over.excluded["gpu-b"] == "context"
    nothing = decide(feats(tokens_est=900_000), table=TABLE, readiness=ALL_READY)
    assert nothing.chosen is None and nothing.rule == "no_candidate"


def test_video_needs_a_candidate_that_takes_video():
    d = decide(feats(videos=1), table=TABLE, readiness=ALL_READY)
    assert (d.chosen, d.rule, d.excluded["gpu-b"]) == ("gpu-a", "forced:video", "video")


def test_the_forced_choice_is_not_made_when_the_replacement_is_down():
    d = decide(feats(videos=1), table=TABLE, readiness=StaticReadiness({"gpu-a": False, "abl-model": False}))
    assert d.chosen is None and d.rule == "no_candidate"


def test_the_abliterated_model_is_never_judge_or_reviewer():
    right = Rights(abliterated=True)
    for role in ("local-judge", "local-review"):
        d = decide(feats(model=role), table=TABLE, readiness=ALL_READY, rights=right)
        assert d.chosen == "gpu-a" and d.excluded["abl-model"] in ("review", "no_right", "not_ready")
    # even where everything else invites it: ready, entitled, the class it is meant for
    d = decide(feats(model="local-judge"), table=TABLE, readiness=ALL_READY, rights=right, cls_override="refusal_risk")
    assert d.chosen != "abl-model" and d.excluded["abl-model"] == "review"


def test_the_abliterated_model_needs_the_right_and_its_class():
    ready = StaticReadiness(default=True)
    d = decide(feats(), table=TABLE, readiness=ready, rights=Rights(abliterated=False), cls_override="refusal_risk")
    assert d.excluded["abl-model"] == "no_right" and d.chosen != "abl-model"
    d = decide(feats(), table=TABLE, readiness=ready, rights=Rights(abliterated=True))
    assert d.excluded["abl-model"] == "class"
    # the shipped readiness keeps it out as well (J-4)
    assert decide(feats(), table=TABLE, rights=Rights(abliterated=True)).excluded["abl-model"] == "not_ready"


def test_a_judge_does_not_come_from_the_authors_family_when_another_is_available():
    d = decide(feats(model="local-judge"), table=TABLE, readiness=ALL_READY, author_family="gpu-a")
    assert (d.chosen, d.rule, d.forced) == ("gpu-b", "forced:author_family", True)
    # only one family left: the rule gives way instead of leaving the judge without a model
    only_qwen = StaticReadiness({"gpu-b": False}, default=True)
    d = decide(feats(model="local-judge"), table=TABLE, readiness=only_qwen, author_family="gpu-a")
    assert d.chosen == "gpu-a"


def test_an_unavailable_incumbent_is_left_to_the_fallbacks_of_litellm():
    d = decide(feats(), table=TABLE, readiness=StaticReadiness({"gpu-b": False}))
    assert d.chosen is None and d.rule == "incumbent_unavailable" and d.excluded["gpu-b"] == "not_ready"


def test_a_candidate_that_is_not_ready_is_never_chosen():
    names = [c.name for c in DEFAULT_CANDIDATES]
    tables = (TABLE, proven_code_table())
    roles = list(RouteConfig().roles) + ["gpu-a", "abl-model"]
    shapes = [
        {}, {"tokens_est": 300_000}, {"tokens_est": 900_000}, {"videos": 1}, {"tools": 2},
        {"response_format": "json_object"}, {"code_share": 0.6}, {"videos": 1, "tokens_est": 300_000},
    ]
    for table, role, shape, mask, abl in itertools.product(
        tables, roles, shapes, itertools.product([True, False], repeat=3), [True, False]
    ):
        ready = dict(zip(names, mask))
        for sticky_model in (None, *names):
            sticky = StickyRecord(sticky_model, role) if sticky_model else None
            for cls in (None, "refusal_risk"):
                d = decide(
                    feats(model=role, **shape), table=table, readiness=StaticReadiness(ready),
                    rights=Rights(abliterated=abl), sticky=sticky, cls_override=cls,
                )
                if d.scope == "routed":
                    assert d.chosen is None or ready[d.chosen], (role, shape, ready, sticky_model, d)


# --------------------------------------------------------------------------- rules: stickiness


def test_the_first_choice_stays_until_a_hard_rule_breaks_it():
    sticky = StickyRecord("gpu-b", "auto")
    hit = decide(feats(), table=TABLE, readiness=ALL_READY, sticky=sticky)
    assert (hit.stage, hit.sticky, hit.chosen) == ("sticky", "hit", "gpu-b")
    # a table row would not move it (even a proven one): stickiness comes first
    table = proven_code_table()
    held = decide(feats(model="local-code"), table=table, readiness=ALL_READY, sticky=StickyRecord("gpu-b", "local-code"))
    assert held.chosen == "gpu-b" and held.stage == "sticky"
    # the hard rule breaks it
    long = decide(feats(tokens_est=FLASH_LIMIT + 1), table=TABLE, readiness=ALL_READY, sticky=sticky)
    assert long.chosen == "gpu-a" and long.sticky == "broken:context"
    down = decide(feats(), table=TABLE, readiness=StaticReadiness({"gpu-b": False}), sticky=sticky)
    assert down.sticky == "broken:not_ready" and down.chosen is None
    # another role is another conversation
    other = decide(feats(model="local-main"), table=TABLE, readiness=ALL_READY, sticky=sticky)
    assert other.sticky == "broken:role_changed" and other.stage != "sticky"


# --------------------------------------------------------------------------- shadow stage on real sockets

POLICY = parse_policy_text(
    yaml.safe_dump(
        {
            "version": 1,
            "clients": {
                "shadow-a": {"sensitivity": "intern", "stages": {"route": "shadow"}},
                "shadow-b": {"sensitivity": "intern", "stages": {"route": "shadow"}},
                "wants-auto": {"sensitivity": "intern", "stages": {"route": "auto"}},
                "plain": {"sensitivity": "intern"},
                "may-observe": {"sensitivity": "intern", "may_enable": ["route"]},
            },
        }
    )
)
SHADOW = {"X-Inference-Client-Id": "shadow-a"}


def decisions(gateway) -> list[dict]:
    lines = Path(gateway.gw.log.path).read_text(encoding="utf-8").splitlines()
    return [json.loads(line) for line in lines if '"ev": "route_decision"' in line]


def events(gateway, name: str) -> list[dict]:
    lines = Path(gateway.gw.log.path).read_text(encoding="utf-8").splitlines()
    return [json.loads(line) for line in lines if f'"ev": "{name}"' in line]


def test_shadow_decides_and_logs_but_the_request_is_untouched(make_gateway, engine_stub):
    gateway = make_gateway(policy=POLICY)
    raw = json.dumps({"model": "local-main", "stream": False, "messages": [{"role": "user", "content": "hi MODE:ntok=3"}]}).encode()
    response = post(gateway.url, raw, {**SHADOW, "X-Request-Id": "route-1"})
    assert response.status_code == 200
    sent = engine_stub.chat_requests[-1]
    assert sent.body == raw  # not a byte changed, the model name is the one the client named
    assert response.headers["x-gateway-applied"].startswith("route=shadow;")
    assert response.headers["x-gateway-model"] == "local-main"
    (line,) = decisions(gateway)
    assert line["rid"] == "route-1" and line["mode"] == "shadow" and line["applied"] is False
    assert (line["role"], line["incumbent"], line["chosen"], line["class"]) == ("local-main", "gpu-b", "gpu-b", "general")
    assert line["would_redirect"] is False and line["stage"] == "abstain" and line["rule"] == "incumbent"
    assert line["features"]["turns"] == 1 and line["us"] >= 0


def test_a_forced_decision_is_logged_as_would_redirect_and_still_not_applied(make_gateway, engine_stub):
    gateway = make_gateway(policy=POLICY)
    big = "wort " * 220_000  # about 1.1 MB, parsed in a worker thread; far above the GPU-B context
    raw = json.dumps({"model": "local-main", "stream": False, "messages": [{"role": "user", "content": big}]}).encode()
    assert len(raw) > 64 * 1024
    response = post(gateway.url, raw, SHADOW)
    assert response.status_code == 200
    assert engine_stub.chat_requests[-1].body == raw
    (line,) = decisions(gateway)
    assert (line["chosen"], line["would_redirect"], line["forced"], line["rule"]) == ("gpu-a", True, True, "forced:context")
    assert line["excluded"]["gpu-b"] == "context" and line["applied"] is False
    assert response.headers["x-gateway-model"] == "local-main"


def test_the_log_line_contains_no_text(make_gateway):
    gateway = make_gateway(policy=POLICY)
    marker = "ZEBRA-QUOKKA-4711"
    secret_model = "local-main"
    raw = json.dumps({"model": secret_model, "stream": False, "messages": [
        {"role": "system", "content": f"{marker} system"},
        {"role": "user", "content": f"bitte {marker} ```py\nprint('{marker}')\n```"}]}).encode()
    post(gateway.url, raw, SHADOW)
    assert marker not in Path(gateway.gw.log.path).read_text(encoding="utf-8")
    (line,) = decisions(gateway)
    assert line["features"]["code_share"] > 0


def test_pinned_clients_and_bypass_run_no_router(make_gateway):
    gateway = make_gateway(policy=POLICY)
    body = chat_body("hi MODE:ntok=2", stream=False)
    response = post(gateway.url, body, {"X-Inference-Client-Id": "plain"})
    assert response.headers["x-gateway-applied"].startswith("route=pinned")
    post(gateway.url, body, {**SHADOW, "X-Gateway-Bypass": "all"})
    post(gateway.url, body, {**SHADOW, "X-Gateway-Disable": "route"})
    assert decisions(gateway) == []


def test_enable_route_gives_a_pinned_client_the_observing_mode_only(make_gateway):
    gateway = make_gateway(policy=POLICY)
    response = post(gateway.url, chat_body("hi MODE:ntok=2", stream=False),
                    {"X-Inference-Client-Id": "may-observe", "X-Gateway-Enable": "route"})
    assert response.headers["x-gateway-applied"].startswith("route=shadow")
    assert [d["mode"] for d in decisions(gateway)] == ["shadow"]


def test_route_auto_is_observed_and_reported_as_shadow(make_gateway, engine_stub):
    gateway = make_gateway(policy=POLICY)
    body = chat_body("hi MODE:ntok=2", stream=False)
    response = post(gateway.url, body, {"X-Inference-Client-Id": "wants-auto", "X-Request-Id": "auto-1"})
    assert response.headers["x-gateway-applied"].startswith("route=shadow")  # what happens, not what was asked
    assert engine_stub.chat_requests[-1].body == body
    (line,) = decisions(gateway)
    assert line["mode"] == "auto" and line["applied"] is False
    (resolve,) = [e for e in events(gateway, "resolve") if e["rid"] == "auto-1"]
    assert "route-auto-observed-only" in resolve["notes"] and resolve["stages"]["route"] == "shadow"


def test_stickiness_follows_the_session_and_not_across_clients(make_gateway):
    gateway = make_gateway(policy=POLICY)
    raw = json.dumps({"model": "local-main", "stream": False, "messages": [{"role": "user", "content": "hi MODE:ntok=2"}]}).encode()
    session = {"X-Gateway-Session": "flow-1"}
    post(gateway.url, raw, {**SHADOW, **session})
    post(gateway.url, raw, {**SHADOW, **session})
    post(gateway.url, raw, {"X-Inference-Client-Id": "shadow-b", **session})  # same session name, other client
    post(gateway.url, raw, SHADOW)  # no session: no stickiness
    states = [d["sticky"] for d in decisions(gateway)]
    assert states == ["none", "hit", "none", "none"]


def test_a_hard_rule_breaks_the_stickiness_in_the_log(make_gateway):
    gateway = make_gateway(policy=POLICY)
    gateway.gw.route.readiness = StaticReadiness({"abl-model": False})
    session = {"X-Gateway-Session": "flow-2", **SHADOW}
    small = json.dumps({"model": "local-main", "stream": False, "messages": [{"role": "user", "content": "hi MODE:ntok=2"}]}).encode()
    big = json.dumps({"model": "local-main", "stream": False, "messages": [{"role": "user", "content": "wort " * 170_000}]}).encode()
    post(gateway.url, small, session)
    post(gateway.url, big, session)
    first, second = decisions(gateway)
    assert first["chosen"] == "gpu-b" and second["chosen"] == "gpu-a" and second["sticky"] == "broken:context"


def test_the_stage_never_breaks_a_request(make_gateway, monkeypatch):
    gateway = make_gateway(policy=POLICY)

    async def boom(*args, **kwargs):
        raise RuntimeError("secret detail that must stay out of the log")

    monkeypatch.setattr(RouteStage, "_observe", boom)
    response = post(gateway.url, chat_body("hi MODE:ntok=2", stream=False), SHADOW)
    assert response.status_code == 200
    (err,) = events(gateway, "route_error")
    assert err["cls"] == "RuntimeError" and "secret" not in json.dumps(err)


def test_a_failing_stickiness_store_is_a_miss_not_an_error(make_gateway):
    class Broken:
        async def stickiness_get(self, session):
            raise OSError("disk")

        async def stickiness_set(self, session, value):
            raise OSError("disk")

    gateway = make_gateway(policy=POLICY)
    gateway.gw.route.stickiness = Broken()
    raw = json.dumps({"model": "local-main", "stream": False, "messages": [{"role": "user", "content": "hi MODE:ntok=2"}]}).encode()
    response = post(gateway.url, raw, {**SHADOW, "X-Gateway-Session": "s"})
    assert response.status_code == 200
    assert len(decisions(gateway)) == 1 and len(events(gateway, "route_state_error")) == 2


def test_decisions_are_counted_in_the_metrics(make_gateway):
    gateway = make_gateway(policy=POLICY)
    post(gateway.url, chat_body("hi MODE:ntok=2", stream=False), SHADOW)
    text = httpx.get(gateway.url + "/_gw/metrics").text
    assert 'gw_route_decisions_total{mode="shadow",redirect="no",scope="unknown_model",stage="scope"} 1' in text


async def test_memory_stickiness_is_bounded_and_expires():
    now = [0.0]
    store = MemoryStickiness(max_sessions=2, ttl_s=10, clock=lambda: now[0])
    await store.stickiness_set("a", 1)
    await store.stickiness_set("b", 2)
    await store.stickiness_set("c", 3)
    assert await store.stickiness_get("a") is None and await store.stickiness_get("c") == 3
    now[0] = 11.0
    assert await store.stickiness_get("c") is None


# --------------------------------------------------------------------------- offline replay and collection

from eval.route import collect as collect_module  # noqa: E402
from eval.route import replay as replay_module  # noqa: E402

ARM_DATA = Path(__file__).resolve().parent.parent / "eval" / "route" / "data" / "arms_per_item.json"


def shipped_data() -> dict:
    return json.loads(replay_module.DEFAULT_DATA.read_text(encoding="utf-8"))


@pytest.mark.skipif(not ARM_DATA.exists(), reason="measured arm data is private and not part of the public repository")
def test_the_replay_over_the_real_arms_reproduces_the_reported_pairs_and_proves_no_redirect():
    result = replay_module.replay(shipped_data(), TABLE)
    by_name = {r["benchmark"]: r for r in result["benchmarks"]}
    expected = {"gpqa": (16, 7, 198), "humanevalplus": (5, 2, 164), "ifeval": (80, 38, 541)}
    for name, (only_inc, only_cand, n) in expected.items():
        w = by_name[name]["always_candidate_vs_incumbent"]
        assert (w["only_incumbent"], w["only_candidate"], w["n"]) == (only_inc, only_cand, n), name
        assert not w["non_inferior"], name
        # the router stays with GPU-B everywhere: identical to "always GPU-B"
        assert by_name[name]["router_model"] == "gpu-b"
        assert by_name[name]["router_vs_incumbent"] == {"identical": True, "redirected": 0}
    assert float(f"{by_name['gpqa']['always_candidate_vs_incumbent']['p_two_sided']:.2g}") == 0.093
    assert result["summary"]["router_redirects"] is False
    assert not result["summary"]["always_candidate_pooled"]["non_inferior"]
    # accuracies of the reports
    assert by_name["gpqa"]["accuracy"]["A"] == pytest.approx(175 / 198)
    assert by_name["humanevalplus"]["accuracy"]["C"] == pytest.approx(151 / 164)
    assert by_name["ifeval"]["accuracy"]["A"] == pytest.approx(482 / 541, abs=1e-9)


def synthetic(n=2000, only_a=10, only_c=30, both=1500):
    """Arms A and C on ``n`` items with the given discordant structure."""
    a = [1] * only_a + [0] * only_c + [1] * both + [0] * (n - only_a - only_c - both)
    c = [0] * only_a + [1] * only_c + [1] * both + [0] * (n - only_a - only_c - both)
    arms = {
        "A": {"model": "gpu-b", "injection": False}, "B": {"model": "gpu-b", "injection": True},
        "C": {"model": "gpu-a", "injection": False}, "D": {"model": "gpu-a", "injection": True},
    }
    return {
        "arms": arms,
        "benchmarks": {"code": {"class": "function_code", "n": n, "metric": "m", "items": {"A": a, "C": c}}},
    }


def test_a_proven_table_makes_the_replay_redirect_and_the_comparison_is_computed():
    result = replay_module.replay(synthetic(), proven_code_table())
    (row,) = result["benchmarks"]
    assert row["router_model"] == "gpu-a" and row["router_arm"] == "C"
    vs = row["router_vs_incumbent"]
    assert vs["identical"] is False and vs["only_candidate"] == 30 and vs["only_incumbent"] == 10 and vs["non_inferior"]
    assert row["oracle_accuracy"] == pytest.approx((10 + 30 + 1500) / 2000)
    assert result["summary"]["router_redirects"] is True


def test_missing_arms_are_reported_as_missing_not_invented():
    data = synthetic()
    del data["benchmarks"]["code"]["items"]["C"]
    result = replay_module.replay(data, TABLE)
    (row,) = result["benchmarks"]
    assert "always_candidate_vs_incumbent" not in row and "oracle_accuracy" not in row
    assert "keine gepaarten Daten" in replay_module.render_markdown(result)


@pytest.mark.skipif(not ARM_DATA.exists(), reason="measured arm data is private and not part of the public repository")
def test_the_report_is_in_german_and_says_what_it_proved(tmp_path):
    text = replay_module.render_markdown(replay_module.replay(shipped_data(), TABLE))
    assert "nicht belegt" in text and "identisch (nichts umgeleitet)" in text and "0,093" in text
    out_md, out_json = tmp_path / "r.md", tmp_path / "r.json"
    assert replay_module.main(["--markdown", str(out_md), "--json", str(out_json)]) == 0
    assert out_md.read_text(encoding="utf-8") == text
    assert json.loads(out_json.read_text())["summary"]["router_redirects"] is False


def test_collect_normalises_the_raw_scores(tmp_path):
    spark, arms = tmp_path / "spark", tmp_path / "arms"
    (spark / "A-fn-merged").mkdir(parents=True)
    (spark / "B-fn-inj").mkdir()
    (arms / "C-q4").mkdir(parents=True)
    (arms / "D-q4-inj").mkdir()
    vec = [1, 0, 1, 1]
    (spark / "gpqa_merged_per_item.json").write_text(json.dumps({"A": vec, "C": vec, "D": vec}))
    for path in (spark / "A-fn-merged", spark / "B-fn-inj", arms / "C-q4", arms / "D-q4-inj"):
        (path / "humaneval_score.json").write_text(json.dumps({"plus_per_item": vec}))
    (spark / "A-fn-merged" / "ifeval_score.json").write_text(json.dumps({"strict_per_item": vec}))
    data = collect_module.collect(spark, arms)
    assert data["benchmarks"]["gpqa"]["n"] == 4 and set(data["benchmarks"]["humanevalplus"]["items"]) == {"A", "B", "C", "D"}
    assert data["benchmarks"]["ifeval"]["pairs"][0]["only_first"] == 80
    (spark / "gpqa_merged_per_item.json").write_text(json.dumps({"A": vec, "C": vec[:3], "D": vec}))
    with pytest.raises(SystemExit):
        collect_module.collect(spark, arms)


@pytest.mark.skipif(not ARM_DATA.exists(), reason="measured arm data is private and not part of the public repository")
def test_the_shipped_arm_data_holds_only_numbers():
    text = replay_module.DEFAULT_DATA.read_text(encoding="utf-8")
    data = json.loads(text)
    for bench in data["benchmarks"].values():
        for vector in bench["items"].values():
            assert len(vector) == bench["n"] and set(vector) <= {0, 1}
