"""AP-20: the runner against a real gateway (uvicorn, ephemeral port) in front of the engine stub.

The engine stub does not know the benchmark questions, so answers are unparsable and count as wrong answers of the model;
what is tested is the path: headers, arms, effectiveness check, attribution of the request id, and byte-neutrality of Bypass.
"""

from __future__ import annotations

import json

import pytest

from eval import run_arm
from gateway.config import load_policy_file
from tests.eval_support import base_args, rows_of, run, write_bench


@pytest.fixture
def gw(make_gateway, example_policy_path, tmp_path):
    return make_gateway(policy=load_policy_file(example_policy_path))


def args_for(tmp_path, gw, arm, **kw):
    write_bench(tmp_path / "bench")

    class _Url:
        url = gw.url

    args = base_args(tmp_path, _Url, arm, **kw)  # type: ignore[arg-type]
    return args


def log_path(gw) -> str:
    return gw.gw.log.path


@pytest.mark.parametrize("arm", ["Bypass", "P", "K", "PK"])
def test_every_gateway_arm_is_effective_against_the_real_gateway(tmp_path, gw, engine_stub, arm):
    args = args_for(tmp_path, gw, arm)
    if arm in ("P", "K", "PK"):
        args += ["--gateway-log", log_path(gw)]
    assert run(args + ["--limit", "2"]) == run_arm.EXIT_OK
    rows = rows_of(tmp_path, "r1", arm, "gpqa")
    assert len(rows) == 2 and all(r["outcome"] == "ok" and r["rid_echoed"] for r in rows)
    applied = rows[0]["applied"]
    expected = {"Bypass": "bypass=all", "P": "protocol=on", "K": "protocol=off", "PK": "protocol=on"}[arm]
    assert expected in applied
    # the model is the one the arm named: the router is off in every arm, so nothing is redirected
    assert all(r.json["model"] == "test-model" for r in engine_stub.requests)
    sent = engine_stub.requests[-1]
    assert "x-gateway-bypass" not in sent.headers or arm == "Bypass"  # X-Gateway-* never reach the engine


def test_bypass_body_reaches_the_engine_byte_identical_to_the_direct_arm(tmp_path, gw, engine_stub):
    write_bench(tmp_path / "bench")
    direct = base_args(tmp_path, type("E", (), {"url": engine_stub.url}), "N")
    assert run([*direct, "--limit", "2"]) == run_arm.EXIT_OK
    via = args_for(tmp_path, gw, "Bypass", run_name="r2")
    assert run([*via, "--limit", "2"]) == run_arm.EXIT_OK
    bodies = [r.body for r in engine_stub.requests if r.path == "/v1/chat/completions"]
    assert len(bodies) == 4
    assert bodies[0] == bodies[2] and bodies[1] == bodies[3]  # T1: same bytes direct and through the gateway


def test_unknown_client_with_no_right_to_enable_stops_the_run_instead_of_measuring_something_else(tmp_path, gw, engine_stub):
    args = args_for(tmp_path, gw, "K") + ["--gateway-log", log_path(gw), "--limit", "1"]
    args += ["--client-id", "codeagent"]  # no right to enable the injection: the gateway answers 403
    assert run(args) in (run_arm.EXIT_FATAL, run_arm.EXIT_NOT_EFFECTIVE)
    assert rows_of(tmp_path, "r1", "K", "gpqa") == []
