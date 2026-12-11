"""The two artifacts next to the in-process watchdog (AP-03): the alert rules and the stall watchdog script.

The rules are a proposal for the metrics environment: the tests pin their thresholds to the design and check that
every metric they use exists. The script is checked with the scenarios of its predecessor (an earlier private eval harness) and
against a real gateway.
"""

from __future__ import annotations

import importlib.util
import re
import sys
from pathlib import Path

import pytest
import yaml

from gateway.obs.metrics import _HELP
from gateway.obs.watchdog import WatchdogConfig
from tests.test_watchdog import metrics_text, run_stream, wait_for

ROOT = Path(__file__).resolve().parent.parent
RULES_FILE = ROOT / "deploy" / "alerts" / "gateway-rules.yaml"
TOOL_FILE = ROOT / "tools" / "stall_watchdog.py"

# --------------------------------------------------------------------------- alert rules


@pytest.fixture(scope="module")
def rules() -> dict[str, dict]:
    document = yaml.safe_load(RULES_FILE.read_text(encoding="utf-8"))
    assert list(document) == ["groups"] and len(document["groups"]) == 1
    return {rule["alert"]: rule for rule in document["groups"][0]["rules"]}


def test_the_rules_file_has_exactly_the_four_alarms(rules):
    assert set(rules) == {"GatewayStall", "GatewayNoBytes", "GatewayRunaway", "GatewayUpstreamErrors"}
    assert {rule["labels"]["rule"] for rule in rules.values()} == {"STALL", "NOBYTES", "RUNAWAY", "UPSTREAM"}
    for rule in rules.values():
        assert rule["labels"]["severity"] == "warning"
        assert rule["annotations"]["summary"] and rule["annotations"]["description"]
        assert "for" in rule and rule["expr"].strip()


def test_thresholds_are_the_ones_of_the_design(rules):
    defaults = WatchdogConfig()
    assert rules["GatewayStall"]["for"] == "10m" and defaults.stall_s == 600
    assert "> 900" in rules["GatewayNoBytes"]["expr"] and defaults.nobytes_s == 900
    assert "> 150000" in rules["GatewayRunaway"]["expr"] and defaults.runaway_tokens == 150_000
    upstream = rules["GatewayUpstreamErrors"]["expr"]
    assert "> 0.05" in upstream and upstream.count("[10m]") >= 3 and defaults.upstream_rate == 0.05
    assert f">= {defaults.upstream_min_requests}" in upstream


def test_every_metric_in_the_rules_exists(rules):
    exposed = set(_HELP)
    for name, rule in rules.items():
        names = set(re.findall(r"\b(gw_[a-z_]+)\b", rule["expr"]))
        assert names, name
        assert names <= exposed, (name, names - exposed)
    assert "vllm:num_requests_running" in rules["GatewayStall"]["expr"]


def test_the_expressions_are_balanced_and_use_known_labels(rules):
    for name, rule in rules.items():
        expr = rule["expr"]
        for opening, closing in ("()", "[]", "{}"):
            assert expr.count(opening) == expr.count(closing), (name, opening)
        for outcome in re.findall(r'outcome=~?"([^"]+)"', expr):
            assert re.fullmatch(r"ok|upstream_\.\*|ok\|upstream_\.\*", outcome), (name, outcome)


def test_the_rules_never_call_for_an_abort(rules):
    text = RULES_FILE.read_text(encoding="utf-8").lower()
    for word in ("kill", "restart", "abort", "delete", "scale"):
        assert not re.search(rf"\b{word}\b", text.split("groups:", 1)[1]), word


# --------------------------------------------------------------------------- the stall watchdog script


@pytest.fixture
def tool(tmp_path, monkeypatch):
    monkeypatch.setenv("LOGDIR", str(tmp_path / "wdlog"))
    monkeypatch.setenv("NOTIFY", "0")
    spec = importlib.util.spec_from_file_location("stall_watchdog_under_test", TOOL_FILE)
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)  # type: ignore[union-attr]
    yield module
    sys.modules.pop(spec.name, None)


def entry(rid="r1", *, state="streaming", sse=True, idle=1.0, tokens=0, forwarded=True, stream_requested=False, path="/v1/chat/completions"):
    return {
        "request_id": rid,
        "state": state,
        "sse": sse,
        "path": path,
        "method": "POST",
        "forward_after_s": 0.01 if forwarded else None,
        "since_last_byte_s": idle,
        "output_tokens_est": tokens,
        "stream_requested": stream_requested,
    }


def sample(t, *, active=None, running=0.0, waiting=0, succ=100.0, finished=0.0, failed=0.0, gateway_err=None, engine_err=None, engine=True):
    return {
        "t": t,
        "gateway": None if gateway_err else {"active": [entry()] if active is None else active, "finished": finished, "failed": failed},
        "gateway_err": gateway_err,
        "engine": (None if engine_err or not engine else {"running": running, "waiting": waiting, "success_total": succ}),
        "engine_err": engine_err,
    }


def kinds(events):
    return [(kind, key) for kind, key, _ in events]


def test_tool_stall_alerts_after_ten_minutes_exactly_once(tool):
    st, t0, events = tool.State(), 1000.0, []
    first = None
    for minute in range(14):
        got = tool.evaluate(st, sample(t0 + minute * 60))
        if got and first is None:
            first = minute
        events += got
    assert first == 10 and kinds(events) == [("ALERT", "STALL")]


def test_tool_stall_tolerates_a_foreign_probe_but_not_half_busy_samples(tool):
    st, t0, events = tool.State(), 1000.0, []
    for minute in range(13):
        events += tool.evaluate(st, sample(t0 + minute * 60, running=1 if minute in (3, 7) else 0))
    assert ("ALERT", "STALL") in kinds(events)
    st, events = tool.State(), []
    for minute in range(13):
        events += tool.evaluate(st, sample(t0 + minute * 60, running=1 if minute % 2 else 0))
    assert ("ALERT", "STALL") not in kinds(events)


def test_tool_stall_realerts_after_thirty_minutes_and_resolves(tool):
    st, t0 = tool.State(), 1000.0
    for minute in range(14):
        tool.evaluate(st, sample(t0 + minute * 60))
    later = [e for minute in range(14, 50) for e in tool.evaluate(st, sample(t0 + minute * 60))]
    assert kinds(later) == [("ALERT", "STALL")]
    resolved = [e for minute in range(51, 64) for e in tool.evaluate(st, sample(t0 + minute * 60, running=2, succ=100 + minute))]
    assert ("RESOLVED", "STALL") in kinds(resolved)


def test_tool_stall_needs_generations_in_flight(tool):
    st, events = tool.State(), []
    for minute in range(30):
        events += tool.evaluate(st, sample(1000 + minute * 60, active=[]))
    assert events == []
    st = tool.State()
    for minute in range(30):  # an embedding in flight is no generation
        events += tool.evaluate(st, sample(1000 + minute * 60, active=[entry(path="/v1/embeddings")]))
    assert events == []


def test_tool_healthy_traffic_is_quiet(tool):
    st, events = tool.State(), []
    for minute in range(30):
        events += tool.evaluate(st, sample(1000 + minute * 60, running=7, succ=100 + minute, finished=minute * 5, failed=0))
    assert events == []


def test_tool_nobytes_covers_streams_and_waiting_stream_requests_only(tool):
    st = tool.State()
    long_silence = 16 * 60
    got = tool.evaluate(st, sample(1000, active=[entry("a", idle=long_silence)], engine=False))
    assert kinds(got) == [("ALERT", "NOBYTES")]
    st = tool.State()
    plain = entry("b", state="wait_headers", sse=False, idle=long_silence)
    assert tool.evaluate(st, sample(1000, active=[plain], engine=False)) == []
    waiting = entry("c", state="wait_headers", sse=False, idle=long_silence, stream_requested=True)
    assert kinds(tool.evaluate(st, sample(1060, active=[waiting], engine=False))) == [("ALERT", "NOBYTES")]


def test_tool_runaway_reports_only_above_the_threshold(tool):
    st = tool.State()
    assert tool.evaluate(st, sample(1000, active=[entry(tokens=150_000)], engine=False)) == []
    assert kinds(tool.evaluate(st, sample(1060, active=[entry(tokens=150_001)], engine=False))) == [("ALERT", "RUNAWAY")]
    assert kinds(tool.evaluate(st, sample(1120, active=[entry(tokens=10)], engine=False))) == [("RESOLVED", "RUNAWAY")]


def test_tool_upstream_rate_minimum_and_restart(tool):
    st = tool.State()
    tool.evaluate(st, sample(1000, active=[], engine=False, finished=100, failed=0))
    assert tool.evaluate(st, sample(1060, active=[], engine=False, finished=103, failed=3)) == []  # too few requests
    assert kinds(tool.evaluate(st, sample(1120, active=[], engine=False, finished=120, failed=3))) == [("ALERT", "UPSTREAM")]
    # window moves on, no new failures: resolved
    assert ("RESOLVED", "UPSTREAM") in kinds(tool.evaluate(st, sample(1120 + 700, active=[], engine=False, finished=140, failed=3)))
    # a gateway restart resets the counters: no negative rates, no alarm
    assert tool.evaluate(st, sample(3000, active=[], engine=False, finished=2, failed=0)) == []


def test_tool_down_alarms_after_three_polls(tool):
    st, events = tool.State(), []
    for minute in range(5):
        events += tool.evaluate(st, sample(1000 + minute * 60, gateway_err="refused", engine_err="timed out"))
    assert {key for _, key, _ in events} == {"GATEWAYDOWN", "ENGINEDOWN"}
    assert all(kind == "ALERT" for kind, _, _ in events)


def test_tool_noprogress_after_two_hours_without_stall(tool):
    st, events = tool.State(), []
    for minute in range(130):
        events += tool.evaluate(st, sample(1000 + minute * 60, running=3, succ=100))
    assert ("ALERT", "NOPROGRESS") in kinds(events) and ("ALERT", "STALL") not in kinds(events)


def test_tool_parses_prometheus_text_and_counts_requests(tool):
    page = (
        "# TYPE gw_requests_total counter\n"
        'gw_requests_total{outcome="ok",status="2xx"} 90\n'
        'gw_requests_total{outcome="ok",status="5xx"} 4\n'
        'gw_requests_total{outcome="upstream_read_error",status="2xx"} 3\n'
        'gw_requests_total{outcome="optout_rejected",status="4xx"} 9\n'
        'gw_requests_total{outcome="client_gone",status="2xx"} 7\n'
        "gw_inflight 2\n"
    )
    rows = tool.parse_metrics(page)
    assert ("gw_inflight", {}, 2.0) in rows
    assert tool.request_counts(rows) == (97.0, 7.0)


def test_tool_writes_alerts_to_its_log_and_refuses_the_system_tmp_directory(tool, tmp_path, monkeypatch, capsys):
    tool.emit("ALERT", "SELFTEST", "Selbsttest")
    assert "ALERT SELFTEST Selbsttest" in (tmp_path / "wdlog" / "stall-alerts.log").read_text(encoding="utf-8")
    monkeypatch.setattr(tool, "LOGDIR", "/" + "tmp/stall-watchdog-test")
    tool.wlog("x.log", "nope")
    assert "must not be under the system tmp directory" in capsys.readouterr().err
    assert not Path("/" + "tmp/stall-watchdog-test").exists()


def test_tool_reads_a_real_gateway(tool, make_gateway, engine_stub):
    gateway = make_gateway(watchdog_poll_s=0.1)
    tool.GATEWAY_URL, tool.ENGINE_URL = gateway.url, engine_stub.url
    result = run_stream(gateway, "x MODE:slow=0.2 MODE:ntok=12", "tool-1")
    assert wait_for(lambda: gateway.gw.registry.generating() == 1)
    live = tool.take_sample()
    assert live["gateway_err"] is None and live["engine_err"] is None
    active = live["gateway"]["active"]
    assert [a["request_id"] for a in tool.generating(active)] == ["tool-1"]
    assert live["engine"]["running"] >= 1
    assert result["done"].wait(30)
    assert wait_for(lambda: tool.take_sample()["gateway"]["finished"] >= 1)
    assert tool.take_sample()["gateway"]["failed"] == 0
    assert "gw_inflight_generating" in metrics_text(gateway)


def test_tool_has_no_third_party_dependencies():
    text = TOOL_FILE.read_text(encoding="utf-8")
    imports = set(re.findall(r"^(?:import|from) (\w+)", text, flags=re.M))
    assert imports <= {"json", "os", "re", "subprocess", "sys", "time", "urllib"}, imports
