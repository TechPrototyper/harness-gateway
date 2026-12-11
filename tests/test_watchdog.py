"""Acceptance (DESIGN.md AP-03): STALL, NOBYTES, RUNAWAY and UPSTREAM are raised and lifted with shortened
times; the watchdog never ends a request; the metrics ``gw_inflight``, ``gw_stream_idle_seconds_max`` and
``gw_upstream_errors_total`` exist.

Two levels: the evaluation itself with a hand-driven clock and registry (exact, fast), and a real gateway
with shortened thresholds against the engine stub (the wiring: registry, proxy, log, metrics, status).
"""

from __future__ import annotations

import io
import re
import threading
import time
from pathlib import Path

import httpx
import pytest

from gateway.config import ConfigError, Settings
from gateway.obs.log import EventLog
from gateway.obs.metrics import Metrics
from gateway.obs.watchdog import RULES, Watchdog, WatchdogConfig, parse_engine_running
from gateway.transport.registry import Registry
from tests.test_transport_failures import stream_events
from tests.test_transport_passthrough import chat_body

# --------------------------------------------------------------------------- unit level


class Clock:
    def __init__(self) -> None:
        self.now = time.monotonic()

    def __call__(self) -> float:
        return self.now

    def advance(self, seconds: float) -> None:
        self.now += seconds


class Rig:
    """A registry, a log in memory and a watchdog with a clock that only moves when the test says so."""

    def __init__(self, tmp_path: Path, **config: float) -> None:
        self.clock = Clock()
        self.registry = Registry()
        self.metrics = Metrics()
        self.log = EventLog(str(tmp_path / "log"), stream=io.StringIO())
        defaults = dict(poll_s=1.0, stall_s=10.0, nobytes_s=15.0, runaway_tokens=100, upstream_window_s=60.0, realert_s=300.0)
        self.config = WatchdogConfig(**{**defaults, **config})
        # a probe object is enough to arm STALL; the tests feed the engine samples themselves
        self.watchdog = Watchdog(
            self.registry, self.log, self.metrics, self.config, engine_probe=lambda: None, clock=self.clock
        )

    def request(self, rid: str = "r1", *, path: str = "/v1/chat/completions", state: str = "streaming", sse: bool = True):
        rec = self.registry.begin(rid, "POST", path, "tester")
        rec.mark_forward()
        rec.state = state
        rec.is_sse = sse
        rec.m_recv = self.clock()
        return rec

    def byte(self, rec) -> None:
        rec.m_last_byte = self.clock()

    def step(self, seconds: float = 1.0, engine_running: float | None = None):
        """Advance the clock, hand the watchdog an engine sample, evaluate."""
        self.clock.advance(seconds)
        if engine_running is not None:
            self.watchdog.record_engine_sample(engine_running)
        return self.watchdog.evaluate()

    def alarms(self) -> list[dict]:
        import json

        lines = Path(self.log.path).read_text(encoding="utf-8").splitlines()
        return [json.loads(line) for line in lines if '"ev": "alarm"' in line]

    def firing(self) -> dict[str, int]:
        return {rule: n for rule, n in self.watchdog.active_by_rule().items() if n}


@pytest.fixture
def rig(tmp_path: Path) -> Rig:
    return Rig(tmp_path)


@pytest.fixture
def calm(tmp_path: Path) -> Rig:
    """Only STALL can fire here: the streams may be silent and long without tripping the other rules."""
    return Rig(tmp_path, nobytes_s=10_000, runaway_tokens=10**9)


def test_the_four_rules_are_the_four_of_the_design():
    assert RULES == ("STALL", "NOBYTES", "RUNAWAY", "UPSTREAM")
    defaults = WatchdogConfig()
    assert (defaults.stall_s, defaults.nobytes_s, defaults.runaway_tokens) == (600, 900, 150_000)
    assert (defaults.upstream_window_s, defaults.upstream_rate) == (600, 0.05)


# ----- STALL


def test_stall_fires_when_the_engine_idles_under_open_generations_and_is_lifted_when_it_runs(calm):
    rec = calm.request()
    for _ in range(8):  # 8 s of idle engine: the window (10 s) is not covered yet
        calm.step(1, engine_running=0)
    assert calm.firing() == {}
    for _ in range(4):
        calm.step(1, engine_running=0)
    assert calm.firing() == {"STALL": 1}
    assert [a["state"] for a in calm.alarms()] == ["firing"]
    assert calm.metrics.value("gw_watchdog_alarms_total", rule="STALL") == 1
    calm.step(1, engine_running=1)  # the engine works on something again: the stall is over, the idle share drops
    for _ in range(4):
        calm.step(1, engine_running=1)
    assert calm.firing() == {}
    assert [a["state"] for a in calm.alarms()] == ["firing", "resolved"]
    assert rec.state == "streaming"  # nothing happened to the request


def test_stall_needs_a_generation_in_flight_in_every_sample(calm):
    rec = calm.request()
    for _ in range(6):
        calm.step(1, engine_running=0)
    calm.registry.finish(rec, "ok")  # no generation for a moment: the engine is idle for a good reason
    calm.step(1, engine_running=0)
    calm.request("r2")
    for _ in range(8):
        calm.step(1, engine_running=0)
    assert calm.firing() == {}  # the window has a hole


def test_stall_ignores_requests_that_do_not_generate(calm):
    calm.request("emb", path="/v1/embeddings")
    for _ in range(15):
        calm.step(1, engine_running=0)
    assert calm.firing() == {}


def test_stall_tolerates_a_foreign_request_now_and_then(calm):
    calm.request()
    for i in range(14):
        calm.step(1, engine_running=1 if i == 5 else 0)  # one sample in 14 shows a foreign request
    assert calm.firing() == {"STALL": 1}


def test_unknown_engine_state_starts_no_alarm_but_does_not_end_a_running_one(calm):
    calm.request()
    for _ in range(8):  # samples stop coming (probe hangs): nothing is claimed
        calm.step(1, engine_running=0)
    calm.clock.advance(50)
    assert calm.watchdog.evaluate() == [] and calm.firing() == {}
    # now a real stall, then the engine becomes unreachable
    for _ in range(12):
        calm.step(1, engine_running=0)
    assert calm.firing() == {"STALL": 1}
    calm.clock.advance(50)  # stale answer
    calm.watchdog.evaluate()
    assert calm.firing() == {"STALL": 1}, "unreachable is not 'resolved'"


def test_stall_is_not_evaluated_without_an_engine_probe(tmp_path):
    clock = Clock()
    registry = Registry()
    watchdog = Watchdog(registry, EventLog(str(tmp_path / "l"), stream=io.StringIO()), None, WatchdogConfig(stall_s=2), clock=clock)
    rec = registry.begin("r", "POST", "/v1/chat/completions", None)
    rec.mark_forward()
    for _ in range(10):
        clock.advance(1)
        watchdog.evaluate()
    assert watchdog.active_by_rule()["STALL"] == 0
    assert watchdog.snapshot()["rules"]["STALL"]["armed"] is False


# ----- NOBYTES


def test_nobytes_fires_for_a_silent_stream_and_is_lifted_by_the_next_byte(rig):
    rec = rig.request()
    rig.byte(rec)
    rig.step(14)
    assert rig.firing() == {}
    rig.step(2)
    assert rig.firing() == {"NOBYTES": 1}
    first = rig.alarms()[0]
    assert first["rid"] == "r1" and first["rule"] == "NOBYTES" and first["silent_s"] >= 15
    rig.byte(rec)  # the engine speaks again
    rig.step(1)
    assert rig.firing() == {}
    assert [a["state"] for a in rig.alarms()] == ["firing", "resolved"]


def test_nobytes_is_lifted_when_the_stream_ends(rig):
    rec = rig.request()
    rig.byte(rec)
    rig.step(20)
    assert rig.firing() == {"NOBYTES": 1}
    rig.registry.finish(rec, "client_gone")
    rig.step(1)
    assert rig.firing() == {}


def test_nobytes_counts_a_silent_stream_request_before_the_headers_but_not_a_plain_call(rig):
    stream = rig.request("stream", state="wait_headers", sse=False)
    stream.stream_requested = True
    rig.request("plain", state="wait_headers", sse=False)  # a non-stream call answers when it is done: silence is normal
    rig.step(20)
    assert [c["rid"] for c in rig.alarms()] == ["stream"]


def test_each_silent_stream_is_its_own_alarm(rig):
    for rid in ("a", "b"):
        rig.byte(rig.request(rid))
    rig.step(20)
    assert rig.firing() == {"NOBYTES": 2}
    assert {a["rid"] for a in rig.alarms()} == {"a", "b"}


# ----- RUNAWAY


def test_runaway_counts_chunks_and_reported_tokens(rig):
    rec = rig.request()
    chunk = b'{"choices":[{"delta":{"content":"x"}}]}'
    for _ in range(100):
        rec.note_sse_event(chunk)
    rig.step(1)
    assert rig.firing() == {}  # exactly at the threshold is not over it
    rec.note_sse_event(chunk)
    rig.step(1)
    assert rig.firing() == {"RUNAWAY": 1}
    assert rig.alarms()[0]["tokens"] == 101
    rig.registry.finish(rec, "ok")
    rig.step(1)
    assert rig.firing() == {}
    # the engine's own count wins when it is larger (several tokens per chunk)
    other = rig.request("r2")
    other.note_sse_event(b'{"choices":[],"usage":{"prompt_tokens":5,"completion_tokens":250}}')
    assert other.output_tokens_estimate == 250
    rig.step(1)
    assert rig.firing() == {"RUNAWAY": 1}


def test_the_event_counter_reads_bytes_and_keeps_no_text(rig):
    rec = rig.request()
    rec.note_sse_event(b'{"choices":[{"delta":{"content":"Mandantengeheimnis"}}]}')
    rec.note_sse_event(None)
    rec.note_sse_event(b"[DONE]")
    assert rec.stream_chunks == 1
    assert "Mandantengeheimnis" not in repr(rec.summary())


# ----- UPSTREAM


def finish(rig: Rig, count: int, reason: str, upstream_status: int | None = 200) -> None:
    for i in range(count):
        rec = rig.registry.begin(f"{reason}-{i}", "POST", "/v1/chat/completions", None)
        rec.upstream_status = upstream_status
        rig.registry.finish(rec, reason)


def test_upstream_fires_above_five_percent_and_is_lifted_when_the_window_moves_on(rig):
    rig.step(1)  # first sample (baseline)
    finish(rig, 17, "ok")
    finish(rig, 1, "upstream_read_error")
    finish(rig, 2, "ok", upstream_status=502)  # LiteLLM answered, but with a 5xx
    rig.step(1)
    assert rig.firing() == {"UPSTREAM": 1}
    entry = rig.alarms()[0]
    assert entry["failed"] == 3 and entry["finished"] == 20 and entry["rate"] == 0.15
    rig.step(30)
    assert rig.firing() == {"UPSTREAM": 1}  # errors still inside the 60 s window
    rig.step(40)
    assert rig.firing() == {}  # window moved on, no new errors
    assert [a["state"] for a in rig.alarms()] == ["firing", "resolved"]


def test_upstream_at_or_below_five_percent_is_quiet(rig):
    rig.step(1)
    finish(rig, 19, "ok")
    finish(rig, 1, "upstream_connect_error")  # exactly 5 %
    rig.step(1)
    assert rig.firing() == {}


def test_upstream_needs_a_minimum_of_requests(rig):
    rig.step(1)
    finish(rig, 3, "upstream_connect_error")
    rig.step(1)
    assert rig.firing() == {}


def test_client_errors_and_client_aborts_are_not_upstream_failures(rig):
    rig.step(1)
    finish(rig, 10, "client_gone")
    finish(rig, 10, "optout_rejected", upstream_status=None)
    finish(rig, 6, "ok", upstream_status=404)
    rig.step(1)
    assert rig.firing() == {}


# ----- alarm mechanics


def test_a_firing_alarm_repeats_after_realert_and_not_before(rig):
    rec = rig.request()
    rig.byte(rec)
    rig.step(20)
    assert len(rig.alarms()) == 1
    rig.step(200)
    assert len(rig.alarms()) == 1
    rig.step(100)
    alarms = rig.alarms()
    assert len(alarms) == 2 and alarms[1]["repeat"] is True
    assert rig.metrics.value("gw_watchdog_alarms_total", rule="NOBYTES") == 1  # counted once, not per repeat


def test_alarm_lines_carry_no_request_content(rig):
    rec = rig.request("rid-77")
    rig.byte(rec)
    rig.step(20)
    text = Path(rig.log.path).read_text(encoding="utf-8")
    assert "rid-77" in text and "messages" not in text and "content" not in text


def test_the_watchdog_only_reads(rig):
    """It never ends, changes or slows a request: after alarms of every kind the record is untouched."""
    rec = rig.request()
    rig.byte(rec)
    for _ in range(100):
        rec.note_sse_event(b'{"choices":[{"delta":{"content":"x"}}]}')
    rec.note_sse_event(b'{"choices":[],"usage":{"completion_tokens":500}}')
    before = rec.summary()
    state = (rec.state, rec.reason, rec.status, rec.headers_sent, rig.registry.inflight())
    rig.step(1, engine_running=0)  # baseline sample for the failure rate
    finish(rig, 10, "upstream_read_error")
    for _ in range(40):
        rig.step(1, engine_running=0)
    assert set(rig.firing()) == {"STALL", "NOBYTES", "RUNAWAY", "UPSTREAM"}
    after = rec.summary()
    assert {k: v for k, v in after.items() if k != "age_s"} == {k: v for k, v in before.items() if k != "age_s"}
    assert (rec.state, rec.reason, rec.status, rec.headers_sent) == state[:4]
    assert rig.registry.inflight() == state[4] and rec.reason is None


def test_the_watchdog_module_cannot_reach_a_connection():
    source = (Path(__file__).resolve().parent.parent / "gateway" / "obs" / "watchdog.py").read_text(encoding="utf-8")
    code = "\n".join(line.split("#", 1)[0] for line in source.splitlines())
    for forbidden in ("cancel_scope", "CancelScope", "gateway.transport.proxy", "aclose(", ".finish(", "task_group"):
        pattern = re.escape(forbidden) if not forbidden.startswith("\\") else forbidden
        hits = [line for line in code.splitlines() if re.search(pattern, line)]
        # aclose is allowed only for the probe's own client and the response of its own metrics request
        if forbidden == "aclose(":
            assert all(("_client.aclose" in h) or ("response.aclose" in h) or ("def aclose" in h) for h in hits), hits
        else:
            assert not hits, (forbidden, hits)


def test_a_failing_evaluation_does_not_kill_the_loop(tmp_path):
    import asyncio

    registry = Registry()
    log = EventLog(str(tmp_path / "l"), stream=io.StringIO())
    watchdog = Watchdog(registry, log, None, WatchdogConfig(poll_s=0.05))
    calls = {"n": 0}
    original = watchdog.evaluate

    def flaky(now=None):
        calls["n"] += 1
        if calls["n"] == 1:
            raise RuntimeError("boom")
        return original(now)

    watchdog.evaluate = flaky  # type: ignore[method-assign]

    async def scenario() -> None:
        watchdog.start()
        await asyncio.sleep(0.4)
        await watchdog.stop()

    asyncio.run(scenario())
    assert calls["n"] >= 3
    assert any('"ev": "watchdog_error"' in line for line in Path(log.path).read_text().splitlines())


def test_the_probe_answer_is_used_without_the_loop_waiting_for_it(tmp_path):
    import asyncio

    registry = Registry()
    log = EventLog(str(tmp_path / "l"), stream=io.StringIO())
    gate = asyncio.Event
    state = {"release": None}

    async def probe() -> float:
        await state["release"].wait()
        return 0.0

    async def scenario() -> tuple[float | None, float | None]:
        state["release"] = gate()
        watchdog = Watchdog(registry, log, None, WatchdogConfig(poll_s=1), engine_probe=probe)
        started = time.monotonic()
        watchdog.tick()  # a hanging probe must not hold the tick
        assert time.monotonic() - started < 0.2
        watchdog.tick()
        assert watchdog.snapshot()["engine"]["last_running"] is None
        state["release"].set()
        await asyncio.sleep(0.05)
        watchdog.tick()
        result = watchdog.snapshot()["engine"]["last_running"]
        await watchdog.stop()
        return None, result

    assert asyncio.run(scenario())[1] == 0.0


def test_parse_engine_running():
    page = (
        "# HELP vllm:num_requests_running Number of requests in model execution batches.\n"
        "# TYPE vllm:num_requests_running gauge\n"
        'vllm:num_requests_running{model_name="a"} 2.0\n'
        'vllm:num_requests_running{model_name="b"} 1\n'
        'vllm:num_requests_waiting{model_name="a"} 7\n'
    )
    assert parse_engine_running(page) == 3.0
    assert parse_engine_running("llamacpp:requests_processing 4\n") == 4.0
    assert parse_engine_running("vllm:num_requests_waiting 1\n") is None
    assert parse_engine_running("") is None


# --------------------------------------------------------------------------- settings


def test_settings_defaults_are_the_design_values():
    settings = Settings()
    assert settings.watchdog_stall_s == 600 and settings.watchdog_nobytes_s == 900
    assert settings.watchdog_runaway_tokens == 150_000 and settings.watchdog_upstream_window_s == 600
    assert settings.engine_metrics_url is None
    assert WatchdogConfig.from_settings(settings) == WatchdogConfig(poll_s=30.0, realert_s=1800.0)


def test_settings_from_the_environment():
    settings = Settings.from_env(
        {
            "GATEWAY_WATCHDOG_STALL_S": "120",
            "GATEWAY_WATCHDOG_RUNAWAY_TOKENS": "200000",
            "GATEWAY_ENGINE_METRICS_URL": "http://10.0.0.229:8020/metrics",
            "GATEWAY_ENGINE_METRICS_KEY": "fn.key",
        }
    )
    assert settings.watchdog_stall_s == 120 and settings.watchdog_runaway_tokens == 200_000
    assert settings.engine_metrics_url == "http://10.0.0.229:8020/metrics" and settings.engine_metrics_key == "fn.key"


@pytest.mark.parametrize(
    "environ",
    [
        {"GATEWAY_ENGINE_METRICS_URL": "http://127.0.0.1:18102/metrics"},
        {"GATEWAY_ENGINE_METRICS_URL": "http://user:pw@10.0.0.229:8020/metrics"},
        {"GATEWAY_ENGINE_METRICS_URL": "ftp://10.0.0.229/metrics"},
        {"GATEWAY_ENGINE_METRICS_KEY": "../fn.key"},
        {"GATEWAY_WATCHDOG_STALL_S": "0"},
        {"GATEWAY_WATCHDOG_RUNAWAY_TOKENS": "abc"},
    ],
)
def test_bad_watchdog_settings_are_startup_errors(environ):
    with pytest.raises(ConfigError):
        Settings.from_env(environ)


# --------------------------------------------------------------------------- real gateway


FAST = dict(watchdog_poll_s=0.1, watchdog_stall_s=0.6, watchdog_nobytes_s=0.6, watchdog_realert_s=60.0)


def alarm_lines(gateway, state: str | None = None, rule: str | None = None) -> list[dict]:
    return [
        line
        for line in gateway.log_lines()
        if line["ev"] == "alarm" and (state is None or line["state"] == state) and (rule is None or line["rule"] == rule)
    ]


def wait_for(predicate, timeout: float = 10.0) -> bool:
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if predicate():
            return True
        time.sleep(0.05)
    return False


def metrics_text(gateway) -> str:
    return httpx.get(gateway.url + "/_gw/metrics", timeout=5).text


def run_stream(gateway, text: str, rid: str) -> dict:
    """Start a streaming request in a thread; the result holds the complete body when it ends."""
    result: dict = {"done": threading.Event()}

    def go() -> None:
        try:
            response = httpx.post(
                gateway.url + "/v1/chat/completions",
                content=chat_body(text, stream=True),
                headers={"Content-Type": "application/json", "X-Request-Id": rid},
                timeout=60,
            )
            result["status"], result["body"] = response.status_code, response.content
        except Exception as exc:  # noqa: BLE001
            result["error"] = repr(exc)
        finally:
            result["done"].set()

    threading.Thread(target=go, daemon=True).start()
    return result


def test_the_watchdog_runs_in_the_gateway_and_shows_in_status_and_metrics(make_gateway):
    gateway = make_gateway(**FAST)
    status = httpx.get(gateway.url + "/_gw/status", timeout=5).json()["watchdog"]
    assert set(status["rules"]) == set(RULES) and status["rules"]["STALL"]["armed"] is False
    assert wait_for(lambda: httpx.get(gateway.url + "/_gw/status", timeout=5).json()["watchdog"]["evaluations"] >= 2)
    text = metrics_text(gateway)
    for name in (
        "gw_inflight",
        "gw_stream_idle_seconds_max",
        "gw_upstream_errors_total",
        "gw_inflight_generating",
        "gw_stream_output_tokens_max",
        "gw_watchdog_alarms_total",
        "gw_watchdog_alarm_active",
    ):
        assert f"# TYPE {name} " in text
    for rule in RULES:
        assert f'gw_watchdog_alarm_active{{rule="{rule}"}} 0' in text
    start = [line for line in gateway.log_lines() if line["ev"] == "start"][0]
    assert set(start["watchdog"]) == set(RULES)


def test_nobytes_is_raised_and_lifted_while_the_stream_runs_on_untouched(make_gateway):
    gateway = make_gateway(**FAST)
    result = run_stream(gateway, "x MODE:gap=2.0 MODE:after=2 MODE:ntok=6", "nb-1")
    assert wait_for(lambda: alarm_lines(gateway, "firing", "NOBYTES"))
    firing = alarm_lines(gateway, "firing", "NOBYTES")[0]
    assert firing["rid"] == "nb-1" and firing["silent_s"] >= 0.6
    assert 'gw_watchdog_alarm_active{rule="NOBYTES"} 1' in metrics_text(gateway)
    assert 'gw_watchdog_alarms_total{rule="NOBYTES"} 1' in metrics_text(gateway)
    assert not result["done"].is_set(), "the alarm did not end the stream"
    assert result["done"].wait(15) and "error" not in result
    # the stream is complete: all six tokens and a regular end
    assert result["status"] == 200 and result["body"].rstrip().endswith(b"data: [DONE]")
    assert result["body"].count(b'"content"') >= 6
    assert gateway.wait_for_event("nb-1", "end")["reason"] == "ok"
    assert wait_for(lambda: alarm_lines(gateway, "resolved", "NOBYTES"))
    assert 'gw_watchdog_alarm_active{rule="NOBYTES"} 0' in metrics_text(gateway)


def test_runaway_is_raised_on_the_token_count_and_the_stream_is_not_cut(make_gateway):
    gateway = make_gateway(**FAST, watchdog_runaway_tokens=12)
    result = run_stream(gateway, "x MODE:slow=0.05 MODE:ntok=60", "ru-1")
    assert wait_for(lambda: alarm_lines(gateway, "firing", "RUNAWAY"))
    assert alarm_lines(gateway, "firing", "RUNAWAY")[0]["tokens"] > 12
    assert result["done"].wait(30) and result["status"] == 200
    assert result["body"].count(b'"delta"') >= 60, "every token arrived"
    assert wait_for(lambda: alarm_lines(gateway, "resolved", "RUNAWAY"))


def test_stall_is_raised_when_the_engine_reports_nothing_running_and_lifted_when_it_does(make_gateway, engine_stub):
    engine_stub.running_override = 0
    gateway = make_gateway(**FAST, engine_metrics_url=engine_stub.url + "/metrics")
    assert httpx.get(gateway.url + "/_gw/status", timeout=5).json()["watchdog"]["rules"]["STALL"]["armed"] is True
    result = run_stream(gateway, "x MODE:slow=0.2 MODE:ntok=25", "st-1")
    assert wait_for(lambda: alarm_lines(gateway, "firing", "STALL"), 8)
    assert 'gw_watchdog_alarm_active{rule="STALL"} 1' in metrics_text(gateway)
    assert not result["done"].is_set()
    engine_stub.running_override = None  # the stub counts its real in-flight requests again: 1 while the stream runs
    assert wait_for(lambda: alarm_lines(gateway, "resolved", "STALL"), 8)
    assert result["done"].wait(30) and result["status"] == 200 and result["body"].rstrip().endswith(b"data: [DONE]")
    status = httpx.get(gateway.url + "/_gw/status", timeout=5).json()["watchdog"]["engine"]
    assert status["configured"] is True and status["error"] is None


def test_stall_stays_quiet_when_the_engine_is_unreachable(make_gateway, engine_stub):
    # nothing listens on this port: the probe fails, STALL is unknown, no alarm and no crash
    import socket

    sock = socket.socket()
    sock.bind(("127.0.0.1", 0))
    port = sock.getsockname()[1]
    sock.close()
    gateway = make_gateway(**FAST, engine_metrics_url=f"http://127.0.0.1:{port}/metrics")
    result = run_stream(gateway, "x MODE:slow=0.2 MODE:ntok=10", "un-1")
    assert result["done"].wait(30) and result["status"] == 200
    assert wait_for(lambda: httpx.get(gateway.url + "/_gw/status", timeout=5).json()["watchdog"]["engine"]["error"])
    assert not alarm_lines(gateway, rule="STALL")
    assert [line for line in gateway.log_lines() if line["ev"] == "watchdog_engine_unreachable"]


def test_upstream_is_raised_by_real_5xx_answers_and_lifted_when_the_window_passes(make_gateway):
    gateway = make_gateway(**FAST, watchdog_upstream_window_s=1.5)
    for index in range(6):
        response = httpx.post(
            gateway.url + "/v1/chat/completions",
            content=chat_body("x MODE:http=502", stream=False),
            headers={"Content-Type": "application/json", "X-Request-Id": f"up-{index}"},
            timeout=10,
        )
        assert response.status_code == 502
    assert wait_for(lambda: alarm_lines(gateway, "firing", "UPSTREAM"))
    entry = alarm_lines(gateway, "firing", "UPSTREAM")[0]
    assert entry["failed"] >= 5 and entry["rate"] > 0.05
    assert wait_for(lambda: alarm_lines(gateway, "resolved", "UPSTREAM"), 10)


def test_upstream_counts_streams_that_break_in_the_middle(make_gateway):
    gateway = make_gateway(**FAST, watchdog_upstream_window_s=60)
    for index in range(5):
        stream_events(gateway.url, "x MODE:fin MODE:after=1 MODE:ntok=4", f"mid-{index}")
    assert wait_for(lambda: alarm_lines(gateway, "firing", "UPSTREAM"))
    assert 'gw_upstream_errors_total{kind="closed_mid_message",stage="read"} 5' in metrics_text(gateway)


def test_a_quiet_healthy_gateway_raises_nothing(make_gateway):
    gateway = make_gateway(**FAST, watchdog_runaway_tokens=1000)
    for index in range(8):
        stream_events(gateway.url, "x MODE:ntok=5", f"ok-{index}")
    time.sleep(0.5)
    assert not alarm_lines(gateway)


def test_shutdown_stops_the_watchdog_cleanly(make_gateway):
    gateway = make_gateway(**FAST)
    assert wait_for(lambda: httpx.get(gateway.url + "/_gw/status", timeout=5).json()["watchdog"]["evaluations"] >= 1)
    gateway.stop()
    assert gateway.stopped.is_set()
    assert not [line for line in gateway.log_lines() if line["ev"] == "watchdog_error"]
