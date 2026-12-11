"""In-process watchdog (DESIGN.md (b), alarm table; AP-03).

The watchdog reads the request registry (four points in time per request, token estimate) and, if an
engine metrics page is configured, the number of requests the engine is running. It raises four alarms:

* **STALL**     the gateway has generations in flight, the engine reports 0 running for ``stall_s``
                (default 10 min). The case of 10 December: the connection to the engine was dead while
                the runner waited.
* **NOBYTES**   one open stream delivers no upstream byte for ``nobytes_s`` (default 15 min). The engine
                hangs behind a living connection; TCP keepalive does not see that.
* **RUNAWAY**   one stream passes ``runaway_tokens`` output tokens (default 150 000). A hint that a human
                should look, and nothing else: a token count says how much was produced, not whether it is
                a loop. It is never a reason to end a stream. Whether a generation is a destructive loop is
                decided by the loop guard (``gateway.stages.loopguard``) from rules about the content
                (the same tool step again and again, text repeating word for word); a long answer that
                keeps saying something new passes the loop guard and merely raises this alarm.
* **UPSTREAM**  more than 5 % of the requests that reached the upstream failed within ``upstream_window_s``
                (default 10 min): LiteLLM or an engine is disturbed.

Hard rule: **the watchdog only reports.** It holds no reference to a connection, a task or a scope of a
request. It cannot end, cancel, slow down or alter a request; it reads and it writes log lines and metrics.
Nothing in this module is a limit on a generation: the thresholds are alarm levels. There is no token limit
anywhere in the gateway, and RUNAWAY must not become one: the only stage that ends a generation is the loop
guard, by rule and never by size.

Alarms are log lines (``alarm``, ``state`` firing or resolved, content-free), counters and gauges
(``gw_watchdog_alarms_total``, ``gw_watchdog_alarm_active``) and the ``watchdog`` section of ``/_gw/status``.
A firing alarm repeats after ``realert_s``; when the condition clears, a resolved line follows.

The engine probe never blocks the loop: it runs as its own task, and the evaluation uses the last answer
as long as it is fresh. A probe that hangs makes STALL unknown, never an alarm.
"""

from __future__ import annotations

import asyncio
import contextlib
import time
from collections import deque
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any, Final
from urllib.parse import urlsplit

from gateway.transport.upstream import UpstreamClient, classify_upstream_error

if TYPE_CHECKING:
    from gateway.config import Settings
    from gateway.obs.log import EventLog
    from gateway.obs.metrics import Metrics
    from gateway.transport.registry import Registry

RULES: Final[tuple[str, ...]] = ("STALL", "NOBYTES", "RUNAWAY", "UPSTREAM")

#: Metric names that tell how many requests an engine is running (vLLM, llama.cpp server).
ENGINE_RUNNING_METRICS: Final = ("vllm:num_requests_running", "llamacpp:requests_processing")

#: Share of the samples in the STALL window that must show an idle engine. Foreign requests (health
#: probes of other hosts) make the engine show 1 now and then; the 10 December script used the same 70 %.
STALL_IDLE_SHARE: Final = 0.7


@dataclass(frozen=True, slots=True)
class WatchdogConfig:
    poll_s: float = 30.0
    stall_s: float = 600.0
    nobytes_s: float = 900.0
    runaway_tokens: int = 150_000
    upstream_window_s: float = 600.0
    #: failure rate above which UPSTREAM fires (DESIGN.md (b): 5 %)
    upstream_rate: float = 0.05
    #: fewer finished requests than this in the window say nothing about a rate
    upstream_min_requests: int = 5
    realert_s: float = 1_800.0

    @classmethod
    def from_settings(cls, settings: Settings) -> WatchdogConfig:
        return cls(
            poll_s=settings.watchdog_poll_s,
            stall_s=settings.watchdog_stall_s,
            nobytes_s=settings.watchdog_nobytes_s,
            runaway_tokens=settings.watchdog_runaway_tokens,
            upstream_window_s=settings.watchdog_upstream_window_s,
            realert_s=settings.watchdog_realert_s,
        )

    @property
    def engine_sample_max_age_s(self) -> float:
        """An engine answer older than this is not used (the probe hangs or the engine is unreachable)."""
        return max(3 * self.poll_s, 1.0)


@dataclass(frozen=True, slots=True)
class Condition:
    """One thing that is wrong right now. ``key`` identifies it across evaluations."""

    rule: str
    key: str
    message: str
    fields: dict[str, Any]


def parse_engine_running(text: str) -> float | None:
    """Sum of the running-request gauges in a Prometheus text page. None if the page has none."""
    total = 0.0
    found = False
    for line in text.splitlines():
        if line.startswith("#"):
            continue
        for name in ENGINE_RUNNING_METRICS:
            if line.startswith(name) and line[len(name) : len(name) + 1] in {"{", " "}:
                try:
                    total += float(line.rsplit(" ", 1)[1])
                except (IndexError, ValueError):
                    continue
                found = True
    return total if found else None


class EngineProbe:
    """Reads the engine's metrics page. No time limit anywhere; the caller never waits for it."""

    def __init__(self, settings: Settings) -> None:
        assert settings.engine_metrics_url is not None
        parts = urlsplit(settings.engine_metrics_url)
        origin = f"{parts.scheme}://{parts.netloc}"
        self._target = (parts.path or "/") + (f"?{parts.query}" if parts.query else "")
        self._client = UpstreamClient(settings.model_copy(update={"upstream_url": origin}))
        self._key_file = (
            Path(settings.secrets_dir) / settings.engine_metrics_key if settings.engine_metrics_key else None
        )

    def _headers(self) -> list[tuple[bytes, bytes]]:
        headers = [(b"accept", b"text/plain"), (b"accept-encoding", b"identity"), (b"connection", b"close")]
        if self._key_file is not None:
            try:
                key = self._key_file.read_text(encoding="utf-8").strip()
            except OSError:
                key = ""
            if key:
                headers.append((b"authorization", b"Bearer " + key.encode("latin-1", "ignore")))
        return headers

    async def running(self) -> float:
        """Requests the engine runs right now. Raises on any failure; the watchdog records the class only."""
        response = await self._client.open("GET", self._target, self._headers(), None)
        try:
            body = await response.aread()
        finally:
            await response.aclose()
        if response.status != 200:
            raise RuntimeError(f"engine metrics page answered HTTP {response.status}")
        value = parse_engine_running(body.decode("utf-8", "replace"))
        if value is None:
            raise RuntimeError("engine metrics page has no running-requests gauge")
        return value

    async def aclose(self) -> None:
        await self._client.aclose()


class Watchdog:
    def __init__(
        self,
        registry: Registry,
        log: EventLog,
        metrics: Metrics | None = None,
        config: WatchdogConfig | None = None,
        *,
        engine_probe: Callable[[], Any] | None = None,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        self.registry = registry
        self.log = log
        self.metrics = metrics
        self.config = config or WatchdogConfig()
        #: ``async def probe() -> float``: running requests on the engine; None disables STALL
        self._probe = engine_probe
        self._clock = clock
        self._task: asyncio.Task[None] | None = None
        self._probe_task: asyncio.Task[float] | None = None
        #: (time, running) of the last successful probe
        self._engine: tuple[float, float] | None = None
        self._engine_error: str | None = None
        self._engine_failures = 0
        #: STALL window: (time, generations in flight, engine idle)
        self._stall: deque[tuple[float, bool, bool]] = deque()
        #: UPSTREAM window: (time, finished, failed), cumulative counters
        self._outcomes: deque[tuple[float, int, int]] = deque()
        self._firing: dict[str, Condition] = {}
        self._last_alert: dict[str, float] = {}
        self.evaluations = 0
        self.last_evaluation: float | None = None

    # ------------------------------------------------------------------ lifecycle

    def start(self) -> None:
        if self._task is None:
            self._task = asyncio.get_running_loop().create_task(self._run(), name="gateway-watchdog")

    async def stop(self) -> None:
        for task in (self._task, self._probe_task):
            if task is not None:
                task.cancel()
        for task in (self._task, self._probe_task):
            if task is not None:
                with contextlib.suppress(asyncio.CancelledError, Exception):
                    await task
        self._task = self._probe_task = None

    async def _run(self) -> None:
        while True:
            try:
                self.tick()
            except Exception as exc:  # noqa: BLE001 - the watchdog itself must never die silently
                self.log.emit("watchdog_error", "-", cls=type(exc).__name__, err=repr(exc)[:200])
            await asyncio.sleep(self.config.poll_s)

    def tick(self) -> list[Condition]:
        """One round: collect the last probe answer, start the next probe, evaluate."""
        self._collect_probe()
        if self._probe is not None and self._probe_task is None:
            self._probe_task = asyncio.get_running_loop().create_task(self._probe(), name="gateway-watchdog-probe")
        return self.evaluate()

    def _collect_probe(self) -> None:
        task = self._probe_task
        if task is None or not task.done():
            return  # still running: the evaluation uses the last answer while it is fresh
        self._probe_task = None
        try:
            value = task.result()
        except asyncio.CancelledError:
            return
        except Exception as exc:  # noqa: BLE001 - recorded, never raised
            self._engine_failures += 1
            error = classify_upstream_error(exc).kind if not isinstance(exc, RuntimeError) else str(exc)
            if error != self._engine_error:
                self.log.emit("watchdog_engine_unreachable", "-", cls=type(exc).__name__, kind=error)
            self._engine_error = error
            return
        if self._engine_error is not None:
            self.log.emit("watchdog_engine_reachable", "-")
        self.record_engine_sample(value)

    def record_engine_sample(self, running: float, now: float | None = None) -> None:
        """Note how many requests the engine runs right now (the probe calls this; tests may too)."""
        self._engine_error = None
        self._engine = (self._clock() if now is None else now, running)

    # ------------------------------------------------------------------ evaluation

    def evaluate(self, now: float | None = None) -> list[Condition]:
        """Check all four rules, raise and resolve alarms. Returns the conditions that hold now."""
        now = self._clock() if now is None else now
        conditions = [*self._stall_conditions(now), *self._nobytes(now), *self._runaway(), *self._upstream(now)]
        self._apply(conditions, now)
        self.evaluations += 1
        self.last_evaluation = now
        return conditions

    def _stall_conditions(self, now: float) -> list[Condition]:
        cfg = self.config
        engine = self._engine
        if self._probe is None or engine is None or now - engine[0] > cfg.engine_sample_max_age_s:
            # Engine state unknown: no new statement. An alarm that already fires stays (the engine
            # becoming unreachable is no reason to call a stall over); without one, nothing starts.
            return [self._firing["STALL"]] if "STALL" in self._firing else []
        generating = self.registry.generating()
        if self._stall and now - self._stall[-1][0] > cfg.engine_sample_max_age_s:
            self._stall.clear()  # a gap in the samples: do not claim the time in between was checked
        self._stall.append((now, generating > 0, engine[1] == 0))
        window = cfg.stall_s
        while len(self._stall) > 1 and now - self._stall[1][0] >= window:
            self._stall.popleft()  # keep exactly one sample that is older than the window (its anchor)
        covered = now - self._stall[0][0] >= window
        inside = [s for s in self._stall if now - s[0] <= window]
        if not (covered and inside and all(s[1] for s in inside)):
            return []
        idle = sum(1 for s in inside if s[2])
        if idle < STALL_IDLE_SHARE * len(inside):
            return []
        return [
            Condition(
                "STALL",
                "STALL",
                f"{generating} Generierungen offen, aber die Engine meldet seit mindestens {window:g} s "
                "durchgehend keine laufende Anfrage. Die Verbindung zur Engine ist vermutlich tot.",
                {"inflight": generating, "window_s": window, "engine_running": engine[1]},
            )
        ]

    def _nobytes(self, now: float) -> list[Condition]:
        threshold = self.config.nobytes_s
        found: list[Condition] = []
        for rec in self.registry.active():
            streaming = rec.state == "streaming" and rec.is_sse
            waiting = rec.state == "wait_headers" and rec.stream_requested
            if not (streaming or waiting):
                continue
            silent = now - (rec.m_last_byte if rec.m_last_byte is not None else rec.m_recv)
            if silent >= threshold:
                found.append(
                    Condition(
                        "NOBYTES",
                        f"NOBYTES:{rec.request_id}",
                        f"Offener Stream {rec.request_id} liefert seit {silent:.0f} s kein Byte "
                        "(Engine hängt bei lebender Verbindung?).",
                        {"request_id": rec.request_id, "silent_s": round(silent, 1), "request_state": rec.state},
                    )
                )
        return found

    def _runaway(self) -> list[Condition]:
        """RUNAWAY: an alarm level for a human, not an abort criterion. Ending a loop is the loop guard's decision."""
        limit = self.config.runaway_tokens
        found: list[Condition] = []
        for rec in self.registry.active():
            tokens = rec.output_tokens_estimate
            if rec.state == "streaming" and tokens > limit:
                found.append(
                    Condition(
                        "RUNAWAY",
                        f"RUNAWAY:{rec.request_id}",
                        f"Stream {rec.request_id} hat {tokens} Ausgabetoken überschritten (Schwelle {limit}). "
                        "Nur Meldung, der Stream läuft weiter: Die Tokenzahl ist kein Abbruchkriterium. "
                        "Ob es eine Schleife ist, entscheidet der Loop-Wächter nach Regeln.",
                        {"request_id": rec.request_id, "tokens": tokens, "threshold": limit},
                    )
                )
        return found

    def _upstream(self, now: float) -> list[Condition]:
        cfg = self.config
        finished, failed = self.registry.upstream_outcomes()
        self._outcomes.append((now, finished, failed))
        while len(self._outcomes) > 1 and now - self._outcomes[1][0] >= cfg.upstream_window_s:
            self._outcomes.popleft()
        base_t, base_finished, base_failed = self._outcomes[0]
        done = finished - base_finished
        bad = failed - base_failed
        if done < cfg.upstream_min_requests or done <= 0:
            return []
        rate = bad / done
        if rate <= cfg.upstream_rate:
            return []
        return [
            Condition(
                "UPSTREAM",
                "UPSTREAM",
                f"{bad} von {done} Anfragen ({rate:.0%}) endeten in den letzten {now - base_t:.0f} s mit einem "
                "Fehler des Upstreams. LiteLLM oder eine Engine ist gestört.",
                {"failed": bad, "finished": done, "rate": round(rate, 3), "window_s": round(now - base_t, 1)},
            )
        ]

    # ------------------------------------------------------------------ alarms

    def _apply(self, conditions: list[Condition], now: float) -> None:
        current = {c.key: c for c in conditions}
        for key, cond in current.items():
            is_new = key not in self._firing
            if is_new or now - self._last_alert.get(key, now) >= self.config.realert_s:
                self._last_alert[key] = now
                self.log.emit(
                    "alarm",
                    cond.fields.get("request_id", "-"),
                    state="firing",
                    rule=cond.rule,
                    repeat=not is_new,
                    message=cond.message,
                    **{k: v for k, v in cond.fields.items() if k != "request_id"},
                )
                if is_new and self.metrics is not None:
                    self.metrics.inc("gw_watchdog_alarms_total", rule=cond.rule)
            self._firing[key] = cond
        for key in [k for k in self._firing if k not in current]:
            cond = self._firing.pop(key)
            self._last_alert.pop(key, None)
            self.log.emit(
                "alarm",
                cond.fields.get("request_id", "-"),
                state="resolved",
                rule=cond.rule,
                message=f"Bedingung {cond.rule} nicht mehr erfüllt",
            )

    def active_by_rule(self) -> dict[str, int]:
        counts = dict.fromkeys(RULES, 0)
        for cond in list(self._firing.values()):
            counts[cond.rule] += 1
        return counts

    def snapshot(self) -> dict[str, Any]:
        cfg = self.config
        return {
            "rules": {
                "STALL": {"armed": self._probe is not None, "stall_s": cfg.stall_s},
                "NOBYTES": {"armed": True, "nobytes_s": cfg.nobytes_s},
                "RUNAWAY": {"armed": True, "tokens": cfg.runaway_tokens},
                "UPSTREAM": {
                    "armed": True,
                    "rate": cfg.upstream_rate,
                    "window_s": cfg.upstream_window_s,
                    "min_requests": cfg.upstream_min_requests,
                },
            },
            "poll_s": cfg.poll_s,
            "evaluations": self.evaluations,
            "firing": [{"rule": c.rule, "key": k, "message": c.message} for k, c in self._firing.items()],
            "engine": {
                "configured": self._probe is not None,
                "last_running": self._engine[1] if self._engine else None,
                "last_answer_age_s": round(self._clock() - self._engine[0], 1) if self._engine else None,
                "error": self._engine_error,
                "failures": self._engine_failures,
            },
        }
