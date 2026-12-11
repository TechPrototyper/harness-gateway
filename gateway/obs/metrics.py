"""Prometheus text metrics without extra dependencies.

Counters are kept here; gauges that mirror live state (in-flight requests, longest stream
silence) are computed from the request registry at scrape time.
"""

from __future__ import annotations

import threading
from collections import defaultdict
from typing import TYPE_CHECKING, Final

if TYPE_CHECKING:
    from gateway.obs.watchdog import Watchdog
    from gateway.transport.registry import Registry

_HELP: Final = {
    "gw_requests_total": ("counter", "Finished requests by status class and outcome."),
    "gw_upstream_errors_total": ("counter", "Upstream failures by stage and kind."),
    "gw_client_gone_total": ("counter", "Requests ended because the client left."),
    "gw_bytes_total": ("counter", "Body bytes relayed, by direction (up = to upstream, down = to client)."),
    "gw_heartbeats_total": ("counter", "SSE heartbeat comments sent."),
    "gw_toolguard_total": ("counter", "Tool guard decisions on answers with tool calls (pass, repair, retry, reject)."),
    "gw_toolguard_faults_total": ("counter", "Faults the tool guard found in tool calls, by kind."),
    "gw_jsonguard_total": ("counter", "Requests worked on by the JSON guard, by outcome (valid, repaired, retried, failed)."),
    "gw_jsonguard_retries_total": ("counter", "Retries the JSON guard asked the engine for."),
    "gw_loopguard_detections_total": ("counter", "Destructive loops the loop guard found, by rule and mode (observe, enforce)."),
    "gw_loopguard_breaks_total": (
        "counter",
        "Loops the loop guard ended (mode enforce: final turn without tools, or end of the stream), by rule.",
    ),
    "gw_loopguard_final_turn_calls_removed_total": (
        "counter",
        "Tool calls removed from the answers of final turns (the engine called a tool in spite of tool_choice none).",
    ),
    "gw_route_decisions_total": ("counter", "Router decisions (shadow), by mode, scope, stage and whether it would have redirected."),
    "gw_inject_total": ("counter", "Injection stage outcomes (ledger_hit, injected, none, unavailable, taint_unrecorded, error)."),
    "gw_protocol_total": ("counter", "Chat requests that got the working protocol block."),
    "gw_escalation_total": ("counter", "Cloud escalation decisions of the guard (AP-16), by decision and reason class."),
    "gw_inflight": ("gauge", "Requests currently in flight."),
    "gw_stream_idle_seconds_max": ("gauge", "Longest time since the last upstream byte over all open responses."),
    "gw_inflight_generating": ("gauge", "Generation requests (chat, completions, responses) the upstream is working on."),
    "gw_stream_output_tokens_max": ("gauge", "Most output tokens (chunk count, lower bound) of any open stream."),
    "gw_watchdog_alarms_total": ("counter", "Watchdog alarms raised, by rule (STALL, NOBYTES, RUNAWAY, UPSTREAM)."),
    "gw_watchdog_alarm_active": ("gauge", "Watchdog alarms firing right now, by rule."),
    "gw_draining": ("gauge", "1 while the gateway drains (SIGTERM), else 0."),
}


def _label_text(labels: tuple[tuple[str, str], ...]) -> str:
    if not labels:
        return ""
    return "{" + ",".join(f'{key}="{value}"' for key, value in labels) + "}"


class Metrics:
    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._counters: dict[str, dict[tuple[tuple[str, str], ...], float]] = defaultdict(dict)

    def inc(self, name: str, amount: float = 1, **labels: str) -> None:
        key = tuple(sorted((k, str(v)) for k, v in labels.items()))
        with self._lock:
            series = self._counters[name]
            series[key] = series.get(key, 0) + amount

    def value(self, name: str, **labels: str) -> float:
        key = tuple(sorted((k, str(v)) for k, v in labels.items()))
        with self._lock:
            return self._counters.get(name, {}).get(key, 0)

    def total(self, name: str) -> float:
        with self._lock:
            return sum(self._counters.get(name, {}).values())

    def render(self, registry: Registry, watchdog: Watchdog | None = None) -> str:
        gauges = {
            "gw_inflight": float(registry.inflight()),
            "gw_inflight_generating": float(registry.generating()),
            "gw_stream_idle_seconds_max": registry.max_idle_seconds(),
            "gw_stream_output_tokens_max": float(registry.max_stream_tokens()),
            "gw_draining": 1.0 if registry.draining else 0.0,
        }
        active = watchdog.active_by_rule() if watchdog is not None else {}
        lines: list[str] = []
        with self._lock:
            counters = {name: dict(series) for name, series in self._counters.items()}
        for name in sorted(_HELP):
            kind, text = _HELP[name]
            lines.append(f"# HELP {name} {text}")
            lines.append(f"# TYPE {name} {kind}")
            if name in gauges:
                lines.append(f"{name} {gauges[name]:g}")
                continue
            if name == "gw_watchdog_alarm_active":
                for rule, count in sorted(active.items()):
                    lines.append(f'{name}{{rule="{rule}"}} {count}')
                if not active:
                    lines.append(f"{name} 0")
                continue
            if name == "gw_watchdog_alarm_active":
                for rule, count in sorted(active.items()):
                    lines.append(f'{name}{{rule="{rule}"}} {count}')
                if not active:
                    lines.append(f"{name} 0")
                continue
            series = counters.get(name, {})
            if not series:
                lines.append(f"{name} 0")
            for labels, value in sorted(series.items()):
                lines.append(f"{name}{_label_text(labels)} {value:g}")
        return "\n".join(lines) + "\n"
