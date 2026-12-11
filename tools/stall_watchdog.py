#!/usr/bin/env python3
"""Stall watchdog for runs outside the cluster (port of an earlier private stall watchdog).

Background: on 2026-12-10 a run stalled silently for 2 h 13 min. The gateway has the same four alarms
in-process (``gateway/obs/watchdog.py``) and as rules for the metrics environment
(``deploy/alerts/gateway-rules.yaml``). This script is for the cases where neither runs: a laptop, an
eval run next to the engine, a first look at a gateway on a workstation. It only reads.

READ-ONLY: HTTP GETs on the gateway (``/_gw/status``, ``/_gw/metrics``) and on the engine's ``/metrics``,
plus its own log files. It never touches the gateway, a runner or an engine, and it never aborts anything.

Alert conditions (N = STALL_MIN, default 10 minutes):
  STALL      generations are in flight at the gateway, the engine reports 0 running for N minutes
             (rolling window, >= 70 % of the samples; one foreign probe now and then does not hide it)
  NOBYTES    an open stream (or a stream request still waiting for its headers) delivered no byte for
             NOBYTES_MIN minutes (default 15)
  RUNAWAY    one stream passed RUNAWAY_TOKENS output tokens (default 150000); report only
  UPSTREAM   more than UPSTREAM_RATE (default 5 %) of the requests that reached the upstream failed within
             UPSTREAM_WINDOW_MIN minutes (default 10), at least UPSTREAM_MIN_REQUESTS (default 5) of them
  NOPROGRESS requests in flight, but the engine's success counter did not move for NOPROGRESS_MIN minutes
             (default 120)
  ENGINEDOWN the engine metrics are unreachable for 3 polls in a row
  GATEWAYDOWN the gateway status is unreachable for 3 polls in a row
Alert = macOS notification (osascript, optional) + a line in logs/stall-alerts.log. Repeats every
REALERT_MIN minutes while the condition holds and logs RESOLVED when it clears. Every threshold is an alarm
level; none of them is a limit on a request.

env: GATEWAY_URL (http://127.0.0.1:8080)  ENGINE_URL (empty: STALL/NOPROGRESS/ENGINEDOWN off)
     KEY_FILE (~/.config/harness-gateway/secrets/fn.key, bearer key for the engine)  POLL_S (60)  STALL_MIN (10)
     NOBYTES_MIN (15)  RUNAWAY_TOKENS (150000)  UPSTREAM_RATE (0.05)  UPSTREAM_WINDOW_MIN (10)
     UPSTREAM_MIN_REQUESTS (5)  NOPROGRESS_MIN (120)  REALERT_MIN (30)  NOTIFY (1)
     LOGDIR (<repo>/build/watchdog-logs; never under the system tmp directory)
usage: stall_watchdog.py            run forever
       stall_watchdog.py --once     one poll, print the sample as JSON
       stall_watchdog.py --selftest raise a test alert (notification + log line)
"""

import json
import os
import re
import subprocess
import sys
import time
import urllib.request

HERE = os.path.dirname(os.path.abspath(__file__))


def _env_float(name, default):
    return float(os.environ.get(name, default))


LOGDIR = os.path.expanduser(os.environ.get("LOGDIR", os.path.join(HERE, "..", "build", "watchdog-logs")))
GATEWAY_URL = os.environ.get("GATEWAY_URL", "http://127.0.0.1:8080").rstrip("/")
ENGINE_URL = os.environ.get("ENGINE_URL", "").rstrip("/")
KEY_FILE = os.path.expanduser(os.environ.get("KEY_FILE", "~/.config/harness-gateway/secrets/fn.key"))
POLL_S = _env_float("POLL_S", 60)
STALL_MIN = _env_float("STALL_MIN", 10)
NOBYTES_MIN = _env_float("NOBYTES_MIN", 15)
RUNAWAY_TOKENS = int(_env_float("RUNAWAY_TOKENS", 150_000))
UPSTREAM_RATE = _env_float("UPSTREAM_RATE", 0.05)
UPSTREAM_WINDOW_MIN = _env_float("UPSTREAM_WINDOW_MIN", 10)
UPSTREAM_MIN_REQUESTS = int(_env_float("UPSTREAM_MIN_REQUESTS", 5))
NOPROGRESS_MIN = _env_float("NOPROGRESS_MIN", 120)
REALERT_MIN = _env_float("REALERT_MIN", 30)
NOTIFY = os.environ.get("NOTIFY", "1") == "1"

STALL_IDLE_SHARE = 0.7
_FORBIDDEN_LOG_ROOTS = tuple(sorted({"/" + "tmp", "/private/" + "tmp", "/var/" + "tmp", "/private/var/" + "tmp"}))


def now_s(t=None):
    t = t or time.time()
    return time.strftime("%Y-%m-%d %H:%M:%S", time.localtime(t))


def _log_dir_ok():
    real = os.path.realpath(LOGDIR)
    return not any(real == root or real.startswith(root + os.sep) for root in _FORBIDDEN_LOG_ROOTS)


def wlog(name, line):
    if not _log_dir_ok():
        sys.stderr.write("stall_watchdog: LOGDIR must not be under the system tmp directory: %s\n" % LOGDIR)
        return
    try:
        os.makedirs(LOGDIR, exist_ok=True)
        with open(os.path.join(LOGDIR, name), "a", encoding="utf-8") as f:
            f.write("%s %s\n" % (now_s(), line))
    except OSError:
        pass


def notify(title, text):
    if not NOTIFY:
        return

    def esc(s):
        return s.replace("\\", "\\\\").replace('"', '\\"')

    try:
        subprocess.run(
            ["osascript", "-e", 'display notification "%s" with title "%s" sound name "Basso"' % (esc(text), esc(title))],
            timeout=15,
            capture_output=True,
        )
    except Exception as e:  # noqa: BLE001 - a missing osascript must not stop the watchdog
        wlog("watchdog.log", "notification failed: %r" % (e,))


# ------------------------------------------------------------------ sampling (read-only)
def http_get(url, headers=None, timeout=10):
    req = urllib.request.Request(url, headers=headers or {})
    with urllib.request.urlopen(req, timeout=timeout) as r:  # a poll of the watchdog, never the data path
        return r.read().decode("utf-8", "replace")


_METRIC_LINE = re.compile(r"^([A-Za-z_:][A-Za-z0-9_:]*)(\{[^}]*\})?\s+(\S+)$")
_LABEL = re.compile(r'(\w+)="((?:[^"\\]|\\.)*)"')


def parse_metrics(text):
    """Prometheus text page -> list of (name, labels dict, value)."""
    rows = []
    for line in text.splitlines():
        m = _METRIC_LINE.match(line.strip())
        if not m or line.startswith("#"):
            continue
        try:
            value = float(m.group(3))
        except ValueError:
            continue
        rows.append((m.group(1), dict(_LABEL.findall(m.group(2) or "")), value))
    return rows


def request_counts(rows):
    """(finished requests that reached the upstream, failed ones) from ``gw_requests_total``."""
    finished = failed = 0.0
    for name, labels, value in rows:
        if name != "gw_requests_total":
            continue
        outcome = labels.get("outcome", "")
        if outcome == "ok":
            finished += value
            if labels.get("status") == "5xx":
                failed += value
        elif outcome.startswith("upstream"):
            finished += value
            failed += value
    return finished, failed


def sample_engine():
    try:
        key = open(KEY_FILE).read().strip()
    except OSError:
        key = ""
    txt = http_get(ENGINE_URL + "/metrics", {"Authorization": "Bearer " + key} if key else {})
    run = wait = succ = 0.0
    for name, _labels, value in parse_metrics(txt):
        if name in ("vllm:num_requests_running", "llamacpp:requests_processing"):
            run += value
        elif name == "vllm:num_requests_waiting":
            wait += value
        elif name == "vllm:request_success_total":
            succ += value
    return {"running": run, "waiting": wait, "success_total": succ}


def sample_gateway():
    status = json.loads(http_get(GATEWAY_URL + "/_gw/status", timeout=5))
    rows = parse_metrics(http_get(GATEWAY_URL + "/_gw/metrics", timeout=5))
    finished, failed = request_counts(rows)
    return {"active": status.get("transport", {}).get("active", []), "finished": finished, "failed": failed}


def take_sample():
    s = {"t": time.time(), "gateway": None, "gateway_err": None, "engine": None, "engine_err": None}
    try:
        s["gateway"] = sample_gateway()
    except Exception as e:  # noqa: BLE001
        s["gateway_err"] = repr(e)[:150]
    if ENGINE_URL:
        try:
            s["engine"] = sample_engine()
        except Exception as e:  # noqa: BLE001
            s["engine_err"] = repr(e)[:150]
    return s


# ------------------------------------------------------------------ evaluation (pure function, unit-tested)
class State:
    def __init__(self):
        self.since = {}
        self.last_alert = {}
        self.firing = {}
        self.succ = None
        self.succ_t = None
        self.engine_fail = 0
        self.gateway_fail = 0
        self.hist = []  # STALL window: (t, generations in flight, engine idle)
        self.outcomes = []  # UPSTREAM window: (t, finished, failed), cumulative


def generating(active):
    """Active entries that the upstream is working on (forwarded generation requests)."""
    return [a for a in active if a.get("forward_after_s") is not None and a.get("path", "").split("?")[0].rstrip("/").endswith(("/completions", "/responses", "/messages"))]


def evaluate(st, s, now=None):
    """Returns a list of (kind, key, message); kind is ALERT or RESOLVED. Reports only, never acts."""
    now = now or s["t"]
    ev = []
    cond = {}
    msg = {}
    gw = s.get("gateway")
    active = gw["active"] if gw else []
    gens = generating(active)

    st.gateway_fail = st.gateway_fail + 1 if s.get("gateway_err") else 0
    cond["GATEWAYDOWN"] = st.gateway_fail >= 3
    msg["GATEWAYDOWN"] = "Gateway nicht erreichbar (%d Abfragen in Folge): %s" % (st.gateway_fail, s.get("gateway_err"))
    st.engine_fail = st.engine_fail + 1 if s.get("engine_err") else 0
    cond["ENGINEDOWN"] = st.engine_fail >= 3
    msg["ENGINEDOWN"] = "Engine nicht erreichbar (%d Abfragen in Folge): %s" % (st.engine_fail, s.get("engine_err"))

    e = s.get("engine")
    if e and gw:
        # rolling window: tiny foreign requests may show up as running=1 now and then, so the condition is
        # "window of STALL_MIN minutes is covered, generations were in flight in every sample and >= 70 % of
        # the samples show running == 0"
        w = STALL_MIN * 60
        st.hist.append((now, len(gens) > 0, e["running"] == 0))
        old = [h for h in st.hist if now - h[0] >= w]
        st.hist = ([old[-1]] if old else []) + [h for h in st.hist if now - h[0] < w]  # keep one anchor older than the window
        win = [h for h in st.hist if now - h[0] <= w]
        covered = bool(old)
        cond["STALL"] = covered and all(h[1] for h in win) and sum(1 for h in win if h[2]) >= STALL_IDLE_SHARE * len(win)
        msg["STALL"] = (
            "%d Generierungen offen am Gateway, aber die Engine meldet seit >= %g min (fast) durchgehend 0 laufende "
            "Anfragen (waiting=%d). Verbindung zur Engine vermutlich tot." % (len(gens), STALL_MIN, e["waiting"])
        )
        if st.succ is None or e["success_total"] != st.succ:
            st.succ, st.succ_t = e["success_total"], now
        cond["NOPROGRESS"] = len(gens) > 0 and (now - st.succ_t) >= NOPROGRESS_MIN * 60
        msg["NOPROGRESS"] = "%d Generierungen offen, aber die Engine hat seit %g min keine Anfrage abgeschlossen." % (len(gens), NOPROGRESS_MIN)

    if gw:
        limit = NOBYTES_MIN * 60
        silent = [
            a
            for a in active
            if a.get("since_last_byte_s") is not None
            and a["since_last_byte_s"] >= limit
            and ((a.get("state") == "streaming" and a.get("sse")) or (a.get("state") == "wait_headers" and a.get("stream_requested")))
        ]
        cond["NOBYTES"] = bool(silent)
        msg["NOBYTES"] = "%d offene Streams ohne ein Byte seit >= %g min (längster: %s, %ds)" % (
            len(silent),
            NOBYTES_MIN,
            silent[0]["request_id"] if silent else "-",
            max((a["since_last_byte_s"] for a in silent), default=0),
        )
        runaway = [a for a in active if a.get("state") == "streaming" and a.get("output_tokens_est", 0) > RUNAWAY_TOKENS]
        cond["RUNAWAY"] = bool(runaway)
        msg["RUNAWAY"] = "%d Streams über %d Ausgabetoken (höchster: %s mit %d). Verdacht auf Wiederholungsschleife; nur Meldung." % (
            len(runaway),
            RUNAWAY_TOKENS,
            runaway[0]["request_id"] if runaway else "-",
            max((a["output_tokens_est"] for a in runaway), default=0),
        )
        window = UPSTREAM_WINDOW_MIN * 60
        if st.outcomes and gw["finished"] < st.outcomes[-1][1]:
            st.outcomes = []  # the gateway restarted: its counters began again
        st.outcomes.append((now, gw["finished"], gw["failed"]))
        while len(st.outcomes) > 1 and now - st.outcomes[1][0] >= window:
            st.outcomes.pop(0)
        done = gw["finished"] - st.outcomes[0][1]
        bad = gw["failed"] - st.outcomes[0][2]
        cond["UPSTREAM"] = done >= UPSTREAM_MIN_REQUESTS and done > 0 and bad / done > UPSTREAM_RATE
        msg["UPSTREAM"] = "%d von %d Anfragen endeten in den letzten %g min mit einem Fehler des Upstreams (Schwelle %.0f %%)." % (
            bad, done, UPSTREAM_WINDOW_MIN, UPSTREAM_RATE * 100
        )

    for k, c in cond.items():
        if c:
            st.since.setdefault(k, now)
            if now - st.last_alert.get(k, 0) >= REALERT_MIN * 60 or k not in st.firing:
                st.last_alert[k] = now
                st.firing[k] = True
                ev.append(("ALERT", k, msg[k]))
        else:
            st.since.pop(k, None)
            if st.firing.pop(k, None):
                ev.append(("RESOLVED", k, "Bedingung %s nicht mehr erfüllt" % k))
    return ev


def emit(kind, key, text):
    wlog("stall-alerts.log", "%s %s %s" % (kind, key, text))
    wlog("watchdog.log", "%s %s %s" % (kind, key, text))
    notify("Gateway %s: %s" % (kind, key), text)


def main():
    if "--selftest" in sys.argv:
        emit("ALERT", "SELFTEST", "Selbsttest des Watchdogs (kein echter Alarm)")
        print("selftest alert written to", os.path.abspath(os.path.join(LOGDIR, "stall-alerts.log")))
        return
    if "--once" in sys.argv:
        print(json.dumps(take_sample(), indent=1))
        return
    st = State()
    last_hb = 0
    wlog("watchdog.log", "start pid=%d poll=%gs stall=%gmin gateway=%s engine=%s" % (os.getpid(), POLL_S, STALL_MIN, GATEWAY_URL, ENGINE_URL or "-"))
    while True:
        try:
            s = take_sample()
            for kind, key, text in evaluate(st, s):
                emit(kind, key, text)
            if time.time() - last_hb >= 600:
                last_hb = time.time()
                e = s.get("engine") or {}
                gw = s.get("gateway")
                wlog(
                    "watchdog.log",
                    "ok active=%s engine_running=%s waiting=%s since=%s gateway_err=%s engine_err=%s"
                    % (
                        len(gw["active"]) if gw else "n/a",
                        e.get("running"),
                        e.get("waiting"),
                        {k: int(time.time() - t) for k, t in st.since.items()},
                        s.get("gateway_err"),
                        s.get("engine_err"),
                    ),
                )
        except Exception as e:  # noqa: BLE001 - the watchdog itself must never die silently
            wlog("watchdog.log", "poll error: %r" % (e,))
        time.sleep(POLL_S)


if __name__ == "__main__":
    main()
