"""Run one arm of the eval "Gateway gegen Ist" on one or more suites (AP-20, DESIGN.md (h)).

    python -m eval.run_arm --run 2026-12-12-a --arm N --suites gpqa,ifeval,humaneval,legal \\
        --direct-url http://litellm... --model gpu-b --key-file ~/.config/harness-gateway/secrets/... --data-dir DIR

Arms (T4, T1):

=========  =======================================================================================================
``N``      the incumbent path: straight to LiteLLM, no gateway, nothing added (``--direct-url``)
``Bypass`` through the gateway with ``X-Gateway-Bypass: all`` (T1: the transport core alone must change nothing)
``P``      gateway, only the working protocol (``Disable: inject``, ``Enable: protocol``)
``K``      gateway, only the knowledge injection (``Disable: protocol``, ``Enable: inject``)
``PK``     gateway, both
=========  =======================================================================================================

The old proxy (arm *Alt*, the arms B and D of the paired base eval) already exists as results and is not run again.
``--replica 2`` writes a second run of the same arm (directory ``N-r2``); the pair ``N`` / ``N-r2`` is the noise floor.

What the harness guarantees (acceptance of AP-20):

* **Start check.** The run is refused if the harness scripts, the scripts named with ``--scan`` or the environment carry
  a token limit or a time limit (``eval/preflight.py``). There is no option to skip it. The client has no read timeout.
* **Each item is written at once** (flush and fsync) to ``<suite>.part.jsonl``; a restart skips finished items and never
  rewrites a line. The complete file ``<suite>.jsonl`` appears only when every item is done.
* **Injection errors are attributed by request id.** Every request carries its own ``X-Request-Id``; the harness reads the
  gateway log and counts only the error lines with exactly that id. An item with an injection error is retried, and if it
  stays so, it is recorded with ``inject_error`` and left out of the comparison (it did not measure the arm).
* **Transport errors are never wrong answers.** Connection errors, 5xx, aborted streams, stream error events and a clean
  end without ``finish_reason`` go to ``errors.jsonl``; the item stays open. Answers cut off by the engine (``length``) and
  runaways are recorded with their own ``outcome`` and are counted apart; they carry no verdict.
* **The arm must be what it says.** The gateway's ``X-Gateway-Applied`` is compared with the arm; a mismatch stops the run.

Exit codes: 0 all items done, 3 items still open, 4 start check refused, 5 arm not effective, 6 fatal configuration or
authorisation error, 7 results directory belongs to another run, 2 usage.
"""

from __future__ import annotations

import argparse
import concurrent.futures as cf
import hashlib
import http.client
import json
import os
import re
import socket
import subprocess
import sys
import threading
import time
import uuid
from collections.abc import Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any
from urllib.parse import urlsplit

from eval import preflight, suites
from gateway.config import RESERVED_PORTS

DEFAULT_RESULTS_DIR = "runs/eval-results"  # inside the repository, ignored by git; EVAL_RESULTS_DIR overrides
DEFAULT_EXTRA = {"chat_template_kwargs": {"enable_thinking": True, "reasoning_effort": "xhigh"}}
#: same value as the RUNAWAY alarm of the watchdog (DESIGN.md (b)); a run past it is reported as a runaway, never stopped
RUNAWAY_TOKENS = 150_000
CONNECT_TIMEOUT_S = 10.0

EXIT_OK, EXIT_USAGE, EXIT_OPEN, EXIT_PREFLIGHT, EXIT_NOT_EFFECTIVE, EXIT_FATAL, EXIT_FOREIGN = 0, 2, 3, 4, 5, 6, 7


# --------------------------------------------------------------------------- arms


@dataclass(frozen=True)
class ArmSpec:
    name: str
    label: str
    via_gateway: bool
    headers: dict[str, str] = field(default_factory=dict)
    #: expectations on the parsed ``X-Gateway-Applied`` (protocol, inject: "on" or "off"; bypass: bool)
    expect: dict[str, Any] = field(default_factory=dict)

    @property
    def needs_injection_log(self) -> bool:
        return self.expect.get("inject") == "on"


_OTHER_STAGES = "route,toolguard,jsonguard"  # the model must stay the one named; there are no tools in the benchmarks

ARMS: dict[str, ArmSpec] = {
    "N": ArmSpec("N", "Ist, direkt an LiteLLM", False),
    "Bypass": ArmSpec("Bypass", "Gateway im Bypass", True, {"X-Gateway-Bypass": "all"}, {"bypass": True}),
    "P": ArmSpec(
        "P", "nur Arbeitsprotokoll", True,
        {"X-Gateway-Disable": f"inject,{_OTHER_STAGES}", "X-Gateway-Enable": "protocol"},
        {"bypass": False, "protocol": "on", "inject": "off"},
    ),
    "K": ArmSpec(
        "K", "nur Wissen", True,
        {"X-Gateway-Disable": f"protocol,{_OTHER_STAGES}", "X-Gateway-Enable": "inject"},
        {"bypass": False, "protocol": "off", "inject": "on"},
    ),
    "PK": ArmSpec(
        "PK", "Arbeitsprotokoll und Wissen", True,
        {"X-Gateway-Disable": _OTHER_STAGES, "X-Gateway-Enable": "protocol,inject"},
        {"bypass": False, "protocol": "on", "inject": "on"},
    ),
}


def arm_dirname(arm: str, replica: int) -> str:
    return arm if replica == 1 else f"{arm}-r{replica}"


def parse_applied(value: str | None) -> dict[str, Any]:
    """``X-Gateway-Applied`` as a dict: ``bypass``, ``protocol`` (on/off), ``inject`` (on/off) and ``inject_blocks``."""
    out: dict[str, Any] = {"bypass": False, "inject_blocks": 0}
    if not value:
        return out
    for part in (p.strip() for p in value.split(";")):
        key, _, rest = part.partition("=")
        rest = rest.strip()
        if key == "bypass":
            out["bypass"] = True
        elif key == "protocol":
            out["protocol"] = rest
        elif key == "inject":
            word = rest.split(" ", 1)[0]
            if word in ("on", "off"):
                out["inject"] = word
            elif word.isdigit():
                out["inject"] = "on"
                out["inject_blocks"] = int(word)
    return out


class ArmNotEffective(RuntimeError):
    """The gateway did not apply what the arm says it applies."""


def check_effective(arm: ArmSpec, applied_header: str | None) -> None:
    if not arm.via_gateway:
        return
    got = parse_applied(applied_header)
    for key, want in arm.expect.items():
        if got.get(key) != want:
            raise ArmNotEffective(
                f"Arm {arm.name} ist nicht wirksam: X-Gateway-Applied meldet {applied_header!r}, erwartet {key}={want}"
            )


# --------------------------------------------------------------------------- failures


class Failure(Exception):
    """A request that did not deliver a usable answer. Never a wrong answer: the item stays open."""

    def __init__(self, kind: str, detail: str = "", *, fatal: bool = False) -> None:
        super().__init__(f"{kind}: {detail}")
        self.kind = kind
        self.detail = detail
        self.fatal = fatal


# --------------------------------------------------------------------------- gateway log


_INJECTION_EVENT = re.compile(r"(?i)^(inject|knowledge|retrieve|ledger|novelty|redundancy|protocol)[a-z_]*(error|fail\w*)$")


def _enrich_failed(record: dict[str, Any]) -> bool:
    """The ``enrich`` line of AP-10 for a request whose injection did not happen: the adapter was unreachable, or a licensed
    passage could not be recorded in the taint and was therefore left out. Either way the K arm did not measure what it claims."""
    return record.get("ev") == "enrich" and (record.get("search") == "unavailable" or record.get("taint") == "unrecorded")


class GatewayLogIndex:
    """Incremental reader of the gateway's JSONL log: per request id, the number of injection error lines.

    Only lines whose ``rid`` is exactly the asked id count. An error of a concurrent request of another item has another
    id and can never land on this item. Without a log file there is no attribution (``available`` is false).
    """

    def __init__(self, path: str | None) -> None:
        self.path = path
        self._offset = 0
        self._errors: dict[str, int] = {}
        self._partial = b""
        self._lock = threading.Lock()

    @property
    def available(self) -> bool:
        return self.path is not None and os.path.isfile(self.path)

    def _refresh(self) -> None:
        if not self.available:
            return
        assert self.path is not None
        size = os.path.getsize(self.path)
        if size < self._offset:  # rotated or replaced: read from the start
            self._offset, self._partial = 0, b""
        with open(self.path, "rb") as handle:
            handle.seek(self._offset)
            data = self._partial + handle.read()
            self._offset = handle.tell()
        *lines, self._partial = data.split(b"\n")
        for raw in lines:
            low = raw.lower()
            if b"error" not in low and b"fail" not in low and b"unavailable" not in low and b"unrecorded" not in low:
                continue
            try:
                record = json.loads(raw)
            except ValueError:
                continue
            if isinstance(record, dict) and (_INJECTION_EVENT.match(str(record.get("ev", ""))) or _enrich_failed(record)):
                rid = str(record.get("rid", ""))
                self._errors[rid] = self._errors.get(rid, 0) + 1

    def errors_for(self, rid: str) -> int:
        with self._lock:
            self._refresh()
            return self._errors.get(rid, 0)


# --------------------------------------------------------------------------- results


class ResultStore:
    """Per-arm results directory: ``<suite>.part.jsonl`` (appended at once), ``errors.jsonl``, ``manifest.json``."""

    def __init__(self, directory: Path) -> None:
        self.dir = directory
        self.dir.mkdir(parents=True, exist_ok=True)
        self._lock = threading.Lock()

    def part(self, suite: str) -> Path:
        return self.dir / f"{suite}.part.jsonl"

    def done(self, suite: str) -> dict[str, dict[str, Any]]:
        """Finished rows by item id. The first line of an id wins; a line that cannot be parsed (torn write) is ignored."""
        rows: dict[str, dict[str, Any]] = {}
        path = self.part(suite)
        if path.exists():
            with path.open(encoding="utf-8") as handle:
                for line in handle:
                    try:
                        row = json.loads(line)
                        rows.setdefault(str(row["id"]), row)
                    except (ValueError, KeyError, TypeError):
                        continue
        return rows

    def _append(self, path: Path, row: dict[str, Any]) -> None:
        line = json.dumps(row, ensure_ascii=False) + "\n"
        with self._lock:
            if path.exists() and path.stat().st_size:
                with path.open("rb") as probe:  # a crash can leave a torn last line: never glue a new row onto it
                    probe.seek(-1, os.SEEK_END)
                    if probe.read(1) != b"\n":
                        line = "\n" + line
            with path.open("a", encoding="utf-8") as handle:
                handle.write(line)
                handle.flush()
                os.fsync(handle.fileno())

    def write_row(self, suite: str, row: dict[str, Any]) -> None:
        self._append(self.part(suite), row)

    def write_error(self, record: dict[str, Any]) -> None:
        self._append(self.dir / "errors.jsonl", {"t": round(time.time(), 3), **record})

    def finalize(self, suite: str, item_ids: list[str]) -> bool:
        done = self.done(suite)
        if not all(i in done for i in item_ids):
            return False
        tmp = self.dir / f".{suite}.jsonl.new"
        with tmp.open("w", encoding="utf-8") as handle:
            for item_id in item_ids:
                handle.write(json.dumps(done[item_id], ensure_ascii=False) + "\n")
        os.replace(tmp, self.dir / f"{suite}.jsonl")
        return True

    def manifest_path(self) -> Path:
        return self.dir / "manifest.json"


def ids_digest(ids: Sequence[str]) -> str:
    return hashlib.sha256("\n".join(ids).encode("utf-8")).hexdigest()[:16]


def git_commit() -> str:
    try:
        out = subprocess.run(
            ["git", "-C", str(Path(__file__).resolve().parent), "rev-parse", "--short", "HEAD"],
            capture_output=True, text=True, check=False,
        )
        return out.stdout.strip() or "unknown"
    except OSError:
        return "unknown"


# --------------------------------------------------------------------------- client


@dataclass(frozen=True)
class Target:
    host: str
    port: int
    base_path: str

    @classmethod
    def parse(cls, url: str) -> Target:
        parts = urlsplit(url)
        if parts.scheme != "http" or not parts.hostname:
            raise ValueError(f"only http targets are supported (local gateway or LiteLLM), got {url!r}")
        port = parts.port or 80
        if port in RESERVED_PORTS:
            raise ValueError(f"port {port} belongs to the eval proxies on the iMac and is never used")
        return cls(parts.hostname, port, parts.path.rstrip("/"))


class _Connection(http.client.HTTPConnection):
    """HTTP connection with TCP keepalive on its socket. Only the connection setup has a time limit; reading has none."""

    def connect(self) -> None:
        self.sock = socket.create_connection((self.host, self.port), CONNECT_TIMEOUT_S)
        self.sock.settimeout(None)
        try:
            self.sock.setsockopt(socket.SOL_SOCKET, socket.SO_KEEPALIVE, 1)
            idle = socket.TCP_KEEPALIVE if sys.platform == "darwin" else socket.TCP_KEEPIDLE
            self.sock.setsockopt(socket.IPPROTO_TCP, idle, 30)
            self.sock.setsockopt(socket.IPPROTO_TCP, socket.TCP_KEEPINTVL, 15)
            self.sock.setsockopt(socket.IPPROTO_TCP, socket.TCP_KEEPCNT, 4)
        except OSError as exc:
            print(f"{_now()} Keepalive konnte nicht gesetzt werden: {exc!r}", file=sys.stderr, flush=True)


@dataclass(frozen=True)
class Answer:
    text: str
    finish: str
    usage: dict[str, Any]
    applied: str | None
    gateway: dict[str, Any] | None
    seconds: float
    echoed_rid: bool


def _now() -> str:
    return time.strftime("%d.%m %H:%M:%S")


def build_body(model: str, prompt: str, extra: dict[str, Any]) -> dict[str, Any]:
    body: dict[str, Any] = {
        "model": model,
        "messages": [{"role": "user", "content": prompt}],
        "temperature": 0.0,
        "stream": True,
        "stream_options": {"include_usage": True},
        **extra,
    }
    preflight.assert_no_caps(body)
    return body


def request_headers(arm: ArmSpec, key: str, rid: str, session: str, client_id: str) -> dict[str, str]:
    headers = {"Content-Type": "application/json", "Authorization": "Bearer " + key, "X-Request-Id": rid}
    if arm.via_gateway:
        headers.update(arm.headers)
        headers["X-Gateway-Session"] = session  # one session per item: ledger and pseudonym table never leak across items
        headers["X-Inference-Client-Id"] = client_id
    return headers


class Inflight:
    """Heartbeat bookkeeping: what is open, how old, how long silent. It reports and never aborts anything."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._rows: dict[str, dict[str, Any]] = {}

    def start(self, rid: str, tag: str) -> dict[str, Any]:
        state = {"tag": tag, "t0": time.time(), "t_last": time.time(), "bytes": 0}
        with self._lock:
            self._rows[rid] = state
        return state

    def end(self, rid: str) -> None:
        with self._lock:
            self._rows.pop(rid, None)

    def snapshot(self) -> list[tuple[str, float, float, int, str]]:
        now = time.time()
        with self._lock:
            return sorted((v["tag"], now - v["t0"], now - v["t_last"], v["bytes"], k) for k, v in self._rows.items())


def call(target: Target, arm: ArmSpec, key: str, body: dict[str, Any], rid: str, session: str, client_id: str,
         inflight: Inflight | None = None, tag: str = "?") -> Answer:
    """One streamed chat request. No read timeout, no token limit. Every way of not getting a finished answer is a ``Failure``."""
    payload = json.dumps(body).encode("utf-8")
    headers = request_headers(arm, key, rid, session, client_id)
    t0 = time.time()
    conn = _Connection(target.host, target.port)
    state = inflight.start(rid, tag) if inflight else {"bytes": 0, "t_last": t0}
    try:
        try:
            conn.request("POST", target.base_path + "/v1/chat/completions", body=payload, headers=headers)
            resp = conn.getresponse()
        except (OSError, http.client.HTTPException) as exc:
            raise Failure("connect_or_send", f"{type(exc).__name__}: {str(exc)[:120]}") from exc
        if resp.status != 200:
            try:
                err = resp.read(2000).decode("utf-8", "replace")
            except (OSError, http.client.HTTPException):
                err = ""
            kind = f"http_{resp.status}"
            raise Failure(kind, err[:200], fatal=resp.status in (401, 403))
        applied = resp.getheader("X-Gateway-Applied")
        echoed = resp.getheader("X-Request-Id") == rid
        content: list[str] = []
        finish: str | None = None
        usage: dict[str, Any] = {}
        gateway_field: dict[str, Any] | None = None
        try:
            for line in iter(resp.readline, b""):
                state["t_last"] = time.time()
                state["bytes"] += len(line)
                line = line.strip()
                if not line.startswith(b"data:") or line == b"data: [DONE]":
                    continue
                event = json.loads(line[5:])
                if event.get("error"):
                    raise Failure("stream_error", str(event["error"])[:200])
                if event.get("usage"):
                    usage = event["usage"]
                if isinstance(event.get("gateway"), dict):
                    gateway_field = event["gateway"]
                for choice in event.get("choices", []):
                    piece = (choice.get("delta") or {}).get("content")
                    if piece:
                        content.append(piece)
                    if choice.get("finish_reason"):
                        finish = choice["finish_reason"]
        except (OSError, http.client.HTTPException) as exc:
            raise Failure("stream_aborted", f"{type(exc).__name__} after {state['bytes']} B") from exc
        except ValueError as exc:
            raise Failure("stream_garbled", str(exc)[:120]) from exc
        if finish is None:
            raise Failure("no_finish_reason", f"clean end after {state['bytes']} B")
        return Answer("".join(content), finish, usage, applied, gateway_field, round(time.time() - t0, 1), echoed)
    finally:
        conn.close()
        if inflight:
            inflight.end(rid)


# --------------------------------------------------------------------------- run


def log(*parts: Any) -> None:
    print(_now(), *parts, flush=True)


@dataclass
class RunConfig:
    arm: ArmSpec
    replica: int
    model: str
    key: str
    target: Target
    client_id: str
    extra: dict[str, Any]
    workers: int = 2
    attempts: int = 4
    retry_sleep_error: float = 60.0
    retry_sleep_injection: float = 120.0
    heartbeat: float = 300.0
    gateway_log: GatewayLogIndex | None = None
    session_prefix: str = "eval"
    sleep: Any = time.sleep


def classify(answer: Answer) -> str:
    """``ok``, ``abbruch`` (cut off by the engine: finish_reason length) or ``runaway`` (very long output)."""
    tokens = int(answer.usage.get("completion_tokens") or 0)
    if tokens >= RUNAWAY_TOKENS:
        return "runaway"
    if answer.finish == "length":
        return "abbruch"
    return "ok"


def attempt(cfg: RunConfig, store: ResultStore, item: suites.Item, inflight: Inflight) -> dict[str, Any] | None:
    """Result row of one item, or ``None`` if it has to stay open. Raises ``ArmNotEffective`` and fatal ``Failure``."""
    tag = f"{item.suite}:{item.id}"
    body = build_body(cfg.model, item.prompt, cfg.extra)
    for n in range(cfg.attempts):
        rid = uuid.uuid4().hex
        session = f"{cfg.session_prefix}-{cfg.arm.name}-{cfg.replica}-{item.suite}-{item.id}"
        try:
            answer = call(cfg.target, cfg.arm, cfg.key, body, rid, session, cfg.client_id, inflight, tag)
        except Failure as failure:
            store.write_error({"arm": cfg.arm.name, "suite": item.suite, "id": item.id, "rid": rid, "attempt": n + 1,
                               "kind": failure.kind, "detail": failure.detail})
            log("Fehler (nicht gewertet)", tag, "rid", rid[:8], failure.kind, failure.detail[:120])
            if failure.fatal:
                raise
            cfg.sleep(cfg.retry_sleep_error)
            continue
        check_effective(cfg.arm, answer.applied)
        injected = parse_applied(answer.applied)["inject_blocks"]
        errors = cfg.gateway_log.errors_for(rid) if cfg.gateway_log and cfg.arm.needs_injection_log else 0
        if errors and n < cfg.attempts - 1:
            store.write_error({"arm": cfg.arm.name, "suite": item.suite, "id": item.id, "rid": rid, "attempt": n + 1,
                               "kind": "injection_error", "detail": f"{errors} Zeile(n) im Gateway-Log mit dieser Kennung"})
            log("Injektionsfehler für diese Anfrage", tag, "rid", rid[:8], "Wiederholung")
            cfg.sleep(cfg.retry_sleep_injection)
            continue
        outcome = classify(answer)
        row: dict[str, Any] = {
            "arm": cfg.arm.name, "replica": cfg.replica, "suite": item.suite, "id": item.id, "outcome": outcome,
            "finish": answer.finish, "tokens": int(answer.usage.get("completion_tokens") or 0),
            "seconds": answer.seconds, "rid": rid, "applied": answer.applied, "inject_blocks": injected,
            "inject_error": errors, "rid_echoed": answer.echoed_rid,
            **suites.row_payload(item, answer.text),
        }
        if outcome != "ok":
            row.pop("correct", None)  # an answer the engine did not finish has no verdict
        return row
    return None


def run_suite(cfg: RunConfig, store: ResultStore, items: list[suites.Item], inflight: Inflight,
              stop: threading.Event) -> tuple[bool, list[str]]:
    suite = items[0].suite if items else "?"
    done = store.done(suite)
    todo = [it for it in items if it.id not in done]
    log(suite, "fertig", len(done), "offen", len(todo))
    open_ids: list[str] = []
    lock = threading.Lock()
    fatal: list[BaseException] = []

    def job(item: suites.Item) -> None:
        if stop.is_set():
            return
        try:
            row = attempt(cfg, store, item, inflight)
        except (ArmNotEffective, Failure) as exc:
            fatal.append(exc)
            stop.set()
            return
        if row is None:
            with lock:
                open_ids.append(item.id)
            return
        store.write_row(suite, row)
        log(suite, item.id, row["outcome"], row["tokens"], row["seconds"], "inject_error" if row["inject_error"] else "")

    with cf.ThreadPoolExecutor(max(1, cfg.workers)) as pool:
        list(pool.map(job, todo))
    if fatal:
        raise fatal[0]
    complete = store.finalize(suite, [it.id for it in items])
    log(suite, "KOMPLETT" if complete else f"offen: {len(open_ids)} Items")
    return complete, open_ids


def write_manifest(store: ResultStore, cfg: RunConfig, items_by_suite: dict[str, list[suites.Item]]) -> None:
    """Create the manifest, or refuse if the directory belongs to another model, another arm or other items."""
    wanted = {
        "arm": cfg.arm.name, "replica": cfg.replica, "model": cfg.model,
        "suites": {name: {"n": len(items), "ids": ids_digest([i.id for i in items])} for name, items in items_by_suite.items()},
    }
    path = store.manifest_path()
    if path.exists():
        old = json.loads(path.read_text(encoding="utf-8"))
        if old.get("arm") != wanted["arm"] or old.get("model") != wanted["model"] or old.get("replica") != wanted["replica"]:
            raise SystemExit_(EXIT_FOREIGN, f"{path.parent} gehört zu Arm {old.get('arm')}, Modell {old.get('model')}")
        for name, info in wanted["suites"].items():
            known = old.get("suites", {}).get(name)
            if known and known != info:
                raise SystemExit_(EXIT_FOREIGN, f"Suite {name}: andere Items als im vorhandenen Lauf (Ergebnisse würden vermischt)")
        old["suites"].update(wanted["suites"])
        old.setdefault("starts", []).append(time.strftime("%Y-%m-%dT%H:%M:%S"))
        manifest = old
    else:
        manifest = {**wanted, "label": cfg.arm.label, "via_gateway": cfg.arm.via_gateway,
                    "target": f"{cfg.target.host}:{cfg.target.port}", "client_id": cfg.client_id,
                    "commit": git_commit(), "starts": [time.strftime("%Y-%m-%dT%H:%M:%S")]}
    tmp = path.with_suffix(".new")
    tmp.write_text(json.dumps(manifest, indent=1, ensure_ascii=False), encoding="utf-8")
    os.replace(tmp, path)


class SystemExit_(Exception):
    """Internal: carries an exit code and a German message out of the helpers."""

    def __init__(self, code: int, message: str) -> None:
        super().__init__(message)
        self.code = code
        self.message = message


def _heartbeat(inflight: Inflight, every: float, stop: threading.Event) -> None:
    while not stop.wait(every):
        rows = inflight.snapshot()
        log(f"Herzschlag: {len(rows)} Anfragen offen",
            "; ".join(f"{t} Alter {a:.0f}s, letztes Byte vor {b:.0f}s, {n} B, rid {k[:8]}" for t, a, b, n, k in rows) or "-")


def main(argv: Sequence[str] | None = None, environ: dict[str, str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="python -m eval.run_arm", description=__doc__.split("\n\n")[0])
    parser.add_argument("--run", required=True, help="name of the run (a directory below --results-dir)")
    parser.add_argument("--arm", required=True, choices=sorted(ARMS))
    parser.add_argument("--replica", type=int, default=1, help="2 or more for repeat runs of the same arm (noise floor)")
    parser.add_argument("--suites", default=",".join(suites.SUITE_NAMES))
    parser.add_argument("--data-dir", required=True, help="benchmark data (gpqa_diamond.csv, ifeval.jsonl, humanevalplus.jsonl)")
    parser.add_argument("--legal-file", help="legal set built by eval/legal_set/build.py (default: DATA_DIR/legal.jsonl)")
    parser.add_argument("--results-dir", default=os.environ.get("EVAL_RESULTS_DIR", DEFAULT_RESULTS_DIR))
    parser.add_argument("--direct-url", help="LiteLLM base url (arm N)")
    parser.add_argument("--gateway-url", help="gateway base url (all other arms)")
    parser.add_argument("--model", required=True)
    parser.add_argument("--key-file", required=True, help="file with the bearer token (never printed)")
    parser.add_argument("--client-id", default="eval-harness")
    parser.add_argument("--gateway-log", help="gateway JSONL log, to attribute injection errors by request id (arms P, K, PK)")
    parser.add_argument("--extra-json", help="JSON object merged into every request (default: reasoning effort xhigh)")
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument("--attempts", type=int, default=4)
    parser.add_argument("--retry-sleep", type=float, default=60.0, help="pause before a retry (not a limit on any request)")
    parser.add_argument("--limit", type=int, help="only the first N items of every suite (smoke runs)")
    parser.add_argument("--heartbeat", type=float, default=300.0)
    parser.add_argument("--scan", action="append", default=[], help="further scripts or directories for the start check")
    parser.add_argument("--dry-run", action="store_true", help="start check and plan, no request")
    args = parser.parse_args(argv)
    env = dict(os.environ if environ is None else environ)

    findings = preflight.run_preflight(args.scan, env)
    if findings:
        print(preflight.refusal_message(findings), file=sys.stderr)
        return EXIT_PREFLIGHT

    try:
        return _run(args, env)
    except SystemExit_ as exc:
        print(exc.message, file=sys.stderr)
        return exc.code


def _run(args: argparse.Namespace, env: dict[str, str]) -> int:
    arm = ARMS[args.arm]
    url = args.gateway_url if arm.via_gateway else args.direct_url
    if not url:
        raise SystemExit_(EXIT_USAGE, f"Arm {arm.name} braucht {'--gateway-url' if arm.via_gateway else '--direct-url'}")
    try:
        target = Target.parse(url)
    except ValueError as exc:
        raise SystemExit_(EXIT_USAGE, str(exc)) from exc
    wanted = [s.strip() for s in args.suites.split(",") if s.strip()]
    unknown = [s for s in wanted if s not in suites.SUITE_NAMES]
    if unknown:
        raise SystemExit_(EXIT_USAGE, f"unbekannte Suite: {', '.join(unknown)}")
    extra = DEFAULT_EXTRA if args.extra_json is None else json.loads(args.extra_json)
    try:
        preflight.assert_no_caps(build_body(args.model, "x", extra))
    except ValueError as exc:
        raise SystemExit_(EXIT_PREFLIGHT, f"Start verweigert: {exc}") from exc
    log_index = GatewayLogIndex(args.gateway_log) if args.gateway_log else None
    if arm.needs_injection_log and not (log_index and log_index.available):
        raise SystemExit_(
            EXIT_USAGE,
            f"Arm {arm.name} braucht --gateway-log (lesbare Log-Datei des Gateways): ohne sie ließen sich Injektionsfehler "
            "nicht der eigenen Anfrage zuordnen.",
        )

    data_dir = Path(args.data_dir)
    items_by_suite: dict[str, list[suites.Item]] = {}
    for name in wanted:
        try:
            items = suites.load_suite(name, data_dir, Path(args.legal_file) if args.legal_file else None)
        except (OSError, ValueError, KeyError) as exc:
            raise SystemExit_(EXIT_USAGE, f"Suite {name}: Daten nicht lesbar ({type(exc).__name__}: {exc})") from exc
        items_by_suite[name] = items[: args.limit] if args.limit else items

    results = Path(args.results_dir) / args.run / arm_dirname(arm.name, args.replica)
    if args.dry_run:
        log(f"Plan: Arm {arm.name} ({arm.label}), Replikat {args.replica}, Ziel {target.host}:{target.port}, Modell {args.model}")
        for name, items in items_by_suite.items():
            done = ResultStore(results).done(name) if results.exists() else {}
            log(f"  {name}: {len(items)} Items, davon fertig {sum(1 for i in items if i.id in done)}")
        log("Startprüfung bestanden, kein Limit gefunden. Trockenlauf, keine Anfrage gesendet.")
        return EXIT_OK

    key = Path(args.key_file).expanduser().read_text(encoding="utf-8").strip()
    cfg = RunConfig(arm, args.replica, args.model, key, target, args.client_id, extra, args.workers, args.attempts,
                    args.retry_sleep, args.retry_sleep * 2, args.heartbeat, log_index)
    store = ResultStore(results)
    write_manifest(store, cfg, items_by_suite)
    inflight = Inflight()
    stop = threading.Event()
    if cfg.heartbeat > 0:
        threading.Thread(target=_heartbeat, args=(inflight, cfg.heartbeat, stop), daemon=True).start()
    all_open: list[str] = []
    try:
        for name, items in items_by_suite.items():
            _, open_ids = run_suite(cfg, store, items, inflight, stop)
            all_open += [f"{name}:{i}" for i in open_ids]
    except ArmNotEffective as exc:
        print(str(exc), file=sys.stderr)
        return EXIT_NOT_EFFECTIVE
    except Failure as exc:
        print(f"Abbruch: {exc} (Anmeldung oder Freigabe prüfen)", file=sys.stderr)
        return EXIT_FATAL
    finally:
        stop.set()
    log("ENDE", "komplett" if not all_open else f"offen: {len(all_open)} Items")
    return EXIT_OK if not all_open else EXIT_OPEN


if __name__ == "__main__":
    sys.exit(main())
