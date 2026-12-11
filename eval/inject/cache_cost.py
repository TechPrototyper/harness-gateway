"""Prefill cost of the history modes of the injection (AP-10, DESIGN.md (c) and decision J-6): ``drop`` against ``keep``.

The question (DESIGN.md (c), "Kosten der Vorgabe"): when the next user turn comes, ``drop`` removes the knowledge block
of the earlier turn, so the engine has to compute the context again from the earlier user turn on; ``keep`` leaves the
block, so the prefix cache survives and the context grows. This harness measures both, plus a baseline without any
injection, on a scripted conversation with tool loops.

How it works:

* It starts a gateway in this process (real sockets, the real code of the stages) with three bench clients:
  ``bench-none`` (no injection), ``bench-drop`` and ``bench-keep`` (injection with ``inject.history`` ``drop`` and
  ``keep``). The gateway forwards to ``--engine-url``, any OpenAI-compatible endpoint (an engine, or LiteLLM in front
  of one). The knowledge comes from ``--knowledge-url``, the real adapter or the stub.
* The scripted conversation: ``--turns`` user turns, each followed by ``--steps`` tool-loop steps (a synthetic
  assistant tool call and a synthetic tool result, so the loop is the same for every arm), then the model's real answer
  is appended before the next turn. Nothing limits the answer: no ``max_tokens``, no client timeout (only the
  connection setup is limited). The turn texts ask for a one-word answer.
* Per request it records ``usage.prompt_tokens``, ``usage.prompt_tokens_details.cached_tokens`` (the engine has to
  report it: vLLM with ``--enable-prefix-caching`` and ``--enable-prompt-tokens-details``), the time to the first
  content chunk and the total time. **Prefill work** of an arm is ``prompt_tokens - cached_tokens``, summed.
* The arms run alternately per repetition, each with its own session. The system message carries a run id, so the
  prefix of every session is unique and one arm's cache entries cannot serve another arm (a prefix cache is shared by
  all requests of an engine). The report must still say how the engine was used (idle, warm, which cache size).

``--simulate`` starts ``eval/inject/sim_engine.py`` instead of using a real engine. **That run measures the harness
and the principle, not an engine.** The output says ``"engine": "simulated-prefix-cache"`` and the report treats it
as such. The real run against an engine is open (``docs/injektion-cachekosten.md``).

Nothing is written under the system tmp directory; the default output directory is ``build/inject-cache/<time>``.
The ports 18000, 18102 and 18104 belong to the eval proxies on the iMac and are refused.

Usage::

    python -m eval.inject.cache_cost --simulate                       # dry run, simulated engine and the stub corpus
    python -m eval.inject.cache_cost --engine-url http://HOST:PORT --model NAME \\
        --knowledge-url http://ADAPTER:PORT --topics-file topics.jsonl --turns 6 --steps 4 --repeat 3
"""

from __future__ import annotations

import argparse
import asyncio
import contextlib
import json
import socket
import statistics
import sys
import threading
import time
from collections.abc import Iterator, Sequence
from contextlib import contextmanager
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any
from urllib.parse import urlsplit

import httpx
import yaml

from gateway.app import create_app
from gateway.config import RESERVED_PORTS, Settings, parse_policy_text
from gateway.server import create_server

ARMS = ("none", "drop", "keep")
CLIENT_OF = {"none": "bench-none", "drop": "bench-drop", "keep": "bench-keep"}
SUFFIX = " Antworte nur mit einem Wort."

#: Turn texts of the dry run: they name titles of the knowledge stub (``tests/stubs/knowledge_stub.py``).
STUB_TOPICS: tuple[str, ...] = (
    "Erkläre bitte die Kolibri-Rechenmaschine.",
    "Was sagt das Prüfgesetz § 1 zum Ersatz?",
    "Wie funktioniert ein Zahnrad?",
    "Was regelt das Prüfgesetz § 2?",
    "Noch einmal: Was ist die Kolibri-Rechenmaschine?",
    "Erkläre den Zusammenhang von Zahnrad und Prüfgesetz § 1.",
)

POLICY_TEXT = {
    "version": 1,
    "clients": {
        "bench-none": {"sensitivity": "intern", "stages": {"toolguard": False, "jsonguard": False, "route": "pinned"}},
        "bench-drop": {
            "sensitivity": "intern",
            "stages": {"inject": True, "protocol": False, "toolguard": False, "jsonguard": False},
            "inject": {"sources": ["lokal-offen"], "history": "drop"},
        },
        "bench-keep": {
            "sensitivity": "intern",
            "stages": {"inject": True, "protocol": False, "toolguard": False, "jsonguard": False},
            "inject": {"sources": ["lokal-offen"], "history": "keep"},
        },
    },
}


@dataclass
class Measurement:
    arm: str
    repetition: int
    turn: int
    step: int
    prompt_tokens: int | None
    cached_tokens: int | None
    ttft_s: float | None
    total_s: float | None
    block_in_prompt: bool
    error: str | None = None

    @property
    def prefill_tokens(self) -> int | None:
        if self.prompt_tokens is None or self.cached_tokens is None:
            return None
        return self.prompt_tokens - self.cached_tokens


# --------------------------------------------------------------------------- the scripted conversation


def tool_step(turn: int, step: int) -> list[dict[str, Any]]:
    call_id = f"call_{turn}_{step}"
    return [
        {"role": "assistant", "content": None, "tool_calls": [{"id": call_id, "type": "function", "function": {"name": "lookup", "arguments": "{}"}}]},
        {"role": "tool", "tool_call_id": call_id, "content": f"Ergebnis {turn}.{step}: nichts Auffälliges."},
    ]


def load_topics(path: str | None) -> tuple[str, ...]:
    if path is None:
        return STUB_TOPICS
    topics = []
    for line in Path(path).read_text(encoding="utf-8").splitlines():
        if line.strip():
            row = json.loads(line)
            topics.append(row["text"] if isinstance(row, dict) else str(row))
    if not topics:
        raise SystemExit(f"{path}: no topics")
    return tuple(topics)


async def run_arm(
    gateway_url: str, model: str, arm: str, repetition: int, topics: Sequence[str], turns: int, steps: int
) -> list[Measurement]:
    client_id = CLIENT_OF[arm]
    session = f"{arm}-{repetition}-{time.time_ns()}"
    headers = {"X-Inference-Client-Id": client_id, "X-Gateway-Session": session, "Content-Type": "application/json"}
    # The run id in the system message makes the prefix of every session unique: one arm's cache entries cannot serve
    # another arm (a prefix cache is shared by all requests of an engine), only the session itself can reuse its own.
    history: list[dict[str, Any]] = [{"role": "system", "content": f"Du bist ein knapper Assistent. Lauf {session}."}]
    out: list[Measurement] = []
    # connect limit only: no read limit, no client timeout on the data path
    timeout = httpx.Timeout(None, connect=10.0)
    async with httpx.AsyncClient(timeout=timeout) as client:
        for turn in range(turns):
            history.append({"role": "user", "content": topics[turn % len(topics)] + SUFFIX})
            loop_messages: list[dict[str, Any]] = []
            for step in range(steps + 1):
                body = {
                    "model": model,
                    "stream": True,
                    "stream_options": {"include_usage": True},
                    "messages": history + loop_messages,
                }
                m, answer = await one_request(client, gateway_url, headers, body, arm, repetition, turn, step)
                out.append(m)
                if step < steps:
                    loop_messages += tool_step(turn, step)
                elif answer:
                    history.append({"role": "assistant", "content": answer})
                else:
                    history.append({"role": "assistant", "content": "OK"})
    return out


async def one_request(
    client: httpx.AsyncClient, url: str, headers: dict[str, str], body: dict[str, Any], arm: str, repetition: int, turn: int, step: int
) -> tuple[Measurement, str]:
    started = time.perf_counter()
    ttft: float | None = None
    usage: dict[str, Any] = {}
    answer: list[str] = []
    error: str | None = None
    block = False
    applied = ""
    try:
        async with client.stream("POST", url + "/v1/chat/completions", content=json.dumps(body).encode(), headers=headers) as response:
            applied = response.headers.get("x-gateway-applied", "")
            if response.status_code != 200:
                error = f"http-{response.status_code}"
            async for line in response.aiter_lines():
                if not line.startswith("data:") or line.strip() == "data: [DONE]":
                    continue
                try:
                    chunk = json.loads(line[5:])
                except ValueError:
                    continue
                for choice in chunk.get("choices") or []:
                    piece = (choice.get("delta") or {}).get("content")
                    if piece:
                        if ttft is None:
                            ttft = time.perf_counter() - started
                        answer.append(piece)
                if isinstance(chunk.get("usage"), dict):
                    usage = chunk["usage"]
    except httpx.HTTPError as exc:
        error = type(exc).__name__
    total = time.perf_counter() - started
    block = _applied_blocks(applied)
    details = usage.get("prompt_tokens_details") if isinstance(usage.get("prompt_tokens_details"), dict) else {}
    cached = details.get("cached_tokens") if isinstance(details.get("cached_tokens"), int) else None
    return (
        Measurement(arm, repetition, turn, step, usage.get("prompt_tokens"), cached, ttft, total, block, error),
        "".join(answer),
    )


def _applied_blocks(applied: str) -> bool:
    for part in applied.split("; "):
        if part.startswith("inject="):
            value = part[len("inject=") :].split(" ")[0]
            return value.isdigit() and int(value) > 0
    return False


# --------------------------------------------------------------------------- summary


def summarize(rows: Sequence[Measurement], *, engine: str) -> dict[str, Any]:
    arms: dict[str, Any] = {}
    for arm in ARMS:
        mine = [r for r in rows if r.arm == arm and r.error is None]
        if not mine:
            continue
        prefill = [r.prefill_tokens for r in mine]
        have_cache = all(p is not None for p in prefill)
        last_steps = [r.prompt_tokens for r in mine if r.step == max(x.step for x in mine) and r.prompt_tokens is not None]
        arms[arm] = {
            "requests": len(mine),
            "errors": len([r for r in rows if r.arm == arm and r.error is not None]),
            "requests_with_block": sum(1 for r in mine if r.block_in_prompt),
            "prompt_tokens": sum(r.prompt_tokens or 0 for r in mine),
            "cached_tokens": sum(r.cached_tokens or 0 for r in mine) if have_cache else None,
            "prefill_tokens": sum(prefill) if have_cache else None,  # type: ignore[arg-type]
            "prompt_tokens_last_step_median": statistics.median(last_steps) if last_steps else None,
            "ttft_s_median": _median([r.ttft_s for r in mine]),
            "ttft_s_median_first_step_of_turn": _median([r.ttft_s for r in mine if r.step == 0]),
            "total_s_sum": round(sum(r.total_s or 0 for r in mine), 3),
        }
    summary: dict[str, Any] = {"engine": engine, "arms": arms}
    drop, keep, none = arms.get("drop"), arms.get("keep"), arms.get("none")
    if drop and keep and drop["prefill_tokens"] is not None and keep["prefill_tokens"]:
        summary["drop_vs_keep"] = {
            "prefill_extra_tokens": drop["prefill_tokens"] - keep["prefill_tokens"],
            "prefill_extra_ratio": round(drop["prefill_tokens"] / keep["prefill_tokens"] - 1, 4),
            "context_growth_keep_vs_drop_tokens": (keep["prompt_tokens_last_step_median"] or 0) - (drop["prompt_tokens_last_step_median"] or 0),
        }
    if none and none["prefill_tokens"] is not None:
        for name, arm in (("drop", drop), ("keep", keep)):
            if arm and arm["prefill_tokens"] is not None and none["prefill_tokens"]:
                summary.setdefault("against_no_injection", {})[name] = round(arm["prefill_tokens"] / none["prefill_tokens"] - 1, 4)
    if not any(a["cached_tokens"] is not None for a in arms.values()):
        summary["note"] = (
            "The engine did not report cached_tokens; only time to first token is comparable. Start vLLM with "
            "--enable-prefix-caching and --enable-prompt-tokens-details."
        )
    return summary


def _median(values: Sequence[float | None]) -> float | None:
    real = [v for v in values if v is not None]
    return round(statistics.median(real), 4) if real else None


# --------------------------------------------------------------------------- the gateway in this process


class GatewayRunner:
    """A real gateway on an ephemeral port, in a thread (the same way the tests run one)."""

    def __init__(self, settings: Settings) -> None:
        policy = parse_policy_text(yaml.safe_dump(POLICY_TEXT))
        self.app = create_app(settings, policy)
        self.gw = self.app.state.gw
        self._sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        self._sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        self._sock.bind(("127.0.0.1", 0))
        self._sock.listen(128)
        self.port = self._sock.getsockname()[1]
        assert self.port not in RESERVED_PORTS
        self.server = create_server(self.app, settings, log_level="warning")
        self._thread = threading.Thread(target=lambda: asyncio.run(self.server.serve(sockets=[self._sock])), daemon=True, name="bench-gateway")

    @property
    def url(self) -> str:
        return f"http://127.0.0.1:{self.port}"

    def start(self) -> GatewayRunner:
        self._thread.start()
        deadline = time.monotonic() + 15
        while not self.server.started:
            if time.monotonic() > deadline:
                raise RuntimeError("the gateway did not start")
            time.sleep(0.02)
        titles = self.gw.titles
        while titles is not None and titles.loaded_at is None and time.monotonic() < deadline + 120:
            time.sleep(0.05)
        return self

    def stop(self) -> None:
        self.server.should_exit = True
        self._thread.join(15)
        self._sock.close()


def check_target(url: str, what: str) -> None:
    port = urlsplit(url).port
    if port in RESERVED_PORTS:
        raise SystemExit(f"{what}: port {port} belongs to the eval proxies and is never used here")


@contextmanager
def private_sources_file(directory: Path) -> Iterator[Path]:
    """A neutral stand-in for the private restricted-sources file, so that the gateway does not run fail-closed noise."""
    directory.mkdir(parents=True, exist_ok=True)
    path = directory / "restricted-sources.yaml"
    path.write_text(
        'version: 1\ntool_patterns: ["bench_restricted_*"]\nsource_ids: ["bench-restricted-source"]\nprovenance_marks: ["bench-restricted-mark"]\n',
        encoding="utf-8",
    )
    path.chmod(0o600)
    yield path


# --------------------------------------------------------------------------- main


async def run_all(gateway_url: str, model: str, topics: Sequence[str], turns: int, steps: int, repeat: int, arms: Sequence[str]) -> list[Measurement]:
    rows: list[Measurement] = []
    for repetition in range(repeat):
        for arm in arms:  # alternating, one session per arm and repetition
            rows += await run_arm(gateway_url, model, arm, repetition, topics, turns, steps)
    return rows


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="eval.inject.cache_cost", description=__doc__.split("\n\n")[0])
    parser.add_argument("--engine-url", help="OpenAI-compatible endpoint the gateway forwards to (an engine or LiteLLM)")
    parser.add_argument("--model", default="local-main", help="model name sent with every request")
    parser.add_argument("--knowledge-url", help="knowledge adapter (local address); the stub with --simulate")
    parser.add_argument("--topics-file", help="JSONL with one {\"text\": ...} per user turn (titles that exist in the corpus)")
    parser.add_argument("--turns", type=int, default=len(STUB_TOPICS))
    parser.add_argument("--steps", type=int, default=3, help="tool-loop steps after each user turn")
    parser.add_argument("--repeat", type=int, default=1)
    parser.add_argument("--arms", default=",".join(ARMS))
    parser.add_argument("--out", help="output directory (default build/inject-cache/<time>)")
    parser.add_argument("--simulate", action="store_true", help="simulated prefix-cache engine and the knowledge stub: tests the harness, measures no engine")
    args = parser.parse_args(argv)

    arms = [a for a in args.arms.split(",") if a]
    if any(a not in ARMS for a in arms):
        parser.error(f"arms must be among {', '.join(ARMS)}")
    out = Path(args.out).resolve() if args.out else Path(__file__).resolve().parents[2] / "build" / "inject-cache" / time.strftime("%Y%m%d-%H%M%S")
    out.mkdir(parents=True, exist_ok=True)

    with contextlib.ExitStack() as stack:
        if args.simulate:
            from eval.inject.sim_engine import SimEngine
            from tests.stubs.knowledge_stub import KnowledgeStub

            engine = stack.enter_context(SimEngine())
            knowledge = stack.enter_context(KnowledgeStub())
            engine_url, knowledge_url, engine_name = engine.url, knowledge.url, "simulated-prefix-cache"
            topics = STUB_TOPICS
        else:
            if not args.engine_url or not args.knowledge_url or not args.topics_file:
                parser.error("--engine-url, --knowledge-url and --topics-file are required without --simulate")
            engine_url, knowledge_url, engine_name = args.engine_url, args.knowledge_url, args.engine_url
        check_target(engine_url, "engine")
        check_target(knowledge_url, "knowledge adapter")
        if not args.simulate:
            topics = load_topics(args.topics_file)
        private = stack.enter_context(private_sources_file(out / "private"))
        settings = Settings(
            upstream_url=engine_url,
            knowledge_url=knowledge_url,
            titles_refresh_s=0,
            data_dir=str(out / "data"),
            log_dir=str(out / "log"),
            restricted_sources_file=str(private),
        )
        gateway = GatewayRunner(settings).start()
        try:
            rows = asyncio.run(run_all(gateway.url, args.model, topics, args.turns, args.steps, args.repeat, arms))
        finally:
            gateway.stop()

    (out / "results.jsonl").write_text("\n".join(json.dumps(asdict(r), ensure_ascii=False) for r in rows) + "\n", encoding="utf-8")
    summary = summarize(rows, engine=engine_name)
    summary["settings"] = {"turns": args.turns, "steps": args.steps, "repeat": args.repeat, "model": args.model, "arms": arms}
    (out / "summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(json.dumps(summary, indent=2, ensure_ascii=False))
    print(f"\nresults: {out}", file=sys.stderr)
    return 0


if __name__ == "__main__":
    sys.exit(main())
