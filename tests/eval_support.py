"""Shared helpers of the eval harness tests: synthetic benchmark data, a scripted engine, a runner call."""

from __future__ import annotations

import csv
import json
from collections.abc import Callable
from pathlib import Path
from typing import Any

from eval import run_arm, suites
from tests.stubs.eval_engine import Decision, EvalEngine, Fault


def write_bench(directory: Path, gpqa: int = 6, ifeval: int = 3, humaneval: int = 2) -> Path:
    directory.mkdir(parents=True, exist_ok=True)
    with (directory / "gpqa_diamond.csv").open("w", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(["Question", "Correct Answer", "Incorrect Answer 1", "Incorrect Answer 2", "Incorrect Answer 3"])
        for i in range(gpqa):
            writer.writerow([f"Synthetic question {i}?", f"right {i}", f"wrong a{i}", f"wrong b{i}", f"wrong c{i}"])
    with (directory / "ifeval.jsonl").open("w", encoding="utf-8") as handle:
        for i in range(ifeval):
            handle.write(json.dumps({"key": 1000 + i, "prompt": f"Write {i} words about nothing."}) + "\n")
    with (directory / "humanevalplus.jsonl").open("w", encoding="utf-8") as handle:
        for i in range(humaneval):
            handle.write(json.dumps({"task_id": f"HumanEval/{i}", "prompt": f"def f{i}():\n    pass\n"}) + "\n")
    return directory


def gold_by_prompt(directory: Path) -> dict[str, str]:
    return {item.prompt: item.meta["gold"] for item in suites.load_gpqa(directory)}


def key_file(directory: Path) -> Path:
    path = directory / "key.txt"
    path.write_text("test-key-not-a-secret\n", encoding="utf-8")
    path.chmod(0o600)
    return path


def run(args: list[str], *, env: dict[str, str] | None = None) -> int:
    """``run_arm.main`` with a clean environment (nothing of the developer's shell leaks into the start check)."""
    return run_arm.main(args, environ=env if env is not None else {"PATH": "/usr/bin"})


def base_args(tmp: Path, engine: EvalEngine, arm: str, *, suites_: str = "gpqa", run_name: str = "r1", **extra: Any) -> list[str]:
    data = tmp / "bench"
    if not data.exists():
        write_bench(data)
    keyfile = key_file(tmp)
    url_flag = "--gateway-url" if arm != "N" else "--direct-url"
    args = ["--run", run_name, "--arm", arm, "--suites", suites_, "--data-dir", str(data), "--results-dir", str(tmp / "results"),
            url_flag, engine.url, "--model", "test-model", "--key-file", str(keyfile), "--retry-sleep", "0", "--workers", "1",
            "--heartbeat", "0", "--extra-json", "{}"]
    for key, value in extra.items():
        args += [f"--{key.replace('_', '-')}", str(value)]
    return args


def answering(directory: Path, *, wrong: set[str] | None = None,
              faults: dict[str, Callable[[], Decision] | Decision] | None = None) -> Callable[[str, dict[str, str]], Decision]:
    """Engine logic: correct answer by default, wrong for questions in ``wrong``, a fault for questions in ``faults``."""
    gold = gold_by_prompt(directory)

    def decide(prompt: str, headers: dict[str, str]) -> Decision:
        for needle, fault in (faults or {}).items():
            if needle in prompt:
                return fault() if callable(fault) else fault
        letter = gold.get(prompt)
        if letter is None:
            return "Answer: A"
        if wrong and any(needle in prompt for needle in wrong):
            letter = "ABCD"[("ABCD".index(letter) + 1) % 4]
        return f"Reasoning.\nAnswer: {letter}"

    return decide


def rows_of(tmp: Path, run_name: str, arm: str, suite: str) -> list[dict[str, Any]]:
    path = tmp / "results" / run_name / arm / f"{suite}.part.jsonl"
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()] if path.exists() else []


__all__ = ["Fault", "EvalEngine", "write_bench", "gold_by_prompt", "key_file", "run", "base_args", "answering", "rows_of"]
