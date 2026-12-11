"""Hilfen der Bewerter-Tests: kleine synthetische Rohdaten, Einfrieren, Aufräumen schreibgeschützter Verzeichnisse."""

from __future__ import annotations

import csv
import json
from pathlib import Path
from typing import Any

from eval import suites
from eval.grader import freeze

IFEVAL_ROWS = [
    {"key": 1001, "prompt": "p", "instruction_id_list": ["punctuation:no_comma", "length_constraints:number_words"],
     "kwargs": [{}, {"relation": "at least", "num_words": 3}]},
    {"key": 1002, "prompt": "p", "instruction_id_list": ["startend:end_checker"], "kwargs": [{"end_phrase": "Is there anything else I can help with?"}]},
    {"key": 1003, "prompt": "p", "instruction_id_list": ["language:response_language"], "kwargs": [{"language": "de"}]},
]
HUMANEVAL_ROWS = [
    {"task_id": "HumanEval/0", "prompt": "def add(a, b):\n    \"\"\"Add.\"\"\"\n", "entry_point": "add", "canonical_solution": "    return a + b\n",
     "base_input": [[1, 2], [0, 0]], "plus_input": [[-5, 5], [10**6, 1]]},
    {"task_id": "HumanEval/1", "prompt": "def half(x):\n    \"\"\"Half.\"\"\"\n", "entry_point": "half", "atol": 1e-6,
     "cases": [{"args": [3], "expected": 1.5}, {"args": [4], "expected": 2.0}]},
]
LABELSET = [
    {"id": "c001", "group": "no-concept", "expect": {}},
    {"id": "c002", "group": "new-concept", "expect": {"a#1": "inject", "a#2": "inject"}},
    {"id": "c003", "group": "in-context", "expect": {"b#1": "skip"}},
]


def write_raw(directory: Path) -> Path:
    directory.mkdir(parents=True, exist_ok=True)
    with (directory / "gpqa_diamond.csv").open("w", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(["Question", "Correct Answer", "Incorrect Answer 1", "Incorrect Answer 2", "Incorrect Answer 3"])
        for i in range(4):
            writer.writerow([f"Frage {i}?", f"richtig {i}", f"falsch a{i}", f"falsch b{i}", f"falsch c{i}"])
    (directory / "ifeval.jsonl").write_text("".join(json.dumps(r) + "\n" for r in IFEVAL_ROWS), encoding="utf-8")
    (directory / "humanevalplus.jsonl").write_text("".join(json.dumps(r) + "\n" for r in HUMANEVAL_ROWS), encoding="utf-8")
    (directory / "labelset.jsonl").write_text("".join(json.dumps(r) + "\n" for r in LABELSET), encoding="utf-8")
    (directory / "legal.jsonl").write_text(
        json.dumps({"id": "L1", "prompt": "Frage?\nA) a\nB) b\nC) c\nD) d", "gold": "C", "source": "synthetisch"}) + "\n", encoding="utf-8")
    return directory


def freeze_all(root: Path, suites_: tuple[str, ...] = ("ifeval", "humaneval", "gpqa", "legal", "toolloop", "inject")) -> tuple[Path, str, Path]:
    raw = write_raw(root / "raw")
    out = root / "fixtures"
    seal = freeze.build(out, suites_, data_dir=raw, legal_file=raw / "legal.jsonl", labelset=raw / "labelset.jsonl", scratch=root / "scratch")
    return out, seal, raw


def gold_letter(raw: Path, index: int) -> str:
    return suites.load_gpqa(raw)[index].meta["gold"]


def unlock(directory: Path) -> None:
    if directory.exists():
        directory.chmod(0o700)
        for path in directory.rglob("*"):
            path.chmod(0o700)


def answers(rows: list[dict[str, Any]], path: Path) -> Path:
    path.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows), encoding="utf-8")
    return path
