"""Benchmark suites of the harness: items, prompts and scoring (DESIGN.md (h), T4).

Prompts, shuffles and extraction are the ones of an earlier private benchmark runner (``bench_resume.py``, arm B) and of
``eval_suite.py`` (arms C and D), so the new arms stay comparable with the arms A to D of the paired base eval:

* ``gpqa``      GPQA Diamond (CSV), four options shuffled with ``Random(1000 + i)``, answer ``Answer: X``; scored here;
* ``ifeval``    IFEval (JSONL, ``key`` and ``prompt``); scored **offline** by ``score_benchmarks.py`` (strict, per item);
* ``humaneval`` HumanEval+ (JSONL, ``task_id`` and ``prompt``); scored **offline** (sandboxed EvalPlus, per item);
* ``legal``     the legal set (``eval/legal_set/build.py``): multiple choice from public norms, same answer format as GPQA.

The offline suites write the raw answer; the 0/1 per item comes from a score file next to the results (``load_scores``).
No suite ever sets a token limit or a time limit; the prompts say nothing about length.
"""

from __future__ import annotations

import csv
import json
import random
import re
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any

LETTERS = "ABCD"
SUITE_NAMES = ("ifeval", "gpqa", "humaneval", "legal")
#: general benchmarks (must not get worse) and the specialist set (must get better) for the release rule of T4
GENERAL_SUITES = ("ifeval", "gpqa", "humaneval")
SPECIALIST_SUITES = ("legal",)
#: suites scored by the harness itself; the others need a score file
SELF_SCORED = ("gpqa", "legal")

GPQA_INSTRUCTION = (
    "Answer the following multiple choice question. The last line of your response must be 'Answer: X' "
    "where X is one of A, B, C, D.\n\n"
)
HUMANEVAL_INSTRUCTION = (
    "Complete the following Python function. Reply with the complete function, including the signature and any "
    "imports, in a single ```python code block.\n\n"
)
_ANSWER = re.compile(r"Answer\s*[:：]\s*\(?([ABCD])\b")


@dataclass(frozen=True)
class Item:
    """One benchmark item. ``id`` is the stable key in all result files; ``meta`` never goes to the model."""

    suite: str
    id: str
    prompt: str
    meta: Mapping[str, Any]


def choose_order(index: int) -> list[int]:
    """Order of the four options of GPQA item ``index`` (identical to the paired base eval)."""
    order = list(range(4))
    random.Random(1000 + index).shuffle(order)
    return order


def parse_answer(text: str) -> str | None:
    found = _ANSWER.findall(text)
    return found[-1] if found else None


# --------------------------------------------------------------------------- loading


def load_gpqa(data_dir: Path) -> list[Item]:
    with (data_dir / "gpqa_diamond.csv").open(encoding="utf-8", newline="") as handle:
        rows = list(csv.DictReader(handle))
    items = []
    for i, row in enumerate(rows):
        options = [row["Correct Answer"], row["Incorrect Answer 1"], row["Incorrect Answer 2"], row["Incorrect Answer 3"]]
        order = choose_order(i)
        body = row["Question"].strip() + "\n\n" + "\n".join(f"{LETTERS[k]}) {options[o].strip()}" for k, o in enumerate(order))
        items.append(Item("gpqa", str(i), GPQA_INSTRUCTION + body, {"gold": LETTERS[order.index(0)]}))
    return items


def load_ifeval(data_dir: Path) -> list[Item]:
    items = []
    with (data_dir / "ifeval.jsonl").open(encoding="utf-8") as handle:
        for line in handle:
            if line.strip():
                row = json.loads(line)
                items.append(Item("ifeval", str(row["key"]), row["prompt"], {}))
    return items


def load_humaneval(data_dir: Path) -> list[Item]:
    items = []
    with (data_dir / "humanevalplus.jsonl").open(encoding="utf-8") as handle:
        for line in handle:
            if line.strip():
                row = json.loads(line)
                items.append(Item("humaneval", str(row["task_id"]), HUMANEVAL_INSTRUCTION + row["prompt"], {}))
    return items


def load_legal(path: Path) -> list[Item]:
    """The legal set as written by ``eval/legal_set/build.py`` (one JSON object per line: id, prompt, gold, source)."""
    items = []
    with path.open(encoding="utf-8") as handle:
        for line in handle:
            if line.strip():
                row = json.loads(line)
                if row["gold"] not in LETTERS:
                    raise ValueError(f"legal item {row['id']}: gold must be one of A to D")
                items.append(Item("legal", str(row["id"]), GPQA_INSTRUCTION + row["prompt"], {"gold": row["gold"]}))
    return items


def load_suite(name: str, data_dir: Path, legal_file: Path | None = None) -> list[Item]:
    if name == "gpqa":
        return load_gpqa(data_dir)
    if name == "ifeval":
        return load_ifeval(data_dir)
    if name == "humaneval":
        return load_humaneval(data_dir)
    if name == "legal":
        return load_legal(legal_file or data_dir / "legal.jsonl")
    raise ValueError(f"unknown suite {name!r}; known: {', '.join(SUITE_NAMES)}")


# --------------------------------------------------------------------------- scoring


def extract_code(text: str) -> str:
    """Last Python code block of an answer (the whole text if there is none), as in ``bench_resume.py``."""
    blocks = re.findall(r"```(?:python|py)?\s*\n(.*?)```", text, re.S)
    return blocks[-1] if blocks else text


def row_payload(item: Item, text: str) -> dict[str, Any]:
    """The suite-specific part of a result row: what is needed to score the answer, now or offline."""
    if item.suite in SELF_SCORED:
        pred = parse_answer(text)
        return {"gold": item.meta["gold"], "pred": pred, "correct": pred == item.meta["gold"], "tail": text[-300:]}
    if item.suite == "humaneval":
        return {"solution": extract_code(text)}
    return {"response": text}


def score_row(row: Mapping[str, Any]) -> int | None:
    """0/1 of a row scored by the harness, ``None`` if the row needs an offline score file."""
    if "correct" in row:
        return int(bool(row["correct"]))
    return None


def load_scores(path: Path, item_ids: list[str]) -> dict[str, int]:
    """Per-item scores of an offline scorer.

    Accepted: ``{"per_item": {id: 0/1}}`` or a list of 0/1 in item order (``plus_per_item``, ``strict_per_item`` of
    ``score_benchmarks.py``), also as the value of such a key. A list of the wrong length is an error, never a guess.
    """
    data = json.loads(path.read_text(encoding="utf-8"))
    if isinstance(data, dict):
        for key in ("per_item", "plus_per_item", "strict_per_item"):
            if key in data:
                data = data[key]
                break
    if isinstance(data, dict):
        return {str(k): int(bool(v)) for k, v in data.items()}
    if isinstance(data, list):
        if len(data) != len(item_ids):
            raise ValueError(f"{path.name}: {len(data)} scores for {len(item_ids)} items")
        return {item_id: int(bool(v)) for item_id, v in zip(item_ids, data, strict=True)}
    raise ValueError(f"{path.name}: unknown score file format")


Scorer = Callable[[Mapping[str, Any]], int | None]
