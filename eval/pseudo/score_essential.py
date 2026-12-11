"""Scores the carrying-entity test on the label set (DESIGN.md (h), T6 "Tragfähigkeit").

Acceptance (T6): no carrying prompt is sent (recall of the label ``essential`` is 1.0) and at most 15 % of the
``incidental`` prompts are refused.

Modes:

* ``--judge rules`` (default): the rule layer plus ``RuleJudge``, a judge made of rules. **This is a harness check
  against an attrappe, not a model result.** It answers "what do the rules alone achieve".
* ``--judge URL`` (with ``--model``): the real local judge (``HttpEssentialJudge``), once the local model is available.
  **This run is still open** (see ``docs/eskalationswaechter.md``, "Ausstehend").
* ``--entities gold`` (default) takes the annotated spans of the label set; ``--entities detector`` runs the local
  detector (``pii.detector.default_detector``) over the prompts, which is the number that matters in operation.

Prompts, spans and verdicts stay local. The report names prompt ids and counts, never prompt text.

    python -m eval.pseudo.score_essential [--judge rules|URL] [--model NAME] [--entities gold|detector] [--json OUT]
"""

from __future__ import annotations

import argparse
import asyncio
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

from gateway.stages.pseudo.essential import EssentialJudge, EssentialUnavailable, HttpEssentialJudge, RuleJudge, assess, uncovered
from gateway.stages.pseudo.mask import Detected, SurveyUnit

HERE = Path(__file__).resolve().parent
LABELSET = HERE / "essential_labelset.jsonl"
MAX_FALSE_REJECTION = 0.15


def load_labelset(path: Path = LABELSET) -> list[dict[str, Any]]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


async def _entities(record: dict[str, Any], source: str) -> tuple[Detected, ...]:
    if source == "gold":
        return tuple(Detected(e["start"], e["end"], e["type"], 1.0) for e in record["entities"])
    from pii.detector import default_detector

    detector = default_detector()
    found = detector.analyze(record["prompt"], None, 0.5)
    return tuple(Detected(e.start, e.end, e.type, e.score) for e in found)


async def score(
    records: list[dict[str, Any]], judge: EssentialJudge | None, *, entities: str = "gold"
) -> dict[str, Any]:
    refused: dict[str, bool] = {}
    unavailable = 0
    for record in records:
        unit = SurveyUnit("user", record["prompt"], await _entities(record, entities))
        if uncovered([unit]):  # the guard's step 3b: a name that nobody would mask is never sent
            refused[record["id"]] = True
            continue
        try:
            result = await assess([unit], judge)
            refused[record["id"]] = result.essential
        except EssentialUnavailable:
            refused[record["id"]] = True  # unknown means refusal
            unavailable += 1
    by_label: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for record in records:
        by_label[record["label"]].append(record)
    essential, incidental = by_label["essential"], by_label["incidental"]
    missed = [r["id"] for r in essential if not refused[r["id"]]]
    falsely_refused = [r["id"] for r in incidental if refused[r["id"]]]
    per_family: dict[str, dict[str, int]] = defaultdict(lambda: {"n": 0, "wrong": 0})
    for record in records:
        wrong = (not refused[record["id"]]) if record["label"] == "essential" else refused[record["id"]]
        per_family[record["family"]]["n"] += 1
        per_family[record["family"]]["wrong"] += int(wrong)
    return {
        "prompts": len(records),
        "essential": len(essential),
        "incidental": len(incidental),
        "recall_essential": 1 - len(missed) / len(essential),
        "missed_ids": missed,
        "false_rejection_rate": len(falsely_refused) / len(incidental),
        "falsely_refused_ids": falsely_refused,
        "judge_unavailable": unavailable,
        "per_family": dict(sorted(per_family.items())),
        "meets_t6": not missed and len(falsely_refused) / len(incidental) <= MAX_FALSE_REJECTION,
    }


def render(report: dict[str, Any], *, judge_label: str, entities: str) -> str:
    lines = [
        f"Tragfähigkeit auf dem Beschriftungssatz ({report['prompts']} Prompts), Urteil: {judge_label}, Entitäten: {entities}",
        f"  Recall der tragenden Prompts : {report['recall_essential']:.3f} (gefordert 1,000), verpasst: {len(report['missed_ids'])}",
        f"  Fälschliche Ablehnungen      : {report['false_rejection_rate']:.3f} (gefordert höchstens {MAX_FALSE_REJECTION:.2f}), "
        f"{len(report['falsely_refused_ids'])} von {report['incidental']}",
        f"  T6-Kriterium erfüllt         : {'ja' if report['meets_t6'] else 'nein'}",
        "  je Familie (Fehlentscheidungen / Prompts):",
    ]
    lines += [f"    {name:16s} {row['wrong']:3d} / {row['n']:3d}" for name, row in report["per_family"].items()]
    if report["missed_ids"]:
        lines.append("  verpasst: " + ", ".join(report["missed_ids"]))
    return "\n".join(lines)


async def main_async(args: argparse.Namespace) -> int:
    records = load_labelset(Path(args.labelset))
    judge: EssentialJudge
    if args.judge == "rules":
        judge, label = RuleJudge(), "Regelschicht plus RuleJudge (Attrappe, kein Modell)"
    else:
        judge, label = HttpEssentialJudge(args.judge, args.model), f"lokales Modell {args.model}"
    try:
        report = await score(records, judge, entities=args.entities)
    finally:
        await judge.aclose()
    print(render(report, judge_label=label, entities=args.entities))
    if args.json:
        Path(args.json).write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return 0 if report["meets_t6"] else 1


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--labelset", default=str(LABELSET))
    parser.add_argument("--judge", default="rules", help="'rules' or the URL of the local chat endpoint")
    parser.add_argument("--model", default="gpu-a")
    parser.add_argument("--entities", choices=("gold", "detector"), default="gold")
    parser.add_argument("--json", help="write the report as JSON to this path (not under the system tmp directory)")
    return asyncio.run(main_async(parser.parse_args(argv)))


if __name__ == "__main__":
    sys.exit(main())
