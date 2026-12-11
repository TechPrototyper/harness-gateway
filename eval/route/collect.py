"""Collect the per-item results of the paired eval arms into one normalised file (AP-12).

The replay (``eval/route/replay.py``) reads ``eval/route/data/arms_per_item.json``. This script
builds that file from the raw scoring output of the eval runs. Only 0/1 per item and counts go
into it, never a prompt or an answer. Run it again when an arm finishes (IFEval for arms B, C and
D, GPQA for arm B) and extend ``PAIR_SUMMARIES`` or the per-item sources accordingly.

    python -m eval.route.collect --arms DIR [--spark-eval DIR] --out eval/route/data/arms_per_item.json

(The measured file itself is not part of the public repository.)

Sources (DESIGN.md (e), (h)): ``gpqa_merged_per_item.json`` (arms A, C, D), ``humaneval_score.json``
per arm (``plus_per_item``), ``A-fn-merged/ifeval_score.json`` (``strict_per_item``, arm A only).
The IFEval pairs A/C and A/D exist only as the counts of the progress report.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

DEFAULT_SPARK_EVAL = Path("runs/paired-eval")  # directory of the raw scoring output; --spark-eval overrides

ARMS = {
    "A": {"model": "gpu-b", "injection": False, "label": "GPU-B"},
    "B": {"model": "gpu-b", "injection": True, "label": "GPU-B + Injektion"},
    "C": {"model": "gpu-a", "injection": False, "label": "GPU-A"},
    "D": {"model": "gpu-a", "injection": True, "label": "GPU-A + Injektion"},
}

#: Discordant counts that exist only in the progress report (no per-item file for these arms).
PAIR_SUMMARIES = {
    "ifeval": [
        {
            "first": "A", "second": "C", "only_first": 80, "only_second": 38, "n": 541,
            "source": "privates Eval-Protokoll, 09.12. 12:20 (McNemar strict, p=0,00014)",
        },
        {
            "first": "A", "second": "D", "only_first": 53, "only_second": 41, "n": 541,
            "source": "privates Eval-Protokoll, 09.12. 12:20 (McNemar strict, p=0,26)",
        },
    ]
}
REPORTED_ACCURACY = {
    "ifeval": {"A": 0.891, "C": 0.813, "D": 0.869},
    "gpqa": {"A": 0.884, "B": 0.894, "C": 0.838, "D": 0.843},
    "humanevalplus": {"A": 0.939, "B": 0.933, "C": 0.921, "D": 0.915},
}
#: Speed and runaways as reported (arm A needed 9.4 hours for HumanEval+, arm C 296 seconds).
META = {
    "humanevalplus": {
        "runtime_s": {"A": 33738, "C": 296},
        "runaways_to_262k": {"A": 3, "B": 4, "C": 0, "D": 0},
        "source": "privates Eval-Protokoll, 09.12. 04:30",
    },
    "ifeval": {
        "runaways_to_262k": {"A": 12},
        "source": "privates Eval-Protokoll, 09.12. 12:20 (12 von 541, alle strict falsch)",
    },
    "gpqa": {
        "runaways_to_262k": {"B": 2},
        "source": "privates Eval-Protokoll, 10.12. 12:40",
    },
}


def _read(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def collect(spark_eval: Path, arms: Path) -> dict[str, Any]:
    gpqa = _read(spark_eval / "gpqa_merged_per_item.json")
    humaneval = {
        "A": _read(spark_eval / "A-fn-merged" / "humaneval_score.json")["plus_per_item"],
        "B": _read(spark_eval / "B-fn-inj" / "humaneval_score.json")["plus_per_item"],
        "C": _read(arms / "C-q4" / "humaneval_score.json")["plus_per_item"],
        "D": _read(arms / "D-q4-inj" / "humaneval_score.json")["plus_per_item"],
    }
    ifeval = {"A": _read(spark_eval / "A-fn-merged" / "ifeval_score.json")["strict_per_item"]}
    benchmarks: dict[str, Any] = {
        "gpqa": {
            "class": "science_reasoning",
            "metric": "GPQA Diamond, richtig (0/1)",
            "items": {arm: gpqa[arm] for arm in ("A", "C", "D")},
        },
        "humanevalplus": {
            "class": "function_code",
            "metric": "HumanEval+ plus pass@1 (0/1)",
            "items": humaneval,
        },
        "ifeval": {
            "class": "strict_format",
            "metric": "IFEval strict, prompt level (0/1)",
            "items": ifeval,
            "pairs": PAIR_SUMMARIES["ifeval"],
        },
    }
    for name, bench in benchmarks.items():
        lengths = {arm: len(vector) for arm, vector in bench["items"].items()}
        if len(set(lengths.values())) != 1:
            raise SystemExit(f"{name}: arms have different lengths {lengths}")
        bench["n"] = next(iter(lengths.values()))
        for arm, vector in bench["items"].items():
            if any(v not in (0, 1) for v in vector):
                raise SystemExit(f"{name}/{arm}: per-item values must be 0 or 1")
        bench["accuracy_reported"] = REPORTED_ACCURACY[name]
        bench["meta"] = META[name]
    return {
        "version": 1,
        "generated": "2026-12-11",
        "note": (
            "Nur 0/1 je Item, keine Prompts, keine Antworten. Arm A/B: GPU-B ohne/mit Injektion, C/D: GPU-A "
            "ohne/mit Injektion. T=0, xhigh, ohne Token- und Zeitgrenze. Items in Benchmark-Reihenfolge."
        ),
        "arms": ARMS,
        "benchmarks": benchmarks,
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--spark-eval", type=Path, default=DEFAULT_SPARK_EVAL)
    parser.add_argument("--arms", type=Path, required=True, help="directory with C-q4/ and D-q4-inj/ (humaneval_score.json)")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args(argv)
    data = collect(args.spark_eval, args.arms)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(data, ensure_ascii=False, separators=(",", ":")) + "\n", encoding="utf-8")
    print(f"wrote {args.out}: " + ", ".join(f"{k} n={v['n']} arms={sorted(v['items'])}" for k, v in data["benchmarks"].items()))
    return 0


if __name__ == "__main__":
    sys.exit(main())
