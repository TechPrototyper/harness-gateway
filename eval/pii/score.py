"""Scores PII detectors on the synthetic corpus and measures throughput (DESIGN.md T6, AP-14).

    python -m eval.pii.score                                # all offline configurations on eval/pii/corpus.jsonl
    python -m eval.pii.score --config rules+lexicon --json build/pii-score.json
    python -m eval.pii.score --backend gliner=/abs/model/dir --backend spacy=/abs/model/dir
    python -m eval.pii.score --bench                        # latency and throughput at 2 000 and 50 000 characters

Metrics per entity type (gold and prediction are matched one to one, same type, IoU >= 0.5):

* recall, precision, F1 (typed, lenient boundaries) and recall with exact boundaries
* leak recall: share of gold entities whose characters are covered to >= 90 % by predicted
  entities of any type. This is the view of the pseudonymiser: what matters is that the
  characters get replaced, not under which label.

Groups for the T6 criteria: names (PERSON, ORG), structured identifiers (IBAN, TELEFON,
EMAIL, KENNZEICHEN, AKTENZEICHEN, SONST), all entities together.

No network, no model download: neural backends only load from local directories given on the
command line, and are skipped with a note when the library or directory is missing.
"""

from __future__ import annotations

import argparse
import json
import statistics
import sys
import time
from collections import defaultdict
from pathlib import Path
from typing import Any

from pii.detector import Detector
from pii.ner import BackendUnavailable, LexiconNer, NameList, RuleNer, load_backend
from pii.recognizers_de import default_recognizers
from pii.types import ENTITY_TYPES, GROUP_NAMES, GROUP_STRUCTURED, Entity

HERE = Path(__file__).parent
IOU_MIN = 0.5
LEAK_COVERAGE = 0.9

#: T6 thresholds (DESIGN.md (h)): recall overall, names, structured identifiers
T6 = {"overall": 0.97, "names": 0.98, "structured": 0.995}


def load_jsonl(path: Path) -> list[dict[str, Any]]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


# --------------------------------------------------------------------------------------
# matching


def _iou(a: tuple[int, int], b: tuple[int, int]) -> float:
    inter = max(0, min(a[1], b[1]) - max(a[0], b[0]))
    union = (a[1] - a[0]) + (b[1] - b[0]) - inter
    return inter / union if union else 0.0


def _coverage(gold: tuple[int, int], preds: list[Entity]) -> float:
    covered = 0
    last = gold[0]
    for p in sorted(preds, key=lambda e: e.start):
        lo, hi = max(p.start, gold[0], last), min(p.end, gold[1])
        if hi > lo:
            covered += hi - lo
            last = hi
    return covered / (gold[1] - gold[0])


class Tally:
    def __init__(self) -> None:
        self.gold = 0
        self.pred = 0
        self.tp = 0
        self.tp_pred = 0
        self.exact = 0
        self.leak = 0

    def recall(self) -> float:
        return self.tp / self.gold if self.gold else float("nan")

    def precision(self) -> float:
        return self.tp_pred / self.pred if self.pred else float("nan")

    def f1(self) -> float:
        p, r = self.precision(), self.recall()
        return 2 * p * r / (p + r) if p == p and r == r and (p + r) else float("nan")

    def exact_recall(self) -> float:
        return self.exact / self.gold if self.gold else float("nan")

    def leak_recall(self) -> float:
        return self.leak / self.gold if self.gold else float("nan")

    def as_dict(self) -> dict[str, float | int]:
        return {
            "gold": self.gold, "pred": self.pred, "recall": round(self.recall(), 4), "precision": round(self.precision(), 4),
            "f1": round(self.f1(), 4), "exact_recall": round(self.exact_recall(), 4), "leak_recall": round(self.leak_recall(), 4),
        }


def score_docs(docs: list[dict[str, Any]], predict) -> dict[str, Any]:
    """``predict(text) -> list[Entity]``. Returns tallies by type, group, genre and lexicon subset."""
    by_type: dict[str, Tally] = defaultdict(Tally)
    by_group: dict[str, Tally] = defaultdict(Tally)
    by_genre: dict[str, Tally] = defaultdict(Tally)
    by_lex: dict[str, Tally] = defaultdict(Tally)
    misses: list[dict[str, Any]] = []
    false_pos: list[dict[str, Any]] = []

    def groups_of(etype: str) -> list[str]:
        out = ["all"]
        if etype in GROUP_NAMES:
            out.append("names")
        if etype in GROUP_STRUCTURED:
            out.append("structured")
        return out

    for doc in docs:
        preds: list[Entity] = predict(doc["text"])
        gold = doc["entities"]
        used: set[int] = set()
        for g in gold:
            span = (g["start"], g["end"])
            best, best_iou = None, 0.0
            for i, p in enumerate(preds):
                if i in used or p.type != g["type"]:
                    continue
                iou = _iou(span, (p.start, p.end))
                if iou > best_iou:
                    best, best_iou = i, iou
            matched = best is not None and best_iou >= IOU_MIN
            leaked = _coverage(span, preds) >= LEAK_COVERAGE
            tallies = [by_type[g["type"]], by_genre[doc["genre"]]] + [by_group[x] for x in groups_of(g["type"])]
            if g.get("lex"):
                tallies.append(by_lex[f"{g['type']}:{g['lex']}"])
            for t in tallies:
                t.gold += 1
                t.tp += matched
                t.exact += matched and (preds[best].start, preds[best].end) == span  # type: ignore[index]
                t.leak += leaked
            if matched:
                used.add(best)  # type: ignore[arg-type]
            else:
                misses.append({"id": doc["id"], "type": g["type"], "text": doc["text"][g["start"]:g["end"]], "leaked": leaked, "lex": g.get("lex")})
        for i, p in enumerate(preds):
            tallies = [by_type[p.type], by_genre[doc["genre"]]] + [by_group[x] for x in groups_of(p.type)]
            for t in tallies:
                t.pred += 1
                t.tp_pred += i in used
            if i not in used:
                false_pos.append({"id": doc["id"], "type": p.type, "text": doc["text"][p.start:p.end], "source": p.source})

    return {
        "by_type": {k: v.as_dict() for k, v in sorted(by_type.items())},
        "by_group": {k: v.as_dict() for k, v in sorted(by_group.items())},
        "by_genre": {k: v.as_dict() for k, v in sorted(by_genre.items())},
        "by_lex": {k: v.as_dict() for k, v in sorted(by_lex.items())},
        "misses": misses,
        "false_positives": false_pos,
    }


# --------------------------------------------------------------------------------------
# configurations


def offline_configs() -> dict[str, Detector]:
    names = NameList()
    return {
        "patterns": Detector(default_recognizers(), []),
        "patterns+lexicon": Detector(default_recognizers(), [LexiconNer(names)]),
        "patterns+rules": Detector(default_recognizers(), [RuleNer(names)]),
        "patterns+rules+lexicon": Detector(default_recognizers(), [RuleNer(names), LexiconNer(names)]),
    }


def neural_configs(specs: list[str]) -> tuple[dict[str, Detector], list[str]]:
    out: dict[str, Detector] = {}
    notes: list[str] = []
    names = NameList()
    for spec in specs:
        kind, _, path = spec.partition("=")
        try:
            backend = load_backend(kind, path or None, names)
        except BackendUnavailable as exc:
            notes.append(f"{spec}: skipped ({exc})")
            continue
        out[f"patterns+{kind}"] = Detector(default_recognizers(), [backend])
        out[f"patterns+rules+lexicon+{kind}"] = Detector(default_recognizers(), [RuleNer(names), LexiconNer(names), backend])
    return out, notes


def learned_configs() -> tuple[dict[str, Detector], list[str]]:
    """Trained token tagger (eval-only baseline, needs scikit-learn). Trained on a separate known-names-only corpus."""
    try:
        from eval.pii.learned_ner import train_default
    except ImportError as exc:  # pragma: no cover
        return {}, [f"learned: skipped ({exc})"]
    try:
        model = train_default()
    except BackendUnavailable as exc:
        return {}, [f"learned: skipped ({exc})"]
    names = NameList()
    return {
        "patterns+learned": Detector(default_recognizers(), [model]),
        "patterns+rules+lexicon+learned": Detector(default_recognizers(), [RuleNer(names), LexiconNer(names), model]),
    }, []


# --------------------------------------------------------------------------------------
# throughput


def make_text(docs: list[dict[str, Any]], size: int) -> str:
    parts, total = [], 0
    i = 0
    while total < size:
        t = docs[i % len(docs)]["text"]
        parts.append(t)
        total += len(t) + 2
        i += 1
    return "\n\n".join(parts)[:size]


def bench(detector: Detector, text: str, repeats: int) -> dict[str, float]:
    detector.analyze(text[:500])  # warm up (regex caches, lazy imports)
    times = []
    for _ in range(repeats):
        t0 = time.perf_counter()
        detector.analyze(text)
        times.append((time.perf_counter() - t0) * 1000)
    times.sort()
    p95 = times[min(len(times) - 1, int(round(0.95 * (len(times) - 1))))]
    p50 = statistics.median(times)
    return {"chars": len(text), "repeats": repeats, "p50_ms": round(p50, 2), "p95_ms": round(p95, 2), "chars_per_s": round(len(text) / (p50 / 1000))}


def bench_service(detector: Detector, text: str, repeats: int) -> dict[str, float]:
    """Same measurement through the HTTP app (in-process ASGI client, includes JSON and thread hand-off)."""
    from starlette.testclient import TestClient

    from pii.service import create_app

    with TestClient(create_app(detector)) as client:
        client.post("/analyze", json={"text": text[:500]})
        times = []
        for _ in range(repeats):
            t0 = time.perf_counter()
            resp = client.post("/analyze", json={"text": text})
            resp.raise_for_status()
            times.append((time.perf_counter() - t0) * 1000)
    times.sort()
    p95 = times[min(len(times) - 1, int(round(0.95 * (len(times) - 1))))]
    return {"chars": len(text), "repeats": repeats, "p50_ms": round(statistics.median(times), 2), "p95_ms": round(p95, 2)}


# --------------------------------------------------------------------------------------
# report


def _fmt(x: float) -> str:
    return "–" if x != x else f"{x:.3f}"


def t6_verdict(result: dict[str, Any]) -> dict[str, dict[str, Any]]:
    out = {}
    for key, group in (("overall", "all"), ("names", "names"), ("structured", "structured")):
        g = result["by_group"][group]
        out[key] = {
            "threshold": T6[key], "typed_recall": g["recall"], "leak_recall": g["leak_recall"],
            "pass_typed": g["recall"] >= T6[key], "pass_leak": g["leak_recall"] >= T6[key],
        }
    return out


def print_report(name: str, result: dict[str, Any], out=sys.stdout) -> None:
    print(f"\n### {name}\n", file=out)
    print("| Typ | Gold | Recall | exakt | Leck-Recall | Präzision | F1 |", file=out)
    print("|---|---:|---:|---:|---:|---:|---:|", file=out)
    rows = [(t, result["by_type"][t]) for t in ENTITY_TYPES if t in result["by_type"]]
    rows += [(f"**{g}**", result["by_group"][g]) for g in ("names", "structured", "all") if g in result["by_group"]]
    for label, r in rows:
        print(f"| {label} | {r['gold']} | {_fmt(r['recall'])} | {_fmt(r['exact_recall'])} | {_fmt(r['leak_recall'])} | {_fmt(r['precision'])} | {_fmt(r['f1'])} |", file=out)
    if result["by_lex"]:
        print("\nNach Namensquelle (Gazetteer kennt den Namen oder nicht):\n", file=out)
        print("| Typ:Quelle | Gold | Recall | Leck-Recall |", file=out)
        print("|---|---:|---:|---:|", file=out)
        for k, r in result["by_lex"].items():
            print(f"| {k} | {r['gold']} | {_fmt(r['recall'])} | {_fmt(r['leak_recall'])} |", file=out)
    verdict = t6_verdict(result)
    print("\nT6-Schwellen (Recall):", ", ".join(
        f"{k} {v['threshold']}: typisiert {_fmt(v['typed_recall'])} {'ok' if v['pass_typed'] else 'verfehlt'}, Leck {_fmt(v['leak_recall'])} {'ok' if v['pass_leak'] else 'verfehlt'}"
        for k, v in verdict.items()
    ), file=out)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--corpus", type=Path, default=HERE / "corpus.jsonl")
    ap.add_argument("--freehand", type=Path, default=HERE / "freehand.txt", help="hand-written texts with inline markup (see eval/pii/freehand.py)")
    ap.add_argument("--config", action="append", help="restrict to these configuration names")
    ap.add_argument("--backend", action="append", default=[], help="neural backend kind=/abs/local/dir (gliner, spacy, transformers)")
    ap.add_argument("--learned", action="store_true", help="add the trained token tagger (scikit-learn) as a model-based baseline")
    ap.add_argument("--json", type=Path, help="write the full result as JSON")
    ap.add_argument("--bench", action="store_true", help="measure latency and throughput")
    ap.add_argument("--bench-service", action="store_true", help="also measure through the HTTP app (in-process)")
    ap.add_argument("--show-misses", type=int, default=0, help="print N misses and N false positives per configuration")
    args = ap.parse_args(argv)

    docs = load_jsonl(args.corpus)
    freehand_docs: list[dict[str, Any]] = []
    if args.freehand.exists():
        from eval.pii.freehand import load_freehand

        freehand_docs = load_freehand(args.freehand)

    configs = offline_configs()
    extra, notes = neural_configs(args.backend)
    configs.update(extra)
    if args.learned:
        lcfg, lnotes = learned_configs()
        configs.update(lcfg)
        notes += lnotes
    if args.config:
        configs = {k: v for k, v in configs.items() if k in set(args.config)}
    full: dict[str, Any] = {"corpus": str(args.corpus), "docs": len(docs), "notes": notes, "configs": {}}
    print(f"Korpus: {args.corpus.name}, {len(docs)} Texte, {sum(len(d['entities']) for d in docs)} Entitäten")
    for note in notes:
        print(f"Hinweis: {note}")
    for name, detector in configs.items():
        result = score_docs(docs, lambda text, d=detector: d.analyze(text))
        entry: dict[str, Any] = {"corpus": result}
        print_report(name, result)
        if freehand_docs:
            fr = score_docs(freehand_docs, lambda text, d=detector: d.analyze(text))
            entry["freehand"] = fr
            g = fr["by_group"]["all"]
            print(f"\nFreihand-Satz ({len(freehand_docs)} Texte, {g['gold']} Entitäten): Recall {_fmt(g['recall'])}, Leck-Recall {_fmt(g['leak_recall'])}, Präzision {_fmt(g['precision'])}", end="")
            gn = fr["by_group"].get("names")
            if gn:
                print(f"; Namen: Recall {_fmt(gn['recall'])}, Leck {_fmt(gn['leak_recall'])}", end="")
            print()
        if args.show_misses:
            print("\nAuslassungen (Auswahl):")
            for m in result["misses"][: args.show_misses]:
                print("  ", m)
            print("Fehlalarme (Auswahl):")
            for m in result["false_positives"][: args.show_misses]:
                print("  ", m)
        full["configs"][name] = {
            "corpus": {k: v for k, v in result.items() if k not in {"misses", "false_positives"}},
            "t6": t6_verdict(result),
            "miss_count": len(result["misses"]),
            "false_positive_count": len(result["false_positives"]),
        }
        if freehand_docs:
            full["configs"][name]["freehand"] = {k: v for k, v in entry["freehand"].items() if k in {"by_group", "by_type"}}
        if args.bench:
            full["configs"][name]["bench"] = {}
            for size, repeats in ((2000, 30), (50000, 8)):
                text = make_text(docs, size)
                res = bench(detector, text, repeats)
                full["configs"][name]["bench"][str(size)] = res
                line = f"Durchsatz {size} Zeichen: p50 {res['p50_ms']} ms, p95 {res['p95_ms']} ms, {res['chars_per_s']} Zeichen/s"
                if args.bench_service:
                    srv = bench_service(detector, text, max(3, repeats // 3))
                    full["configs"][name]["bench"][f"{size}_service"] = srv
                    line += f"; über HTTP p50 {srv['p50_ms']} ms, p95 {srv['p95_ms']} ms"
                print(line)
    if args.json:
        args.json.write_text(json.dumps(full, ensure_ascii=False, indent=2, sort_keys=True), encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
