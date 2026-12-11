"""Calibration and measurement of the redundancy check (AP-09).

    python -m eval.inject.calibrate [--labelset FILE] [--embedder standin|http] [--embed-url URL --embed-model NAME]
                                    [--reranker none|standin] [--sweep] [--out-dir DIR] [--latency]

What it does, in order:

1. Reads the label set (``build_labelset.py``) and builds the IDF table from the distinct chunks in it.
2. Runs the real ``RedundancyChecker`` over every conversation that has candidates and records what each stage
   *measured* (``measure(..., exhaustive=True)``), so thresholds can be changed without running it again.
3. Scores the verdicts against the labels (T4): ``fälschlich übersprungen`` = chunks that should be injected
   but are skipped; ``fälschlich injiziert`` = chunks that should be skipped but are injected, plus the
   no-concept conversations for which the novelty check (AP-08) would still start a retrieval.
4. With ``--sweep``: searches the threshold grid on a train part of the set and reports the chosen thresholds
   on the held-out test part. The chosen numbers are written as a proposal.
5. With ``--latency``: measures the cost of each stage (cold: empty cache; warm: one new message in a tool
   loop; large: about 8 000 tokens of context and 8 candidates) and says on which machine.

**A run with the stand-in embedder is a harness self-test.** Its numbers say nothing about the real embedding
model, and the proposal it writes keeps ``status: startwerte``. Only a run with ``--embedder http`` against the
real service (and the real label set) may write ``status: kalibriert``; the script refuses to do otherwise.
No text is ever printed; reports carry counts, rates and ids only.
"""

from __future__ import annotations

import argparse
import asyncio
import itertools
import json
import math
import os
import platform
import statistics
import sys
import time
import zlib
from collections import Counter, defaultdict
from collections.abc import Sequence
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import yaml

from eval.inject.build_labelset import load
from eval.inject.standin import HashingEmbedder, OverlapReranker
from gateway.stages.inject.concepts import (
    WORD_RE,
    ConceptExtractor,
    IdfTable,
    MemoryTitleIndex,
    TitleEntry,
    prepare,
    stem,
)
from gateway.stages.inject.embed_cache import Embedder, EmbeddingCache, Reranker
from gateway.stages.inject.embed_client import HttpEmbedder
from gateway.stages.inject.novelty import NoveltyChecker
from gateway.stages.inject.redundancy import (
    Features,
    RedundancyChecker,
    RedundancyConfig,
    decide,
    load_config,
)
from gateway.stages.inject.retrieve import Chunk

REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_LABELSET = Path(__file__).with_name("labelset.jsonl")
#: T4 criteria (DESIGN.md).
MAX_FALSE_SKIP = 0.05
MAX_FALSE_INJECT = 0.15
#: Safety margin used while choosing thresholds on the train part.
TRAIN_FALSE_SKIP = 0.04
TRAIN_FALSE_INJECT = 0.13


# --------------------------------------------------------------------------- data


@dataclass
class Item:
    record: dict[str, Any]
    chunks: list[Chunk]
    feats: list[Features]
    client: bool


def to_chunk(raw: dict[str, Any], *, vector: Sequence[float] | None = None, model: str | None = None) -> Chunk:
    return Chunk(
        chunk_id=raw["chunk_id"], source=raw["source"], source_class=raw["class"], declared_class=raw["class"],
        provenance=raw["provenance"], as_of=raw.get("as_of"), title=raw["title"], text=raw["text"],
        vector_model=model if vector is not None else None,
        vector=tuple(vector) if vector is not None else None, score=1.0,
    )


def build_idf(records: Sequence[dict[str, Any]]) -> IdfTable:
    """IDF over the distinct chunks of the label set (the corpus of this run)."""
    texts: dict[str, str] = {}
    for record in records:
        for cand in record["candidates"]:
            texts[cand["chunk_id"]] = cand["text"]
    df: Counter[str] = Counter()
    for text in texts.values():
        df.update({stem(w.casefold()) for w in WORD_RE.findall(prepare(text))})
    return IdfTable.from_document_frequencies(df, max(1, len(texts)))


def build_novelty(records: Sequence[dict[str, Any]], idf: IdfTable) -> NoveltyChecker:
    titles: dict[str, TitleEntry] = {}
    for record in records:
        for cand in record["candidates"]:
            titles[cand["title"]] = TitleEntry(cand["title"], cand["source"], cand["class"])
    index = MemoryTitleIndex(titles.values())
    return NoveltyChecker(ConceptExtractor(title_index=index, idf=idf))


def make_embedder(args: argparse.Namespace) -> Embedder:
    if args.embedder == "http":
        if not args.embed_url or not args.embed_model:
            raise SystemExit("--embedder http needs --embed-url and --embed-model")
        key = os.environ.get(args.embed_key_env) if args.embed_key_env else None
        return HttpEmbedder(args.embed_url, args.embed_model, api_key=key)
    return HashingEmbedder()


def is_standin(embedder: Embedder | None, reranker: Reranker | None) -> bool:
    return isinstance(embedder, HashingEmbedder) or isinstance(reranker, OverlapReranker)


# --------------------------------------------------------------------------- measuring


async def measure_all(
    records: Sequence[dict[str, Any]], checker: RedundancyChecker
) -> tuple[list[Item], list[dict[str, Any]]]:
    """Every conversation with candidates, measured exhaustively; the no-concept ones are returned separately."""
    embedder = checker.embedder
    vectors: dict[str, Any] = {}
    if embedder is not None:
        for record in records:
            for cand in record["candidates"]:
                if cand["chunk_id"] not in vectors:
                    vectors[cand["chunk_id"]] = await checker.cache.vector_for_text(embedder, cand["text"])
    items: list[Item] = []
    no_candidates: list[dict[str, Any]] = []
    for record in records:
        if not record["candidates"]:
            no_candidates.append(record)
            continue
        chunks = [
            to_chunk(c, vector=vectors.get(c["chunk_id"]), model=embedder.model if embedder else None)
            for c in record["candidates"]
        ]
        feats, ctx = await checker.measure(record["messages"], chunks, ledger=record["ledger"], exhaustive=True)
        items.append(Item(record, chunks, feats, bool(ctx.client_classes)))
    return items, no_candidates


# --------------------------------------------------------------------------- scoring


def wilson_upper(k: int, n: int, z: float = 1.96) -> float:
    """Upper end of the Wilson 95 % interval of a rate k/n (an honest bound for small sets)."""
    if n == 0:
        return 0.0
    p = k / n
    centre = p + z * z / (2 * n)
    spread = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n))
    return (centre + spread) / (1 + z * z / n)


def score(
    items: Sequence[Item],
    novelty_proceeds: dict[str, bool],
    cfg: RedundancyConfig,
    *,
    r3_available: bool,
    detail: bool = False,
) -> dict[str, Any]:
    pos = neg = false_skip = false_inject = 0
    conv_skip_bad = conv_inject_bad = 0
    stage_decided: Counter[str] = Counter()
    stage_wrong: Counter[str] = Counter()
    by_group: dict[str, Counter[str]] = defaultdict(Counter)
    by_form: dict[str, Counter[str]] = defaultdict(Counter)
    for item in items:
        expect = item.record["expect"]
        bad_skip = bad_inject = False
        for f in item.feats:
            verdict = decide(f, cfg, client=item.client, r3_available=r3_available)
            want = expect[f.chunk.chunk_id]
            stage_decided[verdict.stage] += 1
            if want == "inject":
                pos += 1
                wrong = not verdict.inject
                if wrong:
                    false_skip += 1
                    bad_skip = True
            else:
                neg += 1
                wrong = verdict.inject
                if wrong:
                    false_inject += 1
                    bad_inject = True
            if wrong:
                stage_wrong[verdict.stage] += 1
            by_group[item.record["group"]]["n"] += 1
            by_group[item.record["group"]]["wrong"] += int(wrong)
            by_form[f"{item.record['group']}/{item.record['form']}"]["n"] += 1
            by_form[f"{item.record['group']}/{item.record['form']}"]["wrong"] += int(wrong)
        conv_skip_bad += bad_skip
        conv_inject_bad += bad_inject
    novelty_bad = sum(1 for proceeds in novelty_proceeds.values() if proceeds)
    neg_total = neg + len(novelty_proceeds)
    inject_total = false_inject + novelty_bad
    out: dict[str, Any] = {
        "chunks_should_inject": pos,
        "chunks_should_skip": neg,
        "no_concept_conversations": len(novelty_proceeds),
        "false_skip": false_skip,
        "false_skip_rate": false_skip / pos if pos else 0.0,
        "false_skip_upper95": wilson_upper(false_skip, pos),
        "false_inject": inject_total,
        "false_inject_rate": inject_total / neg_total if neg_total else 0.0,
        "false_inject_upper95": wilson_upper(inject_total, neg_total),
        "false_inject_of_chunks": false_inject,
        "false_inject_of_no_concept": novelty_bad,
        "conversations_with_false_skip": conv_skip_bad,
        "conversations_with_false_inject": conv_inject_bad + novelty_bad,
    }
    out["meets_t4"] = out["false_skip_rate"] <= MAX_FALSE_SKIP and out["false_inject_rate"] <= MAX_FALSE_INJECT
    if detail:
        out["by_stage"] = {s: {"decided": stage_decided[s], "wrong": stage_wrong[s]} for s in sorted(stage_decided)}
        out["by_group"] = {k: dict(v) for k, v in sorted(by_group.items())}
        out["by_form"] = {k: dict(v) for k, v in sorted(by_form.items())}
    return out


def measures_by_form(items: Sequence[Item]) -> dict[str, dict[str, Any]]:
    """Min / median / max of what R1 and R2 measured, per form (to see where the thresholds sit)."""
    values: dict[str, dict[str, list[float]]] = defaultdict(lambda: {"r1": [], "r2": [], "run_share": []})
    for item in items:
        key = f"{item.record['group']}/{item.record['form']}"
        for f in item.feats:
            if f.early is not None:
                continue
            for name, value in (("r1", f.r1), ("r2", f.r2), ("run_share", f.run_share)):
                if value is not None:
                    values[key][name].append(value)
    out: dict[str, dict[str, Any]] = {}
    for key, series in sorted(values.items()):
        out[key] = {
            name: ({"n": len(v), "min": round(min(v), 3), "median": round(statistics.median(v), 3), "max": round(max(v), 3)} if v else None)
            for name, v in series.items()
        }
    return out


def is_train(record_id: str) -> bool:
    """Seven in ten conversations tune thresholds, three in ten are held out (stable by id)."""
    return zlib.crc32(record_id.encode()) % 10 < 7


def with_thresholds(
    cfg: RedundancyConfig, r1_red: float, r1_new: float, r2_red: float, r2_new: float, skip_same_class: bool | None = None
) -> RedundancyConfig:
    update: dict[str, Any] = {
        "r1": cfg.r1.model_copy(update={"redundant_at": r1_red, "new_at": r1_new}),
        "r2": cfg.r2.model_copy(update={"redundant_at": r2_red, "new_at": r2_new}),
    }
    if skip_same_class is not None:
        update["client_retrieval"] = cfg.client_retrieval.model_copy(update={"skip_same_class": skip_same_class})
    return cfg.model_copy(update=update)


def sweep(
    items: Sequence[Item], novelty: dict[str, bool], cfg: RedundancyConfig, *, r3_available: bool
) -> list[dict[str, Any]]:
    grid_r1_red = [round(0.45 + 0.05 * i, 2) for i in range(9)]
    grid_r1_new = [round(0.05 + 0.05 * i, 2) for i in range(7)]
    grid_r2_red = [round(0.70 + 0.025 * i, 3) for i in range(11)]
    grid_r2_new = [round(0.40 + 0.05 * i, 2) for i in range(8)]
    results: list[dict[str, Any]] = []
    for skip, r1_red, r1_new, r2_red, r2_new in itertools.product(
        (True, False), grid_r1_red, grid_r1_new, grid_r2_red, grid_r2_new
    ):
        if r1_new >= r1_red or r2_new >= r2_red:
            continue
        candidate = with_thresholds(cfg, r1_red, r1_new, r2_red, r2_new, skip)
        scored = score(items, novelty, candidate, r3_available=r3_available)
        results.append(
            {"skip_same_class": skip, "r1_redundant_at": r1_red, "r1_new_at": r1_new,
             "r2_redundant_at": r2_red, "r2_new_at": r2_new, **scored}
        )
    return results


def choose(rows: Sequence[dict[str, Any]], start: RedundancyConfig) -> dict[str, Any] | None:
    """Fewest false injections with false skips under the train limit; among equals, nearest to the start values."""
    ok = [r for r in rows if r["false_skip_rate"] <= TRAIN_FALSE_SKIP]
    if not ok:
        return None

    def distance(r: dict[str, Any]) -> float:
        return (
            abs(r["r1_redundant_at"] - start.r1.redundant_at) + abs(r["r1_new_at"] - start.r1.new_at)
            + abs(r["r2_redundant_at"] - start.r2.redundant_at) + abs(r["r2_new_at"] - start.r2.new_at)
        )

    return min(
        ok,
        key=lambda r: (round(r["false_inject_rate"], 6), r["false_skip_rate"], r["skip_same_class"] != start.client_retrieval.skip_same_class, distance(r)),
    )


# --------------------------------------------------------------------------- latency


def _percentile(values: Sequence[float], q: float) -> float:
    ordered = sorted(values)
    if not ordered:
        return 0.0
    index = min(len(ordered) - 1, max(0, math.ceil(q * len(ordered)) - 1))
    return ordered[index]


def _summarise(rows: Sequence[dict[str, float]]) -> dict[str, dict[str, float]]:
    keys = sorted({k for row in rows for k in row})
    return {k: {"p50": round(statistics.median([r.get(k, 0.0) for r in rows]), 3), "p95": round(_percentile([r.get(k, 0.0) for r in rows], 0.95), 3)} for k in keys}


async def latency(
    records: Sequence[dict[str, Any]], make_checker: Any, embedder: Embedder | None, *, reps: int = 1
) -> dict[str, Any]:
    """Cold, warm and large scenarios. ``total`` excludes nothing; ``r2_embed`` is the embedding call itself."""
    out: dict[str, Any] = {}
    cases = [r for r in records if r["candidates"]]

    async def run(case: dict[str, Any], checker: RedundancyChecker, extra: list[dict[str, Any]] | None = None) -> dict[str, float]:
        vecs = {}
        for cand in case["candidates"]:
            vecs[cand["chunk_id"]] = (
                await checker.cache.vector_for_text(embedder, cand["text"]) if embedder is not None else None
            )
        chunks = [to_chunk(c, vector=vecs[c["chunk_id"]], model=embedder.model if embedder else None) for c in case["candidates"]]
        messages = list(case["messages"]) + (extra or [])
        result = await checker.check(messages, chunks, ledger=case["ledger"])
        row = dict(result.timings_ms)
        row["total"] = result.total_ms
        row["embedded_windows"] = float(result.embedded)
        row["reused_windows"] = float(result.reused)
        return row

    cold: list[dict[str, float]] = []
    warm: list[dict[str, float]] = []
    for _ in range(reps):
        for case in cases:
            cold.append(await run(case, make_checker()))
            checker = make_checker()
            await run(case, checker)  # the earlier steps of the tool loop
            tool_step = [
                {"role": "assistant", "content": None, "tool_calls": [{"id": "c1", "type": "function", "function": {"name": "read_file", "arguments": "{}"}}]},
                {"role": "tool", "tool_call_id": "c1", "content": "Eckdaten: 48 Teilnehmer, Gemeindehaus, Beginn 15 Uhr, Anreise über die Hauptstraße."},
            ]
            warm.append(await run(case, checker, tool_step))
    out["cold"] = {"n": len(cold), **_summarise(cold)}
    out["warm"] = {"n": len(warm), **_summarise(warm)}

    # large: about 8 000 tokens of context (around 6 150 words) and 8 candidates, built from the label set's chunks
    texts = list({c["chunk_id"]: c["text"] for r in records for c in r["candidates"]}.items())
    large: list[dict[str, float]] = []
    big_cases: list[dict[str, Any]] = []
    for start in range(0, max(1, len(texts) - 80), 11)[:8]:
        window = texts[start : start + 80]
        context_texts = [t for _, t in window[:72]]
        cands = [
            {"chunk_id": cid, "source": "synth-offen", "class": "lokal-offen", "provenance": "offen:synth-offen", "title": "t", "text": t}
            for cid, t in window[72:80]
        ]
        if len(cands) < 8:
            continue
        messages = [{"role": "system", "content": "Sachlicher Assistent."}]
        for i, t in enumerate(context_texts):
            messages.append({"role": "user" if i % 2 == 0 else "assistant", "content": t})
        messages.append({"role": "user", "content": "Was gilt hier?"})
        big_cases.append({"messages": messages, "candidates": cands, "ledger": []})
    large_warm: list[dict[str, float]] = []
    tool_step = [
        {"role": "assistant", "content": None, "tool_calls": [{"id": "c1", "type": "function", "function": {"name": "read_file", "arguments": "{}"}}]},
        {"role": "tool", "tool_call_id": "c1", "content": "Eckdaten: 48 Teilnehmer, Gemeindehaus, Beginn 15 Uhr, Anreise über die Hauptstraße."},
    ]
    for _ in range(reps):
        for case in big_cases:
            large.append(await run(case, make_checker()))
            checker = make_checker()
            await run(case, checker)
            large_warm.append(await run(case, checker, tool_step))
    if large:
        words = sum(len(str(m["content"]).split()) for m in big_cases[0]["messages"])
        meta = {"context_words": words, "approx_tokens": round(words * 1.3), "candidates": 8}
        out["large_cold"] = {"n": len(large), **meta, **_summarise(large)}
        out["large_warm"] = {"n": len(large_warm), **meta, **_summarise(large_warm)}
    return out


def machine() -> dict[str, str]:
    return {
        "system": platform.system(), "machine": platform.machine(), "platform": platform.platform(),
        "python": platform.python_version(), "cpus": str(os.cpu_count()),
        "note": "Mac-Messung, nicht der Zielknoten" if platform.system() == "Darwin" else "Linux-Messung; Zielknoten nur, wenn --hardware-label es sagt",
    }


# --------------------------------------------------------------------------- main


async def run(args: argparse.Namespace) -> dict[str, Any]:
    records = load(Path(args.labelset))
    idf = build_idf(records)
    base = load_config(args.config)
    embedder: Embedder | None = None if args.embedder == "none" else make_embedder(args)
    reranker: Reranker | None = OverlapReranker() if args.reranker == "standin" else None
    if reranker is not None:
        base = base.model_copy(update={"r3": base.r3.model_copy(update={"enabled": True})})
    standin = is_standin(embedder, reranker)

    def make_checker() -> RedundancyChecker:
        return RedundancyChecker(base, idf=idf, embedder=embedder, reranker=reranker, cache=EmbeddingCache(base.r2.cache_entries))

    checker = make_checker()
    items, no_candidates = await measure_all(records, checker)
    novelty_checker = build_novelty(records, idf)
    novelty = {
        r["id"]: novelty_checker.assess(r["messages"], allowed_classes=("lokal-offen",)).proceed for r in no_candidates
    }
    r3_available = reranker is not None
    report: dict[str, Any] = {
        "generated": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "labelset": str(Path(args.labelset).name),
        "conversations": len(records),
        "embedder": embedder.model if embedder else None,
        "reranker": "standin-overlap" if reranker else None,
        "standin": standin,
        "config_status_in": base.status,
        "idf_documents": len({c["chunk_id"] for r in records for c in r["candidates"]}),
        "start": {"thresholds": _thresholds(base), "all": score(items, novelty, base, r3_available=r3_available, detail=True)},
    }
    if args.sweep:
        train = [i for i in items if is_train(i.record["id"])]
        test = [i for i in items if not is_train(i.record["id"])]
        nov_train = {k: v for k, v in novelty.items() if is_train(k)}
        nov_test = {k: v for k, v in novelty.items() if not is_train(k)}
        rows = sweep(train, nov_train, base, r3_available=r3_available)
        best = choose(rows, base)
        report["sweep"] = {"grid_points": len(rows), "train_conversations": len(train) + len(nov_train), "test_conversations": len(test) + len(nov_test)}
        if best is None:
            report["sweep"]["chosen"] = None
        else:
            chosen = with_thresholds(
                base, best["r1_redundant_at"], best["r1_new_at"], best["r2_redundant_at"], best["r2_new_at"], best["skip_same_class"]
            )
            report["sweep"]["chosen"] = _thresholds(chosen)
            report["sweep"]["train"] = score(train, nov_train, chosen, r3_available=r3_available)
            report["sweep"]["test"] = score(test, nov_test, chosen, r3_available=r3_available, detail=True)
            report["sweep"]["start_on_test"] = score(test, nov_test, base, r3_available=r3_available)
            report["_chosen_config"] = chosen
    report["measures_by_form"] = measures_by_form(items)
    if args.ablate_client_class:
        flipped = not base.client_retrieval.skip_same_class
        other = base.model_copy(update={"client_retrieval": base.client_retrieval.model_copy(update={"skip_same_class": flipped})})
        report[f"ablation_skip_same_class_{str(flipped).lower()}"] = score(items, novelty, other, r3_available=r3_available, detail=True)
    if args.latency:
        report["latency"] = await latency(records, make_checker, embedder, reps=args.reps)
        report["machine"] = machine() | ({"label": args.hardware_label} if args.hardware_label else {})
    if isinstance(embedder, HttpEmbedder):
        await embedder.aclose()
    return report


def _thresholds(cfg: RedundancyConfig) -> dict[str, float | bool]:
    return {
        "r1_redundant_at": cfg.r1.redundant_at, "r1_new_at": cfg.r1.new_at,
        "r2_redundant_at": cfg.r2.redundant_at, "r2_new_at": cfg.r2.new_at,
        "skip_same_class": cfg.client_retrieval.skip_same_class,
    }


def proposal_yaml(cfg: RedundancyConfig, *, standin: bool, labelset: str) -> str:
    """The chosen configuration as YAML. ``kalibriert`` only for a real embedder; the stand-in keeps ``startwerte``."""
    data = json.loads(cfg.model_dump_json())
    if standin:
        data["status"], data["calibrated_on"] = "startwerte", None
        header = "# VORSCHLAG aus einem Harness-Selbsttest mit Attrappe (Hash-Einbettung). Nicht kalibriert, nicht übernehmen.\n"
    else:
        data["status"] = "kalibriert"
        data["calibrated_on"] = f"{labelset} {datetime.now(timezone.utc).date().isoformat()}"
        header = "# Kalibriert mit eval/inject/calibrate.py (echter Einbettungsdienst).\n"
    return header + yaml.safe_dump(data, sort_keys=False, allow_unicode=True)


def parse_args(argv: Sequence[str] | None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--labelset", default=str(DEFAULT_LABELSET))
    p.add_argument("--config", default=None, help="starting configuration (default: the packaged start values)")
    p.add_argument("--embedder", choices=("standin", "http", "none"), default="standin")
    p.add_argument("--embed-url", default=None)
    p.add_argument("--embed-model", default=None)
    p.add_argument("--embed-key-env", default=None, help="name of the environment variable that holds the key (never the key itself)")
    p.add_argument("--reranker", choices=("none", "standin"), default="none")
    p.add_argument("--sweep", action="store_true")
    p.add_argument("--ablate-client-class", action="store_true")
    p.add_argument("--latency", action="store_true")
    p.add_argument("--reps", type=int, default=1)
    p.add_argument("--hardware-label", default=None)
    p.add_argument("--out-dir", default=str(REPO_ROOT / "runs" / "inject-calibration"))
    p.add_argument("--tag", default=None)
    return p.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    args = parse_args(argv)
    started = time.time()
    report = asyncio.run(run(args))
    chosen = report.pop("_chosen_config", None)
    tag = args.tag or datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    out_dir = Path(args.out_dir) / tag
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "result.json").write_text(json.dumps(report, indent=2, ensure_ascii=False, sort_keys=True), encoding="utf-8")
    if chosen is not None:
        (out_dir / "proposal.yaml").write_text(
            proposal_yaml(chosen, standin=report["standin"], labelset=report["labelset"]), encoding="utf-8"
        )
    start = report["start"]["all"]
    print(f"labelset {report['labelset']}: embedder={report['embedder']} standin={report['standin']}", file=sys.stderr)
    print(
        f"start values: false skip {start['false_skip_rate']:.3f}, false inject {start['false_inject_rate']:.3f}, "
        f"T4 {'met' if start['meets_t4'] else 'NOT met'}; result in {out_dir} ({time.time() - started:.1f} s)",
        file=sys.stderr,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
