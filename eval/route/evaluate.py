"""Offline evaluation of the router and the latency check (DESIGN.md (e), evaluation plan 1 and 2).

    python -m eval.route.evaluate offline --arms-data eval/route/data/arms_per_item.json
    python -m eval.route.evaluate offline --data DATASET.jsonl [SENSITIVE.jsonl] --predictions oof_predictions.jsonl
    python -m eval.route.evaluate latency --model router-model.npz [--encoder SPEC] [--bodies FILE]

``offline`` replays the router over paired benchmark items: for every item it takes the class the
router assigned (the out-of-fold prediction of the model, or the abstention), applies the dominance
table to get the model the router would choose, looks up whether that model's arm got the item
right, and compares the result with "always GPU-B" (the incumbent), "always GPU-A" and the
oracle. It does **not** replay the hard rules; they act on structure and capability, not on quality.

**Non-inferiority** is the test of the design: on the items the router redirects, the discordant
pairs (only the router's choice right, only GPU-B right) go into the exact test of
``gateway/stages/route/stats.py`` (both lower bounds, one-sided 95 %, margin from the table,
1 percentage point), per benchmark and pooled. With no redirect, the router is identical to the
incumbent and the report says so instead of testing nothing.

``--arms-data`` runs this on the data in the repository (``arms_per_item.json``, no prompts). There
is no model prediction for those items yet, so the class is the one of the benchmark of origin: a
perfect class head, which is an upper bound on what a real head can add. The result is the same as
``eval.route.replay``; it is here so that the pipeline is complete and tested end to end. The
numbers of a real model need the real prompts and a trained model (see ``docs/router-modell.md``).

``latency`` measures ``RouterModel.predict_body`` (parse, encode, heads) one request at a time and
compares the p95 with the budget of 30 ms.
"""

from __future__ import annotations

import argparse
import json
import sys
from collections import defaultdict
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Final

from eval.route.dataset import DatasetError, read_items
from eval.route.replay import DEFAULT_DATA
from gateway.stages.route.dominance import DominanceTable, load_dominance
from gateway.stages.route.rules import AUTO_MODEL, choose_for_class
from gateway.stages.route.stats import NonInferiority, non_inferiority

INCUMBENT: Final = "gpu-b"
CANDIDATE: Final = "gpu-a"
#: arm letters per (model, injection)
ARMS: Final = {(INCUMBENT, False): "A", (INCUMBENT, True): "B", (CANDIDATE, False): "C", (CANDIDATE, True): "D"}
#: class used when the model abstains: the benchmark prompts carry no structure, so v0 would say "general"
ABSTAIN_CLASS: Final = "general"


@dataclass(frozen=True)
class EvalRow:
    group: str
    id: str
    #: class of the benchmark or label of origin
    true_cls: str
    #: class the router assigned, None if it abstained
    pred_cls: str | None
    #: 0/1 per arm letter; missing arms are simply absent
    arms: Mapping[str, int]


def arm_for(model: str | None, injection: bool) -> str | None:
    return ARMS.get((model, injection)) if model else None


def choose(table: DominanceTable, pred_cls: str | None) -> str:
    """The model the router would choose for a request of this class (abstention counts as ``general``)."""
    decision = choose_for_class(table, pred_cls or ABSTAIN_CLASS, role=AUTO_MODEL)
    return decision.chosen or INCUMBENT


def _ni_dict(ni: NonInferiority) -> dict[str, Any]:
    out = asdict(ni)
    out.update(lower_pp=ni.lower_pp, non_inferior=ni.non_inferior)
    return out


def _summarise(rows: Sequence[EvalRow], table: DominanceTable, injection: bool) -> dict[str, Any]:
    inc_arm, cand_arm = arm_for(INCUMBENT, injection), arm_for(CANDIDATE, injection)
    usable = [r for r in rows if inc_arm in r.arms]
    n = len(usable)
    router_correct = incumbent_correct = candidate_correct = oracle = n_cand = 0
    only_router = only_incumbent = redirected = no_data = 0
    pairs_only_cand = pairs_only_inc = 0
    head_hits = head_abstained = 0
    for r in usable:
        chosen = choose(table, r.pred_cls)
        chosen_arm = arm_for(chosen, injection)
        if r.pred_cls is None:
            head_abstained += 1
        elif r.pred_cls == r.true_cls:
            head_hits += 1
        if chosen_arm is None or chosen_arm not in r.arms:
            no_data += 1
            continue
        a = r.arms[inc_arm]
        c = r.arms[chosen_arm]
        router_correct += c
        incumbent_correct += a
        if chosen != INCUMBENT:
            redirected += 1
            only_router += int(c == 1 and a == 0)
            only_incumbent += int(a == 1 and c == 0)
        if cand_arm in r.arms:
            n_cand += 1
            candidate_correct += r.arms[cand_arm]
            oracle += int(a or r.arms[cand_arm])
            pairs_only_cand += int(r.arms[cand_arm] == 1 and a == 0)
            pairs_only_inc += int(a == 1 and r.arms[cand_arm] == 0)
    counted = n - no_data
    result: dict[str, Any] = {
        "n": n,
        "n_compared": counted,
        "no_data": no_data,
        "router_accuracy": router_correct / counted if counted else None,
        "incumbent_accuracy": incumbent_correct / counted if counted else None,
        "candidate_accuracy": candidate_correct / n_cand if n_cand else None,
        "oracle_accuracy": oracle / n_cand if n_cand else None,
        "redirected": redirected,
        "head": {"hits": head_hits, "abstained": head_abstained, "wrong": n - head_hits - head_abstained},
    }
    if counted == 0:
        result["router_vs_incumbent"] = None
    elif redirected == 0:
        result["router_vs_incumbent"] = {"identical": True, "redirected": 0}
    else:
        ni = non_inferiority(only_router, only_incumbent, counted, margin_pp=table.margin_pp, alpha=table.alpha, redirected=redirected)
        result["router_vs_incumbent"] = {"identical": False, "redirected": redirected, **_ni_dict(ni)}
    if n_cand and n_cand == n:
        ni = non_inferiority(pairs_only_cand, pairs_only_inc, n_cand, margin_pp=table.margin_pp, alpha=table.alpha)
        result["always_candidate_vs_incumbent"] = _ni_dict(ni)
    return result


def evaluate_router(
    rows: Iterable[EvalRow], table: DominanceTable, *, injection: bool = False, meta: Mapping[str, Mapping[str, Any]] | None = None
) -> dict[str, Any]:
    """Per group and pooled comparison of the router with the incumbent, the candidate and the oracle."""
    rows = list(rows)
    by_group: dict[str, list[EvalRow]] = defaultdict(list)
    for r in rows:
        by_group[r.group].append(r)
    groups = {name: _summarise(items, table, injection) for name, items in sorted(by_group.items())}
    pooled = _summarise(rows, table, injection)
    return {
        "injection": injection,
        "margin_pp": table.margin_pp,
        "alpha": table.alpha,
        "incumbent_arm": arm_for(INCUMBENT, injection),
        "candidate_arm": arm_for(CANDIDATE, injection),
        "router_redirects": pooled["redirected"] > 0,
        "groups": groups,
        "pooled": pooled,
        "meta": dict(meta or {}),
    }


# --------------------------------------------------------------------------- inputs


def rows_from_arms_data(data: Mapping[str, Any]) -> tuple[list[EvalRow], dict[str, Any]]:
    """The repository's per-item arm data with the class of the benchmark as the router's class (perfect head)."""
    rows: list[EvalRow] = []
    meta: dict[str, Any] = {}
    for name, bench in data["benchmarks"].items():
        items = bench["items"]
        for k in range(bench["n"]):
            rows.append(
                EvalRow(
                    group=name, id=str(k), true_cls=bench["class"], pred_cls=bench["class"],
                    arms={arm: int(values[k]) for arm, values in items.items() if k < len(values)},
                )
            )
        if bench.get("meta"):
            meta[name] = bench["meta"]
    return rows, meta


def rows_from_predictions(data_paths: Iterable[Path], predictions: Path) -> list[EvalRow]:
    items = {(i.group, i.id): i for i in read_items(data_paths)}
    rows: list[EvalRow] = []
    seen: set[tuple[str, str]] = set()
    for number, line in enumerate(predictions.read_text(encoding="utf-8").splitlines(), 1):
        if not line.strip():
            continue
        record = json.loads(line)
        key = (record["group"], str(record["id"]))
        item = items.get(key)
        if item is None:
            raise DatasetError(f"{predictions.name}:{number}: prediction for an item that is not in the data")
        if item.arms is None:
            continue
        seen.add(key)
        # items whose class was never in the training part of their fold are not evaluable: leave them out
        if not record.get("evaluable", True):
            continue
        rows.append(EvalRow(item.group, item.id, item.cls, record.get("pred"), dict(item.arms)))
    if not rows:
        raise DatasetError("no evaluable items with arm results; nothing to compare")
    return rows


# --------------------------------------------------------------------------- rendering


def _pct(value: float | None) -> str:
    return "-" if value is None else f"{100 * value:.1f} %".replace(".", ",")


def _pp(value: float) -> str:
    return f"{value:+.2f}".replace(".", ",")


def _verdict(entry: Mapping[str, Any]) -> str:
    vs = entry.get("router_vs_incumbent")
    if vs is None:
        return "keine Daten"
    if vs["identical"]:
        return "identisch (nichts umgeleitet)"
    return "Nichtunterlegenheit belegt" if vs["non_inferior"] else "Nichtunterlegenheit nicht belegt"


def render_markdown(result: Mapping[str, Any], *, head_label: str) -> str:
    inc, cand = result["incumbent_arm"], result["candidate_arm"]
    lines = [
        f"Offline-Wiedergabe, Arme {inc} (GPU-B) und {cand} (GPU-A){' mit Injektion' if result['injection'] else ''}; "
        f"Marge {result['margin_pp']:g} Prozentpunkt, einseitig {100 * (1 - result['alpha']):.0f} %. Klassenkopf: {head_label}.",
        "",
        f"| Gruppe | n | Router | immer {inc} | immer {cand} | Orakel | umgeleitet | nur Router | nur {inc} | Differenz (PP) | untere Grenze (PP) | Urteil |",
        "|---|---|---|---|---|---|---|---|---|---|---|---|",
    ]
    entries = [*result["groups"].items(), ("gesamt", result["pooled"])]
    for name, e in entries:
        vs = e.get("router_vs_incumbent")
        if vs and not vs["identical"]:
            counts = f"{vs['only_candidate']} | {vs['only_incumbent']} | {_pp(vs['difference_pp'])} | {_pp(vs['lower_pp'])}"
        else:
            counts = "- | - | - | -"
        lines.append(
            f"| {name} | {e['n']} | {_pct(e['router_accuracy'])} | {_pct(e['incumbent_accuracy'])} | {_pct(e['candidate_accuracy'])} "
            f"| {_pct(e['oracle_accuracy'])} | {e['redirected']} | {counts} | {_verdict(e)} |"
        )
    lines += ["", "Klassenkopf je Gruppe (Treffer, Enthaltungen, Fehlgriffe):", ""]
    for name, e in entries:
        h = e["head"]
        lines.append(f"* {name}: {h['hits']} Treffer, {h['abstained']} Enthaltungen, {h['wrong']} Fehlgriffe")
    always = [(n, e["always_candidate_vs_incumbent"]) for n, e in entries if "always_candidate_vs_incumbent" in e]
    if always:
        lines += ["", f"Zum Vergleich, nicht belegt: immer {cand} statt {inc}, gepaart.", "",
                  f"| Gruppe | nur {inc} | nur {cand} | Differenz (PP) | untere Grenze (PP) | p (McNemar) | Nichtunterlegenheit |", "|---|---|---|---|---|---|---|"]
        for name, w in always:
            lines.append(
                f"| {name} | {w['only_incumbent']} | {w['only_candidate']} | {_pp(w['difference_pp'])} | {_pp(w['lower_pp'])} "
                f"| {f'{w['p_two_sided']:.2g}'.replace('.', ',')} | {'belegt' if w['non_inferior'] else 'nicht belegt'} |"
            )
    meta = result.get("meta") or {}
    if meta:
        lines += ["", "Tempo und Runaways (nur Bericht, belegt nichts):", ""]
        for name, m in meta.items():
            parts = []
            if "runtime_s" in m:
                parts.append("Laufzeit " + ", ".join(f"{a}: {v:,} s".replace(",", ".") for a, v in m["runtime_s"].items()))
            if "runaways_to_262k" in m:
                parts.append("Runaways bis 262k Token " + ", ".join(f"{a}: {v}" for a, v in m["runaways_to_262k"].items()))
            lines.append(f"* {name}: " + "; ".join(parts))
    lines += [
        "",
        "Der Router leitet " + ("mindestens eine Klasse um." if result["router_redirects"]
                               else "nichts um: jede Anfrage bleibt bei GPU-B, die Wiedergabe ist mit „immer GPU-B“ identisch."),
    ]
    return "\n".join(lines) + "\n"


# --------------------------------------------------------------------------- CLI


def _latency_bodies(path: Path | None) -> list[bytes]:
    if path is not None:
        return [line.encode("utf-8") for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
    from eval.route.synthetic import synthetic_items  # noqa: PLC0415

    return [
        json.dumps({"model": "auto", "messages": [{"role": "system", "content": i.system}, {"role": "user", "content": i.text}]}, ensure_ascii=False).encode()
        for i in synthetic_items(12)
    ]


def _cmd_offline(args: argparse.Namespace) -> int:
    table = load_dominance(args.table)
    if args.arms_data is not None:
        data = json.loads(args.arms_data.read_text(encoding="utf-8"))
        rows, meta = rows_from_arms_data(data)
        label = "Orakel (Klasse der Benchmark-Herkunft); ein trainiertes Modell liegt auf diesen Daten nicht vor"
    else:
        if not (args.data and args.predictions):
            sys.stderr.write("error: give --arms-data, or --data together with --predictions\n")
            return 2
        rows, meta = rows_from_predictions(args.data, args.predictions), {}
        label = "gelerntes Modell, Vorhersagen außerhalb der Falte (gruppierte Kreuzvalidierung)"
    result = evaluate_router(rows, table, injection=args.injection, meta=meta)
    text = render_markdown(result, head_label=label)
    if args.arms_data is not None:
        # the IFEval pairs exist only as counts: the replay folds them in, so its pooled row covers all 903 items
        from eval.route.replay import render_markdown as render_replay, replay  # noqa: PLC0415

        text += "\nGepaarte Gegenprobe der Wiedergabe (auch mit den IFEval-Zählern):\n\n" + render_replay(replay(data, table, injection=args.injection))
    if args.markdown:
        args.markdown.parent.mkdir(parents=True, exist_ok=True)
        args.markdown.write_text(text, encoding="utf-8")
    if args.json:
        args.json.parent.mkdir(parents=True, exist_ok=True)
        args.json.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    sys.stdout.write(text)
    return 0


def _cmd_latency(args: argparse.Namespace) -> int:
    from gateway.stages.route.model import RouterModel, load_encoder, measure_latency  # noqa: PLC0415

    encoder = load_encoder(args.encoder) if args.encoder else None
    model = RouterModel.load(args.model, encoder)
    lat = measure_latency(model, _latency_bodies(args.bodies), repeats=args.repeats)
    verdict = "innerhalb des Budgets" if lat.within_budget else (
        "über dem Budget: der lokale Embedding-Dienst ist zu begründen (DESIGN.md (e), Stufe 3, v1)"
    )
    sys.stdout.write(
        f"Encoder {model.meta.encoder}, n={lat.n}: p50 {lat.p50_ms:.2f} ms, p95 {lat.p95_ms:.2f} ms, max {lat.max_ms:.2f} ms; "
        f"Budget p95 ≤ {lat.budget_ms:g} ms: {verdict}\n"
    )
    return 0 if lat.within_budget else 1


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    sub = parser.add_subparsers(dest="command", required=True)
    off = sub.add_parser("offline", help="offline replay and non-inferiority test")
    off.add_argument("--arms-data", type=Path, default=None, help=f"per-item arm data, e.g. {DEFAULT_DATA.name}")
    off.add_argument("--data", type=Path, nargs="*", default=None)
    off.add_argument("--predictions", type=Path, default=None)
    off.add_argument("--table", type=Path, default=None)
    off.add_argument("--injection", action="store_true")
    off.add_argument("--markdown", type=Path, default=None)
    off.add_argument("--json", type=Path, default=None)
    off.set_defaults(func=_cmd_offline)
    lat = sub.add_parser("latency", help="inference latency of the trained model on this CPU")
    lat.add_argument("--model", type=Path, required=True)
    lat.add_argument("--encoder", default=None, help="encoder spec when the model cannot load its own (onnx:<dir>)")
    lat.add_argument("--bodies", type=Path, default=None, help="JSON lines of chat request bodies (outside the repository)")
    lat.add_argument("--repeats", type=int, default=5)
    lat.set_defaults(func=_cmd_latency)
    args = parser.parse_args(argv)
    try:
        return args.func(args)
    except DatasetError as exc:
        sys.stderr.write(f"error: {exc}\n")
        return 2


if __name__ == "__main__":
    sys.exit(main())
