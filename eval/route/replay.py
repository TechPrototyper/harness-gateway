"""Offline replay of the router over the paired benchmark arms (AP-12, DESIGN.md (e), evaluation plan 1).

For every benchmark the router's decision is looked up and the result of the chosen arm is
taken. All items of a benchmark belong to one task class (the origin of the item is the label),
so the router decides once per benchmark; what changes between benchmarks is the class and
with it the row of the dominance table. The replay compares three things against "always
GPU-B" (arm A, or B with ``--injection``):

* **router**: what the cascade of ``gateway.stages.route.rules`` would have done with the
  shipped dominance table. Today every class stays with GPU-B, so the router *is* the
  incumbent and the comparison is an identity by construction.
* **always GPU-A** (arm C, or D): the redirect that nobody has proven. Non-inferiority is
  computed from the paired counts with the margin and level of the table (J-9), both bounds
  (``gateway.stages.route.stats``).
* **oracle**: the best arm per item, as the ceiling (only where per-item results exist).

Speed and runaways are printed from the metadata of the input; they never prove anything.

    python -m eval.route.replay [--data FILE] [--table FILE] [--injection] [--markdown FILE] [--json FILE]
"""

from __future__ import annotations

import argparse
import json
import sys
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

from gateway.stages.route.dominance import DominanceTable, load_dominance
from gateway.stages.route.rules import choose_for_class
from gateway.stages.route.stats import non_inferiority

DEFAULT_DATA = Path(__file__).resolve().parent / "data" / "arms_per_item.json"
INCUMBENT_MODEL = "gpu-b"
CANDIDATE_MODEL = "gpu-a"


@dataclass(frozen=True)
class Pair:
    """Items on which exactly one of two arms is right."""

    only_first: int
    only_second: int
    n: int
    source: str


def _arm_for(arms: dict[str, Any], model: str, injection: bool) -> str:
    for name, info in arms.items():
        if info["model"] == model and info["injection"] == injection:
            return name
    raise KeyError(f"no arm for {model} (injection={injection})")


def _pair(bench: dict[str, Any], first: str, second: str) -> Pair | None:
    items = bench["items"]
    if first in items and second in items:
        a, b = items[first], items[second]
        return Pair(
            sum(1 for x, y in zip(a, b) if x and not y),
            sum(1 for x, y in zip(a, b) if y and not x),
            len(a),
            "Einzelwerte",
        )
    for summary in bench.get("pairs", []):
        if (summary["first"], summary["second"]) == (first, second):
            return Pair(summary["only_first"], summary["only_second"], summary["n"], summary["source"])
        if (summary["second"], summary["first"]) == (first, second):
            return Pair(summary["only_second"], summary["only_first"], summary["n"], summary["source"])
    return None


def _accuracy(bench: dict[str, Any], arm: str) -> float | None:
    if arm in bench["items"]:
        vector = bench["items"][arm]
        return sum(vector) / len(vector)
    return bench.get("accuracy_reported", {}).get(arm)


def replay(data: dict[str, Any], table: DominanceTable, *, injection: bool = False) -> dict[str, Any]:
    arms = data["arms"]
    incumbent_arm = _arm_for(arms, INCUMBENT_MODEL, injection)
    candidate_arm = _arm_for(arms, CANDIDATE_MODEL, injection)
    rows: list[dict[str, Any]] = []
    pooled = {"router_correct": 0.0, "incumbent_correct": 0.0, "n": 0, "only_cand": 0, "only_inc": 0, "pooled_pairs": True}
    for name, bench in data["benchmarks"].items():
        decision = choose_for_class(table, bench["class"])
        chosen_arm = _arm_for(arms, decision.chosen, injection) if decision.chosen else None
        n = bench["n"]
        acc = {arm: _accuracy(bench, arm) for arm in arms}
        pair = _pair(bench, incumbent_arm, candidate_arm)
        entry: dict[str, Any] = {
            "benchmark": name,
            "class": bench["class"],
            "n": n,
            "metric": bench["metric"],
            "router_model": decision.chosen,
            "router_rule": decision.rule,
            "router_arm": chosen_arm,
            "preferred_unproven": decision.preferred_unproven,
            "accuracy": acc,
            "meta": bench.get("meta", {}),
        }
        if chosen_arm is not None and acc.get(chosen_arm) is not None and acc.get(incumbent_arm) is not None:
            entry["router_accuracy"] = acc[chosen_arm]
            entry["incumbent_accuracy"] = acc[incumbent_arm]
        if chosen_arm == incumbent_arm:
            entry["router_vs_incumbent"] = {"identical": True, "redirected": 0}
        elif chosen_arm is not None:
            moved = _pair(bench, incumbent_arm, chosen_arm)
            if moved is not None:
                ni = non_inferiority(moved.only_second, moved.only_first, n, margin_pp=table.margin_pp, alpha=table.alpha)
                entry["router_vs_incumbent"] = {"identical": False, "redirected": n, **_ni_dict(ni)}
        if pair is not None:
            ni = non_inferiority(pair.only_second, pair.only_first, pair.n, margin_pp=table.margin_pp, alpha=table.alpha)
            entry["always_candidate_vs_incumbent"] = {**_ni_dict(ni), "pair_source": pair.source}
            pooled["only_cand"] += pair.only_second
            pooled["only_inc"] += pair.only_first
        else:
            pooled["pooled_pairs"] = False
        if all(a in bench["items"] for a in (incumbent_arm, candidate_arm)):
            a, c = bench["items"][incumbent_arm], bench["items"][candidate_arm]
            entry["oracle_accuracy"] = sum(1 for x, y in zip(a, c) if x or y) / n
        pooled["n"] += n
        if "router_accuracy" in entry:
            pooled["router_correct"] += entry["router_accuracy"] * n
            pooled["incumbent_correct"] += entry["incumbent_accuracy"] * n
        rows.append(entry)
    summary: dict[str, Any] = {
        "incumbent_arm": incumbent_arm,
        "candidate_arm": candidate_arm,
        "injection": injection,
        "margin_pp": table.margin_pp,
        "alpha": table.alpha,
        "router_redirects": any(r["router_model"] != INCUMBENT_MODEL for r in rows),
        "pooled_n": pooled["n"],
    }
    if pooled["pooled_pairs"] and pooled["n"]:
        ni = non_inferiority(
            pooled["only_cand"], pooled["only_inc"], pooled["n"], margin_pp=table.margin_pp, alpha=table.alpha
        )
        summary["always_candidate_pooled"] = _ni_dict(ni)
    return {"summary": summary, "benchmarks": rows}


def _ni_dict(ni: Any) -> dict[str, Any]:
    out = asdict(ni)
    out.update(lower_pp=ni.lower_pp, non_inferior=ni.non_inferior)
    return out


# --------------------------------------------------------------------------- rendering


def _pct(value: float | None) -> str:
    return "-" if value is None else f"{100 * value:.1f} %".replace(".", ",")


def _p(value: float) -> str:
    return f"{value:.2g}".replace(".", ",")


def _pp(value: float) -> str:
    return f"{value:+.2f}".replace(".", ",")


def render_markdown(result: dict[str, Any]) -> str:
    s = result["summary"]
    inc, cand = s["incumbent_arm"], s["candidate_arm"]
    lines = [
        f"Wiedergabe über die Arme {inc} (GPU-B{' + Injektion' if s['injection'] else ''}) "
        f"und {cand} (GPU-A{' + Injektion' if s['injection'] else ''}), Marge {s['margin_pp']:g} Prozentpunkt, "
        f"einseitig {100 * (1 - s['alpha']):.0f} %.",
        "",
        f"| Benchmark | Klasse | n | Router wählt | {inc} | {cand} | Orakel | Router gegen {inc} |",
        "|---|---|---|---|---|---|---|---|",
    ]
    for r in result["benchmarks"]:
        vs = r.get("router_vs_incumbent")
        if vs is None:
            verdict = "-"
        elif vs["identical"]:
            verdict = "identisch (nichts umgeleitet)"
        else:
            verdict = f"Differenz {_pp(vs['difference_pp'])} PP, untere Grenze {_pp(vs['lower_pp'])} PP"
        lines.append(
            f"| {r['benchmark']} | {r['class']} | {r['n']} | {r['router_model']} ({r['router_rule']}) "
            f"| {_pct(r['accuracy'].get(inc))} | {_pct(r['accuracy'].get(cand))} | {_pct(r.get('oracle_accuracy'))} | {verdict} |"
        )
    lines += [
        "",
        f"Nicht belegte Umleitung: immer {cand} statt {inc}, gepaart.",
        "",
        f"| Benchmark | nur {inc} | nur {cand} | Differenz (PP) | untere Grenze bedingt | untere Grenze konservativ | p (McNemar) | Nichtunterlegenheit |",
        "|---|---|---|---|---|---|---|---|",
    ]
    for r in result["benchmarks"]:
        w = r.get("always_candidate_vs_incumbent")
        if w is None:
            lines.append(f"| {r['benchmark']} | - | - | - | - | - | - | keine gepaarten Daten |")
            continue
        lines.append(
            f"| {r['benchmark']} | {w['only_incumbent']} | {w['only_candidate']} | {_pp(w['difference_pp'])} "
            f"| {_pp(w['lower_conditional_pp'])} | {_pp(w['lower_conservative_pp'])} | {_p(w['p_two_sided'])} "
            f"| {'belegt' if w['non_inferior'] else 'nicht belegt'} |"
        )
    pooled = s.get("always_candidate_pooled")
    if pooled is not None:
        lines.append(
            f"| gesamt (n={s['pooled_n']}) | {pooled['only_incumbent']} | {pooled['only_candidate']} | {_pp(pooled['difference_pp'])} "
            f"| {_pp(pooled['lower_conditional_pp'])} | {_pp(pooled['lower_conservative_pp'])} | {_p(pooled['p_two_sided'])} "
            f"| {'belegt' if pooled['non_inferior'] else 'nicht belegt'} |"
        )
    meta = [(r["benchmark"], r["meta"]) for r in result["benchmarks"] if r.get("meta")]
    if meta:
        lines += ["", "Tempo und Runaways (nur Bericht, belegt nichts):", ""]
        for name, m in meta:
            parts = []
            if "runtime_s" in m:
                parts.append("Laufzeit " + ", ".join(f"{a}: {v:,} s".replace(",", ".") for a, v in m["runtime_s"].items()))
            if "runaways_to_262k" in m:
                parts.append("Runaways bis 262k Token " + ", ".join(f"{a}: {v}" for a, v in m["runaways_to_262k"].items()))
            lines.append(f"* {name}: " + "; ".join(parts) + f" ({m.get('source', 'ohne Quelle')})")
    lines += [
        "",
        "Der Router leitet "
        + ("mindestens eine Klasse um." if s["router_redirects"] else "keine Klasse um: jede bleibt bei GPU-B, die Wiedergabe ist mit „immer GPU-B“ identisch."),
    ]
    return "\n".join(lines) + "\n"


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--data", type=Path, default=DEFAULT_DATA)
    parser.add_argument("--table", type=Path, default=None, help="dominance table (default: the shipped one)")
    parser.add_argument("--injection", action="store_true", help="compare the arms with injection (B and D)")
    parser.add_argument("--markdown", type=Path, default=None)
    parser.add_argument("--json", type=Path, default=None)
    args = parser.parse_args(argv)
    data = json.loads(args.data.read_text(encoding="utf-8"))
    result = replay(data, load_dominance(args.table), injection=args.injection)
    text = render_markdown(result)
    if args.markdown:
        args.markdown.parent.mkdir(parents=True, exist_ok=True)
        args.markdown.write_text(text, encoding="utf-8")
    if args.json:
        args.json.parent.mkdir(parents=True, exist_ok=True)
        args.json.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    sys.stdout.write(text)
    return 0


if __name__ == "__main__":
    sys.exit(main())
