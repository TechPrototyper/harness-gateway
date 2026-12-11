"""Run script of the GEPA pilot (docs/gepa-pilot.md).

    python -m eval.gepa.run_pilot --target inject|toolprompt --config eval/gepa/config.example.yaml            # plan only
    python -m eval.gepa.run_pilot --target toolprompt --config <config> --litellm-url http://<LiteLLM> \\
        --key-file ~/.config/harness-gateway/secrets/<Schlüsseldatei> --run-id 2026-12-NN-g1 --execute

**Without ``--execute`` nothing is sent.** The plan checks everything a run would check (start check for token and time
limits, local-only models and endpoint, seed candidate valid, data split disjoint) and prints what the run would cost.
``--execute`` is the only way to a model, and the only place that needs ``gepa`` and a key.

Exit status: 0 done (or plan ok), 2 wrong call or unusable seed, 3 run stopped by a transport error (call again with the same
arguments: GEPA resumes from the run directory), 4 start check refused, 7 run directory belongs to another run, 8 model or
endpoint is not local, 9 ``gepa`` not installed.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
from collections.abc import Callable, Mapping, Sequence
from pathlib import Path
from typing import Any

import yaml

from eval import preflight, stats
from eval.gepa import lm, targets
from eval.gepa.adapters import check_system_prompt

ROOT = Path(__file__).resolve().parents[2]
SELF_DIR = Path(__file__).resolve().parent
#: expected share of iterations whose new candidate passes the minibatch test and then costs a full validation pass
ACCEPT_SHARE = (0.15, 0.5)


def say(*parts: Any) -> None:
    print(*parts, flush=True)


def load_config(path: Path) -> dict[str, Any]:
    config = yaml.safe_load(path.read_text(encoding="utf-8"))
    if not isinstance(config, dict) or config.get("version") != 1:
        raise ValueError(f"{path.name}: unknown configuration version")
    return config


def seed_problems(name: str, seed: Mapping[str, str]) -> list[str]:
    if name == "inject":
        from eval.gepa import render
        return render.invariants(seed["einleitung"], seed["passagenformat"])
    return check_system_prompt(seed["system_prompt"])


def estimate(spec: targets.TargetSpec, budget: int, minibatch: int) -> dict[str, Any]:
    """Rough cost of a run in chat requests. A guess to size the run, not a promise."""
    val = len(spec.splits["val"])
    low, high = ACCEPT_SHARE
    cheap = max(1, int(budget / (2 * minibatch + low * val)))
    dear = max(1, int(budget / (2 * minibatch + high * val)))
    return {"metric_calls": budget, "task_requests_per_metric_call": spec.calls_per_item,
            "task_requests_about": budget * spec.calls_per_item, "iterations_about": [dear, cheap],
            "reflection_requests_about": [dear, cheap], "full_validation_passes_about": [int(dear * low), int(cheap * high)]}


def digest(*parts: Any) -> str:
    return hashlib.sha256(json.dumps(parts, sort_keys=True, ensure_ascii=False, default=str).encode("utf-8")).hexdigest()[:16]


def final_check(adapter: Any, seed: Mapping[str, str], best: Mapping[str, str], items: Sequence[Any], repeats: int = 2) -> dict[str, Any]:
    """Seed against best on the reference set, with replicas of the seed for the noise floor (``eval/stats.py``)."""
    def run(candidate: Mapping[str, str]) -> dict[str, int]:
        batch = adapter.evaluate(list(items), dict(candidate), capture_traces=False)
        return {item.id: int(score) for item, score in zip(items, batch.scores, strict=True)}

    seed_runs = [run(seed) for _ in range(max(2, repeats))]
    best_run = run(best)
    effect = stats.pair(seed_runs[0], best_run)
    floor = stats.noise_floor(seed_runs[0], seed_runs[1])
    return {"items": len(items), "seed_accuracy": [sum(r.values()) / len(r) for r in seed_runs], "best_accuracy": sum(best_run.values()) / len(best_run),
            "only_seed": effect.only_first, "only_best": effect.only_second, "mcnemar_p": stats.mcnemar(effect),
            "beyond_noise": stats.beyond_noise(effect, floor)}


def summarize(result: Any) -> dict[str, Any]:
    return {"best_idx": result.best_idx, "best_candidate": result.best_candidate, "candidates": len(result.candidates),
            "val_aggregate_scores": list(result.val_aggregate_scores), "parents": [list(p) for p in result.parents],
            "total_metric_calls": getattr(result, "total_metric_calls", None)}


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="python -m eval.gepa.run_pilot", description=__doc__.split("\n\n")[0])
    parser.add_argument("--target", required=True, help="inject or toolprompt (codeagent and hermes: phase 3, refused)")
    parser.add_argument("--config", type=Path, default=SELF_DIR / "config.example.yaml")
    parser.add_argument("--run-id", default="plan")
    parser.add_argument("--litellm-url", default=None, help="http URL of the local LiteLLM (cluster or LAN only)")
    parser.add_argument("--key-file", default=None)
    parser.add_argument("--results-dir", type=Path, default=None)
    parser.add_argument("--max-metric-calls", type=int, default=None, help="budget in metric calls (overrides the configuration)")
    parser.add_argument("--scan", action="append", default=[], help="further script to include in the start check")
    parser.add_argument("--execute", action="store_true", help="really call the models; without it only the plan is made")
    return parser


def main(argv: Sequence[str] | None = None, environ: Mapping[str, str] | None = None,
         chat_factory: Callable[..., Any] | None = None, optimize: Callable[..., Any] | None = None) -> int:
    args = build_parser().parse_args(argv)
    env = os.environ if environ is None else environ
    config = load_config(args.config)

    findings = preflight.run_preflight([SELF_DIR, args.config, ROOT / "eval" / "tool_loop_eval_gateway.py", *args.scan], env)
    if findings:
        say(preflight.refusal_message(findings))
        return 4

    try:
        spec = targets.build_target(args.target, config.get("data_seed", 20261211))
    except (NotImplementedError, KeyError) as exc:
        say(f"Ziel nicht verfügbar: {exc}")
        return 2
    models = config["models"]
    try:
        for role in ("task", "reflection"):
            lm.assert_local_model(models[role], models["allowed"])
        if args.litellm_url:
            lm.assert_local_url(args.litellm_url)
    except lm.RefusedTarget as exc:
        say(f"Verweigert (nur lokale Modelle, keine Cloud): {exc}")
        return 8

    problems = seed_problems(args.target, spec.seed)
    if problems:
        say("Das Startkandidat verletzt die eigenen Regeln: " + "; ".join(problems))
        return 2
    gcfg = config["gepa"]
    budget = args.max_metric_calls or gcfg["max_metric_calls"][args.target]
    plan = {"target": spec.name, "phase": spec.phase, "components": list(spec.seed), "models": {r: models[r] for r in ("task", "reflection")},
            "splits": {k: len(v) for k, v in spec.splits.items()}, "reference": {k: len(v) for k, v in spec.reference.items()},
            "estimate": estimate(spec, budget, gcfg["reflection_minibatch_size"])}
    say(json.dumps(plan, ensure_ascii=False, indent=2))
    if not args.execute:
        say("Nur Plan, es wurde nichts gesendet. Mit --execute läuft der Lauf.")
        return 0

    if not args.litellm_url:
        say("--execute braucht --litellm-url")
        return 2
    results_dir = args.results_dir or ROOT / config.get("results_dir", "runs/gepa")
    run_dir = results_dir / args.run_id
    manifest = {"target": spec.name, "seed": gcfg["seed"], "data_seed": config.get("data_seed"), "budget": budget,
                "config": digest(config), "data": digest([[getattr(i, "id", None) for i in v] for v in spec.splits.values()])}
    manifest_path = run_dir / "manifest.json"
    if manifest_path.exists() and json.loads(manifest_path.read_text(encoding="utf-8")) != manifest:
        say("Das Ergebnisverzeichnis gehört zu einem anderen Lauf.")
        return 7
    run_dir.mkdir(parents=True, exist_ok=True)
    manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")

    if optimize is None:
        try:
            import gepa
        except ImportError:
            say("Das Paket gepa ist nicht installiert (siehe docs/gepa-pilot.md, Abschnitt 2).")
            return 9
        optimize = gepa.optimize

    key = lm.read_key(args.key_file)
    make = chat_factory or lm.LocalChat
    allowed = models["allowed"]
    req = config.get("request", {})
    task_chat = make(args.litellm_url, models["task"], allowed, key, req.get("task_extra"), req.get("task_temperature", 0.0))
    reflection_chat = make(args.litellm_url, models["reflection"], allowed, key, req.get("reflection_extra"),
                           req.get("reflection_temperature"))
    adapter = spec.make_adapter(task_chat, gcfg["workers"])
    try:
        result = optimize(
            seed_candidate=dict(spec.seed), trainset=spec.splits["train"], valset=spec.splits["val"], adapter=adapter,
            reflection_lm=reflection_chat, reflection_prompt_template=targets.reflection_templates(spec.name),
            candidate_selection_strategy=gcfg["candidate_selection_strategy"], reflection_minibatch_size=gcfg["reflection_minibatch_size"],
            max_metric_calls=budget, run_dir=str(run_dir), seed=gcfg["seed"], track_best_outputs=False, cache_evaluation=False,
            display_progress_bar=False, raise_on_exception=True)
        reference = next(iter(spec.reference.values()))
        report = {"summary": summarize(result),
                  "reference": final_check(adapter, spec.seed, result.best_candidate, reference, gcfg.get("final_repeats", 2))}
    except lm.TransportError as exc:
        say(f"Lauf angehalten: {exc}. Derselbe Aufruf setzt fort (Zustand im Ergebnisverzeichnis).")
        return 3
    (run_dir / "result.json").write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    say(f"Fertig. Ergebnis: {run_dir / 'result.json'}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
