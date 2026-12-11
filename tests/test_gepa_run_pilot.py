"""The run script of the GEPA pilot (eval/gepa/run_pilot.py): plan, refusals, a scripted run, and a run with the real GEPA engine."""

from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace

import pytest
import yaml

from eval.gepa import data, lm, render, run_pilot, targets
from tests.gepa_support import ScriptedChat, reflection_stub

CONFIG = Path(run_pilot.SELF_DIR) / "config.example.yaml"


def forbidden_factory(*args, **kwargs):
    raise AssertionError("the plan must not create a model client")


def config_with(tmp_path: Path, **changes) -> Path:
    config = yaml.safe_load(CONFIG.read_text(encoding="utf-8"))
    for dotted, value in changes.items():
        node = config
        *path, last = dotted.split(".")
        for part in path:
            node = node[part]
        node[last] = value
    path = tmp_path / "config.yaml"
    path.write_text(yaml.safe_dump(config), encoding="utf-8")
    return path


def test_plan_sends_nothing_and_needs_no_gepa_package(capsys):
    for target in ("inject", "toolprompt"):
        assert run_pilot.main(["--target", target], {}, chat_factory=forbidden_factory) == 0
    out = capsys.readouterr().out
    assert "Nur Plan" in out and '"phase": 1' in out and '"phase": 2' in out


def test_estimate_is_consistent_with_the_budget():
    spec = targets.build_target("toolprompt")
    est = run_pilot.estimate(spec, 500, 4)
    assert est["task_requests_about"] == 500 * spec.calls_per_item and est["iterations_about"][0] <= est["iterations_about"][1]


def test_phase_three_targets_are_refused(capsys):
    for target in ("hermes", "codeagent", "unbekannt"):
        assert run_pilot.main(["--target", target], {}) == 2


def test_a_token_or_time_limit_in_the_environment_refuses_the_start(capsys):
    assert run_pilot.main(["--target", "inject"], {"MAX_" + "TOKENS": "100"}) == 4
    assert run_pilot.main(["--target", "inject"], {"LITELLM_" + "TIMEOUT": "60"}) == 4
    assert "Start verweigert" in capsys.readouterr().out


def test_a_script_with_a_limit_in_the_scan_list_refuses_the_start(tmp_path):
    script = tmp_path / "runner.py"
    script.write_text("def f(client):\n    return client.get(url, " + "timeout" + "=30)\n", encoding="utf-8")
    assert run_pilot.main(["--target", "inject", "--scan", str(script)], {}) == 4


def test_cloud_models_and_foreign_endpoints_are_refused(tmp_path):
    cloud = config_with(tmp_path, **{"models.allowed": ["openai/gpt-5"], "models.reflection": "openai/gpt-5"})
    assert run_pilot.main(["--target", "inject", "--config", str(cloud)], {}) == 8
    unlisted = config_with(tmp_path, **{"models.reflection": "irgendein-modell"})
    assert run_pilot.main(["--target", "inject", "--config", str(unlisted)], {}) == 8
    assert run_pilot.main(["--target", "inject", "--litellm-url", "http://api.example.org:4000"], {}) == 8
    assert run_pilot.main(["--target", "inject", "--litellm-url", "http://127.0.0.1:18102"], {}) == 8


def test_execute_needs_an_endpoint(tmp_path):
    assert run_pilot.main(["--target", "inject", "--execute", "--results-dir", str(tmp_path)], {}, chat_factory=forbidden_factory) == 2


def fake_optimize(calls: list):
    def optimize(**kwargs):
        calls.append(kwargs)
        return SimpleNamespace(best_idx=0, best_candidate=dict(kwargs["seed_candidate"]), candidates=[kwargs["seed_candidate"]],
                               val_aggregate_scores=[0.5], parents=[[None]], total_metric_calls=7)
    return optimize


def execute_args(tmp_path: Path, target: str, run_id: str = "r1") -> list[str]:
    return ["--target", target, "--litellm-url", "http://127.0.0.1:4000", "--results-dir", str(tmp_path), "--run-id", run_id,
            "--execute", "--max-metric-calls", "40"]


@pytest.mark.parametrize("target", ["inject", "toolprompt"])
def test_scripted_execution_writes_manifest_and_result_and_passes_the_templates(tmp_path, target):
    spec = targets.build_target(target)
    chat = ScriptedChat(items=spec.splits["train"] + spec.splits["val"] + spec.reference.get("test", []),
                        cases=[*spec.splits["train"], *spec.splits["val"], *spec.reference.get("original-7", [])] if target == "toolprompt" else ())
    made = []

    def factory(url, model, allowed, key, extra, temperature):
        made.append((url, model, tuple(allowed), temperature))
        return chat

    calls: list = []
    assert run_pilot.main(execute_args(tmp_path, target), {}, chat_factory=factory, optimize=fake_optimize(calls)) == 0
    kwargs = calls[0]
    assert kwargs["max_metric_calls"] == 40 and kwargs["raise_on_exception"] is True and kwargs["cache_evaluation"] is False
    assert kwargs["reflection_prompt_template"] == targets.reflection_templates(target)
    assert kwargs["seed_candidate"] == dict(spec.seed) and len(kwargs["valset"]) == len(spec.splits["val"])
    assert {m[1] for m in made} == {"gpu-a"} and made[0][3] == 0.0 and made[1][3] == 0.7
    run_dir = tmp_path / "r1"
    assert json.loads((run_dir / "manifest.json").read_text())["target"] == target
    result = json.loads((run_dir / "result.json").read_text(encoding="utf-8"))
    assert result["summary"]["best_candidate"] == dict(spec.seed) and result["reference"]["items"] == len(next(iter(spec.reference.values())))
    assert set(result["reference"]) >= {"seed_accuracy", "best_accuracy", "mcnemar_p", "beyond_noise"}


def test_another_runs_directory_is_refused(tmp_path):
    sets = data.inject_datasets()
    chat = ScriptedChat(items=[i for part in sets.values() for i in part])
    args = execute_args(tmp_path, "inject")
    assert run_pilot.main(args, {}, chat_factory=lambda *a: chat, optimize=fake_optimize([])) == 0
    assert run_pilot.main(args[:-1] + ["60"], {}, chat_factory=lambda *a: chat, optimize=fake_optimize([])) == 7


def test_a_transport_error_stops_the_run_and_is_resumable(tmp_path, capsys):
    def failing(**kwargs):
        raise lm.TransportError("stream_aborted")

    assert run_pilot.main(execute_args(tmp_path, "inject"), {}, chat_factory=lambda *a: ScriptedChat(), optimize=failing) == 3
    assert "setzt fort" in capsys.readouterr().out and not (tmp_path / "r1" / "result.json").exists()


def test_the_real_gepa_engine_runs_end_to_end_against_scripted_models(tmp_path):
    pytest.importorskip("gepa")
    spec = targets.build_target("inject")
    items = spec.splits["train"] + spec.splits["val"] + spec.reference["test"]
    chat = ScriptedChat(items=items, requires="nutze es nur")
    better = "[Referenzwissen, automatisch beigefügt; nutze es nur, wenn es die Frage beantwortet]"
    reflection = reflection_stub([better])
    created = []

    def factory(url, model, allowed, key, extra, temperature):
        created.append(model)
        return chat if len(created) == 1 else reflection

    assert run_pilot.main(execute_args(tmp_path, "inject") + ["--run-id", "g1"], {}, chat_factory=factory) == 0
    result = json.loads((tmp_path / "g1" / "result.json").read_text(encoding="utf-8"))
    assert result["summary"]["candidates"] >= 1 and result["summary"]["total_metric_calls"] > 0
    assert render.invariants(einleitung=result["summary"]["best_candidate"]["einleitung"], passagenformat=result["summary"]["best_candidate"]["passagenformat"]) == []
    assert reflection.state["n"] >= 1  # the reflection model was asked
    assert result["summary"]["best_candidate"]["einleitung"] == better and result["summary"]["best_idx"] > 0
    assert result["reference"]["best_accuracy"] > max(result["reference"]["seed_accuracy"])


def test_a_transport_error_inside_the_real_engine_stops_the_run_with_status_3(tmp_path):
    pytest.importorskip("gepa")
    chat = ScriptedChat(fail_with=lm.TransportError("stream_aborted"))
    assert run_pilot.main(execute_args(tmp_path, "inject"), {}, chat_factory=lambda *a: chat) == 3
    assert not (tmp_path / "r1" / "result.json").exists()
