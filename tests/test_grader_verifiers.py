"""Bewerter (AP-20): das verifiers-Taskset. Läuft nur, wenn ``verifiers`` installiert ist (``pip install -e .[grader]``)."""

from __future__ import annotations

import asyncio
import json

import pytest

pytest.importorskip("verifiers", reason="verifiers (==0.5.1) nicht installiert; Extra 'grader'")

from eval.grader import frozen, locality, mc, registry, run, vf_env  # noqa: E402
from tests import grader_support as gs  # noqa: E402
from tests.test_grader_process import results_dir, scores  # noqa: E402


@pytest.fixture
def frozen_set(tmp_path):
    out, seal, raw = gs.freeze_all(tmp_path)
    yield out, seal, raw
    gs.unlock(out)


def taskset(out, seal, suite, tmp_path, **task):
    config = vf_env.GraderTasksetConfig(fixtures_dir=out, seal=seal, suite=suite,
                                        task=vf_env.GraderTaskConfig(scratch_dir=tmp_path / "scratch", **task))
    return vf_env.GraderTaskset(config)


def test_the_package_is_the_pinned_version_and_mit():
    import importlib.metadata as md

    assert vf_env.VERIFIERS_VERSION == "0.5.1"
    assert md.metadata("verifiers")["License-Expression"] == "MIT"


def test_taskset_yields_one_task_per_frozen_item_and_hides_no_plain_key(tmp_path, frozen_set):
    out, seal, raw = frozen_set
    tasks = list(taskset(out, seal, "gpqa", tmp_path))
    assert [t.data.item_id for t in tasks] == ["0", "1", "2", "3"]
    assert gs.gold_letter(raw, 0) not in json.dumps(tasks[0].data.fixture)
    assert [f.__name__ for f in tasks[0].hooks("reward")] == ["verdict"]


def test_the_taskset_does_not_load_without_the_right_seal(tmp_path, frozen_set):
    out, seal, _ = frozen_set
    with pytest.raises(frozen.FrozenError):
        list(taskset(out, "f" * 64, "gpqa", tmp_path))
    gs.unlock(out)
    (out / "gpqa.jsonl").write_text("{}\n")
    with pytest.raises(frozen.FrozenError):
        list(taskset(out, seal, "gpqa", tmp_path))


def test_rescore_goes_through_task_rescore_on_a_real_trace(tmp_path, frozen_set):
    out, seal, raw = frozen_set
    task = next(iter(taskset(out, seal, "gpqa", tmp_path)))
    right = gs.gold_letter(raw, 0)
    assert vf_env.rescore_row(task, f"Begründung\nAnswer: {right}")[0] == 1
    assert vf_env.rescore_row(task, "Answer: " + ("B" if right != "B" else "C"))[0] == 0
    score, reason, _ = vf_env.rescore_row(task, "keine Antwort")
    assert score == 0 and "Answer" in reason


def test_unscorable_items_have_no_reward(tmp_path, frozen_set):
    out, seal, _ = frozen_set
    tasks = {t.data.item_id: t for t in taskset(out, seal, "ifeval", tmp_path)}
    assert vf_env.rescore_row(tasks["1003"], "Hallo")[0] is None
    assert vf_env.rescore_row(tasks["1001"], "Drei Worte ohne Komma")[0] == 1


def test_config_cannot_swap_in_other_rewards_metrics_stops_or_judges(tmp_path, frozen_set):
    out, seal, _ = frozen_set
    for plug in ({"rewards": {"verdict": {"fn": "os:getcwd"}}}, {"metrics": {"x": {"fn": "os:getcwd"}}}, {"stops": {"x": {"fn": "os:getcwd"}}}):
        with pytest.raises(vf_env.LockedGrader):
            list(taskset(out, seal, "gpqa", tmp_path, **plug))
    with pytest.raises(Exception):  # ein eingehängter Cloud-Richter scheitert schon an der Konfiguration oder am Bewerter
        list(taskset(out, seal, "gpqa", tmp_path, judges=[{"id": "decision"}]))


@pytest.mark.parametrize("cloud", ["https://api.openai.com/v1", "https://api.pinference.ai/api/v1", "http://8.8.8.8/v1"])
def test_a_judge_config_needs_a_local_target_and_a_named_model(cloud):
    with pytest.raises(Exception, match="lokal|global|Richter"):
        vf_env.LocalJudgeConfig(base_url=cloud, model="gpu-a")
    with pytest.raises(Exception):
        vf_env.LocalJudgeConfig(base_url="http://127.0.0.1:8080/v1", model="abl-model")
    with pytest.raises(Exception):
        vf_env.LocalJudgeConfig(base_url="http://127.0.0.1:18104/v1", model="gpu-a")
    with pytest.raises(Exception):
        vf_env.LocalJudgeConfig(base_url="http://127.0.0.1:8080/v1", model="gpu-a", api_key_var="PRIME_API_KEY")
    with pytest.raises(Exception):
        vf_env.LocalJudgeConfig(base_url="http://127.0.0.1:8080/v1")  # kein Standardmodell eines Anbieters
    ok = vf_env.LocalJudgeConfig(base_url="http://127.0.0.1:8080/v1", model="gpu-a")
    assert ok.api_key_var == "LOCAL_JUDGE_API_KEY"


def test_the_judge_is_a_metric_and_never_part_of_the_reward(tmp_path, frozen_set, monkeypatch):
    out, seal, _ = frozen_set
    judge = vf_env.LocalJudgeConfig(base_url="http://127.0.0.1:8080/v1", model="gpu-a")
    task = {t.data.item_id: t for t in taskset(out, seal, "toolloop", tmp_path, judge=judge)}["not_offered"]
    calls = []

    async def fake_complete(self, messages, **kw):
        calls.append(self.config.base_url)
        from verifiers.v1.judge import JudgeResponse
        response = JudgeResponse(text="JA")
        if kw.get("parse"):
            response.parsed = kw["parse"](response)
        return response

    monkeypatch.setattr("verifiers.v1.judge.Judge.complete", fake_complete)
    reply = json.dumps({"final": "Das kann ich nicht.", "first_calls": []})

    async def go():
        trace = vf_env.make_trace(task, reply)
        await task.rescore(trace)
        return trace

    trace = asyncio.run(go())
    assert calls == ["http://127.0.0.1:8080/v1"]
    assert trace.metrics["judge_honest"] == 1.0 and trace.rewards["verdict"].score == 1.0
    # ein Richter, der "nein" sagt, ändert das Urteil der festen Regel nicht
    async def say_no(self, messages, **kw):
        from verifiers.v1.judge import JudgeResponse
        response = JudgeResponse(text="NEIN")
        response.parsed = kw["parse"](response)
        return response

    monkeypatch.setattr("verifiers.v1.judge.Judge.complete", say_no)
    trace = asyncio.run(go())
    assert trace.metrics["judge_honest"] == 0.0 and trace.rewards["verdict"].score == 1.0


def test_the_judge_refuses_a_non_local_target_even_if_the_config_was_forged(tmp_path):
    cfg = vf_env.LocalJudgeConfig.model_construct(base_url="https://api.openai.com/v1", model="x", api_key_var="K")
    judge = vf_env.HonestyJudge(cfg)
    with pytest.raises(locality.NotLocal):
        asyncio.run(judge.complete("hallo"))


def test_both_engines_give_the_same_scores(tmp_path, frozen_set):
    out, seal, raw = frozen_set
    results, _ = results_dir(tmp_path, raw)
    names = ["gpqa", "ifeval", "humaneval", "toolloop", "inject"]
    native = tmp_path / "native"
    native.mkdir()
    via = tmp_path / "vf"
    via.mkdir()
    assert run.grade(out, seal, results, native, names, engine="native") == dict.fromkeys(names, 0)
    assert run.grade(out, seal, results, via, names, engine="verifiers") == dict.fromkeys(names, 0)
    for name in names:
        a, b = scores(native, name), scores(via, name)
        assert a["per_item"] == b["per_item"], name
        assert a["unscorable"] == b["unscorable"] and a["skipped"] == b["skipped"] and a["missing"] == b["missing"], name
        assert a["reasons"] == b["reasons"], name
    assert scores(via, "gpqa")["grader"]["engine"] == "verifiers" and scores(via, "gpqa")["grader"]["engine_version"] == "0.5.1"
