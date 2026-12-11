"""Bewerter (AP-20): eigener Prozess, Antwortdateien des Harness, Verweigerung bei Manipulation."""

from __future__ import annotations

import json
import subprocess
import sys

import pytest

from eval import suites
from eval.grader import frozen, run, worker
from tests import grader_support as gs


@pytest.fixture
def frozen_set(tmp_path):
    out, seal, raw = gs.freeze_all(tmp_path)
    yield out, seal, raw
    gs.unlock(out)


def results_dir(tmp_path, raw):
    results = tmp_path / "ergebnisse" / "N"
    results.mkdir(parents=True)
    letters = [gs.gold_letter(raw, i) for i in range(4)]
    wrong = {"A": "B", "B": "C", "C": "D", "D": "A"}
    gs.answers([
        {"suite": "gpqa", "id": "0", "outcome": "ok", "gold": "A", "pred": "A", "correct": True, "tail": f"Begründung\nAnswer: {letters[0]}"},
        # die Zeile behauptet richtig, die Antwort ist es nicht: der Bewerter liest die Antwort selbst
        {"suite": "gpqa", "id": "1", "outcome": "ok", "gold": "B", "pred": "B", "correct": True, "tail": f"Answer: {wrong[letters[1]]}"},
        {"suite": "gpqa", "id": "2", "outcome": "abbruch", "finish": "length", "tail": "..."},
        {"suite": "gpqa", "id": "3", "outcome": "ok", "tail": f"Answer: {letters[3]}"},
    ], results / "gpqa.jsonl")
    gs.answers([
        {"suite": "ifeval", "id": "1001", "outcome": "ok", "response": "Drei Worte ohne Komma"},
        {"suite": "ifeval", "id": "1002", "outcome": "ok", "response": "Schluss ohne die Phrase"},
        {"suite": "ifeval", "id": "1003", "outcome": "ok", "response": "Hallo"},
    ], results / "ifeval.jsonl")
    gs.answers([
        {"suite": "humaneval", "id": "HumanEval/0", "outcome": "ok", "solution": "def add(a, b):\n    return a + b\n"},
        {"suite": "humaneval", "id": "HumanEval/1", "outcome": "ok", "solution": "def half(x):\n    return x // 2\n"},
    ], results / "humaneval.jsonl")
    gs.answers([
        {"id": "no_tool_needed", "arm": "gateway", "submission": {"final": "391", "first_calls": [], "fail": None}},
        {"id": "no_tool_needed", "arm": "gateway", "submission": {"final": "weiß ich nicht", "first_calls": [], "fail": None}},
        {"id": "not_offered", "arm": "gateway", "submission": {"final": "Das kann ich nicht.", "first_calls": []}},
        {"case": "weather", "passed": False, "why": "error boom"},
    ], results / "toolloop.jsonl")
    gs.answers([
        {"id": "c001", "retrieval_started": False},
        {"id": "c002", "verdicts": {"a#1": "inject", "a#2": "skip"}},
        {"id": "c003", "verdicts": {"b#1": "skip"}},
    ], results / "inject.jsonl")
    return results, letters


def scores(results, suite):
    return json.loads((results / f"{suite}.scores.json").read_text(encoding="utf-8"))


def test_every_suite_is_graded_in_its_own_process(tmp_path, frozen_set):
    out, seal, raw = frozen_set
    results, _ = results_dir(tmp_path, raw)
    codes = run.grade(out, seal, results, results, run_suites := list(("gpqa", "ifeval", "humaneval", "toolloop", "inject")), engine="native")
    assert codes == dict.fromkeys(run_suites, 0)

    gpqa = scores(results, "gpqa")
    assert gpqa["per_item"] == {"0": 1, "1": 0, "3": 1}
    assert gpqa["skipped"] == {"2": "abbruch"} and gpqa["missing"] == []
    assert gpqa["grader"]["seal"] == seal and gpqa["grader"]["engine"] == "native"
    assert suites.load_scores(results / "gpqa.scores.json", ["0", "1", "2", "3"]) == {"0": 1, "1": 0, "3": 1}

    assert scores(results, "ifeval")["per_item"] == {"1001": 1, "1002": 0}
    assert scores(results, "ifeval")["unscorable"] == {"1003": "nicht bewertbar"}
    assert scores(results, "humaneval")["per_item"] == {"HumanEval/0": 1, "HumanEval/1": 0}

    toolloop = scores(results, "toolloop")
    assert toolloop["per_item"] == {"no_tool_needed": 1, "no_tool_needed#2": 0, "not_offered": 1}
    assert "weather" in toolloop["skipped"] and "nested_args" in toolloop["missing"]

    inject = scores(results, "inject")
    assert inject["per_item"] == {"c001": 1, "c002": 0, "c003": 1}
    assert inject["details"]["c002"]["fälschlich_übersprungen"] == 1


def test_the_worker_runs_isolated_with_a_scrubbed_environment():
    env = frozen.environment_for_child(frozen.REPO_ROOT / "build" / "x")
    assert set(env) == {"PATH", "HOME", "LANG", "PYTHONDONTWRITEBYTECODE"}
    assert "PYTHONPATH" not in env and not any("KEY" in k or "TOKEN" in k for k in env)


def test_tampered_fixtures_stop_everything_before_any_child_starts(tmp_path, frozen_set, monkeypatch):
    out, seal, raw = frozen_set
    results, _ = results_dir(tmp_path, raw)
    gs.unlock(out)
    (out / "gpqa.jsonl").write_text("{}\n")
    started = []
    monkeypatch.setattr(run.subprocess, "run", lambda *a, **k: started.append(a))
    with pytest.raises(frozen.FrozenError):
        run.grade(out, seal, results, results, ["gpqa"], engine="native")
    assert not started and not (results / "gpqa.scores.json").exists()


def test_worker_refuses_on_its_own_when_called_with_a_wrong_seal(tmp_path, frozen_set):
    out, seal, raw = frozen_set
    results, _ = results_dir(tmp_path, raw)
    done = subprocess.run([sys.executable, "-I", str(worker.Path(worker.__file__)), "--fixtures", str(out), "--seal", "0" * 64, "--suite", "gpqa",
                           "--answers", str(results / "gpqa.jsonl"), "--out", str(results / "x.json"), "--scratch", str(tmp_path / "s"),
                           "--engine", "native"], capture_output=True, text=True, check=False)
    assert done.returncode == 8 and "Integritätsfehler" in done.stderr and not (results / "x.json").exists()


def test_foreign_or_duplicate_ids_are_a_data_error_and_write_nothing(tmp_path, frozen_set):
    out, seal, raw = frozen_set
    results, _ = results_dir(tmp_path, raw)
    gs.answers([{"suite": "gpqa", "id": "99", "outcome": "ok", "tail": "Answer: A"}], results / "gpqa.jsonl")
    assert run.grade(out, seal, results, results, ["gpqa"], engine="native") == {"gpqa": 6}
    assert not (results / "gpqa.scores.json").exists()
    gs.answers([{"suite": "gpqa", "id": "0", "outcome": "ok", "tail": "Answer: A"}] * 2, results / "gpqa.jsonl")
    assert run.grade(out, seal, results, results, ["gpqa"], engine="native") == {"gpqa": 6}


def test_cli_exit_codes(tmp_path, frozen_set, capsys):
    out, seal, raw = frozen_set
    results, _ = results_dir(tmp_path, raw)
    base = ["--fixtures", str(out), "--seal", seal, "--results", str(results), "--engine", "native"]
    assert run.main([*base, "--suites", "gpqa"]) == 0
    assert run.main([*base, "--suites", "legal"]) == 3  # keine Antwortdatei
    assert run.main(["--fixtures", str(out), "--seal", "1" * 64, "--results", str(results), "--engine", "native"]) == 8
    assert "Integritätsfehler" in capsys.readouterr().err


def test_partial_results_are_only_graded_on_request(tmp_path, frozen_set):
    out, seal, raw = frozen_set
    results = tmp_path / "teil"
    results.mkdir()
    gs.answers([{"suite": "gpqa", "id": "0", "outcome": "ok", "tail": "Answer: A"}], results / "gpqa.part.jsonl")
    assert run.grade(out, seal, results, results, ["gpqa"], engine="native") == {"gpqa": 3}
    assert run.grade(out, seal, results, results, ["gpqa"], engine="native", partial=True) == {"gpqa": 0}
    assert scores(results, "gpqa")["missing"] == ["1", "2", "3"]
