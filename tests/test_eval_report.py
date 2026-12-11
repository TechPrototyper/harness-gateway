"""AP-20: the German report, built from synthetic result files (no model, no network)."""

from __future__ import annotations

import json
import re
from pathlib import Path

from eval import report, suites


def write_arm(run: Path, arm: str, per_suite: dict[str, dict[str, int]], *, model="m", offline: set[str] = frozenset(),
              extra_rows: dict[str, list[dict]] | None = None, injected=0, errors: list[dict] | None = None) -> None:
    d = run / arm
    d.mkdir(parents=True)
    manifest = {"arm": arm, "model": model, "commit": "abc1234", "suites": {}}
    for suite, results in per_suite.items():
        rows = []
        for item_id, ok in results.items():
            row = {"arm": arm, "suite": suite, "id": item_id, "outcome": "ok", "finish": "stop", "tokens": 10,
                   "inject_blocks": injected, "inject_error": 0}
            if suite in offline:
                row["response"] = "text"
            else:
                row["correct"] = bool(ok)
            rows.append(row)
        rows += (extra_rows or {}).get(suite, [])
        (d / f"{suite}.part.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")
        ids = list(results)
        (d / f"{suite}.jsonl").write_text("".join(json.dumps({"id": i}) + "\n" for i in ids), encoding="utf-8")
        manifest["suites"][suite] = {"n": len(ids), "ids": "x"}
        if suite in offline:
            (d / f"{suite}.scores.json").write_text(json.dumps({"strict_per_item": [int(v) for v in results.values()]}), encoding="utf-8")
    (d / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
    if errors:
        (d / "errors.jsonl").write_text("".join(json.dumps(e) + "\n" for e in errors), encoding="utf-8")


def make(n: int, correct: int, flips: tuple[int, ...] = (), better: tuple[int, ...] = ()) -> dict[str, int]:
    out = {str(i): 1 if i < correct else 0 for i in range(n)}
    for i in flips:
        out[str(i)] = 1 - out[str(i)]
    for i in better:
        out[str(i)] = 1
    return out


def scenario(tmp_path: Path, *, k_legal_gain: int = 25, k_general_loss: int = 0) -> Path:
    run = tmp_path / "run-x"
    run.mkdir()
    base = {"gpqa": make(300, 220), "ifeval": make(300, 250), "humaneval": make(120, 110), "legal": make(120, 50)}
    noise = {"gpqa": make(300, 220, flips=(1, 2, 250)), "ifeval": make(300, 250, flips=(5, 280)), "humaneval": make(120, 110, flips=(3,)),
             "legal": make(120, 50, flips=(4, 90))}
    write_arm(run, "N", base, offline={"ifeval", "humaneval"})
    write_arm(run, "N-r2", noise, offline={"ifeval", "humaneval"})
    write_arm(run, "Bypass", {s: make(len(v), sum(v.values()), flips=(7,)) for s, v in base.items()}, offline={"ifeval", "humaneval"})
    k = {s: dict(v) for s, v in base.items()}
    for i in range(k_legal_gain):
        k["legal"][str(60 + i)] = 1
    for suite, first_wrong in (("gpqa", 220), ("ifeval", 250), ("humaneval", 110)):
        for i in range(8):  # a few real gains: with no discordant pair at all, non-inferiority could not be proven
            k[suite][str(first_wrong + i)] = 1
    for i in range(k_general_loss):
        k["gpqa"][str(i)] = 0
    write_arm(run, "K", k, offline={"ifeval", "humaneval"}, injected=1)
    return run


def render(run: Path) -> tuple[str, dict]:
    arms = report.load_run(run)
    analysis = report.analyse(arms, 1.0)
    return report.render(arms, analysis, run.name), analysis


def test_report_is_german_with_real_umlauts_and_marks_pending_runs(tmp_path):
    text, analysis = render(scenario(tmp_path))
    for word in ("Stand der Läufe", "Rauschboden", "Freigabekriterien", "Prozentpunkte", "Abbrüche", "Injektionsfehler", "ausstehend"):
        assert word in text
    assert not re.search(r"\b(Laeufe|Abbrueche|Rauschboden-Luecke|ueber dem Rauschboden)\b", text)
    # P and PK have not run: the status table says so, per suite
    table = text.split("## Stand der Läufe")[1].split("##")[0]
    assert re.search(r"\| P \(Arbeitsprotokoll\) \| ausstehend \| ausstehend \| ausstehend \| ausstehend \|", table)
    assert re.search(r"\| PK \(beides\) \| ausstehend", table)
    assert "300 von 300" in table
    assert analysis["rules"]["T4 PK"]["status"] == "ausstehend"


def test_t1_passes_when_bypass_stays_within_the_noise_and_fails_beyond_it(tmp_path):
    text, analysis = render(scenario(tmp_path))
    assert analysis["rules"]["T1"]["status"].startswith("bestanden")
    run = tmp_path / "run-y"
    run.mkdir()
    base = {"gpqa": make(300, 220)}
    write_arm(run, "N", base)
    write_arm(run, "N-r2", {"gpqa": make(300, 220, flips=(1, 250))})
    write_arm(run, "Bypass", {"gpqa": make(300, 150)})  # 70 items lost: far beyond any noise
    _, analysis = render(run)
    assert analysis["rules"]["T1"]["status"] == "nicht bestanden"


def test_t4_release_needs_non_inferiority_everywhere_and_a_gain_on_the_legal_set(tmp_path):
    _, analysis = render(scenario(tmp_path, k_legal_gain=25))
    assert analysis["rules"]["T4 K"]["status"] == "freigegeben"
    (tmp_path / "b").mkdir()
    _, none = render(scenario(tmp_path / "b", k_legal_gain=0))
    assert none["rules"]["T4 K"]["status"] == "nicht freigegeben"
    assert "Rechtssatz nicht belegt besser als N" in " ".join(none["rules"]["T4 K"]["details"])
    (tmp_path / "c").mkdir()
    _, loss = render(scenario(tmp_path / "c", k_legal_gain=25, k_general_loss=40))
    assert loss["rules"]["T4 K"]["status"] == "nicht freigegeben"
    assert "GPQA" in " ".join(loss["rules"]["T4 K"]["details"])


def test_aborts_runaways_injection_errors_and_transport_errors_never_count_as_wrong(tmp_path):
    run = tmp_path / "run-z"
    run.mkdir()
    base = make(100, 60)
    bad = [
        {"arm": "K", "suite": "gpqa", "id": "a1", "outcome": "abbruch", "finish": "length", "inject_blocks": 1, "inject_error": 0},
        {"arm": "K", "suite": "gpqa", "id": "a2", "outcome": "runaway", "finish": "stop", "inject_blocks": 1, "inject_error": 0},
        {"arm": "K", "suite": "gpqa", "id": "a3", "outcome": "ok", "finish": "stop", "correct": False, "inject_blocks": 0, "inject_error": 1},
    ]
    write_arm(run, "N", {"gpqa": base})
    write_arm(run, "K", {"gpqa": base}, extra_rows={"gpqa": bad}, injected=1,
              errors=[{"suite": "gpqa", "kind": "http_502"}, {"suite": "gpqa", "kind": "stream_aborted"},
                      {"suite": "gpqa", "kind": "injection_error"}])
    arms = report.load_run(run)
    counts = arms["K"].counts("gpqa")
    assert (counts["done"], counts["valid"], counts["abbruch"], counts["runaway"], counts["inject_error"]) == (103, 100, 1, 1, 1)
    assert (counts["transport_attempts"], counts["inject_attempts"]) == (2, 1)
    assert sum(arms["K"].valid("gpqa").values()) == 60  # the three flagged items did not become wrong answers
    analysis = report.analyse(arms, 1.0)
    p = analysis["suites"]["gpqa"]["pairs"]["K"]["pair"]
    assert p.n == 100 and p.only_first == 0 and p.only_second == 0
    text = report.render(arms, analysis, "run-z")
    assert "Abbrüche" in text and "Runaways" in text


def test_offline_suites_without_a_score_file_are_pending_and_never_scored_by_guess(tmp_path):
    run = tmp_path / "run-o"
    run.mkdir()
    write_arm(run, "N", {"ifeval": make(10, 7)}, offline={"ifeval"})
    (run / "N" / "ifeval.scores.json").unlink()
    arms = report.load_run(run)
    assert arms["N"].valid("ifeval") == {}
    text = report.render(arms, report.analyse(arms, 1.0), "run-o")
    assert "Bewertung ausstehend" in text and "score_benchmarks.py" in text


def test_a_score_list_of_the_wrong_length_is_rejected(tmp_path):
    run = tmp_path / "run-w"
    run.mkdir()
    write_arm(run, "N", {"ifeval": make(10, 7)}, offline={"ifeval"})
    (run / "N" / "ifeval.scores.json").write_text(json.dumps([1, 0, 1]), encoding="utf-8")
    arms = report.load_run(run)
    assert arms["N"].valid("ifeval") == {} and arms["N"].notes


def test_cli_writes_markdown_and_json(tmp_path, capsys):
    run = scenario(tmp_path)
    assert report.main([str(run)]) == 0
    md = (run / "bericht.md").read_text(encoding="utf-8")
    data = json.loads((run / "bericht.json").read_text(encoding="utf-8"))
    assert md.startswith("# Bericht: Gateway gegen Ist") and "rules" in data
    assert report.main([str(tmp_path / "gone")]) == 2


def test_warns_when_the_injection_arm_never_injected(tmp_path):
    run = tmp_path / "run-i"
    run.mkdir()
    for arm, kw in (("N", {}), ("K", {"injected": 0})):
        write_arm(run, arm, {s: make(50, 30) for s in ("gpqa", "ifeval", "humaneval", "legal")}, offline={"ifeval", "humaneval"}, **kw)
    _, analysis = render(run)
    assert any("nie injiziert" in d for d in analysis["rules"]["T4 K"]["details"])
