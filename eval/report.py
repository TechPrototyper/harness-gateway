"""German report of an eval run "Gateway gegen Ist" (AP-20, DESIGN.md (h)).

    python -m eval.report RUN_DIR [--out RUN_DIR/bericht.md] [--margin-pp 1.0]

Reads ``RUN_DIR/<arm>/<suite>.part.jsonl``, ``errors.jsonl``, ``manifest.json`` and, for the suites that are scored offline,
``<suite>.scores.json``; writes a Markdown report with real umlauts and a ``bericht.json`` with the numbers.

What the report does not do: it never counts an abort, a runaway, an injection error or a transport error as a wrong answer.
Those items are listed apart and left out of every pair. Anything that has not run yet is marked "ausstehend" and the
release rules say "nicht entscheidbar" instead of guessing.

Rules shown (DESIGN.md (h)):

* T1, Bypass: the discordance between ``Bypass`` and ``N`` must not be above the noise floor (``N`` against ``N-r2``).
* T4, release of the injection per client: ``K`` or ``PK`` is not worse than ``N`` on **every** general benchmark (margin
  ``--margin-pp``, one-sided 95 %) **and** better than ``N`` on the legal set (one-sided exact McNemar, 5 %).
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from eval import stats, suites

EXPECTED_ARMS = ("N", "N-r2", "Bypass", "P", "K", "PK")
ARM_LABELS = {
    "N": "N (Ist)", "N-r2": "N, zweiter Lauf", "Bypass": "Bypass", "P": "P (Arbeitsprotokoll)",
    "K": "K (Wissen)", "PK": "PK (beides)",
}
SUITE_LABELS = {"ifeval": "IFEval", "gpqa": "GPQA", "humaneval": "HumanEval+", "legal": "Rechtssatz"}


def de(value: float, digits: int = 1) -> str:
    """German number format (decimal comma)."""
    if value is None or (isinstance(value, float) and math.isnan(value)):
        return "–"
    return f"{value:.{digits}f}".replace(".", ",")


def pct(value: float, digits: int = 1) -> str:
    return de(100.0 * value, digits) + " %"


@dataclass
class ArmData:
    name: str
    manifest: dict[str, Any] = field(default_factory=dict)
    rows: dict[str, dict[str, dict[str, Any]]] = field(default_factory=dict)  # suite -> id -> row
    errors: list[dict[str, Any]] = field(default_factory=list)
    scores: dict[str, dict[str, int]] = field(default_factory=dict)  # suite -> id -> 0/1 (offline scorers)
    order: dict[str, list[str]] = field(default_factory=dict)  # suite -> item ids of the complete file
    notes: list[str] = field(default_factory=list)

    def valid(self, suite: str) -> dict[str, int]:
        """``id -> 0/1`` of the items that count: finished by the model, no injection error, with a verdict."""
        out: dict[str, int] = {}
        for item_id, row in self.rows.get(suite, {}).items():
            if row.get("outcome") != "ok" or row.get("inject_error"):
                continue
            verdict = suites.score_row(row)
            if verdict is None:
                verdict = self.scores.get(suite, {}).get(item_id)
            if verdict is not None:
                out[item_id] = verdict
        return out

    def counts(self, suite: str) -> dict[str, int]:
        rows = self.rows.get(suite, {})
        valid = self.valid(suite)
        errs = [e for e in self.errors if e.get("suite") == suite]
        return {
            "done": len(rows),
            "valid": len(valid),
            "abbruch": sum(1 for r in rows.values() if r.get("outcome") == "abbruch"),
            "runaway": sum(1 for r in rows.values() if r.get("outcome") == "runaway"),
            "inject_error": sum(1 for r in rows.values() if r.get("outcome") == "ok" and r.get("inject_error")),
            "unscored": sum(
                1 for i, r in rows.items()
                if r.get("outcome") == "ok" and not r.get("inject_error") and i not in valid
            ),
            "transport_attempts": sum(1 for e in errs if e.get("kind") != "injection_error"),
            "inject_attempts": sum(1 for e in errs if e.get("kind") == "injection_error"),
            "injected": sum(1 for r in rows.values() if (r.get("inject_blocks") or 0) > 0),
        }


def _read_jsonl(path: Path) -> list[dict[str, Any]]:
    out = []
    if path.exists():
        with path.open(encoding="utf-8") as handle:
            for line in handle:
                try:
                    out.append(json.loads(line))
                except ValueError:
                    continue  # torn last line of a run that was cut off
    return out


def load_arm(directory: Path) -> ArmData:
    arm = ArmData(directory.name)
    manifest = directory / "manifest.json"
    if manifest.exists():
        arm.manifest = json.loads(manifest.read_text(encoding="utf-8"))
    for part in sorted(directory.glob("*.part.jsonl")):
        suite = part.name[: -len(".part.jsonl")]
        for row in _read_jsonl(part):
            arm.rows.setdefault(suite, {}).setdefault(str(row.get("id")), row)  # first line of an id wins
        complete = directory / f"{suite}.jsonl"
        if complete.exists():
            arm.order[suite] = [str(r["id"]) for r in _read_jsonl(complete)]
    arm.errors = _read_jsonl(directory / "errors.jsonl")
    for scores in sorted(directory.glob("*.scores.json")):
        suite = scores.name[: -len(".scores.json")]
        try:
            arm.scores[suite] = suites.load_scores(scores, arm.order.get(suite, []))
        except (ValueError, OSError) as exc:
            arm.notes.append(f"{SUITE_LABELS.get(suite, suite)}: Bewertungsdatei nicht verwendbar ({exc})")
    return arm


def load_run(run_dir: Path) -> dict[str, ArmData]:
    return {d.name: load_arm(d) for d in sorted(run_dir.iterdir()) if d.is_dir() and (d / "manifest.json").exists()}


# --------------------------------------------------------------------------- analysis


def _planned(arms: Mapping[str, ArmData], suite: str) -> int | None:
    for arm in arms.values():
        info = arm.manifest.get("suites", {}).get(suite)
        if info:
            return int(info["n"])
    return None


def analyse(arms: Mapping[str, ArmData], margin_pp: float) -> dict[str, Any]:
    result: dict[str, Any] = {"margin_pp": margin_pp, "suites": {}, "rules": {}}
    suite_list = [s for s in suites.SUITE_NAMES if any(s in a.rows for a in arms.values())]
    for suite in suite_list:
        per_arm = {}
        for name, arm in arms.items():
            if suite in arm.rows:
                per_arm[name] = {**arm.counts(suite), "planned": arm.manifest.get("suites", {}).get(suite, {}).get("n")}
        floor = None
        if "N" in arms and "N-r2" in arms:
            n1, n2 = arms["N"].valid(suite), arms["N-r2"].valid(suite)
            if n1.keys() & n2.keys():
                floor = stats.noise_floor(n1, n2)
        pairs = {}
        if "N" in arms:
            ref = arms["N"].valid(suite)
            for name, arm in arms.items():
                if name in ("N", "N-r2") or suite not in arm.rows:
                    continue
                p = stats.pair(ref, arm.valid(suite))
                if p.n == 0:
                    continue
                pairs[name] = {
                    "pair": p, "p_value": stats.mcnemar(p), "non_inferior": stats.non_inferior(p, margin_pp=margin_pp),
                    "superior": stats.superior(p), "beyond_noise": stats.beyond_noise(p, floor) if floor else None,
                }
        result["suites"][suite] = {"arms": per_arm, "floor": floor, "pairs": pairs}
    result["rules"] = _rules(result["suites"], arms)
    return result


def _rules(by_suite: Mapping[str, Any], arms: Mapping[str, ArmData]) -> dict[str, Any]:
    rules: dict[str, Any] = {}
    # T1
    t1: dict[str, Any] = {"status": "ausstehend", "details": []}
    if "Bypass" in arms:
        seen = fails = 0
        for suite, info in by_suite.items():
            entry = info["pairs"].get("Bypass")
            if entry is None:
                continue
            if info["floor"] is None:
                t1["details"].append(f"{SUITE_LABELS[suite]}: Rauschboden fehlt (N und N-r2 nötig)")
                continue
            seen += 1
            if entry["beyond_noise"]:
                fails += 1
                t1["details"].append(f"{SUITE_LABELS[suite]}: Unterschied über dem Rauschboden")
        if seen:
            t1["status"] = "nicht bestanden" if fails else "bestanden (auf den vorhandenen Suiten)"
    rules["T1"] = t1
    # T4
    for arm in ("K", "PK"):
        entry: dict[str, Any] = {"status": "ausstehend", "details": []}
        if arm in arms:
            general_missing = [s for s in suites.GENERAL_SUITES if s not in by_suite or arm not in by_suite[s]["pairs"]]
            legal_missing = [s for s in suites.SPECIALIST_SUITES if s not in by_suite or arm not in by_suite[s]["pairs"]]
            worse = [s for s in suites.GENERAL_SUITES if s in by_suite and arm in by_suite[s]["pairs"]
                     and not by_suite[s]["pairs"][arm]["non_inferior"].non_inferior]
            better = [s for s in suites.SPECIALIST_SUITES if s in by_suite and arm in by_suite[s]["pairs"]
                      and by_suite[s]["pairs"][arm]["superior"]]
            if general_missing or legal_missing:
                entry["details"].append("fehlt: " + ", ".join(SUITE_LABELS[s] for s in [*general_missing, *legal_missing]))
            if worse:
                entry["status"] = "nicht freigegeben"
                entry["details"].append("Nichtunterlegenheit nicht belegt auf: " + ", ".join(SUITE_LABELS[s] for s in worse))
            elif not (general_missing or legal_missing):
                if better:
                    entry["status"] = "freigegeben"
                else:
                    entry["status"] = "nicht freigegeben"
                    entry["details"].append("Rechtssatz nicht belegt besser als N")
            if arms[arm].counts("legal")["injected"] == 0 and "legal" in arms[arm].rows:
                entry["details"].append("Warnung: im Rechtssatz wurde nie injiziert (Stufe nicht gebaut oder Index leer)")
        rules[f"T4 {arm}"] = entry
    return rules


# --------------------------------------------------------------------------- text


def render(arms: Mapping[str, ArmData], analysis: Mapping[str, Any], run_name: str) -> str:
    L: list[str] = []
    add = L.append
    add(f"# Bericht: Gateway gegen Ist, Lauf {run_name}")
    add("")
    commits = sorted({str(a.manifest.get("commit")) for a in arms.values() if a.manifest.get("commit")})
    models = sorted({str(a.manifest.get("model")) for a in arms.values() if a.manifest.get("model")})
    add(f"Modell: {', '.join(models) or '–'}. Stand des Harness (Commit): {', '.join(commits) or '–'}. "
        f"Marge der Nichtunterlegenheit: {de(analysis['margin_pp'])} Prozentpunkte, einseitig 95 %.")
    add("")
    add("Abbrüche der Engine (`length`), Runaways, Injektionsfehler und Transportfehler werden nie als falsch gewertet. "
        "Sie stehen getrennt in den Tabellen und fehlen in jedem Paarvergleich.")
    add("")
    # --- status
    add("## Stand der Läufe")
    add("")
    suite_cols = [s for s in suites.SUITE_NAMES]
    add("| Arm | " + " | ".join(SUITE_LABELS[s] for s in suite_cols) + " |")
    add("|---|" + "---|" * len(suite_cols))
    for name in EXPECTED_ARMS:
        cells = []
        for suite in suite_cols:
            arm = arms.get(name)
            if arm is None or suite not in arm.rows:
                cells.append("ausstehend")
                continue
            planned = arm.manifest.get("suites", {}).get(suite, {}).get("n")
            done = len(arm.rows[suite])
            cells.append(f"{done} von {planned}" + ("" if planned and done >= planned else " (läuft/offen)"))
        add(f"| {ARM_LABELS[name]} | " + " | ".join(cells) + " |")
    extra = sorted(set(arms) - set(EXPECTED_ARMS))
    for name in extra:
        add(f"| {name} (zusätzlich) | " + " | ".join(
            f"{len(arms[name].rows[s])}" if s in arms[name].rows else "ausstehend" for s in suite_cols) + " |")
    add("")
    for arm in arms.values():
        for note in arm.notes:
            add(f"* Hinweis {arm.name}: {note}")
    # --- results
    for suite, info in analysis["suites"].items():
        add(f"## {SUITE_LABELS[suite]}")
        add("")
        add("| Arm | gültig | richtig | Genauigkeit (95 %-Wilson) | Abbrüche | Runaways | Injektionsfehler | ohne Bewertung | Fehlversuche (Transport) | Fehlversuche (Injektion) |")
        add("|---|---|---|---|---|---|---|---|---|---|")
        for name in [*EXPECTED_ARMS, *extra]:
            if name not in info["arms"]:
                continue
            c = info["arms"][name]
            valid = arms[name].valid(suite)
            right = sum(valid.values())
            lo, hi = stats.wilson(right, len(valid))
            acc = f"{pct(right / len(valid))} ({pct(lo)} bis {pct(hi)})" if valid else "–"
            add(f"| {ARM_LABELS.get(name, name)} | {c['valid']} | {right} | {acc} | {c['abbruch']} | {c['runaway']} | "
                f"{c['inject_error']} | {c['unscored']} | {c['transport_attempts']} | {c['inject_attempts']} |")
        add("")
        if info["arms"] and any(a["unscored"] for a in info["arms"].values()) and suite not in suites.SELF_SCORED:
            add(f"Bewertung ausstehend: {SUITE_LABELS[suite]} wird offline bewertet (`score_benchmarks.py`); die Datei "
                f"`{suite}.scores.json` je Arm fehlt noch oder ist unvollständig.")
            add("")
        floor = info["floor"]
        if floor:
            add(f"**Rauschboden** (N gegen N, zweiter Lauf, {floor.n} gepaarte Items): {floor.discordant} Items mit anderem Ergebnis "
                f"({de(floor.instability_pp)} Prozentpunkte Instabilität), Nettounterschied {de(floor.difference_pp)} Prozentpunkte, "
                f"obere 95 %-Grenze des Betrags {de(floor.upper_pp)} Prozentpunkte (McNemar p = {de(floor.p_two_sided, 3)}).")
        else:
            add("**Rauschboden:** ausstehend (zweiter Lauf von N fehlt, Arm `N-r2`).")
        add("")
        if info["pairs"]:
            add("Gepaart gegen N:")
            add("")
            add("| Arm | gepaart | nur N richtig | nur Arm richtig | Differenz (Pp) | McNemar p | über Rauschboden | Untergrenze (Pp) | nicht unterlegen |")
            add("|---|---|---|---|---|---|---|---|---|")
            for name, e in info["pairs"].items():
                p: stats.Pair = e["pair"]
                ni = e["non_inferior"]
                beyond = "–" if e["beyond_noise"] is None else ("ja" if e["beyond_noise"] else "nein")
                add(f"| {ARM_LABELS.get(name, name)} | {p.n} | {p.only_first} | {p.only_second} | {de(p.difference_pp)} | "
                    f"{de(e['p_value'], 3)} | {beyond} | {de(ni.lower_pp)} | {'ja' if ni.non_inferior else 'nein'} |")
            add("")
        else:
            add("Paarvergleich ausstehend (Arm N und mindestens ein weiterer Arm mit gültigen Ergebnissen nötig).")
            add("")
    # --- rules
    add("## Freigabekriterien")
    add("")
    rules = analysis["rules"]
    add("| Kriterium | Stand | Anmerkung |")
    add("|---|---|---|")
    add(f"| T1: Bypass nicht über dem Rauschboden | {rules['T1']['status']} | {'; '.join(rules['T1']['details']) or '–'} |")
    for arm in ("K", "PK"):
        r = rules[f"T4 {arm}"]
        add(f"| T4: {arm} nicht unterlegen auf allen allgemeinen Benchmarks und besser auf dem Rechtssatz | {r['status']} | "
            f"{'; '.join(r['details']) or '–'} |")
    add("")
    add("`ausstehend` heißt: die nötigen Läufe liegen noch nicht vor. Daraus folgt weder Freigabe noch Ablehnung.")
    add("")
    return "\n".join(L)


def to_jsonable(obj: Any) -> Any:
    if hasattr(obj, "__dataclass_fields__"):
        return {k: to_jsonable(getattr(obj, k)) for k in obj.__dataclass_fields__}
    if isinstance(obj, Mapping):
        return {str(k): to_jsonable(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [to_jsonable(v) for v in obj]
    if isinstance(obj, float) and math.isnan(obj):
        return None
    return obj


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="python -m eval.report", description="German report of an eval run.")
    parser.add_argument("run_dir", type=Path)
    parser.add_argument("--out", type=Path, help="Markdown file (default: RUN_DIR/bericht.md)")
    parser.add_argument("--margin-pp", type=float, default=stats.DEFAULT_MARGIN_PP)
    args = parser.parse_args(argv)
    if not args.run_dir.is_dir():
        print(f"Lauf-Verzeichnis nicht gefunden: {args.run_dir}", file=sys.stderr)
        return 2
    arms = load_run(args.run_dir)
    analysis = analyse(arms, args.margin_pp)
    text = render(arms, analysis, args.run_dir.name)
    out = args.out or args.run_dir / "bericht.md"
    out.write_text(text, encoding="utf-8")
    out.with_suffix(".json").write_text(json.dumps(to_jsonable(analysis), indent=1, ensure_ascii=False), encoding="utf-8")
    print(f"Bericht: {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
