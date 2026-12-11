"""Der Bewerter-Prozess: prüft Siegel und Code, bewertet die Antworten einer Suite, schreibt ``<suite>.scores.json``.

Start nur über ``run.py`` (``python -I worker.py ...`` mit bereinigter Umgebung). Der Prozess liest die Fixtures nur, schreibt nur die
eine Ausgabedatei und das Arbeitsverzeichnis der Sandbox und kennt keine Verbindung zum zu prüfenden System.

Ausgabeformat (``eval.suites.load_scores`` liest ``per_item``): ``per_item`` (Kennung auf 0 oder 1), ``reasons``, ``details``,
``unscorable`` (nicht bewertbar), ``skipped`` (Zeile ohne Urteil, zum Beispiel Abbruch oder Runaway), ``missing`` (eingefrorene
Items ohne Antwort) und ``grader`` (Siegel, Engine, Versionen, Hash der bewerteten Datei).

Exit: 0 fertig, 2 Aufruf, 6 Konfigurations- oder Datenfehler, 8 Integritätsfehler (Siegel, Fixtures, Code).
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

# im isolierten Modus (-I) steht weder das Arbeitsverzeichnis noch das Skriptverzeichnis im Suchpfad: der Bewerter-Code kommt
# ausdrücklich vom Ort dieser Datei, dessen Inhalt das Siegel festhält
sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent))

from eval.grader import frozen, registry  # noqa: E402
from eval.grader.run_support import read_jsonl, write_json_atomic  # noqa: E402

EXIT_OK, EXIT_USAGE, EXIT_FATAL, EXIT_INTEGRITY = 0, 2, 6, 8


def answer_key(suite: str, row: dict, seen: dict[str, int]) -> str:
    """Kennung einer Antwortzeile. Nur die Tool-Schleife darf eine Kennung mehrfach tragen (Wiederholungen): ``fall``, ``fall#2``, ..."""
    case = row.get("id") or row.get("case")
    if not isinstance(case, str):
        raise ValueError("Antwortzeile ohne Kennung")
    seen[case] = seen.get(case, 0) + 1
    if seen[case] > 1 and suite != "toolloop":
        raise ValueError(f"Kennung {case!r} kommt mehrfach vor")
    return case if seen[case] == 1 else f"{case}#{seen[case]}"


def case_of(key: str) -> str:
    return key.split("#", 1)[0]


def run(args: argparse.Namespace) -> int:
    fixtures, answers = Path(args.fixtures), Path(args.answers)
    try:
        manifest = frozen.verify(fixtures, args.seal)
    except frozen.FrozenError as exc:
        print(f"Integritätsfehler: {exc}", file=sys.stderr)
        return EXIT_INTEGRITY
    try:
        rows = frozen.load_rows(fixtures, args.suite, manifest)
        by_id = {r["id"]: r for r in rows}
        answer_rows = read_jsonl(answers)
        ctx = registry.Context(manifest["salt"], manifest["limits"], Path(args.scratch))
        engine = _engine(args.engine, fixtures, args, manifest)
        per_item, reasons, details, unscorable, skipped = {}, {}, {}, {}, {}
        seen: dict[str, int] = {}
        for row in answer_rows:
            key = answer_key(args.suite, row, seen)
            case = case_of(key) if args.suite == "toolloop" else key
            if case not in by_id:
                raise ValueError(f"Antwort zu unbekanntem Item {case!r}")
            if row.get("outcome", "ok") != "ok":
                skipped[key] = str(row["outcome"])
                continue
            text = registry.answer_text(args.suite, row) if args.suite in registry.TEXT_SUITES else None
            if args.suite in registry.TEXT_SUITES and text is None:
                skipped[key] = "keine Antwort in der Zeile"
                continue
            if text is None and args.suite == "toolloop" and "submission" not in row and "final" not in row:
                skipped[key] = "Schleife nicht aufgezeichnet (Fehler beim Lauf)"
                continue
            submission = {"response": text} if text is not None else dict(row.get("submission") or row)
            verdict = engine.score(case, submission, ctx)
            if verdict.score is None:
                unscorable[key] = verdict.reason
                continue
            per_item[key], reasons[key], details[key] = verdict.score, verdict.reason, verdict.detail
    except (ValueError, KeyError, OSError, frozen.FrozenError) as exc:
        print(f"Fehler: {exc}", file=sys.stderr)
        return EXIT_FATAL
    answered = {case_of(k) for k in [*per_item, *unscorable, *skipped]}
    out = {
        "per_item": per_item, "reasons": reasons, "details": details, "unscorable": unscorable, "skipped": skipped,
        "missing": sorted(set(by_id) - answered),
        "grader": {"seal": args.seal, "suite": args.suite, "engine": engine.name, "engine_version": engine.version,
                   "python": sys.version.split()[0], "answers_sha256": hashlib.sha256(answers.read_bytes()).hexdigest(),
                   "answers_rows": len(answer_rows), "fixture_items": len(rows)},
    }
    write_json_atomic(Path(args.out), out)
    print(f"{args.suite}: {len(per_item)} bewertet ({sum(per_item.values())} richtig), {len(unscorable)} nicht bewertbar, "
          f"{len(skipped)} ohne Urteil, {len(out['missing'])} ohne Antwort; Engine {engine.name}")
    return EXIT_OK


class _Native:
    name, version = "native", "-"

    def score(self, case, submission, ctx):
        return registry.score(self._suite, self._by_id[case], submission, ctx)

    def __init__(self, suite, by_id):
        self._suite, self._by_id = suite, by_id


class _Verifiers:
    name = "verifiers"

    def __init__(self, fixtures: Path, args: argparse.Namespace, manifest: dict) -> None:
        from eval.grader import vf_env

        self.version = vf_env.VERIFIERS_VERSION
        config = vf_env.GraderTasksetConfig(fixtures_dir=fixtures, seal=args.seal, suite=args.suite,
                                            task=vf_env.GraderTaskConfig(scratch_dir=Path(args.scratch)))
        self._vf = vf_env
        self._tasks = {t.data.item_id: t for t in vf_env.GraderTaskset(config)}
        self._suite = args.suite

    def score(self, case, submission, ctx):
        from eval.grader.verdict import Verdict

        reply = submission["response"] if self._suite in registry.TEXT_SUITES else json.dumps(submission, ensure_ascii=False)
        score, reason, detail = self._vf.rescore_row(self._tasks[case], reply)
        return Verdict(score, reason, detail)


def _engine(name: str, fixtures: Path, args: argparse.Namespace, manifest: dict):
    if name == "native":
        return _Native(args.suite, {r["id"]: r for r in frozen.load_rows(fixtures, args.suite, manifest)})
    try:
        return _Verifiers(fixtures, args, manifest)
    except ImportError as exc:
        raise ValueError(f"Engine verifiers nicht verfügbar: {exc}") from exc


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser()
    for name in ("fixtures", "seal", "suite", "answers", "out", "scratch"):
        parser.add_argument(f"--{name}", required=True)
    parser.add_argument("--engine", choices=("verifiers", "native"), required=True)
    args = parser.parse_args(argv)
    if args.suite not in registry.SUITES:
        print(f"unbekannte Suite {args.suite!r}", file=sys.stderr)
        return EXIT_USAGE
    Path(args.scratch).mkdir(parents=True, exist_ok=True)
    return run(args)


if __name__ == "__main__":
    raise SystemExit(main())
