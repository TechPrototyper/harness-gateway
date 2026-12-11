"""Startet den Bewerter in eigenen Prozessen, je Suite einer.

    python -m eval.grader.run --fixtures FIXTURES --seal SIEGEL --results RUN/N --suites ifeval,gpqa [--engine verifiers|native]

Liest ``<suite>.jsonl`` (oder mit ``--partial`` ``<suite>.part.jsonl``) aus dem Ergebnisverzeichnis eines Arms und schreibt
``<suite>.scores.json`` daneben (oder nach ``--out``), so wie ``eval/report.py`` es erwartet. Der Bericht kann danach ohne Änderung gebaut werden.

Was dieser Aufruf sichert:

1. Siegel, Fixtures, Rechte und Bewerter-Code werden **vor** dem Start eines Kindprozesses geprüft; ohne Siegel gibt es keinen Lauf.
2. Der Kindprozess läuft mit ``python -I``, mit bereinigter Umgebung (kein HOME, keine Schlüssel, keine Python-Variablen) und
   eigenem Arbeitsverzeichnis. Er prüft das Siegel noch einmal.
3. Das zu prüfende System ist an keiner Stelle beteiligt: Es lieferte Antworten, der Bewerter liest sie nur.

Es gibt keinen Schalter, der Prüfungen überspringt. Exit: 0 fertig, 2 Aufruf, 3 eine Suite ohne Antwortdatei, 6 Fehler, 8 Integrität.
"""

from __future__ import annotations

import argparse
import subprocess
import sys
from collections.abc import Sequence
from pathlib import Path

from eval.grader import frozen, registry

WORKER = Path(__file__).resolve().with_name("worker.py")


def answers_file(results: Path, suite: str, partial: bool) -> Path | None:
    complete = results / f"{suite}.jsonl"
    if complete.is_file():
        return complete
    part = results / f"{suite}.part.jsonl"
    return part if partial and part.is_file() else None


def grade(fixtures: Path, seal: str, results: Path, out: Path, suites: Sequence[str], *, engine: str = "verifiers",
          scratch: Path | None = None, partial: bool = False, python: str = sys.executable) -> dict[str, int]:
    """Bewertet die Suiten und gibt den Exit-Code je Suite zurück. Ein Integritätsfehler wirft ``FrozenError`` vor dem ersten Kindprozess."""
    manifest = frozen.verify(fixtures, seal)
    scratch = frozen.ensure_dir_private(scratch or out / "grader-scratch")
    codes: dict[str, int] = {}
    for suite in suites:
        if suite not in manifest["suites"]:
            raise frozen.FrozenError(f"Suite {suite!r} ist nicht eingefroren")
        answers = answers_file(results, suite, partial)
        if answers is None:
            codes[suite] = 3
            print(f"{suite}: keine Antwortdatei in {results}")
            continue
        done = subprocess.run(
            [python, "-I", str(WORKER), "--fixtures", str(fixtures), "--seal", seal, "--suite", suite, "--answers", str(answers),
             "--out", str(out / f"{suite}.scores.json"), "--scratch", str(scratch / suite), "--engine", engine],
            env=frozen.environment_for_child(scratch), cwd=scratch, check=False, capture_output=True, text=True,
        )
        sys.stdout.write(done.stdout)
        sys.stderr.write(done.stderr)
        codes[suite] = done.returncode
    return codes


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--fixtures", type=Path, required=True)
    parser.add_argument("--seal", required=True, help="Siegel aus dem Einfrieren (64 Hexzeichen)")
    parser.add_argument("--results", type=Path, required=True)
    parser.add_argument("--out", type=Path)
    parser.add_argument("--suites", default=",".join(registry.SUITES))
    parser.add_argument("--engine", choices=("verifiers", "native"), default="verifiers")
    parser.add_argument("--scratch", type=Path)
    parser.add_argument("--partial", action="store_true", help="auch unvollständige <suite>.part.jsonl bewerten")
    args = parser.parse_args(argv)
    out = args.out or args.results
    try:
        codes = grade(args.fixtures, args.seal, args.results, out, args.suites.split(","), engine=args.engine, scratch=args.scratch,
                      partial=args.partial)
    except frozen.FrozenError as exc:
        print(f"Integritätsfehler: {exc}", file=sys.stderr)
        return 8
    if 8 in codes.values():
        return 8
    if any(code not in (0, 3) for code in codes.values()):
        return 6
    return 3 if 3 in codes.values() else 0


if __name__ == "__main__":
    raise SystemExit(main())
