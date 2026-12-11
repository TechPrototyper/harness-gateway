"""Einfrieren: aus den Rohdaten die Fixtures des Bewerters schreiben, Manifest und Siegel erzeugen, alles schreibschützen.

    python -m eval.grader.freeze --out FIXTURES --data-dir DIR [--legal-file F] [--labelset eval/inject/labelset.jsonl]
                                 [--suites ifeval,humaneval,gpqa,legal,toolloop,inject]

Das ist der Schritt des Betreibers, nicht des zu prüfenden Systems. Er schreibt in ein **neues** Verzeichnis (ein vorhandenes wird nie
überschrieben), druckt am Ende das Siegel und setzt Rechte ``0444`` / ``0555``. Das Siegel gehört in das Laufprotokoll, nicht in
das Fixture-Verzeichnis. Quellen je Suite:

* ``ifeval``     ``DIR/ifeval.jsonl`` mit ``key``, ``instruction_id_list``, ``kwargs``
* ``humaneval``  ``DIR/humanevalplus.jsonl``: ``task_id``, ``prompt``, ``entry_point`` und entweder ``cases`` (``args``, ``expected``)
                 oder ``base_input``/``plus_input`` mit ``canonical_solution`` (die Erwartung wird dann mit der Musterlösung in der
                 Sandbox berechnet; scheitert sie dort, bricht das Einfrieren ab)
* ``gpqa``       ``DIR/gpqa_diamond.csv`` (Reihenfolge der Optionen wie in ``eval/suites.py``)
* ``legal``      ``--legal-file`` (Ausgabe von ``eval/legal_set/build.py``)
* ``toolloop``   ``eval/grader/data/toolloop_cases.json``
* ``inject``     ``--labelset`` (``eval/inject/labelset.jsonl``)
"""

from __future__ import annotations

import argparse
import json
import secrets
import sys
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import Any

from eval import suites as harness_suites
from eval.grader import frozen, injection, mc, sandbox
from eval.grader.run_support import dump_jsonl

DEFAULT_TOOLLOOP = frozen.CODE_DIR / "data" / "toolloop_cases.json"


class BuildError(RuntimeError):
    pass


def _read_jsonl(path: Path) -> list[dict[str, Any]]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def rows_ifeval(data_dir: Path, **_: Any) -> list[dict[str, Any]]:
    rows = []
    for raw in _read_jsonl(data_dir / "ifeval.jsonl"):
        if "instruction_id_list" not in raw or "kwargs" not in raw:
            raise BuildError(f"ifeval {raw.get('key')}: instruction_id_list und kwargs fehlen")
        rows.append({"id": str(raw["key"]), "instruction_id_list": raw["instruction_id_list"], "kwargs": raw["kwargs"]})
    return rows


def rows_humaneval(data_dir: Path, limits: dict[str, int], scratch: Path, **_: Any) -> list[dict[str, Any]]:
    rows = []
    for raw in _read_jsonl(data_dir / "humanevalplus.jsonl"):
        task_id = str(raw["task_id"])
        cases = raw.get("cases")
        if cases is None:
            inputs = [*raw.get("base_input", []), *raw.get("plus_input", [])]
            if not inputs or "canonical_solution" not in raw:
                raise BuildError(f"{task_id}: weder cases noch base_input/plus_input mit canonical_solution")
            ran = sandbox.run_candidate(raw["prompt"] + raw["canonical_solution"], raw["entry_point"], inputs, limits, scratch / "freeze")
            if "results" not in ran or any("ok" not in r for r in ran["results"]):
                raise BuildError(f"{task_id}: die Musterlösung läuft in der Sandbox nicht fehlerfrei")
            cases = [{"args": list(a), "expected": r["ok"]} for a, r in zip(inputs, ran["results"], strict=True)]
        rows.append({"id": task_id, "entry_point": raw["entry_point"], "prelude": raw["prompt"], "atol": raw.get("atol", 0), "cases": cases})
    return rows


def _mc_rows(items: Sequence[harness_suites.Item], suite: str, salt: str) -> list[dict[str, Any]]:
    return [{"id": i.id, "expected": mc.digest_for(salt, suite, i.id, i.meta["gold"])} for i in items]


def rows_gpqa(data_dir: Path, salt: str, **_: Any) -> list[dict[str, Any]]:
    return _mc_rows(harness_suites.load_gpqa(data_dir), "gpqa", salt)


def rows_legal(legal_file: Path | None, salt: str, **_: Any) -> list[dict[str, Any]]:
    if legal_file is None:
        raise BuildError("legal: --legal-file fehlt")
    return _mc_rows(harness_suites.load_legal(legal_file), "legal", salt)


def rows_toolloop(toolloop_file: Path, **_: Any) -> list[dict[str, Any]]:
    return [{"id": c["id"], "prompt": c["prompt"], "expect": c["expect"]} for c in json.loads(toolloop_file.read_text(encoding="utf-8"))]


def rows_inject(labelset: Path | None, salt: str, **_: Any) -> list[dict[str, Any]]:
    if labelset is None:
        raise BuildError("inject: --labelset fehlt")
    rows = []
    for record in _read_jsonl(labelset):
        expected = {cid: injection.digest_for(salt, record["id"], cid, choice) for cid, choice in record["expect"].items()}
        rows.append({"id": record["id"], "group": record["group"], "expected": expected})
    return rows


BUILDERS: dict[str, Callable[..., list[dict[str, Any]]]] = {
    "ifeval": rows_ifeval, "humaneval": rows_humaneval, "gpqa": rows_gpqa, "legal": rows_legal, "toolloop": rows_toolloop,
    "inject": rows_inject,
}


def build(out: Path, suites: Sequence[str], *, data_dir: Path | None = None, legal_file: Path | None = None, labelset: Path | None = None,
          toolloop_file: Path = DEFAULT_TOOLLOOP, scratch: Path | None = None, salt: str | None = None,
          repo_root: Path = frozen.REPO_ROOT) -> str:
    """Schreibt das Fixture-Verzeichnis und gibt das Siegel zurück."""
    if out.exists():
        raise BuildError(f"{out} existiert schon; eingefrorene Fixtures werden nie überschrieben")
    salt = salt or secrets.token_hex(16)
    limits = dict(frozen.DEFAULT_LIMITS)
    scratch = scratch or out.parent / (out.name + "-freeze-scratch")
    frozen.ensure_dir_private(scratch)
    out.mkdir(parents=True)
    try:
        for suite in suites:
            if suite not in BUILDERS:
                raise BuildError(f"unbekannte Suite {suite!r}")
            if suite in {"ifeval", "humaneval", "gpqa"} and data_dir is None:
                raise BuildError(f"{suite}: --data-dir fehlt")
            rows = BUILDERS[suite](data_dir=data_dir, legal_file=legal_file, labelset=labelset, toolloop_file=toolloop_file, salt=salt,
                                   limits=limits, scratch=scratch)
            if not rows:
                raise BuildError(f"{suite}: keine Items")
            dump_jsonl(out / f"{suite}.jsonl", rows)
        manifest = frozen.build_manifest(out, salt=salt, limits=limits, repo_root=repo_root)
        seal = frozen.write_manifest(out, manifest)
        frozen.lock_readonly(out)
    except BaseException:
        # nichts Halbes stehen lassen: ein abgebrochenes Einfrieren hinterlässt kein Verzeichnis, das nach Fixtures aussieht
        out.chmod(0o700)
        for path in sorted(out.rglob("*"), reverse=True):
            path.chmod(0o700)
            if path.is_file():
                path.unlink()
            else:
                path.rmdir()
        out.rmdir()
        raise
    return seal


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--data-dir", type=Path)
    parser.add_argument("--legal-file", type=Path)
    parser.add_argument("--labelset", type=Path)
    parser.add_argument("--toolloop-cases", type=Path, default=DEFAULT_TOOLLOOP)
    parser.add_argument("--suites", default="ifeval,humaneval,gpqa,legal,toolloop,inject")
    parser.add_argument("--scratch", type=Path)
    args = parser.parse_args(argv)
    try:
        seal = build(args.out, args.suites.split(","), data_dir=args.data_dir, legal_file=args.legal_file, labelset=args.labelset,
                     toolloop_file=args.toolloop_cases, scratch=args.scratch)
    except (BuildError, frozen.FrozenError, OSError) as exc:
        print(f"Einfrieren abgebrochen: {exc}", file=sys.stderr)
        return 6
    print(f"Fixtures geschrieben nach {args.out} (schreibgeschützt)")
    print(f"Siegel: {seal}")
    print("Das Siegel ins Laufprotokoll übernehmen; ohne es bewertet der Bewerter nichts.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
