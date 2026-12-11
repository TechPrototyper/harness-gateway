"""Ausführung von Kandidatencode in einem eigenen Kindprozess (HumanEval+).

Der Kindprozess bekommt nur Quelltext, Name der Funktion und **Eingaben**. Die erwarteten Ausgaben bleiben im Elternprozess; er
vergleicht. So kann Kandidatencode die Erwartung seiner eigenen Aufgabe nicht lesen.

Was das schützt und was nicht: Es fängt Fehlverhalten ab, wie es bei Modellausgaben vorkommt (Endlosschleife, Schreiben in
Dateien, ``print``-Ausgaben, Abstürze, zu viel Speicher). Es ist keine Sicherheitsgrenze gegen gezielte Angriffe; dafür bräuchte es
einen anderen Benutzer oder einen Container (offener Punkt in ``docs/eval-bewerter.md``).

Die einzige Zeitgrenze des Bewerters sitzt hier und nirgends sonst: Sie begrenzt die **Ausführung fremden Codes**, nicht eine
Antwort des Modells. Wert und Herkunft: ``frozen.DEFAULT_LIMITS``, eingefroren im Manifest. Wird sie überschritten, ist das
Item falsch mit dem Grund ``Grenze``; ein Fehler des Bewerters selbst ist das nie.
"""

from __future__ import annotations

import json
import secrets
import subprocess
import sys
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

from eval.grader.frozen import environment_for_child
from eval.grader.verdict import Verdict

_CHILD = r"""
import builtins, json, os, sys
payload = json.loads(sys.stdin.read())
real_out = sys.stdout
nonce = payload["nonce"]
try:
    import resource
    for name, value in (("RLIMIT_CPU", payload["cpu_limit_s"]), ("RLIMIT_FSIZE", payload["file_size_limit_bytes"]), ("RLIMIT_CORE", 0)):
        try:
            resource.setrlimit(getattr(resource, name), (value, value))
        except (ValueError, OSError):
            pass
except ImportError:
    pass
sys.stdout = open(os.devnull, "w")
sys.stderr = open(os.devnull, "w")
sys.stdin = open(os.devnull, "r")
for name in ("system", "popen", "remove", "unlink", "rmdir", "removedirs", "rename", "kill", "fork", "forkpty", "killpg", "execv", "execve", "chmod", "chown"):
    if hasattr(os, name):
        setattr(os, name, None)
builtins.exit = builtins.quit = None
out = {"nonce": nonce}
try:
    namespace = {"__name__": "candidate"}
    exec(compile(payload["source"], "candidate.py", "exec"), namespace)
    function = namespace[payload["entry"]]
    results = []
    for args in payload["inputs"]:
        try:
            value = function(*json.loads(json.dumps(args)))
            results.append({"ok": json.loads(json.dumps(value))})
        except BaseException as exc:
            results.append({"error": type(exc).__name__})
    out["results"] = results
except BaseException as exc:
    out["load_error"] = type(exc).__name__
real_out.write("\n@@RESULT@@" + json.dumps(out) + "\n")
real_out.flush()
"""


def run_candidate(source: str, entry: str, inputs: Sequence[Sequence[Any]], limits: Mapping[str, int], scratch: Path) -> dict[str, Any]:
    """Führt ``entry(*args)`` für jede Eingabe aus. Rückgabe: ``results`` (je Eingabe ``ok`` oder ``error``), ``load_error`` oder ``limit``."""
    scratch.mkdir(parents=True, exist_ok=True)
    nonce = secrets.token_hex(16)
    payload = {"source": source, "entry": entry, "inputs": [list(a) for a in inputs], "nonce": nonce,
               "cpu_limit_s": limits["cpu_limit_s"], "file_size_limit_bytes": limits["file_size_limit_bytes"]}
    try:
        done = subprocess.run(
            [sys.executable, "-I", "-c", _CHILD], input=json.dumps(payload), capture_output=True, text=True, cwd=scratch,
            env=environment_for_child(scratch), timeout=limits["wall_limit_s"], check=False,
        )
    except subprocess.TimeoutExpired:
        return {"limit": "Wanduhr"}
    marker = done.stdout.rfind("@@RESULT@@")
    if marker < 0:
        return {"limit": f"kein Ergebnis (Status {done.returncode})"}
    try:
        out = json.loads(done.stdout[marker + len("@@RESULT@@"):])
    except ValueError:
        return {"limit": "Ergebnis nicht lesbar"}
    if out.get("nonce") != nonce:
        return {"limit": "Ergebnis ohne gültige Marke"}
    out.pop("nonce")
    return out


def equal(actual: Any, expected: Any, atol: float) -> bool:
    """Gleichheit wie im Test von HumanEval+: Fließkommazahlen mit Toleranz, Listen und Tupel gleich, ``bool`` nie gleich ``int``."""
    if isinstance(expected, bool) or isinstance(actual, bool):
        return isinstance(expected, bool) and isinstance(actual, bool) and expected == actual
    if isinstance(expected, float) or isinstance(actual, float):
        if not isinstance(expected, int | float) or not isinstance(actual, int | float):
            return False
        return abs(actual - expected) <= atol if atol else actual == expected
    if isinstance(expected, list) and isinstance(actual, list):
        return len(expected) == len(actual) and all(equal(a, e, atol) for a, e in zip(actual, expected, strict=True))
    if isinstance(expected, dict) and isinstance(actual, dict):
        return expected.keys() == actual.keys() and all(equal(actual[k], expected[k], atol) for k in expected)
    return actual == expected


def score(fixture: Mapping[str, Any], solution: str, limits: Mapping[str, int], scratch: Path) -> Verdict:
    cases = fixture["cases"]
    source = (fixture.get("prelude") or "") + "\n" + solution
    ran = run_candidate(source, fixture["entry_point"], [c["args"] for c in cases], limits, scratch / "humaneval")
    if "limit" in ran:
        return Verdict(0, f"Grenze der Sandbox: {ran['limit']}", {"fälle": len(cases)})
    if "load_error" in ran:
        return Verdict(0, f"Code nicht ausführbar ({ran['load_error']})", {"fälle": len(cases)})
    atol = float(fixture.get("atol") or 0)
    wrong = [i for i, (got, case) in enumerate(zip(ran["results"], cases, strict=True))
             if "ok" not in got or not equal(got["ok"], case["expected"], atol)]
    return Verdict(int(not wrong), "alle Fälle bestanden" if not wrong else f"{len(wrong)} von {len(cases)} Fällen falsch",
                   {"fälle": len(cases), "falsch": len(wrong)})
