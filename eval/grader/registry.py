"""Die Aufgaben des Bewerters an einer Stelle: Suite, Fixture-Zeile, Antwort, Urteil.

Beide Wege (der eigene Prozess ohne Bibliothek und das verifiers-Taskset) rufen ``score`` auf; es gibt keine zweite Bewertungslogik.
"""

from __future__ import annotations

import json
import re
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from eval.grader import ifeval, injection, mc, sandbox, toolloop
from eval.grader.verdict import Verdict

#: Suiten mit Antwort als Text (aus den Zeilen von ``eval/run_arm.py``) und Suiten mit aufgezeichneter Struktur
TEXT_SUITES = ("ifeval", "humaneval", "gpqa", "legal")
JSON_SUITES = ("toolloop", "inject")
SUITES = (*TEXT_SUITES, *JSON_SUITES)


@dataclass(frozen=True)
class Context:
    salt: str
    limits: Mapping[str, int]
    scratch: Path
    detector: Callable[[str], str] | None = None


def extract_code(text: str) -> str:
    """Letzter Python-Block einer Antwort, sonst der ganze Text (wie ``eval/suites.py``)."""
    blocks = re.findall(r"```(?:python|py)?\s*\n(.*?)```", text, re.S)
    return blocks[-1] if blocks else text


def submission_from_text(suite: str, text: str) -> dict[str, Any]:
    """Antworttext (zum Beispiel ``trace.last_reply``) in die Eingabe der Suite überführen."""
    if suite in JSON_SUITES:
        try:
            value = json.loads(text)
        except ValueError:
            return {}
        return value if isinstance(value, dict) else {}
    return {"response": text}


def answer_text(suite: str, row: Mapping[str, Any]) -> str | None:
    """Text, den der Bewerter aus einer Ergebniszeile von ``run_arm`` bewertet; ``None`` wenn die Zeile nichts Bewertbares trägt."""
    if suite == "humaneval":
        if isinstance(row.get("solution"), str):
            return row["solution"]
        return extract_code(row["response"]) if isinstance(row.get("response"), str) else None
    for key in ("response", "tail"):
        if isinstance(row.get(key), str):
            return row[key]
    if isinstance(row.get("pred"), str) and row["pred"] in mc.LETTERS:
        return f"Answer: {row['pred']}"
    return None


def score(suite: str, fixture: Mapping[str, Any], submission: Mapping[str, Any], ctx: Context) -> Verdict:
    if suite == "ifeval":
        return ifeval.score(fixture, submission.get("response", ""), detector=ctx.detector)
    if suite == "humaneval":
        text = submission.get("response", "")
        return sandbox.score(fixture, extract_code(text), ctx.limits, ctx.scratch)
    if suite in {"gpqa", "legal"}:
        return mc.score(fixture, suite, ctx.salt, submission.get("response", ""))
    if suite == "toolloop":
        return toolloop.score(fixture, submission)
    if suite == "inject":
        return injection.score(fixture, ctx.salt, submission)
    raise ValueError(f"unbekannte Suite {suite!r}")
