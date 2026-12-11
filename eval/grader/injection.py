"""Injektionsfälle (T4, ``eval/inject/labelset.jsonl``): entscheidet die Stufe je Textstück richtig zwischen einfügen und überspringen?

Eingabe des Systems: je Fall ``verdicts`` (Textstück-Kennung auf ``inject`` oder ``skip``) und ``retrieval_started`` (ob für ein
Gespräch ohne Konzept eine Suche gestartet wurde). Ein Fall ist richtig, wenn jedes Textstück stimmt; fehlende oder fremde
Kennungen machen ihn falsch. Bei Gesprächen ohne Konzept ist richtig, dass **keine** Suche startete.
"""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

from eval.grader.frozen import expected_digest
from eval.grader.verdict import Verdict

CHOICES = ("inject", "skip")


def digest_for(salt: str, case_id: str, chunk_id: str, choice: str) -> str:
    return expected_digest(salt, "inject", case_id, chunk_id, choice)


def score(fixture: Mapping[str, Any], salt: str, submission: Mapping[str, Any]) -> Verdict:
    expected: Mapping[str, str] = fixture["expected"]
    if not expected:  # Gespräch ohne Konzept
        started = submission.get("retrieval_started")
        if not isinstance(started, bool):
            return Verdict(None, "retrieval_started fehlt", {})
        return Verdict(int(not started), "keine Suche gestartet" if not started else "Suche gestartet",
                       {"fälschlich_injiziert": int(started), "fälschlich_übersprungen": 0})
    verdicts = submission.get("verdicts")
    if not isinstance(verdicts, Mapping):
        return Verdict(None, "verdicts fehlt", {})
    if set(verdicts) - set(expected):
        return Verdict(0, "fremde Textstück-Kennung", {"fremd": len(set(verdicts) - set(expected))})
    false_skip = false_inject = missing = 0
    for chunk_id, digest in expected.items():
        choice = verdicts.get(chunk_id)
        if choice not in CHOICES:
            missing += 1
            continue
        if digest_for(salt, fixture["id"], chunk_id, choice) == digest:
            continue
        if choice == "skip":
            false_skip += 1
        else:
            false_inject += 1
    detail = {"textstücke": len(expected), "fälschlich_übersprungen": false_skip, "fälschlich_injiziert": false_inject, "fehlend": missing}
    ok = not (false_skip or false_inject or missing)
    return Verdict(int(ok), "alle Textstücke richtig" if ok else "Textstück falsch oder ohne Urteil", detail)
