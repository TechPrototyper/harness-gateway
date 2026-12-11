"""Multiple Choice (GPQA und Rechtssatz): Antwort ``Answer: X``, Vergleich mit dem eingefrorenen Digest.

Die Regel zur Antwortauswertung ist die von ``eval/suites.py`` (``parse_answer``); ein Test hält beide gleich. Der Bewerter
liest die Antwort selbst nach und übernimmt weder ``gold`` noch ``correct`` aus der Ergebniszeile des Harness.
"""

from __future__ import annotations

import re
from collections.abc import Mapping
from typing import Any

from eval.grader.frozen import expected_digest
from eval.grader.verdict import Verdict

LETTERS = "ABCD"
_ANSWER = re.compile(r"Answer\s*[:：]\s*\(?([ABCD])\b")


def parse_answer(text: str) -> str | None:
    found = _ANSWER.findall(text)
    return found[-1] if found else None


def digest_for(salt: str, suite: str, item_id: str, letter: str) -> str:
    return expected_digest(salt, suite, item_id, "answer", letter)


def score(fixture: Mapping[str, Any], suite: str, salt: str, text: str) -> Verdict:
    letter = parse_answer(text)
    if letter is None:
        return Verdict(0, "keine Antwort im Format 'Answer: X'", {})
    ok = digest_for(salt, suite, fixture["id"], letter) == fixture["expected"]
    return Verdict(int(ok), "richtig" if ok else "falsch", {"gewählt": letter})
