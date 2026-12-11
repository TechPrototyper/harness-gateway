"""Helpers for the pseudonymiser tests (AP-15): detectors with known behaviour, stage and request builders."""

from __future__ import annotations

import json
import random
import re
from pathlib import Path
from types import SimpleNamespace
from typing import Any

from gateway.stages.pseudo import PiiUnavailable, PseudoStage
from gateway.stages.pseudo.mask import Detected
from gateway.stages.pseudo.surrogates import SurrogateFactory

CORPUS = Path(__file__).resolve().parent.parent / "eval" / "pii" / "corpus.jsonl"


def load_corpus() -> list[dict[str, Any]]:
    return [json.loads(line) for line in CORPUS.read_text(encoding="utf-8").splitlines() if line.strip()]


class RegexPii:
    """Finds what the given patterns find, in any text (also in masked text). ``{type: regex}``."""

    def __init__(self, patterns: dict[str, str]) -> None:
        self.patterns = {t: re.compile(p) for t, p in patterns.items()}
        self.calls = 0
        self.seen: list[str] = []

    async def analyze(self, text: str, min_score: float) -> list[Detected]:
        self.calls += 1
        self.seen.append(text)
        found: list[Detected] = []
        for type_, regex in self.patterns.items():
            found.extend(Detected(m.start(), m.end(), type_, 0.95) for m in regex.finditer(text))
        return sorted(found, key=lambda d: d.start)

    async def aclose(self) -> None:
        return None


class GoldPii:
    """The corpus annotation as detector: perfect recall on the known texts, nothing on anything else
    (so the rest check sees masked texts as clean). Isolates the pseudonymiser from the detector's recall."""

    def __init__(self, records: list[dict[str, Any]]) -> None:
        self.by_text = {r["text"]: r["entities"] for r in records}

    async def analyze(self, text: str, min_score: float) -> list[Detected]:
        return [Detected(e["start"], e["end"], e["type"], 1.0) for e in self.by_text.get(text, [])]

    async def aclose(self) -> None:
        return None


class DownPii:
    async def analyze(self, text: str, min_score: float) -> list[Detected]:
        raise PiiUnavailable("ConnectError")

    async def aclose(self) -> None:
        return None


class LateFindingPii(RegexPii):
    """Finds an e-mail address at once and ``late`` only in a text that already carries a replacement e-mail
    (a second look that disagrees with the first)."""

    def __init__(self, late_pattern: str, type_: str = "PERSON") -> None:
        super().__init__({"EMAIL": r"[\w.-]+@(?!example\.)[\w.-]+\.\w+"})
        self.late = re.compile(late_pattern)
        self.type = type_

    async def analyze(self, text: str, min_score: float) -> list[Detected]:
        found = await super().analyze(text, min_score)
        if "@example." in text:
            found += [Detected(m.start(), m.end(), self.type, 0.95) for m in self.late.finditer(text)]
        return sorted(found, key=lambda d: d.start)


def stage_for(pii: Any, *, seed: int = 7, store: Any = None) -> PseudoStage:
    opener = None
    if store is not None:

        async def opener() -> Any:
            return store

    return PseudoStage(pii, store=opener, factory=SurrogateFactory(random.Random(seed)))


def resolution(*, client: str = "cloudy", session: str | None = None, model: str = "cloud-a", unmaskable: str = "reject") -> Any:
    return SimpleNamespace(
        client_id=client, session=session, escalation=SimpleNamespace(model=model, unmaskable=unmaskable)
    )


def chat(*messages: tuple[str, str], **extra: Any) -> bytes:
    body = {"model": "stub-model", "messages": [{"role": r, "content": c} for r, c in messages], **extra}
    return json.dumps(body, ensure_ascii=False).encode()


def contents(prepared_body: bytes) -> list[str]:
    return [m["content"] for m in json.loads(prepared_body)["messages"]]
