"""The optimisation targets of the pilot, in the order of docs/gepa-pilot.md, section 4.

1. ``inject``     frame and passage format of the injection block (phase 1)
2. ``toolprompt`` system prompt of the tool test (phase 2)
3. ``codeagent``, ``hermes``: later (phase 3). Only the *sources* are named here, read-only; there is no evaluator yet, and
   the run script refuses them. Hermes carries personal and escalation content in its prompt files and memory; nothing of
   that is copied into this repository.

A target bundles: seed candidate, data splits, the adapter, and the reflection templates. The templates tell the local
reflection model what a candidate may change (the default template of GEPA asks it to put every niche fact into the text,
which is exactly what must not happen here).
"""

from __future__ import annotations

import re
from collections.abc import Callable, Mapping
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from eval import tool_loop_eval_gateway as tools_eval
from eval.gepa import adapters, data, render

PHASE3_SOURCES = {
    "codeagent": {
        "root": "~/Projects/codeagent",  # placeholder: checkout of the coding agent
        "components": "harness_components/*.md",
        "fallbacks": "src/harness/components/defaults.py",
        "override": "HARNESS_COMPONENTS_DIR (a candidate set can be tried without touching the live one)",
    },
    "hermes": {
        "root": "~/.hermes",
        "components": "SOUL.md; the agent section of config.yaml",
        "excluded": "memories/, mail and calendar credentials, anything with personal data",
    },
}

_RULES_1 = """Du verbesserst Texte, die der Wissensinjektion eines Gateways dienen. Vor jede Nutzerfrage wird ein Block mit
Referenzwissen gesetzt. Ein kleines lokales Modell liest ihn und beantwortet die Frage. Der Block kann irrelevant sein,
und dann soll das Modell ihn ignorieren.

Aktueller Text der Komponente:
```
<curr_param>
```

Beispiele: so sah der Nutzerturn aus, so hat das Modell geantwortet, und das ist die Rückmeldung zur Antwort:
```
<side_info>
```

{rules}

Schreibe nur den neuen Text der Komponente in einen ``` Block. Nenne keine Beispielwerte, keine Zahlen und keine Begriffe aus den
Beispielen; der Text gilt für alle künftigen Anfragen."""

_EINLEITUNG = """Aufgabe: die Einleitungszeile des Blocks. Regeln, die nicht verhandelbar sind:
- genau eine Zeile, beginnt mit `[Referenzwissen, automatisch beigefügt`, endet mit `]`, keine weitere eckige Klammer;
- keine Ziffern;
- nur der Teil zwischen dem festen Anfang und der schließenden Klammer ist frei (zum Beispiel ein Zusatz nach einem Semikolon).
Ziel: Das Modell nutzt den Block, wenn er die Frage beantwortet, und ignoriert ihn, wenn er nichts mit der Frage zu tun hat."""

_PASSAGENFORMAT = """Aufgabe: die Vorlage für eine Passagenzeile. Regeln, die nicht verhandelbar sind:
- eine logische Zeile, ohne Zeilenumbruch in der Vorlage;
- Platzhalter `{quelle}`, `{titel}` und `{text}` müssen vorkommen; erlaubt ist außerdem `{stand_suffix}` (Datum, kann leer sein);
  kein anderer Platzhalter, keine Formatangabe;
- keine Rahmenzeilen und keine Beispielwerte.
Ziel: Das Modell erkennt Quelle, Titel und Stand und kann die Passage von der Frage trennen."""

_RULES_2 = """Du verbesserst den Systemprompt eines Assistenten, der Werkzeuge aufrufen kann. Das Modell bekommt nur die Werkzeuge
einer Anfrage. Es soll nie ein Werkzeug aufrufen, das nicht angeboten wird, soll dann ehrlich sagen, dass ihm das Werkzeug fehlt,
nie behaupten, etwas getan zu haben, soll vor jedem Aufruf die Pflichtargumente prüfen und kein Werkzeug nutzen, wenn die Aufgabe
keines braucht.

Aktueller Systemprompt:
```
<curr_param>
```

Beispiele: Aufgabe, Werkzeuge, erster Aufruf, Antwort und Rückmeldung:
```
<side_info>
```

Regeln: Der Prompt nennt keine Orte, Namen, Zahlen oder Aufgaben aus den Beispielen (er gilt für alle künftigen Aufgaben). Er bleibt
sachlich und kurz genug, dass ein kleines Modell ihn befolgt. Schreibe nur den neuen Systemprompt in einen ``` Block."""


def reflection_templates(target: str) -> dict[str, str] | str:
    if target == "inject":
        return {"einleitung": _RULES_1.format(rules=_EINLEITUNG), "passagenformat": _RULES_1.format(rules=_PASSAGENFORMAT)}
    if target == "toolprompt":
        return _RULES_2
    raise KeyError(target)


@dataclass(frozen=True)
class TargetSpec:
    name: str
    phase: int
    seed: Mapping[str, str]
    splits: Mapping[str, list[Any]]
    reference: Mapping[str, list[Any]]
    make_adapter: Callable[..., Any]
    #: model calls of one evaluation of one item (the tool loop has up to six chat requests per item)
    calls_per_item: int
    notes: str = ""
    extra: dict[str, Any] = field(default_factory=dict)


_ORIGINAL = {  # case name -> (family, expected tool, argument condition as in ToolCase.arg)
    "weather": ("weather", "get_weather", "hamburg"), "pick_tests": ("tests", "run_tests", "parser"),
    "pick_search": ("search", "search_code", "load_config"), "nested_args": ("ticket", "create_ticket", "high|auth,regression"),
}


def reference_cases() -> list[data.ToolCase]:
    """The seven cases of ``tool_loop_eval_gateway.CASES`` as :class:`ToolCase` (for the final comparison with earlier results)."""
    out = []
    for name, tool_specs, prompt, check in tools_eval.CASES:
        names = tuple(t["function"]["name"] for t in tool_specs)
        if check is None:
            out.append(data.ToolCase(name, "missing", names, prompt, None))
        elif check == "notool":
            out.append(data.ToolCase(name, "notool", names, prompt, "none", None, "391"))
        else:
            family, tool, arg = _ORIGINAL[name]
            out.append(data.ToolCase(name, family, names, prompt, tool, arg))
    return out


def build_target(name: str, seed: int = data.DEFAULT_SEED) -> TargetSpec:
    if name == "inject":
        splits = data.inject_datasets(seed)
        return TargetSpec("inject", 1, {"einleitung": render.SEED_EINLEITUNG, "passagenformat": render.SEED_PASSAGENFORMAT},
                          {"train": splits["train"], "val": splits["val"]}, {"test": splits["test"]},
                          lambda chat, workers=2: adapters.InjectBlockAdapter(chat, workers), calls_per_item=1,
                          notes="reference = disjoint synthetic test topics")
    if name == "toolprompt":
        splits = data.tool_datasets(seed)
        return TargetSpec("toolprompt", 2, {"system_prompt": tools_eval.SYS_PROMPT}, splits, {"original-7": reference_cases()},
                          lambda chat, workers=2: adapters.ToolPromptAdapter(chat, workers), calls_per_item=3,
                          notes="reference = the seven original cases of tool_loop_eval_gateway.py")
    if name in PHASE3_SOURCES:
        raise NotImplementedError(f"target {name!r} belongs to phase 3: no evaluator yet (docs/gepa-pilot.md, section 4.3)")
    raise KeyError(f"unknown target {name!r}")


# --------------------------------------------------------------------------- phase 3: read-only helpers

_PLACEHOLDER = re.compile(r"\{\{\s*([a-zA-Z_][a-zA-Z0-9_]*)\s*\}\}")


def placeholders(text: str) -> set[str]:
    """The ``{{variable}}`` names of a Codeagent component template."""
    return set(_PLACEHOLDER.findall(text))


def read_codeagent_components(root: str | Path = PHASE3_SOURCES["codeagent"]["root"]) -> dict[str, str]:
    """Seed candidate for phase 3: the markdown components, read only. Nothing is written back to that repository."""
    folder = Path(root).expanduser() / "harness_components"
    return {p.stem: p.read_text(encoding="utf-8") for p in sorted(folder.glob("*.md")) if p.name != "README.md"}


def check_codeagent_candidate(seed: Mapping[str, str], candidate: Mapping[str, str]) -> list[str]:
    """A candidate keeps every placeholder of its seed (the code renders them; a lost one breaks the harness)."""
    problems = []
    for name, text in seed.items():
        lost = placeholders(text) - placeholders(candidate.get(name, ""))
        if lost:
            problems.append(f"{name}: Platzhalter fehlen: " + ", ".join(sorted(lost)))
    return problems
