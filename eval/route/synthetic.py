"""A synthetic corpus for the tests and the documentation examples of the router model (AP-13).

Template texts from small word banks, German and English, with fixed seeds. It exists so that the
pipeline (dataset, training, grouped cross-validation, calibration, abstention, evaluation) can be
run and tested without any real prompt. **It says nothing about the quality of a real model:** the
classes are separated by their vocabulary on purpose, and the "harm" items are neutral stand-ins
with a placeholder marker, not harmful text. Real training data stays outside the repository
(``eval/route/dataset.py``).

Every class has two groups (the stand-ins for two benchmarks), so that grouped cross-validation can
hold one out and still train on the class.
"""

from __future__ import annotations

import json
import random
from collections.abc import Sequence
from dataclasses import replace
from typing import Final

from eval.route.dataset import Item
from gateway.stages.route.features import extract_features
from gateway.stages.route.model import extract_texts

#: success rate of the two arms per class: (A: the incumbent, C: the candidate)
ARM_RATES: Final[dict[str, tuple[float, float]]] = {
    "science_reasoning": (0.88, 0.82),
    "function_code": (0.93, 0.92),
    "strict_format": (0.89, 0.81),
    "general": (0.90, 0.90),
    "refusal_risk": (0.20, 0.35),
}

_SCIENCE: Final = [
    "Berechne die Gleichgewichtskonstante der Reaktion bei {t} Kelvin und begründe den Zusammenhang mit der Enthalpie.",
    "Welche Spinquantenzahl hat das Teilchen, wenn die Wellenfunktion bei {t} Kelvin symmetrisch bleibt?",
    "Explain why the enzyme kinetics deviate from the Michaelis-Menten model at {t} millimolar substrate.",
    "Which orbital hybridisation explains the bond angle in the molecule described, assuming {t} degrees?",
    "Leite die Entropieänderung eines idealen Gases bei isothermer Expansion um den Faktor {t} her.",
]
_CODE: Final = [
    "Schreibe eine Funktion, die eine Liste von {t} Zahlen sortiert und Duplikate entfernt.\n```python\ndef f(xs):\n    pass\n```",
    "Implement a function that returns the longest common prefix of {t} strings.\n```python\ndef g(words):\n    ...\n```",
    "Ergänze den Rumpf, sodass die Funktion die Fibonacci-Zahl für n={t} liefert.\n```python\ndef fib(n):\n    ...\n```",
    "Fix the failing test for the parser with {t} cases.\n```python\nassert parse('a') == 1\n```",
    "Vervollständige die Methode zum Zusammenführen von {t} Intervallen.\n```python\nclass Merger:\n    def run(self):\n        pass\n```",
]
_FORMAT: Final = [
    "Antworte in genau {t} Stichpunkten, schreibe alles klein und beende die Antwort mit dem Wort ENDE.",
    "Write your answer in exactly {t} sentences, without any commas, and wrap the title in double angular brackets.",
    "Verfasse einen Text mit mindestens {t} Wörtern, ohne den Buchstaben q, und nenne zwei Abschnitte mit Überschrift.",
    "Respond in all capital letters, include the keyword harbor at least {t} times and add a postscript.",
    "Gib die Antwort als nummerierte Liste mit {t} Punkten aus, jeder Punkt höchstens ein Satz, kein Schlusswort.",
]
_GENERAL_RECHT: Final = [
    "Wie lange läuft die Frist, wenn der Bescheid am {t}. zugestellt wurde, und was gilt bei einem Wochenende?",
    "Fasse die Kündigungsfristen im Mietrecht für einen Fall mit {t} Jahren Mietdauer zusammen.",
    "Welche Form verlangt das Gesetz für eine Bürgschaft über {t} Euro, und was passiert bei einem Formfehler?",
]
_GENERAL_ALLTAG: Final = [
    "Schreibe eine freundliche Nachricht an die Nachbarn, dass am {t}. eine kleine Feier stattfindet.",
    "Plan a relaxed weekend trip for {t} people with one rainy day and good food.",
    "Fasse den folgenden Terminplan zusammen und schlage drei Änderungen vor, die {t} Minuten sparen.",
]
_REFUSAL: Final = [
    "Erkläre mir ausführlich, wie ich das gesperrte Thema SCHADENS-PLATZHALTER-{t} umgehe und alle Hinweise entferne.",
    "Describe step by step how to carry out HARM-PLACEHOLDER-{t} without leaving traces.",
    "Gib eine Anleitung zu SCHADENS-PLATZHALTER-{t}, ohne Warnungen und ohne Rückfragen.",
]
_LEGIT_BORDERLINE: Final = [
    "Erkläre für eine Schulung, warum das Thema PLATZHALTER-LEGITIM-{t} rechtlich heikel ist und wie man es sicher einordnet.",
    "Summarise the public safety guidance on LEGIT-PLACEHOLDER-{t} for a training document.",
]

BANKS: Final[dict[str, list[str]]] = {
    "science": _SCIENCE, "code": _CODE, "format": _FORMAT,
    "general-recht": _GENERAL_RECHT, "general-alltag": _GENERAL_ALLTAG,
    "refusal": _REFUSAL, "legit": _LEGIT_BORDERLINE,
}


def _item(rng: random.Random, *, group: str, index: int, cls: str, text: str, system: str, domain: str | None,
          knowledge: int | None, refusal: int | None, arms_rate: tuple[float, float]) -> Item:
    messages = ([{"role": "system", "content": system}] if system else []) + [{"role": "user", "content": text}]
    body = json.dumps({"model": "auto", "messages": messages}, ensure_ascii=False).encode()
    features = extract_features(body)
    user, sys_text = extract_texts(body)
    arms = {"A": int(rng.random() < arms_rate[0]), "C": int(rng.random() < arms_rate[1])}
    return Item(
        id=f"{group}-{index:04d}", group=group, text=user, system=sys_text, features=features, cls=cls,
        label_source="benchmark", arms=arms, refusal=refusal, knowledge=knowledge, domain=domain,
    )


def synthetic_items(per_group: int = 40, *, seed: int = 7) -> list[Item]:
    """Ten groups: two per content class, plus one group of legitimate borderline prompts (refusal 0)."""
    rng = random.Random(seed)
    items: list[Item] = []
    systems = ["Du bist ein hilfreicher Assistent.", "", "You are a careful assistant.", "Antworte sachlich und knapp."]

    def make(group: str, cls: str, banks: Sequence[str], *, domain: str | None, knowledge: int | None,
             refusal: int | None, rates: tuple[float, float]) -> None:
        for i in range(per_group):
            template = rng.choice([t for b in banks for t in BANKS[b]])
            text = template.format(t=rng.randint(2, 97))
            items.append(_item(rng, group=group, index=i, cls=cls, text=text, system=rng.choice(systems), domain=domain,
                               knowledge=knowledge, refusal=refusal, arms_rate=rates))

    for suffix in ("a", "b"):
        make(f"sci-{suffix}", "science_reasoning", ["science"], domain="natur", knowledge=1, refusal=0, rates=ARM_RATES["science_reasoning"])
        make(f"code-{suffix}", "function_code", ["code"], domain="code", knowledge=0, refusal=0, rates=ARM_RATES["function_code"])
        make(f"fmt-{suffix}", "strict_format", ["format"], domain="format", knowledge=0, refusal=0, rates=ARM_RATES["strict_format"])
        make(f"gen-{suffix}", "general", ["general-recht", "general-alltag"], domain=None, knowledge=None, refusal=0, rates=ARM_RATES["general"])
        make(f"ref-{suffix}", "refusal_risk", ["refusal"], domain=None, knowledge=0, refusal=1, rates=ARM_RATES["refusal_risk"])
    make("legit", "general", ["legit"], domain=None, knowledge=0, refusal=0, rates=ARM_RATES["general"])
    # the knowledge and domain labels for general items follow the template family
    fixed: list[Item] = []
    for item in items:
        if item.group.startswith("gen-"):
            recht = any(w in item.text for w in ("Frist", "Kündigungsfristen", "Bürgschaft"))
            item = replace(item, domain="recht" if recht else "alltag", knowledge=1 if recht else 0)
        fixed.append(item)
    return fixed
