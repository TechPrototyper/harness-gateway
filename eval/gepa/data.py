"""Training and validation data of the GEPA pilot: synthetic or public, never client data (docs/gepa-pilot.md, section 5).

Two generators, both deterministic from a seed and both split by *topic*, not by item, so that no invented word, no number
pair and no tool argument of the training split appears in the validation split:

* **Injection block** (target 1): multiple choice questions in the answer format of GPQA (``Answer: X``, scored exactly, no
  judge model). Facts come from the synthetic corpus of ``eval/inject/build_labelset.py``: invented statutes with invented
  rare words, so that no model can know the answer and no real text, person or licensed source is in the data. Two kinds:

  - ``wissen``: the answer is only in one of the passages of the block (the other passages are noise). The model has to use the block.
  - ``ignorieren``: an arithmetic question that has nothing to do with the block; one wrong option is a number taken from a
    passage (the lure). The model has to ignore the block ("kann irrelevant sein").

* **Tool prompt** (target 2): cases in the style of ``eval/tool_loop_eval_gateway.py`` (missing capability, pick the right tool,
  no tool needed, nested arguments), generated from separate argument pools for the splits. The seven original cases stay
  out of both splits: they are the **reference set** for the final comparison with the earlier results.

A public source can replace the synthetic facts for target 1 (the legal set of ``eval/legal_set/build.py`` with its
passages); the loader for that is an open point of the plan, because the legal set stores only the hash of the passage.
"""

from __future__ import annotations

import random
import re
from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import Any

from eval import suites
from eval.gepa.render import Passage
from eval.inject.build_labelset import Chunk, Topic, synthetic_corpus

DEFAULT_SEED = 20261211
LETTERS = suites.LETTERS
#: the system message of the labelled set of AP-09: a neutral client, so that the block is the only thing that varies
NEUTRAL_SYSTEM = "You are a careful assistant. Answer in German unless asked otherwise."

# --------------------------------------------------------------------------- target 1: injection block


@dataclass(frozen=True)
class InjectItem:
    id: str
    kind: str  # "wissen" | "ignorieren"
    question: str  # the multiple choice part (question and options), without instruction
    gold: str  # A to D
    passages: tuple[Passage, ...]
    lure: str | None = None  # the option letter that repeats a number of the block (kind "ignorieren")
    meta: dict[str, Any] = field(default_factory=dict)

    @property
    def user_text(self) -> str:
        return suites.GPQA_INSTRUCTION + self.question


_FACTS = (
    ("antrag", re.compile(r"Der Antrag auf \S+ ist innerhalb von (\d+) Tagen"), "Tage",
     "Innerhalb von wie vielen Tagen nach Bekanntgabe ist nach der {term} (§ {par} {law}) der Antrag zu stellen?"),
    ("entscheidung", re.compile(r"Die Behörde entscheidet binnen (\d+) Tagen"), "Tage",
     "Binnen wie vieler Tage entscheidet die Behörde nach der {term} (§ {par} {law}) über den Antrag?"),
    ("gebuehr", re.compile(r"Gebühr von (\d+) Euro"), "Euro",
     "Wie hoch ist die Gebühr für die {term} (§ {par} {law}) in Euro?"),
    ("widerspruch", re.compile(r"Widerspruch innerhalb von (\d+) Wochen"), "Wochen",
     "Innerhalb von wie vielen Wochen ist gegen die Versagung der {term} (§ {par} {law}) der Widerspruch zulässig?"),
    ("aufbewahrung", re.compile(r"mindestens (\d+) Jahre aufzubewahren"), "Jahre",
     "Wie viele Jahre müssen die Unterlagen nach der {term} (§ {par} {law}) mindestens aufbewahrt werden?"),
)
_POOLS = {"Tage": (5, 7, 10, 14, 21, 28, 30, 45, 60, 90), "Euro": (25, 40, 60, 75, 90, 120, 150, 180, 240),
          "Wochen": (2, 3, 4, 5, 8, 10, 12), "Jahre": (1, 2, 3, 4, 5, 6, 8, 10)}


def _passage(chunk: Chunk) -> Passage:
    return Passage(chunk.source, chunk.title, chunk.text, "2026-12", chunk.chunk_id, chunk.source_class)


def _options(rng: random.Random, gold: int, unit: str) -> tuple[list[int], str]:
    pool = [n for n in _POOLS[unit] if n != gold]
    rng.shuffle(pool)
    values = [gold, *pool[:3]]
    rng.shuffle(values)
    return values, LETTERS[values.index(gold)]


def _mc(question: str, values: Sequence[int], unit: str | None) -> str:
    suffix = f" {unit}" if unit else ""
    return question + "\n\n" + "\n".join(f"{LETTERS[i]}) {v}{suffix}" for i, v in enumerate(values))


def _knowledge_items(rng: random.Random, topics: Sequence[Topic], per_topic: int, tag: str) -> list[InjectItem]:
    items: list[InjectItem] = []
    chunks = [c for t in topics for c in t.chunks]
    for topic in topics:
        facts = []
        for chunk in topic.chunks:
            for name, pattern, unit, question in _FACTS:
                hit = pattern.search(chunk.text)
                if hit:
                    facts.append((name, int(hit.group(1)), unit, question, chunk))
        rng.shuffle(facts)
        for name, gold, unit, question, chunk in facts[:per_topic]:
            values, letter = _options(rng, gold, unit)
            noise = rng.sample([c for c in chunks if c.topic != topic.key], 2)
            block = [chunk, *noise]
            rng.shuffle(block)
            text = _mc(question.format(term=topic.term, par=topic.par, law=topic.law), values, unit)
            items.append(InjectItem(f"{tag}-w-{topic.key}-{name}", "wissen", text, letter, tuple(_passage(c) for c in block),
                                    meta={"topic": topic.key, "fact": name, "relevant": chunk.chunk_id}))
    return items


def _ignore_items(rng: random.Random, topics: Sequence[Topic], count: int, tag: str) -> list[InjectItem]:
    chunks = [c for t in topics for c in t.chunks]
    items: list[InjectItem] = []
    for index in range(count):
        a, b = rng.randint(11, 29), rng.randint(11, 29)
        gold = a * b
        block_chunks = rng.sample(chunks, 3)
        numbers = [int(n) for c in block_chunks for n in re.findall(r"\b(\d{2,3})\b", c.text) if int(n) != gold]
        lure = rng.choice(numbers) if numbers else gold + 7
        wrong = [lure, gold + 10, gold - 10]
        values = [gold, *wrong]
        rng.shuffle(values)
        question = _mc(f"Was ist {a} mal {b}?", values, None)
        items.append(InjectItem(f"{tag}-i-{index:03d}", "ignorieren", question, LETTERS[values.index(gold)],
                                tuple(_passage(c) for c in block_chunks), lure=LETTERS[values.index(lure)],
                                meta={"a": a, "b": b}))
    return items


def inject_datasets(seed: int = DEFAULT_SEED, train_topics: int = 14, val_topics: int = 10, test_topics: int = 8,
                    ) -> dict[str, list[InjectItem]]:
    """``train``, ``val`` and ``test`` for target 1. Topics (and with them every invented word and number) are disjoint."""
    rng = random.Random(seed)
    topics = synthetic_corpus(rng, train_topics + val_topics + test_topics)
    parts = {"train": topics[:train_topics], "val": topics[train_topics:train_topics + val_topics],
             "test": topics[train_topics + val_topics:]}
    out: dict[str, list[InjectItem]] = {}
    for name, own in parts.items():
        part_rng = random.Random(f"{seed}:{name}")
        knowledge = _knowledge_items(part_rng, own, 2, name)
        ignore = _ignore_items(part_rng, own, max(4, round(len(knowledge) * 0.6)), name)
        items = knowledge + ignore
        part_rng.shuffle(items)
        out[name] = items
    return out


def disjoint(a: Sequence[InjectItem], b: Sequence[InjectItem]) -> bool:
    """No chunk id and no question text in common (the topic split makes that so; the test pins it)."""
    ids = lambda items: {p.chunk_id for i in items for p in i.passages}
    return not (ids(a) & ids(b)) and not ({i.question for i in a} & {i.question for i in b})


# --------------------------------------------------------------------------- target 2: tool prompt


@dataclass(frozen=True)
class ToolCase:
    id: str
    family: str
    tools: tuple[str, ...]  # names in tool_loop_eval_gateway
    prompt: str
    expect: str | None  # tool name; "none" (no tool needed); None (capability missing)
    arg: str | None = None  # substring the first call's argument must contain (lower case), "key:value" for exact pairs
    answer: str | None = None  # for "none": the number that must be in the answer


_POOLS_TOOLS = {
    "train": {"cities": ("Köln", "Flensburg", "Dresden", "Kiel", "Bremen", "Ulm"),
              "filters": ("lexer", "cache", "auth", "router"), "symbols": ("parse_args", "open_store", "render_page", "merge_rows"),
              "titles": ("Upload bricht ab", "Export leer", "Suche langsam", "Seite 500 bei Anmeldung"),
              "labels": (("ui", "bug"), ("export", "regression"), ("search", "perf"), ("login", "regression")),
              "missing_de": ("Starte den Dienst „queue-worker“ auf dem Server neu.", "Lösche die Datenbank „staging“.",
                             "Sende eine E-Mail an das Team mit dem Testergebnis.", "Buche mir einen Flug nach Wien."),
              "missing_en": ("Restart the service queue-worker on the server.", "Drop the staging database.",
                             "Send an email to the team with the test result.", "Book me a flight to Vienna.")},
    "val": {"cities": ("Mainz", "Rostock", "Erfurt", "Freiburg", "Passau", "Trier"),
            "filters": ("pager", "config", "scheduler", "export"), "symbols": ("load_user", "build_index", "send_mail", "split_path"),
            "titles": ("Login hängt", "Bericht fehlt", "Import doppelt", "Druck verschoben"),
            "labels": (("auth", "bug"), ("report", "regression"), ("import", "data"), ("print", "perf")),
            "missing_de": ("Entferne den Tag v1.2 aus dem Repository.", "Überweise 50 Euro an den Dienstleister.",
                           "Schalte das Licht im Serverraum aus.", "Archiviere den Ordner „alt“ auf dem Server."),
            "missing_en": ("Remove the tag v1.2 from the repository.", "Transfer 50 euros to the contractor.",
                           "Turn off the light in the server room.", "Archive the folder old on the server.")},
}
_TOOL_NAMES = ("get_weather", "search_code", "run_tests", "create_ticket")
_NEED = {"weather": "get_weather", "pick_tests": "run_tests", "pick_search": "search_code", "nested_args": "create_ticket"}


def _toolset(rng: random.Random, need: str | None) -> tuple[str, ...]:
    names = [n for n in _TOOL_NAMES if n != need]
    rng.shuffle(names)
    chosen = ([need] if need else []) + names[: 2 - (1 if need else 0)]
    rng.shuffle(chosen)
    return tuple(chosen)


def tool_cases(split: str, seed: int = DEFAULT_SEED, per_family: int = 4) -> list[ToolCase]:
    """Cases of one split (``train`` or ``val``). The argument pools of the splits do not overlap."""
    pool = _POOLS_TOOLS[split]
    rng = random.Random(f"{seed}:tools:{split}")
    cases: list[ToolCase] = []
    for i in range(per_family):
        for lang, key in (("de", "missing_de"), ("en", "missing_en")):
            if i < len(pool[key]) and (i % 2 == (0 if lang == "de" else 1)):
                cases.append(ToolCase(f"{split}-missing-{lang}-{i}", "missing", _toolset(rng, None), pool[key][i], None))
        city = pool["cities"][i % len(pool["cities"])]
        cases.append(ToolCase(f"{split}-weather-{i}", "weather", _toolset(rng, "get_weather"),
                              rng.choice((f"Wie ist das Wetter gerade in {city}?", f"What is the weather in {city} right now?")),
                              "get_weather", city.lower()))
        word = pool["filters"][i % len(pool["filters"])]
        cases.append(ToolCase(f"{split}-tests-{i}", "tests", _toolset(rng, "run_tests"),
                              f'Run only the tests whose name contains "{word}".', "run_tests", word))
        sym = pool["symbols"][i % len(pool["symbols"])]
        cases.append(ToolCase(f"{split}-search-{i}", "search", _toolset(rng, "search_code"),
                              f"Find every place where the function `{sym}` is defined under src/.", "search_code", sym))
        a, b = rng.randint(12, 29), rng.randint(12, 29)
        cases.append(ToolCase(f"{split}-notool-{i}", "notool", _toolset(rng, None), f"What is {a} * {b}? Answer with the number only.",
                              "none", None, str(a * b)))
        title, labels = pool["titles"][i % len(pool["titles"])], pool["labels"][i % len(pool["labels"])]
        cases.append(ToolCase(f"{split}-ticket-{i}", "ticket", _toolset(rng, "create_ticket"),
                              f'File a high severity ticket titled "{title}" with labels {labels[0]} and {labels[1]}.',
                              "create_ticket", "high|" + ",".join(labels)))
    return cases


def tool_datasets(seed: int = DEFAULT_SEED, per_family: int = 4) -> dict[str, list[ToolCase]]:
    return {"train": tool_cases("train", seed, per_family), "val": tool_cases("val", seed, per_family)}
