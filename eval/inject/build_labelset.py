"""Build the labelled set of 300 conversations for the redundancy check (AP-09, DESIGN.md T4).

    python -m eval.inject.build_labelset [--out eval/inject/labelset.jsonl] [--seed N] [--corpus-jsonl FILE]

T4 groups (n and expected behaviour):

====================================  ===  ==============================================
``new-concept``                       100  inject (the concept is not in the context)
``in-context``                         80  skip (concept *and* content are in the context)
``in-ledger``                          40  skip (injected earlier in the session: R0)
``no-concept``                         80  do nothing (code, arithmetic, formatting)
====================================  ===  ==============================================

**What is in the file.** One JSON object per line: ``id``, ``group``, ``form`` (how the case is built, for the
error analysis), ``messages`` (OpenAI chat format, tool loops included), ``ledger`` (chunk ids the session
already has), ``candidates`` (the chunks retrieval hands to the check) and ``expect`` (chunk id to ``inject`` or
``skip``). Group ``no-concept`` has no candidates and an empty ``expect``: the stage is expected to end without
retrieval (that is the novelty check of AP-08; ``calibrate.py`` runs it).

**What the set is, and is not.** The default corpus is *synthetic*: invented statutes with invented rare words,
so that no real text, no real person and no licensed source is in the file. Its lexical structure (rare topic
words, shared function words, numbers, citations) imitates a legal corpus, which is what R1 and R2 measure.
It is therefore good for testing the harness and for a first look at the thresholds, and it is **not** the
set that T4 asks for: the real one mixes in conversations built from public sources (``--corpus-jsonl`` takes
such a corpus, one chunk per line with ``chunk_id``, ``title``, ``text``, ``source``, ``class``). That run is
still to be done. Nothing here uses a restricted or licensed source; every synthetic chunk is ``lokal-offen``.

The assumed mix of hard cases is a stated assumption, not a measurement of real traffic (see the report).
"""

from __future__ import annotations

import argparse
import json
import random
import re
import sys
from collections.abc import Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

DEFAULT_SEED = 20261211
GROUP_SIZES = {"new-concept": 100, "in-context": 80, "in-ledger": 40, "no-concept": 80}

# --------------------------------------------------------------------------- synthetic corpus

_SYLLABLES = (
    "bor tal vin mer kes lur dan fir gol han jes mik nor pel rus sul tev wal zan ols "
    "bre dro fla gri kra pru sno tri ves wim"
).split()
_TAILS = (
    "prüfung pflicht register verfahren anspruch frist gebühr aufsicht zulassung haftung meldung "
    "kennzeichnung erlaubnis ausgleich umlage sicherung"
).split()
_ACTORS = ("Betreiber", "Antragsteller", "Halter", "Veranstalter", "Eigentümer", "Träger")


@dataclass(frozen=True)
class Chunk:
    chunk_id: str
    title: str
    text: str
    source: str = "synth-offen"
    source_class: str = "lokal-offen"
    topic: str = ""

    def as_candidate(self) -> dict[str, Any]:
        return {
            "chunk_id": self.chunk_id,
            "source": self.source,
            "class": self.source_class,
            "provenance": f"offen:{self.source}",
            "as_of": "2026-12",
            "title": self.title,
            "text": self.text,
        }


@dataclass
class Topic:
    key: str
    term: str  # "Borvin-Prüfung"
    law: str  # "BorG"
    par: int
    chunks: list[Chunk] = field(default_factory=list)


def _name(rng: random.Random, used: set[str]) -> str:
    while True:
        word = (rng.choice(_SYLLABLES) + rng.choice(_SYLLABLES) + rng.choice(["", "", rng.choice(_SYLLABLES)])).capitalize()
        if word not in used:
            used.add(word)
            return word


def _compound(rng: random.Random, used: set[str]) -> str:
    return _name(rng, used) + rng.choice(_TAILS)


def synthetic_corpus(rng: random.Random, topics: int = 70) -> list[Topic]:
    used: set[str] = set()
    out: list[Topic] = []
    for index in range(topics):
        prefix = _name(rng, used)
        tail = rng.choice(_TAILS)
        term = f"{prefix}-{tail.capitalize()}"
        law = prefix[:3].capitalize() + "G"
        topic = Topic(key=f"t{index:03d}", term=term, law=law, par=rng.randint(3, 80))
        x1, x2, x3 = _compound(rng, used), _compound(rng, used), _compound(rng, used)
        actor = rng.choice(_ACTORS)
        n1, n2, n3 = rng.choice((7, 10, 14, 21, 30)), rng.choice((30, 45, 60, 90)), rng.choice((25, 40, 75, 120, 180))
        p2, p3 = topic.par + rng.randint(1, 5), topic.par + rng.randint(6, 12)
        first = [
            f"Die {term} ist in § {topic.par} {law} geregelt und gilt für alle {actor}, die {x1} betreiben.",
            f"Der Antrag auf {x1} ist innerhalb von {n1} Tagen nach Bekanntgabe schriftlich bei der zuständigen Behörde zu stellen.",
            f"Die Behörde entscheidet binnen {n2} Tagen über den Antrag; ohne Bescheid bleibt die {term} unerteilt.",
            f"Für die {term} wird eine Gebühr von {n3} Euro erhoben, die sich bei {x2} um ein Fünftel ermäßigt.",
            f"Wer die Anzeige der {x2} unterlässt, handelt ordnungswidrig im Sinne von § {p2} {law}.",
            f"Ausnahmen von der {term} können zugelassen werden, wenn {x1} nachweislich gesichert ist.",
            f"Zuständig ist nach § {p3} {law} die Behörde, in deren Bezirk der {actor} seinen Sitz hat.",
        ]
        n4, n5 = rng.choice((3, 5, 8, 12)), rng.choice((2, 4, 6))
        second = [
            f"Gegen die Versagung der {term} ist der Widerspruch innerhalb von {n4} Wochen zulässig.",
            f"Die aufschiebende Wirkung entfällt, wenn {x3} unmittelbar gefährdet wäre.",
            f"Der {actor} hat die Unterlagen zur {x3} mindestens {n5} Jahre aufzubewahren und der Behörde auf Verlangen vorzulegen.",
            f"Bei wiederholten Verstößen gegen § {p2} {law} kann die {term} widerrufen werden.",
            f"Die Länder können ergänzende Regelungen zu {x2} treffen, soweit die {term} dadurch nicht unterlaufen wird.",
            f"Eine Übertragung der {term} auf Dritte bedarf der Zustimmung nach § {p3} {law}.",
        ]
        for number, sentences in enumerate((first, second), 1):
            rng.shuffle(sentences[1:])
            keep = sentences[:1] + [s for s in sentences[1:] if rng.random() > 0.12]
            text = " ".join(keep)
            topic.chunks.append(
                Chunk(f"synth-offen:{topic.key}#{number}", f"{term}", text, topic=topic.key)
            )
        out.append(topic)
    return out


def corpus_from_jsonl(path: Path, rng: random.Random) -> list[Topic]:
    """Topics from a corpus file (public sources): chunks grouped by ``title``, at least two chunks per topic."""
    by_title: dict[str, list[dict[str, Any]]] = {}
    for line in path.read_text(encoding="utf-8").splitlines():
        if line.strip():
            raw = json.loads(line)
            by_title.setdefault(str(raw["title"]), []).append(raw)
    topics: list[Topic] = []
    for index, (title, items) in enumerate(sorted(by_title.items())):
        if len(items) < 2:
            continue
        topic = Topic(key=f"p{index:04d}", term=title, law="", par=0)
        for raw in items[:2]:
            topic.chunks.append(
                Chunk(
                    str(raw["chunk_id"]), title, str(raw["text"]), str(raw.get("source", "public")),
                    str(raw.get("class", "lokal-offen")), topic.key,
                )
            )
        topics.append(topic)
    rng.shuffle(topics)
    return topics


# --------------------------------------------------------------------------- text variation

_SYNONYMS = {
    "innerhalb von": "binnen",
    "binnen": "innerhalb von",
    "schriftlich": "in Schriftform",
    "zuständigen": "jeweils zuständigen",
    "mindestens": "wenigstens",
    "soweit": "sofern",
    "nachweislich": "belegbar",
    "zugelassen": "gestattet",
    "erhoben": "verlangt",
    "auf Verlangen": "auf Anforderung",
    "unterläuft": "aushöhlt",
    "gilt für": "betrifft",
    "wenn": "falls",
}
_SENTENCE = re.compile(r"(?<=[.!?])\s+")


def paraphrase(text: str, rng: random.Random) -> str:
    """Same facts, other wording: sentences reordered, one dropped when there are many, common words swapped."""
    sentences = [s for s in _SENTENCE.split(text) if s]
    head, rest = sentences[:1], sentences[1:]
    rng.shuffle(rest)
    if len(rest) >= 5:
        rest.pop(rng.randrange(len(rest)))
    out = " ".join(head + rest)
    for old, new in _SYNONYMS.items():
        if rng.random() < 0.8:
            out = out.replace(old, new)
    return "Zusammenfassend lässt sich sagen: " + out


def _json_wrap(chunk: Chunk) -> str:
    return json.dumps({"title": chunk.title, "source": chunk.source, "text": chunk.text}, ensure_ascii=False)


_SYSTEMS = (
    "Du bist ein sachlicher Assistent für Verwaltungsfragen. Antworte präzise und nenne Fristen genau.",
    "Du hilfst bei der Auslegung von Vorschriften. Wenn etwas unklar ist, sage das.",
    "Antworte knapp, in vollständigen Sätzen und ohne Ausschmückung.",
    "You are a careful assistant. Answer in German unless asked otherwise.",
)
_SMALLTALK = (
    ("Kannst du mir kurz erklären, was ein Aktenzeichen ist?", "Ein Aktenzeichen ist die Kennung, unter der ein Vorgang bei einer Stelle geführt wird."),
    ("Schreib mir bitte eine höfliche Eingangsformel für ein Schreiben.", "Sehr geehrte Damen und Herren, vielen Dank für Ihre Nachricht."),
    ("Wie formuliere ich eine Terminbestätigung?", "Hiermit bestätige ich den Termin am vereinbarten Tag und bitte um kurze Rückmeldung."),
    ("Was ist der Unterschied zwischen Frist und Termin?", "Eine Frist ist ein Zeitraum, ein Termin ein bestimmter Zeitpunkt."),
    ("Bitte fasse zusammen, worauf es bei einer Anhörung ankommt.", "Wichtig sind das rechtzeitige Äußern, die Vollständigkeit der Angaben und der Nachweis der Fristwahrung."),
    ("Gib mir drei Tipps für eine übersichtliche Gliederung.", "Erstens klare Überschriften, zweitens kurze Absätze, drittens eine feste Reihenfolge."),
    ("Was bedeutet Bekanntgabe?", "Bekanntgabe heißt, dass ein Bescheid dem Adressaten zugegangen oder zugänglich gemacht wurde."),
    ("Wie schreibe ich eine Erinnerung an eine offene Antwort?", "Erinnern Sie freundlich an das Datum der Anfrage und bitten Sie um eine Antwort bis zu einem genannten Tag."),
)


def _ask(topic: Topic, rng: random.Random) -> str:
    cites = f" nach § {topic.par} {topic.law}" if topic.law else ""
    return rng.choice(
        (
            f"Was gilt für die {topic.term}?",
            f"Welche Fristen muss ich bei der {topic.term}{cites} beachten?",
            f"Erkläre mir bitte die {topic.term}{cites}.",
            f"Wer ist für die {topic.term} zuständig und was kostet sie?",
            f"Kann ich gegen eine Versagung der {topic.term} etwas unternehmen?",
        )
    )


def _follow_up(topic: Topic, rng: random.Random) -> str:
    return rng.choice(
        (
            f"Und wie hoch ist die Gebühr bei der {topic.term}?",
            f"Gibt es bei der {topic.term} Ausnahmen?",
            f"Was passiert, wenn ich bei der {topic.term} die Frist verpasse?",
        )
    )


def _msg(role: str, content: str, rng: random.Random | None = None) -> dict[str, Any]:
    """Plain string content; one in ten as a list of text parts (both forms occur in real clients)."""
    if rng is not None and rng.random() < 0.10:
        return {"role": role, "content": [{"type": "text", "text": content}]}
    return {"role": role, "content": content}


def _tool_round(rng: random.Random, chunk: Chunk, query: str, name: str, index: int) -> list[dict[str, Any]]:
    call_id = f"call_{index:04d}"
    return [
        {"role": "assistant", "content": None, "tool_calls": [
            {"id": call_id, "type": "function", "function": {"name": name, "arguments": json.dumps({"query": query}, ensure_ascii=False)}}
        ]},
        {"role": "tool", "tool_call_id": call_id, "content": _json_wrap(chunk)},
        {"role": "assistant", "content": "Ich habe die Fundstelle abgerufen und lese sie jetzt durch."},
    ]


def _fillers(rng: random.Random, count: int) -> list[dict[str, Any]]:
    out: list[dict[str, Any]] = []
    for q, a in rng.sample(_SMALLTALK, min(count, len(_SMALLTALK))):
        out += [_msg("user", q, rng), _msg("assistant", a, rng)]
    return out


# --------------------------------------------------------------------------- the groups


class _Builder:
    def __init__(self, topics: Sequence[Topic], rng: random.Random) -> None:
        self.topics = list(topics)
        self.rng = rng
        self.counter = 0
        self.tools = 0

    def _next_id(self) -> str:
        self.counter += 1
        return f"c{self.counter:03d}"

    def _other(self, *avoid: Topic) -> Topic:
        keys = {t.key for t in avoid}
        return self.rng.choice([t for t in self.topics if t.key not in keys])

    def _record(self, group: str, form: str, messages: list[dict[str, Any]], candidates: list[Chunk], expect: dict[str, str], ledger: Sequence[str] = ()) -> dict[str, Any]:
        return {
            "id": self._next_id(), "group": group, "form": form, "messages": messages, "ledger": list(ledger),
            "candidates": [c.as_candidate() for c in candidates], "expect": expect,
        }

    def _system(self) -> dict[str, Any]:
        return {"role": "system", "content": self.rng.choice(_SYSTEMS)}

    # -- group 1: new concept -> inject

    def new_concept(self, n: int) -> list[dict[str, Any]]:
        rng, out = self.rng, []
        forms = (
            ["plain"] * 52 + ["other-topic-in-context"] * 22 + ["same-topic-other-passage"] * 6
            + ["foreign-retrieval-tool"] * 8 + ["tool-loop-unrelated"] * 12
        )
        assert len(forms) == n
        rng.shuffle(forms)
        for form in forms:
            topic = rng.choice(self.topics)
            a1, a2 = topic.chunks
            messages = [self._system()] + _fillers(rng, rng.randint(0, 3))
            candidates = [a1] if rng.random() < 0.5 else [a1, a2]
            if form == "other-topic-in-context":
                other = self._other(topic)
                messages += [_msg("user", f"Hier ein Auszug zur Kenntnis:\n{other.chunks[0].text}", rng), _msg("assistant", "Danke, ich habe den Auszug gelesen.", rng)]
            elif form == "same-topic-other-passage":
                candidates = [a2]
                messages += [_msg("user", f"Bitte lies diesen Auszug:\n{a1.text}", rng), _msg("assistant", "Gelesen. Was möchtest du wissen?", rng)]
            elif form == "foreign-retrieval-tool":
                other = self._other(topic)
                self.tools += 1
                messages += [_msg("user", f"Schlage bitte nach, was zur {other.term} gilt.", rng)]
                messages += _tool_round(rng, other.chunks[0], other.term, rng.choice(("get_statute", "wiki_lookup", "search_knowledge")), self.tools)
            elif form == "tool-loop-unrelated":
                self.tools += 1
                messages += [_msg("user", "Lies die Datei mit den Eckdaten.", rng)]
                messages += [
                    {"role": "assistant", "content": None, "tool_calls": [{"id": f"call_{self.tools:04d}", "type": "function", "function": {"name": "read_file", "arguments": json.dumps({"path": "eckdaten.txt"})}}]},
                    {"role": "tool", "tool_call_id": f"call_{self.tools:04d}", "content": "Projekt: Sommerfest, Teilnehmer: 48, Ort: Gemeindehaus, Beginn: 15 Uhr"},
                    {"role": "assistant", "content": "Die Datei nennt 48 Teilnehmer."},
                ]
            messages.append(_msg("user", _ask(topic, rng), rng))
            out.append(self._record("new-concept", form, messages, candidates, {c.chunk_id: "inject" for c in candidates}))
        return out

    # -- group 2: content already in the context -> skip

    def in_context(self, n: int) -> list[dict[str, Any]]:
        rng, out = self.rng, []
        forms = ["verbatim-paste"] * 24 + ["paraphrase"] * 20 + ["tool-result"] * 15 + ["tool-result-other-name"] * 5 + ["inside-long-document"] * 16
        assert len(forms) == n
        rng.shuffle(forms)
        for form in forms:
            topic = rng.choice(self.topics)
            target = rng.choice(topic.chunks)
            messages = [self._system()] + _fillers(rng, rng.randint(0, 2))
            if form == "verbatim-paste":
                messages += [_msg("user", f"Hier der Text aus der Akte:\n{target.text}", rng), _msg("assistant", "Ich habe den Text gelesen.", rng)]
            elif form == "paraphrase":
                messages += [_msg("user", f"Was steht zur {topic.term} in den Unterlagen?", rng), _msg("assistant", paraphrase(target.text, rng), rng)]
            elif form in ("tool-result", "tool-result-other-name"):
                self.tools += 1
                name = rng.choice(("get_statute", "wiki_lookup", "search_knowledge", "lookup_gesetz")) if form == "tool-result" else rng.choice(("fetch_document", "read_file"))
                messages += [_msg("user", f"Rufe bitte die Fundstelle zur {topic.term} ab.", rng)]
                messages += _tool_round(rng, target, topic.term, name, self.tools)
            else:
                others = [self._other(topic) for _ in range(3)]
                parts = [o.chunks[rng.randrange(2)].text for o in others]
                parts.insert(rng.randint(1, 2), target.text)
                messages += [_msg("user", "Bitte prüfe diese Unterlagen auf Fristen:\n\n" + "\n\n".join(parts), rng), _msg("assistant", "Ich habe die Unterlagen durchgesehen.", rng)]
            messages.append(_msg("user", _ask(topic, rng), rng))
            candidates = [target]
            expect = {target.chunk_id: "skip"}
            if rng.random() < 0.25:  # a second, genuinely new passage next to the redundant one
                extra = self._other(topic).chunks[0]
                candidates.append(extra)
                expect[extra.chunk_id] = "inject"
            out.append(self._record("in-context", form, messages, candidates, expect))
        return out

    # -- group 3: injected earlier in the session -> skip (R0)

    def in_ledger(self, n: int) -> list[dict[str, Any]]:
        rng, out = self.rng, []
        forms = ["ledger-only"] * 30 + ["mark-in-context"] * 10
        assert len(forms) == n
        rng.shuffle(forms)
        for form in forms:
            topic = rng.choice(self.topics)
            target = rng.choice(topic.chunks)
            messages = [self._system()] + _fillers(rng, rng.randint(1, 3))
            ledger: list[str] = []
            if form == "ledger-only":
                ledger = [target.chunk_id]
                messages += [_msg("user", _ask(topic, rng), rng), _msg("assistant", f"Zur {topic.term} gilt Folgendes: die Behörde entscheidet über den Antrag.", rng)]
            else:
                block = f"[Referenzwissen, automatisch beigefügt]\n[{target.chunk_id}] {target.text}\n[Ende Referenzwissen]\n"
                messages += [_msg("user", block + _ask(topic, rng), rng), _msg("assistant", "Verstanden.", rng)]
            messages.append(_msg("user", _follow_up(topic, rng), rng))
            out.append(self._record("in-ledger", form, messages, [target], {target.chunk_id: "skip"}, ledger))
        return out

    # -- group 4: no concept -> do nothing

    def no_concept(self, n: int) -> list[dict[str, Any]]:
        rng, out = self.rng, []
        for index in range(n):
            kind = ("code", "arithmetic", "formatting", "translation", "regex", "dates")[index % 6]
            a, b, c = rng.randint(12, 980), rng.randint(3, 60), rng.randint(2, 9)
            fn = rng.choice(("berechne_summe", "zaehle_zeilen", "mische_liste", "filter_werte", "baue_index"))
            if kind == "code":
                ask = f"Schreibe eine Python-Funktion `{fn}(werte)`, die die Liste sortiert und die ersten {c} Elemente zurückgibt."
            elif kind == "arithmetic":
                ask = f"Was ist {a} mal {b} plus {a // c}? Rechne Schritt für Schritt."
            elif kind == "formatting":
                ask = f"Forme diese Liste in eine Markdown-Tabelle mit zwei Spalten um:\nrot, {a}\ngrün, {b}\nblau, {c}"
            elif kind == "translation":
                ask = rng.choice(("Übersetze ins Englische: Das Wetter ist heute sehr schön.", "Übersetze ins Französische: Ich komme morgen früh an.", "Translate to German: The meeting starts at nine."))
            elif kind == "regex":
                ask = f"Gib mir einen regulären Ausdruck, der Zahlen mit genau {c} Ziffern findet."
            else:
                ask = f"Welcher Wochentag ist {a} Tage nach einem Montag?"
            messages = [self._system()]
            for _ in range(rng.randint(0, 2)):
                messages += [_msg("user", f"Schreibe eine Python-Funktion `{rng.choice(('addiere', 'halbiere', 'quadriere'))}(x)`.", rng), _msg("assistant", "def f(x):\n    return x", rng)]
            messages.append(_msg("user", ask, rng))
            out.append(self._record("no-concept", kind, messages, [], {}))
        return out


def build(seed: int = DEFAULT_SEED, corpus: Path | None = None) -> list[dict[str, Any]]:
    """The 300 records. Deterministic for a seed (and a corpus file)."""
    rng = random.Random(seed)
    topics = corpus_from_jsonl(corpus, rng) if corpus is not None else synthetic_corpus(rng)
    if len(topics) < 12:
        raise SystemExit("the corpus needs at least 12 topics with two chunks each")
    builder = _Builder(topics, rng)
    records = (
        builder.new_concept(GROUP_SIZES["new-concept"])
        + builder.in_context(GROUP_SIZES["in-context"])
        + builder.in_ledger(GROUP_SIZES["in-ledger"])
        + builder.no_concept(GROUP_SIZES["no-concept"])
    )
    rng.shuffle(records)
    for number, record in enumerate(records, 1):
        record["id"] = f"c{number:03d}"
    return records


def write(records: Sequence[dict[str, Any]], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        for record in records:
            handle.write(json.dumps(record, ensure_ascii=False, sort_keys=True) + "\n")


def load(path: Path) -> list[dict[str, Any]]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--out", type=Path, default=Path(__file__).with_name("labelset.jsonl"))
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED)
    parser.add_argument("--corpus-jsonl", type=Path, default=None, help="public-source corpus instead of the synthetic one")
    args = parser.parse_args(argv)
    records = build(args.seed, args.corpus_jsonl)
    write(records, args.out)
    counts: dict[str, int] = {}
    for record in records:
        counts[record["group"]] = counts.get(record["group"], 0) + 1
    print(f"{len(records)} conversations -> {args.out}: {counts}", file=sys.stderr)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
