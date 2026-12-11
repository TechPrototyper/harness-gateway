"""Concept extraction (AP-08, DESIGN.md (c) "Konzepte und Neuheit").

No model is called here. Three cheap extractors whose hits are united:

* **pattern**: norm citations (§, Art., Abs. ...), file numbers (Aktenzeichen, ECJ case numbers), ECLI,
  abbreviations of statutes, standards and CVE/RFC numbers, plus code identifiers and formulas.
* **title**: word groups of the prompt that are a title or alias in an allowed local corpus
  (``TitleIndex``; the in-memory implementation answers in microseconds, FTS5 is not needed for this).
* **phrase**: runs of high-IDF words (``IdfTable``, computed against the corpus).

Rules this module keeps:

* **Weak candidates need a witness.** Code identifiers and formulas are only candidates; they count as a
  concept only when a title or alias of an allowed corpus confirms them. A prompt that is pure code,
  arithmetic or formatting therefore ends the stage without retrieval.
* **Rights.** Title entries carry a source class. A lookup names the classes the request may use; entries of
  other classes are invisible. Nothing in here talks to the knowledge adapter or to any network.
* **No content in logs.** ``Concept.surface`` and ``Concept.label`` are prompt text and stay in memory;
  logging uses keys' *kinds* and counts only (``kind_counts``).
* **No limits on the data path.** There is no model call and no time limit here; the cost is bounded by
  construction (regular expressions without nesting, dictionary look-ups), measured in
  ``tests/test_concepts.py``.

Concept keys are the identity used for novelty and the ledger:

====================  =====================================================  ===============================
kind                  key                                                    example
====================  =====================================================  ===============================
``norm``              ``norm:<law or ?>:<§|art><number>``                    ``norm:bgb:§823``
``az``                ``az:<compact file number>``                           ``az:vizr123/20``, ``az:c-311/18``
``ecli``              the ECLI, folded (starts with ``ecli:``)               ``ecli:eu:c:2020:559``
``law``               ``law:<abbreviation>``                                 ``law:bgb``
``standard``          ``std:<compact>``                                      ``std:cve-2024-12345``
``identifier``        ``id:<folded>`` (weak)                                 ``id:fetch_all_rows``
``formula``           ``formula:<folded, no spaces>`` (weak)                 ``formula:e=mc^2``
``title``             ``title:<stems>``                                      ``title:produkthaftung``
``phrase``            ``phrase:<stems>``                                     ``phrase:kolibri rechenmaschine``
====================  =====================================================  ===============================
"""

from __future__ import annotations

import bisect
import heapq
import json
import math
import re
import unicodedata
from collections.abc import Collection, Iterable, Mapping
from dataclasses import dataclass, field
from pathlib import Path
from typing import Final, Literal

Kind = Literal["norm", "az", "ecli", "law", "standard", "identifier", "formula", "title", "phrase"]
Extractor = Literal["pattern", "title", "phrase"]

#: Kinds that are a concept by themselves. ``identifier`` and ``formula`` need a title witness.
STRONG_KINDS: Final[frozenset[str]] = frozenset({"norm", "az", "ecli", "law", "standard", "title", "phrase"})
STRONG_PATTERN_KINDS: Final[frozenset[str]] = frozenset({"norm", "az", "ecli", "law", "standard"})
#: Order in which concepts are handed on when there are more than the configured maximum.
KIND_PRIORITY: Final[tuple[str, ...]] = (
    "ecli", "az", "norm", "standard", "title", "law", "phrase", "identifier", "formula",
)


# --------------------------------------------------------------------------- data types


@dataclass(frozen=True, slots=True)
class Concept:
    """One concept candidate of a text.

    ``surface`` and ``label`` are prompt text: keep them in memory, never in a log. ``label`` is what the
    retrieval stage sends as search text (the canonical title for a title match, the canonical citation for a
    norm, the words of the prompt for a phrase).
    """

    key: str
    kind: Kind
    label: str
    surface: str
    extractor: Extractor
    #: Class of the corpus entry for a title match; None for everything else.
    source_class: str | None = None


@dataclass(frozen=True, slots=True)
class ConceptConfig:
    """Tunable numbers of the extractors. AP-09 calibrates the thresholds; nothing here is a hidden constant."""

    #: Titles are looked up up to this many words long.
    max_title_words: int = 6
    #: Key phrases are cut at this many words.
    max_phrase_words: int = 3
    #: A word counts as informative for key phrases when its IDF reaches this value (ln(N/df)).
    min_idf: float = 4.0
    #: A single-word title match needs at least this IDF when the word is in the IDF table.
    single_word_title_min_idf: float = 3.0
    #: Single-word titles shorter than this are never matched.
    single_word_title_min_chars: int = 4
    #: At most this many phrase concepts per text (the best by summed IDF).
    max_phrases: int = 6
    #: A fan-out limit for retrieval queries, not a limit on text or generation.
    max_concepts: int = 16


# --------------------------------------------------------------------------- text preparation

_CHAR_MAP: Final = str.maketrans(
    {
        " ": " ", " ": " ", " ": " ", " ": " ", " ": " ", " ": " ",
        "​": " ", "‌": " ", "‍": " ", "﻿": " ",
        "‐": "-", "‑": "-", "‒": "-", "−": "-",
    }
)


_NEEDS_CLEAN: Final = re.compile("[\u00a0\u2007\u202f\u2009\u2002\u2003\u200b\u200c\u200d\ufeff\u2010\u2011\u2012\u2212]")


def prepare(text: str) -> str:
    """NFC plus a length-preserving clean-up of spaces and hyphens (all offsets refer to this text)."""
    if not text.isascii():
        if not unicodedata.is_normalized("NFC", text):
            text = unicodedata.normalize("NFC", text)
        if _NEEDS_CLEAN.search(text):
            text = text.translate(_CHAR_MAP)
    return text


# --------------------------------------------------------------------------- word level helpers

WORD_RE: Final = re.compile(r"[^\W_]+")
_CLAUSE_SPLIT: Final = re.compile(r"[^\w\s'’-]+|\n|\s-+\s|_+")

#: Plural umlauts ("Zahnräder") must meet the singular ("Zahnrad"): umlauts are folded in stems.
_UMLAUT_FOLD: Final = str.maketrans({"ä": "a", "ö": "o", "ü": "u"})
_GERMAN_SUFFIXES: Final[tuple[str, ...]] = ("ern", "en", "er", "es", "em", "e", "n", "s")
_STEM_CACHE: dict[str, str] = {}
_STEM_CACHE_MAX: Final = 200_000


def stem(word: str) -> str:
    """Folded, lightly de-inflected form of ``word`` (conservative, used on both sides of every comparison)."""
    cached = _STEM_CACHE.get(word)
    if cached is not None:
        return cached
    s = word.casefold().translate(_UMLAUT_FOLD)
    if not s.isdigit() and len(s) > 5:
        for suffix in _GERMAN_SUFFIXES:
            if s.endswith(suffix) and len(s) - len(suffix) >= 4 and not (suffix == "s" and s.endswith("ss")):
                s = s[: -len(suffix)]
                break
    if len(_STEM_CACHE) >= _STEM_CACHE_MAX:
        _STEM_CACHE.clear()
    _STEM_CACHE[word] = s
    return s


_STOP_WORDS_DE: Final = (
    "der die das den dem des ein eine einer einem einen eines und oder aber doch denn sondern sowie als wie "
    "wenn dann weil dass daß ob damit dazu dafür dagegen davon darauf darin daran darüber darunter dabei "
    "ist sind war waren wird werden wurde wurden worden sein seine seiner seinem seinen hat haben hatte hatten "
    "kann können konnte muss müssen soll sollen darf dürfen will wollen mag mögen "
    "ich du er sie es wir ihr mich mir dich dir ihn ihm uns euch ihnen man sich "
    "mein dein unser euer ihre ihrer ihrem ihren diese dieser diesem diesen dieses jene jener jenes "
    "in im an am auf aus bei mit nach von vom vor zu zum zur über unter um für gegen ohne durch bis seit "
    "zwischen neben hinter ab als auch noch nur schon sehr mehr weniger nicht kein keine keiner keinem keinen "
    "was wer wen wem wessen wo wann warum wieso weshalb welche welcher welches welchem welchen wie viel viele "
    "alle aller allem allen alles jede jeder jedem jeden jedes manche mancher einige einiger etwas nichts "
    "hier dort da so also nun jetzt heute immer nie oft manchmal bereits sogar eben gerade ganz etwa "
    "ja nein bitte danke hallo gern gerne "
    "gibt geben gebe geht gehen machen macht mache kommt kommen bleibt bleiben gilt gelten "
    "ersten erste erster zweite dritte neue neuen neuer neues"
)
_STOP_WORDS_EN: Final = (
    "the a an and or but nor so yet for of in on at to from by with without about as into over under between "
    "is are was were be been being am do does did done has have had having can could may might must shall "
    "should will would i you he she it we they me him her us them my your his its our their this that these "
    "those there here what which who whom whose when where why how all any each every some no not only own "
    "same than too very just also then once if because while until both few more most other such "
    "please thanks thank hello hi yes"
)
#: Words of instructions and formatting requests: never a concept on their own and never part of a key phrase.
_GENERIC_WORDS: Final = (
    "frage fragen antwort antworten beispiel beispiele tabelle tabellen liste listen aufzählung stichpunkt "
    "stichpunkte text texte satz sätze wort wörter zeile zeilen spalte spalten absatz absätze überschrift "
    "format formatiere formatieren formatierung markdown json csv yaml xml html code quelltext funktion "
    "funktionen programm skript datei dateien ergebnis ergebnisse schritt schritte kurz kurze kurzen lang "
    "lange ausführlich ausführliche zusammenfassung zusammenfassen fasse übersetze übersetzen übersetzung "
    "erkläre erklären erklärung schreibe schreiben erstelle erstellen gib gebe zeige zeigen nenne nennen "
    "berechne berechnen rechne rechnen summe differenz produkt quotient wert werte zahl zahlen "
    "unterschied unterschiede vorteil vorteile nachteil nachteile bedeutung definition thema themen "
    "folgende folgenden folgender folgendes oben unten links rechts mitte anfang ende teil teile "
    "version variante problem problems lösung lösungen idee ideen hilfe tipp tipps "
    "sortiere sortieren ersetze ersetzen korrigiere korrigieren ergänze ergänzen kürze kürzen "
    "table tables list lists example examples question questions answer answers text texts sentence "
    "sentences word words line lines column columns paragraph heading format formatting summary summarize "
    "summarise translate translation explain explanation write create give show name calculate compute "
    "sum difference product value values number numbers function functions program script file files "
    "result results step steps short long brief detailed following above below left right middle start "
    "end part parts version variant problem solution solutions idea ideas help tip tips sort replace "
    "fix correct add shorten rewrite"
)
STOP_STEMS: Final[frozenset[str]] = frozenset(stem(w) for w in (_STOP_WORDS_DE + " " + _STOP_WORDS_EN).split())
GENERIC_STEMS: Final[frozenset[str]] = frozenset(stem(w) for w in _GENERIC_WORDS.split())
_UNINFORMATIVE: Final[frozenset[str]] = STOP_STEMS | GENERIC_STEMS


def split_clauses(masked: str) -> list[list[str]]:
    """Words per clause (a clause ends at punctuation or a line break), surface forms."""
    out: list[list[str]] = []
    for clause in _CLAUSE_SPLIT.split(masked):
        words = WORD_RE.findall(clause)
        if words:
            out.append(words)
    return out


def norm_words(text: str) -> str:
    """Words of ``text`` as stems joined by one space (the form of title index entries)."""
    return " ".join(stem(w) for w in WORD_RE.findall(prepare(text)))


# --------------------------------------------------------------------------- IDF table


@dataclass(frozen=True, slots=True)
class IdfTable:
    """IDF of corpus words (``ln(N / df)``), keyed by ``stem``. Words that are not in the table do not occur in the corpus."""

    values: Mapping[str, float]

    @classmethod
    def from_document_frequencies(cls, df: Mapping[str, int], n_docs: int) -> IdfTable:
        """Build from counts of documents per word. Words with ``df <= 0`` are left out."""
        if n_docs <= 0:
            raise ValueError("n_docs must be positive")
        merged: dict[str, int] = {}
        for word, count in df.items():
            if count > 0:
                key = stem(word)
                merged[key] = max(merged.get(key, 0), min(count, n_docs))
        return cls({k: math.log(n_docs / v) for k, v in merged.items()})

    def get(self, word_stem: str) -> float | None:
        return self.values.get(word_stem)


# --------------------------------------------------------------------------- title index


@dataclass(frozen=True, slots=True)
class TitleEntry:
    """A title and its aliases in one source. ``source_class`` is the class of the source (``lokal-offen`` ...)."""

    title: str
    source: str
    source_class: str
    aliases: tuple[str, ...] = ()


@dataclass(frozen=True, slots=True)
class TitleHit:
    entry: TitleEntry
    #: The phrase that matched (the title itself or one of the aliases), in the corpus' spelling.
    phrase: str


class MemoryTitleIndex:
    """Titles and aliases of the local corpora, in memory, looked up by normalised word groups.

    A look-up costs one dictionary access. ``starts`` is a first-word pre-filter that keeps the scan of a long
    text at one set-membership test per word. Entries are only visible for the classes the caller names.

    The adapter contract (``docs/wissensadapter-vertrag.md`` version 1) has no endpoint that exports titles;
    until it has one (open point of AP-08), the index is loaded from a file with ``from_jsonl``.
    """

    def __init__(self, entries: Iterable[TitleEntry], *, max_words: int = 6) -> None:
        self.max_words = max_words
        self._by_phrase: dict[str, list[tuple[TitleEntry, str]]] = {}
        self._first_len: dict[str, int] = {}
        self.entries = 0
        for entry in entries:
            self.entries += 1
            for spelling in (entry.title, *entry.aliases):
                words = [stem(w) for w in WORD_RE.findall(prepare(spelling))]
                if not words or len(words) > max_words:
                    continue
                if len(words) == 1 and words[0] in _UNINFORMATIVE:
                    continue
                phrase = " ".join(words)
                self._by_phrase.setdefault(phrase, []).append((entry, spelling))
                if len(words) > self._first_len.get(words[0], 0):
                    self._first_len[words[0]] = len(words)

    @classmethod
    def from_jsonl(cls, path: str | Path, *, max_words: int = 6) -> MemoryTitleIndex:
        """One JSON object per line: ``title``, ``source``, ``class`` and optional ``aliases``."""
        entries: list[TitleEntry] = []
        with Path(path).open(encoding="utf-8") as handle:
            for number, line in enumerate(handle, 1):
                line = line.strip()
                if not line:
                    continue
                try:
                    raw = json.loads(line)
                    entries.append(
                        TitleEntry(
                            title=str(raw["title"]),
                            source=str(raw["source"]),
                            source_class=str(raw["class"]),
                            aliases=tuple(str(a) for a in raw.get("aliases", ())),
                        )
                    )
                except (ValueError, KeyError, TypeError) as exc:
                    raise ValueError(f"{path}:{number}: unusable title entry ({exc.__class__.__name__})") from exc
        return cls(entries, max_words=max_words)

    def starts(self, first_stem: str) -> int:
        """Longest phrase (in words) that starts with ``first_stem``; 0 if none does."""
        return self._first_len.get(first_stem, 0)

    def lookup(self, phrase: str, allowed: frozenset[str]) -> TitleHit | None:
        """First entry of an allowed class with this normalised phrase, else None."""
        for entry, spelling in self._by_phrase.get(phrase, ()):
            if entry.source_class in allowed:
                return TitleHit(entry, spelling)
        return None

    def __len__(self) -> int:
        return self.entries


# --------------------------------------------------------------------------- pattern extractor

# Law abbreviations in their usual spelling. Used for stand-alone mentions; a citation also accepts any
# abbreviation-shaped word after the numbers.
KNOWN_LAWS: Final[tuple[str, ...]] = (
    "BGB", "StGB", "StPO", "ZPO", "HGB", "GG", "AO", "EStG", "UStG", "KStG", "GewStG", "VwGO", "VwVfG", "VwZG",
    "SGG", "SGB", "UrhG", "MarkenG", "PatG", "GebrMG", "DesignG", "UWG", "GWB", "AktG", "GmbHG", "InsO", "AnfG",
    "WpHG", "KWG", "ZAG", "DSGVO", "BDSG", "TTDSG", "TDDDG", "DDG", "TKG", "EnWG", "EEG", "BImSchG", "BauGB",
    "BauNVO", "AufenthG", "AsylG", "BetrVG", "KSchG", "TzBfG", "ArbZG", "BUrlG", "EFZG", "AGG", "BBG",
    "BeamtStG", "BeamtVG", "BBesG", "WBO", "WDO", "WPflG", "GVG", "RVG", "GKG", "FamFG", "BRAO", "BNotO",
    "StBerG", "WPO", "GwG", "VVG", "VAG", "ProdHaftG", "ProdSG", "StVG", "StVO", "StVZO", "FeV", "OWiG", "JGG",
    "BtMG", "KCanG", "MedCanG", "AMG", "MPDG", "IfSG", "TierSchG", "BNatSchG", "WHG", "KrWG", "UVPG", "UIG",
    "IFG", "VIG", "BDG", "SoldG", "ArbSchG", "MuSchG", "BEEG", "WoGG", "EGBGB", "UKlaG", "VDuG", "RDG", "VgV",
    "SektVO", "KonzVgV", "UVgO", "VOB", "HOAI", "AEUV", "EUV", "GRCh", "EMRK", "DSA", "DMA", "GDPR", "TFEU",
    "ECHR", "CISG", "KI-VO", "AI Act",
)
_LAW_ALIASES: Final[dict[str, str]] = {"gdpr": "dsgvo", "tfeu": "aeuv", "teu": "euv", "echr": "emrk", "ki-vo": "kivo", "ai act": "aiact"}
_KNOWN_LAW_KEYS: Final[frozenset[str]] = frozenset(w.casefold() for w in KNOWN_LAWS)
_ROMAN: Final = {"I": 1, "II": 2, "III": 3, "IV": 4, "V": 5, "VI": 6, "VII": 7, "VIII": 8, "IX": 9, "X": 10, "XI": 11, "XII": 12, "XIII": 13, "XIV": 14}
#: All-caps words after a citation that are not statutes.
_NOT_A_LAW: Final = frozenset(
    "BGH BAG BFH BSG BVERWG BVERFG OLG LG AG EUGH EGMR VG OVG VGH LAG LSG SG FG KG BPATG EUG EUR USD CHF GBP "
    "UND ODER ZB ZUM USW ETC NR ABS SATZ IVM BZW DM DER DIE DAS DEM DEN EIN EINE ALT ALS BIS".split()
)

_LAW_TOKEN: Final = (
    r"(?:[A-ZÄÖÜ]{2,8}(?:-[A-ZÄÖÜ][A-Za-zÄÖÜäöüß]{1,6})?"
    r"|[A-ZÄÖÜ][a-zäöüß]{0,7}[A-ZÄÖÜ][A-Za-zÄÖÜäöüß]{0,10})"
)
_LAW_RE: Final = re.compile(
    r"\s*(?:(?:der|des|dem|den|of\s+the|of)\s+)?(?P<law>" + _LAW_TOKEN + r")(?![\w§])(?P<num>\s+(?:[IVX]{1,4}|\d{1,2})(?![\w§]))?"
)
#: Spelled-out statute names (declined forms) after a citation, to their abbreviation key.
_LAW_NAMES: Final[tuple[tuple[str, str], ...]] = (
    (r"B(?:ü|ue)rgerliche[nsm]?\s+Gesetzbuch(?:e?s)?", "bgb"),
    (r"Strafgesetzbuch(?:e?s)?", "stgb"),
    (r"Strafprozessordnung", "stpo"),
    (r"Zivilprozessordnung", "zpo"),
    (r"Handelsgesetzbuch(?:e?s)?", "hgb"),
    (r"Grundgesetz(?:es)?", "gg"),
    (r"Datenschutz-?Grundverordnung", "dsgvo"),
    (r"Urheberrechtsgesetz(?:es)?", "urhg"),
    (r"Insolvenzordnung", "inso"),
    (r"Abgabenordnung", "ao"),
    (r"Aufenthaltsgesetz(?:es)?", "aufenthg"),
    (r"Verwaltungsgerichtsordnung", "vwgo"),
    (r"Aktiengesetz(?:es)?", "aktg"),
    (r"GmbH-?Gesetz(?:es)?", "gmbhg"),
    (r"Gesetz(?:es)?\s+gegen\s+den\s+unlauteren\s+Wettbewerb", "uwg"),
    (r"German\s+Civil\s+Code", "bgb"),
    (r"Basic\s+Law", "gg"),
)
_LAW_NAME_RE: Final = re.compile(
    r"\s*(?:(?:der|des|dem|den|of\s+the|of)\s+)?(?:" + "|".join(f"(?P<n{i}>{pattern})" for i, (pattern, _) in enumerate(_LAW_NAMES)) + r")"
)
#: A statute written in front of the citation: ``BGB § 823``, ``SGB V § 31``.
_LAW_BEFORE_RE: Final = re.compile(r"(?<![\w§-])(?P<law>[A-Za-zÄÖÜäöüß-]{2,12})(?:\s+(?P<num>[IVX]{1,4}|\d{1,2}))?\s+$")
_MARKER_RE: Final = re.compile(
    r"(?<![\w§])(?P<m>§§?|(?i:sections?|secs?\.)|Paragra(?:ph|f)(?![a-zäöü])|Artikel|Articles?|Arts?\.?(?![A-Za-zÄÖÜäöüß]))\s*(?=\d)"
)
_NUM: Final = r"\d{1,4}[a-z]?(?![\w§])"
_DETAIL: Final = (
    r"(?:\s*(?:Abs\.?|Absatz|UAbs\.?|Unterabs\.?|Satz|S\.|Nr\.?|Nummer|Alt\.?|Var\.?|Hs\.?|Halbsatz|Ziff\.?|Ziffer)"
    r"\s*\d{1,3}[a-z]?(?:\s*(?:und|bis|–|-|/)\s*\d{1,3}[a-z]?)?"
    r"|\s*(?:lit\.?|Buchst\.?|Buchstabe)\s*[a-z](?![\w])(?:\s*(?:,|und|bis|/|-)\s*[a-z](?![\w]))*"
    r"|\s*(?:\(\d{1,2}[a-z]?\))+(?:\([a-z]\))*"
    r"|\s+[IVX]{1,4}(?![\w§])(?:\s+\d{1,2}(?![\w§]))?)"
)
_ELEMENT_RE: Final = re.compile(r"(?P<num>" + _NUM + r")(?P<detail>" + _DETAIL + r")*")
_FF_RE: Final = re.compile(r"\s*ff?\.")
_SEP_RE: Final = re.compile(r"\s*(?:,|;|/|–|—|-|&|\bund\b|\bsowie\b|\bbis\b|\boder\b|\bbzw\.|\band\b|\bor\b|\bto\b)\s*")
_REPEAT_MARKER_RE: Final = re.compile(r"(?:§§?|Artikel|Articles?|Arts?\.?)\s*(?=\d)")
_CHAIN_GAP_RE: Final = re.compile(
    r"^(?:\s|,|;|und|sowie|oder|bzw\.|i\.\s?V\.\s?m\.|iVm|i\.\s?S\.\s?d\.|iSd|in\s+Verbindung\s+mit|and|or)*$"
)

_ECLI_RE: Final = re.compile(r"(?<![\w])ECLI:[A-Z]{2}:[A-Za-z0-9]{1,12}:\d{4}:(?:[A-Za-z0-9.\-]{0,29}[A-Za-z0-9])")
_REG: Final = r"[A-Z][A-Za-zÄÖÜ]{0,4}"
_AZ_RE: Final = re.compile(
    r"(?<![\w§/.])(?<!\w-)"
    r"(?:(?:B|S|L)\s|[IVX]{1,4}-)?"
    r"(?:[IVX]{1,5}|\d{1,3})\s?" + _REG + r"\s?(?:\(pat\)\s?)?"
    r"(?:\d{1,6}\s?/\s?\d{2}(?:\d{2})?|\d{1,3}\.\d{2,4})"
    r"(?:\s?\((?:pat|EP|PCT|SU|WO)\))?"
    r"(?:\s(?:R|B|BH|AR|NZB))?"
    r"(?![\w/])"
)
#: Registers of the federal courts that carry no senate number (``KZR 47/14``, ``EnZR 1/19``).
_AZ_NOSENATE_RE: Final = re.compile(
    r"(?<![\w§/.\-])(?:KZR|KVR|KRB|EnZR|EnVR|GSZ|GSSt|GmS|AnwZ|NotZ|NotSt|AnwSt|WpSt)\s?(?:\((?:Brfg|B|R)\)\s?)?"
    r"\d{1,4}\s?/\s?\d{2}(?:\d{2})?(?![\w/])"
)
_AZ_UNITS: Final = frozenset(
    "EUR USD GB MB KB KG KM MM CM Min Std Sek Tage Tag Uhr Euro Stk Pkt Jan Feb Mar Apr Mai Jun Jul Aug Sep Okt Nov Dez".split()
)
_AZ_LABEL_RE: Final = re.compile(
    r"(?<![\w])(?:Az\.?|AZ|Aktenzeichen|Gz\.?|Geschäftszeichen)(?![A-Za-zÄÖÜäöü])\s*:?\s*"
    r"(?P<v>[A-Z0-9][A-Za-z0-9ÄÖÜäöü.\- ]{0,14}?\d{1,6}\s?/\s?\d{2}(?:\d{2})?(?:\s(?:R|B|BH))?)(?![\w/])"
)
_EUGH_RE: Final = re.compile(
    r"(?<![\w])(?:(?:Rs\.|Rechtssachen?|Case|Cases)\s)?(?P<n>[CTF]-\d{1,4}/\d{2}(?:\d{2})?)(?:\s(?:PPU|RENV|DEP|P|AJ|R|OP))?(?![\w/])"
)
_EGMR_RE: Final = re.compile(
    r"(?:Beschwerde(?:-|\s)?Nr\.|(?:[Aa]pplication|App\.)\s(?:[Nn]o\.|[Nn]r\.)|Individualbeschwerde\sNr\.)\s?(?P<n>\d{3,6}/\d{2}(?:\d{2})?)(?![\w/])"
)
_STANDARD_RE: Final = re.compile(
    r"(?<![\w-])(?:"
    r"CVE-\d{4}-\d{4,7}"
    r"|RFC\s?\d{3,5}"
    r"|(?:DIN(?:\sEN)?(?:\sISO)?|ISO(?:/IEC)?|IEC|IEEE|ETSI|VDI|VDE|BSI-Standard)\s\d{2,6}(?:[-:.]\d{1,4})*"
    r"|EN\s\d{2,6}(?:[-:.]\d{1,4})*(?:\s\d{3})?"
    r")(?![\w])"
)
_LAW_STANDALONE_RE: Final = re.compile(
    r"(?<![\w§-])(?:SGB(?:\s(?:[IVX]{1,4}|\d{1,2})(?![\w§]))?|"
    + "|".join(re.escape(w) for w in sorted(KNOWN_LAWS, key=len, reverse=True))
    + r")(?![\w§-])"
)
_IDENT_RE: Final = re.compile(
    r"(?<![\w.])(?:"
    r"[a-z][a-z0-9]*(?:_[a-z0-9]+)+"
    r"|[A-Z][a-z0-9]+(?:[A-Z][a-z0-9]+)+"
    r"|[a-z]+(?:[A-Z][a-z0-9]+)+"
    r"|[A-Za-z_]\w*(?:\.[A-Za-z_]\w*)+\(\)"
    r")(?![\w])"
)
_FORMULA_RE: Final = re.compile(
    r"\$[^$\n]{2,80}\$"
    r"|\\(?:frac|sum|int|sqrt|alpha|beta|lambda|mu|sigma|Delta)\b[^\n]{0,40}"
    r"|(?<![\w=<>!])[A-Za-zΑ-ωΔ]\w{0,3}(?:\([\w,]*\))?\s?=\s?[\w.²³^]+(?:\s?[-+*/×·^]\s?[\w.²³^()]+)+"
    r"|(?<![\w=<>!])[A-Za-zΑ-ωΔ]\w{0,3}\s?=\s?[\w²³^]{1,8}(?![\w=])"
    r"|[\w²³]+\s?[∑∫√≤≥≠±≈∞∂∇]\s?[\w²³()]+"
)
_FENCE_RE: Final = re.compile(r"```.*?```|~~~.*?~~~|`[^`\n]{1,200}`", re.DOTALL)


def _law_key(token: str, numeral: str | None) -> str:
    compact = token.casefold().replace(" ", "")
    if compact == "sgb" and numeral:
        compact += str(_ROMAN.get(numeral.strip(), numeral.strip()))
    return _LAW_ALIASES.get(compact, compact)


@dataclass(slots=True)
class _Cite:
    start: int
    end: int
    symbol: str  # "§" or "art"
    numbers: list[str]
    law: str | None
    law_display: str | None
    surface: str


def _scan_cites(text: str) -> list[_Cite]:
    cites: list[_Cite] = []
    pos = 0
    while True:
        marker = _MARKER_RE.search(text, pos)
        if marker is None:
            break
        symbol = "§" if marker.group("m").startswith(("§", "S", "s")) else "art"
        if marker.group("m").lower().startswith(("sec", "para")):
            symbol = "§"
        cursor = marker.end()
        numbers: list[str] = []
        while True:
            element = _ELEMENT_RE.match(text, cursor)
            if element is None:
                break
            numbers.append(element.group("num"))
            cursor = element.end()
            ff = _FF_RE.match(text, cursor)
            if ff is not None:
                cursor = ff.end()
            sep = _SEP_RE.match(text, cursor)
            if sep is None:
                break
            nxt = sep.end()
            repeat = _REPEAT_MARKER_RE.match(text, nxt)
            if repeat is not None:
                nxt = repeat.end()
            if _ELEMENT_RE.match(text, nxt) is None:
                break
            cursor = nxt
        if not numbers:
            pos = marker.end()
            continue
        end = cursor
        law: str | None = None
        display: str | None = None
        law_match = _LAW_RE.match(text, cursor)
        if law_match is not None:
            token = law_match.group("law")
            numeral = law_match.group("num") if token == "SGB" else None
            if token.casefold() in _KNOWN_LAW_KEYS or token.upper() not in _NOT_A_LAW:
                law = _law_key(token, numeral)
                display = token + (numeral.rstrip() if numeral else "")
                end = law_match.end() if numeral else law_match.start("law") + len(token)
        start = marker.start()
        if law is None:
            before = _LAW_BEFORE_RE.search(text, max(0, start - 14), start)
            if before is not None and before.group("law").casefold() in _KNOWN_LAW_KEYS:
                token = before.group("law")
                numeral = before.group("num") if token == "SGB" else None
                law = _law_key(token, numeral)
                display = token + (f" {numeral}" if numeral else "")
                start = before.start("law")
        if law is None:
            name_match = _LAW_NAME_RE.match(text, cursor)
            if name_match is not None:
                group = name_match.lastgroup
                law = _LAW_NAMES[int(group[1:])][1] if group else None
                display = law.upper() if law else None
                end = name_match.end()
        cites.append(_Cite(start, end, symbol, numbers, law, display, text[start:end]))
        pos = max(end, marker.end())
    # a citation without a statute takes the statute of the next citation in the same chain
    for i in range(len(cites) - 2, -1, -1):
        current, nxt = cites[i], cites[i + 1]
        if current.law is None and nxt.law is not None and _CHAIN_GAP_RE.match(text[current.end : nxt.start]):
            current.law, current.law_display = nxt.law, nxt.law_display
    return cites


def _norm_concepts(cites: Iterable[_Cite]) -> list[Concept]:
    out: list[Concept] = []
    for cite in cites:
        symbol_label = "§" if cite.symbol == "§" else "Art."
        for number in cite.numbers:
            law = cite.law or "?"
            label = f"{symbol_label} {number}" + (f" {cite.law_display}" if cite.law_display else "")
            out.append(
                Concept(f"norm:{law}:{cite.symbol}{number}", "norm", label, cite.surface, "pattern")
            )
    return out


def _compact_az(value: str) -> str:
    compact = re.sub(r"\s+", "", value).casefold()
    return re.sub(r"/(?:19|20)(\d{2})\b", r"/\1", compact)


def _is_unit_hit(match: re.Match[str]) -> bool:
    words = re.findall(r"[A-Za-zÄÖÜäöü]+", match.group(0))
    return any(w in _AZ_UNITS for w in words)


class _Spans:
    """Sorted, non-overlapping character ranges with a quick overlap test."""

    def __init__(self) -> None:
        self._starts: list[int] = []
        self._ends: list[int] = []

    def free(self, start: int, end: int) -> bool:
        i = bisect.bisect_left(self._starts, end)  # first range starting at or after `end`
        return i == 0 or self._ends[i - 1] <= start

    def add(self, start: int, end: int) -> None:
        i = bisect.bisect_left(self._starts, start)
        self._starts.insert(i, start)
        self._ends.insert(i, end)

    def pairs(self) -> list[tuple[int, int]]:
        return list(zip(self._starts, self._ends, strict=True))


_ALL_PATTERN_KINDS: Final[frozenset[str]] = frozenset(
    {"norm", "az", "ecli", "law", "standard", "identifier", "formula"}
)
_MATH_CHARS: Final = "=$\\∑∫√≤≥≠±≈∞∂∇"
_ECHR_WORDS: Final = ("Beschwerde", "pplication", "App.", "Individualbeschwerde")
_LABEL_WORDS: Final = ("Az", "AZ", "Aktenzeichen", "Gz", "Geschäftszeichen")


def extract_patterns(
    text: str, *, prepared: bool = False, kinds: Collection[str] | None = None
) -> tuple[list[Concept], list[tuple[int, int]]]:
    """Pattern concepts (grouped by pattern) and the character spans they cover (in the prepared text).

    ``kinds`` limits the work to some kinds (default: all). Asking for ``law`` includes ``norm``, because
    a citation also names its statute. ``identifier`` and ``formula`` are the weak kinds.
    """
    if not prepared:
        text = prepare(text)
    want = _ALL_PATTERN_KINDS if kinds is None else frozenset(kinds)
    if "law" in want:
        want = want | {"norm"}
    concepts: list[Concept] = []
    spans = _Spans()

    def add(concept: Concept, start: int, end: int) -> None:
        spans.add(start, end)
        concepts.append(concept)

    if "ecli" in want and "ECLI:" in text:
        for m in _ECLI_RE.finditer(text):
            value = m.group(0).upper()
            add(Concept(value.casefold(), "ecli", value, m.group(0), "pattern"), m.start(), m.end())

    if "norm" in want:
        for cite in _scan_cites(text):
            if spans.free(cite.start, cite.end):
                spans.add(cite.start, cite.end)
                concepts.extend(_norm_concepts([cite]))

    if "az" in want:
        if any(word in text for word in _ECHR_WORDS):
            for m in _EGMR_RE.finditer(text):
                if spans.free(m.start(), m.end()):
                    number = m.group("n")
                    add(Concept(f"az:echr:{_compact_az(number)}", "az", number, m.group(0), "pattern"), m.start(), m.end())
        for m in _EUGH_RE.finditer(text):
            if spans.free(m.start(), m.end()):
                number = m.group("n")
                add(Concept(f"az:{_compact_az(number)}", "az", number, m.group(0), "pattern"), m.start(), m.end())
        for m in _AZ_NOSENATE_RE.finditer(text):
            if spans.free(m.start(), m.end()):
                value = m.group(0).strip()
                add(Concept(f"az:{_compact_az(value)}", "az", value, value, "pattern"), m.start(), m.end())
        for m in _AZ_RE.finditer(text):
            if spans.free(m.start(), m.end()) and not _is_unit_hit(m):
                value = m.group(0).strip()
                add(Concept(f"az:{_compact_az(value)}", "az", value, value, "pattern"), m.start(), m.end())
        if any(word in text for word in _LABEL_WORDS):  # fallback for forms the structured patterns do not know
            for m in _AZ_LABEL_RE.finditer(text):
                if spans.free(m.start(), m.end()) and not _is_unit_hit(m):
                    value = m.group("v").strip()
                    add(Concept(f"az:{_compact_az(value)}", "az", value, m.group(0), "pattern"), m.start(), m.end())

    if "standard" in want:
        for m in _STANDARD_RE.finditer(text):
            if spans.free(m.start(), m.end()):
                value = m.group(0)
                key = re.sub(" ", "", value).casefold()
                add(Concept(f"std:{key}", "standard", value, value, "pattern"), m.start(), m.end())

    if "law" in want:
        for m in _LAW_STANDALONE_RE.finditer(text):
            if spans.free(m.start(), m.end()):
                token = m.group(0)
                base, _, numeral = token.partition(" ")
                key = _law_key(base, numeral) if base == "SGB" else _law_key(token, None)
                add(Concept(f"law:{key}", "law", token, token, "pattern"), m.start(), m.end())

    if "formula" in want and any(ch in text for ch in _MATH_CHARS):
        for m in _FORMULA_RE.finditer(text):
            if spans.free(m.start(), m.end()):
                value = m.group(0).strip()
                key = re.sub(r"\s+", "", value).casefold()
                add(Concept(f"formula:{key}", "formula", value, value, "pattern"), m.start(), m.end())
    if "identifier" in want:
        for m in _IDENT_RE.finditer(text):
            if spans.free(m.start(), m.end()):
                value = m.group(0)
                add(Concept(f"id:{value.casefold()}", "identifier", value, value, "pattern"), m.start(), m.end())
    return concepts, spans.pairs()


def mask(text: str, spans: Iterable[tuple[int, int]], *, fill: str = "|") -> str:
    """``text`` with the character ranges replaced by ``fill`` (length preserved; punctuation ends clauses)."""
    out = text
    for start, end in sorted(spans, reverse=True):
        out = out[:start] + fill * (end - start) + out[end:]
    return out


def code_spans(text: str) -> list[tuple[int, int]]:
    """Fenced code blocks and inline code spans (Markdown)."""
    return [(m.start(), m.end()) for m in _FENCE_RE.finditer(text)]


# --------------------------------------------------------------------------- the combined extractor


class ConceptExtractor:
    """Pattern, title and key-phrase extraction, united and de-duplicated by key.

    ``title_index`` and ``idf`` are optional. Without a title index no title concepts (and no confirmed
    identifiers) exist; without an IDF table there are no key phrases. Both stay empty on purpose: a guess
    without the corpus behind it would cost retrieval for nothing.
    """

    def __init__(
        self,
        *,
        title_index: MemoryTitleIndex | None = None,
        idf: IdfTable | None = None,
        config: ConceptConfig | None = None,
    ) -> None:
        self.title_index = title_index
        self.idf = idf
        self.config = config or ConceptConfig()

    # -- public ------------------------------------------------------------------------------

    def extract(self, text: str, *, allowed_classes: Iterable[str] = ()) -> tuple[Concept, ...]:
        """Confirmed concepts of ``text``, strongest kinds first, at most ``config.max_concepts``.

        ``allowed_classes`` are the source classes the request may read; title entries of other classes
        are invisible. Empty means: no title look-up at all.
        """
        allowed = frozenset(allowed_classes)
        prepared = prepare(text)
        use_titles = self.title_index is not None and bool(allowed)
        # weak candidates (identifiers, formulas) are only worth finding when an index can confirm them
        patterns, spans = extract_patterns(
            prepared, prepared=True, kinds=None if use_titles else STRONG_PATTERN_KINDS
        )
        weak = [c for c in patterns if c.kind not in STRONG_KINDS]
        out: dict[str, Concept] = {c.key: c for c in patterns if c.kind in STRONG_KINDS}

        scan_spans = list(spans) + code_spans(prepared)
        clauses = split_clauses(mask(prepared, scan_spans))
        covered: set[tuple[int, int]] = set()  # (clause number, word number) positions of title matches
        if use_titles:
            self._titles(clauses, allowed, out, covered)
            for concept in weak:  # a witness in the index turns a weak candidate into a concept
                phrase = norm_words(concept.surface)
                hit = self.title_index.lookup(phrase, allowed) if phrase else None
                if hit is not None:
                    key = f"title:{phrase}"
                    out.setdefault(key, Concept(key, "title", hit.entry.title, concept.surface, "title", hit.entry.source_class))
        if self.idf is not None:
            for concept in self._phrases(clauses, covered):
                out.setdefault(concept.key, concept)
        ordered = sorted(out.values(), key=lambda c: KIND_PRIORITY.index(c.kind))
        return tuple(ordered[: self.config.max_concepts])

    # -- title look-up -------------------------------------------------------------------------

    def _titles(
        self,
        clauses: list[list[str]],
        allowed: frozenset[str],
        out: dict[str, Concept],
        covered: set[tuple[int, int]],
    ) -> None:
        index = self.title_index
        assert index is not None
        cfg = self.config
        idf = self.idf.values if self.idf is not None else None
        for ci, words in enumerate(clauses):
            stems = [stem(w) for w in words]
            n = len(stems)
            i = 0
            while i < n:
                longest = index.starts(stems[i])
                if not longest:
                    i += 1
                    continue
                hit: TitleHit | None = None
                length = 0
                for length in range(min(longest, n - i), 0, -1):
                    phrase = " ".join(stems[i : i + length])
                    candidate = index.lookup(phrase, allowed)
                    if candidate is not None and self._title_ok(stems[i : i + length], words[i], idf, cfg):
                        hit = candidate
                        break
                if hit is None:
                    i += 1
                    continue
                key = f"title:{' '.join(stems[i : i + length])}"
                out.setdefault(
                    key,
                    Concept(key, "title", hit.entry.title, " ".join(words[i : i + length]), "title", hit.entry.source_class),
                )
                for j in range(i, i + length):
                    covered.add((ci, j))
                i += length

    @staticmethod
    def _title_ok(stems: list[str], first_word: str, idf: Mapping[str, float] | None, cfg: ConceptConfig) -> bool:
        if len(stems) > 1:
            return any(s not in _UNINFORMATIVE for s in stems)
        word = stems[0]
        if word in _UNINFORMATIVE or len(first_word) < cfg.single_word_title_min_chars or word.isdigit():
            return False
        if idf is not None:
            value = idf.get(word)
            if value is not None and value < cfg.single_word_title_min_idf:
                return False
        return True

    # -- key phrases ---------------------------------------------------------------------------

    def _phrases(self, clauses: list[list[str]], covered: set[tuple[int, int]]) -> list[Concept]:
        assert self.idf is not None
        cfg = self.config
        table = self.idf.values
        min_idf = cfg.min_idf
        max_words = cfg.max_phrase_words
        scored: list[tuple[float, int, list[str], list[str]]] = []  # score, order, stems, surface words
        for ci, words in enumerate(clauses):
            run_stems: list[str] = []
            run_words: list[str] = []
            run_score = 0.0
            for wi, word in enumerate(words):
                s = stem(word)
                value = table.get(s)
                if (
                    value is not None
                    and value >= min_idf
                    and s not in _UNINFORMATIVE
                    and len(word) >= 3
                    and not s.isdigit()
                    and (ci, wi) not in covered
                ):
                    run_stems.append(s)
                    run_words.append(word)
                    run_score += value
                    if len(run_stems) >= max_words:
                        scored.append((run_score, len(scored), run_stems, run_words))
                        run_stems, run_words, run_score = [], [], 0.0
                elif run_stems:
                    scored.append((run_score, len(scored), run_stems, run_words))
                    run_stems, run_words, run_score = [], [], 0.0
            if run_stems:
                scored.append((run_score, len(scored), run_stems, run_words))
        best = heapq.nsmallest(cfg.max_phrases, scored, key=lambda item: (-item[0], item[1]))
        out = []
        for _, _, stems, surface_words in best:
            surface = " ".join(surface_words)
            out.append(Concept("phrase:" + " ".join(stems), "phrase", surface, surface, "phrase"))
        return out


@dataclass(frozen=True, slots=True)
class KindCounts:
    """Content-free summary of a concept list for logs and metrics."""

    counts: Mapping[str, int] = field(default_factory=dict)

    @classmethod
    def of(cls, concepts: Iterable[Concept]) -> KindCounts:
        counts: dict[str, int] = {}
        for concept in concepts:
            counts[concept.kind] = counts.get(concept.kind, 0) + 1
        return cls(counts)

    def as_dict(self) -> dict[str, int]:
        return dict(self.counts)
