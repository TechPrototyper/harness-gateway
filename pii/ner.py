"""Name recognition backends for persons, organisations and places (DESIGN.md (f), layer 'NER').

Backends share one interface (``NerBackend.predict``). Two of them run without any model
file and are always available:

``RuleNer``     context rules (address forms, role words, legal forms, authority names,
                signatures, 'geb.') plus document-level propagation of found surnames
``LexiconNer``  gazetteers (built-in common names and cities, optional hashed name list)

Neural backends are thin wrappers that load a model from a **local directory** only
(``GlinerNer``, ``SpacyNer``, ``TransformersNer``). They set the offline switches of the
respective libraries, refuse anything that is not an existing directory (no model id, no
URL, no hub name) and fail with ``BackendUnavailable`` when the library or the directory is
missing. No code in this module opens a network connection.
"""

from __future__ import annotations

import hashlib
import os
import re
from collections.abc import Iterable
from pathlib import Path
from typing import Protocol

from pii import lexicon_de as lex
from pii.types import ORG, ORT, PERSON, Entity, resolve_overlaps


class BackendUnavailable(RuntimeError):
    """The backend cannot run here (library or local model directory missing)."""


class NerBackend(Protocol):
    name: str

    def predict(self, text: str) -> list[Entity]: ...


# --------------------------------------------------------------------------------------
# shared token helpers

_NAME_TOKEN = r"[A-ZÄÖÜ][a-zäöüß]+(?:-[A-ZÄÖÜ][a-zäöüß]+)*"
_NAME_TOKEN_RE = re.compile(rf"^{_NAME_TOKEN}$")
_PARTICLES = frozenset({"von", "van", "de", "der", "den", "zu", "zur", "vom", "ter", "ten", "du", "la", "le", "di", "da", "und"})
_REAL_PARTICLES = frozenset({"von", "van", "de", "zu", "vom", "ter", "ten", "du", "la", "le", "di", "da"})
_TITLE_TOKENS = frozenset({
    "dr.", "prof.", "dipl.-ing.", "dipl.-kfm.", "dipl.-jur.", "mag.", "ing.", "ra", "stb", "wp",
    "rechtsanwalt", "rechtsanwältin", "staatsanwalt", "staatsanwältin", "richter", "richterin", "notar", "notarin",
    "steuerberater", "steuerberaterin", "doktor", "professor", "professorin", "kollege", "kollegin",
})
_STOP_FOLLOW = frozenset(w.lower() for w in lex.FUNCTION_WORDS) | frozenset(
    w.lower() for w in (
        "Partei", "Parteien", "Seite", "Seiten", "Vertreter", "Vertretung", "Anwalt", "Anwälte", "Mandat", "Mandate",
        "Telefon", "Mobil", "Fax", "Adresse", "Anschrift", "Straße", "Betreff", "Betrifft", "Datum", "Name", "Vorname",
        "Nachname", "Unterschrift", "Gruß", "Grüße", "Grüßen", "Freundliche", "Freundlichen", "Zeichen", "Aktenzeichen",
        "Verfahren", "Sache", "Sachen", "Anlage", "Anlagen", "Schreiben", "Mail", "Nachricht", "Antwort", "Frage",
        "Termin", "Rechnung", "Vertrag", "Kündigung", "Klage", "Antrag", "Beschluss", "Urteil", "Bescheid", "Widerspruch",
        "Zahlung", "Betrag", "Konto", "Wohnung", "Haus", "Auto", "Fahrzeug", "Unfall", "Schaden", "Gutachten",
        "Anschrift", "Geburtsdatum", "Geburtstag", "Kennzeichen", "Beteiligte", "Gläubiger", "Schuldner", "Verfahren",
        "Übersicht", "Mandantenliste", "Kontaktliste", "Zeile", "Spalte", "Summe", "Stand", "Ort", "Land",
    )
)
_ROLE_LOWER = frozenset(w.lower() for w in lex.ROLE_WORDS)
_SENTENCE_END = re.compile(r"[.!?:]\s*$")
_DET_BEFORE = frozenset({"der", "die", "das", "ein", "eine", "dem", "den", "des", "zum", "zur", "vom", "im", "am", "als"})


def _is_name_token(tok: str) -> bool:
    return bool(_NAME_TOKEN_RE.match(tok)) and tok.lower() not in _STOP_FOLLOW and tok.lower() not in _ROLE_LOWER


_TOKEN_SCAN = re.compile(r"[^\s,;()\[\]{}<>|\"„“”]+")


def _tokens(text: str) -> list[tuple[int, int, str]]:
    return [(m.start(), m.end(), m.group()) for m in _TOKEN_SCAN.finditer(text)]


class _Shifted:
    """A regex match whose offsets are shifted by the start of the text window it was found in."""

    def __init__(self, match: re.Match[str], base: int) -> None:
        self._m = match
        self._base = base

    def group(self, n: int = 0) -> str:
        return self._m.group(n)

    def start(self, n: int = 0) -> int:
        return self._m.start(n) + self._base


def _strip_trailing_punct(tok: str, start: int) -> tuple[str, int]:
    stripped = tok.rstrip(".:!?")
    # keep abbreviations such as 'Dr.' intact, they are not names anyway
    return stripped, start + len(stripped)


# --------------------------------------------------------------------------------------
# hashed name list


def hash_name(name: str, salt: str = "") -> str:
    return hashlib.sha256((salt + name.strip().casefold()).encode("utf-8")).hexdigest()


class NameList:
    """Known names, either plain (built-in lists) or hashed (from the DMS export)."""

    def __init__(
        self,
        first_names: Iterable[str] = lex.FIRST_NAMES,
        surnames: Iterable[str] = lex.SURNAMES,
        cities: Iterable[str] = lex.CITIES,
        hashed: Iterable[str] = (),
        salt: str = "",
    ) -> None:
        self.first_names = frozenset(first_names)
        self.surnames = frozenset(surnames)
        self.cities = frozenset(cities)
        self.hashed = frozenset(h.strip().lower() for h in hashed if h.strip())
        self.salt = salt

    @classmethod
    def from_hash_file(cls, path: str | os.PathLike[str], salt: str = "") -> "NameList":
        """One sha256 hex digest per line (casefolded name, optional salt). Plain names never touch the disk."""
        lines = Path(path).read_text(encoding="utf-8").splitlines()
        return cls(hashed=[line for line in lines if line and not line.startswith("#")], salt=salt)

    def is_known_hashed(self, token: str) -> bool:
        return bool(self.hashed) and hash_name(token, self.salt) in self.hashed


# --------------------------------------------------------------------------------------
# rule-based NER

_ADDRESS_TRIGGER = re.compile(
    r"(?<![\w.])(?:Herrn|Herr|Frau|Fräulein|Eheleute|Eheleuten|Familie|Fam\.)(?=[ \u00a0])"
)
_ROLE_TRIGGER = re.compile(
    r"(?<![\w.-])(?:" + "|".join(sorted((re.escape(w) for w in lex.PERSON_TRIGGER_TITLES), key=len, reverse=True)) + r")(?=[ \u00a0])"
)
_GREETING = re.compile(r"(?<![\w])(?:Liebe[r]?|Hallo|Hi|Moin|Servus|Guten Tag|Guten Morgen|Guten Abend|Grüß Gott)[ ,]+(?=[A-ZÄÖÜ])")
_SIGNATURE = re.compile(
    r"(?:Mit freundlichen Grüßen|Mit besten Grüßen|Mit kollegialen Grüßen|Freundliche Grüße|Viele Grüße|Beste Grüße|Herzliche Grüße|Liebe Grüße|Schöne Grüße|Hochachtungsvoll|Gruß|gez\.|i\. ?A\.|i\. ?V\.)"
    r"[ ,.!]*\n+[ \t]*"
)
_LABEL = re.compile(
    r"(?<![\w])(?:Name|Vorname|Nachname|Ansprechpartner(?:in)?|Absender(?:in)?|Empfänger(?:in)?|Mandant(?:in)?|Kläger(?:in)?|"
    r"Beklagte[rn]?|Zeuge|Zeugin|Verfasser(?:in)?|Bearbeiter(?:in)?|Sachbearbeiter(?:in)?|Patient(?:in)?|Versicherungsnehmer(?:in)?|"
    r"Kontoinhaber(?:in)?|Halter(?:in)?|Eigentümer(?:in)?|Mieter(?:in)?|Vermieter(?:in)?|Schuldner(?:in)?|Gläubiger(?:in)?|"
    r"Antragsteller(?:in)?|Antragsgegner(?:in)?|Unterzeichner(?:in)?|Geschädigte[rn]?|Unfallgegner(?:in)?|Arbeitnehmer(?:in)?|Arbeitgeber(?:in)?|Rechtsanwalt|Rechtsanwältin|"
    r"Käufer(?:in)?|Verkäufer(?:in)?|Auftraggeber(?:in)?|Auftragnehmer(?:in)?|Kunde|Kundin|Betroffene[rn]?|Beschuldigte[rn]?|Angeklagte[rn]?|Bevollmächtigte[rn]?)"
    r"[ \t]*[:|\t][ \t]*"
)
_GEB = re.compile(
    r"[ \u00a0]*,?[ \u00a0]*(?:geb\.|geborene?|\(geb\.|wohnhaft|wohnend|wohnt|ansässig|zuletzt wohnhaft|ledig|verheiratet|"
    r"Staatsangehörigkeit|von Beruf|Geburtsname)"
)
_REPRESENTED = re.compile(
    r"(?<![\w])(?:gesetzlich |rechtlich )?(?:vertreten|handelnd|vertreten und handelnd) durch(?: den| die| seinen| ihren)?[ \u00a0]+"
)
_LEGAL_RE = re.compile(
    r"(?<![\w])(" + "|".join(re.escape(f) for f in sorted(lex.LEGAL_FORMS, key=len, reverse=True)) + r")(?![\w])"
)
_PUBLIC_RE = re.compile(
    r"(?<![\w])(" + "|".join(re.escape(f) for f in sorted(lex.PUBLIC_BODIES, key=len, reverse=True)) + r")(?![\w])"
)
_ORG_PREFIX_RE = re.compile(r"(?<![\w])(?:" + "|".join(re.escape(f) for f in lex.ORG_PREFIX_WORDS) + r")(?=[ \u00a0])")
_ORT_CONTEXT = re.compile(
    r"(?:wohnhaft|wohnt|wohnen|ansässig|Sitz|Wohnsitz|Geburtsort|geboren|zieht|zog|umgezogen|übersiedeln|Filiale|Standort|Niederlassung|Werk|Büro|"
    r"fährt|fahre|fuhr|reist|reiste|ziehe|Anreise|Treffen|Termin)\b[^.\n]{0,40}?\b(?:in|nach|bei|aus|von|bis)[ \u00a0]+(?=[A-ZÄÖÜ])"
)
_CITY_PHRASE = re.compile(rf"{_NAME_TOKEN}(?:[ ](?:am|an der|im|ob der)[ ]{_NAME_TOKEN})?")
_BAD_ORT = frozenset(w.lower() for w in (
    "Deutschland", "Europa", "Bayern", "Betracht", "Ordnung", "Folge", "Frage", "Anbetracht", "Vertretung", "Absprache",
)) | _STOP_FOLLOW


class RuleNer:
    """Context rules. Scores: 0.85 strong trigger, 0.75 weak trigger, 0.6 propagated mention."""

    name = "rules"

    def __init__(self, names: NameList | None = None, propagate: bool = True) -> None:
        self.names = names or NameList()
        self.propagate = propagate

    # -- persons ----------------------------------------------------------------------

    def _consume_name(self, text: str, pos: int, *, first_must_be_new_word: bool = True) -> tuple[int, int] | None:
        """Read a person name starting at ``pos`` (after a trigger). Returns the span or None."""
        n = len(text)
        i = pos
        # skip separators and titles
        while True:
            while i < n and text[i] in " \u00a0":
                i += 1
            m = re.match(r"[^\s,;:()]+", text[i:])
            if not m:
                return None
            tok = m.group()
            if tok.lower() in _TITLE_TOKENS or tok.lower().rstrip(".") in _TITLE_TOKENS or tok.lower() in _ROLE_LOWER:
                i += len(tok)
                continue
            break
        start = i
        end = i
        lead: int | None = None
        count = 0
        prev_first = False
        while count < 3:
            j = end
            while j < n and text[j] in " \u00a0":
                j += 1
            if count > 0 and j == end:
                break
            m = re.match(r"[^\s,;:()]+", text[j:])
            if not m:
                break
            raw = m.group()
            tok = raw.rstrip(".!?")
            lowered = tok.lower()
            if count > 0 and lowered in _REAL_PARTICLES:
                # particle only if followed by a name token
                k = j + len(tok)
                while k < n and text[k] in " \u00a0":
                    k += 1
                m2 = re.match(r"[^\s,;:()]+", text[k:])
                if m2 and _is_name_token(m2.group().rstrip(".!?")):
                    end = j + len(tok)
                    if count == 0:
                        start = j
                    continue
                break
            if count == 0 and lowered in _REAL_PARTICLES:
                # 'von Hohenstein' directly after the trigger
                k = j + len(tok)
                while k < n and text[k] in " \u00a0":
                    k += 1
                m2 = re.match(r"[^\s,;:()]+", text[k:])
                if m2 and _is_name_token(m2.group().rstrip(".!?")):
                    lead = j if lead is None else lead
                    end = j + len(tok)
                    continue
                break
            if re.fullmatch(r"[A-ZÄÖÜ]\.", raw) and count == 0:
                # initial before the surname: 'M. Oelkers'
                k = j + 2
                while k < n and text[k] in " \u00a0":
                    k += 1
                m2 = re.match(r"[^\s,;:()]+", text[k:])
                if m2 and _is_name_token(m2.group().rstrip(".!?")):
                    start = j
                    end = j + 2
                    count += 1
                    continue
                break
            if not _is_name_token(tok):
                break
            if count == 0:
                start = lead if lead is not None else j
            if count > 0 and not prev_first and self._looks_like_new_clause(text, end, j):
                break
            end = j + len(tok)
            prev_first = tok in self.names.first_names
            count += 1
            if raw != tok:  # sentence punctuation after the token ends the name
                break
        if count == 0 or end <= start:
            return None
        return start, end

    @staticmethod
    def _looks_like_new_clause(text: str, prev_end: int, next_start: int) -> bool:
        return "\n" in text[prev_end:next_start]

    def _persons(self, text: str) -> list[Entity]:
        out: list[Entity] = []

        def add(span: tuple[int, int] | None, score: float, src: str) -> None:
            if span:
                out.append(Entity(span[0], span[1], PERSON, score, src))

        for m in _ADDRESS_TRIGGER.finditer(text):
            add(self._consume_name(text, m.end()), 0.85, "rules.address_form")
        for m in _ROLE_TRIGGER.finditer(text):
            if m.group().lower() in {"herr", "herrn", "frau", "fräulein"}:
                continue
            add(self._consume_name(text, m.end()), 0.75, "rules.role")
        for m in _GREETING.finditer(text):
            add(self._consume_name(text, m.end()), 0.7, "rules.greeting")
        for m in _SIGNATURE.finditer(text):
            span = self._consume_name(text, m.end())
            if span and "\n" not in text[m.end():span[1]]:
                add(span, 0.8, "rules.signature")
        for m in _LABEL.finditer(text):
            span = self._consume_name(text, m.end())
            if span:
                add(span, 0.7, "rules.label")
        for m in _GEB.finditer(text):
            span = self._name_before(text, m.start())
            add(span, 0.8, "rules.geb")
        for m in _REPRESENTED.finditer(text):
            add(self._consume_name(text, m.end()), 0.8, "rules.represented_by")
        # 'Firstname Lastname' with a known first name, and 'Lastname, Firstname'
        toks = _tokens(text)
        for idx, (s, e, raw) in enumerate(toks):
            tok, e = _strip_trailing_punct(raw, s)
            if tok in self.names.first_names and idx + 1 < len(toks):
                s2, e2, raw2 = toks[idx + 1]
                tok2, e2 = _strip_trailing_punct(raw2, s2)
                gap = text[e:s2]
                if gap.strip(" \u00a0") == "" and _is_name_token(tok2) and tok2 not in self.names.cities:
                    add((s, e2), 0.8, "rules.first_last")
                    continue
                if tok2.lower() in _REAL_PARTICLES and idx + 2 < len(toks):
                    s3, e3, raw3 = toks[idx + 2]
                    tok3, e3 = _strip_trailing_punct(raw3, s3)
                    if _is_name_token(tok3) and text[e:s2].strip(" \u00a0") == "" and text[e2:s3].strip(" \u00a0") == "":
                        add((s, e3), 0.8, "rules.first_particle_last")
            if _is_name_token(tok) and idx + 1 < len(toks) and text[e:e + 1] == ",":
                s2, e2, raw2 = toks[idx + 1]
                tok2, e2 = _strip_trailing_punct(raw2, s2)
                if text[e:s2].strip(", \u00a0") == "" and tok2 in self.names.first_names:
                    add((s, e2), 0.75, "rules.last_comma_first")
        return out

    def _name_before(self, text: str, pos: int) -> tuple[int, int] | None:
        """Up to three name tokens directly before ``pos`` (used for 'Name, geb. ...')."""
        window_start = max(0, pos - 160)
        toks = [(s + window_start, e + window_start, raw) for s, e, raw in _tokens(text[window_start:pos])]
        picked: list[tuple[int, int]] = []
        for s, e, raw in reversed(toks):
            tok = raw.rstrip(".!?:")
            if _is_name_token(tok) or (picked and tok.lower() in _REAL_PARTICLES):
                picked.append((s, s + len(tok)))
                if len(picked) == 3:
                    break
            else:
                break
        while picked and text[picked[-1][0]:picked[-1][1]].lower() in _REAL_PARTICLES:
            picked.pop()
        if not picked:
            return None
        picked.reverse()
        return picked[0][0], picked[-1][1]

    # -- organisations ----------------------------------------------------------------

    def _orgs(self, text: str) -> list[Entity]:
        out: list[Entity] = []
        for m in _LEGAL_RE.finditer(text):
            legal_start = m.start()
            if text[legal_start - 1:legal_start] == "-":  # 'Musterstadt Verwaltungs-AG': glued compound
                glue_base = max(0, legal_start - 80)
                glue = re.search(r"[^\s]+-$", text[glue_base:legal_start])
                legal_start = glue.start() + glue_base if glue else legal_start
            start = self._org_start(text, legal_start)
            if start is None and legal_start != m.start():
                start = legal_start
            if start is None:
                continue
            out.append(Entity(start, m.end(), ORG, 0.85, "rules.legal_form"))
        for m in _PUBLIC_RE.finditer(text):
            body = m.group(1)
            end = m.end()
            if body not in lex.PUBLIC_BODIES_STANDALONE:
                tail = re.compile(rf"[ \u00a0]+(?:(?:am|an der|im|in|für|bei)[ \u00a0]+)?({_NAME_TOKEN})(?:[ \u00a0]+(?:am|an der|im|ob der)[ \u00a0]+({_NAME_TOKEN}))?").match(text, end)
                if not tail or tail.group(1).lower() in _STOP_FOLLOW:
                    continue  # 'das Finanzamt' without a name is a generic mention, no entity
                end = tail.end()
            out.append(Entity(m.start(), end, ORG, 0.85, "rules.public_body"))
        for m in _ORG_PREFIX_RE.finditer(text):
            span = self._consume_org_name(text, m.start(), m.end())
            if span:
                out.append(Entity(span[0], span[1], ORG, 0.75, "rules.org_prefix"))
        for m in re.finditer(r"(?<![\w.])(?:Firma|Fa\.)[ \u00a0]+", text):
            span = self._consume_org_name(text, m.end(), m.end())
            if span:
                out.append(Entity(span[0], span[1], ORG, 0.75, "rules.firma"))
        return out

    def _org_start(self, text: str, legal_start: int) -> int | None:
        """Walk back over capitalised tokens, '&' and 'und' to the start of the company name."""
        pos = legal_start
        start = None
        taken = 0
        while taken < 6:
            base = max(0, pos - 80)
            m = re.search(r"([^\s]+)([ \u00a0]+)$", text[base:pos])
            if not m:
                break
            m = _Shifted(m, base)
            tok = m.group(1)
            if tok in {"&", "+"} or tok.lower() in {"und", "u."}:
                # connector only when a name token precedes it too
                prev = re.search(r"([^\s]+)[ \u00a0]+$", text[max(0, m.start(1) - 80): m.start(1)])
                if prev and (_NAME_TOKEN_RE.match(prev.group(1).strip(",")) or prev.group(1).isupper()):
                    pos = m.start(1)
                    taken += 1
                    continue
                break
            clean = tok.strip("„“\"'()")
            if clean.lower() in lex.FUNCTION_WORDS or clean.lower() in _ROLE_LOWER or clean.lower() in {"firma", "fa."}:
                break
            if not clean or not (clean[0].isupper() or clean[0].isdigit()) or clean.endswith((":", ";", "!", "?")):
                break
            if tok.endswith(",") or (tok.endswith(".") and len(clean) > 4 and not clean.isupper()):
                break
            start = m.start(1)
            pos = start
            taken += 1
        return start

    def _consume_org_name(self, text: str, word_start: int, pos: int) -> tuple[int, int] | None:
        """Name after an org prefix word such as 'Autohaus' (the prefix word is part of the span for non-'Firma')."""
        n = len(text)
        i = pos
        while i < n and text[i] in " \u00a0":
            i += 1
        end = i
        count = 0
        while count < 4:
            m = re.match(r"[^\s,;:()]+", text[end:])
            if not m:
                break
            tok = m.group().rstrip(".!?")
            if tok in {"&", "und"} and count > 0:
                nxt = re.match(r"[ \u00a0]+([A-ZÄÖÜ][^\s,;:()]*)", text[end + len(tok):])
                if nxt:
                    end = end + len(tok) + nxt.end()
                    count += 1
                    continue
                break
            if not (tok[:1].isupper()) or tok.lower() in _STOP_FOLLOW or tok.lower() in _ROLE_LOWER:
                break
            end += len(tok)
            count += 1
            if m.group() != tok:
                break
            gap = re.match(r"[ \u00a0]+", text[end:])
            if not gap:
                break
            end += gap.end()
            # undo trailing gap when the loop stops
            nxt = re.match(r"[^\s,;:()]+", text[end:])
            if not nxt or not nxt.group()[:1].isupper() and nxt.group() not in {"&", "und"}:
                end -= gap.end()
                break
        if count == 0:
            return None
        start = word_start if text[word_start:i].strip() and not text[word_start:word_start + 5].lower().startswith(("firma", "fa.")) else i
        return start, end

    # -- places -----------------------------------------------------------------------

    def _places(self, text: str) -> list[Entity]:
        out: list[Entity] = []
        for m in _ORT_CONTEXT.finditer(text):
            c = _CITY_PHRASE.match(text, m.end())
            if c and c.group().split()[0].lower() not in _BAD_ORT:
                word = c.group()
                out.append(Entity(c.start(), c.end(), ORT, 0.7, "rules.place_context"))
        return out

    # -- propagation ------------------------------------------------------------------

    def _propagate(self, text: str, found: list[Entity]) -> list[Entity]:
        """Later bare mentions of a found name count as persons too ('Frau Meier ... Meier sagte').

        A propagated surname swallows one directly preceding capitalised name token ('Wiebke Ohlendorf'),
        a propagated first name swallows one directly following capitalised token.
        """
        surnames: set[str] = set()
        firsts: set[str] = set()
        for ent in found:
            if ent.type != PERSON:
                continue
            toks = [t for t in text[ent.start:ent.end].split() if _is_name_token(t.split("-")[0])]
            if not toks:
                continue
            if len(toks) > 1:
                firsts.add(toks[0])
            for t in toks[1:] if len(toks) > 1 else toks:
                if len(t) >= 4:
                    surnames.add(t)
        extra: list[Entity] = []
        if not surnames and not firsts:
            return extra
        words = sorted(surnames | firsts, key=len, reverse=True)
        pat = re.compile(r"(?<![\w-])(" + "|".join(re.escape(w) for w in words) + r")(s?)(?![\w-])")
        covered = [(e.start, e.end) for e in found if e.type == PERSON]
        for m in pat.finditer(text):
            if any(a <= m.start() and m.end() <= b for a, b in covered):
                continue
            word = m.group(1)
            start, end = m.start(), m.end()
            if word in surnames:
                prev_base = max(0, start - 60)
                prev = re.search(r"(" + _NAME_TOKEN + r")[ \u00a0]$", text[prev_base:start])
                if prev and _is_name_token(prev.group(1)) and prev.group(1).lower() not in _DET_BEFORE:
                    start = prev.start(1) + prev_base
            elif word in firsts:
                nxt = re.match(r"[ \u00a0](" + _NAME_TOKEN + r")", text[end:])
                if nxt and _is_name_token(nxt.group(1)):
                    end += nxt.end()
            extra.append(Entity(start, end, PERSON, 0.6, "rules.propagated"))
        return extra

    def predict(self, text: str) -> list[Entity]:
        found = self._persons(text) + self._orgs(text) + self._places(text)
        if self.propagate:
            found += self._propagate(text, found)
        return resolve_overlaps(found)


# --------------------------------------------------------------------------------------
# lexicon NER



class LexiconNer:
    """Gazetteer lookups. No context rules except one: a capitalised noun after a determiner is no surname."""

    name = "lexicon"

    def __init__(self, names: NameList | None = None) -> None:
        self.names = names or NameList()

    def predict(self, text: str) -> list[Entity]:
        out: list[Entity] = []
        toks = _tokens(text)
        previous_word = ""
        skip_until = -1
        for idx, (s, e, raw) in enumerate(toks):
            tok, e = _strip_trailing_punct(raw, s)
            lowered_prev = previous_word
            previous_word = tok.lower()
            if s < skip_until or not tok:
                continue
            if not _NAME_TOKEN_RE.match(tok):
                if tok.lower() in _REAL_PARTICLES:
                    continue
                continue
            base = tok.split("-")[0]
            if self.names.is_known_hashed(tok) or self.names.is_known_hashed(base):
                out.append(Entity(s, e, PERSON, 0.9, "lexicon.hashed"))
                continue
            if tok in self.names.first_names:
                if idx + 1 < len(toks):
                    s2, e2, raw2 = toks[idx + 1]
                    tok2, e2 = _strip_trailing_punct(raw2, s2)
                    if text[e:s2].strip(" \u00a0") == "" and _NAME_TOKEN_RE.match(tok2) and tok2.lower() not in _STOP_FOLLOW:
                        out.append(Entity(s, e2, PERSON, 0.8, "lexicon.first_last"))
                        skip_until = e2
                        continue
                out.append(Entity(s, e, PERSON, 0.55, "lexicon.first"))
                continue
            if tok in self.names.surnames or base in self.names.surnames or (tok.endswith("s") and tok[:-1] in self.names.surnames):
                if lowered_prev in _DET_BEFORE:
                    continue
                out.append(Entity(s, e, PERSON, 0.55, "lexicon.surname"))
                continue
            if tok in self.names.cities:
                out.append(Entity(s, e, ORT, 0.65, "lexicon.city"))
        return out


# --------------------------------------------------------------------------------------
# neural backends (local model directories only)

_OFFLINE_ENV = {"HF_HUB_OFFLINE": "1", "TRANSFORMERS_OFFLINE": "1", "HF_DATASETS_OFFLINE": "1"}

_LABEL_MAP = {
    "per": PERSON, "person": PERSON, "pers": PERSON, "name": PERSON,
    "org": ORG, "organization": ORG, "organisation": ORG, "company": ORG, "corporation": ORG,
    "loc": ORT, "location": ORT, "gpe": ORT, "place": ORT, "city": ORT, "ort": ORT,
}


def require_local_dir(path: str | os.PathLike[str] | None, what: str) -> Path:
    """Model locations must be existing local directories. Hub ids and URLs are refused."""
    if not path:
        raise BackendUnavailable(f"{what}: no local model directory configured")
    text = os.fspath(path)
    if "://" in text:
        raise BackendUnavailable(f"{what}: URLs are not allowed, only local directories")
    p = Path(text).expanduser()
    if not p.is_absolute() or not p.is_dir():
        raise BackendUnavailable(f"{what}: {text!r} is not an existing absolute local directory")
    for key, value in _OFFLINE_ENV.items():
        os.environ[key] = value
    return p


def _map_label(label: str) -> str | None:
    key = label.lower().removeprefix("b-").removeprefix("i-")
    return _LABEL_MAP.get(key)


class GlinerNer:
    """GLiNER-class zero-shot NER, loaded from a local directory (optional dependency ``gliner``)."""

    name = "gliner"
    LABELS = ("person", "organization", "location")

    def __init__(self, model_dir: str | os.PathLike[str] | None, threshold: float = 0.5, labels: Iterable[str] | None = None) -> None:
        path = require_local_dir(model_dir, "gliner")
        try:
            from gliner import GLiNER  # type: ignore[import-not-found]
        except ImportError as exc:
            raise BackendUnavailable("gliner is not installed") from exc
        self._model = GLiNER.from_pretrained(str(path), local_files_only=True)
        self._threshold = threshold
        self._labels = list(labels or self.LABELS)

    def predict(self, text: str) -> list[Entity]:
        out: list[Entity] = []
        # GLiNER has a word window; analyse in overlapping slices of about 1500 characters
        for offset, chunk in _slices(text, 1500, 200):
            for item in self._model.predict_entities(chunk, self._labels, threshold=self._threshold):
                etype = _map_label(item["label"])
                if etype:
                    out.append(Entity(offset + item["start"], offset + item["end"], etype, float(item["score"]), self.name))
        return out


class SpacyNer:
    """spaCy pipeline loaded from a local directory (optional dependency ``spacy``)."""

    name = "spacy"

    def __init__(self, model_dir: str | os.PathLike[str] | None) -> None:
        path = require_local_dir(model_dir, "spacy")
        try:
            import spacy  # type: ignore[import-not-found]
        except ImportError as exc:
            raise BackendUnavailable("spacy is not installed") from exc
        self._nlp = spacy.load(str(path))
        self._nlp.max_length = max(self._nlp.max_length, 2_000_000)

    def predict(self, text: str) -> list[Entity]:
        out: list[Entity] = []
        for ent in self._nlp(text).ents:
            etype = _map_label(ent.label_)
            if etype and ent.end_char > ent.start_char:
                out.append(Entity(ent.start_char, ent.end_char, etype, 0.8, self.name))
        return out


class TransformersNer:
    """Token classification model (for example a German NER fine-tune) from a local directory."""

    name = "transformers"

    def __init__(self, model_dir: str | os.PathLike[str] | None) -> None:
        path = require_local_dir(model_dir, "transformers")
        try:
            from transformers import pipeline  # type: ignore[import-not-found]
        except ImportError as exc:
            raise BackendUnavailable("transformers is not installed") from exc
        self._pipe = pipeline("token-classification", model=str(path), tokenizer=str(path), aggregation_strategy="simple")

    def predict(self, text: str) -> list[Entity]:
        out: list[Entity] = []
        for offset, chunk in _slices(text, 1500, 200):
            for item in self._pipe(chunk):
                etype = _map_label(item.get("entity_group") or item.get("entity", ""))
                if etype:
                    out.append(Entity(offset + item["start"], offset + item["end"], etype, float(item["score"]), self.name))
        return out


def _slices(text: str, size: int, overlap: int) -> Iterable[tuple[int, str]]:
    if len(text) <= size:
        yield 0, text
        return
    step = size - overlap
    for start in range(0, len(text), step):
        yield start, text[start:start + size]
        if start + size >= len(text):
            break


def load_backend(kind: str, model_dir: str | os.PathLike[str] | None = None, names: NameList | None = None) -> NerBackend:
    """Factory used by the service configuration. ``kind``: rules, lexicon, gliner, spacy, transformers."""
    kind = kind.strip().lower()
    if kind == "rules":
        return RuleNer(names)
    if kind == "lexicon":
        return LexiconNer(names)
    if kind == "gliner":
        return GlinerNer(model_dir)
    if kind == "spacy":
        return SpacyNer(model_dir)
    if kind == "transformers":
        return TransformersNer(model_dir)
    raise BackendUnavailable(f"unknown NER backend {kind!r}")
