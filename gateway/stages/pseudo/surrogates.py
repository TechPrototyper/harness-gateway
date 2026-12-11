"""Replacement values for the pseudonymiser (DESIGN.md (f), "State und Rückübersetzung", property 3).

Names (persons, organisations, places) get harmless, session-unique replacement names from curated
lists, so that grammar and flow of the text survive. Structured identifiers (IBAN, telephone number,
e-mail, number plate, file number, date, address, tax and insurance numbers) get format-preserving
values; an IBAN replacement always carries an invalid check digit and an e-mail replacement always
lives under a reserved example domain (RFC 2606), so that no replacement can name a real account or
mailbox.

Collision rule: a replacement must not occur in the original text (as a whole, and for names also
not as a single word, because the back-translation also resolves single name words). The caller
passes the words and the text of the request in a :class:`Forbidden` index and a ``taken`` predicate
for replacements that are already in use in the session. ``make`` retries until both accept a
candidate; the generators fall back to invented syllable names, so it always terminates.

Nothing here reads or writes state, and nothing logs.
"""

from __future__ import annotations

import random
import re
from collections.abc import Callable, Iterable
from dataclasses import dataclass, field
from typing import Final

from gateway.stages.pseudo.words import (
    ENDINGS,
    LEGAL_FORMS,
    PASSTHROUGH,
    WORD_RE,
    join_words,
    split_words,
)

# --------------------------------------------------------------------------- curated lists

FIRST_NAMES: Final[tuple[str, ...]] = (
    "Anselm", "Berta", "Carsten", "Dorothea", "Eberhard", "Frieda", "Gerlinde", "Hartmut", "Ingeborg",
    "Jochen", "Kordula", "Lothar", "Marlene", "Norbert", "Odilia", "Perdita", "Quirin", "Rosalinde",
    "Siegmund", "Theodora", "Ulrich", "Valeska", "Wendelin", "Xenia", "Yvonne", "Zenzi", "Adelheid",
    "Bernward", "Cordula", "Dietmar", "Elfriede", "Fridolin", "Gudrun", "Hannelore", "Isolde", "Joachim",
    "Konstanze", "Leopold", "Mechthild", "Notburga", "Oswald", "Philomena", "Raimund", "Sieglinde",
    "Tilman", "Ursula", "Volker", "Walburga", "Erwin", "Henriette", "Ignaz", "Johanna", "Kuno",
    "Lieselotte", "Meinhard", "Nikolaus", "Ottilie", "Reinhold", "Susanne", "Traugott", "Veronika",
    "Waltraud", "Alwin", "Brigitte", "Clemens", "Delia", "Egbert", "Felicitas", "Gottfried", "Helga",
    "Imke", "Jutta", "Kilian", "Luise", "Matthias", "Nele", "Otto", "Paula", "Rudolf", "Sabine",
)
LAST_NAMES: Final[tuple[str, ...]] = (
    "Ahrendt", "Bergmeier", "Clausnitzer", "Dörrenbach", "Eisenhut", "Fallmeier", "Grünewaldt",
    "Hagedorn", "Illner", "Jedamski", "Kornelius", "Lindgruber", "Mauracher", "Niedermoser", "Oberländer",
    "Pfaffinger", "Quandt", "Rosenbauer", "Sattelmayr", "Tannhäuser", "Uhlenbruch", "Vogelsanger",
    "Wegmann", "Ziegenhain", "Abendroth", "Brandsteiner", "Cremerius", "Dallmayer", "Eschenbach",
    "Feuerstein", "Gollwitzer", "Hohlbein", "Isenmann", "Jeschke", "Kaltenbrunner", "Leitgeb",
    "Mühlbauer", "Neuwirth", "Ostermeier", "Purschke", "Rübsamen", "Schwabenland", "Thalhammer",
    "Unterlechner", "Vollmerhaus", "Wittekind", "Zachmann", "Adelsberger", "Bachleitner", "Dornhöfer",
    "Ebertseder", "Falkensteiner", "Gantenbein", "Hartkopf", "Immenhauser", "Jungbluth", "Kreuzpointner",
    "Lohfeld", "Mittermeier", "Nordhaus", "Ohlendorf", "Pirkelbauer", "Reiterer", "Sonnleitner",
    "Trautmannsdorf", "Urbanek", "Wedekind", "Zollinger", "Altenkirch", "Burgstaller", "Dreyhaupt",
)
ORG_STEMS: Final[tuple[str, ...]] = (
    "Birkenfeld", "Kastanienhof", "Lindenau", "Wiesengrund", "Eichwald", "Rotbuche", "Silberquell",
    "Tannenberg", "Ahornweg", "Bernsteinwerk", "Fichtenau", "Granitwerk", "Haselnuss", "Lärchenhain",
    "Morgenstern", "Nordwind", "Ostwind", "Pappelallee", "Quellenhof", "Rosenhain", "Sonnenwerk",
    "Talblick", "Uferlicht", "Veilchental", "Weidenhof", "Zedernhaus", "Auenland", "Brunnenwerk",
    "Distelfeld", "Erlenbruch", "Farnkraut", "Gartenstadt", "Heidekamp", "Inselblick", "Jasminhof",
    "Kieselstein", "Lavendelhof", "Mohnfeld", "Nebelhorn", "Olivenhain", "Pfauenhof", "Quarzwerk",
    "Rehbock", "Schilfrohr", "Tulpenfeld", "Ulmenhof", "Vogelherd", "Wacholder", "Almrausch", "Bachstelze",
)
ORG_SECOND: Final[tuple[str, ...]] = (
    "Handel", "Logistik", "Werkzeugbau", "Metallverarbeitung", "Gebäudeservice", "Verlag", "Beratung",
    "Elektrotechnik", "Gartenbau", "Textil", "Maschinenbau", "Druckerei", "Spedition", "Immobilien",
    "Anlagenbau", "Verpackung", "Lebensmittel", "Medientechnik", "Bedachungen", "Sanitär",
)
PLACES: Final[tuple[str, ...]] = (
    "Auenbach", "Birkenau", "Burgstetten", "Dornfeld", "Eichenzell", "Fichtenberg", "Grünhain", "Haselbach",
    "Immenstadtel", "Jägerfeld", "Kirschenau", "Lindenfeld", "Marienthal", "Neuendorf-Au", "Obersulm-Ried",
    "Pappelsee", "Rosenthal-Süd", "Schönwalde", "Tannroda", "Uhlenhorst-Ost", "Wiesenfeld", "Zeilitzheim",
    "Altenhagen", "Bergtal", "Cronenfeld", "Dammersbach", "Eschenfurt", "Felsenau", "Gerolsberg", "Hohenroda",
    "Ilmenau-Land", "Kleinmoor", "Langenfeld-Nord", "Moosburg-Au", "Nordtal", "Ottersbach", "Quellental",
    "Rehburg-Süd", "Sandhagen", "Treuenfeld", "Unterlinden", "Vogtland-Ost", "Waldkirchen-Au", "Ahlfeld-Tal",
)
STREETS: Final[tuple[str, ...]] = (
    "Birkenallee", "Eichenweg", "Lindenstraße", "Ahornring", "Rosengasse", "Tannenplatz", "Weidenpfad",
    "Kastanienweg", "Buchenstraße", "Erlenallee", "Fliederweg", "Haselgasse", "Kiefernring", "Lärchenweg",
    "Mühlenpfad", "Nussbaumstraße", "Pappelweg", "Quellenstraße", "Ulmenallee", "Wiesenring", "Bachstraße",
    "Feldweg", "Gartenstraße", "Heideweg", "Kirschallee", "Mohnstraße", "Sonnenhang", "Talstraße",
)
_STREET_SUFFIX: Final = re.compile(r"(straße|str\.|strasse|weg|allee|platz|gasse|ring|pfad|damm|ufer|chaussee)$", re.IGNORECASE)
_SYLLABLES_A: Final = ("Bar", "Kel", "Mon", "Tal", "Ren", "Vol", "Hel", "Dor", "Fen", "Gar", "Lin", "Sor", "Wil", "Zan")
_SYLLABLES_B: Final = ("dorf", "wald", "berg", "stein", "heim", "feld", "hagen", "au", "bach", "tal", "ow", "ing")


# --------------------------------------------------------------------------- collision index


@dataclass(slots=True)
class Forbidden:
    """What a replacement must not collide with: words and text of the request (and of the table)."""

    words: set[str] = field(default_factory=set)
    #: words of five or more letters, for the "original word inside a replacement word" check
    long_words: set[str] = field(default_factory=set)
    text: str = ""
    _folded: str = ""

    def add_text(self, text: str) -> None:
        self.text += "\n" + text
        self._folded = ""
        self.add_words(WORD_RE.findall(text))

    def add_words(self, words: Iterable[str]) -> None:
        for w in words:
            for part in (w, *re.split(r"[-'’]", w)):  # "Oswald-Wulff" also forbids "Oswald"
                if part:
                    self.words.add(part.casefold())
                    if len(part) >= 5 and part.isalpha():
                        self.long_words.add(part.casefold())

    def hits(self, candidate: str, *, word_level: bool) -> bool:
        """True when the candidate occurs in the forbidden text, or (word_level) one of its words does."""
        if not self._folded:
            self._folded = self.text.casefold()
        if candidate.casefold() in self._folded:
            return True
        if word_level:
            for w in WORD_RE.findall(candidate):
                if w in PASSTHROUGH or w in LEGAL_FORMS:
                    continue
                for part in (w, *re.split(r"[-'’]", w)):
                    folded = part.casefold()
                    if not part:
                        continue
                    # the word itself, or an original word of some length inside it ("Vogel" inside "Vogelherd")
                    if folded in self.words or any(o in folded for o in self.long_words if o != folded):
                        return True
        return False


# --------------------------------------------------------------------------- generator


class SurrogateFactory:
    """Builds replacement values. Inject a seeded ``random.Random`` in tests."""

    def __init__(self, rng: random.Random | None = None) -> None:
        self.rng = rng or random.SystemRandom()

    # ----- public entry

    def make(
        self,
        type_: str,
        surface: str,
        *,
        forbidden: Forbidden,
        taken: Callable[[str], bool],
        soft_taken: Callable[[str], bool] | None = None,
        attempts: int = 400,
    ) -> str:
        """A replacement for ``surface`` that is free of collisions. Never returns ``surface`` itself.

        ``taken`` is a hard rule (replacement already in use). ``soft_taken`` is a preference that holds
        while the curated lists last (single name words stay unique within the session); after
        ``attempts`` tries the generator drops it and invents names, so the call always ends.
        """
        word_level = type_ in {"PERSON", "ORG", "ORT"}
        counter = 0
        while True:
            counter += 1
            candidate = self._candidate(type_, surface, fallback=counter > attempts, serial=counter)
            if (
                candidate
                and candidate != surface
                and candidate.casefold() != surface.casefold()
                and not taken(candidate)
                and not (soft_taken is not None and counter <= attempts and soft_taken(candidate))
                and not forbidden.hits(candidate, word_level=word_level)
            ):
                return candidate
            if counter > attempts * 4:  # unreachable in practice: the fallback invents new names; fail loudly, never loop forever
                raise RuntimeError("no collision-free replacement found")

    def _candidate(self, type_: str, surface: str, *, fallback: bool, serial: int) -> str:
        method = getattr(self, "_" + type_.lower(), None)
        if method is None:
            return self._sonst(surface, fallback=fallback, serial=serial)
        return method(surface, fallback=fallback, serial=serial)

    # ----- names

    def _invented(self, serial: int) -> str:
        return self.rng.choice(_SYLLABLES_A) + self.rng.choice(_SYLLABLES_B)  # uniqueness comes from the retries

    def _first(self, fallback: bool, serial: int) -> str:
        return self._invented(serial) if fallback else self.rng.choice(FIRST_NAMES)

    def _last(self, fallback: bool, serial: int) -> str:
        if fallback:
            return self._invented(serial) + self.rng.choice(("mann", "er", "ing"))
        return self.rng.choice(LAST_NAMES)

    def _person(self, surface: str, *, fallback: bool, serial: int) -> str:
        words, seps = split_words(surface)
        # words that are names (not honorifics or particles), in order; the last one is the surname
        name_idx = [i for i, w in enumerate(words) if w not in PASSTHROUGH and w[:1].isupper()]
        if not name_idx:
            return self._last(fallback, serial)
        out = list(words)
        # "Müller, Anna": the surname comes first when a comma follows the first name word
        surname_first = len(name_idx) >= 2 and "," in seps[name_idx[0] + 1]
        for pos, i in enumerate(name_idx):
            last = pos == (0 if surname_first else len(name_idx) - 1)
            out[i] = self._last(fallback, serial) if last else self._first(fallback, serial)
            if "-" in words[i] and not last:  # double first name keeps its shape
                out[i] = self._first(fallback, serial) + "-" + self._first(fallback, serial)
        return join_words(out, seps)

    def _org(self, surface: str, *, fallback: bool, serial: int) -> str:
        words, seps = split_words(surface)
        out = list(words)
        stems = 0
        for i, w in enumerate(words):
            if w in LEGAL_FORMS or w in PASSTHROUGH or not w[:1].isupper():
                continue
            pool = ORG_STEMS if stems == 0 else ORG_SECOND
            out[i] = (self._invented(serial) if fallback else self.rng.choice(pool))
            stems += 1
        if stems == 0:
            return surface + " Beispiel" if fallback else self.rng.choice(ORG_STEMS)
        return join_words(out, seps)

    def _ort(self, surface: str, *, fallback: bool, serial: int) -> str:
        words, seps = split_words(surface)
        if len(words) <= 1:
            return self._invented(serial) if fallback else self.rng.choice(PLACES)
        out = list(words)
        for i, w in enumerate(words):
            if w not in PASSTHROUGH and w[:1].isupper():
                out[i] = self._invented(serial) if fallback else self.rng.choice(PLACES).split("-")[0]
        return join_words(out, seps)

    # ----- structured values

    def _digit(self, first_nonzero: bool = False) -> str:
        return str(self.rng.randint(1 if first_nonzero else 0, 9))

    def _iban(self, surface: str, *, fallback: bool, serial: int) -> str:
        chars = [c for c in surface if not c.isspace()]
        country = "".join(chars[:2]).upper()
        bban = "".join(self._digit() if c.isdigit() else self.rng.choice("ABCDEFGHJKLMNPRSTUVWXYZ") if c.isalpha() else c for c in chars[4:])
        valid = int(_iban_check_digits(country, bban))
        wrong = f"{(valid + self.rng.randint(1, 96)) % 97 + 2:02d}"  # 02..98, never the valid pair
        if wrong == f"{valid:02d}":
            wrong = f"{valid % 97 + 2:02d}"
        compact = country + wrong + bban
        return _regroup(surface, compact)

    _DIGIT_WORDS: Final = ("null", "eins", "zwei", "drei", "vier", "fünf", "sechs", "sieben", "acht", "neun")

    def _spoken(self, surface: str) -> str | None:
        """A spoken number ("null zwei sechs ..."): every digit word becomes another digit word, the first one stays."""
        words, seps = split_words(surface)
        known = {w.casefold() for w in self._DIGIT_WORDS} | {"ein"}
        if not words or not all(w.casefold() in known for w in words):
            return None
        out = [words[0]] + [self.rng.choice(self._DIGIT_WORDS[1:]) if w.casefold() != "null" else self.rng.choice(self._DIGIT_WORDS) for w in words[1:]]
        return join_words(out, seps)

    def _telefon(self, surface: str, *, fallback: bool, serial: int) -> str:
        spoken = self._spoken(surface)
        if spoken is not None:
            return spoken
        digits = [i for i, c in enumerate(surface) if c.isdigit()]
        keep = 0
        stripped = surface.lstrip()
        if stripped.startswith("+"):
            keep = 2  # +49 style country code stays
        elif stripped.startswith("00"):
            keep = 4
        elif stripped.startswith("0"):
            keep = 1
        out = list(surface)
        for n, i in enumerate(digits):
            if n < keep:
                continue
            out[i] = self._digit(first_nonzero=(n == keep))
        return "".join(out)

    def _email(self, surface: str, *, fallback: bool, serial: int) -> str:
        local = f"{self.rng.choice(FIRST_NAMES)}.{self.rng.choice(LAST_NAMES)}".lower()
        for a, b in (("ä", "ae"), ("ö", "oe"), ("ü", "ue"), ("ß", "ss")):
            local = local.replace(a, b)
        domain = self.rng.choice(("example.org", "example.net", "example.com"))
        return f"{local}{self.rng.randint(1, 99)}@{domain}" if fallback or serial > 1 else f"{local}@{domain}"

    def _kennzeichen(self, surface: str, *, fallback: bool, serial: int) -> str:
        out = []
        seen_digit = False
        for c in surface:
            if c.isdigit():
                out.append(self._digit(first_nonzero=not seen_digit))
                seen_digit = True
            elif c.isalpha() and c.isupper() and not (seen_digit and c in "EH" and surface.endswith(c)):
                out.append(self.rng.choice("ABCDEFGHKLMNPRSTUVWXYZ"))
            else:
                out.append(c)
        return "".join(out)

    def _aktenzeichen(self, surface: str, *, fallback: bool, serial: int) -> str:
        out = []
        first = True
        for c in surface:
            if c.isdigit():
                out.append(self._digit(first_nonzero=first))
                first = False
            else:
                out.append(c)
                if not c.isalnum():
                    first = True
        return "".join(out)

    def _sonst(self, surface: str, *, fallback: bool, serial: int) -> str:
        out = []
        for c in surface:
            if c.isdigit():
                out.append(self._digit())
            elif c.isalpha() and c.isupper():
                out.append(self.rng.choice("ABCDEFGHKLMNPRSTUVWXYZ"))
            else:
                out.append(c)
        return "".join(out)

    _DATE_NUM: Final = re.compile(r"^(\d{1,2})(\.\s?)(\d{1,2})(\.\s?)(\d{2}|\d{4})$")
    _DATE_ISO: Final = re.compile(r"^(\d{4})-(\d{2})-(\d{2})$")
    _DATE_TEXT: Final = re.compile(r"^(\d{1,2})(\.\s?)([A-Za-zÄÖÜäöüß]{3,9}\.?)(\s?)(\d{2}|\d{4})$")
    _MONTHS: Final = ("Januar", "Februar", "März", "April", "Mai", "Juni", "Juli", "August", "September", "Oktober", "November", "Dezember")

    def _datum(self, surface: str, *, fallback: bool, serial: int) -> str:
        day = self.rng.randint(1, 28)
        month = self.rng.randint(1, 12)
        text = surface.strip()
        if m := self._DATE_NUM.match(text):
            year = m.group(5)
            year_out = self._shift_year(year)
            d = f"{day:02d}" if len(m.group(1)) == 2 else str(day)
            mo = f"{month:02d}" if len(m.group(3)) == 2 else str(month)
            return surface.replace(text, f"{d}{m.group(2)}{mo}{m.group(4)}{year_out}")
        if m := self._DATE_ISO.match(text):
            return surface.replace(text, f"{self._shift_year(m.group(1))}-{month:02d}-{day:02d}")
        if m := self._DATE_TEXT.match(text):
            name = self.rng.choice(self._MONTHS)
            raw = m.group(3)
            if raw.endswith("."):
                name = name[:3] + "."
            elif len(raw) <= 4:
                name = name[:3]
            return surface.replace(text, f"{day}{m.group(2)}{name}{m.group(4)}{self._shift_year(m.group(5))}")
        return self._sonst(surface, fallback=fallback, serial=serial)

    def _shift_year(self, year: str) -> str:
        n = int(year)
        shifted = n + self.rng.choice((-1, 1)) * self.rng.randint(1, 7)
        if len(year) == 2:
            return f"{shifted % 100:02d}"
        return str(shifted)

    def _adresse(self, surface: str, *, fallback: bool, serial: int) -> str:
        plz = re.search(r"\b(\d{5})\b", surface)
        street_m = re.match(r"\s*(?P<street>[^\d,]+?)\s*(?P<no>\d+\s*[a-zA-Z]?)?\s*(?:,\s*(?P<rest>.*))?$", surface)
        parts: list[str] = []
        if street_m and street_m.group("street") and (_STREET_SUFFIX.search(street_m.group("street").strip()) or street_m.group("no")):
            street = self._invented(serial) + "weg" if fallback else self.rng.choice(STREETS)
            number = f"{self.rng.randint(1, 140)}" + (self.rng.choice("abc") if street_m.group("no") and street_m.group("no").strip()[-1:].isalpha() else "")
            parts.append(f"{street} {number}" if street_m.group("no") else street)
        if plz:
            city = ""
            tail = surface[plz.end():].strip()
            if tail:
                city = self._invented(serial) if fallback else self.rng.choice(PLACES)
            new_plz = "".join(self._digit(first_nonzero=(i == 0)) for i in range(5))
            parts.append(f"{new_plz} {city}".strip())
        if not parts:
            return self._invented(serial) + "weg " + str(self.rng.randint(1, 99))
        return ", ".join(parts)


# --------------------------------------------------------------------------- helpers


def _iban_check_digits(country: str, bban: str) -> str:
    rearranged = bban + country + "00"
    numeric = "".join(str(int(c, 36)) for c in rearranged)
    try:
        return f"{98 - int(numeric) % 97:02d}"
    except ValueError:
        return "00"


def iban_is_valid(value: str) -> bool:
    compact = "".join(value.split()).upper()
    if len(compact) < 5 or not compact[:2].isalpha() or not compact[2:4].isdigit():
        return False
    rearranged = compact[4:] + compact[:4]
    try:
        return int("".join(str(int(c, 36)) for c in rearranged)) % 97 == 1
    except ValueError:
        return False


def _regroup(surface: str, compact: str) -> str:
    """Put ``compact`` into the grouping of ``surface`` (spaces at the same character positions)."""
    out: list[str] = []
    it = iter(compact)
    for c in surface:
        if c.isspace():
            out.append(c)
        else:
            out.append(next(it, ""))
    out.extend(it)
    return "".join(out)


__all__ = [
    "ENDINGS",
    "FIRST_NAMES",
    "LAST_NAMES",
    "Forbidden",
    "SurrogateFactory",
    "iban_is_valid",
]
