"""Pattern recognizers with check digits for German texts (DESIGN.md (f), layer 'Muster mit Prüfziffer').

The recognizers are deliberately framework-free (plain ``re`` plus small validators). They
mirror the Presidio concepts (entity type, score, context words) so that
``pii.presidio_adapter`` can register them in a Presidio registry without changes.

Structured identifiers are only reported when their check digit or format rule holds, or
when a context word backs a looser format. Scores:

* 0.95+  check digit valid and the format is unambiguous (IBAN, e-mail)
* 0.80   format plus context word
* 0.60   format alone, plausible but ambiguous
"""

from __future__ import annotations

import calendar
import re
from collections.abc import Callable, Iterable
from dataclasses import dataclass

from pii.types import (
    ADRESSE,
    AKTENZEICHEN,
    DATUM,
    EMAIL,
    IBAN,
    KENNZEICHEN,
    SONST,
    SUB_GEBURTSDATUM,
    SUB_STEUER_ID,
    SUB_STEUERNR,
    SUB_SVNR,
    TELEFON,
    Entity,
    resolve_overlaps,
)

# --------------------------------------------------------------------------------------
# validators


_IBAN_LENGTHS = {
    "DE": 22, "AT": 20, "CH": 21, "LI": 21, "FR": 27, "NL": 18, "LU": 20, "BE": 16,
    "IT": 27, "ES": 24, "PL": 28, "GB": 22, "DK": 18, "SE": 24, "CZ": 24, "PT": 25,
}


def iban_valid(compact: str) -> bool:
    """ISO 13616: country length (where known) and mod-97 check."""
    compact = compact.upper()
    if not re.fullmatch(r"[A-Z]{2}\d{2}[A-Z0-9]{11,30}", compact):
        return False
    expected = _IBAN_LENGTHS.get(compact[:2])
    if expected is not None and len(compact) != expected:
        return False
    rearranged = compact[4:] + compact[:4]
    number = "".join(str(int(ch, 36)) for ch in rearranged)
    return int(number) % 97 == 1


def steuer_id_valid(digits: str) -> bool:
    """Steuerliche Identifikationsnummer: 11 digits, ISO 7064 mod 11,10, digit frequency rule."""
    if not re.fullmatch(r"[1-9]\d{10}", digits):
        return False
    body = digits[:10]
    counts = [body.count(str(d)) for d in range(10)]
    # exactly one digit occurs two or three times, no digit more often, so 9 or 8 distinct digits
    if max(counts) > 3 or sum(1 for c in counts if c >= 2) != 1:
        return False
    product = 10
    for ch in body:
        total = (int(ch) + product) % 10
        if total == 0:
            total = 10
        product = (2 * total) % 11
    check = 11 - product
    if check == 10:
        check = 0
    return check == int(digits[10])


_SVNR_WEIGHTS = (2, 1, 2, 5, 7, 1, 2, 1, 2, 1, 2, 1)


def svnr_valid(compact: str) -> bool:
    """Rentenversicherungsnummer: AABBBBBBCDDP, letter replaced by its alphabet position."""
    compact = compact.upper()
    if not re.fullmatch(r"\d{8}[A-Z]\d{3}", compact):
        return False
    digits = compact[:8] + f"{ord(compact[8]) - 64:02d}" + compact[9:11]
    total = 0
    for weight, ch in zip(_SVNR_WEIGHTS, digits, strict=True):
        total += sum(int(c) for c in str(int(ch) * weight))
    return total % 10 == int(compact[11])


def date_valid(day: int, month: int, year: int) -> bool:
    if not 1 <= month <= 12 or year < 1850 or year > 2100:
        return False
    return 1 <= day <= calendar.monthrange(year, month)[1]


# --------------------------------------------------------------------------------------
# framework


@dataclass(frozen=True)
class Context:
    words: tuple[str, ...]
    window: int = 45
    boost: float = 0.2

    def present(self, text: str, start: int, end: int) -> bool:
        if not self.words:
            return False
        before = text[max(0, start - self.window):start].lower()
        after = text[end:end + 12].lower()
        return any(w in before or (w in after and len(w) > 3) for w in self.words)


class Recognizer:
    """Base class. ``analyze`` returns entities with offsets into ``text``."""

    name: str

    def analyze(self, text: str) -> list[Entity]:  # pragma: no cover - interface
        raise NotImplementedError


@dataclass
class PatternRecognizer(Recognizer):
    name: str
    entity_type: str
    pattern: re.Pattern[str]
    base_score: float
    subtype: str | None = None
    validator: Callable[[re.Match[str]], bool] | None = None
    context: Context | None = None
    #: when True the entity is only reported if the context word is present
    context_required: bool = False
    group: int = 0

    def analyze(self, text: str) -> list[Entity]:
        out: list[Entity] = []
        for m in self.pattern.finditer(text):
            if self.validator is not None and not self.validator(m):
                continue
            start, end = m.span(self.group)
            if start == end:
                continue
            has_ctx = self.context.present(text, start, end) if self.context else False
            if self.context_required and not has_ctx:
                continue
            score = self.base_score + (self.context.boost if has_ctx and self.context else 0.0)
            out.append(Entity(start, end, self.entity_type, min(score, 1.0), self.name, self.subtype))
        return out


# --------------------------------------------------------------------------------------
# IBAN (custom: trailing words must not be swallowed by the grouping)


_IBAN_CANDIDATE = re.compile(r"(?<![A-Za-z0-9])[A-Za-z]{2}\d{2}(?:[ \u00a0.\-]?[A-Za-z0-9]{2,4}){3,9}")


class IbanRecognizer(Recognizer):
    name = "iban"

    def analyze(self, text: str) -> list[Entity]:
        out: list[Entity] = []
        for m in _IBAN_CANDIDATE.finditer(text):
            positions = [(i, ch) for i, ch in enumerate(text[m.start():m.end()], m.start()) if ch.isalnum()]
            compact = "".join(ch for _, ch in positions).upper()
            for length in range(min(34, len(compact)), 14, -1):
                if iban_valid(compact[:length]):
                    start = positions[0][0]
                    end = positions[length - 1][0] + 1
                    out.append(Entity(start, end, IBAN, 0.98, self.name))
                    break
            else:
                # German format with a mistyped check digit: masking is cheaper than leaking
                if compact.startswith("DE") and len(compact) >= 22 and compact[2:22].isdigit():
                    out.append(Entity(positions[0][0], positions[21][0] + 1, IBAN, 0.75, self.name + "_unchecked", "checksum_invalid"))
        return out


# --------------------------------------------------------------------------------------
# Steuer-ID, Sozialversicherungsnummer


_STEUER_ID_RE = re.compile(r"(?<![\d.,/-])(\d{2}[ ]?\d{3}[ ]?\d{3}[ ]?\d{3})(?![\d]|[.,]\d)")
_STEUER_CTX = Context(("steuer-id", "steuerid", "identifikationsnummer", "idnr", "id-nr", "steuer id", "steueridentifikationsnummer"))


class SteuerIdRecognizer(Recognizer):
    name = "steuer_id"

    def analyze(self, text: str) -> list[Entity]:
        out: list[Entity] = []
        for m in _STEUER_ID_RE.finditer(text):
            digits = re.sub(r"\D", "", m.group(1))
            if not steuer_id_valid(digits):
                continue
            ctx = _STEUER_CTX.present(text, m.start(1), m.end(1))
            out.append(Entity(m.start(1), m.end(1), SONST, 0.95 if ctx else 0.7, self.name, SUB_STEUER_ID))
        return out


_SVNR_RE = re.compile(r"(?<![\w])(\d{2}[ ]?\d{6}[ ]?[A-Za-z][ ]?\d{3})(?![\w])")


class SvnrRecognizer(Recognizer):
    name = "svnr"

    def analyze(self, text: str) -> list[Entity]:
        out: list[Entity] = []
        for m in _SVNR_RE.finditer(text):
            compact = re.sub(r"\s", "", m.group(1))
            if svnr_valid(compact):
                out.append(Entity(m.start(1), m.end(1), SONST, 0.97, self.name, SUB_SVNR))
        return out


# --------------------------------------------------------------------------------------
# simple pattern recognizers


def _valid_phone(m: re.Match[str]) -> bool:
    digits = re.sub(r"\D", "", m.group(0))
    if digits.startswith("0049"):
        digits = digits[4:]
    elif digits.startswith("49") and m.group(0).lstrip().startswith("+"):
        digits = digits[2:]
    digits = digits.lstrip("0")
    return 6 <= len(digits) <= 13


_PHONE_PATTERNS = (
    # international: +49 30 123456-0, 0049 30 ..., +49 (0) 30 ...
    r"(?<![\w+])(?:\+49|0049)[ \u00a0\-/]*(?:\(0\)[ \u00a0\-/]*)?\d{2,5}[ \u00a0\-/]*\d(?:[ \u00a0\-/]?\d){3,10}",
    # national: 030 1234567, 030/1234567, (0221) 123456-0, 0171-1234567
    r"(?<![\w+/\-.])\(?0\d{2,5}\)?[ \u00a0\-/]*\d(?:[ \u00a0\-/]?\d){3,10}(?![\d]|[.,]\d)",
)
_PHONE_CTX = Context(("tel", "telefon", "fon", "mobil", "handy", "fax", "erreichbar", "rufnummer", "durchwahl", "anrufen", "rückruf"))

_NUM_WORDS = r"(?:null|eins|ein|zwei|zwo|drei|vier|fünf|sechs|sieben|acht|neun)"
_SPOKEN_RE = re.compile(rf"(?<![\w])(?:{_NUM_WORDS}[ ,]+){{6,}}{_NUM_WORDS}(?![\w])", re.IGNORECASE)


class PhoneRecognizer(Recognizer):
    name = "telefon"

    def __init__(self) -> None:
        self._compiled = [re.compile(p) for p in _PHONE_PATTERNS]

    def analyze(self, text: str) -> list[Entity]:
        out: list[Entity] = []
        for pat in self._compiled:
            for m in pat.finditer(text):
                if not _valid_phone(m):
                    continue
                start, end = m.span()
                chunk = text[start:end]
                # never swallow a date such as 01.02.2024 or an amount
                if re.fullmatch(r"\d{1,2}\.\d{1,2}\.\d{2,4}", chunk):
                    continue
                ctx = _PHONE_CTX.present(text, start, end)
                out.append(Entity(start, end, TELEFON, 0.85 if ctx else 0.7, self.name))
        for m in _SPOKEN_RE.finditer(text):
            ctx = _PHONE_CTX.present(text, m.start(), m.end())
            starts_null = m.group(0).lower().startswith("null")
            if ctx or starts_null:
                out.append(Entity(m.start(), m.end(), TELEFON, 0.75 if ctx else 0.6, self.name + "_spoken"))
        return out


_EMAIL = PatternRecognizer(
    "email", EMAIL,
    re.compile(r"(?<![\w.+-])[A-Za-z0-9][A-Za-z0-9._%+-]*@[A-Za-z0-9](?:[A-Za-z0-9-]*[A-Za-z0-9])?(?:\.[A-Za-z0-9](?:[A-Za-z0-9-]*[A-Za-z0-9])?)*\.[A-Za-z]{2,}"),
    0.98,
)

# city codes of the German registration plate system (common ones, enough for context-free hyphen forms)
_PLATE_CITIES = frozenset(
    "A AA AB AC AK AM AN AP AS AUR B BA BAD BB BI BIR BL BM BN BO BOR BS BT BZ C CB CE CO CUX D DA DD DE DH DL DN "
    "DO DU DÜW E EB EF EI EL EM EMD EN ER ES EU F FB FD FDS FFB FG FL FN FO FR FS FT G GE GF GG GI GL GM GÖ GP GR "
    "GS GT GTH GÜ GZ H HA HAL HB HD HE HF HG HH HI HL HM HN HO HOL HR HS HU HX HZ IN IZ J JL K KA KB KC KE KF KG KI "
    "KL KM KN KO KR KS KT KU KÖ L LA LB LD LDK LDS LER LG LI LIF LM LU LÖ M MA MB MD ME MG MH MI MK ML MM MN MOL MR "
    "MS MTK MW MYK MZ N NB ND NE NES NEU NF NI NK NM NMS NOH NR NU NW NWM OA OAL OB OD OE OF OG OH OHZ OL OS OPR "
    "OSL P PA PB PE PF PI PIN PIR PL PM PR PS R RA RB RD RE RG RH RO ROW RS RT RV RW RZ S SB SC SE SG SHA SI SIG "
    "SIM SK SL SLF SLS SM SN SO SP SR ST STD SU SÜW SW SZ T TBB TF TO TR TS TÜ TW UE UL UM UN V VB VEC VER VIE VK "
    "VR VS W WAF WB WE WEN WES WF WI WIL WL WM WN WND WO WOB WR WS WT WTM WÜ WW WZ Z ZI ZW".split()
)
_PLATE_HYPHEN = re.compile(r"(?<![\w-])([A-ZÄÖÜ]{1,3})-([A-Z]{1,2})[ -]?(\d{1,4})([EH]?)(?![\w/-])")
_PLATE_SPACED = re.compile(r"(?<![\w-])([A-ZÄÖÜ]{1,3}) ([A-Z]{1,2}) (\d{1,4})([EH]?)(?![\w/-]|\d)")
_PLATE_CTX = Context(("kennzeichen", "kfz", "pkw", "fahrzeug", "lkw", "amtliches", "zulassung", "halter", "wagen"))


class PlateRecognizer(Recognizer):
    name = "kennzeichen"

    def analyze(self, text: str) -> list[Entity]:
        out: list[Entity] = []
        for m in _PLATE_HYPHEN.finditer(text):
            if m.group(1) not in _PLATE_CITIES:
                continue
            ctx = _PLATE_CTX.present(text, m.start(), m.end())
            out.append(Entity(m.start(), m.end(), KENNZEICHEN, 0.9 if ctx else 0.7, self.name))
        for m in _PLATE_SPACED.finditer(text):
            if m.group(1) not in _PLATE_CITIES or not _PLATE_CTX.present(text, m.start(), m.end()):
                continue
            out.append(Entity(m.start(), m.end(), KENNZEICHEN, 0.8, self.name))
        return out


# Aktenzeichen: Geschäftszeichen der Gerichte (Zahl Registerzeichen Zahl/Jahr) und Senatsform (BGH)
_REGISTER = (
    "O|C|Ca|Cs|F|Js|Ls|Qs|Ns|Gs|Ds|OWi|Owi|S|SB|T|K|M|IN|IK|IE|AR|AZR|Ga|Ob|Wx|WF|Kls|VRs|Wi|VRG|Bs|Bf|Ss|Rs|Sa|Ta|BV|BvR|BvL|Ca|Cb|Sch|UR|II|XVII|XIV|Kap|Kaufm|OH|Ds|Dz|La|Ba|Bl|AS|KLs|Ws|Wf|Ks"
)
_AZ_COURT = re.compile(rf"(?<![\w/])(?:(?:VG|OVG|VGH|LG|AG|OLG|SG|LSG|ArbG|LAG|FG|BAG|BSG|BFH)[ \u00a0])?\d{{1,3}}[ \u00a0]?(?:{_REGISTER})[ \u00a0]?\d{{1,6}}/\d{{2,4}}(?![\w/])")
_AZ_SENATE = re.compile(r"(?<![\w/])(?:[IVX]{1,5}|\d{1,2})[ \u00a0]?(?:ZR|ZB|StR|ZA|AZR|BvR|BvL|KZR|KVR|KZB|ARZ|AR|WA|StB|ZR|RR|RiZ|EnVR|XA|RVs|PA)[ \u00a0]\d{1,4}/\d{2,4}(?![\w/])")
_AZ_CTX_RE = re.compile(
    r"(?:Az\.?|Aktenzeichen|Geschäftszeichen|Gesch\.-Z\.|Gz\.?|Unser Zeichen|Ihr Zeichen|Unser Az|Ihr Az|Vorgangsnummer|Vorgangs-Nr\.|Vorgang|Verfahren|Mandat(?:s-?nummer)?|Referenz(?:nummer)?|Schaden(?:s)?-?(?:Nr\.?|nummer)|Schadennummer|Kundennummer|Policennummer|Versicherungsscheinnummer)"
    r"(?:[ \u00a0]*[:.]|[ \u00a0]+(?:Nr\.?|Nummer))?[ \u00a0]*"
    r"(?P<val>(?=(?:[A-Za-z0-9ÄÖÜ./\-]+[ \u00a0]){0,2}[A-Za-z0-9ÄÖÜ./\-]*\d)[A-Za-z0-9ÄÖÜ][A-Za-z0-9ÄÖÜ./\-]*(?:[ \u00a0][A-Za-z0-9ÄÖÜ./\-]{1,12}){0,3})",
    re.IGNORECASE,
)


def _trim_az(value: str) -> str:
    """Cut an unquoted free-text value after the last token that still carries a digit or slash."""
    parts = value.replace("\u00a0", " ").split(" ")
    keep = 1
    for i in range(1, len(parts)):
        tok = parts[i]
        if re.search(r"\d|/|-", tok) or (re.fullmatch(r"[A-ZÄÖÜ]{1,4}", tok) and i == len(parts) - 1):
            keep = i + 1
        else:
            break
    return " ".join(parts[:keep]).rstrip(".,;:)")


class AktenzeichenRecognizer(Recognizer):
    name = "aktenzeichen"

    def analyze(self, text: str) -> list[Entity]:
        out: list[Entity] = []
        for pat, score in ((_AZ_COURT, 0.85), (_AZ_SENATE, 0.85)):
            for m in pat.finditer(text):
                out.append(Entity(m.start(), m.end(), AKTENZEICHEN, score, self.name))
        for m in _AZ_CTX_RE.finditer(text):
            val = m.group("val")
            trimmed = _trim_az(val)
            if not re.search(r"\d", trimmed) or len(re.sub(r"\W", "", trimmed)) < 4:
                continue
            start = m.start("val")
            out.append(Entity(start, start + len(trimmed), AKTENZEICHEN, 0.8, self.name + "_ctx"))
        return out


# Kanzlei- und Behördenzeichen ohne Kontextwort: Jahr/Nummer-Kürzel, Kürzel-Nummer/Jahr
_AZ_REF = PatternRecognizer(
    "aktenzeichen_ref", AKTENZEICHEN,
    re.compile(r"(?<![\w/.-])(?:(?:19|20)\d{2}/\d{3,5}-[A-ZÄÖÜ]{1,3}|[A-ZÄÖÜ]{2,3}-\d{3,6}/\d{2})(?![\w/-])"),
    0.65,
)

_STEUERNR = PatternRecognizer(
    "steuernummer", SONST,
    re.compile(r"(?<![\d/])\d{2,3}/\d{3}/\d{4,5}(?![\d/])"),
    0.6, SUB_STEUERNR,
    context=Context(("steuernummer", "steuer-nr", "st.-nr", "stnr", "finanzamt")),
)

_MONTHS = "Januar|Februar|März|Maerz|April|Mai|Juni|Juli|August|September|Oktober|November|Dezember"
_MONTH_NO = {m: i for i, m in enumerate(
    ["januar", "februar", "märz", "april", "mai", "juni", "juli", "august", "september", "oktober", "november", "dezember"], 1)}
_MONTH_NO["maerz"] = 3
_DATE_NUM = re.compile(r"(?<![\d.])(\d{1,2})\.[ ]?(\d{1,2})\.[ ]?((?:19|20)\d{2})(?![\d])")
_DATE_NUM_SHORT = re.compile(r"(?<![\d.])(\d{1,2})\.(\d{1,2})\.(\d{2})(?![\d.]|[,]\d)")
_DATE_LONG = re.compile(rf"(?<![\d])(\d{{1,2}})\.[ ]?({_MONTHS})[ ]((?:19|20)\d{{2}})(?![\d])", re.IGNORECASE)
_BIRTH_CTX = Context(("geb.", "geboren", "geburtsdatum", "geburtstag", "geb "), window=30, boost=0.0)


class DateRecognizer(Recognizer):
    name = "datum"

    def analyze(self, text: str) -> list[Entity]:
        out: list[Entity] = []
        for m in _DATE_NUM.finditer(text):
            if date_valid(int(m.group(1)), int(m.group(2)), int(m.group(3))):
                out.append(self._entity(text, m, 0.9))
        for m in _DATE_LONG.finditer(text):
            if date_valid(int(m.group(1)), _MONTH_NO[m.group(2).lower()], int(m.group(3))):
                out.append(self._entity(text, m, 0.9))
        for m in _DATE_NUM_SHORT.finditer(text):
            year = 1900 + int(m.group(3)) if int(m.group(3)) > 30 else 2000 + int(m.group(3))
            if date_valid(int(m.group(1)), int(m.group(2)), year) and _BIRTH_CTX.present(text, m.start(), m.end()):
                out.append(self._entity(text, m, 0.75))
        return out

    def _entity(self, text: str, m: re.Match[str], score: float) -> Entity:
        sub = SUB_GEBURTSDATUM if _BIRTH_CTX.present(text, m.start(), m.end()) else None
        return Entity(m.start(), m.end(), DATUM, score, self.name, sub)


# Anschriften -------------------------------------------------------------------------

_STREET_SUFFIX = (
    r"(?:stra(?:ß|ss)e|str\.|weg|allee|platz|gasse|ring|damm|ufer|chaussee|steig|pfad|markt|hof|kamp|berg|brücke|straße)"
)
_STREET_WORD = r"[A-ZÄÖÜ][A-Za-zäöüÄÖÜß.]*"
_STREET_COMPOUND = rf"{_STREET_WORD}(?:[ -][A-ZÄÖÜ][A-Za-zäöüß]+)?{_STREET_SUFFIX}"
_STREET_PREFIXED = (
    r"(?:Am|An der|An den|Auf dem|Auf der|Zum|Zur|Im|In der|Unter den|Hinter dem|Bei der|Alte|Neue|Obere|Untere|Große|Kleine)"
    r"[ ][A-ZÄÖÜ][A-Za-zäöüß]+(?:[ ][A-ZÄÖÜ][A-Za-zäöüß]+)?"
)
_STREET_OF = r"(?:Straße|Platz|Weg|Allee)[ ](?:der|des|am|an der)[ ][A-ZÄÖÜ][A-Za-zäöüß]+(?:[ ][A-ZÄÖÜ][A-Za-zäöüß]+)?"
_STREET_LOWER_SUFFIX = rf"[A-ZÄÖÜ][a-zäöüß]+(?:[- ][A-ZÄÖÜ][a-zäöüß]+)?[ -]?{_STREET_SUFFIX}"
_STREET_HYPHEN = r"(?:[A-ZÄÖÜ][a-zäöüß]+-){1,3}(?:Straße|Strasse|Str\.|Allee|Platz|Weg|Ring|Gasse|Damm|Ufer)"
_HOUSE_NO = r"\d{1,4}(?:[ ]?[a-zA-Z](?![a-zäöüß]))?(?:[-/]\d{1,4})?"
_CITY_WORD = r"[A-ZÄÖÜ][A-Za-zäöüß]+(?:[-][A-ZÄÖÜ][A-Za-zäöüß]+)?(?:[ ](?:am|an der|im|ob der)[ ][A-ZÄÖÜ][A-Za-zäöüß]+|[ ][A-ZÄÖÜ][a-zäöüß]+)?"
_STREET_NO = rf"(?:{_STREET_OF}|{_STREET_HYPHEN}|{_STREET_COMPOUND}|{_STREET_LOWER_SUFFIX}|{_STREET_PREFIXED})[ \u00a0]{_HOUSE_NO}"
_ADDRESS = re.compile(rf"(?<![\w])(?P<street>{_STREET_NO})(?:,?[ \n]*(?P<plz>\d{{5}})[ ](?P<city>{_CITY_WORD}))?")
_PLZ_ORT = re.compile(rf"(?<![\d\w])(?P<plz>(?:0[1-9]|[1-9]\d)\d{{3}})[ ](?P<city>{_CITY_WORD})")


class AddressRecognizer(Recognizer):
    name = "adresse"

    def analyze(self, text: str) -> list[Entity]:
        out: list[Entity] = []
        covered: list[tuple[int, int]] = []
        for m in _ADDRESS.finditer(text):
            end = m.end("city") if m.group("city") else m.end("street")
            out.append(Entity(m.start("street"), end, ADRESSE, 0.88 if m.group("city") else 0.8, self.name))
            covered.append((m.start("street"), end))
        for m in _PLZ_ORT.finditer(text):
            if any(s <= m.start() < e for s, e in covered):
                continue
            out.append(Entity(m.start("plz"), m.end("city"), ADRESSE, 0.65, self.name + "_plz"))
        return out


# --------------------------------------------------------------------------------------
# registry


def default_recognizers() -> list[Recognizer]:
    return [
        IbanRecognizer(),
        SteuerIdRecognizer(),
        SvnrRecognizer(),
        PhoneRecognizer(),
        _EMAIL,
        PlateRecognizer(),
        AktenzeichenRecognizer(),
        _AZ_REF,
        _STEUERNR,
        DateRecognizer(),
        AddressRecognizer(),
    ]


def analyze_patterns(text: str, recognizers: Iterable[Recognizer] | None = None) -> list[Entity]:
    """All pattern hits, overlaps resolved. NER output is merged later by the engine."""
    found: list[Entity] = []
    for rec in recognizers if recognizers is not None else default_recognizers():
        found.extend(rec.analyze(text))
    return resolve_overlaps(found)
