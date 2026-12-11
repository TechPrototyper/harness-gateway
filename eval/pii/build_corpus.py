"""Builds the synthetic, annotated German PII test corpus (DESIGN.md T6, AP-14).

    python -m eval.pii.build_corpus [--seed 20261210] [--count 500] [--out eval/pii/corpus.jsonl]

Everything is generated. There is no real person, case or mandate data in here: names are
combined from word lists, identifiers are random numbers with valid check digits (IBAN,
Steuer-ID, Sozialversicherungsnummer), e-mail addresses use reserved example domains.
Annotations are produced by construction: every entity is written into the text through
``Doc.e``, so the offsets are exact and cannot drift.

Five genres with 100 texts each (for 500): Brief, Schriftsatz, Sprachmemo, E-Mail, Tabelle.

Each person or place name is drawn either from the built-in gazetteers of the detector
(``lex = "known"``) or from separate lists that the detector has never seen
(``lex = "unseen"``). The scorer reports both, so that the gazetteer cannot hide weak rules.

Annotation conventions (also in docs/pii-erkennung.md):

* PERSON: first and last name as written, including a genitive -s. Address forms (Herr, Frau),
  academic titles and role words are not part of the span.
* ORG: the whole name including legal form, and named courts and authorities with their place.
* ORT: a place name standing alone. A place inside an address or inside an organisation name
  is part of that entity.
* ADRESSE: street with house number, with ', PLZ Ort' where present; 'PLZ Ort' on its own too.
* DATUM: every full calendar date (numeric or with month name).
* AKTENZEICHEN: case and reference numbers, also citations of published decisions.
* Not annotated: statutes, amounts, times, norm numbers, page references, product numbers.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import random
import string
import sys
import unicodedata
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from pii import lexicon_de as lex
from pii.recognizers_de import iban_valid, steuer_id_valid, svnr_valid

DEFAULT_SEED = 20261210
DEFAULT_COUNT = 500
GENRES = ("brief", "schriftsatz", "sprachmemo", "email", "tabelle")

# --------------------------------------------------------------------------------------
# word pools. 'known' pools are subsets of the detector gazetteers, 'unseen' pools are disjoint.

KNOWN_FIRST_M = ["Alexander", "Andreas", "Bernd", "Christian", "Daniel", "Dieter", "Frank", "Georg", "Hans", "Heinrich", "Jan", "Jens",
                 "Jörg", "Jürgen", "Klaus", "Lars", "Markus", "Martin", "Michael", "Peter", "Ralf", "Stefan", "Thomas", "Uwe", "Wolfgang"]
KNOWN_FIRST_F = ["Andrea", "Angelika", "Anja", "Anna", "Barbara", "Birgit", "Claudia", "Eva", "Gabriele", "Heike", "Julia", "Karin",
                 "Katharina", "Kerstin", "Maria", "Monika", "Petra", "Sabine", "Sandra", "Sonja", "Susanne", "Tanja", "Ulrike", "Ursula"]
UNSEEN_FIRST_M = ["Quirin", "Ewald", "Ingo", "Knut", "Mirko", "Rüdiger", "Silvio", "Tilman", "Vitus", "Xaver", "Arne", "Bastian", "Detlef",
                  "Falk", "Hartmut", "Jost", "Lennart", "Nikolai", "Ole", "Torben", "Ansgar", "Elmar", "Gunnar", "Lutz"]
UNSEEN_FIRST_F = ["Bärbel", "Hella", "Jutta", "Leonie", "Nele", "Ottilie", "Wiebke", "Yvonne", "Zora", "Catrin", "Edda", "Gesine", "Imke",
                  "Kordula", "Merle", "Rike", "Viola", "Bente", "Cosima", "Dörte", "Fenja", "Ilse", "Rosalind", "Thea"]
UNSEEN_SURNAMES = [
    "Hollbach", "Quandt", "Vierkötter", "Ostermann", "Lindemann", "Tröger", "Wiesinger", "Kowalczyk", "Yilmaz", "Petrović", "Nguyen",
    "Rossmann", "Haverkamp", "Stiegler", "Brockmann", "Ehlers", "Fahlbusch", "Gerlach", "Hellwig", "Imhof", "Jessen", "Kleinschmidt",
    "Landgraf", "Marquardt", "Niemeyer", "Oppermann", "Pfeifer", "Rademacher", "Sandmann", "Thiele", "Ulbricht", "Vollmer", "Wendt",
    "Zeller", "Abendroth", "Bredow", "Clasen", "Dreher", "Eilers", "Freese", "Gutknecht", "Harnisch", "Ilgner", "Kluge", "Lenz",
    "Mertens", "Nolte", "Oswald", "Pietsch", "Quast", "Rehm", "Sauerbier", "Tiedemann", "Uhlig", "Vetter", "Wittkowski", "Zander",
    "Bentheim", "Dallmann", "Edelmann", "Fiedler", "Grothe", "Hinrichsen", "Jacobi", "Knoblauch", "Lüders", "Mohr", "Neuhaus",
    "Ohlendorf", "Plaumann", "Reuter", "Strohmeyer", "Tegtmeier", "Unruh", "Voigtländer", "Wulff", "Zielinski", "Aschenbrenner",
]
UNSEEN_TOWNS = [
    "Wildeshausen", "Lingen", "Haren", "Papenburg", "Meppen", "Nordhorn", "Rinteln", "Stadthagen", "Springe", "Barsinghausen",
    "Seelze", "Wunstorf", "Burgdorf", "Lehrte", "Sehnde", "Gehrden", "Bückeburg", "Bassum", "Syke", "Sulingen", "Diepholz",
    "Vechta", "Lohne", "Damme", "Cloppenburg", "Friesoythe", "Leer", "Emden", "Norden", "Aurich", "Jever", "Varel", "Brake",
]
PARTICLES = ["von", "van", "zu", "von der", "de"]

STREET_STEMS = ["Linden", "Eichen", "Birken", "Rosen", "Bahnhof", "Schul", "Kirch", "Garten", "Wald", "Berg", "Haupt", "Mühlen",
                "Markt", "Park", "Wiesen", "Feld", "Goethe", "Schiller", "Lessing", "Bismarck", "Humboldt", "Kant", "Mozart", "Beethoven"]
STREET_ENDS = ["straße", "weg", "allee", "platz", "gasse", "ring", "damm"]
STREET_PREFIXED = ["Am Mühlenteich", "An der Wümme", "Auf der Heide", "Zum Hafen", "Im Grund", "Unter den Kastanien", "Alte Poststraße",
                   "Neue Straße", "Hinter dem Dorf", "Bei der Kirche"]
ORG_STEMS = ["Brandt", "Eichhorn", "Nordlicht", "Kastanien", "Sonnenhof", "Falkenberg", "Rheinblick", "Hansa", "Lindwurm", "Tannenwald",
             "Bergmann", "Kranich", "Silberstreif", "Wiesengrund", "Adlerhorst", "Morgenstern", "Steinfurt", "Seebach"]
ORG_TRADES = ["Bau", "Logistik", "Immobilien", "Consulting", "Metallbau", "Transporte", "Gebäudereinigung", "Software", "Energietechnik",
              "Verlag", "Catering", "Haustechnik", "Textil", "Medien", "Maschinenbau", "Personaldienste"]
ORG_FORMS = ["GmbH", "GmbH", "GmbH", "AG", "KG", "GmbH & Co. KG", "UG (haftungsbeschränkt)", "OHG", "GbR", "mbH", "e. V."]
SHOP_PREFIX = ["Autohaus", "Bäckerei", "Gasthaus", "Hotel", "Restaurant", "Apotheke", "Schreinerei", "Fahrschule", "Reisebüro", "Brauerei"]
COURTS = ["Amtsgericht", "Landgericht", "Oberlandesgericht", "Sozialgericht", "Arbeitsgericht", "Verwaltungsgericht", "Finanzgericht"]
AUTHORITIES = ["Finanzamt", "Jobcenter", "Staatsanwaltschaft", "Ordnungsamt", "Landratsamt", "Jugendamt", "Standesamt"]
FEDERAL = ["Bundesgerichtshof", "Bundesarbeitsgericht", "Bundesverfassungsgericht", "Bundessozialgericht"]
MONTHS = ["Januar", "Februar", "März", "April", "Mai", "Juni", "Juli", "August", "September", "Oktober", "November", "Dezember"]
PLATE_CITIES = ["K", "B", "M", "HH", "F", "S", "D", "E", "DO", "H", "N", "L", "HB", "BI", "OS", "MS", "KA", "FR"]
EMAIL_DOMAINS = ["kanzlei-muster.example", "beispiel-bau.example", "mail.example.org", "firma-test.example", "example.com", "privat.example.net"]

_ALL_KNOWN_FIRST = set(KNOWN_FIRST_M) | set(KNOWN_FIRST_F)
assert _ALL_KNOWN_FIRST <= lex.FIRST_NAMES, "known first names must come from the gazetteer"
assert not (set(UNSEEN_FIRST_M) | set(UNSEEN_FIRST_F)) & lex.FIRST_NAMES, "unseen first names overlap the gazetteer"
assert not set(UNSEEN_SURNAMES) & lex.SURNAMES, "unseen surnames overlap the gazetteer"
assert not set(UNSEEN_TOWNS) & lex.CITIES, "unseen towns overlap the gazetteer"
KNOWN_SURNAMES = sorted(lex.SURNAMES - {"Richter", "Bauer", "Koch", "Schneider", "Schreiber", "Bender", "Schäfer", "Jäger", "Wagner", "Weber"})
KNOWN_CITIES = sorted(lex.CITIES)

# --------------------------------------------------------------------------------------
# document builder with exact offsets


class Doc:
    def __init__(self, genre: str) -> None:
        self.genre = genre
        self._parts: list[str] = []
        self._pos = 0
        self.entities: list[dict[str, Any]] = []

    def t(self, *chunks: str) -> "Doc":
        for chunk in chunks:
            self._parts.append(chunk)
            self._pos += len(chunk)
        return self

    def e(self, etype: str, surface: str, subtype: str | None = None, lexmode: str | None = None) -> "Doc":
        ent: dict[str, Any] = {"start": self._pos, "end": self._pos + len(surface), "type": etype}
        if subtype:
            ent["subtype"] = subtype
        if lexmode:
            ent["lex"] = lexmode
        self.entities.append(ent)
        return self.t(surface)

    @property
    def text(self) -> str:
        return "".join(self._parts)


@dataclass
class Person:
    first: str
    last: str
    sex: str
    lexmode: str
    title: str | None = None

    @property
    def full(self) -> str:
        return f"{self.first} {self.last}"

    def gen(self) -> str | None:
        return None if self.last[-1] in "sßxz" or "-" in self.last else self.last + "s"


@dataclass
class Place:
    name: str
    lexmode: str


@dataclass
class Case:
    rng: random.Random
    #: draw names and places only from the gazetteer pools (used for the training corpus of the learned baseline)
    known_only: bool = False
    persons: list[Person] = field(default_factory=list)

    def person(self, sex: str | None = None, unseen_p: float = 0.4, titled: float = 0.12) -> Person:
        r = self.rng
        sex = sex or r.choice("mf")
        unseen = r.random() < unseen_p and not self.known_only
        firsts = (UNSEEN_FIRST_M if sex == "m" else UNSEEN_FIRST_F) if unseen else (KNOWN_FIRST_M if sex == "m" else KNOWN_FIRST_F)
        last = r.choice(UNSEEN_SURNAMES if unseen else KNOWN_SURNAMES)
        if r.random() < 0.08:
            last = f"{last}-{r.choice(UNSEEN_SURNAMES if unseen else KNOWN_SURNAMES)}"
        p = Person(r.choice(firsts), last, sex, "unseen" if unseen else "known", "Dr." if r.random() < titled else None)
        self.persons.append(p)
        return p

    def place(self, unseen_p: float = 0.25) -> Place:
        if self.rng.random() < unseen_p and not self.known_only:
            return Place(self.rng.choice(UNSEEN_TOWNS), "unseen")
        return Place(self.rng.choice(KNOWN_CITIES), "known")


# --------------------------------------------------------------------------------------
# value generators


def gen_iban(r: random.Random) -> str:
    bban = "".join(r.choice(string.digits) for _ in range(18))
    for check in range(2, 99):
        cand = f"DE{check:02d}{bban}"
        if iban_valid(cand):
            return cand
    raise AssertionError("no check digits")


def fmt_iban(r: random.Random, iban: str) -> str:
    if r.random() < 0.75:
        return " ".join(iban[i:i + 4] for i in range(0, len(iban), 4))
    return iban


def gen_steuer_id(r: random.Random) -> str:
    while True:
        digits = [r.randint(1, 9)] + [r.randint(0, 9) for _ in range(9)]
        body = "".join(map(str, digits))
        for check in range(10):
            if steuer_id_valid(body + str(check)):
                return body + str(check)


def gen_svnr(r: random.Random) -> str:
    area = r.choice(["02", "11", "13", "15", "21", "38", "50", "65", "80"])
    day, month, year = r.randint(1, 28), r.randint(1, 12), r.randint(30, 99)
    letter = r.choice(string.ascii_uppercase)
    serial = f"{r.randint(0, 99):02d}"
    base = f"{area}{day:02d}{month:02d}{year:02d}{letter}{serial}"
    for check in range(10):
        if svnr_valid(base + str(check)):
            return base + str(check)
    raise AssertionError


def fmt_digits_groups(s: str, sizes: tuple[int, ...]) -> str:
    out, i = [], 0
    for size in sizes:
        out.append(s[i:i + size])
        i += size
    return " ".join(out)


def gen_phone(r: random.Random) -> str:
    kind = r.random()
    number = "".join(r.choice(string.digits) for _ in range(r.randint(6, 8)))
    number = str(r.randint(2, 9)) + number
    if kind < 0.25:
        return f"0{r.choice(['30', '40', '69', '89', '221', '511', '421', '201'])} {number}"
    if kind < 0.45:
        return f"0{r.choice(['30', '40', '69', '221', '511'])}/{number}"
    if kind < 0.65:
        return f"+49 {r.choice(['30', '40', '171', '151', '160', '221'])} {number}"
    if kind < 0.8:
        return f"0{r.choice(['171', '151', '160', '176', '162'])} {number}"
    if kind < 0.9:
        return f"(0{r.choice(['221', '511', '40'])}) {number[:5]}-{r.randint(0, 99)}"
    return f"0049 {r.choice(['30', '89', '221'])} {number}"


def gen_date(r: random.Random, lo: int = 1950, hi: int = 2025) -> tuple[int, int, int]:
    return r.randint(1, 28), r.randint(1, 12), r.randint(lo, hi)


def fmt_date(r: random.Random, d: tuple[int, int, int]) -> str:
    day, month, year = d
    style = r.random()
    if style < 0.6:
        return f"{day:02d}.{month:02d}.{year}"
    if style < 0.75:
        return f"{day}.{month}.{year}"
    return f"{day}. {MONTHS[month - 1]} {year}"


def gen_aktenzeichen(r: random.Random) -> str:
    kind = r.random()
    year2 = r.randint(15, 26)
    if kind < 0.4:
        return f"{r.randint(1, 40)} {r.choice(['O', 'C', 'Ca', 'Cs', 'F', 'Js', 'Ls', 'S', 'Ds', 'OWi'])} {r.randint(1, 9999)}/{year2}"
    if kind < 0.55:
        return f"{r.randint(100, 999)} {r.choice(['Js', 'Ds'])} {r.randint(100, 99999)}/{year2}"
    if kind < 0.7:
        return f"{r.choice(['I', 'II', 'III', 'IV', 'V', 'VI', 'VII', 'VIII', 'IX', 'X', 'XI', 'XII'])} {r.choice(['ZR', 'ZB', 'StR'])} {r.randint(1, 999)}/{year2}"
    if kind < 0.85:
        return f"{r.randint(2020, 2025)}/{r.randint(100, 9999):04d}-{''.join(r.choice(string.ascii_uppercase) for _ in range(2))}"
    return f"{''.join(r.choice(string.ascii_uppercase) for _ in range(2))}-{r.randint(1000, 99999)}/{year2}"


def gen_plate(r: random.Random) -> str:
    return f"{r.choice(PLATE_CITIES)}-{''.join(r.choice(string.ascii_uppercase) for _ in range(r.randint(1, 2)))} {r.randint(1, 9999)}{r.choice(['', '', '', 'E', 'H'])}"


def gen_email(r: random.Random, p: Person | None, org: bool = False) -> str:
    domain = r.choice(EMAIL_DOMAINS)
    if p is None or org:
        return f"{r.choice(['info', 'kontakt', 'buero', 'service', 'rechnung'])}@{domain}"
    def norm(s: str) -> str:
        s = s.lower().replace("ä", "ae").replace("ö", "oe").replace("ü", "ue").replace("ß", "ss").replace(" ", "")
        return unicodedata.normalize("NFKD", s).encode("ascii", "ignore").decode("ascii")
    return r.choice([f"{norm(p.first)}.{norm(p.last)}", f"{norm(p.first)[0]}.{norm(p.last)}", f"{norm(p.last)}{r.randint(1, 99)}"]) + "@" + domain


def gen_street(r: random.Random) -> str:
    house = f"{r.randint(1, 180)}{r.choice(['', '', '', 'a', 'b'])}"
    if r.random() < 0.2:
        return f"{r.choice(STREET_PREFIXED)} {house}"
    stem = r.choice(STREET_STEMS)
    end = r.choice(STREET_ENDS)
    if r.random() < 0.1:
        return f"{stem}{end} {house}"
    return f"{stem}{end} {house}"


def gen_plz(r: random.Random) -> str:
    return f"{r.randint(1, 99)}{r.randint(0, 999):03d}".zfill(5)


# --------------------------------------------------------------------------------------
# entity writers


def w_person(d: Doc, p: Person, form: str, case: str = "nom") -> None:
    """Write a person mention. ``form``: full, addr, addr_title, gen, bare, role:<Word>, comma."""
    if form == "full":
        d.e("PERSON", p.full, lexmode=p.lexmode)
    elif form in ("addr", "addr_title"):
        word = ("Herr" if case == "nom" else "Herrn") if p.sex == "m" else "Frau"
        d.t(word, " ")
        if form == "addr_title" and p.title:
            d.t(p.title, " ")
        d.e("PERSON", p.last, lexmode=p.lexmode)
    elif form == "gen":
        g = p.gen()
        if g is None:
            w_person(d, p, "addr")
        else:
            d.t("Herrn " if p.sex == "m" else "Frau ")
            d.e("PERSON", g, lexmode=p.lexmode)
    elif form == "bare":
        d.e("PERSON", p.last, lexmode=p.lexmode)
    elif form.startswith("role:"):
        d.t(form[5:], " ")
        d.e("PERSON", p.last, lexmode=p.lexmode)
    elif form == "comma":
        d.e("PERSON", f"{p.last}, {p.first}", lexmode=p.lexmode)
    else:
        raise ValueError(form)


def w_org(d: Doc, r: random.Random) -> str:
    kind = r.random()
    if kind < 0.55:
        name = f"{r.choice(ORG_STEMS)} {r.choice(ORG_TRADES)} {r.choice(ORG_FORMS)}"
    elif kind < 0.7:
        name = f"{r.choice(ORG_STEMS)} & {r.choice(UNSEEN_SURNAMES)} {r.choice(ORG_TRADES)} {r.choice(ORG_FORMS)}"
    elif kind < 0.85:
        name = f"{r.choice(SHOP_PREFIX)} {r.choice(UNSEEN_SURNAMES + KNOWN_SURNAMES)}"
    else:
        name = f"{r.choice(ORG_STEMS)} {r.choice(['Stiftung', 'Verwaltungs-AG', 'Holding AG'])}"
    d.e("ORG", name)
    return name


def w_public(d: Doc, c: Case, kind: str | None = None) -> None:
    r = c.rng
    k = kind or r.choice(["court", "court", "authority", "federal"])
    if k == "federal":
        d.e("ORG", r.choice(FEDERAL))
        return
    body = r.choice(COURTS if k == "court" else AUTHORITIES)
    town = c.place(0.15).name
    d.e("ORG", f"{body} {town}")


def w_address(d: Doc, c: Case, with_city: bool = True) -> None:
    r = c.rng
    street = gen_street(r)
    if with_city:
        pl = c.place(0.2)
        d.e("ADRESSE", f"{street}, {gen_plz(r)} {pl.name}")
    else:
        d.e("ADRESSE", street)


def w_date(d: Doc, r: random.Random, lo: int = 2015, hi: int = 2026, subtype: str | None = None) -> tuple[int, int, int]:
    dt = gen_date(r, lo, hi)
    d.e("DATUM", fmt_date(r, dt), subtype)
    return dt


def w_iban(d: Doc, r: random.Random) -> None:
    d.e("IBAN", fmt_iban(r, gen_iban(r)))


def w_phone(d: Doc, r: random.Random) -> None:
    d.e("TELEFON", gen_phone(r))


def w_az(d: Doc, r: random.Random) -> None:
    d.e("AKTENZEICHEN", gen_aktenzeichen(r))


def w_place(d: Doc, c: Case) -> None:
    pl = c.place()
    d.e("ORT", pl.name, lexmode=pl.lexmode)


LEGAL_DISTRACTORS = [
    "§ 823 Abs. 1 BGB", "§§ 280, 281 BGB", "Art. 5 Abs. 1 GG", "§ 286 ZPO", "§ 535 Abs. 2 BGB", "Nr. 7.3 der Anlage 2",
    "DIN EN ISO 9001:2015", "Version 2.3.1", "Anlage K 4", "Bl. 17 d. A.", "Seite 3/12", "Ziffer 4.2.1", "Tabelle 3",
]
AMOUNTS = ["1.234,56 EUR", "12.500,00 €", "89,90 Euro", "3,5 %", "7.250 EUR", "480,00 EUR", "19 % Umsatzsteuer", "ca. 14:30 Uhr", "um 9:15 Uhr"]
NOUNS_CAP = ["Richter", "Bauer", "Koch", "Schneider", "Kündigung", "Vertrag", "Wohnung", "Mietminderung", "Heizkosten", "Gutachten"]


def distractor(d: Doc, r: random.Random) -> None:
    d.t(r.choice(LEGAL_DISTRACTORS if r.random() < 0.6 else AMOUNTS))


# --------------------------------------------------------------------------------------
# genres


def brief(d: Doc, c: Case) -> None:
    r = c.rng
    sender_is_org = r.random() < 0.35
    sender = c.person()
    rec = c.person()
    # sender block
    if sender_is_org:
        w_org(d, r)
    else:
        d.e("PERSON", sender.full, lexmode=sender.lexmode)
    d.t("\n")
    w_address(d, c)
    d.t("\nTel. ")
    w_phone(d, r)
    d.t(" · ")
    d.e("EMAIL", gen_email(r, sender, sender_is_org))
    d.t("\n\n")
    # recipient block
    d.t("Herrn " if rec.sex == "m" else "Frau ")
    if rec.title:
        d.t(rec.title, " ")
    d.e("PERSON", rec.full, lexmode=rec.lexmode)
    d.t("\n")
    w_address(d, c)
    d.t("\n\n")
    pl = c.place()
    d.e("ORT", pl.name, lexmode=pl.lexmode)
    d.t(", den ")
    w_date(d, r, 2023, 2026)
    d.t("\n\nUnser Zeichen: ")
    w_az(d, r)
    d.t("\nBetreff: ")
    d.t(r.choice(["Zahlungserinnerung", "Kündigung des Mietvertrags", "Mängelanzeige", "Widerspruch gegen Ihren Bescheid", "Schadensmeldung"]))
    d.t(" vom ")
    w_date(d, r, 2022, 2026)
    d.t("\n\nSehr geehrter " if rec.sex == "m" else "\n\nSehr geehrte ")
    d.t("Herr " if rec.sex == "m" else "Frau ")
    if rec.title:
        d.t(rec.title, " ")
    d.e("PERSON", rec.last, lexmode=rec.lexmode)
    d.t(",\n\n")
    for para in r.sample(BRIEF_PARAS, r.randint(2, 4)):
        para(d, c, sender, rec)
        d.t("\n\n")
    d.t(r.choice(["Mit freundlichen Grüßen", "Freundliche Grüße", "Hochachtungsvoll"]), "\n")
    d.e("PERSON", sender.full, lexmode=sender.lexmode)
    d.t("\n")


def bp_payment(d: Doc, c: Case, sender: Person, rec: Person) -> None:
    r = c.rng
    d.t("laut unseren Unterlagen ist die Rechnung über ", r.choice(AMOUNTS[:4]), " weiterhin offen. Bitte überweisen Sie den Betrag bis zum ")
    w_date(d, r, 2025, 2026)
    d.t(" auf das Konto IBAN ")
    w_iban(d, r)
    d.t(". Als Verwendungszweck geben Sie bitte ")
    w_az(d, r)
    d.t(" an.")


def bp_tenancy(d: Doc, c: Case, sender: Person, rec: Person) -> None:
    r = c.rng
    d.t("hiermit kündige ich das Mietverhältnis über die Wohnung in der ")
    w_address(d, c)
    d.t(" zum ")
    w_date(d, r, 2025, 2027)
    d.t(" fristgerecht nach ", r.choice(["§ 573c BGB", "§ 573 Abs. 1 BGB"]), ". Die Schlüsselübergabe möchte ich mit ")
    w_person(d, rec, "addr", "dat")
    d.t(" persönlich vereinbaren, Sie erreichen mich unter ")
    w_phone(d, r)
    d.t(".")


def bp_defect(d: Doc, c: Case, sender: Person, rec: Person) -> None:
    r = c.rng
    d.t("bei der Abnahme am ")
    w_date(d, r, 2024, 2026)
    d.t(" haben wir Mängel festgestellt. ")
    third = c.person()
    w_person(d, third, "addr")
    d.t(" von der ")
    w_org(d, r)
    d.t(" bestätigte diese. Wir setzen eine Frist bis zum ")
    w_date(d, r, 2025, 2026)
    d.t(". Ansonsten verweisen wir auf ", r.choice(LEGAL_DISTRACTORS[:5]), " und auf Nr. 7.3 der Anlage.")


def bp_insurance(d: Doc, c: Case, sender: Person, rec: Person) -> None:
    r = c.rng
    d.t("zu dem Unfall am ")
    w_date(d, r, 2025, 2026)
    d.t(" in ")
    w_place(d, c)
    d.t(" melde ich einen Schaden an meinem Fahrzeug mit dem Kennzeichen ")
    d.e("KENNZEICHEN", gen_plate(r))
    d.t(". Unfallgegner war ")
    other = c.person()
    w_person(d, other, "addr")
    if r.random() < 0.4:
        d.t(". Meine Versicherungsnummer lautet ")
        d.e("SONST", gen_svnr(r), "svnr")
    d.t(".")


def bp_tax(d: Doc, c: Case, sender: Person, rec: Person) -> None:
    r = c.rng
    d.t("gegen den Bescheid des ")
    w_public(d, c, "authority")
    d.t(" vom ")
    w_date(d, r, 2024, 2026)
    d.t(" lege ich Einspruch ein. Meine Steuer-ID ist ")
    sid = gen_steuer_id(r)
    d.e("SONST", fmt_digits_groups(sid, (2, 3, 3, 3)) if r.random() < 0.5 else sid, "steuer_id")
    d.t(", die Steuernummer ")
    d.e("SONST", f"{r.randint(10, 99)}/{r.randint(100, 999)}/{r.randint(10000, 99999)}", "steuernummer")
    d.t(". Die Begründung folgt; es geht um ")
    distractor(d, r)
    d.t(".")


def bp_distractor(d: Doc, c: Case, sender: Person, rec: Person) -> None:
    r = c.rng
    d.t("zu Ihrer Rückfrage: Die Kosten belaufen sich auf ", r.choice(AMOUNTS[:6]), " (", r.choice(LEGAL_DISTRACTORS), "). ", r.choice(NOUNS_CAP), " und ", r.choice(NOUNS_CAP), " sind davon nicht betroffen. Der Termin ist um ", r.choice(["9:15 Uhr", "14:30 Uhr"]), ".")


BRIEF_PARAS = [bp_payment, bp_tenancy, bp_defect, bp_insurance, bp_tax, bp_distractor]


def schriftsatz(d: Doc, c: Case) -> None:
    r = c.rng
    plaintiff = c.person()
    defendant_is_org = r.random() < 0.6
    defendant = c.person()
    lawyer = c.person()
    witness = c.person()
    d.t("An das\n")
    w_public(d, c, "court")
    d.t("\n\n")
    d.t("Az.: ")
    az = gen_aktenzeichen(r)
    d.e("AKTENZEICHEN", az)
    d.t("\n\nIn dem Rechtsstreit\n\n")
    w_person(d, plaintiff, "full")
    d.t(", ")
    w_address(d, c)
    d.t(",\n– Klägerin –\n" if plaintiff.sex == "f" else ",\n– Kläger –\n")
    d.t("Prozessbevollmächtigter: Rechtsanwalt ") if lawyer.sex == "m" else d.t("Prozessbevollmächtigte: Rechtsanwältin ")
    d.e("PERSON", lawyer.full, lexmode=lawyer.lexmode)
    d.t("\n\ngegen\n\n")
    if defendant_is_org:
        w_org(d, r)
        d.t(", vertreten durch den Geschäftsführer ")
        w_person(d, defendant, "full")
    else:
        w_person(d, defendant, "full")
        d.t(", ")
        w_address(d, c)
    d.t(",\n– Beklagte –\n\nwegen Forderung\n\n")
    d.t("zeige ich unter Vollmachtsvorlage an, dass ich die Interessen ")
    if plaintiff.gen():
        w_person(d, plaintiff, "gen")
    else:
        d.t("der Klägerin" if plaintiff.sex == "f" else "des Klägers")
    d.t(" vertrete. Ich beantrage:\n\n")
    d.t("1. Die Beklagte wird verurteilt, an die Klägerin ", r.choice(AMOUNTS[:4]), " nebst Zinsen seit dem ")
    w_date(d, r, 2024, 2026)
    d.t(" zu zahlen.\n2. Die Beklagte trägt die Kosten des Rechtsstreits.\n\nBegründung\n\n")
    for para in r.sample(SS_PARAS, r.randint(3, 5)):
        para(d, c, plaintiff, defendant, witness)
        d.t("\n\n")
    if witness.sex == "m":
        d.t("Beweis: Zeugnis des ")
        w_person(d, witness, "role:Zeugen")
    else:
        d.t("Beweis: Zeugnis der ")
        w_person(d, witness, "role:Zeugin")
    d.t(", zu laden über ")
    w_address(d, c)
    d.t(".\n\n")
    d.e("PERSON", lawyer.full, lexmode=lawyer.lexmode)
    d.t("\nRechtsanwalt" if lawyer.sex == "m" else "\nRechtsanwältin")
    d.t("\n")


def ss_facts(d: Doc, c: Case, plaintiff: Person, defendant: Person, witness: Person) -> None:
    r = c.rng
    d.t("Die Parteien schlossen am ")
    w_date(d, r, 2022, 2025)
    d.t(" einen Vertrag. ")
    w_person(d, plaintiff, "addr")
    d.t(" überwies den vereinbarten Betrag vom Konto IBAN ")
    w_iban(d, r)
    d.t(" am ")
    w_date(d, r, 2023, 2025)
    d.t(". ")
    w_person(d, defendant, "addr")
    d.t(" bestreitet den Zahlungseingang, obwohl ihr Büro in ")
    w_place(d, c)
    d.t(" den Eingang auf Nachfrage bestätigte.")


def ss_law(d: Doc, c: Case, plaintiff: Person, defendant: Person, witness: Person) -> None:
    r = c.rng
    d.t("Der Anspruch folgt aus ", r.choice(LEGAL_DISTRACTORS[:5]), ". Zur Frage der Beweislast verweise ich auf ")
    w_public(d, c, "federal")
    d.t(", Urteil vom ")
    w_date(d, r, 2015, 2024)
    d.t(" – ")
    w_az(d, r)
    d.t(". Die Höhe ", r.choice(AMOUNTS[:4]), " ergibt sich aus Anlage K 3.")


def ss_witness(d: Doc, c: Case, plaintiff: Person, defendant: Person, witness: Person) -> None:
    r = c.rng
    d.t("Der Zeuge " if witness.sex == "m" else "Die Zeugin ")
    d.e("PERSON", witness.full, lexmode=witness.lexmode)
    d.t(" hat das Gespräch mit ")
    w_person(d, defendant, "addr", "dat")
    d.t(" am ")
    w_date(d, r, 2023, 2025)
    d.t(" mitgehört; er ist unter ")
    w_phone(d, r)
    d.t(" oder ")
    d.e("EMAIL", gen_email(r, witness))
    d.t(" erreichbar. Der Wagen mit dem Kennzeichen ")
    d.e("KENNZEICHEN", gen_plate(r))
    d.t(" stand zu diesem Zeitpunkt vor dem Haus.")


def ss_rubrum_ref(d: Doc, c: Case, plaintiff: Person, defendant: Person, witness: Person) -> None:
    r = c.rng
    d.t("Das ")
    w_public(d, c, "court")
    d.t(" hat in der Sache ")
    w_az(d, r)
    d.t(" bereits mit Beschluss vom ")
    w_date(d, r, 2023, 2026)
    d.t(" entschieden. ", "Der Richter " if r.random() < 0.5 else "Die Vorsitzende ", "hat dabei ", r.choice(LEGAL_DISTRACTORS[:5]), " nicht gewürdigt.")


def ss_birth(d: Doc, c: Case, plaintiff: Person, defendant: Person, witness: Person) -> None:
    r = c.rng
    d.t("Die Klägerin " if plaintiff.sex == "f" else "Der Kläger ")
    d.e("PERSON", plaintiff.full, lexmode=plaintiff.lexmode)
    d.t(", geb. am ")
    w_date(d, r, 1950, 2000, "geburtsdatum")
    d.t(" in ")
    w_place(d, c)
    d.t(", ist bei der ")
    w_org(d, r)
    d.t(" beschäftigt (Personalnummer ", str(r.randint(1000, 99999)), ").")


SS_PARAS = [ss_facts, ss_law, ss_witness, ss_rubrum_ref, ss_birth]


def spoken_digits(r: random.Random, n: int) -> str:
    words = ["null", "eins", "zwei", "drei", "vier", "fünf", "sechs", "sieben", "acht", "neun"]
    seq = ["null"] + [r.choice(words[1:]) for _ in range(2)] + [r.choice(words) for _ in range(n - 3)]
    return " ".join(seq)


def sprachmemo(d: Doc, c: Case) -> None:
    r = c.rng
    p1, p2, p3 = c.person(), c.person(), c.person()
    d.t("Notiz für die Akte, diktiert am ")
    w_date(d, r, 2025, 2026)
    d.t(". Also, ich hatte heute Vormittag ein Telefonat mit ")
    w_person(d, p1, "addr", "dat")
    d.t(" von der ")
    w_org(d, r)
    d.t(". ")
    for para in r.sample(SM_PARAS, r.randint(3, 5)):
        para(d, c, p1, p2, p3)
        d.t(" ")
    d.t("Ende der Notiz.")


def sm_callback(d: Doc, c: Case, p1: Person, p2: Person, p3: Person) -> None:
    r = c.rng
    d.t("Er bat um Rückruf unter ")
    if r.random() < 0.5:
        d.e("TELEFON", spoken_digits(r, r.randint(9, 11)))
    else:
        w_phone(d, r)
    d.t(", am besten nach vierzehn Uhr. Die Sache läuft unter dem Aktenzeichen ")
    w_az(d, r)
    d.t(".")


def sm_people(d: Doc, c: Case, p1: Person, p2: Person, p3: Person) -> None:
    r = c.rng
    d.t("Außerdem hat er erwähnt, dass ")
    w_person(d, p2, "full")
    d.t(" aus ")
    w_place(d, c)
    d.t(" den Vertrag unterschrieben hat, und dass ")
    w_person(d, p3, "addr")
    d.t(" nichts davon wusste. Ich schreibe ")
    w_person(d, p3, "addr", "acc")
    d.t(" nächste Woche an.")


def sm_money(d: Doc, c: Case, p1: Person, p2: Person, p3: Person) -> None:
    r = c.rng
    d.t("Es geht um ", r.choice(AMOUNTS[:4]), ", die auf das Konto ")
    w_iban(d, r)
    d.t(" gehen sollen. Die Adresse zur Zustellung ist ")
    w_address(d, c)
    d.t(", das Datum der Zustellung war der ")
    w_date(d, r, 2025, 2026)
    d.t(".")


def sm_generic(d: Doc, c: Case, p1: Person, p2: Person, p3: Person) -> None:
    r = c.rng
    d.t("Wichtig ist, dass wir die Frist nach ", r.choice(LEGAL_DISTRACTORS[:5]), " nicht verpassen. ", r.choice(NOUNS_CAP), " bleibt Thema, aber ", r.choice(NOUNS_CAP), " ist erledigt.")


def sm_vehicle(d: Doc, c: Case, p1: Person, p2: Person, p3: Person) -> None:
    r = c.rng
    d.t("Das Fahrzeug, Kennzeichen ")
    d.e("KENNZEICHEN", gen_plate(r))
    d.t(", gehört ")
    w_person(d, p2, "addr", "dat")
    d.t(".")


SM_PARAS = [sm_callback, sm_people, sm_money, sm_generic, sm_vehicle]


def email(d: Doc, c: Case) -> None:
    r = c.rng
    s, t, third = c.person(), c.person(), c.person()
    d.t("Von: ")
    d.e("PERSON", s.full, lexmode=s.lexmode)
    d.t(" <")
    d.e("EMAIL", gen_email(r, s))
    d.t(">\nAn: ")
    d.e("PERSON", t.full, lexmode=t.lexmode)
    d.t(" <")
    d.e("EMAIL", gen_email(r, t))
    d.t(">\nDatum: ")
    w_date(d, r, 2025, 2026)
    d.t("\nBetreff: ", r.choice(["Termin", "Unterlagen", "Rückfrage zur Akte", "Aw: Rechnung", "Wg: Mandat"]), " ")
    w_az(d, r)
    d.t("\n\n")
    d.t(r.choice(["Liebe ", "Hallo ", "Guten Tag "]))
    d.e("PERSON", t.first, lexmode=t.lexmode)
    d.t(",\n\n")
    for para in r.sample(EM_PARAS, r.randint(2, 3)):
        para(d, c, s, t, third)
        d.t("\n\n")
    d.t(r.choice(["Viele Grüße", "Beste Grüße", "Mit freundlichen Grüßen"]), "\n")
    d.e("PERSON", s.full, lexmode=s.lexmode)
    d.t("\n")
    if r.random() < 0.7:
        d.t("Tel. ")
        w_phone(d, r)
        d.t("\n")
    if r.random() < 0.3:
        w_org(d, r)
        d.t("\n")
        w_address(d, c)
        d.t("\n")


def em_meeting(d: Doc, c: Case, s: Person, t: Person, third: Person) -> None:
    r = c.rng
    d.t("können wir den Termin mit ")
    w_person(d, third, "addr", "dat")
    d.t(" auf den ")
    w_date(d, r, 2025, 2026)
    d.t(" verschieben? Treffpunkt wäre in ")
    w_place(d, c)
    d.t(", ")
    w_address(d, c)
    d.t(".")


def em_docs(d: Doc, c: Case, s: Person, t: Person, third: Person) -> None:
    r = c.rng
    d.t("anbei die Unterlagen zum Vertrag von ")
    w_person(d, third, "full")
    d.t(". Die Gegenseite, die ")
    w_org(d, r)
    d.t(", zahlt bisher nicht; Kontoverbindung laut Vertrag ")
    w_iban(d, r)
    d.t(". Rückfragen gern an ")
    d.e("EMAIL", gen_email(r, third))
    d.t(".")


def em_generic(d: Doc, c: Case, s: Person, t: Person, third: Person) -> None:
    r = c.rng
    d.t("Kurz zur Info: Bei ", r.choice(NOUNS_CAP), " und ", r.choice(NOUNS_CAP), " ist nichts zu tun; die Gebühr beträgt ", r.choice(AMOUNTS[:6]), " (", r.choice(LEGAL_DISTRACTORS), ").")


def em_ids(d: Doc, c: Case, s: Person, t: Person, third: Person) -> None:
    r = c.rng
    d.t("für die Rentenstelle brauche ich noch die Versicherungsnummer ")
    d.e("SONST", fmt_digits_groups(gen_svnr(r), (2, 6, 1, 3)) if r.random() < 0.5 else gen_svnr(r), "svnr")
    d.t(" und das Geburtsdatum ")
    w_date(d, r, 1950, 2000, "geburtsdatum")
    d.t(" von ")
    w_person(d, third, "full")
    d.t(".")


EM_PARAS = [em_meeting, em_docs, em_generic, em_ids]


def tabelle(d: Doc, c: Case) -> None:
    r = c.rng
    cols = r.sample(["name", "adresse", "telefon", "iban", "geburt", "az", "email", "kennzeichen"], r.randint(3, 5))
    if "name" not in cols:
        cols.insert(0, "name")
    heads = {"name": "Name", "adresse": "Anschrift", "telefon": "Telefon", "iban": "IBAN", "geburt": "Geburtsdatum", "az": "Aktenzeichen", "email": "E-Mail", "kennzeichen": "Kennzeichen"}
    sep = r.choice([" | ", "\t", " ; "])
    d.t(r.choice(["Beteiligtenübersicht", "Mandantenliste (Auszug)", "Kontaktliste Verfahren", "Übersicht Gläubiger"]), "\n")
    d.t(sep.join(heads[k] for k in cols), "\n")
    for _ in range(r.randint(4, 10)):
        p = c.person()
        for i, k in enumerate(cols):
            if i:
                d.t(sep)
            if k == "name":
                style = r.random()
                if style < 0.45:
                    w_person(d, p, "comma")
                elif style < 0.9:
                    w_person(d, p, "full")
                else:
                    w_org(d, r)
            elif k == "adresse":
                w_address(d, c)
            elif k == "telefon":
                w_phone(d, r)
            elif k == "iban":
                w_iban(d, r)
            elif k == "geburt":
                w_date(d, r, 1945, 2003, "geburtsdatum")
            elif k == "az":
                w_az(d, r)
            elif k == "email":
                d.e("EMAIL", gen_email(r, p))
            elif k == "kennzeichen":
                d.e("KENNZEICHEN", gen_plate(r))
        d.t("\n")
    if r.random() < 0.5:
        d.t("Summe offen: ", r.choice(AMOUNTS[:4]), ", Stand ")
        w_date(d, r, 2025, 2026)
        d.t(".\n")


GENRE_FUNCS = {"brief": brief, "schriftsatz": schriftsatz, "sprachmemo": sprachmemo, "email": email, "tabelle": tabelle}


# --------------------------------------------------------------------------------------


def build_one(seed: int, index: int, genre: str, known_only: bool = False) -> dict[str, Any]:
    rng = random.Random(f"{seed}:{index}:{genre}")
    doc = Doc(genre)
    GENRE_FUNCS[genre](doc, Case(rng, known_only))
    text = doc.text
    ents = sorted(doc.entities, key=lambda e: e["start"])
    for e in ents:
        assert text[e["start"]:e["end"]].strip() == text[e["start"]:e["end"]], (genre, index, e)
    return {"id": f"{genre}-{index:03d}", "genre": genre, "text": text, "entities": ents}


def build_corpus(seed: int = DEFAULT_SEED, count: int = DEFAULT_COUNT, known_only: bool = False) -> list[dict[str, Any]]:
    docs = []
    for i in range(count):
        genre = GENRES[i % len(GENRES)]
        docs.append(build_one(seed, i // len(GENRES), genre, known_only))
    return docs


def corpus_digest(docs: list[dict[str, Any]]) -> str:
    h = hashlib.sha256()
    for d in docs:
        h.update(json.dumps(d, ensure_ascii=False, sort_keys=True).encode("utf-8"))
    return h.hexdigest()


def write_corpus(docs: list[dict[str, Any]], path: Path) -> None:
    with path.open("w", encoding="utf-8") as fh:
        for d in docs:
            fh.write(json.dumps(d, ensure_ascii=False, sort_keys=True) + "\n")


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, default=DEFAULT_SEED)
    ap.add_argument("--count", type=int, default=DEFAULT_COUNT)
    ap.add_argument("--out", type=Path, default=Path(__file__).with_name("corpus.jsonl"))
    args = ap.parse_args(argv)
    docs = build_corpus(args.seed, args.count)
    write_corpus(docs, args.out)
    counts: dict[str, int] = {}
    for d in docs:
        for e in d["entities"]:
            counts[e["type"]] = counts.get(e["type"], 0) + 1
    print(json.dumps({"out": str(args.out), "docs": len(docs), "entities": counts, "sha256": corpus_digest(docs)}, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    sys.exit(main())
