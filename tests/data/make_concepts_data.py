"""Builds ``concepts_de_en.jsonl`` (synthetic, deterministic) for tests/test_concepts.py.

Texts are composed from templates together with their gold concept keys, so the labels do not come from the
extractor under test. Nothing here is a real case file; all numbers are drawn at random. Run:

    python3 tests/data/make_concepts_data.py

Gold key format (see the module docstring of ``gateway/stages/inject/concepts.py``):

* ``norm:<law>:<§|art><number>``, law ``?`` when the text names none
* ``az:<file number without whitespace, lower case, year as two digits>``
* ``ecli:...`` the ECLI in lower case
"""

from __future__ import annotations

import json
import random
from pathlib import Path

OUT = Path(__file__).with_name("concepts_de_en.jsonl")
rng = random.Random(20261211)

# ------------------------------------------------------------------ norms

PARA_LAWS = [
    ("BGB", "bgb"), ("StGB", "stgb"), ("ZPO", "zpo"), ("HGB", "hgb"), ("UrhG", "urhg"), ("AufenthG", "aufenthg"),
    ("SGB V", "sgb5"), ("SGB II", "sgb2"), ("SGB X", "sgb10"), ("VwGO", "vwgo"), ("GmbHG", "gmbhg"),
    ("InsO", "inso"), ("BetrVG", "betrvg"), ("AktG", "aktg"), ("UWG", "uwg"), ("StPO", "stpo"), ("AO", "ao"),
    ("EStG", "estg"), ("UStG", "ustg"), ("KSchG", "kschg"), ("BDSG", "bdsg"), ("MarkenG", "markeng"),
    ("PatG", "patg"), ("VVG", "vvg"), ("WEG", "weg"), ("BauGB", "baugb"), ("OWiG", "owig"), ("StVG", "stvg"),
]
ART_LAWS = [("GG", "gg"), ("DSGVO", "dsgvo"), ("AEUV", "aeuv"), ("EMRK", "emrk"), ("EUV", "euv"), ("GRCh", "grch"),
            ("GDPR", "dsgvo"), ("TFEU", "aeuv"), ("ECHR", "emrk")]
DETAILS = ["", "", "", " Abs. 1", " Abs. 2", " Abs. 1 Satz 1", " Abs. 1 S. 2", " Abs. 3 Nr. 4", " Absatz 2",
           " Abs. 1 Satz 1 Nr. 2", " Abs. 2 Satz 1 lit. a", " Abs. 1 UAbs. 2", " Abs. 4 Alt. 2"]
ART_DETAILS = ["", "", " Abs. 1", " Abs. 2", " Abs. 1 lit. f", " Abs. 1 Satz 2", " Abs. 3", " I", " I 2", " Abs. 1 UAbs. 2",
               " Abs. 1 Buchst. b"]

DE_TEMPLATES = [
    "Nach {c} haftet der Schädiger.", "Prüfe bitte, ob {c} hier einschlägig ist.", "Was regelt {c}?",
    "Der Anspruch ergibt sich aus {c}.", "Die Klage stützt sich auf {c}; weitere Normen sind nicht ersichtlich.",
    "Erkläre mir {c} in einfachen Worten.", "Im Gutachten ist {c} zu prüfen, danach die Rechtsfolge.",
    "Gemäß {c} besteht eine Pflicht zur Auskunft.", "Zitiere {c} wörtlich.", "({c})",
    "Streitig ist, ob {c} analog anwendbar ist.", "Der Mandant beruft sich auf {c}, Beweise liegen vor.",
    "Fristen laufen nach {c}.", "Siehe {c}.", "Im Urteil wird {c} ausdrücklich genannt.",
    "Zur Begründung verweist das Gericht auf {c}", "Hilf mir bei der Subsumtion unter {c}!",
    "Welche Voraussetzungen hat {c}?", "Vgl. {c}, dazu die h.M.", "Kommentar zu {c}: Anwendungsbereich und Rechtsfolge.",
]
EN_TEMPLATES = [
    "What does {c} provide?", "The claim is based on {c}.", "Please explain {c} briefly.", "Under {c}, the controller must act.",
    "Check whether {c} applies to this case.", "See {c}.", "The court relied on {c} in its reasoning.",
    "Summarise the requirements of {c}.", "({c})", "Is {c} applicable to processors?",
]


def number(allow_letter: bool = True) -> str:
    n = str(rng.choice([rng.randint(1, 99), rng.randint(100, 999), rng.randint(1000, 1500)]))
    if allow_letter and rng.random() < 0.12:
        n += rng.choice("abcdg")
    return n


def single_cite(kind: str) -> tuple[str, list[str]]:
    if kind == "para":
        display, key = rng.choice(PARA_LAWS)
        n = number()
        marker = rng.choice(["§", "§", "§", "§", "Paragraph"])
        c = f"{marker} {n}{rng.choice(DETAILS)} {display}"
        return c, [f"norm:{key}:§{n}"]
    display, key = rng.choice(ART_LAWS)
    n = str(rng.randint(1, 120)) if display not in ("AEUV", "TFEU") else str(rng.randint(34, 352))
    marker = rng.choice(["Art.", "Art.", "Art.", "Artikel", "Article"])
    detail = rng.choice(ART_DETAILS)
    if display in ("GDPR", "TFEU", "ECHR") and rng.random() < 0.5:
        detail = rng.choice(["", "(1)", "(1)(f)", "(2)", "(3)(b)"])
        c = f"{marker} {n}{detail} {display}"
    else:
        c = f"{marker} {n}{detail} {display}"
    return c, [f"norm:{key}:art{n}"]


def norm_lines() -> list[dict]:
    out = []
    for _ in range(70):
        c, gold = single_cite("para")
        out.append(("de", rng.choice(DE_TEMPLATES).format(c=c), gold))
    for _ in range(38):
        c, gold = single_cite("art")
        lang = "en" if c.startswith("Article") or c.split()[-1] in ("GDPR", "TFEU", "ECHR") else "de"
        tpl = rng.choice(EN_TEMPLATES if lang == "en" else DE_TEMPLATES)
        out.append((lang, tpl.format(c=c), gold))
    # chains and lists
    for _ in range(14):
        display, key = rng.choice(PARA_LAWS)
        a, b = number(False), number(False)
        form = rng.choice(["ivm", "ivm_nolaw", "list", "und", "range", "ff"])
        if form == "ivm":
            c = f"§ {a} Abs. 1 {display} i.V.m. § {b} {display}"
            gold = [f"norm:{key}:§{a}", f"norm:{key}:§{b}"]
        elif form == "ivm_nolaw":
            c = f"§ {a} Abs. 2 i.V.m. § {b} {display}"
            gold = [f"norm:{key}:§{a}", f"norm:{key}:§{b}"]
        elif form == "list":
            c = f"§§ {a}, {b} {display}"
            gold = [f"norm:{key}:§{a}", f"norm:{key}:§{b}"]
        elif form == "und":
            c = f"§§ {a} und {b} {display}"
            gold = [f"norm:{key}:§{a}", f"norm:{key}:§{b}"]
        elif form == "range":
            lo, hi = sorted([int(a.rstrip('abcdg')), int(b.rstrip('abcdg'))])
            lo, hi = str(lo), str(hi + 3)
            c = f"§§ {lo}–{hi} {display}"
            gold = [f"norm:{key}:§{lo}", f"norm:{key}:§{hi}"]
        else:
            c = f"§§ {a} ff. {display}"
            gold = [f"norm:{key}:§{a}"]
        out.append(("de", rng.choice(DE_TEMPLATES).format(c=c), gold))
    for _ in range(8):
        display, key = rng.choice(ART_LAWS[:5])
        a, b = rng.randint(1, 60), rng.randint(61, 120)
        form = rng.choice(["und", "list", "ivm"])
        if form == "und":
            c = f"Art. {a} und {b} {display}"
            gold = [f"norm:{key}:art{a}", f"norm:{key}:art{b}"]
        elif form == "list":
            c = f"Art. {a}, {b} {display}"
            gold = [f"norm:{key}:art{a}", f"norm:{key}:art{b}"]
        else:
            c = f"Art. {a} Abs. 1 i.V.m. Art. {b} Abs. 1 {display}"
            gold = [f"norm:{key}:art{a}", f"norm:{key}:art{b}"]
        out.append(("de", rng.choice(DE_TEMPLATES).format(c=c), gold))
    # two different statutes in one sentence
    for _ in range(8):
        (d1, k1), (d2, k2) = rng.sample(PARA_LAWS, 2)
        a, b = number(False), number(False)
        out.append(("de", f"Anspruch aus § {a} Abs. 1 {d1} und zugleich aus § {b} {d2}, so die Klageschrift.",
                    [f"norm:{k1}:§{a}", f"norm:{k2}:§{b}"]))
    # spelled-out statute names
    names = [("des Bürgerlichen Gesetzbuchs", "bgb"), ("des Strafgesetzbuches", "stgb"), ("der Zivilprozessordnung", "zpo"),
             ("des Handelsgesetzbuchs", "hgb"), ("der Insolvenzordnung", "inso"), ("des Aktiengesetzes", "aktg")]
    for name, key in names:
        n = number(False)
        out.append(("de", f"Nach § {n} {name} ist die Erklärung unwirksam.", [f"norm:{key}:§{n}"]))
    out.append(("de", "Art. 3 Abs. 1 des Grundgesetzes verbietet Willkür.", ["norm:gg:art3"]))
    out.append(("en", "Section 17 of the German Civil Code is not relevant here.", ["norm:bgb:§17"]))
    out.append(("de", "§ 5 des Gesetzes über die Haftung bei Prüfmaschinen gilt entsprechend.", ["norm:?:§5"]))
    return [{"group": "norm", "lang": lang, "text": t, "gold": g} for lang, t, g in out]


# ------------------------------------------------------------------ file numbers


def yy() -> str:
    return f"{rng.randint(10, 24):02d}"


def az_lines() -> list[dict]:
    out: list[tuple[str, str, list[str]]] = []

    def add(lang: str, text: str, display: str, key: str | None = None) -> None:
        compact = (key if key is not None else "".join(display.split()).casefold())
        out.append((lang, text, [f"az:{compact}"]))

    senates_zr = ["I", "II", "III", "IV", "V", "VI", "VII", "VIII", "IX", "X", "XI", "XII"]
    wrappers = [
        "BGH, Urteil vom {d} – {az}", "BGH, Beschluss vom {d} - {az}", "Das Verfahren {az} ist anhängig.",
        "Siehe {az}.", "Vgl. {az} (Datenbank).", "Die Entscheidung {az} wurde veröffentlicht.", "Aktenzeichen {az}",
        "Im Verfahren {az} hat das Gericht entschieden.", "{az}", "Urteil vom {d}, {az}, Rn. {r}",
        "Gericht und Aktenzeichen: {az}", "Fasse die Entscheidung zu {az} zusammen.",
    ]

    def wrap(az: str) -> str:
        return rng.choice(wrappers).format(
            az=az, d=f"{rng.randint(1, 28)}.{rng.randint(1, 12)}.20{yy()}", r=rng.randint(1, 80)
        )

    for _ in range(14):
        s, reg = rng.choice(senates_zr), rng.choice(["ZR", "ZR", "ZR", "ZB"])
        n, y = rng.randint(1, 600), yy()
        d = f"{s} {reg} {n}/{y}"
        add("de", wrap(d), d)
    for _ in range(9):
        s, reg = str(rng.randint(1, 5)), rng.choice(["StR", "StB"])
        d = f"{s} {reg} {rng.randint(1, 600)}/{yy()}"
        add("de", wrap(d), d)
    for _ in range(10):
        s, reg = str(rng.randint(1, 2)), rng.choice(["BvR", "BvR", "BvL", "BvE", "BvF"])
        d = f"{s} {reg} {rng.randint(1, 3000)}/{yy()}"
        add("de", wrap(d), d)
    for _ in range(9):
        d = f"{rng.randint(1, 10)} {rng.choice(['AZR', 'AZB', 'AZN'])} {rng.randint(1, 900)}/{yy()}"
        add("de", wrap("BAG, " + d), d)
    for _ in range(7):
        d = f"{rng.choice(['I', 'II', 'III', 'IV', 'V', 'VI', 'VII', 'VIII', 'IX', 'X', 'XI'])} {rng.choice(['R', 'B'])} {rng.randint(1, 120)}/{yy()}"
        add("de", wrap("BFH " + d), d)
    for _ in range(7):
        d = f"B {rng.randint(1, 14)} {rng.choice(['KR', 'R', 'U', 'AS', 'P', 'EG'])} {rng.randint(1, 99)}/{yy()} R"
        add("de", wrap("BSG " + d), d)
    for _ in range(7):
        d = f"{rng.randint(1, 10)} {rng.choice(['C', 'B', 'A', 'CN', 'WD'])} {rng.randint(1, 40)}.{yy()}"
        add("de", wrap("BVerwG " + d), d)
    for _ in range(10):
        d = f"{rng.randint(1, 30)} {rng.choice(['U', 'W', 'UF', 'Ss', 'Ws', 'Rb'])} {rng.randint(1, 900)}/{yy()}"
        add("de", wrap("OLG Hamm " + d), d)
    for _ in range(4):
        d = f"I-{rng.randint(1, 30)} U {rng.randint(1, 900)}/{yy()}"
        add("de", wrap("OLG Düsseldorf " + d), d)
    for _ in range(14):
        reg = rng.choice(["O", "S", "C", "Ca", "Ga", "Sa", "Ta", "Qs", "Js", "Cs", "K", "A", "T", "M", "L", "F", "Ns", "Ls", "OWi", "BV"])
        d = f"{rng.randint(1, 300)} {reg} {rng.randint(1, 900)}/{yy()}"
        add("de", wrap(rng.choice(["LG Berlin ", "AG Köln ", "ArbG Hamburg ", "VG Bremen ", "FG Münster ", "SG Kiel "]) + d), d)
    for _ in range(6):
        d = f"{rng.choice(['S', 'L'])} {rng.randint(1, 40)} {rng.choice(['AS', 'R', 'KR', 'U', 'P'])} {rng.randint(1, 3000)}/{yy()}"
        add("de", wrap(rng.choice(["SG Dresden ", "LSG Celle "]) + d), d)
    for _ in range(5):
        d = f"{rng.randint(1, 20)} {rng.choice(['CS', 'CE', 'ZB', 'B'])} {rng.randint(18, 24)}.{rng.randint(100, 2999)}"
        add("de", wrap("VGH München " + d), d)
    for _ in range(6):
        d = f"{rng.choice(['KZR', 'KVR', 'EnZR', 'GSZ', 'NotZ'])} {rng.randint(1, 99)}/{yy()}"
        add("de", wrap("BGH " + d), d)
    # four digit years
    for _ in range(3):
        s, n = rng.choice(senates_zr), rng.randint(1, 600)
        y = rng.randint(2012, 2024)
        out.append(("de", wrap(f"{s} ZR {n}/{y}"), [f"az:{s.lower()}zr{n}/{str(y)[2:]}"]))
    # ECJ / ECHR
    for _ in range(10):
        c, n, y = rng.choice("CCCT"), rng.randint(1, 800), yy()
        form = rng.choice(["{c}-{n}/{y}", "Rs. {c}-{n}/{y}", "Rechtssache {c}-{n}/{y}", "{c}-{n}/{y} P", "Case {c}-{n}/{y}"])
        d = form.format(c=c, n=n, y=y)
        lang = "en" if d.startswith("Case") else "de"
        out.append((lang, rng.choice(["EuGH, {az}.", "Siehe {az}.", "The CJEU decided in {az}.", "Urteil des EuGH in der {az}"]).format(az=d),
                    [f"az:{c.lower()}-{n}/{y}"]))
    for _ in range(3):
        n, y = rng.randint(1000, 90000), yy()
        out.append(("de", f"EGMR, Beschwerde Nr. {n}/{y}", [f"az:echr:{n}/{y}"]))
    out.append(("en", "Application no. 5856/72 was lodged in 1972.", ["az:echr:5856/72"]))
    # labelled file numbers
    for _ in range(6):
        d = f"{rng.randint(1, 30)} {rng.choice(['U', 'O', 'C', 'Ca'])} {rng.randint(1, 900)}/{yy()}"
        out.append(("de", rng.choice(["Az. {a}", "Az.: {a}", "Aktenzeichen: {a}", "AZ {a}"]).format(a=d), [f"az:{''.join(d.split()).casefold()}"]))
    out.append(("de", "BPatG, 6 W (pat) 12/19, Beschluss.", ["az:6w(pat)12/19"]))
    out.append(("de", "BPatG 2 Ni 12/19 (EP) vom 3.3.2021", ["az:2ni12/19(ep)"]))
    return [{"group": "az", "lang": lang, "text": t, "gold": g} for lang, t, g in out]


# ------------------------------------------------------------------ ECLI and mixed


def ecli_lines() -> list[dict]:
    out = []
    pool = [
        ("ECLI:DE:BGH:2019:140519UVIZR123.18.0", "ecli:de:bgh:2019:140519uvizr123.18.0"),
        ("ECLI:EU:C:2020:559", "ecli:eu:c:2020:559"),
        ("ECLI:DE:BVerfG:2020:rs20200101.1bvr012320", "ecli:de:bverfg:2020:rs20200101.1bvr012320"),
        ("ECLI:DE:BAG:2021:150321.U.5AZR100.20.0", "ecli:de:bag:2021:150321.u.5azr100.20.0"),
        ("ECLI:EU:T:2019:7", "ecli:eu:t:2019:7"),
        ("ECLI:DE:OLGHAM:2020:0305.5U12.20.00", "ecli:de:olgham:2020:0305.5u12.20.00"),
    ]
    for ecli, key in pool:
        out.append(("de", f"Die Entscheidung {ecli} ist online abrufbar.", [key]))
        out.append(("en", f"See {ecli}.", [key]))
    return [{"group": "ecli", "lang": lang, "text": t, "gold": g} for lang, t, g in out]


def mixed_lines() -> list[dict]:
    rows = [
        ("de", "BGH, Urteil vom 14.05.2019 – VI ZR 123/18, NJW 2019, 1234: Haftung nach § 823 Abs. 1 BGB.",
         ["az:vizr123/18", "norm:bgb:§823"]),
        ("de", "Das OLG Hamm (5 U 12/20) stützt sich auf §§ 280, 281 BGB und Art. 6 Abs. 1 lit. b DSGVO.",
         ["az:5u12/20", "norm:bgb:§280", "norm:bgb:§281", "norm:dsgvo:art6"]),
        ("de", "BAG, 12.3.2020 – 5 AZR 100/19, ECLI:DE:BAG:2020:120320.U.5AZR100.19.0; § 611a BGB, § 612 BGB.",
         ["az:5azr100/19", "ecli:de:bag:2020:120320.u.5azr100.19.0", "norm:bgb:§611a", "norm:bgb:§612"]),
        ("de", "Verfassungsbeschwerde (2 BvR 1234/20) wegen Art. 2 Abs. 1 i.V.m. Art. 1 Abs. 1 GG.",
         ["az:2bvr1234/20", "norm:gg:art2", "norm:gg:art1"]),
        ("en", "The CJEU in C-311/18 (Schrems II) interpreted Art. 46 GDPR and Art. 7, 8 of the Charter.",
         ["az:c-311/18", "norm:dsgvo:art46", "norm:?:art7", "norm:?:art8"]),
        ("de", "LG Berlin, Az. 12 O 345/19: Anspruch aus § 437 Nr. 2, § 323 BGB.",
         ["az:12o345/19", "norm:bgb:§437", "norm:bgb:§323"]),
        ("de", "Zur Verjährung (§ 195 BGB, § 199 BGB) siehe BGH VIII ZR 12/21 und BGH XI ZR 44/23.",
         ["norm:bgb:§195", "norm:bgb:§199", "az:viiizr12/21", "az:xizr44/23"]),
        ("de", "Beschluss des BVerfG vom 7.4.2020, 1 BvR 1847/19, zu Art. 5 Abs. 1 Satz 1 GG.", ["az:1bvr1847/19", "norm:gg:art5"]),
        ("de", "Die Frist ergibt sich aus § 520 Abs. 2 ZPO; das Berufungsgericht (OLG Köln, 7 U 33/20) hat sie berechnet.",
         ["norm:zpo:§520", "az:7u33/20"]),
        ("de", "EuGH C-131/12 (Google Spain) und C-131/12 gleich; Art. 17 DSGVO.", ["az:c-131/12", "norm:dsgvo:art17"]),
        ("de", "Vgl. BSG B 1 KR 12/19 R sowie § 13 Abs. 3a SGB V.", ["az:b1kr12/19r", "norm:sgb5:§13"]),
        ("de", "In der Sache 3 K 123/20 (VG Köln) geht es um § 80 Abs. 5 VwGO.", ["az:3k123/20", "norm:vwgo:§80"]),
        ("de", "DIN EN ISO 9001 ist hier nicht einschlägig, wohl aber § 7 ProdSG.", ["norm:prodsg:§7"]),
    ]
    return [{"group": "mixed", "lang": lang, "text": t, "gold": g} for lang, t, g in rows]


def hard_lines() -> list[dict]:
    nb = " "
    rows = [
        ("de", "Nach §823 BGB haftet er.", ["norm:bgb:§823"]),
        ("de", f"Nach §{nb}823{nb}Abs.{nb}1 BGB haftet er.", ["norm:bgb:§823"]),
        ("de", "Nach §\n823 BGB haftet er.", ["norm:bgb:§823"]),
        ("de", "Siehe Art.5 GG.", ["norm:gg:art5"]),
        ("de", "Siehe Art 5 GG.", ["norm:gg:art5"]),
        ("de", "Siehe Artikel 5 Absatz 1 Satz 2 GG.", ["norm:gg:art5"]),
        ("de", "Zur Kartellabsprache: Art. 101 f. AEUV.", ["norm:aeuv:art101"]),
        ("de", "Zur Kartellabsprache: Art. 101, 102 AEUV.", ["norm:aeuv:art101", "norm:aeuv:art102"]),
        ("de", "„§ 823 BGB“ steht in der Überschrift.", ["norm:bgb:§823"]),
        ("de", "Der Anspruch (§ 312g Abs. 1 BGB) besteht.", ["norm:bgb:§312g"]),
        ("de", "Die Pflicht folgt aus § 8 Abs. 1 S. 1 UWG.", ["norm:uwg:§8"]),
        ("de", "Siehe § 25a AufenthG.", ["norm:aufenthg:§25a"]),
        ("de", "Siehe § 31 SGB 10.", ["norm:sgb10:§31"]),
        ("de", "§ 1 Abs. 2 gilt entsprechend.", ["norm:?:§1"]),
        ("de", "Art. 12 I GG schützt die Berufsfreiheit.", ["norm:gg:art12"]),
        ("de", "§ 823 I BGB, § 823 II BGB i.V.m. § 263 StGB", ["norm:bgb:§823", "norm:stgb:§263"]),
        ("de", "Nach den §§ 305 ff. BGB sind AGB zu prüfen.", ["norm:bgb:§305"]),
        ("de", "ZPO § 253 Abs. 2 Nr. 2 verlangt einen bestimmten Antrag.", ["norm:zpo:§253"]),
        ("en", "Article 6(1)(f) GDPR requires a balancing test.", ["norm:dsgvo:art6"]),
        ("en", "Articles 101 and 102 TFEU prohibit anticompetitive conduct.", ["norm:aeuv:art101", "norm:aeuv:art102"]),
        ("de", "BGH VI ZR 123/20,VI ZR 124/20 und I ZR 5/19.", ["az:vizr123/20", "az:vizr124/20", "az:izr5/19"]),
        ("de", "BGH, 12.1.2021 – VI ZR 123/20", ["az:vizr123/20"]),
        ("de", "Siehe\nBGH VI ZR\n123/20", ["az:vizr123/20"]),
        ("de", "BGH Urt. v. 1.2.2022 -XII ZB 25/19.", ["az:xiizb25/19"]),
        ("de", "(BGH, VI ZR 123/20)", ["az:vizr123/20"]),
        ("de", "Aktenzeichen:4 O 12/21 beim LG Bonn", ["az:4o12/21"]),
        ("de", "ECLI:EU:C:2020:559, Rn. 12", ["ecli:eu:c:2020:559"]),
        ("de", "ECLI:DE:BGH:2019:140519UVIZR123.18.0.", ["ecli:de:bgh:2019:140519uvizr123.18.0"]),
        ("de", "(C-311/18)", ["az:c-311/18"]),
        ("de", "EuGH, Rs. C‑311/18 (mit Nicht-Umbruch-Bindestrich)", ["az:c-311/18"]),
        ("de", "§ 7 Abs. 1 Nr. 1 EStG", ["norm:estg:§7"]),
        ("de", "Art. 4 Nr. 1 DSGVO definiert personenbezogene Daten.", ["norm:dsgvo:art4"]),
        ("de", "Art. 6 I lit. f DSGVO", ["norm:dsgvo:art6"]),
        ("de", "§ 573 II Nr. 2 BGB", ["norm:bgb:§573"]),
        ("de", "Art. 20 III GG bindet die Verwaltung.", ["norm:gg:art20"]),
        ("de", "§§ 119 ff. BGB", ["norm:bgb:§119"]),
        ("de", "§ 2 Abs. 1 Nr. 3 lit. b, c UStG", ["norm:ustg:§2"]),
        ("de", "Art. 9 Abs. 2 lit. h und i DSGVO", ["norm:dsgvo:art9"]),
        ("de", "§ 1 Satz 1 und 2 StVO", ["norm:stvo:§1"]),
        ("de", "KG Berlin, 12 W 123/20", ["az:12w123/20"]),
        ("de", "LG München I, 37 O 12345/19", ["az:37o12345/19"]),
        ("de", "BVerwG, Urteil vom 5.5.2021 - 8 C 3.20", ["az:8c3.20"]),
        ("de", "BGH, X ZR 12/19, GRUR 2020, 12", ["az:xzr12/19"]),
        ("de", "4 StR 123/20 sowie 1 Ws 12/20", ["az:4str123/20", "az:1ws12/20"]),
        ("de", "1 BvR 1234/2020", ["az:1bvr1234/20"]),
        ("de", "§ 5 StVO i. V. m. § 49 StVO", ["norm:stvo:§5", "norm:stvo:§49"]),
    ]
    return [{"group": "hard", "lang": lang, "text": t, "gold": g} for lang, t, g in rows]


# ------------------------------------------------------------------ no concept: code, arithmetic, formatting


def none_lines() -> list[dict]:
    rows: list[tuple[str, str]] = []
    code = [
        "```python\ndef fetch_all_rows(conn):\n    cur = conn.cursor()\n    cur.execute('select * from users')\n    return cur.fetchall()\n```\nBitte füge Typannotationen hinzu.",
        "Warum wirft `get_user_by_id()` eine KeyError? Hier der Code:\n```js\nconst userMap = new Map();\nfunction getUserById(id) { return userMap.get(id).name; }\n```",
        "Refactor this function:\n```rust\nfn parse_header(buf: &[u8]) -> Option<Header> { None }\n```",
        "Schreibe eine Funktion calculate_total_price, die eine Liste von Preisen aufsummiert.",
        "Wie rufe ich requests.get(url, headers=headers) mit Retry auf?",
        "SELECT user_id, COUNT(*) FROM order_items GROUP BY user_id HAVING COUNT(*) > 3; Optimiere die Abfrage.",
        "for i in range(10): print(i * i)  # warum ist das langsam?",
        "Mach aus der Methode getCustomerName() eine Property mit Cache.",
        "Fix the bug in my useEffect hook: setCount(count => count + 1) runs twice.",
        "git rebase -i HEAD~3 hat einen Konflikt in main_config.yaml. Wie löse ich das?",
        "Erkläre diesen Regex: ^[a-z0-9_]+@[a-z]+\\.[a-z]{2,}$",
        "Write a bash one-liner that renames all *.txt files to *.md",
        "Wandle diese Klasse UserProfileService in ein Dataclass um.",
        "```sql\nCREATE TABLE order_items (id INT, order_id INT);\n```\nFüge einen Index hinzu.",
        "Warum liefert os.path.join('a', '/b') nur '/b'?",
    ]
    arith = [
        "Was ist 17 * 23?", "Berechne 3,5 + 4,25 / 2.", "Compute 2^10 - 5.", "Wie viel sind 15 % von 240?",
        "Rechne 1234 + 5678 aus.", "Was ergibt 144 geteilt durch 12?", "What is 45 * 12 + 7?",
        "Runde 3,14159 auf zwei Nachkommastellen.", "Berechne den Durchschnitt von 4, 8, 15, 16, 23, 42.",
        "Löse 3x + 5 = 20 nach x auf.", "Wie viel ist 7/8 + 1/4?", "Convert 72 degrees Fahrenheit to Celsius.",
        "Was sind 20 % Rabatt auf 89,90 Euro?", "Summiere 12, 15, 18 und 21.", "Wie lange sind 3,5 Stunden in Minuten?",
        "Berechne a = b + c für b = 4 und c = 9.", "Compute the mean of 3, 5, 7, 9.", "Was ist die Wurzel aus 169?",
        "Multipliziere 12 mit 13 und addiere 5.", "Wieviel sind 5 EUR 3/4 in Cent?",
    ]
    fmt = [
        "Formatiere die folgende Liste als Markdown-Tabelle.", "Mach daraus Stichpunkte.", "Convert this to JSON.",
        "Bitte kürze den Text auf drei Sätze.", "Sortiere die Zeilen alphabetisch.", "Übersetze ins Englische: Guten Morgen, wie geht es dir?",
        "Fasse das kurz zusammen.", "Schreibe die Aufzählung als Fließtext.", "Make this a numbered list.",
        "Korrigiere die Rechtschreibung im folgenden Absatz.", "Setze eine Überschrift über den Text.",
        "Gib mir das Ergebnis als CSV.", "Rewrite this in a friendlier tone.", "Formatiere das als YAML.",
        "Füge Zeilenumbrüche nach jedem Satz ein.", "Ersetze alle Kommas durch Semikolons.", "Make the table narrower.",
        "Erstelle eine Liste mit fünf Beispielen.", "Zeige die Spalten in umgekehrter Reihenfolge.",
        "Bitte nur die Überschriften, ohne Text.", "Wandle die Tabelle in HTML um.", "Fasse die Vor- und Nachteile in einer Tabelle zusammen.",
        "Erkläre den Unterschied kurz.", "Gib mir eine Zusammenfassung in Stichpunkten.",
    ]
    small = [
        "Danke!", "Hallo, wie geht's?", "Ok, weiter bitte.", "Ja, bitte.", "Nein, das meine ich nicht.", "Thanks, that helps.",
        "Kannst du das nochmal erklären?", "Mach weiter.", "Perfekt, danke dir!", "Und was ist mit dem zweiten Punkt?",
        "Rezept: 3 EL Mehl, 1/2 Tasse Zucker und 2 Eier verrühren.", "Wir treffen uns um 5 Uhr, Raum 3/4 im Erdgeschoss.",
        "Das Spiel endete 3:1, Platz 5 von 12.", "Seite 3 von 20, Tabelle 2 oben.", "Preis: 10 EUR 5/2020 laut Etikett.",
    ]
    for t in code + arith + fmt + small:
        rows.append(("en" if t[:3] in ("Wha", "Com", "Con", "Mak", "Rew", "Fix", "Wri", "Ref", "Tha", "for") else "de", t))
    return [{"group": "none", "lang": lang, "text": t, "gold": []} for lang, t in rows]


def main() -> None:
    lines = norm_lines() + az_lines() + ecli_lines() + mixed_lines() + hard_lines() + none_lines()
    with OUT.open("w", encoding="utf-8") as handle:
        for number_, row in enumerate(lines, 1):
            row = {"id": f"c{number_:04d}", **row}
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")
    counts: dict[str, int] = {}
    for row in lines:
        counts[row["group"]] = counts.get(row["group"], 0) + 1
    print(len(lines), counts)


if __name__ == "__main__":
    main()
