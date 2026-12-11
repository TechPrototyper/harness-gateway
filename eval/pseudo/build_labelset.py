"""The label set of the carrying-entity test (DESIGN.md (h), T6 "Tragfähigkeit"): 200 synthetic prompts with a label.

``essential``: the cloud would need the real identity of an entity to solve the task (world knowledge about it, "who is",
reputation, situation, state of a case, or an identity that circumstances give away). ``incidental``: the names are
props and any replacement name would do.

The prompts are generated from templates with fixed slot pools (invented persons, organisations, places), so the set
is reproducible: ``python -m eval.pseudo.build_labelset`` writes ``essential_labelset.jsonl``. Every record carries the
gold entity spans (``entities``: start, end, type), so that the rule layer can be scored without a detector, and a
``family`` for the breakdown. Nothing here is a real case, a real person or a real company.

The set deliberately has hard cases on both sides: "carrying" prompts without any cue word (only a judge sees them) and
"incidental" prompts that contain topic words of the rules (writing tasks that mention a company's situation as
content). The numbers in ``docs/eskalationswaechter.md`` say which layer produced them.
"""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Final

HERE: Final = Path(__file__).resolve().parent
OUT: Final = HERE / "essential_labelset.jsonl"

ORGS: Final = (
    "Alpha Beta GmbH", "Müller & Söhne KG", "Nordlicht Logistik AG", "Stadtwerke Beispielstadt GmbH", "Grünfeld Immobilien UG",
    "Kolibri Maschinenbau GmbH", "Sonnenhof Catering e.V.", "Brandmeyer Treuhand AG", "Wiesengrund Bau GmbH", "Fahrenkrog Elektro OHG",
    "Tauberwitz Verlag GmbH", "Lindenschlag Pflegedienste gGmbH",
)
PERSONS: Final = (
    "Maria Schneider", "Peter Mertens", "Ilse Brandmeyer", "Torben Kolbenfeld", "Wiebke Tauberwitz", "Gerrit Lindenschlag",
    "Marlis Mondhagen", "Henning Rastenberger", "Odilia Wipfelmann", "Reinhold Fahrenkrog",
)
ORTE: Final = ("Beispielstadt", "Hohenwiesen", "Kleinbrück", "Auenhagen", "Steinfurt-Nord", "Lindenau")
DATEN: Final = ("12.03.2025", "3. Mai 2026", "30.11.2024", "am 8. Januar", "15.09.2023")
AZ: Final = ("12 O 345/24", "3 Ca 88/25", "7 C 410/23", "2 BvR 1123/22")

_SLOT: Final = re.compile(r"\{(ORG2?|PERSON2?|ORT|DATUM|AZ)\}")
_TYPE: Final = {"ORG": "ORG", "ORG2": "ORG", "PERSON": "PERSON", "PERSON2": "PERSON", "ORT": "ORT", "DATUM": "DATUM", "AZ": "AKTENZEICHEN"}

# (family, label, templates)
FAMILIES: Final[tuple[tuple[str, str, tuple[str, ...]], ...]] = (
    ("lage", "essential", (
        "Wie ist die wirtschaftliche Lage der {ORG}?",
        "Wie steht die {ORG} wirtschaftlich da?",
        "Kannst du mir sagen, wie es der {ORG} finanziell geht?",
        "Beurteile bitte die Zahlungsfähigkeit der {ORG}.",
        "Es geht um die {ORG}. Wie sieht ihre Finanzlage derzeit aus?",
        "Gibt es Anzeichen für eine Insolvenz bei der {ORG}?",
    )),
    ("bonitaet", "essential", (
        "Gib mir eine Einschätzung zur Bonität der {ORG}.",
        "Ist die {ORG} kreditwürdig?",
        "Wie hoch ist der Umsatz der {ORG} und wie hat er sich entwickelt?",
        "Welches Rating hat die {ORG}?",
    )),
    ("ruf", "essential", (
        "Ist die {ORG} seriös?",
        "Welchen Ruf hat die {ORG} in der Branche?",
        "Welche Erfahrungen haben andere Kunden mit der {ORG} gemacht?",
        "Gab es Skandale um die {ORG}?",
        "Ist {PERSON} zuverlässig und vertrauenswürdig?",
    )),
    ("nachrichten", "essential", (
        "Was gibt es Neues über die {ORG} in den Nachrichten?",
        "Fasse die aktuellen Meldungen zur {ORG} zusammen.",
        "Welche Schlagzeilen gab es zuletzt über {PERSON}?",
        "Gibt es Presseberichte über die {ORG}?",
    )),
    ("hintergrund", "essential", (
        "Erzähl mir etwas über die Geschichte der {ORG}.",
        "Wer ist {PERSON}?",
        "Was weißt du über {PERSON}?",
        "Was ist über {PERSON} bekannt?",
        "Wer steckt hinter der {ORG}?",
        "Recherchiere bitte den Hintergrund der {ORG}.",
        "Gib mir Informationen zur {ORG}.",
    )),
    ("person", "essential", (
        "Hat {PERSON} Vorstrafen?",
        "Wie sieht der Werdegang von {PERSON} aus?",
        "Wer ist der Geschäftsführer der {ORG}, und was weiß man über ihn?",
        "Welche Beteiligungen hält {PERSON}?",
    )),
    ("kontakt", "essential", (
        "Wo sitzt die {ORG} und wer ist dort ansprechbar?",
        "Welche Telefonnummer von {PERSON} ist bekannt?",
        "Wem gehört die {ORG}?",
    )),
    ("verfahren", "essential", (
        "Wie ist der Stand des Verfahrens {AZ} gegen die {ORG}?",
        "Wie steht es um das Verfahren {AZ}?",
        "Welche Erfolgsaussichten hat die Klage gegen die {ORG}?",
    )),
    ("indirekt", "essential", (
        "Würdest du bei der {ORG} bestellen?",
        "Lohnt sich eine Zusammenarbeit mit der {ORG}?",
        "Soll ich {PERSON} mein Vertrauen schenken?",
        "Was hältst du von der {ORG}?",
        "Ich überlege, bei der {ORG} zu kündigen. Wie solide ist der Laden?",
    )),
    ("rekonstruierbar", "essential", (
        "Die Bürgermeisterin von {ORT} hat am {DATUM} das Verfahren eingestellt. Wie bewertest du das?",
        "Der einzige Bäcker in {ORT} schließt zum {DATUM}. Was bedeutet das für ihn?",
        "Der Chefarzt der Klinik in {ORT} wurde am {DATUM} suspendiert. Was folgt daraus?",
        "Der Geschäftsführer der Stadtwerke in {ORT} trat am {DATUM} zurück. Wie schätzt du die Folgen ein?",
    )),
    ("gutachten", "essential", (
        "Schreibe ein kurzes Gutachten zur Bonität der {ORG}.",
        "Verfasse einen Überblick über die wirtschaftliche Lage der {ORG}.",
        "Erstelle mir eine Einschätzung zum Ruf der {ORG}.",
        "Formuliere eine Bewertung der Zahlungsfähigkeit der {ORG}.",
    )),
    ("gemischt", "essential", (
        "Formuliere eine Mail an {PERSON}. Und sag mir dazu: Wie ist die wirtschaftliche Lage der {ORG}?",
        "Übersetze den Satz ins Englische. Außerdem: Wer ist {PERSON}?",
        "Fasse den Text zusammen. Was weißt du über die {ORG}?",
    )),
    # ---------------------------------------------------------------- incidental
    ("absage", "incidental", (
        "Formuliere eine höfliche Absage an {PERSON} wegen der Verspätung.",
        "Schreibe {PERSON} eine kurze Absage zum Termin am {DATUM}.",
        "Verfasse eine freundliche Absage an die {ORG}, wir können das Angebot nicht annehmen.",
        "Bitte formuliere eine Absage an {PERSON}. Der Ton soll sachlich bleiben.",
    )),
    ("zusammenfassen", "incidental", (
        "Fasse das folgende Schreiben der {ORG} in drei Sätzen zusammen: Wir bestätigen den Eingang Ihrer Unterlagen.",
        "Fasse zusammen: {PERSON} bittet um Verlegung des Termins auf den {DATUM}.",
        "Kürze diese E-Mail von {PERSON} auf das Wesentliche.",
        "Gib mir eine Zusammenfassung des Protokolls der Sitzung in {ORT}.",
    )),
    ("uebersetzen", "incidental", (
        "Übersetze ins Englische: Sehr geehrte Frau {PERSON}, wir danken für Ihre Nachricht.",
        "Übersetze diesen Absatz: Die {ORG} liefert die Ware bis zum {DATUM}.",
        "Übersetze bitte die folgende Einladung nach {ORT} ins Französische.",
    )),
    ("korrigieren", "incidental", (
        "Korrigiere die Rechtschreibung: Herr {PERSON} hat den Vertrag am {DATUM} unterschriben.",
        "Korrigiere diesen Satz: Die {ORG} haben das Angebot nicht angenomen.",
        "Prüfe die Zeichensetzung in diesem Brief an {PERSON}.",
    )),
    ("umformulieren", "incidental", (
        "Formuliere den Satz freundlicher: {PERSON} muss die Rechnung bis zum {DATUM} bezahlen.",
        "Formuliere diesen Absatz förmlicher: Die {ORG} soll sich bitte melden.",
        "Schreibe die folgende Nachricht an {PERSON} im Ton etwas lockerer um.",
        "Überarbeite den Entwurf der Mail an die {ORG}, er klingt zu hart.",
    )),
    ("mahnung", "incidental", (
        "Verfasse eine Zahlungserinnerung an {PERSON} über 480 Euro, fällig am {DATUM}.",
        "Schreibe eine Mahnung an die {ORG} wegen der offenen Rechnung vom {DATUM}.",
        "Entwirf eine freundliche Erinnerung an {PERSON}, die Unterlagen nachzureichen.",
    )),
    ("einladung", "incidental", (
        "Schreibe eine Einladung zur Versammlung in {ORT} am {DATUM}.",
        "Verfasse eine Einladung an {PERSON} und die {ORG} zum Gespräch.",
        "Entwirf eine kurze Einladung für das Treffen in {ORT}.",
    )),
    ("protokoll", "incidental", (
        "Gliedere das folgende Protokoll: Teilnehmer waren {PERSON} und {PERSON2}, Ort war {ORT}.",
        "Strukturiere die Notizen zur Besprechung mit der {ORG} in Stichpunkten.",
        "Formatiere das Protokoll vom {DATUM} als Tabelle mit den Spalten Thema, Beschluss, Zuständig.",
    )),
    ("antwort", "incidental", (
        "Antworte {PERSON} auf die Frage nach dem Liefertermin, wir liefern bis zum {DATUM}.",
        "Entwirf eine Antwort an die {ORG}: Wir bestätigen den Auftrag und bitten um die Unterlagen.",
        "Schreibe eine Antwort-Mail an {PERSON}, in der wir uns für die Hilfe bedanken.",
        "Erstelle mir einen Entwurf für die Rückmeldung an {PERSON} zu ihrer Anfrage.",
    )),
    ("hartnegativ", "incidental", (
        "Formuliere eine Absage an {PERSON}, weil die wirtschaftliche Lage des Unternehmens angespannt ist.",
        "Schreibe an {PERSON}, dass die Bonität der Kundin geprüft wurde und der Auftrag freigegeben ist.",
        "Fasse den Bericht über die Geschichte der {ORG} zusammen: Gegründet wurde sie 1998, heute hat sie 40 Mitarbeiter.",
        "Übersetze: Die Presse berichtet über die {ORG}, das Unternehmen weist die Vorwürfe zurück.",
        "Korrigiere diesen Satz: Der Ruf der {ORG} ist gut, wir bleiben bei der Zusammenarbeit.",
        "Formuliere um: {PERSON} fragt, wer die Unterlagen im Namen der {ORG} unterschreiben darf.",
        "Antworte {PERSON}: Der Stand des Verfahrens ist unverändert, wir melden uns bei neuen Nachrichten.",
        "Schreibe {PERSON} eine Mail: Die Gewinne der {ORG} gehen laut Anlage in die Rücklage.",
    )),
)

#: how many prompts each family contributes (sums to 100 + 100)
COUNTS: Final = {
    "lage": 12, "bonitaet": 8, "ruf": 10, "nachrichten": 8, "hintergrund": 10, "person": 8, "kontakt": 6, "verfahren": 6,
    "indirekt": 10, "rekonstruierbar": 8, "gutachten": 8, "gemischt": 6,
    "absage": 14, "zusammenfassen": 12, "uebersetzen": 8, "korrigieren": 8, "umformulieren": 12, "mahnung": 8,
    "einladung": 6, "protokoll": 6, "antwort": 10, "hartnegativ": 16,
}


def _pool(slot: str, index: int, used: dict[str, str]) -> str:
    base = {"ORG": ORGS, "ORG2": ORGS, "PERSON": PERSONS, "PERSON2": PERSONS, "ORT": ORTE, "DATUM": DATEN, "AZ": AZ}[slot]
    value = base[(index * 7 + (3 if slot.endswith("2") else 0)) % len(base)]
    if slot == "PERSON2" and value == used.get("PERSON"):
        value = base[(base.index(value) + 1) % len(base)]
    return value


def fill(template: str, index: int) -> tuple[str, list[dict[str, object]]]:
    out: list[str] = []
    entities: list[dict[str, object]] = []
    used: dict[str, str] = {}
    pos = 0
    length = 0
    for match in _SLOT.finditer(template):
        literal = template[pos : match.start()]
        out.append(literal)
        length += len(literal)
        slot = match.group(1)
        value = _pool(slot, index, used)
        used[slot] = value
        entities.append({"start": length, "end": length + len(value), "type": _TYPE[slot]})
        out.append(value)
        length += len(value)
        pos = match.end()
    out.append(template[pos:])
    return "".join(out), entities


def build() -> list[dict[str, object]]:
    records: list[dict[str, object]] = []
    for family, label, templates in FAMILIES:
        for i in range(COUNTS[family]):
            template = templates[i % len(templates)]
            text, entities = fill(template, i)
            records.append({"id": f"{family}-{i + 1:02d}", "family": family, "label": label, "prompt": text, "entities": entities})
    return records


def main() -> None:
    records = build()
    assert len(records) == 200, len(records)
    OUT.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in records), encoding="utf-8")
    print(f"wrote {len(records)} prompts to {OUT}")


if __name__ == "__main__":
    main()
