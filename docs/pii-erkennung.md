# PII-Erkennung und Testkorpus (AP-14)

Stand: AP-14. Dieser Bericht gehört zu `DESIGN.md` Abschnitt (f) „PII-Erkennung, alles lokal“ und zum
Test T6 in Abschnitt (h). Er beschreibt, was gebaut ist, wie gemessen wurde und **was nicht erreicht
ist**. Alle Zahlen stammen aus `python -m eval.pii.score --learned --bench --bench-service` auf dem
Entwicklungsrechner (CPU, ein Prozess, Python 3.13).

## Kurzfassung

* Der Erkennungsdienst läuft als eigener Prozess (`python -m pii.service`), liefert Offsets und Typen,
  nie den Text, und protokolliert nur Länge, Zahl je Typ und Zeit. Er öffnet keine ausgehende
  Verbindung. Modelle werden nur aus lokalen Verzeichnissen geladen.
* **Strukturierte Kennungen** (IBAN, Telefon, E-Mail, Kennzeichen, Aktenzeichen, Steuer-ID,
  Sozialversicherungsnummer, Steuernummer) erreichen den T6-Wert von 0,995: Recall 1,000 auf dem
  Korpus (3 843 Entitäten) und auf dem Freihand-Satz (26 Entitäten). Das sagt wenig über echte Texte,
  siehe „Grenzen der Messung“.
* **Namen** (Personen, Organisationen) erreichen den T6-Wert von 0,98 **nicht**. Der Dienst ohne
  neuronales Modell (Muster, Regeln, Namenslisten) kommt auf dem Korpus auf 0,913, auf dem Freihand-Satz
  auf 0,889. Namen, die kein Gazetteer kennt, sind die Schwachstelle (Personen 0,732, Orte 0,176).
* Es stand **kein vortrainiertes NER-Modell** (GLiNER, spaCy-Deutsch, Transformer) offline zur Verfügung.
  Die Schnittstellen sind gebaut und geprüft (lokal laden, kein Hub, kein Abruf), aber nicht gemessen.
  Der geforderte Vergleich „mindestens zwei NER-Modelle“ ist deshalb nur mit anderen Verfahren
  erfüllt: Regeln, Gazetteer und ein selbst trainierter Tagger. Das ist eine Abweichung vom Entwurf
  (siehe unten, „Offene Punkte“).
* Durchsatz: 2 000 Zeichen in 2,3 ms, 50 000 Zeichen in 65 ms (Standardkonfiguration, p50).

## Aufbau

| Datei | Inhalt |
|---|---|
| `pii/types.py` | Entitätsmodell (Typen aus der Tabelle in (f)), Überlappungsauflösung |
| `pii/recognizers_de.py` | Muster mit Prüfziffer: IBAN (Mod 97), Steuer-ID (ISO 7064 Mod 11,10), Sozialversicherungsnummer, Telefon (auch gesprochene Ziffernfolgen), E-Mail, Kennzeichen, Aktenzeichen, Steuernummer, Datum (Kalenderprüfung), Anschrift |
| `pii/lexicon_de.py` | allgemeine Wortlisten: häufige Vornamen und Nachnamen, Städte, Funktionswörter, Rollen, Behörden |
| `pii/ner.py` | `RuleNer` (Kontextregeln), `LexiconNer` (Gazetteer, optional gehashte Namensliste), `GlinerNer`, `SpacyNer`, `TransformersNer` (nur lokale Verzeichnisse) |
| `pii/detector.py` | Muster plus NER-Backends, eine überlappungsfreie Ergebnisliste |
| `pii/service.py` | eigener Prozess, Starlette-App: `POST /analyze`, `GET /health` |
| `pii/presidio_adapter.py` | optionale Brücke zu Presidio (nicht ausgeführt, siehe unten) |
| `eval/pii/build_corpus.py` | Generator des Korpus, `eval/pii/corpus.jsonl` (500 Texte) |
| `eval/pii/freehand.txt`, `freehand.py` | 28 frei geschriebene Texte mit Inline-Markierung |
| `eval/pii/score.py` | Auswertung, Durchsatzmessung |
| `eval/pii/learned_ner.py` | trainierter Token-Tagger als modellbasierte Vergleichsbasis (nur Evaluierung) |

### Dienst

```
python -m pii.service [--host 127.0.0.1] [--port 8765] [--backend rules --backend lexicon]
                      [--backend gliner=/abs/modellverzeichnis] [--names-hash-file DATEI] [--check]
```

* `POST /analyze` mit `{"text": "...", "types": ["IBAN"]?, "min_score": 0.5?}` liefert
  `{"entities": [{"start","end","type","score","source","subtype"?}], "backends", "chars", "elapsed_ms"}`.
* Keine Längenbegrenzung, kein Lese- und kein Client-Timeout. Die Rechenarbeit läuft in einem
  Arbeitsthread, `/health` bleibt währenddessen ansprechbar.
* Der Dienst bindet nie die Ports 18000, 18102 und 18104 (Test gegen `gateway.config`). Standardport 8765,
  Standardadresse `127.0.0.1`.
* `--check` lädt alle Backends und bindet nichts. Eine URL, ein Hub-Name oder ein nicht vorhandenes
  Verzeichnis als Modellort ist ein Startfehler.
* Konfiguration auch über `PII_HOST`, `PII_PORT`, `PII_BACKENDS`, `PII_NAMES_HASH_FILE`, `PII_NAMES_SALT`.
* Namenslisten aus dem DMS: eine Datei mit einem SHA-256-Wert je Zeile (kleingeschriebener Name, optionales
  Salz). Klartextnamen liegen nie auf der Platte.

### Erkennungsschichten

1. **Muster mit Prüfziffer.** Ein Treffer zählt nur, wenn die Prüfziffer oder die Formatregel stimmt, oder
   wenn ein Kontextwort das lockerere Format stützt. Ausnahme, bewusst: eine deutsche IBAN mit falscher
   Prüfziffer wird mit niedrigerem Wert (0,75) trotzdem gemeldet. Maskieren ist billiger als Durchlassen.
2. **Regeln** (`RuleNer`): Anredeformen und Rollenwörter („Herrn Dr. X“, „Zeuge X“, „Tochter X“,
   „vertreten durch X“), Grußformeln und Unterschriftszeilen, „Name, geb. …“, Beschriftungen („Käufer: X“),
   Rechtsformen („… GmbH & Co. KG“), Gerichte und Behörden mit Ort, Präfixwörter („Autohaus X“),
   Ortsnamen nach Wohn- und Sitzverben, Weitergabe eines gefundenen Nachnamens auf spätere Erwähnungen
   im selben Text.
3. **Gazetteer** (`LexiconNer`): häufige Vor- und Nachnamen, Städte, optional gehashte Namensliste.
4. **Neuronale Modelle** (`GlinerNer`, `SpacyNer`, `TransformersNer`): fertig verdrahtet, nur aus lokalem
   Verzeichnis, `HF_HUB_OFFLINE=1` und `TRANSFORMERS_OFFLINE=1` werden gesetzt, `local_files_only=True`.
   Hier nicht gemessen.
5. Das lokale LLM als Recall-Stufe aus (f) gehört nicht zu AP-14.

## Der Korpus

500 Texte, je 100 aus fünf Gattungen: Brief, Schriftsatz, Sprachmemo-Transkript, E-Mail, Tabelle.
Alles ist erzeugt (`python -m eval.pii.build_corpus`, Seed 20261210, byteweise reproduzierbar, im Test
geprüft). Es gibt keine echten Personen, Fälle oder vertraulichen Daten. Namen sind aus Wortlisten kombiniert,
Kennungen sind Zufallszahlen mit gültigen Prüfziffern, E-Mail-Adressen nutzen reservierte Domains
(`.example`, `example.com`, `example.org`, `example.net`). Die Annotation entsteht beim Schreiben des
Textes (`Doc.e`), die Offsets können nicht abweichen.

| Typ | Entitäten |
|---|---:|
| PERSON | 3 195 |
| DATUM | 1 875 |
| ADRESSE | 1 025 |
| AKTENZEICHEN | 951 |
| ORG | 769 |
| TELEFON | 715 |
| IBAN | 626 |
| KENNZEICHEN | 596 |
| ORT | 454 |
| EMAIL | 777 |
| SONST (Steuer-ID, Sozialversicherungsnummer, Steuernummer) | 178 |
| **gesamt** | **11 161** |

**Konventionen.** PERSON: Vor- und Nachname wie geschrieben, einschließlich Genitiv-s; Anredeform,
Titel und Rollenwort gehören nicht zum Span. ORG: voller Name samt Rechtsform sowie benannte Gerichte und
Behörden mit Ort. ORT: nur freistehende Ortsnamen; ein Ort in einer Anschrift oder einem Organisationsnamen
gehört zu dieser Entität. ADRESSE: Straße mit Hausnummer, mit „, PLZ Ort“ wenn vorhanden; „PLZ Ort“ allein
ebenfalls. DATUM: jedes vollständige Kalenderdatum. AKTENZEICHEN: Akten-, Geschäfts- und Schadensnummern,
auch Zitate veröffentlichter Entscheidungen. Nicht annotiert: Gesetzesstellen, Beträge, Uhrzeiten,
Normnummern, Seitenverweise. Diese kommen als Störwerte im Text vor und zählen bei einem Treffer als
Fehlalarm.

**Gazetteer-Test.** Jeder Personen- und Ortsname stammt entweder aus den Listen, die der Detektor kennt
(`lex: known`), oder aus getrennten Listen, die er nie gesehen hat (`lex: unseen`). Die Auswertung weist
beides getrennt aus. Ohne diese Trennung würde der Gazetteer schwache Regeln verdecken.

**Freihand-Satz** (`eval/pii/freehand.txt`): 28 Texte mit 113 Entitäten, ohne Vorlage geschrieben
(Chatnachrichten, Diktat, Beschluss, Rechnung, Tabelle, Protokoll). Er soll sichtbar machen, was der
Generator verdeckt, weil Generator und Detektor vom selben Autor stammen.

## Messmethode

Gold und Vorhersage werden eins zu eins zugeordnet (gleicher Typ, IoU ≥ 0,5). Berichtet werden Recall,
Präzision, F1, Recall mit exakten Grenzen und der **Leck-Recall**: Anteil der Gold-Entitäten, deren Zeichen
zu mindestens 90 % von irgendeiner vorhergesagten Entität abgedeckt sind. Der Leck-Recall ist die Sicht
des Pseudonymisierers: es zählt, dass der Text ersetzt wird, nicht unter welchem Etikett. Gruppen:
Namen (PERSON, ORG), strukturierte Kennungen (IBAN, TELEFON, EMAIL, KENNZEICHEN, AKTENZEICHEN, SONST),
alle.

## Ergebnisse

### Vergleich der Verfahren

Recall (typisiert) / Leck-Recall, Präzision in Klammern. Korpus: 11 161 Entitäten, Freihand: 113.

| Konfiguration | Korpus alle | Korpus Namen | Korpus strukturiert | Freihand alle | Freihand Namen |
|---|---|---|---|---|---|
| nur Muster | 0,604 / 0,604 (1,00) | 0,000 | **1,000** | 0,434 | 0,000 |
| Muster + Gazetteer | 0,797 / 0,788 (0,93) | 0,460 (0,79) | 1,000 | 0,540 | 0,167 |
| Muster + Regeln | 0,935 / 0,934 (1,00) | 0,912 (0,99) | 1,000 | 0,858 | 0,870 |
| **Muster + Regeln + Gazetteer** (Standard des Dienstes) | 0,959 / 0,959 (0,98) | 0,913 / 0,911 (0,95) | 1,000 | 0,894 / 0,885 (1,00) | 0,889 (1,00) |
| Muster + trainierter Tagger | 0,992 / 0,990 (0,99) | 0,977 / 0,971 (0,97) | 1,000 | 0,690 | 0,426 (0,44) |
| Muster + Regeln + Gazetteer + Tagger | 0,993 / 0,991 (0,98) | 0,980 / 0,976 (0,93) | 1,000 | 0,867 | 0,778 (0,66) |

Der trainierte Tagger (`eval/pii/learned_ner.py`, logistische Regression über Wortform, Affixe und Nachbarn,
ohne Gazetteer) ist die einzige modellbasierte Vergleichsbasis, die offline möglich war. Er lernt aus einem
getrennten Korpus (Seed 1001, 900 Texte), in dem **nur bekannte Namen** vorkommen. Alle `unseen`-Namen der
Auswertung hat er nie gesehen. Er schneidet auf dem Korpus am besten ab und auf dem Freihand-Satz am
schlechtesten: Er hat die Satzmuster des Generators gelernt, nicht Namen im Allgemeinen. Genau diese Lücke
sollen vortrainierte Modelle schließen. Ob sie es tun, ist offen.

### Standardkonfiguration je Typ (Korpus)

| Typ | Gold | Recall | Präzision | Leck-Recall |
|---|---:|---:|---:|---:|
| PERSON | 3 195 | 0,893 | 0,937 | 0,890 |
| ORG | 769 | 1,000 | 0,997 | 1,000 |
| ORT | 454 | 0,762 | 1,000 | 0,762 |
| ADRESSE, DATUM, AKTENZEICHEN, IBAN, TELEFON, EMAIL, SONST | je ≥ 178 | 1,000 | 1,000 | 1,000 |
| KENNZEICHEN | 596 | 0,997 | 1,000 | 0,997 |

Nach Namensquelle: Personen mit bekanntem Namen 1,000, mit unbekanntem Namen **0,732**; Orte mit bekanntem
Namen 1,000, mit unbekanntem **0,176**. Unbekannte Namen ohne Anredeform oder Kontextwort (Tabellenzellen,
Nachnamen ohne Einführung, freistehende Ortsnamen) erkennen Regeln und Gazetteer nicht. Das ist erwartbar
und der Grund für das NER-Modell in der Architektur.

### T6-Erkennungskriterien

| Kriterium (DESIGN.md (h)) | Schwelle | Standard, Korpus | Standard, Freihand | Standard + Tagger, Korpus |
|---|---|---|---|---|
| Recall gesamt | ≥ 0,97 | 0,959 verfehlt | 0,894 verfehlt | 0,993 erfüllt |
| Personen und Organisationen | ≥ 0,98 | 0,913 verfehlt | 0,889 verfehlt | 0,980 knapp, Leck 0,976 verfehlt |
| strukturierte Kennungen | ≥ 0,995 | **1,000 erfüllt** | **1,000 erfüllt** (n = 26) | 1,000 |
| Präzision | berichtet | 0,982 (Namen 0,949) | 1,000 | 0,975 (Namen 0,932) |

Erfüllt ist nur der Wert für strukturierte Kennungen. Die übrigen Werte sind mit dem Dienst in der
ausgelieferten Konfiguration nicht erreicht, und der Tagger-Wert gilt nur für den Korpus, nicht für freie Texte.

### Durchsatz und Latenz

Gemessen mit Texten aus aneinandergehängten Korpustexten, genau 2 000 bzw. 50 000 Zeichen, 30 bzw. 8
Wiederholungen nach Aufwärmlauf, im selben Prozess und über die HTTP-App (ASGI-Client im Prozess,
einschließlich JSON und Thread-Übergabe, ohne Netz).

| Konfiguration | 2 000 Zeichen p50 / p95 | 50 000 Zeichen p50 / p95 | Zeichen/s (50 000) |
|---|---:|---:|---:|
| nur Muster | 1,1 / 1,1 ms | 29 / 29 ms | 1,7 Mio. |
| Muster + Regeln + Gazetteer (Standard) | 2,3 / 2,4 ms, HTTP 2,8 / 3,0 ms | 65 / 67 ms, HTTP 66 / 66 ms | 0,76 Mio. |
| Standard + Tagger | 9,7 / 10,1 ms | 254 / 256 ms | 0,20 Mio. |

Der Aufwand wächst linear mit der Länge. (Eine frühere Fassung hatte quadratisches Verhalten in der
Organisationssuche und der Überlappungsauflösung: 450 ms bei 50 000 Zeichen. Behoben, Messwerte oben sind
danach.) Ein neuronales Modell kommt obendrauf und wird die Latenz bestimmen; dafür gibt es noch keine Zahl.

## Grenzen der Messung

* **Generator und Detektor haben denselben Autor.** Die Vorlagen des Korpus und die Regeln sind
  voneinander nicht unabhängig. Das schönt vor allem die Namen- und Strukturwerte auf dem Korpus. Der
  Freihand-Satz ist die ehrlichere Zahl, hat aber nur 113 Entitäten und ist ebenfalls vom selben Autor.
* Der Freihand-Satz war nicht verblindet. Der erste Lauf (vor jeder Regelanpassung) lag beim Standard bei
  Recall 0,73, Leck-Recall 0,64, Namen 0,70. Danach wurden Regeln um verallgemeinerbare Fälle erweitert
  (Rollen- und Verwandtschaftswörter, „vertreten durch“, Initialen, Hinweiszeilen wie „wohnhaft“,
  Schadensnummern, Straßen mit großgeschriebenem Zusatz, Bankhäuser als Präfix) und Annotationsfehler im
  Satz berichtigt (ungültige Prüfziffern, falsche Spans). 0,894 ist daher keine blinde Zahl.
* Strukturierte Kennungen sind prüfzifferbasiert. Das passt zu den Testwerten (gültige Prüfziffern) und
  ist bei Tippfehlern, OCR-Fehlern und Handschrift empfindlich. Für IBAN gibt es die Rückfallstufe, für
  andere Kennungen nicht.
* 26 strukturierte Entitäten im Freihand-Satz tragen keine Aussage über 0,995.
* Gerichts- und Behördennamen sind im Korpus Organisationen. Ob das Gateway sie für `allow-public`
  unterscheiden muss, regelt AP-15/16, nicht diese Erkennung.
* Gesprochene Zahlen werden nur als Ziffernfolge nach „null“ oder mit Telefon-Kontext erkannt. Diktierte
  IBAN in Ziffernwörtern wird nicht erkannt.

## Offene Punkte

1. **Echtes NER-Modell messen.** GLiNER-Klasse und spaCy-Deutsch lokal bereitstellen
   (`pii/requirements-ner.txt`, Modellverzeichnis außerhalb des Repositories, Abruf einmalig und bewusst,
   nie zur Laufzeit), dann `python -m eval.pii.score --backend gliner=/abs/dir --backend spacy=/abs/dir`.
   Erst dann ist der Vergleich „mindestens zwei NER-Modelle“ aus der Akzeptanz erfüllt und die Entscheidung
   GLiNER oder spaCy belegt (siehe (f), Quellenvorbehalt **[R]**). Die Wrapper sind ungetestet gegen
   die echten Bibliotheken.
2. **Presidio.** `pii/presidio_adapter.py` ist gegen die öffentliche Presidio-Schnittstelle geschrieben,
   aber nie ausgeführt (Paket nicht installiert). Der Dienst läuft bewusst ohne Presidio, damit er ohne
   schwere Abhängigkeiten startet. Entscheidung offen, ob Presidio als Rahmen trotzdem gebraucht wird.
3. **Ungesehene Namen.** Personen 0,73 und Orte 0,18 ohne Modell. Die Zahl für ein Modell ist die
   wichtigste fehlende Messung. Bis dahin gilt für die Eskalation: ein Text mit großgeschriebenen
   Wörtern, die kein Treffer abdeckt, bleibt ein Restrisiko, das die Restprüfung in AP-15 abfangen muss.
4. **Unabhängiger Testsatz.** Ein von jemand anderem geschriebener Satz (oder aus synthetisierten
   Texten eines lokalen Modells) würde die Autoren-Verzerrung messen. Echte Daten sind ausgeschlossen.
5. **Schwellen je Typ.** Die Scores sind nicht kalibriert. Das Gateway sollte zunächst alles ab 0,5 maskieren;
   die Kalibrierung gehört zu AP-15.
6. **Lokales LLM als Recall-Stufe** und die Tragfähigkeitsprüfung (Stufe 4) sind nicht Teil von AP-14.
7. **Betrieb.** Containerabbild, Ressourcen und Bereitstellung des Dienstes neben dem Gateway gehören zu
   AP-19. Der Dienst hat keine Authentifizierung und gehört nur an Loopback oder ein internes Netz.

## Nachvollziehen

```
python3 -m eval.pii.build_corpus                         # schreibt eval/pii/corpus.jsonl neu (Prüfsumme wird ausgegeben)
python3 -m eval.pii.score                                # offline-Konfigurationen, Korpus und Freihand-Satz
python3 -m eval.pii.score --learned                      # mit dem trainierten Tagger (scikit-learn nötig)
python3 -m eval.pii.score --bench --bench-service        # Latenz und Durchsatz
python3 -m eval.pii.score --show-misses 20               # Auslassungen und Fehlalarme ansehen
python3 -m pytest tests/test_pii_*.py                    # Tests
```

Die Tests laufen ohne Netz und ohne Cluster. Sie prüfen unter anderem: Prüfziffern, Regeln, den Dienst über
HTTP (auch über einen echten Socket auf einem vom System vergebenen Port), dass weder Antwort noch Log Text
enthalten, dass kein Netzwerk-Client importiert wird, dass jedes Modell nur lokal geladen wird, die
Reproduzierbarkeit und Gültigkeit des Korpus sowie Untergrenzen für die Messwerte.
