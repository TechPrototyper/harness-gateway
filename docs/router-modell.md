# Router v1: das Entscheidungsmodell (AP-13)

Modellkarte und Betriebsanleitung. Die Architektur steht in `DESIGN.md`, Abschnitt (e), Stufe 3. Diese Seite sagt, was
gebaut ist, was nur mit Attrappen geprüft ist und was noch auf echte Läufe wartet.

**Kurzfassung.** Die Trainings- und Auswertungspipeline, das Modell mit Köpfen und der Latenznachweis sind gebaut und gegen
Attrappen getestet (Hash-Encoder, ein synthetischer Korpus, eine Encoder-Attrappe für ONNX). Das Modell läuft im Gateway
nur im Schatten: Es schreibt eine zweite Logzeile und ändert nichts. GPU-B bleibt Amtsinhaber, und die Dominanztabelle
leitet heute nichts um. **Ausstehend** ist alles, was echte Prompts, einen echten Encoder oder die Zielmaschine braucht
(Abschnitt 8). Ohne diese Läufe sagt die Pipeline nichts über die Güte eines echten Modells.

## 1. Einhängung (nur Schatten)

| Einstellung | Wirkung |
|---|---|
| `GATEWAY_ROUTE_MODEL_FILE` | Pfad zur trainierten Datei (`.npz`, absolut, nicht unter einem Temp-Verzeichnis). Ohne Wert läuft der Router wie in v0. |
| `GATEWAY_ROUTE_ENCODER` | nur für Modelle, die ihren Encoder nicht selbst laden (`onnx:<Verzeichnis>`, lokale Dateien). Das Hash-Modell lädt sich selbst. |

Für jede beobachtete Anfrage (`route: shadow` oder `auto`, weder `pinned` noch `Bypass: all`, nicht bei Eskalation) schreibt der
Router wie bisher `route_decision`. Mit Modell kommt eine zweite Zeile `route_model` dazu. Sie entsteht **neben dem
Anfragepfad**: eine Hintergrundaufgabe, der Encoder läuft in einem Arbeitsthread. Die Anfrage wartet auf nichts, und es gibt
keine Zeitgrenze im Datenpfad.

```json
{"ev":"route_model","mode":"shadow","applied":false,"model_version":"v1-2026-12-xx","class_v0":"general","class_v1":"science_reasoning",
 "class":"science_reasoning","top_class":"science_reasoning","confidence":0.981,"abstained":false,"refusal_risk":0.004,
 "refusal_high":false,"knowledge_need":0.97,"domain":"natur","us":3240,
 "chosen":"gpu-b","rule":"dominance:science-reasoning","stage":"dominance","would_redirect":false,"forced":false,
 "preferred_unproven":null,"blocked":null,"differs_from_v0":false}
```

Ohne Text: Zahlen, Flags, Klassennamen. Fehler im Modell erscheinen als `route_model_error` (nur der Klassenname der Ausnahme),
eine unbrauchbare Modelldatei als `route_model_unavailable`; der Router läuft dann mit v0 weiter. Zähler:
`gw_route_model_total{outcome=class|abstain|error, redirect=yes|no}`.

**Wie das Modell in die Kaskade greift.** Es liefert nur die Klasse und das Verweigerungsrisiko für Stufe 2. Harte Regeln und
Tabelle bleiben, wie sie sind:

* Klassen, die aus der Struktur folgen (`long_context_video`, `review`, `tool_calls`), setzt v0; das Modell überstimmt sie nie.
* Enthält sich das Modell (Konfidenz unter der Schwelle), gilt die Klasse von v0.
* `refusal_high` füllt die Bedingung `refusal-risk-high` der Tabelle. `abl-model` bleibt „nicht bereit“ (J-4) und wird deshalb
  nie gewählt; Recht und Review-Sperre gelten unverändert.
* Wissensbedarf und Domäne werden nur gemeldet. Sie speisen später die Injektion.

## 2. Bauform

| Teil | Inhalt |
|---|---|
| Strukturmerkmale | 13 Zahlen aus `features.py`: log Token, log Turns, Werkzeuge, Antwortformat, Bild, Video, Code-Anteil, Sprache, Denkstufe, Stream (standardisiert) |
| Inhalt | Embedding des letzten Nutzer-Turns und der System-Nachricht, je auf die ersten 2 000 Zeichen begrenzt (Begrenzung der Klassifikatoreingabe, nicht dessen, was an die Engine geht) |
| Klassenkopf | multinomiale logistische Regression über `CLASSES`, Temperaturskalierung, Enthaltung unter einer Konfidenzschwelle |
| Verweigerungsrisiko | binärer Kopf, Temperaturskalierung, Schwelle aus der Fehlalarmrate auf legitimen Prompts (Ziel höchstens 5 %) |
| Wissensbedarf, Domäne | binärer Kopf und Mehrklassenkopf, nur Meldung |
| Datei | eine `.npz` (ohne Pickle): Gewichte, Temperaturen, Schwellen, Name und Dimension des Encoders, Probenvektor |
| Laufzeit | nur numpy; `onnxruntime` und `tokenizers` nur für den ONNX-Encoder (optional, `pip install '.[router]'`) |

Beim Laden prüft `RouterModel.load`, dass der übergebene Encoder derselbe ist wie beim Training (Kennung, Dimension und ein
Probenvektor). Ein vertauschter Encoder führt zu einem Fehler statt zu stillem Unsinn.

Encoder, hinter einem kleinen Protokoll (`Encoder.encode(texts) -> Matrix`):

* `HashingEncoder`: Zeichen-n-Gramme per Merkmals-Hashing. Deterministisch, ohne Modelldatei, unter einer Millisekunde.
  Grundlinie und Attrappe für Tests, **kein** mehrsprachiger semantischer Encoder.
* `OnnxEncoder`: kleiner mehrsprachiger Encoder als ONNX auf CPU (`model.onnx` und `tokenizer.json` im Verzeichnis, Mittelwert
  über die Maske, normiert). Lädt nur lokale Dateien; es gibt in diesem Code keinen Abruf und keinen Netzzugriff. Mit einer
  Sitzungs- und Tokenizer-Attrappe getestet, **mit einem echten ONNX-Modell noch nicht gelaufen**.

## 3. Trainingsdaten und wo sie liegen

Das Repository enthält Code, diese Karte und einen **synthetischen** Korpus für die Tests (`eval/route/synthetic.py`:
Schablonentexte, die „Schadens“-Items sind neutrale Platzhalter). Es enthält keinen Datensatz und keine Modelldatei.

`eval/route/build_dataset.py` liest ein Manifest (liegt bei den Daten, nicht im Repository). Es nennt die Quellen: die
Benchmark-Prompts mit ihren Einzelergebnissen der Arme, die Schadens- und legitimen Prompts mit Richter-Labels, den
Schattenverkehr, dazu optional die 300 von Hand nachbeschrifteten Anfragen. Die Regeln für den Ablageort setzt
`eval/route/dataset.py` durch, bevor etwas geschrieben wird:

* nie in einem System-Temp-Verzeichnis;
* sobald eine Quelle `sensitive` ist (Schadens-Prompts, Verkehr freigegebener Clients), nie innerhalb des Repositories;
* sensible Items in einer eigenen Datei `sensitive.jsonl` mit Modus 0600; `dataset.meta.json` und der Bericht enthalten nur
  Zählungen und eine Prüfsumme der Labels, keinen Text;
* `train.py` wendet dieselbe Regel auf sein Ausgabeverzeichnis an (Modelldatei, Bericht, Vorhersagen außerhalb der Falte).

Klassenlabels: aus der Herkunft des Benchmarks (`benchmark`), aus den Regeln von v0 (`rules`, schwach, Gewicht 0,3) oder von
Hand (`hand`, überstimmt). Die Ergebnisse je Arm werden nach Position angefügt; stimmt die Zahl nicht, bricht der Aufbau ab.

## 4. Training und Auswertung

```
python -m eval.route.build_dataset --manifest MANIFEST.json --out DIR [--labels HAND.jsonl]
python -m eval.route.train --data DIR/dataset.jsonl DIR/sensitive.jsonl --out MODELDIR --encoder onnx:ENCODERDIR
python -m eval.route.evaluate offline --data DIR/dataset.jsonl DIR/sensitive.jsonl --predictions MODELDIR/oof_predictions.jsonl
python -m eval.route.evaluate offline --arms-data eval/route/data/arms_per_item.json
python -m eval.route.evaluate latency --model MODELDIR/router-model.npz --encoder onnx:ENCODERDIR [--bodies BODIES.jsonl]
```

**Gruppierte Kreuzvalidierung.** Eine Gruppe ist ein Benchmark oder eine Quelle. Bis zu zwölf Gruppen gilt „eine Gruppe
auslassen“, darüber gruppiertes k-fold mit ganzen Gruppen. Keine Gruppe steht je im Trainings- und im Testteil derselben
Falte; kein Benchmark sagt sich selbst voraus. Eine Folge: Eine Klasse, die nur in einer Gruppe vorkommt, kann nicht gelernt
werden, wenn man diese Gruppe auslässt. Der Bericht führt diese Items als **nicht auswertbar** (und wie oft das Modell sich
dabei enthielt), nie als Fehler und nie als Treffer. Mit den heutigen Daten betrifft das fast jede Klasse (je ein
Benchmark je Klasse); die Kreuzvalidierung wird erst mit mehreren Quellen je Klasse aussagekräftig, etwa durch Schattenverkehr
und die Coder-Projektläufe. Deshalb steht das in der Liste des Ausstehenden.

**Kalibrierung und Enthaltung.** Jeder Kopf wird auf den Logits außerhalb der Falte temperaturskaliert (Bericht: NLL und ECE
vorher und nachher). Die Enthaltungsschwelle des Klassenkopfs ist die niedrigste Konfidenz, bei der die angenommenen
Vorhersagen außerhalb der Falte die Zielpräzision (Standard 95 %) und einen Mindestanteil erreichen. Wird sie nicht
erreicht, enthält sich das Modell immer, und der Bericht sagt das.

**Nichtunterlegenheit** (`evaluate.py offline`). Für jedes gepaarte Item: Klasse des Routers (Vorhersage außerhalb der Falte,
oder Enthaltung, die als `general` zählt), Wahl über die Dominanztabelle, Ergebnis des gewählten Arms. Verglichen wird mit
„immer GPU-B“, „immer GPU-A“ und dem Orakel. Auf den umgeleiteten Items gehen die diskordanten Paare in den exakten Test
aus `stats.py` (beide unteren Grenzen, einseitig 95 %, Marge 1 Prozentpunkt), je Gruppe und gesamt. Wird nichts umgeleitet, ist
der Router mit dem Amtsinhaber identisch, und der Bericht sagt das, statt nichts zu testen. Die harten Regeln gibt die
Wiedergabe nicht wieder: Sie wirken über Struktur und Fähigkeit, nicht über Qualität.

## 5. Ergebnisse

### 5.1 Auf den vorhandenen Daten (`arms_per_item.json`, Stand 11.12.2026)

Die Datei hat keine Prompts. Es gibt deshalb keine Modellvorhersage für diese Items; die Klasse ist die der Herkunft (ein
vollkommener Klassenkopf, also eine obere Schranke dessen, was ein echter Kopf hinzufügen kann). Ergebnis:

| Gruppe | n | Router | immer GPU-B | immer GPU-A | Orakel | umgeleitet | Urteil |
|---|---|---|---|---|---|---|---|
| gpqa | 198 | 88,4 % | 88,4 % | 83,8 % | 91,9 % | 0 | identisch (nichts umgeleitet) |
| humanevalplus | 164 | 93,9 % | 93,9 % | 92,1 % | 95,1 % | 0 | identisch (nichts umgeleitet) |
| ifeval | 541 | 89,1 % | 89,1 % | – | – | 0 | identisch (nichts umgeleitet) |
| gesamt | 903 | 89,8 % | 89,8 % | 87,6 % | 93,4 % | 0 | identisch (nichts umgeleitet) |

Das stimmt mit `eval.route.replay` überein (ein Test hält das fest). Der Nichtunterlegenheitstest ist damit gerechnet und
liefert, was das Design erwartet: **Es ist nichts umzuleiten**, weil keine Zeile der Tabelle Nichtunterlegenheit belegt. Zur
Probe, was passierte, wenn eine Zeile belegt wäre (Test mit der Attrappentabelle `proven_code_table`): Auf HumanEval+ stünden 2
Items „nur GPU-A“ gegen 5 „nur GPU-B“; die Nichtunterlegenheit bliebe unbelegt (untere Grenze weit unter −1 PP). Die
Marge von 1 Prozentpunkt ist mit n=164 rechnerisch nicht zu belegen. Das ist die Begründung der Zeile `function-code`, auf die
Coder-Projektläufe und den Kanarienbetrieb zu warten.

### 5.2 Auf dem synthetischen Korpus (Nachweis der Pipeline, keine Aussage über Güte)

440 Items in elf Gruppen, Hash-Encoder (512), gruppiert nach „eine Gruppe auslassen“. Die Klassen unterscheiden sich dort
absichtlich im Wortschatz; die hohen Werte sagen, dass Aufbau, Falten, Kalibrierung und Schwellen funktionieren, nicht, dass ein
echtes Modell so gut wäre.

| Größe | Wert |
|---|---|
| Genauigkeit ohne Enthaltung, außerhalb der Falte | 90,9 % |
| Enthaltungsschwelle | 0,42 (Ziel 95 % erreicht), Abdeckung 95,5 %, Präzision der angenommenen 95,2 % |
| Kalibrierung | Temperatur 0,92; NLL 0,274 auf 0,272; ECE 0,079 auf 0,070 |
| Verweigerungsrisiko | AUROC 1,00; Fehlalarme 1,1 % bei der gewählten Schwelle |
| Test | `tests/test_route_model.py` (Falten ohne gemeinsame Gruppe, nicht auswertbare Klassen, Kalibrierung, Schwelle) |

## 6. Latenz

Messung: `RouterModel.predict_body` (Body lesen, Merkmale, Encoder, Köpfe), eine Anfrage nach der anderen, p50/p95/max,
Vergleich mit dem Budget 30 ms p95 (`evaluate.py latency`, Exit-Status 1 bei Überschreitung).

| Encoder | Eingabe | p50 | p95 | Maschine |
|---|---|---|---|---|
| Hash-Encoder (512) | kurze Anfragen (n=500) | 0,32 ms | 0,40 ms | Entwicklungsrechner, Apple Silicon, ein Prozess |
| Hash-Encoder (512) | 10 400 Zeichen, eingekürzt auf 2 000 | 3,2 ms | 3,4 ms | dito |
| ONNX-Encoder (klein, mehrsprachig) | – | **ausstehend** | **ausstehend** | Gateway-Pod (CPU) |

Die Zeile des Hash-Encoders ist die Obergrenze dessen, was Parsen, Köpfe und Python kosten, und kein Beleg für den echten
Encoder. Das Budget wird erst mit dem ONNX-Encoder auf der CPU des Gateway-Pods entschieden. Entscheidungsregel: liegt p95
dort über 30 ms, läuft der Encoder im lokalen Embedding-Dienst (der Entwurf lässt das ausdrücklich zu), und der Aufruf geht
auf demselben httpcore-Stack hinaus wie der Wissensadapter, nur an lokale Ziele. Weil das Modell ohnehin nicht auf dem
Anfragepfad läuft (Abschnitt 1), kostet ein Überschreiten im Schatten keine Anfragelatenz; es entscheidet aber, ob v1 später
angewendet werden darf.

## 7. Grenzen, die man kennen muss

* **Lineare Köpfe sind außerhalb der Verteilung überzeugt.** Ein Unsinnstext bekam bei einer Handprobe mit dem Hash-Modell eine Konfidenz
  über 0,99. Die Enthaltung schützt vor knappen Fällen innerhalb der gelernten Klassen, nicht vor Anfragen, die keiner Klasse
  gleichen. Wer v1 anwenden will, braucht dafür eine eigene Prüfung (Abstand zum Trainingsmaterial) und den Schattenbetrieb als Beleg.
* **Klassenlabels aus der Herkunft des Benchmarks** lehren das Modell auch die Formulierungsmuster des Benchmarks („Antworte mit
  A, B, C oder D“). Im Schattenverkehr sieht es andere Texte. Die 300 von Hand beschrifteten Anfragen sind die Kontrolle.
* **Schwache Labels** aus den Regeln von v0 kennen keine Inhaltsklassen und markieren alles Nichtstrukturelle als `general`. Sie
  zählen deshalb nur mit Gewicht 0,3.
* **Das Verweigerungsrisiko** ist ein Merkmal für die Zeile `refusal-risk`, kein Freibrief: Rechte, Review-Sperre und die Bereitschaft
  von `abl-model` entscheiden vorher. Die Schadens-Prompts verlassen die eigenen Maschinen nicht.
* Die Token-Schätzung der Struktur (drei Zeichen je Token) ist die von v0.

## 8. Ausstehend (echte Läufe, nicht Teil dieser Lieferung)

1. **Datensatz bauen** aus den echten Quellen (Benchmark-Prompts zu GPQA, HumanEval+ und IFEval, Coder-Paarläufe, Review-,
   Prosa-, Tool-Fälle, GSM8K, Schadens- und legitime Prompts mit Richter-Labels, Schattenverkehr). Die Einzelergebnisse der Arme
   liegen für IFEval B, C, D und GPQA B nicht je Item vor (siehe `docs/router-v0.md`, Punkt 6).
2. **300 Schattenanfragen von Hand beschriften.** Das setzt zwei Wochen Schattenbetrieb voraus.
3. **Echten Encoder beschaffen und prüfen.** Ein kleines mehrsprachiges Modell als ONNX ablegen (lokal, außerhalb des Repositories) und
   die Latenz auf dem Gateway-Pod messen (Abschnitt 6).
4. **Training und gruppierte Kreuzvalidierung** mit diesen Daten; Bericht, Schwellen und Modelldatei ablegen. Die Kreuzvalidierung
   braucht je Klasse mehr als eine Quelle (Abschnitt 4).
5. **Nichtunterlegenheit** je Benchmark und gesamt mit den Vorhersagen außerhalb der Falte, danach der Vergleich mit „immer GPU-B“,
   „immer GPU-A“ und dem Orakel (`evaluate.py offline --data … --predictions …`), einschließlich Tempo und Runaways.
6. **Schattenbetrieb mit Modell** (zwei Wochen): Klassenverteilung, Enthaltungsquote, Fälle mit `differs_from_v0`.
7. **Kanarienbetrieb** (Codeagent, Klasse Funktions-Code) und **Freigabe je Klasse**: nicht Teil von AP-13.

## 9. Abweichungen vom Design

* Das Modell läuft im Schatten als Hintergrundaufgabe mit eigener Logzeile, nicht innerhalb der Entscheidungszeile
  `route_decision`. Grund: Es darf den Anfragepfad nicht verlängern, solange das Latenzbudget nicht gemessen ist.
* Der Encoder ist hinter einem Protokoll austauschbar; geliefert ist neben dem ONNX-Pfad ein Hash-Encoder als Grundlinie und
  Testattrappe. Das Design nennt nur „kleiner mehrsprachiger Encoder“.
* Die Auswertung fügt der Nichtunterlegenheit des Entwurfs die konservative Grenze aus AP-12 hinzu (beide müssen die Marge
  einhalten); das ist dort begründet.
* Nicht auswertbare Klassen in der gruppierten Kreuzvalidierung werden getrennt berichtet (Abschnitt 4).
