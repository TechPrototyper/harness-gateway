# Einfügen, Ledger, Arbeitsprotokoll und die Cache-Kosten von `drop` gegen `keep` (AP-10)

Stand: AP-10, 11.12.2026. Gehört zu `DESIGN.md` Abschnitt (c) („Wann überhaupt injiziert wird“), (b) Schritte 6 und 7
und zur offenen Entscheidung **J-6** (`drop` oder `keep`). Der Bericht sagt, was gebaut ist, wie es sich einhängt,
was die Prüfung ohne Engine zeigt und **was nicht gemessen ist**.

## 1. Kurzfassung

* Die Injektion (Konzepte, Neuheit, Suche, Ledger, Einfügen) und das Arbeitsprotokoll hängen im Transportkern
  (`gateway/transport/proxy.py`, `_prepare_chat`) hinter Router und Opt-out, vor Tool- und JSON-Wächter.
  Auslöser ist `InjectStage.evaluate` aus AP-08.
* Im simulierten Tool-Loop über 10 Schritte ist der Upstream-Präfix bis einschließlich des Nutzer-Turns
  byte-identisch (Test mit echtem Gateway und Engine-Attrappe, `tests/test_inject_wiring.py`).
* Nach State-Verlust wird neu gesucht, ohne Fehler (Test mit gelöschter State-Datei).
* Eine lizenzierte Quelle setzt den Sitzungs-Taint, bevor die Passage eingefügt wird; kann der Taint nicht
  festgehalten werden, wird nichts eingefügt.
* **Ausstehend:** die Messung der Prefill-Mehrkosten für `drop` gegen `keep` **an einer echten Engine**. Die Messstrecke
  steht und ist gegen eine simulierte Engine geprüft; die Zahlen unten stammen aus dieser Simulation und sind
  **keine Engine-Messung**. Die Entscheidung J-6 bleibt bei `drop`, bis die echte Messung vorliegt.

## 2. Was gebaut ist

| Datei | Inhalt |
|---|---|
| `gateway/stages/inject/insert.py` | Blockformat, Einfügen bei String- und Teile-Inhalt, Turn-Schlüssel, deterministische Serialisierung |
| `gateway/stages/inject/ledger.py` | Ledger über den State-Store (AP-11) mit Speicher-Rückfall: Turn-Datensätze, Sitzungsdatensatz, Taint |
| `gateway/stages/inject/pipeline.py` | die Stufe: Ledger, Neuheit (AP-08), Suche (AP-07), Filter, Budget, Taint, Einfügen; Schnittstelle `RedundancyCheck` für AP-09 |
| `gateway/stages/protocol.py` | Arbeitsprotokoll-Block je Modell-Policy, Schalter „Allgemeinwissen“ je Modell |
| `gateway/stages/enrich.py` | beide Stufen in einem Durchgang über den Body, einmal parsen, einmal serialisieren |
| `gateway/stages/inject/titles.py`, `retrieve.py` (`titles`) | Titelexport des Wissensadapters (`GET /titles`, Vertrag Abschnitt 6a) und Pflege des Titelindex |
| `eval/inject/cache_cost.py`, `eval/inject/sim_engine.py` | Messstrecke für `drop` gegen `keep` und die simulierte Prefix-Cache-Engine |
| `tests/test_insert.py`, `test_inject_pipeline.py`, `test_inject_wiring.py`, `test_titles.py`, `test_inject_measure.py` | Prüfungen |

### Ablauf einer Anfrage

1. Der Router läuft (im Schatten), die Eskalation wird gewährt oder nicht. **Bei einer Eskalation und unter Bypass
   laufen beide Stufen nicht.**
2. Der Body wird einmal geparst. Der Sitzungsschlüssel kommt aus dem Body **wie der Client ihn schickte**
   (`session_key` aus AP-15): `X-Gateway-Session` je Client, sonst abgeleitet aus Client und den Nachrichten bis zum
   ersten Nutzer-Turn.
3. **Ledger.** Schlüssel: Sitzung plus Hash des letzten Nutzer-Turns (ohne einen eventuell vorhandenen Block). Treffer
   heißt: derselbe Text wird wieder eingefügt, ohne Extraktion, ohne Suche (im Test: eine Suche für zehn Schritte).
   Auch „geschaut, nichts zu ergänzen“ ist ein Datensatz, damit im Loop nicht mittendrin ein Block erscheint.
4. **Neuheit** (`InjectStage.evaluate`), **Suche** (nur in den Klassen, die die Policy erlaubt; Taint der Sitzung geht
   mit), **Filter** (R0 nach Chunk-ID, Schalter Allgemeinwissen je Modell, dann die Prüfung aus AP-09), **Budget**
   (6 000 Zeichen Fachwissen, 4 000 Allgemeinwissen, getrennte Töpfe; das begrenzt den Block, nicht die Ausgabe).
5. **Taint zuerst, dann Einfügen.** Ein lizenzierter Chunk im Block setzt den Taint `restricted`. Schlägt das fehl,
   bleibt der Block draußen.
6. **Einfügen** am Anfang des letzten Nutzer-Turns (bei Teilen als eigener erster Text-Teil), danach das Protokoll an
   der System-Nachricht (Position 0; fehlt sie, wird eine eingefügt, nie an späterer Stelle).
7. Wurde nichts hinzugefügt, geht der Body **byte-gleich** hinaus. `X-Gateway-Applied` meldet `protocol=on` und
   `inject=<Zahl der Passagen>`.

### Entscheidungen, die der Entwurf offen ließ

| Punkt | Entscheidung |
|---|---|
| Fehlschlag der Suche | kein Block für diese Anfrage, **nichts** im Ledger (der nächste Schritt darf es erneut versuchen), Anfrage läuft weiter; Log `search=unavailable` |
| Ledger-Inhalt | der gerenderte Block samt Chunk-IDs und Klassen; die Sitzung merkt sich außerdem Konzept-Schlüssel und Chunk-IDs. Im State-Store ist alles versiegelt (AES-GCM), ohne State-Schlüssel liegt es begrenzt im Speicher |
| Rechte beim Wiedereinfügen | ein gespeicherter Block wird nur eingefügt, wenn die Anfrage jede Klasse darin lesen darf; sonst wird neu entschieden |
| Parallele Kopien desselben Turns | eine Berechnung je (Sitzung, Turn): beide bekommen denselben Block |
| Taint nicht lesbar | gilt als gesetzt (kein externer Abruf); nicht schreibbar heißt: lizenzierte Passage nicht einfügen |
| Arbeitsprotokoll-Text | der Text des alten Proxys (Arme B und D der Auswertung) mit einer Änderung: die Zeile zu den Referenzpassagen verweist auf den Wissensblock am Anfang des Nutzer-Turns statt auf „unten“, weil die Passagen nicht mehr in der System-Nachricht stehen. **Arm P der Messung T4 misst diesen neuen Text.** |
| Allgemeinwissen je Modell | aus für GPU-B und seine Rollen (`auto`, `local-main`, `local-code`), an für alle anderen; überschreibbar mit `GATEWAY_PROTOCOL_FILE` |
| Quellen „Allgemeinwissen“ | `GATEWAY_INJECT_GENERAL_SOURCES`, Standard `wiki-lokal` (der Name aus dem Beispiel in DESIGN.md (c); die echten Quellen-IDs des Adapters sind noch nicht bekannt) |

## 3. `drop` gegen `keep`: was zu messen ist

`drop` (Standard): beim nächsten Nutzer-Turn fehlt der alte Block. Der Präfix der Anfrage weicht dann am Anfang des
alten Nutzer-Turns vom Präfix des Vorschritts ab, die Engine rechnet ab dort neu: alles ab dem vorigen Nutzer-Turn
(den Block mitgezählt) ist Prefill. `keep`: der alte Block bleibt (aus dem Ledger), der Präfix bis zum neuen
Nutzer-Turn bleibt gleich und liegt im Cache; dafür wächst der Kontext um jeden Block.

Gemessen wird **Prefill-Arbeit = `prompt_tokens` − `cached_tokens`**, summiert über ein Gespräch, außerdem die Zeit
bis zum ersten Inhalts-Chunk. Dazu eine Basislinie ohne Injektion, damit die Mehrkosten der Injektion selbst sichtbar
sind.

### Aufruf

```
python -m eval.inject.cache_cost --engine-url http://HOST:PORT --model NAME \
    --knowledge-url http://ADAPTER:PORT --topics-file themen.jsonl --turns 6 --steps 4 --repeat 3
```

`themen.jsonl`: eine Zeile `{"text": "…"}` je Nutzer-Turn; die Texte müssen Titel nennen, die im Korpus vorkommen (sonst
gibt es keinen Block). Die Strecke startet in diesem Prozess ein echtes Gateway mit drei Clients (`bench-none`,
`bench-drop`, `bench-keep`), leitet an die Engine (oder LiteLLM davor) weiter und schreibt `results.jsonl` und
`summary.json` nach `build/inject-cache/<Zeit>/`. Nichts unter `/tmp`. Ohne `max_tokens` und ohne Lese- oder
Client-Zeitgrenze (nur der Verbindungsaufbau ist begrenzt); die Turn-Texte bitten um ein Wort als Antwort. Die Ports
18000, 18102 und 18104 werden abgelehnt.

Voraussetzungen an die Engine: Präfix-Cache an und `usage.prompt_tokens_details.cached_tokens` im Stream (vLLM:
`--enable-prefix-caching --enable-prompt-tokens-details`). Fehlt das Feld, meldet die Auswertung es und vergleicht nur
die Zeit bis zum ersten Chunk.

Jede Sitzung bekommt eine eigene Kennung in der System-Nachricht, damit der Präfix je Arm und Wiederholung einmalig ist
und kein Arm vom Cache eines anderen profitiert. Was die Strecke nicht ausschließt: andere Last auf der Engine, ein
bereits warmer Cache anderer Herkunft, eine Cache-Größe, die die Sitzungen verdrängt. Der Bericht der echten Messung muss
Engine, Version, Cache-Einstellungen und Last nennen.

### Trockenlauf mit simulierter Engine (keine Engine-Messung)

`python -m eval.inject.cache_cost --simulate --turns 6 --steps 3` startet eine simulierte Prefix-Cache-Engine
(`eval/inject/sim_engine.py`: Token sind Wörter, Cache in Blöcken zu 16) und den Wissensadapter-Stub. Ergebnis
(sechs Nutzer-Turns zu je drei Tool-Schritten, ein Lauf; die Zahlen sind deterministisch):

| Arm | Anfragen | davon mit Block | Prompt-Token | im Cache | Prefill-Token |
|---|---|---|---|---|---|
| `none` (ohne Injektion) | 24 | 0 | 1 832 | 1 296 | 536 |
| `drop` | 24 | 8 | 2 072 | 1 456 | 616 |
| `keep` | 24 | 8 | 2 800 | 2 240 | 560 |

`drop` rechnet in der Simulation 56 Prefill-Token (10 %) mehr als `keep`, `keep` schickt dafür im letzten Schritt
einen um 29 Token längeren Kontext. **Was das belegt:** die Messstrecke läuft von Anfang bis Ende (Gateway, Ledger,
Einfügen, Auswertung), und das Prinzip stimmt (der Präfix bleibt bei `keep` im Cache, bei `drop` nicht). **Was es nicht
belegt:** irgendeine Zahl für eine echte Engine. Die Texte des Stubs sind winzig, die Tokenisierung ist eine Wörterzählung,
der Block-Cache ist ein Modell. Die Größe des Unterschieds hängt an Blocklänge, Kontextlänge und Zahl der Turns und
ist für die Entscheidung J-6 erst mit der echten Messung belastbar.

### Offen: Qualität und `drop`

Der Ledger kennt Konzepte und Chunk-IDs, die in der Sitzung schon eingefügt wurden, auch wenn `drop` den Block inzwischen
aus dem Kontext genommen hat. Ein Konzept, das im Turn 1 Wissen bekam, wird im Turn 3 nicht erneut gesucht; das Modell
hat dann nur noch seine eigene Antwort aus Turn 1. So steht es im Entwurf („nicht im Ledger der Sitzung“), und `keep`
ist davon nicht betroffen. Ob das bei `drop` Qualität kostet, zeigt die Messung T4 (Arme K und PK), nicht diese Strecke.
Falls ja, ist die Gegenmaßnahme klein: bei `drop` nur Konzepte des **aktuellen** Blocks als bekannt zählen.

## 4. Was nicht Teil dieses Pakets ist

* Die Redundanzstufen R1 bis R3 und die Schwellen (AP-09) sind seit der Zusammenführung angeschlossen: `StageRedundancy`
  (`redundancy.py`) setzt `RedundancyChecker` hinter die Schnittstelle `RedundancyCheck` in `pipeline.py`
  (`await check(chunks, messages, user_index=…)` gibt die einzufügenden Chunks zurück). R0 und R1 brauchen keinen Dienst;
  R2 läuft nur mit `GATEWAY_EMBED_URL`, R3 ist aus. Ein Fehler der Stufe oder eine unbrauchbare Schwellendatei
  (`GATEWAY_REDUNDANCY_FILE`) heißt: alles einfügen. Die Schwellen sind Startwerte, nicht kalibriert.
* Die Verdrahtung des Taints in die Eskalation (AP-16) ist erledigt: Der Taint steht im State-Store (Art `restricted`, Grund
  `restricted_injected`, Schlüssel `<Client>:<Sitzung>` wie bei der Pseudonymtabelle). Ohne State-Store steht er im Speicher des
  Ledgers. `TaintTracker.lookup` fragt das Ledger mit (fail-closed) und liest den Store; der Eskalationswächter ruft `lookup` beim
  Auflösen auf. Die Policy lässt für Clients mit `lokal-lizenziert` ohnehin nur `cloud.mode: never` zu.
* Der Planer `inject.planner: llm` und die IDF-Tabelle für Schlüsselphrasen (kein Endpunkt im Vertrag).
* Die echten Quellen-IDs für „Allgemeinwissen“ und die Größe des Titelindex im Speicher (offene Punkte im Vertrag).
