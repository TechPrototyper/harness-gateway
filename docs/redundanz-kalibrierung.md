# Redundanzprüfung und Kalibrierung (AP-09)

Für Betreiber und für die Autoren von AP-10 (Einfügen, Ledger). Die Architektur steht in `DESIGN.md`, Abschnitt (c),
„Die Redundanzprüfung“. Diese Seite sagt, was gebaut ist, wie es entscheidet, was der Selbsttest mit Attrappen
zeigt und was noch mit echten Modellen gemessen werden muss.

**Kurzfassung:** Die Stufen R0 bis R3, der Einbettungs-Cache, der beschriftete Satz (300 Gespräche nach T4) und der
Kalibrier-Harness sind gebaut und gegen Attrappen getestet. **Die Schwellen sind noch nicht kalibriert.** Sie stehen
auf den Startwerten des Entwurfs (`status: startwerte` in `redundancy.yaml`). Die Läufe mit dem echten
Einbettungsdienst, einem echten Reranker, dem echten Satz aus öffentlichen Quellen und der Hardware des Zielknotens
**stehen aus** (Abschnitt 7). Alle Zahlen unten stammen aus einem Harness-Selbsttest mit Hash-Einbettung auf einem
Mac; sie belegen, dass der Harness arbeitet, nicht welche Schwellen gelten.

## 1. Was gebaut ist

| Datei | Inhalt |
|---|---|
| `gateway/stages/inject/redundancy.py` | `RedundancyChecker.check(messages, chunks, ledger=...)`: R0 bis R3, reine Entscheidungsfunktion `decide`, Konfigurationsmodell und Lader |
| `gateway/stages/inject/redundancy.yaml` | alle Schwellen und Gewichte; im Paket ausgeliefert, Startwerte des Entwurfs |
| `gateway/stages/inject/embed_cache.py` | Einbettungs-Cache nach Inhalts-Hash, Kontextfenster, `Embedder`- und `Reranker`-Schnittstelle (kein Netzcode) |
| `gateway/stages/inject/embed_client.py` | `HttpEmbedder`: `/v1/embeddings` gegen einen lokalen Dienst, nur lokale Ziele; steht in der Netz-Erlaubnisliste von `tests/test_retrieve.py` |
| `eval/inject/build_labelset.py`, `labelset.jsonl` | der beschriftete Satz (synthetisch, 300 Gespräche, deterministisch aus einem Seed) |
| `eval/inject/calibrate.py` | misst, bewertet nach T4, durchsucht ein Schwellengitter, misst Latenz je Stufe |
| `eval/inject/standin.py` | Attrappen: Hash-Einbettung und Überlappungs-Reranker (keine Modelle) |
| `eval/inject/results/selbsttest-attrappe.json` | Ergebnisdatei des Selbsttests (Zahlen, kein Text), Grundlage von Abschnitt 5 und 6 |
| `tests/test_redundancy.py` | 56 Tests: Konfiguration, jede Stufe, Cache, Client, Satz, Harness |

Schnittstelle für AP-10: `result = await checker.check(messages, chunks, ledger=ledger_ids)`. `result.verdicts`
hat je Chunk `inject`, `stage`, `reason` und die gemessenen Zahlen; `result.inject(chunks)` liefert die zu
injizierenden Chunks in der Reihenfolge der Eingabe; `result.log_fields()` ist das Log-Stück ohne Text. Die Prüfung
schreibt keinen Zustand (das Ledger gehört dem Aufrufer) und verändert keinen Chunk: sie kann eine Sperre
(`restricted`, `confidential`) weder aufheben noch umgehen. Ein überspringender Entscheid fügt nie etwas hinzu.

## 2. Wie entschieden wird

Reihenfolge je Chunk. Jede Stufe darf abschließend entscheiden, sonst geht es weiter:

1. **R0.** Chunk-ID im Ledger der Sitzung, oder die Chunk-ID steht als Marke im Kontext: redundant.
2. **Client-Regel.** Bringt der Client eigenes Retrieval mit (Ergebnis eines Werkzeugs, dessen Name zu
   `client_retrieval.tools` passt, oder ein erkennbarer RAG-Block), sinkt die R1-Schwelle „redundant“ um
   `r1_redundant_delta` (−0,10). Der eigene Block des Gateways zählt nicht als Retrieval des Clients.
3. **R1.** IDF-gewichtete Abdeckung der informativen Terme des Chunks durch alle Nachrichten (Zahlen, Normzitate,
   Aktenzeichen und seltene Wörter; Stoppwörter nie). Abdeckung ≥ 0,60: redundant; ≤ 0,20: neu. Zusätzlich die längste
   wörtliche Wortfolge: ≥ 10 Wörter und ≥ 50 % des Chunks: redundant.
4. **R2.** Höchste Kosinus-Ähnlichkeit zwischen Chunk-Vektor und Kontextfenstern (200 Token, halbe Überlappung). ≥ 0,82:
   redundant; ≤ 0,65: neu. Nur mit passendem `vector_model`; sonst läuft R2 für den Chunk nicht.
5. **R3** (nur mit Reranker und `r3.enabled`). Kreuzencoder auf (bestes Fenster, Chunk), ein Stapel für alle offenen Chunks.
6. **Alles, was keine Stufe entschieden hat, wird injiziert.** Ein ausgefallener Einbettungsdienst oder Reranker ist
   kein Fehler der Anfrage: die betroffenen Chunks gelten als unentschieden und werden injiziert (`errors` nennt die
   Fehlerklasse).

Kosten: Eine Stufe läuft nur für Chunks, die die vorigen offen ließen. R2 bettet nur Fenster ein, die der Cache nicht
kennt (Schlüssel: Modell plus Hash des Fenstertexts); in einem Tool-Loop kommt je Schritt nur die neue Nachricht dazu
(Test `test_only_new_messages_are_embedded`: 3 Fenster beim ersten Aufruf, 1 beim zweiten, 0 beim dritten).

## 3. Konfiguration

Jede Zahl steht in `redundancy.yaml`; die Modelle im Code haben bewusst keine Standardwerte, und ein Test sucht
Schwellenzahlen im Quelltext. Der Lader lehnt unbekannte Schlüssel, falsche Reihenfolgen (`new_at` ≥ `redundant_at`),
kaputte Regex und `status: kalibriert` ohne `calibrated_on` ab. `RedundancyChecker(load_config(pfad))` nimmt eine andere
Datei; das Einhängen eines Pfads in `Settings` ist Sache von AP-10. Es gibt keine Grenze für Text, Generierung oder
Lesezeit; `cache_entries` begrenzt nur den Speicher (je Eintrag `4 × Dimension` Byte, bei 768 Dimensionen etwa 25 MB,
bei 4 096 etwa 134 MB).

## 4. Der beschriftete Satz

300 Gespräche nach T4 (100 neues Konzept, 80 Inhalt schon im Kontext, 40 im Ledger, 80 ohne Konzept), je Gespräch
Nachrichten im Chat-Format (auch Tool-Loops und Teile-Inhalt), Ledger, Kandidaten und Soll je Chunk. Gebaut aus
erfundenen Gesetzen mit erfundenen seltenen Wörtern: kein echter Text, keine echte Person, keine lizenzierte Quelle,
alle Chunks `lokal-offen`. Die Formen (`form`) bilden die Fehleranalyse:

| Gruppe | Formen (n Gespräche) |
|---|---|
| neues Konzept → injizieren | einfach (52), anderes Thema im Kontext (22), anderes Retrieval-Werkzeug des Clients (8), unverwandter Tool-Loop (12), **dasselbe Thema, andere Passage** (6) |
| im Kontext → überspringen | wörtlich eingefügt (24), umformuliert (20), Tool-Ergebnis (15 + 5 mit anderem Werkzeugnamen), in langem Dokument (16); in 25 % ein zweiter, wirklich neuer Chunk daneben |
| im Ledger → überspringen | nur Ledger (30), Marke im Kontext (10) |
| ohne Konzept → nichts tun | Code, Rechnen, Formatieren, Übersetzen, Regex, Datum (80); es gibt keine Kandidaten, geprüft wird, ob die Neuheitsstufe (AP-08) trotzdem eine Suche starten würde |

Die Mischung der schweren Fälle ist eine Annahme, keine Messung echten Verkehrs. Der Satz ist **nicht** der Satz, den T4
verlangt: der echte mischt Gespräche aus öffentlichen Quellen hinzu. `build_labelset.py --corpus-jsonl DATEI` baut
dieselbe Struktur aus einem Korpus öffentlicher Chunks (`chunk_id`, `title`, `text`, `source`, `class`); dieser Lauf
steht aus.

Gezählt wird je Chunk: **fälschlich übersprungen** = Chunks mit Soll „injizieren“, die übersprungen werden;
**fälschlich injiziert** = Chunks mit Soll „überspringen“, die injiziert werden, plus Gespräche ohne Konzept, für die
die Neuheitsstufe eine Suche starten würde. Dazu die obere Grenze des Wilson-Intervalls (95 %), weil 168 und 200 Fälle
eine Quote von 5 % nur grob eingrenzen.

## 5. Ergebnisse des Harness-Selbsttests (Attrappe, nicht kalibriert)

Einbettung: `standin-hash-256` (Hashing von Wortstämmen, rein lexikalisch). **Diese Zahlen gelten nicht für das echte
Einbettungsmodell.** Lauf: `python -m eval.inject.calibrate --sweep --ablate-client-class --latency --reps 5`.

Startwerte des Entwurfs auf allen 300 Gesprächen:

| Kennzahl | Ergebnis | obere 95 %-Grenze | T4 |
|---|---|---|---|
| fälschlich übersprungen | 5 von 168 = 3,0 % | 6,8 % | ≤ 5 % (Punktschätzung erfüllt) |
| fälschlich injiziert | 0 von 200 = 0,0 % | 1,9 % | ≤ 15 % |

Entschieden haben R0 40 Chunks (alle richtig), R1 205 (5 falsch), R2 40 (alle richtig), die Grauzone-Vorgabe „injizieren“ 3
(alle richtig). Alle fünf Fehler sind die Form **dasselbe Thema, andere Passage** (5 von 6): R1 misst 0,52 bis 0,67, weil
Themenwörter und Normzitate beider Passagen übereinstimmen, die neuen Fakten aber nur einen kleinen Teil des Gewichts
tragen. Das ist eine echte Schwäche der lexikalischen Abdeckung und genau der Fall, für den R2 gedacht ist. Ob echte
Einbettungen ihn trennen, zeigt erst der echte Lauf.

Gitterlauf (10 584 Punkte, Auswahl auf 211 Gesprächen, Prüfung auf 89 zurückgehaltenen):

| | R1 redundant / neu | R2 redundant / neu | `skip_same_class` | falsch übersprungen | falsch injiziert |
|---|---|---|---|---|---|
| Start | 0,60 / 0,20 | 0,82 / 0,65 | aus | 1 von 44 (Test) | 0 von 60 (Test) |
| gewählt | **0,70** / 0,20 | **0,825** / 0,65 | aus | 0 von 44 (obere Grenze 8,0 %) | 0 von 60 (obere Grenze 6,0 %) |

Auf Trainingsgesprächen 0 von 124 und 0 von 140. Die Auswahl nimmt die Punkte mit höchstens 4 % falsch übersprungen,
darunter die mit den wenigsten falschen Injektionen, bei Gleichstand den nächsten an den Startwerten. Es bewegt sich im
Wesentlichen nur R1 „redundant“ (0,60 → 0,70). Das ist ein Hinweis auf die Schwäche oben, kein Vorschlag für den
Betrieb: die Datei `runs/inject-calibration/<Lauf>/proposal.yaml` trägt in diesem Fall den Kopf „Attrappe, nicht
übernehmen“ und bleibt bei `status: startwerte`. Der Harness weigert sich, mit der Attrappe `status: kalibriert` zu
schreiben (Test).

Wo die Schwellen liegen (Mindest-, Median-, Höchstwert von R1 je Form, ohne R0):

| Form | R1 min / Median / max | Soll |
|---|---|---|
| wörtlich eingefügt | 0 / 1,00 / 1,00 (0 sind die zweiten, neuen Chunks) | überspringen |
| umformuliert | 0 / 0,83 / 1,00 | überspringen |
| einfach neu | 0,06 / 0,10 / 0,42 | injizieren |
| anderes Thema im Kontext | 0,06 / 0,14 / 0,58 | injizieren |
| dasselbe Thema, andere Passage | 0,52 / 0,64 / 0,67 | injizieren |

**Ablation der Client-Regel „Quellen derselben Klasse überspringen“** (`skip_same_class`): mit `true` werden 23 von 168
Chunks fälschlich übersprungen (13,7 %, davon 18 durch die Regel selbst, T4 verfehlt); mit `false` 5 (3,0 %). Die
Regel unterdrückt jeden Chunk eines neuen Themas, sobald irgendein Rechts- oder Wissenswerkzeug im Kontext lief. Siehe
Abweichung 1.

## 6. Latenz je Stufe (Mac-Messung, nicht der Zielknoten)

Gemessen auf einem Mac (arm64, 16 Kerne, macOS, Python 3.13.2), Millisekunden, p50 / p95. **Der Einbettungsaufruf ist
die Hash-Attrappe und sagt nichts über den echten Dienst.** Die Spalte „Rechnung“ ist Rechenzeit der Prüfung ohne
Dienstaufruf.

| Fall | R0 | Client | R1 | R2 Rechnung | Einbettungsaufruf (Attrappe) | gesamt |
|---|---|---|---|---|---|---|
| kalt, gewöhnliche Gespräche des Satzes (n = 1 100) | 0,002 / 0,003 | 0,009 / 0,020 | 0,43 / 0,82 | 0 / 0,06 | 0 / 0,38 | 0,48 / 1,0 |
| warm (ein neuer Tool-Schritt, n = 1 100) | 0,001 / 0,003 | 0,012 / 0,023 | 0,25 / 0,48 | 0 / 0,06 | 0 / 0,07 | 0,29 / 0,55 |
| groß kalt: 8 083 Token Kontext, 8 Kandidaten (n = 20) | 0,12 / 0,13 | 0,13 / 0,14 | 9,5 / 10,0 | 1,5 / 1,7 | 5,4 / 5,8 (72 Fenster) | 16,7 / 17,6 |
| groß warm: ein neues Fenster, 72 aus dem Cache (n = 20) | 0,12 / 0,13 | 0,14 / 0,15 | 2,1 / 2,4 | 1,5 / 1,7 | 0,07 / 0,09 | 3,9 / 4,2 |

R3 ist in diesen Läufen aus; die Überlappungs-Attrappe kostet nichts Messbares. Zielwerte der Abnahme: p50 unter 20 ms,
p95 unter 150 ms ohne R3 und ohne Planer. Der Rechenanteil liegt auf dem Mac weit darunter (auch ohne Cache bei 8 000
Token etwa 12 ms ohne Dienstaufruf). Offen bleibt der echte Einbettungsaufruf (Schätzung des Entwurfs 20 bis 60 ms je
Anfrage, nur für neue Fenster); Messung auf dem Zielknoten: Abschnitt 7. Die Zahlen schwanken mit der Last des Rechners; der Test
`test_speed_targets_without_service` prüft die Zielwerte nur großzügig (p50 < 20 ms, p95 < 150 ms, warm, 8 000 Token).

## 7. Ausstehend (echte Läufe)

Diese Punkte brauchen Dienste oder Daten, die hier nicht angefasst wurden:

1. **Einbettungsdienst.** Das Modell des Gateways muss zum `vector_model` der Chunk-Vektoren passen (Bestand:
   EmbeddingGemma-300m, 768 Dimensionen, im Grokipedia-Index; `qwen3-embed-8b`, 4 096, im Freecontent-Index), sonst fällt
   R2 auf R1 zurück. Lauf:
   `python -m eval.inject.calibrate --embedder http --embed-url <lokal> --embed-model <Name> [--embed-key-env NAME] --sweep --ablate-client-class --latency --hardware-label zielknoten`.
   Der Lauf schreibt `result.json` und `proposal.yaml`; erst dieser Lauf darf `status: kalibriert` setzen.
2. **Echter Satz.** Gespräche aus öffentlichen Quellen zusätzlich zum synthetischen Satz (`--corpus-jsonl`), mit
   Stichprobenprüfung der Beschriftung durch einen Menschen. Erst damit ist T4 geprüft.
3. **Reranker (R3).** Die Schnittstelle `Reranker` und der Anschluss stehen, ein Client für einen echten Kreuzencoder nicht;
   der Wertebereich ist modellabhängig, `r3.redundant_at` ist ein Platzhalter.
4. **Messung auf dem Zielknoten** oder klar gekennzeichnet auf gleichwertiger Hardware. Der Harness schreibt die Maschine in den
   Bericht: auf macOS immer „Mac-Messung, nicht der Zielknoten“, auf Linux erst mit `--hardware-label` als zielknotenähnlich.
5. **IDF-Tabelle im Betrieb.** Der Selbsttest rechnet den IDF aus den Chunks des Satzes (140 Dokumente); die Schwelle
   `min_idf` hängt von der Korpusgröße ab. Der Wissensadapter hat (wie beim Titelindex, AP-08) noch keinen Endpunkt dafür.
6. **Einhängung in AP-10.** Aufruf der Prüfung nach dem Retrieval, Ledger füllen, Blockformat mit `[<chunk_id>]` je Passage
   (R0 liest die Marke), Konfigurationspfad in `Settings`, die Log-Zeile `redundancy_*`. Der Schalter je Modell und
   Quellenklasse („Das Modell weiß es ohnehin“) gehört ebenfalls dorthin und ist nicht Teil von AP-09.

## 8. Abweichungen vom Entwurf

1. **`skip_same_class` steht auf `false`** (Entwurf: bei Retrieval des Clients werden Quellen derselben Klasse
   übersprungen). Die Regel hätte in den Selbsttests T4 verfehlt (13,7 % statt höchstens 5 % falsch übersprungen), weil
   sie jedes neue Thema unterdrückt, sobald ein Rechts- oder Wissenswerkzeug im Kontext lief, also ausgerechnet bei
   Agenten mit Werkzeugen. Die gesenkte R1-Schwelle gilt weiter. Der Schalter bleibt in der Konfiguration; ob er an
   bleiben darf, entscheidet der echte Satz mit echtem Verkehrsmuster. Die Häufigkeit des Fremd-Retrieval-Falls im Satz (8 %) ist
   eine Annahme.
2. **R0 liest die Chunk-ID als Herkunftsmarke.** Eine bloße Quellenmarke (`offen:gesetze-lokal`) sagt, welche Quelle,
   nicht welche Passage, und würde eine ganze Quelle nach einem Block stummschalten. Die Marke je Passage muss das
   Blockformat von AP-10 tragen.
3. **Beschrifteter Satz synthetisch** statt „synthetisch und aus öffentlichen Quellen“; die öffentliche Hälfte steht aus.
4. **Kosinus in reinem Python** (`math.sumprod` auf `array('f')`), kein numpy: keine neue Abhängigkeit, auf dem Mac
   unauffällig; bei sehr vielen Fenstern wäre numpy der nächste Schritt.
5. **Mehr Dateien als genannt:** `redundancy.yaml` (die Schwellen), `embed_client.py` (der Client des Einbettungsdienstes, neu
   in der Netz-Erlaubnisliste von `tests/test_retrieve.py`), `eval/inject/standin.py`, `tests/test_redundancy.py`.
6. **R3 ist angeschlossen, aber aus** (`r3.enabled: false`): kein echter Reranker, keine kalibrierte Schwelle.
