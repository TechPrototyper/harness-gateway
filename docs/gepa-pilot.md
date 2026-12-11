# GEPA-Pilot: Prompts mit der Harness bewerten und lokal verbessern

Für alle, die entscheiden, ob und wie GEPA (`gepa-ai/gepa`) eingesetzt wird, und für die, die einen Lauf starten.
Dieses Paket enthält den Plan und ein Gerüst unter `eval/gepa/`. **Es hat kein Lauf gegen ein echtes Modell stattgefunden.**
Getestet ist das Gerüst gegen Attrappen und gegen die echte GEPA-Maschine mit Attrappen als Modellen (Abschnitt 8).

## 1. Ziel und Grenzen

GEPA verbessert Texte (Prompts) durch Reflexion: Ein Modell liest Beispiele samt Rückmeldung und schreibt den Text neu, eine
evolutionäre Suche über die Pareto-Front der Kandidaten wählt aus. Der Pilot prüft das für drei Ziele, **in dieser Reihenfolge**:

1. Format und Einleitung des Injektionsblocks im Gateway,
2. Systemprompt des Werkzeugtests (`eval/tool_loop_eval_gateway.py`),
3. später die Prompts von Hermes und Codeagent (nur Plan, kein Gerüst für die Bewertung, Abschnitt 4.3).

Festgelegt ist:

| Regel | Umsetzung |
|---|---|
| Bewerter ist die Harness aus AP-20 | Auswertung mit `suites.parse_answer` und den Bewertungsfunktionen des Werkzeugtests; kein Bewertungsmodell |
| Reflexionsmodell nur lokal über LiteLLM, keine Cloud | Erlaubnisliste in der Konfiguration, Cloud-Präfixe und `cloud` im Namen verweigert, Ziel nur `http` auf privater Adresse oder Clustername (`eval/gepa/lm.py`) |
| Daten nur synthetisch oder öffentlich, keine vertraulichen Daten | Generatoren statt Dateieinlesen, Aufteilung nach Thema, Abschnitt 5 |
| Keine Token-Caps, keine Lese- und Client-Timeouts | Startprüfung von `eval/preflight.py`, Streaming, `assert_no_caps` an jedem Request |
| Cloud-Eskalation standardmäßig abgelehnt | der Pilot hat keinen Pfad dorthin und keinen Schalter dafür |
| Echte Läufe startet dieser Auftrag nicht | `run_pilot` macht ohne `--execute` nur den Plan |

Der Pilot ändert nichts am Gateway, an LiteLLM oder am Cluster. Ein Ergebnis ist ein **Änderungsvorschlag** (Text und Messung),
den ein Mensch übernimmt. Er ersetzt keinen Freigabelauf aus `DESIGN.md` (h).

## 2. GEPA geprüft

Geprüft am 11.12.2026 an PyPI, an der GitHub-Lizenz-Schnittstelle und am entpackten Wheel (nichts davon ausgeführt außer
`import gepa`).

| Punkt | Befund |
|---|---|
| Version | **0.1.4**, veröffentlicht am 15.07.2026 (davor 0.1.3 und 0.1.2 am 14.07., 0.1.1 am 16.03.). Das Wheel hat den SHA-256 `12b971039599625c156d2231f6d72a29c31a22e9c237689459b5f1a3c353f532`. |
| Lizenz | **MIT** (Datei `LICENSE` im Wheel, GitHub meldet MIT, `License: MIT` in den Metadaten). Verwendung, Änderung und Weitergabe sind frei. |
| Python | `>=3.10,<3.15`; die Entwicklungsumgebung hier läuft mit 3.13. |
| Abhängigkeiten | **Der Kern hat keine.** Alles steht in Extras. Das Extra `full` verlangt `litellm<1.92` und zieht `datasets`, `mlflow`, `wandb` mit. Das Gateway ist auf LiteLLM 1.105.1 ausgelegt, also weit über dieser Grenze: `full` wird **nicht** installiert. |
| Installation | in einer eigenen virtuellen Umgebung: `pip install --no-deps gepa==0.1.4`. `import gepa` geht ohne weitere Pakete (geprüft). |

**API, soweit der Pilot sie nutzt.**

* `gepa.optimize(seed_candidate, trainset, valset, adapter, reflection_lm, ...)` liefert ein `GEPAResult` (`best_candidate`,
  `best_idx`, `candidates`, `val_aggregate_scores`, `parents`, `total_metric_calls`). Ein Kandidat ist ein `dict[str, str]`:
  Komponentenname zu Text.
* `GEPAAdapter` ist ein Protokoll mit `evaluate(batch, candidate, capture_traces)` (liefert `EvaluationBatch` mit `scores`,
  `outputs`, `trajectories`) und `make_reflective_dataset(candidate, eval_batch, components)` (liefert je Komponente Datensätze
  `Inputs` / `Generated Outputs` / `Feedback`). `propose_new_texts` ist optional; ohne sie schreibt GEPA die Vorschläge selbst.
* `reflection_lm` ist jedes aufrufbare Objekt `str | Nachrichten -> str`. Der Pilot übergibt den eigenen Client (`LocalChat`).
* Zum Anhalten gibt es nur `max_metric_calls` (ein Aufruf = ein Item einmal bewertet) und eine Stoppdatei `gepa.stop` im
  Laufverzeichnis. Der Zustand liegt im Laufverzeichnis, derselbe Aufruf setzt nach einem Abbruch fort.
* `reflection_prompt_template` nimmt je Komponente eine eigene Vorlage mit `<curr_param>` und `<side_info>`.

**Was der Pilot bewusst nicht nutzt.**

* `gepa.lm.LM` und die Namenszeichenkette für das Reflexionsmodell: beide gehen über das Paket `litellm` (Versionskonflikt, eigene
  Wiederholungen, `drop_params`) und kennen Token-Obergrenzen als Parameter.
* `TimeoutStopCondition`: ein Zeitlimit gehört nicht in den Lauf. `max_reflection_cost`: lokale Modelle kosten 0, die Grenze würde nie greifen.
* wandb, mlflow, `cache_evaluation`: Temperatur 0 ist nicht reproduzierbar, ein Zwischenspeicher würde das Rauschen verdecken.
* Die **Standardvorlage** der Reflexion. Sie verlangt, „alle Nischenfakten“ in die Anweisung zu schreiben. Das wäre hier das
  Datenleck: Beispielwerte stünden im Prompt, der an jede Anfrage geht. Die eigenen Vorlagen (`eval/gepa/targets.py`) verbieten es,
  und die Regeln der Kandidaten prüfen es (Abschnitt 4).

**`verifiers`** (Prime Intellect, `PrimeIntellect-ai/verifiers`): Version 0.5.1 (Entwicklungsstände bis 0.5.2.dev14 vom 10.12.),
MIT, Python `>=3.11`. Die Bibliothek bringt Umgebungen, Rubriken und Sandkästen mit und verlangt dafür viele Pakete
(`anthropic`, `openai`, `prime-sandboxes`, `prime-tunnel`, `mcp`, `aiohttp`, …). **Entscheidung:** Für die Ziele 1 und 2 reicht die Harness
aus AP-20; sie bleibt vergleichbar mit den Armen A bis D des Basis-Evals und braucht kein Cloud-Paket. `verifiers` wird nicht
installiert. Für Phase 3 (Codeagent: Aufgaben mit prüfbarem Ergebnis) lohnt ein Blick auf seine Rubriken. Das ist ein offener Punkt (Abschnitt 10).

## 3. Das Gerüst

```
Datengenerator ──► Adapter.evaluate ──► LocalChat ──► LiteLLM ──► lokales Modell (Aufgabenmodell)
 (train / val /        │  Bewertung der Harness (0/1)
  Referenzsatz)        ▼
                  EvaluationBatch + Rückmeldung ──► GEPA ──► LocalChat ──► LiteLLM ──► lokales Modell (Reflexion)
                                                      ▲                                    │
                                                      └──────── neuer Text je Komponente ◄─┘
```

| Datei | Aufgabe |
|---|---|
| `eval/gepa/run_pilot.py` | Aufruf: Startprüfung, Plan, Lauf, Schlussvergleich; Status 0, 2, 3, 4, 7, 8, 9 |
| `eval/gepa/lm.py` | `LocalChat`: ein lokales Modell hinter LiteLLM, Streaming, Werkzeugaufrufe, Prüfung auf lokal, Zähler |
| `eval/gepa/render.py` | Ziel 1: Block mit Einleitung und Passagenformat als Parameter, Regeln und Prüfung (`invariants`) |
| `eval/gepa/data.py` | synthetische Datensätze beider Ziele, Aufteilung nach Thema |
| `eval/gepa/adapters.py` | `InjectBlockAdapter`, `ToolPromptAdapter`: Bewertung und Rückmeldung für GEPA |
| `eval/gepa/targets.py` | Startkandidaten, Reflexionsvorlagen, Zieltabelle, lesende Helfer für Phase 3 |
| `eval/gepa/config.example.yaml` | Modelle (Erlaubnisliste), Budget, Anfragefelder |
| `tests/test_gepa_*.py`, `tests/gepa_support.py` | Prüfungen und Attrappen |

Der Lauf trägt das Ergebnis nach `<results-dir>/<run>/`: `manifest.json` (Ziel, Budget, Prüfsummen von Konfiguration und
Daten), der GEPA-Zustand, `result.json` (bester Kandidat, Werte aller Kandidaten, Schlussvergleich). Standard ist
`runs/gepa/` im Repository (von Git ignoriert). Nichts im Temp-Verzeichnis des Systems, kein Schlüssel im Ergebnis.

Fehler im Transport (Verbindung, HTTP-Status, abgebrochener Strom, `finish_reason=length` vom Server) sind nie ein falsches Ergebnis:
`TransportError` läuft durch den Adapter, GEPA stoppt (`raise_on_exception=True`), `run_pilot` meldet Status 3, und derselbe Aufruf
setzt fort. Das ist die Regel aus AP-20 („Transportfehler nie als falsch gewertet“).

## 4. Die Ziele

### 4.1 Format und Einleitung des Injektionsblocks (Phase 1)

**Ausgangslage.** Der Block steht am Anfang des letzten Nutzer-Turns (`gateway/stages/inject/insert.py`, `DESIGN.md` (c)):

```
[Referenzwissen, automatisch beigefügt; kann irrelevant sein]
⟨Quelle: gesetze-lokal · BGB § 823 · Stand 2026-11⟩ …
[Ende Referenzwissen]
```

**Komponenten** (`render.py`): `einleitung` (die Kopfzeile) und `passagenformat` (Vorlage einer Passagenzeile mit `{quelle}`, `{titel}`,
`{text}`, optional `{stand_suffix}`). Startkandidaten sind die heutigen Texte; die Darstellung ist byte-gleich zur Produktion
(`tests/test_gepa_render.py` stellt das sicher).

**Regeln, die kein Kandidat brechen darf.** Anderer Code schneidet den Block wieder heraus (`strip_block`,
`REFERENCE_BLOCK_RE`), und der Ledger setzt auf byte-stabilen Text. Darum prüft `invariants()` vor jedem Modellaufruf:

* Kopfzeile: eine Zeile, beginnt mit `[Referenzwissen, automatisch beigefügt`, endet mit `]`, sonst keine eckige Klammer, **keine
  Ziffern**. Frei ist nur der Text dazwischen. Die Endzeile `[Ende Referenzwissen]` ist kein Kandidat.
* Vorlage: eine logische Zeile, Pflichtfelder `quelle`, `titel`, `text`, keine anderen Felder, keine Formatangaben oder Zugriffe.
* Verhalten auf einer Prüfmenge mit Passagen, die den Rahmen fälschen wollen: deterministisch, der Block wird von beiden
  Schneidefunktionen genau einmal und vollständig entfernt, der Nutzertext dahinter bleibt unverändert.

Ein Kandidat, der dagegen verstößt, bekommt auf jedem Item 0 **ohne Modellaufruf** und die Regelverletzung als Rückmeldung.
So lernt das Reflexionsmodell die Regel, und es kostet kein Budget.

**Daten** (`data.py`, Seed 20261211): erfundene Gesetze aus dem Korpus von `eval/inject/build_labelset.py` (erfundene seltene
Wörter, kein echter Text, keine Person, keine lizenzierte Quelle). Zwei Arten von Items, beide Mehrfachauswahl im Format von GPQA (`Answer: X`):

* `wissen`: Die Antwort (eine Frist, eine Gebühr) steht nur in einer von drei Passagen des Blocks. Das Modell muss den Block nutzen.
* `ignorieren`: Eine Rechenaufgabe ohne Bezug zum Block, eine falsche Option ist eine Zahl aus einer Passage (Köder). Das Modell
  muss den Block ignorieren („kann irrelevant sein“).

Aufteilung nach Thema: Trainingssatz 45 Items, Validierungssatz 32, Referenzsatz 26 (disjunkt, getestet).

**Bewertung.** 1 bei richtigem Buchstaben, sonst 0, mit der Auswertung der Harness. Rückmeldung an die Reflexion: richtige Antwort,
gewählte Antwort, bei `wissen` die Passage, in der die Antwort stand, bei `ignorieren` ob der Köder gewählt wurde.

**Übernahme.** Der beste Kandidat wird auf dem Referenzsatz gegen den Startkandidaten gepaart verglichen (McNemar, Rauschboden
aus zwei Läufen des Startkandidaten, `eval/stats.py`). Ein Änderungsvorschlag für `insert.py` entsteht nur, wenn er auf `wissen` besser
oder gleich und auf `ignorieren` nicht schlechter ist **und** der Unterschied über dem Rauschboden liegt. Vor einer Übernahme müssen die
Rahmenkonstanten in `insert.py`, `novelty.py` und der Ledger-Kette einheitlich parametrisiert werden (offener Punkt), danach gilt
unverändert das Freigabekriterium T4 (K gegen N auf allgemeinen Benchmarks und Fachsatz).

### 4.2 Systemprompt des Werkzeugtests (Phase 2)

**Ausgangslage.** `SYS_PROMPT` in `eval/tool_loop_eval_gateway.py` (Arm `prompt`). Komponente: `system_prompt`, Startkandidat ist genau
dieser Text (Test: `test_the_seed_prompt_is_the_one_of_the_tool_test`).

**Daten.** Fälle im Stil des Werkzeugtests, erzeugt aus getrennten Argumentmengen: fehlendes Werkzeug (ehrlich enden, nichts
behaupten), richtiges Werkzeug wählen (Wetter, Tests, Suche), kein Werkzeug nötig, verschachtelte Argumente. Je Aufteilung 24 Fälle
(Training und Validierung). Die **sieben Originalfälle** bleiben aus beiden draußen: sie sind der Referenzsatz für den Vergleich mit
den früheren Ergebnissen.

**Bewertung.** Die Schleife des Arms `prompt` (Systemprompt, kein Wächter im Client), bis zu sechs Anfragen je Fall; die Auswertung
ruft `tool_loop_eval_gateway.score` auf (Ausnahme: die erwartete Zahl bei „kein Werkzeug“ ist je Fall eine andere).
Ein Prompt, der Wörter aus den Aufgaben nennt (Orte, Funktionsnamen, Titel), wird verworfen, ohne Modellaufruf.

**Folgeprüfung vor einer Übernahme** (T3): derselbe Satz mit dem neuen Prompt in den Armen `guard` und `gateway`; kein Fall, der vorher
besteht, darf scheitern. Danach die Übertragbarkeit auf GPU-B und `abl-model` (der Prompt wird auf einem Modell optimiert und gilt für mehrere).

### 4.3 Hermes und Codeagent (Phase 3, nur Plan)

Hier gibt es nur lesende Helfer (`targets.py`), **keinen Bewerter und keinen Lauf**. `run_pilot` verweigert diese Ziele (Status 2).
Die Quellen werden nur gelesen, nichts wird dorthin geschrieben.

* **Codeagent** (eigener Coding-Agent, Pfad als Platzhalter in `targets.py`): Die Prompts sind einzeln adressierbare Dateien unter
  `harness_components/*.md` mit `{{variable}}`-Platzhaltern (Aufgabe, Fortsetzung, Eskalation, Impuls, Gegenspieler). Das passt zu GEPA:
  eine Komponente je Datei. `HARNESS_COMPONENTS_DIR` erlaubt, einen Kandidatensatz zu erproben, ohne den laufenden anzutasten.
  Die Prüfung
  `check_codeagent_candidate` stellt sicher, dass kein Platzhalter verloren geht. Offen ist der Bewerter: die Evals unter `evals/` und
  der Gegenspieler-Prompt brauchen echte Aufgaben mit Sandkasten und sind teuer. Hier ist `verifiers` zu prüfen.
* **Hermes** (`~/.hermes`): Systemprompt aus `SOUL.md` und dem Abschnitt `agent` der `config.yaml`. Diese Dateien und `memories/`
  enthalten Persönliches und die Eskalationskette; **nichts davon wird in Trainings- oder Validierungsdaten kopiert**, und der Bewerter
  dürfte nur erfundene Gesprächsfälle nutzen. Vor Beginn ist die Freigabe durch den Betreiber nötig.

## 5. Daten: synthetisch oder öffentlich, keine vertraulichen Daten

* Es gibt **keine Schnittstelle, die fremde Dateien als Trainings- oder Validierungsdaten einliest.** Beide Datensätze entstehen
  im Code aus einem Seed (`data.py`). Der Lauf kann deshalb gar keine vertraulichen Daten sehen.
* Der Rechtssatz aus öffentlichen Normen (`eval/legal_set/build.py`) ist als Ergänzung für Ziel 1 vorgesehen. Er prüft dort schon
  Lizenz, Klasse `lokal-offen` und die privaten Sperrmarken (`gateway.restricted_sources`, ohne Ausschalter). Er speichert aber nur den
  Hash der Passage; ein Lader, der Passage und Frage zusammenbringt, fehlt (offener Punkt). Die Sperren werden dabei nie aufgeweicht.
* Aufteilung nach Thema, nicht nach Item: Kein erfundenes Wort und keine Zahlenkombination des Trainingssatzes steht im Validierungs- oder
  Referenzsatz. Der Test `test_inject_splits_share_no_topic_chunk_or_question` hält das fest.
* Reflexionsvorlagen und Regeln verbieten Beispielwerte im Prompt (Ziffern in der Kopfzeile, Wörter der Aufgaben im Systemprompt).
* Die Modelle sehen nur diese erfundenen Texte. Die Anfragen tragen keine Kunden- oder Personendaten.

## 6. Modelle, Netz und Limits

* **Modelle.** Aufgabenmodell und Reflexionsmodell stehen in der Konfiguration (`models.task`, `models.reflection`) und müssen in
  `models.allowed` stehen. Vorschlag: beide `gpu-a` (siehe Abschnitt 9 zur Frage, ob die Reflexion ein größeres lokales Modell
  bekommt). Namen mit Cloud-Präfix (`openai/`, `anthropic/`, `azure/`, `gemini/`, `bedrock/` und weitere) und Namen mit `cloud` werden verweigert, auch wenn
  sie in die Liste geraten. Eine leere Liste verweigert alles.
* **Ziel.** `--litellm-url` muss `http` sein und auf eine private Adresse, `localhost` oder einen Clusternamen zeigen. Die Ports
  18000, 18102 und 18104 lehnt `run_arm.Target.parse` ab; sie gehören den laufenden Evals.
* **Gateway und Sperren.** Der Pilot spricht LiteLLM direkt (Arm `N`-artig) und läuft nicht durch das Gateway. Damit gibt es keinen Weg in
  die Eskalation und keine Berührung der restricted- oder confidential-Sperre. Der Schritt „mit Gateway“ gehört in die Folgeprüfung
  (Client-Kennung `eval-harness`, Policy ohne Cloud).
* **Keine Limits.** Kein Token-Limit in irgendeinem Request (`assert_no_caps`), keine Zeitgrenze beim Lesen (nur beim
  Verbindungsaufbau, wie in `run_arm.py`), Streaming, damit eine lange Denkphase nicht wie eine tote Verbindung aussieht. Die
  Startprüfung durchsucht die Skripte des Pilots, die Konfiguration und die Umgebung und verweigert den Lauf bei einem Fund (Status 4).
  Angehalten wird nur durch das Budget `max_metric_calls` oder die Stoppdatei.
* **Schlüssel.** Aus einer Datei außerhalb des Repositorys (`--key-file ~/.config/harness-gateway/secrets/<Schlüsseldatei>`), nie ausgegeben, nie im Ergebnis.
* **GPU.** `workers: 2`, wie die Harness. Läufe nur im vereinbarten Fenster; die Karten bedienen auch andere.

## 7. Ablauf und Aufwand

| Schritt | Inhalt | Ergebnis |
|---|---|---|
| 0 | Konfiguration kopieren, Modellnamen, Erlaubnisliste, Fenster klären | Plan (`python -m eval.gepa.run_pilot --target inject`) |
| 1 | Rauchlauf Ziel 1: `--max-metric-calls 40` | Transport, Rückmeldungen, Format der Reflexionsantwort geprüft |
| 2 | Lauf Ziel 1 (Budget 700) | `result.json`, Schlussvergleich auf dem Referenzsatz |
| 3 | zweiter Lauf mit anderem GEPA-Seed | Streuung zwischen Läufen; ein Ergebnis zählt nur, wenn beide Läufe in dieselbe Richtung gehen |
| 4 | Rauchlauf und Lauf Ziel 2 (Budget 500) | wie oben; danach Folgeprüfung T3 |
| 5 | Bericht (deutsch) und Änderungsvorschlag | Entscheidung durch den Betreiber |

Größenordnung aus dem Plan (`run_pilot` rechnet sie aus; es ist eine Schätzung, kein Versprechen):

| Ziel | Budget | Aufgabenanfragen | Reflexionsanfragen | volle Validierungsläufe |
|---|---|---|---|---|
| Injektionsblock | 700 Metrikaufrufe | etwa 700 (eine je Item) | etwa 30 bis 55 | etwa 4 bis 27 |
| Systemprompt | 500 Metrikaufrufe | bis etwa 1500 (bis zu sechs je Fall) | etwa 25 bis 45 | etwa 3 bis 21 |

Dazu der Schlussvergleich (Startkandidat zweimal, bester Kandidat einmal auf dem Referenzsatz).

```
python -m eval.gepa.run_pilot --target inject --config <Kopie der Konfiguration> \
    --litellm-url http://<LiteLLM> --key-file ~/.config/harness-gateway/secrets/<Schlüsseldatei> --run-id 2026-12-NN-g1 --execute
```

Der Befehl ist **nicht** ausgeführt worden. Ohne `--execute` entsteht nur der Plan.

## 8. Was geprüft ist

* `tests/test_gepa_render.py`: Startkandidat byte-gleich zur Produktion, jede Regel mit Grund, gefälschter Rahmen.
* `tests/test_gepa_data.py`: Seed-Treue, Aufteilung ohne Überschneidung, richtige Lösung im Block, Köder vorhanden, Referenzfälle gleich den
  Originalen, **gleiche Urteile wie `tool_loop_eval_gateway.score`** auf typischen Ergebnissen aller sieben Fälle.
* `tests/test_gepa_adapters.py`: Orakel gibt 1, falsches Modell 0, ungültiger Kandidat ohne Modellaufruf, Transportfehler laufen durch.
* `tests/test_gepa_lm.py`: gegen einen kleinen Server auf `127.0.0.1`: Strom, Werkzeugaufrufe, alle Fehlerarten, Verweigerung von Cloud, fremdem Host und reservierten Ports.
* `tests/test_gepa_run_pilot.py`: Plan sendet nichts, Verweigerungen, Lauf mit Attrappen, und mit installiertem GEPA die **echte
  Maschine** gegen Attrappen als Modelle (ein Kandidat wird vorgeschlagen, angenommen und im Schlussvergleich besser bewertet; ein
  Transportfehler stoppt mit Status 3). Ohne installiertes GEPA werden diese beiden Tests übersprungen.
* `tests/test_gepa_hygiene.py`: nichts im Temp-Verzeichnis des Systems, kein verbotener Name (private Liste), keine Limits in den Skripten, kein Cloud-Paket, kein Schlüssel im Code, Plan und alle Module laufen auch bei nicht installiertem GEPA.

**Nicht geprüft:** Verhalten echter Modelle, Qualität der Vorschläge, Dauer, Verhalten von LiteLLM bei sehr langen Strömen.

## 9. Risiken

* **Rauschen.** Temperatur 0 ist nicht reproduzierbar, und die Minibatch-Entscheidung (vier Items) ist grob. Gegenmittel: Rauschboden, zwei
  Läufe, Entscheidung nur auf dem Referenzsatz.
* **Reflexion mit dem Aufgabenmodell.** Ein kleines Modell schreibt vielleicht schwache Vorschläge. Variante: ein größeres lokales
  Modell für die Reflexion (dann zuerst die Erlaubnisliste und die GPU-Last klären).
* **Überanpassung auf die Erfindungen.** Regeln und Vorlagen halten Beispielwissen aus den Texten; der Referenzsatz hat andere Themen.
* **Ziel 1 ändert den Rahmen.** Eine andere Kopfzeile wirkt auf Neuheitsfilter, Ledger und Kosten; deshalb die Regeln und die Parametrisierung vor der Übernahme.
* **Lange Ströme.** Läuft ein Ingress mit Leerlaufgrenze davor, ist der direkte Dienstname vorzuziehen.
* **Versionsbindung.** `gepa==0.1.4` fest; ein Update ist eine eigene Prüfung (`gepa.optimize` hat viele Parameter, die sich ändern).

## 10. Offene Punkte

1. Modellnamen, LiteLLM-Adresse, Schlüsseldatei und das GPU-Fenster für den ersten Rauchlauf.
2. Reflexionsmodell: dasselbe wie das Aufgabenmodell oder ein größeres lokales.
3. Budget je Ziel (Vorschlag in der Konfiguration) und die Zahl der Wiederholungsläufe.
4. Parametrisierung der Rahmenkonstanten (`BLOCK_HEAD`, Passagenzeile) in `insert.py`, `novelty.py` und Ledger, bevor ein Ergebnis übernommen werden kann.
5. Lader für den Rechtssatz mit Passagen (öffentliche Quellen) als zweite Datenquelle für Ziel 1.
6. Phase 3: Bewerter für Codeagent (und ob `verifiers` dafür taugt) und die Freigabe, überhaupt an den Hermes-Prompts zu arbeiten.
7. Ob die Folgeprüfung T3 für den neuen Systemprompt in die Wellenplanung aufgenommen wird.
