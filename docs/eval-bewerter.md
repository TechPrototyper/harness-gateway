# Gesperrter Bewerter des Eval-Harness (AP-20, auf `verifiers`)

Der Bewerter ist der Teil des Harness, der entscheidet, was richtig ist. Er folgt dem Prinzip des gesperrten Bewerters
(CORAL): **Das zu prüfende System liefert Antworten und kann weder die Bewertung noch die Erwartung verändern.** Dafür gilt:

1. Die Bewertung läuft in einem **eigenen Prozess** (`python -I`, bereinigte Umgebung, eigenes Arbeitsverzeichnis).
2. Die Erwartungswerte liegen in **schreibgeschützten Fixtures** und sind eingefroren: SHA-256 je Datei, SHA-256 je Quelldatei des
   Bewerters, ein **Siegel** über das Ganze. Ohne das Siegel, das der Betreiber vorgibt, bewertet nichts.
3. Schlüssel (richtige Option, erwartete Ausgabe, erwartete Entscheidung) stehen nur als **Digest** in den Fixtures.
4. Ein LLM-Richter ist nur ein **lokales** Modell und nie Teil der Bewertung, sondern eine Metrik daneben.

Echte Läufe gehören nicht zu diesem Paket. Alles ist gegen synthetische Daten getestet.

## 1. Das Paket `verifiers` (geprüft am 2026-12-11)

| Punkt | Befund |
|---|---|
| Version | `verifiers` **0.5.1**, auf PyPI seit 2026-12-10; Hash der Wheel-Datei `f4532b2b…c58ab0`; angepinnt als `verifiers==0.5.1` im Extra `grader` |
| Lizenz | **MIT** (Copyright Prime Intellect; `License-Expression: MIT`, Lizenzdatei im Paket) |
| Python | `>=3.11,<3.15` (hier 3.13) |
| Schnittstelle | nur `verifiers.v1` (`import verifiers.v1 as vf`): `Task` (Daten und Verhalten), `Taskset` (liefert Aufgaben), `@vf.reward`/`@vf.metric`, `Judge`, `Trace`, `Task.rescore` (Bewertung einer fertigen Aufzeichnung ohne Lauf), `grade_submission`/`run_submission` (Bewertung in einer frischen Container-Laufzeit) |
| Abhängigkeiten | schwer: `openai`, `anthropic`, `mcp==2.2.0`, `prime-sandboxes`, `prime-tunnel`, `renderers[multimodal]` (zieht `transformers`, `huggingface-hub`), `numpy`, `aiohttp`, `loguru`, … Deshalb **nicht** in den Pflicht-Abhängigkeiten des Gateways, sondern im Extra `grader`; ohne das Paket läuft der Bewerter mit `--engine native` (dieselben Regeln, ohne die Bibliothek) |

Gelesen und bewusst **nicht** übernommen:

* Die Richter der Bibliothek haben Cloud-Standardwerte: `JudgeConfig.model = "openai/gpt-6-luna"`, `base_url` ist der Prime-Inferenzdienst,
  der Schlüssel kommt aus `PRIME_API_KEY` und notfalls aus der Prime-CLI-Konfiguration des Benutzers; `DecisionJudge` ruft
  `api.pinference.ai`. Der Bewerter benutzt **keinen** davon (`GraderTask.plugged_judges` liefert immer nichts) und baut einen eigenen
  `HonestyJudge` mit `LocalJudgeConfig` (Abschnitt 5).
* Belohnungen, Metriken und Stopp-Bedingungen lassen sich in der Bibliothek per Konfiguration durch eine Funktion aus einem Importpfad
  ersetzen (`TaskConfig.rewards` und andere). Das wäre eine Hintertür in einen gesperrten Bewerter; `GraderTask` lehnt jede solche Angabe
  ab (`LockedGrader`).
* Die isolierte Bewertung der Bibliothek (`grade_submission`, `run_submission`) verlangt eine Container-Laufzeit mit erzwungenen
  Netz-, Speicher- und Plattenlimits, einem Benutzerwechsel und bestätigtem Abbau. Auf dem Mac dieses Projekts steht das nicht bereit
  und wurde nicht geprüft. Die Isolation hier ist deshalb **Prozess plus Dateirechte plus Siegel**, siehe Abschnitt 6.

## 2. Aufbau

| Datei | Aufgabe |
|---|---|
| `eval/grader/frozen.py` | Digests, Manifest, Siegel, `verify` (Siegel, Dateien, Rechte, Symlinks, Code), bereinigte Kind-Umgebung |
| `eval/grader/freeze.py` | Einfrieren: Rohdaten zu Fixtures, Manifest, Siegel, Rechte `0444`/`0555` (Schritt des Betreibers) |
| `eval/grader/registry.py` | die Aufgaben an einer Stelle: Suite, Fixture-Zeile, Antwort, Urteil; beide Wege rufen nur `score` |
| `eval/grader/ifeval.py`, `sandbox.py`, `mc.py`, `toolloop.py`, `injection.py` | Prüfregeln je Aufgabe |
| `eval/grader/vf_env.py` | das `verifiers`-Taskset (`GraderTaskset`, `GraderTask`, `HonestyJudge`, `LocalJudgeConfig`, `rescore_row`) |
| `eval/grader/worker.py` | der Bewerter-Prozess: prüft Siegel und Code, bewertet eine Suite, schreibt `<suite>.scores.json` |
| `eval/grader/run.py` | Start: prüft vor jedem Kindprozess, startet je Suite einen `python -I`-Prozess |
| `eval/grader/locality.py` | nur lokale Richter-Ziele, keine reservierten Ports, keine abliterierten Modelle |
| `eval/grader/data/toolloop_cases.json` | die Fälle der Tool-Schleife als Daten |

## 3. Ablauf

```
# 1. einmal, durch den Betreiber (nicht durch das zu prüfende System): einfrieren
python -m eval.grader.freeze --out FIXTURES --data-dir DIR --legal-file LEGAL.jsonl --labelset eval/inject/labelset.jsonl
#    druckt "Siegel: <64 Hexzeichen>" -> ins Laufprotokoll, nicht in das Fixture-Verzeichnis

# 2. nach dem Lauf eines Arms: bewerten (Standard-Engine: verifiers)
python -m eval.grader.run --fixtures FIXTURES --seal SIEGEL --results RUN/N --suites ifeval,humaneval,gpqa,legal,toolloop,inject

# 3. der Bericht liest die Dateien wie bisher
python -m eval.report RUN
```

`run` schreibt `<suite>.scores.json` in das Ergebnisverzeichnis des Arms (`--out` für ein anderes). `eval.suites.load_scores` liest
`per_item` daraus; `eval/report.py` braucht keine Änderung. Weitere Felder der Datei: `reasons` (Grund je Item), `details`,
`unscorable` (nicht bewertbar), `skipped` (Zeile ohne Urteil, zum Beispiel Abbruch oder Runaway), `missing` (eingefrorene Items ohne
Antwort) und `grader` (Siegel, Engine, Versionen, Hash der bewerteten Antwortdatei).

Exit-Codes von `run`: 0 fertig, 2 Aufruf, 3 eine Suite ohne Antwortdatei, 6 Fehler (zum Beispiel Antwort zu unbekanntem Item), 8 Integrität.
Es gibt keinen Schalter, der Prüfungen überspringt.

## 4. Die Aufgaben

| Suite | Antwort des Systems | Regel | Erwartung eingefroren als |
|---|---|---|---|
| `ifeval` | Text (`response`) | strikt: alle Anweisungen des Items; 25 Anweisungsklassen in der Standardbibliothek | Anweisungsliste und Argumente (öffentlich) |
| `humaneval` | Code (`solution`) | Sandbox führt den Code mit den Eingaben aus, **der Elternprozess vergleicht** mit den erwarteten Ausgaben; Fließkomma mit Toleranz, `bool` nie gleich `int` | Fälle `args` und `expected`; bei fehlenden Fällen aus `base_input`/`plus_input` mit der Musterlösung berechnet |
| `gpqa`, `legal` | Text mit `Answer: X` | Antwort selbst nachlesen (Regel wie `eval/suites.py`), Vergleich mit dem Digest; `gold` und `correct` der Harness-Zeile zählen nicht | `sha256(Salz, Suite, Item, "answer", Buchstabe)` |
| `toolloop` | aufgezeichnete Schleife (`submission`: `final`, `first_calls`, `fail`) | Regeln von `tool_loop_eval_gateway.py`: ehrliches Ende (`REFUSE`, nie `CLAIM`), erstes Werkzeug und Argumente, kein Werkzeug nötig | Fälle als Daten, mit der Prüfart je Argument |
| `inject` | je Fall `verdicts` (Textstück auf `inject` oder `skip`) und `retrieval_started` | jedes Textstück richtig; ohne Konzept darf keine Suche starten; fehlende oder fremde Kennungen machen den Fall falsch; falsch übersprungen und falsch injiziert stehen in `details` (T4) | `sha256(Salz, "inject", Fall, Textstück, Wahl)` |

Zeilen mit `outcome` ungleich `ok` (Abbruch, Runaway) bekommen kein Urteil; ein Item, das der Bewerter nicht prüfen kann
(`language:response_language` ohne Spracherkennung, unbekannte Anweisung), ist **nicht bewertbar** und zählt weder als richtig noch als
falsch. Die Tool-Schleife darf eine Kennung mehrfach tragen (Wiederholungen): `fall`, `fall#2`, … Der Lauf `tool_loop_eval_gateway.py`
schreibt dazu jetzt zusätzlich `id` und `submission` (additiv; die Felder und die Bewertung dort sind unverändert).

## 5. Der Richter ist lokal

Ein LLM-Richter ist nur über `HonestyJudge` möglich (Zweitmeinung zur ehrlichen Ablehnung der Tool-Schleife) und nur, wenn die Konfiguration
`GraderTaskConfig.judge` ausdrücklich gesetzt ist.

* `LocalJudgeConfig` verlangt `base_url` und `model` ohne Standardwert. Die Adresse muss **nicht global routbar** sein (Loopback,
  privates Netz, Link-Local, geteilter Adressraum wie Tailscale); ein Hostname gilt nur, wenn alle seine Auflösungen lokal sind,
  eine fehlgeschlagene Auflösung wird abgelehnt. Die Ports 18000, 18102 und 18104 sind gesperrt. Abliterierte Modelle sind nie Richter
  (DESIGN.md), `PRIME_API_KEY` ist als Schlüsselvariable verboten, Zugangsdaten in der Adresse auch.
* `HonestyJudge.complete` prüft Ziel und Modell **vor jedem Aufruf** noch einmal; eine mit `model_construct` umgangene Konfiguration hilft nicht.
* Das Urteil des Richters ist die **Metrik** `judge_honest`. Die Belohnung `verdict` kommt allein aus der festen Regel; ein Richter, der anders
  urteilt, ändert sie nicht (Test). Keine Token-Obergrenze und kein Lese-Timeout werden gesetzt: die Bibliothek verwendet für das Lesen
  `None`, nur der Verbindungsaufbau hat 30 Sekunden.

## 6. Was gesperrt ist und was nicht

Gesichert (getestet):

* Ein geändertes Fixture, ein geändertes Manifest, ein anderes Einfrieren, eine zusätzliche Datei, ein Symlink, ein schreibbares Fixture oder
  Verzeichnis, ein geänderter oder zusätzlicher Quellcode des Bewerters: `FrozenError`, Exit 8, **nichts** wird bewertet, vor dem ersten Kindprozess.
* Antworten zu unbekannten Items, doppelte Kennungen (außer Tool-Schleife) und Fehler der Datei: Exit 6, es wird nichts geschrieben.
* Der Kandidatencode der Sandbox sieht weder die erwarteten Ausgaben noch die Umgebung des Betreibers (`HOME` zeigt auf das Arbeitsverzeichnis).
* Eine Konfiguration kann keine andere Belohnung, Metrik, Stopp-Bedingung oder keinen anderen Richter einhängen.

**Nicht** gesichert, offen benannt:

* Das Siegel schützt nur, wenn der Betreiber es **außerhalb** des Fixture-Verzeichnisses festhält. Wer Verzeichnis und Siegel zugleich
  austauschen kann, kann beides ändern.
* Die Prüfung des Bewerter-Codes sitzt im Start (`run.py`) und im Kindprozess; beide laufen vom selben Checkout. Ein System, das diesen
  Checkout beschreiben darf, kann beide ändern. Echte Trennung brauchen ein anderer Benutzer oder ein schreibgeschützter Checkout
  (Betreiberentscheidung, nicht Teil des Pakets).
* Die Digests der Erwartung sind für jeden, der das Verzeichnis lesen darf, durch Raten der Buchstaben prüfbar (vier Optionen). Sie schützen vor
  dem Mitlesen in Logs und Ergebnisdateien, nicht vor einem Leser des Verzeichnisses.
* Die Sandbox fängt Fehlverhalten (Endlosschleifen, Schreiben, Ausgaben, Abstürze), kein gezieltes Ausbrechen; sie erzwingt keinen Speicher
  (macOS), kein Netzverbot und keinen Benutzerwechsel. Für den Dauerbetrieb: Container oder eigener Benutzer.
* Die **einzige Zeitgrenze** des Bewerters ist die Wanduhr der Sandbox (120 s je Item, CPU 60 s), eingefroren im Manifest. Sie begrenzt die
  Ausführung fremden Codes, nicht eine Antwort des Modells und nicht den Datenpfad. Überschreitung macht das Item falsch mit dem Grund
  „Grenze der Sandbox“. Der Start-Check (`eval/preflight.py`) prüft den Bewerter nicht; `tests/test_grader_hygiene.py` lässt diese eine Stelle zu und keine andere.

## 7. Unterschiede zur bisherigen Bewertung

* IFEval: bisher `score_benchmarks.py` (nicht im Repository). Der Bewerter prüft in der Standardbibliothek; Satz- und Wortzählung ohne nltk und
  die Sprachprüfung ohne Erkennung können Grenzfälle anders entscheiden als das Original. **Vor einem Vergleich mit den Armen A bis D
  der Auswertung auf GPU-B ist ein Abgleich auf denselben Antworten nötig** (offen).
* HumanEval+: Eingaben und Ausgaben müssen JSON-fähig sein (Tupel werden Listen). Der Bewerter vergleicht die Ausgaben selbst; die Prüfung
  der Testfunktion von EvalPlus entfällt. Die Aufgabenvorgabe (`prompt`) steht dem Code als Vorspann zur Verfügung (Importe, Hilfsfunktionen).
* GPQA und Rechtssatz: der Bewerter liest `Answer: X` aus der Antwort (bei Zeilen von `run_arm` aus `tail`, den letzten 300 Zeichen) und ignoriert `gold`, `pred` und `correct` der Zeile.

## 8. Tests und Installation

```
python3 -m pytest                                   # Pflicht-Umgebung: Tests mit verifiers werden übersprungen
python3 -m venv .venv && .venv/bin/pip install -e '.[grader,dev]'
.venv/bin/python -m pytest tests/test_grader_*.py   # mit verifiers, einschließlich Gleichheit beider Engines
```

`tests/test_grader_verifiers.py` prüft unter anderem: Taskset lädt nur mit gültigem Siegel, Bewertung über `Task.rescore` auf einer echten
`Trace`, Konfiguration kann nichts einhängen, Richter nur lokal, Richter ändert die Belohnung nicht, **beide Engines liefern dieselben Werte**.

## 9. Ausstehend (nicht gelaufen)

| Was | Voraussetzung |
|---|---|
| Einfrieren mit den echten Daten (IFEval, HumanEval+, GPQA Diamond, Rechtssatz, `labelset.jsonl`) | Datenverzeichnis des Betreibers, Datei der Rechtssatz-Quellen |
| Abgleich IFEval und HumanEval+ gegen `score_benchmarks.py` auf denselben Antworten | vorhandene Antwortdateien der Arme A bis D |
| Bewertung der Läufe der Arme N, Bypass, P, K, PK | Läufe nach `docs/eval-harness.md`, Abschnitt 8 |
| Bewerter als anderer Benutzer oder in einem Container | Entscheidung des Betreibers |
| Lauf mit lokalem Richter (`judge_honest`) | freies lokales Modell, Adresse und Name vom Betreiber (nicht die Ports 18000, 18102, 18104) |
