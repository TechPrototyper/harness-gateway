# Eval-Harness „Gateway gegen Ist“ (AP-20)

Für alle, die einen Lauf starten oder einen Bericht lesen. Die Messpläne stehen in `DESIGN.md`, Abschnitt (h).
Dieses Paket baut das Werkzeug und prüft es gegen Attrappen. **Kein Lauf gegen ein echtes Modell hat stattgefunden.**
Welche Läufe fehlen, steht in Abschnitt 8.

## 1. Was dazugehört

| Datei | Aufgabe |
|---|---|
| `eval/run_arm.py` | führt einen Arm auf einer oder mehreren Suiten aus (Client, Wiederaufnahme, Zuordnung von Fehlern) |
| `eval/preflight.py` | Startprüfung: verweigert den Lauf, wenn ein Token- oder Zeitlimit gefunden wird |
| `eval/suites.py` | Aufgabensätze, Prompts und Bewertung (GPQA, IFEval, HumanEval+, Rechtssatz) |
| `eval/stats.py` | McNemar, exakter Binomialtest, Nichtunterlegenheit, Überlegenheit, Rauschboden, Wilson-Intervall |
| `eval/legal_set/build.py` | baut den Rechtssatz aus lokal abgelegten öffentlichen Quellen |
| `eval/report.py` | deutscher Bericht mit Freigabekriterien (`bericht.md`, `bericht.json`) |
| `tests/test_eval_*.py`, `tests/stubs/eval_engine.py` | Tests gegen Attrappen und gegen ein echtes Gateway vor der Engine-Attrappe |

Die Aufgabentexte, die Optionsreihenfolge bei GPQA (`Random(1000 + i)`), die Antwortform und die Code-Extraktion sind
die eines früheren privaten Benchmark-Runners (`bench_resume.py` und `eval_suite.py`). Dadurch bleiben die neuen Arme mit den Armen A bis D
des Basis-Evals vergleichbar. Die beiden Skripte werden nicht importiert: sie führen beim Import schon Code aus, und
`eval_suite.py` kennt Token-Obergrenzen, die die Startprüfung ablehnen würde.

## 2. Die Arme

| Arm | Weg | Header an das Gateway |
|---|---|---|
| `N` | direkt an LiteLLM (der Ist-Zustand), kein Gateway | keine |
| `Bypass` | über das Gateway, nur Transportkern | `X-Gateway-Bypass: all` |
| `P` | nur Arbeitsprotokoll | `Disable: inject,route,toolguard,jsonguard`, `Enable: protocol` |
| `K` | nur Wissensinjektion | `Disable: protocol,route,toolguard,jsonguard`, `Enable: inject` |
| `PK` | beides | `Disable: route,toolguard,jsonguard`, `Enable: protocol,inject` |

Der alte Proxy („Alt“, die Arme B und D des Basis-Evals) liegt als Ergebnis vor und wird nicht erneut gefahren.
In allen Gateway-Armen ist der Router aus, damit das Modell bleibt, wie es genannt wurde. Jede Anfrage trägt
`X-Inference-Client-Id` (Standard `eval-harness`, siehe `policy.example.yaml`), eine eigene `X-Request-Id` und eine eigene
`X-Gateway-Session` je Item, damit Ledger und Pseudonymtabelle nie von einem Item ins nächste wirken.

**Der Arm muss sein, was er heißt.** Das Gateway meldet im Antwort-Header `X-Gateway-Applied`, was es angewendet hat.
Passt das nicht zum Arm (zum Beispiel meldet `K` die Injektion als `off`), bricht der Lauf mit Status 5 ab und schreibt
nichts. So kann kein Arm unbemerkt etwas anderes messen. Ob die Injektion in einem Item tatsächlich Blöcke eingefügt hat,
steht je Zeile in `inject_blocks`; der Bericht warnt, wenn sie nie etwas eingefügt hat.

`--replica 2` schreibt einen zweiten Lauf desselben Arms in das Verzeichnis `N-r2`. Das Paar `N` gegen `N-r2` ist der
**Rauschboden**: Temperatur 0 ist nicht reproduzierbar, also zählt ein Unterschied zwischen Armen nur, wenn er signifikant
**und** größer als dieser Boden ist.

## 3. Aufruf

```
python -m eval.run_arm --run 2026-12-NN-a --arm N --suites gpqa,ifeval,humaneval,legal \
    --data-dir <Aufgabendaten> --legal-file <legal.jsonl> --model <Modellname> --key-file ~/.config/harness-gateway/secrets/<Schlüsseldatei> \
    --direct-url http://<LiteLLM> [--gateway-url http://<Gateway>] [--gateway-log <gateway.log>] [--workers 2] [--limit 50]
```

* Aufgabendaten: `gpqa_diamond.csv`, `ifeval.jsonl`, `humanevalplus.jsonl` (öffentliche Benchmarks, lokal abzulegen),
  der Rechtssatz als `legal.jsonl`.
* Arme außer `N` brauchen `--gateway-url`. Die Arme `P`, `K`, `PK` brauchen zusätzlich `--gateway-log` (siehe 5).
* Ergebnisse: `<results-dir>/<run>/<arm>/…`. Standard von `--results-dir` ist
  `runs/eval-results` im Repository (von git ignoriert; oder `EVAL_RESULTS_DIR`).
* `--dry-run` macht Startprüfung und Plan, sendet nichts. `--limit N` nimmt die ersten N Items je Suite (Rauchlauf,
  Stichprobe aus T1); das ist keine Grenze für eine Antwort.
* Die Ports 18000, 18102 und 18104 lehnt der Client als Ziel ab. Es gibt nur `http`-Ziele (lokal oder im Cluster).
* Exit-Status: 0 alles fertig, 3 Items offen, 4 Startprüfung verweigert, 5 Arm nicht wirksam, 6 Anmeldung oder Freigabe
  fehlerhaft (401/403), 7 Ergebnisverzeichnis gehört zu einem anderen Lauf, 2 falscher Aufruf.

## 4. Startprüfung (Token- und Zeitlimits)

Vor jedem Lauf sucht `eval/preflight.py` in den Skripten des Harness, in allen mit `--scan <Datei oder Verzeichnis>`
genannten Skripten (zum Beispiel einem fremden Runner) und in der Umgebung nach Grenzen. Gefunden werden:

* Umgebung: `MAX_TOKENS_OVERRIDE`, `CODER_MAX` und jede Variable mit `MAX_TOKENS`, `MAX_COMPLETION_TOKENS`,
  `MAX_NEW_TOKENS` oder `TIMEOUT` im Namen, wenn sie einen Wert außer leer, `0`, `none` oder `off` hat. Der Wert wird nie
  ausgegeben.
* Skripte: ein Token-Limit als Schlüsselwort oder Schlüssel, `timeout=<Wert>` (außer `None`), `settimeout(<Wert>)`,
  `Timeout(read=…)`, `--max-time` und `--timeout`.
* **Erlaubt** sind Zeitgrenzen für den Verbindungsaufbau (Zeilen, die `connect` nennen) und `timeout=None`.
* Zusätzlich prüft `build_body` jeden Request-Body und die mit `--extra-json` gegebenen Felder: ein Token-Limit an
  irgendeiner Stelle verweigert den Start.

Es gibt keinen Schalter, der die Prüfung überspringt; ein Test stellt das sicher. Der Client hat kein Lese-Timeout
(`settimeout(None)` auf dem Socket, TCP-Keepalive auf jedem Socket, nur der Verbindungsaufbau ist auf 10 s begrenzt).
Die Pausen zwischen Wiederholungen (`--retry-sleep`) sind keine Grenze für eine Anfrage. Der Herzschlag-Log
(`--heartbeat`, Standard 300 s) meldet offene Anfragen und bricht nie etwas ab.

## 5. Ergebnisse je Item, Wiederaufnahme, Fehlerzuordnung

* **Sofort geschrieben.** Jede Zeile geht nach dem Item mit Flush und `fsync` in `<suite>.part.jsonl`. Ein abgebrochener
  Schreibvorgang (halbe letzte Zeile) wird beim Lesen übersprungen; die nächste Zeile beginnt nach einem Zeilenumbruch.
* **Wiederaufnahme.** Ein Neustart überspringt jedes Item mit Zeile. Es gilt die erste Zeile je Kennung, keine Zeile wird je
  überschrieben. Erst wenn alle Items fertig sind, entsteht die vollständige Datei `<suite>.jsonl` in Item-Reihenfolge.
  `manifest.json` hält Arm, Modell, Replikat und die Item-Liste (Hash); ein Verzeichnis, das zu einem anderen Modell oder
  anderen Items gehört, wird nicht weiterbenutzt (Status 7), damit nichts vermischt wird.
* **Injektionsfehler gehören dem eigenen Item.** Jede Anfrage hat eine eigene Kennung. Der Harness liest das JSONL-Log des
  Gateways (`--gateway-log`) fortlaufend und zählt nur Fehlerzeilen der Stufen Injektion, Wissen, Ledger, Neuheit und
  Protokoll, deren `rid` genau dieser Kennung entspricht. Fehler gleichzeitiger Anfragen anderer Items landen nie beim
  falschen Item. Ein Item mit Injektionsfehler wird wiederholt; bleibt es dabei, steht es mit `inject_error` in der Datei und
  fehlt im Vergleich (es hat den Arm nicht gemessen). Ohne lesbare Logdatei starten `P`, `K` und `PK` nicht.
* **Transportfehler sind nie falsch.** Verbindungsfehler, 5xx, abgerissene Ströme, Fehlerereignisse im Strom und ein
  sauberes Ende ohne `finish_reason` gehen als Zeile mit Art und Versuch in `errors.jsonl`; das Item bleibt offen.
* **Abbrüche und Runaways** haben ein eigenes `outcome`: `abbruch` (die Engine endete mit `length`) und `runaway` (mindestens
  150 000 Ausgabetoken, wie die Schwelle des Watchdogs). Beide tragen kein Urteil (`correct` fehlt) und fehlen in jedem
  Paar; der Bericht zählt sie je Arm und Suite getrennt.
* **Offline bewertete Suiten.** IFEval und HumanEval+ bewertet weiter `score_benchmarks.py` (Sandbox); alternativ der gesperrte Bewerter
  `eval/grader` (`docs/eval-bewerter.md`), der dieselben Dateien `<suite>.scores.json` schreibt. Der Harness schreibt
  die rohen Antworten; das Ergebnis je Item kommt als `<suite>.scores.json` in das Arm-Verzeichnis (`per_item` als Objekt oder
  die Liste `strict_per_item` / `plus_per_item` in Item-Reihenfolge, Länge muss stimmen). Bis dahin steht im Bericht
  „Bewertung ausstehend“.

## 6. Der Rechtssatz

`python -m eval.legal_set.build --manifest sources.yaml --out DIR [--n 150] [--seed 20]`. Aufbau und Quellenformat stehen im
Kopf der Datei. Kurz:

* Multiple Choice im Format von GPQA (vier Optionen, `Answer: X`), damit die Bewertung genau ist und kein Richtermodell nötig
  wird. Vorlagen: Frist und Betrag einer Vorschrift (nur Absätze mit genau einer Angabe), dazu kuratierte Entscheidungen
  freier Rechtsprechung (Frage, vier Optionen, Lösung, Fundstelle in einer YAML-Datei).
* Die Frage nennt nur die Fundstelle (`Welche Frist nennt § 12 Abs. 1 …?`), nie den Normtext. Der Satz prüft also, ob lokales
  Fachwissen hilft.
* **Nur lokale, öffentliche Eingaben.** Das Modul öffnet keine Verbindung. Die Texte legt der Betreiber vorher ab; zulässig sind
  amtliche Werke (§ 5 UrhG), gemeinfreie Texte, CC0 und die Datenlizenzen Deutschland. Quellen anderer Lizenz oder der
  Klasse lizenzierter Quellen werden abgelehnt.
* **Die restricted-Sperre bleibt.** Jeder Quelltext und jedes Item geht durch dieselbe Prüfung wie der Gateway-Verkehr
  (`gateway.restricted_sources`, private Datei außerhalb des Repos). Trägt ein Text eine Kennzeichnung, wird die Quelle
  abgelehnt, ohne die Kennzeichnung zu nennen. Ist die private Datei nicht nutzbar, wird nichts gebaut. Es gibt keinen
  Schalter dafür. Ein Abgleich mit dem Fingerabdruck-Index findet hier nicht statt, weil das Gateway ihn noch nicht auswertet.
* Die Fach-Injektion setzt den wiederhergestellten Domänenindex voraus (lokaler Fachbestand, noch aufzubauen). Der
  Satz lässt sich unabhängig davon bauen und im Arm `N` messen.

## 7. Der Bericht

`python -m eval.report <Lauf-Verzeichnis> [--margin-pp 1.0]` schreibt `bericht.md` (deutsch, echte Umlaute) und
`bericht.json`: Stand je Arm und Suite („ausstehend“ wo nichts liegt), Genauigkeit mit Wilson-Intervall, Zählungen der
Abbrüche, Runaways, Injektionsfehler und Fehlversuche, Rauschboden, Paarvergleiche gegen `N` und die Freigabekriterien:

* **T1** (Bypass): der Unterschied zu `N` liegt auf keiner Suite über dem Rauschboden.
* **T4** (Injektion je Client): `K` oder `PK` ist auf **jedem** allgemeinen Benchmark nicht unterlegen (Marge 1 Prozentpunkt,
  einseitig 95 %, der strengere der beiden Grenzwerte aus `gateway/stages/route/stats.py`) **und** auf dem Rechtssatz besser
  (einseitiger exakter McNemar, 5 %). Fehlen Läufe, steht „ausstehend“; es folgt weder Freigabe noch Ablehnung.

Ohne diskordante Paare lässt sich Nichtunterlegenheit nicht belegen („Schweigen ist kein Beleg“). Bei kleinen Suiten
wie GPQA (198 Items) ist eine Marge von 1 Prozentpunkt deshalb schwer zu erreichen; `--margin-pp` ist die einzige Stelle,
an der der Nutzer das bewusst ändert.

## 8. Ausstehend (nicht gelaufen)

Alles, was ein echtes Modell braucht, ist vorbereitet und nicht gestartet:

| Messung | Voraussetzung | Befehl |
|---|---|---|
| Rauschboden: `N` zweimal auf IFEval, GPQA, HumanEval+, Rechtssatz | Modell frei (die Ports 18000, 18102 und 18104 gehören den laufenden Evals und werden nie benutzt), Aufgabendaten | `--arm N` und `--arm N --replica 2` |
| T1 Stichprobe (je 50 Items IFEval, GPQA, HumanEval+) | Gateway ausgerollt (AP-19), im Bypass | `--arm Bypass --limit 50` |
| Offline-Bewertung IFEval und HumanEval+ je Arm | `score_benchmarks.py` auf den rohen Antworten | `<suite>.scores.json` je Arm |
| Rechtssatz bauen | lokale Quellen (J-15) und private restricted-Datei | `python -m eval.legal_set.build …` |
| Arm `P` | Arbeitsprotokoll im Gateway (AP-10) | `--arm P --gateway-log …` |
| Arme `K`, `PK` | Injektion eingehängt (AP-10), Domänenindex wiederhergestellt, Wissensadapter | `--arm K`, `--arm PK` |
| T4 Prefill-Mehrkosten der Varianten `drop` und `keep` (J-6) | AP-10 | nicht Teil dieses Pakets |

Zum Zeitpunkt dieses Pakets meldet das Gateway für `inject` nur die Schalterstellung (`inject=0`, kein Einfügen); ein Lauf der
Arme `K` und `PK` würde heute also nichts anderes messen als `N` plus Gateway. Der Bericht warnt dann („nie injiziert“).
