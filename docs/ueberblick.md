# Überblick (ausführlich, deutsch)

Ausführliche Beschreibung der Komponenten, Einstellungen und Tests. Kurzfassung in `README.md`, Architektur in
`DESIGN.md`. Die Kennungen AP-01 bis AP-22 sind die Arbeitspakete aus `DESIGN.md` (i), J-1 bis J-15 die offenen
Entscheidungen aus `DESIGN.md` (j).

`/v1/*` wird an LiteLLM durchgeleitet; `POST /v1/chat/completions` durchläuft vorher das Opt-out-Protokoll (AP-04) und,
wenn die Stufen an sind, den Tool-Wächter (Anfrage bietet Werkzeuge an, AP-05, `docs/tool-waechter.md`) oder den
JSON-Wächter (Anfrage hat ein JSON-`response_format`, AP-06). Bieten beide Bedingungen zugleich, relayt der Tool-Wächter;
der JSON-Wächter meldet dann `jsonguard=skipped (tools offered)`. Der Router läuft nur im Schatten (AP-12, ändert nichts).
Danach folgen, wenn die Schalter an sind, das Arbeitsprotokoll und die Wissensinjektion (AP-10,
`docs/injektion-cachekosten.md`): Der Block geht an den Anfang des letzten Nutzer-Turns, im Tool-Loop byte-identisch aus
dem Ledger. Die Redundanzprüfung (AP-09, R0 bis R3) ist gebaut; ihre Schwellen sind noch nicht an echten Daten kalibriert
(`docs/redundanz-kalibrierung.md`). `X-Gateway-Applied` meldet die aufgelösten Schalter und die Zahl der eingefügten
Passagen (`toolguard=armed` und `jsonguard=armed` heißen: der Wächter läuft).

## Aufbau

| Pfad | Inhalt |
|---|---|
| `gateway/app.py` | ASGI-App (Starlette): `/_gw/health`, `/_gw/status`, `/_gw/metrics`, `/v1/*` als Durchleitung; Einstieg `python -m gateway [--check]` |
| `gateway/server.py` | uvicorn mit Keepalive auf jedem angenommenen Socket, Drain bei SIGTERM, Ausstieg mit Status 0 |
| `gateway/runtime.py` | gemeinsamer Zustand (Log, Register, Metriken, Upstream-Pool, Keepalive-Prüfprotokoll) |
| `gateway/transport/proxy.py` | die Durchleitung selbst (siehe unten) |
| `gateway/transport/sse.py` | SSE-Parser (nur vollständige Ereignisse, Bytes bleiben erhalten), Heartbeat, Fehlerereignis |
| `gateway/transport/upstream.py` | Upstream-Pool (httpcore), Socket-Optionen, Rücklesen der Optionen, Fehlerklassen |
| `gateway/transport/netbackend.py` | Netzwerk-Backend auf asyncio-Streams: erhält den Betriebssystemfehler (ETIMEDOUT bleibt ETIMEDOUT) |
| `gateway/transport/registry.py` | laufende Anfragen mit den vier Zeitpunkten, Drain-Zustand, letzte Anfragen |
| `gateway/obs/log.py`, `gateway/obs/metrics.py` | JSONL-Log ohne Inhalte, Prometheus-Text |
| `gateway/obs/watchdog.py` | In-process-Watchdog (AP-03): STALL, NOBYTES, RUNAWAY, UPSTREAM, nur Meldung (siehe unten). RUNAWAY ist kein Abbruchkriterium; über Schleifen entscheidet der Loop-Wächter |
| `deploy/alerts/gateway-rules.yaml`, `tools/stall_watchdog.py` | Alarmregeln als Vorschlag für die Metrik-Umgebung; portierter Stall-Watchdog für Läufe außerhalb des Clusters (AP-03) |
| `deploy/Dockerfile`, `deploy/requirements.lock`, `deploy/example/` | Abbild (festgenagelt, Nicht-Root, `HEALTHCHECK` auf `/_gw/health`) und generische Beispiel-Manifeste (AP-19) |
| `gateway/restricted_sources.py` | Ladepunkt der privaten Konfiguration lizenzierter Quellen mit Nutzungsbeschränkung (Schema, Rechteprüfung, fail-closed) |
| `gateway/config.py` | Einstellungen aus `GATEWAY_*`-Umgebungsvariablen, strenger Policy-Lader (unbekannte und doppelte Schlüssel sind Fehler) |
| `gateway/policy.py` | Policy-Datenmodell, nur Daten und die Durchsetzung der Sperren (kein Opt-out-Protokoll, das ist AP-04) |
| `gateway/optout.py`, `gateway/auth.py` | Opt-out-Protokoll (Header, Body-Feld `gateway`, Antwort-Hinweise) und Token-Speicher (AP-04, `docs/opt-out.md`) |
| `gateway/stages/toolguard.py`, `gateway/stages/repair.py` | Tool-Wächter (AP-05): Prüfungen, Modi, Retry-Entscheidung, Schema-Prüfung; deterministische JSON-Reparatur, eine Regelmenge in zwei Profilen (Tool-Argumente streng, Antworten des JSON-Wächters AP-06 nachsichtiger am Textende) |
| `gateway/transport/guardrelay.py` | Anbindung des Tool-Wächters an Stream und Body (Zurückhalten, Retry im selben Client-Stream, `usage` summieren) |
| `gateway/stages/loopguard.py` | Loop-Wächter (`docs/loop-waechter.md`): reine Erkennung ohne I/O. Tool-Ebene über die Historie eines Requests (derselbe fehlerhafte Aufruf, derselbe Aufruf mit demselben Ergebnis, Kreis ohne Zustandsänderung), Text-Ebene inkrementell über den Stream (wörtliche Periodizität oder häufiges 30-Gramm, kein Fortschritt, Persistenz; Ringpuffer und Rolling Hash, Speicher beschränkt). Anbindung in `gateway/transport/proxy.py` und `guardrelay.py` |
| `gateway/stages/jsonguard.py` | JSON-Wächter (AP-06): Reparatur, Schema-Prüfung, Retry mit Fehlerrückmeldung, 422; Zustandsautomat für Streams (siehe unten) |
| `gateway/stages/inject/retrieve.py` | Client des Wissensadapters (AP-07, `docs/wissensadapter-vertrag.md`); nutzt denselben httpcore-Stack wie der Transportkern; seit AP-10 auch der Titelexport (`GET /titles`) |
| `gateway/stages/inject/concepts.py`, `novelty.py` | Konzept-Extraktion und Neuheitsprüfung (AP-08); `InjectStage.evaluate` ist der Einstieg der Injektionsstufe |
| `gateway/stages/inject/insert.py`, `ledger.py`, `pipeline.py`, `titles.py` | AP-10: Blockformat und Einfügen, Ledger (State-Store oder Speicher), die Stufe (Ledger, Neuheit, Suche, Filter, Budget, Taint), Pflege des Titelindex |
| `gateway/stages/inject/redundancy.py`, `redundancy.yaml` | Redundanzprüfung (AP-09, `docs/redundanz-kalibrierung.md`): R0 Ledger/Marke, R1 IDF-Abdeckung und wörtliche Übernahme, R2 Einbettungsfenster, R3 Reranker (optional); alle Schwellen in der YAML-Datei, Grauzone wird injiziert |
| `gateway/stages/inject/embed_cache.py`, `embed_client.py` | Einbettungs-Cache nach Inhalts-Hash (je Anfrage nur neue Nachrichten), Kontextfenster, `Embedder`/`Reranker`-Schnittstelle; `HttpEmbedder` (Client des lokalen Einbettungsdienstes, nur lokale Ziele, eigenes Modul in der Netz-Erlaubnisliste) |
| `gateway/stages/protocol.py`, `gateway/stages/enrich.py` | AP-10: Arbeitsprotokoll-Block je Modell-Policy; Protokoll und Injektion in einem Durchgang über den Body |
| `eval/inject/` | beschrifteter Satz (T4, `labelset.jsonl`, `build_labelset.py`), Kalibrierung und Latenzmessung (`calibrate.py`), Attrappen (`standin.py`) (AP-09); Messstrecke für die Prefill-Kosten von `drop` gegen `keep` (`cache_cost.py`) und simulierte Prefix-Cache-Engine für den Trockenlauf (AP-10) |
| `pii/`, `eval/pii/` | PII-Erkennung als eigener Prozess und synthetischer Testkorpus (AP-14, `docs/pii-erkennung.md`); kein Teil des Gateway-Pakets |
| `gateway/stages/pseudo/` | Pseudonymisierer (AP-15): `mapping.py` (Sitzungstabelle), `surrogates.py` (Ersatzwerte), `mask.py` (Maskieren, Restprüfung, Stufe), `unmask.py` (Rückübersetzung, auch Stream und Tool-Argumente); `docs/pseudonymisierer.md` |
| `gateway/stages/pseudo/escalate.py`, `taint.py`, `essential.py` | Eskalationswächter (AP-16): jede gewährte Eskalation läuft hier durch (Berechtigung, restricted-Sperre mit Taint und Fingerabdruck, Tragfähigkeit, Maskieren, Prüfeintrag); `docs/eskalationswaechter.md` |
| `eval/pseudo/` | Beschriftungssatz der Tragfähigkeit (200 Prompts), Messung (`score_essential.py`), synthetische Kanarien-Passagen (`canaries/`) |
| `gateway/state/` | State-Store (AP-11): `store.py` (SQLite, WAL, asynchron), `crypto.py` (AES-GCM, Blind-Indizes, Schlüsseldatei), `schema.sql` |
| `gateway/stages/route/` | Router v0 (AP-12, `docs/router-v0.md`): `features.py` (Strukturmerkmale), `rules.py` (harte Regeln, Stickiness, Kaskade), `dominance.py` und `dominance.yaml` (Dominanztabelle mit Beleg je Zeile), `stats.py` (exakte Tests, Nichtunterlegenheit), `shadow.py` (Stufe im Transportkern, Log `route_decision`, mit Modell zusätzlich `route_model`) |
| `eval/route/` | Offline-Wiedergabe des Routers über die Arme A–D (`replay.py`) und Einsammeln der Einzelwerte (`collect.py`, `data/arms_per_item.json`); Router v1 (AP-13): `build_dataset.py`, `train.py`, `evaluate.py` (Nichtunterlegenheit, Latenz), `dataset.py` (Ablageregeln), `synthetic.py` (Korpus für Tests) |
| `gateway/stages/route/model.py` | Router v1 (AP-13, `docs/router-modell.md`): Encoder (Hash-Grundlinie, ONNX), Köpfe für Klasse, Verweigerungsrisiko, Wissensbedarf, Kalibrierung, Enthaltung, Dateiformat, Latenzmessung; läuft nur im Schatten (Logzeile `route_model`) |
| `policy.example.yaml` | kommentierte Beispiel-Policy, wird im Test vollständig validiert |
| `eval/run_arm.py`, `eval/preflight.py`, `eval/suites.py`, `eval/stats.py`, `eval/report.py`, `eval/legal_set/build.py` | Eval-Harness „Gateway gegen Ist“ (AP-20, `docs/eval-harness.md`): Arme N, Bypass, P, K, PK, Startprüfung gegen Token- und Zeitlimits, Wiederaufnahme, gepaarte Statistik, Rechtssatz, deutscher Bericht; getestet gegen Attrappen, echte Läufe stehen aus |
| `eval/grader/` | gesperrter Bewerter auf `verifiers` (AP-20, `docs/eval-bewerter.md`): schreibgeschützte Fixtures mit Hashes und Siegel, Bewertung in eigenem Prozess, lokaler Richter, Aufgaben IFEval, HumanEval+, GPQA, Rechtssatz, Tool-Schleife, Injektionsfälle; Extra `grader`; getestet gegen synthetische Daten, echte Läufe stehen aus |
| `eval/tool_loop_eval_gateway.py` | Tool-Schleife der Modell-Ablation mit dem zusätzlichen Arm `gateway` (T3) |
| `tests/stubs/engine_stub.py` | Engine-Attrappe: Chat, Stream, Tool-Calls, steuerbare Fehler |
| `tests/stubs/cloud_stub.py` | Cloud-Attrappe: zeichnet alles Empfangene auf, antwortet mit einem Echo |
| `tests/stubs/judge_stub.py`, `tests/cloudkeys.py` | Urteil-Attrappe (lokales Modell der Tragfähigkeit) und die Prüfung „kein Cloud-Schlüssel im Testlauf“ (AP-16) |
| `tests/stubs/common.py` | gemeinsame Basis (Threaded-Server, Aufzeichnung, Fehlerhilfen) |
| `tests/conftest.py` | Fixtures `engine_stub`, `cloud_stub`, `settings` |

## Der Eskalationswächter (AP-16)

Eine gewährte Eskalation (`X-Gateway-Escalate`, Client mit Recht und Token) geht nie direkt zum Maskieren. `EscalationGuard.run` prüft der Reihe nach
und hört beim ersten Nein auf: Berechtigung noch einmal, Taint aus der Anfrage, Taint der Sitzung im State, Fingerabdruck-Prüfung auf dem Original,
PII-Erkennung, Tragfähigkeit (Regeln, Risikowert, lokales Urteil), Ersetzen mit Restprüfung, Fingerabdruck-Prüfung auf dem maskierten Text.
**Kein Parameter hebt die restricted-Sperre oder die confidential-Sperre auf**, auch `allow-public` und `Bypass` nicht. „Unbekannt“ (Adapter, State, Urteil
nicht erreichbar) heißt Ablehnung. Jede Entscheidung schreibt eine Zeile `escalation_audit` ohne Inhalte. Neue Einstellungen: `GATEWAY_ESSENTIAL_URL`
und `GATEWAY_ESSENTIAL_MODEL`. Die Eskalation braucht außerdem `GATEWAY_KNOWLEDGE_URL` (mit `POST /taint/check`) und `GATEWAY_PII_URL`. Die Tests laufen
nur gegen `cloud_stub.py`; beim Start des Testlaufs werden Cloud-Zugangsvariablen entfernt und geprüft. Offen: der Lauf der Tragfähigkeit mit dem
echten Modell (`docs/eskalationswaechter.md`, „Ausstehend“).

## Zusammenschaltung der Stufen

* **Opt-out im Transportkern.** Der Chat-Body wird als Ganzes gelesen (kleines JSON), das Feld `gateway`
  entfernt, `process_request` löst Header, Feld, Client-Policy und Token auf. 400 und 403 beantwortet das
  Gateway selbst, nichts davon geht an LiteLLM. `X-Gateway-*`-Header erreichen LiteLLM nie, `Authorization`
  des Clients geht ohne Dienstschlüsselmodus unverändert weiter; mit `GATEWAY_SERVICE_KEY_SECRET` ersetzt das Gateway ihn bei jeder
  Anfrage durch seinen Dienstschlüssel (`docs/dienstschluessel.md`).
* **Rückmeldung.** `X-Request-Id`, `X-Gateway-Applied`, `X-Gateway-Model` als Antwort-Header; das Feld
  `gateway` steht neben `usage` im letzten Stream-Chunk bzw. im Antwort-Body, nie im Text. Nur Chunks mit
  Abschlussgrund oder `usage` warten bis `[DONE]`, alle anderen gehen sofort hinaus. Unter `Bypass: all`
  bleibt die Antwort byte-gleich. Ein Antwort-Body, der das Feld bekommt, wird vorher ganz gelesen; fällt der
  Upstream dabei aus, antwortet das Gateway mit 502 statt einer abgeschnittenen Nachricht.
* **Tool-Wächter (AP-05).** `plan_for(resolution, body)` entscheidet nach `Resolution` (Stufe, Bypass,
  Modus der Client-Policy), ob der Wächter läuft; `_Flow._relay` übergibt dann Antworten mit Status 200
  an `GuardRelayMixin` (Stream oder JSON-Body). Fehlerfreier Verkehr kostet keine zusätzliche
  Upstream-Anfrage und keinen Body-Parse. Policy: `clients.<id>.toolguard: {mode, max_retries}`.
* **Heartbeat** folgt `stages.heartbeat` der Client-Policy (auf Chat-Pfaden das Ergebnis der Auflösung,
  sonst die Policy des Clients aus `X-Inference-Client-Id`).
* **Start.** `GATEWAY_KNOWLEDGE_URL` (nur lokale Ziele) legt den Wissensclient an. Die Prüfung der
  Token-Geheimnisse (`TokenStore.audit`) steht im Startereignis und auf stderr; `/_gw/status` zeigt nur die Anzahl.
* **Namen.** Der gemeinsame Laufzeitzustand heißt `gateway/runtime.py` (vorher `state.py`, das mit dem
  Paket `gateway/state/` aus AP-11 kollidierte).

## Arbeitsprotokoll und Injektion (AP-10)

Zwei getrennte Stufen mit eigenen Schaltern (`protocol`, `inject`), beide nur für lokale Modelle: bei einer gewährten
Cloud-Eskalation und unter `Bypass: all` laufen sie nicht, und ohne Zusatz geht der Body byte-gleich hinaus.

* **Arbeitsprotokoll.** Ein fester Text an der System-Nachricht (Position 0; fehlt sie, wird eine eingefügt), je Modell
  wählbar (`GATEWAY_PROTOCOL_FILE`), nie mit etwas, das von Anfrage zu Anfrage wechselt. Er kostet den Präfix-Cache nichts.
* **Wissensblock.** Am Anfang des letzten Nutzer-Turns, bei Teile-Inhalt als eigener erster Text-Teil. Schlüssel des Ledgers:
  Sitzung plus Hash des Nutzer-Turns. Im Tool-Loop kommt derselbe Text aus dem Ledger zurück (keine neue Suche), ein
  Block erscheint nie mitten im Loop und verschwindet nie. Verliert der State sich, wird neu gesucht; ein Ausfall des
  Wissensadapters heißt „kein Block“, nie ein Fehler der Anfrage.
* **Titelindex.** Beim Start und danach stündlich holt das Gateway die Titel und Aliase der erlaubten Klassen beim Adapter
  (`GET /titles`, Vertrag Abschnitt 6a) und tauscht den Index atomar aus. Bis er da ist, gibt es nur Muster-Konzepte.
* **`history: drop|keep`** (J-6): `GATEWAY_INJECT_HISTORY` (Standard `drop`), je Client `inject.history`. `keep` legt die
  gespeicherten Blöcke früherer Turns wieder ein (Cache bleibt gültig, Kontext wächst). Die Messung steht aus.
* **Taint.** Ein lizenzierter Chunk im Block setzt den Sitzungs-Taint `restricted` im State-Store, bevor der Block
  eingefügt wird; ohne gespeicherten Taint wird er nicht eingefügt. Ein nicht lesbarer Taint gilt als gesetzt.
* **Log und Metriken** ohne Inhalt: Zeile `enrich` (Ledger-Treffer oder -Fehlgriff, Zahl der Konzepte, Treffer,
  Passagen, Quellen-IDs, Klassen), Zähler `gw_inject_total{outcome}` und `gw_protocol_total`; `/_gw/status` zeigt unter
  `inject` den Ledger und den Titelindex (Zahlen und Zustand).

## Der Loop-Wächter

Es gibt keine Token-Limits: Entweder wird intelligent abgebrochen oder gar nicht. Der Loop-Wächter (Stufe `loopguard`)
greift nach Regeln ein, nicht nach Zählen. Einzelheiten, Schwellen, Quellen und Grenzen: `docs/loop-waechter.md`.

* **Stufen der Kette** (Schalter in `stages`, `X-Gateway-Disable` / `Enable`): `inject`, `protocol`, `route`,
  `toolguard`, `jsonguard`, `loopguard`, `heartbeat`. `loopguard` ist wie die beiden anderen Wächter standardmäßig an,
  unter `Bypass: all` und bei `raw-*`-Modellen aus.
* **Tool-Ebene** (im Request, vor der Weiterleitung): derselbe fehlerhafte Aufruf nach einer Fehlerantwort
  (`tool_error_repeat`), derselbe Aufruf mit demselben Ergebnis (`tool_repeat`), ein Kreis aus 2 bis 8 Schritten mit
  identischen Ergebnissen (`tool_cycle`); Standard je 3 Vorkommen in Folge, nur nach der letzten Nutzer-Nachricht.
  Polling mit sich änderndem Ergebnis löst nie aus.
* **Text-Ebene** (im Stream, `content` und Reasoning getrennt): wörtliche Periodizität (`text_period`) oder häufiges
  30-Gramm (`text_ngram`), dazu kein neuer Token-Typ im Fenster und Persistenz über mehrere Fenster. Eine Schleife
  wird nach rund 600 Text-Token gefunden; Listen, Tabellen, Code und Rechnungen mit neuen Zahlen lösen nicht aus.
* **Modi je Client** (`clients.<id>.loopguard.mode`): `observe` (Standard, auch für unbekannte Clients) meldet nur;
  `enforce` (in `policy.example.yaml` für `codeagent` und `hermes-gateway`) beendet; `off`.
* **Was der Client bei `enforce` sieht:** bei einer Tool-Schleife die Antwort eines abschließenden Zugs ohne
  Werkzeuge (das Gateway setzt `tool_choice: "none"` und hängt dem Modell einen Hinweis an: Stand zusammenfassen,
  Hindernis nennen; ein Tool-Call, der trotzdem kommt, wird entfernt; kein Retry), als gewöhnliche Antwort mit
  `gateway.loop_break: {rule, period, repeats, channel, action: "final_turn"}`; bei einer Text-Schleife einen letzten
  Chunk mit `finish_reason: stop` und `gateway.loop_break` (`action: "end_stream"`), danach `[DONE]`. Bei `observe`
  steht `gateway.loop_observed`.
* **Log und Metriken** ohne Inhalt: Zeile `loopguard` (Regel, Aktion, Periode, Wiederholungen, Tokenstand,
  Request-ID), `gw_loopguard_breaks_total{rule}`, `gw_loopguard_detections_total{rule,mode}`,
  `gw_loopguard_final_turn_calls_removed_total`.

## Der JSON-Wächter (AP-06)

Greift bei `POST /v1/chat/completions` mit `response_format` vom Typ `json_object` oder `json_schema`, solange
`jsonguard` für die Anfrage an ist (Client-Policy, `X-Gateway-Disable`, `raw-*` ist standardmäßig aus). Anfragen
ohne `response_format` kosten nur eine Teilstring-Suche im Body.

* **Reihenfolge:** gültige Ausgabe geht unverändert hinaus (kein Zusatzaufruf, keine Neuserialisierung) →
  reparierbare Ausgabe wird deterministisch repariert (Code-Zäune, Text um das Dokument, abschließende Kommas,
  fehlende schließende Klammern, einfache Anführungszeichen, `True`/`None`, rohe Zeilenumbrüche in Strings,
  unquotierte Schlüssel) → sonst Retry: der fehlerhafte Turn und eine Korrekturmeldung gehen an die Engine
  (höchstens `GATEWAY_JSONGUARD_MAX_RETRIES`, Standard 2; das begrenzt Versuche, nicht Token oder Zeit) →
  danach 422. `usage` wird über die Versuche summiert, `gateway.jsonguard` neben `usage` meldet `repairs` und `retries`.
* **Nicht erraten:** hat die Engine wegen `finish_reason: length` abgebrochen, werden keine Klammern ergänzt (das
  Fehlende wären Daten, keine Syntax); zwei JSON-Dokumente hintereinander sind nicht reparierbar. Eine
  Reparatur muss weiterhin zum Schema passen. Schemata mit entfernten `$ref` werden nie aufgelöst (kein Abruf)
  und nur als „gültiges JSON“ geprüft.
* **Stream:** `content` wird gepuffert und nach der Prüfung als ein Chunk ausgegeben; `reasoning_content` und alle
  anderen Deltas gehen sofort durch, der Heartbeat läuft auch während eines Retrys. Der Retry läuft im selben
  Client-Stream weiter (eine Rolle, ein Abschluss, ein `[DONE]`). Bei endgültig ungültiger Ausgabe: mit Heartbeat
  steht der Status 200 schon, also Fehlerereignis `json_invalid` und kein `[DONE]`; ohne Heartbeat und solange
  noch nichts gesendet wurde (auch die Rolle wird zurückgehalten) echtes HTTP 422.
* **Nicht zuständig:** Antworten mit `tool_calls` oder `refusal`, `n` > 1, unbekannte Formate (durchgereicht).
* **Rückmeldung:** `X-Gateway-Applied` nennt `jsonguard=armed` (bzw. `armed (guided)`) nur für Anfragen mit
  JSON-`response_format`; `jsonguard=off` wie bisher, wenn die Stufe aus ist.
* **Geführte Dekodierung (je Client, aus):** `jsonguard: {guided: true}` in der Policy hängt das Schema zusätzlich als
  `guided_json` (oder `structured_outputs`, `GATEWAY_JSONGUARD_GUIDED_STYLE`) an die Anfrage. Ob die Engine das
  anbietet, ist offen **[V]**.
* **Log und Metriken** ohne Inhalt: Versuch, Urteil, Reparaturschritte (nur Namen), Regelschlüssel;
  `gw_jsonguard_total{outcome}`, `gw_jsonguard_retries_total`.

## Router v0 im Schattenbetrieb (AP-12)

Clients mit `route: shadow` (oder `auto`) bekommen nach der Opt-out-Auflösung eine Router-Entscheidung, die als
Zeile `route_decision` ins Log geht (ohne Text). **Der Router ändert nichts**: Modellname, Body und Header bleiben
wie vom Client geschickt, GPU-B bleibt Amtsinhaber. `route: auto` wird nur beobachtet; `X-Gateway-Applied`
meldet dann `route=shadow`. Umleitungen gäbe es nur mit einer bewiesenen Zeile in `dominance.yaml`; heute ist
keine bewiesen. Einzelheiten, Auswertung und Wiedergabe: `docs/router-v0.md`.

## Der Transportkern (AP-02)

Was ein `/v1/*`-Aufruf erlebt:

* **Durchleitung ohne Puffer.** Anfrage- und Antwortkörper werden gestreamt, nie als Ganzes gehalten
  (Multipart und Chat-Bodies gehen byte-identisch durch). Die Header gehen unverändert mit, außer den
  Hop-by-Hop-Headern, `Host`, `Expect` und `Accept-Encoding` (wird `identity`, damit SSE lesbar bleibt).
  Die Request-ID wird übernommen (bereinigt) oder erzeugt, geht an LiteLLM und steht in der Antwort.
* **Keine Zeitgrenze.** Nicht beim Lesen, nicht beim Schreiben, nicht im Pool. Begrenzt ist nur der
  Verbindungsaufbau (10 s). Ein Quelltext-Test (`tests/test_transport_sources.py`) sucht die Quellen nach
  jeder Form von Timeout ab; die einzige Ausnahme steht im Netzwerk-Backend beim Verbindungsaufbau.
* **TCP-Keepalive auf jedem Socket**, ausgehend (30 s Leerlauf, 10 s Intervall, 6 Proben, Erkennung nach
  90 s) und eingehend (jede angenommene Verbindung). Nach dem Verbindungsaufbau liest das Gateway die
  Optionen vom lebenden Socket zurück und meldet Abweichungen (`keepalive_missing`).
* **Kein Wiederverwenden von Verbindungen, kein Wiederholen.** Jede Anfrage bekommt einen eigenen Socket
  (keine Fehler auf abgestandenen Pool-Verbindungen), und ein POST wird nie wiederholt.
* **SSE endet immer ausdrücklich.** Weitergegeben werden nur vollständige Ereignisse. Bei
  `/completions`-Strömen folgt auf ein Ende ohne `data: [DONE]` ein Fehlerereignis (`upstream_incomplete`);
  bei Abriss (FIN, RST, ETIMEDOUT) ein Fehlerereignis `upstream_lost` und kein `[DONE]`. Schweigt der
  Upstream, geht alle 20 s der Kommentar `: gw` hinaus, nie mitten in ein Ereignis.
* **Vor dem ersten Antwort-Byte** wird aus einem Upstream-Fehler HTTP 502 mit demselben Fehlerobjekt.
  Bei einem abgeschnittenen Nicht-SSE-Körper trennt das Gateway die Verbindung (der Client sieht eine
  unvollständige Nachricht), denn ein halber Körper lässt sich nicht reparieren.
* **Client weg:** der Upstream-Socket wird sofort geschlossen (Engine-Slot frei, gemessen unter 1 s),
  auch wenn der Upstream noch gar nichts gesendet hat.
* **Drain:** SIGTERM schaltet `/_gw/health` auf 503, neue Anfragen bekommen 503 (`draining`), laufende
  enden regulär, danach Exit 0. Eine Zeitgrenze gibt es im Code nicht; die äußere Grenze ist
  `terminationGracePeriodSeconds` des Pods.
* **Jeder Fehler hinterlässt genau eine `*_error`-Zeile** im JSONL-Log (Zeit, Request-ID, Stufe, Klasse,
  `kind`, `errno`, Bytes, Sekunden seit dem letzten Byte). Das Log enthält nie Prompt-, Antwort- oder
  Query-Text. Zeilen einer Anfrage: `recv`, `forward`, `first_byte`, ggf. `upstream_error` oder
  `client_gone`, `end` (mit `reason`).

Fehlerklassen (`kind`): `timed_out` (ETIMEDOUT), `reset` (ECONNRESET, EPIPE), `closed_mid_message` (FIN
mitten in der Nachricht), `refused`, `unreachable`, `connect_timeout`, `no_done`, `other`.

`/_gw/status` zeigt die laufenden Anfragen mit ihren Zeitpunkten (Eingang, Weiterleitung, erstes Byte,
letztes Byte; das liest der Watchdog in AP-03), die letzten 20 beendeten, den Drain-Zustand und die
zurückgelesenen Keepalive-Optionen. `/_gw/metrics` liefert `gw_inflight`, `gw_stream_idle_seconds_max`,
`gw_upstream_errors_total`, `gw_requests_total`, `gw_client_gone_total` und weitere.

Gemessen (lokal, Attrappe als Engine, 400 gepaarte Anfragen): Zusatzlatenz bis zum ersten Byte im
Median 0,6 ms, p95 0,8 ms (Vorgabe: unter 5 ms).

## Watchdog und Alarme (AP-03)

Vier Alarme nach der Tabelle in `DESIGN.md` (b), an drei Stellen:

| Alarm | Bedingung (Standard) | Wo |
|---|---|---|
| STALL | Generierungen offen, die Engine meldet 10 min lang 0 laufende Anfragen | Watchdog im Gateway (wenn `GATEWAY_ENGINE_METRICS_URL` gesetzt ist), Regel `GatewayStall`, Skript |
| NOBYTES | ein offener Stream liefert 15 min kein Upstream-Byte (auch ein Stream-Request, der noch auf seine Header wartet; ein gewöhnlicher Aufruf ohne `stream` nicht) | alle drei |
| RUNAWAY | ein Stream über 150 000 Ausgabetoken (Chunk-Zahl als Untergrenze, größerer `completion_tokens`-Wert des Upstreams gilt) | alle drei |
| UPSTREAM | mehr als 5 % der Anfragen, die den Upstream erreichten, scheitern in 10 min (Verbindungs- und Lesefehler sowie 5xx des Upstreams; mindestens 5 Anfragen im Fenster) | alle drei |

**Der Watchdog meldet nur.** Er hält keine Verbindung und keinen Task einer Anfrage, er liest die Registry und
schreibt Log-Zeilen und Metriken. Alle Werte sind Alarmschwellen, keine Grenzen für eine Anfrage; ein Test
belegt, dass nach Alarmen jeder Art der Zustand der Anfrage unverändert ist und ein alarmierter Stream
vollständig bis `[DONE]` läuft. Er braucht kein neues Hilfsmittel im Datenpfad: Der Proxy zählt nur
Chunks (`note_sse_event`, Bytes, nie Text) und merkt sich, ob der Client `stream: true` wollte.

* **Ausgabe.** JSONL-Zeile `alarm` (`state` = `firing` oder `resolved`, `rule`, Request-ID, Kennzahlen und eine
  deutsche Meldung; ohne Inhalte, auch auf stderr), Zähler `gw_watchdog_alarms_total{rule}`, Gauge
  `gw_watchdog_alarm_active{rule}`, Abschnitt `watchdog` in `/_gw/status`. Ein bestehender Alarm wird nach
  `GATEWAY_WATCHDOG_REALERT_S` (30 min) wiederholt; sinkt die Bedingung, folgt `resolved`. NOBYTES und
  RUNAWAY sind je Anfrage getrennte Alarme.
* **Metriken.** `gw_inflight`, `gw_stream_idle_seconds_max`, `gw_upstream_errors_total` (AP-02) und neu
  `gw_inflight_generating`, `gw_stream_output_tokens_max`, `gw_watchdog_*`.
* **STALL im Prozess** braucht den Engine-Zähler: `GATEWAY_ENGINE_METRICS_URL` (die Metrik-Seite der Engine mit
  `vllm:num_requests_running`; Port 18000, 18102 und 18104 sind wie überall gesperrt) und optional
  `GATEWAY_ENGINE_METRICS_KEY` (Dateiname unter `GATEWAY_SECRETS_DIR`, wird nie geloggt). Die Abfrage läuft als
  eigener Task und hält die Auswertung nie auf. Eine veraltete oder fehlende Engine-Antwort heißt "unbekannt":
  kein neuer Alarm, und ein laufender STALL-Alarm bleibt bestehen (Engine nicht erreichbar ist keine
  Entwarnung). Ohne URL steht STALL in `/_gw/status` auf `armed: false`; dann deckt die Regel in `deploy/alerts`
  den Fall ab. Das Gateway darf die Engine nur erreichen, wenn die NetworkPolicy das erlaubt.
* **Einstellungen** (alle optional): `GATEWAY_WATCHDOG_POLL_S` (30), `_STALL_S` (600), `_NOBYTES_S` (900),
  `_RUNAWAY_TOKENS` (150000), `_UPSTREAM_WINDOW_S` (600), `_REALERT_S` (1800).
* **Alarmregeln** `deploy/alerts/gateway-rules.yaml`: Prometheus-Regeldatei (auch für vmalert). Die Regeln brauchen
  einen Scrape-Eintrag für `/_gw/metrics` und eine Zuordnung der Engine-Jobs (Platzhalter in der Datei).
* **`tools/stall_watchdog.py`** ist die Fassung eines früheren privaten Stall-Watchdogs für Läufe außerhalb
  des Clusters: nur lesend (`/_gw/status`, `/_gw/metrics`, Metrik-Seite der Engine), Log unter
  `build/watchdog-logs` (nie unter dem System-tmp), macOS-Mitteilung optional. Zusätzlich zu den vier Alarmen
  `NOPROGRESS`, `ENGINEDOWN` und `GATEWAYDOWN`. Es startet nichts von selbst; ein launchd-Eintrag ist nicht Teil
  dieses Pakets.

## Starten und Testen

```
python -m pytest            # alle Tests, ohne Cluster und ohne Netz (rund 40 s: echte Sockets, Heartbeat-Wartezeiten)
python -m gateway --check   # Konfiguration und Policy prüfen, nichts binden
GATEWAY_POLICY_FILE=$PWD/policy.example.yaml python -m gateway --check
```

Die Tests schreiben nur unter `build/pytest-tmp` im Repository (git-ignoriert). Die Attrappen und die
Gateways unter Test binden ausschließlich `127.0.0.1` auf vom System vergebenen Ports.

**Nicht belegen:** Die Ports 18000, 18102 und 18104 sind für lokale Eval-Proxys reserviert.
Das Gateway lehnt sie als Listen-Port und als Upstream ab; die Attrappen nutzen sie nie.

## Einstellungen (Umgebung)

| Variable | Standard | Bedeutung |
|---|---|---|
| `GATEWAY_HOST`, `GATEWAY_PORT` | `127.0.0.1`, `8080` | Listen-Adresse |
| `GATEWAY_UPSTREAM_URL` | `http://litellm.llm.svc.cluster.local:4000` | LiteLLM |
| `GATEWAY_CONNECT_TIMEOUT_S` | `10` | nur Verbindungsaufbau |
| `GATEWAY_KEEPALIVE_IDLE_S`, `_INTERVAL_S`, `_PROBES` | `30`, `10`, `6` | TCP-Keepalive (Erkennung, kein Limit) |
| `GATEWAY_HEARTBEAT_INTERVAL_S` | `20` | SSE-Heartbeat |
| `GATEWAY_POLICY_FILE` | keine | Policy-Datei; ohne Datei gilt für jeden Client die strengste Policy |
| `GATEWAY_DATA_DIR`, `GATEWAY_LOG_DIR` | keine | absolute Pfade, nie unter dem System-tmp |
| `GATEWAY_SECRETS_DIR` | `~/.config/harness-gateway/secrets` | Ort der Client-Tokens |
| `GATEWAY_WATCHDOG_*`, `GATEWAY_ENGINE_METRICS_URL`, `_KEY` | siehe Abschnitt Watchdog | Alarmschwellen und Engine-Zähler (AP-03) |
| `GATEWAY_SERVICE_KEY_SECRET` | keine | Name der Datei in `GATEWAY_SECRETS_DIR` mit dem Dienstschlüssel für LiteLLM (AP-17, Secret `gateway-service-key`). Gesetzt: Dienstschlüsselmodus. Jede Anfrage braucht dann einen Client-Schlüssel (401 sonst) und geht mit dem Dienstschlüssel hinaus, nie mit dem Schlüssel des Clients; ist der Dienstschlüssel unbrauchbar, antwortet das Gateway mit 503 (fail-closed). Nicht gesetzt: Durchleitung wie bisher, eine Eskalation geht ohne Schlüssel hinaus und LiteLLM lehnt sie ab. `docs/dienstschluessel.md` |
| `GATEWAY_CLIENT_KEYS_SECRET` | keine | Name der Datei in `GATEWAY_SECRETS_DIR` mit den Schlüsseln, die das Gateway im Dienstschlüsselmodus von seinen Clients annimmt (deren bisherige LiteLLM-Schlüssel, eine Zeile je Schlüssel, auch `sha256:<Digest>`). Nur zusammen mit dem Dienstschlüssel |
| `GATEWAY_KNOWLEDGE_URL` | keine | lokaler Wissensadapter (AP-07, nur lokale Ziele); ohne ihn läuft die Injektion nicht (das Arbeitsprotokoll schon) |
| `GATEWAY_INJECT_HISTORY` | `drop` | `drop` oder `keep` (J-6); je Client überschreibbar mit `inject.history` |
| `GATEWAY_INJECT_K`, `GATEWAY_INJECT_BUDGET_CHARS`, `GATEWAY_INJECT_BUDGET_GENERAL_CHARS` | `8`, `6000`, `4000` | Passagen je Suche; Zeichenbudget des Blocks für Fachwissen und Allgemeinwissen (Grenze des Blocks, keine Grenze der Ausgabe) |
| `GATEWAY_INJECT_GENERAL_SOURCES` | `wiki-lokal` | Quellen-IDs (kommagetrennt), die als Allgemeinwissen zählen |
| `GATEWAY_TITLES_REFRESH_S`, `GATEWAY_TITLES_PAGE_SIZE` | `3600`, `5000` | Abstand des Titelexports (0: einmal) und Seitengröße |
| `GATEWAY_PROTOCOL_FILE` | keine | YAML mit Arbeitsprotokoll-Texten und Modell-Policy (`gateway/stages/protocol.py`) |
| `GATEWAY_PII_URL` | keine | lokaler Erkennungsdienst (AP-15); ohne ihn wird jede gewährte Cloud-Eskalation mit 503 abgelehnt |
| `GATEWAY_STATE_KEY_FILE` | keine | Hauptschlüssel des State-Stores für die Pseudonymtabelle; ohne ihn lebt die Tabelle nur im Speicher |
| `GATEWAY_ROUTE_MODEL_FILE`, `GATEWAY_ROUTE_ENCODER` | leer | trainiertes Router-Modell v1 (`.npz`) und, falls es seinen Encoder nicht selbst lädt, `onnx:<Verzeichnis>`; nur Schatten: zusätzliche Logzeile `route_model`, nichts wird geändert (`docs/router-modell.md`) |
| `GATEWAY_RESTRICTED_SOURCES_FILE` | `~/.config/harness-gateway/restricted-sources.yaml` | private Datei (Modus 0600, außerhalb des Repos) mit den Erkennungsmerkmalen lizenzierter Quellen mit Nutzungsbeschränkung; fehlt sie oder ist sie ungültig, sperrt das Gateway restriktiv (siehe `docs/restricted-sources.md`) |

Es gibt bewusst keine Einstellung für Lese-Timeout, Client-Timeout oder Token-Obergrenzen. Eine
unbekannte `GATEWAY_*`-Variable ist ein Startfehler.

Testwerkzeuge (AP-02): `tests/gateway_server.py` startet ein echtes Gateway (uvicorn, Thread, freier Port);
die Fixtures `gateway` und `make_gateway` stehen in `tests/conftest.py`. Fehler im Upstream lassen sich
über ein eigenes Netzwerk-Backend einspeisen (`create_app(..., upstream_backend=...)`).

## Das Policy-Modell

Alle Vorgaben sind restriktiv. Wer ein Feld weglässt, bekommt die strengste Einstellung: Sensitivität
`restricted`, keine Cloud, keine externen Abrufe, kein abliteriertes Modell, keine Injektion. Clients ohne
Eintrag bekommen genau diese Policy.

* **Cloud-Eskalation ist standardmäßig aus** (`cloud.mode: never`). Wo eine Anfrage trotzdem
  eskalieren will und Pseudonymisierung die Aufgabe zerstört, gilt `reject`. `allow-public` gibt es
  nur, wenn die Policy es ausdrücklich zulässt.
* **Vertrauliche Clients (`confidential`, `restricted`) lösen nie externe Abrufe aus.** Sensitivität `confidential` und `restricted` schließen
  `external_fetch`, die Quellenklasse `extern-gecacht`, Cloud und `allow-public` aus. Das prüft der
  Start, und die Methoden `cloud_permitted()` und `external_fetch_permitted()` erzwingen es
  zusätzlich zur Laufzeit.
* **Rechte brauchen ein Token.** Cloud, externe Abrufe und das abliterierte Modell verlangen
  `token_secret` (nur der Name des Secrets, nie das Token selbst).
* **Header können die Sensitivität nur verschärfen** (`tighten`).
* **`confidential` hieß bis 0.1.1 `mandat`.** Der alte Name wird beim Einlesen von Policy, Header und Body-Feld weiter
  angenommen und als `confidential` gelesen (gleicher Rang, gleiche Sperre; ebenso `taint.mandat_tools`). An den
  Wissensadapter geht nach Vertrag 1 weiter der Drahtwert `mandat` (`docs/wissensadapter-vertrag.md`, Abschnitt 4).
* **Nicht abschaltbare Invarianten** (`gateway.policy.INVARIANTS`): Transportkern, Logging ohne
  Inhalte, restricted-Sperre, confidential-Sperre. Das Schema kennt dafür kein Feld. Ein Schlüssel wie
  `restricted_lock` ist ein Startfehler mit eigener Meldung. Ein Client mit Sensitivität `confidential` oder `restricted`
  und `cloud.mode: on-request` wird beim Start abgelehnt. Eine Sitzung mit Taint (lizenzierte Quelle,
  Rechtsdatenbank-Werkzeug) kann weder eskalieren noch abrufen. Die Tests dazu stehen in
  `tests/test_restricted_invariant.py`.
* **Konkrete Merkmale lizenzierter Quellen stehen nicht im Repo.** Werkzeugnamen, Quellen-IDs, Herkunftsmarken und
  der Fingerabdruck-Index kommen aus einer privaten Datei außerhalb des Repos (`docs/restricted-sources.md`). Ist sie
  nicht vorhanden, nicht 0600 oder ungültig, gilt jede Anfrage als mit Taint behaftet: keine Cloud-Eskalation und kein
  externer Abruf (fail-closed).
* Die Modelle sind unveränderlich (`frozen`).

## Die Attrappen

Steuerung über Marker im letzten Nutzertext (`MODE:name` oder `MODE:name=wert`, mehrere kombinierbar):

| Marker | Wirkung der Engine-Attrappe |
|---|---|
| `slow[=S]`, `gap=S` | Pausen zwischen den Ereignissen bzw. einmalig |
| `stall` | nach `after` Ereignissen verstummen, Verbindung bleibt offen |
| `hang` | Anfrage annehmen und kein Byte senden |
| `fin`, `rst` | nach `after` Ereignissen FIN bzw. RST |
| `nodone` | sauberes Ende ohne `data: [DONE]` |
| `http=CODE` | HTTP-Fehlerstatus |
| `tool`, `badtool[=ART]`, `until=N` | gültiger bzw. kaputter Tool-Call (`json`, `repairable`, `unknown_tool`, `missing_arg`, `wrong_type`, `empty_name`), kaputt nur für die ersten N Versuche |
| `ntok=N`, `after=N` | Tokenzahl, Zahl der Ereignisse vor dem Fehler |

Die Antworten sind byte-identisch für identische Eingaben. Beide Attrappen zeichnen jede Anfrage
vollständig auf (`stub.requests`), die Engine-Attrappe zählt Verbindungsabbrüche des Clients
(`wait_for_disconnect`) und meldet über `/metrics` die laufenden Anfragen.
Die Cloud-Attrappe antwortet mit einem Echo (Streams in kleinen Scheiben, damit Platzhalter über
Chunk-Grenzen reißen) und bietet `assert_nothing_received()`.

## State-Store (AP-11)

`gateway.state.StateStore` hält Ledger, Stickiness, Taint und Pseudonymtabellen (DESIGN.md (b) K10,
(f)). Er ist klein und nie Korrektheitsvoraussetzung, mit einer Ausnahme: Ein verlorener Taint muss
aus dem Request neu abgeleitet werden.

* **SQLite im WAL-Modus, ohne die Event-Loop zu blockieren.** Ein eigener Worker-Thread besitzt die
  einzige Verbindung; die API ist `async`.
* **Nichts Lesbares auf der Platte.** Werte sind mit AES-256-GCM verschlüsselt (Zeile und Spalte im
  Authentifizierungskontext, Chiffretexte lassen sich nicht vertauschen). Sitzung, Grundform,
  Ersatzwert und Turn-Hash werden nur als HMAC-Blind-Index gespeichert. Klartext bleiben allein
  Entitätstyp, Taint-Art und Grund-Kürzel (kurze Codes, nie Inhalt) und Zeitstempel.
  `PRAGMA secure_delete` überschreibt gelöschte Seiten.
* **Ablauf nach Leerlauf** je Sitzung (Standard 30 Tage). Jeder Zugriff verlängert; eine abgelaufene
  Sitzung gilt sofort als nicht vorhanden, auch wenn `purge_expired()` noch nicht lief.
  `run_janitor()` räumt periodisch auf.
* **Start nie mit Absturz.** Fehlende Datei: leerer State. Beschädigte Datei, fremde Schemaversion
  oder anderer Schlüssel: Die alte Datei wird gelöscht (sie würde sonst den Ablauf umgehen), der State
  beginnt leer, eine Log-Zeile `state_reset reason=…` ohne Inhalte erscheint, `store.was_reset` ist
  wahr. Eine nur nicht erreichbare oder gesperrte Datei löscht nichts und ist ein `StateError`.
* **Zur Laufzeit fail-closed.** Ein fehlgeschlagener Zugriff ist ein `StateError`, nie „leer“. Eine
  gescheiterte Taint-Abfrage darf der Aufrufer nicht als „kein Taint“ lesen.
* **Schlüssel** aus einer Datei (`load_key_file`, 64 Hex-Ziffern oder Base64, Modus ohne Gruppen- und
  Welt-Rechte). Im Cluster das Secret mit `defaultMode: 0400` einbinden. Erzeugen:
  `generate_key_file(pfad)`.
* **Speicherort:** `resolve_state_path(pfad, data_dir)`: ausdrücklicher Pfad, sonst
  `<GATEWAY_DATA_DIR>/state.sqlite3`, sonst `~/.local/share/harness-gateway/`. Pfade unter dem
  System-tmp werden abgelehnt.
