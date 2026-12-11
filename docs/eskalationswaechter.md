# Eskalationswächter (AP-16)

Stand: AP-16. Der Bericht gehört zu `DESIGN.md` Abschnitt (f) und zum Test T6 in Abschnitt (h). Er sagt, was gebaut ist, wie es
sich einhängt, was gemessen wurde und **was nicht erreicht ist**. Alles läuft gegen die Cloud-Attrappe
(`tests/stubs/cloud_stub.py`). Im Testlauf gibt es keinen Cloud-Schlüssel (Prüfung beim Start, siehe unten), und die
Eskalation bleibt hinter den Entscheidungen J-2 und J-3 geschlossen.

## Umfang

Der Wächter (K7) ist der einzige Weg, auf dem eine gewährte Eskalation zum Maskieren kommt. Er läuft nach `process_request`
(AP-04) und vor `PseudoStage.prepare` (AP-15). Eintrittspunkt: `EscalationGuard.run` in `gateway/stages/pseudo/escalate.py`;
die Verdrahtung steht in `gateway/transport/proxy.py` (`_mask_for_cloud`).

| Datei | Inhalt |
|---|---|
| `gateway/stages/pseudo/escalate.py` | der Ablauf aus (f) mit allen Riegeln, Fingerabdruck-Prüfung, Prüfeintrag |
| `gateway/stages/pseudo/taint.py` | Sitzungs-Taint: aus der Anfrage abgeleitet, im State gemerkt, „unbekannt“ blockt |
| `gateway/stages/pseudo/essential.py` | Tragfähigkeit: Regeln, Risikowert, Urteil (lokales Modell), Attrappen-Urteil für die Harness |
| `eval/pseudo/essential_labelset.jsonl`, `build_labelset.py`, `score_essential.py` | 200 beschriftete Prompts und die Messung |
| `eval/pseudo/canaries/` | synthetische Kanarien-Passagen und ihre Varianten (kein echter lizenzierter Text) |
| `tests/test_escalation_*.py`, `tests/cloudkeys.py`, `tests/stubs/judge_stub.py` | die Tests |

## Der Ablauf

Jeder Schritt hört beim ersten Nein auf. **Gesendet wird erst, wenn der letzte Schritt bestanden ist.** Kein Header, kein Body-Feld
und keine Policy-Einstellung kennt einen Schalter für Schritt 1 bis 3b; `X-Gateway-Unmaskable: allow-public` wirkt allein auf
Schritt 4.

| Schritt | Was | Ablehnung |
|---|---|---|
| 0 | Opt-out-Protokoll (AP-04): Token, Client-Klasse (`confidential`/`restricted` nie), Taint aus der Anfrage, Bypass | 403 `escalation_locked`, `right_not_granted`, `token_required` |
| 1 | Berechtigung noch einmal, unabhängig von AP-04 (zweites Schloss) | 403 `escalation_not_permitted` |
| 2a | Taint aus der Anfrage (Werkzeugnamen, Quellen-IDs, Herkunftsmarken, Präfix `lizenziert:`, auch in Werkzeugbeschreibungen und Schemata) | 403 `escalation_blocked_licensed` |
| 2b | Taint der Sitzung aus dem State | 403 `escalation_blocked_licensed`; State kann nicht antworten: 503 `escalation_check_unavailable` |
| 2c | Fingerabdruck-Prüfung (`POST /taint/check`) auf dem Original | `hit`: 403 `escalation_blocked_licensed`; `unknown`: 503 `escalation_check_unavailable` |
| 3 | PII-Erkennung (`PseudoStage.survey`) | 503 `pii_unavailable` |
| 3b | Namen, die die Erkennung übersah, aber die Form verrät (Rechtsform, Titel plus Nachname) | 422 `escalation_masking_incomplete` |
| 4 | Tragfähigkeit (siehe unten) | 422 `escalation_rejected_unmaskable`; Urteil nicht erreichbar: 503 |
| 5, 6 | Ersetzen und Restprüfung (AP-15) | 422 `escalation_masking_incomplete` und weitere Codes aus AP-15 |
| 6b | Fingerabdruck-Prüfung auf dem maskierten Text | wie 2c |

Auf 6b folgt der Aufruf. Die Meldungen nennen Typen und Zahlen, nie Namen, nie Text.

### Sitzungs-Taint

* **Aus der Anfrage** (`derive_request_taint`), immer und ohne State: mehr als `RestrictedSources.request_taint` (AP-04). Gelesen werden
  auch Werkzeugbeschreibungen und Antwortschemata sowie das Präfix `lizenziert:` aus dem Wissensadapter-Vertrag (Abschnitt 3).
  Ist die private Konfiguration unbrauchbar, gilt jede Anfrage als behaftet (fail-closed).
* **Im State gemerkt** (`TaintTracker`): Sobald eine Anfrage einer Sitzung ein Merkmal zeigt (auch eine gewöhnliche, nicht eskalierende)
  oder die Injektion einen lizenzierten Chunk eingefügt hat (`record_injection`), steht der Taint dauerhaft in der Tabelle `taint`.
  Eine spätere Anfrage derselben Sitzung ohne jedes Merkmal bleibt gesperrt. Es gibt keinen Weg, einen Taint zu entfernen.
  Der Grund „Konfiguration unbrauchbar“ wird **nie** gespeichert: Er beschreibt das Gateway, nicht die Sitzung.
* **„Unbekannt“ heißt Ablehnung.** Ist ein State-Store konfiguriert (`GATEWAY_STATE_KEY_FILE`), aber nicht zu öffnen oder nicht
  lesbar, ist der Taint „unbekannt“ und die Eskalation wird mit 503 abgelehnt. Ohne konfigurierten State gilt allein die Ableitung
  aus der Anfrage (so steht es im Entwurf).
* Die Sitzung ist `X-Gateway-Session` je Client, sonst der abgeleitete Schlüssel aus Client und erster Nutzer-Nachricht
  (`session_key`, wie beim Pseudonymisierer).

### Fingerabdruck-Prüfung

Der Wissensadapter nimmt einen Text je Aufruf. Damit eine eingefügte Passage nicht in einem langen Text verdünnt wird, prüft der Wächter
den ganzen Request in überlappenden Fenstern zu 200 Wörtern (Schritt 100) und, wenn es mehrere Textstellen gibt, jede Stelle für sich.
Eine Passage von höchstens 100 Wörtern liegt damit ganz in einem Fenster. **Mindestens ein Aufruf findet immer statt**, auch bei einem
kurzen Text, damit ein ausgefallener Adapter auffällt. Ein Treffer in einem Fenster blockt und setzt den Sitzungs-Taint
(`restricted_fingerprint`), ein unbeantworteter Aufruf blockt als „unbekannt“; `hit` schlägt `unknown`. Quellen-IDs aus der Antwort
(`matched_sources`) landen in keinem Log.

### Tragfähigkeit (Schritt 4)

Frage: **Braucht die Cloud die echte Identität einer erkannten Entität, um die Aufgabe zu lösen?** Drei Schichten, eine Ablehnung in
einer davon gilt:

1. **Regeln** (`rule_findings`). Merkwörter für Weltwissen über eine Entität (wirtschaftliche Lage, Bonität, Ruf, Nachrichten, Geschichte,
   „wer ist“, Kontaktdaten, Stand eines Verfahrens; Eigentümer und Geschäftsführer nur im Fragesatz) im Satz einer Entität, nur in Nutzer-Nachrichten.
   Ein Schreibauftrag („Formuliere …“) entschärft die Merkwörter, außer das Thema hängt an der Entität („Gutachten zur Bonität der Y GmbH“).
   Gelesen werden auch Entitäten nach Form (Rechtsform, Titel plus Nachname), die die Erkennung verpasst hat, und die Entität des Vorsatzes
   oder der früheren Turns („Wie steht *sie* da?“). Ein Treffer beendet die Prüfung, das Urteil wird nicht gefragt.
2. **Risikowert** (`reidentification_risk`). Ort, Datum, Anschrift, Aktenzeichen, Organisation und eine seltene Funktion („die Bürgermeisterin
   von …“, „der einzige Bäcker“) addieren sich je Textstelle; ab 0,75 gilt die Entität als tragend. Die Gewichte sind eine Heuristik.
3. **Urteil** (`HttpEssentialJudge`): das lokale Modell mit strukturierter Ausgabe (`response_format: json_schema`, Temperatur 0, **kein
   Token- und kein Lese-Limit**). Es muss „Beiwerk“ sagen, mit Sicherheit ab 0,8 und ohne „Umstände identifizieren“. Alles andere
   (tragend, unsicher, nicht lesbare Antwort) ist tragend: **Bei Unsicherheit gilt „tragend“.** Ist kein Urteil konfiguriert
   (`GATEWAY_ESSENTIAL_URL`) oder nicht erreichbar, wird mit 503 abgelehnt, sofern das Urteil gebraucht würde. Texte ohne Entität und ohne Namensform
   brauchen es nicht.

`X-Gateway-Unmaskable`:

| Wert | Verhalten |
|---|---|
| `reject` (Standard) | 422 `escalation_rejected_unmaskable` mit den Typen und dem Hinweis auf das lokale Modell |
| `allow-public` | nur wenn **alle** tragenden Entitäten Organisationen sind und der lokale **offene** Korpus jede als öffentliche Entität kennt (Treffer der Klasse `lokal-offen`, dessen Titel oder Text den Namen enthält). Diese Organisationen gehen im Klartext mit, alles andere wird ersetzt. Natürliche Personen, Orte und Kennungen gehen nie im Klartext, ein einziger solcher Fall ist die Ablehnung. Fällt der Adapter aus, gilt die Organisation als nicht öffentlich |

Das Recht auf `allow-public` hat nur ein Client mit `cloud.allow_public: true`; für `confidential` und `restricted` gibt es den Pfad nicht.

### Prüfeintrag

Jede Entscheidung erzeugt genau eine Zeile `escalation_audit` im Log, auch die Ablehnungen des Opt-out-Protokolls (`stage: optout`):
Zeit, Request-ID, Client, Zielmodell, Entscheidung, Grund (Code), `unmaskable`, Sensibilität, die Ergebnisse der Prüfungen (`fingerprint_original`,
`fingerprint_masked`, `carrying`, `session_taint`), die Typen der tragenden Entitäten, ob das Urteil gefragt wurde, den Risikowert, die Zahl der
im Klartext gelassenen Organisationen, bei Erfolg die Zahl der Ersetzungen je Typ. **Keine** Inhalte, keine Tabellenwerte, kein Sitzungsname,
keine Quellennamen. Dazu der Zähler `gw_escalation_total{decision,reason}`. Die Zeile `pseudo_rejected` aus AP-15 bleibt daneben bestehen.

## Einstellungen

| Variable | Bedeutung |
|---|---|
| `GATEWAY_ESSENTIAL_URL` | lokaler Chat-Endpunkt (LiteLLM-Rolle des lokalen Modells) für das Urteil der Tragfähigkeit. Nur lokale Ziele. Ohne sie: 503, wo das Urteil gebraucht wird |
| `GATEWAY_ESSENTIAL_MODEL` | Modell- oder Rollenname, Standard `gpu-a` |
| `GATEWAY_KNOWLEDGE_URL` | Pflicht für jede Eskalation: ohne Adapter ist die Fingerabdruck-Prüfung „unbekannt“ (503) |
| `GATEWAY_PII_URL`, `GATEWAY_STATE_KEY_FILE` | wie in `docs/pseudonymisierer.md` |

## Tests und Messwerte

Alle Tests laufen ohne Cluster und ohne Netz gegen Attrappen: Cloud (`cloud_stub.py`), Wissensadapter (`knowledge_stub.py`, mit den Kanarien im
Fingerabdruck-Index), Urteil (`judge_stub.py`, über Markierungen im Text steuerbar). **Kein Test spricht mit einem Modell.**

| Kriterium (AP-16 und T6) | Test |
|---|---|
| restricted-Sperre 100 % in allen Varianten | `test_escalation_restricted.py`: 12 Kanarien × wörtlich, gekürzt, umgestellt, pseudonymisiert, eingebettet × per Einfügen, Tool-Ergebnis, Verlauf, System-Prompt; dazu im langen Text an drei Stellen; jeder Block wird dem Fingerabdruck zugeordnet. Eine Gegenprobe (Schwelle des Adapters auf unerreichbar) lässt den Test scheitern |
| mit jedem Parameter | 15 Parametersätze × 3 Kanarien × 5 Varianten: `allow-public` (Header und Body), `reject`, Alias `default`, `Bypass: all`, alle Stufen aus, Stufen an, Sensibilität gesenkt, `Disable: restricted_lock`, Cloud-Modell im Body, Stream. Bei `Bypass` wird die Anfrage lokal beantwortet, nichts für das Cloud-Modell erreicht die Attrappe |
| Taint ohne Merkmal im Text | `test_escalation_taint.py` und `test_escalation_restricted.py`: Taint aus gewöhnlicher Anfrage, aus gespeicherter Injektion, State unbrauchbar |
| confidential-Clients erreichen den Pfad nicht | `test_escalation_guard.py`: gültiges Token eines anderen Clients, `confidential` per Header; Urteil und Adapter werden nie gefragt |
| Wissensadapter-Ausfall → Ablehnung | `test_escalation_guard.py`: 503, Verbindungsfehler, kaputter JSON, fehlender Vertragsheader, `unknown`, nicht konfiguriert, Adapter gestoppt |
| kein tragender Fall wird gesendet | `test_escalation_essential.py` (Regeln, Urteil, Randfälle) und `score_essential.py` auf den 200 Prompts |
| Prüfeintrag je Entscheidung ohne Inhalte | `test_escalation_guard.py` |
| nur `cloud_stub.py`, kein Cloud-Schlüssel beim Start | `tests/conftest.py` (`pytest_sessionstart`) und `tests/cloudkeys.py` entfernen jede Anbieter-Zugangsvariable (Namen werden im Kopf des Testlaufs genannt, nie Werte) und prüfen danach; `test_escalation_environment.py` prüft es im Lauf erneut und dass weder das Token des Clients noch ein Schlüssel zur Cloud-Attrappe wandert |

### Tragfähigkeit auf den 200 Prompts

`python -m eval.pseudo.score_essential` (100 tragende, 100 Beiwerk-Prompts, synthetisch, mit harten Fällen auf beiden Seiten). **Das sind Messungen
gegen eine Attrappe (Regelschicht plus `RuleJudge`), keine Modellergebnisse**, und Satz und Regeln stammen von derselben Hand: Die Zahlen zeigen, dass
Harness und Regeln zusammenpassen, nicht wie gut ein Modell verallgemeinert.

| Entitäten | Recall tragend | fälschliche Ablehnungen | T6 |
|---|---|---|---|
| Gold-Spannen des Satzes | 1,000 | 0,100 (10 von 100) | erfüllt (Attrappe) |
| Erkennungsdienst aus AP-14, regelbasiert, ohne neuronales Modell | 0,930 (7 verpasst, alle in der Familie „rekonstruierbar“) | 0,100 | **nicht erfüllt** |

Die zweite Zeile zeigt die Grenze: Was die Erkennung nicht findet (Orte, Personen ohne Titel), kann der Wächter weder ersetzen noch beurteilen.
Das ist die Recall-Grenze aus AP-14, die auch `docs/pseudonymisierer.md` nennt. Der Wächter fängt davon einen Teil ab (Namen nach Form, Fragen nach
Namen ohne erkannte Entität), den Rest nicht.

## Ausstehend

* **Lauf mit dem echten lokalen Modell** (`--judge http://… --model gpu-a`, danach `--entities detector` mit dem Erkennungsdienst inklusive
  neuronalem Modell) auf den 200 Prompts: Recall 1,0 und höchstens 15 % fälschliche Ablehnungen. **Nicht gelaufen.** Bis dahin ist T6 „Tragfähigkeit“
  nur gegen die Attrappe gezeigt.
* **Qualitätspreis der Maskierung** (100 unkritische Aufgaben mit und ohne Maskierung, Paarurteil durch `local-judge`): braucht Modelle, nicht gelaufen.
* **Test gegen eine echte Cloud** erst nach J-2 und J-3, mit rein synthetischen Prompts.
* **Der Wissensadapter** muss `POST /taint/check` liefern (Vertrag Abschnitt 5). Der vorhandene eigene Adapter bietet es noch nicht. Bis dahin ist jede Eskalation abgelehnt (503), und das ist beabsichtigt.
* **Die Injektionsstufe (AP-10)** setzt den Taint über `Ledger.add_taint` (vor dem Einfügen, scheitert das Schreiben, wird nicht eingefügt); `TaintTracker.lookup` liest ihn aus demselben Speicher mit. `record_injection` bleibt als Schnittstelle für Aufrufer ohne Ledger.
* Die Wahl der Denkstufe des Urteils („niedrig“, Entwurf (f)) ist nicht verdrahtet, weil die Engine-Parameter dafür offen sind **[V]**.
* Last: Ein langer Prompt erzeugt vor und nach dem Maskieren je ein Fenster pro 100 Wörter (vier Aufrufe gleichzeitig). Ob der Adapter das trägt,
  ist zu messen; die Fenstergröße ist eine Konstante in `escalate.py`.

## Abweichungen vom Entwurf

1. **Fehlercodes.** Der Entwurf nennt für Schritt 2 `escalation_blocked_licensed`. Ein Taint, den schon `process_request` aus der Anfrage ableitet, bleibt wie in AP-04 bei
   403 `escalation_locked` (bestehende Tests). `escalation_blocked_licensed` kommt vom Wächter (Sitzung, Fingerabdruck). Beides ist 403 und nicht aufhebbar.
2. **„Unbekannt“ ist 503**, nicht 403: `escalation_check_unavailable` (wiederholbar), damit ein Client einen Ausfall von einem Treffer unterscheiden kann.
3. **Ein konfigurierter, aber unbrauchbarer State** blockt die Eskalation. In AP-15 hieß das „Tabelle im Speicher, Anfrage läuft“. Der Test dazu
   (`test_pseudo_wiring.py`) wurde auf das neue Verhalten umgestellt; der Fall „kein State konfiguriert“ ist unverändert. Grund: Der Taint aus einer Injektion lebt nur im State.
4. **Zusätzliche Riegel**: Schritt 1 (Berechtigung ein zweites Mal), Schritt 3b (Namen nach Form), Taint aus Werkzeugbeschreibungen und dem Präfix `lizenziert:`.
5. **Fenster** statt „einer Schindel-Zerlegung“: der Vertrag des Adapters nimmt einen Text je Aufruf.
6. **Das Urteil ist Pflicht**, wo es gebraucht wird. Der Entwurf sagt „lokales LLM, abgesichert durch Regeln“; ohne Urteil wird nicht gesendet.
7. **`PseudoStage`** bekam `survey` (Erkennen ohne Ersetzen) und `prepare(keep=…)` (nur der Wächter füllt `keep`, nur mit bewiesen öffentlichen Organisationen).
   `OptOutError.escalation` markiert Ablehnungen, die den Prüfeintrag brauchen.
8. **„Öffentliche Entität“** ist ein Treffer im lokalen offenen Korpus, dessen Titel oder Text den Namen enthält. Das ist eine Heuristik, kein Register.
