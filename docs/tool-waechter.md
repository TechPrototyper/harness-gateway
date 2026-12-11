# Tool-Wächter (AP-05, K5)

Der Tool-Wächter prüft jeden Tool-Call, den das Modell erzeugt, bevor er den Client erreicht. Er
repariert, was sich ohne Raten reparieren lässt, schickt den Rest mit einer Fehlermeldung an das
Modell zurück und weist ab, was auch nach den Versuchen ungültig bleibt. Ein fehlerhafter Aufruf
verlässt das Gateway nie, im Stream so wenig wie im Body. Vorlage für Prüfungen und Meldungstexte:
`guard_errors` und der Arm `guard` in `tool_loop_eval.py`.

Er ist eine Stufe (`toolguard`) der Kette aus (b) und hängt an den vorhandenen Schnittstellen:
`process_request` löst auf, ob er läuft; `X-Gateway-Applied` meldet `toolguard=armed` oder `off`; die
Zahlen stehen im Erweiterungsfeld `gateway` neben `usage`.

## Wann er läuft

Wenn die Stufe `toolguard` für die Anfrage an ist (Client-Policy, `X-Gateway-Disable`/`Enable`; unter
`Bypass: all` und bei `raw-*`-Modellen ist sie aus), der Modus des Clients nicht `off` ist und die
Anfrage Funktionswerkzeuge in `tools` anbietet. Bei `n > 1` bleibt er draußen (mehrere Antworten lassen
sich nicht mit einem gemeinsamen Retry prüfen). Ohne `tools` im Request und ohne Tool-Call in der
Antwort kostet er nichts: der Request-Body wird erst beim ersten Tool-Call geparst, Stream-Chunks ohne
Tool-Call-Delta werden nicht geparst.

## Was geprüft wird

Je Aufruf, in dieser Reihenfolge:

1. **Werkzeug angeboten.** Der Name steht in `tools`.
2. **Argumente gültiges JSON** und ein JSON-Objekt.
3. **Pflichtargumente** (`required`) vorhanden, auch in verschachtelten Objekten.
4. **Typen und Enums** nach dem Schema des Werkzeugs: `type` (auch als Liste), `enum`, `items`,
   verschachtelte `properties`, `additionalProperties: false`; `$ref` in dasselbe Dokument, `anyOf`,
   `oneOf` und `allOf` werden verfolgt. Unbekannte Schlüsselwörter und nicht auflösbare Verweise
   schränken nichts ein: der Wächter weist nie ab, was er nicht versteht.

Die Meldungen an das Modell sind die Texte des Eval-Arms, zum Beispiel:

```
Fehler: Werkzeug `delete_file` existiert nicht. Verfügbar sind: get_weather, search_code. Antworte ohne dieses Werkzeug oder nutze eines der verfügbaren.
Fehler: Argumente sind kein gültiges JSON.
Fehler: Pflichtargument(e) fehlen für `get_weather`: city.
```

Dazu kommen Typ, Enum, Nicht-Objekt und unbekannte Argumente im selben Stil.

## Reparatur

Nur Deterministisches, nie Raten (`gateway/stages/repair.py`, ein nachsichtiger Parser, kein
Regex-Flickwerk). Jede Reparatur entfernt Syntax oder fügt eine schließende Klammer hinzu, sie erfindet
keinen Inhalt.

| Schritt | Beispiel |
|---|---|
| `strip-fence` | Code-Zaun um das Objekt |
| `extract-document` | Prosa vor oder nach dem Objekt (nicht, wenn die Prosa selbst Klammern enthält oder ein zweites Dokument folgt) |
| `single-quotes`, `python-literals`, `unquoted-keys` | `{'a': True}`, `{a: 1}` |
| `trailing-comma`, `strip-comments` | `[1, 2,]`, `// …` |
| `escape-control-chars` | rohe Zeilenumbrüche in Zeichenketten |
| `unwrap-string` | doppelt kodiertes JSON (`"{\"a\":1}"`) |
| `empty-to-object` | leere Argumente werden `{}` |
| `close-brackets` | fehlende schließende Klammer **nach einem vollständigen Wert** (`{"a": "x"` wird `{"a": "x"}`), und nur wenn die Engine normal beendet hat; bei `finish_reason: length` nie |
| `strip-bom`, `strip-whitespace` | Byte-Order-Mark, Zeichen, die JSON nicht als Leerraum kennt |
| `close-string`, `invalid-escapes` | nur im Antwortprofil des JSON-Wächters (AP-06, siehe unten) |
| `tool-name` | Groß-/Kleinschreibung, Backticks, Präfix `functions.`, wenn genau ein angebotenes Werkzeug passt |
| `coerce-type` | `"3"` für integer, `"true"` für boolean, `42` für string |
| `enum-case` | `"HIGH"` für `high`, wenn genau ein Wert passt |
| `drop-null-optional` | `null` für ein optionales Argument: der Schlüssel entfällt |

Nicht repariert, also Retry: offene Zeichenkette, Zahl am Textende, Schlüssel ohne Wert, Komma am Ende,
fehlendes Komma zwischen Mitgliedern, unbekanntes Werkzeug, fehlendes Pflichtargument, `null` für ein
Pflichtargument, ein Wert, der keinem Typ des Schemas entspricht. Das sind alles Stellen, an denen eine
Reparatur Inhalt erfinden oder Argumente stillschweigend verlieren könnte.

Die Reparatur ist für beide Wächter dieselbe (`repair.py`; AP-06 hatte zunächst eine eigene). Sie hat zwei Profile. Das
Standardprofil gilt für **Tool-Argumente**: Was der Stumpf eines längeren Werts sein kann (eine Zahl, eine offene Zeichenkette
oder ein Komma ganz am Ende), wird nie ergänzt, denn ein abgeschnittenes Argument, das zufällig parst, ist ein falscher Aufruf mit
Nebenwirkung. Das Antwortprofil (`lenient=True`, JSON-Wächter, Antwort unter `response_format`) gilt, wenn die Engine normal
beendet hat: Eine Zahl, eine offene Zeichenkette oder ein Komma am Ende zählt dann als vollständig (`close-string`), ein
Backslash ohne JSON-Escape (`"\\d+"`) bleibt ein Backslash (`invalid-escapes`), und ein Zaun mitten in Prosa liefert den
Block. Danach folgt ohnehin die Schemaprüfung. Bei `finish_reason: length` wird in keinem Profil etwas geschlossen.

## Modi je Client

`clients.<id>.toolguard` in der Policy (Datenmodell `ToolguardPolicy`), zusätzlich zum Schalter
`stages.toolguard`:

| Modus | Verhalten |
|---|---|
| `repair+retry` (Standard) | erst reparieren, was bleibt, mit Retry zurück an das Modell |
| `repair` | nur reparieren; was bleibt, wird abgewiesen |
| `retry` | keine Reparatur; jeder Fehler geht als Fehlermeldung zurück an das Modell |
| `reject` | nur prüfen; jeder Fehler wird abgewiesen |
| `off` | Wächter aus (verlangt `stages.toolguard: false`, sonst Startfehler) |

`max_retries` (Standard 2, J-14; 0 bis 10) begrenzt die Zahl der zusätzlichen Upstream-Versuche. Das ist
eine Versuchsgrenze, keine Token-Grenze: das Gateway setzt nirgends `max_tokens` und kennt keine
Lese- oder Client-Zeitgrenze.

## Retry

Das Gateway hängt an den Request den fehlerhaften Assistenten-Zug (mit seinem bisherigen Text) und je
Aufruf eine Tool-Nachricht an: den Fehlertext, oder bei einem für sich gültigen Aufruf im selben Zug den
Hinweis, dass er nicht ausgeführt wurde und alle Aufrufe des Zugs erneut zu senden sind. Argumente, die
kein JSON-Objekt sind, gehen als `{}` zurück in die Historie, damit die Engine den Verlauf parsen kann.
Weitere Versuche hängen ihre Züge an dieselbe Historie. Hinweise stehen **nur** in diesen Tool-Nachrichten
des Upstream-Requests, nie in `content` der Antwort.

Nach dem letzten Versuch:

* ohne Stream: HTTP 422, `error.type: gateway_tool_call_invalid`, `code: tool_call_invalid`,
  `retryable: false`;
* im Stream (die Antwort läuft schon): ein Fehlerereignis derselben Art, danach kein `[DONE]`.

Die Meldung nennt die Fehlerarten (`unknown_tool`, `bad_json`, `not_object`, `missing_arg`,
`wrong_type`, `bad_enum`, `extra_arg`), nie Werkzeugnamen oder Argumente.

## Stream

* Text, Reasoning und Heartbeat laufen sofort durch, wie ohne Wächter.
* Ab dem ersten Tool-Call-Delta werden die Deltas und die folgenden Chunks (Abschlussgrund, `usage`)
  zurückgehalten, bis der Aufruf vollständig ist.
* **Gültig:** die zurückgehaltenen Ereignisse gehen byte-gleich hinaus, dann `[DONE]`.
* **Repariert:** ein vollständiger Tool-Call-Chunk ersetzt die Deltas (Rolle, Id, Index erhalten),
  Abschluss und `usage` folgen wie sie waren.
* **Retry:** die zurückgehaltenen Ereignisse werden verworfen, das Modell wird erneut gefragt, und der neue
  Stream läuft im selben Client-Stream weiter. Bereits gesendeter Text bleibt stehen, ein wiederholter
  Rollen-Chunk entfällt. Der Heartbeat läuft während des Wartens weiter.
* **`usage`** wird über alle Versuche summiert (nur wenn der Client sie angefordert hat; das Gateway
  erfindet keine). Die Zusammenfassung steht im letzten `usage`-Chunk bzw. im Antwort-Body.

## Rückmeldung

* Header: `X-Gateway-Applied: …; toolguard=armed` (bzw. `off`).
* Erweiterungsfeld: `"gateway": {"toolguard": {"repairs": 1, "retries": 0}, "attempts": 1, "escalated": false}`.
  `repairs` zählt die reparierten Aufrufe der gelieferten Antwort, `retries` die zusätzlichen Upstream-Anfragen,
  `attempts` ist `retries + 1`.
* Log (ohne Inhalte): je Entscheidung außer „gültig“ eine Zeile `toolguard` mit Entscheidung, Versuch,
  Fehlerarten und Reparaturschritten, nie Werkzeugnamen, Argumenten oder Text.
* Metriken: `gw_toolguard_total{decision=pass|repair|retry|reject}` (Antworten mit Tool-Call) und
  `gw_toolguard_faults_total{kind=…}`.

## Kosten

Bei fehlerfreiem Verkehr: null zusätzliche Upstream-Anfragen. Gemessen (lokal, Attrappe, 400 gepaarte
Anfragen, abwechselnd mit und ohne Wächter, Antwort mit einem Tool-Call): Zusatzlatenz im Median 0,12 ms
im Stream und 0,05 ms im Body (Vorgabe: unter 2 ms). Antworten ohne Tool-Call werden nicht geparst.

## Grenzen

* `n > 1`: der Wächter prüft nicht (Pass-through).
* Ein Retry fragt dasselbe Upstream-Modell erneut; er eskaliert nie in die Cloud.
* Ein Tool-Call, der erst mit dem Stream-Ende vollständig ist, erscheint beim Client auf einmal statt
  stückweise (Regel 4 in (b)).
* Antworten im Responses- oder Messages-Format sind nicht abgedeckt (nur `/v1/chat/completions`).

## Eval-Arm

`eval/tool_loop_eval_gateway.py` ist `tool_loop_eval.py` mit dem zusätzlichen Arm `gateway`: der naive
Client des Arms `none` (kein Systemprompt, kein eigener Wächter), aber über das Gateway
(`GATEWAY_BASE_URL`, Client-Kennung `GATEWAY_CLIENT_ID`). Abnahme nach T3: nicht schlechter als `guard`, und
kein Fall, der in `guard` besteht, scheitert. Die Läufe gegen GPU-B, gpu-a und abl-model stehen aus
(sie brauchen ein erreichbares Modell und ein laufendes Gateway, siehe README).
