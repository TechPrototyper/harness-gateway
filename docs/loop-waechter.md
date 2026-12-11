# Loop-Wächter

Der Loop-Wächter erkennt destruktive Schleifen nach Regeln und beendet sie, wenn der Client das so eingestellt hat.
Der Grundsatz dahinter: **Es gibt keine Token-Limits. Entweder wird intelligent abgebrochen oder gar nicht.** Das
Gateway zählt nicht blind, wie viel ein Modell schreibt; es prüft, *was* es schreibt und tut. Eine destruktive Schleife ist:

* ein falscher Tool-Call `e`, danach wieder `e`, `e`, `e`;
* ein richtiger Tool-Call `c` ohne Fortschritt, also `c`, `c`, `c`;
* ein Muster `c1 … cn`, das sich wiederholt (`c1 … cn`, `c1 … cn`, …), ohne dass sich der Zustand ändert;
* reiner Denk- oder Antworttext ohne Tool-Calls, der sich wörtlich wiederholt.

Anlass war ein GSM8K-Lauf mit einem lokalen Modell (SGLang mit spekulativem Drafter, Temperatur 0): Eine
Aufgabe lief über 80 000 Token in eine Schleife, bei einer Drafter-Acceptance von 7,8 von 8. Der Text war also fast
vollständig vorhersagbar, und nichts hat ihn beendet.

Der Wächter ist eine Stufe (`loopguard`) der Kette aus DESIGN.md (b) und hängt an denselben Schnittstellen wie der
Tool-Wächter: `process_request` löst auf, ob er läuft; `X-Gateway-Applied` meldet seinen Modus; was er gefunden hat,
steht im Erweiterungsfeld `gateway` neben `usage`. Die Erkennung selbst ist `gateway/stages/loopguard.py`: reine
Logik ohne I/O, ohne Uhr, ohne Log.

## Wann er läuft

Bei `POST /v1/chat/completions`, wenn die Stufe `loopguard` für die Anfrage an ist und der Modus des Clients nicht
`off` ist. Die Stufe ist **für jeden Client an**, auch für Clients ohne Eintrag in der Policy; abschalten lässt sie
sich wie jede Stufe (`stages.loopguard: false`, `X-Gateway-Disable: loopguard`). Unter `Bypass: all` und bei
`raw-*`-Modellen ist sie aus (bei `raw-*` lässt sie sich mit `X-Gateway-Enable: loopguard` wieder einschalten).

## Modi je Client

`clients.<id>.loopguard.mode` in der Policy (Datenmodell `LoopguardPolicy`):

| Modus | Verhalten |
|---|---|
| `observe` (Standard, auch für unbekannte Clients) | meldet nur: Logzeile, Metrik, Feld `loop_observed` in der Antwort. Die Anfrage läuft unverändert weiter |
| `enforce` | beendet die Schleife: eine Tool-Schleife mit einem abschließenden Zug ohne Werkzeuge, eine Text-Schleife mit dem Ende des Streams (siehe „Was der Client sieht“) |
| `off` | Wächter aus (verlangt `stages.loopguard: false`, sonst Startfehler) |

`policy.example.yaml` setzt `enforce` für `codeagent` und `hermes-gateway`, die beiden Agenten mit Werkzeugen. Alle
anderen Clients und jeder Client ohne Eintrag stehen auf `observe`.

## Die Regeln

### Tool-Ebene

Die Schleife zeigt sich in der Historie, die der Client mit jeder Anfrage mitschickt: Assistenten-Zug mit
`tool_calls`, danach die `tool`-Nachrichten mit den Ergebnissen, über mehrere Züge. Das Gateway liest sie aus dem
Request, bevor irgendetwas nachgeschlagen, maskiert oder weitergeleitet wird. Es braucht dafür keinen eigenen Zustand.

* **Schritt.** Ein Assistenten-Zug mit Tool-Calls ist ein Schritt. Sein Fingerabdruck besteht aus Werkzeugname,
  normalisierten Argumenten (Schlüsselreihenfolge und JSON-Leerraum zählen nicht) und dem Hash jedes Ergebnisses.
  Mehrere Aufrufe in einem Zug (parallel) sind zusammen ein Schritt.
* **Fenster.** Es zählen nur die Schritte **nach der letzten Nutzer-Nachricht**. Eine Nutzer-Nachricht ist neue
  Eingabe; über sie hinweg gibt es kein Muster. Endet die Historie nicht mit einem ausgeführten Tool-Schritt, läuft
  gerade keine Tool-Schleife. (Das ist die Lehre aus dem `loop_breaker` in LiteLLM: Ein Wächter, der eine alte
  Schleife in der Historie immer wieder findet, sperrt den Agenten dauerhaft.)
* **Geprüft wird nur das Ende der Historie.** Ein Assistenten-Zug ohne Tool-Call ist ein eigener Schritt und
  unterbricht eine Folge.

| Regel | Bedingung | Standard |
|---|---|---|
| `tool_error_repeat` | derselbe Aufruf wurde nach einer Fehlerantwort unverändert erneut gesendet; alle Ergebnisse der Folge sind Fehler (gleich sein müssen sie nicht) | 3 Vorkommen in Folge, also zweimal erneut gesendet (`tool_error_repeats`) |
| `tool_repeat` | derselbe Aufruf mit demselben Ergebnis | 3 Vorkommen in Folge (`tool_repeats`) |
| `tool_cycle` | ein Kreis aus 2 bis n Schritten mit identischen Ergebnissen | 3 vollständige Durchläufe (`tool_repeats`), n = 8 (`tool_max_period`) |

Als **Fehlerantwort** gilt, was nach den üblichen Konventionen eine ist: die Texte des Tool-Wächters und des
Eval-Arms (`Fehler: …`, der Hinweis auf einen nicht ausgeführten Aufruf), ein Ergebnis, das mit `Error`, `Traceback`,
`Exception`, `Fatal` oder `Failed` beginnt, ein JSON-Objekt mit `error`, `is_error`, `isError`, `success: false`,
`ok: false` oder `status: error`, und eine Zeile `Exit Code: N` mit N ungleich 0. Eine unbekannte Form ist kein Fehler.

**Was nie auslöst:** Polling, also derselbe Aufruf mit sich änderndem Ergebnis (der Hash des Ergebnisses gehört zum
Schritt); derselbe Kreis, solange sich an einer Stelle das Ergebnis bewegt (bearbeiten, testen, bearbeiten, testen);
verschiedene Aufrufe, die alle scheitern; ein Fehler, auf den das Modell mit einem geänderten Aufruf reagiert.

### Text-Ebene

Gestreamter Text wird beim Durchlaufen geprüft, getrennt für `content` und das Reasoning-Feld
(`reasoning_content` bzw. `reasoning`). Geprüft wird in Fenstern von 100 Text-Token. Ein Fenster gilt als Schleife,
wenn **alle drei** Bedingungen erfüllt sind:

1. **Wörtliche Wiederholung.** Entweder ist das Textende wörtlich periodisch (der Block am Ende hat sich direkt
   hintereinander mindestens 3-mal wiederholt, und das ganze Fenster liegt in dieser Folge; Regel `text_period`),
   oder mindestens die Hälfte des Fensters besteht aus langen N-Grammen, die jeweils schon sehr oft vorkamen
   (30-Gramm, mindestens 20-mal; Regel `text_ngram`). Das zweite fängt Schleifen, die nicht exakt periodisch
   sind, etwa dieselben Sätze in wechselnder Reihenfolge.
2. **Kein Fortschritt.** Im Fenster steht kein Token-Typ, den der Rückblick nicht schon kennt. Eine neue Zahl ist
   ein neuer Typ. Zeilen, die gleich gebaut sind, aber neue Zahlen tragen, sind damit nie eine Schleife.
3. **Persistenz.** Die Urteile der Fenster werden wie bei CUSUM aufsummiert: ein Schleifen-Fenster zählt +1, jedes
   andere −1, nie unter 0. Erst bei 5 gilt der Stream als Schleife. Ein einzelnes abweichendes Fenster löst nichts
   aus und setzt auch nicht alles zurück; eine Wiederholung, die wieder aufhört, wird vergessen.

Dazu eine Schutzregel für Füllmaterial: Ein Schleifen-Fenster mit **weniger als 8 verschiedenen Token-Typen**
(Nullmatrix, Trennlinien, Leerzeilen, `aaaa…`) zählt nur ein Achtel. Was legitim sein kann, braucht die achtfache
Strecke.

**Text-Token** sind nicht die Token des Modells: ein Wort (Buchstaben, Ziffern, Unterstrich; nach 16 Zeichen wird
geschnitten), ein einzelnes Satz- oder Sonderzeichen oder ein Zeilenumbruch. Leerzeichen trennen nur. Der Schnitt
hängt nicht davon ab, wie der Stream gestückelt ist.

**Speicher.** Der Wächter hält je Kanal einen Ringpuffer von 8 192 Token-Kennungen, einen Rolling Hash über die
letzten 30 Token und drei Tabellen, die nie mehr Einträge haben als der Ring. Das ist unabhängig von der Länge des
Streams, auch bei einer Million Token Kontext. Der Ring begrenzt zugleich, was „neu“ heißt, und die längste
erkennbare Periode (knapp 8 192 Token).

**Was nie auslöst** (jeweils als Test belegt): lange Listen und Tabellen, auch mit wiederkehrenden Werten in
wechselnder Reihenfolge; Code mit Wiederholungsstruktur (`case 1 … case 1500`, Reihen von `assert`, Felder einer
Klasse); Rechnungen mit ähnlichen Zeilen und neuen Zahlen; ein Block, der ein paar Mal zitiert wird; Trennlinien,
Tabellenköpfe und eine 20×20-Nullmatrix; ein beliebig langer Stream, der weiter Neues sagt.

## Schwellen und ihre Begründung

Alle Schwellen zählen **Wiederholungen desselben**, keine davon begrenzt die Größe einer Antwort. Sie stehen je
Client in der Policy (`clients.<id>.loopguard`), die Quellen stehen unten.

| Feld | Standard | Begründung |
|---|---|---|
| `tool_repeats` | 3 | Übereinstimmend in den Quellen: Fingerabdruck aus Name und Argumenten, Erkennung ab 3 Vorkommen (OpenDev); „derselbe Hash öfter als zweimal“ (JetBrains); `repeated_result_threshold` 3 und 3 Zyklen für A-B-A-B (Pydantic AI). Wir verlangen zusätzlich identische Ergebnisse, deshalb genügen 3 |
| `tool_error_repeats` | 3 | die Vorgabe `e`, `e`, `e`: das zweite identische Wiederauftreten nach der ersten Fehlerantwort. Entspricht J-14 (der Tool-Wächter gibt einem fehlerhaften Aufruf 2 weitere Versuche) und lässt einem Agenten genau eine Wiederholung bei einem vorübergehenden Fehler |
| `tool_max_period` | 8 | OpenDev betrachtet die letzten 20 Aufrufe, Pydantic AI die letzten 10; 3 Durchläufe eines Kreises aus 8 Schritten sind 24 Schritte |
| `text_repeats` | 3 | kleinste Zahl, bei der „wiederholt sich“ nicht schon ein Zitat ist; die eigentliche Sicherung ist die Persistenz |
| `text_ngram`, `text_ngram_count` | 30, 20 | das Kriterium aus Pipis et al.: Eine Antwort gilt als Schleife, wenn ein 30-Gramm mindestens 20-mal vorkommt. Dort in Modell-Token; unsere Text-Token sind eher länger, das Kriterium ist also etwas strenger |
| `text_check_tokens`, `text_persist` | 100, 5 | eine reiche Schleife wird nach rund 600 Text-Token gefunden (ein Fenster Anlauf, fünf Schleifen-Fenster). Gegen 80 000 Token des Anlasses ist das unter 1 %. Pydantic AI verlangt im Stream 8 Wiederholungen und 2 000 Zeichen; wir liegen in derselben Größenordnung |
| `final_turn_tools` | `keep` | keine Schwelle, sondern ein Schalter für den abschließenden Zug nach einer Tool-Schleife: `keep` lässt `tools` im Request und setzt `tool_choice: "none"`, `drop` nimmt `tools` heraus (siehe „Was der Client sieht“) |
| arme Fenster (fest) | unter 8 Typen zählen 1/8 | Pydantic AI schließt Blöcke mit weniger als 8 verschiedenen Zeichen ganz aus (`min_distinct_chars`). Wir schließen sie nicht aus (eine Schleife aus Leerzeilen ist auch eine), verlangen aber rund 4 100 Text-Token |

Die Werte sind aus den Quellen abgeleitet und an synthetischen Fällen getestet. **Kalibriert an echten Läufen sind
sie nicht** (siehe „Grenzen und offene Punkte“).

## Was der Client sieht

Vor dem Stream: `X-Gateway-Applied: …; toolguard=armed; loopguard=enforce` (bzw. `loopguard=observe`, `loopguard=off`).

### `enforce`, Tool-Schleife

Die Anfrage bekommt **einen abschließenden Zug ohne Werkzeuge**. Das Gateway leitet sie weiter, ändert aber zwei
Dinge am Upstream-Request:

1. **Keine Werkzeuge mehr.** `tool_choice` wird `"none"`, was auch immer der Client gesetzt hatte (`auto`,
   `required`, ein erzwungenes Werkzeug). `tools` bleibt im Request (`final_turn_tools: keep`, Standard) oder wird
   mit `tool_choice` und `parallel_tool_calls` entfernt (`final_turn_tools: drop`).
2. **Ein Hinweis als letzte Nachricht** (Rolle `user`), im Stil der Tool-Wächter-Texte:

   > Hinweis des Gateways: Schleife erkannt (tool_repeat). Derselbe Werkzeugaufruf hat 3-mal in Folge dasselbe
   > Ergebnis geliefert. Es werden keine weiteren Werkzeugaufrufe ausgeführt. Rufe kein Werkzeug mehr auf. Antworte
   > jetzt als Text: Fasse den erreichten Stand zusammen und nenne, was dich blockiert.

   Der Hinweis nennt Regel und Zahlen, nie Werkzeugnamen, Argumente oder Ergebnisse. Die Historie davor bleibt, wie
   der Client sie geschickt hat. Der Hinweis wird als Letztes angehängt, nach Wissensblock und Maskierung: Er ist
   nie Teil einer Suche und steht hinter allem, was die Stufen ergänzt haben.

Der Client bekommt die Antwort des Modells als **gewöhnliche Antwort** (HTTP 200, Stream oder Body, `finish_reason:
"stop"`). Dass es der abschließende Zug war, steht im Feld `gateway`:

```json
"gateway": {"toolguard": {"repairs": 0, "retries": 0}, "attempts": 1, "escalated": false,
            "loop_break": {"rule": "tool_repeat", "period": 1, "repeats": 3, "channel": "tools", "action": "final_turn"}}
```

**Ruft das Modell trotzdem ein Werkzeug auf**, erreicht der Aufruf den Client nicht: Er wird aus der Antwort
entfernt (Stream: die `tool_calls`-Deltas; Body: `message.tool_calls`), `finish_reason: "tool_calls"` wird `"stop"`,
und der Zug endet als Text. `loop_break` trägt dann zusätzlich `tool_calls_removed` (Anzahl). Besteht die Antwort nur
aus dem Aufruf, setzt das Gateway einen festen Text ein („Fehler: Schleife erkannt (…). … Das Modell hat auch im
abschließenden Zug ohne Werkzeuge keinen Text geliefert, sondern erneut ein Werkzeug aufgerufen. Der Aufruf wurde
nicht zugestellt.“), damit der Client nie einen leeren Zug bekommt. **Es gibt keinen Retry und keine zweite
Schleife:** Der Tool-Wächter prüft, repariert und wiederholt in diesem Zug nichts (ein Aufruf wird entfernt, nicht
verbessert), der JSON-Wächter bleibt draußen (`jsonguard=skipped (loop final turn)`; die Antwort ist die
Zusammenfassung des Modells in Text), und die Text-Ebene des Loop-Wächters überwacht auch diesen Stream.

Der nächste Zug ist wieder ein gewöhnlicher: Der Client hängt die Zusammenfassung als Assistenten-Zug an, die
Historie endet damit nicht mehr mit einem Tool-Schritt, und nach der nächsten Nutzer-Nachricht beginnt das Fenster
neu. Werkzeuge stehen dann wieder zur Verfügung.

**`keep` oder `drop`: was die Engines verlangen.** `tool_choice: "none"` genügt bei den Engines, die hier laufen:

| Engine | `tools` im Prompt bei `none` | Tool-Calls in der Antwort bei `none` |
|---|---|---|
| vLLM | ja (Standard; `--exclude-tools-when-tool-choice-none` nimmt sie heraus) | nein, die Antwort ist reiner Text (Dokumentation „Tool Calling“) |
| SGLang | nein (`serving_chat.py`: `tools` gehen nur ins Template, wenn `tool_choice != "none"`) | nein, der Tool-Call-Parser läuft bei `none` nicht |

Deshalb ist `keep` der Standard. Bei vLLM bleibt damit der Prompt-Präfix samt Werkzeugdefinitionen gleich, der
Präfix-Cache bleibt gültig, und der abschließende Zug kostet nur die neue Nachricht. SGLang nimmt die Werkzeuge bei
`none` selbst aus dem Template; dort ist der Präfix in beiden Fällen neu. `drop` ist für eine
Engine gedacht, die trotz `none` Tool-Calls liefert (zu sehen an `gw_loopguard_final_turn_calls_removed_total`). Es
entfernt mit `tools` auch `tool_choice`, weil strenge Server ein `tool_choice` ohne `tools` als Anfragefehler
ablehnen; der Preis ist ein neuer Präfix. Beides ist aus Dokumentation und Quelltext belegt, **nicht an den
laufenden Engines gemessen** (siehe Grenzen).

**Fehlerfall.** Lässt sich der Request nicht umschreiben (kein JSON-Objekt mit `messages`; für einen Request, in dem
der Wächter eine Schleife lesen konnte, ausgeschlossen), wird nichts weitergeleitet: HTTP 422,
`gateway_loop_detected`, `loop_break.action: "reject"`.

### `enforce`, Text-Schleife im Stream

Das Gateway hört auf, den Upstream zu lesen, und schließt dessen Verbindung (der Engine-Slot ist frei). Der Client
bekommt ein reguläres Ende: einen letzten Chunk mit `finish_reason` und dem Feld `gateway`, danach `data: [DONE]`.

```
data: {"id":"chatcmpl-…","object":"chat.completion.chunk","created":…,"model":"…","choices":[{"index":0,"delta":{},"finish_reason":"stop"}],"gateway":{"toolguard":{"repairs":0,"retries":0},"attempts":1,"escalated":false,"loop_break":{"rule":"text_period","period":22,"repeats":26,"channel":"content","action":"end_stream"}}}

data: [DONE]
```

* `finish_reason` ist **`stop`**, ein Standardwert: Jeder Client beendet darauf den Zug, keiner setzt von selbst
  fort (wie manche bei `length`), und kein strenger Parser stolpert über einen unbekannten Wert. Dass es kein
  natürliches Ende war, sagt `gateway.loop_break`.
* `period` ist die Länge des Blocks in Text-Token (bei `text_ngram` die Länge des N-Gramms), `repeats` die Zahl der
  Wiederholungen (bei `text_ngram` das Vorkommen des häufigsten N-Gramms), `channel` ist `content` oder `reasoning`.
* Kein Fehlerereignis, kein Abriss. Bereits gesendeter Text bleibt stehen. Gerade zurückgehaltene Tool-Call-Deltas
  werden verworfen (ein halber Aufruf verlässt das Gateway nie).
* Ein `usage`-Chunk fehlt, weil der Upstream ihn nicht mehr senden konnte. Das Gateway erfindet keinen.
* Eine Antwort, die gerade ohnehin endet (Chunk mit Abschlussgrund), wird nicht mehr abgeschnitten.

**Unter dem JSON-Wächter** (Anfrage mit JSON-`response_format`) ist der Inhalt bis zur Prüfung zurückgehalten, und
ein halbes Dokument lässt sich nicht regulär beenden. Dort gilt der Vertrag des JSON-Wächters: ein Fehlerereignis
`gateway_loop_detected` ohne `[DONE]`, oder echtes HTTP 422, solange noch nichts gesendet war. Beide tragen
`gateway.loop_break` mit `action: "reject"`.

`action` sagt also immer, was `enforce` getan hat: `final_turn` (Tool-Schleife, abschließender Zug), `end_stream`
(Text-Schleife, reguläres Ende des Streams) oder `reject` (keine reguläre Antwort möglich, Fehler).

### `observe`

Die Anfrage und die Antwort bleiben, wie sie sind. Im Feld `gateway` (letzter Chunk bzw. Antwort-Body) steht
`"loop_observed": {"rule": …, "period": …, "repeats": …, "channel": …}`. Je Stream wird die erste Erkennung
gemeldet, nicht jedes weitere Fenster.

## Entscheidung: abschließender Zug ohne Werkzeuge, nicht Abbruch mit Fehler

Im Modus `enforce` endet eine Tool-Schleife nicht mit einem Fehler (HTTP 422), sondern mit einem letzten Zug, in dem
das Modell keine Werkzeuge mehr hat und den Stand zusammenfasst. Die erste Fassung dieses Wächters brach ab; die
Abwägung gegen den `loop_breaker` in LiteLLM ist zugunsten des erzwungenen Abschlusses entschieden. Die Gründe:

1. **Ein Abbruch mit Fehler ist für einen unbeaufsichtigten Agenten eine Sackgasse.** So begründet es auch der
   `loop_breaker`. Ein Lauf, der nachts in eine Schleife gerät, endet mit 422 ohne Ergebnis; mit dem abschließenden
   Zug endet er mit einer Zusammenfassung dessen, was erreicht ist und was blockiert. Das ist für den Menschen, der
   morgens nachsieht, der Unterschied zwischen einem Befund und einer Fehlermeldung.
2. **Der Halt ist echt, nicht nur ein Hinweis.** „LLMs can ignore injected text, but they cannot bypass a genuine
   execution halt“ (OpenDev). Der Einwand trifft einen bloßen Hinweis, nicht diesen Zug: `tool_choice: "none"` nimmt
   dem Modell die Werkzeuge, und was trotzdem als Tool-Call ankommt, entfernt das Gateway. Ignorieren kann das
   Modell nur die Bitte um eine Zusammenfassung, nicht das Ende der Werkzeugaufrufe.
3. **Kein weiterer Versuch in der Schleife.** Die Vorgabe „eine destruktive Schleife endet“ bleibt erfüllt: Es gibt
   genau einen Zug, ohne Retry, und er kann die Schleife nicht fortsetzen. Es braucht keine zweite Schwelle für
   „Hinweis ignoriert“.
4. **Die Antwort ist eine gewöhnliche.** Kein Client muss einen neuen Fehlertyp behandeln; wer wissen will, was
   geschehen ist, liest `gateway.loop_break`.

Was sich gegenüber dem Abbruch ändert und bewusst in Kauf genommen ist:

* **Das Gateway schreibt in den Upstream-Request.** Der Hinweis steht nur in diesem einen Request, nicht in der
  Historie des Clients, und nie in `content` der Antwort (DESIGN.md (b), Regel 11 gilt weiter). Für den Client ist
  er nur über `gateway.loop_break` sichtbar.
* **Die Schleife kostet einen weiteren Zug.** Beim Abbruch kostete sie nach der Erkennung kein Token mehr.
* **Der Zug hängt an der Engine.** Er setzt voraus, dass sie `tool_choice: "none"` beachtet; wo nicht, fängt das
  Gateway den Aufruf ab (und `final_turn_tools: drop` nimmt die Werkzeuge ganz heraus).

Unterschiede zum `loop_breaker`: Das Gateway entfernt die Schleife **nicht** aus dem Kontext (die Historie bleibt,
wie der Client sie geschickt hat; das Modell soll sie zusammenfassen können), es verlangt identische Ergebnisse
(Polling trifft es nicht), und es gilt für jeden Client mit `enforce`, nicht nur für bestimmte Modellnamen.

## Rückmeldung

* **Log** (ohne Inhalte, wie jede Zeile): je Erkennung eine Zeile `loopguard` mit `decision` (`break` oder
  `observe`), `action` (`final_turn`, `end_stream`, `reject`; bei `observe` `none`), `mode`, `rule`, `period`,
  `repeats`, `channel`, `tokens` (Ausgabetoken des Streams laut Registry), `text_tokens` (Text-Token des Wächters),
  `bytes` und der Request-ID. Die Zeile wird geschrieben, **bevor** das Gateway eingreift. Sie enthält nie
  Werkzeugnamen, Argumente, Ergebnisse oder Text. Hat das Gateway im abschließenden Zug Tool-Calls entfernt, folgt
  eine Zeile `loopguard_final_turn` mit `tool_calls_removed` und `fallback_text`. Die Zeile `end` nennt bei einer
  beendeten Text-Schleife den Grund `loopguard_break`; ein abschließender Zug endet wie jede Anfrage (`ok`).
* **Metriken:** `gw_loopguard_breaks_total{rule}` (beendete Schleifen: abschließender Zug oder Ende des Streams,
  erhöht, bevor das Gateway eingreift), `gw_loopguard_detections_total{rule,mode}` (alle Erkennungen, auch
  `observe`) und `gw_loopguard_final_turn_calls_removed_total` (Tool-Calls, die eine Engine trotz `tool_choice:
  "none"` geliefert hat; größer als 0 ist der Anlass für `final_turn_tools: drop`). `gw_requests_total` trägt bei
  einer beendeten Text-Schleife `outcome="loopguard_break"`.
* **Kein Textausschnitt, nirgends.** Logging ohne Inhalte ist im Code eine Invariante
  (`gateway.policy.INVARIANTS`, nicht konfigurierbar). Ein Diagnosepfad mit Ausschnitt wäre zulässig, wenn er eigens
  eingeschaltet wird und nicht ins Log schreibt; gebaut ist er nicht.

## Loop-Wächter und Watchdog (RUNAWAY)

Der Alarm RUNAWAY des Watchdogs (ein Stream über 150 000 Ausgabetoken) bleibt, was er war: **eine Meldung für
einen Menschen, kein Abbruchkriterium.** Eine Tokenzahl sagt, wie viel geschrieben wurde, nicht ob es eine Schleife
ist. Die Entscheidung trifft der Loop-Wächter nach den Regeln oben. Die beiden sind unabhängig:

* Eine lange Antwort, die weiter Neues sagt, passiert den Loop-Wächter und löst höchstens RUNAWAY aus. Sie läuft zu Ende.
* Eine Schleife wird im Modus `enforce` nach wenigen hundert Token beendet und erreicht RUNAWAY nie.
* RUNAWAY mit `observe` oder mit einer Schleife, die den Regeln entgeht (siehe Grenzen), ist der Hinweis, nachzusehen.

Ein harter Abbruch nach Tokenzahl existiert nirgends und darf nicht entstehen. Ein Test lässt im Modus `enforce`
einen Stream weit über eine (für den Test niedrig gesetzte) RUNAWAY-Schwelle laufen und prüft, dass er
vollständig bis `[DONE]` ankommt.

## Kosten

Gemessen (lokal, ein Kern): rund 4 µs je Stream-Chunk (ein Token je Chunk, JSON-Parse eingeschlossen); die
Prüfung der Tool-Ebene auf einer Historie von 4,4 MB rund 2 ms zusätzlich zum JSON-Parse. Der Speicher liegt im
ungünstigsten Fall (nur neue Token) bei knapp 3 MB je Kanal und Stream. Anfragen mit weniger als 3 Zügen mit
Tool-Calls werden für die Tool-Ebene nicht geparst.

Der Preis im Modus `observe` und `enforce`: Jeder Chunk mit Text wird geparst. Der Tool-Wächter kommt ohne das
aus; die Text-Ebene nicht.

## Grenzen und offene Punkte

* **Nicht an echten Läufen kalibriert.** Vom GSM8K-Lauf liegt kein Mitschnitt im Repository. Offen: den Lauf (oder
  einen Mitschnitt) durch `TextLoopDetector` wiedergeben und die Schwellen daran prüfen; dazu die Zahlen aus dem
  Betrieb mit `observe` (`gw_loopguard_detections_total`).
* **Reicht der einzelne Request, oder braucht die Tool-Ebene Zustand je Sitzung?** Für Clients, die bei jedem Zug
  die volle Historie schicken (Codeagent, Hermes), reicht er: Die Schleife steckt vollständig im Request, und
  der Wächter übersteht Neustarts ohne Folgen. Er reicht nicht, wenn ein Client seine Historie kürzt oder
  verdichtet (die Schleife verschwindet dann auch aus dem Blick des Modells), wenn Unteragenten getrennte Historien
  haben oder wenn der Client Ergebnisse nicht zurückschickt. Sitzungen kennt das Gateway heute so: `X-Gateway-Session`
  bzw. `gateway.session` (freiwillig), sonst ein abgeleiteter Schlüssel aus Client-Kennung und den Nachrichten bis
  zum ersten Nutzer-Turn (`session_key`, `gateway/stages/pseudo/mask.py`); Ledger, Taint und Pseudonymtabelle
  hängen daran, der State-Store (AP-11) wäre der Ort. Ein Sitzungszustand (Ring der letzten Fingerabdrücke je
  Sitzung) ist damit baubar, aber nicht gebaut: Solange die beiden Agenten die volle Historie schicken, bringt er
  nichts, und er wäre die erste Stelle, an der ein verlorener State das Verhalten ändert.
* **Der abschließende Zug ist nicht an den laufenden Engines gemessen.** Dass vLLM und SGLang bei `tool_choice:
  "none"` keine Tool-Calls liefern, ist aus Dokumentation und Quelltext belegt und gegen den Engine-Stub getestet.
  Offen: ein Lauf gegen die lokalen Engines mit einer echten Schleife, auch durch LiteLLM hindurch.
* **Tool-Call als Text.** Bei `none` parst die Engine nichts; schreibt das Modell trotzdem ein `<tool_call>…`, steht
  es als gewöhnlicher Text in `content`. Das Gateway entfernt nur strukturierte `tool_calls`, kein Markup im Text
  (es ist je Modell anders, und Text schreibt der Wächter nicht um). Bei vLLM stehen die Werkzeuge mit `keep` noch
  im Prompt; wenn das zum Problem wird, hilft `final_turn_tools: drop` oder das vLLM-Flag.
* **Chat-Templates.** Der Hinweis ist eine `user`-Nachricht nach `tool`-Nachrichten. Templates, die eine strenge
  Rollenfolge verlangen, könnten das ablehnen; gegen die Templates der eingesetzten Modelle ist es nicht geprüft. Bei
  `drop` enthält die Historie Tool-Schritte ohne `tools`-Definition; auch das rendert nicht jedes Template.
* **Ein Client, der die Antwort verwirft.** Der Hinweis steht nicht in der Historie des Clients. Schickt ein Client
  dieselbe Historie noch einmal (weil er die Zusammenfassung nicht übernimmt oder selbst wiederholt), bekommt er
  wieder einen abschließenden Zug. Werkzeuge ruft dabei niemand auf, aber jeder dieser Züge kostet eine Generierung.
  Ein Zähler je Sitzung würde das begrenzen (siehe den Punkt zum Sitzungszustand).
* **`loop_breaker` in LiteLLM.** Er liegt hinter dem Gateway, greift nur bei Modellnamen, die mit einem bestimmten Namensanfang beginnen,
  und ignoriert die Ergebnisse (er trifft also auch Polling). Den abschließenden Zug des Gateways sieht er
  ebenfalls als Schleife in der Historie: Er setzt dann selbst `tool_choice: none`, hängt seine Direktive an und
  kürzt die Historie. Beides widerspricht sich nicht, aber das Modell bekommt zwei Hinweise und eine gekürzte
  Historie. Sobald `enforce` für die Agenten gilt, ist der `loop_breaker` für diese Fälle entbehrlich.
* **Eskalation.** Der abschließende Zug gilt auch für eine gewährte Cloud-Eskalation; der Hinweis wird nach der
  Maskierung angehängt und enthält nichts, was zu maskieren wäre.
* **Harness-Erinnerungen als Nutzer-Nachricht.** Schiebt ein Client zwischen den Zügen eigene `user`-Nachrichten
  ein, beginnt das Fenster jedes Mal neu, und die Tool-Ebene sieht nie drei Schritte.
* **Ergebnisse mit Zeitstempel oder laufender Nummer** sind formal jedes Mal anders. `tool_repeat` und `tool_cycle`
  greifen dann nicht, `tool_error_repeat` schon.
* **Warten mit gleichem Ergebnis.** `sleep` und eine Statusabfrage, die dreimal dasselbe „läuft noch“ liefert, sind
  nach den Regeln eine Schleife. Wer so wartet, braucht ein Ergebnis, das sich bewegt, eine höhere Schwelle oder `observe`.
* **Zählende und umschriebene Schleifen.** Eine Schleife, in der ein Zähler mitläuft („Versuch 41“, „Versuch 42“),
  bringt in jedem Fenster eine neue Zahl und gilt als Fortschritt. Eine Schleife, die denselben Gedanken in
  wechselnden Worten wiederholt, ist nicht wörtlich. Beides entgeht dem Wächter; dafür bleibt RUNAWAY als Meldung.
* **Gewollte Wiederholung.** Wer sich Testdaten aus hunderten gleichen Zeilen oder „schreibe 500-mal …“ bestellt,
  bekommt im Modus `enforce` nach den Regeln eine beendete Antwort. Dafür gibt es `X-Gateway-Disable: loopguard`.
* **Schriften ohne Wortzwischenraum** werden in Stücke von 16 Zeichen geschnitten. Periodischer Text bleibt
  periodisch und wird gefunden; das 30-Gramm-Kriterium deckt dort mehr Text ab als gedacht.
* **Tool-Argumente im Stream** werden nicht geprüft (ein Aufruf, dessen Argument sich endlos wiederholt, etwa ein
  Dateiinhalt). Der Kanal ließe sich ergänzen.
* **Ohne Stream** sieht das Gateway den Text erst, wenn er fertig ist. Es gibt nichts mehr zu beenden, und eine
  fertige Antwort schreibt der Wächter nicht um. Die Tool-Ebene gilt mit und ohne Stream.
* **Der abgeschnittene Text bleibt beim Client.** Er hängt ihn als Assistenten-Zug an seine Historie; der Anfang
  der Schleife steht damit im nächsten Kontext.
* **`n > 1`:** Die Text-Ebene bleibt draußen (die Texte mehrerer Antworten sind verschränkt).
* **Andere Formate.** Nur `/v1/chat/completions`; Completions, Responses und Messages sind nicht abgedeckt.
* **Eval-Harness.** `eval/run_arm.py` kennt `abbruch` und `runaway` als eigene Ergebnisse. Ein eigenes Ergebnis für
  `gateway.loop_break` fehlt; bis dahin zählen eine abgeschnittene Antwort und ein abschließender Zug wie eine
  gewöhnliche Antwort.
* **Alarmregel.** Für `gw_loopguard_breaks_total` gibt es keine Regel in `deploy/alerts`.
* **Erste Rollout-Policy.** Die leere Policy im Cluster (`clients: {}`) heißt jetzt: `observe` für alle. Das ändert
  keine Antwort, aber jeder Chunk mit Text wird geparst, und `X-Gateway-Applied` nennt `loopguard=observe`.

## Nachtrag zu DESIGN.md

`DESIGN.md` ist nicht Teil dieses Stands und wurde nicht geändert. Dort gehört hinein:

* (b) Komponenten: der Loop-Wächter als Teil von K5/K6 (Stufe `loopguard`); Verarbeitungskette Schritt 3a
  „Loop-Wächter, Tool-Ebene: Schleife in der Historie erkennen“, Schritt 8a „im Modus `enforce` abschließender Zug:
  `tool_choice: none`, Hinweis als letzte Nachricht, Tool- und JSON-Wächter nicht scharf“ und Schritt 9 „Antwort:
  Stream → Loop-Wächter (Text-Ebene; im abschließenden Zug werden Tool-Calls entfernt) → Tool-Wächter / JSON-Wächter“.
* (b) Streaming, neue Regel 12: „Ein Stream endet nie wegen seiner Größe. Der Loop-Wächter beendet ihn im Modus
  `enforce` bei wörtlicher Wiederholung ohne Fortschritt, mit `finish_reason: stop`, `gateway.loop_break` und `[DONE]`.“
* (b) Alarmtabelle, Zeile RUNAWAY: „nur Meldung, kein Abbruchkriterium; die Entscheidung über Schleifen trifft der
  Loop-Wächter nach Regeln“.
* (a) „Was bewusst nicht Teil des Gateways ist“: Der Satz zum `loop_breaker` stimmt nicht mehr ganz; das Gateway hat
  jetzt einen eigenen Wächter für Schleifen in der Historie (siehe oben, Verhältnis zum `loop_breaker`).
* (d) Opt-out: `loopguard` in der Liste der Stufen von `X-Gateway-Disable` und `X-Gateway-Enable`.
* (b) Regel 11 (Hinweise des Gateways stehen nie in `content`): ergänzen, dass der Hinweis des abschließenden Zugs
  im Upstream-Request steht, nicht in der Antwort; der feste Ersatztext für einen Zug, der nur aus einem Tool-Call
  bestand, ist die eine Ausnahme und in `gateway.loop_break.tool_calls_removed` ausgewiesen.
* (i) Entscheidungen: neue Zeile „Loop-Wächter: Abbruch (422) oder erzwungener Abschluss“, entschieden: erzwungener
  Abschluss (abschließender Zug ohne Werkzeuge).

## Forschung und Quellen

* Pipis et al., „Wait, Wait, Wait… Why Do Reasoning Models Loop?“, <https://arxiv.org/abs/2512.12895>.
  Übernommen: das Kriterium „ein 30-Gramm kommt mindestens 20-mal vor“ (Regel `text_ngram`) und der Befund, dass
  Looping bei niedriger Temperatur und Greedy-Dekodierung häufig ist und destillierte Modelle deutlich öfter in
  Schleifen laufen als ihre Lehrer. Das beschreibt den Anlass (Temperatur 0) und ist der Grund, warum der Wächter für
  jeden Client an ist.
* Duan et al., „Circular Reasoning: Understanding Self-Reinforcing Loops in Large Reasoning Models“,
  <https://arxiv.org/abs/2601.05693>. Übernommen: der Gedanke, Urteile über die Zeit aufzusummieren (CUSUM) und
  erst bei anhaltendem Befund zu handeln (Bedingung 3). Nicht übernommen: Die semantische Wiederholung geht der
  wörtlichen voraus; ihre Vorläufer zu erkennen bräuchte Signale aus dem Modell, die das Gateway nicht hat.
* Xie et al., „Word Salad Chopper“, <https://arxiv.org/abs/2511.00536>. Ausblick: Die Erkennung dort arbeitet auf
  den Hidden States mit einem linearen Klassifikator und schneidet mit anschließendem Neuansatz. Für uns folgt
  daraus, dass wörtliche Regeln umschriebene Schleifen verpassen und dass der bessere Detektor in der Engine sitzt.
* Bui, „Building Effective AI Coding Agents for the Terminal“, <https://arxiv.org/pdf/2603.05344>. Übernommen: der
  Doom-Loop-Fingerabdruck aus Toolname und Argumenten, Erkennung ab 3 Vorkommen im Fenster der letzten 20 Aufrufe,
  und die Begründung, dass ein echter Halt robuster ist als ein eingeschobener Hinweis (deshalb nimmt der
  abschließende Zug dem Modell die Werkzeuge und verlässt sich nicht auf den Hinweis). Ergänzt: der Hash des
  Ergebnisses, damit Polling nicht trifft.
* Roitman, „The Hitchhiker's Guide to Agentic AI“, <https://arxiv.org/pdf/2606.24937>. Übernommen:
  Stuck-Erkennung über Zustandsänderung (kein Fortschritt über k Schritte), Action-Hash in einem Fenster W,
  Oszillation zwischen Zuständen (Regel `tool_cycle`). Ausdrücklich nicht übernommen: harte Obergrenzen für Schritte,
  Token oder Zeit, die der Text ebenfalls nennt.
* Pydantic AI, „Detect Loops“, <https://pydantic.dev/docs/ai/harness/detect-loops/index.md>. Übernommen: die vier
  Muster (identische Calls, identische Ergebnisse, A-B-A-B, wiederholter Text), die Schwelle 3 für identische
  Ergebnisse und für Zyklen und die Vorsicht bei Blöcken aus wenigen verschiedenen Zeichen. Dort ist die
  Standardaktion ein Hinweis an das Modell; bei uns kommt der Hinweis zusammen mit dem Entzug der Werkzeuge.
* JetBrains, „AI Agent Loops“, <https://www.jetbrains.com/pages/ai-agents/architecture/ai-agent-loops/>.
  Übernommen: Polling ist legitim, eine Wiederholung ist erst mit fehlendem Fortschrittssignal eine Schleife, und
  „derselbe Hash öfter als zweimal“ als Signal. Nicht übernommen: die dort empfohlenen Schritt- und Zeitobergrenzen.
