# Pseudonymisierer (AP-15)

Stand: AP-15. Der Bericht gehört zu `DESIGN.md` Abschnitt (f) und zum Test T6 in Abschnitt (h). Er sagt, was
gebaut ist, wie es sich einhängt, was gemessen wurde und **was nicht erreicht ist**. Alles läuft gegen die
Cloud-Attrappe (`tests/stubs/cloud_stub.py`); im Testlauf gibt es keinen Cloud-Schlüssel und keine
Verbindung nach außen.

## Umfang

AP-15 ist der Teil „Erkennen, Ersetzen, Restprüfung, Rückübersetzen“ (Schritte 3, 5, 6 und 8 aus (f)). Die
Entscheidungen davor gehören anderen Paketen: Berechtigung und Sperren liefert `process_request` (AP-04), die
Tragfähigkeitsprüfung, `allow-public` und die Fingerabdruck-Sperre baut AP-16. Die Stufe bekommt nur Anfragen,
denen eine Eskalation bereits gewährt wurde (`Resolution.escalation`), und kennt nur einen Modus: **alles
ersetzen**. `allow-public` lässt hier nie ein Original durch.

## Einhängung

* `gateway/transport/proxy.py`, `_prepare_chat`: Hat `process_request` eine Eskalation gewährt, geht der Body
  durch `gw.pseudo.prepare(...)`. Gelingt das nicht, antwortet das Gateway selbst und **sendet nichts**:
  503 `pseudonymiser_unavailable` (kein Dienst konfiguriert), 503 `pii_unavailable` (Erkennung nicht
  erreichbar), 422 `escalation_unmaskable_content` (Bilder, Audio, Dateien), 422
  `escalation_masking_incomplete` (Rest nach den Runden; die Meldung nennt Typen und Zahlen, nie Inhalte).
* Der Client-Token (`Authorization`) wird bei einer Eskalation **nicht** nach oben weitergereicht. Er gilt
  dem Gateway. Den Dienstschlüssel für LiteLLM setzt AP-16/AP-17.
* Antwortseite: SSE-Ereignisse laufen durch `ChatStreamUnmasker`, JSON-Antworten durch
  `unmask_completion`. Antwort-Header unverändert nach (d): `X-Gateway-Applied` nennt `escalate=<Modell>`,
  `X-Gateway-Model` das Cloud-Modell.
* Erweiterungsfeld `gateway` (neben `usage`): `"pseudonym": {"masked": {"PERSON": 2, …}, "unmasked": 5,
  "ambiguous": 1}`. Zahlen je Typ, keine Inhalte. Mehrdeutige Ersatzwerte bleiben im Text stehen und
  stehen hier als `ambiguous`.
* Log (JSONL, ohne Inhalte): `pseudo_mask` (Ersetzungen und neue Entitäten je Typ, Runden, Zeit),
  `pseudo_unmask`, `pseudo_rejected`. Das ist die Grundlage des Prüfeintrags, den AP-16 vervollständigt.

Einstellungen (nur lokal, unbekannte `GATEWAY_*`-Variablen bleiben Startfehler):

| Variable | Bedeutung |
|---|---|
| `GATEWAY_PII_URL` | Adresse des Erkennungsdienstes (`pii/service.py`). Nur lokale Ziele. Ohne sie wird jede gewährte Eskalation mit 503 abgelehnt. |
| `GATEWAY_STATE_KEY_FILE` | Hauptschlüssel des State-Stores (AP-11, 0600). Ohne ihn (oder bei einem Fehler) lebt die Tabelle nur für eine Anfrage im Speicher. |

## Was die Stufe tut

1. **Textstellen.** Jede Zeichenkette, die das Gateway verlässt, ist eine Einheit: Nachrichteninhalte (auch
   `text`-Teile), Teilnehmernamen, Reasoning und Ablehnungstexte früherer Assistenten-Turns, Tool-Aufruf-
   Argumente der Historie (als JSON gelesen, nur die Textwerte sind Einheiten) sowie `description` und
   `title` in Tool- und Antwortschemata. `user` und `metadata` werden entfernt. Das Feld `model` wird auf das
   Cloud-Ziel gesetzt.
2. **Erkennen** über den lokalen Dienst, nebenläufig, mit einem Zwischenspeicher je Text (nur Hash und
   Offsets). Die ganze Historie wird bei jedem Aufruf neu maskiert.
3. **Tabelle** (`mapping.py`): eine Entität je (Typ, normalisiertes Original). Schreibvarianten (Groß-
   schreibung, Leerzeichen, Endungen wie „Schneiders“, „Schneider, Maria“) werden als Varianten mit
   abgeleiteter Ersatzform gespeichert; so kommt jede Erwähnung zeichengleich zurück. Ein einzelnes Namens-
   wort gehört nur dann zu einer Entität, wenn genau eine es trägt; sonst ist es eine eigene Entität.
4. **Sweep.** Alle bekannten Originalformen (auch einzelne Namenswörter von Personen) werden überall ersetzt,
   auch wo die Erkennung geschwiegen hat.
5. **Restprüfung.** Die Erkennung läuft noch einmal über den maskierten Text. Was außerhalb der eingesetzten
   Ersatzwerte gefunden wird, wird in einer weiteren Runde ersetzt (höchstens 3 Runden); bleibt ein Rest,
   gibt es 422. Fällt die Erkennung aus, gibt es 503.
6. **Ersatzwerte** (`surrogates.py`): Namen aus kuratierten Listen, formaterhaltend bei Kennungen. IBAN
   immer mit ungültiger Prüfziffer, E-Mail immer unter `example.org|net|com`, Telefonnummern auch als
   gesprochene Ziffernfolge. **Kollisionsprüfung:** Ein Ersatzwert kommt nicht im Originaltext vor (weder als
   Ganzes noch als Wort, noch als Teil eines Wortes der Originale), ist in der Sitzung eindeutig, und seine
   Namenswörter sind es, solange die Listen reichen; danach werden Namen erfunden, die Schleife endet immer.
   Ein gespeicherter Ersatzwert, der in den Text der aktuellen Anfrage fällt, wird für diese Anfrage ersetzt.
7. **Rückübersetzung** (`unmask.py`): ein Muster über alle Ersatzformen, längste zuerst, ganze Wörter. Gilt
   für Text, Reasoning, Antwort-Bodies, Stream und Tool-Argumente (vollständig gesammelt, dann Wert für Wert im
   JSON übersetzt; nur bei einer Änderung wird neu serialisiert). **Mehrdeutig** (zwei Entitäten oder zwei
   Originale für dieselbe Form): wird nie übersetzt, bleibt stehen und wird gezählt.

## Gemessen

| Prüfung (T6) | Ergebnis |
|---|---|
| Rundreise, 500 Korpustexte, echter Erkennungsdienst im Prozess | 500 von 500 zeichengleich |
| Rundreise und Stream über die Cloud-Attrappe, 45 Korpustexte, Gold-Erkennung | 45 von 45 gleich, kein annotiertes Original im Empfangenen |
| Kein Gold-Original im Maskierten, 500 Texte, Gold-Erkennung | 0 Treffer |
| Stream-Zerteilung | Text identisch zur Nicht-Stream-Fassung bei Blockgrößen 1 bis 13, 40 und 1000, an jeder Schnittstelle einzeln und in 200 Zufallstexten; Chat-Chunks, Reasoning, Tool-Argumente |
| Flektierte Ersatznamen, 200 konstruierte Antworten | mindestens 95 % richtig, 0 mit falscher Person (Test erzwingt beides) |
| Konsistenz über 20 Turns | ein Ersatzpaar in allen 20 Turns |
| Nach State-Verlust | Antwort korrekt, nur die Ersatznamen wechseln |
| Kollisionsprüfung | keine Wiederholung, kein Treffer im Originaltext, endet auch bei 700 Personen je Sitzung |
| Nichts verlässt das Gateway unmaskiert | Test für: kein Dienst, Dienst weg, Bild im Inhalt, Rest nach den Runden |

Größenordnung: 500 Texte maskiert in 2,4 s (in-process, regelbasierte Erkennung, ohne Netz).

## Was nicht erreicht ist

* **Die Erkennung begrenzt den Schutz.** Mit dem echten Erkennungsdienst ohne neuronales Modell bleiben im
  Korpus 9,5 % der annotierten Personen und 23,8 % der Orte im maskierten Text stehen (alle strukturierten
  Typen und Organisationen: 0). Das ist die Recall-Grenze aus AP-14, nicht die der Ersetzung; die Rest-
  prüfung kann nur finden, was die Erkennung kennt. Das T6-Kriterium „kein Gold-Original im Empfangenen“ ist
  deshalb nur mit der Gold-Erkennung nachgewiesen. Eine echte Cloud-Eskalation bleibt hinter J-2/J-3 und
  hinter einem besseren Namenserkenner geschlossen.
* Die Tragfähigkeit (Schritt 4) und `allow-public` sind AP-16 und gebaut (`docs/eskalationswaechter.md`); `prepare` bekam dafür `keep` und `survey`.
* Bilder, Audio und Dateien in einer Eskalation werden abgelehnt, weil sich darin nichts erkennen lässt.
* Zeichenkombinationen, die sich nicht aus Schreibweise, Leerzeichen und Endung ableiten lassen (etwa
  gemischte Großschreibung „aB“), kommen als Ersatzform der Grundform zurück; die Rückgabe ist dann
  zeichengleich bis auf diese Schreibweise.
* Das Zurückhaltefenster im Stream beträgt höchstens die längste Ersatzform plus die längste Endung plus ein
  Zeichen (Entwurf: die längste Ersatzform). Ohne die Endung ließe sich ein Genitiv nicht sicher übersetzen.

## Dateien

`gateway/stages/pseudo/{mapping,surrogates,mask,unmask}.py` und das gemeinsame `words.py`;
Tests `tests/test_pseudo_{surrogates,mapping,mask,unmask,wiring}.py` mit `tests/pseudo_support.py`.
