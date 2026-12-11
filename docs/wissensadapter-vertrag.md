# Wissensadapter-Vertrag (Version 1)

Stand: AP-07. Der Vertrag gilt zwischen dem Gateway (Komponente K4, Injektion, und K7,
Eskalationswächter) und dem Wissensadapter (K9). Er legt fest, was der Gateway fragen darf und
was der Adapter liefern muss. Grundlage sind DESIGN.md (b), (c) „Quellenklassen“ und (f)
„restricted-Sperre und confidential-Sperre“ (früher „Mandatssperre“).

Der Gateway-Client ist `gateway/stages/inject/retrieve.py`. Gegen die Attrappe
`tests/stubs/knowledge_stub.py` ist der Vertrag in `tests/test_retrieve.py` geprüft.

## 1. Grundsätze

1. **Der Gateway kennt genau ein Ziel**: die konfigurierte lokale Adresse des Wissensadapters.
   Der Client akzeptiert nur Loopback, private Adressen (RFC 1918, ULA), Namen unter `.svc`,
   `.svc.cluster.local`, `.cluster.local`, `.local`, `.internal`, `localhost` und Namen ohne
   Punkt (Kubernetes-Kurzname). Jede andere Adresse ist ein Startfehler. Weiterleitungen
   (`3xx`) werden nicht verfolgt, sondern als Fehler gemeldet. Die Ports 18000, 18102 und 18104
   (Eval-Proxys) sind als Ziel gesperrt.
2. **Der Gateway kennt keinen Abrufdienst.** Der Abrufdienst für `extern-gecacht` (Abschnitt 7)
   wird nur vom Wissensadapter aufgerufen. Seine Adresse steht nirgends im Gateway.
3. **Die Rechte entscheidet die Policy, nicht der Adapter.** Der Gateway rechnet die erlaubten
   Quellenklassen aus der Client-Policy aus (`ClientPolicy.inject.sources`, begrenzt durch
   `external_fetch_permitted()`) und schickt sie mit. Der Adapter liefert nie mehr, der Client
   filtert zusätzlich, was entgegen dem Vertrag zurückkommt. Beides gilt unabhängig voneinander.
4. **Im Zweifel blocken.** Ist die Antwort des Adapters unlesbar, unvollständig oder ein
   Fingerabdruck-Treffer „unbekannt“, gilt das Ergebnis als „nicht erlaubt“, nie als „sauber“.
5. **Kein Zeitlimit auf der Datenstrecke.** Der Client setzt nur ein Zeitlimit für den
   Verbindungsaufbau und TCP-Keepalive (Erkennung toter Verbindungen). Ein Lese-Zeitlimit gibt
   es nicht (DESIGN.md (b), Streaming-Regel 1). Der Adapter muss deshalb selbst antworten oder
   die Verbindung schließen.
6. **Keine Inhalte im Log.** Weder der Client noch die Attrappe protokollieren Suchtexte oder
   Passagen. Gelogt werden Chunk-IDs, Quellen-IDs, Klassen, Zählwerte und Fehlerklassen.

## 2. Allgemeines

* Transport: HTTP/1.1, Anfragen und Antworten sind JSON (UTF-8, `Content-Type: application/json`).
* Jede Antwort trägt `X-Knowledge-Contract: 1`. Fehlt der Header oder weicht der Wert ab, behandelt
  der Client die Antwort als Vertragsverletzung (Fehler, nie ein Teilergebnis).
* `X-Request-Id` aus der Anfrage wird vom Client mitgeschickt und vom Adapter in sein Log
  übernommen (ohne Inhalte).
* Fehlerkörper: `{"error": {"code": "<code>", "message": "<Text ohne Nutzerdaten>"}}`.
  Codes: `bad_request` (400), `forbidden_class` (403), `unavailable` (503), `internal` (500).
* Unbekannte Felder in Anfragen lehnt der Adapter mit `bad_request` ab. Unbekannte Felder in
  Antworten ignoriert der Client (Vorwärtskompatibilität), fehlende Pflichtfelder sind ein Fehler.

## 3. Quellenklassen und Herkunftsmarken

| Klasse | Herkunftsmarke (Präfix) | Wirkung im Gateway |
|---|---|---|
| `lokal-offen` | `offen:` | frei verwendbar, wenn die Policy die Klasse nennt |
| `lokal-lizenziert` | `lizenziert:` | setzt den Sitzungs-Taint `restricted`; nur bei Policy mit dieser Klasse |
| `extern-gecacht` | `extern:` | nur bei `external_fetch` und ohne Taint; nie bei Sensitivität `confidential` oder `restricted` |

Die Herkunftsmarke hat die Form `<Präfix><Quelle>[@<Stand>]`, zum Beispiel
`offen:wikipedia-de@2023-11-01`, `lizenziert:fachdatenbank`, `extern:neuris`.

**Widerspruch zwischen Klasse und Marke:** Der Client nimmt die strengere Lesart. Trägt ein
Chunk die Klasse `lokal-offen`, aber die Marke `lizenziert:…`, gilt er als `lokal-lizenziert`
(und wird verworfen, wenn die Policy diese Klasse nicht erlaubt). Entsprechend bei `extern:`.
Eine Marke mit unbekanntem Präfix macht den Chunk unbrauchbar (verworfen, als Verletzung gezählt).

**Sitzungs-Taint durch Injektion:** Liefert eine Antwort mindestens einen Chunk der (effektiven)
Klasse `lokal-lizenziert`, meldet der Client `taints = ("restricted",)` zurück. Der Aufrufer
(Injektionsstufe, AP-10) muss den Taint im Sitzungs-State festhalten. Der Taint ist dauerhaft.

## 4. `POST /search`

Anfrage:

| Feld | Typ | Pflicht | Bedeutung |
|---|---|---|---|
| `query` | String, 1 bis 8 000 Zeichen | ja | Suchtext (kein Gesprächsverlauf) |
| `k` | Ganzzahl 1 bis 50 | ja | gewünschte Zahl der Treffer, gesamt |
| `classes` | Liste von Klassen, nicht leer | ja | erlaubte Quellenklassen; der Adapter liefert nur diese |
| `sources` | Liste von Quellen-IDs | nein | schränkt auf diese Quellen ein (aus `GET /sources`) |
| `allow_external` | Bool | ja | `true` nur, wenn `extern-gecacht` in `classes` steht und die Policy Abrufe erlaubt |
| `taint` | Liste von Strings (`restricted`, `mandat`) | ja | Taint der Sitzung; nicht leer heißt: kein Abruf, kein Weg nach außen |
| `sensitivity` | `public`, `intern`, `mandat`, `restricted` | ja | wirksame Sensitivität dieser Anfrage (`mandat` ist auf dem Draht der Name der Klasse `confidential`, siehe unten) |
| `with_vectors` | Bool | nein (Standard `false`) | Chunk-Vektoren mitliefern (für die Redundanzprüfung R2) |

**Name der Klasse `confidential` auf dem Draht.** Das Gateway nennt die Klasse seit Version 0.1.2 `confidential` (vorher
`mandat`). Vertrag 1 bleibt beim Wert `mandat`: Ein Adapter nach Vertrag 1 kennt nur ihn und antwortet auf einen unbekannten
Wert mit `400`, die Injektion fiele dann still aus. Das Gateway sendet für `confidential` deshalb weiter `mandat`
(`CONTRACT_SENSITIVITY` in `retrieve.py`). Ein Adapter sollte `confidential` zusätzlich als gleichwertigen Namen von
`mandat` annehmen; der Wechsel des Drahtwerts kommt erst mit einer neuen Vertragsversion, gemeinsam für Gateway und Adapter.
Die Regeln unten gelten für beide Namen gleich. Der Adapter liefert selbst keine Sensitivitätswerte an das Gateway zurück
(weder in `/search` noch in `/taint/check`); einen eingehenden Wert gibt es auf dieser Strecke nicht.

Regeln für den Adapter:

* Chunks anderer Klassen als in `classes` werden nie geliefert.
* `extern-gecacht` wird nur bedient, wenn `allow_external` wahr ist, `taint` leer ist und die
  Sensitivität nicht `mandat` oder `restricted` ist. Verletzt die Anfrage das (zum Beispiel
  `allow_external: true` zusammen mit `taint: ["restricted"]`), antwortet der Adapter `403`
  `forbidden_class`. Er ruft in diesem Fall den Abrufdienst nie auf.
* Bei Cache-Treffern in `extern-gecacht` ist kein Abruf nötig; auch dann gelten die Regeln oben.
* Eine leere Quelle (zum Beispiel der leere Domänenindex) ist **kein Fehler**: sie liefert keine
  Treffer und taucht in `diagnostics.sources_empty` auf.
* Eine nicht erreichbare Quelle ist ebenfalls kein Fehler der ganzen Anfrage: Sie erscheint in
  `diagnostics.sources_unavailable`, die übrigen Quellen antworten weiter.

Antwort (`200`):

```json
{
  "contract": 1,
  "hits": [
    {
      "chunk_id": "gesetze-lokal:bgb-823#0",
      "source": "gesetze-lokal",
      "class": "lokal-offen",
      "provenance": "offen:gesetze-lokal@2026-11",
      "as_of": "2026-11",
      "title": "BGB § 823",
      "text": "…",
      "vector_model": "embeddinggemma-300m",
      "vector": null,
      "score": 12.7
    }
  ],
  "diagnostics": {
    "sources_queried": ["gesetze-lokal", "wiki-lokal"],
    "sources_empty": [],
    "sources_unavailable": [],
    "external": "not-requested",
    "took_ms": 14
  }
}
```

Felder eines Treffers:

| Feld | Typ | Bedeutung |
|---|---|---|
| `chunk_id` | String | stabil und eindeutig über Quellen hinweg: `<quelle>:<dokument>#<nr>`; Grundlage für R0 (Ledger) |
| `source` | String | Quellen-ID wie in `GET /sources` |
| `class` | Klasse | siehe Abschnitt 3 |
| `provenance` | String | Herkunftsmarke, Pflicht für jeden Chunk |
| `as_of` | String oder `null` | Stand der Quelle: `JJJJ`, `JJJJ-MM` oder `JJJJ-MM-TT`; `null` heißt unbekannt |
| `title` | String | Titel des Dokuments |
| `text` | String | Passagentext |
| `vector_model` | String oder `null` | Modell und Version, mit dem der Chunk-Vektor im Index gerechnet wurde |
| `vector` | Liste von Zahlen oder `null` | nur bei `with_vectors: true` und wenn der Index einen Vektor hat |
| `score` | Zahl | Rangwert; nur innerhalb einer Antwort vergleichbar, absteigend sortiert |

`diagnostics.external` ist einer von `not-requested`, `refused-taint`, `refused-class`,
`cache-hit`, `fetched`. Die Diagnose enthält nie Suchtext.

**Vektoren sind modellgebunden.** Ein Vektor ist nur mit Vektoren desselben `vector_model`
vergleichbar. Verschiedene Korpora haben verschiedene Modelle (Bestand: EmbeddingGemma-300m mit
768 Dimensionen im Grokipedia-Index, `qwen3-embed-8b` mit 4 096 im Freecontent-Index). Die
Redundanzprüfung (AP-09) rechnet nur dann mit dem Chunk-Vektor, wenn `vector_model` zum
Einbettungsdienst des Gateways passt (`Chunk.vector_compatible(modell)`), sonst fällt sie auf R1
zurück.

## 5. `POST /taint/check`

Prüft ausgehenden Text gegen den Fingerabdruck-Index des lizenzierten Bestands (DESIGN.md (f),
Riegel „Fingerabdruck“).

Anfrage: `{"text": "<Text>", "stage": "original" | "masked"}`. `stage` unterscheidet die Prüfung
vor und nach der Pseudonymisierung (beide sind vorgeschrieben); der Adapter nutzt es nur für sein
Log.

Antwort (`200`):

```json
{
  "contract": 1,
  "verdict": "clean",
  "overlap": 0.0,
  "threshold": 0.15,
  "shingle_words": 8,
  "matched_sources": [],
  "index_version": "2026-12-10T00:00Z"
}
```

* `verdict`: `clean` (unter der Schwelle), `hit` (Schwelle erreicht oder überschritten) oder
  `unknown` (der Adapter kann nicht entscheiden, zum Beispiel Index nicht geladen).
* `overlap`: Anteil der Wort-Schindeln des Textes, die im Index vorkommen (0 bis 1).
* `matched_sources`: Quellen-IDs der Treffer, **nie Textstellen**.
* **Der Client macht aus jedem Fehler `unknown`**: Verbindungsfehler, Timeout der Gegenseite,
  HTTP-Fehler, kaputtes JSON, fehlender Vertragsheader, unbekannter `verdict`-Wert. Der Aufrufer
  (K7) lehnt bei `hit` und bei `unknown` ab. Nur `clean` lässt den Text passieren.

Der Eskalationswächter (AP-16, `docs/eskalationswaechter.md`) ruft den Endpunkt vor und nach dem Maskieren auf und teilt lange Texte in überlappende
Fenster zu 200 Wörtern (Schritt 100); mindestens ein Aufruf je Prüfung. Ein Adapter muss mit mehreren gleichzeitigen Aufrufen je Eskalation rechnen
(höchstens vier).

## 6. `GET /sources`

Antwort (`200`):

```json
{
  "contract": 1,
  "sources": [
    {
      "id": "gesetze-lokal",
      "name": "Bundes- und Landesrecht (lokal)",
      "class": "lokal-offen",
      "provenance": "offen:gesetze-lokal",
      "as_of": "2026-11",
      "chunks": 123456,
      "vector_model": "embeddinggemma-300m",
      "vector_dim": 768,
      "index": "fts5+binary-vectors",
      "licence": "gemeinfrei",
      "status": "ok"
    }
  ]
}
```

`status` ist `ok`, `empty` (Index vorhanden, aber ohne Inhalt, zum Beispiel der Domänenindex),
`unavailable` oder `quarantine` (Teile warten auf eine Prüfung und werden nicht ausgeliefert).
`chunks` zählt nur, was ausgeliefert werden darf. `vector_model` und `vector_dim` sind `null`,
wenn der Index keine Vektoren führt.

Der Gateway nutzt `GET /sources` für `/_gw/status` und für die Vorab-Prüfung, ob die in der Policy
verlangten Quellenklassen überhaupt bedient werden können.

## 6a. `GET /titles` (Titelexport, AP-10)

Die Konzept-Extraktion (AP-08, DESIGN.md (c) „Konzepte und Neuheit“) braucht die Titel und Aliase der lokalen
Korpora, um Wortgruppen eines Prompts wiederzuerkennen. Der Gateway holt sie beim Start und danach in
einstellbaren Abständen (`GATEWAY_TITLES_REFRESH_S`, Standard stündlich, 0 = nur einmal) und hält sie im Speicher
(`MemoryTitleIndex`). Der Endpunkt ist eine Ergänzung der Version 1 (neue Endpunkte erhöhen die Version nicht); ein
Adapter ohne ihn antwortet `404`, der Gateway läuft dann nur mit den Mustern (Normzitate, Aktenzeichen, ECLI,
Gesetzesabkürzungen) weiter und versucht den Export nach einer Minute erneut.

Anfrage: `GET /titles?classes=<Klasse>[,<Klasse>]&limit=<1..10000>[&cursor=<Marke>]`.

* `classes`: nur `lokal-offen` und `lokal-lizenziert`. Für `extern-gecacht` gibt es keinen Export (was im Cache
  liegt, ist kein Korpus); der Gateway fragt nie danach, der Adapter antwortet mit `403` `forbidden_class`.
  `lokal-lizenziert` fragt der Gateway nur, wenn eine Client-Policy die Klasse nennt und die Injektion einschalten
  kann.
* `cursor`: die Marke aus `next` der vorigen Seite; ohne sie beginnt der Export.

Antwort (`200`):

```json
{
  "contract": 1,
  "entries": [
    {"title": "BGB § 823", "source": "gesetze-lokal", "class": "lokal-offen", "aliases": ["§ 823 BGB"]}
  ],
  "next": "cursor-2",
  "index_version": "2026-11"
}
```

| Feld | Typ | Bedeutung |
|---|---|---|
| `entries[].title` | String | Titel des Dokuments (wie in `/search` unter `title`) |
| `entries[].source` | String | Quellen-ID wie in `GET /sources` |
| `entries[].class` | Klasse | nur eine der angefragten Klassen |
| `entries[].aliases` | Liste von Strings, optional | Schreibweisen und Kurzformen; höchstens 64 werden übernommen |
| `next` | String oder `null` | Marke der nächsten Seite; `null` heißt: Ende des Exports |
| `index_version` | String, optional | Stand des Titelindex (nur für Log und Status) |

Regeln für den Client: Ein Eintrag einer nicht angefragten Klasse oder ohne Titel oder Quelle wird verworfen und
gezählt. Ein Export, der nicht bis `next: null` reicht (Fehler, Vertragsheader fehlt, wiederholte Marke), ersetzt
einen vorhandenen Index **nicht**: ein halber Index würde das Bild des Korpus davon abhängig machen, wo der Abbruch
war. Der Export ist nach oben begrenzt (20 Millionen Einträge), damit ein Adapter ohne Ende nicht den Speicher füllt.

## 7. Abrufdienst für `extern-gecacht` (nur Schnittstelle, kein Gateway-Code)

Der Abrufdienst (`tools/fetcher/`, später) ist ein eigenes kleines Programm mit eigenem Ausgang
und **Pflicht-Cache**. Er ist der einzige Ort, der Internetverkehr für Wissensquellen erzeugt.

* **Einziger Aufrufer ist der Wissensadapter.** Eingang nur von diesem (NetworkPolicy). Der Gateway
  hat keinen Weg dorthin.
* Der Adapter ruft ihn nur auf, wenn `allow_external` wahr, `taint` leer und die Sensitivität
  nicht `mandat`/`restricted` ist, und reicht diese drei Angaben mit.
* **Der Abrufdienst prüft selbst noch einmal** und lehnt mit `403` ab, sobald `taint` nicht leer
  ist oder die Sensitivität `mandat`/`restricted` lautet (zweiter, unabhängiger Riegel). Fehlt eine der
  Angaben, gilt das als Taint.
* **Pflicht-Cache:** Jede Antwort wird dauerhaft gespeichert, bevor sie ausgeliefert wird. Ein
  Treffer im Cache führt nie zu einem erneuten Abruf. Der Cache enthält nur Antworttexte der
  Quelle, keine Suchtexte (Suchanfragen werden nicht gespeichert und nicht geloggt).
* Nur Quellen auf einer Allow-List, abgefragt seriell und gedrosselt; kein Sammelabruf.
* Aus dem Cache entstandene Chunks tragen die Klasse `extern-gecacht` und die Marke `extern:<quelle>`.

## 8. Fehlerverhalten des Gateway-Clients

| Lage | Verhalten |
|---|---|
| Adapter nicht erreichbar, Verbindungsabbruch, HTTP-Fehler, kaputte Antwort bei `/search` | `KnowledgeUnavailable`; die Injektionsstufe lässt die Injektion für diese Anfrage aus. Die Anfrage selbst läuft weiter. |
| dasselbe bei `/taint/check` | Ergebnis `unknown` (führt zur Ablehnung in K7) |
| Treffer mit nicht erlaubter Klasse | verworfen, in `SearchResult.violations` gezählt (Log-Zeile ohne Inhalt) |
| Treffer ohne Pflichtfelder oder mit unlesbarer Marke | verworfen, gezählt |
| `3xx` | Fehler, nicht verfolgt |
| Vertragsheader fehlt oder falsch | Fehler |

## 9. Versionierung

`X-Knowledge-Contract` und das Feld `contract` tragen die Vertragsversion (hier `1`). Neue
optionale Felder erhöhen die Version nicht. Neue Pflichtfelder oder geänderte Bedeutungen erhöhen sie;
Gateway und Adapter werden dann gemeinsam umgestellt.

## 10. Offene Punkte

* Der Titelindex (Abschnitt 6a) liegt im Speicher des Gateways. Wie groß die Titellisten der echten Korpora sind
  (Wikipedia de/en: Millionen Artikel), ist nicht gemessen. Reicht der Speicher nicht, ist die Alternative eine
  FTS5-Abfrage je Anfrage im Adapter (2 bis 10 Millisekunden laut DESIGN.md (c)) statt des Exports.
* Für Schlüsselphrasen (Extraktor 3) bräuchte der Gateway eine IDF-Tabelle der Korpora (Dokumenthäufigkeiten je
  Wortstamm). Der Vertrag hat dafür keinen Endpunkt; ohne sie gibt es nur Muster und Titel.
* Die Adresse des Adapters ist verdrahtet (`GATEWAY_KNOWLEDGE_URL`, AP-10); ohne sie läuft nur das Arbeitsprotokoll.
* Der Adapter selbst (Endpunkte, Fingerabdruck-Index) ist nicht Teil von AP-07. Der vorhandene eigene
  Adapter bietet Suche (BM25, dicht, Reranker), aber noch weder Klassen, Herkunftsmarken noch `/taint/check`.
* Ein Zeitlimit für die Suche gibt es nicht. Ob die Injektionsstufe bei einem hängenden Adapter
  eine eigene Frist braucht (und wie sie sich mit der Regel „keine Lese-Timeouts“ verträgt), ist
  eine Entscheidung für den Nutzer.
