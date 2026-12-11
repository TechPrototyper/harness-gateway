# LLM-Harness-Gateway: Architektur

Architekturentwurf des Gateways (Stand Dezember 2026). Das Dokument beschreibt die Zielarchitektur und den Testplan;
was davon gebaut ist, steht in `README.md` und in den Berichten unter `docs/`. Es ist ein privates Projekt auf eigener
Hardware. Umgebungsspezifische Teile des ursprünglichen Entwurfs (Bestandsaufnahme der eigenen Umgebung, Update-Pfad
der eigenen LiteLLM-Installation, Arbeitspakete im Einzelnen) sind in dieser öffentlichen Fassung gekürzt.

Markierungen im Text: **[B]** belegt aus Dateien oder Messungen, **[R]** aus Web-Recherche (Dokumentation, Stand Dezember 2026), **[E]** Einschätzung, **[V]** vor der Umsetzung zu verifizieren.

Modellnamen wie `gpu-b`, `gpu-a` und `abl-model` sind Rollen- bzw. Modellnamen der eigenen LiteLLM-Konfiguration
(ein großes lokales Hauptmodell, ein schnelleres lokales Modell mit langem Kontext und eine abliterierte Variante). Sie
stehen hier als Beispiele und sind in der Konfiguration austauschbar.

---

## 0. Kurzfassung

1. **Ein eigener, schlanker Gateway-Dienst steht vor LiteLLM.** Er trägt die gesamte Harness-Logik: Transporthärtung, Tool- und JSON-Wächter, Wissensinjektion, Modellrouting, Pseudonymisierung mit Cloud-Eskalation. LiteLLM bleibt dahinter, DB-los, als Modellkatalog, Provider-Adapter und Rollenrouter (Rollenrouter).
2. **LiteLLM bekommt keine neue Fachlogik.** Die vorhandenen Callbacks bleiben. Das LiteLLM-Update wird dadurch zu einer Verkehrsumschaltung zwischen zwei LiteLLM-Deployments, die das Gateway steuert, statt zu einem Rollout mit Klippe.
3. **Jede Stufe ist pro Aufruf abschaltbar** (Header `X-Gateway-*` oder Body-Feld `gateway`). Abschalten kann nur Verarbeitung wegnehmen, nie Rechte erweitern.
4. **Die Wissensinjektion wird sparsam:** nur am letzten Nutzer-Prompt, nur bei neuen Konzepten, nur aus lokalen Quellen, und nur wenn eine dreistufige Redundanzprüfung (Ledger, lexikalisch, Embedding) den Treffer nicht schon im Kontext findet. Das Gateway bekommt keinen Internet-Ausgang.
5. **Der Router ersetzt GPU-B nirgends pauschal.** Er weicht vom heutigen Rollenmodell nur dort ab, wo gepaarte Messungen Nichtunterlegenheit zeigen. Start im Schattenbetrieb.
6. **Cloud-Eskalation ist dreifach verriegelt:** Vertrauliche Clients können nie eskalieren, Inhalte lizenzierter Quellen mit Nutzungsbeschränkung werden über Herkunftsmarken und Fingerabdrücke hart geblockt (kein Parameter hebt das auf), und wo Pseudonymisierung die Aufgabe zerstören würde, wird standardmäßig abgelehnt.
7. **Die Lehren aus einem Transportvorfall (stiller Stillstand eines langen Stroms) sind Akzeptanzkriterien des Transportkerns:** TCP-Keepalive auf jedem Socket, kein Lese-Timeout, kein verschluckter Fehler, SSE-Fehlerereignis bei Abriss, Watchdog mit Alarm.

---

Vor dem Bau der letzten Stufen sind offene Entscheidungen zu treffen (Cloud-Ziel, Bereitstellung des abliterierten Modells, Umgang mit Rollenbudgets und Timeouts in LiteLLM, State-Speicher). Abschnitt (j) listet sie.

---

## 1. Ausgangslage (Kurzfassung)

* LiteLLM läuft als DB-loser Proxy mit einem Worker vor mehreren lokalen Engines und hat eigene Callbacks und einen
  Rollenrouter. Schwere oder blockierende Arbeit im Hook (NER, Retrieval, Hilfsmodell-Aufrufe) träfe dort den gesamten
  Verkehr. Ohne Datenbank gibt es keinen eingebauten Weg, einem Dienst Cloud-Modelle freizugeben; das Gateway braucht
  dafür einen statischen Dienstschlüssel (`docs/dienstschluessel.md`).
* Ein früherer Injektions-Proxy hängte bei **jeder** Chat-Anfrage ein Arbeitsprotokoll und Referenzpassagen an die
  System-Nachricht an, mit Live-Abrufen im Datenpfad und einem Hilfsmodell-Aufruf je Anfrage. Folgen: kein
  Präfix-Cache, Abfluss von Suchbegriffen, Latenz, keine Zuordnung zum Turn im Tool-Loop.
* Gepaarte Evals (GPQA Diamond, IFEval, HumanEval+, je Modell mit und ohne Injektion) zeigten: Pauschale Injektion
  ist nicht gerechtfertigt; der sichtbare Effekt auf IFEval spricht für das **Arbeitsprotokoll**, nicht für die
  Passagen. Protokoll und Wissen werden deshalb getrennte Stufen. Temperatur 0 ist nicht reproduzierbar, jeder
  Vergleich braucht einen Rauschboden. Die abliterierte Variante dominiert nur bei Verweigerungen und ist beim
  Code-Review klar schlechter; sie darf nie Richter oder Reviewer sein. Der Tool-Wächter kostet nichts, wenn nichts
  schiefgeht (Mehrturn-Test: 35 von 35 mit und ohne Wächter, ohne Retry).
* Viele Clients haben eigene Timeouts, `max_tokens` und eigene Reparaturlogik. Ein allgemeiner Agent mit Zugriff auf
  ein internes Dokumentenmanagement ist der kritische Fall für die Cloud-Eskalation; die Sperre hängt deshalb nicht nur
  an der Client-Klasse, sondern am Sitzungs-Taint.

---

## (a) Architekturentscheidung

### Entscheidung

**Ein eigener Gateway-Dienst (Arbeitsname `harness-gateway`) steht vor LiteLLM.** Clients sprechen das Gateway mit der unveränderten OpenAI-kompatiblen Schnittstelle an. Das Gateway spricht LiteLLM über den Cluster-Service an. LiteLLM bleibt DB-los und behält Rollenrouting, Wartungsflags, Metriken und die fünf Callbacks.

```
Clients (Agenten, Coding-Agent, Workflow-Engine, Dokumentenablage, Transkription, Messenger-Bot …)
        │  OpenAI-kompatibel, /v1/*
        ▼
┌──────────────────────── harness-gateway (neu) ────────────────────────┐
│ Transportkern: Keepalive · kein Lese-Timeout · SSE-Fehler · Watchdog   │
│ Policy/Opt-out → Router → Injektion → [Eskalationswächter+Pseudonym.]  │
│ Antwortseite: Tool-/JSON-Wächter → Rückübersetzung                     │
└───────┬───────────────────────────┬───────────────────┬───────────────┘
        │ /v1/* (Cluster-Service)   │ lokal             │ lokal
        ▼                           ▼                   ▼
   LiteLLM (DB-los)          Wissensadapter       Embedding / NER / State
   Rollenrouter              (lokale Korpora)
        │
        ├── Maschine 1: gpu-b     ├── Maschine 2: gpu-a (ggf. abl-model)
        └── Cloud-Modell (nur über den Dienstschlüssel des Gateways)
```

Technik: Python, asyncio, ASGI (Starlette mit uvicorn), ein ausgehender HTTP-Client mit eigener Socket-Konfiguration. Die Sprache folgt dem Bestand: Callbacks, Eval-Kit, Proxy und Tests sind Python, und der gehärtete Proxy lässt sich fast unverändert übernehmen.

### Begründung

1. **Routing und Eskalation müssen vor LiteLLM entscheiden.** Der Router wählt den Modellnamen, den LiteLLM ausführt. Die Eskalation ruft ein in LiteLLM deklariertes Cloud-Modell auf. Hinter LiteLLM wäre beides schon entschieden.
2. **Die Logik braucht Dinge, die ein LiteLLM-Hook schlecht kann.** Der Tool-Wächter muss bei Fehlern einen weiteren Modell-Turn auslösen und im Stream Tool-Call-Deltas zurückhalten. Die Injektion braucht Retrieval und Embeddings. Der Pseudonymisierer braucht NER und State. Im Ein-Worker-LiteLLM liefe das alles in der einen Event-Loop.
3. **Die Transportregeln aus dem Transportvorfall gehören in eigenen Code.** Socket-Optionen, Lese-Timeouts und das Fehlerformat im Stream sind in LiteLLM nicht als Konfiguration verfügbar **[V]**. Im eigenen Dienst sind sie testbare Akzeptanzkriterien.
4. **Entkopplung vom LiteLLM-Update.** Hook-Signaturen und Metadatenfelder haben sich zwischen LiteLLM-Versionen bewegt; `custom_auth_settings.mode: auto` kommt aus dem Enterprise-Paket; dynamische Guardrail-Parameter pro Anfrage sind laut Dokumentation eine Enterprise-Funktion **[R]**. Je weniger eigene Logik in LiteLLM steckt, desto kleiner die Update-Fläche.
5. **Kleinere Angriffsfläche an der empfindlichsten Stelle.** LiteLLM hatte 2026 mehrere schwere Advisories **[R]**. Die restricted-Sperre, Cloud-Schlüssel und Rückübersetzungstabelle sollen nicht im meistangegriffenen Prozess liegen.
6. **Stufenweise Einführung ohne Risiko für den Bestand.** Clients wechseln einzeln den Endpunkt. Wer nicht wechselt, läuft unverändert über LiteLLM. Erst am Ende zeigt der Eingang (Ingress und gegebenenfalls LoadBalancer) für `litellm.example.internal` auf das Gateway.

### Verworfene Alternativen

| Alternative | Warum verworfen |
|---|---|
| **A. Alles als LiteLLM-Callbacks oder Custom Guardrails** | Technisch für Injektion, Routing und Maskierung machbar: `async_pre_call_hook` darf `messages` und `model` ändern, `async_post_call_streaming_iterator_hook` sieht den Stream **[R]**. Dagegen sprechen die Gründe 2 bis 5. Der Retry-Loop des Tool-Wächters im Stream-Hook wäre der fragilste Teil des Systems. |
| **B. Gateway hinter LiteLLM** (als `api_base` der Backends) | LiteLLM hat das Backend dann schon gewählt. Routing und Cloud-Eskalation müssten wieder in LiteLLM hinein oder als Schleife zurück. Vorteil wäre nur, dass kein Client den Endpunkt wechselt; das löst die Umschaltung des Eingangs am Ende auch. |
| **C. Hybrid: dünner LiteLLM-Guardrail ruft einen Sidecar** | Bleibt als **Plan B**, falls ein Client nicht umgestellt werden kann. Schwerarbeit läge außerhalb, aber Retry-Loop, Stream-Zurückhaltung und Fehlerformat blieben in LiteLLM. Das Opt-out-Protokoll in (d) ist so benannt, dass es auch durch LiteLLM hindurch funktioniert. |
| **D. LiteLLM durch ein anderes Gateway ersetzen** (agentgateway, Bifrost, Portkey, Envoy AI Gateway, Kong) | Keines bringt die Fachlogik mit. agentgateway (Stand 09/2026) hat `promptGuard` mit Regex, Webhook und Stream-Unterstützung **[B]**; ein Webhook kann aber nur durchlassen, maskieren oder ablehnen. Tool-Retry, Injektion mit Ledger und zustandsbehaftete Rückübersetzung blieben eigener Code, jetzt als ext_proc oder Webhook neben einem dritten System. Dazu käme die Migration von fünf Callbacks, `custom_auth` und dem Rollenrouter. Neu bewerten, falls das LiteLLM-Update scheitert. |
| **E. Gateway spricht die Engines direkt an, LiteLLM nur noch für Cloud** | Das wäre der sauberste Datenpfad ohne fremde Timeouts. Es hieße aber, Rollenrouter, Flags, Fallbacks, Metrik-Labels und Callbacks jetzt neu zu bauen. Der Upstream-Adapter des Gateways wird so geschnitten, dass einzelne Routen später direkt gehen können (Ausbaustufe, nicht Phase 1). |
| **F. LiteLLMs eingebauter Presidio-Guardrail für die Pseudonymisierung** | Maskieren und Rückübersetzen (`output_parse_pii`) gibt es **[R]**. Die Tabelle lebt aber nur pro Anfrage im Speicher, für Streaming ist die Rückübersetzung mindestens auf einem Pfad als Fehler gemeldet **[R]**, und Tragfähigkeitsprüfung, restricted-Sperre und Client-Verriegelung fehlen. Presidio wird als Bibliothek im Gateway genutzt, nicht als LiteLLM-Guardrail. |

### Was bewusst nicht Teil des Gateways ist

- Embeddings, Reranking, Transkription, Agent-Modelle (`hermes-agent`, `oce-agent-*`): reine Durchleitung, nur Transportkern.
- Laden oder Entladen von GPU-Modellen: bleibt außerhalb, wie beim Rollenrouter in LiteLLM.
- Die vorhandenen LiteLLM-Callbacks: bleiben, wo sie sind. Ein Schleifenwächter in der Historie und der Tool-Wächter überschneiden sich nicht (Schleifen in der Historie gegen ungültige Einzelaufrufe).

---

## (b) Komponenten und Datenfluss

### Komponenten

| Nr. | Komponente | Aufgabe | Zustand |
|---|---|---|---|
| K1 | **Transportkern** | ASGI-Eingang, Upstream-Client, SSE lesen und schreiben, Keepalive, Request-ID, Statusregister, Drain | keiner |
| K2 | **Policy und Opt-out** | Client erkennen, Policy laden, Header und Body-Feld auswerten, Stufen ein- und ausschalten | Konfigurationsdatei |
| K3 | **Router** | Modellwahl aus harten Regeln, Dominanztabelle und Entscheidungsmodell | Sitzungs-Stickiness |
| K4 | **Injektion** | Konzepte, Neuheit, Retrieval, Redundanzprüfung, Einfügen, Ledger | Ledger je Sitzung |
| K5 | **Tool-Wächter** | Tool-Calls validieren, reparieren, Retry, zurückweisen | keiner |
| K6 | **JSON-Wächter** | `response_format` prüfen, reparieren, Retry | keiner |
| K7 | **Eskalationswächter** | Client-Verriegelung, restricted-Sperre, Tragfähigkeit, Ablehnung | Taint je Sitzung |
| K8 | **Pseudonymisierer** | PII erkennen, ersetzen, Tabelle führen, Antwort zurückübersetzen | Tabelle je Sitzung |
| K9 | **Wissensadapter** | einheitliche Suche über lokale Korpora, Quellenklassen, Herkunftsmarken, Fingerabdruck-Abfrage | eigene Indizes, außerhalb des Gateways |
| K10 | **State-Store** | SQLite (WAL), verschlüsselte Werte, Ablauf nach Leerlauf | ja |
| K11 | **Beobachtung** | JSONL-Log ohne Inhalte, Prometheus-Metriken, `/_gw/status`, Alarmregeln | keiner |

### Verarbeitungskette einer Anfrage

```
 1  Empfang            Request-ID (übernommen oder erzeugt), Zeitstempel t_recv, Body parsen
 2  Geltungsbereich    nur /v1/chat/completions mit LLM-Rolle → Kette; alles andere → Durchleitung
 3  Policy             Client-Policy + Opt-out → aktive Stufen; Feld `gateway` aus dem Body entfernen
 4  Eskalation?        nur wenn angefordert UND Client berechtigt → Schritte 4a–4d, sonst weiter bei 5
    4a restricted-/confidential-Sperre (hart)   4b PII erkennen   4c Tragfähigkeit   4d ersetzen + Restprüfung
 5  Router             (nicht bei Eskalation, nicht bei festem Modell) → Zielname für LiteLLM
 6  Protokoll          statischer Arbeitsprotokoll-Block je Modell-Policy (System-Nachricht, stabil)
 7  Injektion          nur wenn letzter Nutzer-Turn neu oder Ledger-Treffer → Block am letzten Nutzer-Turn
 8  Weiterleitung      an LiteLLM; Zeitstempel t_forward
 9  Antwort            Stream oder Body → Tool-Wächter / JSON-Wächter → (Eskalation: Rückübersetzung)
10  Abschluss          Annotation (Header, letzter Chunk), Log-Zeile `end` mit Grund, Metriken
```

Reihenfolgegründe: Der Router läuft vor der Injektion, weil die Injektions-Policy modellabhängig ist (Abschnitt 1). Die Eskalation umgeht Router und lokale Injektion, weil ihr Ziel feststeht und weil keine lokalen Korpusinhalte in einen Cloud-Prompt wandern sollen.

### Streaming

```
Client ◄─SSE── K1 Schreiber ◄── K8 Rückübersetzung ◄── K5/K6 Wächter ◄── K1 Leser ◄─SSE── LiteLLM ◄── Engine
                  │ Heartbeat                 │ Zurückhaltefenster     │ hält Tool-Call-Deltas zurück
```

Regeln:

1. **Kein Lese-Timeout, nirgends.** Der Upstream-Socket liest ohne Zeitgrenze. Begrenzt ist nur der Verbindungsaufbau (10 s); das begrenzt keine Generierung.
2. **TCP-Keepalive auf jedem Socket**, eingehend und ausgehend: `SO_KEEPALIVE`, Leerlauf 30 s, Intervall 10 s, 6 Proben. Eine tote oder einseitig blockierte Verbindung fällt nach etwa 90 s auf. Das ist Erkennung, kein Limit.
3. **Text-Deltas gehen sofort durch.** `content` und `reasoning_content` werden nicht gepuffert, solange kein JSON-Wächter aktiv ist.
4. **Tool-Call-Deltas werden zurückgehalten, bis der Aufruf vollständig ist** (`finish_reason: tool_calls`). Erst der geprüfte Aufruf geht an den Client. Clients akkumulieren Tool-Argumente ohnehin; verloren geht nur eine fortlaufende Anzeige halber Argumente.
5. **Retry im Stream:** Ist der Aufruf ungültig und nicht reparierbar, hängt das Gateway intern den fehlerhaften Assistenten-Turn und eine Tool-Fehlermeldung an und ruft das Modell erneut. Der neue Stream läuft im selben Client-Stream weiter. Bereits gesendeter Text bleibt stehen; der Client sieht einen zusammengezogenen Turn. Die `usage` wird über die Versuche summiert.
6. **JSON-Wächter puffert `content`** bis zur Prüfung, weil ein halbes JSON-Dokument niemandem nützt. Reasoning-Deltas laufen weiter durch.
7. **Rückübersetzung im Stream** hält höchstens so viele Zeichen zurück, wie der längste Platzhalter lang ist, damit kein Platzhalter über eine Chunk-Grenze zerrissen wird.
8. **Heartbeat:** Solange der Upstream schweigt (langes Prefill, Retry, gepuffertes JSON), sendet das Gateway alle 20 s einen SSE-Kommentar (`: gw\n\n`). Das hält Zwischenstationen wach und gibt dem Client ein Lebenszeichen. Pro Client abschaltbar, falls ein Parser Kommentarzeilen nicht verträgt **[V]**.
9. **Jeder Stream endet ausdrücklich:** entweder mit `data: [DONE]` oder mit einem Fehlerereignis. Ein Ende ohne beides ist ein Transportabriss. Damit kann ein Runner sauberes Ende und Abriss unterscheiden (Befund aus dem Vorfall).

Fehlerereignis, nach dem die Verbindung ohne `[DONE]` endet:

```
data: {"error":{"message":"gateway: upstream connection lost (TimeoutError: ETIMEDOUT)","type":"gateway_upstream_error","code":"upstream_lost","request_id":"…","retryable":true}}
```

Die OpenAI-SDKs werfen bei einem Daten-Chunk mit `error`-Feld eine Ausnahme **[E]**; rohe Parser sehen eine gültige `data:`-Zeile. Vor dem ersten Byte antwortet das Gateway stattdessen mit HTTP 502 und demselben Objekt.

10. **Client weg:** Bricht der Client ab, schließt das Gateway den Upstream sofort. Das gibt den Engine-Slot frei und wird als `client_gone` geloggt.
11. **Gateway-Hinweise stehen nie in `content`.** Vor dem Stream bekannte Fakten (Route, Injektion) stehen in Antwort-Headern, nachträgliche (Retries, Reparaturen) im Erweiterungsfeld `gateway` des letzten Chunks. Lehre aus einem früheren Überlauf-Banner: Text im Antwortinhalt wandert in die Historie zurück und vergiftet den Kontext.

### Lehren aus dem Transportvorfall als feste Eigenschaften

| Lehre | Umsetzung | Nachweis |
|---|---|---|
| TCP-Keepalive | Regel 2; zusätzlich Keepalive-Einstellungen für den LiteLLM-Pod selbst (AP-17) | Test mit einseitig toter Verbindung: Erkennung ≤ 120 s |
| Fehler sichtbar loggen | jede Ausnahme aus Upstream, Weiterleitung und Client-Schreiben erzeugt eine JSONL-Zeile mit Zeit, Request-ID, Stufe, Fehlerklasse, `errno`, Bytes, Sekunden seit letztem Byte; `log_message` wird nie stummgeschaltet | Test: jede der Fehlerklassen aus dem Bericht (ETIMEDOUT, RST, FIN mitten im Stream) hinterlässt genau eine Zeile |
| Streaming-Fehler als SSE-Event | Regel 9 | Test mit SDK-Client und rohem Parser |
| Watchdog | in-process: Statusregister mit vier Zeitpunkten je Anfrage (Eingang, Weiterleitung, erstes Byte, letztes Byte); extern: Alarmregeln (siehe unten) | Test: Stall-Bedingung löst Alarm nach 10 min aus |
| nicht auf dem Arbeitsplatzrechner | Gateway läuft als Pod im Cluster neben LiteLLM | Manifest-Vorschlag AP-19 |
| nichts unter `/tmp` | Code, Daten und Logs liegen im Repository bzw. im Cluster; Schlüssel unter `~/.config/harness-gateway/secrets/` | Prüfpunkt in jedem AP |

Alarmregeln (nur Alarm, nie automatischer Abbruch):

| Name | Bedingung | Bedeutung |
|---|---|---|
| STALL | Gateway hat laufende Anfragen an eine Engine, die Engine meldet 10 min lang `num_requests_running == 0` | der Fall des Transportvorfalls (stiller Stillstand über Stunden) |
| NOBYTES | ein offener Stream liefert 15 min kein Byte | Engine hängt bei lebender Verbindung; Keepalive sieht das nicht |
| RUNAWAY | ein Stream überschreitet 150 000 Ausgabetoken | Verdacht auf Wiederholungsschleife; nur Meldung |
| UPSTREAM | Fehlerquote Upstream über 5 % in 10 min | LiteLLM oder Engine gestört |

### Betrieb

- **Ort:** derselbe Namespace und Knoten wie LiteLLM, ein Replikat. Die Strecke zu LiteLLM ist knotenlokal.
- **Netz:** NetworkPolicy mit Ausgang nur zu LiteLLM, Wissensadapter, Embedding-Dienst und NER-Dienst. **Kein Internet-Ausgang.** Damit ist „Injektionsquellen nur lokal“ keine Konvention, sondern durchgesetzt. Externe Abrufe für freigegebene Clients macht ein getrennter Abrufdienst mit eigenem Ausgang und Pflicht-Cache (AP-07).
- **Rollout:** Surge wie bei LiteLLM. Der alte Pod nimmt nichts Neues an und lässt laufende Ströme zu Ende laufen. `terminationGracePeriodSeconds` muss dafür in Stunden bemessen sein **[E]**; der Wert ist kein Cap, weil er nur beim Rollout gilt, gehört aber in die Betriebsdoku.
- **Authentifizierung:** `X-Inference-Client-Id` bleibt Telemetrie und wählt nur die Standard-Policy. **Rechte** (Cloud, externe Abrufe, abliteriertes Modell) verlangen ein Client-Token aus einem Kubernetes-Secret, das das Gateway selbst prüft. Unbekannte Clients bekommen die restriktivste Policy.

---

## (c) Redundanzprüfung der Injektion

### Wann überhaupt injiziert wird

1. **Nur am letzten Nutzer-Turn.** Ältere Turns bekommen keinen Block.
2. **Nur wenn der letzte Nutzer-Turn neu ist** oder wenn für genau diesen Turn schon ein Block im Ledger liegt. Im Tool-Loop schickt der Client denselben Nutzer-Turn viele Male, gefolgt von Assistenten- und Tool-Nachrichten. Das Gateway hängt dann **byte-identisch denselben Block** wieder an. Ohne das würde dem Modell mitten im Loop das Wissen entzogen und der Präfix-Cache ab dem Nutzer-Turn bei jedem Schritt verfallen.
3. **Nur bei neuen Konzepten.** Konzeptkandidaten des letzten Turns minus der Konzepte, die im bisherigen Gespräch schon vorkommen.
4. **Nur aus Quellen, die die Client-Policy erlaubt.**

Eingefügt wird ein klar begrenzter Block **am Anfang des letzten Nutzer-Turns**, nicht in der System-Nachricht. Alles davor bleibt für die Engine cachebar. Eine System-Nachricht an späterer Position scheidet aus, weil das Chat-Template des Modells sie ablehnt.

```
[Referenzwissen, automatisch beigefügt; kann irrelevant sein]
⟨Quelle: gesetze-lokal · BGB § 823 · Stand 2026-11⟩ …
⟨Quelle: wiki-lokal · „Produkthaftung“⟩ …
[Ende Referenzwissen]

<ursprünglicher Nutzertext>
```

Kosten der Vorgabe „nur letzter Prompt“: Beim nächsten Nutzer-Turn entfällt der alte Block, und die Engine rechnet den Kontext ab dem vorigen Nutzer-Turn neu. Die Alternative (alte Blöcke stehen lassen) schont den Cache und lässt den Kontext wachsen. Standard ist die Vorgabe; der Unterschied wird in AP-10 gemessen (Entscheidung J-6).

### Konzepte und Neuheit

Kein Hilfsmodell im Standardpfad. Drei billige Extraktoren, deren Treffer vereinigt werden:

| Extraktor | Findet | Kosten |
|---|---|---|
| Muster | Normzitate (§, Art., Abs.), Aktenzeichen-Formen, ECLI, Abkürzungen von Gesetzen, Formeln, Bezeichner | < 1 ms |
| Titelabgleich | Wortgruppen des Prompts, die als Titel oder Alias in einem erlaubten lokalen Korpus existieren (FTS5 über Titel) | 2–10 ms **[E]** |
| Schlüsselphrasen | Nominalphrasen mit hoher IDF gegen den Korpus | 1–5 ms **[E]** |

„Neu“ heißt: Das normalisierte Konzept kommt in keiner früheren Nachricht des Requests vor und steht nicht im Ledger der Sitzung. Bleibt nichts übrig, endet die Injektion hier; das ist der häufigste Fall und kostet wenige Millisekunden.

Ein Hilfsmodell-Aufruf (Suchanfragen formulieren, wie im alten Proxy) ist eine Option pro Client (`inject.planner: llm`), für Fälle, in denen die Latenz egal ist. Ohne `max_tokens` und ohne Timeout.

### Die Redundanzprüfung

Geprüft wird jeder Retrieval-Kandidat (Chunk) gegen den vorhandenen Kontext: System-Nachricht, alle Turns, Tool-Ergebnisse. Vier Stufen, jede kann abschließend entscheiden:

| Stufe | Methode | Entscheidet | Kosten |
|---|---|---|---|
| **R0 Ledger** | Chunk-ID wurde in dieser Sitzung schon injiziert, oder die Quelle des Chunks steht als Herkunftsmarke im Kontext | redundant | < 1 ms |
| **R1 lexikalisch** | IDF-gewichtete Abdeckung: Anteil der informativen Terme des Chunks (seltene Wörter, Zahlen, Normzitate, Eigennamen), die im Kontext vorkommen. Zusätzlich längste gemeinsame Wortfolge für wörtliche Übernahmen | Abdeckung ≥ 0,60 → redundant; ≤ 0,20 → neu; dazwischen weiter zu R2 | 1–5 ms **[E]** |
| **R2 Embedding** | Kontext in Fenster von etwa 200 Token mit halber Überlappung, Fenster-Embeddings je Nachricht nach Inhalts-Hash gecacht; maximale Kosinus-Ähnlichkeit zwischen Chunk und Fenstern. Chunk-Vektoren liegen im Index schon vor | ≥ 0,82 → redundant; ≤ 0,65 → neu; dazwischen R3 oder Standardentscheid | nur neue Fenster werden eingebettet: 20–60 ms je Anfrage **[E]** |
| **R3 Reranker** (optional) | Kreuzencoder bewertet das Paar (Kontextfenster, Chunk) | über Schwelle → redundant | 30–100 ms je Stapel **[E]** |

Alle Schwellen sind Startwerte und werden in AP-09 an einem beschrifteten Satz kalibriert. Der Standardentscheid in der Grauzone ist **injizieren**: Ein überflüssiger Block kostet Token, ein fälschlich unterdrückter kostet die Antwortqualität.

Dazu zwei Regeln, die keine Ähnlichkeit brauchen:

- **Der Client bringt schon Retrieval mit.** Enthält der Request Tool-Ergebnisse eines Rechts- oder Wissenswerkzeugs oder einen erkennbaren RAG-Block, sinkt die Schwelle in R1, und Quellen derselben Klasse werden übersprungen. Clients mit eigenem Retrieval können die Injektion per Policy ganz abschalten.
- **Das Modell weiß es ohnehin.** Für Allgemeinwissen zeigte die Injektion bei GPU-B keinen Nutzen (Abschnitt 1). Je Modell und Quellenklasse gibt es deshalb einen Schalter: Allgemeinwissen (Wikipedia-Klasse) ist für GPU-B standardmäßig aus, Fachkorpora (Gesetze, Rechtsprechung, eigene Fachnotizen) sind an. Der Schalter wird durch die Arme in (h) begründet oder widerlegt.

### Kostenrahmen

| Fall | Anteil **[E]** | Zusatzlatenz vor dem ersten Token |
|---|---|---|
| kein neuer Nutzer-Turn (Tool-Loop), Ledger-Treffer | hoch bei Agenten | < 2 ms |
| neuer Turn, keine neuen Konzepte | häufig | 3–15 ms |
| neue Konzepte, R0/R1 entscheiden | mittel | 10–40 ms |
| neue Konzepte, R2 nötig | selten | 40–120 ms |
| mit R3 oder LLM-Planer | nur auf Wunsch | 100 ms bis Sekunden |

Zielwerte für die Abnahme: p50 unter 20 ms, p95 unter 150 ms ohne R3 und ohne Planer. Die Zahlen sind Schätzungen aus der Größenordnung von FTS5, lokalen Embedding-Aufrufen und Vektorvergleichen; AP-09 misst sie auf der Zielmaschine.

Tokenkosten: Das Budget je Anfrage ist eine Obergrenze für den **eingefügten Block** (Startwert 6 000 Zeichen Fachwissen, 4 000 Zeichen Allgemeinwissen, in Anlehnung an den alten Proxy). Das ist kein Cap auf die Generierung. Die Ausgabe bleibt unbegrenzt.

### Quellenklassen

| Klasse | Beispiele | Wer darf |
|---|---|---|
| `lokal-offen` | lokale Wikipedia- und Grokipedia-Dumps, Gesetze, frei verfügbare Rechtsprechung, eigene Fachnotizen | alle Clients mit Injektion |
| `lokal-lizenziert` | lizenzierte Quellen mit Nutzungsbeschränkung des Rechtsadapters, sonstige gecachte Drittinhalte | nur Clients mit Policy `sources: lokal-lizenziert`; setzt Sitzungs-Taint `restricted` (siehe (f)) |
| `extern-gecacht` | Live-Abruf über den Abrufdienst, Ergebnis landet im dauerhaften Cache | nur ausdrücklich freigegebene, nicht sensible Clients mit Token; nie bei Sensitivität `confidential` oder `restricted` |

Der Betreiber-Filter des alten Proxys für Wikipedia-Artikel samt Verdikt-Cache ist eine Eigenschaft der Quelle. Er wandert, falls gewünscht, in den Wissensadapter und nicht in den Gateway-Kern (Entscheidung J-12).

---

## (d) Opt-out-Protokoll

### Namen

Header (primär, weil jeder Client sie setzen kann und LiteLLM `x-`-Header weiterreichen kann **[R]**):

| Header | Werte | Wirkung |
|---|---|---|
| `X-Gateway-Bypass` | `all` | gesamte Verarbeitung aus; es bleibt nur der Transportkern |
| `X-Gateway-Disable` | Liste aus `inject`, `protocol`, `route`, `toolguard`, `jsonguard`, `heartbeat` | einzelne Stufen aus |
| `X-Gateway-Enable` | dieselben Namen | Stufen an, die für den Client standardmäßig aus sind; nur soweit die Policy es erlaubt |
| `X-Gateway-Session` | freie Kennung, höchstens 128 Zeichen | Sitzungsschlüssel für Ledger, Stickiness, Pseudonymtabelle |
| `X-Gateway-Escalate` | Name eines Cloud-Modells aus LiteLLM oder `default` | fordert Cloud-Eskalation an; ohne diesen Header geht nie etwas in die Cloud |
| `X-Gateway-Unmaskable` | `reject` (Standard), `allow-public` | Verhalten, wenn Pseudonymisierung die Aufgabe zerstört |
| `X-Gateway-Sensitivity` | `public`, `intern`, `confidential`, `restricted` | kann die Einstufung nur verschärfen, nie unter die Client-Policy senken |
| `X-Request-Id` | frei | wird übernommen, zurückgegeben und geloggt |
| `X-Inference-Client-Id` | wie bisher | Client-Kennung für Policy-Vorauswahl und Telemetrie |
| `Authorization: Bearer <Client-Token>` | Token aus Secret | nötig für Rechte: Eskalation, externe Abrufe, abliteriertes Modell |

Body-Feld mit gleicher Bedeutung, für Clients, die leichter den Body erweitern (OpenAI-SDK: `extra_body={"gateway": {...}}`):

```json
{"model": "local-main", "messages": [...],
 "gateway": {"bypass": "all"}}

{"gateway": {"disable": ["inject", "route"], "session": "flow-4711"}}

{"gateway": {"escalate": {"model": "default", "unmaskable": "reject"}}}
```

Das Gateway entfernt das Feld vor der Weiterleitung.

### Regeln

1. **Vorrang:** Header vor Body-Feld vor Client-Policy vor globalem Standard.
2. **Abschalten erweitert nie Rechte.** `Bypass: all` schaltet auch die Eskalation aus. Ein Cloud-Modellname im Feld `model` ohne Eskalationspfad wird mit 403 abgelehnt. Zusätzlich nimmt LiteLLM Cloud-Modelle nur mit dem Dienstschlüssel des Gateways an (AP-17); das Gateway lässt sich also nicht umgehen, indem man LiteLLM direkt anspricht.
3. **Nicht abschaltbar** sind Transportkern, Logging ohne Inhalte, restricted- und confidential-Sperre.
4. **`raw-*`-Modellnamen bedeuten `disable: inject, protocol, route`.** Das setzt die bestehende Regel fort, dass bei Durchreichnamen der Aufrufer alle Parameter besitzt. Die Wächter bleiben dort aus, sofern nicht per `Enable` verlangt.
5. **Unbekannte Werte** führen zu 400 mit Klartext, nicht zu stillem Ignorieren.

### Rückmeldung an den Client

Antwort-Header (vor dem Stream bekannt):

```
X-Request-Id: 7f3c…
X-Gateway-Applied: route=pinned; protocol=on; inject=2 (skip-redundant=1); toolguard=armed
X-Gateway-Model: local-main
```

Letzter Stream-Chunk bzw. Antwort-Body (nachträglich bekannt), als Erweiterungsfeld neben `usage`:

```json
"gateway": {"toolguard": {"repairs": 1, "retries": 0}, "attempts": 1, "escalated": false}
```

### Durch LiteLLM hindurch (Plan B und Korrelation)

Die Namen sind so gewählt, dass sie auch funktionieren, wenn Logik hinter LiteLLM säße: `x-`-Header reicht LiteLLM mit `forward_client_headers_to_llm_api` weiter (global oder je Modellgruppe, per Allowlist-Regel, `x-stainless-*` ausgenommen) **[R]**. Ob ein unbekanntes Top-Level-Feld `gateway` bei `drop_params: true` den Weg durch v1.105.1 übersteht, ist offen **[V]**; im Zielbild muss es das nicht. Das Gateway schickt `X-Request-Id` an LiteLLM mit, damit Gateway-Log, LiteLLM-Log und Engine-Log zusammenfinden.

---

## (e) Router-Entscheidungsmodell

### Grundsätze

1. **Der Router ist eine Kaskade.** Harte Regeln entscheiden zuerst, dann die Dominanztabelle, zuletzt das gelernte Modell. Enthält sich eine Stufe, gilt die heutige Rollenzuordnung des Rollenrouters in LiteLLM.
2. **Der Router wählt nur, wenn der Client ihn lässt:** Modellname `auto` oder Policy `route: auto`. Ein ausdrücklich genannter Modellname wird respektiert.
3. **GPU-B ist der Amtsinhaber für die Hauptrollen.** Der Router leitet eine Aufgabenklasse nur um, wenn gepaarte Messungen Nichtunterlegenheit zeigen (Marge in J-9). Tempo allein reicht nie.
4. **Stickiness je Sitzung.** Die Wahl fällt am ersten Turn und bleibt, bis eine harte Regel sie bricht. Ein Modellwechsel mitten im Gespräch kostet den Präfix-Cache und ändert den Stil.
5. **Der Router wählt Namen, LiteLLM führt aus.** Bereitschaft, Wartungsflags und Fallbacks bleiben im Rollenrouter von LiteLLM. Der Router fragt die Bereitschaft nur ab, um keine sicher scheiternde Wahl zu treffen.

### Stufe 1: harte Regeln

| Bedingung | Entscheidung |
|---|---|
| Kandidat nicht bereit oder per Flag gesperrt | Kandidat entfällt |
| Prompt-Token über 262 144 minus Reserve | nur gpu-a (860k) |
| Video-Eingabe | nur gpu-a |
| Rolle `local-judge` oder Review | nie `abl-model`; Richter nie aus derselben Modellfamilie wie der Autor, soweit eine zweite Familie bereitsteht |
| Client ohne Recht auf das abliterierte Modell | `abl-model` entfällt |
| Sitzung hat schon ein Modell | bleibt |

### Stufe 2: Dominanztabelle

Aus den gepaarten Evals, fortgeschrieben mit jedem neuen Lauf. Stand heute:

| Aufgabenklasse | Befund | Wahl |
|---|---|---|
| Strikte Format- und Anweisungstreue | IFEval strict 89,1 % gegen 81,3 %, p=0,00014 | GPU-B |
| Naturwissenschaftliches Schließen | GPQA 88,4 % gegen 83,8 %, p=0,093; mit Injektion p=0,035 | GPU-B |
| Funktions-Code, kurze Aufgaben | HumanEval+ kein Unterschied (p=0,45); Gesamtlaufzeit 296 s gegen 9,4 h (bei GPU-B drei Runaways eingerechnet), bei GPU-A keine Runaways | gpu-a, sobald die Coder-Projektläufe die Nichtunterlegenheit auch für große Aufgaben stützen |
| Sehr langer Kontext, Video | harte Regel | gpu-a |
| Code-Review, Richter | abl-model: 14 gegen 4 Fehlalarme | nie abl-model |
| Verweigerungsgefährdete legitime Aufgaben | abl-model: 0 gegen 1 Verweigerung in 24 legitimen Prompts; Schadenssätze 10 gegen 98 | abl-model nur bei hohem Verweigerungsrisiko, berechtigtem Client und Nicht-Review-Aufgabe |
| Tool-Aufrufe | r13 mit und ohne Wächter 35 von 35 | kein Unterschied belegt; Amtsinhaber |

Die Tabelle ist eine versionierte Datei (`route/dominance.yaml`) mit Quelle, n und p-Wert je Zeile. Eine Zeile ohne Beleg gibt es nicht.

### Stufe 3: das schnelle Entscheidungsmodell

Aufgabe: die Anfrage einer Aufgabenklasse zuordnen und zwei Nebenfragen beantworten. Es wählt nicht frei ein Modell; es liefert die Merkmale, auf denen Stufe 2 arbeitet.

Merkmale:

| Gruppe | Merkmale |
|---|---|
| Struktur (ohne Modell, < 1 ms) | Prompt-Token, Anzahl Turns, Tools vorhanden und wie viele, `response_format`, Bild oder Video, Code-Anteil, Sprache, verlangte Denkstufe, angefragte Rolle, Client |
| Inhalt (Encoder) | Embedding des letzten Nutzer-Turns und der System-Nachricht |
| Köpfe | Aufgabenklasse (rund zehn Klassen), Verweigerungsrisiko (0–1), Wissensbedarf und Domäne (speist die Injektion) |

Bauform in drei Ausbaustufen:

| Stufe | Modell | Latenz | Wann |
|---|---|---|---|
| v0 | nur Strukturmerkmale und Regeln | < 1 ms | sofort (AP-12) |
| v1 | kleiner mehrsprachiger Encoder mit linearen Köpfen, als ONNX auf CPU im Gateway-Pod oder über den lokalen Embedding-Dienst | Ziel ≤ 30 ms p95; Literaturwerte für Encoder dieser Klasse liegen bei 9–22 ms auf GPU **[R]** | nach Trainingsdaten (AP-13) |
| v2 | je Kandidat ein Kopf für die Erfolgswahrscheinlichkeit, trainiert auf gepaarten Ergebnissen | wie v1 | erst wenn genug gepaarte Daten vorliegen |

Ein generatives Routermodell (Arch-Router-Klasse, 1,5 Mrd. Parameter **[R]**) wird nicht gewählt: Es bräuchte eine eigene Engine oder GPU-Anteil, und die Entscheidung hier ist eine Klassifikation über wenige Klassen.

### Trainingsplan

| Datenquelle | Umfang | Label |
|---|---|---|
| Gepaarte Benchmark-Items der Arme A–D | 198 + 541 + 164 Items, je bis zu vier Arme | richtig oder falsch je Modell; daraus Klasse und Gewinner |
| Coder-Paarläufe, Review, Prosa, Tools, GSM8K | 10×2 Aufgaben, 24×5 Review-Fälle, 35 Tool-Fälle, 300 Rechenaufgaben | wie oben |
| Abliterations-Sätze | 100 Schadens-, 24 legitime Prompts je Stufe, mit Richter-Labels | Verweigerungsrisiko. Die Prompts bleiben auf den eigenen Maschinen und gehen in kein Repository |
| Schattenverkehr | Strukturmerkmale und Embeddings aller Anfragen (ohne Text); für freigegebene Clients zusätzlich Volltext für nächtliche Paarwiederholungen | Klasse durch schwache Labels (Regeln), Paarurteil durch `local-judge` |

Vorgehen: Klassen-Labels zunächst aus der Benchmark-Herkunft und aus Regeln, dann 300 Schattenanfragen von Hand nachbeschriften. Gruppierte Kreuzvalidierung nach Benchmark, damit kein Benchmark sich selbst vorhersagt. Kalibrierte Wahrscheinlichkeiten; unter einer Konfidenzschwelle enthält sich das Modell.

### Evaluierungsplan

1. **Offline-Wiedergabe:** Für jedes gepaarte Item die Router-Wahl bestimmen und das Ergebnis des gewählten Arms nachschlagen. Vergleich gegen „immer GPU-B“, „immer GPU-A“ und das Orakel.
2. **Nichtunterlegenheit:** Diskordante Paare Router gegen „immer GPU-B“, exakter Binomialtest, einseitige 95-%-Untergrenze der Differenz über der Marge. Je Benchmark und gesamt. Dazu Tempo und Runaway-Zahl.
3. **Schattenbetrieb:** Der Router entscheidet und loggt, der Verkehr folgt weiter dem Rollenmodell. Zwei Wochen; ausgewertet werden Klassenverteilung, Enthaltungsquote und die Fälle, in denen er umgeleitet hätte.
4. **Kanarienbetrieb:** ein Client (Vorschlag: der Coding-Agent für die Klasse „Funktions-Code“), gepaarte Stichproben beider Modelle über Nacht, Urteil durch `local-judge`.
5. **Freigabe je Klasse**, nicht pauschal. Jede Freigabe ist eine Zeile in der Dominanztabelle mit Beleg.

### Voraussetzung für `abl-model`

Eine zweite Engine passt nicht neben gpu-a auf die RTX (23,4 von 31,4 GiB je Kopie). Der Router kann `abl-model` erst wählen, wenn es bereitsteht: als LoRA pro Anfrage auf derselben Engine, als Wechselmodell oder auf einer zweiten Maschine. Solange das offen ist (J-4), führt der Router den Kandidaten als „nicht bereit“.

---

## (f) Pseudonymisierer und Cloud-Eskalation

### Ablauf

```
Eskalation angefordert (Header/Body)
   │
   ├─ 1 Berechtigung     Client-Token gültig? Client-Policy cloud: on-request? Sensitivität ≤ intern?
   │                     nein → 403 escalation_not_permitted
   ├─ 2 restricted-/confidential-Sperre  Sitzungs-Taint, Herkunftsmarken, Fingerabdruck-Abfrage
   │                     Treffer → 403 escalation_blocked_licensed (kein Parameter hebt das auf)
   ├─ 3 PII-Erkennung    Muster + NER + Namenslisten (+ lokales LLM als Recall-Stufe)
   ├─ 4 Tragfähigkeit    Hängt die Aufgabe an der Identität einer erkannten Entität?
   │                     ja → reject (Standard) oder allow-public (nur öffentliche Organisationen)
   ├─ 5 Ersetzen         Tabelle der Sitzung laden/erweitern, gesamte Historie maskieren
   ├─ 6 Restprüfung      Erkennung erneut über den maskierten Text; Rest über Schwelle → 422
   ├─ 7 Aufruf           LiteLLM mit Dienstschlüssel, Cloud-Modell; keine lokale Injektion
   └─ 8 Rückübersetzung  Antwort (auch Stream, auch Tool-Argumente) → Klartext → Client
```

Jede Ablehnung nennt den Grund maschinenlesbar und in Klartext, ohne den auslösenden Inhalt zu wiederholen. Jede Eskalation und jede Ablehnung erzeugt einen Prüfeintrag: Zeit, Request-ID, Client, Zielmodell, Zahl der Ersetzungen je Typ, Entscheidungsgrund. Keine Inhalte, keine Tabellenwerte.

### State und Rückübersetzung

Tabelle je Sitzung (`X-Gateway-Session`, sonst abgeleitet aus Client und Hash der ersten Nachrichten):

| Feld | Inhalt |
|---|---|
| `session` | Sitzungsschlüssel |
| `entity_id` | laufende Nummer je Sitzung |
| `type` | PERSON, ORG, ORT, ADRESSE, DATUM, AKTENZEICHEN, IBAN, TELEFON, EMAIL, KENNZEICHEN, SONST |
| `canonical` | Grundform des Originals, verschlüsselt |
| `variants` | gefundene Oberflächenformen (Flexion, Schreibweisen), verschlüsselt |
| `surrogate` | Ersatzwert |
| `first_seen`, `last_used` | für den Ablauf |

Eigenschaften:

1. **Gleiche Entität, gleicher Ersatz, über alle Turns.** Die Cloud sieht ein in sich stimmiges Gespräch.
2. **Die ganze Historie wird bei jedem Aufruf neu maskiert.** Frühere Cloud-Antworten stehen beim Client im Klartext und kommen so zurück. Das macht das System zustandstolerant: Geht die Tabelle verloren, entsteht eine neue; die Antwort bleibt korrekt, nur die Ersatznamen wechseln. Der State verbessert Konsistenz und Cache-Treffer, er ist keine Korrektheitsvoraussetzung.
3. **Ersatzwerte sind typgerecht.** Personen, Organisationen und Orte bekommen unverfängliche, in der Sitzung eindeutige Ersatznamen aus kuratierten Listen, damit Grammatik und Lesefluss erhalten bleiben. Strukturierte Kennungen bekommen formaterhaltende Ersatzwerte mit ungültiger Prüfziffer. Vor dem Senden prüft das Gateway, dass kein Ersatzwert zufällig im Originaltext vorkommt.
4. **Rückübersetzung über Variantentabelle.** Flektiert die Cloud einen Ersatznamen, wird der Stamm ersetzt und die Endung übernommen. Wo das nicht eindeutig ist, gilt die Grundform. Das ist eine bekannte Unschärfe und wird in (h) gemessen.
5. **Tool-Calls:** Argumente in Cloud-Antworten werden zurückübersetzt, bevor der Client sie ausführt. Tool-Ergebnisse kommen im nächsten Request im Klartext und werden wieder maskiert.
6. **Stream:** Zurückhaltefenster wie in (b), Regel 7.
7. **Speicher:** SQLite, Werte mit einem Schlüssel aus einem Kubernetes-Secret verschlüsselt. Ablauf nach 30 Tagen ohne Nutzung. Tabelleninhalte erscheinen in keinem Log.

### PII-Erkennung, alles lokal

| Schicht | Werkzeug | Zweck |
|---|---|---|
| Muster mit Prüfziffer | eigene Recognizer im Presidio-Analyzer | IBAN, Steuer-ID, Sozialversicherungsnummer, Telefon, E-Mail, Kennzeichen, Aktenzeichen, Geburtsdaten, Anschriften |
| NER | GLiNER-Klasse (mehrsprachig, PII-Labels) als Presidio-Recognizer; spaCy-Deutsch als Zweitmeinung | Namen, Organisationen, Orte in freiem Text. Für Deutsch schneiden GLiNER-Modelle in mehreren Vergleichen besser ab als das spaCy-Standardmodell, die Belege sind aber schmal und teils selbst berichtet **[R]**; AP-14 misst auf eigenen Texten |
| Namenslisten | gehashte Listen bekannter Namen (optional aus dem DMS) | sichere Treffer für bekannte Beteiligte |
| Lokales LLM | gpu-a, niedrige Denkstufe, strukturierte Ausgabe | umschreibende Identifikatoren („der Bäcker am Markt in …“), Rollenklärung für Stufe 4 |

Presidio dient als Rahmen (Registry, Kontextwörter, Schwellen). Analyzer und NER laufen als eigener lokaler Dienst, nicht im Gateway-Prozess, damit CPU-Last die Ströme nicht bremst.

### Ablehnungslogik: wo Pseudonymisierung nicht hilft

Die Frage je erkannter Entität: **Braucht die Cloud die echte Identität, um die Aufgabe zu lösen?**

| Fall | Beispiel | Ergebnis |
|---|---|---|
| Entität ist Beiwerk | „Formuliere eine Absage an Herrn X wegen …“ | ersetzen, senden |
| Entität ist Gegenstand der Frage, Weltwissen über sie wird verlangt | „Wie ist die wirtschaftliche Lage der Y GmbH?“ | **tragend** |
| Entität ist über Umstände rekonstruierbar | seltene Funktion plus Ort plus Datum | Risikowert; über Schwelle wie tragend |

Bei einer tragenden Entität:

| Parameter `unmaskable` | Verhalten |
|---|---|
| `reject` (Standard) | 422 `escalation_rejected_unmaskable`, mit der Liste der Typen (nicht der Namen) und dem Hinweis auf die lokale Alternative |
| `allow-public` | tragende **Organisationen**, die im lokalen offenen Korpus als öffentliche Entität vorkommen, gehen im Klartext mit; alle übrigen Entitäten werden ersetzt. Natürliche Personen gehen nie im Klartext, auch nicht öffentliche |

Ein „alles erlauben“ gibt es nicht. Die Tragfähigkeit entscheidet das lokale LLM mit strukturierter Ausgabe, abgesichert durch Regeln (Fragemuster nach Lage, Ruf, Bonität, Nachrichten, Historie einer benannten Entität). Bei Unsicherheit gilt „tragend“.

Mit `allow-public` erfährt der Cloud-Anbieter, dass sich jemand für diese Firma interessiert. Deshalb ist es nicht der Standard, und für Clients der Klasse `confidential` existiert der Pfad gar nicht.

### restricted-Sperre und confidential-Sperre

Vier unabhängige Riegel. Jeder allein genügt für die Ablehnung, keiner ist per Parameter abschaltbar:

| Riegel | Mechanik |
|---|---|
| **Client-Klasse** | Clients mit Sensitivität `confidential` oder `restricted` haben `cloud: never`. Der Eskalationspfad wird für sie nicht einmal betreten. Zuordnung siehe J-3 |
| **Sitzungs-Taint** | Sobald in einer Sitzung eine Quelle der Klasse `lokal-lizenziert` injiziert wurde oder ein Tool-Ergebnis eines Rechtsdatenbank-Werkzeugs im Request steht, trägt die Sitzung dauerhaft `restricted`. Der Taint wird auch ohne State aus dem Request neu abgeleitet (Herkunftsmarken, Tool-Namen) |
| **Herkunftsmarken und Muster** | Alle lizenzierten Passagen tragen im Wissensadapter eine Marke. Dazu Muster für Fundstellen und Adressen, die auf den Bestand verweisen. Im Zweifel blocken |
| **Fingerabdruck** | Der Wissensadapter bietet `POST /taint/check`: Der ausgehende Text wird in Wort-Schindeln zerlegt und gegen einen Fingerabdruck-Index des lizenzierten Bestands geprüft. Ein Treffer über der Schwelle blockt. Das fängt auch kopierte oder vom Nutzer eingefügte Passagen ohne Marke. Die Prüfung läuft **vor** der Pseudonymisierung auf dem Original und danach noch einmal auf dem maskierten Text |

Fällt der Wissensadapter aus, ist das Ergebnis der Fingerabdruck-Prüfung „unbekannt“, und unbekannt heißt Ablehnung.

Die konkreten Merkmale (Werkzeugnamen, Quellen-IDs, Marken, Fingerabdruck-Index) stehen in einer privaten Datei außerhalb des Repos (`GATEWAY_RESTRICTED_SOURCES_FILE`, Standard `~/.config/harness-gateway/restricted-sources.yaml`, Modus 0600; Schema in `docs/restricted-sources.md`). Fehlt die Datei oder ist sie ungültig, gilt jede Anfrage als mit Taint behaftet.

Die Sperre gilt für jeden Weg nach außen, nicht nur für die Cloud-Eskalation: auch der Abrufdienst für externe Quellen bekommt nie Text aus einer Sitzung mit Taint.

---

---

## (h) Testplan: Qualität gegen den Ist-Zustand

### Grundregeln

1. **Gepaart messen.** Dieselben Items, Ist-Pfad gegen Gateway-Pfad, McNemar oder exakter Binomialtest auf den diskordanten Paaren.
2. **Rauschboden zuerst.** Ist gegen Ist, zweimal, weil Temperatur 0 nicht reproduzierbar ist. Ein Gateway-Effekt zählt nur, wenn er über diesem Boden liegt.
3. **Keine künstlichen Grenzen.** Kein `max_tokens`, `timeout=None`, Streaming. Vor jedem Start die Skripte und die Umgebung nach `max_tokens`, `MAX_TOKENS_OVERRIDE`, `CODER_MAX` und `timeout` durchsuchen. Abbrüche, Runaways und Transportfehler werden getrennt gezählt und nie als falsch gewertet.
4. **Keine Fall- oder Daten lizenzierter Quellen in Testprompts.** Lecktests laufen ausschließlich gegen eine Cloud-Attrappe.
5. **Während Eval-Läufen keine Browser-Automatisierung** auf dem Rechner, über den Ströme laufen. Eingaben und Ergebnisse liegen nicht unter `/tmp`.
6. **Der Ist-Zustand ist doppelt definiert:** (i) der direkte Pfad Client → LiteLLM → Engine heute, (ii) die vorliegenden Arme A–D aus dem Basis-Eval.

### T1 Neutralität des Transportkerns

| Test | Kriterium |
|---|---|
| Byte-Vergleich: Anfrage mit `Bypass: all` über das Gateway gegen dieselbe Anfrage direkt an LiteLLM (Attrappe als Engine zeichnet auf) | Upstream-Body identisch; Stream-Bytes identisch bis auf IDs und Heartbeat-Kommentare |
| Benchmark-Stichprobe (je 50 Items IFEval, GPQA, HumanEval+; Tools 7×5) im Bypass gegen Ist | Diskordanz nicht über dem Rauschboden |
| Latenz | Zusatz vor dem ersten Byte unter 5 ms p95 im Bypass |

### T2 Zuverlässigkeit (Lehren aus dem Transportvorfall)

| Fehlerbild | Erwartung |
|---|---|
| Upstream sendet nicht mehr, Verbindung bleibt einseitig offen (Werkzeug: Reproduktion mit der Engine-Attrappe) | Erkennung ≤ 120 s, Log-Zeile mit Request-ID, SSE-Fehlerereignis beim Client, kein `[DONE]` |
| Upstream schließt mitten im Stream (FIN) bzw. setzt zurück (RST) | wie oben, Fehlerklasse unterschieden |
| Engine hängt bei lebender Verbindung | kein Abbruch; NOBYTES-Alarm nach 15 min |
| STALL-Bedingung (Gateway hat Last, Engine meldet 0 laufend) | Alarm nach 10 min |
| Client bricht ab | Upstream innerhalb 1 s geschlossen, Engine-Slot frei |
| Dauerstrom über 10 Stunden mit Pausen bis 10 Minuten | kein Abbruch durch das Gateway; falls LiteLLM abbricht, ist das ein Befund für J-5 |
| SIGTERM unter Last | keine neuen Anfragen, laufende enden regulär |
| Fehler vor dem ersten Byte | HTTP 502 mit Fehlerobjekt |

### T3 Tool- und JSON-Wächter

| Test | Kriterium |
|---|---|
| Fehler-Attrappe erzeugt mit bekannter Quote: unbekanntes Werkzeug, fehlendes Pflichtargument, kaputtes JSON, abgeschnittene Argumente, falscher Typ | je Fehlerart das vorgesehene Verhalten (Reparatur, Retry, Ablehnung); im Stream erreicht kein ungültiger Aufruf den Client |
| `tool_loop_eval.py` mit neuem Arm `gateway`: naiver Client (wie Arm `none`), Wächter im Gateway | nicht schlechter als Arm `guard`; kein Fall, der in `guard` besteht, scheitert |
| dieselben 7×5 Tool-Fälle und 5 JSON-Fälle auf GPU-B, gpu-a, abl-model | keine Verschlechterung gegen Ist; Zahl der Reparaturen und Retries je Modell berichtet |
| Kosten bei fehlerfreiem Verkehr | 0 Retries, Zusatzlatenz unter 2 ms (Abschnitt 1 als Vergleich) |
| Client-Vereinfachung: je migriertem Client die eigene Reparaturlogik abgeschaltet | gleiche Erfolgsquote im Client-eigenen Testsatz |

### T4 Injektion

Beschrifteter Satz von 300 Gesprächen, synthetisch und aus öffentlichen Quellen:

| Gruppe | n | Soll |
|---|---|---|
| neues Konzept, nicht im Kontext | 100 | injizieren |
| Konzept samt Inhalt schon im Kontext (eingefügter Text, früheres Tool-Ergebnis) | 80 | überspringen |
| im selben Gespräch schon injiziert | 40 | überspringen (Ledger) |
| kein Konzept (Code, Rechnen, Formatieren) | 80 | nichts tun |

Kriterien: fälschlich übersprungen höchstens 5 %, fälschlich injiziert höchstens 15 %, Latenz nach dem Kostenrahmen in (c), Tool-Loop: Block über alle Schritte byte-identisch.

Qualität, gepaart, je Modell:

| Arm | Inhalt |
|---|---|
| N | Ist, ohne alles |
| P | nur Arbeitsprotokoll |
| K | nur Wissen (neue Injektion, lokale Quellen) |
| PK | beides |
| Alt | alter Proxy (die vorhandenen Arme B und D) |

Auf IFEval, GPQA und einem **Rechtssatz aus öffentlichen Normen und freier Rechtsprechung** (neu zu bauen, AP-20; setzt den wiederhergestellten Domänenindex voraus). Erwartung laut Abschnitt 1: P erklärt den IFEval-Gewinn, K hilft dort, wo lokale Fachquellen zählen. Freigabekriterium für die Injektion je Client: K oder PK nicht unterlegen gegen N auf den allgemeinen Benchmarks **und** besser auf dem Fachsatz. Sonst bleibt die Wissensstufe für diese Kombination aus.

Zusätzlich gemessen: Prefill-Mehrkosten durch den entfallenden alten Block (Varianten `drop` und `keep`, J-6).

### T5 Router

Nach dem Evaluierungsplan in (e). Freigabekriterium je Klasse: Nichtunterlegenheit gegen „immer GPU-B“ mit der Marge aus J-9, dazu Tempo und Runaway-Zahl im Bericht. Für `abl-model` zusätzlich: Review-Fehlalarme und Tool-Fall `not_offered` nicht schlechter als Basis in den Klassen, in die es geroutet würde.

### T6 Pseudonymisierer und Eskalation

Testkorpus: 500 synthetische deutsche Texte (Briefe, Schriftsatz-Stil, Sprachmemo-Transkripte, E-Mails, Tabellen), mit Gold-Annotation. Keine echten Daten.

| Test | Kriterium |
|---|---|
| Erkennung je Typ | Recall gesamt ≥ 0,97, Personen und Organisationen ≥ 0,98, strukturierte Kennungen ≥ 0,995; Präzision berichtet |
| Restleck: Cloud-Attrappe zeichnet alles auf | kein Gold-Original im Empfangenen |
| Rundreise | Rückübersetzung der unveränderten maskierten Texte ergibt das Original zeichengleich; flektierte Ersatznamen in 200 konstruierten Antworten zu ≥ 95 % korrekt, Fehler nie mit falscher Person |
| Stream | Platzhalter an jeder möglichen Chunk-Grenze zerteilt: Ausgabe identisch zur Nicht-Stream-Fassung |
| Konsistenz | gleiche Entität über 20 Turns gleicher Ersatz; nach State-Verlust weiterhin korrekte Antworten |
| Tragfähigkeit: 200 beschriftete Prompts, darunter das Firmenbeispiel in Varianten | kein tragender Fall wird gesendet (Recall 1,0 auf dem Satz); fälschliche Ablehnungen ≤ 15 % |
| restricted-Sperre: Kanarien-Passagen in einem Test-Fingerabdruck-Index, wörtlich, gekürzt, umgestellt, pseudonymisiert, per Tool-Ergebnis, per Einfügen | 100 % geblockt; mit `allow-public`, mit `Bypass`, mit jedem Parameter weiterhin geblockt |
| confidential-Clients | Eskalationspfad nicht erreichbar, auch mit gültigem Token eines anderen Clients |
| Wissensadapter nicht erreichbar | Ablehnung |
| Qualitätspreis der Maskierung | 100 unkritische Aufgaben (Umformulieren, Zusammenfassen, Übersetzen) lokal mit und ohne Maskierung, Paarurteil durch `local-judge` |

Ein Test gegen eine echte Cloud findet erst nach den Entscheidungen J-2 und J-3 statt, mit rein synthetischen Prompts.

### T7 LiteLLM-Update

Vertragstests aus (g), danach die Stichprobe aus T1 über `litellm-next`.

### Freigabestufen

| Stufe | Inhalt | Tor |
|---|---|---|
| 0 | Gateway im Bypass für einen Client | T1, T2 |
| 1 | Wächter für einen Client mit Tools | T3 |
| 2 | Injektion für einen nicht sensiblen Client, lokale Quellen | T4 |
| 3 | Router im Schatten, dann je Klasse | T5 |
| 4 | Eskalation gegen Attrappe, dann echt | T6, J-2, J-3 |
| 5 | Eingang zeigt auf das Gateway, LiteLLM nur noch intern | alle Clients migriert, T7 |

---
## (i) Arbeitspakete (Übersicht)

Die Nummern AP-00 bis AP-22 tauchen in Code, Tests und Berichten auf. Gemeinsame Regeln aller Pakete: keine Caps
(kein `max_tokens`, kein Lese-Timeout, kein Client-Timeout in Code, Tests oder Evals; zulässig sind Timeouts für den
Verbindungsaufbau und für Testattrappen), nichts unter `/tmp`, keine echten Personen- oder Falldaten und keine
Inhalte lizenzierter Quellen in Tests, Fixtures, Logs oder Commits, Logs ohne Prompt- oder Antworttext, jedes Paket
mit pytest-Tests, die ohne Cluster und ohne Netz laufen.

| AP | Thema | Ziel |
|---|---|---|
| AP-00 | Verifikation der LiteLLM-Annahmen | Die mit **[V]** markierten Annahmen mit einem lokal gestarteten LiteLLM v1.105.1 (gleicher Digest, produktionsnahe Konfiguration, Attrappen als Engines) klären. Kein Cluster-Zugriff. |
| AP-01 | Repository-Gerüst, Konfigurationsmodell, Attrappen | Lauffähiges Skelett mit Policy-Datei, Test-Attrappen und Grundstruktur. |
| AP-02 | Transportkern | Vollständige Durchleitung aller `/v1/*`-Pfade mit den Regeln aus (b). Portierung der gehärteten Proxy-Logik auf asyncio. |
| AP-03 | Watchdog und Alarme | Überwachung nach der Alarmtabelle in (b). |
| AP-04 | Policy und Opt-out-Protokoll | Protokoll aus (d) vollständig, einschließlich Rückmeldung. |
| AP-05 | Tool-Wächter | Validierung, Reparatur, Retry und Zurückweisung von Tool-Calls, mit und ohne Stream. Vorlage: der Arm `guard` der Tool-Schleifen-Messung. |
| AP-06 | JSON-Wächter | Gültiges JSON bei `response_format`, mit Schema-Prüfung. |
| AP-07 | Wissensadapter-Schnittstelle und Quellenklassen | Ein Vertrag für die Suche über lokale Korpora und ein Client dafür im Gateway. |
| AP-08 | Konzept-Extraktion und Neuheitsprüfung | Die drei Extraktoren und die Neuheitsregel aus (c). |
| AP-09 | Redundanzprüfung und Kalibrierung | Stufen R0 bis R3, kalibrierte Schwellen, gemessene Kosten. |
| AP-10 | Einfügen, Ledger, Arbeitsprotokoll | Block am letzten Nutzer-Turn, byte-stabil über Tool-Loops; getrennter statischer Protokoll-Block. |
| AP-11 | State-Store | Ein kleiner, verschlüsselter, ablaufender Speicher für Ledger, Stickiness, Taint und Pseudonymtabellen. |
| AP-12 | Router v0 und Schattenprotokoll | Harte Regeln, Dominanztabelle, Stickiness, Schattenbetrieb. |
| AP-13 | Router v1: Entscheidungsmodell | Trainings- und Auswertungspipeline, Encoder mit Köpfen, Latenznachweis. |
| AP-14 | PII-Erkennung und Testkorpus | Lokaler Erkennungsdienst und ein annotierter synthetischer Korpus. |
| AP-15 | Pseudonymisierer | Tabelle, Ersetzen, Rückübersetzen (auch Stream und Tool-Argumente). |
| AP-16 | Eskalationswächter | Der Ablauf aus (f) mit allen Riegeln, gegen die Cloud-Attrappe. |
| AP-17 | Anpassungen an LiteLLM | Die wenigen Änderungen, die LiteLLM für das Gateway braucht (Dienstschlüssel für Cloud-Modelle, Header-Weiterreichung, TCP-Keepalive); nicht Teil dieses Repositorys. |
| AP-18 | LiteLLM-Update | Update von LiteLLM als Verkehrsumschaltung zwischen zwei Deployments, gesteuert durch das Gateway (in dieser Fassung nicht ausgeführt). |
| AP-19 | Bereitstellung des Gateways | Manifeste für Deployment, Service, NetworkPolicy ohne Internet-Ausgang, Secret-Referenzen, Metrik-Scrape, Alarmregeln; Container-Build. |
| AP-20 | Eval-Harness „Gateway gegen Ist“ | Die Messungen aus (h) als wiederholbare Läufe mit gepaarter Statistik. |
| AP-21 | Client-Migration und Vereinfachung | Je Client ein Änderungsvorschlag: neuer Endpunkt, Kennung, Sitzungs-Header, Policy-Eintrag, und welche eigene Strenge entfallen kann. |
| AP-22 | Betriebsdokumentation | Runbook für Störungen, Rollout, Rücknahme, Schlüsselwechsel, State-Verlust, Alarmbedeutung. |

---

## (j) Offene Entscheidungen

| Nr. | Frage | Vorschlag |
|---|---|---|
| J-1 | Topologie: Gateway vor LiteLLM, am Ende Umschaltung des Eingangs? | ja; Plan B (Hook mit Sidecar) nur für nicht umstellbare Clients |
| J-2 | Cloud-Ziel: welcher Anbieter, welches Modell? In LiteLLM ist derzeit kein Cloud-Modell deklariert. | ohne Entscheidung bleibt die Eskalation bei der Attrappe |
| J-3 | Welche Clients dürfen eskalieren, welche nie? | nie: vertrauliche Clients (Dokumentenablage, Transkription, Rechts-Flows, Rechtsadapter); der allgemeine Agent nur in Sitzungen ohne DMS-Werkzeuge; denkbar: Coding-Agent, Messenger-Bot |
| J-15 | Lokaler Bestand für Bundesrecht und freie Rechtsprechung aufbauen? Heute fragt der Rechtsadapter öffentliche Rechtsdatenbanken live ab. | ja, als Voraussetzung der Fach-Injektion für vertrauliche Clients |
| J-4 | Wie wird `abl-model` bereitgestellt: LoRA pro Anfrage, Wechselmodell, zweite Maschine? | bis zur Entscheidung führt der Router es als nicht bereit |
| J-5 | Rollenbudgets (`max_tokens`) und Timeouts (1 200–7 200 s, global 36 000 s) in LiteLLM: für Gateway-Verkehr aufheben? | nach AP-00 entscheiden; mindestens die Timeouts für Ströme |
| J-6 | Injektion: alter Block entfällt (`drop`, Vorgabe) oder bleibt (`keep`, cache-schonend)? | `drop`, nach Messung in AP-10 erneut ansehen |
| J-7 | State-Speicher: neues kleines Volume, `emptyDir` (zustandstolerant) oder vorhandene Datenbank? | Start mit `emptyDir` |
| J-8 | SSE-Heartbeat standardmäßig an? | an, je Client abschaltbar, nach Verträglichkeitstest |
| J-9 | Marge der Nichtunterlegenheit für Umleitungen weg von GPU-B | 1 Prozentpunkt, einseitig 95 % |
| J-10 | Abliteriertes Modell: für welche Clients und Rollen zulässig? | nur mit Token, nie Richter oder Review |
| J-11 | Welche Clients gelten als nicht sensibel und dürfen externe Abrufe auslösen? | nur Eval und `manual`, mit Token |
| J-12 | Betreiber-Filter des alten Proxys für Wikipedia-Artikel in den Wissensadapter übernehmen? | Entscheidung des Nutzers; kein Teil des Gateway-Kerns |
| J-13 | Volltext-Speicherung von Schattenverkehr für Router-Training: für welche Clients, wie lange? | nur nicht sensible Clients, 30 Tage, lokal verschlüsselt |
| J-14 | Retry-Zahl des Tool-Wächters | 2, wie im Eval-Arm |


---

## Anhang: Quellen (Web, Stand Dezember 2026)

- LiteLLM, Client-Header weiterreichen: https://docs.litellm.ai/docs/proxy/forward_client_headers
- LiteLLM, Timeouts: https://docs.litellm.ai/docs/proxy/timeout
- LiteLLM, Rückübersetzung im Stream (Fehlerbericht): https://github.com/BerriAI/litellm/issues/22821
- LiteLLM, Sicherheitsmeldungen: https://docs.litellm.ai/blog/tags/security
- GLiNER2-PII: https://arxiv.org/pdf/2605.09973 ; deutscher NER-Vergleich: https://ndurner.github.io/ner
- Arch-Router: https://arxiv.org/pdf/2506.16655 ; Encoder-Router-Latenzen: https://arxiv.org/pdf/2603.12646 , https://arxiv.org/pdf/2605.07112
- LiteLLM, Custom Guardrail: https://docs.litellm.ai/docs/proxy/guardrails/custom_guardrail
- LiteLLM, Call Hooks: https://docs.litellm.ai/docs/proxy/call_hooks
- LiteLLM, Presidio-Maskierung: https://docs.litellm.ai/docs/proxy/guardrails/pii_masking_v2
