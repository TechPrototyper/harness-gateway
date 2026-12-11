# Dienstschlüssel auf jeder Anfrage (AP-17, Nachtrag)

Stand: Dezember 2026. Die Gegenseite ist eine kleine Anpassung an der eigenen LiteLLM-Installation (nicht Teil dieses
Repositorys): Verkehr mit dem Dienstschlüssel bekommt dort keine Token-Obergrenzen der Rollen, und Cloud-Modelle nimmt LiteLLM nur
mit diesem Schlüssel an.

## 1. Was sich ändert

Ist `GATEWAY_SERVICE_KEY_SECRET` gesetzt (Dienstschlüsselmodus), gilt für **jede** über `/v1/*` durchgeleitete Anfrage:

1. Der Client weist sich am Gateway aus (Abschnitt 2). Sonst antwortet das Gateway mit 401 und nichts geht hinaus.
2. Das Gateway liest den Dienstschlüssel. Ist er nicht brauchbar, antwortet es mit 503 und nichts geht hinaus (Abschnitt 3).
3. Der `Authorization`-Header des Clients wird **entfernt**; an LiteLLM geht `Authorization: Bearer <Dienstschlüssel>` und sonst nichts.
   Das gilt für Chat, Eskalation, Wiederholungen der Wächter und alle anderen Pfade (Modelle, Embeddings, Audio, …).
4. Die Identität des Clients geht weiter als `X-Inference-Client-Id` (Header, Telemetrie, Policy-Auswahl) und in die Telemetrie des Gateways.
   Der Header allein weist niemanden aus.

Ohne `GATEWAY_SERVICE_KEY_SECRET` ändert sich nichts gegenüber dem Stand vor diesem Nachtrag (Durchleitung wie bisher, `Authorization`
des Clients geht unverändert weiter, eine Eskalation geht ohne Schlüssel hinaus und LiteLLM lehnt sie ab). Das Gateway bleibt damit
in den heutigen Manifesten (`deploy/`, Modus aus) wirkungsgleich, bis der Betreiber den Modus einschaltet. `/_gw/status` zeigt
`settings.service_key_mode`.

## 2. Wie das Gateway die Clients prüft: eigene Schlüsselliste, keine Weitergabe an LiteLLM

**Entscheidung: eigene Liste.** Das Gateway prüft den Schlüssel des Clients selbst. Es fragt LiteLLM nicht.

Begründung:

* LiteLLM läuft hier ohne Datenbank. Dort behandelt die eigene Authentifizierung (`custom_auth`) **jeden** mitgeschickten Schlüssel wie
  keinen: lokale Modelle als Gast, alles andere 401. Eine Rückfrage an LiteLLM („gilt dieser Schlüssel?“) würde für jede Zeichenkette
  „ja“ ergeben und prüfte nichts. Mit dem Dienstschlüssel auf jeder Anfrage wäre das Gateway dann eine offene Weiterleitung auf den
  Dienstzugang ohne Token-Obergrenzen.
* Die Liste hält nur, was die Clients heute schon haben: ihre bisherigen LiteLLM-Schlüssel. Sie müssen nichts umstellen.

**Wo.** `GATEWAY_CLIENT_KEYS_SECRET` nennt eine Datei in `GATEWAY_SECRETS_DIR` (im Cluster ein eingehängtes Secret). Eine Zeile je Schlüssel:

```
# bisherige LiteLLM-Schlüssel der Clients
sk-...                       # n8n
sha256:<64 Hexzeichen>       # ein Schlüssel, der nur als Digest abgelegt ist
```

Leerzeilen und `#`-Kommentare werden übergangen, Einträge unter 16 Zeichen und ungültige Digest-Zeilen ebenso. Die Datei folgt den Regeln
aller Geheimnisse des Gateways: normale Datei, höchstens 4 096 Bytes, **nicht für Gruppe oder andere lesbar** (`chmod 600`),
sonst passt kein Eintrag (fail-closed). Der Vergleich läuft in konstanter Zeit über SHA-256-Digests und über alle Einträge ohne
vorzeitigen Abbruch. Schlüssel stehen nie in Log, Metrik, Fehlermeldung oder Statusseite.

**Zweiter Weg hinein.** Ein Client, der eine Eskalation oder ein anderes Recht anfragt, sendet im `Authorization`-Header sein
Policy-Token (`token_secret` seiner Policy, `docs/opt-out.md`). Das gilt ebenfalls als Ausweis, aber nur zusammen mit der passenden
`X-Inference-Client-Id`: das Token eines Clients weist niemanden aus, der sich als anderer Client meldet. Das Token geht nie weiter.

**Was nicht ausweist:** `X-Inference-Client-Id` allein, der Dienstschlüssel selbst (er steht nicht in der Liste), der Master-Key
von LiteLLM, `Bearer none`, ein leerer oder fremder Schlüssel. Ohne `GATEWAY_CLIENT_KEYS_SECRET` (oder mit unbrauchbarer Datei)
weisen nur Policy-Tokens aus.

**Rechte bleiben getrennt.** Die Schlüsselliste gibt Zugang zum Gateway, sonst nichts. Eskalation, externe Abrufe und das abliterierte
Modell brauchen weiter das Policy-Token und die Policy-Freigabe; restricted-Sperre, confidential-Sperre und die Standardablehnung der Cloud-Eskalation
sind unberührt (der Ausweis wird davor geprüft und kann nichts davon öffnen).

Ein Nebeneffekt, den der Betreiber kennen sollte: Clients, die heute **ohne** Schlüssel oder mit einem beliebigen Platzhalter
(`Bearer none`, n8n-Instance-AI) über das Gateway gehen, bekommen im Dienstschlüsselmodus 401. Sie brauchen einen Eintrag in der Liste
oder gehen weiter direkt an LiteLLM (Gastzugang, mit Obergrenzen). Das ist Absicht: Der Dienstzugang ohne Obergrenzen ist kein Gastzugang.

## 3. Fehlt das Secret: das Gateway sperrt (fail-closed)

**Entscheidung: sperren statt durchreichen.** Ist der Dienstschlüsselmodus eingeschaltet, aber der Schlüssel nicht brauchbar, beantwortet
das Gateway **jede** Anfrage eines ausgewiesenen Clients mit `503 service_key_unavailable` (`Retry-After: 30`) und sendet nichts an LiteLLM.

Begründung:

* Durchreichen mit dem Schlüssel des Clients würde den Verkehr **stillschweigend** wieder unter die Token-Obergrenzen von LiteLLM
  stellen. Das widerspricht dem Grundsatz „keine Token-Caps im Datenpfad“, und der Fehler zeigte
  sich erst als abgeschnittene Antworten, nicht als Fehlermeldung. Eine Sperre fällt sofort auf.
* Der Schlüssel des Clients soll nie nach LiteLLM gehen; jede Rückfalllösung hätte genau das getan.
* Die Sperre öffnet nichts: sie ist kein Schlüsselfehler, den ein Client ausnutzen kann. Wer sich nicht ausweist, bekommt weiter 401
  und erfährt nichts über den Zustand des Secrets.

„Nicht brauchbar“ heißt: Datei fehlt, ist nicht lesbar, ist für Gruppe oder andere lesbar, ist kürzer als 32 Zeichen (LiteLLM ignoriert
kürzere Schlüssel, der Verkehr wäre dort dann Gast mit Obergrenzen) oder enthält etwas anderes als sichtbare ASCII-Zeichen ohne Leerzeichen
(der Wert wird zum Header). Die Datei wird je Anfrage gegen ihre Dateimerkmale geprüft; ein später angelegtes oder rotiertes Secret gilt
ohne Neustart. Beim Start steht das Problem im Startbericht (`token_problems`) und in `tokens.unusable_secrets`.

Ist der Modus **aus** (Einstellung nicht gesetzt), ist das Verhalten das bisherige. Das ist eine ausdrückliche Betriebsentscheidung und
kein Zustand „Secret fehlt“; sie erhöht keine Rechte, der Verkehr bleibt Gastverkehr mit Obergrenzen.

Fällt der Schlüssel auf einer Seite aus (nur das Gateway oder nur LiteLLM bekam das neue Secret), erkennt LiteLLM den Dienst nicht
und behandelt die Anfrage als Gast mit Obergrenzen: das ist eine Verschlechterung, nie ein weiterer Zugang (geprüft mit einem Vertragstest gegen
LiteLLM, der nicht Teil dieses Repositorys ist).

## 4. Einstellungen

| Variable | Bedeutung |
|---|---|
| `GATEWAY_SERVICE_KEY_SECRET` | Name der Datei mit dem Dienstschlüssel (Secret `gateway-service-key`, Schlüssel `service-key`). Setzt den Modus an. |
| `GATEWAY_CLIENT_KEYS_SECRET` | Name der Datei mit der Schlüsselliste der Clients. Nur zusammen mit dem Dienstschlüssel erlaubt (Startfehler sonst). |

Beides sind Dateinamen in `GATEWAY_SECRETS_DIR`, keine Pfade. Der Wert desselben Dienstschlüssels liegt in LiteLLM als
`GATEWAY_CLOUD_SERVICE_KEY` (Secret `gateway-service-key`); beide Seiten müssen denselben Wert haben.
Rotation: Secret austauschen, LiteLLM neu starten (liest beim Start), das Gateway liest die Datei von selbst neu. Bis beide Seiten
übereinstimmen, gilt der Absatz zuvor (Gast mit Obergrenzen).

## 5. Fehlerantworten

| Lage | Status | `error.code` | `retryable` |
|---|---|---|---|
| kein, falscher oder fremder Schlüssel | 401 (`WWW-Authenticate: Bearer`) | `client_key_required` | nein |
| Dienstschlüssel nicht brauchbar | 503 (`Retry-After: 30`) | `service_key_unavailable` | ja |

Beide mit `X-Request-Id` wie alle Fehler des Gateways. Log: `auth_rejected` (Grund `no_key` oder `unknown_key`, kein Schlüssel) und
`service_key_unavailable`; Zähler `gw_auth_rejected_total{reason}`.

## 6. Grenzen und offene Punkte

* **Cloud-Namen auf Nicht-Chat-Pfaden.** Auf `POST /v1/chat/completions` lehnt die Opt-out-Schicht Cloud-Namen im Feld `model` ohne Eskalation
  ab (403, Liste: `cloud.models` der Policy und `cloud_models`). Auf anderen Pfaden (Embeddings, Audio, `responses`, …) liest das
  Gateway den Body nicht (Streaming, byteneutral), und der Dienstschlüssel öffnet dort in LiteLLM die Cloud-Allowlist
  `GATEWAY_CLOUD_MODELS`. Vorher hielt der Client-Schlüssel diese Namen mit 401 draußen. **Folge:** `GATEWAY_CLOUD_MODELS` darf nur die
  Eskalationsziele enthalten (Chat-Modelle), und jeder Name darin muss in der Policy unter `cloud_models` stehen. Solange die Allowlist
  leer ausgeliefert wird (J-2 offen), ist das ohne Wirkung. Ein Betriebsmerkblatt für J-2 sollte das als Pflicht führen.
* **Eigene Aufrufe des Gateways** (Urteil der Tragfähigkeitsprüfung `essential_url`, Embeddings `embed_url`) laufen über eigene Clients mit eigenen
  Zielen und tragen den Dienstschlüssel nicht. Sie sind nicht „Anfragen von Clients“ und setzen ihre Grenzen selbst. Falls sie auf LiteLLM zeigen
  und die Ausnahme von den Obergrenzen brauchen, ist das ein eigener kleiner Schritt.
* Die Manifestentwürfe in `deploy/` schalten den Modus nicht ein (der Test dort hält `service_key_secret` auf `None`). Einschalten heißt:
  Secret `gateway-service-key` und die Schlüsselliste als Secret einhängen, beide Variablen setzen. Das ist Sache des Betreibers.

## 7. Tests

* `tests/test_service_key_mode.py` (Gateway gegen die Engine-Attrappe): Schlüssel ersetzt auf allen Pfaden, auch bei Wiederholung des JSON-Wächters;
  401 in 12 Varianten; 503 in 6 Varianten des unbrauchbaren Dienstschlüssels; Policy-Token nur mit passender Kennung; Digest-Einträge;
  Parsen der Liste; Modus aus ändert nichts; kein Schlüssel in Log und Status.
* Die Vertragstests gegen ein echtes LiteLLM (Rollenlimit nur über das Gateway aufgehoben, 401 ohne Listenschlüssel, 503 bei
  fehlendem Dienstschlüssel, Cloud-Name bleibt 403) laufen gegen die eigene LiteLLM-Konfiguration und sind nicht Teil dieses Repositorys.

```
python3 -m pytest
```
