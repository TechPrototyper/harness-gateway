# Private Konfiguration lizenzierter Quellen mit Nutzungsbeschränkung

Die Klasse `restricted` (Sensitivität) und der Sitzungs-Taint `restricted` schützen lizenzierte Quellen mit
Nutzungsbeschränkung (DESIGN.md (f), „restricted-Sperre“). Welche Werkzeuge, Quellen-IDs, Herkunftsmarken und
Fingerabdruck-Indizes dazugehören, steht **nicht im Repo**. Es gibt nur diesen Ladepunkt und das Schema.

## Ort und Rechte

* Einstellung `GATEWAY_RESTRICTED_SOURCES_FILE`, Standard `~/.config/harness-gateway/restricted-sources.yaml`.
* Eine reguläre Datei (kein Symlink), Besitzer ist der Benutzer, unter dem das Gateway läuft, Modus **0600**.
* Der Pfad liegt nie unter dem System-tmp. Die Datei wird beim Start einmal gelesen.

## Schema (Version 1)

```yaml
version: 1                      # Pflicht, genau 1
tool_patterns: [<Muster>]       # fnmatch-Muster für Werkzeugnamen (Groß-/Kleinschreibung zählt)
source_ids: [<Quellen-ID>]      # wie der Wissensadapter sie meldet; Treffer im Anfragetext (ohne Groß-/Kleinschreibung)
provenance_marks: [<Marke>]     # wörtliche Marke, die Passagen tragen; Treffer im Anfragetext (ohne Groß-/Kleinschreibung)
fingerprint_index: <Pfad>       # optional; absoluter Pfad der Index-Datei, sie muss existieren
```

Regeln: unbekannte und doppelte Schlüssel, falsche Typen, leere oder doppelte Einträge, Einträge über 256 Zeichen,
mehr als 1000 Einträge je Liste und Dateien über 1 MiB machen die Datei ungültig. Mindestens eine der drei Listen
muss einen Eintrag haben. Eine Datei, die nichts schützt, ist ungültig.

## Wirkung

| Lage | Folge |
|---|---|
| Datei gültig, Anfrage ohne Treffer | wie bisher |
| Werkzeug mit passendem Namen in `tools`, `tool_calls` oder als Name einer Nachricht | Anfrage gilt als mit Taint behaftet |
| Quellen-ID oder Marke im Nachrichtentext | Anfrage gilt als mit Taint behaftet |
| Datei fehlt, falscher Besitzer oder Modus, nicht lesbar, ungültig | **fail-closed**: jede Anfrage gilt als mit Taint behaftet |
| Body nicht als JSON-Objekt lesbar | gilt als mit Taint behaftet („unbekannt heißt Ablehnung“) |

Mit Taint behaftete Anfragen können nicht in die Cloud eskalieren (403 `escalation_locked`) und lösen keinen externen
Abruf aus. Normale lokale Anfragen laufen weiter. Der Zustand steht ohne Werte und ohne Pfad in der Startmeldung
(`restricted_sources`, nur Zähler und Grund), im Log (`restricted_taint` mit einem Grundkennzeichen) und unter
`/_gw/status`. Der Inhalt der Datei wird nie geloggt.

Die Datei legt der Betreiber selbst an. Das Repo enthält keine Beispielwerte, die auf eine echte Quelle verweisen;
die Tests benutzen erfundene Werte.
