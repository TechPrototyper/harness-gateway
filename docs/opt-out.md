# Opt-out-Protokoll des Gateways

Für Autoren von Clients (Hermes, n8n-Flows, Evals, eigene Skripte). Die Architektur steht in
`DESIGN.md`, Abschnitt (d). Diese Seite sagt, was ein Client senden kann, was er zurückbekommt
und was er nie bekommt.

**Kurzfassung:** Ein Client muss nichts tun. Ohne Header und ohne Body-Feld gilt seine Policy.
Wer die Verarbeitung des Gateways nicht will, schickt `X-Gateway-Bypass: all`. Wer einzelne
Stufen nicht will, schaltet sie mit `X-Gateway-Disable` ab. Rechte (Cloud, externe Abrufe, das
abliterierte Modell) gibt es nur mit Client-Token.

## 1. Header

| Header | Werte | Wirkung |
|---|---|---|
| `X-Gateway-Bypass` | `all` | gesamte Verarbeitung aus; es bleibt der Transportkern |
| `X-Gateway-Disable` | Liste aus `inject`, `protocol`, `route`, `toolguard`, `jsonguard`, `loopguard`, `heartbeat` | einzelne Stufen aus |
| `X-Gateway-Enable` | dieselben Namen | Stufen an, die für den Client sonst aus sind; nur, was die Policy erlaubt (`may_enable`) |
| `X-Gateway-Session` | freie Kennung, 1 bis 128 Zeichen, keine Steuerzeichen | Sitzungsschlüssel für Ledger, Stickiness, Pseudonymtabelle |
| `X-Gateway-Escalate` | Name eines Cloud-Modells oder `default` | fordert Cloud-Eskalation an (braucht Recht und Token) |
| `X-Gateway-Unmaskable` | `reject` (Standard), `allow-public` | Verhalten, wenn Pseudonymisierung die Aufgabe zerstört; nur zusammen mit `X-Gateway-Escalate` |
| `X-Gateway-Sensitivity` | `public`, `intern`, `confidential`, `restricted` | kann die Einstufung nur verschärfen; der frühere Name `mandat` wird weiter angenommen und als `confidential` gelesen |
| `X-Request-Id` | `A-Z a-z 0-9 . _ : / = + -`, bis 128 Zeichen | wird übernommen, zurückgegeben und geloggt; ein unbrauchbarer Wert wird durch eine neue Kennung ersetzt |
| `X-Inference-Client-Id` | Kennung aus der Policy | wählt die Client-Policy; ohne oder mit unbekannter Kennung gilt die strengste Policy |
| `Authorization: Bearer <Token>` | Client-Token | nötig für Rechte |

Listen sind kommagetrennt, Groß- und Kleinschreibung zählt nicht, Leerzeichen werden ignoriert.
`X-Gateway-Disable` und `X-Gateway-Enable` dürfen mehrfach vorkommen. Alle anderen Header
dürfen nur einmal vorkommen, sonst gibt es 400.

## 2. Body-Feld `gateway`

Für Clients, die den Body leichter erweitern als die Header setzen (OpenAI-SDK: `extra_body`).
Dieselben Namen, `unmaskable` steht innerhalb von `escalate`:

```python
client.chat.completions.create(
    model="local-main",
    messages=[...],
    extra_body={"gateway": {"disable": ["inject", "route"], "session": "flow-4711"}},
)
```

```json
{"model": "local-main", "messages": [], "gateway": {"bypass": "all"}}
{"gateway": {"escalate": {"model": "default", "unmaskable": "reject"}}}
{"gateway": {"enable": ["protocol"], "sensitivity": "confidential"}}
```

Erlaubte Schlüssel: `bypass`, `disable`, `enable`, `session`, `escalate`, `sensitivity`. Jeder
andere Schlüssel ist ein Fehler. Das Gateway schneidet das Feld aus dem Body, bevor es
weiterleitet. Es verändert dabei nur diese eine Stelle, alle übrigen Bytes bleiben, wie der
Client sie geschickt hat. Der Upstream sieht `gateway` nie, auch nicht bei `bypass`. Kommen
`gateway` oder `model` im Body zweimal vor, ist das ein Fehler (400), weil Gateway und Upstream
sonst verschiedene Werte lesen könnten.

## 3. Vorrang

Für jede Option gilt: **Header vor Body-Feld vor Client-Policy vor globalem Standard.**

* Bei den Stufen entscheidet die Reihenfolge je Stufe. Sagt der Header nichts über `toolguard`,
  entscheidet das Body-Feld, danach die Policy.
* Innerhalb einer Quelle darf eine Stufe nicht zugleich in `Disable` und `Enable` stehen (400).
* `raw-*`-Modellnamen sitzen zwischen der ausdrücklichen Anfrage und der Policy (Abschnitt 6).
* **Sensitivität** ist die Ausnahme: Es gilt die strengste Angabe aus Header, Body-Feld und
  Policy. Eine niedrigere Angabe wird nicht abgelehnt, aber ignoriert (Vermerk
  `sensitivity-lowering-ignored` im Log).
* Rechte, die eine Anfrage verlangt, werden für jede Quelle geprüft, auch wenn ein anderer Wert
  sie überstimmen würde. Nichts wird stillschweigend verworfen.

## 4. Was nicht abschaltbar ist

Transportkern (Keepalive, kein Lese-Timeout, Fehlerereignisse im Stream), Logging ohne Inhalte,
Die restricted-Sperre und die confidential-Sperre sind keine Stufen. Wer sie in `Disable`, `Enable` oder im
Body-Feld nennt (etwa `restricted_lock`), bekommt 400 mit dem Hinweis, dass es Invarianten sind.

Abschalten erweitert nie Rechte:

* `Bypass: all` schaltet auch die Eskalation aus. Verlangt ein Client trotzdem eine
  Eskalation, wird sie unterdrückt (Vermerk `escalation-suppressed-by-bypass`). Hat er das Recht
  dazu nicht, ist es wie sonst ein 403.
* Ein Cloud-Modellname im Feld `model` ohne gewährten Eskalationspfad ist ein 403, auch im
  Bypass. Cloud-Modelle erreicht man nur über `X-Gateway-Escalate`.
* Eine Sitzung mit Taint (lizenzierte Quelle, Rechtsdatenbank-Werkzeug) kann weder eskalieren
  noch extern abrufen. Dasselbe gilt für Clients mit Sensitivität `confidential` oder `restricted`,
  auch wenn der Header die Einstufung erst auf diese Werte anhebt.

## 5. Rechte und Token

Rechte brauchen ein Client-Token. `X-Inference-Client-Id` allein genügt nie.

| Recht | wie angefordert | Voraussetzung |
|---|---|---|
| Cloud-Eskalation | `X-Gateway-Escalate` oder `gateway.escalate` | Policy `cloud.mode: on-request`, Modell in `cloud.models`, Sensitivität höchstens `intern`, keine Taint, Token |
| `allow-public` | `X-Gateway-Unmaskable: allow-public` | zusätzlich `cloud.allow_public: true` |
| abliteriertes Modell | Modellname aus `abliterated_models` (Standard `abl-model`) | Policy `abliterated_model: true`, Token |
| externe Abrufe | über die Policy (`external_fetch`), nicht per Header | Policy, Token, Sensitivität höchstens `intern`, keine Taint |
| Stufe einschalten | `X-Gateway-Enable` | die Stufe ist für den Client an oder steht in `may_enable` |

`default` bei `X-Gateway-Escalate` bedeutet das erste Modell der Liste `cloud.models` des Clients.
`Enable: route` bei einem Client mit `route: pinned` schaltet nur den beobachtenden Modus
`shadow` ein, nie aktives Routing.

Ein Token, das nicht passt, ist für sich kein Fehler. Heutige Clients senden im
`Authorization`-Header den LiteLLM-Schlüssel, und das soll nicht brechen. Nur eine Anfrage, die
ein Recht verlangt, braucht ein gültiges Token. (Im Dienstschlüsselmodus, `docs/dienstschluessel.md`,
prüft das Gateway den Schlüssel schon vor dem Opt-out-Protokoll gegen seine Schlüsselliste und
antwortet sonst mit 401.)

### Fehlerantworten

Alle Fehler haben die Form des übrigen Gateways (`X-Request-Id` im Header und im Body):

```json
{"error": {"message": "gateway: …", "type": "gateway_invalid_option", "code": "unknown_value",
           "request_id": "7f3c…", "retryable": false}}
```

| Status | `type` | `code` | Ursache |
|---|---|---|---|
| 400 | `gateway_invalid_option` | `unknown_value` | unbekannte Stufe, Sensitivität, `unmaskable`- oder Bypass-Wert |
| 400 | | `unknown_key` | unbekannter Schlüssel im Body-Feld |
| 400 | | `invariant_not_configurable` | Transportkern, Logging, restricted- oder confidential-Sperre genannt |
| 400 | | `invalid_value` | falscher Typ, leere Liste, leere oder zu lange Sitzungskennung |
| 400 | | `conflicting_options` | Stufe in `Disable` und `Enable` derselben Quelle |
| 400 | | `unmaskable_without_escalation` | `unmaskable` ohne Eskalationsanfrage |
| 400 | | `duplicate_header`, `duplicate_key` | einfacher Header oder Body-Schlüssel doppelt |
| 400 | | `invalid_json` | Body ist kein gültiges JSON-Objekt (UTF-8, ohne BOM) |
| 403 | `gateway_forbidden` | `token_required` | Recht verlangt, aber kein gültiges Token |
| 403 | | `right_not_granted` | die Policy gewährt das Recht nicht oder nicht für dieses Modell |
| 403 | | `escalation_locked` | confidential- oder restricted-Sperre, Taint |
| 403 | | `cloud_model_without_escalation` | Cloud-Modellname im Feld `model` ohne Eskalationspfad |
| 403 | | `stage_not_enableable` | `Enable` für eine Stufe, die die Policy nicht freigibt |

## 6. Besondere Fälle

**`Bypass: all`.** Inject, Protocol, Route, Toolguard, Jsonguard und Eskalation sind aus, das
Modell bleibt, wie es der Client genannt hat. Der Upstream-Body ist bytegleich zur Anfrage (ohne
ein etwaiges `gateway`-Feld). Der Heartbeat bleibt, wie er für den Client konfiguriert ist, denn
er gehört zum Verhalten des Streams; abschalten geht mit `Disable: heartbeat`. Die Antwort
enthält kein `gateway`-Erweiterungsfeld.

**`raw-*`-Modellnamen.** Sie bedeuten `Disable: inject, protocol, route`. Die Wächter
(`toolguard`, `jsonguard`, `loopguard`) bleiben dort ebenfalls aus. Eine ausdrückliche Anfrage mit
`Enable` hat Vorrang, soweit die Policy sie erlaubt. `heartbeat` bleibt unberührt. Ein Name, der
`raw` nur enthält (`my-raw-model`), ist kein Durchreichname.

**Sensitivität.** Die Einstufung eines Clients lässt sich per Header nur anheben. Wer auf
`confidential` oder `restricted` anhebt, schließt damit Cloud und externe Abrufe für diese Anfrage aus.

## 7. Rückmeldung an den Client

Antwort-Header, vor dem ersten Byte bekannt:

```
X-Request-Id: 7f3c…
X-Gateway-Applied: route=pinned; protocol=on; inject=2 (skip-redundant=1); toolguard=armed
X-Gateway-Model: local-backend-gpu-b-high
```

`X-Gateway-Applied` nennt immer `route`, `protocol`, `inject` und `toolguard`. `jsonguard=off`
und `heartbeat=off` stehen nur da, wenn sie aus sind. `loopguard=observe` bzw. `loopguard=enforce` nennt den Modus des
Loop-Wächters für diese Anfrage, `loopguard=off` steht, wenn die Stufe aus ist (`docs/loop-waechter.md`). `escalate=<Modell>` steht bei einer
gewährten Eskalation, im Bypass steht `bypass=all`. Die Zahl bei `inject` nennt die eingefügten Passagen
(`inject=0`: die Stufe lief, es wurde nichts eingefügt); `inject=on` steht nur, wo die Stufe das Ergebnis nicht
meldet. `protocol=on` heißt: der Arbeitsprotokoll-Block steht in der System-Nachricht (AP-10). Bei einer
gewährten Eskalation laufen weder Protokoll noch Injektion (DESIGN.md (b), Schritt 5).

Nachträglich Bekanntes steht im Erweiterungsfeld `gateway` neben `usage`, im Antwort-Body bzw.
im letzten Stream-Chunk, nie in `content`:

```json
"gateway": {"toolguard": {"repairs": 1, "retries": 0}, "attempts": 1, "escalated": false}
```

`toolguard` fehlt, wenn der Tool-Wächter aus war. Im Bypass gibt es das Feld nicht.

## 8. Für Betreiber

* Tokens liegen als Datei im Secrets-Verzeichnis (`GATEWAY_SECRETS_DIR`, Standard
  `~/.config/harness-gateway/secrets`), Dateiname gleich `token_secret` der Policy, Rechte `0600`, mindestens
  16 Zeichen. Eine fehlende, zu kurze oder für Gruppe oder Andere lesbare Datei gilt nie als
  Treffer: Der Client bekommt dann keine Rechte. `TokenStore.audit(policy)` listet solche Fälle
  für den Startbericht.
* Zwei optionale Schlüssel der Policy: `abliterated_models` (Namen, die das Recht
  `abliterated_model` brauchen, Standard `[abl-model]`) und `cloud_models` (weitere Cloud-Namen,
  die nie über das Feld `model` erreichbar sein sollen; alle `cloud.models` der Clients zählen
  ohnehin dazu).
* Die `X-Gateway-*`-Header sind für das Gateway bestimmt. Der Transportkern soll sie nicht an
  LiteLLM weiterreichen (`gateway.optout.strip_protocol_headers` liefert die Liste). Ob das
  Client-Token im `Authorization`-Header weitergereicht wird, entscheidet der Transportkern
  (AP-02, AP-17); diese Seite legt es nicht fest.
