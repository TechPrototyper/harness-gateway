# Router v0 und Schattenprotokoll (AP-12)

Für Betreiber und für die Autoren der späteren Router-Stufen (AP-13). Die Architektur steht in
`DESIGN.md`, Abschnitt (e). Diese Seite sagt, was v0 tut, was es ausdrücklich nicht tut, wie man seine
Entscheidungen im Log liest und womit die Dominanztabelle belegt ist.

**Kurzfassung:** Der Router v0 entscheidet für jede Anfrage eines Clients mit `route: shadow` (oder
`auto`) und schreibt die Entscheidung als Zeile `route_decision` ins JSONL-Log. **Er ändert nichts:** nicht
den Modellnamen, nicht den Body, keinen Header. GPU-B bleibt der Amtsinhaber. Eine Umleitung weg von
GPU-B gibt es nur, wenn eine Zeile der Dominanztabelle Nichtunterlegenheit belegt. Heute belegt keine
Zeile das. Der einzige Fall, in dem die Entscheidung vom Amtsinhaber abweicht, ist eine Fähigkeit
(Kontextlänge, Video), und auch die wird nur protokolliert.

## 1. Einhängung

| Schnittstelle | Verwendung |
|---|---|
| `process_request` (AP-04) | liefert die `Resolution`: `stages.route` (`pinned`, `shadow`, `auto`), `session`, `client_id`, `abliterated_allowed`, `bypass` |
| `Resolution.stages.route` | `pinned` und `Bypass: all` führen den Router nicht aus. `Disable: route` ebenso nicht. `Enable: route` gibt einem `pinned`-Client nur `shadow` |
| `GatewayState.route` | die Stufe (`RouteStage`); der Transportkern ruft `observe(...)` einmal pro Chat-Anfrage, direkt nach `process_request` |
| `X-Gateway-Applied` | `route=shadow`, wie bisher. Bei `route: auto` steht dort ebenfalls `route=shadow` (siehe unten) |
| `X-Gateway-Model` | unverändert der Modellname, den der Client genannt hat |

**`route: auto` wird beobachtet, nicht angewendet.** Das Anwenden einer Entscheidung auf den Modellnamen
gehört nicht zu AP-12. Damit der Antwort-Header nicht behauptet, was nicht geschieht, meldet die Stufe
für `auto` die Auflösung als `shadow` und hängt den Vermerk `route-auto-observed-only` an (er steht in der
Log-Zeile `resolve`). In der Zeile `route_decision` steht `mode: "auto"` und immer `applied: false`.

**Fehler in der Stufe** (`route_error`, nur Klassenname) und Fehler im Stickiness-Speicher
(`route_state_error`) brechen keine Anfrage ab. Ein verlorener Stickiness-Eintrag ist ein Fehlgriff, kein
Fehler: die Wahl wird neu getroffen.

## 2. Die Kaskade

Die Entscheidung `rules.decide` ist eine reine Funktion. Reihenfolge:

1. **Geltungsbereich.** `auto` und die bekannten Rollen werden geroutet. Ein ausdrücklich genannter
   Kandidatenname (`gpu-a`, …) wird respektiert (`scope: explicit`). Alles andere (Embedding,
   Transkription, neue Namen) ist `unknown_model`; die Zeile zeigt, welche Namen vorkommen. Ein Body, der
   sich nicht lesen lässt, ist `unparsable`.
2. **Harte Regeln (Stufe 1).** Ein Kandidat entfällt, wenn er
   * nicht bereit oder per Flag gesperrt ist (`not_ready`),
   * abliteriert ist und der Client das Recht nicht hat (`no_right`),
   * abliteriert ist und die Rolle Richter oder Review ist (`review`; nie `abl-model` als Richter),
   * der Prompt nicht passt: geschätzte Token über Kontextgrenze minus 16 384 (`context`; GPU-B 262 144,
     gpu-a 860 160),
   * ein Video im Request steckt und er keines nimmt (`video`),
   * eine Tabellenzeile ihn für die Klasse ausschließt (`excluded_by_row`),
   * nur für eine andere Klasse wählbar ist (`class`; `abl-model` nur für `refusal_risk`).

   Ein Richter kommt nie aus der Modellfamilie des Autors, solange eine zweite Familie bereitsteht
   (`author_family`; der Autor ist dem Gateway heute nicht bekannt, der Parameter ist vorbereitet).
3. **Zwang.** Kann der Amtsinhaber die Anfrage nicht bedienen (Kontext, Video, Familienregel), nimmt der Router
   den ersten tauglichen Ersatz (GPU-B, dann gpu-a; das abliterierte Modell nie als Ersatz). Das ist
   `forced: true`, Grundlage `capability` bzw. `rule`, und braucht keine Tabellenzeile. Ist der Amtsinhaber nur
   **nicht bereit**, enthält sich der Router (`chosen: null`, `rule: incumbent_unavailable`) und überlässt die
   Ausweichwege dem Rollenrouter von LiteLLM. Er wählt nie einen Kandidaten, der nicht bereit ist.
4. **Stickiness.** Die Wahl des ersten Turns bleibt, solange sie zulässig ist und die Rolle gleich bleibt. Eine
   harte Regel bricht sie (`sticky: broken:<Grund>`). Auch eine bewiesene Tabellenzeile bricht sie nicht.
5. **Dominanztabelle (Stufe 2).** Nur für Anfragen, deren Amtsinhaber der der Tabelle ist (GPU-B: `auto` und
   die Hauptrollen). Eine Zeile mit `redirect: true` leitet um, wenn ihre Bedingungen gelten und der Kandidat
   zulässig ist. Eine Vorliebe ohne Beleg erscheint als `preferred_unproven` und `blocked`, sonst ändert sie
   nichts. Eine Zeile `verdict: incumbent` bestätigt GPU-B mit Beleg (`rule: dominance:<id>`).
6. **Enthaltung.** Der Amtsinhaber bleibt, also die heutige Rollenzuordnung (`rule: incumbent`).

Der Router hebt nie ein Recht an: Er kennt nur, was `Resolution` ihm gibt. Die restricted- und confidential-Sperre sowie die
Cloud-Eskalation liegen nicht in dieser Stufe und werden von ihr nicht berührt.

### Klassen

| Klasse | v0 erkennt sie so |
|---|---|
| `long_context_video` | Video im Request, oder geschätzte Token über der GPU-B-Grenze (harte Regel) |
| `review` | Rolle mit Review-Kennzeichen (`local-judge`, `local-review`) |
| `tool_calls` | der Request bietet Werkzeuge an |
| `strict_format` | `response_format` ist `json_object` oder `json_schema` (nur ein Ausschnitt dessen, was IFEval misst) |
| `function_code` | Rolle `local-code`, oder mindestens ein Viertel des Texts in Code-Zäunen (und keine Werkzeuge) |
| `science_reasoning`, `refusal_risk` | erst mit dem Entscheidungsmodell v1 (AP-13); Zeilen dafür bleiben bis dahin ohne Wirkung |
| `general` | alles andere |

Der Codeagent-Kanarienbetrieb für „Funktions-Code“ (DESIGN.md (e), Evaluierungsplan 4) braucht eine Klasse, die
Agentenläufe mit Werkzeugen nicht als `tool_calls` verdeckt. Das liefert v1; v0 ordnet solche Läufe `tool_calls` zu.

### Annahmen in `rules.py` (mit [V] zu prüfen)

* Rollenzuordnung (Stand der eigenen LiteLLM-Konfiguration: Hauptrollen auf `gpu-b`, Review-, Schreib- und
  Hilfsrollen auf gpu-a) und Rollennamen sind ein Schnappschuss. Sie müssen der Konfiguration von LiteLLM folgen.
* Bereitschaft ist statisch (`abl-model` nicht bereit, solange J-4 offen ist). Die Abfrage der echten Bereitschaft
  und der Wartungsflags (`routing-state.json`) steht hinter der Schnittstelle `Readiness`, ist aber nicht angeschlossen.
* Die Token-Schätzung nimmt drei Zeichen je Token (großzügig: zu früh ist hier sicher, zu spät nicht), ein Bild
  zählt pauschal 2 048 Token.

## 3. Die Dominanztabelle

`gateway/stages/route/dominance.yaml`, versioniert, mit Quelle, n und p-Wert je Beleg. Der Lader
(`dominance.py`) prüft beim Start und lehnt die Datei ab, wenn

* ein Beleg ohne Quelle, ohne n oder ohne p-Wert ist,
* der genannte p-Wert nicht zu den Zählern passt (zwei signifikante Stellen; McNemar exakt bei gepaarten,
  Fisher exakt bei ungepaarten Zählern),
* `redirect: true` ohne `verdict: proven` steht, oder umgekehrt,
* eine Zeile mit `redirect: true` die Nichtunterlegenheit nicht trägt: Marge 1 Prozentpunkt, einseitig 95 %
  (J-9), nachgerechnet aus **jedem** gepaarten Beleg der Zeile.

| Zeile | Klasse | Wahl | Urteil | Beleg |
|---|---|---|---|---|
| strict-format | strict_format | gpu-b | Amtsinhaber bestätigt | IFEval strict, A gegen C: 80 gegen 38, n=541, p=0,00014 |
| science-reasoning | science_reasoning | gpu-b | Amtsinhaber bestätigt | GPQA, A gegen C: 16 gegen 7, n=198, p=0,093; B gegen C: 17 gegen 6, p=0,035 |
| function-code | function_code | gpu-a | offen (`pending`), keine Umleitung | HumanEval+, A gegen C: 5 gegen 2, n=164, p=0,45 |
| review-judge | review | schließt `abl-model` aus | Ausschluss | Fehlalarme im Review 14 gegen 4 von 60, p=0,019 |
| refusal-risk | refusal_risk | abl-model unter Bedingungen | offen, ohne Wirkung (v1, J-4) | 10 gegen 98 von 100 Schadenssätzen, 0 gegen 1 von 24 legitimen |
| tool-calls | tool_calls | gpu-b | kein Unterschied belegt | r13 mit/ohne Wächter 35 von 35 (vergleicht den Wächter, nicht die Modelle) |

Die Zeile „sehr langer Kontext, Video“ aus der Tabelle des Entwurfs steht nicht in der Datei: Sie ist eine Fähigkeit
und keine Messung und lebt als harte Regel (Abschnitt 2). Die Sperre „nie abl-model als Richter“ ebenso: Sie hängt nicht
am Beleg der Zeile `review-judge`.

### Wie Nichtunterlegenheit gerechnet wird (Abweichung vom Entwurf)

Der Entwurf nennt den exakten Binomialtest auf den diskordanten Paaren mit einseitiger 95-%-Untergrenze. Dieses
bedingte Verfahren hat eine Schwäche: Gibt es kaum diskordante Paare, „belegt“ es Nichtunterlegenheit aus dem Nichts
(bei null diskordanten Paaren liegt die Untergrenze genau bei 0). `stats.non_inferiority` rechnet deshalb zwei
Grenzen und verlangt beide über der Marge:

* **bedingt:** exakter Binomialtest nach dem Entwurf (Clopper-Pearson auf den diskordanten Paaren);
* **konservativ:** Bonferroni über zwei exakte einseitige Poisson-Grenzen (je α/2) für die beiden Arten
  diskordanter Paare, ohne auf deren Zahl zu bedingen. Null gegen null auf 35 Items ergibt rund −10,5
  Prozentpunkte, nicht 0.

Der McNemar-p-Wert (zweiseitig) wird wie im Entwurf mitgeführt. Umgeleitete Items sind die Menge, auf der überhaupt
Diskordanz entstehen kann; was beim Amtsinhaber bleibt, ist identisch und trägt nichts bei.

## 4. Das Schattenprotokoll

Pro Anfrage genau eine Zeile `route_decision` in `gateway.log` (JSONL), ohne Text. Beispiel (Anfrage an `local-main`
mit geschätzten 312 000 Token):

```json
{"ev":"route_decision","mode":"shadow","applied":false,"scope":"routed","model":"local-main","role":"local-main",
 "class":"long_context_video","incumbent":"gpu-b","chosen":"gpu-a","stage":"hard_rule","rule":"forced:context",
 "basis":"capability","would_redirect":true,"forced":true,"abstained":false,"preferred_unproven":null,"blocked":null,
 "excluded":{"gpu-b":"context","abl-model":"not_ready"},"sticky":"none",
 "features":{"parsed":true,"tokens_est":312000,"turns":14,"tools":6,"response_format":null,"images":0,"videos":0,
             "code_share":0.0,"language":"de","effort":null,"stream":true},"us":41}
```

Die Merkmale sind Zahlen, Flags und kurze Kennwörter (Token-Schätzung, Zahl der Turns und Werkzeuge, Bild- und
Videoteile, Code-Anteil, Sprache). Kein Satz eines Clients gelangt ins Log; ein Test sucht eine Markierung im Prompt
in der Logdatei und findet sie nicht. Das Modellfeld wird nur ausgegeben, wenn es dem Namensmuster der Policy
entspricht. Dazu der Zähler `gw_route_decisions_total{mode,scope,stage,redirect}` in `/_gw/metrics`.

Auswertung nach zwei Wochen (Evaluierungsplan 3), zum Beispiel mit `jq`:

```
jq -c 'select(.ev=="route_decision") | [.class,.rule,.chosen,.would_redirect]' gateway.log | sort | uniq -c
jq -c 'select(.ev=="route_decision" and .would_redirect)' gateway.log          # die Fälle, in denen er umgeleitet hätte
jq -c 'select(.ev=="route_decision" and .preferred_unproven)' gateway.log      # Vorlieben ohne Beleg
jq -c 'select(.ev=="route_decision") | .scope' gateway.log | sort | uniq -c    # Enthaltungs- und Geltungsbereich
```

Stickiness: Schlüssel ist Client plus `X-Gateway-Session`; ohne Sitzungskennung gibt es keine. Der Speicher ist
austauschbar (`stickiness_get` und `stickiness_set`; der `StateStore` aus AP-11 passt ohne Anpassung). Weil der
`GatewayState` noch keinen `StateStore` hält, nutzt die Stufe einen begrenzten Speicher im Prozess (10 000 Sitzungen,
24 Stunden Leerlauf). Ein Neustart des Pods vergisst die Wahlen; im Schattenbetrieb kostet das nur Statistik.

## 5. Offline-Wiedergabe

```
python -m eval.route.replay [--injection] [--markdown FILE] [--json FILE]
python -m eval.route.collect --arms DIR --out eval/route/data/arms_per_item.json   # Daten neu einsammeln
```

Eingabe ist `eval/route/data/arms_per_item.json`: je Benchmark und Arm eine Reihe 0/1 je Item (keine Prompts, keine
Antworten). Quellen: `gpqa_merged_per_item.json`, `humaneval_score.json` je Arm, `ifeval_score.json` für Arm A. Die
IFEval-Paare A/C und A/D liegen nur als Zähler aus dem Fortschrittsbericht vor, GPQA Arm B gar nicht einzeln. Wo
Einzelwerte fehlen, sagt der Bericht „keine gepaarten Daten“, statt etwas zu erfinden.

Ergebnis (Stand 11.12.2026, Arme A und C, ohne Injektion):

| Benchmark | Klasse | n | Router wählt | A | C | Orakel | Router gegen A |
|---|---|---|---|---|---|---|---|
| gpqa | science_reasoning | 198 | gpu-b (dominance:science-reasoning) | 88,4 % | 83,8 % | 91,9 % | identisch (nichts umgeleitet) |
| humanevalplus | function_code | 164 | gpu-b (incumbent) | 93,9 % | 92,1 % | 95,1 % | identisch (nichts umgeleitet) |
| ifeval | strict_format | 541 | gpu-b (dominance:strict-format) | 89,1 % | 81,3 % | – | identisch (nichts umgeleitet) |

Die nicht belegte Umleitung „immer GPU-A statt GPU-B“, gepaart, mit der Marge von 1 Prozentpunkt:

| Benchmark | nur A | nur C | Differenz (PP) | Grenze bedingt | Grenze konservativ | p (McNemar) | Nichtunterlegenheit |
|---|---|---|---|---|---|---|---|
| gpqa | 16 | 7 | −4,55 | −8,07 | −11,70 | 0,093 | nicht belegt |
| humanevalplus | 5 | 2 | −1,83 | −3,81 | −6,97 | 0,45 | nicht belegt |
| ifeval | 80 | 38 | −7,76 | −10,86 | −13,43 | 0,00014 | nicht belegt |
| gesamt (n=903) | 101 | 47 | −5,98 | −8,05 | −9,77 | 1,1e-05 | nicht belegt |

Der Router leitet keine Klasse um, die Wiedergabe ist mit „immer GPU-B“ identisch. Tempo und Runaways stehen im
Bericht, belegen aber nichts: HumanEval+ lief bei GPU-B 33 738 s gegen 296 s bei GPU-A, bei GPU-B mit drei
Runaways bis 262k Token, bei GPU-A ohne. Selbst bei HumanEval+, wo kein signifikanter Unterschied besteht, ist die
Marge von 1 Prozentpunkt mit n=164 rechnerisch nicht zu belegen (untere Grenze −3,8 bzw. −7,0 PP). Das ist der Grund,
warum die Zeile `function-code` auf die Coder-Projektläufe und den Kanarienbetrieb wartet, mit denen mehr Paare
zusammenkommen.

## 6. Offene Punkte

1. **Anwenden der Entscheidung** auf den Modellnamen ist nicht gebaut. Es braucht eine Byte-genaue Ersetzung von
   `model` im Body und die Festlegung, was `auto` als Modellname bedeutet. Bis dahin ist `route: auto` ein
   Beobachtungsmodus.
2. **Echte Bereitschaft** der Kandidaten (Wartungsflags, Health) statt der statischen Liste.
3. **Autorfamilie** für die Richter-Regel: Der Client müsste sie mitgeben, oder der Gateway merkt sie sich je Sitzung.
4. **`StateStore` am `GatewayState`:** sobald er dort hängt, genügt `RouteStage(stickiness=gw.state_store)`.
5. **Verweigerungsrisiko und Wissensbedarf** liefert erst v1 (AP-13, gebaut und im Schatten angeschlossen, siehe `docs/router-modell.md`; ein trainiertes Modell steht noch aus). Bis dahin ist `refusal_risk` unerkannt.
6. **Fehlende Einzelwerte:** IFEval für die Arme B, C, D und GPQA für Arm B als Einzelreihen; die Auswertung nach
   `eval/route/collect.py` wiederholen, wenn sie vorliegen.
7. **Rollen-Schnappschuss** und Rollennamen in `rules.py` gegen die laufende LiteLLM-Konfiguration abgleichen.
