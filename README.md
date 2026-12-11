# harness-gateway

*English first; a short German version follows below.*

A small, independent, local-first gateway ("harness") that sits in front of an OpenAI-compatible proxy such as
[LiteLLM](https://github.com/BerriAI/litellm). Clients keep talking the OpenAI chat API; the gateway adds transport
hardening, guards and optional enrichment, and passes everything else through unchanged.

This is the first step of a private project, built on my own hardware in my own time. It is not a product and is not
affiliated with any employer or vendor. Most of it is tested against local stubs only; runs against real models are
still pending (see "Status").

## What is in the code

* **Transport core.** Streams every `/v1/*` call without buffering, never sets a read timeout (only a connect timeout),
  TCP keepalive on every socket, every SSE stream ends either with `[DONE]` or with an explicit error event, HTTP 502
  before the first byte, drain on SIGTERM, a content-free JSONL log and Prometheus metrics.
* **Watchdog.** Alert-only rules STALL, NOBYTES, RUNAWAY and UPSTREAM inside the process, as a Prometheus rule file and
  as a standalone script. It reports, it never aborts a request.
* **Opt-out protocol.** Every stage can be switched per request with `X-Gateway-*` headers or a `gateway` body field
  (`Bypass`, `Disable`, `Enable`, `Session`, `Escalate`, `Unmaskable`, `Sensitivity`). Switching off can only remove
  processing, never grant rights; transport core, content-free logging and the source/confidentiality locks cannot be
  switched off.
* **Tool-call guard and JSON guard.** Validate tool calls and `response_format` output, repair deterministically,
  retry within the same client stream, reject otherwise. Error-free traffic costs no extra upstream call.
* **Loop guard.** Rule-based detection of destructive loops instead of token limits: the same failing tool call, the
  same call with the same result, a cycle of calls without a change of state, and literal repetition in the streamed
  text. On by default in `observe` mode (report only); in `enforce` mode a tool loop gets one final turn without tools
  and a looping stream is ended with a finish reason (`docs/loop-waechter.md`).
* **Knowledge injection, only for new concepts.** A block from a local knowledge adapter goes in front of the last
  user turn only if the turn brings a concept that is new to the conversation, and only after a redundancy check
  (ledger, lexical coverage, embedding windows, optional reranker) finds the passage not already in the context. Inside
  a tool loop the same block is replayed byte-identically from a ledger, so the prefix cache stays valid. The
  thresholds are not yet calibrated on real data.
* **Router (shadow mode).** Hard rules, a dominance table that only allows a redirect with paired non-inferiority
  evidence, and an optional small learned model. It logs what it would do and changes nothing.
* **Pseudonymiser and escalation guard.** Optional cloud escalation with local PII detection (separate process),
  consistent surrogates per session, back-translation including streams and tool arguments, a "carrying entity" check
  that rejects by default, and session taint: content from licensed sources with usage restrictions, or clients of the
  sensitivity class `confidential`, never leave the machine. Unknown state means refusal (fail-closed).
* **Supporting pieces.** Encrypted SQLite state store, a service-key mode towards the proxy, an evaluation harness
  with paired statistics, a sandboxed grader, a scaffold for prompt optimisation with GEPA, and example Kubernetes
  manifests (`deploy/example/`).

## Related work

This project borrows ideas from, and is much smaller than, existing work. Worth a look:

* [vLLM Semantic Router](https://github.com/vllm-project/semantic-router): semantic routing in front of vLLM.
* [Arch-Router](https://arxiv.org/abs/2506.16655): preference-aligned routing with a small generative router model.
* [LiteLLM with Presidio](https://docs.litellm.ai/docs/proxy/guardrails/pii_masking_v2): PII masking as a guardrail
  inside LiteLLM.

`DESIGN.md` (a) explains why this gateway stands in front of the proxy instead of living inside it.

## Status

* Built and tested against stubs: everything listed above. `python -m pytest` runs without a cluster and without
  network.
* Not done: runs against real models (router evidence, injection quality, essential-entity judge, PII recall on real
  text), calibration of the redundancy thresholds, a production rollout.

## Quick start

```
python3 -m venv .venv && . .venv/bin/activate
pip install -e '.[dev]'
python -m pytest
GATEWAY_POLICY_FILE=$PWD/policy.example.yaml python -m gateway --check
```

Python 3.12 or newer. Optional extras: `router`, `train`, `grader`, `gepa` (see `pyproject.toml`).

## Documentation

The documentation is in German.

* `DESIGN.md`: architecture, request chain, injection, opt-out protocol, router, pseudonymiser and escalation, test plan.
* `docs/ueberblick.md`: detailed overview of components, settings and tests.
* `docs/*.md`: one report per component (opt-out, tool guard, injection, redundancy calibration, router, PII,
  pseudonymiser, escalation guard, knowledge-adapter contract, restricted sources, service key, eval harness, grader,
  GEPA pilot).

## Licence

Apache License 2.0, see [`LICENSE`](LICENSE).

---

## Kurzfassung (deutsch)

Ein kleines, unabhängiges, lokal-zuerst ausgelegtes Gateway („Harness“) vor einem OpenAI-kompatiblen Proxy wie LiteLLM.
Clients sprechen weiter die OpenAI-Chat-Schnittstelle; das Gateway ergänzt Transporthärtung, Wächter und optionale
Anreicherung und leitet alles andere unverändert durch.

Es ist der erste Schritt eines privaten Projekts auf eigener Hardware in eigener Zeit, ohne Bezug zu einem Arbeitgeber
oder Hersteller. Getestet ist es bisher gegen lokale Attrappen; Läufe gegen echte Modelle stehen aus.

Im Code vorhanden:

* Transportkern ohne Lese-Timeout, mit TCP-Keepalive, ausdrücklichem Stream-Ende und Drain; Log ohne Inhalte.
* Watchdog (STALL, NOBYTES, RUNAWAY, UPSTREAM), der nur meldet und nie abbricht.
* Opt-out-Protokoll über `X-Gateway-*`-Header oder das Body-Feld `gateway`; Abschalten nimmt nur Verarbeitung weg.
* Tool- und JSON-Wächter mit deterministischer Reparatur und Retry im selben Stream.
* Loop-Wächter: erkennt destruktive Schleifen nach Regeln statt nach Token-Grenzen; meldet (`observe`) oder beendet
  (`enforce`: ein letzter Zug ohne Werkzeuge bzw. Ende des Streams).
* Wissensinjektion nur bei neuem Konzept, mit Redundanzprüfung (Ledger, lexikalisch, Einbettung, optional Reranker)
  und byte-gleichem Block im Tool-Loop; Schwellen noch nicht an echten Daten kalibriert.
* Router im Schattenbetrieb (harte Regeln, belegpflichtige Dominanztabelle, optionales kleines Modell).
* Pseudonymisierer mit Eskalationswächter: lokale PII-Erkennung, Rückübersetzung, Tragfähigkeitsprüfung,
  Sitzungs-Taint; lizenzierte Quellen und Clients der Klasse `confidential` gehen nie nach außen (fail-closed).
* State-Store, Dienstschlüsselmodus, Eval-Harness, Bewerter, GEPA-Gerüst, Beispiel-Manifeste.

Verwandte Arbeiten, von denen das Projekt lernt: vLLM Semantic Router, Arch-Router, LiteLLM mit Presidio (Links oben).
Die Dokumentation unter `DESIGN.md` und `docs/` ist deutsch. Lizenz: Apache License 2.0 (`LICENSE`).
