# deploy/

Beispiel für die Bereitstellung des Gateways (AP-19). Die Manifeste sind generisch: Registry
(`registry.example.internal`), Namespace (`llm`) und Dienstnamen sind Platzhalter und müssen an die eigene
Umgebung angepasst werden.

| Pfad | Inhalt |
|---|---|
| `Dockerfile`, `Dockerfile.dockerignore` | Abbild für Gateway und PII-Dienst: Basis mit Digest, Pakete aus `requirements.lock` (Hashes), Benutzer 10001, ohne pip/apt/bash, `HEALTHCHECK` auf `/_gw/health` |
| `requirements.lock`, `healthcheck.py` | gesperrte Laufzeit-Abhängigkeiten (nur linux/amd64-Räder); Prüfskript des `HEALTHCHECK` |
| `example/harness-gateway/` | Kustomization: Deployment (Gateway, PII-Sidecar, Init-Container für Secrets), Service, NetworkPolicy ohne Internet-Ausgang, leere Policy als ConfigMap |
| `alerts/gateway-rules.yaml` | Alarmregeln (Prometheus-Format) für STALL, NOBYTES, RUNAWAY, UPSTREAM; die Engine-Jobs sind Platzhalter |

Rendern ohne Cluster: `kubectl kustomize deploy/example/harness-gateway`. Prüfung:
`python3 -m pytest tests/test_deploy_manifests.py tests/test_image.py`.
