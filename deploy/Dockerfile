# harness-gateway: Container-Abbild für Gateway und PII-Erkennungsdienst (AP-19).
#
# Ein Abbild, zwei Einstiege: `python -m gateway` (Gateway, ENTRYPOINT) und `python -m pii.service` (Sidecar im selben
# Pod, in der Pod-Spezifikation als `command` gesetzt). Bau vom Wurzelverzeichnis des Repositories aus, für einen
# amd64-Cluster für linux/amd64 (ein arm64-Abbild stürzt dort mit `exec format error` ab):
#
#   docker buildx build --platform linux/amd64 -f deploy/Dockerfile -t registry.example.internal/llm/harness-gateway:0.1.2 .
#
# Danach den Digest des gebauten Abbilds in deploy/example/harness-gateway/kustomization.yaml eintragen.
#
# Festgenagelt ist alles, was der Bau holt:
#   * das Basisabbild: Version und Digest des Index (BASE_IMAGE unten). Erneuern: `crane digest python:<Version>-slim-bookworm`.
#   * die Python-Pakete: `deploy/requirements.lock`, exakte Versionen mit Hash, nur Räder (keine Quellpakete, kein
#     Compiler im Abbild), nur linux/x86_64. Ein Bau für die falsche Architektur scheitert beim Bau, nicht auf dem Knoten.
# Das Abbild selbst lädt zur Laufzeit nichts nach (keine Modelle, keine Pakete) und enthält kein pip.
#
# Nicht enthalten: die optionalen Rückgriffe (`pii/requirements-ner.txt`, numpy/onnxruntime des Routers v1). Der
# PII-Dienst läuft mit den Standard-Erkennern (Muster, Regeln, Namensliste); neuronale Modelle kämen als lokale
# Verzeichnisse, nie als Download.

ARG BASE_IMAGE=python:3.13.18-slim-bookworm@sha256:f0fa218d5b06f9b9235024fa061cde2cb141f726de52134471053d2d9b5324a3

FROM ${BASE_IMAGE} AS build
ENV PIP_DISABLE_PIP_VERSION_CHECK=1 \
    PIP_NO_CACHE_DIR=1
WORKDIR /src
# Nur die Sperrdatei: eine Änderung an Quelltext oder Tests lässt diese Schicht im Zwischenspeicher.
COPY deploy/requirements.lock ./requirements.lock
# Die Umgebung bekommt kein eigenes pip; installiert wird von außen. `--no-deps`, weil die Sperrdatei alle
# Abhängigkeiten selbst nennt (jede mit Hash, `--require-hashes` verlangt das ohnehin).
RUN python -m venv --without-pip /opt/venv \
 && python -m pip --python /opt/venv/bin/python install --require-hashes --only-binary=:all: --no-deps -r requirements.lock

FROM ${BASE_IMAGE} AS runtime
ARG VERSION=0.1.2
LABEL org.opencontainers.image.title="harness-gateway" \
      org.opencontainers.image.description="Gateway vor LiteLLM und PII-Erkennungsdienst (ein Abbild, zwei Einstiege)" \
      org.opencontainers.image.version="${VERSION}"
ENV PATH=/opt/venv/bin:$PATH \
    PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PYTHONPATH=/app
# Sicherheitsupdates des Basisabbilds: Das Python-Abbild hinkt dem Debian-Sicherheitsarchiv um Tage bis Wochen hinterher
# (Stand 11.12.2026: glibc, util-linux, pam, zlib, zstd mit behobenen Lücken). Deshalb zieht der Bau einmal die
# Aktualisierungen der installierten Pakete nach (`apt-get upgrade`, nichts Neues: kein `install`, keine Zusatzpakete),
# BEVOR apt weiter unten entfernt wird. Der Digest des Basisabbilds bleibt der feste Ausgangspunkt; das Ergebnis dieses
# Schritts hält der Digest des gebauten Abbilds fest (Digest in der Kustomization). Ohne Netz zum Debian-Archiv scheitert der Bau.
RUN DEBIAN_FRONTEND=noninteractive apt-get update \
 && DEBIAN_FRONTEND=noninteractive apt-get upgrade --yes --no-install-recommends \
 && rm -rf /var/lib/apt/lists/* /var/cache/apt/*
# Feste Kennung: dieselbe wie in der Pod-Spezifikation (securityContext.runAsUser).
#
# Danach wird weggenommen, was ein laufender Container nie braucht: die Paketverwaltung (apt), das Python-Werkzeug zum
# Nachinstallieren (pip, ensurepip, setuptools) und bash. Es gibt in diesem Abbild kein curl, kein wget, kein git und
# keinen Compiler. Bewusst BLEIBEN: `sh`, `install` und `basename` (Init-Container `secrets-init` der Pod-Spezifikation
# kopiert damit die Secrets) sowie `sleep` (preStop-Wartezeit des Gateways). Mehr Shell-Werkzeuge braucht das Abbild nicht.
RUN groupadd --gid 10001 gateway \
 && useradd --uid 10001 --gid 10001 --no-create-home --shell /usr/sbin/nologin gateway \
 && rm -f /usr/bin/apt /usr/bin/apt-get /usr/bin/apt-cache /usr/bin/apt-config /usr/bin/apt-key /usr/bin/apt-mark \
          /usr/bin/apt-cdrom /usr/bin/apt-extracttemplates /usr/bin/apt-ftparchive /usr/bin/apt-sortpkgs \
          /usr/bin/bash /usr/bin/rbash /usr/local/bin/pip /usr/local/bin/pip3 /usr/local/bin/pip3.13 \
 && rm -rf /usr/local/lib/python3.13/ensurepip \
           /usr/local/lib/python3.13/site-packages/pip* \
           /usr/local/lib/python3.13/site-packages/setuptools* \
           /usr/local/lib/python3.13/site-packages/pkg_resources \
           /usr/local/lib/python3.13/site-packages/wheel* \
           /usr/local/lib/python3.13/site-packages/_distutils_hack \
           /usr/local/lib/python3.13/site-packages/distutils-precedence.pth
COPY --from=build /opt/venv /opt/venv
# Der Quelltext liegt unter /app, ohne Installation des Pakets (die Paketdaten, z. B. schema.sql und die YAML-Tabellen
# des Routers, liegen im Paketverzeichnis selbst). Der PII-Dienst liegt daneben. Alles gehört root und ist nur lesbar.
COPY gateway /app/gateway
COPY pii /app/pii
COPY deploy/healthcheck.py /app/healthcheck.py
WORKDIR /app
USER 10001:10001
EXPOSE 8080
# Nur für den Betrieb mit `docker run`/Compose. Kubernetes ignoriert HEALTHCHECK; dort gelten die Proben der
# Pod-Spezifikation (ohne Liveness-Probe, siehe deploy/example/harness-gateway/deployment.yaml). Die Prüfung fragt GET /_gw/health auf dem
# eigenen Port und beendet sich mit 0 bei 200, sonst mit 1. Sie endet nie von selbst auf eine Anfrage des Datenpfads.
# Im Drain meldet /_gw/health 503, der Container gilt dann als "unhealthy"; Docker allein startet deshalb nichts neu
# (nur Swarm würde das tun). Die Zeitgrenzen gelten allein dieser Prüfung, nicht dem Datenpfad.
# Für den Sidecar (`python -m pii.service`) mit `HEALTHCHECK_URL=http://127.0.0.1:8765/health` aufrufen.
HEALTHCHECK --interval=30s --timeout=10s --start-period=60s --retries=3 CMD ["python", "/app/healthcheck.py"]
# Das Gateway beendet sich bei SIGTERM erst, wenn laufende Ströme zu Ende sind (Drain ohne Zeitgrenze).
ENTRYPOINT ["python", "-m", "gateway"]
