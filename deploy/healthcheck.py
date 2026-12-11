"""Gesundheitsprüfung des Abbilds: GET /_gw/health auf dem eigenen Port, Ausgang 0 bei 200, sonst 1.

Nur Standardbibliothek (das Abbild hat weder curl noch wget). Aufruf aus dem HEALTHCHECK des Dockerfiles:
``python /app/healthcheck.py``. Der Port kommt aus GATEWAY_PORT (Vorgabe 8080), die Adresse ist immer die lokale.
Für den PII-Dienst im selben Abbild: ``HEALTHCHECK_URL=http://127.0.0.1:8765/health``.

Die Prüfung stellt keine Zeitgrenze ein: Hängt der Prozess, beendet der Container-Dienst den Aufruf nach der
``--timeout``-Angabe des HEALTHCHECK und wertet das als Fehlschlag. Sie berührt nie den Datenpfad (kein ``/v1/*``).
Im Drain meldet das Gateway 503; auch das ist hier ein Fehlschlag.
"""

from __future__ import annotations

import os
import sys
import urllib.request
from collections.abc import Mapping
from urllib.parse import urlsplit

DEFAULT_PORT = "8080"
HEALTH_PATH = "/_gw/health"


def health_url(environ: Mapping[str, str] = os.environ) -> str:
    explicit = environ.get("HEALTHCHECK_URL")
    if explicit:
        return explicit
    return f"http://127.0.0.1:{environ.get('GATEWAY_PORT') or DEFAULT_PORT}{HEALTH_PATH}"


def check(url: str) -> bool:
    if urlsplit(url).scheme != "http":
        return False
    # Kein Proxy, auch wenn die Umgebung einen setzt: die Prüfung gilt dem Prozess im selben Container.
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
    try:
        with opener.open(url) as response:  # noqa: S310 - Schema oben auf http beschränkt
            return response.status == 200
    except (OSError, ValueError):  # URLError und HTTPError (z. B. 503 im Drain) sind OSError, ebenso Verbindungsabbrüche
        return False


def main() -> int:
    return 0 if check(health_url()) else 1


if __name__ == "__main__":
    sys.exit(main())
