"""Nur lokale Ziele für den LLM-Richter (harte Regel: kein Cloud-Richter, keine reservierten Ports).

``ensure_local_url`` lässt nur Adressen zu, die nicht global routbar sind (Loopback, privates Netz, Link-Local, geteilter
Adressraum wie Tailscale). Ein Hostname gilt nur, wenn **alle** seine Auflösungen lokal sind; schlägt die Auflösung fehl,
wird abgelehnt. ``ensure_judge_model`` verbietet leere Namen und abliterierte Modelle (DESIGN.md: nie Richter oder Review).
"""

from __future__ import annotations

import ipaddress
import re
import socket
from collections.abc import Callable
from urllib.parse import urlsplit

from gateway.config import RESERVED_PORTS

Resolver = Callable[[str], list[str]]


class NotLocal(ValueError):
    """Das Ziel ist nicht lokal oder gehört zu den reservierten Ports."""


def _resolve(host: str) -> list[str]:
    return sorted({info[4][0] for info in socket.getaddrinfo(host, None)})


def _is_local_address(text: str) -> bool:
    try:
        address = ipaddress.ip_address(text.split("%", 1)[0])
    except ValueError:
        return False
    return not (address.is_global or address.is_unspecified or address.is_multicast)


def ensure_local_url(url: str, *, resolver: Resolver | None = None) -> str:
    """Gibt ``url`` unverändert zurück, wenn sie auf ein lokales Ziel zeigt; sonst ``NotLocal``."""
    parts = urlsplit(url)
    if parts.scheme not in {"http", "https"} or not parts.hostname:
        raise NotLocal("Richter-URL: nur http oder https mit Host")
    if parts.username or parts.password:
        raise NotLocal("Richter-URL: keine Zugangsdaten in der Adresse")
    try:
        port = parts.port
    except ValueError as exc:
        raise NotLocal("Richter-URL: ungültiger Port") from exc
    if port in RESERVED_PORTS:
        raise NotLocal(f"Richter-URL: Port {port} ist reserviert (laufende Evals)")
    host = parts.hostname
    if host == "localhost":
        return url
    if _is_local_address(host):
        return url
    try:
        ipaddress.ip_address(host)
    except ValueError:
        pass
    else:
        raise NotLocal("Richter-URL: globale Adresse, nur lokale Modelle sind erlaubt")
    try:
        found = (resolver or _resolve)(host)
    except OSError as exc:
        raise NotLocal("Richter-URL: Host nicht auflösbar, im Zweifel abgelehnt") from exc
    if not found or not all(_is_local_address(item) for item in found):
        raise NotLocal("Richter-URL: Host löst nicht ausschließlich lokal auf")
    return url


_ABLITERATED = re.compile(r"(^|[-_/])abl([-_]|$)")


def ensure_judge_model(model: str | None) -> str:
    """Der Modellname muss gesetzt sein (kein Standardwert eines Anbieters) und darf kein abliteriertes Modell sein."""
    if not model or not model.strip():
        raise NotLocal("Richter-Modell muss ausdrücklich benannt sein")
    if _ABLITERATED.search(model.lower()):
        raise NotLocal("abliterierte Modelle sind nie Richter")
    return model
