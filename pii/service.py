"""PII detection as its own local process (DESIGN.md (b) K8, (f) 'PII-Erkennung, alles lokal').

    python -m pii.service [--host 127.0.0.1] [--port 8765] [--backend rules --backend lexicon]
                          [--backend gliner=/abs/model/dir] [--names-hash-file FILE] [--check]

Endpoints (JSON, no authentication: the service listens on loopback by default and is meant
to be reached only by the gateway):

``POST /analyze``  ``{"text": str, "types": [..]?, "min_score": float?}``
                   -> ``{"entities": [{"start","end","type","score","source","subtype"?}], ...}``
``GET  /health``   liveness and the loaded backends

Rules that hold for every route:

* The response carries offsets and types, never the matched text.
* Nothing about the text is logged: only length, counts per type and timing.
* There is no limit on text length and no read or client timeout. The CPU work runs in a
  worker thread, so ``/health`` stays responsive during long analyses.
* The service never opens an outgoing connection. Models load from local directories only.
"""

from __future__ import annotations

import argparse
import itertools
import json
import logging
import os
import sys
import time
from collections import Counter
from collections.abc import Sequence
from typing import Any, Final

from starlette.applications import Starlette
from starlette.concurrency import run_in_threadpool
from starlette.requests import Request
from starlette.responses import JSONResponse
from starlette.routing import Route

from pii.detector import Detector
from pii.ner import BackendUnavailable, NameList, load_backend
from pii.recognizers_de import default_recognizers
from pii.types import ENTITY_TYPES

#: Local eval proxies on the iMac (same set as ``gateway.config.RESERVED_PORTS``, checked by a test).
RESERVED_PORTS: Final[frozenset[int]] = frozenset({18000, 18102, 18104})

DEFAULT_PORT: Final = 8765
DEFAULT_BACKENDS: Final = ("rules", "lexicon")
VERSION: Final = "0.1.0"

log = logging.getLogger("pii.service")


class ServiceConfigError(ValueError):
    pass


def parse_backend_spec(spec: str) -> tuple[str, str | None]:
    """``kind`` or ``kind=/absolute/model/dir``."""
    kind, sep, path = spec.partition("=")
    return kind.strip(), (path.strip() if sep else None)


def build_detector(backend_specs: Sequence[str] = DEFAULT_BACKENDS, names_hash_file: str | None = None, names_salt: str = "") -> Detector:
    names = NameList.from_hash_file(names_hash_file, salt=names_salt) if names_hash_file else NameList()
    backends = []
    for spec in backend_specs:
        kind, path = parse_backend_spec(spec)
        try:
            backends.append(load_backend(kind, path, names))
        except BackendUnavailable as exc:
            raise ServiceConfigError(str(exc)) from exc
    return Detector(recognizers=default_recognizers(), backends=backends)


def check_listen(host: str, port: int) -> None:
    if port in RESERVED_PORTS:
        raise ServiceConfigError(f"port {port} belongs to the local eval proxies and must not be bound")
    if not 0 <= port <= 65535:
        raise ServiceConfigError(f"invalid port {port}")


def create_app(detector: Detector) -> Starlette:
    counter = itertools.count(1)

    async def health(request: Request) -> JSONResponse:
        return JSONResponse({"status": "ok", "version": VERSION, "backends": detector.backend_names, "types": list(ENTITY_TYPES)})

    async def analyze(request: Request) -> JSONResponse:
        try:
            body = await request.json()
        except (json.JSONDecodeError, UnicodeDecodeError):
            return JSONResponse({"error": "invalid_json"}, status_code=400)
        if not isinstance(body, dict) or not isinstance(body.get("text"), str):
            return JSONResponse({"error": "text_required"}, status_code=422)
        types = body.get("types")
        if types is not None:
            if not isinstance(types, list) or not all(isinstance(t, str) for t in types):
                return JSONResponse({"error": "types_must_be_list_of_strings"}, status_code=422)
            unknown = sorted(set(types) - set(ENTITY_TYPES))
            if unknown:
                return JSONResponse({"error": "unknown_types", "types": unknown}, status_code=422)
        min_score = body.get("min_score", 0.0)
        if isinstance(min_score, bool) or not isinstance(min_score, (int, float)) or not 0.0 <= float(min_score) <= 1.0:
            return JSONResponse({"error": "min_score_out_of_range"}, status_code=422)
        text: str = body["text"]
        started = time.perf_counter()
        entities = await run_in_threadpool(detector.analyze, text, types, float(min_score))
        elapsed_ms = (time.perf_counter() - started) * 1000
        counts = Counter(e.type for e in entities)
        log.info(json.dumps({
            "event": "analyze", "n": next(counter), "chars": len(text), "entities": dict(sorted(counts.items())),
            "ms": round(elapsed_ms, 2),
        }, ensure_ascii=False))
        return JSONResponse({
            "entities": [e.to_dict() for e in entities],
            "backends": detector.backend_names,
            "chars": len(text),
            "elapsed_ms": round(elapsed_ms, 3),
        })

    return Starlette(routes=[Route("/health", health, methods=["GET"]), Route("/analyze", analyze, methods=["POST"])])


def _parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="python -m pii.service", description=__doc__.splitlines()[0])
    p.add_argument("--host", default=os.environ.get("PII_HOST", "127.0.0.1"))
    p.add_argument("--port", type=int, default=int(os.environ.get("PII_PORT", DEFAULT_PORT)))
    p.add_argument("--backend", action="append", dest="backends", help="rules, lexicon, gliner=DIR, spacy=DIR, transformers=DIR (repeatable)")
    p.add_argument("--names-hash-file", default=os.environ.get("PII_NAMES_HASH_FILE"))
    p.add_argument("--check", action="store_true", help="validate the configuration, load the models, bind nothing")
    return p


def main(argv: Sequence[str] | None = None) -> int:
    args = _parser().parse_args(argv)
    specs = args.backends or [s for s in os.environ.get("PII_BACKENDS", "").split(",") if s.strip()] or list(DEFAULT_BACKENDS)
    salt = os.environ.get("PII_NAMES_SALT", "")
    try:
        check_listen(args.host, args.port)
        detector = build_detector(specs, args.names_hash_file, salt)
    except ServiceConfigError as exc:
        print(f"configuration error: {exc}", file=sys.stderr)
        return 2
    if args.check:
        print(json.dumps({"ok": True, "backends": detector.backend_names, "host": args.host, "port": args.port}))
        return 0
    import uvicorn

    logging.basicConfig(level=logging.INFO, format="%(message)s", stream=sys.stderr)
    # no timeout_keep_alive tuning on purpose: the defaults close idle connections only
    uvicorn.run(create_app(detector), host=args.host, port=args.port, log_level="warning", access_log=False)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
