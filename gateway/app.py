"""ASGI application and entry point.

Routes: ``/_gw/health``, ``/_gw/status``, ``/_gw/metrics`` and the pass-through of ``/v1/*``
(AP-02, transport core: see ``gateway.transport.proxy``). ``POST /v1/chat/completions`` runs the
opt-out protocol first (AP-04, ``gateway.optout``). Configuration and policy are validated
completely at startup, and the startup report names every unusable token secret. The harness
stages (router, injection, guards) come with later packages; until then requests are passed through.
"""

from __future__ import annotations

import argparse
import sys
from collections.abc import AsyncIterator, Sequence
from contextlib import asynccontextmanager

import httpcore
from starlette.applications import Starlette
from starlette.requests import Request
from starlette.responses import JSONResponse, PlainTextResponse
from starlette.routing import Route

from gateway import __version__
from gateway.config import (
    ConfigError,
    Settings,
    empty_policy,
    load_policy_file,
)
from gateway.obs.log import EventLog
from gateway.policy import INVARIANTS, STAGE_NAMES, PolicyConfig, PolicyError
from gateway.runtime import GatewayState
from gateway.transport.proxy import PROXIED_METHODS, ProxyApp

SERVICE_NAME = "harness-gateway"


async def health(request: Request) -> JSONResponse:
    gw: GatewayState = request.app.state.gw
    if gw.registry.draining:
        return JSONResponse({"status": "draining"}, status_code=503)
    return JSONResponse({"status": "ok"})


async def status(request: Request) -> JSONResponse:
    gw: GatewayState = request.app.state.gw
    settings = gw.settings
    policy = gw.policy
    return JSONResponse(
        {
            "service": SERVICE_NAME,
            "version": __version__,
            "phase": "transport core (AP-02) with opt-out protocol (AP-04), watchdog (AP-03), guards (AP-05, AP-06), router in shadow (AP-12), pseudonymiser (AP-15), working protocol and injection (AP-10)",
            "invariants": dict(INVARIANTS),
            "stages": list(STAGE_NAMES),
            "policy": {"version": policy.version, "clients": sorted(policy.clients)},
            "settings": {
                "upstream_url": settings.upstream_url,
                "connect_timeout_s": settings.connect_timeout_s,
                "keepalive": {
                    "idle_s": settings.keepalive_idle_s,
                    "interval_s": settings.keepalive_interval_s,
                    "probes": settings.keepalive_probes,
                },
                "heartbeat_interval_s": settings.heartbeat_interval_s,
                "knowledge_url": settings.knowledge_url,
                "pii_url": settings.pii_url,
                "essential_url": settings.essential_url,
                # every request needs a client key and goes upstream with the gateway's service key (docs/dienstschluessel.md)
                "service_key_mode": settings.service_key_secret is not None,
            },
            # only the count: secret names stay out of the status page (they are in the startup report)
            "tokens": {"unusable_secrets": len(gw.token_problems)},
            # counts and state only: the values of the private file never leave it
            "restricted_sources": gw.restricted.summary(),
            "watchdog": gw.watchdog.snapshot(),
            # AP-10: counts and states only; nothing of the ledger's content
            "inject": {
                "enabled": gw.enrich.inject is not None,
                "history": settings.inject_history,
                "ledger": gw.ledger.snapshot(),
                "titles": gw.titles.snapshot() if gw.titles is not None else None,
            },
            "transport": {
                **gw.registry.snapshot(),
                "inbound_keepalive": gw.inbound.snapshot(),
                "log_file": gw.log.path,
            },
        }
    )


async def metrics(request: Request) -> PlainTextResponse:
    gw: GatewayState = request.app.state.gw
    return PlainTextResponse(gw.metrics.render(gw.registry, gw.watchdog), media_type="text/plain; version=0.0.4")


def create_app(
    settings: Settings,
    policy: PolicyConfig,
    *,
    upstream_backend: httpcore.AsyncNetworkBackend | None = None,
) -> Starlette:
    gw = GatewayState(
        settings=settings,
        policy=policy,
        log=EventLog(settings.log_dir),
        upstream_backend=upstream_backend,
    )

    @asynccontextmanager
    async def lifespan(app: Starlette) -> AsyncIterator[None]:
        gw.log.emit(
            "start",
            "-",
            version=__version__,
            upstream=settings.upstream_url,
            knowledge=settings.knowledge_url,
            log_file=gw.log.path,
            token_problems=gw.token_problems,
            restricted_sources=gw.restricted.summary(),
            watchdog=gw.watchdog.snapshot()["rules"],
        )
        for line in gw.token_problems:
            print(f"{SERVICE_NAME}: token secret unusable: {line}", file=sys.stderr)
        if gw.restricted.fail_closed:
            print(
                f"{SERVICE_NAME}: restricted-sources configuration unusable ({gw.restricted.status}: {gw.restricted.detail}); "
                "failing closed: no cloud escalation and no external fetch for any request",
                file=sys.stderr,
            )
        gw.watchdog.start()
        if gw.titles is not None:
            gw.titles.start()
        try:
            yield
        finally:
            await gw.watchdog.stop()
            if gw.engine_probe is not None:
                await gw.engine_probe.aclose()
            await gw.upstream.aclose()
            if gw.knowledge is not None:
                await gw.knowledge.aclose()
            if gw.pseudo is not None:
                await gw.pseudo.aclose()
            if gw.titles is not None:
                await gw.titles.stop()
            if gw.judge is not None:
                await gw.judge.aclose()
            if gw.embedder is not None:
                await gw.embedder.aclose()
            await gw.close_state()
            gw.log.emit("stop", "-", inflight=gw.registry.inflight())
            gw.log.close()

    app = Starlette(
        routes=[
            Route("/_gw/health", health, methods=["GET"]),
            Route("/_gw/status", status, methods=["GET"]),
            Route("/_gw/metrics", metrics, methods=["GET"]),
            Route("/v1/{path:path}", ProxyApp(), methods=PROXIED_METHODS),
        ],
        lifespan=lifespan,
    )
    app.state.settings = settings
    app.state.policy = policy
    app.state.gw = gw
    return app


def load_configuration(environ: dict[str, str] | None = None) -> tuple[Settings, PolicyConfig]:
    """Validate settings and the policy file completely. Raises ConfigError or PolicyError."""
    settings = Settings.from_env(environ)
    if settings.policy_file is None:
        return settings, empty_policy()
    return settings, load_policy_file(settings.policy_file)


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog=SERVICE_NAME)
    parser.add_argument("--check", action="store_true", help="validate configuration and policy, then exit")
    args = parser.parse_args(argv)

    try:
        settings, policy = load_configuration()
    except (ConfigError, PolicyError) as exc:
        print(f"{SERVICE_NAME}: configuration error:\n{exc}", file=sys.stderr)
        return 2

    if args.check:
        print(f"{SERVICE_NAME}: configuration ok ({len(policy.clients)} client policies)")
        return 0

    from gateway.server import create_server  # imported late so that --check works without binding anything

    create_server(create_app(settings, policy), settings).run()
    return 0


if __name__ == "__main__":
    sys.exit(main())
