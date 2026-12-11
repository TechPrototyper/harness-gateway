"""Everything the request handlers share, created once per application."""

from __future__ import annotations

import asyncio
import threading
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any

import httpcore

from gateway.auth import SERVICE_KEY_MIN_LENGTH, TokenStore
from gateway.config import Settings
from gateway.obs.log import EventLog
from gateway.obs.metrics import Metrics
from gateway.obs.watchdog import EngineProbe, Watchdog, WatchdogConfig
from gateway.policy import PolicyConfig
from gateway.restricted_sources import RestrictedSources, load_restricted_sources
from gateway.stages.enrich import ChatEnricher
from gateway.stages.inject.concepts import ConceptExtractor
from gateway.stages.inject.embed_client import HttpEmbedder
from gateway.stages.inject.ledger import Ledger
from gateway.stages.inject.novelty import InjectStage, NoveltyChecker
from gateway.stages.inject.pipeline import InjectConfig, InjectionStage
from gateway.stages.inject.redundancy import RedundancyChecker, StageRedundancy
from gateway.stages.inject.redundancy import load_config as load_redundancy_config
from gateway.stages.inject.retrieve import KnowledgeClient
from gateway.stages.inject.titles import TitleIndexKeeper, title_classes_for
from gateway.stages.protocol import ModelRules, ProtocolStage
from gateway.stages.pseudo import HttpPiiClient, PseudoStage
from gateway.stages.pseudo.escalate import EscalationGuard
from gateway.stages.pseudo.essential import EssentialJudge, HttpEssentialJudge
from gateway.stages.pseudo.taint import TaintTracker
from gateway.stages.route.shadow import RouteStage
from gateway.state import StateCrypto, StateStore, load_key_file, resolve_state_path
from gateway.transport.registry import Registry
from gateway.transport.upstream import UpstreamClient

if TYPE_CHECKING:
    from gateway.stages.route.model import RouterModel


@dataclass
class KeepaliveAudit:
    """Keepalive options read back from the sockets the server accepted (inbound side)."""

    connections: int = 0
    failures: int = 0
    last: dict[str, Any] | None = None
    _lock: threading.Lock = field(default_factory=threading.Lock, repr=False)

    def record(self, options: dict[str, Any] | None, *, ok: bool) -> None:
        with self._lock:
            self.connections += 1
            if not ok:
                self.failures += 1
            if options is not None:
                self.last = options

    def snapshot(self) -> dict[str, Any]:
        with self._lock:
            return {"connections": self.connections, "failures": self.failures, "last": self.last}


@dataclass
class GatewayState:
    settings: Settings
    policy: PolicyConfig
    log: EventLog
    registry: Registry = field(default_factory=Registry)
    metrics: Metrics = field(default_factory=Metrics)
    inbound: KeepaliveAudit = field(default_factory=KeepaliveAudit)
    upstream: UpstreamClient = field(init=False)
    #: client tokens from ``settings.secrets_dir`` (AP-04); read lazily, never logged
    tokens: TokenStore = field(init=False)
    #: client of the knowledge adapter (AP-07); None when ``knowledge_url`` is not set
    knowledge: KnowledgeClient | None = field(init=False, default=None)
    #: router v0 (AP-12): shadow protocol, never changes a model name; loads the dominance table at startup
    route: RouteStage = field(init=False)
    #: pseudonymiser for granted cloud escalations (AP-15); None without ``pii_url``: escalations are then refused
    pseudo: PseudoStage | None = field(init=False, default=None)
    #: the state store once a stage has opened it (closed at shutdown); one store for the pseudonymiser and the ledger
    state_store: StateStore | None = field(init=False, default=None)
    #: working protocol and injection (AP-10): one pass over the chat body, see ``gateway/stages/enrich.py``
    enrich: ChatEnricher = field(init=False)
    #: client of the local embedding service for stage R2 of the redundancy check (AP-09); None without ``embed_url``
    embedder: HttpEmbedder | None = field(init=False, default=None)
    #: concept extractor of the injection stage; its title index is swapped in by ``titles``
    extractor: ConceptExtractor = field(init=False)
    ledger: Ledger = field(init=False)
    #: loads the title index from the knowledge adapter; None without an adapter or without a client that may inject
    titles: TitleIndexKeeper | None = field(init=False, default=None)
    _state_tried: bool = field(init=False, default=False, repr=False)
    _state_lock: asyncio.Lock = field(init=False, repr=False)
    _janitor: asyncio.Task[None] | None = field(init=False, default=None, repr=False)
    #: session taint (AP-16): derived from the request and remembered in the state store when one is configured
    taint: TaintTracker = field(init=False)
    #: judge of the carrying-entity test (AP-16); None without ``essential_url``
    judge: EssentialJudge | None = field(init=False, default=None)
    #: the escalation guard (AP-16): every granted escalation passes it, and only it calls the masking stage
    escalation: EscalationGuard = field(init=False)
    #: private configuration of restricted sources, loaded once at startup; unusable means fail closed (every request counts as tainted)
    restricted: RestrictedSources = field(init=False)
    #: startup audit of the token secrets named in the policy: one line per missing or unusable secret
    token_problems: list[str] = field(init=False, default_factory=list)
    #: in-process watchdog (AP-03); started and stopped by the application lifespan
    watchdog: Watchdog = field(init=False)
    engine_probe: EngineProbe | None = field(init=False, default=None)
    #: tests may hand in a network backend (fault injection); production uses the asyncio backend
    upstream_backend: httpcore.AsyncNetworkBackend | None = None

    def __post_init__(self) -> None:
        self.upstream = UpstreamClient(self.settings, self.upstream_backend)
        self.tokens = TokenStore(self.settings.secrets_dir)
        self.token_problems = self.tokens.audit(self.policy)
        self.token_problems += self._service_key_problems()
        self.restricted = load_restricted_sources(self.settings.restricted_sources_file)
        probe = EngineProbe(self.settings) if self.settings.engine_metrics_url is not None else None
        self.engine_probe = probe
        self.watchdog = Watchdog(
            self.registry,
            self.log,
            self.metrics,
            WatchdogConfig.from_settings(self.settings),
            engine_probe=probe.running if probe is not None else None,
        )
        self.route = RouteStage(model=self._load_route_model())
        self._state_lock = asyncio.Lock()
        if self.settings.knowledge_url is not None:
            self.knowledge = KnowledgeClient(self.settings.knowledge_url, settings=self.settings)
        rules = ModelRules.from_file(self.settings.protocol_file) if self.settings.protocol_file else ModelRules()
        protocol = ProtocolStage(rules)
        self.extractor = ConceptExtractor()
        self.ledger = Ledger(provider=self._open_state if self.settings.state_key_file else None)
        inject: InjectionStage | None = None
        if self.knowledge is not None:
            inject = InjectionStage(
                InjectStage(NoveltyChecker(self.extractor)),
                self.knowledge,
                self.ledger,
                config=InjectConfig(
                    history=self.settings.inject_history,
                    k=self.settings.inject_k,
                    budget_chars=self.settings.inject_budget_chars,
                    budget_general_chars=self.settings.inject_budget_general_chars,
                    general_sources=self.settings.general_sources(),
                ),
                redundancy=self._build_redundancy(),
                general_knowledge=protocol.general_knowledge,
            )
            classes = title_classes_for(self.policy)
            if classes:
                self.titles = TitleIndexKeeper(
                    self.knowledge,
                    self.extractor,
                    classes,
                    self.log,
                    refresh_s=self.settings.titles_refresh_s,
                    page_size=self.settings.titles_page_size,
                )
        self.enrich = ChatEnricher(protocol, inject)
        if self.settings.pii_url is not None:
            self.pseudo = PseudoStage(
                HttpPiiClient(self.settings.pii_url, settings=self.settings),
                store=self._open_state if self.settings.state_key_file else None,
            )
        if self.settings.essential_url is not None:
            self.judge = HttpEssentialJudge(self.settings.essential_url, self.settings.essential_model, settings=self.settings)
        self.taint = TaintTracker(self._open_state if self.settings.state_key_file else None, ledger=self.ledger)
        self.escalation = EscalationGuard(self)


    def _service_key_problems(self) -> list[str]:
        """Startup audit of service-key mode: what would make every request answer 503 or every client key fail."""
        cfg = self.settings
        problems: list[str] = []
        if cfg.service_key_secret is not None and self.tokens.service_key(cfg.service_key_secret) is None:
            problems.append(
                f"{cfg.service_key_secret}: service key missing or unusable (at least {SERVICE_KEY_MIN_LENGTH} visible ASCII "
                "characters, file not readable by group or others): every proxied request is answered 503"
            )
        if cfg.client_keys_secret is not None:
            problem = self.tokens.problem(cfg.client_keys_secret)
            if problem is not None:
                problems.append(f"{cfg.client_keys_secret}: {problem}: no client key authenticates, only policy tokens do")
        return problems

    def _build_redundancy(self) -> StageRedundancy | None:
        """Redundancy check of the injection stage (AP-09): R0 and R1 need no service, R2 needs the embedding service.

        An unusable thresholds file is logged and the stage injects everything (the safe direction).
        """
        try:
            config = load_redundancy_config(self.settings.redundancy_file)
        except Exception as exc:  # noqa: BLE001 - fail open: no check means every passage is injected
            self.log.emit("redundancy_config_unavailable", "-", cls=type(exc).__name__)
            return None
        if self.settings.embed_url is not None:
            self.embedder = HttpEmbedder(self.settings.embed_url, self.settings.embed_model, settings=self.settings)
        checker = RedundancyChecker(config, idf=self.extractor.idf, embedder=self.embedder)
        return StageRedundancy(checker, idf_source=lambda: self.extractor.idf)

    def _load_route_model(self) -> RouterModel | None:
        """Router v1 (AP-13), shadow only. An unusable model is logged and the router carries on with v0."""
        if self.settings.route_model_file is None:
            return None
        try:
            from gateway.stages.route.model import RouterModel, load_encoder  # noqa: PLC0415 - numpy only when configured

            encoder = load_encoder(self.settings.route_encoder) if self.settings.route_encoder else None
            return RouterModel.load(self.settings.route_model_file, encoder)
        except Exception as exc:  # noqa: BLE001 - fail open: the router without the model is v0, which only observes anyway
            self.log.emit("route_model_unavailable", "-", cls=type(exc).__name__)
            return None

    async def _open_state(self) -> StateStore | None:
        """The state store (pseudonym tables, injection ledger), opened once on first use and shared by all stages.

        A missing key or file means no store: the stages fall back to memory, no request fails because of it.
        """
        assert self.settings.state_key_file is not None
        if self._state_tried:
            return self.state_store
        async with self._state_lock:
            if self._state_tried:
                return self.state_store
            try:
                crypto = StateCrypto(load_key_file(self.settings.state_key_file))
                store = await StateStore.open(resolve_state_path(None, self.settings.data_dir), crypto)
            except Exception as exc:  # noqa: BLE001 - logged without content; the stages carry on without state
                self.log.emit("state_unavailable", "-", cls=type(exc).__name__)
                self._state_tried = True
                return None
            self.state_store = store
            self._state_tried = True
            self._janitor = asyncio.get_running_loop().create_task(store.run_janitor(), name="gw-state-janitor")
            return store

    async def close_state(self) -> None:
        janitor, self._janitor = self._janitor, None
        if janitor is not None:
            janitor.cancel()
            try:
                await janitor
            except (asyncio.CancelledError, Exception):  # noqa: BLE001 - shutting down
                pass
        if self.state_store is not None:
            await self.state_store.close()
