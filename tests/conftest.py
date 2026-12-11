"""Shared fixtures. Stubs bind 127.0.0.1 on ephemeral ports only."""

from __future__ import annotations

from collections.abc import Callable, Iterator
from pathlib import Path
from typing import Any

import pytest

from gateway.config import Settings
from gateway.policy import PolicyConfig
from tests import cloudkeys
from tests.gateway_server import GatewayThread
from tests.escalation_support import escalation_docs
from tests.stubs.cloud_stub import CloudStub
from tests.stubs.engine_stub import EngineStub
from tests.stubs.judge_stub import JudgeStub
from tests.stubs.knowledge_stub import KnowledgeStub

REPO_ROOT = Path(__file__).resolve().parent.parent
_SCRUBBED = pytest.StashKey[list[str]]()


def pytest_sessionstart(session: pytest.Session) -> None:
    """No real cloud key in the test run: remove every provider credential from the environment, then verify (AP-16)."""
    removed = cloudkeys.scrub()
    session.config.stash[_SCRUBBED] = removed


def pytest_report_header(config: pytest.Config) -> str | None:
    removed = config.stash.get(_SCRUBBED, [])
    if removed:
        return f"cloud credentials removed from the test environment (names only): {', '.join(removed)}"
    return "no cloud credential variable in the test environment"


def pytest_configure(config: pytest.Config) -> None:
    """Keep pytest's scratch space inside the repository (build/ is git-ignored), never in the system tmp directory."""
    if not config.option.basetemp:
        scratch = REPO_ROOT / "build" / "pytest-tmp"
        scratch.parent.mkdir(exist_ok=True)
        config.option.basetemp = scratch


@pytest.fixture
def repo_root() -> Path:
    return REPO_ROOT


@pytest.fixture
def example_policy_path() -> Path:
    return REPO_ROOT / "policy.example.yaml"


@pytest.fixture
def engine_stub() -> Iterator[EngineStub]:
    with EngineStub() as stub:
        yield stub  # type: ignore[misc]


@pytest.fixture
def cloud_stub() -> Iterator[CloudStub]:
    with CloudStub() as stub:
        yield stub  # type: ignore[misc]


@pytest.fixture
def knowledge_stub() -> Iterator[KnowledgeStub]:
    """The knowledge adapter with the canaries of the escalation tests in its fingerprint index (AP-16)."""
    with KnowledgeStub(extra_docs=escalation_docs()) as stub:
        yield stub  # type: ignore[misc]


@pytest.fixture
def judge_stub() -> Iterator[JudgeStub]:
    with JudgeStub() as stub:
        yield stub  # type: ignore[misc]


@pytest.fixture
def escalation_gateway(make_gateway, cloud_stub, knowledge_stub, judge_stub, tmp_path):
    """Armed for cloud escalation (AP-16): the upstream is the cloud stub, adapter and judge are stubs, the state store is on."""
    from tests.escalation_support import armed_gateway

    return armed_gateway(make_gateway, cloud_stub, knowledge_stub, judge_stub, tmp_path)


#: Synthetic stand-in for the private file of restricted sources. Neutral values, no real source name.
SYNTHETIC_RESTRICTED_SOURCES = (
    "version: 1\n"
    "tool_patterns: [\"synthetic_restricted_*\"]\n"
    "source_ids: [\"synthetic-restricted-source\"]\n"
    "provenance_marks: [\"synthetic-restricted-mark\"]\n"
)


def write_restricted_sources(directory: Path, text: str = SYNTHETIC_RESTRICTED_SOURCES, mode: int = 0o600) -> Path:
    """Write a private restricted-sources file the way the operator must (mode 0600)."""
    directory.mkdir(parents=True, exist_ok=True)
    path = directory / "restricted-sources.yaml"
    path.write_text(text, encoding="utf-8")
    path.chmod(mode)
    return path


@pytest.fixture
def restricted_sources_file(tmp_path: Path) -> Path:
    return write_restricted_sources(tmp_path / "private")


@pytest.fixture
def settings(tmp_path: Path, engine_stub: EngineStub, restricted_sources_file: Path) -> Settings:
    return Settings(
        upstream_url=engine_stub.url,
        data_dir=str(tmp_path / "data"),
        log_dir=str(tmp_path / "log"),
        restricted_sources_file=str(restricted_sources_file),
    )


@pytest.fixture
def empty_policy_config() -> PolicyConfig:
    return PolicyConfig(version=1)


@pytest.fixture
def make_gateway(settings: Settings) -> Iterator[Callable[..., GatewayThread]]:
    """Factory for real gateways on ephemeral ports. Settings overrides as keyword arguments."""
    started: list[GatewayThread] = []

    def factory(*, policy: PolicyConfig | None = None, upstream_backend: Any = None, **overrides: Any) -> GatewayThread:
        gateway = GatewayThread(
            settings.model_copy(update=overrides) if overrides else settings,
            policy,
            upstream_backend=upstream_backend,
        ).start()
        started.append(gateway)
        return gateway

    yield factory
    for gateway in started:
        gateway.stop()


@pytest.fixture
def gateway(make_gateway: Callable[..., GatewayThread]) -> GatewayThread:
    return make_gateway()
