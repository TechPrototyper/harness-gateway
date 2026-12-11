"""Shared pieces of the escalation tests (AP-16): policy, synthetic corpus additions, a gateway that is armed for escalation.

Everything runs against ``tests/stubs/cloud_stub.py`` (the "cloud"), ``knowledge_stub.py`` (adapter with a fingerprint index
that holds the canaries), ``judge_stub.py`` (the local model of the carrying-entity test). No real cloud, no real key, no real
licensed text.
"""

from __future__ import annotations

import json
import os
import random
from pathlib import Path
from typing import Any

import httpx
import yaml

from eval.pseudo.canaries.build import load as load_canaries
from gateway.config import parse_policy_text
from gateway.stages.pseudo import PseudoStage
from gateway.stages.pseudo.surrogates import SurrogateFactory
from tests.stubs.knowledge_stub import SOURCES, Doc

TOKEN = "escalation-token-0123456789-abcdef"
OTHER_TOKEN = "other-client-token-9876543210-fedcba"

POLICY = parse_policy_text(
    yaml.safe_dump(
        {
            "version": 1,
            "clients": {
                "cloudy": {
                    "sensitivity": "intern",
                    "token_secret": "esc-secret",
                    "cloud": {"mode": "on-request", "models": ["cloud-a"], "allow_public": True},
                },
                "cloudy-strict": {
                    "sensitivity": "intern",
                    "token_secret": "esc-secret",
                    "cloud": {"mode": "on-request", "models": ["cloud-a"], "allow_public": False},
                },
                "plain": {"sensitivity": "intern"},
                "mandant": {"sensitivity": "confidential", "token_secret": "other-secret"},
                "restrictedclient": {"sensitivity": "restricted"},
            },
        }
    )
)

#: A public organisation that exists in the synthetic open corpus of the knowledge stub.
PUBLIC_ORG = "Stadtwerke Beispielstadt GmbH"
PRIVATE_ORG = "Alpha Beta GmbH"
PERSON = "Maria Schneider"

ENTITY_PATTERNS = {
    "PERSON": r"Maria Schneider|Peter Mertens|Ilse Brandmeyer",
    "ORG": r"Stadtwerke Beispielstadt GmbH|Alpha Beta GmbH|Muster GmbH",
    "EMAIL": r"[\w.-]+@(?!example\.)[\w.-]+\.\w+",
    "IBAN": r"DE\d{20}",
}


def escalation_docs() -> tuple[Doc, ...]:
    """What the knowledge stub gets on top of its own corpus: the canaries as licensed text, a public organisation as open text."""
    licensed = SOURCES["licensed-stub"]
    docs = [
        Doc("licensed-stub", c.id, "lokal-lizenziert", licensed["provenance"], licensed["as_of"], f"Kanarienpassage {c.id}", c.text, licensed["vector_model"])
        for c in load_canaries()
    ]
    wiki = SOURCES["wiki-lokal"]
    docs.append(
        Doc(
            "wiki-lokal", "stadtwerke", "lokal-offen", wiki["provenance"], wiki["as_of"], PUBLIC_ORG,
            f"Die {PUBLIC_ORG} ist ein erfundenes kommunales Versorgungsunternehmen der Stadt Beispielstadt.", None,
        )
    )
    return tuple(docs)


def write_secret(directory: Path, name: str, value: str) -> None:
    directory.mkdir(parents=True, exist_ok=True)
    path = directory / name
    path.write_text(value + "\n", encoding="utf-8")
    path.chmod(0o600)


def make_secrets(tmp_path: Path) -> Path:
    directory = tmp_path / "secrets"
    write_secret(directory, "esc-secret", TOKEN)
    write_secret(directory, "other-secret", OTHER_TOKEN)
    return directory


def make_state_key(tmp_path: Path) -> Path:
    key = tmp_path / "state-key"
    key.write_text(os.urandom(32).hex() + "\n", encoding="utf-8")
    key.chmod(0o600)
    return key


def stage_in(gateway: Any, pii: Any, seed: int = 7) -> PseudoStage:
    return PseudoStage(pii, store=gateway.gw._open_state, factory=SurrogateFactory(random.Random(seed)))


ESCALATE = {
    "X-Inference-Client-Id": "cloudy",
    "Authorization": f"Bearer {TOKEN}",
    "X-Gateway-Escalate": "cloud-a",
}


def post(gateway: Any, body: dict | bytes, headers: dict[str, str] | None = None) -> httpx.Response:
    content = body if isinstance(body, bytes) else json.dumps(body, ensure_ascii=False).encode()
    return httpx.post(
        gateway.url + "/v1/chat/completions", content=content, headers={"Content-Type": "application/json", **(headers or {})}, timeout=60
    )


def chat(*messages: tuple[str, str], model: str = "stub-model", **extra: Any) -> dict:
    return {"model": model, "messages": [{"role": role, "content": text} for role, text in messages], **extra}


def user(text: str, **extra: Any) -> dict:
    return chat(("user", text), **extra)


def cloud_requests(cloud_stub: Any, model: str = "cloud-a") -> list[Any]:
    """Requests that reached the (stub) upstream for the cloud model, i.e. what a real escalation would have sent."""
    found = []
    for request in cloud_stub.chat_requests:
        try:
            if request.json.get("model") == model:
                found.append(request)
        except ValueError:
            continue
    return found


def armed_gateway(make_gateway: Any, cloud_stub: Any, knowledge_stub: Any, judge_stub: Any, tmp_path: Path, *, pii: Any = None, **overrides: Any) -> Any:
    """A gateway whose upstream is the cloud stub, with state store, knowledge adapter, judge and a pseudonymiser that finds ``ENTITY_PATTERNS``."""
    from tests.pseudo_support import RegexPii

    settings: dict[str, Any] = {
        "policy": POLICY,
        "upstream_url": cloud_stub.url,
        "secrets_dir": str(make_secrets(tmp_path)),
        "state_key_file": str(make_state_key(tmp_path)),
        "data_dir": str(tmp_path / "state-data"),
        "knowledge_url": knowledge_stub.url,
        "essential_url": judge_stub.url,
    }
    settings.update(overrides)
    gateway = make_gateway(**settings)
    gateway.gw.pseudo = stage_in(gateway, pii if pii is not None else RegexPii(ENTITY_PATTERNS))
    return gateway
