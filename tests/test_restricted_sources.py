"""Private configuration of restricted sources: loading point, schema and fail-closed behaviour.

Every value in here is synthetic and neutral. The real file lives outside the repository.
"""

from __future__ import annotations

import json
import os
from pathlib import Path

import httpx
import pytest
import yaml

from gateway.config import ConfigError, Settings, parse_policy_text
from gateway.restricted_sources import (
    DEFAULT_PATH,
    REASON_MARK,
    REASON_TOOL,
    REASON_UNAVAILABLE,
    load_restricted_sources,
    parse_restricted_sources,
    resolve_path,
)
from tests.conftest import SYNTHETIC_RESTRICTED_SOURCES, write_restricted_sources
from tests.test_transport_passthrough import chat_body

TOKEN = "restricted-wiring-token-0123456789"
POLICY = parse_policy_text(
    yaml.safe_dump(
        {
            "version": 1,
            "clients": {
                "cloudy": {
                    "sensitivity": "intern",
                    "token_secret": "restricted-secret",
                    "cloud": {"mode": "on-request", "models": ["cloud-a"]},
                }
            },
        }
    )
)
ESCALATE = {"X-Inference-Client-Id": "cloudy", "Authorization": f"Bearer {TOKEN}", "X-Gateway-Escalate": "cloud-a"}


# --------------------------------------------------------------------------- location and schema


def test_the_default_location_is_in_the_users_config_directory_and_the_setting_overrides_it():
    assert DEFAULT_PATH == "~/.config/harness-gateway/restricted-sources.yaml"
    assert resolve_path(None) == os.path.expanduser(DEFAULT_PATH)
    assert resolve_path("/etc/elsewhere.yaml") == "/etc/elsewhere.yaml"
    assert Settings.from_env({"GATEWAY_RESTRICTED_SOURCES_FILE": "/etc/elsewhere.yaml"}).restricted_sources_file == "/etc/elsewhere.yaml"
    assert Settings().restricted_sources_file is None


def test_the_setting_refuses_a_location_the_os_cleans_up():
    with pytest.raises((ConfigError, ValueError)):
        Settings(restricted_sources_file="/" + "tmp/restricted-sources.yaml")


def test_a_valid_file_loads(restricted_sources_file):
    loaded = load_restricted_sources(str(restricted_sources_file))
    assert loaded.status == "ok" and not loaded.fail_closed
    assert loaded.tool_patterns == ("synthetic_restricted_*",)
    assert loaded.summary() == {
        "status": "ok", "detail": "", "tool_patterns": 1, "source_ids": 1, "provenance_marks": 1, "fingerprint_index": False,
    }


def test_the_summary_carries_no_values_and_no_path(restricted_sources_file):
    text = json.dumps(load_restricted_sources(str(restricted_sources_file)).summary())
    assert "synthetic" not in text and str(restricted_sources_file.parent) not in text


@pytest.mark.parametrize(
    "document",
    [
        "",
        "- a list\n",
        "version: 2\ntool_patterns: [x]\n",
        "version: true\ntool_patterns: [x]\n",
        "tool_patterns: [x]\n",
        "version: 1\n",
        "version: 1\ntool_patterns: []\nsource_ids: []\n",
        "version: 1\ntool_patterns: x\n",
        "version: 1\ntool_patterns: [\"\"]\n",
        "version: 1\ntool_patterns: [1]\n",
        "version: 1\ntool_patterns: [x, x]\n",
        "version: 1\ntool_patterns: [x]\nunknown_key: 1\n",
        "version: 1\ntool_patterns: [x]\ntool_patterns: [y]\n",
        "version: 1\ntool_patterns: [x]\nfingerprint_index: relative/index.bin\n",
        "version: 1\ntool_patterns: [x]\nfingerprint_index: /nonexistent-dir/index.bin\n",
        "version: 1\ntool_patterns: [" + "a" * 257 + "]\n",
        "version: 1\ntool_patterns: [x\n",
    ],
)
def test_an_invalid_document_fails_closed(document):
    loaded = parse_restricted_sources(document)
    assert loaded.status == "invalid" and loaded.fail_closed
    assert loaded.request_taint(b'{"messages": []}') == REASON_UNAVAILABLE


def test_an_error_names_the_problem_but_never_a_value():
    loaded = parse_restricted_sources("version: 1\ntool_patterns: [secret-value]\nunknown_key: secret-value\n")
    assert "secret-value" not in loaded.detail and "unknown_key" in loaded.detail


def test_a_fingerprint_index_must_exist(tmp_path):
    index = tmp_path / "index.bin"
    index.write_bytes(b"x")
    loaded = parse_restricted_sources(f"version: 1\nsource_ids: [a]\nfingerprint_index: {index}\n")
    assert loaded.status == "ok" and loaded.fingerprint_index == str(index)


# --------------------------------------------------------------------------- file checks


def test_a_missing_file_fails_closed(tmp_path):
    loaded = load_restricted_sources(str(tmp_path / "nowhere.yaml"))
    assert loaded.status == "missing" and loaded.fail_closed


@pytest.mark.parametrize("mode", [0o644, 0o640, 0o660, 0o604, 0o400, 0o700, 0o666])
def test_a_file_that_is_not_0600_fails_closed(tmp_path, mode):
    path = write_restricted_sources(tmp_path / "p", mode=mode)
    loaded = load_restricted_sources(str(path))
    assert loaded.status == "insecure" and loaded.fail_closed


def test_a_symlink_is_refused(tmp_path):
    real = write_restricted_sources(tmp_path / "real")
    link = tmp_path / "link.yaml"
    link.symlink_to(real)
    assert load_restricted_sources(str(link)).fail_closed


def test_a_directory_and_an_unreadable_file_fail_closed(tmp_path):
    assert load_restricted_sources(str(tmp_path)).fail_closed
    path = write_restricted_sources(tmp_path / "p")
    path.write_bytes(b"\xff\xfe\x00")
    path.chmod(0o600)
    assert load_restricted_sources(str(path)).status == "invalid"


def test_an_oversize_file_fails_closed(tmp_path):
    path = write_restricted_sources(tmp_path / "p", text="version: 1\n# " + "x" * 1_100_000 + "\nsource_ids: [a]\n")
    assert load_restricted_sources(str(path)).status == "invalid"


# --------------------------------------------------------------------------- what taints a request


def chat(**extra) -> bytes:
    return json.dumps({"model": "m", "messages": [{"role": "user", "content": "hallo"}], **extra}).encode()


def test_a_request_without_a_match_is_not_tainted(restricted_sources_file):
    loaded = load_restricted_sources(str(restricted_sources_file))
    assert loaded.request_taint(chat()) is None
    assert loaded.request_taint(chat(tools=[{"type": "function", "function": {"name": "send_text"}}])) is None


@pytest.mark.parametrize(
    "extra",
    [
        {"tools": [{"type": "function", "function": {"name": "synthetic_restricted_search"}}]},
        {"tools": [{"name": "synthetic_restricted_x"}]},
        {"messages": [{"role": "assistant", "tool_calls": [{"function": {"name": "synthetic_restricted_lookup", "arguments": "{}"}}]}]},
        {"messages": [{"role": "tool", "name": "synthetic_restricted_fetch", "content": "x"}]},
    ],
)
def test_a_tool_that_matches_a_pattern_taints(restricted_sources_file, extra):
    loaded = load_restricted_sources(str(restricted_sources_file))
    assert loaded.request_taint(chat(**extra)) == REASON_TOOL


@pytest.mark.parametrize(
    "content",
    ["Quelle: SYNTHETIC-RESTRICTED-MARK Seite 3", [{"type": "text", "text": "aus synthetic-restricted-source kopiert"}]],
)
def test_a_provenance_mark_or_source_id_in_the_text_taints(restricted_sources_file, content):
    loaded = load_restricted_sources(str(restricted_sources_file))
    body = json.dumps({"messages": [{"role": "user", "content": content}]}).encode()
    assert loaded.request_taint(body) == REASON_MARK


def test_a_body_that_cannot_be_judged_counts_as_tainted(restricted_sources_file):
    loaded = load_restricted_sources(str(restricted_sources_file))
    assert loaded.request_taint(b"not json") == REASON_UNAVAILABLE
    assert loaded.request_taint(b"[1, 2]") == REASON_UNAVAILABLE


# --------------------------------------------------------------------------- the gateway


@pytest.fixture
def secrets(tmp_path: Path) -> Path:
    directory = tmp_path / "secrets"
    directory.mkdir()
    token = directory / "restricted-secret"
    token.write_text(TOKEN + "\n", encoding="utf-8")
    token.chmod(0o600)
    return directory


def post(gateway, body: bytes, headers: dict[str, str]) -> httpx.Response:
    return httpx.post(gateway.url + "/v1/chat/completions", content=body, headers={"Content-Type": "application/json", **headers}, timeout=30)


def test_a_gateway_with_a_valid_private_file_grants_the_escalation_as_before(make_gateway, secrets, cloud_stub, knowledge_stub, judge_stub):
    # since AP-16 a granted escalation also needs the knowledge adapter (licensed-source check) and the judge (carrying-entity test)
    gateway = make_gateway(policy=POLICY, secrets_dir=str(secrets), upstream_url=cloud_stub.url, knowledge_url=knowledge_stub.url, essential_url=judge_stub.url)
    gateway.gw.pseudo = _identity_pseudo()
    response = post(gateway, chat_body("x", stream=False), ESCALATE)
    assert response.status_code == 200, response.text
    assert gateway.gw.restricted.status == "ok"


def _identity_pseudo():
    from tests.pseudo_support import RegexPii
    from gateway.stages.pseudo import PseudoStage

    return PseudoStage(RegexPii({"PERSON": r"Maria Schneider"}))


@pytest.mark.parametrize("problem", ["missing", "mode", "invalid"])
def test_without_a_usable_private_file_the_gateway_refuses_every_escalation(make_gateway, secrets, cloud_stub, tmp_path, problem):
    if problem == "missing":
        location = tmp_path / "none" / "restricted-sources.yaml"
    elif problem == "mode":
        location = write_restricted_sources(tmp_path / "wide", mode=0o644)
    else:
        location = write_restricted_sources(tmp_path / "bad", text="version: 1\nunknown: [a]\n")
    gateway = make_gateway(policy=POLICY, secrets_dir=str(secrets), upstream_url=cloud_stub.url, restricted_sources_file=str(location))
    gateway.gw.pseudo = _identity_pseudo()
    assert gateway.gw.restricted.fail_closed
    response = post(gateway, chat_body("x", stream=False), ESCALATE)
    assert response.status_code == 403 and response.json()["error"]["code"] == "escalation_locked"
    assert cloud_stub.chat_requests == []
    # ordinary traffic is not affected, only the ways out
    plain = post(gateway, chat_body("x", stream=False), {"X-Inference-Client-Id": "cloudy"})
    assert plain.status_code == 200
    status = httpx.get(gateway.url + "/_gw/status", timeout=10).json()["restricted_sources"]
    assert status["status"] != "ok" and "detail" in status
    assert str(location.parent) not in json.dumps(status)


def test_a_restricted_tool_in_the_request_blocks_the_escalation(make_gateway, secrets, cloud_stub):
    gateway = make_gateway(policy=POLICY, secrets_dir=str(secrets), upstream_url=cloud_stub.url)
    gateway.gw.pseudo = _identity_pseudo()
    body = json.loads(chat_body("x", stream=False))
    body["tools"] = [{"type": "function", "function": {"name": "synthetic_restricted_search", "parameters": {"type": "object"}}}]
    response = post(gateway, json.dumps(body).encode(), ESCALATE)
    assert response.status_code == 403 and response.json()["error"]["code"] == "escalation_locked"
    assert cloud_stub.chat_requests == []


def test_a_provenance_mark_in_the_text_blocks_the_escalation(make_gateway, secrets, cloud_stub):
    gateway = make_gateway(policy=POLICY, secrets_dir=str(secrets), upstream_url=cloud_stub.url)
    gateway.gw.pseudo = _identity_pseudo()
    response = post(gateway, chat_body("Zitat aus synthetic-restricted-mark", stream=False), ESCALATE)
    assert response.status_code == 403
    assert cloud_stub.chat_requests == []


def test_the_default_synthetic_document_is_what_the_fixture_writes():
    assert parse_restricted_sources(SYNTHETIC_RESTRICTED_SOURCES).status == "ok"
