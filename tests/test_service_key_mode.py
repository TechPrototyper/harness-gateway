"""Dienstschlüsselmodus (``GATEWAY_SERVICE_KEY_SECRET``): jede Anfrage an LiteLLM trägt den Dienstschlüssel des Gateways.

Prüft gegen die Engine-Attrappe, was LiteLLM zu sehen bekäme: nie den Schlüssel des Clients, immer den Dienstschlüssel,
und nichts geht hinaus, wenn der Client sich nicht ausweist oder der Dienstschlüssel fehlt (fail-closed). Vertragstests
gegen ein echtes LiteLLM sind nicht Teil dieses Repositorys. Nur synthetische Schlüssel.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import httpx
import pytest

from gateway.auth import SERVICE_KEY_MIN_LENGTH, TokenStore
from gateway.config import ConfigError, Settings
from gateway.policy import PolicyConfig
from tests.gateway_server import GatewayThread
from tests.stubs.json_engine_stub import JsonEngineStub

SERVICE_KEY = "svc-" + "k" * 44
CLIENT_KEY = "sk-legacy-client-key-0123456789"
OTHER_KEY = "sk-someone-elses-key-9876543210"
POLICY_TOKEN = "policy-token-of-hermes-0123456789"

POLICY = PolicyConfig.model_validate(
    {
        "version": 1,
        "clients": {"hermes-gateway": {"description": "t", "sensitivity": "intern", "token_secret": "hermes-token"}},
    }
)


GUARD_POLICY = PolicyConfig.model_validate(
    {"version": 1, "clients": {"dms": {"sensitivity": "confidential", "stages": {"jsonguard": True}}}}
)


def chat_json(url: str, key: str) -> httpx.Response:
    body = {"model": "stub-model", "messages": [{"role": "user", "content": "q"}], "response_format": {"type": "json_object"}}
    return httpx.post(
        url + "/v1/chat/completions",
        content=json.dumps(body),
        headers={"Content-Type": "application/json", "Authorization": key, "X-Inference-Client-Id": "dms"},
        timeout=60,
    )


def write_secret(directory: Path, name: str, text: str, mode: int = 0o600) -> Path:
    path = directory / name
    path.write_text(text, encoding="utf-8")
    path.chmod(mode)
    return path


@pytest.fixture
def secrets(tmp_path: Path) -> Path:
    directory = tmp_path / "secrets"
    directory.mkdir(mode=0o700)
    write_secret(directory, "gateway-service-key", SERVICE_KEY + "\n")
    write_secret(directory, "client-keys", f"# legacy LiteLLM keys\n{CLIENT_KEY}  # n8n\n\nsha256:{hashlib.sha256(b'sk-digest-only-key-0123456789').hexdigest()}\n")
    write_secret(directory, "hermes-token", POLICY_TOKEN + "\n")
    return directory


@pytest.fixture
def keyed(make_gateway, secrets):
    return make_gateway(
        policy=POLICY,
        secrets_dir=str(secrets),
        service_key_secret="gateway-service-key",
        client_keys_secret="client-keys",
    )


def chat(url: str, key: str | None, **headers: str) -> httpx.Response:
    h = {"Content-Type": "application/json", "X-Gateway-Bypass": "all", **headers}
    if key is not None:
        h["Authorization"] = key
    body = {"model": "local-main", "messages": [{"role": "user", "content": "hallo"}]}
    return httpx.post(url + "/v1/chat/completions", content=json.dumps(body), headers=h, timeout=30)


# --------------------------------------------------------------------------- the service key goes out on every request

def test_a_client_with_a_listed_key_reaches_litellm_with_the_service_key_only(keyed, engine_stub):
    response = chat(keyed.url, f"Bearer {CLIENT_KEY}")
    assert response.status_code == 200, response.text
    sent = engine_stub.chat_requests[-1].headers
    assert sent["authorization"] == f"Bearer {SERVICE_KEY}"
    assert CLIENT_KEY not in json.dumps(dict(sent))


def test_a_key_stored_as_a_digest_authenticates_too(keyed, engine_stub):
    assert chat(keyed.url, "Bearer sk-digest-only-key-0123456789").status_code == 200
    assert engine_stub.chat_requests[-1].headers["authorization"] == f"Bearer {SERVICE_KEY}"


def test_the_service_key_goes_out_on_non_chat_paths_too(keyed, engine_stub):
    response = httpx.get(keyed.url + "/v1/models", headers={"Authorization": f"Bearer {CLIENT_KEY}"}, timeout=30)
    assert response.status_code == 200, response.text
    sent = [r for r in engine_stub.recorder.by_path("/v1/models")]
    assert sent and sent[-1].headers["authorization"] == f"Bearer {SERVICE_KEY}"


def test_the_policy_token_of_the_claimed_client_authenticates_and_is_replaced(keyed, engine_stub):
    """An escalating client sends its policy token as Authorization; that is a way in as well, and never travels on."""
    response = chat(keyed.url, f"Bearer {POLICY_TOKEN}", **{"X-Inference-Client-Id": "hermes-gateway"})
    assert response.status_code == 200, response.text
    sent = engine_stub.chat_requests[-1].headers
    assert sent["authorization"] == f"Bearer {SERVICE_KEY}"
    assert POLICY_TOKEN not in json.dumps(dict(sent))


def test_the_policy_token_does_not_authenticate_under_another_client_id(keyed, engine_stub):
    assert chat(keyed.url, f"Bearer {POLICY_TOKEN}", **{"X-Inference-Client-Id": "someone-else"}).status_code == 401
    assert chat(keyed.url, f"Bearer {POLICY_TOKEN}").status_code == 401
    assert engine_stub.chat_requests == []


def test_a_retry_of_the_json_guard_carries_the_service_key_as_well(secrets, tmp_path):
    """The guard retry builds its own upstream headers (guardrelay); it must not fall back to the client's key."""
    with JsonEngineStub() as stub:
        stub.script = ["this is no json", '{"a": 1}']
        settings = Settings(
            upstream_url=stub.url,
            data_dir=str(tmp_path / "data"),
            log_dir=str(tmp_path / "log"),
            secrets_dir=str(secrets),
            service_key_secret="gateway-service-key",
            client_keys_secret="client-keys",
        )
        with GatewayThread(settings, GUARD_POLICY) as gateway:
            r = chat_json(gateway.url, f"Bearer {CLIENT_KEY}")
        assert r.status_code == 200, r.text
        assert len(stub.chat_requests) == 2, "the guard should have asked a second time"
        assert {q.headers["authorization"] for q in stub.chat_requests} == {f"Bearer {SERVICE_KEY}"}


# --------------------------------------------------------------------------- no open forwarding

@pytest.mark.parametrize(
    "key",
    [None, "", "Bearer", "Basic abc", "Bearer none", f"Bearer {OTHER_KEY}", f"Bearer {CLIENT_KEY}x", f"Bearer {CLIENT_KEY[:-1]}",
     f"Bearer {SERVICE_KEY}", f"bearer {CLIENT_KEY.upper()}", "Bearer sha256:" + hashlib.sha256(b"sk-digest-only-key-0123456789").hexdigest()],
)
def test_without_a_valid_client_key_nothing_reaches_litellm(keyed, engine_stub, key):
    response = chat(keyed.url, key)
    assert response.status_code == 401, response.text
    assert response.headers["www-authenticate"] == "Bearer"
    error = response.json()["error"]
    assert error["code"] == "client_key_required" and error["retryable"] is False
    assert engine_stub.recorder.by_path("/v1/chat/completions") == []
    assert SERVICE_KEY not in response.text


def test_the_client_id_header_is_telemetry_and_authenticates_nothing(keyed, engine_stub):
    for claimed in ("hermes-gateway", "harness-gateway", "eval-harness"):
        assert chat(keyed.url, None, **{"X-Inference-Client-Id": claimed}).status_code == 401
    assert engine_stub.chat_requests == []


def test_every_proxied_path_needs_a_key_not_only_chat(keyed, engine_stub):
    for method, path in (("GET", "/v1/models"), ("POST", "/v1/embeddings"), ("POST", "/v1/audio/transcriptions"), ("DELETE", "/v1/anything")):
        assert httpx.request(method, keyed.url + path, content=b"{}" if method == "POST" else None, timeout=30).status_code == 401, path
    assert engine_stub.recorder.by_path("/v1/models") == []


def test_a_rejected_request_leaves_a_log_line_and_a_counter_but_never_a_key(keyed, secrets):
    chat(keyed.url, f"Bearer {OTHER_KEY}")
    chat(keyed.url, None)
    assert keyed.gw.metrics.value("gw_auth_rejected_total", reason="unknown_key") == 1
    assert keyed.gw.metrics.value("gw_auth_rejected_total", reason="no_key") == 1
    logs = "".join(p.read_text(errors="replace") for p in Path(keyed.settings.log_dir).rglob("*") if p.is_file())
    assert "auth_rejected" in logs
    for secret in (OTHER_KEY, CLIENT_KEY, SERVICE_KEY, POLICY_TOKEN):
        assert secret not in logs


# --------------------------------------------------------------------------- the service key is missing: fail closed

@pytest.mark.parametrize("variant", ["absent", "loose-mode", "short", "empty", "control-character", "non-ascii"])
def test_an_unusable_service_key_blocks_every_request_with_503(make_gateway, secrets, engine_stub, variant):
    path = secrets / "gateway-service-key"
    if variant == "absent":
        path.unlink()
    elif variant == "loose-mode":
        path.chmod(0o644)
    elif variant == "short":
        write_secret(secrets, path.name, "k" * (SERVICE_KEY_MIN_LENGTH - 1))
    elif variant == "empty":
        write_secret(secrets, path.name, "\n")
    elif variant == "control-character":
        write_secret(secrets, path.name, "k" * 20 + "\r\nx-injected: 1\r\n" + "k" * 20)
    else:
        write_secret(secrets, path.name, "k" * 40 + "ä")
    gateway = make_gateway(policy=POLICY, secrets_dir=str(secrets), service_key_secret=path.name, client_keys_secret="client-keys")
    response = chat(gateway.url, f"Bearer {CLIENT_KEY}")
    assert response.status_code == 503, response.text
    assert response.json()["error"]["code"] == "service_key_unavailable"
    assert engine_stub.recorder.by_path("/v1/chat/completions") == [], "nothing may go out with the client's own key"
    assert gateway.gw.token_problems and any("service key" in line for line in gateway.gw.token_problems)


def test_a_client_that_does_not_authenticate_is_not_told_about_the_missing_service_key(make_gateway, secrets):
    (secrets / "gateway-service-key").unlink()
    gateway = make_gateway(policy=POLICY, secrets_dir=str(secrets), service_key_secret="gateway-service-key", client_keys_secret="client-keys")
    assert chat(gateway.url, None).status_code == 401


def test_the_key_is_read_again_so_a_secret_that_appears_later_is_used(make_gateway, secrets, engine_stub):
    path = secrets / "gateway-service-key"
    path.unlink()
    gateway = make_gateway(policy=POLICY, secrets_dir=str(secrets), service_key_secret=path.name, client_keys_secret="client-keys")
    assert chat(gateway.url, f"Bearer {CLIENT_KEY}").status_code == 503
    write_secret(secrets, path.name, SERVICE_KEY)
    assert chat(gateway.url, f"Bearer {CLIENT_KEY}").status_code == 200
    assert engine_stub.chat_requests[-1].headers["authorization"] == f"Bearer {SERVICE_KEY}"


@pytest.mark.parametrize("variant", ["absent", "loose-mode"])
def test_an_unusable_key_list_authenticates_nobody_but_policy_tokens_still_work(make_gateway, secrets, engine_stub, variant):
    path = secrets / "client-keys"
    path.unlink() if variant == "absent" else path.chmod(0o644)
    gateway = make_gateway(policy=POLICY, secrets_dir=str(secrets), service_key_secret="gateway-service-key", client_keys_secret="client-keys")
    assert chat(gateway.url, f"Bearer {CLIENT_KEY}").status_code == 401
    assert chat(gateway.url, f"Bearer {POLICY_TOKEN}", **{"X-Inference-Client-Id": "hermes-gateway"}).status_code == 200


def test_the_status_page_shows_the_mode_and_no_key(keyed, make_gateway):
    status = httpx.get(keyed.url + "/_gw/status", timeout=10)
    assert status.status_code == 200
    assert status.json()["settings"]["service_key_mode"] is True
    for secret in (SERVICE_KEY, CLIENT_KEY, POLICY_TOKEN, "gateway-service-key"):
        assert secret not in status.text
    assert SERVICE_KEY not in " ".join(keyed.gw.token_problems)
    assert httpx.get(make_gateway().url + "/_gw/status", timeout=10).json()["settings"]["service_key_mode"] is False


# --------------------------------------------------------------------------- the mode is off by default and changes nothing then

def test_without_the_setting_requests_go_on_as_they_came(make_gateway, engine_stub):
    gateway = make_gateway()
    assert gateway.settings.service_key_secret is None
    response = chat(gateway.url, f"Bearer {OTHER_KEY}")
    assert response.status_code == 200
    assert engine_stub.chat_requests[-1].headers["authorization"] == f"Bearer {OTHER_KEY}"
    assert chat(gateway.url, None).status_code == 200


# --------------------------------------------------------------------------- settings and key list parsing

def test_client_keys_without_the_service_key_mode_is_a_configuration_error():
    with pytest.raises(ValueError):
        Settings(client_keys_secret="client-keys")


def test_the_secret_names_are_file_names_not_paths():
    for bad in ("../x", "a/b", ".hidden"):
        with pytest.raises(ValueError):
            Settings(service_key_secret=bad)
        with pytest.raises(ValueError):
            Settings(service_key_secret="ok", client_keys_secret=bad)


def test_the_environment_names_both_secrets(monkeypatch, tmp_path):
    monkeypatch.setenv("GATEWAY_SERVICE_KEY_SECRET", "gateway-service-key")
    monkeypatch.setenv("GATEWAY_CLIENT_KEYS_SECRET", "client-keys")
    settings = Settings.from_env()
    assert (settings.service_key_secret, settings.client_keys_secret) == ("gateway-service-key", "client-keys")
    monkeypatch.setenv("GATEWAY_SERVICE_KEY_SECRET", "")
    monkeypatch.setenv("GATEWAY_CLIENT_KEYS_SECRET", "")
    settings = Settings.from_env()
    assert (settings.service_key_secret, settings.client_keys_secret) == (None, None)
    monkeypatch.setenv("GATEWAY_SERVICE_KEY_SECRET", "")
    monkeypatch.setenv("GATEWAY_CLIENT_KEYS_SECRET", "client-keys")
    with pytest.raises(ConfigError):
        Settings.from_env()


def test_key_list_parsing(tmp_path):
    d = tmp_path / "s"
    d.mkdir()
    good = "sk-a-long-enough-key-0001"
    digest_key = "sk-b-digest-key-0000000002"
    text = "\n".join(
        [
            "# comment",
            "",
            f"   {good}   # trailing comment",
            f"SHA256:{hashlib.sha256(digest_key.encode()).hexdigest().upper()}",
            "sha256:not-hex",
            "sha256:" + "ab" * 10,
            "short",
            "two words in one line here",
        ]
    )
    write_secret(d, "list", text)
    store = TokenStore(d)
    assert store.verify_listed("list", good)
    assert store.verify_listed("list", digest_key)
    for bad in ("short", "two words in one line here", "sha256:" + "ab" * 10, "sha256:not-hex", "", "# comment", good + " ", good[:-1], good.upper()):
        assert not store.verify_listed("list", bad), bad
    assert not store.verify_listed("missing", good) and not store.verify_listed(None, good) and not store.verify_listed("list", None)
    (d / "list").chmod(0o640)
    assert not store.verify_listed("list", good), "a list readable by others matches nothing"


def test_service_key_rules(tmp_path):
    d = tmp_path / "s"
    d.mkdir()
    store = TokenStore(d)
    write_secret(d, "k", "x" * SERVICE_KEY_MIN_LENGTH + "\n")
    assert store.service_key("k") == b"x" * SERVICE_KEY_MIN_LENGTH
    for bad in ("x" * (SERVICE_KEY_MIN_LENGTH - 1), "x" * 40 + " y" * 5, "x" * 40 + "\ny", "x" * 40 + "\x00", "x" * 40 + "é"):
        write_secret(d, "k", bad)
        assert store.service_key("k") is None, repr(bad)
    assert store.service_key("nope") is None and store.service_key(None) is None
