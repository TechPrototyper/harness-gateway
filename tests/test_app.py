from __future__ import annotations

import pytest
from starlette.testclient import TestClient

from gateway.app import create_app, load_configuration, main
from gateway.config import ConfigError, load_policy_file
from gateway.policy import INVARIANTS, PolicyError


def test_health_and_status(settings, empty_policy_config):
    with TestClient(create_app(settings, empty_policy_config)) as client:
        assert client.get("/_gw/health").json() == {"status": "ok"}
        status = client.get("/_gw/status").json()
    assert status["service"] == "harness-gateway"
    assert status["invariants"] == dict(INVARIANTS)
    assert status["settings"]["keepalive"] == {"idle_s": 30, "interval_s": 10, "probes": 6}
    assert status["policy"] == {"version": 1, "clients": []}


def test_status_reports_the_package_version(settings, empty_policy_config):
    import tomllib
    from pathlib import Path

    from gateway import __version__

    project = tomllib.loads((Path(__file__).resolve().parents[1] / "pyproject.toml").read_text(encoding="utf-8"))
    assert __version__ == project["project"]["version"]
    with TestClient(create_app(settings, empty_policy_config)) as client:
        assert client.get("/_gw/status").json()["version"] == __version__


def test_status_lists_clients_but_no_secrets(settings, example_policy_path):
    policy = load_policy_file(example_policy_path)
    with TestClient(create_app(settings, policy)) as client:
        text = client.get("/_gw/status").text
    assert "hermes-gateway" in text
    assert "gateway-eval-harness" not in text  # secret names stay out of the status page


def test_v1_is_passed_through_to_the_engine(settings, empty_policy_config, engine_stub):
    with TestClient(create_app(settings, empty_policy_config)) as client:
        response = client.post(
            "/v1/chat/completions",
            json={"model": "m", "messages": [{"role": "user", "content": "hi"}]},
            headers={"X-Request-Id": "r-1"},
        )
    assert response.status_code == 200
    assert response.json()["choices"][0]["message"]["content"].startswith("tok0")
    assert response.headers["x-request-id"] == "r-1"
    assert len(engine_stub.chat_requests) == 1
    assert engine_stub.chat_requests[0].headers["x-request-id"] == "r-1"


def test_status_page_reports_the_transport_state(settings, empty_policy_config):
    with TestClient(create_app(settings, empty_policy_config)) as client:
        client.post("/v1/chat/completions", json={"model": "m", "messages": []})
        transport = client.get("/_gw/status").json()["transport"]
    assert transport["inflight"] == 0 and transport["draining"] is False
    assert transport["totals"]["requests"] == 1 and transport["totals"]["ok"] == 1
    assert transport["recent"][0]["path"] == "/v1/chat/completions"


# ----------------------------------------------------------------- validation at startup


def write_policy(tmp_path, text: str) -> str:
    path = tmp_path / "policy.yaml"
    path.write_text(text, encoding="utf-8")
    return str(path)


def test_load_configuration_without_policy_file_is_restrictive():
    settings, policy = load_configuration({})
    assert settings.policy_file is None and policy.clients == {}


def test_load_configuration_validates_the_policy_file(tmp_path, example_policy_path):
    settings, policy = load_configuration({"GATEWAY_POLICY_FILE": str(example_policy_path)})
    assert "dms-ocr" in policy.clients and settings.policy_file == str(example_policy_path)


def test_startup_fails_on_unknown_policy_key(tmp_path):
    path = write_policy(tmp_path, "version: 1\nclients:\n  a:\n    max_tokens: 10\n")
    with pytest.raises(PolicyError, match="unknown key"):
        load_configuration({"GATEWAY_POLICY_FILE": path})


def test_startup_fails_on_bad_setting():
    with pytest.raises(ConfigError):
        load_configuration({"GATEWAY_READ_TIMEOUT": "10"})


def test_main_check_ok(capsys, example_policy_path, monkeypatch):
    monkeypatch.setenv("GATEWAY_POLICY_FILE", str(example_policy_path))
    assert main(["--check"]) == 0
    assert "configuration ok" in capsys.readouterr().out


def test_main_check_reports_errors_and_exits_2(capsys, tmp_path, monkeypatch):
    path = write_policy(tmp_path, "version: 1\nclients:\n  a:\n    restricted_lock: false\n")
    monkeypatch.setenv("GATEWAY_POLICY_FILE", path)
    assert main(["--check"]) == 2
    err = capsys.readouterr().err
    assert "configuration error" in err and "invariants" in err


def test_main_check_rejects_reserved_port(capsys, monkeypatch):
    monkeypatch.setenv("GATEWAY_PORT", "18102")
    assert main(["--check"]) == 2
    assert "reserved" in capsys.readouterr().err
