from __future__ import annotations

import os
from pathlib import Path

import pytest
from pydantic import ValidationError

from gateway.config import (
    RESERVED_PORTS,
    ConfigError,
    Settings,
    forbidden_location,
)


def test_defaults_follow_design():
    s = Settings()
    assert s.connect_timeout_s == 10  # connection setup only
    assert (s.keepalive_idle_s, s.keepalive_interval_s, s.keepalive_probes) == (30, 10, 6)
    assert s.heartbeat_interval_s == 20
    assert s.port not in RESERVED_PORTS
    assert s.host == "127.0.0.1"


def test_reserved_ports_are_fixed():
    assert RESERVED_PORTS == {18000, 18102, 18104}


@pytest.mark.parametrize("port", sorted(RESERVED_PORTS))
def test_gateway_never_binds_reserved_ports(port):
    with pytest.raises(ValidationError, match="reserved"):
        Settings(port=port)
    with pytest.raises(ConfigError, match="reserved"):
        Settings.from_env({"GATEWAY_PORT": str(port)})


@pytest.mark.parametrize("port", sorted(RESERVED_PORTS))
def test_upstream_on_reserved_port_is_rejected(port):
    with pytest.raises(ValidationError, match="reserved"):
        Settings(upstream_url=f"http://127.0.0.1:{port}")


def test_from_env_parses_all_known_settings(tmp_path):
    env = {
        "GATEWAY_HOST": "0.0.0.0",
        "GATEWAY_PORT": "9090",
        "GATEWAY_UPSTREAM_URL": "http://litellm.example:4000/",
        "GATEWAY_CONNECT_TIMEOUT_S": "5",
        "GATEWAY_KEEPALIVE_IDLE_S": "40",
        "GATEWAY_KEEPALIVE_INTERVAL_S": "11",
        "GATEWAY_KEEPALIVE_PROBES": "7",
        "GATEWAY_HEARTBEAT_INTERVAL_S": "15",
        "GATEWAY_POLICY_FILE": str(tmp_path / "policy.yaml"),
        "GATEWAY_DATA_DIR": str(tmp_path / "data"),
        "GATEWAY_LOG_DIR": str(tmp_path / "log"),
        "GATEWAY_SECRETS_DIR": str(tmp_path / "secrets"),
        "UNRELATED": "ignored",
    }
    s = Settings.from_env(env)
    assert s.port == 9090 and s.upstream_url == "http://litellm.example:4000"
    assert s.connect_timeout_s == 5 and s.keepalive_probes == 7 and s.heartbeat_interval_s == 15
    assert s.data_dir == str(tmp_path / "data")


def test_unknown_gateway_variable_is_an_error():
    with pytest.raises(ConfigError, match="GATEWAY_READ_TIMEOUT"):
        Settings.from_env({"GATEWAY_READ_TIMEOUT": "30"})


def test_non_numeric_value_is_an_error():
    with pytest.raises(ConfigError, match="not a number"):
        Settings.from_env({"GATEWAY_PORT": "eighty"})


@pytest.mark.parametrize(
    "kwargs",
    [
        {"connect_timeout_s": 0},
        {"keepalive_idle_s": 0},
        {"keepalive_probes": 0},
        {"heartbeat_interval_s": -1},
        {"port": 0},
        {"port": 70000},
        {"upstream_url": "ftp://x"},
        {"upstream_url": "http://user:pw@host:4000"},
        {"upstream_url": "litellm"},
    ],
)
def test_invalid_values_are_rejected(kwargs):
    with pytest.raises(ValidationError):
        Settings(**kwargs)


def test_unknown_field_is_rejected():
    with pytest.raises(ValidationError):
        Settings(read_timeout_s=5)


def test_no_setting_can_cap_the_data_path():
    names = set(Settings.model_fields)
    for forbidden in ("read_timeout", "client_timeout", "request_timeout", "max_tokens"):
        assert not any(forbidden in name for name in names), forbidden
    # the only time limit is the connection setup
    assert [n for n in names if "timeout" in n] == ["connect_timeout_s"]


@pytest.mark.parametrize("name", ["policy_file", "data_dir", "log_dir", "secrets_dir"])
@pytest.mark.parametrize("base", ["/" + "tmp", "/private/" + "tmp", "/var/" + "tmp"])
def test_paths_under_tmp_are_rejected(name, base):
    with pytest.raises(ValidationError, match="must not be under"):
        Settings(**{name: base + "/gateway/x"})


def test_symlink_into_tmp_is_resolved(tmp_path):
    link = tmp_path / "innocent"
    link.symlink_to("/" + "tmp")
    assert forbidden_location(link / "state") is not None
    with pytest.raises(ValidationError, match="must not be under"):
        Settings(data_dir=str(link / "state"))


def test_relative_paths_are_rejected():
    with pytest.raises(ValidationError, match="absolute"):
        Settings(data_dir="var/data")


def test_pytest_scratch_space_is_not_under_tmp(tmp_path: Path):
    assert forbidden_location(tmp_path) is None, tmp_path
    assert not os.path.realpath(tmp_path).startswith(("/" + "tmp", "/private/" + "tmp"))
