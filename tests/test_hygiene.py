"""Repository rules from DESIGN.md (i), 'Gemeinsame Regeln': no /tmp, no caps, no leftovers."""

from __future__ import annotations

import re
from pathlib import Path

import pytest

TMP = "/" + "tmp"
PRIVATE_TMP = "/private/" + "tmp"

OWN_FILES = [
    "pyproject.toml",
    "README.md",
    "policy.example.yaml",
    "gateway",
    "tests/conftest.py",
    "tests/stubs",
    "tests/test_app.py",
    "tests/test_restricted_invariant.py",
    "tests/test_cloud_stub.py",
    "tests/test_config.py",
    "tests/test_engine_stub.py",
    "tests/cloudkeys.py",
    "tests/escalation_support.py",
    "tests/test_escalation_environment.py",
    "tests/test_escalation_essential.py",
    "tests/test_escalation_guard.py",
    "tests/test_escalation_restricted.py",
    "tests/test_escalation_taint.py",
    "eval/pseudo",
    "tests/test_policy.py",
    "tests/gateway_server.py",
    "tests/test_transport_failures.py",
    "tests/test_transport_operations.py",
    "tests/test_transport_passthrough.py",
    "tests/test_transport_sources.py",
    "tests/test_transport_sse.py",
    "tests/test_transport_upstream.py",
]


def own_text_files(repo_root: Path):
    for entry in OWN_FILES:
        path = repo_root / entry
        if path.is_dir():
            yield from (p for p in sorted(path.rglob("*")) if p.is_file() and p.suffix in {".py", ".yaml", ".md", ".toml"})
        else:
            assert path.exists(), entry
            yield path


def test_no_path_under_tmp_in_own_files(repo_root):
    offenders = []
    for path in own_text_files(repo_root):
        # the test files that deliberately talk about the forbidden directories build the string
        for number, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
            if re.search(r'(?<![\w.])(?:' + re.escape(TMP) + "|" + re.escape(PRIVATE_TMP) + r')(?:/|\b)', line):
                offenders.append(f"{path.relative_to(repo_root)}:{number}: {line.strip()}")
    assert not offenders, "\n".join(offenders)


@pytest.mark.parametrize("word", ["max_tokens", "read_timeout", "client_timeout", "request_timeout"])
def test_gateway_package_has_no_caps(repo_root, word):
    offenders = [
        str(p.relative_to(repo_root))
        for p in sorted((repo_root / "gateway").rglob("*.py"))
        if word in p.read_text(encoding="utf-8")
    ]
    assert not offenders, offenders


def test_gateway_package_never_sets_timeout_none_or_read_limits(repo_root):
    pattern = re.compile(r"timeout\s*=\s*None|Timeout\([^)]*read\s*=")
    offenders = [
        str(p.relative_to(repo_root))
        for p in sorted((repo_root / "gateway").rglob("*.py"))
        if pattern.search(p.read_text(encoding="utf-8"))
    ]
    assert not offenders, offenders


def test_policy_example_holds_no_secret_values(repo_root):
    text = (repo_root / "policy.example.yaml").read_text(encoding="utf-8")
    assert not re.search(r"(?i)(password|bearer|sk-[a-z0-9]{8,}|api[_-]?key\s*:)", text)
