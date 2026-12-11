"""Repository rules (DESIGN.md (i), 'Gemeinsame Regeln') applied to the PII package and its eval code."""

from __future__ import annotations

import re
from pathlib import Path

import pytest

TMP = "/" + "tmp"
PRIVATE_TMP = "/private/" + "tmp"


def own_files(repo_root: Path):
    yield from sorted((repo_root / "pii").glob("*.py"))
    yield from sorted((repo_root / "eval" / "pii").glob("*.py"))
    yield from sorted((repo_root / "eval" / "pii").glob("*.txt"))
    for name in ("tests/test_pii_recognizers.py", "tests/test_pii_ner.py", "tests/test_pii_service.py", "tests/test_pii_corpus.py", "docs/pii-erkennung.md"):
        yield repo_root / name


def python_files(repo_root: Path):
    yield from sorted((repo_root / "pii").glob("*.py"))
    yield from sorted((repo_root / "eval" / "pii").glob("*.py"))


def test_no_path_under_tmp(repo_root):
    pattern = re.compile(r'(?<![\w.])(?:' + re.escape(TMP) + "|" + re.escape(PRIVATE_TMP) + r')(?:/|\b)')
    offenders = []
    for path in own_files(repo_root):
        for number, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
            if pattern.search(line):
                offenders.append(f"{path.relative_to(repo_root)}:{number}")
    assert not offenders, offenders


@pytest.mark.parametrize("word", ["max_tokens", "read_timeout", "client_timeout", "request_timeout"])
def test_no_caps_or_timeouts_in_the_pii_package(repo_root, word):
    offenders = [str(p.relative_to(repo_root)) for p in python_files(repo_root) if word in p.read_text(encoding="utf-8")]
    assert not offenders, offenders


def test_no_timeout_none_or_read_limits(repo_root):
    pattern = re.compile(r"timeout\s*=\s*None|Timeout\([^)]*read\s*=")
    assert not [str(p) for p in python_files(repo_root) if pattern.search(p.read_text(encoding="utf-8"))]


FORBIDDEN_IMPORTS = ("socket", "urllib", "urllib3", "requests", "httpx", "http.client", "aiohttp", "websockets", "huggingface_hub", "ftplib", "smtplib")


def test_pii_package_opens_no_outgoing_connection(repo_root):
    """The service and its recognizers contain no network client. (uvicorn/starlette only serve.)"""
    offenders = []
    for path in sorted((repo_root / "pii").glob("*.py")):
        text = path.read_text(encoding="utf-8")
        for mod in FORBIDDEN_IMPORTS:
            if re.search(rf"^\s*(?:import|from)\s+{re.escape(mod)}\b", text, flags=re.MULTILINE):
                offenders.append(f"{path.name}: {mod}")
        if re.search(r"https?://", text):
            offenders.append(f"{path.name}: literal URL")
    assert not offenders, offenders


def test_every_model_load_is_local_only(repo_root):
    text = (repo_root / "pii" / "ner.py").read_text(encoding="utf-8")
    for line in text.splitlines():
        if "from_pretrained(" in line:
            assert "local_files_only=True" in line, line
    assert "require_local_dir" in text
