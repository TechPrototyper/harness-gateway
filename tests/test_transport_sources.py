"""Acceptance (DESIGN.md AP-02): the sources contain no read limit and no timer around the data path."""

from __future__ import annotations

import re
from pathlib import Path

import pytest

#: Patterns that would limit reading, writing or waiting in the data path.
FORBIDDEN = {
    r"\.settimeout\(": "socket timeout",
    r"\bwait_for\(": "asyncio.wait_for",
    r"\bfail_after\(": "anyio.fail_after",
    r"\bmove_on_after\(": "anyio.move_on_after",
    r"\bfail_at\(": "anyio.fail_at",
    r"\bmove_on_at\(": "anyio.move_on_at",
    r"\btimeout\s*=": "timeout keyword",
    r"asyncio\.timeout(?:_at)?\(": "asyncio.timeout",
    r"\bread_timeout|\bclient_timeout|\brequest_timeout|\bmax_tokens": "forbidden names",
    r"Timeout\([^)]*\b(read|write|pool)\s*=": "Timeout with read/write/pool",
}

#: (file, pattern) pairs that are allowed, each with its reason.
ALLOWED = {
    # the one limit of the data path: connection setup (DESIGN.md (b), streaming rule 1)
    ("gateway/transport/netbackend.py", r"asyncio\.timeout(?:_at)?\("),
}


def sources(repo_root: Path):
    return sorted((repo_root / "gateway").rglob("*.py"))


@pytest.mark.parametrize("pattern", sorted(FORBIDDEN))
def test_no_time_limit_in_the_gateway_sources(repo_root, pattern):
    offenders = []
    for path in sources(repo_root):
        relative = str(path.relative_to(repo_root))
        if (relative, pattern) in ALLOWED:
            continue
        for number, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
            code = line.split("#", 1)[0]
            if re.search(pattern, code):
                offenders.append(f"{relative}:{number}: {line.strip()}")
    assert not offenders, "\n".join(offenders)


def test_the_connect_limit_is_the_only_allowed_exception_and_sits_in_one_place(repo_root):
    hits = []
    for path in sources(repo_root):
        for number, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
            if re.search(r"asyncio\.timeout(?:_at)?\(", line.split("#", 1)[0]):
                hits.append(f"{path.relative_to(repo_root)}:{number}")
    assert len(hits) == 1 and hits[0].startswith("gateway/transport/netbackend.py")


def test_uvicorn_idle_limit_is_not_a_request_limit(repo_root):
    """``timeout_keep_alive`` applies between two requests on one connection, never to a request in flight."""
    text = (repo_root / "gateway" / "server.py").read_text(encoding="utf-8")
    assert "timeout_keep_alive=75" in text and "timeout_graceful_shutdown=None" in text
