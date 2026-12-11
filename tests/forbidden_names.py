"""Names that must never appear in the repository (for example the names of licensed sources).

The list itself is private and never part of the repository: it comes from the environment variable
``GATEWAY_FORBIDDEN_NAMES`` (comma-separated) and from the file ``~/.config/harness-gateway/forbidden-names.txt``
(one name per line, ``#`` starts a comment). Without either, the checks that use it are skipped.
"""

from __future__ import annotations

import os
from pathlib import Path

import pytest

FILE = Path("~/.config/harness-gateway/forbidden-names.txt").expanduser()


def forbidden_names() -> list[str]:
    names = [n.strip() for n in os.environ.get("GATEWAY_FORBIDDEN_NAMES", "").split(",")]
    if FILE.is_file():
        names += [ln.split("#", 1)[0].strip() for ln in FILE.read_text(encoding="utf-8").splitlines()]
    return sorted({n.lower() for n in names if n})


def offenders(paths: list[Path]) -> list[str]:
    names = forbidden_names()
    if not names:
        pytest.skip("no private list of forbidden names configured")
    return [p.name for p in paths if any(n in p.read_text(encoding="utf-8").lower() for n in names)]
