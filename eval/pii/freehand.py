"""Loader for the hand-written test texts (``freehand.txt``).

The synthetic corpus is produced by templates written by the same author as the detector.
To make that bias visible, a small set of texts was written by hand in free form, without a
template. Entities are marked inline as ``[[TYPE|text]]``; texts are separated by a line
containing only ``---``. Lines starting with ``#`` before the first text are comments.
"""

from __future__ import annotations

import re
from pathlib import Path
from typing import Any

from pii.types import ENTITY_TYPES

_MARK = re.compile(r"\[\[([A-Z]+)\|(.+?)\]\]", re.DOTALL)


def parse_marked(marked: str) -> tuple[str, list[dict[str, Any]]]:
    out: list[str] = []
    ents: list[dict[str, Any]] = []
    pos = 0
    cursor = 0
    for m in _MARK.finditer(marked):
        etype, surface = m.group(1), m.group(2)
        if etype not in ENTITY_TYPES:
            raise ValueError(f"unknown type {etype!r}")
        chunk = marked[cursor:m.start()]
        out.append(chunk)
        pos += len(chunk)
        ents.append({"start": pos, "end": pos + len(surface), "type": etype})
        out.append(surface)
        pos += len(surface)
        cursor = m.end()
    out.append(marked[cursor:])
    return "".join(out), ents


def load_freehand(path: Path) -> list[dict[str, Any]]:
    raw = path.read_text(encoding="utf-8")
    blocks = re.split(r"^---\s*$", raw, flags=re.MULTILINE)
    docs: list[dict[str, Any]] = []
    for block in blocks:
        lines = [ln for ln in block.strip("\n").splitlines()]
        while lines and lines[0].startswith("#"):
            lines.pop(0)
        marked = "\n".join(lines).strip("\n")
        if not marked.strip():
            continue
        text, ents = parse_marked(marked)
        docs.append({"id": f"freehand-{len(docs) + 1:02d}", "genre": "freehand", "text": text, "entities": ents})
    return docs
