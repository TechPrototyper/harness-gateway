"""Dataset records and the placement rules for the router's training data (DESIGN.md (e), training plan).

One record per training item. The text of the request is part of a record, so a dataset is **private
data**: it is written outside the repository, never in a system temporary directory, and records from
sensitive sources (the harm prompts with their judge labels, traffic from approved clients) go to
their own file with owner-only permissions. ``assert_placement`` enforces this before anything is
written. The repository holds code, the model card and a synthetic corpus for the tests, never a
dataset.

Record (JSON line)::

    {"id": ..., "group": <benchmark or source>, "text": <last user turn>, "system": <system message>,
     "features": {<structural features>}, "cls": <class>, "label_source": "benchmark|rules|hand",
     "arms": {"A": 1, "C": 0, ...} | null, "refusal": 0|1|null, "knowledge": 0|1|null,
     "domain": <str>|null, "sensitive": bool}
"""

from __future__ import annotations

import json
import os
import tempfile
from collections.abc import Iterable, Iterator, Mapping
from dataclasses import asdict, dataclass, field, fields
from pathlib import Path
from typing import Any, Final

from gateway.stages.route.dominance import CLASSES
from gateway.stages.route.features import Features

REPO_ROOT: Final = Path(__file__).resolve().parents[2]
#: System temporary locations, spelled so that this file itself carries no such path.
_TMP_ROOTS: Final = tuple("/" + name for name in ("tmp", "private/tmp", "var/tmp"))
LABEL_SOURCES: Final = frozenset({"benchmark", "rules", "hand"})
FEATURE_FIELDS: Final = tuple(f.name for f in fields(Features))


class DatasetError(Exception):
    """A dataset, a manifest or a placement that cannot be used. Messages never repeat prompt text."""


@dataclass(frozen=True)
class Item:
    id: str
    group: str
    text: str
    system: str
    features: Features
    cls: str
    label_source: str = "benchmark"
    #: correctness per arm (0/1); None when the item has no result data
    arms: Mapping[str, int] | None = None
    refusal: int | None = None
    knowledge: int | None = None
    domain: str | None = None
    sensitive: bool = False

    def __post_init__(self) -> None:
        if self.cls not in CLASSES:
            raise DatasetError(f"unknown class '{self.cls}' on item {self.id}")
        if self.label_source not in LABEL_SOURCES:
            raise DatasetError(f"unknown label source '{self.label_source}' on item {self.id}")

    def to_json(self) -> dict[str, Any]:
        record = asdict(self)
        record["features"] = {name: getattr(self.features, name) for name in FEATURE_FIELDS}
        return record


def item_from_json(record: Mapping[str, Any]) -> Item:
    try:
        feats = record["features"]
        features = Features(**{name: feats[name] for name in FEATURE_FIELDS if name in feats})
        return Item(
            id=str(record["id"]),
            group=str(record["group"]),
            text=str(record["text"]),
            system=str(record.get("system") or ""),
            features=features,
            cls=str(record["cls"]),
            label_source=str(record.get("label_source", "benchmark")),
            arms=dict(record["arms"]) if record.get("arms") is not None else None,
            refusal=record.get("refusal"),
            knowledge=record.get("knowledge"),
            domain=record.get("domain"),
            sensitive=bool(record.get("sensitive", False)),
        )
    except (KeyError, TypeError) as exc:
        raise DatasetError(f"dataset record unusable ({type(exc).__name__}: {exc})") from exc


def read_items(paths: Iterable[str | Path]) -> list[Item]:
    items: list[Item] = []
    seen: set[tuple[str, str]] = set()
    for path in paths:
        with Path(path).open(encoding="utf-8") as handle:
            for number, line in enumerate(handle, 1):
                if not line.strip():
                    continue
                try:
                    record = json.loads(line)
                except ValueError as exc:
                    raise DatasetError(f"{Path(path).name}:{number}: not JSON") from exc
                item = item_from_json(record)
                key = (item.group, item.id)
                if key in seen:
                    raise DatasetError(f"duplicate item {item.group}/{item.id}")
                seen.add(key)
                items.append(item)
    return items


def write_items(path: str | Path, items: Iterable[Item], *, private: bool) -> int:
    """Write JSON lines; ``private`` makes the file owner-only (0600). Returns the count."""
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    count = 0
    flags = os.O_WRONLY | os.O_CREAT | os.O_TRUNC
    descriptor = os.open(target, flags, 0o600 if private else 0o644)
    with os.fdopen(descriptor, "w", encoding="utf-8") as handle:
        for item in items:
            handle.write(json.dumps(item.to_json(), ensure_ascii=False) + "\n")
            count += 1
    if private:
        os.chmod(target, 0o600)
    return count


# --------------------------------------------------------------------------- placement


def _resolved(path: Path) -> Path:
    return path.expanduser().resolve()


def is_inside(path: Path, root: Path) -> bool:
    try:
        _resolved(path).relative_to(_resolved(root))
    except ValueError:
        return False
    return True


def is_temporary(path: Path) -> bool:
    resolved = _resolved(path)
    candidates = {Path(tempfile.gettempdir()).resolve(), *(Path(r).resolve() for r in _TMP_ROOTS)}
    return any(is_inside(resolved, c) for c in candidates)


def assert_placement(out_dir: Path, *, sensitive: bool, repo_root: Path = REPO_ROOT) -> None:
    """Refuse an output directory that must not hold this data.

    Never a system temporary directory (cleaned up by the system, and not a place for data that is
    meant to last); with sensitive items never inside the repository's working tree.
    """
    if is_temporary(out_dir):
        raise DatasetError("output directory is in a temporary location; training data must not live there")
    if sensitive and is_inside(out_dir, repo_root):
        raise DatasetError(
            "this dataset contains sensitive prompts (harm prompts or approved traffic): "
            "the output directory must be outside the repository"
        )


# --------------------------------------------------------------------------- weak labels


@dataclass(frozen=True)
class Labelled:
    cls: str
    label_source: str


def weak_label(features: Features) -> Labelled:
    """Class from the v0 rules (structure and role). Content classes stay ``general``: rules do not see them."""
    from gateway.stages.route.rules import DEFAULT_ROLES, RouteConfig, classify  # noqa: PLC0415

    config = RouteConfig()
    role = next((r for r in DEFAULT_ROLES if r.name == features.model), None)
    over = features.tokens_est > 262_144 - config.context_reserve
    return Labelled(classify(features, role, config, over_limit=over), "rules")


@dataclass
class DatasetSummary:
    """What ``dataset.meta.json`` says: counts and digests, no text."""

    items: int = 0
    sensitive_items: int = 0
    per_group: dict[str, int] = field(default_factory=dict)
    per_class: dict[str, int] = field(default_factory=dict)
    per_label_source: dict[str, int] = field(default_factory=dict)
    groups_per_class: dict[str, list[str]] = field(default_factory=dict)

    def add(self, item: Item) -> None:
        self.items += 1
        self.sensitive_items += int(item.sensitive)
        self.per_group[item.group] = self.per_group.get(item.group, 0) + 1
        self.per_class[item.cls] = self.per_class.get(item.cls, 0) + 1
        self.per_label_source[item.label_source] = self.per_label_source.get(item.label_source, 0) + 1
        groups = self.groups_per_class.setdefault(item.cls, [])
        if item.group not in groups:
            groups.append(item.group)


def summarise(items: Iterable[Item]) -> DatasetSummary:
    summary = DatasetSummary()
    for item in items:
        summary.add(item)
    return summary


def iter_batches(items: list[Item], size: int) -> Iterator[list[Item]]:
    for start in range(0, len(items), size):
        yield items[start : start + size]
