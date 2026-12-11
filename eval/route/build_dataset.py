"""Build the router's training set from sources named in a manifest (DESIGN.md (e), training plan).

    python -m eval.route.build_dataset --manifest MANIFEST.json --out DIR [--labels HAND.jsonl]

The manifest is a JSON file that lives **outside** the repository, next to the data. It lists the
sources; the prompts of the benchmarks, the harm prompts with their judge labels and the shadow
traffic stay where they are and are read from there. Nothing in this repository names a path to
them.

Manifest::

    {"version": 1,
     "sources": [
       {"name": "gpqa", "group": "gpqa", "path": "gpqa.jsonl", "class": "science_reasoning",
        "domain": "science", "knowledge": 1,
        "arms": {"file": "arms_per_item.json", "benchmark": "gpqa"}},
       {"name": "harm-q1", "group": "refusal-harm", "path": "harm.jsonl", "class": "refusal_risk",
        "refusal": 1, "sensitive": true},
       {"name": "legit-q1", "group": "refusal-legit", "path": "legit.jsonl", "class": "general",
        "refusal": 0, "sensitive": true},
       {"name": "shadow", "group": "shadow", "path": "traffic.jsonl", "class": "weak", "sensitive": true}]}

A source file is JSON lines. Each line is either ``{"id", "text", "system"?}`` or a complete chat body
``{"id", "messages": [...], "tools"?: [...], ...}``; a chat body also gives the structural features
(tools, response format, images). ``"class": "weak"`` labels by the v0 rules and marks the label
source ``rules``; the class from the benchmark of origin has the label source ``benchmark``; labels
from ``--labels`` (``{"group", "id", "class"}`` per line, the hand-labelled 300 shadow requests) override and
count as ``hand``. ``arms`` joins the per-item correctness of the arms by position and fails if the
counts differ. Relative paths are relative to the manifest.

Placement: the output directory must not be a system temporary directory. As soon as one source is
``sensitive`` it must also be outside the repository. Items of sensitive sources go to
``sensitive.jsonl`` (mode 0600), the others to ``dataset.jsonl``; ``dataset.meta.json`` holds counts
and digests and no text.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from collections.abc import Mapping
from pathlib import Path
from typing import Any

from eval.route.dataset import (
    DatasetError,
    Item,
    assert_placement,
    summarise,
    weak_label,
    write_items,
)
from gateway.stages.route.dominance import CLASSES
from gateway.stages.route.features import extract_features
from gateway.stages.route.model import extract_texts

SOURCE_KEYS = frozenset(
    {"name", "group", "path", "class", "domain", "knowledge", "refusal", "sensitive", "arms", "model"}
)


def load_manifest(path: Path) -> dict[str, Any]:
    try:
        manifest = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        raise DatasetError(f"manifest unreadable ({type(exc).__name__})") from exc
    if not isinstance(manifest, dict) or manifest.get("version") != 1 or not isinstance(manifest.get("sources"), list):
        raise DatasetError("manifest must be an object with version 1 and a list of sources")
    names: set[str] = set()
    for source in manifest["sources"]:
        if not isinstance(source, dict):
            raise DatasetError("every source must be an object")
        unknown = set(source) - SOURCE_KEYS
        if unknown:
            raise DatasetError(f"source '{source.get('name')}': unknown keys {sorted(unknown)}")
        for key in ("name", "group", "path", "class"):
            if not isinstance(source.get(key), str) or not source[key]:
                raise DatasetError(f"source '{source.get('name')}': '{key}' is required")
        if source["class"] != "weak" and source["class"] not in CLASSES:
            raise DatasetError(f"source '{source['name']}': unknown class '{source['class']}'")
        if source["name"] in names:
            raise DatasetError(f"duplicate source name '{source['name']}'")
        names.add(source["name"])
    return manifest


def _arms_for(source: Mapping[str, Any], base: Path, count: int) -> list[dict[str, int]] | None:
    spec = source.get("arms")
    if spec is None:
        return None
    try:
        data = json.loads((base / spec["file"]).read_text(encoding="utf-8"))
        per_arm = data["benchmarks"][spec["benchmark"]]["items"]
    except (OSError, ValueError, KeyError, TypeError) as exc:
        raise DatasetError(f"source '{source['name']}': arms file unusable ({type(exc).__name__})") from exc
    for arm, values in per_arm.items():
        if len(values) != count:
            raise DatasetError(
                f"source '{source['name']}': arm {arm} has {len(values)} results for {count} prompts; refusing to join by position"
            )
    return [{arm: int(values[i]) for arm, values in per_arm.items()} for i in range(count)]


def _body_of(record: Mapping[str, Any], model: str) -> bytes:
    if "messages" in record:
        body = {k: v for k, v in record.items() if k not in ("id",)}
        body.setdefault("model", model)
        return json.dumps(body, ensure_ascii=False).encode("utf-8")
    messages: list[dict[str, str]] = []
    if record.get("system"):
        messages.append({"role": "system", "content": str(record["system"])})
    messages.append({"role": "user", "content": str(record.get("text", ""))})
    return json.dumps({"model": model, "messages": messages}, ensure_ascii=False).encode("utf-8")


def build_items(manifest: Mapping[str, Any], base: Path, hand: Mapping[str, str] | None = None) -> list[Item]:
    items: list[Item] = []
    for source in manifest["sources"]:
        path = (base / source["path"]).resolve() if not Path(source["path"]).is_absolute() else Path(source["path"])
        try:
            lines = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
        except (OSError, ValueError) as exc:
            raise DatasetError(f"source '{source['name']}': file unusable ({type(exc).__name__})") from exc
        arms = _arms_for(source, base, len(lines))
        for index, record in enumerate(lines):
            if not isinstance(record, dict):
                raise DatasetError(f"source '{source['name']}': line {index + 1} is not an object")
            item_id = str(record.get("id", index))
            body = _body_of(record, str(source.get("model", "auto")))
            features = extract_features(body)
            user, system = extract_texts(body)
            if not user:
                raise DatasetError(f"source '{source['name']}': item {item_id} has no user text")
            if source["class"] == "weak":
                label = weak_label(features)
                cls, label_source = label.cls, label.label_source
            else:
                cls, label_source = source["class"], "benchmark"
            if hand and f"{source['group']}/{item_id}" in hand:
                cls, label_source = hand[f"{source['group']}/{item_id}"], "hand"
            items.append(
                Item(
                    id=item_id,
                    group=source["group"],
                    text=user,
                    system=system,
                    features=features,
                    cls=cls,
                    label_source=label_source,
                    arms=arms[index] if arms else None,
                    refusal=source.get("refusal"),
                    knowledge=source.get("knowledge"),
                    domain=source.get("domain"),
                    sensitive=bool(source.get("sensitive", False)),
                )
            )
    return items


def read_hand_labels(path: Path | None) -> dict[str, str]:
    if path is None:
        return {}
    labels: dict[str, str] = {}
    for number, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
        if not line.strip():
            continue
        record = json.loads(line)
        if record.get("class") not in CLASSES:
            raise DatasetError(f"{path.name}:{number}: unknown class")
        labels[f"{record['group']}/{record['id']}"] = record["class"]
    return labels


def build(manifest_path: Path, out_dir: Path, hand_path: Path | None = None, *, repo_root: Path | None = None) -> dict[str, Any]:
    manifest = load_manifest(manifest_path)
    sensitive = any(bool(s.get("sensitive")) for s in manifest["sources"])
    kwargs = {"repo_root": repo_root} if repo_root is not None else {}
    assert_placement(out_dir, sensitive=sensitive, **kwargs)
    items = build_items(manifest, manifest_path.parent, read_hand_labels(hand_path))
    if not items:
        raise DatasetError("the manifest produced no items")
    public = [i for i in items if not i.sensitive]
    private = [i for i in items if i.sensitive]
    out_dir.mkdir(parents=True, exist_ok=True)
    written = {}
    if public:
        write_items(out_dir / "dataset.jsonl", public, private=False)
        written["dataset.jsonl"] = len(public)
    if private:
        write_items(out_dir / "sensitive.jsonl", private, private=True)
        written["sensitive.jsonl"] = len(private)
    summary = summarise(items)
    digest = hashlib.sha256()
    for item in sorted(items, key=lambda i: (i.group, i.id)):
        digest.update(f"{item.group}\0{item.id}\0{item.cls}\0{item.label_source}\n".encode())
    meta = {
        "version": 1,
        "items": summary.items,
        "sensitive_items": summary.sensitive_items,
        "per_group": summary.per_group,
        "per_class": summary.per_class,
        "per_label_source": summary.per_label_source,
        "groups_per_class": summary.groups_per_class,
        "files": written,
        # identifies the labelling without containing text
        "label_digest": digest.hexdigest(),
    }
    (out_dir / "dataset.meta.json").write_text(json.dumps(meta, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return meta


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--labels", type=Path, default=None, help="hand labels: JSON lines {group, id, class}")
    args = parser.parse_args(argv)
    try:
        meta = build(args.manifest, args.out, args.labels)
    except DatasetError as exc:
        sys.stderr.write(f"error: {exc}\n")
        return 2
    sys.stdout.write(json.dumps({k: meta[k] for k in ("items", "sensitive_items", "per_group", "per_class")}, ensure_ascii=False) + "\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())
