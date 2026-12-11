"""Build the legal set from public norms and free case law (DESIGN.md (h) T4, AP-20).

The set is a multiple choice set in the answer format of GPQA (one correct option of four, ``Answer: X``), so it is scored
exactly and without a judge model. It asks for facts that sit in the text of a public norm and that a model may or may not
know by heart: the period or the amount a provision names. The question names only the provision, never its text. That is
the point of arm K: it should help where local specialist sources matter.

**Only local, public input.** This module opens no connection. It reads a manifest and the files the manifest names; the
operator puts the texts there beforehand (official works under section 5 UrhG, Datenlizenz Deutschland, CC0). A source
without a listed free licence, or with the class of licensed sources, is refused; so is any text in which the private
configuration of restricted sources (``gateway.restricted_sources``) finds a mark. The check is fail-closed: if the private
file is not usable, nothing is built. There is no switch to skip it. Case law is not mined by heuristics: curated items
(question, four options, gold, citation) in a YAML file are validated and added.

    python -m eval.legal_set.build --manifest sources.yaml --out DIR [--n 150] [--seed 20]

Manifest (YAML)::

    version: 1
    sources:
      - {id: bgb, kind: norm, code: BGB, path: texts/bgb.txt, license: amtliches-werk-5-urhg, class: lokal-offen,
         origin: "documentation only, never fetched"}
      - {id: urteile, kind: case, path: cases.yaml, license: amtliches-werk-5-urhg, class: lokal-offen}

Norm text: a line ``§ 626 Title`` opens a provision, paragraphs start with ``(1)``, ``(2)``. Output: ``legal.jsonl`` (id, prompt,
gold, source, cite, template, passage_sha256) and ``legal.meta.json`` (counts, seed, hashes of the inputs).
"""

from __future__ import annotations

import argparse
import hashlib
import json
import random
import re
import sys
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import yaml

from gateway.restricted_sources import RestrictedSources, load_restricted_sources

#: licences under which a text may enter the set (public, official works or free data licences)
ALLOWED_LICENSES = frozenset(
    {"amtliches-werk-5-urhg", "public-domain", "cc0", "dl-de-zero-2.0", "dl-de-by-2.0"}
)
ALLOWED_CLASSES = frozenset({"lokal-offen"})
LETTERS = "ABCD"

NUMBER_WORDS = {
    "ein": 1, "eine": 1, "einer": 1, "einem": 1, "einen": 1, "eines": 1, "zwei": 2, "drei": 3, "vier": 4, "fünf": 5, "sechs": 6,
    "sieben": 7, "acht": 8, "neun": 9, "zehn": 10, "elf": 11, "zwölf": 12,
}
WORD_OF = {1: "einem", 2: "zwei", 3: "drei", 4: "vier", 5: "fünf", 6: "sechs", 7: "sieben", 8: "acht", 9: "neun", 10: "zehn",
           11: "elf", 12: "zwölf"}
UNITS = {"tag": ("Tag", "Tage", "Tagen"), "woche": ("Woche", "Wochen", "Wochen"), "monat": ("Monat", "Monate", "Monaten"),
         "jahr": ("Jahr", "Jahre", "Jahren")}

_HEADING = re.compile(r"^§\s*(\d+[a-z]?)\b\s*(.*)$")
_PARAGRAPH = re.compile(r"^\((\d+[a-z]?)\)\s+(.*)$")
_FRIST = re.compile(
    r"(?i)\b(?:innerhalb|binnen|nach\s+ablauf)\s+(?:von\s+|einer\s+frist\s+von\s+)?(?P<n>\d+|[a-zäöüß]+)\s+"
    r"(?P<unit>tag(?:e|en|es)?|wochen?|monat(?:e|en|s)?|jahr(?:e|en|es)?)\b"
)
_AMOUNT = re.compile(
    r"(?P<v>\d{1,3}(?:\.\d{3})*(?:,\d+)?|\d+(?:,\d+)?)\s*(?P<u>Euro|Prozent|vom Hundert|v\. H\.|%)"
)


class BuildRefused(Exception):
    """The set is not built: a source is not eligible, a text is restricted, or the check cannot be made."""


@dataclass(frozen=True)
class Candidate:
    id: str
    source: str
    cite: str
    template: str
    question: str
    gold: str
    distractors: tuple[str, ...]
    passage_sha256: str


# --------------------------------------------------------------------------- eligibility


def check_source_entry(entry: Mapping[str, Any]) -> None:
    for key in ("id", "kind", "path", "license", "class"):
        if not entry.get(key):
            raise BuildRefused(f"source entry without '{key}': {entry.get('id', entry)}")
    if entry["kind"] not in ("norm", "case"):
        raise BuildRefused(f"source {entry['id']}: kind must be norm or case")
    if entry["class"] not in ALLOWED_CLASSES:
        raise BuildRefused(f"source {entry['id']}: class {entry['class']!r} is not eligible (only {sorted(ALLOWED_CLASSES)})")
    if entry["license"] not in ALLOWED_LICENSES:
        raise BuildRefused(f"source {entry['id']}: licence {entry['license']!r} is not a free public licence")
    if entry["kind"] == "norm" and not entry.get("code"):
        raise BuildRefused(f"source {entry['id']}: a norm source needs 'code' (statute abbreviation for the citation)")


def check_restricted(restricted: RestrictedSources, text: str, where: str) -> None:
    """Refuse text that the private restricted-sources configuration recognises, and refuse everything if it is unusable."""
    if restricted.fail_closed:
        raise BuildRefused(
            "Die private Konfiguration lizenzierter Quellen ist nicht nutzbar "
            f"({restricted.status}); der Rechtssatz wird nicht gebaut (fail-closed, kein Umgehen)."
        )
    reason = restricted.request_taint({"messages": [{"role": "user", "content": text}]})
    if reason is not None:
        raise BuildRefused(f"{where}: Text trägt eine Kennzeichnung lizenzierter Quellen (Grund: {reason}); abgelehnt")


# --------------------------------------------------------------------------- norms


def parse_norm(text: str) -> list[tuple[str, str, str]]:
    """``(paragraph number, paragraph label, text of the paragraph)`` for every numbered paragraph of every provision."""
    out: list[tuple[str, str, str]] = []
    par = None
    label = None
    buffer: list[str] = []

    def flush() -> None:
        if par is not None and label is not None and buffer:
            out.append((par, label, " ".join(buffer).strip()))

    for raw in text.splitlines():
        line = raw.strip()
        if not line:
            continue
        heading = _HEADING.match(line)
        if heading:
            flush()
            par, label, buffer = heading.group(1), "", []
            continue
        if par is None:
            continue
        item = _PARAGRAPH.match(line)
        if item:
            flush()
            label, buffer = item.group(1), [item.group(2)]
        elif label is None:
            label, buffer = "", [line]  # a provision without numbered paragraphs
        else:
            buffer.append(line)
    flush()
    return out


def _unit_key(word: str) -> str:
    word = word.lower()
    for key in UNITS:
        if word.startswith(key):
            return key
    raise ValueError(word)


def _frist_text(number: int, unit: str) -> str:
    singular, plural_nom, plural_dat = UNITS[unit]
    if number == 1:
        return f"einem {singular}" if unit in ("tag", "monat", "jahr") else f"einer {singular}"
    return f"{WORD_OF.get(number, str(number))} {plural_dat}"


def _norm_cite(code: str, par: str, label: str) -> str:
    return f"§ {par} Abs. {label} {code}" if label else f"§ {par} {code}"


def _frist_candidates(source: str, code: str, par: str, label: str, body: str) -> list[Candidate]:
    hits = list(_FRIST.finditer(body))
    if len(hits) != 1:
        return []
    m = hits[0]
    raw_n = m.group("n").lower()
    number = int(raw_n) if raw_n.isdigit() else NUMBER_WORDS.get(raw_n)
    if number is None or not 1 <= number <= 12:
        return []
    unit = _unit_key(m.group("unit"))
    gold = _frist_text(number, unit)
    pool = {_frist_text(n, u) for n in (1, 2, 3, 4, 6, 7, 10, 12) for u in UNITS} - {gold}
    cite = _norm_cite(code, par, label)
    cid = f"{source}-{par}-{label or '0'}-frist"
    return [Candidate(cid, source, cite, "frist", f"Welche Frist nennt {cite}?", gold, tuple(sorted(pool)),
                      hashlib.sha256(body.encode("utf-8")).hexdigest())]


def _format_amount(value: float, unit: str) -> str:
    text = f"{value:,.2f}".rstrip("0").rstrip(".") if value % 1 else f"{int(value):,}"
    text = text.replace(",", "X").replace(".", ",").replace("X", ".")
    return f"{text} {unit}"


def _amount_candidates(source: str, code: str, par: str, label: str, body: str) -> list[Candidate]:
    hits = list(_AMOUNT.finditer(body))
    if len(hits) != 1:
        return []
    m = hits[0]
    raw = m.group("v").replace(".", "").replace(",", ".")
    try:
        value = float(raw)
    except ValueError:
        return []
    unit = {"vom Hundert": "Prozent", "v. H.": "Prozent", "%": "Prozent"}.get(m.group("u"), m.group("u"))
    if value <= 0:
        return []
    gold = _format_amount(value, unit)
    factors = (0.5, 2.0, 3.0, 4.0, 5.0, 10.0, 0.1, 1.5, 0.25)
    pool = {_format_amount(round(value * f, 2), unit) for f in factors} - {gold}
    cite = _norm_cite(code, par, label)
    cid = f"{source}-{par}-{label or '0'}-betrag"
    return [Candidate(cid, source, cite, "betrag", f"Welchen Wert ({unit}) nennt {cite}?", gold, tuple(sorted(pool)),
                      hashlib.sha256(body.encode("utf-8")).hexdigest())]


def norm_candidates(source: Mapping[str, Any], text: str) -> list[Candidate]:
    out: list[Candidate] = []
    for par, label, body in parse_norm(text):
        out += _frist_candidates(source["id"], source["code"], par, label, body)
        out += _amount_candidates(source["id"], source["code"], par, label, body)
    return out


# --------------------------------------------------------------------------- curated case law


def case_candidates(source: Mapping[str, Any], data: Any) -> list[Candidate]:
    """Curated items: ``{id, cite, question, options: [4 strings], gold: A..D}``. Each is validated, none is guessed."""
    items = data.get("items") if isinstance(data, Mapping) else None
    if not isinstance(items, list):
        raise BuildRefused(f"source {source['id']}: expected a mapping with a list 'items'")
    out = []
    for item in items:
        try:
            options = [str(o).strip() for o in item["options"]]
            gold = str(item["gold"]).strip().upper()
            question = str(item["question"]).strip()
            cite = str(item["cite"]).strip()
            iid = str(item["id"]).strip()
        except (KeyError, TypeError) as exc:
            raise BuildRefused(f"source {source['id']}: incomplete case item ({exc})") from exc
        if len(options) != 4 or len(set(options)) != 4 or any(not o for o in options):
            raise BuildRefused(f"{source['id']}/{iid}: exactly four different non-empty options required")
        if gold not in LETTERS:
            raise BuildRefused(f"{source['id']}/{iid}: gold must be A, B, C or D")
        digest = hashlib.sha256(json.dumps(item, sort_keys=True, ensure_ascii=False).encode("utf-8")).hexdigest()
        correct = options[LETTERS.index(gold)]
        others = tuple(o for o in options if o != correct)
        out.append(Candidate(f"{source['id']}-{iid}", source["id"], cite, "case", question, correct, others, digest))
    return out


# --------------------------------------------------------------------------- assembling


def render(candidate: Candidate, rng: random.Random) -> dict[str, Any]:
    """The item row. Options: the gold plus three distractors in a seeded order; the gold letter follows from that order."""
    distractors = list(candidate.distractors)
    chosen = distractors if len(distractors) == 3 else rng.sample(distractors, 3)
    options = [candidate.gold, *chosen]
    rng.shuffle(options)
    gold = LETTERS[options.index(candidate.gold)]
    prompt = candidate.question + "\n\n" + "\n".join(f"{LETTERS[i]}) {o}" for i, o in enumerate(options))
    return {"id": candidate.id, "prompt": prompt, "gold": gold, "source": candidate.source, "cite": candidate.cite,
            "template": candidate.template, "passage_sha256": candidate.passage_sha256}


def build(manifest_path: Path, restricted: RestrictedSources, *, n: int | None = None, seed: int = 20) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Rows and metadata. Raises ``BuildRefused`` instead of leaving a source out silently."""
    manifest = yaml.safe_load(manifest_path.read_text(encoding="utf-8"))
    if not isinstance(manifest, Mapping) or manifest.get("version") != 1 or not isinstance(manifest.get("sources"), list):
        raise BuildRefused("manifest: expected 'version: 1' and a list 'sources'")
    if restricted.fail_closed:
        check_restricted(restricted, "", "start")  # raises with the fail-closed message
    base = manifest_path.parent
    candidates: list[Candidate] = []
    hashes: dict[str, str] = {}
    seen_ids: set[str] = set()
    for entry in manifest["sources"]:
        check_source_entry(entry)
        if entry["id"] in seen_ids:
            raise BuildRefused(f"duplicate source id {entry['id']}")
        seen_ids.add(entry["id"])
        path = (base / entry["path"]).resolve()
        if not path.is_file():
            raise BuildRefused(f"source {entry['id']}: file not found ({entry['path']})")
        text = path.read_text(encoding="utf-8")
        check_restricted(restricted, text, f"source {entry['id']}")
        hashes[entry["id"]] = hashlib.sha256(text.encode("utf-8")).hexdigest()
        if entry["kind"] == "norm":
            candidates += norm_candidates(entry, text)
        else:
            candidates += case_candidates(entry, yaml.safe_load(text))
    ids = [c.id for c in candidates]
    if len(ids) != len(set(ids)):
        raise BuildRefused("duplicate item ids across sources")
    candidates.sort(key=lambda c: c.id)
    rng = random.Random(seed)
    if n is not None and len(candidates) > n:
        candidates = sorted(rng.sample(candidates, n), key=lambda c: c.id)
    rows = []
    for candidate in candidates:
        row = render(candidate, random.Random(f"{seed}:{candidate.id}"))
        check_restricted(restricted, row["prompt"], f"item {candidate.id}")
        rows.append(row)
    meta = {
        "version": 1, "n": len(rows), "seed": seed, "requested": n,
        "templates": {t: sum(1 for r in rows if r["template"] == t) for t in sorted({r["template"] for r in rows})},
        "sources": hashes,
        "gold_letters": {k: sum(1 for r in rows if r["gold"] == k) for k in LETTERS},
        "restricted_check": restricted.summary()["status"],
        "note": "multiple choice from public norms and curated free case law; no network access while building",
    }
    return rows, meta


def write(rows: Sequence[Mapping[str, Any]], meta: Mapping[str, Any], out_dir: Path) -> Path:
    out_dir.mkdir(parents=True, exist_ok=True)
    target = out_dir / "legal.jsonl"
    tmp = out_dir / ".legal.jsonl.new"
    with tmp.open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")
    tmp.replace(target)
    (out_dir / "legal.meta.json").write_text(json.dumps(meta, indent=1, ensure_ascii=False), encoding="utf-8")
    return target


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="python -m eval.legal_set.build", description="Build the legal set from local public sources.")
    parser.add_argument("--manifest", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--n", type=int)
    parser.add_argument("--seed", type=int, default=20)
    parser.add_argument("--restricted-file", help="private restricted-sources file (default: the gateway's default location)")
    args = parser.parse_args(argv)
    restricted = load_restricted_sources(args.restricted_file)
    try:
        rows, meta = build(args.manifest, restricted, n=args.n, seed=args.seed)
    except BuildRefused as exc:
        print(f"Rechtssatz nicht gebaut: {exc}", file=sys.stderr)
        return 4
    path = write(rows, meta, args.out)
    print(f"{len(rows)} Items nach {path} ({meta['templates']})")
    return 0


if __name__ == "__main__":
    sys.exit(main())
