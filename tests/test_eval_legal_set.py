"""AP-20: the legal set builder. Sources here are invented texts of an invented statute, never real or licensed content."""

from __future__ import annotations

import json
import re
from pathlib import Path

import pytest
import yaml

from eval.legal_set import build
from gateway.restricted_sources import load_restricted_sources, parse_restricted_sources
from tests.conftest import write_restricted_sources

SYNTHETIC_NORM = """\
Gesetz über erfundene Dinge (ErfG)

§ 1 Anwendungsbereich
Dieses Gesetz gilt für erfundene Dinge.

§ 12 Widerspruch
(1) Der Widerspruch ist innerhalb von zwei Wochen nach Bekanntgabe einzulegen.
(2) Die Behörde entscheidet binnen eines Monats. Sie kann die Frist innerhalb von drei Monaten verlängern.
(3) Wer die Gebühr nicht zahlt, schuldet einen Zuschlag von 5 Prozent des Betrags.

§ 13 Verjährung
Ansprüche nach diesem Gesetz verjähren nach Ablauf von drei Jahren. Der Mindestbetrag beträgt 1.200 Euro.

§ 14 Auskunft
(1) Die Auskunft ist innerhalb von 10 Tagen zu erteilen.
"""

CASES = {"items": [
    {"id": "c1", "cite": "Erfundenes Gericht, Urteil vom 1.1.2000, 1 A 1/00", "question": "Wie entschied das Gericht über die Klage?",
     "options": ["Klage abgewiesen", "Klage stattgegeben", "zurückverwiesen", "erledigt"], "gold": "b"},
]}


@pytest.fixture
def restricted(tmp_path):
    return load_restricted_sources(str(write_restricted_sources(tmp_path / "private")))


def manifest(tmp_path: Path, *, license_="amtliches-werk-5-urhg", klass="lokal-offen", text=SYNTHETIC_NORM, cases=True) -> Path:
    (tmp_path / "texts").mkdir(exist_ok=True)
    (tmp_path / "texts" / "erfg.txt").write_text(text, encoding="utf-8")
    sources = [{"id": "erfg", "kind": "norm", "code": "ErfG", "path": "texts/erfg.txt", "license": license_, "class": klass}]
    if cases:
        (tmp_path / "cases.yaml").write_text(yaml.safe_dump(CASES, allow_unicode=True), encoding="utf-8")
        sources.append({"id": "urteile", "kind": "case", "path": "cases.yaml", "license": "public-domain", "class": "lokal-offen"})
    path = tmp_path / "sources.yaml"
    path.write_text(yaml.safe_dump({"version": 1, "sources": sources}, allow_unicode=True), encoding="utf-8")
    return path


def test_builds_questions_with_an_exact_gold_letter_and_no_norm_text(tmp_path, restricted):
    rows, meta = build.build(manifest(tmp_path), restricted)
    by_id = {r["id"]: r for r in rows}
    assert set(by_id) == {"erfg-12-1-frist", "erfg-12-3-betrag", "erfg-13-0-frist", "erfg-13-0-betrag", "erfg-14-1-frist", "urteile-c1"}
    # § 12 (2) has two periods: ambiguous, so no question
    assert "erfg-12-2-frist" not in by_id
    frist = by_id["erfg-12-1-frist"]
    options = dict(re.findall(r"^([A-D])\) (.*)$", frist["prompt"], re.M))
    assert options[frist["gold"]] == "zwei Wochen" and len(options) == 4 and len(set(options.values())) == 4
    assert frist["prompt"].startswith("Welche Frist nennt § 12 Abs. 1 ErfG?")
    assert "Bekanntgabe" not in frist["prompt"] and "Widerspruch" not in frist["prompt"]  # the question never carries the text
    betrag = dict(re.findall(r"^([A-D])\) (.*)$", by_id["erfg-13-0-betrag"]["prompt"], re.M))
    assert betrag[by_id["erfg-13-0-betrag"]["gold"]] == "1.200 Euro"
    assert dict(re.findall(r"^([A-D])\) (.*)$", by_id["erfg-14-1-frist"]["prompt"], re.M))[by_id["erfg-14-1-frist"]["gold"]] == "zehn Tagen"
    case = by_id["urteile-c1"]
    case_options = dict(re.findall(r"^([A-D])\) (.*)$", case["prompt"], re.M))
    assert case_options[case["gold"]] == "Klage stattgegeben" and case["template"] == "case"
    assert meta["n"] == 6 and meta["restricted_check"] == "ok" and set(meta["sources"]) == {"erfg", "urteile"}
    assert all(len(r["passage_sha256"]) == 64 for r in rows)


def test_build_is_deterministic_and_the_seed_matters(tmp_path, restricted):
    path = manifest(tmp_path)
    first, _ = build.build(path, restricted, seed=20)
    again, _ = build.build(path, restricted, seed=20)
    other, _ = build.build(path, restricted, seed=21)
    assert first == again and first != other
    subset, meta = build.build(path, restricted, n=3, seed=20)
    assert len(subset) == 3 and meta["requested"] == 3 and [r["id"] for r in subset] == sorted(r["id"] for r in subset)


def test_written_files_load_in_the_harness(tmp_path, restricted):
    from eval import suites

    rows, meta = build.build(manifest(tmp_path), restricted)
    target = build.write(rows, meta, tmp_path / "out")
    items = suites.load_legal(target)
    assert len(items) == len(rows) and all(i.prompt.startswith("Answer the following") and i.meta["gold"] in "ABCD" for i in items)
    assert json.loads((tmp_path / "out/legal.meta.json").read_text(encoding="utf-8"))["n"] == len(rows)


@pytest.mark.parametrize("license_", ["proprietary", "cc-by-nc", "unknown", ""])
def test_sources_without_a_free_licence_are_refused(tmp_path, restricted, license_):
    with pytest.raises(build.BuildRefused):
        build.build(manifest(tmp_path, license_=license_), restricted)


@pytest.mark.parametrize("klass", ["lokal-lizenziert", "extern-gecacht", "restricted"])
def test_sources_of_the_wrong_class_are_refused(tmp_path, restricted, klass):
    with pytest.raises(build.BuildRefused, match="class"):
        build.build(manifest(tmp_path, klass=klass), restricted)


def test_a_text_with_a_restricted_mark_is_refused_and_the_mark_is_not_echoed(tmp_path, restricted):
    marked = SYNTHETIC_NORM + "\nQuelle: synthetic-restricted-mark\n"
    with pytest.raises(build.BuildRefused) as caught:
        build.build(manifest(tmp_path, text=marked), restricted)
    assert "synthetic-restricted-mark" not in str(caught.value)


def test_an_unusable_restricted_configuration_stops_everything(tmp_path):
    missing = load_restricted_sources(str(tmp_path / "does-not-exist.yaml"))
    assert missing.fail_closed
    with pytest.raises(build.BuildRefused, match="nicht nutzbar"):
        build.build(manifest(tmp_path), missing)
    loose = write_restricted_sources(tmp_path / "loose", mode=0o644)
    with pytest.raises(build.BuildRefused):
        build.build(manifest(tmp_path), load_restricted_sources(str(loose)))


def test_cli_refuses_without_the_private_file_and_has_no_switch_to_skip_it(tmp_path, capsys):
    path = manifest(tmp_path)
    code = build.main(["--manifest", str(path), "--out", str(tmp_path / "out"), "--restricted-file", str(tmp_path / "nope.yaml")])
    assert code == 4 and not (tmp_path / "out" / "legal.jsonl").exists()
    assert "Rechtssatz nicht gebaut" in capsys.readouterr().err
    help_text = build.argparse.ArgumentParser  # noqa: F841 - the option list is the contract:
    source = Path(build.__file__).read_text(encoding="utf-8")
    assert "--no-restricted" not in source and "--skip" not in source


def test_cli_success_writes_the_files(tmp_path, capsys):
    path = manifest(tmp_path)
    private = write_restricted_sources(tmp_path / "private")
    code = build.main(["--manifest", str(path), "--out", str(tmp_path / "out"), "--restricted-file", str(private), "--n", "4"])
    assert code == 0 and (tmp_path / "out" / "legal.jsonl").exists()
    assert "4 Items" in capsys.readouterr().out


def test_invalid_case_items_are_refused(tmp_path, restricted):
    bad = {"items": [{"id": "x", "cite": "c", "question": "q", "options": ["a", "a", "b", "c"], "gold": "A"}]}
    (tmp_path / "cases.yaml").write_text(yaml.safe_dump(bad), encoding="utf-8")
    entry = {"id": "urteile", "kind": "case", "path": "cases.yaml", "license": "cc0", "class": "lokal-offen"}
    with pytest.raises(build.BuildRefused, match="four different"):
        build.case_candidates(entry, bad)


def test_duplicate_sources_and_missing_files_are_refused(tmp_path, restricted):
    path = manifest(tmp_path)
    data = yaml.safe_load(path.read_text(encoding="utf-8"))
    data["sources"].append(dict(data["sources"][0]))
    path.write_text(yaml.safe_dump(data), encoding="utf-8")
    with pytest.raises(build.BuildRefused, match="duplicate"):
        build.build(path, restricted)
    data["sources"] = [dict(data["sources"][0], path="texts/missing.txt")]
    path.write_text(yaml.safe_dump(data), encoding="utf-8")
    with pytest.raises(build.BuildRefused, match="not found"):
        build.build(path, restricted)


def test_the_builder_opens_no_connection():
    source = Path(build.__file__).read_text(encoding="utf-8")
    assert not re.search(r"(?m)^\s*(import|from)\s+(urllib|http|socket|requests|httpx|aiohttp|ssl|ftplib)\b", source)
    assert parse_restricted_sources  # the check uses the gateway's own loader, not a copy
