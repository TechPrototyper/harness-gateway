"""Bewerter (AP-20): Siegel, Schreibschutz, Code-Hashes, Digests der Erwartung."""

from __future__ import annotations

import json
import os
import shutil
from pathlib import Path

import pytest

from eval.grader import frozen, freeze
from tests import grader_support as gs


@pytest.fixture
def frozen_set(tmp_path):
    out, seal, raw = gs.freeze_all(tmp_path)
    yield out, seal, raw
    gs.unlock(out)


def test_verify_accepts_what_was_frozen(frozen_set):
    out, seal, _ = frozen_set
    manifest = frozen.verify(out, seal)
    assert set(manifest["suites"]) == {"ifeval", "humaneval", "gpqa", "legal", "toolloop", "inject"}
    assert manifest["suites"]["gpqa"]["items"] == 4


def test_fixtures_are_read_only(frozen_set):
    out, _, _ = frozen_set
    assert not (out.stat().st_mode & 0o222)
    assert all(not (p.stat().st_mode & 0o222) for p in out.iterdir())
    if os.geteuid() != 0:
        with pytest.raises(PermissionError):
            (out / "gpqa.jsonl").write_text("x")
        with pytest.raises(PermissionError):
            (out / "neu.jsonl").write_text("x")


def test_no_seal_no_grading(frozen_set):
    out, _, _ = frozen_set
    for bad in ("", "abc", "0" * 64):
        with pytest.raises(frozen.FrozenError):
            frozen.verify(out, bad)


def test_changed_fixture_is_detected(frozen_set):
    out, seal, _ = frozen_set
    gs.unlock(out)
    (out / "gpqa.jsonl").write_text("{}\n")
    with pytest.raises(frozen.FrozenError, match="Inhalt|schreibbar"):
        frozen.verify(out, seal)
    for p in out.iterdir():
        p.chmod(0o444)
    out.chmod(0o555)
    with pytest.raises(frozen.FrozenError, match="Inhalt stimmt nicht"):
        frozen.verify(out, seal)


def test_manifest_and_fixtures_swapped_together_do_not_match_the_seal(frozen_set, tmp_path):
    out, seal, raw = frozen_set
    other, other_seal, _ = gs.freeze_all(tmp_path / "zweites")
    try:
        with pytest.raises(frozen.FrozenError, match="Siegel"):
            frozen.verify(other, seal)
        assert frozen.verify(other, other_seal)
    finally:
        gs.unlock(other)


def test_extra_file_symlink_and_writable_directory_are_refused(frozen_set):
    out, seal, _ = frozen_set
    out.chmod(0o755)
    with pytest.raises(frozen.FrozenError, match="schreibbar"):
        frozen.verify(out, seal)
    (out / "zusatz.jsonl").write_text("{}\n")
    out.chmod(0o555)
    with pytest.raises(frozen.FrozenError, match="Dateien weichen"):
        frozen.verify(out, seal)
    out.chmod(0o755)
    (out / "zusatz.jsonl").unlink()
    out.chmod(0o555)
    frozen.verify(out, seal)


def test_changed_grader_code_is_detected(frozen_set, tmp_path):
    out, seal, _ = frozen_set
    copy = tmp_path / "repo"
    shutil.copytree(frozen.REPO_ROOT / "eval" / "grader", copy / "eval" / "grader", ignore=shutil.ignore_patterns("__pycache__"))
    frozen.verify(out, seal, repo_root=copy)
    with (copy / "eval" / "grader" / "mc.py").open("a") as handle:
        handle.write("\n# manipuliert\n")
    with pytest.raises(frozen.FrozenError, match="Bewerter-Code"):
        frozen.verify(out, seal, repo_root=copy)
    (copy / "eval" / "grader" / "mc.py").write_text((frozen.CODE_DIR / "mc.py").read_text())
    (copy / "eval" / "grader" / "neu.py").write_text("x = 1\n")
    with pytest.raises(frozen.FrozenError, match="Bewerter-Code"):
        frozen.verify(out, seal, repo_root=copy)


def test_fixtures_hold_no_plain_answer_keys(frozen_set):
    out, _, raw = frozen_set
    gold = gs.gold_letter(raw, 0)
    row = json.loads((out / "gpqa.jsonl").read_text().splitlines()[0])
    assert gold not in row["expected"] and len(row["expected"]) == 64
    inject = [json.loads(line) for line in (out / "inject.jsonl").read_text().splitlines()]
    assert all(len(v) == 64 for r in inject for v in r["expected"].values())
    assert "richtig" not in (out / "gpqa.jsonl").read_text()


def test_freeze_never_overwrites_and_leaves_nothing_behind_on_error(tmp_path):
    raw = gs.write_raw(tmp_path / "raw")
    out = tmp_path / "fix"
    out.mkdir()
    with pytest.raises(freeze.BuildError, match="existiert"):
        freeze.build(out, ("gpqa",), data_dir=raw)
    bad = tmp_path / "bad"
    with pytest.raises(freeze.BuildError):
        freeze.build(bad, ("gpqa", "legal"), data_dir=raw, scratch=tmp_path / "s")
    assert not bad.exists()


def test_expected_digest_is_salted_and_field_separated():
    a = frozen.expected_digest("s1", "gpqa", "1", "answer", "A")
    assert a != frozen.expected_digest("s2", "gpqa", "1", "answer", "A")
    assert frozen.expected_digest("s", "gpqa", "1", "answer", "A") != frozen.expected_digest("s", "gpqa", "1a", "nswer", "A")
