"""AP-20: repository rules for the eval harness (DESIGN.md (i), 'Gemeinsame Regeln', and the hard rules of the task)."""

from __future__ import annotations

import re
from pathlib import Path

import pytest

from eval import preflight
from tests import forbidden_names

ROOT = Path(__file__).resolve().parent.parent
HARNESS = [ROOT / "eval" / name for name in ("run_arm.py", "suites.py", "stats.py", "report.py", "preflight.py")] + [
    ROOT / "eval" / "legal_set" / "build.py"
]
OWN = [*HARNESS, ROOT / "docs" / "eval-harness.md", *sorted((ROOT / "tests").glob("test_eval_*.py")),
       ROOT / "tests" / "eval_support.py", ROOT / "tests" / "stubs" / "eval_engine.py"]
TMP, PRIVATE_TMP = "/" + "tmp", "/private/" + "tmp"


def test_all_files_exist():
    assert all(p.exists() for p in OWN), [str(p) for p in OWN if not p.exists()]


def test_nothing_under_the_system_tmp():
    pattern = re.compile(r'(?<![\w.])(?:' + re.escape(TMP) + "|" + re.escape(PRIVATE_TMP) + r')(?:/|\b)')
    offenders = [f"{p.name}:{n}" for p in OWN for n, line in enumerate(p.read_text(encoding="utf-8").splitlines(), 1) if pattern.search(line)]
    assert not offenders, offenders


def test_no_forbidden_name_is_introduced():
    assert not forbidden_names.offenders(OWN)


@pytest.mark.parametrize("path", [p for p in HARNESS if p.name != "preflight.py"], ids=lambda p: p.name)
def test_harness_scripts_contain_no_token_or_time_limit(path):
    assert preflight.scan_file(path) == []


def test_preflight_cannot_be_skipped():
    source = (ROOT / "eval" / "run_arm.py").read_text(encoding="utf-8")
    assert "run_preflight" in source
    assert not re.search(r"(?i)add_argument\(\s*[\"']--(no-preflight|skip-check|force|ignore-limits|no-check)", source)


def test_the_harness_has_no_secrets_and_never_prints_the_key():
    source = (ROOT / "eval" / "run_arm.py").read_text(encoding="utf-8")
    assert not re.search(r"sk-[A-Za-z0-9]{8,}", source)
    assert not re.search(r"print\([^)]*\bkey\b", source) and not re.search(r"log\([^)]*\bcfg\.key\b", source)


def test_reserved_ports_are_refused_by_the_harness():
    from eval import run_arm
    for port in (18000, 18102, 18104):
        with pytest.raises(ValueError):
            run_arm.Target.parse(f"http://127.0.0.1:{port}")
    assert run_arm.Target.parse("http://127.0.0.1:8080").port == 8080
    with pytest.raises(ValueError):
        run_arm.Target.parse("https://example.org")
