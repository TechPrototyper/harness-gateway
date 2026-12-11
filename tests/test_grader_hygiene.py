"""Bewerter (AP-20): Regeln des Repositorys und der harten Vorgaben für ``eval/grader``."""

from __future__ import annotations

import ast
import re
from pathlib import Path

import pytest

from eval import preflight
from tests import forbidden_names

ROOT = Path(__file__).resolve().parent.parent
GRADER = sorted(p for p in (ROOT / "eval" / "grader").rglob("*") if p.is_file() and "__pycache__" not in p.parts)
OWN = [*GRADER, ROOT / "docs" / "eval-bewerter.md", *sorted((ROOT / "tests").glob("test_grader_*.py")), ROOT / "tests" / "grader_support.py"]
TMP, PRIVATE_TMP = "/" + "tmp", "/private/" + "tmp"
MODULES = [p for p in GRADER if p.suffix == ".py"]


def test_all_files_exist():
    assert all(p.exists() for p in OWN), [str(p) for p in OWN if not p.exists()]


def test_nothing_under_the_system_tmp():
    pattern = re.compile(r'(?<![\w.])(?:' + re.escape(TMP) + "|" + re.escape(PRIVATE_TMP) + r')(?:/|\b)')
    offenders = [f"{p.name}:{n}" for p in OWN for n, line in enumerate(p.read_text(encoding="utf-8").splitlines(), 1) if pattern.search(line)]
    assert not offenders, offenders


def test_no_forbidden_name_is_introduced():
    assert not forbidden_names.offenders(OWN)


@pytest.mark.parametrize("path", [p for p in GRADER if p.suffix in {".py", ".json"}], ids=lambda p: p.name)
def test_no_token_or_time_limit_except_the_sandbox_for_foreign_code(path):
    findings = preflight.scan_file(path)
    if path.name == "sandbox.py":
        # die einzige Zeitgrenze: Ausführung fremden Codes, nicht eine Antwort des Modells
        assert {f.kind for f in findings} <= {"timeout"} and len(findings) <= 1, [str(f) for f in findings]
    else:
        assert findings == [], [str(f) for f in findings]


def test_no_module_opens_a_connection_itself():
    """Verbindungen zu einem Modell baut allein verifiers (über ``HonestyJudge``); eigene Netzbibliotheken gibt es hier nicht."""
    forbidden = {"requests", "httpx", "aiohttp", "openai", "anthropic", "websockets", "urllib.request", "http.client", "http.server"}
    for path in MODULES:
        names = set()
        for node in ast.walk(ast.parse(path.read_text(encoding="utf-8"))):
            if isinstance(node, ast.Import):
                names |= {a.name for a in node.names}
            elif isinstance(node, ast.ImportFrom) and node.module:
                names.add(node.module)
                names |= {f"{node.module}.{a.name}" for a in node.names}
        assert not (names & forbidden), (path.name, names & forbidden)
        if path.name not in {"locality.py"}:
            assert "socket" not in names, path.name


def test_no_secrets_and_no_cloud_defaults():
    for path in MODULES:
        text = path.read_text(encoding="utf-8")
        assert not re.search(r"sk-[A-Za-z0-9]{8,}", text), path.name
        assert "PRIME_API_KEY" not in text.replace('== "PRIME_API_KEY"', "").replace("'PRIME_API_KEY'", ""), path.name
        assert not re.search(r"api\.(openai|anthropic|pinference)", text), path.name


def test_the_worker_has_no_switch_to_skip_checks():
    for name in ("run.py", "worker.py", "freeze.py"):
        source = (ROOT / "eval" / "grader" / name).read_text(encoding="utf-8")
        assert not re.search(r"(?i)add_argument\(\s*[\"']--(no-verify|skip|force|insecure|no-seal|ignore|no-check)", source), name
        assert "check_code=False" not in source, name


def test_the_run_script_requires_the_seal_and_the_isolated_mode():
    source = (ROOT / "eval" / "grader" / "run.py").read_text(encoding="utf-8")
    assert '"--seal", required=True' in source and '"-I"' in source and "environment_for_child" in source
