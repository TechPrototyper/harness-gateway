"""Repository rules for the GEPA pilot (docs/gepa-pilot.md, section 8, and the hard rules of the task)."""

from __future__ import annotations

import re
import subprocess
import sys
from pathlib import Path

import pytest

from eval import preflight
from tests import forbidden_names
from eval.gepa import targets

ROOT = Path(__file__).resolve().parent.parent
PKG = ROOT / "eval" / "gepa"
CODE = sorted(PKG.glob("*.py"))
OWN = [*CODE, PKG / "config.example.yaml", ROOT / "docs" / "gepa-pilot.md", *sorted((ROOT / "tests").glob("test_gepa_*.py")),
       ROOT / "tests" / "gepa_support.py"]
TMP, PRIVATE_TMP = "/" + "tmp", "/private/" + "tmp"


def test_all_files_exist():
    assert all(p.exists() for p in OWN), [str(p) for p in OWN if not p.exists()]


def test_nothing_under_the_system_tmp():
    pattern = re.compile(r'(?<![\w.])(?:' + re.escape(TMP) + "|" + re.escape(PRIVATE_TMP) + r')(?:/|\b)')
    offenders = [f"{p.name}:{n}" for p in OWN for n, line in enumerate(p.read_text(encoding="utf-8").splitlines(), 1) if pattern.search(line)]
    assert not offenders, offenders


def test_no_forbidden_name_is_introduced():
    assert not forbidden_names.offenders(OWN)


@pytest.mark.parametrize("path", [*CODE, PKG / "config.example.yaml"], ids=lambda p: p.name)
def test_no_token_or_time_limit_in_the_scripts_of_the_pilot(path):
    assert preflight.scan_file(path) == []


def test_the_start_check_cannot_be_skipped():
    source = (PKG / "run_pilot.py").read_text(encoding="utf-8")
    assert "run_preflight" in source
    assert not re.search(r"(?i)add_argument\(\s*[\"']--(no-preflight|skip-check|force|ignore-limits|no-check|allow-cloud|cloud)", source)


def test_no_cloud_sdk_and_no_litellm_package_is_imported_by_the_pilot():
    imports = re.compile(r"^\s*(?:import|from)\s+(litellm|openai|anthropic|requests|httpx|boto3|google)\b", re.MULTILINE)
    assert not [p.name for p in CODE if imports.search(p.read_text(encoding="utf-8"))]


def test_the_pilot_has_no_secrets_and_never_prints_the_key():
    for path in CODE:
        source = path.read_text(encoding="utf-8")
        assert not re.search(r"sk-[A-Za-z0-9]{8,}", source)
        assert not re.search(r"(print|say|log)\([^)]*\b(key|_key)\b", source), path.name


def test_the_pilot_imports_and_plans_without_the_gepa_package():
    """GEPA is needed only by ``--execute``; with the package made unimportable everything else still loads."""
    code = (
        "import sys\n"
        f"sys.path.insert(0, {str(ROOT)!r})\n"
        "class Block:\n"
        "    def find_spec(self, name, path=None, target=None):\n"
        "        if name == 'gepa' or name.startswith('gepa.'):\n"
        "            raise ImportError('gepa blocked')\n"
        "sys.meta_path.insert(0, Block())\n"
        "from eval.gepa import run_pilot\n"
        "assert run_pilot.main(['--target', 'inject'], {}) == 0\n"
    )
    done = subprocess.run([sys.executable, "-I", "-c", code], capture_output=True, text=True, cwd=ROOT, check=False)
    assert done.returncode == 0, done.stderr[-400:]


def test_the_plan_document_covers_what_the_task_asks_for():
    text = (ROOT / "docs" / "gepa-pilot.md").read_text(encoding="utf-8")
    for needle in ("0.1.4", "MIT", "gepa.optimize", "GEPAAdapter", "max_metric_calls", "Einleitung", "Systemprompt", "Codeagent", "Hermes",
                   "LiteLLM", "verifiers", "keine Cloud", "synthetisch", "confidential", "Offene Punkte"):
        assert needle in text, needle
    assert "ü" in text and "ä" in text and not re.search(r"\b(ueber|fuer|Aenderung|koennen)\b", text)


def test_phase_three_helpers_read_only_and_keep_placeholders(tmp_path):
    folder = tmp_path / "harness_components"
    folder.mkdir()
    (folder / "task_prompt.md").write_text("Aufgabe: {{task}}\n{{handover_section}}\n", encoding="utf-8")
    (folder / "README.md").write_text("nicht laden", encoding="utf-8")
    seed = targets.read_codeagent_components(tmp_path)
    assert list(seed) == ["task_prompt"] and targets.placeholders(seed["task_prompt"]) == {"task", "handover_section"}
    assert targets.check_codeagent_candidate(seed, {"task_prompt": "Neu {{task}}"}) == ["task_prompt: Platzhalter fehlen: handover_section"]
    assert targets.check_codeagent_candidate(seed, {"task_prompt": "{{task}} {{ handover_section }}"}) == []
    assert sorted(p.name for p in folder.iterdir()) == ["README.md", "task_prompt.md"]
