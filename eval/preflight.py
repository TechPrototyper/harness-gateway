"""Start check of the eval harness (DESIGN.md (h), Grundregel 3; AP-20 acceptance).

Before any run the harness looks through the scripts it uses and through the environment for token limits and time
limits. If it finds one, the run is refused: an artificial limit turns slow answers into aborted ones, and aborted
answers must never decide a comparison. Allowed are timeouts for **making the connection** and, in test doubles, time
limits that belong to the double; neither is a limit on an answer.

What counts as a finding

* environment: ``MAX_TOKENS_OVERRIDE``, ``CODER_MAX`` and every variable whose name contains ``MAX_TOKENS``,
  ``MAX_COMPLETION_TOKENS``, ``MAX_NEW_TOKENS`` or ``TIMEOUT`` (except names that say ``CONNECT``) and that is set to a
  value other than empty, ``0``, ``none`` or ``off``;
* scripts (Python, shell, YAML, JSON): a token limit as keyword or key, ``timeout=<anything but None>``,
  ``settimeout(`` with a value, ``--max-time`` / ``--timeout`` options, ``Timeout(`` with a read, write or total value.
  Lines that talk about the connection (``connect``) are exempt, ``timeout=None`` is exactly what is wanted.

``assert_no_caps(body)`` is the runtime twin: the request body the harness is about to send must not carry a limit.

This file is the one place that names the patterns, so it is not scanned itself (``SELF``); the repository hygiene
test makes sure that no other file of the harness contains a pattern.
"""

from __future__ import annotations

import os
import re
from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any

SELF = Path(__file__).resolve()

#: Names of token-limit parameters, built from pieces so that this file does not trip over itself in text searches.
_TOKEN_WORDS = ("max" + "_tokens", "max" + "_completion_tokens", "max" + "_new_tokens", "max" + "_output_tokens", "n" + "_predict")
TOKEN_KEYS = frozenset(_TOKEN_WORDS)

_ENV_NAMES = re.compile(
    r"(?i)(^|_)(max_?tokens?|max_?completion_?tokens?|max_?new_?tokens?|max_?output_?tokens?|coder_?max|timeouts?)(_|$)"
)
_ENV_OFF = {"", "0", "none", "null", "off", "false", "no", "unlimited"}

_SCRIPT_RULES: tuple[tuple[str, re.Pattern[str]], ...] = (
    ("token limit", re.compile(r"(?i)(?<![A-Za-z0-9])(max_?(?:completion_|new_|output_)?tokens)\b\s*[:=]")),
    ("token limit", re.compile(r"""(?i)['"](max_?(?:completion_|new_|output_)?tokens)['"]\s*[:,\]]""")),
    ("token limit override", re.compile(r"MAX_TOKENS_OVERRIDE|CODER_MAX")),
    ("token limit option", re.compile(r"--max[-_](?:completion[-_]|new[-_]|output[-_])?tokens\b")),
    ("timeout", re.compile(r"(?i)\btimeout\s*=\s*(?!None\b)[^,)\s]")),
    ("timeout", re.compile(r"(?i)\.settimeout\(\s*(?!None\b)[^)\s]")),
    ("timeout", re.compile(r"(?i)\b(?:read|write|pool|total)\s*=\s*(?!None\b)\d")),
    ("timeout option", re.compile(r"--(?:max-time|timeout|connect-timeout|read-timeout)\b")),
    ("timeout", re.compile(r"(?i)\b(?:read|request|client|total|stream|socket)_?timeout(?:_s|_seconds)?\s*[:=]\s*(?!None\b)[^,)\s]")),
)
_SCRIPT_SUFFIXES = {".py", ".sh", ".bash", ".zsh", ".yaml", ".yml", ".json", ".toml", ".env", ".cfg", ".ini"}
_CONNECT = re.compile(r"(?i)connect")


@dataclass(frozen=True)
class Finding:
    where: str
    kind: str
    detail: str

    def __str__(self) -> str:
        return f"{self.where}: {self.kind} ({self.detail})"


def scan_environment(environ: Mapping[str, str] | None = None) -> list[Finding]:
    """Environment variables that set a token or time limit."""
    env = os.environ if environ is None else environ
    found = []
    for name in sorted(env):
        if not _ENV_NAMES.search(name) or _CONNECT.search(name):
            continue
        if env[name].strip().lower() in _ENV_OFF:
            continue
        found.append(Finding(f"environment {name}", "limit variable", "value is not shown"))
    return found


def _strip_comment(line: str, suffix: str) -> str:
    if suffix in {".py", ".sh", ".bash", ".zsh", ".yaml", ".yml", ".toml", ".env", ".cfg", ".ini"}:
        # a leading comment is no code; trailing comments are kept (cheap and conservative)
        if line.lstrip().startswith("#"):
            return ""
    return line


def scan_text(text: str, where: str, suffix: str = ".py") -> list[Finding]:
    found = []
    for number, raw in enumerate(text.splitlines(), 1):
        line = _strip_comment(raw, suffix)
        if not line or _CONNECT.search(line):
            continue
        for kind, rule in _SCRIPT_RULES:
            match = rule.search(line)
            if match:
                found.append(Finding(f"{where}:{number}", kind, f"matches '{match.group(0).strip()[:40]}'"))
                break
    return found


def scan_file(path: str | Path) -> list[Finding]:
    p = Path(path)
    if p.resolve() == SELF:
        return []
    if p.suffix not in _SCRIPT_SUFFIXES and p.suffix:
        return []
    try:
        text = p.read_text(encoding="utf-8")
    except UnicodeDecodeError:
        return []
    except OSError as exc:
        return [Finding(str(p), "unreadable script", exc.strerror or str(exc))]
    return scan_text(text, str(p), p.suffix or ".sh")


def scan_paths(paths: Iterable[str | Path]) -> list[Finding]:
    """Scan files and, for directories, every script below them (hidden directories and caches are skipped)."""
    found: list[Finding] = []
    for entry in paths:
        p = Path(entry)
        if not p.exists():
            found.append(Finding(str(p), "script not found", "a script that cannot be read cannot be checked"))
        elif p.is_dir():
            for child in sorted(p.rglob("*")):
                parts = set(child.relative_to(p).parts)
                if child.is_file() and not any(part.startswith(".") or part == "__pycache__" for part in parts):
                    found.extend(scan_file(child))
        else:
            found.extend(scan_file(p))
    return found


#: Files of the harness proper (relative to ``eval/``). The other eval tools of the repository are not part of a run.
HARNESS_FILES = ("run_arm.py", "suites.py", "stats.py", "report.py", "legal_set/build.py")


def harness_scripts() -> list[Path]:
    """The scripts of the harness itself (this file is exempt, see ``SELF``)."""
    root = Path(__file__).resolve().parent
    return [root / name for name in HARNESS_FILES]


def run_preflight(extra_paths: Iterable[str | Path] = (), environ: Mapping[str, str] | None = None) -> list[Finding]:
    """All findings for the harness scripts, the extra scripts the run uses, and the environment."""
    return [*scan_environment(environ), *scan_paths([*harness_scripts(), *extra_paths])]


def assert_no_caps(body: Mapping[str, Any]) -> None:
    """Raise if a request body carries a token limit anywhere (also inside ``extra`` objects such as chat template args)."""

    def walk(node: Any, path: str) -> None:
        if isinstance(node, Mapping):
            for key, value in node.items():
                if str(key).lower() in TOKEN_KEYS:
                    raise ValueError(f"request body carries a token limit at {path}{key}")
                walk(value, f"{path}{key}.")
        elif isinstance(node, list):
            for index, value in enumerate(node):
                walk(value, f"{path}{index}.")

    walk(body, "")


def refusal_message(findings: list[Finding]) -> str:
    lines = ["Start verweigert: Es gibt ein Token- oder Zeitlimit im Lauf (DESIGN.md (h), Grundregel 3). Gefunden:"]
    lines += [f"  - {item}" for item in findings[:25]]
    if len(findings) > 25:
        lines.append(f"  ... und {len(findings) - 25} weitere")
    lines.append("Limit entfernen (Umgebung bereinigen, Skript ändern) und neu starten. Ein Limit wird nie übergangen.")
    return "\n".join(lines)
