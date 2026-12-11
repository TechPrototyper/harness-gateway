"""Eingefrorene Fixtures und Siegel des Bewerters.

Aufbau eines Fixture-Verzeichnisses (``freeze.py`` schreibt es einmal, danach nur lesbar):

* ``<suite>.jsonl``  Erwartungswerte je Item. Schlüssel stehen **nur als Digest** darin (``expected_digest``), nie als Klartext.
* ``MANIFEST.json``  SHA-256 jeder Fixture-Datei und jeder Quelldatei des Bewerters (``eval/grader/*.py``), Salz, Grenzen der
  Sandbox, Anzahl der Items je Suite.

Das **Siegel** ist der SHA-256 der kanonischen Form des Manifests. Es wird beim Einfrieren ausgegeben und vom Betreiber
außerhalb des Fixture-Verzeichnisses festgehalten (Laufprotokoll). Wer Fixtures und Manifest gemeinsam austauscht, kann das
Siegel nicht erraten; ``verify`` bricht dann ab. ``verify`` verlangt außerdem, dass keine Datei und kein Verzeichnis
schreibbar ist, dass es keine Symlinks und keine zusätzlichen Dateien gibt.

Grenze: Die Digests schützen vor Mitlesen in Logs und Ergebnisdateien und machen Änderungen sichtbar. Gegen einen Prozess, der
das Verzeichnis lesen darf, sind sie kein Geheimnis. Dafür sorgen Dateirechte und der eigene Prozess (``process.py``).
"""

from __future__ import annotations

import hashlib
import json
import os
import stat
from collections.abc import Iterable, Mapping
from pathlib import Path
from typing import Any

MANIFEST_NAME = "MANIFEST.json"
FORMAT = 1
CODE_DIR = Path(__file__).resolve().parent
REPO_ROOT = CODE_DIR.parent.parent
#: Grenzen der Sandbox für Kandidatencode; sie gehören zu den eingefrorenen Werten, damit sie nicht je Lauf wandern.
DEFAULT_LIMITS = {"wall_limit_s": 120, "cpu_limit_s": 60, "file_size_limit_bytes": 1_048_576}


class FrozenError(RuntimeError):
    """Die Fixtures oder der Bewerter-Code stimmen nicht mit dem Siegel überein. Es wird nichts bewertet."""


def canonical(obj: Any) -> bytes:
    return json.dumps(obj, sort_keys=True, ensure_ascii=False, separators=(",", ":")).encode("utf-8")


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def expected_digest(salt: str, suite: str, item_id: str, key: str, value: str) -> str:
    """Digest eines Erwartungswerts. Trennzeichen ``\\x1f`` verhindert, dass sich Felder verschieben lassen."""
    return sha256_bytes("\x1f".join((salt, suite, item_id, key, value)).encode("utf-8"))


def seal(manifest: Mapping[str, Any]) -> str:
    return sha256_bytes(canonical(manifest))


def code_files(root: Path = CODE_DIR) -> list[Path]:
    """Quelldateien des Bewerters: alle ``.py`` und die Datendateien unter ``eval/grader`` (ohne Zwischenspeicher)."""
    found = []
    for path in sorted(root.rglob("*")):
        if path.is_file() and "__pycache__" not in path.parts and path.suffix in {".py", ".json"}:
            found.append(path)
    return found


def code_hashes(repo_root: Path = REPO_ROOT) -> dict[str, str]:
    return {path.relative_to(repo_root).as_posix(): sha256_file(path) for path in code_files(repo_root / "eval" / "grader")}


def build_manifest(directory: Path, *, salt: str, limits: Mapping[str, int] | None = None, repo_root: Path = REPO_ROOT) -> dict[str, Any]:
    fixtures, suites = {}, {}
    for path in sorted(directory.glob("*.jsonl")):
        fixtures[path.name] = sha256_file(path)
        ids = [json.loads(line)["id"] for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
        if len(ids) != len(set(ids)):
            raise FrozenError(f"{path.name}: doppelte Item-Kennungen")
        suites[path.stem] = {"file": path.name, "items": len(ids), "ids_sha256": sha256_bytes(canonical(ids))}
    if not fixtures:
        raise FrozenError("keine Fixture-Dateien gefunden")
    return {"format": FORMAT, "salt": salt, "limits": dict(limits or DEFAULT_LIMITS), "fixtures": fixtures, "suites": suites,
            "code": code_hashes(repo_root)}


def lock_readonly(directory: Path) -> None:
    for path in sorted(directory.rglob("*")):
        if path.is_file():
            path.chmod(0o444)
    directory.chmod(0o555)


def write_manifest(directory: Path, manifest: Mapping[str, Any]) -> str:
    path = directory / MANIFEST_NAME
    path.write_bytes(canonical(manifest) + b"\n")
    path.chmod(0o444)
    return seal(manifest)


def _writable(path: Path) -> bool:
    return bool(path.lstat().st_mode & (stat.S_IWUSR | stat.S_IWGRP | stat.S_IWOTH))


def verify(directory: Path, expected_seal: str, *, repo_root: Path = REPO_ROOT, check_code: bool = True) -> dict[str, Any]:
    """Prüft Siegel, Dateien, Rechte und Code. Gibt das Manifest zurück oder wirft ``FrozenError`` (kein Teilergebnis)."""
    if not expected_seal or len(expected_seal) != 64:
        raise FrozenError("ohne Siegel (64 Hexzeichen) wird nicht bewertet")
    directory = Path(directory)
    manifest_path = directory / MANIFEST_NAME
    if not manifest_path.is_file() or manifest_path.is_symlink():
        raise FrozenError("MANIFEST.json fehlt")
    try:
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    except ValueError as exc:
        raise FrozenError("MANIFEST.json nicht lesbar") from exc
    if seal(manifest) != expected_seal.lower():
        raise FrozenError("Siegel stimmt nicht: Manifest wurde verändert oder gehört zu einem anderen Einfrieren")
    if manifest.get("format") != FORMAT:
        raise FrozenError("unbekanntes Manifest-Format")
    present = {p.name for p in directory.iterdir()}
    listed = set(manifest["fixtures"]) | {MANIFEST_NAME}
    if present != listed:
        raise FrozenError(f"Dateien weichen vom Manifest ab: zusätzlich {sorted(present - listed)}, fehlend {sorted(listed - present)}")
    for name in sorted(listed):
        path = directory / name
        if path.is_symlink() or not path.is_file():
            raise FrozenError(f"{name}: keine gewöhnliche Datei")
        if _writable(path):
            raise FrozenError(f"{name}: ist schreibbar, Fixtures müssen schreibgeschützt sein")
        if name != MANIFEST_NAME and sha256_file(path) != manifest["fixtures"][name]:
            raise FrozenError(f"{name}: Inhalt stimmt nicht mit dem Manifest")
    if _writable(directory):
        raise FrozenError("Fixture-Verzeichnis ist schreibbar")
    if check_code:
        current = code_hashes(repo_root)
        if current != manifest["code"]:
            changed = sorted(k for k in current.keys() | manifest["code"].keys() if current.get(k) != manifest["code"].get(k))
            raise FrozenError(f"Bewerter-Code weicht vom Einfrieren ab: {changed}")
    return manifest


def load_rows(directory: Path, suite: str, manifest: Mapping[str, Any]) -> list[dict[str, Any]]:
    """Zeilen einer Suite; nur aus bereits geprüftem Verzeichnis lesen, Anzahl und Reihenfolge der Kennungen werden gegengeprüft."""
    info = manifest["suites"].get(suite)
    if info is None:
        raise FrozenError(f"Suite {suite!r} ist nicht eingefroren")
    rows = [json.loads(line) for line in (directory / info["file"]).read_text(encoding="utf-8").splitlines() if line.strip()]
    if sha256_bytes(canonical([r["id"] for r in rows])) != info["ids_sha256"]:
        raise FrozenError(f"{suite}: Kennungen weichen vom Manifest ab")
    return rows


def environment_for_child(scratch: Path, extra: Iterable[tuple[str, str]] = ()) -> dict[str, str]:
    """Bereinigte Umgebung für Kindprozesse: kein HOME des Betreibers, keine Schlüssel, keine Python-Variablen."""
    env = {"PATH": "/usr/bin:/bin", "HOME": str(scratch), "LANG": "C.UTF-8", "PYTHONDONTWRITEBYTECODE": "1"}
    env.update(dict(extra))
    return env


def ensure_dir_private(path: Path) -> Path:
    path.mkdir(parents=True, exist_ok=True)
    os.chmod(path, 0o700)
    return path
