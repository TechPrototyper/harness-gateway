"""Loading point for the private configuration of restricted sources (DESIGN.md (f), "restricted-Sperre").

Which tool names, source ids, provenance marks and fingerprint indexes belong to licensed sources with a
usage restriction is **not** part of this repository. The concrete values live in one private file outside
the repository. This module only knows the schema, never a value.

* Location: ``GATEWAY_RESTRICTED_SOURCES_FILE``, default ``~/.config/harness-gateway/restricted-sources.yaml``.
* The file must be a regular file (no symlink), owned by the user running the gateway, with mode ``0600``.
* **Fail closed.** If the file is missing, has the wrong owner or mode, cannot be read, or does not match the
  schema, the gateway behaves as if every session carried the restricted taint: no cloud escalation and no
  external fetch for any request. The state and a short, content-free reason go to the startup log and the
  status page; the file's content is never logged.

Schema (version 1), all keys but ``version`` optional, at least one of the three lists must be non-empty::

    version: 1
    tool_patterns: [<fnmatch pattern for tool names>, ...]      # tools of restricted sources (case-sensitive)
    source_ids: [<source id as the knowledge adapter reports it>, ...]   # found in the request text (case-insensitive)
    provenance_marks: [<literal mark that restricted passages carry>, ...]  # found in the request text (case-insensitive)
    fingerprint_index: <absolute path of the fingerprint index file>  # optional, must exist if set

Unknown keys, duplicate keys, wrong types, empty strings and oversize lists make the file invalid.
"""

from __future__ import annotations

import fnmatch
import json
import os
import stat
from collections.abc import Mapping
from dataclasses import dataclass, field
from typing import Any, Final, Literal

import yaml

from gateway.config import StrictLoader, forbidden_location

DEFAULT_PATH: Final = "~/.config/harness-gateway/restricted-sources.yaml"
SCHEMA_VERSION: Final = 1
EXPECTED_MODE: Final = 0o600
MAX_FILE_BYTES: Final = 1_048_576
MAX_ENTRIES: Final = 1_000
MAX_ENTRY_CHARS: Final = 256
_KEYS: Final = frozenset({"version", "tool_patterns", "source_ids", "provenance_marks", "fingerprint_index"})

Status = Literal["ok", "missing", "insecure", "invalid"]

#: Taint reason when the private file is not usable (fail closed). Content-free label for logs.
REASON_UNAVAILABLE: Final = "restricted_config_unavailable"
REASON_TOOL: Final = "restricted_tool"
REASON_MARK: Final = "restricted_mark"


def resolve_path(configured: str | None) -> str:
    """The configured location, or the default one. ``~`` is expanded."""
    return os.path.expanduser(configured if configured else DEFAULT_PATH)


@dataclass(frozen=True)
class RestrictedSources:
    """Result of loading. Never raises; an unusable file is a state (``fail_closed``)."""

    status: Status
    #: Operator-facing, content-free reason when ``status`` is not ``ok`` (never a value from the file).
    detail: str = ""
    path: str = ""
    tool_patterns: tuple[str, ...] = ()
    source_ids: tuple[str, ...] = ()
    provenance_marks: tuple[str, ...] = ()
    fingerprint_index: str | None = None
    _needles: tuple[str, ...] = field(default=(), repr=False, compare=False)

    @property
    def fail_closed(self) -> bool:
        return self.status != "ok"

    def summary(self) -> dict[str, Any]:
        """Content-free state for the status page and the startup log: counts only, no values, no path."""
        return {
            "status": self.status,
            "detail": self.detail,
            "tool_patterns": len(self.tool_patterns),
            "source_ids": len(self.source_ids),
            "provenance_marks": len(self.provenance_marks),
            "fingerprint_index": self.fingerprint_index is not None,
        }

    def request_taint(self, body: bytes | Mapping[str, Any] | None) -> str | None:
        """Content-free reason label when the request must count as tainted, else None.

        Unusable configuration: always tainted (``REASON_UNAVAILABLE``). Otherwise a tool name that matches
        a pattern, or a source id or provenance mark in the message text, taints. An unreadable body cannot
        be judged and counts as tainted too ("unknown means rejection").
        """
        if self.fail_closed:
            return REASON_UNAVAILABLE
        if body is None:
            return None
        doc: Any = body
        if isinstance(body, (bytes, bytearray)):
            try:
                doc = json.loads(body)
            except (ValueError, UnicodeDecodeError):
                return REASON_UNAVAILABLE
        if not isinstance(doc, Mapping):
            return REASON_UNAVAILABLE
        if self.tool_patterns and any(self._tool_matches(name) for name in _tool_names(doc)):
            return REASON_TOOL
        if self._needles:
            text = "\n".join(_strings(doc.get("messages"))).casefold()
            if any(needle in text for needle in self._needles):
                return REASON_MARK
        return None

    def _tool_matches(self, name: str) -> bool:
        return any(fnmatch.fnmatchcase(name, pattern) for pattern in self.tool_patterns)


def _tool_names(doc: Mapping[str, Any]) -> list[str]:
    names: list[str] = []

    def add(value: Any) -> None:
        if isinstance(value, str) and value:
            names.append(value)

    def from_tool(entry: Any) -> None:
        if isinstance(entry, Mapping):
            add(entry.get("name"))
            fn = entry.get("function")
            if isinstance(fn, Mapping):
                add(fn.get("name"))

    for tool in doc.get("tools") or ():
        from_tool(tool)
    for message in doc.get("messages") or ():
        if not isinstance(message, Mapping):
            continue
        add(message.get("name"))
        for call in message.get("tool_calls") or ():
            from_tool(call)
    return names


def _strings(value: Any, *, depth: int = 0) -> list[str]:
    """Every string below ``value`` (message content may be a string or a list of parts)."""
    if depth > 8:
        return []
    if isinstance(value, str):
        return [value]
    if isinstance(value, Mapping):
        return [s for v in value.values() for s in _strings(v, depth=depth + 1)]
    if isinstance(value, (list, tuple)):
        return [s for v in value for s in _strings(v, depth=depth + 1)]
    return []


def _failed(status: Status, detail: str, path: str) -> RestrictedSources:
    return RestrictedSources(status=status, detail=detail, path=path)


def _string_list(raw: Mapping[str, Any], key: str) -> tuple[str, ...] | str:
    """The validated list, or an error text (without values) if the entry is not usable."""
    value = raw.get(key, [])
    if not isinstance(value, list):
        return f"{key}: must be a list of strings"
    if len(value) > MAX_ENTRIES:
        return f"{key}: more than {MAX_ENTRIES} entries"
    out: list[str] = []
    for index, item in enumerate(value, 1):
        if not isinstance(item, str) or not item.strip():
            return f"{key}: entry {index} is not a non-empty string"
        if len(item) > MAX_ENTRY_CHARS:
            return f"{key}: entry {index} is longer than {MAX_ENTRY_CHARS} characters"
        out.append(item.strip())
    if len(set(out)) != len(out):
        return f"{key}: duplicate entries"
    return tuple(out)


def parse_restricted_sources(text: str, path: str = "") -> RestrictedSources:
    """Validate the document. Errors name the key and position, never a value."""
    try:
        raw = yaml.load(text, Loader=StrictLoader)  # noqa: S506 - SafeLoader subclass
    except yaml.YAMLError:
        return _failed("invalid", "not valid YAML", path)
    except Exception:  # noqa: BLE001 - duplicate keys and other loader errors
        return _failed("invalid", "not valid YAML (or duplicate keys)", path)
    if not isinstance(raw, dict):
        return _failed("invalid", "the document must be a mapping", path)
    unknown = sorted(str(k) for k in raw if k not in _KEYS)
    if unknown:
        return _failed("invalid", f"unknown key(s): {', '.join(unknown)}", path)
    if raw.get("version") != SCHEMA_VERSION or isinstance(raw.get("version"), bool):
        return _failed("invalid", f"version must be {SCHEMA_VERSION}", path)
    lists: dict[str, tuple[str, ...]] = {}
    for key in ("tool_patterns", "source_ids", "provenance_marks"):
        checked = _string_list(raw, key)
        if isinstance(checked, str):
            return _failed("invalid", checked, path)
        lists[key] = checked
    if not any(lists.values()):
        return _failed("invalid", "tool_patterns, source_ids and provenance_marks are all empty", path)
    index = raw.get("fingerprint_index")
    if index is not None:
        if not isinstance(index, str) or not os.path.isabs(os.path.expanduser(index)):
            return _failed("invalid", "fingerprint_index must be an absolute path", path)
        index = os.path.expanduser(index)
        if forbidden_location(index) is not None:
            return _failed("invalid", "fingerprint_index must not be under a directory cleaned by the OS", path)
        if not os.path.isfile(index):
            return _failed("invalid", "fingerprint_index does not exist", path)
    needles = tuple(sorted({s.casefold() for s in lists["source_ids"] + lists["provenance_marks"]}))
    return RestrictedSources(
        status="ok",
        path=path,
        tool_patterns=lists["tool_patterns"],
        source_ids=lists["source_ids"],
        provenance_marks=lists["provenance_marks"],
        fingerprint_index=index,
        _needles=needles,
    )


def load_restricted_sources(configured: str | None = None) -> RestrictedSources:
    """Read, check and validate the private file. Any problem yields a fail-closed state, never an exception."""
    path = resolve_path(configured)
    if forbidden_location(path) is not None:
        return _failed("invalid", "the file must not live under a directory cleaned by the OS", path)
    flags = os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0) | getattr(os, "O_CLOEXEC", 0)
    try:
        fd = os.open(path, flags)
    except FileNotFoundError:
        return _failed("missing", "file not found", path)
    except OSError as exc:
        return _failed("invalid", f"cannot open the file ({exc.strerror or type(exc).__name__}; symlinks are refused)", path)
    try:
        info = os.fstat(fd)
        if not stat.S_ISREG(info.st_mode):
            return _failed("invalid", "not a regular file", path)
        if info.st_uid != os.getuid():
            return _failed("insecure", "the file is not owned by the user running the gateway", path)
        if stat.S_IMODE(info.st_mode) != EXPECTED_MODE:
            return _failed("insecure", f"the file mode must be {EXPECTED_MODE:04o}", path)
        if info.st_size > MAX_FILE_BYTES:
            return _failed("invalid", "the file is larger than 1 MiB", path)
        with os.fdopen(fd, "rb", closefd=False) as handle:
            data = handle.read(MAX_FILE_BYTES + 1)
    except OSError as exc:
        return _failed("invalid", f"cannot read the file ({exc.strerror or type(exc).__name__})", path)
    finally:
        os.close(fd)
    try:
        text = data.decode("utf-8")
    except UnicodeDecodeError:
        return _failed("invalid", "the file is not UTF-8", path)
    return parse_restricted_sources(text, path)
