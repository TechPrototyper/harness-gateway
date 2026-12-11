"""JSONL event log.

One JSON object per line: local ISO timestamp with milliseconds, request id, event name and
details (DESIGN.md (b), 'Lehren vom 10.12.'). The log never contains prompt or answer text and
no query strings; callers only pass facts (paths, byte counts, error classes).

Failure policy: a log line is never lost silently. If the file cannot be written, the line goes
to stderr together with the reason. ``emit`` itself never raises into the data path.
"""

from __future__ import annotations

import json
import os
import sys
import threading
import time
from typing import IO, Any, Final

#: Events that always go to stderr as well, so that an operator sees them without opening a file.
STDERR_EVENTS: Final = frozenset(
    {
        "client_gone",
        "start",
        "stop",
        "keepalive_setup_failed",
        "keepalive_missing",
        "alarm",
        "watchdog_engine_unreachable",
        "watchdog_engine_reachable",
    }
)


def _timestamp(now: float) -> str:
    return time.strftime("%Y-%m-%dT%H:%M:%S", time.localtime(now)) + ".%03d" % int((now % 1) * 1000)


class EventLog:
    def __init__(self, directory: str | None, *, filename: str = "gateway.log", stream: IO[str] | None = None) -> None:
        self._lock = threading.Lock()
        self._path = os.path.join(directory, filename) if directory else None
        self._handle: IO[str] | None = None
        self._stream = stream
        self._open_error: str | None = None
        if self._path is not None:
            try:
                os.makedirs(directory or ".", exist_ok=True)
            except OSError as exc:
                self._open_error = f"cannot create log directory: {exc.strerror or exc}"

    @property
    def path(self) -> str | None:
        return self._path

    def _stderr(self) -> IO[str]:
        return self._stream if self._stream is not None else sys.stderr

    def _file(self) -> IO[str] | None:
        if self._path is None:
            return None
        if self._handle is None:
            self._handle = open(self._path, "a", encoding="utf-8", buffering=1)  # noqa: SIM115 - long-lived handle
        return self._handle

    def emit(self, event: str, request_id: str = "-", **fields: Any) -> None:
        now = time.time()
        record = {"ts": _timestamp(now), "rid": request_id, "ev": event, **fields}
        try:
            line = json.dumps(record, ensure_ascii=False, default=str)
        except (TypeError, ValueError) as exc:  # a bad field must not hide the event
            line = json.dumps({"ts": record["ts"], "rid": request_id, "ev": event, "log_error": repr(exc)[:200]})
        problem = self._open_error
        with self._lock:
            try:
                handle = self._file()
                if handle is not None:
                    handle.write(line + "\n")
            except OSError as exc:
                problem = f"log write failed: {exc.strerror or exc}"
                self._handle = None  # reopen on the next line
        always = self._path is None or event.endswith("error") or event in STDERR_EVENTS or problem is not None
        if always:
            try:
                print(line if problem is None else f"{line}  # {problem}", file=self._stderr(), flush=True)
            except (OSError, ValueError):
                pass

    def close(self) -> None:
        with self._lock:
            if self._handle is not None:
                try:
                    self._handle.close()
                except OSError:
                    pass
                self._handle = None
