"""Keeps the title index of the concept extractor filled from the knowledge adapter (AP-10).

AP-08 built the extractor against an in-memory title index and left the source of the titles open (the contract of
AP-07 had no export). ``GET /titles`` (contract section 6a) closes that: the gateway fetches the titles and aliases of the classes its clients may
read, builds a ``MemoryTitleIndex`` and swaps it into the extractor.

Behaviour:

* **The gateway starts without it.** Until the first export has arrived the extractor works with patterns only
  (norms, file numbers, ECLI, statute abbreviations). No request waits for the index.
* **Failure keeps what there is.** A failed refresh leaves the last good index in place and is retried after
  ``retry_s``; every attempt is one log line without content.
* **Swap is atomic.** The extractor reads ``title_index`` once per request, so a request sees either the old or
  the new index, never a mixture.
* **Classes.** Only the classes that a client policy can actually use, and only ``lokal-offen`` and
  ``lokal-lizenziert`` (``retrieve.TITLE_CLASSES``). With no such client there is nothing to load.
* **Memory.** The index lives in the gateway's memory. How large the real corpora's title lists are is not
  measured yet (open point in ``docs/wissensadapter-vertrag.md``); ``entries`` in the status shows it.
"""

from __future__ import annotations

import asyncio
import contextlib
import time
from collections.abc import Callable, Iterable
from typing import Any, Final

from gateway.obs.log import EventLog
from gateway.policy import PolicyConfig
from gateway.stages.inject.concepts import ConceptExtractor
from gateway.stages.inject.retrieve import TITLE_CLASSES, KnowledgeClient, KnowledgeError

DEFAULT_RETRY_S: Final = 60.0


def title_classes_for(policy: PolicyConfig) -> tuple[str, ...]:
    """Classes the title export has to cover: what any client that can use injection may read."""
    wanted: set[str] = set()
    for client in policy.clients.values():
        if client.stages.inject or "inject" in client.may_enable:
            wanted.update(c for c in client.inject.sources if c in TITLE_CLASSES)
    return tuple(sorted(wanted))


class TitleIndexKeeper:
    """Loads the export, swaps it into the extractor, refreshes it on a schedule."""

    def __init__(
        self,
        client: KnowledgeClient,
        extractor: ConceptExtractor,
        classes: Iterable[str],
        log: EventLog,
        *,
        refresh_s: float = 3_600.0,
        retry_s: float = DEFAULT_RETRY_S,
        page_size: int = 5_000,
        clock: Callable[[], float] = time.time,
    ) -> None:
        self.client = client
        self.extractor = extractor
        self.classes = tuple(classes)
        self.log = log
        self.refresh_s = refresh_s
        self.retry_s = retry_s
        self.page_size = page_size
        self._clock = clock
        self._task: asyncio.Task[None] | None = None
        self.loaded_at: float | None = None
        self.entries = 0
        self.index_version: str | None = None
        self.failures = 0
        self.last_error: str | None = None

    async def load_once(self) -> bool:
        """One export and swap. False (and the old index kept) when the adapter cannot deliver it."""
        if not self.classes:
            return False
        started = time.perf_counter()
        try:
            export = await self.client.titles(self.classes, page_size=self.page_size)
            index = export.index(max_words=self.extractor.config.max_title_words)
        except KnowledgeError as exc:
            self.failures += 1
            self.last_error = getattr(exc, "reason", type(exc).__name__)
            self.log.emit("titles_unavailable", "-", reason=self.last_error, failures=self.failures)
            return False
        except Exception as exc:  # noqa: BLE001 - never takes the gateway down; the old index stays
            self.failures += 1
            self.last_error = type(exc).__name__
            self.log.emit("titles_unavailable", "-", reason=self.last_error, failures=self.failures)
            return False
        self.extractor.title_index = index
        self.loaded_at = self._clock()
        self.entries = len(index)
        self.index_version = export.index_version
        self.last_error = None
        self.log.emit(
            "titles_loaded",
            "-",
            entries=self.entries,
            dropped=export.dropped,
            pages=export.pages,
            classes=list(export.classes),
            index_version=export.index_version,
            seconds=round(time.perf_counter() - started, 3),
        )
        return True

    async def _run(self) -> None:
        while True:
            ok = await self.load_once()
            delay = self.refresh_s if ok else self.retry_s
            if ok and self.refresh_s <= 0:
                return  # load once
            await asyncio.sleep(delay)

    def start(self) -> None:
        if self._task is None and self.classes:
            self._task = asyncio.get_running_loop().create_task(self._run(), name="gw-titles")

    async def stop(self) -> None:
        task, self._task = self._task, None
        if task is not None:
            task.cancel()
            with contextlib.suppress(asyncio.CancelledError, Exception):
                await task

    def snapshot(self) -> dict[str, Any]:
        return {
            "classes": list(self.classes),
            "loaded": self.loaded_at is not None,
            "entries": self.entries,
            "index_version": self.index_version,
            "failures": self.failures,
            "last_error": self.last_error,
        }


__all__ = ["DEFAULT_RETRY_S", "TitleIndexKeeper", "title_classes_for"]
