"""SQLite state store (K10): ledger, stickiness, taint and pseudonym tables.

Properties (DESIGN.md (b) K10, (f) 'State und Rückübersetzung', (i) AP-11):

* **WAL mode, off the event loop.** One dedicated worker thread owns the only connection; the
  public API is ``async`` and never runs SQLite on the event loop thread.
* **Encrypted values.** See :mod:`gateway.state.crypto`; nothing sensitive is readable in the file.
* **Expiry after idle time.** Per session; a session idle for longer than the TTL is gone, even
  if the janitor has not run yet (expired sessions are treated as absent and removed on access).
* **Never fatal at start.** A missing file starts empty. A damaged file, a foreign schema version
  or a different key also starts empty: the old file is deleted (it would otherwise outlive the
  expiry rule) and one log line ``state_reset`` is written. The state improves consistency and
  cache hits and is never a correctness precondition, with one exception, which is why callers
  must handle it: a taint lost this way has to be re-derived from the request (DESIGN.md (f)).
* **Fail closed at run time.** A failing operation raises :class:`StateError`. In particular a
  failing taint lookup is an error, never "no taint".
* **Location.** Configurable; the default is below ``data_dir``, never in the system tmp directory.
"""

from __future__ import annotations

import asyncio
import contextlib
import json
import logging
import os
import re
import sqlite3
import time
import unicodedata
from collections.abc import Callable, Iterable, Iterator
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Final, TypeVar

from gateway.config import ConfigError, forbidden_location
from gateway.state.crypto import StateCrypto, StateCryptoError

log = logging.getLogger("gateway.state")

SCHEMA_VERSION: Final = 1
#: Design default: pseudonym tables expire after 30 days without use.
DEFAULT_IDLE_TTL_S: Final = 30 * 24 * 3600.0
DEFAULT_FILE_NAME: Final = "state.sqlite3"
ENTITY_TYPES: Final = frozenset(
    {"PERSON", "ORG", "ORT", "ADRESSE", "DATUM", "AKTENZEICHEN", "IBAN", "TELEFON", "EMAIL", "KENNZEICHEN", "SONST"}
)
_KEY_CHECK_PLAINTEXT: Final = b"harness-gateway state v1"
_KIND_RE: Final = re.compile(r"^[a-z][a-z0-9_-]{0,31}$")
_REASON_RE: Final = re.compile(r"^[A-Za-z0-9_.:/-]{1,64}$")
_TABLES: Final = ("sessions", "ledger", "stickiness", "taint", "pseudonyms")

T = TypeVar("T")


class StateError(RuntimeError):
    """A state operation failed. Callers treat ledger/stickiness as a miss and a taint lookup as 'blocked'."""


class StateConflict(StateError):
    """The request contradicts stored data (for example a duplicate surrogate)."""


class SurrogateTaken(StateConflict):
    """The surrogate is already used by another entity of the session; choose another one."""


class _Unusable(Exception):
    """The existing file cannot be used; carries a short reason code for the log line."""

    def __init__(self, reason: str) -> None:
        super().__init__(reason)
        self.reason = reason


@dataclass(frozen=True, slots=True)
class Entity:
    """One row of a session's pseudonym table (decrypted)."""

    entity_id: int
    type: str
    canonical: str
    variants: tuple[str, ...]
    surrogate: str
    first_seen: float
    last_used: float


@dataclass(frozen=True, slots=True)
class Taint:
    kind: str
    reason: str
    first_seen: float


def resolve_state_path(configured: str | os.PathLike[str] | None = None, data_dir: str | None = None) -> Path:
    """Where the state file lives: explicit path, else ``<data_dir>/state.sqlite3``, else the user's data directory.

    Never the system tmp directory (the OS wipes it).
    """
    if configured is not None:
        candidate = Path(os.path.expanduser(os.fspath(configured)))
    elif data_dir is not None:
        candidate = Path(os.path.expanduser(data_dir)) / DEFAULT_FILE_NAME
    else:
        candidate = Path(os.path.expanduser("~/.local/share/harness-gateway")) / DEFAULT_FILE_NAME
    if not candidate.is_absolute():
        raise ConfigError(f"state path must be absolute: {candidate}")
    bad = forbidden_location(candidate)
    if bad is not None:
        raise ConfigError(f"state path must not be under {bad} (cleaned by the OS): {candidate}")
    return candidate


def _normalise(text: str) -> str:
    """Form used for equality lookups only: NFC, case-folded, whitespace collapsed."""
    return " ".join(unicodedata.normalize("NFC", text).casefold().split())


def _dumps(value: Any) -> bytes:
    try:
        return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":")).encode("utf-8")
    except (TypeError, ValueError) as exc:
        raise StateError("value is not JSON-serialisable") from exc


class StateStore:
    """Async facade over a single-threaded SQLite worker. Create with :meth:`open`."""

    def __init__(
        self,
        path: Path,
        crypto: StateCrypto,
        *,
        idle_ttl_s: float,
        clock: Callable[[], float],
    ) -> None:
        self._path = path
        self._crypto = crypto
        self._ttl = float(idle_ttl_s)
        self._clock = clock
        self._executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="gw-state")
        self._conn: sqlite3.Connection | None = None
        self.reset_reason: str | None = None
        self._closed = False

    # ------------------------------------------------------------------ lifecycle

    @classmethod
    async def open(
        cls,
        path: str | os.PathLike[str],
        crypto: StateCrypto,
        *,
        idle_ttl_s: float = DEFAULT_IDLE_TTL_S,
        clock: Callable[[], float] = time.time,
    ) -> StateStore:
        if idle_ttl_s <= 0:
            raise ValueError("idle_ttl_s must be positive")
        resolved = resolve_state_path(path)
        store = cls(resolved, crypto, idle_ttl_s=idle_ttl_s, clock=clock)
        try:
            await store._submit(store._open_sync)
        except BaseException:
            store._executor.shutdown(wait=False)
            raise
        return store

    @property
    def path(self) -> Path:
        return self._path

    @property
    def was_reset(self) -> bool:
        """True if the file was unusable at start and the state began empty."""
        return self.reset_reason is not None

    async def close(self) -> None:
        if self._closed:
            return
        self._closed = True
        try:
            await self._submit(self._close_sync)
        finally:
            self._executor.shutdown(wait=True)

    async def __aenter__(self) -> StateStore:
        return self

    async def __aexit__(self, *exc: object) -> None:
        await self.close()

    # ------------------------------------------------------------------ plumbing

    async def _submit(self, fn: Callable[[], T]) -> T:
        loop = asyncio.get_running_loop()
        return await loop.run_in_executor(self._executor, self._guarded(fn))

    @staticmethod
    def _guarded(fn: Callable[[], T]) -> Callable[[], T]:
        def run() -> T:
            try:
                return fn()
            except StateError:
                raise
            except sqlite3.Error as exc:
                # the class name is enough; sqlite messages can quote data
                raise StateError(f"state operation failed ({type(exc).__name__})") from None
            except StateCryptoError as exc:
                raise StateError(f"stored value unreadable: {exc}") from None

        return run

    async def run_in_worker(self, fn: Callable[[], T]) -> T:
        """Run ``fn`` on the state worker thread (tests use this to prove the event loop stays free)."""
        return await self._submit(fn)

    @contextlib.contextmanager
    def _tx(self) -> Iterator[sqlite3.Connection]:
        conn = self._need_conn()
        conn.execute("BEGIN IMMEDIATE")
        try:
            yield conn
        except BaseException:
            conn.execute("ROLLBACK")
            raise
        else:
            conn.execute("COMMIT")

    def _need_conn(self) -> sqlite3.Connection:
        if self._conn is None:
            raise StateError("state store is closed")
        return self._conn

    # ------------------------------------------------------------------ opening

    def _connect(self) -> sqlite3.Connection:
        conn = sqlite3.connect(self._path, isolation_level=None, check_same_thread=True)
        try:
            conn.execute("PRAGMA busy_timeout = 5000")
            mode = conn.execute("PRAGMA journal_mode = WAL").fetchone()
            if mode is None or str(mode[0]).lower() != "wal":
                raise StateError("the state file's file system does not support WAL mode")
            conn.execute("PRAGMA synchronous = NORMAL")
            conn.execute("PRAGMA foreign_keys = ON")
            conn.execute("PRAGMA secure_delete = ON")
            conn.execute("PRAGMA temp_store = MEMORY")
        except BaseException:
            conn.close()
            raise
        return conn

    def _prepare_directory_and_file(self) -> None:
        parent = self._path.parent
        parent.mkdir(mode=0o700, parents=True, exist_ok=True)
        fd = os.open(self._path, os.O_RDWR | os.O_CREAT, 0o600)
        os.close(fd)

    def _delete_files(self) -> None:
        for suffix in ("", "-wal", "-shm", "-journal"):
            with contextlib.suppress(FileNotFoundError):
                os.unlink(str(self._path) + suffix)

    def _open_sync(self) -> None:
        self._prepare_directory_and_file()
        try:
            self._conn = self._connect_and_verify()
        except _Unusable as unusable:
            self._reset(unusable.reason)
        except sqlite3.OperationalError as exc:
            # locked, read-only, cannot open: environment problems, not damage. Do not delete anything.
            raise StateError(f"cannot open the state file ({type(exc).__name__})") from None
        except sqlite3.DatabaseError:
            self._reset("corrupt")

    def _reset(self, reason: str) -> None:
        self._delete_files()
        self._prepare_directory_and_file()
        try:
            self._conn = self._connect_and_verify()
        except _Unusable as exc:  # a fresh file must always verify
            raise StateError(f"cannot initialise the state file ({exc.reason})") from None
        self.reset_reason = reason
        log.warning("state_reset reason=%s path=%s", reason, self._path)

    def _connect_and_verify(self) -> sqlite3.Connection:
        conn = self._connect_checked()
        try:
            self._verify_or_initialise(conn)
        except BaseException:
            conn.close()
            raise
        return conn

    def _connect_checked(self) -> sqlite3.Connection:
        try:
            return self._connect()
        except sqlite3.OperationalError:
            raise
        except sqlite3.DatabaseError:
            # "file is not a database" is already raised by the first pragma
            raise _Unusable("corrupt") from None

    def _verify_or_initialise(self, conn: sqlite3.Connection) -> None:
        try:
            version = conn.execute("PRAGMA user_version").fetchone()[0]
            tables = {r[0] for r in conn.execute("SELECT name FROM sqlite_master WHERE type = 'table'")}
        except sqlite3.OperationalError:
            raise
        except sqlite3.DatabaseError:
            raise _Unusable("corrupt") from None
        if version == 0 and not tables:
            self._initialise(conn)
            return
        if version != SCHEMA_VERSION:
            raise _Unusable("schema_version")
        if not set(_TABLES_WITH_META) <= tables:
            raise _Unusable("schema_incomplete")
        try:
            check = conn.execute("PRAGMA quick_check").fetchall()
            if [tuple(r) for r in check] != [("ok",)]:
                raise _Unusable("corrupt")
            row = conn.execute("SELECT value FROM meta WHERE key = 'key_check'").fetchone()
        except sqlite3.OperationalError:
            raise
        except sqlite3.DatabaseError:
            raise _Unusable("corrupt") from None
        if row is None:
            raise _Unusable("schema_incomplete")
        try:
            if self._crypto.open(row[0], "meta/key_check") != _KEY_CHECK_PLAINTEXT:
                raise _Unusable("key_mismatch")
        except StateCryptoError:
            raise _Unusable("key_mismatch") from None

    def _initialise(self, conn: sqlite3.Connection) -> None:
        schema = Path(__file__).with_name("schema.sql").read_text(encoding="utf-8")
        conn.executescript(schema)
        conn.execute("BEGIN IMMEDIATE")
        conn.execute(
            "INSERT OR REPLACE INTO meta (key, value) VALUES ('key_check', ?)",
            (self._crypto.seal(_KEY_CHECK_PLAINTEXT, "meta/key_check"),),
        )
        conn.execute(f"PRAGMA user_version = {SCHEMA_VERSION}")
        conn.execute("COMMIT")

    def _close_sync(self) -> None:
        conn, self._conn = self._conn, None
        if conn is None:
            return
        with contextlib.suppress(sqlite3.Error):
            conn.execute("PRAGMA wal_checkpoint(TRUNCATE)")
        conn.close()

    # ------------------------------------------------------------------ sessions and expiry

    def _sid(self, session: str) -> bytes:
        if not session:
            raise ValueError("session must not be empty")
        return self._crypto.blind_index("session", session)

    def _live(self, conn: sqlite3.Connection, sid: bytes, now: float, *, create: bool) -> bool:
        """Touch the session and report whether it exists. An expired session is removed and counts as absent."""
        row = conn.execute("SELECT last_used FROM sessions WHERE session_id = ?", (sid,)).fetchone()
        if row is not None and now - row[0] > self._ttl:
            conn.execute("DELETE FROM sessions WHERE session_id = ?", (sid,))
            row = None
        if row is None:
            if not create:
                return False
            conn.execute("INSERT INTO sessions (session_id, created, last_used) VALUES (?, ?, ?)", (sid, now, now))
            return True
        conn.execute("UPDATE sessions SET last_used = ? WHERE session_id = ?", (max(now, row[0]), sid))
        return True

    async def purge_expired(self) -> int:
        """Delete every session idle longer than the TTL. Returns the number of sessions removed."""

        def work() -> int:
            now = self._clock()
            with self._tx() as conn:
                cur = conn.execute("DELETE FROM sessions WHERE ? - last_used > ?", (now, self._ttl))
                removed = cur.rowcount
            if removed:
                self._need_conn().execute("PRAGMA wal_checkpoint(TRUNCATE)").fetchall()
            return removed

        return await self._submit(work)

    async def run_janitor(self, interval_s: float = 3600.0) -> None:
        """Purge periodically until cancelled. Failures are logged, never raised."""
        while True:
            await asyncio.sleep(interval_s)
            try:
                removed = await self.purge_expired()
                if removed:
                    log.info("state_purge sessions=%d", removed)
            except StateError as exc:
                log.warning("state_purge_failed error=%s", exc)

    async def forget_session(self, session: str) -> bool:
        """Remove a session and everything stored for it."""
        sid = self._sid(session)

        def work() -> bool:
            with self._tx() as conn:
                return conn.execute("DELETE FROM sessions WHERE session_id = ?", (sid,)).rowcount > 0

        return await self._submit(work)

    async def touch_session(self, session: str) -> bool:
        """Mark the session as used (keeps it alive). False if it does not exist or has expired."""
        sid = self._sid(session)

        def work() -> bool:
            with self._tx() as conn:
                return self._live(conn, sid, self._clock(), create=False)

        return await self._submit(work)

    async def stats(self) -> dict[str, int]:
        """Row counts per table, for ``/_gw/status``. No content."""

        def work() -> dict[str, int]:
            conn = self._need_conn()
            return {t: conn.execute(f"SELECT COUNT(*) FROM {t}").fetchone()[0] for t in _TABLES}  # noqa: S608

        return await self._submit(work)

    # ------------------------------------------------------------------ ledger

    def _ledger_ctx(self, sid: bytes, key: bytes) -> str:
        return f"ledger/value/{sid.hex()}/{key.hex()}"

    async def ledger_put(self, session: str, turn_key: str, value: Any) -> None:
        """Remember an injection decision for (session, turn hash). Replaces an earlier value."""
        sid, key = self._sid(session), self._crypto.blind_index("ledger", turn_key)
        payload = _dumps(value)

        def work() -> None:
            now = self._clock()
            sealed = self._crypto.seal(payload, self._ledger_ctx(sid, key))
            with self._tx() as conn:
                self._live(conn, sid, now, create=True)
                conn.execute(
                    "INSERT INTO ledger (session_id, turn_key, value, created) VALUES (?, ?, ?, ?) "
                    "ON CONFLICT (session_id, turn_key) DO UPDATE SET value = excluded.value",
                    (sid, key, sealed, now),
                )

        await self._submit(work)

    async def ledger_get(self, session: str, turn_key: str) -> Any | None:
        sid, key = self._sid(session), self._crypto.blind_index("ledger", turn_key)

        def work() -> Any | None:
            with self._tx() as conn:
                if not self._live(conn, sid, self._clock(), create=False):
                    return None
                row = conn.execute(
                    "SELECT value FROM ledger WHERE session_id = ? AND turn_key = ?", (sid, key)
                ).fetchone()
            if row is None:
                return None
            return self._open_json(row[0], self._ledger_ctx(sid, key), "ledger")

        return await self._submit(work)

    async def ledger_delete(self, session: str, turn_key: str) -> bool:
        sid, key = self._sid(session), self._crypto.blind_index("ledger", turn_key)

        def work() -> bool:
            with self._tx() as conn:
                return conn.execute(
                    "DELETE FROM ledger WHERE session_id = ? AND turn_key = ?", (sid, key)
                ).rowcount > 0

        return await self._submit(work)

    def _open_json(self, blob: bytes, context: str, table: str) -> Any | None:
        """Decrypt and parse; an unreadable value counts as a miss and is logged without content."""
        try:
            return json.loads(self._crypto.open(blob, context))
        except (StateCryptoError, ValueError):
            log.warning("state_value_unreadable table=%s", table)
            return None

    # ------------------------------------------------------------------ stickiness

    async def stickiness_set(self, session: str, value: Any) -> None:
        sid = self._sid(session)
        payload = _dumps(value)

        def work() -> None:
            now = self._clock()
            sealed = self._crypto.seal(payload, f"stickiness/value/{sid.hex()}")
            with self._tx() as conn:
                self._live(conn, sid, now, create=True)
                conn.execute(
                    "INSERT INTO stickiness (session_id, value, updated) VALUES (?, ?, ?) "
                    "ON CONFLICT (session_id) DO UPDATE SET value = excluded.value, updated = excluded.updated",
                    (sid, sealed, now),
                )

        await self._submit(work)

    async def stickiness_get(self, session: str) -> Any | None:
        sid = self._sid(session)

        def work() -> Any | None:
            with self._tx() as conn:
                if not self._live(conn, sid, self._clock(), create=False):
                    return None
                row = conn.execute("SELECT value FROM stickiness WHERE session_id = ?", (sid,)).fetchone()
            if row is None:
                return None
            return self._open_json(row[0], f"stickiness/value/{sid.hex()}", "stickiness")

        return await self._submit(work)

    async def stickiness_clear(self, session: str) -> bool:
        sid = self._sid(session)

        def work() -> bool:
            with self._tx() as conn:
                return conn.execute("DELETE FROM stickiness WHERE session_id = ?", (sid,)).rowcount > 0

        return await self._submit(work)

    # ------------------------------------------------------------------ taint

    async def taint_add(self, session: str, kind: str, reason: str) -> bool:
        """Mark the session. Idempotent; the first reason is kept. There is deliberately no way to remove a taint
        short of the session expiring (:meth:`forget_session` is for the operator, not for request handling).
        ``kind`` and ``reason`` are short codes, never content. Returns True if the taint is new.
        """
        if not _KIND_RE.match(kind):
            raise ValueError("taint kind must be a short lowercase code")
        if not _REASON_RE.match(reason):
            raise ValueError("taint reason must be a short code (letters, digits, _ . : / -)")
        sid = self._sid(session)

        def work() -> bool:
            now = self._clock()
            with self._tx() as conn:
                self._live(conn, sid, now, create=True)
                return conn.execute(
                    "INSERT OR IGNORE INTO taint (session_id, kind, reason, first_seen) VALUES (?, ?, ?, ?)",
                    (sid, kind, reason, now),
                ).rowcount > 0

        return await self._submit(work)

    async def taints(self, session: str) -> tuple[Taint, ...]:
        """All taints of the session. Raises :class:`StateError` if the store cannot answer (never 'no taint')."""
        sid = self._sid(session)

        def work() -> tuple[Taint, ...]:
            with self._tx() as conn:
                if not self._live(conn, sid, self._clock(), create=False):
                    return ()
                rows = conn.execute(
                    "SELECT kind, reason, first_seen FROM taint WHERE session_id = ? ORDER BY first_seen, kind", (sid,)
                ).fetchall()
            return tuple(Taint(kind=r[0], reason=r[1], first_seen=r[2]) for r in rows)

        return await self._submit(work)

    async def is_tainted(self, session: str, kind: str | None = None) -> bool:
        found = await self.taints(session)
        return any(kind is None or t.kind == kind for t in found)

    # ------------------------------------------------------------------ pseudonym table

    def _entity_ctx(self, column: str, sid: bytes, entity_id: int) -> str:
        return f"pseudonyms/{column}/{sid.hex()}/{entity_id}"

    def _row_to_entity(self, sid: bytes, row: sqlite3.Row | tuple[Any, ...]) -> Entity | None:
        entity_id, type_, canonical, variants, surrogate, first_seen, last_used = row
        try:
            return Entity(
                entity_id=entity_id,
                type=type_,
                canonical=self._crypto.open(canonical, self._entity_ctx("canonical", sid, entity_id)).decode("utf-8"),
                variants=tuple(
                    json.loads(self._crypto.open(variants, self._entity_ctx("variants", sid, entity_id)))
                ),
                surrogate=self._crypto.open(surrogate, self._entity_ctx("surrogate", sid, entity_id)).decode("utf-8"),
                first_seen=first_seen,
                last_used=last_used,
            )
        except (StateCryptoError, ValueError):
            log.warning("state_value_unreadable table=pseudonyms")
            return None

    _ENTITY_COLUMNS = "entity_id, type, canonical, variants, surrogate, first_seen, last_used"

    @staticmethod
    def _check_type(type_: str) -> None:
        if type_ not in ENTITY_TYPES:
            raise ValueError(f"unknown entity type {type_!r}")

    @staticmethod
    def _clean_variants(canonical: str, variants: Iterable[str]) -> list[str]:
        seen: dict[str, None] = {}
        for variant in variants:
            if variant and variant != canonical:
                seen.setdefault(variant, None)
        return list(seen)

    async def pseudonym_put(
        self, session: str, type_: str, canonical: str, surrogate: str, variants: Iterable[str] = ()
    ) -> Entity:
        """Create the entity, or return the existing one for the same (type, canonical form).

        Existing entities keep their surrogate: the same entity gets the same replacement in every turn.
        Raises :class:`SurrogateTaken` if the surrogate belongs to another entity of the session.
        """
        self._check_type(type_)
        if not canonical or not surrogate:
            raise ValueError("canonical and surrogate must not be empty")
        sid = self._sid(session)
        canonical_idx = self._crypto.blind_index("canonical", f"{type_}\x00{_normalise(canonical)}")
        surrogate_idx = self._crypto.blind_index("surrogate", _normalise(surrogate))
        variant_list = self._clean_variants(canonical, variants)

        def work() -> Entity:
            now = self._clock()
            with self._tx() as conn:
                self._live(conn, sid, now, create=True)
                row = conn.execute(
                    f"SELECT {self._ENTITY_COLUMNS} FROM pseudonyms "  # noqa: S608
                    "WHERE session_id = ? AND type = ? AND canonical_idx = ?",
                    (sid, type_, canonical_idx),
                ).fetchone()
                if row is not None:
                    conn.execute(
                        "UPDATE pseudonyms SET last_used = ? WHERE session_id = ? AND entity_id = ?",
                        (now, sid, row[0]),
                    )
                    existing = self._row_to_entity(sid, row)
                    if existing is None:
                        raise StateError("stored entity unreadable")
                    return existing
                if conn.execute(
                    "SELECT 1 FROM pseudonyms WHERE session_id = ? AND surrogate_idx = ?", (sid, surrogate_idx)
                ).fetchone():
                    raise SurrogateTaken("surrogate already in use in this session")
                entity_id = conn.execute(
                    "SELECT COALESCE(MAX(entity_id), 0) + 1 FROM pseudonyms WHERE session_id = ?", (sid,)
                ).fetchone()[0]
                conn.execute(
                    "INSERT INTO pseudonyms (session_id, entity_id, type, canonical_idx, canonical, variants, "
                    "surrogate_idx, surrogate, first_seen, last_used) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
                    (
                        sid,
                        entity_id,
                        type_,
                        canonical_idx,
                        self._crypto.seal(canonical.encode("utf-8"), self._entity_ctx("canonical", sid, entity_id)),
                        self._crypto.seal(_dumps(variant_list), self._entity_ctx("variants", sid, entity_id)),
                        surrogate_idx,
                        self._crypto.seal(surrogate.encode("utf-8"), self._entity_ctx("surrogate", sid, entity_id)),
                        now,
                        now,
                    ),
                )
            return Entity(entity_id, type_, canonical, tuple(variant_list), surrogate, now, now)

        return await self._submit(work)

    async def pseudonym_lookup(self, session: str, type_: str, canonical: str) -> Entity | None:
        self._check_type(type_)
        sid = self._sid(session)
        idx = self._crypto.blind_index("canonical", f"{type_}\x00{_normalise(canonical)}")
        return await self._submit(lambda: self._fetch_one(sid, "type = ? AND canonical_idx = ?", (type_, idx)))

    async def pseudonym_by_surrogate(self, session: str, surrogate: str) -> Entity | None:
        sid = self._sid(session)
        idx = self._crypto.blind_index("surrogate", _normalise(surrogate))
        return await self._submit(lambda: self._fetch_one(sid, "surrogate_idx = ?", (idx,)))

    def _fetch_one(self, sid: bytes, where: str, args: tuple[Any, ...]) -> Entity | None:
        now = self._clock()
        with self._tx() as conn:
            if not self._live(conn, sid, now, create=False):
                return None
            row = conn.execute(
                f"SELECT {self._ENTITY_COLUMNS} FROM pseudonyms WHERE session_id = ? AND {where}",  # noqa: S608
                (sid, *args),
            ).fetchone()
            if row is None:
                return None
            conn.execute(
                "UPDATE pseudonyms SET last_used = ? WHERE session_id = ? AND entity_id = ?", (now, sid, row[0])
            )
        return self._row_to_entity(sid, row)

    async def pseudonym_list(self, session: str) -> tuple[Entity, ...]:
        """The whole table of a session in entity order (for the back-translation). Unreadable rows are skipped."""
        sid = self._sid(session)

        def work() -> tuple[Entity, ...]:
            with self._tx() as conn:
                if not self._live(conn, sid, self._clock(), create=False):
                    return ()
                rows = conn.execute(
                    f"SELECT {self._ENTITY_COLUMNS} FROM pseudonyms WHERE session_id = ? ORDER BY entity_id",  # noqa: S608
                    (sid,),
                ).fetchall()
            entities = (self._row_to_entity(sid, r) for r in rows)
            return tuple(e for e in entities if e is not None)

        return await self._submit(work)

    async def pseudonym_add_variants(self, session: str, entity_id: int, variants: Iterable[str]) -> Entity | None:
        """Add surface forms found in text. Returns the updated entity, or None if it does not exist."""
        sid = self._sid(session)
        new = list(variants)

        def work() -> Entity | None:
            now = self._clock()
            with self._tx() as conn:
                if not self._live(conn, sid, now, create=False):
                    return None
                row = conn.execute(
                    f"SELECT {self._ENTITY_COLUMNS} FROM pseudonyms WHERE session_id = ? AND entity_id = ?",  # noqa: S608
                    (sid, entity_id),
                ).fetchone()
                if row is None:
                    return None
                current = self._row_to_entity(sid, row)
                if current is None:
                    return None
                merged = self._clean_variants(current.canonical, [*current.variants, *new])
                conn.execute(
                    "UPDATE pseudonyms SET variants = ?, last_used = ? WHERE session_id = ? AND entity_id = ?",
                    (
                        self._crypto.seal(_dumps(merged), self._entity_ctx("variants", sid, entity_id)),
                        now,
                        sid,
                        entity_id,
                    ),
                )
            return Entity(
                current.entity_id, current.type, current.canonical, tuple(merged), current.surrogate,
                current.first_seen, now,
            )

        return await self._submit(work)

    async def pseudonym_touch(self, session: str, entity_ids: Iterable[int]) -> None:
        """Record use of entities (for example after a back-translation)."""
        sid = self._sid(session)
        ids = list(entity_ids)

        def work() -> None:
            now = self._clock()
            with self._tx() as conn:
                if not self._live(conn, sid, now, create=False):
                    return
                conn.executemany(
                    "UPDATE pseudonyms SET last_used = ? WHERE session_id = ? AND entity_id = ?",
                    [(now, sid, i) for i in ids],
                )

        await self._submit(work)


_TABLES_WITH_META: Final = ("meta", *_TABLES)
