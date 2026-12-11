"""AP-11 State store: encryption, expiry, WAL, resilience at start, event-loop freedom."""

from __future__ import annotations

import asyncio
import logging
import os
import re
import sqlite3
import stat
import threading
import time
from pathlib import Path

import pytest

from gateway.config import ConfigError
from gateway.state import (
    StateCrypto,
    StateCryptoError,
    StateError,
    StateKeyError,
    StateStore,
    SurrogateTaken,
    generate_key_file,
    load_key_file,
    resolve_state_path,
)

TMP = "/" + "tmp"
DAY = 24 * 3600.0

# distinctive strings that must never appear in the state file or in a log line
SECRET_SESSION = "sitzung-Zebra-4711"
SECRET_CANONICAL = "Dr. Hildegard Müller-Lüdenscheidt"
SECRET_VARIANT = "Müller-Lüdenscheidts"
SECRET_SURROGATE = "Frau Quendelbrecht"
SECRET_LEDGER = "ledger-geheimnis-Pfefferkuchen"
SECRET_STICKY = "sticky-geheimnis-Wacholder"
SECRETS = [SECRET_SESSION, SECRET_CANONICAL, SECRET_VARIANT, SECRET_SURROGATE, SECRET_LEDGER, SECRET_STICKY]


class Clock:
    def __init__(self, start: float = 1_000_000.0) -> None:
        self.now = start

    def __call__(self) -> float:
        return self.now

    def advance(self, seconds: float) -> None:
        self.now += seconds


@pytest.fixture
def crypto() -> StateCrypto:
    return StateCrypto(bytes(range(32)))


@pytest.fixture
def clock() -> Clock:
    return Clock()


@pytest.fixture
def state_path(tmp_path: Path) -> Path:
    return tmp_path / "state" / "state.sqlite3"


@pytest.fixture
async def store(state_path, crypto, clock):
    opened = await StateStore.open(state_path, crypto, idle_ttl_s=30 * DAY, clock=clock)
    yield opened
    await opened.close()


def file_bytes(path: Path) -> bytes:
    data = b""
    for suffix in ("", "-wal", "-shm"):
        candidate = Path(str(path) + suffix)
        if candidate.exists():
            data += candidate.read_bytes()
    return data


# --------------------------------------------------------------------------- crypto


def test_seal_roundtrip_and_fresh_nonce(crypto):
    first, second = crypto.seal(b"wert", "ctx"), crypto.seal(b"wert", "ctx")
    assert first != second
    assert crypto.open(first, "ctx") == crypto.open(second, "ctx") == b"wert"


def test_sealed_value_is_bound_to_its_location(crypto):
    blob = crypto.seal(b"wert", "pseudonyms/canonical/a/1")
    with pytest.raises(StateCryptoError):
        crypto.open(blob, "pseudonyms/canonical/a/2")


def test_tampering_wrong_key_and_truncation_are_detected(crypto):
    blob = bytearray(crypto.seal(b"wert", "ctx"))
    blob[-1] ^= 1
    with pytest.raises(StateCryptoError):
        crypto.open(bytes(blob), "ctx")
    with pytest.raises(StateCryptoError):
        StateCrypto(bytes(32)).open(crypto.seal(b"wert", "ctx"), "ctx")
    with pytest.raises(StateCryptoError):
        crypto.open(b"\x01short", "ctx")


def test_blind_index_is_deterministic_keyed_and_label_separated(crypto):
    assert crypto.blind_index("a", "x") == crypto.blind_index("a", "x")
    assert crypto.blind_index("a", "x") != crypto.blind_index("b", "x")
    assert crypto.blind_index("a", "x") != StateCrypto(bytes(32)).blind_index("a", "x")


def test_key_must_be_32_bytes():
    with pytest.raises(StateKeyError):
        StateCrypto(b"too short")


def test_key_file_roundtrip_and_permissions(tmp_path):
    path = tmp_path / "secrets" / "state.key"
    key = generate_key_file(path)
    assert stat.S_IMODE(path.stat().st_mode) == 0o600
    assert load_key_file(path) == key
    with pytest.raises(StateKeyError, match="overwrite"):
        generate_key_file(path)
    path.chmod(0o640)
    with pytest.raises(StateKeyError, match="group or others"):
        load_key_file(path)
    assert load_key_file(path, require_private=False) == key


@pytest.mark.parametrize("content", ["", "nicht-hex-und-kein-base64!!", "ab" * 16, "zz" * 32])
def test_malformed_key_files_are_refused(tmp_path, content):
    path = tmp_path / "bad.key"
    path.write_text(content)
    path.chmod(0o600)
    with pytest.raises(StateKeyError):
        load_key_file(path)


def test_missing_key_file_and_forbidden_locations_are_refused(tmp_path):
    with pytest.raises(StateKeyError):
        load_key_file(tmp_path / "missing.key")
    with pytest.raises(StateKeyError, match="must not live under"):
        load_key_file(TMP + "/state.key")
    with pytest.raises(StateKeyError, match="must not live under"):
        generate_key_file(TMP + "/state.key")


# --------------------------------------------------------------------------- location


def test_default_location_is_below_data_dir_or_home_never_tmp(tmp_path):
    assert resolve_state_path(None, str(tmp_path)) == tmp_path / "state.sqlite3"
    home_default = resolve_state_path()
    assert home_default.is_absolute() and home_default.name == "state.sqlite3"
    assert not str(home_default).startswith(TMP)
    assert resolve_state_path(tmp_path / "x.db", "/ignored") == tmp_path / "x.db"


def test_tmp_and_relative_locations_are_refused(tmp_path):
    with pytest.raises(ConfigError, match="cleaned by the OS"):
        resolve_state_path(TMP + "/state.sqlite3")
    with pytest.raises(ConfigError, match="cleaned by the OS"):
        resolve_state_path(None, TMP + "/data")
    with pytest.raises(ConfigError, match="absolute"):
        resolve_state_path("state.sqlite3")


async def test_open_refuses_tmp(crypto):
    with pytest.raises(ConfigError):
        await StateStore.open(TMP + "/state.sqlite3", crypto)


# --------------------------------------------------------------------------- basics


async def test_fresh_start_creates_private_wal_database(store, state_path):
    assert not store.was_reset
    assert stat.S_IMODE(state_path.stat().st_mode) == 0o600
    assert stat.S_IMODE(state_path.parent.stat().st_mode) == 0o700
    probe = sqlite3.connect(f"file:{state_path}?mode=ro", uri=True)
    try:
        assert probe.execute("PRAGMA journal_mode").fetchone()[0] == "wal"
        assert probe.execute("PRAGMA user_version").fetchone()[0] == 1
    finally:
        probe.close()
    assert await store.stats() == {"sessions": 0, "ledger": 0, "stickiness": 0, "taint": 0, "pseudonyms": 0}


async def test_ledger_roundtrip_overwrite_miss_and_isolation(store):
    assert await store.ledger_get("s1", "turn-a") is None
    await store.ledger_put("s1", "turn-a", {"concepts": ["x", "y"], "n": 2})
    await store.ledger_put("s2", "turn-a", "other session")
    assert await store.ledger_get("s1", "turn-a") == {"concepts": ["x", "y"], "n": 2}
    assert await store.ledger_get("s2", "turn-a") == "other session"
    assert await store.ledger_get("s1", "turn-b") is None
    await store.ledger_put("s1", "turn-a", {"replaced": True})
    assert await store.ledger_get("s1", "turn-a") == {"replaced": True}
    assert await store.ledger_delete("s1", "turn-a") is True
    assert await store.ledger_get("s1", "turn-a") is None


async def test_non_json_value_is_rejected(store):
    with pytest.raises(StateError):
        await store.ledger_put("s", "t", object())


async def test_stickiness_roundtrip(store):
    assert await store.stickiness_get("s") is None
    await store.stickiness_set("s", {"model": "gpu-a", "since": 12})
    assert await store.stickiness_get("s") == {"model": "gpu-a", "since": 12}
    await store.stickiness_set("s", {"model": "gpu-b"})
    assert await store.stickiness_get("s") == {"model": "gpu-b"}
    assert await store.stickiness_clear("s") is True
    assert await store.stickiness_get("s") is None


async def test_taint_is_sticky_idempotent_and_has_no_removal(store, clock):
    assert await store.taints("s") == ()
    assert await store.is_tainted("s") is False
    assert await store.taint_add("s", "restricted", "licensed-source") is True
    clock.advance(5)
    assert await store.taint_add("s", "restricted", "other-reason") is False
    (taint,) = await store.taints("s")
    assert (taint.kind, taint.reason) == ("restricted", "licensed-source")
    assert await store.is_tainted("s") and await store.is_tainted("s", "restricted")
    assert not await store.is_tainted("s", "other")
    assert not await store.is_tainted("another-session")
    assert not [n for n in dir(store) if n.startswith("taint_") and n != "taint_add"]


@pytest.mark.parametrize("kind,reason", [("Restricted", "x"), ("restricted", "text with spaces"), ("restricted", ""), ("1restricted", "x"), ("restricted", "x" * 65)])
async def test_taint_codes_cannot_carry_content(store, kind, reason):
    with pytest.raises(ValueError):
        await store.taint_add("s", kind, reason)


async def test_failing_taint_lookup_raises_instead_of_saying_untainted(store):
    await store.taint_add("s", "restricted", "tool:rechtsdatenbank")
    await store.run_in_worker(lambda: store._need_conn().execute("DROP TABLE taint"))
    with pytest.raises(StateError):
        await store.taints("s")
    with pytest.raises(StateError):
        await store.is_tainted("s")


async def test_closed_store_raises(state_path, crypto):
    closed = await StateStore.open(state_path, crypto)
    await closed.close()
    await closed.close()  # idempotent
    with pytest.raises(Exception):
        await closed.taints("s")


# --------------------------------------------------------------------------- pseudonyms


async def test_pseudonym_put_lookup_variants_list_touch(store, clock):
    first = await store.pseudonym_put("s", "PERSON", "Anna Beispiel", "Berta Muster", variants=["Anna Beispiels", "A. Beispiel"])
    second = await store.pseudonym_put("s", "ORG", "Beispiel GmbH", "Muster AG")
    assert (first.entity_id, second.entity_id) == (1, 2)
    assert first.variants == ("Anna Beispiels", "A. Beispiel")

    found = await store.pseudonym_lookup("s", "PERSON", "  anna   BEISPIEL ")
    assert found is not None and found.entity_id == 1 and found.canonical == "Anna Beispiel"
    assert await store.pseudonym_lookup("s", "ORG", "Anna Beispiel") is None  # type is part of the key
    by_surrogate = await store.pseudonym_by_surrogate("s", "muster ag")
    assert by_surrogate is not None and by_surrogate.canonical == "Beispiel GmbH"

    clock.advance(60)
    updated = await store.pseudonym_add_variants("s", 1, ["Anna Beispiels", "Frau Beispiel"])
    assert updated is not None and updated.variants == ("Anna Beispiels", "A. Beispiel", "Frau Beispiel")
    assert await store.pseudonym_add_variants("s", 99, ["x"]) is None

    table = await store.pseudonym_list("s")
    assert [e.entity_id for e in table] == [1, 2]
    assert table[0].variants == ("Anna Beispiels", "A. Beispiel", "Frau Beispiel")
    assert table[0].first_seen < table[0].last_used
    clock.advance(60)
    await store.pseudonym_touch("s", [2])
    after = {e.entity_id: e for e in await store.pseudonym_list("s")}
    assert after[2].last_used > after[1].last_used


async def test_same_entity_keeps_its_surrogate_and_surrogates_are_unique(store):
    original = await store.pseudonym_put("s", "PERSON", "Anna Beispiel", "Berta Muster")
    again = await store.pseudonym_put("s", "PERSON", "ANNA BEISPIEL", "Clara Probe")
    assert again.entity_id == original.entity_id and again.surrogate == "Berta Muster"
    with pytest.raises(SurrogateTaken):
        await store.pseudonym_put("s", "PERSON", "Dora Zwei", "berta   muster")
    other_session = await store.pseudonym_put("t", "PERSON", "Dora Zwei", "Berta Muster")
    assert other_session.entity_id == 1


@pytest.mark.parametrize("bad", ["PERSONEN", "person", ""])
async def test_unknown_entity_type_is_rejected(store, bad):
    with pytest.raises(ValueError):
        await store.pseudonym_put("s", bad, "x", "y")


async def test_concurrent_writers_get_distinct_ids_and_one_entity_per_canonical(store):
    distinct = await asyncio.gather(*(store.pseudonym_put("s", "PERSON", f"Name {i}", f"Ersatz {i}") for i in range(40)))
    assert sorted(e.entity_id for e in distinct) == list(range(1, 41))
    same = await asyncio.gather(*(store.pseudonym_put("t", "ORT", "Hamburg", f"Ort {i}") for i in range(20)))
    assert len({e.entity_id for e in same}) == 1
    assert len(await store.pseudonym_list("t")) == 1


# --------------------------------------------------------------------------- nothing readable on disk


async def fill_with_secrets(store: StateStore) -> None:
    await store.pseudonym_put(SECRET_SESSION, "PERSON", SECRET_CANONICAL, SECRET_SURROGATE, variants=[SECRET_VARIANT])
    await store.ledger_put(SECRET_SESSION, "turn-hash-1", {"v": SECRET_LEDGER})
    await store.stickiness_set(SECRET_SESSION, {"v": SECRET_STICKY})
    await store.taint_add(SECRET_SESSION, "restricted", "licensed-source")


def assert_no_secret_in(blob: bytes) -> None:
    for secret in SECRETS:
        for encoding in ("utf-8", "utf-16-le", "utf-16-be", "latin-1"):
            try:
                needle = secret.encode(encoding)
            except UnicodeEncodeError:
                continue
            assert needle not in blob, f"{secret!r} readable as {encoding}"


async def test_pseudonym_values_are_not_readable_in_the_file(store, state_path):
    await fill_with_secrets(store)
    live = file_bytes(state_path)  # includes the WAL, which has not been checkpointed yet
    assert b"PERSON" in live and b"licensed-source" in live  # control: the scan does see plain columns
    assert_no_secret_in(live)
    await store.close()
    assert_no_secret_in(file_bytes(state_path))
    assert b"PERSON" in state_path.read_bytes()


async def test_data_survives_a_restart_and_decrypts(state_path, crypto, clock):
    first = await StateStore.open(state_path, crypto, clock=clock)
    await fill_with_secrets(first)
    await first.close()
    second = await StateStore.open(state_path, crypto, clock=clock)
    try:
        assert not second.was_reset
        entity = await second.pseudonym_lookup(SECRET_SESSION, "PERSON", SECRET_CANONICAL)
        assert entity is not None and entity.surrogate == SECRET_SURROGATE and entity.variants == (SECRET_VARIANT,)
        assert await second.ledger_get(SECRET_SESSION, "turn-hash-1") == {"v": SECRET_LEDGER}
        assert await second.stickiness_get(SECRET_SESSION) == {"v": SECRET_STICKY}
        assert await second.is_tainted(SECRET_SESSION, "restricted")
    finally:
        await second.close()


async def test_swapped_ciphertexts_are_not_accepted(store, caplog):
    await store.ledger_put("s", "t1", "eins")
    await store.ledger_put("s", "t2", "zwei")

    def swap() -> None:
        conn = store._need_conn()
        rows = conn.execute("SELECT turn_key, value FROM ledger ORDER BY turn_key").fetchall()
        conn.execute("UPDATE ledger SET value = ? WHERE turn_key = ?", (rows[1][1], rows[0][0]))
        conn.execute("UPDATE ledger SET value = ? WHERE turn_key = ?", (rows[0][1], rows[1][0]))

    await store.run_in_worker(swap)
    with caplog.at_level(logging.WARNING, logger="gateway.state"):
        assert await store.ledger_get("s", "t1") is None
        assert await store.ledger_get("s", "t2") is None
    assert "state_value_unreadable table=ledger" in caplog.text


async def test_logs_never_contain_values(state_path, crypto, clock, caplog):
    with caplog.at_level(logging.DEBUG):
        s = await StateStore.open(state_path, crypto, clock=clock)
        await fill_with_secrets(s)
        clock.advance(31 * DAY)
        await s.purge_expired()
        await s.close()
        state_path.write_bytes(SECRET_CANONICAL.encode() * 50)
        s = await StateStore.open(state_path, crypto, clock=clock)
        await s.close()
    assert "state_reset" in caplog.text
    for secret in SECRETS:
        assert secret not in caplog.text


# --------------------------------------------------------------------------- expiry


async def test_session_expires_after_idle_time_and_takes_its_rows_along(store, clock):
    await fill_with_secrets(store)
    clock.advance(30 * DAY - 1)
    assert await store.is_tainted(SECRET_SESSION)  # still alive, and this access counts as use
    clock.advance(30 * DAY - 1)
    assert await store.ledger_get(SECRET_SESSION, "turn-hash-1") is not None  # idle < ttl since the last use
    clock.advance(30 * DAY + 1)
    assert await store.ledger_get(SECRET_SESSION, "turn-hash-1") is None
    assert await store.pseudonym_lookup(SECRET_SESSION, "PERSON", SECRET_CANONICAL) is None
    assert await store.stickiness_get(SECRET_SESSION) is None
    assert await store.taints(SECRET_SESSION) == ()
    assert await store.stats() == {"sessions": 0, "ledger": 0, "stickiness": 0, "taint": 0, "pseudonyms": 0}


async def test_expired_session_starts_a_fresh_table_on_next_write(store, clock):
    first = await store.pseudonym_put("s", "PERSON", "Anna", "Berta")
    await store.pseudonym_put("s", "PERSON", "Carla", "Dora")
    clock.advance(31 * DAY)
    again = await store.pseudonym_put("s", "PERSON", "Carla", "Dora")
    assert again.entity_id == 1 and first.entity_id == 1
    assert len(await store.pseudonym_list("s")) == 1


async def test_purge_removes_only_idle_sessions(store, clock):
    await store.ledger_put("old", "t", 1)
    await store.taint_add("old", "restricted", "x")
    clock.advance(20 * DAY)
    await store.ledger_put("young", "t", 2)
    clock.advance(11 * DAY)
    assert await store.purge_expired() == 1
    assert await store.ledger_get("young", "t") == 2
    assert (await store.stats())["taint"] == 0 and (await store.stats())["sessions"] == 1
    assert await store.purge_expired() == 0


async def test_expiry_is_measured_on_the_persisted_clock(state_path, crypto, clock):
    first = await StateStore.open(state_path, crypto, idle_ttl_s=DAY, clock=clock)
    await first.ledger_put("s", "t", "v")
    await first.close()
    clock.advance(DAY / 2)
    second = await StateStore.open(state_path, crypto, idle_ttl_s=DAY, clock=clock)
    assert await second.ledger_get("s", "t") == "v"
    clock.advance(DAY + 1)
    assert await second.ledger_get("s", "t") is None
    await second.close()


async def test_forget_session_removes_everything(store):
    await fill_with_secrets(store)
    assert await store.forget_session(SECRET_SESSION) is True
    assert await store.forget_session(SECRET_SESSION) is False
    assert (await store.stats())["pseudonyms"] == 0


async def test_secure_delete_leaves_no_residue_after_expiry(store, state_path, clock):
    await fill_with_secrets(store)
    clock.advance(31 * DAY)
    await store.purge_expired()
    assert b"licensed-source" not in file_bytes(state_path)


# --------------------------------------------------------------------------- start without or with damaged file


async def test_start_without_a_file_gives_empty_state_without_a_log_line(state_path, crypto, caplog):
    assert not state_path.exists()
    with caplog.at_level(logging.WARNING, logger="gateway.state"):
        opened = await StateStore.open(state_path, crypto)
    try:
        assert not opened.was_reset and opened.reset_reason is None
        assert "state_reset" not in caplog.text
    finally:
        await opened.close()


async def test_start_with_an_empty_existing_file_is_a_normal_start(state_path, crypto, caplog):
    state_path.parent.mkdir(parents=True)
    state_path.touch()
    with caplog.at_level(logging.WARNING, logger="gateway.state"):
        opened = await StateStore.open(state_path, crypto)
    try:
        assert not opened.was_reset and "state_reset" not in caplog.text
    finally:
        await opened.close()


async def populated_file(path: Path, crypto: StateCrypto, clock: Clock, rows: int = 400) -> None:
    seeded = await StateStore.open(path, crypto, clock=clock)
    for i in range(rows):
        await seeded.ledger_put("s", f"turn-{i}", {"i": i, "pad": "x" * 200})
    await seeded.close()


async def reopen_and_expect_reset(path, crypto, clock, caplog, reason):
    with caplog.at_level(logging.WARNING, logger="gateway.state"):
        opened = await StateStore.open(path, crypto, clock=clock)
    try:
        assert opened.was_reset and opened.reset_reason == reason
        lines = [r.getMessage() for r in caplog.records if r.getMessage().startswith("state_reset")]
        assert len(lines) == 1 and f"reason={reason}" in lines[0]
        assert await opened.stats() == {"sessions": 0, "ledger": 0, "stickiness": 0, "taint": 0, "pseudonyms": 0}
        await opened.ledger_put("s", "after", "usable")  # the new state works
        assert await opened.ledger_get("s", "after") == "usable"
    finally:
        await opened.close()


async def test_start_with_garbage_file(state_path, crypto, clock, caplog):
    state_path.parent.mkdir(parents=True)
    state_path.write_bytes(b"this is not a database " * 500)
    await reopen_and_expect_reset(state_path, crypto, clock, caplog, "corrupt")
    assert b"this is not a database" not in file_bytes(state_path)  # the damaged file is gone


async def test_start_with_truncated_file(state_path, crypto, clock, caplog):
    await populated_file(state_path, crypto, clock)
    size = state_path.stat().st_size
    assert size > 3 * 4096
    with open(state_path, "r+b") as handle:
        handle.truncate(4096 + 100)
    for suffix in ("-wal", "-shm"):
        Path(str(state_path) + suffix).unlink(missing_ok=True)
    await reopen_and_expect_reset(state_path, crypto, clock, caplog, "corrupt")


async def test_start_with_overwritten_pages(state_path, crypto, clock, caplog):
    await populated_file(state_path, crypto, clock)
    with open(state_path, "r+b") as handle:
        handle.seek(4096)
        handle.write(os.urandom(4096 * 3))
    reopened = None
    try:
        reopened = await StateStore.open(state_path, crypto, clock=clock)
        # either the damage is detected at start, or the file still verifies: never a crash
        assert reopened.was_reset or (await reopened.stats())["sessions"] in (0, 1)
    except StateError:
        pytest.fail("a damaged file must lead to an empty state, not to an error")
    finally:
        if reopened is not None:
            await reopened.close()


async def test_start_with_a_different_key_is_an_empty_state(state_path, crypto, clock, caplog):
    await populated_file(state_path, crypto, clock, rows=3)
    await reopen_and_expect_reset(state_path, StateCrypto(bytes(reversed(range(32)))), clock, caplog, "key_mismatch")


async def test_start_with_a_foreign_schema_version(state_path, crypto, clock, caplog):
    await populated_file(state_path, crypto, clock, rows=3)
    raw = sqlite3.connect(state_path)
    raw.execute("PRAGMA user_version = 99")
    raw.commit()
    raw.close()
    await reopen_and_expect_reset(state_path, crypto, clock, caplog, "schema_version")


async def test_start_with_foreign_sqlite_file(state_path, crypto, clock, caplog):
    state_path.parent.mkdir(parents=True)
    raw = sqlite3.connect(state_path)
    raw.execute("CREATE TABLE something_else (a)")
    raw.commit()
    raw.close()
    await reopen_and_expect_reset(state_path, crypto, clock, caplog, "schema_version")


# --------------------------------------------------------------------------- event loop


async def test_sqlite_runs_on_a_worker_thread_not_on_the_loop(store):
    worker = await store.run_in_worker(threading.current_thread)
    assert worker is not threading.main_thread()
    assert worker.name.startswith("gw-state")


async def test_event_loop_keeps_running_during_a_slow_state_operation(store):
    ticks = 0

    async def ticker() -> None:
        nonlocal ticks
        while True:
            await asyncio.sleep(0.01)
            ticks += 1

    task = asyncio.create_task(ticker())
    started = time.monotonic()
    await store.run_in_worker(lambda: time.sleep(0.4))
    elapsed = time.monotonic() - started
    task.cancel()
    assert elapsed >= 0.4
    assert ticks >= 20, f"the loop was blocked ({ticks} ticks in {elapsed:.2f}s)"


async def test_operations_queue_behind_a_slow_one_without_blocking_the_loop(store):
    ticks = 0

    async def ticker() -> None:
        nonlocal ticks
        while True:
            await asyncio.sleep(0.01)
            ticks += 1

    task = asyncio.create_task(ticker())
    slow = asyncio.create_task(store.run_in_worker(lambda: time.sleep(0.3)))
    await asyncio.sleep(0.02)
    await store.ledger_put("s", "t", "v")  # waits for the worker, the loop stays free
    await slow
    task.cancel()
    assert ticks >= 15
    assert await store.ledger_get("s", "t") == "v"


# --------------------------------------------------------------------------- repository rules


def test_state_files_follow_the_repository_rules(repo_root):
    files = [*sorted((repo_root / "gateway" / "state").glob("*")), repo_root / "tests" / "test_state.py"]
    pattern = re.compile(r"(?<![\w.])(?:" + re.escape(TMP) + "|" + re.escape("/private" + TMP) + r")(?:/|\b)")
    forbidden = ["max_" + "tokens", "read_" + "timeout", "client_" + "timeout", "request_" + "timeout"]
    for path in files:
        if path.suffix not in {".py", ".sql"}:
            continue
        text = path.read_text(encoding="utf-8")
        for number, line in enumerate(text.splitlines(), 1):
            if path.name == "test_state.py" and ("TMP" in line or "forbidden" in line or "pattern" in line):
                continue
            assert not pattern.search(line), f"{path.name}:{number}"
        if path.parts[-3:-1] == ("gateway", "state"):
            assert not [w for w in forbidden if w in text], path.name
