-- State store schema, version 1 (DESIGN.md (b) K10 and (f) 'State und Rückübersetzung').
--
-- Rules:
--   * No session id, canonical form, surrogate or turn hash is stored in the clear. Keys are
--     HMAC blind indexes (BLOB), values are AES-256-GCM sealed (BLOB).
--   * Plain columns hold only data without content: entity type, taint kind and reason code,
--     timestamps.
--   * Expiry is per session: every access touches sessions.last_used; a session idle longer
--     than the TTL is removed together with all its rows (ON DELETE CASCADE).

CREATE TABLE IF NOT EXISTS meta (
    key   TEXT PRIMARY KEY,
    value BLOB NOT NULL
) WITHOUT ROWID;

CREATE TABLE IF NOT EXISTS sessions (
    session_id BLOB PRIMARY KEY,            -- blind index of the session key
    created    REAL NOT NULL,
    last_used  REAL NOT NULL
) WITHOUT ROWID;

CREATE INDEX IF NOT EXISTS sessions_last_used ON sessions (last_used);

-- Injection ledger: key = session + hash of the user turn (AP-10).
CREATE TABLE IF NOT EXISTS ledger (
    session_id BLOB NOT NULL REFERENCES sessions (session_id) ON DELETE CASCADE,
    turn_key   BLOB NOT NULL,               -- blind index of the user-turn hash
    value      BLOB NOT NULL,               -- sealed JSON
    created    REAL NOT NULL,
    PRIMARY KEY (session_id, turn_key)
) WITHOUT ROWID;

-- Router stickiness: at most one record per session (AP-12).
CREATE TABLE IF NOT EXISTS stickiness (
    session_id BLOB PRIMARY KEY REFERENCES sessions (session_id) ON DELETE CASCADE,
    value      BLOB NOT NULL,               -- sealed JSON
    updated    REAL NOT NULL
) WITHOUT ROWID;

-- Session taint ('restricted'): set once, never removed before the session itself expires (AP-16).
CREATE TABLE IF NOT EXISTS taint (
    session_id BLOB NOT NULL REFERENCES sessions (session_id) ON DELETE CASCADE,
    kind       TEXT NOT NULL CHECK (kind GLOB '[a-z]*' AND length(kind) <= 32),
    reason     TEXT NOT NULL CHECK (length(reason) BETWEEN 1 AND 64),   -- short code, never content
    first_seen REAL NOT NULL,
    PRIMARY KEY (session_id, kind)
) WITHOUT ROWID;

-- Pseudonym table per session (AP-15).
CREATE TABLE IF NOT EXISTS pseudonyms (
    session_id    BLOB    NOT NULL REFERENCES sessions (session_id) ON DELETE CASCADE,
    entity_id     INTEGER NOT NULL,
    type          TEXT    NOT NULL CHECK (type IN (
        'PERSON', 'ORG', 'ORT', 'ADRESSE', 'DATUM', 'AKTENZEICHEN',
        'IBAN', 'TELEFON', 'EMAIL', 'KENNZEICHEN', 'SONST')),
    canonical_idx BLOB    NOT NULL,         -- blind index of the normalised canonical form
    canonical     BLOB    NOT NULL,         -- sealed
    variants      BLOB    NOT NULL,         -- sealed JSON list
    surrogate_idx BLOB    NOT NULL,         -- blind index of the surrogate
    surrogate     BLOB    NOT NULL,         -- sealed
    first_seen    REAL    NOT NULL,
    last_used     REAL    NOT NULL,
    PRIMARY KEY (session_id, entity_id),
    UNIQUE (session_id, type, canonical_idx),
    UNIQUE (session_id, surrogate_idx)
) WITHOUT ROWID;
