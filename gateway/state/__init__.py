"""State store (K10): encrypted, expiring SQLite storage for ledger, stickiness, taint and pseudonym tables."""

from gateway.state.crypto import StateCrypto, StateCryptoError, StateKeyError, generate_key_file, load_key_file
from gateway.state.store import (
    Entity,
    StateConflict,
    StateError,
    StateStore,
    SurrogateTaken,
    Taint,
    resolve_state_path,
)

__all__ = [
    "Entity",
    "StateConflict",
    "StateCrypto",
    "StateCryptoError",
    "StateError",
    "StateKeyError",
    "StateStore",
    "SurrogateTaken",
    "Taint",
    "generate_key_file",
    "load_key_file",
    "resolve_state_path",
]
