"""Value encryption and blind indexes for the state store (DESIGN.md (f), 'State und Rückübersetzung').

* Values are sealed with AES-256-GCM. The associated data names the table, the column and the
  row, so a ciphertext cannot be moved to another row or column undetected.
* Lookups never need a plaintext column: keys (session, canonical form, turn hash) are stored
  as HMAC-SHA256 blind indexes.
* Both keys derive (HKDF-SHA256) from one 32-byte master key. The master key lives in a file
  (a Kubernetes secret mounted read-only, or ``~/.config/harness-gateway/secrets``), never in the database.
"""

from __future__ import annotations

import base64
import binascii
import hashlib
import hmac
import os
import stat
from pathlib import Path
from typing import Final

from cryptography.exceptions import InvalidTag
from cryptography.hazmat.primitives import hashes
from cryptography.hazmat.primitives.ciphers.aead import AESGCM
from cryptography.hazmat.primitives.kdf.hkdf import HKDF

from gateway.config import forbidden_location

KEY_BYTES: Final = 32
_NONCE_BYTES: Final = 12
_FORMAT_V1: Final = b"\x01"
_HKDF_SALT: Final = b"harness-gateway/state/v1"


class StateKeyError(ValueError):
    """The master key is missing, malformed or stored unsafely. Fatal at startup."""


class StateCryptoError(ValueError):
    """A sealed value cannot be opened (wrong key, tampering, truncation)."""


def _decode_key_text(text: str) -> bytes:
    text = text.strip()
    try:
        if len(text) == 2 * KEY_BYTES:
            return bytes.fromhex(text)
        return base64.b64decode(text, validate=True)
    except (ValueError, binascii.Error) as exc:
        raise StateKeyError("the key file must hold 32 bytes as 64 hex digits or as base64") from exc


def load_key_file(path: str | os.PathLike[str], *, require_private: bool = True) -> bytes:
    """Read the master key. A key readable by group or others is refused unless told otherwise.

    For Kubernetes, mount the secret with ``defaultMode: 0400``.
    """
    location = forbidden_location(path)
    if location is not None:
        raise StateKeyError(f"{path}: key files must not live under {location}")
    try:
        mode = os.stat(path).st_mode
    except OSError as exc:
        raise StateKeyError(f"{path}: cannot read the key file: {exc.strerror}") from exc
    if require_private and mode & (stat.S_IRWXG | stat.S_IRWXO):
        raise StateKeyError(f"{path}: the key file must not be accessible to group or others (chmod 600)")
    try:
        text = Path(path).read_text(encoding="ascii")
    except (OSError, UnicodeDecodeError) as exc:
        raise StateKeyError(f"{path}: cannot read the key file") from exc
    key = _decode_key_text(text)
    if len(key) != KEY_BYTES:
        raise StateKeyError(f"{path}: the key must be exactly {KEY_BYTES} bytes")
    return key


def generate_key_file(path: str | os.PathLike[str]) -> bytes:
    """Create a new random key file (mode 0600, never overwrites). Returns the key."""
    location = forbidden_location(path)
    if location is not None:
        raise StateKeyError(f"{path}: key files must not live under {location}")
    key = os.urandom(KEY_BYTES)
    target = Path(path).expanduser()
    target.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
    try:
        fd = os.open(target, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
    except FileExistsError as exc:
        raise StateKeyError(f"{path}: exists already, refusing to overwrite a key") from exc
    with os.fdopen(fd, "w", encoding="ascii") as handle:
        handle.write(key.hex() + "\n")
    return key


class StateCrypto:
    """Seals values and derives blind indexes from one master key."""

    def __init__(self, master_key: bytes) -> None:
        if not isinstance(master_key, bytes | bytearray) or len(master_key) != KEY_BYTES:
            raise StateKeyError(f"the master key must be {KEY_BYTES} bytes")
        derived = HKDF(
            algorithm=hashes.SHA256(), length=2 * KEY_BYTES, salt=_HKDF_SALT, info=b"enc+index"
        ).derive(bytes(master_key))
        self._aead = AESGCM(derived[:KEY_BYTES])
        self._index_key = derived[KEY_BYTES:]

    def seal(self, plaintext: bytes, context: str) -> bytes:
        """Encrypt ``plaintext`` for the location named by ``context`` (e.g. ``pseudonyms/canonical/<row>``)."""
        nonce = os.urandom(_NONCE_BYTES)
        return _FORMAT_V1 + nonce + self._aead.encrypt(nonce, plaintext, context.encode("utf-8"))

    def open(self, blob: bytes, context: str) -> bytes:
        blob = bytes(blob)
        if len(blob) < 1 + _NONCE_BYTES + 16 or blob[:1] != _FORMAT_V1:
            raise StateCryptoError("unknown or truncated value format")
        nonce = blob[1 : 1 + _NONCE_BYTES]
        try:
            return self._aead.decrypt(nonce, blob[1 + _NONCE_BYTES :], context.encode("utf-8"))
        except InvalidTag as exc:
            raise StateCryptoError("value does not authenticate (wrong key or tampered)") from exc

    def blind_index(self, label: str, value: str | bytes) -> bytes:
        """Deterministic keyed hash for equality lookups without a plaintext column."""
        data = value.encode("utf-8") if isinstance(value, str) else value
        return hmac.new(self._index_key, label.encode("utf-8") + b"\x00" + data, hashlib.sha256).digest()
