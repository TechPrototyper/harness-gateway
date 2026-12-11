"""Client tokens (DESIGN.md (b), "Authentifizierung").

``X-Inference-Client-Id`` is telemetry: it only selects the default policy. *Rights* (cloud
escalation, external fetches, abliterated model) need a client token that the gateway checks
itself. The token lives in a file named after the policy's ``token_secret``, inside the
secrets directory (``~/.config/harness-gateway/secrets`` by default, a mounted Kubernetes secret in the
cluster). The policy never contains the token, only the secret's name.

Design rules:

* **Fail closed.** A missing, unreadable, empty, too short or group/world-readable secret file
  never matches. There is no error path that grants anything.
* A presented token that does not match is *not* an error by itself: today's clients send the
  LiteLLM key in ``Authorization``. Only a request that asks for a right needs a valid token
  (the opt-out layer answers 403 then).
* Comparison in constant time. The token never appears in ``repr``, logs or exceptions.
"""

from __future__ import annotations

import hashlib
import hmac
import os
import re
import stat
from collections.abc import Iterable
from pathlib import Path
from typing import Final, Protocol

from gateway.policy import PolicyConfig

#: Tokens shorter than this are treated as unusable (a policy typo must not become a guessable secret).
MIN_TOKEN_LENGTH: Final = 16
#: A token file is a few dozen bytes. Anything larger is not a token file.
MAX_SECRET_FILE_BYTES: Final = 4096
#: Longest ``Authorization`` token the gateway looks at.
MAX_PRESENTED_TOKEN_LENGTH: Final = 512
#: LiteLLM ignores a service key shorter than this (``custom_auth.SERVICE_KEY_MIN_LENGTH``): the gateway refuses to
#: start using one, so that a too short secret blocks (503) instead of quietly producing guest traffic.
SERVICE_KEY_MIN_LENGTH: Final = 32
#: What a service key may consist of: visible ASCII, no space, no control character (it goes into a header).
_SERVICE_KEY_CHARS: Final = re.compile(rb"[\x21-\x7e]+")
#: A line of a client key list that holds a key as its SHA-256 digest instead of the key itself.
KEY_LIST_DIGEST_PREFIX: Final = "sha256:"
_INLINE_COMMENT: Final = re.compile(r"\s+#")


class TokenVerifier(Protocol):
    def verify(self, secret_name: str | None, presented: str | None) -> bool: ...


def bearer_token(authorization: str | None) -> str | None:
    """Token from an ``Authorization: Bearer <token>`` value, or None for anything else."""
    if not authorization:
        return None
    scheme, _, rest = authorization.strip().partition(" ")
    if scheme.lower() != "bearer":
        return None
    token = rest.strip()
    if not token or len(token) > MAX_PRESENTED_TOKEN_LENGTH or any(ch.isspace() for ch in token):
        return None
    return token


class TokenStore:
    """Reads client tokens from ``secrets_dir`` and compares presented tokens against them."""

    def __init__(self, secrets_dir: str | os.PathLike[str]) -> None:
        self._dir = Path(os.path.expanduser(os.fspath(secrets_dir)))
        # secret name -> ((mtime, ctime, size, inode, mode), token bytes or None)
        self._cache: dict[str, tuple[tuple[int, int, int, int, int], bytes | None]] = {}

    def __repr__(self) -> str:  # never show cached secrets
        return f"TokenStore(secrets_dir={str(self._dir)!r})"

    # ------------------------------------------------------------------ lookup

    def verify(self, secret_name: str | None, presented: str | None) -> bool:
        """True only if ``presented`` equals the token stored under ``secret_name``."""
        if not secret_name or not presented:
            return False
        token, _problem = self._load(secret_name)
        if token is None:
            return False
        return hmac.compare_digest(presented.encode("utf-8", "surrogatepass"), token)

    def secret(self, secret_name: str | None) -> bytes | None:
        """The stored secret itself (e.g. the LiteLLM service key), or None when it is missing or unusable.

        Same rules as for client tokens: regular file, not readable by group or others, long enough.
        """
        if not secret_name:
            return None
        return self._load(secret_name)[0]

    def service_key(self, secret_name: str | None) -> bytes | None:
        """The gateway's service key for LiteLLM, or None when it is missing or unfit to be sent as a header value.

        Stricter than :meth:`secret`: at least :data:`SERVICE_KEY_MIN_LENGTH` characters, visible ASCII only.
        """
        key = self.secret(secret_name)
        if key is None or len(key) < SERVICE_KEY_MIN_LENGTH or _SERVICE_KEY_CHARS.fullmatch(key) is None:
            return None
        return key

    def verify_listed(self, secret_name: str | None, presented: str | None) -> bool:
        """True only if ``presented`` is one of the keys in the key list stored under ``secret_name``.

        One key per line; blank lines and comments (``#``) are skipped; a line ``sha256:<64 hex>`` holds a key as
        its digest. Entries shorter than :data:`MIN_TOKEN_LENGTH` are ignored. The comparison runs over every
        entry (no early exit) and in constant time. A missing, unreadable or group/world-readable list matches nothing.
        """
        if not secret_name or not presented:
            return False
        raw = self.secret(secret_name)
        if raw is None:
            return False
        wanted = hashlib.sha256(presented.encode("utf-8", "surrogatepass")).digest()
        found = False
        for line in raw.decode("utf-8", "replace").splitlines():
            entry = _INLINE_COMMENT.split(line.strip(), maxsplit=1)[0].strip()
            if not entry or entry.startswith("#"):
                continue
            if entry.lower().startswith(KEY_LIST_DIGEST_PREFIX):
                try:
                    digest = bytes.fromhex(entry[len(KEY_LIST_DIGEST_PREFIX) :])
                except ValueError:
                    continue
                if len(digest) != hashlib.sha256().digest_size:
                    continue
            elif len(entry) >= MIN_TOKEN_LENGTH and not any(ch.isspace() for ch in entry):
                digest = hashlib.sha256(entry.encode("utf-8")).digest()
            else:
                continue
            found |= hmac.compare_digest(wanted, digest)
        return found

    def problem(self, secret_name: str) -> str | None:
        """Why ``secret_name`` cannot be used, or None if it is fine."""
        _token, problem = self._load(secret_name)
        return problem

    def audit(self, policy: PolicyConfig | Iterable[str]) -> list[str]:
        """Startup check: one line per token secret that is missing or unusable.

        Takes a policy (all ``token_secret`` names of its clients) or plain secret names. The
        gateway keeps running with unusable secrets (their clients simply get no rights), but
        the operator should see the list.
        """
        if isinstance(policy, PolicyConfig):
            names = sorted({c.token_secret for c in policy.clients.values() if c.token_secret})
        else:
            names = sorted(set(policy))
        problems = []
        for name in names:
            problem = self.problem(name)
            if problem is not None:
                problems.append(f"{name}: {problem}")
        return problems

    # ------------------------------------------------------------------ file handling

    def _load(self, name: str) -> tuple[bytes | None, str | None]:
        path = self._dir / name
        if path.parent != self._dir:  # a name with a separator never reaches the file system
            return None, "invalid secret name"
        try:
            info = os.stat(path)
        except OSError:
            self._cache.pop(name, None)
            return None, "secret file not found or not readable"
        key = (info.st_mtime_ns, info.st_ctime_ns, info.st_size, info.st_ino, info.st_mode)
        cached = self._cache.get(name)
        if cached is not None and cached[0] == key:
            token = cached[1]
            return token, (None if token is not None else self._diagnose(info, None))
        token = self._read(path, info)
        self._cache[name] = (key, token)
        return token, (None if token is not None else self._diagnose(info, token))

    @staticmethod
    def _diagnose(info: os.stat_result, token: bytes | None) -> str:
        if not stat.S_ISREG(info.st_mode):
            return "secret is not a regular file"
        if info.st_mode & 0o077:
            return "secret file must not be accessible to group or others (chmod 600)"
        if info.st_size > MAX_SECRET_FILE_BYTES:
            return "secret file is too large"
        return f"token is empty or shorter than {MIN_TOKEN_LENGTH} characters"

    @staticmethod
    def _read(path: Path, info: os.stat_result) -> bytes | None:
        if not stat.S_ISREG(info.st_mode) or info.st_mode & 0o077 or info.st_size > MAX_SECRET_FILE_BYTES:
            return None
        try:
            raw = path.read_bytes()
        except OSError:
            return None
        token = raw.strip()
        if len(token) < MIN_TOKEN_LENGTH:
            return None
        return token
