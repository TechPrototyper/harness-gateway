"""Block insertion of the injection stage (AP-10, DESIGN.md (c) "Wann überhaupt injiziert wird").

The block goes to the **start of the last user turn**, not into the system message: everything before it stays
cacheable for the engine, and a system message in a later position would be refused by the Qwen template.

```
[Referenzwissen, automatisch beigefügt; kann irrelevant sein]
⟨Quelle: gesetze-lokal · BGB § 823 · Stand 2026-11⟩ …
[Ende Referenzwissen]

<original user text>
```

Rules this module keeps:

* **Byte-stable.** ``render_block`` is a pure function of its passages, and ``with_block`` of message and block.
  The ledger (``ledger.py``) stores the rendered text; in a tool loop the very same text is put back at every
  step, so the upstream prefix up to and including the user turn does not change between steps.
* **String and parts content.** A string gets the block in front of its text. A list of parts gets one extra text
  part in front; the client's own parts are not touched (order, keys, images stay as sent).
* **One block per turn.** A message that already carries a gateway block (a client that echoes what it saw, a second
  gateway) has the old block cut out first; the turn key (``turn_key``) is computed without it, so the ledger key is
  the same either way.
* **Passages cannot forge the frame.** The two frame lines inside a passage text are defused, so that the novelty
  check (``strip_reference_block`` in ``novelty.py``) and ``strip_block`` always cut exactly one block.
* **Never raises on odd input.** A turn without usable content gets no block (``with_block`` returns None).
* **Content-free.** Nothing in here logs; the callers log counts only.
"""

from __future__ import annotations

import hashlib
import json
import re
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from typing import Any, Final

BLOCK_HEAD: Final = "[Referenzwissen, automatisch beigefügt; kann irrelevant sein]"
BLOCK_TAIL: Final = "[Ende Referenzwissen]"

# Like ``novelty.REFERENCE_BLOCK_RE``, but anchored: only a block at the very start counts as ours. Text of the user
# that merely mentions the frame lines is never cut.
_BLOCK_RE: Final = re.compile(r"\A\[Referenzwissen, automatisch beigefügt.*?\[Ende Referenzwissen\][ \t]*\n*", re.DOTALL)
_FRAME_FRAGMENTS: Final = (("[Ende Referenzwissen]", "(Ende Referenzwissen)"), ("[Referenzwissen", "(Referenzwissen"))


@dataclass(frozen=True, slots=True)
class Passage:
    """One retrieved passage as it is shown to the model."""

    source: str
    title: str
    text: str
    as_of: str | None = None
    chunk_id: str = ""
    source_class: str = "lokal-offen"


def _defuse(text: str) -> str:
    for needle, replacement in _FRAME_FRAGMENTS:
        if needle in text:
            text = text.replace(needle, replacement)
    return text


def format_passage(passage: Passage) -> str:
    """``⟨Quelle: <Quelle> · <Titel>[ · Stand <Stand>]⟩ <Text>``, on one logical line (the text may wrap)."""
    stand = f" · Stand {passage.as_of}" if passage.as_of else ""
    title = _defuse(" ".join(passage.title.split()))
    source = _defuse(" ".join(passage.source.split()))
    return f"⟨Quelle: {source} · {title}{stand}⟩ {_defuse(passage.text.strip())}"


def render_block(passages: Iterable[Passage]) -> str:
    """The text that is put in front of the user turn. Ends with a blank line. Empty passages give an empty string."""
    lines = [format_passage(p) for p in passages]
    if not lines:
        return ""
    return BLOCK_HEAD + "\n" + "\n".join(lines) + "\n" + BLOCK_TAIL + "\n\n"


# --------------------------------------------------------------------------- messages


def last_user_index(messages: Sequence[Any]) -> int | None:
    for index in range(len(messages) - 1, -1, -1):
        message = messages[index]
        if isinstance(message, Mapping) and message.get("role") == "user":
            return index
    return None


def user_indices(messages: Sequence[Any]) -> list[int]:
    return [i for i, m in enumerate(messages) if isinstance(m, Mapping) and m.get("role") == "user"]


def strip_block(text: str) -> str:
    return _BLOCK_RE.sub("", text) if "[Referenzwissen" in text else text


def without_block(message: Mapping[str, Any]) -> Mapping[str, Any]:
    """The message as the client sent it: a gateway block at the start of string content or in a text part is cut out."""
    content = message.get("content")
    if isinstance(content, str):
        stripped = strip_block(content)
        return message if stripped == content else {**message, "content": stripped}
    if isinstance(content, list):
        parts: list[Any] = []
        changed = False
        for part in content:
            if isinstance(part, Mapping) and isinstance(part.get("text"), str) and "[Referenzwissen" in part["text"]:
                text = strip_block(part["text"])
                changed = True
                if text == "":
                    continue  # the part held nothing but the block
                part = {**part, "text": text}
            parts.append(part)
        return {**message, "content": parts} if changed else message
    return message


def turn_key(message: Mapping[str, Any]) -> str:
    """Hash of the user turn as the client sent it (ledger key, together with the session). 32 hex digits."""
    content = without_block(message).get("content")
    canonical = json.dumps(content, sort_keys=True, ensure_ascii=False, separators=(",", ":"))
    return hashlib.blake2b(canonical.encode("utf-8", "surrogatepass"), digest_size=16).hexdigest()


def with_block(message: Mapping[str, Any], block: str) -> dict[str, Any] | None:
    """A copy of the user message with ``block`` in front (an earlier gateway block is replaced). None: no usable content."""
    if not block:
        return None
    clean = without_block(message)
    content = clean.get("content")
    if isinstance(content, str):
        return {**clean, "content": block + content}
    if isinstance(content, list):
        return {**clean, "content": [{"type": "text", "text": block}, *content]}
    return None


def insert_block(messages: list[Any], index: int, block: str) -> bool:
    """Put ``block`` into ``messages[index]`` in place. False when the message cannot take one."""
    message = messages[index]
    if not isinstance(message, Mapping):
        return False
    updated = with_block(message, block)
    if updated is None:
        return False
    messages[index] = updated
    return True


# --------------------------------------------------------------------------- body


def dump_body(data: Any) -> bytes:
    """Deterministic JSON bytes of a request body (the same input always gives the same bytes).

    A lone surrogate from an escape sequence in the client's JSON cannot be encoded as UTF-8: such a body is
    written with ``\\u`` escapes instead.
    """
    try:
        return json.dumps(data, ensure_ascii=False).encode("utf-8")
    except UnicodeEncodeError:
        return json.dumps(data, ensure_ascii=True).encode("ascii")


__all__ = [
    "BLOCK_HEAD",
    "BLOCK_TAIL",
    "Passage",
    "dump_body",
    "format_passage",
    "insert_block",
    "last_user_index",
    "render_block",
    "strip_block",
    "turn_key",
    "user_indices",
    "with_block",
    "without_block",
]
