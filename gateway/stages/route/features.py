"""Structural features of a chat request (DESIGN.md (e), stage 3, version v0: no model, under 1 ms).

Only numbers, flags and short enum values leave this module, never a piece of the text. The
router log carries these features, and the log must stay free of content. The estimate of the
prompt size is deliberately generous (three characters per token): where it matters, a hard rule
for long prompts, being too early is safe and being too late is not.

``extract_features`` never raises. A body that cannot be read yields ``Features(parsed=False)``
and the router abstains.
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass
from typing import Any, Final

#: Characters per token for the size estimate (real tokenisers give 3.3 to 4 on mixed text).
CHARS_PER_TOKEN: Final = 3
#: Flat estimate per image part. Image data is never counted as text.
IMAGE_TOKENS: Final = 2_048

_VIDEO_TYPES: Final = frozenset({"video", "video_url", "input_video"})
_IMAGE_TYPES: Final = frozenset({"image", "image_url", "input_image"})
_TEXT_TYPES: Final = frozenset({"text", "input_text"})
_EFFORTS: Final = frozenset({"none", "minimal", "low", "medium", "high", "xhigh"})
_FORMATS: Final = frozenset({"text", "json_object", "json_schema"})

_FENCE = re.compile(r"```.*?(?:```|\Z)", re.S)
_WORD = re.compile(r"[a-zäöüß]+")
_DE_WORDS: Final = frozenset(
    "der die das und nicht ist ein eine mit für auf den dem des zu im von sich auch bitte wie wird sind ich sie wir".split()
)
_EN_WORDS: Final = frozenset(
    "the and is of to a in for with that this you are it on be as can please how what will not".split()
)


@dataclass(frozen=True)
class Features:
    parsed: bool = True
    #: the ``model`` the client named (a role, ``auto`` or a model name); None if absent or not a string
    model: str | None = None
    stream: bool = False
    tokens_est: int = 0
    chars: int = 0
    turns: int = 0
    user_turns: int = 0
    tools: int = 0
    response_format: str | None = None
    images: int = 0
    videos: int = 0
    #: share of the text that sits in fenced code blocks, 0..1
    code_share: float = 0.0
    #: ``de``, ``en`` or ``unknown`` (from the last user turn)
    language: str = "unknown"
    #: ``reasoning_effort`` if the client sent one of the known levels
    effort: str | None = None

    def log_view(self) -> dict[str, Any]:
        """Content-free summary for the ``route_decision`` log line."""
        return {
            "parsed": self.parsed,
            "tokens_est": self.tokens_est,
            "turns": self.turns,
            "tools": self.tools,
            "response_format": self.response_format,
            "images": self.images,
            "videos": self.videos,
            "code_share": round(self.code_share, 2),
            "language": self.language,
            "effort": self.effort,
            "stream": self.stream,
        }


def _content_parts(content: Any) -> list[Any]:
    if isinstance(content, list):
        return content
    if content is None:
        return []
    return [content]


def _part_type(part: Any) -> str | None:
    if isinstance(part, dict):
        kind = part.get("type")
        return kind if isinstance(kind, str) else None
    return None


def _text_of(part: Any) -> str:
    """The text a content part carries; media parts and data URLs carry none."""
    if isinstance(part, str):
        return part
    if isinstance(part, dict):
        kind = _part_type(part)
        if kind is None or kind in _TEXT_TYPES:
            text = part.get("text")
            return text if isinstance(text, str) else ""
    return ""


def _language(text: str) -> str:
    words = _WORD.findall(text[:2_000].lower())
    de = sum(1 for w in words if w in _DE_WORDS) + sum(1 for ch in text[:2_000] if ch in "äöüßÄÖÜ")
    en = sum(1 for w in words if w in _EN_WORDS)
    if de == en:
        return "unknown"
    return "de" if de > en else "en"


def parse_features(data: Any) -> Features:
    if not isinstance(data, dict):
        return Features(parsed=False)
    model = data.get("model")
    messages = data.get("messages")
    chars = 0
    code_chars = 0
    images = 0
    videos = 0
    last_user_text = ""
    turns = 0
    user_turns = 0
    for message in messages if isinstance(messages, list) else ():
        if not isinstance(message, dict):
            continue
        turns += 1
        role = message.get("role")
        text_parts: list[str] = []
        for part in _content_parts(message.get("content")):
            kind = _part_type(part)
            if kind in _VIDEO_TYPES:
                videos += 1
            elif kind in _IMAGE_TYPES:
                images += 1
            else:
                text = _text_of(part)
                if text:
                    text_parts.append(text)
        calls = message.get("tool_calls")
        for call in calls if isinstance(calls, list) else ():
            function = call.get("function") if isinstance(call, dict) else None
            arguments = function.get("arguments") if isinstance(function, dict) else None
            if isinstance(arguments, str):
                text_parts.append(arguments)
        text = "".join(text_parts)
        chars += len(text)
        if "```" in text:
            code_chars += sum(len(block) for block in _FENCE.findall(text))
        if role == "user":
            user_turns += 1
            last_user_text = text
    tools = data.get("tools")
    tool_count = len(tools) if isinstance(tools, list) else 0
    if tool_count:
        try:
            chars += len(json.dumps(tools, separators=(",", ":")))
        except (TypeError, ValueError):
            pass
    fmt = data.get("response_format")
    fmt_type = fmt.get("type") if isinstance(fmt, dict) else None
    effort = data.get("reasoning_effort")
    return Features(
        parsed=True,
        model=model if isinstance(model, str) else None,
        stream=data.get("stream") is True,
        tokens_est=-(-chars // CHARS_PER_TOKEN) + images * IMAGE_TOKENS,
        chars=chars,
        turns=turns,
        user_turns=user_turns,
        tools=tool_count,
        response_format=fmt_type if fmt_type in _FORMATS else None,
        images=images,
        videos=videos,
        code_share=(min(1.0, code_chars / chars) if chars else 0.0),
        language=_language(last_user_text) if last_user_text else "unknown",
        effort=effort if isinstance(effort, str) and effort in _EFFORTS else None,
    )


def extract_features(body: bytes) -> Features:
    """Features of a chat request body. Never raises."""
    try:
        return parse_features(json.loads(body))
    except (ValueError, RecursionError, UnicodeDecodeError):
        return Features(parsed=False)
