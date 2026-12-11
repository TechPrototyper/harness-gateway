"""Working protocol block (AP-10, DESIGN.md (b) step 6): a fixed text at the system message, separate from knowledge.

The evaluation of 10.12. (DESIGN.md 1.3) suggests that the protocol, not the passages, explains the IFEval gain of
the old injection proxy. So the protocol is its own stage with its own switch (``protocol`` in the opt-out
protocol) and is measured on its own (arm P of T4).

Rules this module keeps:

* **Textually stable.** The block depends only on the model policy and the system message of the request. It is
  appended after the system text with a fixed separator (``\\n\\n``), never changes within a conversation and
  never contains anything that varies from request to request (no date, no id, no retrieval result). So it does
  not cost the engine's prefix cache anything: the system message is the start of the prefix and stays the same
  at every turn and every tool-loop step.
* **Per model policy.** ``ModelRules`` maps the requested model name to a protocol text (or none) and to the
  switch for general knowledge (DESIGN.md (c): "Allgemeinwissen ist für GPU-B standardmäßig aus"). Built-in
  rules cover the models the router knows; an optional YAML file (``GATEWAY_PROTOCOL_FILE``) overrides them.
* **At the system message.** String content gets the block appended; a list of parts gets one extra text part at
  the end; without a system message at position 0 a new system message is put there (never later: the Qwen
  template refuses a system message in a later position).
* **Once.** A system message that already carries the block (a second gateway, a client that sends it itself) is
  left alone.
* **Not on escalation and not under bypass.** The caller decides; ``apply`` also refuses a model that has no
  protocol text.

The default text is the working protocol of the old injection proxy (``web_inject_proxy.py``, the text of arms B
and D of the evaluation) with one change: the line about reference passages points to the knowledge block in the
user turn, because the passages are no longer part of the system message.
"""

from __future__ import annotations

import fnmatch
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Final

import yaml

from gateway.stages.route.rules import DEFAULT_ROLES

PROTOCOL_V1: Final = """Working protocol (applies to every task):
- Read the whole request first; satisfy every explicit constraint (format, length, language, fields).
- Tools: call a tool only when it is needed; pass arguments exactly matching the schema (types, required
  fields, no invented fields). After a tool result, use it; do not repeat an identical call.
- Structured output: when JSON is requested, output valid JSON only, with exactly the requested keys.
- Code: implement the full specification, handle edge cases it states, keep the requested output format.
- Facts: use the reference knowledge block at the start of the user message (it begins with
  "[Referenzwissen") when it is relevant; ignore it when it is not.
  Never invent citations, statute numbers or case references.
- If information is missing, state the assumption briefly instead of guessing silently."""

DEFAULT_TEXT_ID: Final = "v1"
BUILTIN_TEXTS: Final[Mapping[str, str]] = {DEFAULT_TEXT_ID: PROTOCOL_V1}
SEPARATOR: Final = "\n\n"
_OFF: Final = "off"


class ProtocolConfigError(ValueError):
    """The model policy file is unusable. The message is meant for the operator."""


@dataclass(frozen=True, slots=True)
class ModelPolicy:
    #: Id of the protocol text, or None for no protocol block on this model.
    protocol: str | None = DEFAULT_TEXT_ID
    #: May passages of general-knowledge sources (``GATEWAY_INJECT_GENERAL_SOURCES``) be injected?
    general_knowledge: bool = True


def _incumbent_flash_next() -> tuple[str, ...]:
    """Names that reach GPU-B today: the model itself and the roles whose incumbent it is."""
    return ("gpu-b*", *sorted(r.name for r in DEFAULT_ROLES if r.incumbent == "gpu-b"))


class ModelRules:
    """Model name (fnmatch pattern) to ``ModelPolicy``. The first matching rule wins; ``default`` applies otherwise."""

    def __init__(
        self,
        *,
        default: ModelPolicy | None = None,
        rules: Sequence[tuple[str, ModelPolicy]] | None = None,
        texts: Mapping[str, str] | None = None,
    ) -> None:
        self.default = default or ModelPolicy()
        if rules is None:
            # GPU-B showed no gain from general-knowledge injection (DESIGN.md 1.3, point 1)
            rules = [(pattern, ModelPolicy(general_knowledge=False)) for pattern in _incumbent_flash_next()]
        self.rules: tuple[tuple[str, ModelPolicy], ...] = tuple(rules)
        self.texts: dict[str, str] = {**BUILTIN_TEXTS, **(texts or {})}
        for name, policy in [("default", self.default), *self.rules]:
            if policy.protocol is not None and policy.protocol not in self.texts:
                raise ProtocolConfigError(f"{name}: unknown protocol text '{policy.protocol}'")

    def for_model(self, model: str | None) -> ModelPolicy:
        name = (model or "").lower()
        for pattern, policy in self.rules:
            if fnmatch.fnmatchcase(name, pattern.lower()):
                return policy
        return self.default

    def text_for(self, model: str | None) -> str | None:
        protocol = self.for_model(model).protocol
        return self.texts[protocol] if protocol is not None else None

    # ----- file -----

    @classmethod
    def from_file(cls, path: str | Path) -> ModelRules:
        """Format::

            version: 1
            texts: {strict: "Working protocol ..."}      # optional extra texts
            default: {protocol: v1, general_knowledge: true}
            models:                                        # first match wins; patterns are fnmatch, case-insensitive
              "gpu-b*": {general_knowledge: false}
              "raw-*": {protocol: off}

        Rules that name only some fields inherit the others from ``default``. Unknown keys are errors.
        """
        try:
            raw = yaml.safe_load(Path(path).read_text(encoding="utf-8"))
        except (OSError, yaml.YAMLError) as exc:
            raise ProtocolConfigError(f"{path}: cannot read ({type(exc).__name__})") from exc
        return cls.from_mapping(raw, origin=str(path))

    @classmethod
    def from_mapping(cls, raw: Any, *, origin: str = "protocol file") -> ModelRules:
        if not isinstance(raw, dict):
            raise ProtocolConfigError(f"{origin}: the top level must be a mapping")
        unknown = set(raw) - {"version", "texts", "default", "models"}
        if unknown:
            raise ProtocolConfigError(f"{origin}: unknown keys: {', '.join(sorted(map(str, unknown)))}")
        if raw.get("version") != 1:
            raise ProtocolConfigError(f"{origin}: version must be 1")
        texts = raw.get("texts") or {}
        if not isinstance(texts, dict) or not all(isinstance(k, str) and isinstance(v, str) and v.strip() for k, v in texts.items()):
            raise ProtocolConfigError(f"{origin}: texts must map ids to non-empty strings")
        default = _policy(raw.get("default") or {}, ModelPolicy(), f"{origin}: default")
        models = raw.get("models") or {}
        if not isinstance(models, dict):
            raise ProtocolConfigError(f"{origin}: models must be a mapping of patterns to policies")
        rules = [(str(pattern), _policy(value or {}, default, f"{origin}: models.{pattern}")) for pattern, value in models.items()]
        return cls(default=default, rules=rules, texts=texts)


def _policy(raw: Any, base: ModelPolicy, where: str) -> ModelPolicy:
    if not isinstance(raw, dict):
        raise ProtocolConfigError(f"{where}: must be a mapping")
    unknown = set(raw) - {"protocol", "general_knowledge"}
    if unknown:
        raise ProtocolConfigError(f"{where}: unknown keys: {', '.join(sorted(map(str, unknown)))}")
    protocol = base.protocol
    if "protocol" in raw:
        value = raw["protocol"]
        if value is False or value == _OFF:
            protocol = None
        elif isinstance(value, str) and value:
            protocol = value
        else:
            raise ProtocolConfigError(f"{where}: protocol must be a text id or 'off'")
    general = base.general_knowledge
    if "general_knowledge" in raw:
        if not isinstance(raw["general_knowledge"], bool):
            raise ProtocolConfigError(f"{where}: general_knowledge must be true or false")
        general = raw["general_knowledge"]
    return ModelPolicy(protocol, general)


# --------------------------------------------------------------------------- applying the block


def _marker(text: str) -> str:
    return text.splitlines()[0]


def has_protocol(system_message: Mapping[str, Any], text: str) -> bool:
    marker = _marker(text)
    content = system_message.get("content")
    if isinstance(content, str):
        return marker in content
    if isinstance(content, list):
        return any(isinstance(p, Mapping) and isinstance(p.get("text"), str) and marker in p["text"] for p in content)
    return False


def add_protocol(messages: list[Any], text: str) -> bool:
    """Put the protocol at the system message (position 0) of ``messages`` in place. False: it was already there."""
    first = messages[0] if messages else None
    if isinstance(first, Mapping) and first.get("role") == "system":
        if has_protocol(first, text):
            return False
        content = first.get("content")
        if isinstance(content, str):
            messages[0] = {**first, "content": content + SEPARATOR + text}
        elif isinstance(content, list):
            messages[0] = {**first, "content": [*content, {"type": "text", "text": SEPARATOR + text}]}
        else:  # no content at all
            messages[0] = {**first, "content": text}
        return True
    messages.insert(0, {"role": "system", "content": text})
    return True


class ProtocolStage:
    """Decides per request and model whether the block is added, and adds it to a parsed body."""

    def __init__(self, rules: ModelRules | None = None) -> None:
        self.rules = rules or ModelRules()

    def apply(self, data: dict[str, Any]) -> bool:
        """Add the protocol to the parsed body in place. True when the body changed."""
        messages = data.get("messages")
        if not isinstance(messages, list):
            return False
        model = data.get("model")
        text = self.rules.text_for(model if isinstance(model, str) else None)
        if text is None:
            return False
        return add_protocol(messages, text)

    def general_knowledge(self, model: str | None) -> bool:
        return self.rules.for_model(model).general_knowledge


__all__ = [
    "DEFAULT_TEXT_ID",
    "ModelPolicy",
    "ModelRules",
    "PROTOCOL_V1",
    "ProtocolConfigError",
    "ProtocolStage",
    "add_protocol",
    "has_protocol",
]
