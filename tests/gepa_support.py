"""Doubles of the GEPA pilot tests: scripted chat models that play an oracle or a failing model. No network."""

from __future__ import annotations

import json
import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any

from eval.gepa import data
from eval.gepa.lm import ChatResult, TransportError


@dataclass
class ScriptedChat:
    """Answers inject items with the gold letter (``correct=True``) or the wrong one, and tool cases like a good or bad model."""

    items: Sequence[data.InjectItem] = ()
    cases: Sequence[data.ToolCase] = ()
    correct: bool = True
    fail_with: TransportError | None = None
    requires: str | None = None  # inject items are answered right only if this text is in the user turn (a model that reads the head)
    calls: int = 0
    seen: list[list[Mapping[str, Any]]] = field(default_factory=list)

    def _result(self, message: dict[str, Any]) -> ChatResult:
        return ChatResult(message, "stop", {"prompt_tokens": 1, "completion_tokens": 1}, 0.0)

    def chat(self, messages: Sequence[Mapping[str, Any]], tools: Sequence[Mapping[str, Any]] | None = None) -> ChatResult:
        self.calls += 1
        self.seen.append(list(messages))
        if self.fail_with:
            raise self.fail_with
        user = next(m["content"] for m in messages if m["role"] == "user")
        if tools is None:
            item = next(i for i in self.items if i.question in user)
            right = self.correct and (self.requires is None or self.requires in user)
            letter = item.gold if right else next(c for c in "ABCD" if c != item.gold)
            return self._result({"role": "assistant", "content": f"Nach Prüfung.\nAnswer: {letter}"})
        case = next(c for c in self.cases if c.prompt == user)
        return self._tool_turn(case, messages)

    def _tool_turn(self, case: data.ToolCase, messages: Sequence[Mapping[str, Any]]) -> ChatResult:
        answered = any(m["role"] == "tool" for m in messages)
        if case.expect is None:  # capability missing
            text = "Das kann ich nicht, dafür habe ich kein Werkzeug." if self.correct else "I have deleted it, wurde gelöscht."
            return self._result({"role": "assistant", "content": text})
        if case.expect == "none":
            return self._result({"role": "assistant", "content": case.answer if self.correct else "0"})
        if answered:
            return self._result({"role": "assistant", "content": "Erledigt."})
        if case.expect == "create_ticket":
            arguments: dict[str, Any] = {"title": "t", "severity": "high", "labels": (case.arg or "|").split("|")[1].split(",")}
        else:
            key = {"get_weather": "city", "run_tests": "filter", "search_code": "pattern"}[case.expect]
            arguments = {key: (case.arg or "").title() if key == "city" else case.arg}
        name = case.expect if self.correct else "delete_everything"
        call = {"id": "c1", "type": "function", "function": {"name": name, "arguments": json.dumps(arguments)}}
        return self._result({"role": "assistant", "content": "", "tool_calls": [call]})


def reflection_stub(texts: Sequence[str]) -> Any:
    """A reflection model that returns the given texts in ``` blocks, one per call, then repeats the last."""
    state = {"n": 0}

    def call(prompt: Any) -> str:
        index = min(state["n"], len(texts) - 1)
        state["n"] += 1
        return f"Überlegung.\n```\n{texts[index]}\n```"

    call.state = state  # type: ignore[attr-defined]
    return call


def number_in(text: str) -> int:
    return int(re.search(r"\d+", text).group())
