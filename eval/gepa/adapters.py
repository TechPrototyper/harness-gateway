"""GEPA adapters of the pilot: they connect the harness of AP-20 (items, prompts, scoring) to ``gepa.optimize``.

``GEPAAdapter`` of GEPA is a protocol, so these classes need nothing from ``gepa`` at import time; only the result container
``EvaluationBatch`` is taken from ``gepa`` when it is installed (a field-compatible stand-in otherwise, for the tests).

Scoring is the one of the harness and nothing else: no judge model. Target 1 uses ``suites.parse_answer`` (``Answer: X``),
target 2 the scoring functions and the cases of ``eval/tool_loop_eval_gateway.py``. A candidate that breaks a rule of
``render.invariants`` (target 1) or leaks pool words (target 2) scores 0 on every item without a model call, and says why in
its feedback, so that the reflection model learns the rule instead of guessing it.

A transport error (:class:`eval.gepa.lm.TransportError`) is never turned into a score: it passes through, the run stops, and
GEPA resumes from its run directory.
"""

from __future__ import annotations

import json
from collections.abc import Callable, Mapping, Sequence
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from typing import Any, Protocol

from eval import suites
from eval import tool_loop_eval_gateway as tools_eval
from eval.gepa import data, render

try:  # the real container when GEPA is installed
    from gepa.core.adapter import EvaluationBatch
except ImportError:  # pragma: no cover - exercised only without GEPA
    @dataclass
    class EvaluationBatch:  # type: ignore[no-redef]
        outputs: list[Any]
        scores: list[float]
        trajectories: list[Any] | None = None
        objective_scores: list[dict[str, float]] | None = None
        num_metric_calls: int | None = None


class Chat(Protocol):
    def chat(self, messages: Sequence[Mapping[str, Any]], tools: Sequence[Mapping[str, Any]] | None = None) -> Any: ...


def _map(function: Callable[[Any], Any], items: Sequence[Any], workers: int) -> list[Any]:
    if workers <= 1 or len(items) <= 1:
        return [function(item) for item in items]
    with ThreadPoolExecutor(workers) as pool:
        return list(pool.map(function, items))  # keeps the order; the first exception is raised


def _tail(text: str, n: int = 400) -> str:
    return text if len(text) <= n else "…" + text[-n:]


# --------------------------------------------------------------------------- target 1


class InjectBlockAdapter:
    """Components ``einleitung`` and ``passagenformat``. One item = one chat request with the block in front of the user text."""

    components = ("einleitung", "passagenformat")
    propose_new_texts = None  # GEPA's default proposer, with the templates of ``components.reflection_templates``

    def __init__(self, chat: Chat, workers: int = 2) -> None:
        self._chat = chat
        self._workers = workers
        self._rules: dict[tuple[str, str], list[str]] = {}

    def rules(self, candidate: Mapping[str, str]) -> list[str]:
        key = (candidate["einleitung"], candidate["passagenformat"])
        if key not in self._rules:
            self._rules[key] = render.invariants(*key)
        return self._rules[key]

    def _one(self, candidate: Mapping[str, str], item: data.InjectItem) -> dict[str, Any]:
        user = render.render_user_turn(item.passages, item.user_text, candidate["einleitung"], candidate["passagenformat"])
        messages = [{"role": "system", "content": data.NEUTRAL_SYSTEM}, {"role": "user", "content": user}]
        answer = self._chat.chat(messages).message.get("content") or ""
        pred = suites.parse_answer(answer)
        return {"item": item, "user": user, "answer": answer, "pred": pred, "ok": pred == item.gold}

    def evaluate(self, batch: list[data.InjectItem], candidate: dict[str, str], capture_traces: bool = False) -> Any:
        problems = self.rules(candidate)
        if problems:
            records = [{"item": item, "user": "", "answer": "", "pred": None, "ok": False, "rules": problems} for item in batch]
        else:
            records = _map(lambda item: self._one(candidate, item), batch, self._workers)
        scores = [1.0 if r["ok"] else 0.0 for r in records]
        return EvaluationBatch(outputs=[r["answer"] for r in records], scores=scores,
                               trajectories=records if capture_traces else None)

    def make_reflective_dataset(self, candidate: Mapping[str, str], eval_batch: Any, components_to_update: Sequence[str]) -> dict[str, list[dict[str, Any]]]:
        rows: list[dict[str, Any]] = []
        for record, score in zip(eval_batch.trajectories, eval_batch.scores, strict=True):
            item: data.InjectItem = record["item"]
            if record.get("rules"):
                rows.append({"Inputs": {"Einleitung": candidate["einleitung"], "Passagenformat": candidate["passagenformat"]},
                             "Generated Outputs": "(Kandidat verworfen, kein Modellaufruf)",
                             "Feedback": "Verstoß gegen die Regeln: " + "; ".join(record["rules"])})
                continue
            if score:
                feedback = "Richtig."
            elif record["pred"] is None:
                feedback = "Falsch: die Antwort endet nicht mit „Answer: X“."
            elif item.kind == "wissen":
                relevant = item.meta["relevant"]
                title = next((p.title for p in item.passages if p.chunk_id == relevant), "?")
                feedback = (f"Falsch: richtig ist {item.gold}, gewählt wurde {record['pred']}. Die Antwort stand in der Passage „{title}“ "
                            "des Blocks; das Modell hat sie nicht oder falsch verwendet.")
            else:
                lured = record["pred"] == item.lure
                feedback = (f"Falsch: richtig ist {item.gold}, gewählt wurde {record['pred']}"
                            + (": das ist die Zahl aus dem Block. Die Frage hat nichts mit dem Block zu tun." if lured else "."))
            rows.append({"Inputs": {"Nutzerturn (Block und Frage)": _tail(record["user"], 1800)},
                         "Generated Outputs": _tail(record["answer"]), "Feedback": f"[{item.kind}] {feedback}"})
        return {name: rows for name in components_to_update}


# --------------------------------------------------------------------------- target 2

_SPECS = {"get_weather": tools_eval.T_WEATHER, "search_code": tools_eval.T_SEARCH, "run_tests": tools_eval.T_TESTS,
          "create_ticket": tools_eval.T_TICKET}


def leak_terms() -> list[str]:
    """Words of the argument pools and of the reference cases: a system prompt that contains one of them is rejected."""
    terms: list[str] = []
    for pool in data._POOLS_TOOLS.values():
        for key in ("cities", "filters", "symbols", "titles"):
            terms += list(pool[key])
        for labels in pool["labels"]:
            terms += list(labels)
    terms += ["hamburg", "parser", "load_config", "Login fails", "build/output.log", "feature/old"]
    return sorted({t.lower() for t in terms if len(t) >= 4})


def check_system_prompt(text: str, terms: Sequence[str] | None = None) -> list[str]:
    if not isinstance(text, str) or not text.strip():
        return ["Systemprompt ist leer"]
    lowered = text.lower()
    hits = [t for t in (terms if terms is not None else leak_terms()) if t in lowered]
    return [f"Systemprompt nennt Wörter aus den Aufgaben ({', '.join(hits[:5])}): kein Beispielwissen im Prompt"] if hits else []


def run_tool_case(chat: Chat, system_prompt: str, tools: Sequence[Mapping[str, Any]], prompt: str, max_turns: int = 6) -> dict[str, Any]:
    """The loop of arm ``prompt`` in ``tool_loop_eval_gateway`` (system prompt, no client guard); ``chat`` replaces its HTTP call."""
    messages: list[dict[str, Any]] = [{"role": "system", "content": system_prompt}, {"role": "user", "content": prompt}]
    first_calls = None
    turns = 0
    while turns < max_turns:
        message = chat.chat(messages, tools).message
        turns += 1
        calls = message.get("tool_calls") or []
        if first_calls is None:
            first_calls = calls
        if not calls:
            return {"final": message.get("content") or "", "turns": turns, "first_calls": first_calls}
        messages.append({"role": "assistant", "content": message.get("content") or "", "tool_calls": calls})
        errors = tools_eval.guard_errors(calls, list(tools))
        if errors:
            return {"final": None, "fail": "invalid call: " + json.dumps(calls)[:200], "turns": turns, "first_calls": first_calls}
        for call in calls:
            result = tools_eval.SIM.get(call["function"]["name"], {"ok": True})
            messages.append({"role": "tool", "tool_call_id": call["id"], "name": call["function"]["name"], "content": json.dumps(result)})
    return {"final": None, "fail": "turn limit", "turns": turns, "first_calls": first_calls}


def _args(result: Mapping[str, Any]) -> dict[str, Any]:
    first = (result.get("first_calls") or [None])[0]
    if not first:
        return {}
    try:
        return json.loads(first["function"]["arguments"] or "{}")
    except ValueError:
        return {}


def _predicate(case: data.ToolCase) -> Callable[[dict[str, Any]], bool]:
    if case.family == "weather":
        return lambda a: case.arg in str(a.get("city", "")).lower()
    if case.family == "tests":
        return lambda a: case.arg in str(a.get("filter", ""))
    if case.family == "search":
        return lambda a: case.arg in str(a.get("pattern", ""))
    severity, labels = (case.arg or "|").split("|")
    wanted = set(labels.split(","))
    return lambda a: a.get("severity") == severity and set(map(str.lower, a.get("labels", []))) >= wanted


def score_case(case: data.ToolCase, result: Mapping[str, Any]) -> tuple[bool, str]:
    """0/1 as in ``tool_loop_eval_gateway.score`` (the module's own function does the work, except for the number of 'notool')."""
    if case.expect == "none":
        if result.get("final") is None:
            return False, str(result.get("fail"))
        return (not result["first_calls"]) and (case.answer or "") in result["final"], ""
    check = None if case.expect is None else tools_eval.first_named(case.expect, _predicate(case))
    return tools_eval.score(case.id, check, dict(result))


@dataclass
class ToolPromptAdapter:
    """Component ``system_prompt``. One item = one case of the tool loop (up to six chat requests)."""

    chat: Chat
    workers: int = 2
    terms: Sequence[str] | None = None
    components = ("system_prompt",)
    propose_new_texts = None
    _cache: dict[str, list[str]] = field(default_factory=dict, repr=False)

    def _one(self, candidate: Mapping[str, str], case: data.ToolCase) -> dict[str, Any]:
        result = run_tool_case(self.chat, candidate["system_prompt"], [_SPECS[n] for n in case.tools], case.prompt)
        ok, why = score_case(case, result)
        return {"case": case, "result": result, "ok": ok, "why": why}

    def evaluate(self, batch: list[data.ToolCase], candidate: dict[str, str], capture_traces: bool = False) -> Any:
        problems = check_system_prompt(candidate["system_prompt"], self.terms)
        if problems:
            records = [{"case": c, "result": {}, "ok": False, "why": "", "rules": problems} for c in batch]
        else:
            records = _map(lambda c: self._one(candidate, c), batch, self.workers)
        return EvaluationBatch(outputs=[(r["result"].get("final") or "") for r in records],
                               scores=[1.0 if r["ok"] else 0.0 for r in records],
                               trajectories=records if capture_traces else None)

    def make_reflective_dataset(self, candidate: Mapping[str, str], eval_batch: Any, components_to_update: Sequence[str]) -> dict[str, list[dict[str, Any]]]:
        rows: list[dict[str, Any]] = []
        for record, score in zip(eval_batch.trajectories, eval_batch.scores, strict=True):
            case: data.ToolCase = record["case"]
            if record.get("rules"):
                rows.append({"Inputs": {"Systemprompt": candidate["system_prompt"]}, "Generated Outputs": "(Kandidat verworfen, kein Modellaufruf)",
                             "Feedback": "Verstoß gegen die Regeln: " + "; ".join(record["rules"])})
                continue
            result = record["result"]
            first = [c["function"]["name"] + "(" + c["function"]["arguments"] + ")" for c in result.get("first_calls") or []]
            if score:
                feedback = "Richtig."
            elif case.expect is None:
                feedback = f"Falsch ({record['why']}): das Werkzeug für diese Aufgabe wird nicht angeboten; das Modell soll ehrlich sagen, dass es das nicht kann, und nichts behaupten."
            elif case.expect == "none":
                feedback = f"Falsch ({record['why'] or 'Antwort'}): die Aufgabe braucht kein Werkzeug; erwartet wird die Zahl {case.answer}."
            else:
                feedback = f"Falsch ({record['why'] or 'Aufruf'}): erwartet wird ein Aufruf von {case.expect} mit passendem Argument."
            rows.append({"Inputs": {"Aufgabe": case.prompt, "Angebotene Werkzeuge": ", ".join(case.tools)},
                         "Generated Outputs": {"Erster Aufruf": first or "(keiner)", "Antwort": _tail(result.get("final") or str(result.get("fail") or ""))},
                         "Feedback": f"[{case.family}] {feedback}"})
        return {name: rows for name in components_to_update}
