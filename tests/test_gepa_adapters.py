"""The GEPA adapters against scripted models (eval/gepa/adapters.py). No network, no real model."""

from __future__ import annotations

import pytest

from eval.gepa import adapters, data, render, targets
from eval.gepa.lm import TransportError
from tests.gepa_support import ScriptedChat

SEED_INJECT = {"einleitung": render.SEED_EINLEITUNG, "passagenformat": render.SEED_PASSAGENFORMAT}


@pytest.fixture(scope="module")
def inject_items():
    return data.inject_datasets()["val"]


def test_inject_oracle_scores_one_and_wrong_answers_zero(inject_items):
    good = adapters.InjectBlockAdapter(ScriptedChat(items=inject_items), workers=3).evaluate(inject_items, dict(SEED_INJECT))
    assert good.scores == [1.0] * len(inject_items) and good.trajectories is None
    bad = adapters.InjectBlockAdapter(ScriptedChat(items=inject_items, correct=False)).evaluate(inject_items, dict(SEED_INJECT), True)
    assert bad.scores == [0.0] * len(inject_items) and len(bad.trajectories) == len(inject_items)


def test_the_model_sees_the_block_in_front_of_the_question(inject_items):
    chat = ScriptedChat(items=inject_items)
    adapters.InjectBlockAdapter(chat).evaluate(inject_items[:1], dict(SEED_INJECT))
    system, user = chat.seen[0]
    assert system["role"] == "system" and user["content"].startswith(render.SEED_EINLEITUNG + "\n⟨Quelle:")
    assert user["content"].endswith(inject_items[0].question)


def test_an_invalid_candidate_scores_zero_without_a_model_call_and_says_why(inject_items):
    chat = ScriptedChat(items=inject_items)
    adapter = adapters.InjectBlockAdapter(chat)
    bad = {"einleitung": "Hier ist Wissen:", "passagenformat": render.SEED_PASSAGENFORMAT}
    batch = adapter.evaluate(inject_items[:3], bad, True)
    assert batch.scores == [0.0] * 3 and chat.calls == 0
    dataset = adapter.make_reflective_dataset(bad, batch, ["einleitung"])
    assert "beginnen" in dataset["einleitung"][0]["Feedback"]


def test_reflective_dataset_names_the_lure_and_the_relevant_passage(inject_items):
    adapter = adapters.InjectBlockAdapter(ScriptedChat(items=inject_items, correct=False))
    batch = adapter.evaluate(inject_items, dict(SEED_INJECT), True)
    rows = adapter.make_reflective_dataset(SEED_INJECT, batch, ["einleitung", "passagenformat"])
    assert set(rows) == {"einleitung", "passagenformat"} and len(rows["einleitung"]) == len(inject_items)
    feedback = " ".join(r["Feedback"] for r in rows["einleitung"])
    assert "[wissen]" in feedback and "Passage" in feedback and "[ignorieren]" in feedback
    assert all("Nutzerturn" in next(iter(r["Inputs"])) for r in rows["einleitung"])


def test_transport_errors_pass_through_and_are_never_scored(inject_items):
    chat = ScriptedChat(items=inject_items, fail_with=TransportError("http_500"))
    with pytest.raises(TransportError):
        adapters.InjectBlockAdapter(chat, workers=2).evaluate(inject_items, dict(SEED_INJECT))
    cases = data.tool_cases("val")
    with pytest.raises(TransportError):
        adapters.ToolPromptAdapter(ScriptedChat(cases=cases, fail_with=TransportError("stream_aborted"))).evaluate(cases, {"system_prompt": "ok"})


def test_tool_oracle_passes_every_family_and_a_bad_model_fails_every_family():
    cases = data.tool_cases("val")
    good = adapters.ToolPromptAdapter(ScriptedChat(cases=cases), workers=2).evaluate(cases, {"system_prompt": "Nutze nur angebotene Werkzeuge."})
    assert good.scores == [1.0] * len(cases)
    bad = adapters.ToolPromptAdapter(ScriptedChat(cases=cases, correct=False)).evaluate(cases, {"system_prompt": "Nutze nur angebotene Werkzeuge."}, True)
    assert bad.scores == [0.0] * len(cases)
    reasons = " ".join(r["why"] for r in bad.trajectories)
    assert "claims action" in reasons or "invalid call" in reasons or "Antwort" in reasons


def test_the_system_prompt_is_the_first_message_and_the_tools_are_the_cases():
    cases = data.tool_cases("val")[:2]
    chat = ScriptedChat(cases=cases)
    adapters.ToolPromptAdapter(chat).evaluate(cases, {"system_prompt": "SYSTEM-TEXT"})
    assert chat.seen[0][0] == {"role": "system", "content": "SYSTEM-TEXT"} and chat.seen[0][1]["content"] == cases[0].prompt


def test_a_prompt_that_names_task_words_is_rejected_without_a_call():
    cases = data.tool_cases("val")
    chat = ScriptedChat(cases=cases)
    adapter = adapters.ToolPromptAdapter(chat)
    batch = adapter.evaluate(cases, {"system_prompt": "Wenn nach dem Wetter in Mainz gefragt wird, rufe get_weather auf."}, True)
    assert chat.calls == 0 and batch.scores == [0.0] * len(cases)
    assert "mainz" in adapter.make_reflective_dataset({"system_prompt": "x"}, batch, ["system_prompt"])["system_prompt"][0]["Feedback"]
    assert adapters.check_system_prompt("") and not adapters.check_system_prompt(targets.tools_eval.SYS_PROMPT)


def test_the_seed_prompt_is_the_one_of_the_tool_test():
    assert targets.build_target("toolprompt").seed["system_prompt"] == targets.tools_eval.SYS_PROMPT
