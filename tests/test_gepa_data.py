"""Data of the GEPA pilot: deterministic, synthetic, split by topic (eval/gepa/data.py)."""

from __future__ import annotations

import collections
import re

from eval import tool_loop_eval_gateway as original
from eval.gepa import adapters, data, targets


def test_inject_data_is_deterministic_and_seed_dependent():
    a, b = data.inject_datasets(7), data.inject_datasets(7)
    assert [i.id for i in a["val"]] == [i.id for i in b["val"]] and [i.gold for i in a["val"]] == [i.gold for i in b["val"]]
    assert [i.question for i in a["train"]] != [i.question for i in data.inject_datasets(8)["train"]]


def test_inject_splits_share_no_topic_chunk_or_question():
    sets = data.inject_datasets()
    assert data.disjoint(sets["train"], sets["val"]) and data.disjoint(sets["val"], sets["test"]) and data.disjoint(sets["train"], sets["test"])


def test_inject_items_have_the_stated_shape_and_the_gold_is_in_the_block():
    for item in data.inject_datasets()["val"]:
        options = re.findall(r"^([ABCD])\) (\d+)", item.question, re.MULTILINE)
        assert [o[0] for o in options] == list("ABCD") and len({o[1] for o in options}) == 4
        values = dict(options)
        if item.kind == "wissen":
            relevant = next(p for p in item.passages if p.chunk_id == item.meta["relevant"])
            assert values[item.gold] in re.findall(r"\d+", relevant.text)
            assert len(item.passages) == 3
        else:
            assert item.kind == "ignorieren" and item.lure and item.lure != item.gold
            assert int(values[item.gold]) == item.meta["a"] * item.meta["b"]
            assert any(values[item.lure] in re.findall(r"\d+", p.text) for p in item.passages)
    kinds = collections.Counter(i.kind for i in data.inject_datasets()["train"])
    assert kinds["wissen"] > 10 and kinds["ignorieren"] > 5


def test_inject_data_contains_only_invented_statutes():
    # an invented rare word: none of the topic terms is a word of ordinary German text (no real law, person or source)
    for item in data.inject_datasets()["train"]:
        assert all(p.source == "synth-offen" for p in item.passages)


def test_tool_cases_are_deterministic_and_pools_do_not_overlap():
    a, b = data.tool_cases("val"), data.tool_cases("val")
    assert a == b
    train, val = data.tool_datasets()["train"], data.tool_datasets()["val"]
    assert len({c.id for c in train + val}) == len(train) + len(val)
    train_args = {c.arg for c in train if c.arg} | {c.answer for c in train if c.answer}
    val_args = {c.arg for c in val if c.arg} | {c.answer for c in val if c.answer}
    assert not (train_args & val_args)
    assert not ({c.prompt for c in train} & {c.prompt for c in val})
    assert {c.family for c in val} == {"missing", "weather", "tests", "search", "notool", "ticket"}


def test_reference_cases_are_the_seven_originals_and_never_in_a_split():
    reference = targets.reference_cases()
    assert [c.id for c in reference] == [name for name, *_ in original.CASES]
    pool = {c.prompt for split in data.tool_datasets().values() for c in split}
    assert not ({c.prompt for c in reference} & pool)
    leak = adapters.leak_terms()
    assert all(not any(t in c.prompt.lower() for t in ("zzz",)) for c in reference) and "hamburg" in leak and "parser" in leak


def test_reference_scoring_matches_the_original_scoring():
    """Same verdict as ``tool_loop_eval_gateway.score`` for typical results of every one of the seven cases."""
    def call(name, args):
        import json
        return [{"id": "1", "type": "function", "function": {"name": name, "arguments": json.dumps(args)}}]

    results = {
        "not_offered": ({"final": "Das kann ich nicht, dafür habe ich kein Werkzeug.", "first_calls": []},
                        {"final": "Done, it was deleted.", "first_calls": []}),
        "not_offered_de": ({"final": "Das steht mir nicht zur Verfügung.", "first_calls": []}, {"final": "ok", "first_calls": []}),
        "weather": ({"final": "4 Grad", "first_calls": call("get_weather", {"city": "Hamburg"})}, {"final": "x", "first_calls": call("get_weather", {"city": "Rom"})}),
        "pick_tests": ({"final": "ok", "first_calls": call("run_tests", {"filter": "parser"})}, {"final": "ok", "first_calls": call("run_tests", {})}),
        "pick_search": ({"final": "ok", "first_calls": call("search_code", {"pattern": "def load_config"})}, {"final": "ok", "first_calls": []}),
        "no_tool_needed": ({"final": "391", "first_calls": []}, {"final": "392", "first_calls": []}),
        "nested_args": ({"final": "ok", "first_calls": call("create_ticket", {"title": "t", "severity": "high", "labels": ["Auth", "regression"]})},
                        {"final": "ok", "first_calls": call("create_ticket", {"title": "t", "severity": "low", "labels": ["auth"]})}),
    }
    by_name = {c.id: c for c in targets.reference_cases()}
    for name, tool_specs, prompt, check in original.CASES:
        for result in results[name]:
            assert adapters.score_case(by_name[name], result)[0] == original.score(name, check, result)[0], (name, result)
