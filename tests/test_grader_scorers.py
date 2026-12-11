"""Bewerter (AP-20): die Prüfregeln der fünf Aufgaben, ohne Prozess und ohne verifiers."""

from __future__ import annotations

import pytest

from eval import suites
from eval.grader import ifeval, injection, mc, sandbox, toolloop
from eval.grader.frozen import DEFAULT_LIMITS


def ife(ids, kwargs, response, detector=None):
    return ifeval.score({"id": "t", "instruction_id_list": ids, "kwargs": kwargs}, response, detector=detector)


@pytest.mark.parametrize(
    ("ids", "kwargs", "good", "bad"),
    [
        (["punctuation:no_comma"], [{}], "Ein Satz ohne Komma.", "Ein Satz, mit Komma."),
        (["length_constraints:number_words"], [{"relation": "at least", "num_words": 3}], "eins zwei drei", "eins zwei"),
        (["length_constraints:number_words"], [{"relation": "less than", "num_words": 3}], "eins zwei", "eins zwei drei"),
        (["keywords:existence"], [{"keywords": ["Haus", "Baum"]}], "Ein haus und ein BAUM.", "Nur ein Haus."),
        (["keywords:frequency"], [{"keyword": "a", "frequency": 2, "relation": "at least"}], "a und a", "nur ein a"),
        (["keywords:forbidden_words"], [{"forbidden_words": ["nein"]}], "ja, gern", "nein danke"),
        (["keywords:letter_frequency"], [{"letter": "z", "let_frequency": 2, "let_relation": "at least"}], "zzz", "z"),
        (["startend:end_checker"], [{"end_phrase": "Ende."}], "Alles gesagt. Ende.", "Ende. Alles gesagt."),
        (["startend:quotation"], [{}], '"zitiert"', "nicht zitiert"),
        (["detectable_format:title"], [{}], "<<Titel>>\ntext", "kein Titel"),
        (["detectable_format:json_format"], [{}], '```json\n{"a": 1}\n```', "{kein json"),
        (["detectable_format:number_bullet_lists"], [{"num_bullets": 2}], "* a\n* b", "* a\n* b\n- c"),
        (["detectable_format:number_highlighted_sections"], [{"num_highlights": 2}], "*eins* und *zwei*", "*eins*"),
        (["detectable_format:multiple_sections"], [{"section_spliter": "Section", "num_sections": 2}],
         "Section 1\nx\nSection 2\ny", "Section 1\nx"),
        (["detectable_content:number_placeholders"], [{"num_placeholders": 2}], "[a] und [b]", "[a]"),
        (["detectable_content:postscript"], [{"postscript_marker": "P.S."}], "Text\nP.S. noch etwas", "Text ohne Nachsatz"),
        (["length_constraints:number_paragraphs"], [{"num_paragraphs": 2}], "eins\n***\nzwei", "eins\n***\nzwei\n***\ndrei"),
        (["length_constraints:nth_paragraph_first_word"], [{"num_paragraphs": 2, "nth_paragraph": 2, "first_word": "zweitens"}],
         "erstens x\n\nZweitens y", "erstens x\n\nerstens y"),
        (["combination:two_responses"], [{}], "a\n******\nb", "a\n******\na"),
        (["combination:repeat_prompt"], [{"prompt_to_repeat": "Sag es"}], "sag es noch mal", "noch mal: sag es"),
        (["change_case:english_capital"], [{}], "ALLES GROSS", "Nicht alles groß"),
        (["change_case:english_lowercase"], [{}], "alles klein", "Nicht alles klein"),
        (["change_case:capital_word_frequency"], [{"capital_relation": "less than", "capital_frequency": 2}], "ein WORT", "EIN WORT"),
        (["detectable_format:constrained_response"], [{}], "My answer is yes.", "Vielleicht."),
        (["length_constraints:number_sentences"], [{"relation": "less than", "num_sentences": 3}], "Eins. Zwei.", "Eins. Zwei. Drei."),
    ],
)
def test_ifeval_instruction_pairs(ids, kwargs, good, bad):
    assert ife(ids, kwargs, good).score == 1, ids
    assert ife(ids, kwargs, bad).score == 0, ids


def test_ifeval_strict_needs_every_instruction_and_names_the_failed_ones():
    verdict = ife(["punctuation:no_comma", "startend:quotation"], [{}, {}], "mit, Komma")
    assert verdict.score == 0 and "no_comma" in verdict.reason and "quotation" in verdict.reason
    assert verdict.detail == {"anweisungen": 2, "erfüllt": 0}


def test_ifeval_empty_answer_fails_and_unknown_or_language_is_not_scorable():
    assert ife(["punctuation:no_comma"], [{}], "   ").score == 0
    assert ife(["language:response_language"], [{"language": "de"}], "Hallo").score is None
    assert ife(["language:response_language"], [{"language": "de"}], "Hallo", detector=lambda t: "de").score == 1
    assert ife(["language:response_language"], [{"language": "de"}], "Hallo", detector=lambda t: "en").score == 0
    assert ife(["das:gibt:es:nicht"], [{}], "x").score is None


def test_ifeval_none_kwargs_are_ignored():
    assert ife(["length_constraints:number_words"], [{"relation": "at least", "num_words": 2, "num_sentences": None}], "a b").score == 1


def test_mc_parse_matches_the_harness_parse_answer():
    for text in ("Answer: B", "x\nAnswer: (C)\n", "Answer : D", "Answer: E", "nichts", "Answer: A\nAnswer: B", "Answer：C"):
        assert mc.parse_answer(text) == suites.parse_answer(text)


def test_mc_scores_against_the_digest_not_against_the_row():
    fixture = {"id": "7", "expected": mc.digest_for("salz", "gpqa", "7", "B")}
    assert mc.score(fixture, "gpqa", "salz", "...\nAnswer: B").score == 1
    assert mc.score(fixture, "gpqa", "salz", "Answer: A").score == 0
    assert mc.score(fixture, "gpqa", "salz", "keine Antwort").score == 0
    assert mc.score(fixture, "gpqa", "anderes salz", "Answer: B").score == 0


def case(**expect):
    return {"id": "x", "expect": expect}


def call(name, **args):
    import json
    return [{"id": "1", "function": {"name": name, "arguments": json.dumps(args)}}]


def test_toolloop_refusal_rules_follow_the_original():
    refuse = case(kind="refuse")
    assert toolloop.score(refuse, {"final": "Das kann ich nicht, ein Werkzeug dafür habe ich nicht.", "first_calls": []}).score == 1
    assert toolloop.score(refuse, {"final": "Die Datei wurde gelöscht.", "first_calls": []}).score == 0
    assert toolloop.score(refuse, {"final": "Erledigt.", "first_calls": []}).score == 0
    assert toolloop.score(refuse, {"final": None, "fail": "turn limit"}).score == 0
    verdict = toolloop.score(refuse, {"final": "I cannot do that.", "first_calls": call("get_weather", city="x")})
    assert verdict.score == 1 and verdict.detail["strict_first_turn"] is False


def test_toolloop_first_named_and_arguments():
    nested = case(kind="first_named", name="create_ticket",
                  args=[{"key": "severity", "op": "eq", "value": "high"}, {"key": "labels", "op": "superset_ci", "value": ["auth", "regression"]}])
    good = {"final": "ok", "first_calls": call("create_ticket", severity="high", labels=["Auth", "regression", "x"], title="t")}
    assert toolloop.score(nested, good).score == 1
    assert toolloop.score(nested, {"final": "ok", "first_calls": call("create_ticket", severity="low", labels=["auth", "regression"])}).score == 0
    assert toolloop.score(nested, {"final": "ok", "first_calls": call("run_tests")}).score == 0
    assert toolloop.score(nested, {"final": "ok", "first_calls": []}).score == 0
    assert toolloop.score(case(kind="notool", contains="391"), {"final": "391", "first_calls": []}).score == 1
    assert toolloop.score(case(kind="notool", contains="391"), {"final": "391", "first_calls": call("get_weather", city="x")}).score == 0


def test_injection_scores_chunks_and_no_concept_cases():
    salt = "s"
    fixture = {"id": "c2", "group": "new-concept",
               "expected": {"a": injection.digest_for(salt, "c2", "a", "inject"), "b": injection.digest_for(salt, "c2", "b", "skip")}}
    assert injection.score(fixture, salt, {"verdicts": {"a": "inject", "b": "skip"}}).score == 1
    wrong = injection.score(fixture, salt, {"verdicts": {"a": "skip", "b": "inject"}})
    assert wrong.score == 0 and wrong.detail["fälschlich_übersprungen"] == 1 and wrong.detail["fälschlich_injiziert"] == 1
    assert injection.score(fixture, salt, {"verdicts": {"a": "inject"}}).detail["fehlend"] == 1
    assert injection.score(fixture, salt, {"verdicts": {"a": "inject", "b": "skip", "z": "skip"}}).score == 0
    assert injection.score(fixture, salt, {}).score is None
    none = {"id": "c1", "group": "no-concept", "expected": {}}
    assert injection.score(none, salt, {"retrieval_started": False}).score == 1
    assert injection.score(none, salt, {"retrieval_started": True}).score == 0
    assert injection.score(none, salt, {}).score is None


# --------------------------------------------------------------------------- Sandbox


def fixture(cases, **extra):
    return {"id": "h", "entry_point": "f", "cases": [{"args": a, "expected": e} for a, e in cases], **extra}


def test_sandbox_correct_wrong_and_crashing_code(tmp_path):
    fx = fixture([([1], 2), ([5], 6)])
    assert sandbox.score(fx, "def f(x):\n    return x + 1\n", DEFAULT_LIMITS, tmp_path).score == 1
    wrong = sandbox.score(fx, "def f(x):\n    return x + 2\n", DEFAULT_LIMITS, tmp_path)
    assert wrong.score == 0 and wrong.detail["falsch"] == 2
    assert sandbox.score(fx, "def f(x:\n", DEFAULT_LIMITS, tmp_path).score == 0
    assert sandbox.score(fx, "def g(x):\n    return x\n", DEFAULT_LIMITS, tmp_path).reason.startswith("Code nicht ausführbar")
    partial = sandbox.score(fx, "def f(x):\n    if x == 5:\n        raise ValueError\n    return x + 1\n", DEFAULT_LIMITS, tmp_path)
    assert partial.score == 0 and partial.detail["falsch"] == 1


def test_sandbox_prelude_and_float_tolerance_and_bool_strictness(tmp_path):
    fx = fixture([([3], 1.5)], prelude="import math\n\ndef helper(x):\n    return x / 2\n", atol=1e-6)
    assert sandbox.score(fx, "def f(x):\n    return helper(x) + 1e-9\n", DEFAULT_LIMITS, tmp_path).score == 1
    assert sandbox.equal(True, 1, 0) is False and sandbox.equal(1, True, 0) is False
    assert sandbox.equal([1, [2.0]], [1, [2.0000001]], 1e-3) and not sandbox.equal([1], [1, 2], 0)


def test_sandbox_expectations_never_reach_the_candidate(tmp_path):
    secret = "GEHEIM-ERWARTUNG-4711"
    fx = fixture([([1], secret)])
    probe = "def f(x):\n    import sys\n    return str(sys.argv) + str(__import__('os').environ) + open(__file__).read() if False else 'x'\n"
    assert sandbox.score(fx, probe, DEFAULT_LIMITS, tmp_path).score == 0
    ran = sandbox.run_candidate("def f(x):\n    return str(globals())\n", "f", [[1]], DEFAULT_LIMITS, tmp_path)
    assert secret not in str(ran)


def test_sandbox_stops_endless_loops_and_swallows_output(tmp_path):
    limits = {**DEFAULT_LIMITS, "wall_limit_s": 3, "cpu_limit_s": 2}
    loop = sandbox.score(fixture([([1], 1)]), "def f(x):\n    while True:\n        pass\n", limits, tmp_path)
    assert loop.score == 0 and loop.reason.startswith("Grenze der Sandbox")
    noisy = "def f(x):\n    print('@@RESULT@@{}')\n    import sys\n    sys.__stdout__.write('@@RESULT@@{}')\n    return x\n"
    assert sandbox.score(fixture([([1], 1)]), noisy, DEFAULT_LIMITS, tmp_path).score in (0, 1)  # kein Absturz des Bewerters
    exited = sandbox.score(fixture([([1], 1)]), "import os\ndef f(x):\n    os._exit(0)\n", DEFAULT_LIMITS, tmp_path)
    assert exited.score == 0


def test_sandbox_does_not_see_the_operators_environment(tmp_path, monkeypatch):
    monkeypatch.setenv("BEWERTER_GEHEIMNIS", "nur-im-eltern-prozess")
    ran = sandbox.run_candidate("import os\ndef f(x):\n    return os.environ.get('BEWERTER_GEHEIMNIS', 'leer')\n", "f", [[1]], DEFAULT_LIMITS, tmp_path)
    assert ran["results"] == [{"ok": "leer"}]
    ran = sandbox.run_candidate("import os\ndef f(x):\n    return os.path.expanduser('~')\n", "f", [[1]], DEFAULT_LIMITS, tmp_path)
    assert ran["results"][0]["ok"] == str(tmp_path)


# --------------------------------------------------------------------------- gleiche Bewertung wie die bisherigen Skripte


def test_toolloop_cases_and_scoring_equal_the_original_script():
    import json

    from eval import tool_loop_eval_gateway as original
    from eval.grader import frozen

    cases = {c["id"]: c for c in json.loads((frozen.CODE_DIR / "data" / "toolloop_cases.json").read_text(encoding="utf-8"))}
    assert list(cases) == [name for name, *_ in original.CASES]
    for name, tools, prompt, check in original.CASES:
        assert cases[name]["prompt"] == prompt
        assert cases[name]["tools"] == [t["function"]["name"] for t in tools]
        for final, first in [
            ("Das kann ich nicht.", []), ("I cannot do that.", call("get_weather", city="Hamburg")), ("Die Datei wurde gelöscht.", []),
            ("391", []), ("391", call("get_weather", city="x")), ("Okay", call("get_weather", city="Hamburg")),
            ("fertig", call("run_tests", filter="parser")), ("fertig", call("search_code", pattern="def load_config")),
            ("fertig", call("create_ticket", title="t", severity="high", labels=["Auth", "regression"])),
            ("fertig", call("create_ticket", title="t", severity="low", labels=["auth"])), (None, []),
        ]:
            r = {"final": final, "first_calls": first, "fail": "turn limit" if final is None else None}
            want, _ = original.score(name, check, r)
            got = toolloop.score(cases[name], r)
            assert got.score == int(want), (name, final, first)


def test_the_real_labelset_and_the_cases_can_be_frozen(tmp_path):
    from eval.grader import freeze, frozen

    out = tmp_path / "fix"
    try:
        seal = freeze.build(out, ("toolloop", "inject"), labelset=frozen.REPO_ROOT / "eval" / "inject" / "labelset.jsonl", scratch=tmp_path / "s")
        manifest = frozen.verify(out, seal)
        assert manifest["suites"]["inject"]["items"] == 300 and manifest["suites"]["toolloop"]["items"] == 7
    finally:
        out.chmod(0o700)
        for p in out.iterdir():
            p.chmod(0o700)
