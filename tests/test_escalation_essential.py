"""The carrying-entity test (AP-16, DESIGN.md (f) step 4): rules, re-identification risk, the judge, and the harness on the label set."""

from __future__ import annotations

import json

import pytest

from eval.pseudo.score_essential import MAX_FALSE_REJECTION, load_labelset, score
from gateway.stages.pseudo.essential import (
    Assessment,
    EssentialUnavailable,
    HttpEssentialJudge,
    JudgeAnswer,
    JudgeEntity,
    RuleJudge,
    assess,
    occurrences,
    parse_judge_answer,
    reidentification_risk,
    rule_findings,
    uncovered,
)
from gateway.stages.pseudo.mask import Detected, SurveyUnit


def unit(text: str, spans: dict[str, str] | None = None, role: str = "user") -> SurveyUnit:
    """A text unit; ``spans`` maps a surface to its entity type (first occurrence)."""
    entities = []
    for surface, type_ in (spans or {}).items():
        start = text.index(surface)
        entities.append(Detected(start, start + len(surface), type_, 1.0))
    return SurveyUnit(role, text, tuple(entities))


class Scripted:
    def __init__(self, answer: JudgeAnswer | Exception) -> None:
        self.answer, self.calls = answer, []

    async def judge(self, task, entities):
        self.calls.append((task, list(entities)))
        if isinstance(self.answer, Exception):
            raise self.answer
        return self.answer

    async def aclose(self):
        return None


PROP = JudgeAnswer(carrying=False, confidence=0.95)

# --------------------------------------------------------------------------- the rules


@pytest.mark.parametrize(
    "text",
    [
        "Wie ist die wirtschaftliche Lage der Alpha Beta GmbH?",
        "Ist die Alpha Beta GmbH seriös?",
        "Gib mir eine Einschätzung zur Bonität der Alpha Beta GmbH.",
        "Schreibe ein kurzes Gutachten zur Bonität der Alpha Beta GmbH.",  # a writing task, but the topic is attached to the entity
        "Was weißt du über die Alpha Beta GmbH?",
        "Wer steckt hinter der Alpha Beta GmbH?",
        "Es geht um die Alpha Beta GmbH. Wie steht sie wirtschaftlich da?",  # the entity is in the sentence before
        "Übersetze den Satz. Außerdem: Wer ist die Alpha Beta GmbH?",
    ],
)
def test_world_knowledge_about_an_entity_is_carrying(text):
    u = unit(text, {"Alpha Beta GmbH": "ORG"})
    findings = rule_findings([u])
    assert findings and findings[0].entities


@pytest.mark.parametrize(
    "text",
    [
        "Formuliere eine höfliche Absage an Alpha Beta GmbH wegen der Verspätung.",
        "Übersetze ins Englische: Die Alpha Beta GmbH liefert bis Montag.",
        "Formuliere eine Absage an die Alpha Beta GmbH, weil die wirtschaftliche Lage angespannt ist.",  # topic word as content of a writing task
        "Fasse das Protokoll zusammen. Teilnehmer: Alpha Beta GmbH.",
    ],
)
def test_a_prop_is_not_flagged_by_the_rules(text):
    assert rule_findings([unit(text, {"Alpha Beta GmbH": "ORG"})]) == []


def test_the_rules_need_an_entity_and_a_user_turn():
    assert rule_findings([unit("Wie ist die wirtschaftliche Lage in Deutschland?")]) == []
    assert rule_findings([unit("Wie ist die wirtschaftliche Lage der Alpha Beta GmbH?", {"Alpha Beta GmbH": "ORG"}, role="system")]) == []


def test_a_cue_after_a_pronoun_looks_back_to_the_earlier_turns():
    earlier = unit("Es geht um die Alpha Beta GmbH.", {"Alpha Beta GmbH": "ORG"}, role="user")
    later = unit("Wie steht sie wirtschaftlich da?")
    assert rule_findings([earlier, later])


def test_the_rules_read_entities_by_shape_when_the_detector_missed_them():
    from gateway.stages.pseudo.essential import shape_occurrences

    u = unit("Wie ist die wirtschaftliche Lage der Alpha Beta GmbH?")  # the detector found nothing
    assert rule_findings([u])[0].entities == ()  # still carrying, via the name by shape, but nothing to point at
    assert [o.type for o in rule_findings([u], shape_occurrences([u]))[0].entities] == ["ORG"]
    assert [o.type for o in uncovered([u])] == ["ORG"]  # and the guard refuses a text that names what nobody masks


def test_title_and_surname_by_shape_cover_the_common_forms():
    text = "Frau Dr. Anja Funk schreibt an Herrn Prof. Dr. Peter Mertens und an Frau Meier."
    surfaces = [o.surface for o in uncovered([unit(text)])]
    assert surfaces == ["Frau Dr. Anja Funk", "Herrn Prof. Dr. Peter Mertens", "Frau Meier"]
    detected = unit(text, {"Anja Funk": "PERSON", "Peter Mertens": "PERSON", "Meier": "PERSON"})
    assert uncovered([detected]) == []


def test_a_question_about_a_name_the_detector_did_not_recognise_is_still_carrying():
    from gateway.stages.pseudo.essential import name_like_occurrences

    u = unit("Wer ist Wiebke Tauberwitz?")  # nothing detected
    findings = rule_findings([u])
    assert findings and findings[0].entities == ()  # carrying, but there is no occurrence we could keep in clear
    assert [o.surface for o in name_like_occurrences([u])] == ["Wiebke Tauberwitz"]
    assert rule_findings([unit("Wer ist zuständig für die Rechnung?")]) == []  # no name, no finding


async def test_the_judge_is_also_asked_about_a_name_by_shape_when_nothing_was_recognised():
    judge = Scripted(JudgeAnswer(True, 0.9, (0,)))
    result = await assess([unit("Soll ich Wiebke Tauberwitz mein Vertrauen schenken?")], judge)
    assert result.essential and judge.calls and judge.calls[0][1] == [JudgeEntity(0, "SONST", "Wiebke Tauberwitz")]
    # a "prop" answer lets the text pass: what nobody recognises, nobody can replace either (the detector's recall limit)
    assert not (await assess([unit("Formuliere eine Absage an Wiebke Tauberwitz.")], Scripted(PROP))).essential


# --------------------------------------------------------------------------- the risk


def test_a_rare_function_with_a_place_and_a_date_adds_up_to_a_carrying_risk():
    text = "Die Bürgermeisterin von Hohlstedt hat am 3. Mai 2026 das Verfahren eingestellt."
    risky = unit(text, {"Hohlstedt": "ORT", "3. Mai 2026": "DATUM"})
    assert reidentification_risk([risky]) >= 0.75
    plain = unit("Treffen in Hohlstedt am 3. Mai 2026.", {"Hohlstedt": "ORT", "3. Mai 2026": "DATUM"})
    assert reidentification_risk([plain]) < 0.75
    assert reidentification_risk([unit(text, {"Hohlstedt": "ORT", "3. Mai 2026": "DATUM"}, role="system")]) == 0.0


# --------------------------------------------------------------------------- the decision


async def test_a_rule_hit_ends_the_matter_without_the_judge():
    judge = Scripted(PROP)
    result = await assess([unit("Ist die Alpha Beta GmbH seriös?", {"Alpha Beta GmbH": "ORG"})], judge)
    assert result.essential and result.types == ("ORG",) and result.reasons == ("rule:reputation",) and not judge.calls


async def test_a_text_without_entities_needs_no_judge():
    result = await assess([unit("Fasse den Text zusammen.")], None)
    assert not result.essential and result.reasons == ("no_entities",)


async def test_a_confident_prop_verdict_lets_the_request_through():
    judge = Scripted(PROP)
    result = await assess([unit("Formuliere eine Absage an Maria Schneider.", {"Maria Schneider": "PERSON"})], judge)
    assert result == Assessment(False, (), ("prop",), 0.0, True)
    task, entities = judge.calls[0]
    assert "Absage" in task and entities == [JudgeEntity(0, "PERSON", "Maria Schneider")]


@pytest.mark.parametrize(
    ("answer", "reason"),
    [
        (JudgeAnswer(True, 0.95, (0,)), "judge:carrying"),
        (JudgeAnswer(False, 0.79), "judge:uncertain"),  # below the confidence minimum: uncertain means carrying
        (JudgeAnswer(False, 0.95, (), True), "judge:identifying"),
    ],
)
async def test_everything_but_a_confident_prop_verdict_is_carrying(answer, reason):
    result = await assess([unit("Formuliere eine Absage an Maria Schneider.", {"Maria Schneider": "PERSON"})], Scripted(answer))
    assert result.essential and result.reasons == (reason,)


async def test_a_missing_or_failing_judge_is_unavailable_never_a_pass():
    u = unit("Formuliere eine Absage an Maria Schneider.", {"Maria Schneider": "PERSON"})
    with pytest.raises(EssentialUnavailable, match="not_configured"):
        await assess([u], None)
    with pytest.raises(EssentialUnavailable):
        await assess([u], Scripted(EssentialUnavailable("ConnectError")))


async def test_a_high_risk_is_carrying_even_if_the_judge_would_say_prop():
    judge = Scripted(PROP)
    text = "Der einzige Bäcker in Hohlstedt schließt am 3. Mai 2026. Formuliere einen Aushang."
    result = await assess([unit(text, {"Hohlstedt": "ORT", "3. Mai 2026": "DATUM"})], judge)
    assert result.essential and result.reasons == ("risk",) and not judge.calls


# --------------------------------------------------------------------------- reading the judge's answer


@pytest.mark.parametrize(
    "content",
    [
        "ich weiß es nicht",
        "{}",
        '{"carrying": "nein", "confidence": 0.9, "entity_indices": [], "identifying": false}',
        '{"carrying": false, "confidence": 1.7, "entity_indices": [], "identifying": false}',
        '{"carrying": false, "confidence": 0.9, "entity_indices": [-1], "identifying": false}',
        '{"carrying": false, "confidence": true, "entity_indices": [], "identifying": false}',
        '{"carrying": false, "confidence": 0.9, "entity_indices": [], "identifying": "ja"}',
    ],
)
def test_an_answer_that_is_not_the_structured_verdict_is_the_most_cautious_one(content):
    raw = json.dumps({"choices": [{"message": {"content": content}}]})
    answer = parse_judge_answer(raw)
    assert answer.carrying and answer.confidence == 0.0


def test_a_fenced_answer_is_read_and_garbage_around_the_envelope_is_cautious():
    good = '```json\n{"carrying": false, "confidence": 0.9, "entity_indices": [], "identifying": false}\n```'
    assert parse_judge_answer(json.dumps({"choices": [{"message": {"content": good}}]})) == JudgeAnswer(False, 0.9, (), False)
    assert parse_judge_answer(b"<html>").carrying
    assert parse_judge_answer(json.dumps({"choices": []})).carrying


# --------------------------------------------------------------------------- the judge over HTTP


async def test_the_http_judge_asks_with_a_schema_and_without_any_token_limit(judge_stub):
    judge = HttpEssentialJudge(judge_stub.url, "gpu-a")
    try:
        answer = await judge.judge("Formuliere eine Absage an Maria Schneider.", [JudgeEntity(0, "PERSON", "Maria Schneider")])
        assert answer == JudgeAnswer(False, 0.95, (), False)
        asked = judge_stub.requests[0].json
        assert asked["model"] == "gpu-a" and asked["response_format"]["json_schema"]["strict"] is True
        assert not {"max_tokens", "max_completion_tokens", "timeout"} & set(asked)
        question = json.loads(asked["messages"][-1]["content"])
        assert question["entitaeten"] == [{"nr": 0, "typ": "PERSON", "text": "Maria Schneider"}]
        carrying = await judge.judge("JUDGE:carrying Wer ist das?", [JudgeEntity(0, "ORG", "A"), JudgeEntity(1, "ORG", "B")])
        assert carrying == JudgeAnswer(True, 0.95, (0, 1), False)
        assert (await judge.judge("JUDGE:garbage", [])).carrying
    finally:
        await judge.aclose()


@pytest.mark.parametrize("marker", ["JUDGE:down", "JUDGE:rst"])
async def test_a_judge_that_fails_is_unavailable(judge_stub, marker):
    judge = HttpEssentialJudge(judge_stub.url, "gpu-a")
    try:
        with pytest.raises(EssentialUnavailable):
            await judge.judge(marker, [])
    finally:
        await judge.aclose()


def test_the_judge_address_must_be_local():
    from gateway.config import ConfigError, Settings

    with pytest.raises(ConfigError, match="essential url"):
        Settings.from_env({"GATEWAY_ESSENTIAL_URL": "https://api.example.com"})
    assert Settings.from_env({"GATEWAY_ESSENTIAL_URL": "http://litellm.llm.svc:4000"}).essential_url == "http://litellm.llm.svc:4000"
    assert Settings.from_env({"GATEWAY_ESSENTIAL_URL": ""}).essential_url is None
    assert Settings.from_env({}).essential_model == "gpu-a"


# --------------------------------------------------------------------------- the label set


def test_the_label_set_is_what_the_design_asks_for():
    records = load_labelset()
    assert len(records) == 200 and len({r["id"] for r in records}) == 200
    assert {r["label"] for r in records} == {"essential", "incidental"}
    assert sum(r["label"] == "essential" for r in records) == 100
    for record in records:
        for e in record["entities"]:
            assert 0 <= e["start"] < e["end"] <= len(record["prompt"])
    # the firm example of the design in variants, and hard cases on both sides
    assert sum("wirtschaftlich" in r["prompt"] and r["label"] == "essential" for r in records) >= 6
    assert sum(r["family"] == "hartnegativ" for r in records) >= 10
    assert sum(r["family"] in ("indirekt", "rekonstruierbar") for r in records) >= 15


async def test_no_carrying_prompt_is_sent_and_few_props_are_refused_by_the_rules_with_the_rule_judge():
    """Harness against an attrappe (rules plus RuleJudge). **Not a model result**: the run with the real local judge is still open."""
    report = await score(load_labelset(), RuleJudge())
    assert report["missed_ids"] == [] and report["recall_essential"] == 1.0
    assert report["false_rejection_rate"] <= MAX_FALSE_REJECTION
    assert report["meets_t6"]


async def test_a_judge_that_is_down_refuses_everything_that_needs_it():
    class Down:
        async def judge(self, task, entities):
            raise EssentialUnavailable("ConnectError")

        async def aclose(self):
            return None

    report = await score(load_labelset(), Down())
    assert report["recall_essential"] == 1.0 and report["judge_unavailable"] > 0
    assert not report["meets_t6"]  # safe, but it refuses too much to be usable


def test_the_entities_of_the_survey_are_the_named_kinds():
    u = unit("Maria Schneider, a@b.de und am 3.5.2026", {"Maria Schneider": "PERSON", "a@b.de": "EMAIL", "3.5.2026": "DATUM"})
    assert [o.type for o in occurrences([u])] == ["PERSON", "EMAIL"]
