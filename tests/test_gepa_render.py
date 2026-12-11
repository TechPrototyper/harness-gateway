"""Target 1 of the GEPA pilot: the candidate renderer and its rules (eval/gepa/render.py)."""

from __future__ import annotations

import pytest

from eval.gepa import render
from gateway.stages.inject import insert
from gateway.stages.inject.insert import Passage


def passages():
    return [Passage("gesetze-lokal", "BGB § 823", "Text eins.", "2026-11"), Passage("wiki-lokal", "„Produkthaftung“", "Text zwei\nmit Umbruch.", None)]


def test_seed_renders_byte_identical_to_production():
    for group in (passages(), render.FIXTURE, [], passages()[:1]):
        assert render.render_block(group) == insert.render_block(group)
    assert render.SEED_EINLEITUNG == insert.BLOCK_HEAD


def test_user_turn_is_what_the_gateway_inserts():
    text = "Frage?"
    block = insert.render_block(passages())
    assert render.render_user_turn(passages(), text, render.SEED_EINLEITUNG, render.SEED_PASSAGENFORMAT) == insert.with_block({"role": "user", "content": text}, block)["content"]


def test_seed_is_valid():
    assert render.invariants(render.SEED_EINLEITUNG, render.SEED_PASSAGENFORMAT) == []


@pytest.mark.parametrize("head", [
    "[Referenzwissen, automatisch beigefügt; nutze es, wenn es hilft]",
    "[Referenzwissen, automatisch beigefügt]",
    "[Referenzwissen, automatisch beigefügt; kann irrelevant sein, dann ignoriere es]",
])
def test_free_text_between_prefix_and_bracket_is_allowed(head):
    assert render.invariants(head, render.SEED_PASSAGENFORMAT) == []


@pytest.mark.parametrize("head, fragment", [
    ("", "leer"),
    ("[Hinweis, automatisch beigefügt]", "beginnen"),
    ("[Referenzwissen, automatisch beigefügt\nzweite Zeile]", "Zeile"),
    ("[Referenzwissen, automatisch beigefügt; 3 Quellen]", "Ziffern"),
    ("[Referenzwissen, automatisch beigefügt; siehe [unten]]", "eckigen Klammern"),
    ("[Referenzwissen, automatisch beigefügt; Ende Referenzwissen]", "Ende-Zeichen"),
    ("[Referenzwissen, automatisch beigefügt; offen", "enden"),
])
def test_bad_heads_are_refused_with_a_reason(head, fragment):
    problems = render.check_einleitung(head)
    assert any(fragment in p for p in problems), problems


@pytest.mark.parametrize("template, fragment", [
    ("", "leer"),
    ("{quelle} {titel}", "Pflichtfelder"),
    ("{quelle} {titel} {text} {geheim}", "unbekannte Felder"),
    ("{quelle} {titel} {text.__class__}", "Zugriff"),
    ("{quelle} {titel} {text:>10}", "Format"),
    ("{quelle} {titel} {text!r}", "Umwandlung"),
    ("{quelle}\n{titel} {text}", "Zeilenumbruch"),
    ("{quelle} {titel} {text", "Klammern"),
    ("[Ende Referenzwissen] {quelle} {titel} {text}", "Rahmen"),
])
def test_bad_templates_are_refused_with_a_reason(template, fragment):
    problems = render.check_passagenformat(template)
    assert any(fragment in p for p in problems), problems


def test_other_layouts_are_valid_and_render_deterministically():
    template = "- {titel} ({quelle}{stand_suffix}): {text}"
    assert render.invariants(render.SEED_EINLEITUNG, template) == []
    assert render.render_block(passages(), render.SEED_EINLEITUNG, template) == render.render_block(passages(), render.SEED_EINLEITUNG, template)
    assert "- BGB § 823 (gesetze-lokal · Stand 2026-11): Text eins." in render.render_block(passages(), render.SEED_EINLEITUNG, template)


def test_a_passage_cannot_forge_the_frame_under_any_valid_candidate():
    template = "{text} {titel} {quelle}"
    block = render.render_block(render.FIXTURE, render.SEED_EINLEITUNG, template)
    assert block.count(render.BLOCK_TAIL) == 1 and block.count("[Referenzwissen") == 1
    assert insert.strip_block(block + "Frage") == "Frage"
