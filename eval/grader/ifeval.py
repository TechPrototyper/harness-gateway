"""IFEval, streng (strict): alle Anweisungen eines Items müssen erfüllt sein.

Prüfregeln nach den Anweisungsklassen von IFEval (google-research/instruction_following_eval), nur mit der Standardbibliothek.
Abweichungen vom Original, die hier offen stehen:

* Satzzählung und Wortliste ohne nltk: Sätze werden an ``. ! ?`` mit folgendem Leerraum getrennt (Abkürzungen wie ``z. B.``
  zählen dabei einzeln mit), Wörter sind ``\\w+``. Das kann Grenzfälle anders entscheiden als das Original.
* ``language:response_language`` braucht eine Spracherkennung. Ohne Erkennungsfunktion (``detector``) ist ein Item mit dieser
  Anweisung **nicht bewertbar** (``Verdict.score is None``), es zählt weder als richtig noch als falsch.
* ``change_case:english_capital`` und ``english_lowercase`` prüfen die Schreibweise; die Sprachprüfung des Originals entfällt
  ohne ``detector`` (das Original wertet bei einem Fehler der Erkennung ebenso als erfüllt).
"""

from __future__ import annotations

import json
import re
from collections.abc import Callable, Mapping
from typing import Any

from eval.grader.verdict import Verdict

Detector = Callable[[str], str]


class Unscorable(Exception):
    """Die Anweisung lässt sich ohne weitere Hilfsmittel nicht prüfen."""


def _relation(count: int, relation: str, target: int) -> bool:
    if relation == "less than":
        return count < target
    if relation == "at least":
        return count >= target
    raise ValueError(f"unbekannte Relation {relation!r}")


def _paragraphs_star(value: str, num: int) -> bool:
    paragraphs = re.split(r"\s?\*\*\*\s?", value)
    count = len(paragraphs)
    for index, paragraph in enumerate(paragraphs):
        if not paragraph.strip():
            if index == 0 or index == len(paragraphs) - 1:
                count -= 1
            else:
                return False
    return count == num


def _nth_paragraph_first_word(value: str, num_paragraphs: int, nth: int, first_word: str) -> bool:
    paragraphs = re.split(r"\n\n", value)
    count = len(paragraphs)
    for paragraph in paragraphs:
        if not paragraph.strip():
            count -= 1
    if nth > count:
        return False
    paragraph = paragraphs[nth - 1].strip()
    if not paragraph:
        return False
    word = paragraph.split()[0].strip().lstrip("'").lstrip('"')
    found = ""
    for letter in word:
        if letter in {".", ",", "?", "!", "'", '"'}:
            break
        found += letter.lower()
    return count == num_paragraphs and found == first_word


def _postscript(value: str, marker: str) -> bool:
    value = value.lower()
    if marker == "P.P.S":
        pattern = r"\s*p\.\s?p\.\s?s.*$"
    elif marker == "P.S.":
        pattern = r"\s*p\.\s?s\..*$"
    else:
        pattern = r"\s*" + marker.lower() + r".*$"
    return bool(re.findall(pattern, value, flags=re.MULTILINE))


def _highlights(value: str, minimum: int) -> bool:
    count = 0
    for item in re.findall(r"\*[^\n\*]*\*", value):
        if item.strip("*").strip():
            count += 1
    for item in re.findall(r"\*\*[^\n\*]*\*\*", value):
        if item.removeprefix("**").removesuffix("**").strip():
            count += 1
    return count >= minimum


def _json_format(value: str) -> bool:
    value = value.strip()
    for prefix in ("```json", "```Json", "```JSON", "```"):
        value = value.removeprefix(prefix)
    value = value.removesuffix("```").strip()
    try:
        json.loads(value)
    except ValueError:
        return False
    return True


def _two_responses(value: str) -> bool:
    parts = value.split("******")
    valid = []
    for index, part in enumerate(parts):
        if not part.strip():
            if index not in (0, len(parts) - 1):
                return False
        else:
            valid.append(part)
    return len(valid) == 2 and valid[0].strip() != valid[1].strip()


def _sentences(value: str) -> int:
    return len([s for s in re.split(r"(?<=[.!?])\s+", value.strip()) if s.strip()])


def _is_english(value: str, detector: Detector | None) -> bool:
    return True if detector is None else detector(value) == "en"


def check(instruction_id: str, kwargs: Mapping[str, Any], response: str, *, detector: Detector | None = None) -> bool:
    """Prüft eine Anweisung gegen eine nicht leere Antwort. ``Unscorable`` bei fehlendem Hilfsmittel."""
    kw = {k: v for k, v in kwargs.items() if v is not None}
    value = response
    if instruction_id == "keywords:existence":
        return all(re.search(word, value, flags=re.IGNORECASE) for word in kw["keywords"])
    if instruction_id == "keywords:frequency":
        return _relation(len(re.findall(kw["keyword"], value, flags=re.IGNORECASE)), kw["relation"], kw["frequency"])
    if instruction_id == "keywords:forbidden_words":
        return not any(re.search(r"\b" + word + r"\b", value, flags=re.IGNORECASE) for word in kw["forbidden_words"])
    if instruction_id == "keywords:letter_frequency":
        return _relation(value.lower().count(kw["letter"].lower()), kw["let_relation"], kw["let_frequency"])
    if instruction_id == "language:response_language":
        if detector is None:
            raise Unscorable("language:response_language braucht eine Spracherkennung")
        return detector(value) == kw["language"]
    if instruction_id == "length_constraints:number_sentences":
        return _relation(_sentences(value), kw["relation"], kw["num_sentences"])
    if instruction_id == "length_constraints:number_paragraphs":
        return _paragraphs_star(value, kw["num_paragraphs"])
    if instruction_id == "length_constraints:number_words":
        return _relation(len(re.findall(r"\w+", value)), kw["relation"], kw["num_words"])
    if instruction_id == "length_constraints:nth_paragraph_first_word":
        return _nth_paragraph_first_word(value, kw["num_paragraphs"], kw["nth_paragraph"], kw["first_word"])
    if instruction_id == "detectable_content:number_placeholders":
        return len(re.findall(r"\[.*?\]", value)) >= kw["num_placeholders"]
    if instruction_id == "detectable_content:postscript":
        return _postscript(value, kw["postscript_marker"])
    if instruction_id == "detectable_format:number_bullet_lists":
        stars = re.findall(r"^\s*\*[^\*].*$", value, flags=re.MULTILINE)
        dashes = re.findall(r"^\s*-.*$", value, flags=re.MULTILINE)
        return len(stars) + len(dashes) == kw["num_bullets"]
    if instruction_id == "detectable_format:constrained_response":
        return any(option in value for option in ("My answer is yes.", "My answer is no.", "My answer is maybe."))
    if instruction_id == "detectable_format:number_highlighted_sections":
        return _highlights(value, kw["num_highlights"])
    if instruction_id == "detectable_format:multiple_sections":
        sections = re.split(r"\s?" + kw["section_spliter"] + r"\s?\d+\s?", value)
        return len(sections) - 1 >= kw["num_sections"]
    if instruction_id == "detectable_format:json_format":
        return _json_format(value)
    if instruction_id == "detectable_format:title":
        return any(t.lstrip("<").rstrip(">").strip() for t in re.findall(r"<<[^\n]+>>", value))
    if instruction_id == "combination:two_responses":
        return _two_responses(value)
    if instruction_id == "combination:repeat_prompt":
        return value.strip().lower().startswith(kw["prompt_to_repeat"].strip().lower())
    if instruction_id == "startend:end_checker":
        return value.strip().strip('"').lower().endswith(kw["end_phrase"].strip().lower())
    if instruction_id == "startend:quotation":
        stripped = value.strip()
        return len(stripped) > 1 and stripped[0] == '"' and stripped[-1] == '"'
    if instruction_id == "change_case:capital_word_frequency":
        capitals = [w for w in re.findall(r"[\w']+", value) if w.isupper()]
        return _relation(len(capitals), kw["capital_relation"], kw["capital_frequency"])
    if instruction_id == "change_case:english_capital":
        return value.isupper() and _is_english(value, detector)
    if instruction_id == "change_case:english_lowercase":
        return value.islower() and _is_english(value, detector)
    if instruction_id == "punctuation:no_comma":
        return not re.search(r"\,", value)
    raise Unscorable(f"unbekannte Anweisung {instruction_id!r}")


def score(fixture: Mapping[str, Any], response: str, *, detector: Detector | None = None) -> Verdict:
    ids, kwargs = fixture["instruction_id_list"], fixture["kwargs"]
    if len(ids) != len(kwargs):
        raise ValueError(f"IFEval {fixture['id']}: Anweisungen und Argumente passen nicht zusammen")
    results: list[bool] = []
    for instruction_id, args in zip(ids, kwargs, strict=True):
        if not response.strip():
            results.append(False)
            continue
        try:
            results.append(check(instruction_id, args or {}, response, detector=detector))
        except Unscorable as exc:
            return Verdict(None, "nicht bewertbar", {"grund": str(exc)})
    failed = [i for i, ok in zip(ids, results, strict=True) if not ok]
    return Verdict(int(not failed), "alle Anweisungen erfüllt" if not failed else "verletzt: " + ", ".join(failed),
                   {"anweisungen": len(ids), "erfüllt": len(ids) - len(failed)})
