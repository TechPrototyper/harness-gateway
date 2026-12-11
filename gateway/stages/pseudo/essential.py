"""The carrying-entity test (DESIGN.md (f), step 4 and "Ablehnungslogik: wo Pseudonymisierung nicht hilft").

The question per recognised entity: **does the cloud need the real identity to solve the task?**

| case | example | result |
|---|---|---|
| the entity is a prop | "Write a refusal to Mr X because of ..." | replace, send |
| the entity is the subject, world knowledge about it is asked for | "How is the economic situation of Y GmbH?" | **carrying** |
| the entity can be reconstructed from circumstances | rare function plus place plus date | risk value; above the threshold it counts as carrying |

Three layers, and a refusal in any of them is final:

1. **Rules** (``rule_findings``). Cue words for world knowledge about an entity (situation, creditworthiness,
   reputation, news, history, "who is", contact data, state of a case) in the sentence of a recognised entity. The
   rules also read what the detector missed: an organisation with a legal form or a title plus surname counts as an
   entity for the *test*. Rules never need the judge; a hit ends the matter.
2. **Re-identification risk** (``reidentification_risk``). Quasi-identifiers in one text unit (place, date, address,
   file number, rare function) add up; above ``RISK_THRESHOLD`` the entity counts as carrying.
3. **The judge**, a local LLM with structured output (``HttpEssentialJudge``). It must say "prop" with a confidence
   of at least ``MIN_CONFIDENCE``. An answer that cannot be read, a low confidence, "carrying" or a judge that is not
   configured never lets the request through (unreachable judge: 503, otherwise 422). **Uncertain means carrying.**

The judge sees the original text (it runs locally, the data never leaves the building). Nothing in this module logs
text; it returns codes, types and counts.
"""

from __future__ import annotations

import json
import re
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Final, Protocol
from urllib.parse import urlsplit

import httpcore

from gateway.config import Settings
from gateway.stages.inject.retrieve import ExternalTargetError, validate_local_url
from gateway.stages.pseudo.mask import SurveyUnit
from gateway.transport.netbackend import AsyncioNetworkBackend
from gateway.transport.upstream import keepalive_socket_options

MIN_CONFIDENCE: Final = 0.8
RISK_THRESHOLD: Final = 0.75

#: Entity types for which the cloud could be asked about the entity itself.
_NAMED_TYPES: Final = frozenset({"PERSON", "ORG", "ORT", "ADRESSE", "AKTENZEICHEN", "KENNZEICHEN", "TELEFON", "EMAIL", "IBAN", "SONST"})

# --------------------------------------------------------------------------- results


@dataclass(frozen=True, slots=True)
class Occurrence:
    """One entity occurrence in one text unit. ``surface`` is local only and never leaves this process or enters a log."""

    unit: int
    start: int
    end: int
    type: str
    surface: str


@dataclass(frozen=True, slots=True)
class Assessment:
    #: True: the request must not go out as it is (or at all)
    essential: bool
    #: the occurrences that carry the task; empty with ``essential`` means "cannot say which", i.e. all named ones
    entities: tuple[Occurrence, ...] = ()
    #: machine-readable reasons (``rule:<cue>``, ``risk``, ``judge:carrying``, ``judge:uncertain``, ``judge:unreadable``, ``no_entities``, ``prop``)
    reasons: tuple[str, ...] = ()
    risk: float = 0.0
    judged: bool = False

    @property
    def types(self) -> tuple[str, ...]:
        return tuple(sorted({e.type for e in self.entities}))


class EssentialUnavailable(Exception):
    """The judge is not configured or cannot be reached. The request is refused (503): unknown means refusal."""

    def __init__(self, reason: str) -> None:
        super().__init__(reason)
        self.reason = reason


# --------------------------------------------------------------------------- the judge


@dataclass(frozen=True, slots=True)
class JudgeEntity:
    index: int
    type: str
    text: str


@dataclass(frozen=True, slots=True)
class JudgeAnswer:
    #: True: the task depends on the identity of at least one entity
    carrying: bool
    confidence: float
    #: indices (into the entity list of the question) of the carrying entities
    entity_indices: tuple[int, ...] = ()
    #: True: the circumstances alone identify somebody (rare function, place, date, ...)
    identifying: bool = False


class EssentialJudge(Protocol):
    async def judge(self, task: str, entities: Sequence[JudgeEntity]) -> JudgeAnswer: ...

    async def aclose(self) -> None: ...


JUDGE_SCHEMA: Final = {
    "type": "object",
    "additionalProperties": False,
    "required": ["carrying", "confidence", "entity_indices", "identifying"],
    "properties": {
        "carrying": {"type": "boolean"},
        "confidence": {"type": "number", "minimum": 0, "maximum": 1},
        "entity_indices": {"type": "array", "items": {"type": "integer", "minimum": 0}},
        "identifying": {"type": "boolean"},
    },
}

JUDGE_PROMPT: Final = (
    "Du prüfst für ein Datenschutz-Gateway, ob eine Aufgabe von der echten Identität einer genannten Person, "
    "Organisation oder eines Ortes abhängt. Die Namen werden vor dem Senden an einen Cloud-Dienst durch Ersatznamen "
    "ersetzt.\n"
    "carrying=true heißt: Um die Aufgabe zu lösen, braucht der Empfänger Weltwissen über die echte Entität (Lage, "
    "Bonität, Ruf, Nachrichten, Geschichte, Hintergrund, Kontaktdaten, Stand eines Verfahrens) oder die Aufgabe "
    "fragt, wer oder was die Entität ist. Auch wenn ein Gutachten, eine Bewertung oder eine Recherche über die "
    "Entität verlangt wird.\n"
    "carrying=false heißt: Der Name ist Beiwerk. Die Aufgabe lässt sich mit einem beliebigen Ersatznamen genauso gut "
    "lösen (Umformulieren, Zusammenfassen, Übersetzen, Korrigieren, Brief oder E-Mail verfassen, Tabelle ordnen).\n"
    "identifying=true heißt: Auch ohne Namen lassen die Umstände (seltene Funktion, Ort, Datum, Anschrift) die Person "
    "oder Organisation erkennen.\n"
    "entity_indices nennt die Nummern der Entitäten, von denen die Aufgabe abhängt. confidence ist deine Sicherheit "
    "von 0 bis 1. Im Zweifel carrying=true. Antworte ausschließlich mit dem JSON-Objekt."
)

_TRANSPORT_ERRORS: Final = (httpcore.NetworkError, httpcore.TimeoutException, httpcore.ProtocolError, OSError)


class HttpEssentialJudge:
    """The judge as a local OpenAI-compatible chat endpoint (LiteLLM role of the local model, ``GATEWAY_ESSENTIAL_URL``).

    Structured output through ``response_format``. No token limit and no read limit (a thinking model takes as long as
    it takes), no retry, no redirect; only the connection setup is bounded, TCP keepalive detects dead peers.
    """

    def __init__(
        self,
        base_url: str,
        model: str,
        *,
        settings: Settings | None = None,
        network_backend: httpcore.AsyncNetworkBackend | None = None,
    ) -> None:
        self.base_url = validate_local_url(base_url)
        self.model = model
        self._netloc = urlsplit(self.base_url).netloc
        cfg = settings or Settings()
        self._pool = httpcore.AsyncConnectionPool(
            max_connections=None,
            max_keepalive_connections=0,
            http1=True,
            http2=False,
            retries=0,
            socket_options=keepalive_socket_options(cfg.keepalive_idle_s, cfg.keepalive_interval_s, cfg.keepalive_probes),
            network_backend=network_backend or AsyncioNetworkBackend(cfg.connect_timeout_s),
        )

    async def judge(self, task: str, entities: Sequence[JudgeEntity]) -> JudgeAnswer:
        question = {
            "aufgabe": task,
            "entitaeten": [{"nr": e.index, "typ": e.type, "text": e.text} for e in entities],
        }
        payload = {
            "model": self.model,
            "temperature": 0,
            "messages": [
                {"role": "system", "content": JUDGE_PROMPT},
                {"role": "user", "content": json.dumps(question, ensure_ascii=False)},
            ],
            "response_format": {"type": "json_schema", "json_schema": {"name": "tragfaehigkeit", "strict": True, "schema": JUDGE_SCHEMA}},
        }
        headers = [
            (b"host", self._netloc.encode("idna")),
            (b"content-type", b"application/json"),
            (b"accept", b"application/json"),
        ]
        try:
            response = await self._pool.request(
                "POST", self.base_url + "/v1/chat/completions", headers=headers, content=json.dumps(payload, ensure_ascii=False).encode("utf-8")
            )
        except ExternalTargetError:
            raise
        except _TRANSPORT_ERRORS as exc:
            raise EssentialUnavailable(type(exc).__name__) from exc
        if response.status != 200:
            raise EssentialUnavailable(f"http-{response.status}")
        return parse_judge_answer(response.content)

    async def aclose(self) -> None:
        await self._pool.aclose()


def parse_judge_answer(raw: bytes | str) -> JudgeAnswer:
    """Read the chat answer. Everything that is not clearly a valid answer is the most cautious one: carrying, confidence 0."""
    cautious = JudgeAnswer(carrying=True, confidence=0.0)
    try:
        envelope = json.loads(raw)
        content = envelope["choices"][0]["message"]["content"]
        if not isinstance(content, str):
            return cautious
        text = content.strip()
        if text.startswith("```"):
            text = re.sub(r"^```[a-zA-Z]*\s*|\s*```$", "", text)
        data = json.loads(text)
        carrying, confidence = data["carrying"], data["confidence"]
        indices = data.get("entity_indices", [])
        identifying = data.get("identifying", False)
        if not isinstance(carrying, bool) or isinstance(confidence, bool) or not isinstance(confidence, (int, float)):
            return cautious
        if not (0.0 <= float(confidence) <= 1.0) or not isinstance(identifying, bool):
            return cautious
        if not isinstance(indices, list) or not all(isinstance(i, int) and not isinstance(i, bool) and i >= 0 for i in indices):
            return cautious
        return JudgeAnswer(carrying, float(confidence), tuple(indices), identifying)
    except (ValueError, KeyError, IndexError, TypeError):
        return cautious


# --------------------------------------------------------------------------- rules

#: cues of world knowledge about an entity. Each entry: (code, pattern). All are case-insensitive.
_TOPIC_CUES: Final[tuple[tuple[str, str], ...]] = (
    (
        "finance",
        r"wirtschaftlich\w*|bonit[aä]t\w*|kreditwürdig\w*|zahlungs(?:fähig|unfähig)\w*|insolven\w*|umsatz\w*|gewinn\w*|bilanz\w*|"
        r"geschäftszahlen|geschäftsbericht\w*|marktanteil\w*|aktienkurs\w*|börsenwert\w*|finanzlage|finanziell\w*|"
        r"finanzkraft|rating\w*|verschuldung\w*|liquidität\w*|mitarbeiterzahl\w*|konkurrent\w*|wettbewerber\w*",
    ),
    (
        "reputation",
        r"ruf\b|reputation|image\b|seriös\w*|vertrauenswürdig\w*|zuverlässig\w*|skandal\w*|erfahrungen mit|"
        r"bewertungen?\b|rezension\w*|beschwerden über|negativschlagzeilen",
    ),
    ("news", r"nachrichten|schlagzeilen|presse\w*|meldungen|berichte über|neuigkeiten|aktuell\w* (?:lage|stand|entwicklung\w*)"),
    ("history", r"geschichte|historie|hintergrund|gründung|gründer\w*|werdegang|lebenslauf|biografie|biographie|vorstrafen|vergangenheit"),
    (
        "background",
        r"wer ist|wer sind|wer steckt|wer war|was weißt du|was weiss du|was weiß man|was ist über|bekannt über|"
        r"erzähl\w* (?:mir )?(?:mehr )?(?:über|von)|informationen (?:zu|über|zur|zum)\b|infos (?:zu|über)|recherchier\w*|steckbrief|profil von|"
        r"was macht (?:die|der|das)\b",
    ),
    ("contact", r"adresse von|wo (?:wohnt|sitzt|befindet)|telefonnummer von|kontaktdaten von|handelsregister(?:eintrag|auszug)? (?:von|der|des)|wem gehört"),
    ("case", r"stand des verfahrens|verfahrensstand|wie steht (?:es|der fall|das verfahren)|erfolgsaussichten gegen|stand der dinge bei"),
)
#: topics that only count in an information-seeking sentence
_FRAME_ONLY_CUES: Final[tuple[tuple[str, str], ...]] = (
    ("ownership", r"geschäftsführer\w*|inhaber\w*|eigentümer\w*|gesellschafter\w*|vorstand\w*|beteiligungen|muttergesellschaft|tochterfirma|tochtergesellschaft\w*"),
)
_TOPIC_RE: Final = tuple((code, re.compile(rf"(?<!\w)(?:{pattern})", re.IGNORECASE)) for code, pattern in _TOPIC_CUES)
_FRAME_ONLY_RE: Final = tuple((code, re.compile(rf"(?<!\w)(?:{pattern})", re.IGNORECASE)) for code, pattern in _FRAME_ONLY_CUES)

#: an information-seeking sentence: question mark, interrogative start, or a verb that asks for knowledge
_INFO_FRAME: Final = re.compile(
    r"\?|^\W*(?:wer|wie|was|wo|wann|welche\w*|warum|wieso|weshalb|ist|sind|war|hat|haben|gibt|kennst|kannst du)\b|"
    r"(?<!\w)(?:recherchier\w*|ermittl\w*|finde (?:heraus|mir)|nenne mir|sag mir|beurteil\w*|bewert\w*|einschätz\w*|schätze (?:ein|ab)|"
    r"prüfe (?:ob|die|den|das)|informier\w*|erkläre mir|erzähl\w*|berichte (?:mir|über|von))",
    re.IGNORECASE,
)
#: a writing task in the sentence: the topic words are then probably content, not the question
_WRITING_FRAME: Final = re.compile(
    r"(?<!\w)(?:formuliere|schreibe|verfasse|übersetze|fasse|kürze|korrigiere|überarbeite|formatiere|gliedere|strukturiere|"
    r"umformulier\w*|antworte|entwirf|erstelle (?:eine?n?|mir)|setze (?:ein|eine)\w* auf)",
    re.IGNORECASE,
)
#: "<topic> of/at/about <entity>": the topic is attached to the entity, so it is asked about the entity even in a writing task
_ATTACHED: Final = re.compile(r"^\s*(?:\w+\s+){0,2}?(?:von|der|des|bei|über|zur|zum|zu|um|für)\s+(?:(?:die|der|das|dem|den|des|eine[rms]?|ein)\s+)?$", re.IGNORECASE)

_SENTENCE_BREAK: Final = re.compile(r"(?<=[.!?])\s+|\n+")

# Entities the detector may have missed, found by shape. Only used for the test, see ``uncovered``.
_ORG_SHAPE: Final = re.compile(
    r"(?:[A-ZÄÖÜ][\wäöüß&.\-]*\s+){0,3}[A-ZÄÖÜ][\wäöüß&.\-]*\s+"
    r"(?:GmbH(?:\s*&\s*Co\.\s*KG)?|AG|UG(?:\s*\(haftungsbeschränkt\))?|KG|OHG|SE|e\.\s?V\.|mbH|GbR|eG|Stiftung)(?!\w)"
)
_PERSON_SHAPE: Final = re.compile(
    r"(?<!\w)(?:(?:Herrn?|Frau)\s+(?:(?:Prof\.|Dr\.)\s+)*|(?:Prof\.|Dr\.)\s+(?:(?:Prof\.|Dr\.)\s+)*)"
    r"[A-ZÄÖÜ][a-zäöüß]+(?:[\s\-][A-ZÄÖÜ][a-zäöüß]+)?"
)


@dataclass(frozen=True, slots=True)
class RuleFinding:
    code: str
    entities: tuple[Occurrence, ...]


def _sentences(text: str) -> list[tuple[int, int]]:
    spans: list[tuple[int, int]] = []
    pos = 0
    for match in _SENTENCE_BREAK.finditer(text):
        if match.start() > pos:
            spans.append((pos, match.start()))
        pos = match.end()
    if pos < len(text):
        spans.append((pos, len(text)))
    return spans or [(0, len(text))]


def occurrences(units: Sequence[SurveyUnit]) -> list[Occurrence]:
    """Every detected entity of the named kinds, in order of appearance."""
    found: list[Occurrence] = []
    for i, unit in enumerate(units):
        for ent in unit.entities:
            if ent.type in _NAMED_TYPES:
                found.append(Occurrence(i, ent.start, ent.end, ent.type, unit.text[ent.start : ent.end]))
    return found


def shape_occurrences(units: Sequence[SurveyUnit]) -> list[Occurrence]:
    """Entities by shape (legal-form organisations, title plus surname), whether or not the detector found them."""
    found: list[Occurrence] = []
    for i, unit in enumerate(units):
        for regex, type_ in ((_ORG_SHAPE, "ORG"), (_PERSON_SHAPE, "PERSON")):
            for m in regex.finditer(unit.text):
                found.append(Occurrence(i, m.start(), m.end(), type_, m.group(0)))
    return found


def uncovered(units: Sequence[SurveyUnit]) -> list[Occurrence]:
    """Shape entities that no detection overlaps: they would go to the cloud as they are. Never sent; the guard refuses."""
    out: list[Occurrence] = []
    for occ in shape_occurrences(units):
        if not any(e.start < occ.end and occ.start < e.end for e in units[occ.unit].entities):
            out.append(occ)
    return out


def rule_findings(units: Sequence[SurveyUnit], extra: Sequence[Occurrence] = ()) -> list[RuleFinding]:
    """Cue words for world knowledge about an entity, in the sentence of an entity (user turns only)."""
    named = occurrences(units)
    named_keys = {(o.unit, o.start, o.end) for o in named}
    for occ in extra:
        if (occ.unit, occ.start, occ.end) not in named_keys:
            named.append(occ)
    findings: list[RuleFinding] = []
    for i, unit in enumerate(units):
        if unit.role != "user":
            continue
        text = unit.text
        in_unit = [o for o in named if o.unit == i]
        spans = _sentences(text)
        for s_index, (s_start, s_end) in enumerate(spans):
            sentence = text[s_start:s_end]
            cues = _cues(sentence)
            if not cues:
                continue
            here = [o for o in in_unit if s_start <= o.start < s_end]
            if not here and s_index > 0:  # "Es geht um die Y GmbH. Wie steht sie da?": the entity of the sentence before
                p_start, p_end = spans[s_index - 1]
                here = [o for o in in_unit if p_start <= o.start < p_end]
            if not here:  # still none: an earlier entity of the unit, then of the conversation (conservative)
                here = [o for o in in_unit if o.start < s_start] or [o for o in named if o.unit < i]
            informing = bool(_INFO_FRAME.search(sentence))
            writing = bool(_WRITING_FRAME.search(sentence))
            if not here:
                # A question about world knowledge that names somebody the detector did not recognise ("Wer ist Wiebke
                # Tauberwitz?"): the name is still there, and uncertain means carrying. It carries no occurrence we could keep.
                if informing and any(not frame_only for _c, _s, _e, frame_only in cues) and _name_like(sentence):
                    findings.append(RuleFinding(cues[0][0], ()))
                continue
            for code, _cue_start, cue_end, frame_only in cues:
                attached = [o for o in here if s_start <= o.start and _attached(text, s_start + cue_end, o)]
                if frame_only:
                    fires = informing or bool(attached)
                else:
                    fires = informing or bool(attached) or not writing
                if fires:
                    # every entity of the sentence counts as carrying: the sentence is the question, and which of its
                    # entities it is about is not for the rules to narrow down (uncertain means carrying)
                    findings.append(RuleFinding(code, tuple(here)))
                    break
    return findings


#: two to four capitalised words in a row, not at the start of the sentence: a name by shape (German nouns are capitalised too,
#: which is why this is only read together with a question about world knowledge)
_FUNCTION_WORDS: Final = (
    "Der|Die|Das|Dem|Den|Des|Ein|Eine|Einen|Einem|Einer|Wir|Sie|Ich|Er|Es|Ihr|Ihre|Ihren|Ihrem|Mit|Von|Und|Oder|Aber|Dann|Dort|Hier|Wie|Was|Wer|Wo|"
    "Wann|Warum|Bitte|Sehr|Vielen|Liebe|Lieber|Guten|Hallo|Danke|Dank|Dieser|Diese|Dieses|Diesen|Diesem|Unser|Unsere|Mein|Meine|Dein|Deine|Nach|Vor|Bei|Auf|Für|Zum|Zur"
)
_NAME_LIKE: Final = re.compile(
    rf"(?<=\s)(?!(?:{_FUNCTION_WORDS})\b)[A-ZÄÖÜ][a-zäöüß]{{2,}}(?:[\s\-]+[A-ZÄÖÜ][a-zäöüß]{{2,}}){{1,3}}"
)


def _name_like(sentence: str) -> bool:
    return bool(_NAME_LIKE.search(sentence))


def name_like_occurrences(units: Sequence[SurveyUnit]) -> list[Occurrence]:
    """Names by shape in the user turns, typed ``SONST``. Only candidates for the judge, never masked and never kept."""
    found: list[Occurrence] = []
    for i, unit in enumerate(units):
        if unit.role != "user":
            continue
        for s_start, s_end in _sentences(unit.text):
            for m in _NAME_LIKE.finditer(unit.text, s_start, s_end):
                found.append(Occurrence(i, m.start(), m.end(), "SONST", m.group(0)))
    return found


def _cues(sentence: str) -> list[tuple[str, int, int, bool]]:
    """(code, start, end, frame_only) of every cue in the sentence."""
    found: list[tuple[str, int, int, bool]] = []
    for code, regex in _TOPIC_RE:
        for m in regex.finditer(sentence):
            found.append((code, m.start(), m.end(), False))
    for code, regex in _FRAME_ONLY_RE:
        for m in regex.finditer(sentence):
            found.append((code, m.start(), m.end(), True))
    return sorted(found, key=lambda c: c[1])


def _attached(text: str, cue_end: int, occ: Occurrence) -> bool:
    """The entity follows the cue within a few words and a connecting preposition or article."""
    if occ.start < cue_end or occ.start - cue_end > 40:
        return False
    return bool(_ATTACHED.match(text[cue_end : occ.start]))


# --------------------------------------------------------------------------- risk

_RISK_WEIGHTS: Final = {"ORT": 0.25, "DATUM": 0.2, "ADRESSE": 0.4, "ORG": 0.2, "AKTENZEICHEN": 0.3, "KENNZEICHEN": 0.3}
_RARE_ROLE: Final = re.compile(
    r"(?<!\w)(?:einzige[rnms]?|bürgermeister\w*|landrat\w*|landrätin|vorstandsvorsitzend\w*|geschäftsführer(?:in)? (?:der|des|von)|"
    r"inhaber(?:in)? (?:der|des|von)|chefarzt\w*|chefärztin|pfarrer\w*|rektor\w*|schulleiter\w*|leiter(?:in)? (?:der|des|von)|"
    r"der bäcker|die bäckerin|der metzger|die apothekerin|der apotheker|der hausarzt|die hausärztin|präsident\w*)",
    re.IGNORECASE,
)


def reidentification_risk(units: Sequence[SurveyUnit]) -> float:
    """Highest value over the text units: quasi-identifiers (place, date, address, file number, organisation) plus a rare function."""
    best = 0.0
    for unit in units:
        if unit.role == "system":
            continue
        types = {e.type for e in unit.entities}
        score = sum(weight for type_, weight in _RISK_WEIGHTS.items() if type_ in types)
        if _RARE_ROLE.search(unit.text):
            score += 0.35
        best = max(best, min(1.0, score))
    return round(best, 3)


# --------------------------------------------------------------------------- the decision


def task_text(units: Sequence[SurveyUnit]) -> str:
    """What the judge reads: the user turns, in order (system prompts and tool results do not state the task)."""
    return "\n\n".join(u.text for u in units if u.role == "user")


async def assess(
    units: Sequence[SurveyUnit],
    judge: EssentialJudge | None,
    *,
    min_confidence: float = MIN_CONFIDENCE,
    risk_threshold: float = RISK_THRESHOLD,
) -> Assessment:
    """Decide whether the task is carried by the identity of an entity. Raises :class:`EssentialUnavailable` if the judge is needed and cannot answer."""
    named = occurrences(units)
    extra = shape_occurrences(units)
    findings = rule_findings(units, extra)
    risk = reidentification_risk(units)
    if findings:
        carried = tuple(dict.fromkeys(o for f in findings for o in f.entities))
        return Assessment(True, carried, tuple(dict.fromkeys(f"rule:{f.code}" for f in findings)), risk, judged=False)
    if risk >= risk_threshold:
        return Assessment(True, (), ("risk",), risk, judged=False)
    candidates = named + [o for o in extra if (o.unit, o.start, o.end) not in {(n.unit, n.start, n.end) for n in named}]
    if not candidates:
        # Nothing was recognised, but a name by shape may still be there (the detector's recall is not perfect). The judge is
        # asked about it; "prop" lets the text pass as before, because what nobody recognises, nobody can replace either.
        candidates = name_like_occurrences(units)
    if not candidates:
        return Assessment(False, (), ("no_entities",), risk, judged=False)
    if judge is None:
        raise EssentialUnavailable("not_configured")
    listed = [JudgeEntity(i, o.type, o.surface) for i, o in enumerate(candidates)]
    answer = await judge.judge(task_text(units), listed)
    if answer.carrying:
        chosen = tuple(candidates[i] for i in answer.entity_indices if i < len(candidates))
        return Assessment(True, chosen, ("judge:carrying",), risk, judged=True)
    if answer.confidence < min_confidence:
        return Assessment(True, (), ("judge:uncertain",), risk, judged=True)
    if answer.identifying:
        return Assessment(True, (), ("judge:identifying",), risk, judged=True)
    return Assessment(False, (), ("prop",), risk, judged=True)


class RuleJudge:
    """A judge made of rules, for tests and the offline harness (``eval/pseudo/score_essential.py``): it says "prop"
    for an unmistakable writing or transformation task and "carrying" for everything else. **Not a model result.**
    The production judge is :class:`HttpEssentialJudge`."""

    _TRANSFORM: Final = re.compile(
        r"(?<!\w)(?:formuliere|schreibe|verfasse|übersetze|fasse|kürze|korrigiere|überarbeite|formatiere|gliedere|strukturiere|"
        r"umformulier\w*|antworte|entwirf|erstelle|ordne|sortiere|zusammenfass\w*|rechtschreib\w*|übersetzung)",
        re.IGNORECASE,
    )

    async def judge(self, task: str, entities: Sequence[JudgeEntity]) -> JudgeAnswer:
        if self._TRANSFORM.search(task):
            return JudgeAnswer(carrying=False, confidence=0.9)
        return JudgeAnswer(carrying=True, confidence=0.5, entity_indices=tuple(e.index for e in entities))

    async def aclose(self) -> None:
        return None
