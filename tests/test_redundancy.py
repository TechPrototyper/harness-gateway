"""AP-09: redundancy check (stages R0 to R3), embedding cache, label set and calibration harness.

Acceptance of the work package, as tests:

* thresholds are in the configuration, not in the code (loader, ordering rules, no threshold literal in the module);
* R0 to R3 each decide what the design gives them, the grey zone is injected, a failing service is never an error;
* the embedding cache is keyed by content hash, so a tool loop embeds only the new message;
* the label set follows T4 (300 conversations, 100/80/40/80), and the harness runs end to end on it with stand-ins.
  Numbers from stand-ins prove the harness, not the thresholds (see docs/redundanz-kalibrierung.md).
"""

from __future__ import annotations

import ast
import json
import random
import threading
import time
from collections.abc import Sequence
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import pytest
import yaml

from eval.inject import build_labelset
from eval.inject import calibrate as cal
from eval.inject.standin import HashingEmbedder, OverlapReranker
from gateway.config import RESERVED_PORTS
from gateway.stages.inject.concepts import IdfTable
from gateway.stages.inject.embed_cache import (
    EmbeddingCache,
    EmbeddingError,
    content_hash,
    cosine,
    normalize,
    split_windows,
)
from gateway.stages.inject.embed_client import HttpEmbedder
from gateway.stages.inject.redundancy import (
    Features,
    RedundancyChecker,
    RedundancyConfigError,
    decide,
    load_config,
    parse_config,
    r1_step,
)
from gateway.stages.inject.retrieve import Chunk, ExternalTargetError

REPO_ROOT = Path(__file__).resolve().parent.parent
MODULE = REPO_ROOT / "gateway" / "stages" / "inject" / "redundancy.py"
CONFIG = REPO_ROOT / "gateway" / "stages" / "inject" / "redundancy.yaml"
LABELSET = REPO_ROOT / "eval" / "inject" / "labelset.jsonl"


# --------------------------------------------------------------------------- helpers


def chunk(chunk_id: str, text: str, *, cls: str = "lokal-offen", vector: Sequence[float] | None = None, model: str | None = None) -> Chunk:
    return Chunk(
        chunk_id=chunk_id, source="s", source_class=cls, declared_class=cls, provenance="offen:s", as_of=None, title="t",
        text=text, vector_model=model if vector is not None else None, vector=tuple(vector) if vector is not None else None, score=1.0,
    )


def words(n: int, seed: int = 1) -> list[str]:
    """n distinct pseudo-words that are neither stop words nor German words."""
    rng = random.Random(seed)
    out: list[str] = []
    while len(out) < n:
        w = "".join(rng.choice("bdfgklmnprstvz") + rng.choice("aeiou") for _ in range(4))
        if w not in out:
            out.append(w)
    return out


def msg(role: str, text: str) -> dict:
    return {"role": role, "content": text}


def with_config(**sections: dict):
    """The packaged configuration with some values replaced (the models are frozen, so go through the YAML)."""
    raw = yaml.safe_load(CONFIG.read_text(encoding="utf-8"))
    for name, values in sections.items():
        raw[name].update(values)
    return parse_config(yaml.safe_dump(raw), source="test")


class KeywordEmbedder:
    """Vectors by keyword: ALPHA is axis 0, BETA axis 1, MIX is in between, anything else axis 3."""

    def __init__(self, model: str = "fake-4") -> None:
        self.model = model
        self.calls: list[list[str]] = []

    async def embed(self, texts: Sequence[str]) -> list[Sequence[float]]:
        self.calls.append(list(texts))
        out: list[Sequence[float]] = []
        for t in texts:
            if "ALPHA" in t:
                out.append([1.0, 0.0, 0.0, 0.0])
            elif "MIX" in t:
                out.append([0.75, 0.66, 0.0, 0.0])
            elif "BETA" in t:
                out.append([0.0, 1.0, 0.0, 0.0])
            else:
                out.append([0.0, 0.0, 0.0, 1.0])
        return out


class BrokenEmbedder:
    model = "fake-4"

    async def embed(self, texts: Sequence[str]) -> list[Sequence[float]]:
        raise EmbeddingError("down")


def grey_text(count: int = 10) -> tuple[str, list[str]]:
    ws = words(count)
    return " ".join(ws), ws


# --------------------------------------------------------------------------- configuration


def test_packaged_config_is_the_design_start_values():
    cfg = load_config()
    assert (cfg.r1.redundant_at, cfg.r1.new_at) == (0.60, 0.20)
    assert (cfg.r2.redundant_at, cfg.r2.new_at) == (0.82, 0.65)
    assert cfg.r2.window_tokens == 200 and cfg.r2.overlap == 0.5
    assert cfg.status == "startwerte" and cfg.calibrated_on is None
    assert cfg.r3.enabled is False


def test_no_threshold_literal_in_the_module():
    tree = ast.parse(MODULE.read_text(encoding="utf-8"))
    literals = sorted({n.value for n in ast.walk(tree) if isinstance(n, ast.Constant) and isinstance(n.value, float) and 0.02 < abs(n.value) < 0.98})
    assert literals == [], f"threshold-like numbers in the code: {literals}"


@pytest.mark.parametrize(
    "mutation",
    [
        lambda raw: raw["r1"].update(new_at=0.7),
        lambda raw: raw["r2"].update(new_at=0.9),
        lambda raw: raw["r1"].update(surprise=1),
        lambda raw: raw.update(unknown_section=1),
        lambda raw: raw["client_retrieval"]["tools"].append({"match": "([", "classes": ["lokal-offen"]}),
        lambda raw: raw["client_retrieval"].update(r1_redundant_delta=0.2),
        lambda raw: raw.update(status="kalibriert"),
        lambda raw: raw["r1"].pop("redundant_at"),
    ],
)
def test_invalid_configuration_is_refused(mutation):
    raw = yaml.safe_load(CONFIG.read_text(encoding="utf-8"))
    mutation(raw)
    with pytest.raises(RedundancyConfigError):
        parse_config(yaml.safe_dump(raw))


def test_calibrated_status_needs_a_basis():
    raw = yaml.safe_load(CONFIG.read_text(encoding="utf-8"))
    raw.update(status="kalibriert", calibrated_on="labelset 2026-12-20")
    assert parse_config(yaml.safe_dump(raw)).status == "kalibriert"


def test_config_file_is_read_from_a_path(tmp_path):
    path = tmp_path / "r.yaml"
    path.write_text(CONFIG.read_text(encoding="utf-8").replace("redundant_at: 0.60", "redundant_at: 0.75"), encoding="utf-8")
    assert load_config(path).r1.redundant_at == 0.75
    with pytest.raises(RedundancyConfigError):
        load_config(tmp_path / "missing.yaml")


def test_pyproject_ships_the_config():
    assert "redundancy.yaml" in (REPO_ROOT / "pyproject.toml").read_text(encoding="utf-8")


# --------------------------------------------------------------------------- R0


async def test_r0_ledger_and_chunk_mark():
    checker = RedundancyChecker()
    chunks = [chunk("src:a#1", "aaa"), chunk("src:b#1", "bbb"), chunk("src:c#1", "ccc")]
    messages = [msg("user", "Früher beigefügt: [src:b#1] Text"), msg("user", "Frage")]
    result = await checker.check(messages, chunks, ledger={"src:a#1"})
    by_id = {v.chunk_id: v for v in result.verdicts}
    assert (by_id["src:a#1"].stage, by_id["src:a#1"].reason, by_id["src:a#1"].inject) == ("R0", "ledger", False)
    assert (by_id["src:b#1"].stage, by_id["src:b#1"].reason, by_id["src:b#1"].inject) == ("R0", "mark-in-context", False)
    assert by_id["src:c#1"].inject is True
    assert [c.chunk_id for c in result.inject(chunks)] == ["src:c#1"]


async def test_a_bare_source_mark_does_not_silence_a_source():
    """The mark of a source (``offen:s``) says which source, not which passage: another chunk of it is still checked."""
    checker = RedundancyChecker()
    text, _ = grey_text(12)
    messages = [msg("user", "[Quelle: offen:s] etwas anderes über Wetter und Reisen")]
    result = await checker.check(messages, [chunk("s:doc#9", text)])
    assert result.verdicts[0].inject is True and result.verdicts[0].stage == "R1"


# --------------------------------------------------------------------------- R1


async def test_r1_verbatim_paste_is_redundant_and_unrelated_is_new():
    checker = RedundancyChecker()
    text = " ".join(f"{w} und {w[::-1]}x" for w in words(14))
    result = await checker.check([msg("user", "Hier der Text: " + text), msg("user", "Was gilt?")], [chunk("a#1", text)])
    v = result.verdicts[0]
    assert (v.inject, v.stage, v.reason) == (False, "R1", "verbatim")
    other, _ = grey_text(12)
    result = await checker.check([msg("user", "Wetter, Reisen, Hotels und Essen am Meer.")], [chunk("a#2", other)])
    assert (result.verdicts[0].inject, result.verdicts[0].reason) == (True, "novel")
    assert result.r1_mode == "fallback"  # no IDF table was given


async def test_r1_coverage_without_a_verbatim_run_and_the_grey_zone():
    text, ws = grey_text(10)
    chunks = [chunk("a#1", text)]
    checker = RedundancyChecker()

    def context(n: int) -> list[dict]:
        # the words are present but never next to each other: no verbatim run
        return [msg("user", " ".join(f"{w} nebenbei sagte man dazu viel." for w in ws[:n]))]

    covered = await checker.check(context(9), chunks)
    assert (covered.verdicts[0].inject, covered.verdicts[0].reason) == (False, "covered")
    novel = await checker.check(context(1), chunks)
    assert (novel.verdicts[0].inject, novel.verdicts[0].reason) == (True, "novel")
    grey = await checker.check(context(4), chunks)
    v = grey.verdicts[0]
    assert 0.2 < v.r1 < 0.6
    assert (v.inject, v.stage, v.reason) == (True, "DEFAULT", "grey-inject")


async def test_r1_with_idf_weights_rare_words_more():
    ws = words(6)
    text = " ".join(ws)
    df = {w: 1 for w in ws[:3]} | {w: 400 for w in ws[3:]}
    idf = IdfTable.from_document_frequencies(df, 500)
    checker = RedundancyChecker(idf=idf)
    rare_known = [msg("user", " ".join(f"{w} nebenbei." for w in ws[:3]))]
    common_known = [msg("user", " ".join(f"{w} nebenbei." for w in ws[3:]))]
    rare = await checker.check(rare_known, [chunk("a#1", text)])
    common = await checker.check(common_known, [chunk("a#1", text)])
    assert rare.r1_mode == "idf"
    # common words (idf below min_idf) are no informative terms; the chunk has too few terms for R1 to speak
    assert rare.verdicts[0].r1 is None and common.verdicts[0].r1 is None
    ws10 = words(10, seed=3)
    idf10 = IdfTable.from_document_frequencies({w: 1 for w in ws10}, 500)
    checker10 = RedundancyChecker(idf=idf10)
    r = await checker10.check([msg("user", " ".join(f"{w} nebenbei." for w in ws10[:9]))], [chunk("b#1", " ".join(ws10))])
    assert r.verdicts[0].r1 == pytest.approx(0.9)


async def test_numbers_and_citations_count_in_r1():
    text = "Nach § 823 Abs. 2 BGB gilt eine Frist von 14 Tagen und 30 Tagen sowie 45 Euro."
    ctx_all = [msg("user", "Nach § 823 BGB gelten 14 Tagen, 30 Tagen, 45 Euro, hmm.")]
    checker = RedundancyChecker()
    r = await checker.check(ctx_all, [chunk("a#1", text)])
    assert r.verdicts[0].r1 is not None and r.verdicts[0].r1 > 0.6
    r = await checker.check([msg("user", "Ganz andere Sache zum Wetter heute.")], [chunk("a#1", text)])
    assert r.verdicts[0].r1 is not None and r.verdicts[0].r1 < 0.2


async def test_r1_is_decided_before_r2_costs_anything():
    embedder = KeywordEmbedder()
    checker = RedundancyChecker(embedder=embedder)
    text = " ".join(f"{w} und {w[::-1]}x" for w in words(14))
    await checker.check([msg("user", text)], [chunk("a#1", text, vector=[1, 0, 0, 0], model="fake-4")])
    assert embedder.calls == []


# --------------------------------------------------------------------------- client retrieval


def tool_loop(tool_name: str, content: str, *, via_name_field: bool = False) -> list[dict]:
    call = {"id": "call_1", "type": "function", "function": {"name": tool_name, "arguments": "{}"}}
    tool = {"role": "tool", "tool_call_id": "call_1", "content": content}
    if via_name_field:
        tool = {"role": "tool", "name": tool_name, "content": content}
    return [msg("user", "Schlage nach."), {"role": "assistant", "content": None, "tool_calls": [call]}, tool]


def test_client_retrieval_is_recognised_by_tool_name_and_block():
    checker = RedundancyChecker()
    assert checker.client_classes(tool_loop("get_statute", "Text") + [msg("user", "Frage")]) == ("lokal-offen",)
    assert checker.client_classes(tool_loop("law_lookup", "Text", via_name_field=True)) == ("lokal-offen",)
    assert checker.client_classes(tool_loop("read_file", "Text")) == ()
    assert checker.client_classes(tool_loop("get_statute", "   ")) == ()
    assert checker.client_classes([msg("system", "<context>\nAuszug\n</context>"), msg("user", "Frage")]) == ("lokal-offen",)
    assert checker.client_classes([msg("system", "Hinweis"), msg("user", "Frage")]) == ()


def test_the_gateways_own_block_is_not_the_clients_retrieval():
    checker = RedundancyChecker()
    own = "[Referenzwissen, automatisch beigefügt]\n<context>\nx\n</context>\n[Ende Referenzwissen]\nFrage"
    assert checker.client_classes([msg("user", own)]) == ()


async def test_client_retrieval_lowers_the_r1_threshold():
    text, ws = grey_text(10)
    ctx = [msg("user", " ".join(f"{w} nebenbei sagte man dazu viel." for w in ws[:5]))]
    plain = await RedundancyChecker().check(ctx, [chunk("a#1", text)])
    assert plain.verdicts[0].r1 == pytest.approx(0.5)
    assert plain.verdicts[0].inject is True  # 0.5 is in the grey zone: injected
    brings = tool_loop("get_statute", "irgendein Ergebnis zum Thema") + ctx
    lowered = await RedundancyChecker().check(brings, [chunk("a#1", text)])
    assert lowered.client_classes == ("lokal-offen",)
    assert (lowered.verdicts[0].inject, lowered.verdicts[0].reason) == (False, "covered")  # 0.5 >= 0.60 - 0.10


async def test_skip_same_class_is_a_switch_and_off_by_default():
    text, _ = grey_text(10)
    messages = tool_loop("get_statute", "ein Ergebnis") + [msg("user", "Frage zu etwas ganz anderem")]
    off = await RedundancyChecker().check(messages, [chunk("a#1", text)])
    assert off.verdicts[0].inject is True
    cfg = with_config(client_retrieval={"skip_same_class": True})
    on = await RedundancyChecker(cfg).check(messages, [chunk("a#1", text), chunk("b#1", text, cls="lokal-lizenziert")])
    by_id = {v.chunk_id: v for v in on.verdicts}
    assert (by_id["a#1"].inject, by_id["a#1"].stage) == (False, "CLIENT")
    assert by_id["b#1"].inject is True  # another class is not skipped


# --------------------------------------------------------------------------- R2


def r2_setup(context_texts: list[str], chunk_vec: Sequence[float], *, model: str = "fake-4", chunk_model: str = "fake-4"):
    embedder = KeywordEmbedder(model)
    checker = RedundancyChecker(embedder=embedder)
    messages = [msg("user", t) for t in context_texts]
    # the chunk text shares no word with the context, so R1 stays silent (too few terms) and R2 decides
    return checker, embedder, messages, chunk("a#1", "zzz yyy", vector=chunk_vec, model=chunk_model)


async def test_r2_similar_novel_and_grey():
    filler = "Das ist ein längerer Satz mit genügend Wörtern für ein Fenster."
    for text, vector, inject, reason in [
        ("ALPHA " + filler, [1, 0, 0, 0], False, "similar"),
        ("BETA " + filler, [1, 0, 0, 0], True, "novel"),
        ("MIX " + filler, [1, 0, 0, 0], True, "grey-inject"),
    ]:
        checker, _, messages, c = r2_setup([text], vector)
        result = await checker.check(messages, [c])
        v = result.verdicts[0]
        assert (v.inject, v.reason) == (inject, reason), v
        assert v.r2 is not None


async def test_r2_needs_matching_vectors():
    filler = "Das ist ein längerer Satz mit genügend Wörtern für ein Fenster."
    checker, embedder, messages, c = r2_setup(["ALPHA " + filler], [1, 0, 0, 0], chunk_model="other-model")
    result = await checker.check(messages, [c])
    assert embedder.calls == []  # nothing is embedded for a chunk whose vector cannot be compared
    assert (result.verdicts[0].inject, result.verdicts[0].stage) == (True, "DEFAULT")
    no_vector = chunk("a#2", "zzz yyy")
    result = await checker.check(messages, [no_vector])
    assert result.verdicts[0].r2 is None and result.verdicts[0].inject is True


async def test_a_failing_embedder_means_inject_not_an_error():
    checker = RedundancyChecker(embedder=BrokenEmbedder())
    c = chunk("a#1", "zzz yyy", vector=[1, 0, 0, 0], model="fake-4")
    result = await checker.check([msg("user", "Das ist ein längerer Satz mit genügend Wörtern für ein Fenster.")], [c])
    assert result.verdicts[0].inject is True and result.verdicts[0].stage == "DEFAULT"
    assert result.errors == ("EmbeddingError",)


async def test_context_windows_cover_all_messages_and_tool_results():
    filler = "Das ist ein längerer Satz mit genügend Wörtern für ein Fenster."
    checker, _, _, c = r2_setup([], [1, 0, 0, 0])
    messages = tool_loop("read_file", "ALPHA " + filler)  # similar text only inside a tool result
    result = await checker.check(messages + [msg("user", "Frage")], [c])
    assert (result.verdicts[0].inject, result.verdicts[0].reason) == (False, "similar")


# --------------------------------------------------------------------------- R3


async def test_r3_decides_the_grey_zone_only_when_enabled():
    filler = "Das ist ein längerer Satz mit genügend Wörtern für ein Fenster."
    embedder = KeywordEmbedder()
    pairs: list = []

    class Reranker:
        async def score(self, batch):
            pairs.extend(batch)
            return [0.9 for _ in batch]

    messages = [msg("user", "MIX " + filler)]
    c = chunk("a#1", "zzz yyy", vector=[1, 0, 0, 0], model="fake-4")
    off = RedundancyChecker(embedder=embedder, reranker=Reranker())
    assert (await off.check(messages, [c])).verdicts[0].stage == "DEFAULT"  # r3.enabled is false
    on = RedundancyChecker(with_config(r3={"enabled": True, "redundant_at": 0.5}), embedder=embedder, reranker=Reranker())
    v = (await on.check(messages, [c])).verdicts[0]
    assert (v.inject, v.stage, v.r3) == (False, "R3", 0.9)
    assert len(pairs) == 1 and pairs[0][1] == "zzz yyy"  # one batch, (window, chunk)
    low = RedundancyChecker(with_config(r3={"enabled": True, "redundant_at": 0.95}), embedder=embedder, reranker=Reranker())
    assert (await low.check(messages, [c])).verdicts[0].inject is True


async def test_r3_without_r2_uses_the_best_lexical_window():
    ws = words(8)
    text = " ".join(ws)
    seen: list = []

    class Reranker:
        async def score(self, batch):
            seen.extend(batch)
            return [0.0 for _ in batch]

    cfg = with_config(r3={"enabled": True, "redundant_at": 0.5})
    checker = RedundancyChecker(cfg, reranker=Reranker())
    messages = [msg("user", "Wetter und Reisen mit genügend Wörtern im Text hier."), msg("user", " ".join(f"{w} nebenbei sagte man." for w in ws[:4]))]
    r = await checker.check(messages, [chunk("a#1", text)])
    assert r.verdicts[0].inject is True and ws[0] in seen[0][0]


# --------------------------------------------------------------------------- the cache


def test_split_windows():
    text = " ".join(str(i) for i in range(100))
    assert split_windows("eins zwei", window_words=10, hop_words=5, min_words=5) == []
    assert split_windows(" ".join(str(i) for i in range(8)), window_words=10, hop_words=5, min_words=5) == [" ".join(str(i) for i in range(8))]
    wins = split_windows(text, window_words=40, hop_words=20, min_words=5)
    assert all(len(w.split()) == 40 for w in wins)
    assert wins[0].startswith("0 ") and wins[-1].endswith(" 99")
    assert len(wins) == 4  # starts at 0, 20, 40, then the last window ends at the text end


def test_normalize_and_cosine():
    a, b = normalize([3, 4]), normalize([4, 3])
    assert cosine(a, a) == pytest.approx(1.0, abs=1e-6)
    assert cosine(a, b) == pytest.approx(0.96, abs=1e-6)
    assert cosine(a, normalize([1, 0, 0])) == 0.0  # different dimension: never compared
    assert cosine(normalize([0, 0]), a) == 0.0


async def test_only_new_messages_are_embedded():
    filler = "Das ist ein längerer Satz mit genügend Wörtern für ein Fenster."
    embedder = KeywordEmbedder()
    checker = RedundancyChecker(embedder=embedder)
    c = chunk("a#1", "zzz yyy", vector=[1, 0, 0, 0], model="fake-4")
    base = [msg("system", "Sachlicher Assistent mit genügend Wörtern im Text hier."), msg("user", "ALPHA " + filler), msg("user", "Und jetzt? " + filler)]
    first = await checker.check(base, [c])
    assert first.embedded == 3 and first.reused == 0 and len(embedder.calls) == 1
    second = await checker.check(base + [msg("assistant", "Eine neue Antwort mit genügend Wörtern im Text hier.")], [c])
    assert second.embedded == 1 and second.reused == 3  # only the new message goes to the service
    assert len(embedder.calls) == 2 and len(embedder.calls[1]) == 1
    third = await checker.check(base, [c])
    assert third.embedded == 0 and third.reused == 3 and len(embedder.calls) == 2


async def test_cache_is_keyed_by_content_hash_and_model():
    cache = EmbeddingCache(max_entries=2)
    a, b = KeywordEmbedder("m1"), KeywordEmbedder("m2")
    from gateway.stages.inject.embed_cache import Window

    w = Window("ALPHA ein Text", content_hash("ALPHA ein Text"))
    await cache.vectors_for(a, [w, w])
    assert len(a.calls) == 1 and len(a.calls[0]) == 1  # the same text twice is embedded once
    await cache.vectors_for(b, [w])
    assert len(b.calls) == 1  # another model never reuses a vector
    await cache.vectors_for(a, [w])
    assert len(a.calls) == 1
    for i in range(3):  # the bound limits memory
        t = f"Text {i} mit genug Wörtern"
        await cache.vectors_for(a, [Window(t, content_hash(t))])
    assert len(cache) <= 2


async def test_embedder_returning_the_wrong_count_is_an_error_that_check_absorbs():
    class Short:
        model = "fake-4"

        async def embed(self, texts):
            return [[1.0, 0.0, 0.0, 0.0]] * (len(texts) - 1)

    checker = RedundancyChecker(embedder=Short())
    c = chunk("a#1", "zzz yyy", vector=[1, 0, 0, 0], model="fake-4")
    messages = [msg("user", "Das ist ein längerer Satz mit genügend Wörtern für ein Fenster."), msg("user", "Noch ein ganz anderer Satz mit genug Wörtern drin.")]
    r = await checker.check(messages, [c])
    assert r.verdicts[0].inject is True and r.errors == ("EmbeddingError",)


# --------------------------------------------------------------------------- invariants


async def test_the_check_only_answers_inject_or_skip_for_the_chunks_it_got():
    checker = RedundancyChecker()
    chunks = [chunk(f"a#{i}", " ".join(words(10, seed=i)), cls=cls) for i, cls in enumerate(["lokal-offen", "lokal-lizenziert", "extern-gecacht"])]
    result = await checker.check([msg("user", "Ganz andere Sache.")], chunks)
    assert [v.chunk_id for v in result.verdicts] == [c.chunk_id for c in chunks]
    assert result.inject(chunks) == chunks  # the chunks come back untouched, class included
    assert [c.source_class for c in result.inject(chunks)] == ["lokal-offen", "lokal-lizenziert", "extern-gecacht"]


async def test_a_redundant_chunk_of_any_class_is_skipped_never_unlocked():
    text = " ".join(f"{w} und {w[::-1]}x" for w in words(14))
    checker = RedundancyChecker()
    for cls in ("lokal-offen", "lokal-lizenziert", "extern-gecacht"):
        r = await checker.check([msg("user", text)], [chunk("a#1", text, cls=cls)])
        assert r.verdicts[0].inject is False


async def test_log_fields_carry_no_text():
    text = " ".join(f"{w} und {w[::-1]}x" for w in words(14))
    checker = RedundancyChecker()
    r = await checker.check([msg("user", text)], [chunk("secret-chunk-id#1", text)])
    dumped = json.dumps(r.log_fields())
    assert text.split()[0] not in dumped and "secret-chunk-id" not in dumped
    assert r.log_fields()["redundancy_skip"] == 1


async def test_empty_and_odd_input_does_not_raise():
    checker = RedundancyChecker()
    assert (await checker.check([], [])).verdicts == ()
    r = await checker.check([None, 3, {"role": "user"}, {"role": "user", "content": None}], [chunk("a#1", "")])
    assert r.verdicts[0].inject is True
    r = await checker.check([msg("user", "text")], [chunk("", "ein Satz mit einigen Wörtern darin")])
    assert r.verdicts[0].inject is True


def test_decide_is_pure_and_the_default_is_inject():
    cfg = load_config()
    f = Features(chunk("a#1", "x"), r1=0.4)
    assert decide(f, cfg).inject is True and decide(f, cfg).stage == "DEFAULT"
    assert r1_step(Features(chunk("a#1", "x"), r1=0.4), cfg, client=False) is None
    assert r1_step(Features(chunk("a#1", "x"), r1=0.55), cfg, client=True) == (False, "covered")
    assert r1_step(Features(chunk("a#1", "x"), r1=0.55), cfg, client=False) is None


async def test_speed_targets_without_service():
    """Design target: p50 < 20 ms and p95 < 150 ms without R3 and planner. R0 and R1 with warm digests, 8 000 tokens."""
    rng = random.Random(5)
    vocab = words(300, seed=9)
    texts = [" ".join(rng.choice(vocab) for _ in range(90)) for _ in range(70)]
    messages = [msg("system", "Sachlicher Assistent.")] + [msg("user" if i % 2 == 0 else "assistant", t) for i, t in enumerate(texts)]
    chunks = [chunk(f"c#{i}", " ".join(rng.choice(vocab) for _ in range(120))) for i in range(8)]
    checker = RedundancyChecker()
    await checker.check(messages, chunks)  # the earlier steps of the loop
    samples = []
    for step in range(30):
        started = time.perf_counter()
        await checker.check(messages + [msg("tool", f"Ergebnis {step}")], chunks)
        samples.append((time.perf_counter() - started) * 1000)
    samples.sort()
    assert samples[len(samples) // 2] < 20 and samples[int(len(samples) * 0.95)] < 150


# --------------------------------------------------------------------------- embedding service client


class _EmbedHandler(BaseHTTPRequestHandler):
    mode = "ok"
    seen: list = []

    def do_POST(self):  # noqa: N802
        body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        type(self).seen.append((self.path, body, self.headers.get("Authorization")))
        if type(self).mode == "error":
            self.send_response(500)
            self.end_headers()
            return
        data = [{"index": i, "embedding": [float(i + 1), 0.0, 1.0]} for i in reversed(range(len(body["input"])))]
        payload = json.dumps({"data": data}).encode()
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(payload)))
        self.end_headers()
        self.wfile.write(payload)

    def log_message(self, *args):  # silence
        pass


@pytest.fixture
def embed_server():
    _EmbedHandler.mode, _EmbedHandler.seen = "ok", []
    server = ThreadingHTTPServer(("127.0.0.1", 0), _EmbedHandler)
    assert server.server_address[1] not in RESERVED_PORTS
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    yield f"http://127.0.0.1:{server.server_address[1]}"
    server.shutdown()
    server.server_close()


async def test_http_embedder_posts_to_the_local_service_and_restores_order(embed_server):
    async with HttpEmbedder(embed_server, "embeddinggemma-300m", api_key="k-test") as embedder:
        vectors = await embedder.embed(["eins", "zwei"])
    assert vectors[0][0] == 1.0 and vectors[1][0] == 2.0  # answered in reverse, returned by index
    path, body, auth = _EmbedHandler.seen[0]
    assert path == "/v1/embeddings" and body == {"model": "embeddinggemma-300m", "input": ["eins", "zwei"]}
    assert auth == "Bearer k-test"


async def test_http_embedder_errors_are_embedding_errors(embed_server):
    _EmbedHandler.mode = "error"
    async with HttpEmbedder(embed_server, "m") as embedder:
        with pytest.raises(EmbeddingError):
            await embedder.embed(["x"])
    async with HttpEmbedder("http://127.0.0.1:9", "m") as dead:
        with pytest.raises(EmbeddingError):
            await dead.embed(["x"])


def test_http_embedder_refuses_external_targets():
    for url in ("https://api.example.com", "http://8.8.8.8:8080"):
        with pytest.raises(ExternalTargetError):
            HttpEmbedder(url, "m")


# --------------------------------------------------------------------------- label set


@pytest.fixture(scope="module")
def records():
    return build_labelset.load(LABELSET)


def test_labelset_follows_t4(records):
    counts = {}
    for r in records:
        counts[r["group"]] = counts.get(r["group"], 0) + 1
    assert counts == {"new-concept": 100, "in-context": 80, "in-ledger": 40, "no-concept": 80}
    assert len({r["id"] for r in records}) == 300
    for r in records:
        ids = {c["chunk_id"] for c in r["candidates"]}
        assert set(r["expect"]) == ids and set(r["expect"].values()) <= {"inject", "skip"}
        assert r["messages"] and r["messages"][-1]["role"] == "user"
        if r["group"] == "no-concept":
            assert not r["candidates"]
        if r["group"] == "in-ledger":
            assert any(cid in r["ledger"] or any(cid in json.dumps(m) for m in r["messages"]) for cid in ids)
        if r["group"] == "new-concept":
            assert all(v == "inject" for v in r["expect"].values())


def test_labelset_is_synthetic_and_open_only(records):
    assert {c["class"] for r in records for c in r["candidates"]} == {"lokal-offen"}
    assert {c["source"] for r in records for c in r["candidates"]} == {"synth-offen"}


def test_labelset_is_reproducible(records):
    assert build_labelset.build() == records


def test_corpus_file_option_builds_the_same_structure(tmp_path):
    lines = []
    rng = random.Random(2)
    for t in range(14):
        for n in (1, 2):
            text = " ".join(rng.choice(words(60, seed=11)) + "." if i % 9 == 8 else rng.choice(words(60, seed=11)) for i in range(60))
            lines.append(json.dumps({"chunk_id": f"pub:{t}#{n}", "title": f"Thema{t}", "text": text, "source": "pub", "class": "lokal-offen"}))
    path = tmp_path / "corpus.jsonl"
    path.write_text("\n".join(lines), encoding="utf-8")
    built = build_labelset.build(7, path)
    assert len(built) == 300 and {c["source"] for r in built for c in r["candidates"]} == {"pub"}


# --------------------------------------------------------------------------- calibration harness


def test_wilson_bound_and_split():
    assert cal.wilson_upper(0, 0) == 0.0
    assert cal.wilson_upper(0, 100) == pytest.approx(0.037, abs=0.002)
    assert cal.wilson_upper(5, 100) > 0.05
    ids = [f"c{i:03d}" for i in range(300)]
    train = [i for i in ids if cal.is_train(i)]
    assert 180 < len(train) < 240 and train == [i for i in ids if cal.is_train(i)]


@pytest.fixture(scope="module")
def measured(records):
    import asyncio

    idf = cal.build_idf(records)
    checker = RedundancyChecker(idf=idf, embedder=HashingEmbedder())
    items, no_candidates = asyncio.run(cal.measure_all(records, checker))
    novelty_checker = cal.build_novelty(records, idf)
    novelty = {r["id"]: novelty_checker.assess(r["messages"], allowed_classes=("lokal-offen",)).proceed for r in no_candidates}
    return items, novelty, len(no_candidates)


def test_harness_runs_end_to_end_on_the_label_set(measured):
    items, novelty, n_no_concept = measured
    assert len(items) == 220 and len(novelty) == n_no_concept == 80
    cfg = load_config()
    s = cal.score(items, novelty, cfg, r3_available=False, detail=True)
    assert s["chunks_should_inject"] + s["chunks_should_skip"] == sum(len(i.chunks) for i in items)
    assert s["no_concept_conversations"] == 80
    # self-test of the harness with the stand-in embedder and the packaged start values (not a calibration)
    assert s["false_skip_rate"] <= cal.MAX_FALSE_SKIP and s["false_inject_rate"] <= cal.MAX_FALSE_INJECT
    assert set(s["by_stage"]) <= {"R0", "R1", "R2", "R3", "CLIENT", "DEFAULT"}
    assert s["by_group"]["in-ledger"]["wrong"] == 0  # R0 is exact


def test_the_client_class_rule_costs_recall_on_foreign_retrieval(measured):
    """Why ``skip_same_class`` is off: with it on, new topics are suppressed after any retrieval tool ran."""
    items, novelty, _ = measured
    on = cal.score(items, novelty, with_config(client_retrieval={"skip_same_class": True}), r3_available=False)
    off = cal.score(items, novelty, load_config(), r3_available=False)
    assert on["false_skip_rate"] > cal.MAX_FALSE_SKIP >= off["false_skip_rate"]


def test_sweep_chooses_within_the_train_limits(measured):
    items, novelty, _ = measured
    train = [i for i in items if cal.is_train(i.record["id"])]
    nov = {k: v for k, v in novelty.items() if cal.is_train(k)}
    rows = cal.sweep(train, nov, load_config(), r3_available=False)
    assert len(rows) > 1000
    best = cal.choose(rows, load_config())
    assert best is not None and best["false_skip_rate"] <= cal.TRAIN_FALSE_SKIP
    assert cal.choose([dict(r, false_skip_rate=0.5) for r in rows], load_config()) is None


def test_a_standin_run_can_never_write_a_calibrated_config():
    text = cal.proposal_yaml(load_config(), standin=True, labelset="x")
    assert "Attrappe" in text.splitlines()[0]
    assert parse_config(text).status == "startwerte"
    real = cal.proposal_yaml(load_config(), standin=False, labelset="labelset.jsonl")
    parsed = parse_config(real)
    assert parsed.status == "kalibriert" and parsed.calibrated_on.startswith("labelset.jsonl")


def test_measures_by_form_and_machine_note(measured):
    items, _, _ = measured
    by_form = cal.measures_by_form(items)
    assert by_form["in-context/verbatim-paste"]["run_share"]["median"] == 1.0
    assert by_form["new-concept/plain"]["run_share"]["max"] == 0.0
    note = cal.machine()["note"]
    assert "Zielknoten" in note


async def test_latency_report_has_the_scenarios(records):
    sample = [r for r in records if r["candidates"]][:6]
    idf = cal.build_idf(records)
    embedder = HashingEmbedder()
    out = await cal.latency(sample, lambda: RedundancyChecker(idf=idf, embedder=embedder), embedder)
    assert {"cold", "warm"} <= set(out)
    for scenario in ("cold", "warm"):
        assert {"r0", "client", "r1", "r2", "r2_embed", "r3", "total"} <= set(out[scenario])
    assert out["warm"]["embedded_windows"]["p50"] <= out["cold"]["embedded_windows"]["p50"] + 1


async def test_standin_reranker_scores_overlap():
    scores = await OverlapReranker().score([("alpha beta gamma delta", "alpha beta gamma delta"), ("etwas ganz anderes", "alpha beta gamma delta")])
    assert scores[0] == 1.0 and scores[1] == 0.0
