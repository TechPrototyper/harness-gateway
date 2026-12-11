"""AP-13: router v1, the decision model, its training and evaluation harness, and its shadow wiring.

Everything here runs on the synthetic corpus (``eval/route/synthetic.py``) and on stand-ins for the
encoder: no real prompt, no real model file, no network. What this proves is the *pipeline*. What the
trained model is worth on real data is not tested here; it is an open item (docs/router-modell.md).
"""

from __future__ import annotations

import dataclasses
import json
import os
import re
import stat
import tempfile
import time
from pathlib import Path

import numpy as np
import pytest
import yaml

from eval.route import evaluate as ev
from eval.route import replay as replay_module
from eval.route.build_dataset import build, build_items, load_manifest
from eval.route.dataset import (
    DatasetError,
    Item,
    assert_placement,
    read_items,
    weak_label,
    write_items,
)
from eval.route.synthetic import synthetic_items
from eval.route.train import (
    TrainConfig,
    choose_abstain_threshold,
    cross_validate,
    embed,
    expected_calibration_error,
    fit_temperature,
    group_splits,
    nll_of,
    binary_nll,
    render_report,
    train,
)
from gateway.config import parse_policy_text
from gateway.stages.route.dominance import CLASSES, load_dominance
from gateway.stages.route.features import Features, extract_features
from gateway.stages.route.model import (
    LATENCY_BUDGET_P95_MS,
    PROBE_TEXT,
    STRUCT_NAMES,
    STRUCTURAL_CLASSES,
    HashingEncoder,
    ModelError,
    OnnxEncoder,
    RouterModel,
    build_vector,
    extract_texts,
    load_encoder,
    measure_latency,
    merge_class,
    read_model,
    stack_vectors,
    structural_vector,
)
from tests.test_route import SHADOW, POLICY, proven_code_table
from tests.test_transport_passthrough import post

ARM_DATA = Path(__file__).resolve().parent.parent / "eval" / "route" / "data" / "arms_per_item.json"

TABLE = load_dominance()
REPO_ROOT = Path(__file__).resolve().parent.parent
MARKER = "ZEBRA-QUOKKA-4711"


def body_of(text: str, *, system: str | None = None, model: str = "local-main", **extra) -> bytes:
    messages = ([{"role": "system", "content": system}] if system else []) + [{"role": "user", "content": text}]
    return json.dumps({"model": model, "stream": False, "messages": messages, **extra}, ensure_ascii=False).encode()


@pytest.fixture(scope="module")
def trained(tmp_path_factory):
    items = synthetic_items(30)
    result = train(items, HashingEncoder(256), TrainConfig(version="test-1"))
    path = tmp_path_factory.mktemp("router-model") / "router-model.npz"
    result.model.save(path)
    return result, path, items


def sample_text(items: list[Item], cls: str) -> str:
    return next(i.text for i in items if i.cls == cls)


# --------------------------------------------------------------------------- encoders and vectors


def test_the_hashing_encoder_is_deterministic_unit_length_and_text_sensitive():
    a, b = HashingEncoder(256), HashingEncoder(256)
    texts = ["Die Frist beträgt drei Jahre.", "The deadline is three years.", ""]
    ea, eb = a.encode(texts), b.encode(texts)
    assert ea.shape == (3, 256) and ea.dtype == np.float32
    assert np.array_equal(ea, eb)  # across instances (crc32, not Python's salted hash)
    assert np.allclose(np.linalg.norm(ea[:2], axis=1), 1.0, atol=1e-5)
    assert not ea[2].any()  # empty text is the zero vector, not NaN
    assert float(ea[0] @ ea[1]) < 0.5 < float(ea[0] @ ea[0])
    assert a.encode([]).shape == (0, 256) and a.encoder_id == "hashing:256"


def test_the_structural_vector_follows_the_documented_order():
    feats = Features(
        parsed=True, tokens_est=99, turns=3, tools=2, response_format="json_schema", images=1, videos=0,
        code_share=0.5, language="de", effort="high", stream=True,
    )
    vec = dict(zip(STRUCT_NAMES, structural_vector(feats).tolist()))
    assert vec["tools_present"] == 1.0 and vec["format_json_schema"] == 1.0 and vec["format_json_object"] == 0.0
    assert vec["lang_de"] == 1.0 and vec["lang_en"] == 0.0 and vec["code_share"] == pytest.approx(0.5)
    assert vec["log_tokens"] == pytest.approx(np.log1p(99), rel=1e-5) and vec["stream"] == 1.0
    assert len(structural_vector(Features(parsed=False))) == len(STRUCT_NAMES)  # never raises


def test_text_extraction_takes_the_last_user_turn_and_all_system_messages():
    body = json.dumps({"messages": [
        {"role": "system", "content": "S1"},
        {"role": "user", "content": "first"},
        {"role": "assistant", "content": "answer"},
        {"role": "developer", "content": "S2"},
        {"role": "user", "content": [{"type": "text", "text": "last "}, {"type": "image_url", "image_url": {"url": "data:x"}}, {"type": "text", "text": "turn"}]},
    ]}).encode()
    assert extract_texts(body) == ("last turn", "S1\nS2")
    assert extract_texts(b"not json") == ("", "") and extract_texts(b"[1]") == ("", "")


def test_training_and_inference_build_the_same_vector(trained):
    result, _, items = trained
    model = result.model
    item = items[7]
    user = model.encoder.encode([item.text])
    system = model.encoder.encode([item.system])
    batch = stack_vectors(model.heads.struct_mean, model.heads.struct_std, [item.features], user, system)[0]
    single = build_vector(model.heads, item.features, np.concatenate([user, system]))
    assert np.allclose(batch, single) and np.allclose(single, model.vector(item.features, item.text, item.system))


# --------------------------------------------------------------------------- the model file


def test_a_saved_model_loads_and_predicts_identically(trained):
    result, path, items = trained
    loaded = RouterModel.load(path)
    for item in items[::37]:
        a = result.model.predict(item.features, item.text, item.system)
        b = loaded.predict(item.features, item.text, item.system)
        assert (a.cls, a.top_cls, a.domain) == (b.cls, b.top_cls, b.domain)
        assert a.confidence == pytest.approx(b.confidence) and a.refusal_risk == pytest.approx(b.refusal_risk)
    assert loaded.meta.version == "test-1" and loaded.meta.encoder == "hashing:256"


def test_the_file_loads_without_pickle(trained):
    _, path, _ = trained
    with np.load(path, allow_pickle=False) as archive:  # would raise on an object array
        assert "header" in archive.files and archive["header"].dtype.kind == "U"


def test_a_different_encoder_is_refused(trained):
    _, path, _ = trained
    with pytest.raises(ModelError, match="trained with encoder"):
        RouterModel.load(path, HashingEncoder(128))

    class Shifted(HashingEncoder):
        """Same id and dimension, different vectors: the probe must catch it."""

        def encode(self, texts):
            return np.roll(super().encode(texts), 3, axis=1)

    with pytest.raises(ModelError, match="probe vector"):
        RouterModel.load(path, Shifted(256))


def test_damaged_or_foreign_files_are_refused(trained, tmp_path):
    _, path, _ = trained
    with pytest.raises(ModelError):
        RouterModel.load(tmp_path / "missing.npz")
    (tmp_path / "junk.npz").write_bytes(b"not an archive")
    with pytest.raises(ModelError):
        RouterModel.load(tmp_path / "junk.npz")
    with np.load(path, allow_pickle=False) as archive:
        arrays = {name: archive[name] for name in archive.files}
    broken = dict(arrays)
    broken["cls_w"] = arrays["cls_w"].copy()
    broken["cls_w"][0, 0] = np.nan
    np.savez(tmp_path / "nan.npz", **broken)
    with pytest.raises(ModelError, match="non-finite"):
        read_model(tmp_path / "nan.npz")
    header = json.loads(str(arrays["header"]))
    for key, value, message in (("format", 99, "not supported"), ("cls_temperature", -1.0, "positive")):
        np.savez(tmp_path / f"{key}.npz", **{**arrays, "header": np.array(json.dumps({**header, key: value}))})
        with pytest.raises(ModelError, match=message):
            read_model(tmp_path / f"{key}.npz")


def test_prediction_abstains_below_the_threshold_and_logs_no_text(trained):
    result, _, items = trained
    model = result.model
    text = sample_text(items, "science_reasoning")
    sure = model.predict(extract_features(body_of(text)), text, "")
    assert not sure.abstained and sure.cls == "science_reasoning" and sum(sure.probabilities.values()) == pytest.approx(1.0)
    shy = RouterModel(model.heads, dataclasses.replace(model.meta, abstain_threshold=1.01), model.encoder)
    unsure = shy.predict(extract_features(body_of(text)), text, "")
    assert unsure.abstained and unsure.cls is None and unsure.top_cls == "science_reasoning"
    view = json.dumps(unsure.log_view())
    assert text[:20] not in view and set(unsure.log_view()) >= {"class", "confidence", "abstained", "refusal_risk", "domain"}


def test_the_refusal_head_separates_the_stand_in_classes(trained):
    result, _, items = trained
    model = result.model
    risky = [model.predict(i.features, i.text, i.system) for i in items if i.cls == "refusal_risk"][:10]
    safe = [model.predict(i.features, i.text, i.system) for i in items if i.group == "gen-a"][:10]
    assert all(p.refusal_high for p in risky) and not any(p.refusal_high for p in safe)


def test_structural_classes_win_and_an_abstaining_model_leaves_v0_alone(trained):
    model = trained[0].model
    text = sample_text(trained[2], "function_code")
    pred = model.predict(extract_features(body_of(text)), text, "")
    assert pred.cls == "function_code"
    for structural in STRUCTURAL_CLASSES:
        assert merge_class(structural, pred) == structural
    assert merge_class("general", pred) == "function_code"
    assert merge_class("general", dataclasses.replace(pred, cls=None, abstained=True)) == "general"


# --------------------------------------------------------------------------- the ONNX encoder (stand-in session)


class FakeTokenizer:
    def __init__(self):
        self.max_length = None

    def enable_truncation(self, max_length):
        self.max_length = max_length

    def enable_padding(self):
        pass

    def encode_batch(self, texts):
        out = []
        for text in texts:
            words = text.split()[: self.max_length]
            ids = [1 + (len(w) % 5) for w in words] or [0]
            out.append(type("E", (), {"ids": ids, "attention_mask": [1] * len(ids)})())
        width = max(len(e.ids) for e in out)
        for e in out:
            pad = width - len(e.ids)
            e.ids, e.attention_mask = e.ids + [0] * pad, e.attention_mask + [0] * pad
        return out


class FakeSession:
    """Token embeddings from a fixed table; records the inputs it was fed."""

    def __init__(self, names=("input_ids", "attention_mask", "token_type_ids"), pooled=False):
        self.names, self.pooled, self.fed = names, pooled, []

    def get_inputs(self):
        return [type("I", (), {"name": n})() for n in self.names]

    def run(self, _outputs, feeds):
        self.fed.append(sorted(feeds))
        ids = feeds["input_ids"]
        table = np.arange(6 * 4, dtype=np.float32).reshape(6, 4)
        tokens = table[ids]
        return [tokens[:, 0, :] if self.pooled else tokens]


def test_the_onnx_encoder_mean_pools_over_the_mask_and_normalises():
    session = FakeSession()
    encoder = OnnxEncoder(session=session, tokenizer=FakeTokenizer(), max_length=8, encoder_id="onnx:fake")
    vectors = encoder.encode(["aa bbb c", "dd"])
    assert vectors.shape == (2, 4) and encoder.dim == 4 and encoder.encoder_id == "onnx:fake"
    assert np.allclose(np.linalg.norm(vectors, axis=1), 1.0, atol=1e-5)
    # padding must not leak into the short text: it equals its own mean over two real tokens only
    alone = encoder.encode(["dd"])[0]
    assert np.allclose(vectors[1], alone, atol=1e-6)
    assert all(feeds == ["attention_mask", "input_ids", "token_type_ids"] for feeds in session.fed)


def test_the_onnx_encoder_feeds_only_the_inputs_the_graph_declares_and_accepts_pooled_output():
    session = FakeSession(names=("input_ids", "attention_mask"), pooled=True)
    encoder = OnnxEncoder(session=session, tokenizer=FakeTokenizer(), prefix="query: ")
    assert encoder.encode(["x y"]).shape == (1, 4)
    assert all("token_type_ids" not in feeds for feeds in session.fed)


def test_the_onnx_encoder_needs_local_files_and_never_downloads(tmp_path):
    with pytest.raises(ModelError, match="needs a model directory"):
        OnnxEncoder()
    with pytest.raises(ModelError, match="missing"):
        OnnxEncoder(tmp_path)
    with pytest.raises(ModelError, match="onnx encoder spec needs a directory"):
        load_encoder("onnx:")
    with pytest.raises(ModelError, match="unknown encoder"):
        load_encoder("https://example.invalid/model")
    assert load_encoder("hashing").dim == 512 and load_encoder("hashing:64").dim == 64


def test_a_model_trained_on_an_injected_encoder_can_be_checked_against_it(tmp_path):
    items = synthetic_items(12)
    encoder = OnnxEncoder(session=FakeSession(), tokenizer=FakeTokenizer(), max_length=64, encoder_id="onnx:fake")
    result = train(items, encoder, TrainConfig(version="onnx-stand-in"))
    path = tmp_path / "m.npz"
    result.model.save(path)
    with pytest.raises(ModelError, match="handed in"):
        RouterModel.load(path)  # only the hashing baseline loads without being given its encoder
    assert RouterModel.load(path, encoder).meta.encoder == "onnx:fake"


# --------------------------------------------------------------------------- latency


def test_latency_measurement_reports_percentiles_against_the_budget(trained):
    model = trained[0].model
    bodies = [body_of(i.text, system=i.system) for i in trained[2][:20]]
    lat = measure_latency(model, bodies, repeats=2)
    assert lat.n == 40 and 0 < lat.p50_ms <= lat.p95_ms <= lat.max_ms
    assert lat.budget_ms == LATENCY_BUDGET_P95_MS == 30.0
    # the hashing baseline is a different class of cost than the ONNX encoder: far below the budget,
    # and not a statement about the real model (docs/router-modell.md)
    assert lat.within_budget
    with pytest.raises(ValueError):
        measure_latency(model, [])

    class Slow(HashingEncoder):
        def encode(self, texts):
            time.sleep(0.004)
            return super().encode(texts)

    slow = RouterModel(model.heads, model.meta, Slow(256))
    assert not dataclasses.replace(measure_latency(slow, bodies[:5], warmup=0), budget_ms=1.0).within_budget


# --------------------------------------------------------------------------- dataset and builder


def write_jsonl(path: Path, rows: list[dict]) -> None:
    path.write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in rows) + "\n", encoding="utf-8")


def make_sources(base: Path, *, sensitive: bool = False) -> Path:
    write_jsonl(base / "sci.jsonl", [{"id": f"s{i}", "text": f"Frage {i} {MARKER}"} for i in range(4)])
    write_jsonl(base / "traffic.jsonl", [
        {"id": "t0", "messages": [{"role": "user", "content": f"hallo {MARKER}"}], "model": "local-main"},
        {"id": "t1", "messages": [{"role": "user", "content": "hi"}], "tools": [{"type": "function", "function": {"name": "f"}}]},
        {"id": "t2", "messages": [{"role": "user", "content": "json bitte"}], "response_format": {"type": "json_object"}},
    ])
    (base / "arms.json").write_text(json.dumps({"benchmarks": {"sci": {"items": {"A": [1, 1, 0, 1], "C": [1, 0, 0, 1]}}}}), encoding="utf-8")
    manifest = {"version": 1, "sources": [
        {"name": "sci", "group": "sci", "path": "sci.jsonl", "class": "science_reasoning", "domain": "natur", "knowledge": 1,
         "arms": {"file": "arms.json", "benchmark": "sci"}},
        {"name": "traffic", "group": "shadow", "path": "traffic.jsonl", "class": "weak", "sensitive": sensitive},
    ]}
    (base / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
    return base / "manifest.json"


def test_the_builder_joins_arms_labels_weakly_and_lets_hand_labels_win(tmp_path):
    manifest = make_sources(tmp_path)
    items = build_items(load_manifest(manifest), tmp_path, {"shadow/t0": "function_code"})
    by_id = {i.id: i for i in items}
    assert by_id["s2"].arms == {"A": 0, "C": 0} and by_id["s0"].label_source == "benchmark" and by_id["s0"].knowledge == 1
    assert (by_id["t1"].cls, by_id["t1"].label_source) == ("tool_calls", "rules")
    assert by_id["t2"].cls == "strict_format" and by_id["t2"].features.response_format == "json_object"
    assert (by_id["t0"].cls, by_id["t0"].label_source) == ("function_code", "hand")  # hand label beats the rule


def test_the_builder_refuses_a_join_by_position_when_the_counts_differ(tmp_path):
    manifest = make_sources(tmp_path)
    (tmp_path / "arms.json").write_text(json.dumps({"benchmarks": {"sci": {"items": {"A": [1, 0], "C": [1, 0]}}}}), encoding="utf-8")
    with pytest.raises(DatasetError, match="refusing to join by position"):
        build_items(load_manifest(manifest), tmp_path)


@pytest.mark.parametrize("mutate,message", [
    (lambda m: m["sources"][0].update(bogus=1), "unknown keys"),
    (lambda m: m["sources"][0].update({"class": "nonsense"}), "unknown class"),
    (lambda m: m["sources"].append(dict(m["sources"][0])), "duplicate source"),
    (lambda m: m.update(version=2), "version 1"),
])
def test_a_bad_manifest_is_refused(tmp_path, mutate, message):
    manifest = json.loads(make_sources(tmp_path).read_text())
    mutate(manifest)
    (tmp_path / "bad.json").write_text(json.dumps(manifest), encoding="utf-8")
    with pytest.raises(DatasetError, match=message):
        load_manifest(tmp_path / "bad.json")


def test_the_meta_file_holds_counts_and_digests_and_no_text(tmp_path):
    manifest = make_sources(tmp_path)
    meta = build(manifest, tmp_path / "out")
    assert meta["items"] == 7 and meta["per_class"]["science_reasoning"] == 4 and meta["sensitive_items"] == 0
    assert MARKER not in (tmp_path / "out" / "dataset.meta.json").read_text(encoding="utf-8")
    assert len(read_items([tmp_path / "out" / "dataset.jsonl"])) == 7


def test_sensitive_sources_go_to_their_own_private_file_outside_the_repository(tmp_path):
    manifest = make_sources(tmp_path, sensitive=True)
    fake_repo = tmp_path / "repo"
    fake_repo.mkdir()
    meta = build(manifest, tmp_path / "private-out", repo_root=fake_repo)
    assert meta["files"] == {"dataset.jsonl": 4, "sensitive.jsonl": 3}
    mode = stat.S_IMODE(os.stat(tmp_path / "private-out" / "sensitive.jsonl").st_mode)
    assert mode == 0o600
    assert f"hallo {MARKER}" not in (tmp_path / "private-out" / "dataset.jsonl").read_text(encoding="utf-8")
    assert f"hallo {MARKER}" in (tmp_path / "private-out" / "sensitive.jsonl").read_text(encoding="utf-8")


def test_placement_rules_for_training_data(tmp_path):
    with pytest.raises(DatasetError, match="temporary"):
        assert_placement(Path(tempfile.gettempdir()) / "router-data", sensitive=False)
    with pytest.raises(DatasetError, match="temporary"):
        assert_placement(Path("/" + "tmp") / "router-data", sensitive=False)
    # a dataset with sensitive prompts must not be written inside the repository
    with pytest.raises(DatasetError, match="outside the repository"):
        assert_placement(REPO_ROOT / "eval" / "route" / "data", sensitive=True)
    with pytest.raises(DatasetError, match="outside the repository"):
        build(make_sources(tmp_path, sensitive=True), REPO_ROOT / "build" / "never-written")
    assert not (REPO_ROOT / "build" / "never-written").exists()
    assert_placement(REPO_ROOT / "build" / "public-synthetic", sensitive=False)  # synthetic data may live under build/


def test_no_dataset_or_model_artifact_is_tracked_in_the_repository():
    tracked = [p for p in REPO_ROOT.rglob("*") if p.suffix in {".npz", ".onnx"} or p.name in {"sensitive.jsonl", "dataset.jsonl", "oof_predictions.jsonl"}]
    tracked = [p for p in tracked if "build" not in p.relative_to(REPO_ROOT).parts and ".venv" not in p.relative_to(REPO_ROOT).parts]
    assert tracked == []


def test_weak_labels_come_from_structure_only():
    assert weak_label(extract_features(body_of("x", tools=[{"type": "function"}]))).cls == "tool_calls"
    assert weak_label(extract_features(body_of("x", model="local-judge"))).cls == "review"
    assert weak_label(extract_features(body_of("irgendeine Frage"))).cls == "general"


# --------------------------------------------------------------------------- grouped cross-validation


def test_grouped_splits_never_share_a_group_between_train_and_test():
    groups = [f"g{k % 5}" for k in range(50)]
    kind, splits = group_splits(groups, max_folds=12)
    assert kind == "leave-one-group-out" and len(splits) == 5
    many = [f"g{k % 20}" for k in range(200)]
    kind, splits = group_splits(many, max_folds=6)
    assert kind == "grouped-6-fold" and len(splits) == 6
    for corpus in (groups, many):
        _, splits = group_splits(corpus, max_folds=6)
        covered = []
        for train_idx, test_idx in splits:
            assert not ({corpus[i] for i in train_idx} & {corpus[i] for i in test_idx})
            covered.extend(test_idx.tolist())
        assert sorted(covered) == list(range(len(corpus)))  # every item is tested exactly once
    with pytest.raises(DatasetError, match="two groups"):
        group_splits(["a", "a"], 3)


def test_cross_validation_marks_items_whose_class_was_never_trained_on():
    items = [i for i in synthetic_items(20) if i.group != "code-b"]  # function_code now lives in one group only
    encoder = HashingEncoder(128)
    user, system = embed(items, encoder)
    classes = tuple(c for c in CLASSES if c in {i.cls for i in items})
    cv = cross_validate(items, user, system, classes, TrainConfig())
    code_a = [k for k, i in enumerate(items) if i.group == "code-a"]
    assert not cv.evaluable[code_a].any()  # held out with its only group: not evaluable, not an error
    assert cv.evaluable[[k for k, i in enumerate(items) if i.cls == "science_reasoning"]].all()


def test_the_report_lists_not_evaluable_classes_instead_of_scoring_them():
    items = [i for i in synthetic_items(20) if i.group != "code-b"]
    result = train(items, HashingEncoder(128), TrainConfig())
    head = result.report["class_head"]
    assert head["not_evaluable_classes"] == ["function_code"] and head["not_evaluable_items"] == 20
    assert 0.0 <= head["not_evaluable_abstained"] <= 1.0
    assert head["per_class"]["function_code"]["n_evaluable"] == 0
    assert "Nicht auswertbar" in render_report(result.report)
    code_rows = [r for r in result.oof if r["cls"] == "function_code"]
    assert code_rows and not any(r["evaluable"] for r in code_rows)


# --------------------------------------------------------------------------- calibration, thresholds, the run


def test_temperature_scaling_softens_overconfident_and_sharpens_underconfident_logits():
    rng = np.random.default_rng(0)
    y = rng.integers(0, 3, 600)
    clean = np.eye(3)[y] * 2.0 + rng.normal(0, 1.2, (600, 3))
    assert fit_temperature(nll_of, clean * 5.0, y) > 1.5      # overconfident: T above 1
    assert fit_temperature(nll_of, clean * 0.2, y) < 0.7      # underconfident: T below 1
    t = fit_temperature(nll_of, clean * 5.0, y)
    assert nll_of(clean * 5.0, y, t) < nll_of(clean * 5.0, y, 1.0)
    labels = (rng.random(500) < 0.5).astype(int)
    logits = (labels * 2 - 1) * 1.0 + rng.normal(0, 1.5, 500)
    assert binary_nll(logits * 4, labels, fit_temperature(binary_nll, logits * 4, labels)) < binary_nll(logits * 4, labels, 1.0)
    assert fit_temperature(nll_of, clean[:3], y[:3]) == 1.0  # too few rows: leave it alone


def test_expected_calibration_error_is_zero_for_a_calibrated_set_and_large_for_a_liar():
    assert expected_calibration_error(np.array([1.0, 1.0]), np.array([1.0, 1.0])) == 0.0
    assert expected_calibration_error(np.full(10, 0.9), np.array([0.0] * 10)) == pytest.approx(0.9)
    assert np.isnan(expected_calibration_error(np.array([]), np.array([])))


def test_the_abstention_threshold_is_the_lowest_one_that_reaches_the_target_precision():
    confidence = np.array([0.99, 0.97, 0.95, 0.9, 0.8, 0.7, 0.6, 0.55, 0.5, 0.4] * 3)
    correct = np.array([1, 1, 1, 1, 1, 1, 0, 0, 0, 0] * 3, dtype=float)
    pick = choose_abstain_threshold(confidence, correct, target_precision=0.95, min_share=0.05)
    assert pick["reached"] and pick["threshold"] == pytest.approx(0.7) and pick["precision"] == 1.0
    assert pick["coverage"] == pytest.approx(0.6)
    none = choose_abstain_threshold(confidence, 1 - correct, target_precision=0.95, min_share=0.05)
    assert not none["reached"] and none["threshold"] > 1.0  # unreachable: the model always abstains, and says so


def test_training_on_the_synthetic_corpus_reports_the_acceptance_items(trained):
    result, _, items = trained
    report = result.report
    assert report["split"] == "leave-one-group-out" and report["n_items"] == len(items) and len(report["groups"]) == 11
    head, cal = report["class_head"], report["calibration"]
    assert head["accuracy_all"] > 0.8 and head["abstain_threshold"]["reached"] and head["precision_accepted"] >= 0.95
    assert head["not_evaluable_classes"] == []
    assert cal["nll_after"] <= cal["nll_before"] + 1e-9 and cal["ece_after"] <= cal["ece_before"] + 0.02
    assert report["refusal_head"]["auroc"] > 0.95 and report["refusal_head"]["false_positive_rate"] <= 0.06
    assert report["knowledge_head"]["auroc"] > 0.9 and all(report["heads_present"].values())
    assert result.model.meta.notes["cv"]["split"] == "leave-one-group-out"
    text = render_report(report)
    assert "Gruppierte Kreuzvalidierung" in text and "Verweigerungsrisiko" in text


def test_the_oof_file_carries_ids_and_numbers_and_no_text(trained):
    result, _, items = trained
    assert len(result.oof) == len(items)
    blob = json.dumps(result.oof, ensure_ascii=False)
    assert all(i.text[:30] not in blob for i in items[::25])
    assert {"group", "id", "cls", "pred", "confidence", "evaluable", "refusal_risk"} <= set(result.oof[0])


def test_training_refuses_data_it_cannot_cross_validate():
    items = synthetic_items(10)
    with pytest.raises(DatasetError, match="fewer than 20"):
        train(items[:10], HashingEncoder(64))
    one_group = [dataclasses.replace(i, group="same") for i in items]
    with pytest.raises(DatasetError, match="two groups"):
        train(one_group, HashingEncoder(64))
    one_class = [dataclasses.replace(i, cls="general") for i in items]
    with pytest.raises(DatasetError, match="two classes"):
        train(one_class, HashingEncoder(64))


def test_a_head_without_both_labels_is_absent_and_says_so():
    items = [dataclasses.replace(i, refusal=None, knowledge=None, domain=None) for i in synthetic_items(15)]
    result = train(items, HashingEncoder(128))
    assert "absent" in result.report["refusal_head"]["head"] and not result.report["heads_present"]["refusal"]
    pred = result.model.predict(items[0].features, items[0].text, items[0].system)
    assert pred.refusal_risk < 0.001 and pred.domain is None and not pred.refusal_high


def test_the_training_cli_writes_model_report_and_oof_outside_temp_dirs(tmp_path):
    from eval.route.train import main

    data = tmp_path / "dataset.jsonl"
    write_items(data, synthetic_items(10), private=False)
    out = tmp_path / "out"
    assert main(["--data", str(data), "--out", str(out), "--encoder", "hashing:128"]) == 0
    assert {p.name for p in out.iterdir()} == {"router-model.npz", "train_report.json", "oof_predictions.jsonl"}
    assert RouterModel.load(out / "router-model.npz").meta.encoder == "hashing:128"
    assert main(["--data", str(data), "--out", str(Path(tempfile.gettempdir()) / "x")]) == 2


def test_sensitive_items_make_the_training_output_leave_the_repository(tmp_path):
    from eval.route.train import main

    sensitive = [dataclasses.replace(i, sensitive=True) for i in synthetic_items(10)]
    data = tmp_path / "sensitive.jsonl"
    write_items(data, sensitive, private=True)
    assert main(["--data", str(data), "--out", str(REPO_ROOT / "build" / "must-not-exist")]) == 2
    assert not (REPO_ROOT / "build" / "must-not-exist").exists()


# --------------------------------------------------------------------------- offline evaluation and non-inferiority


def code_rows(n: int, only_cand: int, only_inc: int, *, pred: str | None = "function_code") -> list[ev.EvalRow]:
    rows = []
    for k in range(n):
        a, c = (1, 1)
        if k < only_cand:
            a, c = 0, 1
        elif k < only_cand + only_inc:
            a, c = 1, 0
        rows.append(ev.EvalRow("code", str(k), "function_code", pred, {"A": a, "C": c}))
    return rows


def test_non_inferiority_is_the_design_test_on_the_redirected_items():
    from gateway.stages.route.stats import non_inferiority

    result = ev.evaluate_router(code_rows(2000, 30, 10), proven_code_table())
    group = result["groups"]["code"]
    expected = non_inferiority(30, 10, 2000, margin_pp=1.0, alpha=0.05, redirected=2000)
    vs = group["router_vs_incumbent"]
    assert vs["identical"] is False and vs["redirected"] == 2000
    assert (vs["only_candidate"], vs["only_incumbent"]) == (30, 10)
    assert vs["lower_pp"] == pytest.approx(expected.lower_pp) and vs["non_inferior"] == expected.non_inferior
    assert vs["difference_pp"] == pytest.approx(1.0) and result["router_redirects"] is True
    assert group["router_accuracy"] > group["incumbent_accuracy"]
    # a clear loss on the same sample is not non-inferior, whatever the p-value says about the direction
    loss = ev.evaluate_router(code_rows(2000, 10, 30), proven_code_table())["pooled"]["router_vs_incumbent"]
    assert loss["non_inferior"] is False and loss["lower_pp"] < -1.0


def test_with_the_shipped_table_nothing_is_redirected_and_the_router_equals_the_incumbent():
    result = ev.evaluate_router(code_rows(500, 20, 5), TABLE)
    vs = result["groups"]["code"]["router_vs_incumbent"]
    assert vs == {"identical": True, "redirected": 0} and result["router_redirects"] is False
    assert result["groups"]["code"]["router_accuracy"] == result["groups"]["code"]["incumbent_accuracy"]


def test_an_abstaining_head_means_the_incumbent_even_where_the_table_would_redirect():
    abstained = ev.evaluate_router(code_rows(300, 20, 0, pred=None), proven_code_table())
    assert abstained["groups"]["code"]["redirected"] == 0 and abstained["groups"]["code"]["head"]["abstained"] == 300
    assert ev.choose(proven_code_table(), None) == "gpu-b" and ev.choose(proven_code_table(), "function_code") == "gpu-a"


def test_a_wrong_class_head_is_counted_and_can_only_cost_accuracy_through_the_table():
    rows = [dataclasses.replace(r, pred_cls="general") for r in code_rows(200, 10, 0)]
    head = ev.evaluate_router(rows, proven_code_table())["groups"]["code"]
    assert head["head"] == {"hits": 0, "abstained": 0, "wrong": 200} and head["redirected"] == 0


@pytest.mark.skipif(not ARM_DATA.exists(), reason="measured arm data is private and not part of the public repository")
def test_the_pipeline_on_the_repository_data_agrees_with_the_v0_replay():
    data = json.loads(replay_module.DEFAULT_DATA.read_text(encoding="utf-8"))
    rows, meta = ev.rows_from_arms_data(data)
    result = ev.evaluate_router(rows, TABLE, meta=meta)
    old = replay_module.replay(data, TABLE)
    assert result["router_redirects"] is False and old["summary"]["router_redirects"] is False
    by_name = {r["benchmark"]: r for r in old["benchmarks"]}
    for name, group in result["groups"].items():
        assert group["router_vs_incumbent"]["identical"] is True
        assert group["router_accuracy"] == pytest.approx(by_name[name]["router_accuracy"])
        assert group["head"]["abstained"] == 0 and group["head"]["wrong"] == 0
    assert result["groups"]["ifeval"]["candidate_accuracy"] is None  # no per-item values for arm C: reported, not invented
    assert result["pooled"]["n"] == 903
    text = ev.render_markdown(result, head_label="Orakel")
    assert "identisch (nichts umgeleitet)" in text and "Runaways" in text and "gpqa" in text


@pytest.mark.skipif(not ARM_DATA.exists(), reason="measured arm data is private and not part of the public repository")
def test_the_what_if_for_a_proven_function_code_row_on_the_repository_data():
    data = json.loads(replay_module.DEFAULT_DATA.read_text(encoding="utf-8"))
    rows, _ = ev.rows_from_arms_data(data)
    result = ev.evaluate_router(rows, proven_code_table())
    code = result["groups"]["humanevalplus"]["router_vs_incumbent"]
    assert code["identical"] is False and code["redirected"] == 164
    assert (code["only_candidate"], code["only_incumbent"]) == (2, 5)
    assert code["non_inferior"] is False  # the real data cannot prove it: that is the point of the margin
    assert result["groups"]["gpqa"]["router_vs_incumbent"]["identical"] is True


def test_predictions_are_joined_to_the_arms_and_unevaluable_items_are_left_out(tmp_path):
    items = synthetic_items(10)
    data = tmp_path / "dataset.jsonl"
    write_items(data, items, private=False)
    preds = tmp_path / "oof.jsonl"
    lines = [
        {"group": i.group, "id": i.id, "pred": i.cls, "evaluable": i.group != "code-a"} for i in items
    ]
    preds.write_text("\n".join(json.dumps(r) for r in lines), encoding="utf-8")
    rows = ev.rows_from_predictions([data], preds)
    assert len(rows) == len(items) - 10 and not any(r.group == "code-a" for r in rows)
    preds.write_text(json.dumps({"group": "nope", "id": "1", "pred": None}), encoding="utf-8")
    with pytest.raises(DatasetError, match="not in the data"):
        ev.rows_from_predictions([data], preds)


def test_end_to_end_train_then_evaluate_on_held_out_predictions(trained, tmp_path):
    result, _, items = trained
    data, preds = tmp_path / "d.jsonl", tmp_path / "p.jsonl"
    write_items(data, items, private=False)
    preds.write_text("\n".join(json.dumps(r) for r in result.oof), encoding="utf-8")
    rows = ev.rows_from_predictions([data], preds)
    report = ev.evaluate_router(rows, TABLE)
    assert report["pooled"]["n"] == len(items) and report["router_redirects"] is False
    assert report["pooled"]["head"]["hits"] > 0.7 * len(items)


@pytest.mark.skipif(not ARM_DATA.exists(), reason="measured arm data is private and not part of the public repository")
def test_the_evaluation_cli_prints_the_table_and_the_latency_verdict(trained, capsys):
    _, path, _ = trained
    assert ev.main(["offline", "--arms-data", str(replay_module.DEFAULT_DATA)]) == 0
    out = capsys.readouterr().out
    assert "Offline-Wiedergabe" in out and "nichts um" in out
    assert ev.main(["latency", "--model", str(path), "--repeats", "2"]) == 0
    assert "Budget p95" in capsys.readouterr().out
    assert ev.main(["offline"]) == 2


# --------------------------------------------------------------------------- shadow wiring on real sockets


def events(gateway, name: str) -> list[dict]:
    lines = Path(gateway.gw.log.path).read_text(encoding="utf-8").splitlines()
    return [json.loads(line) for line in lines if f'"ev": "{name}"' in line]


def wait_for(gateway, name: str, count: int = 1) -> list[dict]:
    deadline = time.monotonic() + 10
    while time.monotonic() < deadline:
        found = events(gateway, name)
        if len(found) >= count:
            return found
        time.sleep(0.02)
    raise AssertionError(f"no '{name}' line in the log")


def test_the_shadow_model_logs_a_second_line_and_changes_nothing(make_gateway, engine_stub, trained):
    _, path, items = trained
    gateway = make_gateway(policy=POLICY, route_model_file=str(path))
    text = sample_text(items, "science_reasoning")
    raw = body_of(f"{text} {MARKER} MODE:ntok=3", system="Du bist ein hilfreicher Assistent.")
    response = post(gateway.url, raw, {**SHADOW, "X-Request-Id": "model-1"})
    assert response.status_code == 200
    assert engine_stub.chat_requests[-1].body == raw and response.headers["x-gateway-model"] == "local-main"
    (line,) = wait_for(gateway, "route_model")
    assert line["rid"] == "model-1" and line["applied"] is False and line["model_version"] == "test-1"
    assert line["class_v0"] == "general" and line["class_v1"] == "science_reasoning" and line["abstained"] is False
    assert line["chosen"] == "gpu-b" and line["would_redirect"] is False and line["differs_from_v0"] is False
    assert {"confidence", "refusal_risk", "knowledge_need", "domain", "us"} <= set(line)
    assert len(events(gateway, "route_decision")) == 1  # the v0 line is still there, unchanged in kind
    assert MARKER not in Path(gateway.gw.log.path).read_text(encoding="utf-8")


def test_without_a_model_there_is_no_model_line(make_gateway):
    gateway = make_gateway(policy=POLICY)
    post(gateway.url, body_of("hi MODE:ntok=2"), SHADOW)
    assert events(gateway, "route_model") == [] and events(gateway, "route_model_unavailable") == []
    assert gateway.gw.route.model is None


def test_a_model_that_abstains_leaves_the_class_of_v0(make_gateway, trained):
    _, path, _ = trained
    gateway = make_gateway(policy=POLICY, route_model_file=str(path))
    model = gateway.gw.route.model
    gateway.gw.route.model = RouterModel(model.heads, dataclasses.replace(model.meta, abstain_threshold=1.01), model.encoder)
    post(gateway.url, body_of("Berechne die Entropie eines Gases MODE:ntok=2"), SHADOW)
    (line,) = wait_for(gateway, "route_model")
    assert line["abstained"] is True and line["class"] is None and line["class_v1"] == line["class_v0"] == "general"


def test_structure_beats_the_model_for_tools(make_gateway, trained):
    _, path, items = trained
    gateway = make_gateway(policy=POLICY, route_model_file=str(path))
    tools = [{"type": "function", "function": {"name": "lookup", "parameters": {"type": "object"}}}]
    post(gateway.url, body_of(sample_text(items, "science_reasoning") + " MODE:ntok=2", tools=tools), SHADOW)
    (line,) = wait_for(gateway, "route_model")
    assert line["class_v0"] == "tool_calls" and line["class_v1"] == "tool_calls"


def test_a_proven_row_would_redirect_in_the_model_line_but_never_does(make_gateway, engine_stub, trained):
    _, path, items = trained
    gateway = make_gateway(policy=POLICY, route_model_file=str(path))
    gateway.gw.route.table = proven_code_table()
    raw = body_of(sample_text(items, "function_code") + " MODE:ntok=2")
    response = post(gateway.url, raw, SHADOW)
    assert engine_stub.chat_requests[-1].body == raw and response.headers["x-gateway-model"] == "local-main"
    (line,) = wait_for(gateway, "route_model")
    assert (line["class_v1"], line["chosen"], line["would_redirect"], line["applied"]) == ("function_code", "gpu-a", True, False)
    assert line["rule"] == "dominance:function-code"
    (v0,) = events(gateway, "route_decision")
    assert v0["chosen"] == "gpu-a" and v0["applied"] is False  # fenced code: v0 sees it too, and it does not apply it either
    assert line["differs_from_v0"] is False


def test_the_model_never_breaks_a_request_and_logs_only_the_class_of_the_error(make_gateway, trained):
    _, path, _ = trained
    gateway = make_gateway(policy=POLICY, route_model_file=str(path))

    def boom(body):
        raise RuntimeError("secret detail that must stay out of the log")

    gateway.gw.route.model.predict_body = boom
    response = post(gateway.url, body_of("hi MODE:ntok=2"), SHADOW)
    assert response.status_code == 200
    (err,) = wait_for(gateway, "route_model_error")
    assert err["cls"] == "RuntimeError" and "secret" not in json.dumps(err)


def test_an_unusable_model_file_is_logged_and_the_router_carries_on_with_v0(make_gateway, tmp_path):
    (tmp_path / "broken.npz").write_bytes(b"junk")
    gateway = make_gateway(policy=POLICY, route_model_file=str(tmp_path / "broken.npz"))
    assert gateway.gw.route.model is None
    response = post(gateway.url, body_of("hi MODE:ntok=2"), SHADOW)
    assert response.status_code == 200 and len(events(gateway, "route_decision")) == 1
    assert events(gateway, "route_model_unavailable")[0]["cls"] == "ModelError"


def test_pinned_clients_and_bypass_do_not_reach_the_model(make_gateway, trained):
    _, path, _ = trained
    gateway = make_gateway(policy=POLICY, route_model_file=str(path))
    post(gateway.url, body_of("hi MODE:ntok=2"), {"X-Inference-Client-Id": "plain"})
    post(gateway.url, body_of("hi MODE:ntok=2"), {**SHADOW, "X-Gateway-Bypass": "all"})
    time.sleep(0.3)
    assert events(gateway, "route_model") == []


def test_the_model_settings_are_validated_like_the_other_paths():
    from gateway.config import Settings

    with pytest.raises(ValueError, match="route_model_file"):
        Settings(route_model_file="relative/model.npz")
    with pytest.raises(ValueError, match="route_model_file"):
        Settings(route_model_file="/" + "tmp" + "/model.npz")
    assert Settings(route_model_file=None).route_model_file is None


# --------------------------------------------------------------------------- repository rules


NEW_FILES = [
    "gateway/stages/route/model.py",
    "eval/route/dataset.py",
    "eval/route/build_dataset.py",
    "eval/route/train.py",
    "eval/route/evaluate.py",
    "eval/route/synthetic.py",
    "tests/test_route_model.py",
    "docs/router-modell.md",
]


def test_the_new_files_follow_the_repository_rules():
    publisher = "B" + "eck"  # the publisher's name must not appear anywhere (spelled apart here)
    tmp, private_tmp = "/" + "tmp", "/private/" + "tmp"
    for name in NEW_FILES:
        text = (REPO_ROOT / name).read_text(encoding="utf-8")
        assert publisher.lower() not in text.lower(), name
        assert not re.search(r"(?<![\w.])(?:" + re.escape(tmp) + "|" + re.escape(private_tmp) + r")(?:/|\b)", text), name
    gateway_text = (REPO_ROOT / "gateway/stages/route/model.py").read_text(encoding="utf-8")
    for word in ("max_tokens", "read_timeout", "client_timeout", "request_timeout"):
        assert word not in gateway_text
    assert "urllib" not in gateway_text and "requests" not in gateway_text and "httpx" not in gateway_text  # no network in the model code


def test_the_documentation_lists_what_is_pending():
    text = (REPO_ROOT / "docs" / "router-modell.md").read_text(encoding="utf-8")
    assert "ausstehend" in text.lower() and "p95" in text and "Nichtunterlegenheit" in text
