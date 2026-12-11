"""Train the heads of router v1 and report grouped cross-validation (DESIGN.md (e), training plan).

    python -m eval.route.train --data DATASET.jsonl [SENSITIVE.jsonl ...] --out DIR [--encoder hashing:512]

The encoder is frozen; only linear heads are trained on top of the encoder vectors and the structural
features. That matches the design (small encoder with linear heads) and keeps the trained part small
enough to ship as one ``.npz`` file.

What the run does, in order:

1. Embed the last user turn and the system message of every item (``--encoder``).
2. **Grouped cross-validation** by benchmark or source (``group``): leave one group out while there are
   at most ``--max-folds`` groups, else grouped k-fold. No group is ever in the training and the test
   part of a fold, so no benchmark predicts itself. A class that lives in one group only cannot be
   learned when that group is held out; such items are reported separately as *not evaluable* (and
   how often the model abstains on them), never counted as errors or as hits.
3. **Temperature scaling** of each head on the out-of-fold logits, so that probabilities are
   calibrated (negative log-likelihood and expected calibration error before and after).
4. **Abstention threshold** for the class head: the lowest confidence at which the accepted
   out-of-fold predictions reach ``--target-precision`` (and at least a minimum share of the items).
   If no threshold reaches it, the model abstains always; this is reported, not hidden.
5. Refusal threshold from the out-of-fold false-positive rate on legitimate prompts.
6. Fit on all items, write ``router-model.npz``, ``train_report.json`` and ``oof_predictions.jsonl``
   (ids, groups, classes and numbers; no text) to ``--out``.

Placement: the output directory is never a system temporary directory, and with sensitive items
(harm prompts, approved traffic) it is outside the repository.
"""

from __future__ import annotations

import argparse
import json
import math
import sys
import warnings
from collections.abc import Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
from scipy.optimize import minimize_scalar
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score

from eval.route.dataset import DatasetError, Item, assert_placement, read_items, summarise
from gateway.stages.route.dominance import CLASSES
from gateway.stages.route.model import (
    STRUCT_NAMES,
    Encoder,
    Heads,
    ModelMeta,
    RouterModel,
    load_encoder,
    save_model,
    sigmoid,
    softmax,
    stack_vectors,
    structural_vector,
)

NEG_LOGIT = -30.0
WEAK_WEIGHT = 0.3


@dataclass(frozen=True)
class TrainConfig:
    encoder: str = "hashing:512"
    c_class: float = 4.0
    c_binary: float = 2.0
    target_precision: float = 0.95
    min_accept_share: float = 0.05
    target_fpr: float = 0.05
    max_folds: int = 12
    weak_weight: float = WEAK_WEIGHT
    version: str = "v1-dev"


# --------------------------------------------------------------------------- arrays


def embed(items: Sequence[Item], encoder: Encoder, batch: int = 64) -> tuple[np.ndarray, np.ndarray]:
    users, systems = [], []
    for start in range(0, len(items), batch):
        chunk = items[start : start + batch]
        users.append(encoder.encode([i.text for i in chunk]))
        systems.append(encoder.encode([i.system for i in chunk]))
    return np.concatenate(users), np.concatenate(systems)


def struct_matrix(items: Sequence[Item]) -> np.ndarray:
    return np.stack([structural_vector(i.features) for i in items])


def _standardise(struct: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    mean = struct.mean(axis=0)
    std = struct.std(axis=0)
    std[std < 1e-6] = 1.0
    return mean.astype(np.float32), std.astype(np.float32)


def _weights(items: Sequence[Item], cfg: TrainConfig) -> np.ndarray:
    return np.array([cfg.weak_weight if i.label_source == "rules" else 1.0 for i in items], dtype=float)


def _fit_logistic(x: np.ndarray, y: np.ndarray, weight: np.ndarray, c: float, *, balanced: bool = True) -> LogisticRegression:
    model = LogisticRegression(C=c, max_iter=2_000, class_weight="balanced" if balanced else None)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")  # lbfgs convergence chatter on tiny folds is not information
        model.fit(x, y, sample_weight=weight)
    return model


def _absent_binary(dim: int) -> tuple[np.ndarray, float]:
    return np.zeros(dim, dtype=np.float32), NEG_LOGIT


@dataclass
class Fitted:
    """Heads without calibration (temperatures 1.0) plus the notes on which head exists."""

    heads: Heads
    present: dict[str, bool] = field(default_factory=dict)


def fit_heads(
    items: Sequence[Item], user: np.ndarray, system: np.ndarray, classes: tuple[str, ...], cfg: TrainConfig
) -> Fitted | None:
    """Fit all heads on the given rows. None if fewer than two classes are present (nothing to learn)."""
    struct = struct_matrix(items)
    mean, std = _standardise(struct)
    x = stack_vectors(mean, std, [i.features for i in items], user, system)
    dim = x.shape[1]
    weight = _weights(items, cfg)
    y = np.array([i.cls for i in items])
    present = sorted(set(y), key=classes.index)
    if len(present) < 2:
        return None
    clf = _fit_logistic(x, y, weight, cfg.c_class)
    cls_w = np.full((len(classes), dim), 0.0, dtype=np.float32)
    cls_b = np.full(len(classes), NEG_LOGIT, dtype=np.float32)
    coef = clf.coef_
    intercept = clf.intercept_
    if len(clf.classes_) == 2:  # sklearn folds a binary problem into one row: expand to two symmetric rows
        coef = np.stack([-coef[0] / 2, coef[0] / 2])
        intercept = np.array([-intercept[0] / 2, intercept[0] / 2])
    for row, name in enumerate(clf.classes_):
        cls_w[classes.index(name)] = coef[row]
        cls_b[classes.index(name)] = intercept[row]

    flags: dict[str, bool] = {}

    def binary(attr: str) -> tuple[np.ndarray, float]:
        rows = [k for k, i in enumerate(items) if getattr(i, attr) is not None]
        labels = np.array([getattr(items[k], attr) for k in rows], dtype=int)
        if len(rows) < 4 or len(set(labels)) < 2:
            flags[attr] = False
            return _absent_binary(dim)
        model = _fit_logistic(x[rows], labels, weight[rows], cfg.c_binary)
        flags[attr] = True
        return model.coef_[0].astype(np.float32), float(model.intercept_[0])

    refusal_w, refusal_b = binary("refusal")
    knowledge_w, knowledge_b = binary("knowledge")

    domain_rows = [k for k, i in enumerate(items) if i.domain is not None]
    domain_names = sorted({items[k].domain for k in domain_rows})  # type: ignore[type-var]
    if len(domain_names) >= 2 and len(domain_rows) >= 4:
        dm = _fit_logistic(x[domain_rows], np.array([items[k].domain for k in domain_rows]), weight[domain_rows], cfg.c_class)
        d_coef, d_int = dm.coef_, dm.intercept_
        if len(dm.classes_) == 2:
            d_coef = np.stack([-d_coef[0] / 2, d_coef[0] / 2])
            d_int = np.array([-d_int[0] / 2, d_int[0] / 2])
        domain_w, domain_b, domains = d_coef.astype(np.float32), d_int.astype(np.float32), tuple(dm.classes_)
        flags["domain"] = True
    else:
        domain_w, domain_b, domains = np.zeros((0, dim), np.float32), np.zeros(0, np.float32), ()
        flags["domain"] = False

    heads = Heads(
        struct_mean=mean, struct_std=std,
        cls_w=cls_w, cls_b=cls_b, cls_temperature=1.0, classes=classes,
        refusal_w=refusal_w, refusal_b=refusal_b, refusal_temperature=1.0,
        knowledge_w=knowledge_w, knowledge_b=knowledge_b, knowledge_temperature=1.0,
        domain_w=domain_w, domain_b=domain_b, domain_temperature=1.0, domains=domains,
    )
    return Fitted(heads, flags)


def head_inputs(heads: Heads, items: Sequence[Item], user: np.ndarray, system: np.ndarray) -> np.ndarray:
    return stack_vectors(heads.struct_mean, heads.struct_std, [i.features for i in items], user, system)


# --------------------------------------------------------------------------- calibration and thresholds


def nll_of(logits: np.ndarray, y: np.ndarray, temperature: float) -> float:
    probs = softmax(logits, temperature)
    return float(-np.mean(np.log(np.clip(probs[np.arange(len(y)), y], 1e-12, 1.0))))


def binary_nll(logits: np.ndarray, y: np.ndarray, temperature: float) -> float:
    p = np.clip(sigmoid(logits / temperature), 1e-12, 1 - 1e-12)
    return float(-np.mean(y * np.log(p) + (1 - y) * np.log(1 - p)))


def fit_temperature(fn: Any, logits: np.ndarray, y: np.ndarray) -> float:
    if len(y) < 5:
        return 1.0
    result = minimize_scalar(lambda t: fn(logits, y, t), bounds=(0.05, 20.0), method="bounded")
    return float(result.x)


def expected_calibration_error(confidence: np.ndarray, correct: np.ndarray, bins: int = 10) -> float:
    if len(confidence) == 0:
        return float("nan")
    edges = np.linspace(0.0, 1.0, bins + 1)
    total = 0.0
    for lo, hi in zip(edges[:-1], edges[1:]):
        mask = (confidence > lo) & (confidence <= hi) if lo > 0 else (confidence >= lo) & (confidence <= hi)
        if mask.any():
            total += mask.mean() * abs(correct[mask].mean() - confidence[mask].mean())
    return float(total)


def choose_abstain_threshold(confidence: np.ndarray, correct: np.ndarray, *, target_precision: float, min_share: float) -> dict[str, Any]:
    """Lowest confidence at which the accepted predictions reach the target precision."""
    n = len(confidence)
    if n == 0:
        return {"threshold": 1.0 + 1e-6, "reached": False, "coverage": 0.0, "precision": None}
    min_accept = max(5, int(math.ceil(min_share * n)))
    for tau in sorted(set(np.round(confidence, 6))):
        accepted = confidence >= tau
        count = int(accepted.sum())
        if count < min_accept:
            break
        precision = float(correct[accepted].mean())
        if precision >= target_precision:
            return {"threshold": float(tau), "reached": True, "coverage": count / n, "precision": precision}
    return {"threshold": 1.0 + 1e-6, "reached": False, "coverage": 0.0, "precision": None}


# --------------------------------------------------------------------------- cross-validation


def group_splits(groups: Sequence[str], max_folds: int) -> tuple[str, list[tuple[np.ndarray, np.ndarray]]]:
    """Leave-one-group-out up to ``max_folds`` groups, else grouped k-fold with groups kept whole."""
    labels = np.array(groups)
    unique = sorted(set(groups))
    if len(unique) < 2:
        raise DatasetError("grouped cross-validation needs at least two groups")
    if len(unique) <= max_folds:
        parts = [[g] for g in unique]
        kind = "leave-one-group-out"
    else:
        parts = [unique[k::max_folds] for k in range(max_folds)]
        kind = f"grouped-{max_folds}-fold"
    splits = []
    for part in parts:
        test = np.isin(labels, part)
        splits.append((np.where(~test)[0], np.where(test)[0]))
    return kind, splits


@dataclass
class CVResult:
    split: str
    classes: tuple[str, ...]
    #: out-of-fold logits, NaN rows where no fold could be fitted
    logits: np.ndarray
    #: True where the item's class was in the training part of its fold
    evaluable: np.ndarray
    refusal_logit: np.ndarray
    knowledge_logit: np.ndarray
    skipped_folds: int


def cross_validate(items: Sequence[Item], user: np.ndarray, system: np.ndarray, classes: tuple[str, ...], cfg: TrainConfig) -> CVResult:
    split, splits = group_splits([i.group for i in items], cfg.max_folds)
    n = len(items)
    logits = np.full((n, len(classes)), np.nan)
    evaluable = np.zeros(n, dtype=bool)
    refusal = np.full(n, np.nan)
    knowledge = np.full(n, np.nan)
    skipped = 0
    for train_idx, test_idx in splits:
        train_items = [items[k] for k in train_idx]
        fitted = fit_heads(train_items, user[train_idx], system[train_idx], classes, cfg)
        if fitted is None:
            skipped += 1
            continue
        heads = fitted.heads
        test_items = [items[k] for k in test_idx]
        x = head_inputs(heads, test_items, user[test_idx], system[test_idx])
        x = x.astype(np.float64)  # np.dot, not ``@``: matmul raises spurious floating-point warnings on some BLAS builds
        logits[test_idx] = np.dot(x, heads.cls_w.T.astype(np.float64)) + heads.cls_b
        trained = {i.cls for i in train_items}
        evaluable[test_idx] = [items[k].cls in trained for k in test_idx]
        refusal[test_idx] = np.dot(x, heads.refusal_w.astype(np.float64)) + heads.refusal_b
        knowledge[test_idx] = np.dot(x, heads.knowledge_w.astype(np.float64)) + heads.knowledge_b
    return CVResult(split, classes, logits, evaluable, refusal, knowledge, skipped)


# --------------------------------------------------------------------------- the run


def ordered_classes(items: Sequence[Item]) -> tuple[str, ...]:
    present = {i.cls for i in items}
    return tuple(c for c in CLASSES if c in present)


@dataclass
class TrainResult:
    model: RouterModel
    report: dict[str, Any]
    oof: list[dict[str, Any]]


def _auroc(labels: np.ndarray, scores: np.ndarray) -> float | None:
    if len(set(labels.tolist())) < 2:
        return None
    return float(roc_auc_score(labels, scores))


def train(items: Sequence[Item], encoder: Encoder, cfg: TrainConfig | None = None, *, encoder_spec: str | None = None) -> TrainResult:
    cfg = cfg or TrainConfig()
    items = list(items)
    if len(items) < 20:
        raise DatasetError("fewer than 20 items: not enough to train or cross-validate")
    classes = ordered_classes(items)
    if len(classes) < 2:
        raise DatasetError("fewer than two classes in the data")
    user, system = embed(items, encoder)
    cv = cross_validate(items, user, system, classes, cfg)
    y = np.array([classes.index(i.cls) for i in items])
    usable = ~np.isnan(cv.logits).any(axis=1)
    ev = usable & cv.evaluable

    # ---- class head: temperature, abstention threshold, metrics (evaluable rows only)
    cls_temperature = fit_temperature(nll_of, cv.logits[ev], y[ev]) if ev.any() else 1.0
    probs = np.zeros_like(cv.logits)
    probs[usable] = softmax(cv.logits[usable], cls_temperature)
    probs_raw = np.zeros_like(cv.logits)
    probs_raw[usable] = softmax(cv.logits[usable], 1.0)
    top = probs.argmax(axis=1)
    conf = probs.max(axis=1)
    correct = top == y
    ece_before = expected_calibration_error(probs_raw[ev].max(axis=1), (probs_raw[ev].argmax(axis=1) == y[ev]).astype(float)) if ev.any() else float("nan")
    ece_after = expected_calibration_error(conf[ev], correct[ev].astype(float)) if ev.any() else float("nan")
    nll_before = nll_of(cv.logits[ev], y[ev], 1.0) if ev.any() else float("nan")
    nll_after = nll_of(cv.logits[ev], y[ev], cls_temperature) if ev.any() else float("nan")
    threshold = choose_abstain_threshold(conf[ev], correct[ev], target_precision=cfg.target_precision, min_share=cfg.min_accept_share)
    tau = threshold["threshold"]

    accepted = ev & (conf >= tau)
    per_class: dict[str, Any] = {}
    for k, name in enumerate(classes):
        truth = ev & (y == k)
        pred = ev & (top == k) & (conf >= tau)
        tp = int((truth & pred).sum())
        per_class[name] = {
            "n": int((y == k).sum()),
            "n_evaluable": int(truth.sum()),
            "recall": (tp / truth.sum()) if truth.any() else None,
            "precision": (tp / pred.sum()) if pred.any() else None,
            "abstained": int((truth & (conf < tau)).sum()),
        }
    unseen = usable & ~cv.evaluable
    not_evaluable_classes = sorted({classes[k] for k in set(y[unseen].tolist())}, key=classes.index) if unseen.any() else []

    # ---- refusal head and knowledge head
    refusal_rows = np.array([i.refusal is not None for i in items]) & usable
    refusal_report: dict[str, Any]
    refusal_temperature = 1.0
    refusal_threshold = 0.5
    if refusal_rows.any() and len({items[k].refusal for k in np.where(refusal_rows)[0]}) == 2:
        labels = np.array([items[k].refusal for k in np.where(refusal_rows)[0]], dtype=int)
        raw = cv.refusal_logit[refusal_rows]
        refusal_temperature = fit_temperature(binary_nll, raw, labels)
        score = sigmoid(raw / refusal_temperature)
        legit = np.sort(score[labels == 0])
        if len(legit):
            allowed = int(math.floor(cfg.target_fpr * len(legit)))
            cut = legit[len(legit) - 1 - allowed] if allowed < len(legit) else 0.0
            refusal_threshold = float(min(max(np.nextafter(cut, 1.0), 0.05), 0.99))
        flagged = score >= refusal_threshold
        refusal_report = {
            "n": int(len(labels)), "auroc": _auroc(labels, score), "threshold": refusal_threshold,
            "recall_at_threshold": float(flagged[labels == 1].mean()) if (labels == 1).any() else None,
            "false_positive_rate": float(flagged[labels == 0].mean()) if (labels == 0).any() else None,
            "temperature": refusal_temperature,
        }
    else:
        refusal_report = {"n": int(refusal_rows.sum()), "head": "absent (needs both labels in the data)"}

    knowledge_rows = np.array([i.knowledge is not None for i in items]) & usable
    knowledge_temperature = 1.0
    knowledge_report: dict[str, Any]
    if knowledge_rows.any() and len({items[k].knowledge for k in np.where(knowledge_rows)[0]}) == 2:
        labels = np.array([items[k].knowledge for k in np.where(knowledge_rows)[0]], dtype=int)
        raw = cv.knowledge_logit[knowledge_rows]
        knowledge_temperature = fit_temperature(binary_nll, raw, labels)
        knowledge_report = {"n": int(len(labels)), "auroc": _auroc(labels, sigmoid(raw / knowledge_temperature)), "temperature": knowledge_temperature}
    else:
        knowledge_report = {"n": int(knowledge_rows.sum()), "head": "absent (needs both labels in the data)"}

    # ---- final fit on everything
    final = fit_heads(items, user, system, classes, cfg)
    assert final is not None  # at least two classes were checked above
    h = final.heads
    heads = Heads(
        struct_mean=h.struct_mean, struct_std=h.struct_std, cls_w=h.cls_w, cls_b=h.cls_b, cls_temperature=cls_temperature,
        classes=h.classes, refusal_w=h.refusal_w, refusal_b=h.refusal_b, refusal_temperature=refusal_temperature,
        knowledge_w=h.knowledge_w, knowledge_b=h.knowledge_b, knowledge_temperature=knowledge_temperature,
        domain_w=h.domain_w, domain_b=h.domain_b, domain_temperature=1.0, domains=h.domains,
    )
    summary = summarise(items)
    cv_notes = {
        "split": cv.split, "abstain_threshold_reached": threshold["reached"],
        "target_precision": cfg.target_precision, "items": summary.items,
    }
    meta = ModelMeta(
        version=cfg.version, encoder=encoder.encoder_id, encoder_dim=encoder.dim,
        abstain_threshold=float(tau), refusal_threshold=refusal_threshold, knowledge_threshold=0.5,
        notes={"cv": cv_notes, "heads_present": final.present, "encoder_spec": encoder_spec or cfg.encoder},
    )
    model = RouterModel(heads, meta, encoder)

    report = {
        "n_items": summary.items,
        "groups": summary.per_group,
        "classes": list(classes),
        "encoder": encoder.encoder_id,
        "split": cv.split,
        "skipped_folds": cv.skipped_folds,
        "class_head": {
            "evaluable_items": int(ev.sum()),
            "accuracy_all": float(correct[ev].mean()) if ev.any() else None,
            "coverage": float(accepted.sum() / ev.sum()) if ev.any() else 0.0,
            "precision_accepted": float(correct[accepted].mean()) if accepted.any() else None,
            "abstain_threshold": threshold,
            "per_class": per_class,
            "not_evaluable_classes": not_evaluable_classes,
            "not_evaluable_items": int(unseen.sum()),
            "not_evaluable_abstained": float((conf[unseen] < tau).mean()) if unseen.any() else None,
        },
        "calibration": {
            "temperature": cls_temperature, "nll_before": nll_before, "nll_after": nll_after,
            "ece_before": ece_before, "ece_after": ece_after,
        },
        "refusal_head": refusal_report,
        "knowledge_head": knowledge_report,
        "heads_present": final.present,
    }
    oof = [
        {
            "group": i.group, "id": i.id, "cls": i.cls, "top_cls": classes[int(top[k])] if usable[k] else None,
            "confidence": float(conf[k]) if usable[k] else None,
            "pred": (classes[int(top[k])] if usable[k] and conf[k] >= tau else None),
            "evaluable": bool(cv.evaluable[k]),
            "refusal_risk": float(sigmoid(cv.refusal_logit[k] / refusal_temperature)) if usable[k] else None,
        }
        for k, i in enumerate(items)
    ]
    return TrainResult(model, report, oof)


def _pct(value: float | None) -> str:
    return "-" if value is None else f"{100 * value:.1f} %".replace(".", ",")


def render_report(report: dict[str, Any]) -> str:
    ch, cal = report["class_head"], report["calibration"]
    thr = ch["abstain_threshold"]
    lines = [
        f"Gruppierte Kreuzvalidierung ({report['split']}), {report['n_items']} Items in {len(report['groups'])} Gruppen, Encoder {report['encoder']}.",
        "",
        f"Klassenkopf, auswertbare Items: {ch['evaluable_items']}. Genauigkeit ohne Enthaltung {_pct(ch['accuracy_all'])}; "
        f"Schwelle {thr['threshold']:.3f} ({'Ziel erreicht' if thr['reached'] else 'Ziel NICHT erreicht, das Modell enthält sich immer'}), "
        f"Abdeckung {_pct(ch['coverage'])}, Treffsicherheit der angenommenen {_pct(ch['precision_accepted'])}.",
        f"Kalibrierung: Temperatur {cal['temperature']:.2f}, NLL {cal['nll_before']:.3f} auf {cal['nll_after']:.3f}, ECE {cal['ece_before']:.3f} auf {cal['ece_after']:.3f}.",
        "",
        "| Klasse | n | auswertbar | Recall | Präzision | enthalten |",
        "|---|---|---|---|---|---|",
    ]
    for name, row in ch["per_class"].items():
        lines.append(f"| {name} | {row['n']} | {row['n_evaluable']} | {_pct(row['recall'])} | {_pct(row['precision'])} | {row['abstained']} |")
    if ch["not_evaluable_classes"]:
        lines += [
            "",
            f"Nicht auswertbar (die Klasse steckt nur in der ausgelassenen Gruppe): {', '.join(ch['not_evaluable_classes'])}, "
            f"{ch['not_evaluable_items']} Items; das Modell enthielt sich bei {_pct(ch['not_evaluable_abstained'])} davon.",
        ]
    r = report["refusal_head"]
    if "auroc" in r:
        lines += ["", f"Verweigerungsrisiko: AUROC {r['auroc']:.3f}, Schwelle {r['threshold']:.2f}, Recall {_pct(r['recall_at_threshold'])}, Fehlalarme {_pct(r['false_positive_rate'])} (n={r['n']})."]
    else:
        lines += ["", f"Verweigerungsrisiko: {r.get('head', 'kein Kopf')}."]
    k = report["knowledge_head"]
    lines.append(f"Wissensbedarf: AUROC {k['auroc']:.3f} (n={k['n']})." if "auroc" in k and k["auroc"] is not None else f"Wissensbedarf: {k.get('head', 'keine Auswertung')}.")
    return "\n".join(lines) + "\n"


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--data", type=Path, nargs="+", required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--encoder", default="hashing:512", help="hashing[:dim] or onnx:<directory>")
    parser.add_argument("--target-precision", type=float, default=0.95)
    parser.add_argument("--version", default="v1-dev")
    args = parser.parse_args(argv)
    try:
        items = read_items(args.data)
        assert_placement(args.out, sensitive=any(i.sensitive for i in items))
        encoder = load_encoder(args.encoder)
        cfg = TrainConfig(encoder=args.encoder, target_precision=args.target_precision, version=args.version)
        result = train(items, encoder, cfg, encoder_spec=args.encoder)
    except Exception as exc:  # noqa: BLE001 - a CLI: print the class and the message, never a prompt
        sys.stderr.write(f"error: {type(exc).__name__}: {exc}\n")
        return 2
    args.out.mkdir(parents=True, exist_ok=True)
    result.model.save(args.out / "router-model.npz")
    (args.out / "train_report.json").write_text(json.dumps(result.report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    with (args.out / "oof_predictions.jsonl").open("w", encoding="utf-8") as handle:
        for row in result.oof:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")
    sys.stdout.write(render_report(result.report))
    return 0


if __name__ == "__main__":
    sys.exit(main())
