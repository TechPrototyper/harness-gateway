"""A small trained token tagger as a second, model-based NER baseline (eval only, not shipped in the service).

Why it exists: no GLiNER or spaCy model is available offline on the build machine (see
docs/pii-erkennung.md). To still compare a *learned* model with the rule and gazetteer
backends, this module trains a logistic-regression tagger over word shape, affix and
neighbour features. It sees no gazetteer. It is trained on a separate synthetic corpus
(different seed) whose names and places come **only** from the known pools, so every name in
the evaluation corpus marked ``lex = "unseen"`` is a name the model has never seen: a test of
what it learned from shape and context.

Needs scikit-learn (``pip install scikit-learn``), which is deliberately not a dependency
of the gateway.
"""

from __future__ import annotations

import re
from typing import Any

from pii.ner import BackendUnavailable
from pii.types import ORG, ORT, PERSON, Entity

_TOKEN = re.compile(r"\n|\w+(?:[-']\w+)*|[^\w\s]")
_TAGS = {PERSON: "PER", ORG: "ORG", ORT: "LOC"}
_BACK = {"PER": PERSON, "ORG": ORG, "LOC": ORT}


def _shape(w: str) -> str:
    out = re.sub(r"[A-ZÄÖÜ]", "X", w)
    out = re.sub(r"[a-zäöüß]", "x", out)
    out = re.sub(r"\d", "d", out)
    return re.sub(r"(.)\1{2,}", r"\1\1", out)


def _features(tokens: list[str], i: int) -> dict[str, Any]:
    w = tokens[i]
    f: dict[str, Any] = {
        "bias": 1.0, "w": w.lower(), "shape": _shape(w), "cap": w[:1].isupper(), "allcap": w.isupper() and len(w) > 1,
        "p2": w[:2].lower(), "p3": w[:3].lower(), "s2": w[-2:].lower(), "s3": w[-3:].lower(), "s4": w[-4:].lower(),
        "len": min(len(w), 12), "digit": any(c.isdigit() for c in w), "hyph": "-" in w,
    }
    for off in (-3, -2, -1, 1, 2):
        j = i + off
        if 0 <= j < len(tokens):
            f[f"{off}w"] = tokens[j].lower()
            f[f"{off}shape"] = _shape(tokens[j])
        else:
            f[f"{off}w"] = "<pad>"
    f["bol"] = i == 0 or tokens[i - 1] == "\n"
    f["sent_start"] = i == 0 or tokens[i - 1] in {"\n", ".", "!", "?", ":"}
    f["prev_cap_cur_cap"] = i > 0 and tokens[i - 1][:1].isupper() and w[:1].isupper()
    return f


def _tokenize(text: str) -> list[tuple[int, int, str]]:
    return [(m.start(), m.end(), m.group()) for m in _TOKEN.finditer(text)]


def _labels(toks: list[tuple[int, int, str]], gold: list[dict[str, Any]]) -> list[str]:
    spans = [(g["start"], g["end"], _TAGS[g["type"]]) for g in gold if g["type"] in _TAGS]
    out = ["O"] * len(toks)
    for s, e, tag in spans:
        first = True
        for k, (ts, te, _) in enumerate(toks):
            if ts >= s and te <= e:
                out[k] = ("B-" if first else "I-") + tag
                first = False
    return out


class LearnedNer:
    name = "learned"

    def __init__(self) -> None:
        try:
            from sklearn.feature_extraction import DictVectorizer  # noqa: F401
            from sklearn.linear_model import LogisticRegression  # noqa: F401
        except ImportError as exc:
            raise BackendUnavailable("scikit-learn is not installed") from exc
        self._vec: Any = None
        self._clf: Any = None

    def train(self, docs: list[dict[str, Any]]) -> "LearnedNer":
        from sklearn.feature_extraction import DictVectorizer
        from sklearn.linear_model import LogisticRegression

        xs: list[dict[str, Any]] = []
        ys: list[str] = []
        for doc in docs:
            toks = _tokenize(doc["text"])
            words = [t[2] for t in toks]
            labs = _labels(toks, doc["entities"])
            for i in range(len(toks)):
                if words[i] == "\n":
                    continue
                xs.append(_features(words, i))
                ys.append(labs[i])
        self._vec = DictVectorizer()
        matrix = self._vec.fit_transform(xs)
        self._clf = LogisticRegression(max_iter=200, C=3.0)
        self._clf.fit(matrix, ys)
        return self

    def predict(self, text: str) -> list[Entity]:
        toks = _tokenize(text)
        words = [t[2] for t in toks]
        idx = [i for i in range(len(toks)) if words[i] != "\n"]
        if not idx:
            return []
        proba = self._clf.predict_proba(self._vec.transform([_features(words, i) for i in idx]))
        classes = list(self._clf.classes_)
        tags = {i: (classes[int(p.argmax())], float(p.max())) for i, p in zip(idx, proba, strict=True)}
        out: list[Entity] = []
        cur: tuple[str, int, int, list[float]] | None = None
        for i in range(len(toks)):
            tag, conf = tags.get(i, ("O", 1.0))
            kind = tag[2:] if tag != "O" else ""
            if tag.startswith("B-") or (tag.startswith("I-") and (cur is None or cur[0] != kind)):
                if cur:
                    out.append(self._entity(cur))
                cur = (kind, toks[i][0], toks[i][1], [conf])
            elif tag.startswith("I-") and cur:
                cur = (cur[0], cur[1], toks[i][1], cur[3] + [conf])
            else:
                if cur:
                    out.append(self._entity(cur))
                cur = None
        if cur:
            out.append(self._entity(cur))
        return out

    @staticmethod
    def _entity(cur: tuple[str, int, int, list[float]]) -> Entity:
        kind, s, e, confs = cur
        return Entity(s, e, _BACK[kind], sum(confs) / len(confs), "learned")


def train_default(count: int = 900, seed: int = 1001) -> LearnedNer:
    from eval.pii.build_corpus import build_corpus

    return LearnedNer().train(build_corpus(seed, count, known_only=True))
