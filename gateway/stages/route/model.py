"""Router v1: the fast decision model (DESIGN.md (e), stage 3, version v1).

A small encoder turns the last user turn and the system message into vectors; linear heads on top
of them (plus the structural features of ``features.py``) answer three questions:

* **task class** (``CLASSES`` of the dominance table), calibrated, with abstention below a confidence
  threshold,
* **refusal risk** (0..1, calibrated) and
* **knowledge need and domain** (they feed the injection later; here they are only reported).

The model does not choose a model. It delivers the features on which stage 2 (the dominance table)
works, exactly like v0, and it is bound by the same cascade: hard rules first, the table second,
abstention last. In this package version it runs in the shadow only (``shadow.py``): it logs and
changes nothing.

Runtime needs numpy, nothing else. The encoder is behind a small protocol:

``HashingEncoder``
    Character n-gram feature hashing. No model file, deterministic, sub-millisecond. It is the
    baseline and the stand-in for tests; it is **not** a multilingual semantic encoder.
``OnnxEncoder``
    A small multilingual encoder as ONNX on CPU (``onnxruntime`` and ``tokenizers``, both optional).
    Loads local files only; there is no download and no network access anywhere in this module.

A trained model is one ``.npz`` file (weights and metadata, loadable without pickle). Loading checks
that the encoder in hand is the one the model was trained with (dimension and a probe vector), so a
swapped encoder cannot silently produce garbage.

Texts live in memory only for the length of one prediction. Nothing here logs, caches or stores
text. ``Prediction.log_view`` carries numbers and short enum values only.
"""

from __future__ import annotations

import hashlib
import json
import math
import re
import time
import zlib
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Final, Protocol

import numpy as np

from gateway.stages.route.dominance import CLASSES
from gateway.stages.route.features import Features, extract_features

FORMAT_VERSION: Final = 1
#: Inference budget from DESIGN.md (e): p95 in milliseconds on CPU.
LATENCY_BUDGET_P95_MS: Final = 30.0
#: Characters of each text that the encoder sees. A bound on the classifier input, not on what is sent upstream.
ENCODER_INPUT_CHARS: Final = 2_000
PROBE_TEXT: Final = "Prüfe, ob die Frist nach § 195 BGB bereits abgelaufen ist."

#: Classes that follow from the structure of the request (hard facts). The model never overrides them.
STRUCTURAL_CLASSES: Final = frozenset({"long_context_video", "review", "tool_calls"})

#: Order of the structural vector. Training and inference build it with the same function.
STRUCT_NAMES: Final[tuple[str, ...]] = (
    "log_tokens",
    "log_turns",
    "tools_present",
    "log_tools",
    "format_json_object",
    "format_json_schema",
    "images_present",
    "videos_present",
    "code_share",
    "lang_de",
    "lang_en",
    "effort_set",
    "stream",
)


class ModelError(Exception):
    """A model file or an encoder that cannot be used. The message never contains text of a request."""


# --------------------------------------------------------------------------- encoders


class Encoder(Protocol):
    @property
    def dim(self) -> int: ...

    @property
    def encoder_id(self) -> str: ...

    def encode(self, texts: Sequence[str]) -> np.ndarray:
        """Unit-length row vectors, shape ``(len(texts), dim)``, ``float32``."""
        ...


def _normalise(matrix: np.ndarray) -> np.ndarray:
    norms = np.linalg.norm(matrix, axis=1, keepdims=True)
    norms[norms == 0.0] = 1.0
    return (matrix / norms).astype(np.float32, copy=False)


_WORD = re.compile(r"[^\W_]+", re.UNICODE)


class HashingEncoder:
    """Signed feature hashing of character 3- to 5-grams and word unigrams (deterministic baseline)."""

    def __init__(self, dim: int = 512) -> None:
        if dim < 16:
            raise ValueError("dim must be at least 16")
        self._dim = dim

    @property
    def dim(self) -> int:
        return self._dim

    @property
    def encoder_id(self) -> str:
        return f"hashing:{self._dim}"

    def _vector(self, text: str) -> np.ndarray:
        vec = np.zeros(self._dim, dtype=np.float32)
        lowered = text[:ENCODER_INPUT_CHARS].lower()
        grams: list[str] = []
        for word in _WORD.findall(lowered):
            grams.append("w|" + word)
            padded = f" {word} "
            for size in (3, 4, 5):
                if len(padded) >= size:
                    grams.extend(padded[i : i + size] for i in range(len(padded) - size + 1))
        for gram in grams:
            code = zlib.crc32(gram.encode("utf-8"))
            vec[code % self._dim] += 1.0 if (code >> 31) & 1 else -1.0
        # sublinear weighting keeps long texts from drowning short ones
        return np.sign(vec) * np.log1p(np.abs(vec))

    def encode(self, texts: Sequence[str]) -> np.ndarray:
        if not texts:
            return np.zeros((0, self._dim), dtype=np.float32)
        return _normalise(np.stack([self._vector(t) for t in texts]))


class OnnxEncoder:
    """A small multilingual encoder as ONNX on CPU. Local files only.

    ``model_dir`` holds ``model.onnx`` and ``tokenizer.json``. ``session`` and ``tokenizer`` may be
    handed in (tests, or a session the caller configured); otherwise they are created here with
    ``onnxruntime`` and ``tokenizers`` on the CPU provider. The output is mean-pooled over the
    attention mask when it has a token axis, and taken as it is when it is already one vector.
    """

    def __init__(
        self,
        model_dir: str | Path | None = None,
        *,
        max_length: int = 256,
        prefix: str = "",
        threads: int | None = None,
        session: Any = None,
        tokenizer: Any = None,
        encoder_id: str | None = None,
    ) -> None:
        self._max_length = max_length
        self._prefix = prefix
        if session is None or tokenizer is None:
            if model_dir is None:
                raise ModelError("OnnxEncoder needs a model directory or a session and a tokenizer")
            session, tokenizer = self._open(Path(model_dir), threads)
            if encoder_id is None:
                encoder_id = "onnx:" + _file_digest(Path(model_dir) / "model.onnx")[:16]
        self._session = session
        self._tokenizer = tokenizer
        self._id = encoder_id or "onnx:injected"
        self._input_names = [i.name for i in session.get_inputs()]
        self._dim = self._probe_dim()

    @staticmethod
    def _open(model_dir: Path, threads: int | None) -> tuple[Any, Any]:
        model_path, tokenizer_path = model_dir / "model.onnx", model_dir / "tokenizer.json"
        for path in (model_path, tokenizer_path):
            if not path.is_file():
                raise ModelError(f"encoder file missing: {path.name} in {model_dir}")
        try:
            import onnxruntime  # noqa: PLC0415 - optional dependency
            from tokenizers import Tokenizer  # noqa: PLC0415 - optional dependency
        except ImportError as exc:
            raise ModelError("onnxruntime and tokenizers are needed for the ONNX encoder") from exc
        options = onnxruntime.SessionOptions()
        if threads is not None:
            options.intra_op_num_threads = threads
        session = onnxruntime.InferenceSession(str(model_path), options, providers=["CPUExecutionProvider"])
        tokenizer = Tokenizer.from_file(str(tokenizer_path))
        return session, tokenizer

    def _probe_dim(self) -> int:
        return int(self._run([PROBE_TEXT]).shape[1])

    @property
    def dim(self) -> int:
        return self._dim

    @property
    def encoder_id(self) -> str:
        return self._id

    def _run(self, texts: Sequence[str]) -> np.ndarray:
        self._tokenizer.enable_truncation(max_length=self._max_length)
        self._tokenizer.enable_padding()
        encodings = self._tokenizer.encode_batch([self._prefix + t[:ENCODER_INPUT_CHARS] for t in texts])
        ids = np.array([e.ids for e in encodings], dtype=np.int64)
        mask = np.array([e.attention_mask for e in encodings], dtype=np.int64)
        feeds: dict[str, np.ndarray] = {}
        for name in self._input_names:
            if name == "input_ids":
                feeds[name] = ids
            elif name == "attention_mask":
                feeds[name] = mask
            elif name == "token_type_ids":
                feeds[name] = np.zeros_like(ids)
        outputs = self._session.run(None, feeds)
        out = np.asarray(outputs[0], dtype=np.float32)
        if out.ndim == 3:
            weights = mask[:, :, None].astype(np.float32)
            out = (out * weights).sum(axis=1) / np.maximum(weights.sum(axis=1), 1.0)
        return out

    def encode(self, texts: Sequence[str]) -> np.ndarray:
        if not texts:
            return np.zeros((0, self._dim), dtype=np.float32)
        return _normalise(self._run(texts))


def _file_digest(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def load_encoder(spec: str) -> Encoder:
    """``hashing`` / ``hashing:<dim>`` or ``onnx:<directory>``."""
    kind, _, arg = spec.partition(":")
    if kind == "hashing":
        return HashingEncoder(int(arg) if arg else 512)
    if kind == "onnx":
        if not arg:
            raise ModelError("onnx encoder spec needs a directory: onnx:<directory>")
        return OnnxEncoder(arg)
    raise ModelError(f"unknown encoder spec '{spec.split(':')[0]}' (known: hashing, onnx)")


# --------------------------------------------------------------------------- feature vector


def structural_vector(features: Features) -> np.ndarray:
    """Structure of the request as numbers (order: ``STRUCT_NAMES``). Never raises."""
    vec = np.array(
        [
            math.log1p(max(features.tokens_est, 0)),
            math.log1p(max(features.turns, 0)),
            1.0 if features.tools else 0.0,
            math.log1p(max(features.tools, 0)),
            1.0 if features.response_format == "json_object" else 0.0,
            1.0 if features.response_format == "json_schema" else 0.0,
            1.0 if features.images else 0.0,
            1.0 if features.videos else 0.0,
            float(features.code_share),
            1.0 if features.language == "de" else 0.0,
            1.0 if features.language == "en" else 0.0,
            1.0 if features.effort else 0.0,
            1.0 if features.stream else 0.0,
        ],
        dtype=np.float32,
    )
    assert vec.shape[0] == len(STRUCT_NAMES)
    return vec


def extract_texts(body: bytes) -> tuple[str, str]:
    """The last user turn and the system message of a chat body (text parts only). Never raises.

    The result is for the encoder and for nothing else: callers must not log or store it.
    """
    try:
        data = json.loads(body)
    except (ValueError, RecursionError, UnicodeDecodeError):
        return "", ""
    messages = data.get("messages") if isinstance(data, dict) else None
    if not isinstance(messages, list):
        return "", ""
    user, system = "", []
    for message in messages:
        if not isinstance(message, dict):
            continue
        text = _message_text(message.get("content"))
        role = message.get("role")
        if role == "user":
            user = text
        elif role in ("system", "developer") and text:
            system.append(text)
    return user, "\n".join(system)


def _message_text(content: Any) -> str:
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts: list[str] = []
        for part in content:
            if isinstance(part, str):
                parts.append(part)
            elif isinstance(part, dict) and part.get("type") in (None, "text", "input_text") and isinstance(part.get("text"), str):
                parts.append(part["text"])
        return "".join(parts)
    return ""


# --------------------------------------------------------------------------- heads


def softmax(logits: np.ndarray, temperature: float = 1.0) -> np.ndarray:
    z = logits / temperature
    z = z - z.max(axis=-1, keepdims=True)
    e = np.exp(z)
    return e / e.sum(axis=-1, keepdims=True)


def sigmoid(x: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-np.clip(x, -60.0, 60.0)))


@dataclass(frozen=True)
class Heads:
    """Weights of all heads and the standardisation of the structural part."""

    struct_mean: np.ndarray
    struct_std: np.ndarray
    #: class head: ``(len(classes), D)``, bias, temperature, class names (a subset of ``CLASSES`` in a fixed order)
    cls_w: np.ndarray
    cls_b: np.ndarray
    cls_temperature: float
    classes: tuple[str, ...]
    #: refusal head: ``(D,)``
    refusal_w: np.ndarray
    refusal_b: float
    refusal_temperature: float
    #: knowledge-need head: ``(D,)``
    knowledge_w: np.ndarray
    knowledge_b: float
    knowledge_temperature: float
    #: domain head: ``(len(domains), D)``
    domain_w: np.ndarray
    domain_b: np.ndarray
    domain_temperature: float
    domains: tuple[str, ...]

    @property
    def input_dim(self) -> int:
        return int(self.cls_w.shape[1])


@dataclass(frozen=True)
class ModelMeta:
    version: str
    encoder: str
    encoder_dim: int
    #: confidence below which the class head abstains
    abstain_threshold: float
    #: refusal risk from which a request counts as high risk
    refusal_threshold: float
    knowledge_threshold: float
    #: free text for the model card: data digest, date, CV summary (no prompts)
    notes: Mapping[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class Prediction:
    #: predicted class, None when the head abstained
    cls: str | None
    #: the class with the highest probability, even if the head abstained
    top_cls: str
    confidence: float
    abstained: bool
    probabilities: Mapping[str, float]
    refusal_risk: float
    refusal_high: bool
    knowledge_need: float
    knowledge_needed: bool
    domain: str | None
    micros: int = 0

    def log_view(self) -> dict[str, Any]:
        """Numbers and enum values only."""
        return {
            "class": self.cls,
            "top_class": self.top_cls,
            "confidence": round(self.confidence, 3),
            "abstained": self.abstained,
            "refusal_risk": round(self.refusal_risk, 3),
            "refusal_high": self.refusal_high,
            "knowledge_need": round(self.knowledge_need, 3),
            "domain": self.domain,
            "us": self.micros,
        }


def merge_class(v0_class: str, prediction: Prediction) -> str:
    """The class stage 2 works on: structural facts win, an abstaining model leaves v0 in place."""
    if v0_class in STRUCTURAL_CLASSES or prediction.cls is None:
        return v0_class
    return prediction.cls


# --------------------------------------------------------------------------- the model


class RouterModel:
    def __init__(self, heads: Heads, meta: ModelMeta, encoder: Encoder, probe: np.ndarray | None = None) -> None:
        if encoder.dim != meta.encoder_dim:
            raise ModelError(f"encoder dimension {encoder.dim} does not match the model ({meta.encoder_dim})")
        expected = len(STRUCT_NAMES) + 2 * meta.encoder_dim
        if heads.input_dim != expected:
            raise ModelError(f"head input size {heads.input_dim} does not match the feature vector ({expected})")
        unknown = set(heads.classes) - set(CLASSES)
        if unknown:
            raise ModelError("unknown classes in the model: " + ", ".join(sorted(unknown)))
        self.heads = heads
        self.meta = meta
        self.encoder = encoder
        if probe is not None:
            current = encoder.encode([PROBE_TEXT])[0]
            if float(np.dot(current, probe)) < 0.999:
                raise ModelError("the encoder does not reproduce the model's probe vector: wrong encoder or version")

    # ---- feature vector (shared with training)

    def vector(self, features: Features, user: str, system: str) -> np.ndarray:
        return build_vector(self.heads, features, self.encoder.encode([user, system]))

    def predict(self, features: Features, user: str, system: str) -> Prediction:
        started = time.perf_counter_ns()
        x = self.vector(features, user, system)
        prediction = self.predict_vector(x)
        return Prediction(**{**prediction.__dict__, "micros": (time.perf_counter_ns() - started) // 1_000})

    def predict_body(self, body: bytes) -> Prediction:
        features = extract_features(body)
        user, system = extract_texts(body)
        return self.predict(features, user, system)

    def predict_vector(self, x: np.ndarray) -> Prediction:
        h, m = self.heads, self.meta
        x = np.asarray(x, dtype=np.float64)
        # np.dot rather than ``@``: numpy's matmul raises spurious floating-point warnings on some BLAS builds
        probs = softmax(np.dot(x, h.cls_w.T.astype(np.float64)) + h.cls_b, h.cls_temperature)
        top = int(np.argmax(probs))
        confidence = float(probs[top])
        abstained = confidence < m.abstain_threshold
        refusal = float(sigmoid((np.dot(x, h.refusal_w.astype(np.float64)) + h.refusal_b) / h.refusal_temperature))
        knowledge = float(sigmoid((np.dot(x, h.knowledge_w.astype(np.float64)) + h.knowledge_b) / h.knowledge_temperature))
        domain: str | None = None
        if h.domains:
            domain_probs = softmax(np.dot(x, h.domain_w.T.astype(np.float64)) + h.domain_b, h.domain_temperature)
            domain = str(h.domains[int(np.argmax(domain_probs))])
        return Prediction(
            cls=None if abstained else h.classes[top],
            top_cls=h.classes[top],
            confidence=confidence,
            abstained=abstained,
            probabilities={c: float(p) for c, p in zip(h.classes, probs)},
            refusal_risk=refusal,
            refusal_high=refusal >= m.refusal_threshold,
            knowledge_need=knowledge,
            knowledge_needed=knowledge >= m.knowledge_threshold,
            domain=domain,
        )

    # ---- file

    def save(self, path: str | Path) -> None:
        save_model(path, self.heads, self.meta, self.encoder)

    @classmethod
    def load(cls, path: str | Path, encoder: Encoder | None = None) -> RouterModel:
        heads, meta, probe = read_model(path)
        if encoder is None:
            if not meta.encoder.startswith("hashing"):
                raise ModelError("this model needs its encoder handed in (only the hashing baseline loads by itself)")
            encoder = load_encoder(meta.encoder)
        if encoder.encoder_id != meta.encoder:
            raise ModelError(f"the model was trained with encoder '{meta.encoder}', not '{encoder.encoder_id}'")
        return cls(heads, meta, encoder, probe)


def build_vector(heads: Heads, features: Features, embeddings: np.ndarray) -> np.ndarray:
    """``embeddings`` has two rows: the last user turn and the system message."""
    struct = (structural_vector(features) - heads.struct_mean) / heads.struct_std
    return np.concatenate([struct, embeddings[0], embeddings[1]]).astype(np.float32)


def stack_vectors(
    struct_mean: np.ndarray, struct_std: np.ndarray, features: Sequence[Features], user: np.ndarray, system: np.ndarray
) -> np.ndarray:
    """Training counterpart of ``build_vector``: same layout, many rows."""
    struct = (np.stack([structural_vector(f) for f in features]) - struct_mean) / struct_std
    return np.concatenate([struct, user, system], axis=1).astype(np.float32)


# --------------------------------------------------------------------------- file format


_ARRAYS = (
    "struct_mean", "struct_std", "cls_w", "cls_b", "refusal_w", "knowledge_w", "domain_w", "domain_b", "probe",
)


def save_model(path: str | Path, heads: Heads, meta: ModelMeta, encoder: Encoder) -> None:
    header = {
        "format": FORMAT_VERSION,
        "version": meta.version,
        "encoder": meta.encoder,
        "encoder_dim": meta.encoder_dim,
        "abstain_threshold": meta.abstain_threshold,
        "refusal_threshold": meta.refusal_threshold,
        "knowledge_threshold": meta.knowledge_threshold,
        "classes": list(heads.classes),
        "domains": list(heads.domains),
        "cls_temperature": heads.cls_temperature,
        "refusal_b": heads.refusal_b,
        "refusal_temperature": heads.refusal_temperature,
        "knowledge_b": heads.knowledge_b,
        "knowledge_temperature": heads.knowledge_temperature,
        "domain_temperature": heads.domain_temperature,
        "notes": dict(meta.notes),
    }
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    with target.open("wb") as handle:
        np.savez(
            handle,
            header=np.array(json.dumps(header, ensure_ascii=False)),
            struct_mean=heads.struct_mean, struct_std=heads.struct_std,
            cls_w=heads.cls_w, cls_b=heads.cls_b,
            refusal_w=heads.refusal_w, knowledge_w=heads.knowledge_w,
            domain_w=heads.domain_w, domain_b=heads.domain_b,
            probe=encoder.encode([PROBE_TEXT])[0],
        )


def read_model(path: str | Path) -> tuple[Heads, ModelMeta, np.ndarray]:
    try:
        with np.load(Path(path), allow_pickle=False) as archive:
            arrays = {name: np.asarray(archive[name]) for name in _ARRAYS}
            header = json.loads(str(archive["header"]))
    except (OSError, ValueError, KeyError) as exc:
        raise ModelError(f"model file unusable ({type(exc).__name__})") from exc
    if header.get("format") != FORMAT_VERSION:
        raise ModelError(f"model format {header.get('format')!r} is not supported (expected {FORMAT_VERSION})")
    for name, value in arrays.items():
        if not np.all(np.isfinite(value)):
            raise ModelError(f"model array '{name}' holds non-finite values")
    for key in ("cls_temperature", "refusal_temperature", "knowledge_temperature", "domain_temperature"):
        if not (isinstance(header.get(key), (int, float)) and header[key] > 0):
            raise ModelError(f"model field '{key}' must be positive")
    if np.any(arrays["struct_std"] <= 0):
        raise ModelError("structural standard deviations must be positive")
    heads = Heads(
        struct_mean=arrays["struct_mean"], struct_std=arrays["struct_std"],
        cls_w=arrays["cls_w"], cls_b=arrays["cls_b"], cls_temperature=float(header["cls_temperature"]),
        classes=tuple(str(c) for c in header["classes"]),
        refusal_w=arrays["refusal_w"], refusal_b=float(header["refusal_b"]),
        refusal_temperature=float(header["refusal_temperature"]),
        knowledge_w=arrays["knowledge_w"], knowledge_b=float(header["knowledge_b"]),
        knowledge_temperature=float(header["knowledge_temperature"]),
        domain_w=arrays["domain_w"], domain_b=arrays["domain_b"],
        domain_temperature=float(header["domain_temperature"]), domains=tuple(str(d) for d in header["domains"]),
    )
    meta = ModelMeta(
        version=str(header["version"]), encoder=str(header["encoder"]), encoder_dim=int(header["encoder_dim"]),
        abstain_threshold=float(header["abstain_threshold"]), refusal_threshold=float(header["refusal_threshold"]),
        knowledge_threshold=float(header["knowledge_threshold"]), notes=dict(header.get("notes", {})),
    )
    return heads, meta, arrays["probe"]


# --------------------------------------------------------------------------- latency


@dataclass(frozen=True)
class Latency:
    n: int
    p50_ms: float
    p95_ms: float
    max_ms: float
    budget_ms: float = LATENCY_BUDGET_P95_MS

    @property
    def within_budget(self) -> bool:
        return self.p95_ms <= self.budget_ms


def measure_latency(model: RouterModel, bodies: Sequence[bytes], *, repeats: int = 1, warmup: int = 3) -> Latency:
    """End-to-end time of ``predict_body`` (parse, encode, heads), one request at a time, in milliseconds."""
    if not bodies:
        raise ValueError("need at least one request body")
    for body in list(bodies)[:warmup]:
        model.predict_body(body)
    samples: list[float] = []
    for _ in range(repeats):
        for body in bodies:
            started = time.perf_counter_ns()
            model.predict_body(body)
            samples.append((time.perf_counter_ns() - started) / 1e6)
    ordered = sorted(samples)

    def pct(q: float) -> float:
        return ordered[min(len(ordered) - 1, math.ceil(q * len(ordered)) - 1)]

    return Latency(n=len(ordered), p50_ms=pct(0.50), p95_ms=pct(0.95), max_ms=ordered[-1])
