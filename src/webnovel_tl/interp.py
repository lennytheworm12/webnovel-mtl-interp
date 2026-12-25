"""Pure-PyTorch mechanistic interpretability hooks, probes, X-Ray IR, and causal steering.

Design contract:
- Zero top-level ``torch`` / ``numpy`` / ``sklearn`` imports so pure-stdlib parts of
  ``webnovel_tl`` remain dependency-free. ML libraries are imported lazily inside the
  hook/math functions that require them.
- Canonical direction orientation: every fitted direction ``v_hat`` is a unit-norm vector
  pointing from **stiff MTL / translationese (negative) -> natural literary prose (positive)**.
  - ``SteeringMode.ADD`` applies ``h <- h + alpha * scale * v_hat`` (``alpha > 0`` improves
    prose; ``alpha < 0`` degrades prose into translationese as a causal control).
  - ``SteeringMode.ABLATE`` projects out only the positive stiff-MTL component
    ``u_mtl = -v_hat``: ``h <- h - alpha * max(0, dot(u_mtl, h)) * u_mtl`` (``alpha >= 0``).
- Explicit text-serializable JSON IRs (``DirectionArtifact``, ``XRayDocument``,
  ``HookVerificationReport``) with strict verifiers bridge GPU runs on Colab and local
  plotting/HTML rendering.
"""

from __future__ import annotations

import json
import math
import random
from dataclasses import dataclass
from enum import Enum
from typing import Any, Literal, Mapping, Sequence

_MULTIMODAL_EXCLUDE_SUBSTRINGS: tuple[str, ...] = (
    "vision",
    "audio",
    "multi_modal",
    "multimodal",
    "visual",
    "mm_projector",
)

_UNIT_NORM_TOL = 1e-3
ApplyScope = Literal["all", "generation", "last_token"]


class SteeringMode(str, Enum):
    """Residual-stream intervention mode during forward passes / generation."""

    ADD = "add"
    ABLATE = "ablate"


class InterpVerificationError(ValueError):
    """Raised when an interpretability IR artifact fails invariant verification."""

    def __init__(self, violations: Sequence[str]) -> None:
        self.violations = tuple(violations)
        summary = "; ".join(self.violations)
        super().__init__(
            f"Interp IR verification failed ({len(self.violations)} violation(s)): {summary}"
        )


def _is_finite_number(val: Any) -> bool:
    return isinstance(val, (int, float)) and not isinstance(val, bool) and math.isfinite(float(val))


def _l2_norm(vec: Sequence[float]) -> float:
    return math.sqrt(sum(float(x) * float(x) for x in vec))


def _unit_normalize(vec: Sequence[float]) -> tuple[float, ...]:
    norm = _l2_norm(vec)
    if not math.isfinite(norm) or norm <= 1e-12:
        raise ValueError(f"Cannot normalize near-zero or non-finite vector (norm={norm!r})")
    return tuple(float(x) / norm for x in vec)


def _dot(a: Sequence[float], b: Sequence[float]) -> float:
    if len(a) != len(b):
        raise ValueError(f"Vector length mismatch: {len(a)} != {len(b)}")
    return sum(float(x) * float(y) for x, y in zip(a, b))


def orthogonalize_direction(
    target: "DirectionArtifact",
    against: "DirectionArtifact | Sequence[float]",
    *,
    label: str | None = None,
) -> "DirectionArtifact":
    """Gram-Schmidt orthogonalize ``target`` against ``against`` and re-unit-normalize.

    Computes ``v_perp = normalize(v_target - ((v_target · v_against) / ||v_against||^2) * v_against)``
    so stacking two directions (e.g. ``idiom_calque ⊥ dialogue_honorific`` at L26) cannot fight
    along their shared component.
    """
    assert_valid_direction_artifact(target)
    if isinstance(against, DirectionArtifact):
        assert_valid_direction_artifact(against)
        against_vec: Sequence[float] = against.direction
        against_label = against.label
    else:
        against_vec = tuple(float(x) for x in against)
        against_label = "vector"
    if len(against_vec) != target.hidden_size:
        raise ValueError(
            f"orthogonalize_direction dim mismatch: target={target.hidden_size}, against={len(against_vec)}"
        )
    denom = _dot(against_vec, against_vec)
    if not math.isfinite(denom) or denom <= 1e-12:
        raise ValueError("Cannot orthogonalize against a near-zero vector")
    proj_coef = _dot(target.direction, against_vec) / denom
    residual = [float(t) - proj_coef * float(a) for t, a in zip(target.direction, against_vec)]
    unit_perp = _unit_normalize(residual)
    meta = dict(target.metadata)
    meta["orthogonalized_against"] = against_label
    meta["pre_ortho_cosine"] = f"{_dot(target.direction, _unit_normalize(against_vec)):.6f}"
    out = DirectionArtifact(
        model_id=target.model_id,
        layer_index=target.layer_index,
        hidden_size=target.hidden_size,
        method=f"{target.method}_gs_ortho",
        label=label or f"{target.label}_perp_{against_label}",
        direction=unit_perp,
        mean_residual_norm=target.mean_residual_norm,
        score_mean=target.score_mean,
        score_std=target.score_std,
        train_pair_count=target.train_pair_count,
        metadata=tuple(sorted(meta.items())),
    )
    assert_valid_direction_artifact(out)
    return out


def random_unit_direction(hidden_size: int, *, seed: int = 42) -> tuple[float, ...]:
    """Generate a deterministic, isotropic random unit vector for causal control tests."""
    if hidden_size < 1:
        raise ValueError(f"hidden_size must be >= 1, got {hidden_size}")
    rng = random.Random(seed)
    for _ in range(16):
        vec = [rng.gauss(0.0, 1.0) for _ in range(hidden_size)]
        norm = _l2_norm(vec)
        if norm > 1e-9:
            return tuple(x / norm for x in vec)
    raise RuntimeError("Failed to sample non-degenerate random unit direction")


def compute_auroc(labels: Sequence[int], scores: Sequence[float]) -> float:
    """Compute exact Mann-Whitney U AUROC with mid-rank tie handling (pure stdlib)."""
    if len(labels) != len(scores):
        raise ValueError(f"labels ({len(labels)}) and scores ({len(scores)}) length mismatch")
    if not labels:
        raise ValueError("labels must be non-empty")

    pos_count = 0
    neg_count = 0
    pairs: list[tuple[float, int]] = []
    for y, s in zip(labels, scores):
        if y not in (0, 1) or isinstance(y, bool):
            raise ValueError(f"labels must contain binary 0/1 ints, got {y!r}")
        if not _is_finite_number(s):
            raise ValueError(f"scores must be finite floats, got {s!r}")
        if y == 1:
            pos_count += 1
        else:
            neg_count += 1
        pairs.append((float(s), int(y)))

    if pos_count == 0 or neg_count == 0:
        raise ValueError("compute_auroc requires at least one positive (1) and one negative (0) label")

    pairs.sort(key=lambda item: item[0])
    rank_sum_pos = 0.0
    idx = 0
    n = len(pairs)
    while idx < n:
        end = idx + 1
        while end < n and pairs[end][0] == pairs[idx][0]:
            end += 1
        avg_rank = 0.5 * ((idx + 1) + end)
        for j in range(idx, end):
            if pairs[j][1] == 1:
                rank_sum_pos += avg_rank
        idx = end

    u_stat = rank_sum_pos - (pos_count * (pos_count + 1)) / 2.0
    return u_stat / float(pos_count * neg_count)


def compute_cosine_matrix(
    directions: Mapping[str, Sequence[float]],
) -> dict[str, dict[str, float]]:
    """Compute pairwise cosine similarity matrix across named directions."""
    if not directions:
        return {}
    names = list(directions.keys())
    normed = {name: _unit_normalize(vec) for name, vec in directions.items()}
    dims = {len(v) for v in normed.values()}
    if len(dims) != 1:
        raise ValueError(f"All directions must share hidden_size, got dims={sorted(dims)}")
    matrix: dict[str, dict[str, float]] = {}
    for a in names:
        row: dict[str, float] = {}
        for b in names:
            sim = max(-1.0, min(1.0, _dot(normed[a], normed[b])))
            row[b] = round(sim, 6)
        matrix[a] = row
    return matrix


# ---------------------------------------------------------------------------
# Explicit JSON IRs & Verifiers
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class DirectionArtifact:
    """Self-contained, verifiable linear direction in residual space (bad -> good)."""

    model_id: str
    layer_index: int
    hidden_size: int
    method: str
    label: str
    direction: tuple[float, ...]
    mean_residual_norm: float
    score_mean: float = 0.0
    score_std: float = 1.0
    train_pair_count: int = 0
    metadata: tuple[tuple[str, str], ...] = ()

    def to_dict(self) -> dict[str, Any]:
        assert_valid_direction_artifact(self)
        return {
            "type": "direction_artifact",
            "model_id": self.model_id,
            "layer_index": self.layer_index,
            "hidden_size": self.hidden_size,
            "method": self.method,
            "label": self.label,
            "direction": list(self.direction),
            "mean_residual_norm": self.mean_residual_norm,
            "score_mean": self.score_mean,
            "score_std": self.score_std,
            "train_pair_count": self.train_pair_count,
            "metadata": dict(sorted(self.metadata)),
        }


def verify_direction_artifact(artifact: DirectionArtifact) -> list[str]:
    """Check all structural and numerical invariants of a DirectionArtifact."""
    violations: list[str] = []
    if not artifact.model_id.strip():
        violations.append("model_id must be non-empty")
    if artifact.layer_index < 0:
        violations.append(f"layer_index must be >= 0, got {artifact.layer_index}")
    if artifact.hidden_size < 1:
        violations.append(f"hidden_size must be >= 1, got {artifact.hidden_size}")
    if not artifact.method.strip():
        violations.append("method must be non-empty")
    if not artifact.label.strip():
        violations.append("label must be non-empty")
    if len(artifact.direction) != artifact.hidden_size:
        violations.append(
            f"direction length ({len(artifact.direction)}) != hidden_size ({artifact.hidden_size})"
        )
    elif not all(_is_finite_number(x) for x in artifact.direction):
        violations.append("direction contains non-finite values")
    else:
        norm = _l2_norm(artifact.direction)
        if abs(norm - 1.0) > _UNIT_NORM_TOL:
            violations.append(f"direction must be unit-normalized (norm={norm:.6f})")
    if not _is_finite_number(artifact.mean_residual_norm) or artifact.mean_residual_norm <= 0.0:
        violations.append(
            f"mean_residual_norm must be finite and > 0, got {artifact.mean_residual_norm!r}"
        )
    if not _is_finite_number(artifact.score_mean):
        violations.append(f"score_mean must be finite, got {artifact.score_mean!r}")
    if not _is_finite_number(artifact.score_std) or artifact.score_std <= 0.0:
        violations.append(f"score_std must be finite and > 0, got {artifact.score_std!r}")
    if artifact.train_pair_count < 0:
        violations.append(f"train_pair_count must be >= 0, got {artifact.train_pair_count}")
    return violations


def assert_valid_direction_artifact(artifact: DirectionArtifact) -> None:
    """Assert DirectionArtifact invariants."""
    violations = verify_direction_artifact(artifact)
    if violations:
        raise InterpVerificationError(violations)


def dump_direction_json(artifact: DirectionArtifact) -> str:
    """Serialize a verified DirectionArtifact to canonical UTF-8 JSON."""
    return json.dumps(artifact.to_dict(), ensure_ascii=False, sort_keys=True, indent=2) + "\n"


def load_direction_json(text: str) -> DirectionArtifact:
    """Parse and verify a DirectionArtifact from JSON text."""
    try:
        raw = json.loads(text)
    except json.JSONDecodeError as exc:
        raise ValueError(f"Malformed DirectionArtifact JSON: {exc.msg}") from exc
    if not isinstance(raw, dict) or raw.get("type") != "direction_artifact":
        raise ValueError("Expected JSON object with type='direction_artifact'")
    vec = raw.get("direction")
    if not isinstance(vec, list):
        raise ValueError("Field 'direction' must be a list of floats")
    meta_raw = raw.get("metadata", {})
    if not isinstance(meta_raw, dict):
        raise ValueError("Field 'metadata' must be an object")
    artifact = DirectionArtifact(
        model_id=str(raw.get("model_id", "")),
        layer_index=int(raw["layer_index"]),
        hidden_size=int(raw["hidden_size"]),
        method=str(raw.get("method", "")),
        label=str(raw.get("label", "")),
        direction=tuple(float(x) for x in vec),
        mean_residual_norm=float(raw["mean_residual_norm"]),
        score_mean=float(raw.get("score_mean", 0.0)),
        score_std=float(raw.get("score_std", 1.0)),
        train_pair_count=int(raw.get("train_pair_count", 0)),
        metadata=tuple(sorted((str(k), str(v)) for k, v in meta_raw.items())),
    )
    assert_valid_direction_artifact(artifact)
    return artifact


@dataclass(frozen=True)
class XRayToken:
    """Single token projection entry in a Translationese X-Ray document."""

    index: int
    token_id: int
    text: str
    char_start: int
    char_end: int
    raw_score: float
    z_score: float
    stiffness: float

    def to_dict(self) -> dict[str, Any]:
        return {
            "index": self.index,
            "token_id": self.token_id,
            "text": self.text,
            "char_start": self.char_start,
            "char_end": self.char_end,
            "raw_score": self.raw_score,
            "z_score": self.z_score,
            "stiffness": self.stiffness,
        }


@dataclass(frozen=True)
class XRayDocument:
    """Explicit token-level X-Ray IR dumped from GPU and rendered offline."""

    doc_id: str
    model_id: str
    layer_index: int
    direction_label: str
    text: str
    tokens: tuple[XRayToken, ...]
    mean_stiffness: float
    max_stiffness: float
    p90_stiffness: float
    metadata: tuple[tuple[str, str], ...] = ()

    def to_dict(self) -> dict[str, Any]:
        assert_valid_xray_document(self)
        return {
            "type": "xray_document",
            "doc_id": self.doc_id,
            "model_id": self.model_id,
            "layer_index": self.layer_index,
            "direction_label": self.direction_label,
            "text": self.text,
            "tokens": [tok.to_dict() for tok in self.tokens],
            "mean_stiffness": self.mean_stiffness,
            "max_stiffness": self.max_stiffness,
            "p90_stiffness": self.p90_stiffness,
            "metadata": dict(sorted(self.metadata)),
        }


def _percentile(sorted_vals: Sequence[float], q: float) -> float:
    if not sorted_vals:
        return 0.0
    pos = max(0, min(len(sorted_vals) - 1, int(math.ceil(q * len(sorted_vals))) - 1))
    return float(sorted_vals[pos])


def verify_xray_document(doc: XRayDocument) -> list[str]:
    """Verify all structural and span invariants on an XRayDocument."""
    violations: list[str] = []
    if not doc.doc_id.strip():
        violations.append("doc_id must be non-empty")
    if not doc.model_id.strip():
        violations.append("model_id must be non-empty")
    if doc.layer_index < 0:
        violations.append(f"layer_index must be >= 0, got {doc.layer_index}")
    if not doc.direction_label.strip():
        violations.append("direction_label must be non-empty")
    if not doc.tokens:
        violations.append("tokens must be non-empty")

    text_len = len(doc.text)
    for expected_idx, tok in enumerate(doc.tokens):
        if tok.index != expected_idx:
            violations.append(f"tokens[{expected_idx}].index is {tok.index}, expected {expected_idx}")
        if tok.token_id < 0:
            violations.append(f"tokens[{expected_idx}].token_id must be >= 0")
        if not (0 <= tok.char_start <= tok.char_end <= text_len):
            violations.append(
                f"tokens[{expected_idx}] invalid char span [{tok.char_start}, {tok.char_end}] "
                f"for text length {text_len}"
            )
        if not (
            _is_finite_number(tok.raw_score)
            and _is_finite_number(tok.z_score)
            and _is_finite_number(tok.stiffness)
        ):
            violations.append(f"tokens[{expected_idx}] contains non-finite scores")

    if not (
        _is_finite_number(doc.mean_stiffness)
        and _is_finite_number(doc.max_stiffness)
        and _is_finite_number(doc.p90_stiffness)
    ):
        violations.append("summary stiffness stats must be finite")

    return violations


def assert_valid_xray_document(doc: XRayDocument) -> None:
    """Assert XRayDocument invariants."""
    violations = verify_xray_document(doc)
    if violations:
        raise InterpVerificationError(violations)


def dump_xray_json(doc: XRayDocument) -> str:
    """Serialize a verified XRayDocument to canonical UTF-8 JSON."""
    return json.dumps(doc.to_dict(), ensure_ascii=False, sort_keys=True, indent=2) + "\n"


def load_xray_json(text: str) -> XRayDocument:
    """Parse and verify an XRayDocument from JSON text."""
    try:
        raw = json.loads(text)
    except json.JSONDecodeError as exc:
        raise ValueError(f"Malformed XRayDocument JSON: {exc.msg}") from exc
    if not isinstance(raw, dict) or raw.get("type") != "xray_document":
        raise ValueError("Expected JSON object with type='xray_document'")
    raw_tokens = raw.get("tokens")
    if not isinstance(raw_tokens, list):
        raise ValueError("Field 'tokens' must be a list")
    tokens = tuple(
        XRayToken(
            index=int(t["index"]),
            token_id=int(t["token_id"]),
            text=str(t["text"]),
            char_start=int(t["char_start"]),
            char_end=int(t["char_end"]),
            raw_score=float(t["raw_score"]),
            z_score=float(t["z_score"]),
            stiffness=float(t["stiffness"]),
        )
        for t in raw_tokens
    )
    meta_raw = raw.get("metadata", {})
    if not isinstance(meta_raw, dict):
        raise ValueError("Field 'metadata' must be an object")
    doc = XRayDocument(
        doc_id=str(raw.get("doc_id", "")),
        model_id=str(raw.get("model_id", "")),
        layer_index=int(raw["layer_index"]),
        direction_label=str(raw.get("direction_label", "")),
        text=str(raw.get("text", "")),
        tokens=tokens,
        mean_stiffness=float(raw["mean_stiffness"]),
        max_stiffness=float(raw["max_stiffness"]),
        p90_stiffness=float(raw["p90_stiffness"]),
        metadata=tuple(sorted((str(k), str(v)) for k, v in meta_raw.items())),
    )
    assert_valid_xray_document(doc)
    return doc


@dataclass(frozen=True)
class ProbeMetrics:
    """Held-out evaluation summary for a single layer's probe or CAA direction."""

    layer_index: int
    method: str
    train_auroc: float
    eval_auroc: float | None = None
    eval_accuracy: float | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "layer_index": self.layer_index,
            "method": self.method,
            "train_auroc": self.train_auroc,
            "eval_auroc": self.eval_auroc,
            "eval_accuracy": self.eval_accuracy,
        }


@dataclass(frozen=True)
class HookVerificationReport:
    """Structured telemetry proving residual hooks and causal steering work on a model."""

    model_id: str
    model_class: str
    layers_path: str
    num_layers: int
    hidden_size: int
    seq_len: int
    dtype: str
    layer_norms: tuple[float, ...]
    steering_delta_l2: float
    hooks_cleaned_up: bool
    peak_vram_gb: float | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "type": "hook_verification_report",
            "model_id": self.model_id,
            "model_class": self.model_class,
            "layers_path": self.layers_path,
            "num_layers": self.num_layers,
            "hidden_size": self.hidden_size,
            "seq_len": self.seq_len,
            "dtype": self.dtype,
            "layer_norms": [round(x, 4) for x in self.layer_norms],
            "steering_delta_l2": round(self.steering_delta_l2, 6),
            "hooks_cleaned_up": self.hooks_cleaned_up,
            "peak_vram_gb": round(self.peak_vram_gb, 3) if self.peak_vram_gb is not None else None,
        }


# ---------------------------------------------------------------------------
# Direction Fitting (Pure Python / Optional sklearn)
# ---------------------------------------------------------------------------


def fit_caa_direction(
    good_vectors: Sequence[Sequence[float]],
    bad_vectors: Sequence[Sequence[float]],
    *,
    model_id: str,
    layer_index: int,
    label: str = "translationese",
    eval_good: Sequence[Sequence[float]] | None = None,
    eval_bad: Sequence[Sequence[float]] | None = None,
    metadata: Mapping[str, str] | None = None,
) -> tuple[DirectionArtifact, ProbeMetrics]:
    """Fit a Difference-in-Means (CAA) direction pointing from bad -> good."""
    if not good_vectors or not bad_vectors:
        raise ValueError("good_vectors and bad_vectors must be non-empty")
    if len(good_vectors) != len(bad_vectors):
        raise ValueError(
            f"Matched CAA requires equal counts: good={len(good_vectors)} vs bad={len(bad_vectors)}"
        )

    dim = len(good_vectors[0])
    if dim < 1:
        raise ValueError("Vectors must have hidden_size >= 1")
    for vec in (*good_vectors, *bad_vectors):
        if len(vec) != dim:
            raise ValueError(f"Inconsistent vector dimension: expected {dim}, got {len(vec)}")

    n = len(good_vectors)
    diff = [0.0] * dim
    norm_sum = 0.0
    for g_vec, b_vec in zip(good_vectors, bad_vectors):
        norm_sum += _l2_norm(g_vec) + _l2_norm(b_vec)
        for j in range(dim):
            diff[j] += (float(g_vec[j]) - float(b_vec[j])) / n

    unit_dir = _unit_normalize(diff)
    mean_res_norm = norm_sum / (2.0 * n)

    train_good_scores = [_dot(v, unit_dir) for v in good_vectors]
    train_bad_scores = [_dot(v, unit_dir) for v in bad_vectors]
    all_train_scores = train_good_scores + train_bad_scores
    score_mean = sum(all_train_scores) / len(all_train_scores)
    variance = sum((s - score_mean) ** 2 for s in all_train_scores) / len(all_train_scores)
    score_std = math.sqrt(variance) if variance > 1e-12 else 1.0

    train_labels = [1] * len(train_good_scores) + [0] * len(train_bad_scores)
    train_auroc = compute_auroc(train_labels, all_train_scores)

    eval_auroc: float | None = None
    eval_acc: float | None = None
    if eval_good is not None and eval_bad is not None and eval_good and eval_bad:
        eg_scores = [_dot(v, unit_dir) for v in eval_good]
        eb_scores = [_dot(v, unit_dir) for v in eval_bad]
        e_labels = [1] * len(eg_scores) + [0] * len(eb_scores)
        e_scores = eg_scores + eb_scores
        eval_auroc = compute_auroc(e_labels, e_scores)
        correct = sum(1 for s in eg_scores if s >= score_mean) + sum(
            1 for s in eb_scores if s < score_mean
        )
        eval_acc = correct / len(e_scores)

    artifact = DirectionArtifact(
        model_id=model_id,
        layer_index=layer_index,
        hidden_size=dim,
        method="caa",
        label=label,
        direction=unit_dir,
        mean_residual_norm=mean_res_norm,
        score_mean=score_mean,
        score_std=score_std,
        train_pair_count=n,
        metadata=tuple(sorted((str(k), str(v)) for k, v in (metadata or {}).items())),
    )
    assert_valid_direction_artifact(artifact)
    metrics = ProbeMetrics(
        layer_index=layer_index,
        method="caa",
        train_auroc=round(train_auroc, 6),
        eval_auroc=round(eval_auroc, 6) if eval_auroc is not None else None,
        eval_accuracy=round(eval_acc, 6) if eval_acc is not None else None,
    )
    return artifact, metrics


def fit_linear_probe(
    good_vectors: Sequence[Sequence[float]],
    bad_vectors: Sequence[Sequence[float]],
    *,
    model_id: str,
    layer_index: int,
    label: str = "translationese",
    c: float = 1.0,
    max_iter: int = 1000,
    seed: int = 42,
    eval_good: Sequence[Sequence[float]] | None = None,
    eval_bad: Sequence[Sequence[float]] | None = None,
    metadata: Mapping[str, str] | None = None,
) -> tuple[DirectionArtifact, ProbeMetrics]:
    """Fit an L2-regularized logistic regression probe pointing from bad -> good."""
    if not good_vectors or not bad_vectors:
        raise ValueError("good_vectors and bad_vectors must be non-empty")
    if c <= 0.0:
        raise ValueError(f"Regularization C must be > 0, got {c}")
    if max_iter < 1:
        raise ValueError(f"max_iter must be >= 1, got {max_iter}")

    import numpy as np
    from sklearn.linear_model import LogisticRegression

    x_good = np.asarray(good_vectors, dtype=np.float64)
    x_bad = np.asarray(bad_vectors, dtype=np.float64)
    if x_good.ndim != 2 or x_bad.ndim != 2 or x_good.shape[1] != x_bad.shape[1]:
        raise ValueError(
            f"Expected 2D arrays with equal hidden_size, got {x_good.shape} and {x_bad.shape}"
        )

    x_train = np.vstack([x_good, x_bad])
    y_train = np.concatenate(
        [np.ones(len(x_good), dtype=np.int64), np.zeros(len(x_bad), dtype=np.int64)]
    )
    clf = LogisticRegression(C=c, max_iter=max_iter, random_state=seed)
    clf.fit(x_train, y_train)

    weights = clf.coef_[0].tolist()
    unit_dir = _unit_normalize(weights)
    mean_res_norm = float(np.linalg.norm(x_train, axis=1).mean())

    train_scores = (x_train @ np.asarray(unit_dir, dtype=np.float64)).tolist()
    score_mean = float(np.mean(train_scores))
    score_std = float(np.std(train_scores))
    if score_std <= 1e-12:
        score_std = 1.0
    train_auroc = compute_auroc(y_train.tolist(), train_scores)

    eval_auroc: float | None = None
    eval_acc: float | None = None
    if eval_good is not None and eval_bad is not None and eval_good and eval_bad:
        eg = np.asarray(eval_good, dtype=np.float64)
        eb = np.asarray(eval_bad, dtype=np.float64)
        x_eval = np.vstack([eg, eb])
        y_eval = [1] * len(eg) + [0] * len(eb)
        eval_scores = (x_eval @ np.asarray(unit_dir, dtype=np.float64)).tolist()
        eval_auroc = compute_auroc(y_eval, eval_scores)
        preds = clf.predict(x_eval).tolist()
        eval_acc = sum(1 for p, y in zip(preds, y_eval) if p == y) / len(y_eval)

    artifact = DirectionArtifact(
        model_id=model_id,
        layer_index=layer_index,
        hidden_size=int(x_train.shape[1]),
        method="linear_probe",
        label=label,
        direction=unit_dir,
        mean_residual_norm=mean_res_norm,
        score_mean=score_mean,
        score_std=score_std,
        train_pair_count=min(len(good_vectors), len(bad_vectors)),
        metadata=tuple(sorted((str(k), str(v)) for k, v in (metadata or {}).items())),
    )
    assert_valid_direction_artifact(artifact)
    metrics = ProbeMetrics(
        layer_index=layer_index,
        method="linear_probe",
        train_auroc=round(train_auroc, 6),
        eval_auroc=round(eval_auroc, 6) if eval_auroc is not None else None,
        eval_accuracy=round(eval_acc, 6) if eval_acc is not None else None,
    )
    return artifact, metrics


def build_xray_document(
    *,
    doc_id: str,
    text: str,
    token_ids: Sequence[int],
    token_texts: Sequence[str],
    char_spans: Sequence[tuple[int, int]],
    token_hidden_states: Sequence[Sequence[float]],
    direction: DirectionArtifact,
    metadata: Mapping[str, str] | None = None,
) -> XRayDocument:
    """Project per-token residual vectors onto a DirectionArtifact and build an XRayDocument."""
    assert_valid_direction_artifact(direction)
    n = len(token_ids)
    if not (
        n > 0
        and len(token_texts) == n
        and len(char_spans) == n
        and len(token_hidden_states) == n
    ):
        raise ValueError(
            "token_ids, token_texts, char_spans, and token_hidden_states must be non-empty and equal length"
        )

    tokens: list[XRayToken] = []
    stiffness_vals: list[float] = []
    for idx in range(n):
        raw = _dot(token_hidden_states[idx], direction.direction)
        z = (raw - direction.score_mean) / direction.score_std
        stiff = -z
        stiffness_vals.append(stiff)
        c_start, c_end = char_spans[idx]
        tokens.append(
            XRayToken(
                index=idx,
                token_id=int(token_ids[idx]),
                text=str(token_texts[idx]),
                char_start=int(c_start),
                char_end=int(c_end),
                raw_score=round(raw, 6),
                z_score=round(z, 6),
                stiffness=round(stiff, 6),
            )
        )

    sorted_stiff = sorted(stiffness_vals)
    doc = XRayDocument(
        doc_id=doc_id,
        model_id=direction.model_id,
        layer_index=direction.layer_index,
        direction_label=direction.label,
        text=text,
        tokens=tuple(tokens),
        mean_stiffness=round(sum(stiffness_vals) / n, 6),
        max_stiffness=round(sorted_stiff[-1], 6),
        p90_stiffness=round(_percentile(sorted_stiff, 0.90), 6),
        metadata=tuple(sorted((str(k), str(v)) for k, v in (metadata or {}).items())),
    )
    assert_valid_xray_document(doc)
    return doc


# ---------------------------------------------------------------------------
# Pure-PyTorch Backbone Resolution, Residual Capture, and Causal Steering
# ---------------------------------------------------------------------------


def _is_multimodal_path(path: str) -> bool:
    lower = path.lower()
    return any(sub in lower for sub in _MULTIMODAL_EXCLUDE_SUBSTRINGS)


def _unwrap_base_model(model: Any) -> Any:
    current = model
    for _ in range(4):
        if hasattr(current, "get_base_model") and callable(current.get_base_model):
            next_obj = current.get_base_model()
            if next_obj is not None and next_obj is not current:
                current = next_obj
                continue
        break
    return current


def resolve_text_layers_with_path(model: Any) -> tuple[Any, str]:
    """Locate the text decoder ``nn.ModuleList`` across Qwen3, Gemma-3/4, Llama, and PeftModel.

    Explicitly excludes vision/audio towers on multimodal wrappers such as
    ``Gemma4ForConditionalGeneration`` and ``Gemma4UnifiedForConditionalGeneration``.
    """
    import torch.nn as nn

    base = _unwrap_base_model(model)
    candidate_paths: tuple[tuple[str, ...], ...] = (
        ("model", "language_model", "layers"),
        ("language_model", "model", "layers"),
        ("language_model", "layers"),
        ("model", "layers"),
        ("transformer", "h"),
        ("layers",),
    )

    for parts in candidate_paths:
        obj = base
        ok = True
        for attr in parts:
            obj = getattr(obj, attr, None)
            if obj is None:
                ok = False
                break
        if ok and isinstance(obj, nn.ModuleList) and len(obj) > 0:
            path = ".".join(parts)
            if not _is_multimodal_path(path):
                return obj, path

    # Fallback: search named_modules for a non-multimodal ModuleList ending in layers/h/blocks.
    scored: list[tuple[int, str, nn.ModuleList]] = []
    if hasattr(base, "named_modules") and callable(base.named_modules):
        for name, mod in base.named_modules():
            if not name or not isinstance(mod, nn.ModuleList) or len(mod) == 0:
                continue
            if _is_multimodal_path(name):
                continue
            leaf = name.rsplit(".", 1)[-1]
            if leaf not in {"layers", "h", "blocks"}:
                continue
            priority = 2 if "language_model" in name.split(".") else 1
            scored.append((priority, name, mod))

    if scored:
        scored.sort(key=lambda item: (-item[0], len(item[1]), item[1]))
        _, path, mod_list = scored[0]
        return mod_list, path

    raise ValueError(
        f"Could not resolve text decoder layers on {type(model).__name__} "
        f"(unwrapped={type(base).__name__})"
    )


def resolve_text_layers(model: Any) -> Any:
    """Return the text decoder ``nn.ModuleList`` for a causal or multimodal HuggingFace LM."""
    layers, _ = resolve_text_layers_with_path(model)
    return layers


def _unpack_hidden_state(output: Any) -> Any:
    import torch

    if isinstance(output, torch.Tensor):
        return output
    if isinstance(output, (tuple, list)) and output and isinstance(output[0], torch.Tensor):
        return output[0]
    raise TypeError(
        f"Unsupported decoder layer hook output type: {type(output).__name__}"
    )


def _repack_hidden_state(output: Any, new_hidden: Any) -> Any:
    import torch

    if isinstance(output, torch.Tensor):
        return new_hidden
    if isinstance(output, tuple):
        return (new_hidden,) + output[1:]
    if isinstance(output, list):
        return [new_hidden, *output[1:]]
    raise TypeError(f"Unsupported decoder layer hook output type: {type(output).__name__}")


def _validate_layer_indices(layer_indices: Sequence[int] | None, num_layers: int) -> tuple[int, ...]:
    if layer_indices is None:
        return tuple(range(num_layers))
    resolved: list[int] = []
    seen: set[int] = set()
    for idx in layer_indices:
        if isinstance(idx, bool) or not isinstance(idx, int):
            raise ValueError(f"Layer index must be int, got {idx!r}")
        if not (0 <= idx < num_layers):
            raise ValueError(f"Layer index {idx} out of range [0, {num_layers})")
        if idx not in seen:
            seen.add(idx)
            resolved.append(idx)
    if not resolved:
        raise ValueError("layer_indices must select at least one layer")
    return tuple(resolved)


class ResidualActivationCapture:
    """Context manager attaching forward hooks to capture text-layer residual streams."""

    def __init__(
        self,
        model: Any,
        *,
        layer_indices: Sequence[int] | None = None,
        detach_to_cpu: bool = True,
        cast_float32: bool = True,
    ) -> None:
        self.model = model
        self.layers, self.layers_path = resolve_text_layers_with_path(model)
        self.layer_indices = _validate_layer_indices(layer_indices, len(self.layers))
        self.detach_to_cpu = detach_to_cpu
        self.cast_float32 = cast_float32
        self._handles: list[Any] = []
        self.activations: dict[int, Any] = {}

    def clear(self) -> None:
        """Clear captured tensors from the previous forward pass."""
        self.activations.clear()

    def _make_hook(self, layer_idx: int) -> Any:
        def _hook(_module: Any, _inputs: Any, output: Any) -> None:
            hidden = _unpack_hidden_state(output).detach()
            if self.cast_float32:
                hidden = hidden.float()
            if self.detach_to_cpu:
                hidden = hidden.cpu()
            self.activations[layer_idx] = hidden

        return _hook

    def __enter__(self) -> ResidualActivationCapture:
        self.clear()
        try:
            for idx in self.layer_indices:
                handle = self.layers[idx].register_forward_hook(self._make_hook(idx))
                self._handles.append(handle)
        except Exception:
            self._remove_handles()
            raise
        return self

    def _remove_handles(self) -> None:
        for handle in self._handles:
            handle.remove()
        self._handles.clear()

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        self._remove_handles()


class SteeringContext:
    """Context manager applying norm-scaled CAA addition or directional ablation on text layers.

    ``direction`` is always unit-normalized pointing ``bad -> good``:
    - ``SteeringMode.ADD``: ``h <- h + alpha * scale * v_hat`` (supports positive & negative alpha)
    - ``SteeringMode.ABLATE``: ``h <- h + alpha * max(0, -dot(v_hat, h)) * v_hat`` (``alpha >= 0``)
    """

    def __init__(
        self,
        model: Any,
        *,
        layer_indices: Sequence[int],
        direction: Sequence[float] | DirectionArtifact,
        alpha: float,
        mode: SteeringMode | str = SteeringMode.ADD,
        scale: float | None = None,
        apply_to: ApplyScope = "all",
    ) -> None:
        self.model = model
        self.layers, self.layers_path = resolve_text_layers_with_path(model)
        self.layer_indices = _validate_layer_indices(layer_indices, len(self.layers))

        resolved_mode = mode if isinstance(mode, SteeringMode) else SteeringMode(str(mode))
        self.mode = resolved_mode

        if not _is_finite_number(alpha):
            raise ValueError(f"alpha must be finite, got {alpha!r}")
        self.alpha = float(alpha)
        if self.mode == SteeringMode.ABLATE and self.alpha < 0.0:
            raise ValueError(
                f"SteeringMode.ABLATE requires alpha >= 0.0, got {self.alpha}; "
                "use SteeringMode.ADD with negative alpha for degradation controls"
            )
        if apply_to not in {"all", "generation", "last_token"}:
            raise ValueError(f"Unsupported apply_to scope: {apply_to!r}")
        self.apply_to: ApplyScope = apply_to

        if isinstance(direction, DirectionArtifact):
            assert_valid_direction_artifact(direction)
            self.unit_direction = direction.direction
            resolved_scale = direction.mean_residual_norm if scale is None else float(scale)
        else:
            self.unit_direction = _unit_normalize(direction)
            resolved_scale = 1.0 if scale is None else float(scale)

        if not _is_finite_number(resolved_scale) or resolved_scale <= 0.0:
            raise ValueError(f"scale must be finite and > 0, got {resolved_scale!r}")
        self.scale = resolved_scale

        self._handles: list[Any] = []
        self._cached_dirs: dict[tuple[Any, Any], Any] = {}
        self.call_count = 0

    def _get_dir_tensor(self, hidden: Any) -> Any:
        import torch

        key = (hidden.device, hidden.dtype)
        cached = self._cached_dirs.get(key)
        if cached is None:
            cached = torch.tensor(self.unit_direction, device=hidden.device, dtype=hidden.dtype)
            self._cached_dirs[key] = cached
        return cached

    def _apply_to_slice(self, slice_tensor: Any, v_hat: Any) -> Any:
        import torch

        if self.alpha == 0.0:
            return slice_tensor
        if self.mode == SteeringMode.ADD:
            return slice_tensor + (self.alpha * self.scale) * v_hat

        # Directional ablation of u_mtl = -v_hat: erase only negative v_hat projections.
        # Compute projection in fp32 for numerical precision under bf16/fp16.
        proj_bad = -(slice_tensor.float() * v_hat.float()).sum(dim=-1, keepdim=True)
        erasure = torch.clamp(proj_bad, min=0.0).to(slice_tensor.dtype)
        return slice_tensor + (self.alpha * erasure) * v_hat

    def _make_hook(self) -> Any:
        def _hook(_module: Any, _inputs: Any, output: Any) -> Any:
            self.call_count += 1
            if self.alpha == 0.0:
                return output
            hidden = _unpack_hidden_state(output)
            v_hat = self._get_dir_tensor(hidden)
            if hidden.shape[-1] != v_hat.shape[0]:
                raise ValueError(
                    f"Direction dim ({v_hat.shape[0]}) != layer hidden_size ({hidden.shape[-1]})"
                )

            if self.apply_to == "all" or (self.apply_to == "generation" and hidden.shape[1] == 1):
                modified = self._apply_to_slice(hidden, v_hat)
            else:
                # "last_token" or prefill pass of "generation" (seq_len > 1):
                # leave earlier prompt positions untouched and steer the final token only.
                modified = hidden.clone()
                modified[:, -1:, :] = self._apply_to_slice(hidden[:, -1:, :], v_hat)

            return _repack_hidden_state(output, modified)

        return _hook

    def __enter__(self) -> SteeringContext:
        self.call_count = 0
        self._cached_dirs.clear()
        try:
            for idx in self.layer_indices:
                handle = self.layers[idx].register_forward_hook(self._make_hook())
                self._handles.append(handle)
        except Exception:
            self._remove_handles()
            raise
        return self

    def _remove_handles(self) -> None:
        for handle in self._handles:
            handle.remove()
        self._handles.clear()

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        self._remove_handles()


def extract_residual_activations(
    model: Any,
    input_ids: Any,
    *,
    attention_mask: Any = None,
    layer_indices: Sequence[int] | None = None,
    pooling: Literal["none", "mean", "last"] = "none",
) -> dict[int, Any]:
    """Run a single no-grad forward pass and capture text-layer residual tensors.

    Returns ``{layer_idx: tensor}`` on CPU in float32:
    - ``pooling="none"``: ``(batch, seq_len, hidden_size)``
    - ``pooling="mean"``: ``(batch, hidden_size)`` masked mean over valid tokens
    - ``pooling="last"``: ``(batch, hidden_size)`` last non-pad token per sequence
    """
    import torch

    if pooling not in {"none", "mean", "last"}:
        raise ValueError(f"Unsupported pooling mode: {pooling!r}")

    forward_kwargs: dict[str, Any] = {"input_ids": input_ids, "use_cache": False}
    if attention_mask is not None:
        forward_kwargs["attention_mask"] = attention_mask

    with ResidualActivationCapture(
        model,
        layer_indices=layer_indices,
        detach_to_cpu=True,
        cast_float32=True,
    ) as cap:
        with torch.no_grad():
            try:
                model(**forward_kwargs)
            except TypeError:
                forward_kwargs.pop("use_cache", None)
                model(**forward_kwargs)
        raw_acts = dict(cap.activations)

    if pooling == "none":
        return raw_acts

    mask_cpu = (
        attention_mask.detach().cpu().float()
        if attention_mask is not None
        else torch.ones(input_ids.shape, dtype=torch.float32)
    )
    pooled: dict[int, Any] = {}
    for idx, tensor in raw_acts.items():
        if pooling == "mean":
            weights = mask_cpu.unsqueeze(-1)
            denom = weights.sum(dim=1).clamp(min=1.0)
            pooled[idx] = (tensor * weights).sum(dim=1) / denom
        else:
            lengths = mask_cpu.long().sum(dim=1).clamp(min=1) - 1
            batch_idx = torch.arange(tensor.shape[0])
            pooled[idx] = tensor[batch_idx, lengths, :]
    return pooled


def _resolve_model_input_device(model: Any, layers: Any) -> Any:
    """Resolve the device for input tensors across standard, sharded, and multimodal LMs."""
    model_dev = getattr(model, "device", None)
    if model_dev is not None and str(model_dev) != "meta":
        return model_dev
    for source in (layers[0], model):
        for param in source.parameters():
            if str(param.device) != "meta":
                return param.device
    raise RuntimeError(f"Could not determine non-meta device for {type(model).__name__}")


def _resolve_model_dtype(model: Any, layers: Any) -> str:
    for source in (layers[0], model):
        for param in source.parameters():
            return str(param.dtype)
    return "unknown"


def _count_active_forward_hooks(layers: Any) -> int:
    return sum(len(getattr(layer, "_forward_hooks", {})) for layer in layers)


def score_token_xray(
    model: Any,
    tokenizer: Any,
    text: str,
    direction: DirectionArtifact,
    *,
    doc_id: str,
    skip_special_tokens: bool = True,
    metadata: Mapping[str, str] | None = None,
) -> XRayDocument:
    """Run one teacher-forced forward pass and produce a verified token-level XRayDocument."""
    assert_valid_direction_artifact(direction)
    if not text:
        raise ValueError("text must be non-empty")

    layers, _ = resolve_text_layers_with_path(model)
    device = _resolve_model_input_device(model, layers)

    offsets: list[tuple[int, int]] | None = None
    try:
        encoded = tokenizer(
            text,
            return_tensors="pt",
            return_offsets_mapping=True,
            add_special_tokens=True,
        )
        raw_offsets = encoded.pop("offset_mapping", None)
        if raw_offsets is not None:
            offsets = [(int(s), int(e)) for s, e in raw_offsets[0].tolist()]
    except (TypeError, NotImplementedError, ValueError):
        encoded = tokenizer(text, return_tensors="pt", add_special_tokens=True)

    input_ids = encoded["input_ids"].to(device)
    attention_mask = encoded.get("attention_mask")
    if attention_mask is not None:
        attention_mask = attention_mask.to(device)

    acts = extract_residual_activations(
        model,
        input_ids,
        attention_mask=attention_mask,
        layer_indices=[direction.layer_index],
        pooling="none",
    )
    hidden_seq = acts[direction.layer_index][0]  # (seq_len, hidden_size)
    seq_ids = [int(tid) for tid in input_ids[0].detach().cpu().tolist()]
    special_ids = set(getattr(tokenizer, "all_special_ids", []) or [])

    if offsets is None or len(offsets) != len(seq_ids):
        # Fallback monotonic char-span alignment when fast offset_mapping is unavailable.
        offsets = []
        cursor = 0
        for tid in seq_ids:
            if tid in special_ids:
                offsets.append((0, 0))
                continue
            piece = tokenizer.decode([tid], skip_special_tokens=False)
            pos = text.find(piece, cursor) if piece else -1
            if pos >= 0:
                offsets.append((pos, pos + len(piece)))
                cursor = pos + len(piece)
            else:
                end = min(len(text), cursor + len(piece))
                offsets.append((cursor, end))
                cursor = end

    kept_ids: list[int] = []
    kept_texts: list[str] = []
    kept_spans: list[tuple[int, int]] = []
    kept_hidden: list[list[float]] = []

    for idx, (tid, (c_start, c_end)) in enumerate(zip(seq_ids, offsets)):
        if skip_special_tokens and tid in special_ids and c_start == c_end:
            continue
        clamped_start = max(0, min(len(text), c_start))
        clamped_end = max(clamped_start, min(len(text), c_end))
        piece = (
            text[clamped_start:clamped_end]
            if clamped_end > clamped_start
            else tokenizer.decode([tid], skip_special_tokens=False)
        )
        kept_ids.append(tid)
        kept_texts.append(piece)
        kept_spans.append((clamped_start, clamped_end))
        kept_hidden.append(hidden_seq[idx].tolist())

    if not kept_ids:
        raise ValueError(f"No tokens remained after tokenization for doc_id={doc_id!r}")

    return build_xray_document(
        doc_id=doc_id,
        text=text,
        token_ids=kept_ids,
        token_texts=kept_texts,
        char_spans=kept_spans,
        token_hidden_states=kept_hidden,
        direction=direction,
        metadata=metadata,
    )


def verify_model_hooks(
    model: Any,
    tokenizer: Any,
    *,
    model_id: str,
    prompt: str = "Senior Sister stepped forward into the quiet courtyard.",
    steer_layer: int | None = None,
    alpha: float = 0.1,
    seed: int = 42,
) -> HookVerificationReport:
    """Run a single-pass capture + causal steering smoke test and verify zero leaked hooks."""
    import torch

    layers, layers_path = resolve_text_layers_with_path(model)
    num_layers = len(layers)
    target_steer_layer = num_layers // 2 if steer_layer is None else int(steer_layer)
    if not (0 <= target_steer_layer < num_layers):
        raise ValueError(
            f"steer_layer {target_steer_layer} out of range [0, {num_layers})"
        )

    device = _resolve_model_input_device(model, layers)
    if torch.cuda.is_available() and device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)

    encoded = tokenizer(prompt, return_tensors="pt")
    input_ids = encoded["input_ids"].to(device)
    attention_mask = encoded.get("attention_mask")
    if attention_mask is not None:
        attention_mask = attention_mask.to(device)

    before_hooks = _count_active_forward_hooks(layers)

    # Pass 1: capture all text layers without steering.
    baseline_acts = extract_residual_activations(
        model,
        input_ids,
        attention_mask=attention_mask,
        pooling="none",
    )
    if len(baseline_acts) != num_layers:
        raise RuntimeError(
            f"Expected {num_layers} captured layers, got {len(baseline_acts)}"
        )

    first_tensor = baseline_acts[0]
    if first_tensor.ndim != 3:
        raise RuntimeError(f"Expected 3D residual tensor (B, T, D), got {tuple(first_tensor.shape)}")
    seq_len = int(first_tensor.shape[1])
    hidden_size = int(first_tensor.shape[2])

    layer_norms: list[float] = []
    for idx in range(num_layers):
        t = baseline_acts[idx]
        if not bool(torch.isfinite(t).all().item()):
            raise RuntimeError(f"Non-finite residual activations detected at layer {idx}")
        layer_norms.append(float(t.norm(dim=-1).mean().item()))

    # Pass 2: steer target middle layer with a deterministic unit vector and verify final layer changes.
    ctrl_dir = random_unit_direction(hidden_size, seed=seed)
    probe_layer = num_layers - 1
    with SteeringContext(
        model,
        layer_indices=[target_steer_layer],
        direction=ctrl_dir,
        alpha=alpha,
        mode=SteeringMode.ADD,
        scale=layer_norms[target_steer_layer],
        apply_to="all",
    ):
        steered_acts = extract_residual_activations(
            model,
            input_ids,
            attention_mask=attention_mask,
            layer_indices=[probe_layer],
            pooling="none",
        )

    delta_l2 = float((steered_acts[probe_layer] - baseline_acts[probe_layer]).norm().item())
    after_hooks = _count_active_forward_hooks(layers)
    hooks_cleaned = after_hooks == before_hooks

    peak_vram_gb: float | None = None
    if torch.cuda.is_available() and device.type == "cuda":
        peak_vram_gb = float(torch.cuda.max_memory_allocated(device) / (1024**3))

    param_dtype = _resolve_model_dtype(model, layers)
    return HookVerificationReport(
        model_id=model_id,
        model_class=type(model).__name__,
        layers_path=layers_path,
        num_layers=num_layers,
        hidden_size=hidden_size,
        seq_len=seq_len,
        dtype=param_dtype,
        layer_norms=tuple(layer_norms),
        steering_delta_l2=delta_l2,
        hooks_cleaned_up=hooks_cleaned,
        peak_vram_gb=peak_vram_gb,
    )
