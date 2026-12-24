"""Native gated-MLP neuron-pole discovery, logit-lens inspection, and surgical causal hooks.

Tests the Goodfire ("Neurons as an Interpretable Basis", 2026) vs. Leo Gao (SAE / superposition)
hypothesis directly on Korean->English webnovel translationese with zero top-level torch imports:

- Hooks the *input* of each decoder layer's ``mlp.down_proj`` (the exact post-gating tensor
  ``z = act(gate_proj(x)) * up_proj(x)`` across Gemma-4 GeGLU, Qwen3/Llama SwiGLU, etc.).
- Splits every signed neuron ``j`` into two independent non-negative **neuron-poles**:
  - Positive pole ``(j, +1)``: ``max(0, z_j)``
  - Negative pole ``(j, -1)``: ``max(0, -z_j)``
- Ranks poles by Cohen's d between matched stiff-MTL vs. natural-prose contrastive pairs,
  captures both backward AND forward (next-token) context snippets, computes exact output
  **logit lens** via one-hot ``down_proj`` probing (works identically on 4-bit NF4 and fp16/bf16),
  and measures top-K sparse AUROC + extreme-tail sparsity.
- Provides ``NeuronPoleInterventionContext`` for surgical generation-time causal tests:
  - ``tail_zero``: Goodfire extreme-spike ablation (zero a stiff pole only when ``pole > threshold``).
  - ``tail_clamp``: cap a stiff pole at ``threshold`` when exceeded.
  - ``pole_steer``: gently suppress top stiff poles and boost top natural-prose poles.
"""

from __future__ import annotations

import json
import math
import random
from dataclasses import dataclass
from typing import Any, Literal, Mapping, Sequence

from webnovel_tl.interp import ApplyScope, compute_auroc, resolve_text_layers_with_path

PoleSign = Literal[1, -1]
PolePolarity = Literal["stiff_mtl", "natural_prose"]
NeuronInterventionMode = Literal["tail_zero", "tail_clamp", "pole_steer"]


class NeuronVerificationError(ValueError):
    """Raised when a serialized neuron-pole catalog violates structural or numerical invariants."""

    def __init__(self, violations: Sequence[str]) -> None:
        self.violations = tuple(violations)
        summary = "; ".join(self.violations)
        super().__init__(
            f"Neuron-pole catalog verification failed ({len(self.violations)} violation(s)): {summary}"
        )


def _is_finite(val: Any) -> bool:
    return isinstance(val, (int, float)) and not isinstance(val, bool) and math.isfinite(float(val))


# ---------------------------------------------------------------------------
# Explicit JSON IRs & Verifiers
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class NeuronPoleExample:
    """Single top-activating token context showing BOTH current token and upcoming next token."""

    doc_id: str
    token_text: str
    next_token_text: str
    context_snippet: str
    activation: float

    def to_dict(self) -> dict[str, Any]:
        return {
            "doc_id": self.doc_id,
            "token_text": self.token_text,
            "next_token_text": self.next_token_text,
            "context_snippet": self.context_snippet,
            "activation": round(float(self.activation), 6),
        }


@dataclass(frozen=True)
class NeuronPoleSummary:
    """Discovered native gated-MLP neuron-pole with selectivity, tail stats, and logit lens."""

    neuron_id: int
    sign: PoleSign
    polarity: PolePolarity
    cohens_d: float
    mean_bad: float
    mean_good: float
    std_all: float
    fire_rate_bad: float
    fire_rate_good: float
    p90: float
    p95: float
    p99: float
    max_act: float
    caa_cosine: float = 0.0
    top_promoted_tokens: tuple[str, ...] = ()
    top_suppressed_tokens: tuple[str, ...] = ()
    examples: tuple[NeuronPoleExample, ...] = ()

    @property
    def pole_label(self) -> str:
        sign_ch = "+" if self.sign > 0 else "-"
        return f"N{self.neuron_id}({sign_ch})"

    def to_dict(self) -> dict[str, Any]:
        return {
            "neuron_id": self.neuron_id,
            "sign": self.sign,
            "pole_label": self.pole_label,
            "polarity": self.polarity,
            "cohens_d": round(float(self.cohens_d), 6),
            "mean_bad": round(float(self.mean_bad), 6),
            "mean_good": round(float(self.mean_good), 6),
            "std_all": round(float(self.std_all), 6),
            "fire_rate_bad": round(float(self.fire_rate_bad), 6),
            "fire_rate_good": round(float(self.fire_rate_good), 6),
            "p90": round(float(self.p90), 6),
            "p95": round(float(self.p95), 6),
            "p99": round(float(self.p99), 6),
            "max_act": round(float(self.max_act), 6),
            "caa_cosine": round(float(self.caa_cosine), 6),
            "top_promoted_tokens": list(self.top_promoted_tokens),
            "top_suppressed_tokens": list(self.top_suppressed_tokens),
            "examples": [ex.to_dict() for ex in self.examples],
        }


@dataclass(frozen=True)
class SparseEvalPoint:
    """Held-out evaluation AUROC using only the top-K raw neuron-poles (full vs. extreme tail)."""

    top_k: int
    eval_auroc_full: float
    eval_auroc_tail_p95: float
    eval_auroc_tail_p99: float
    ood_auroc_full: float | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "top_k": self.top_k,
            "eval_auroc_full": round(float(self.eval_auroc_full), 6),
            "eval_auroc_tail_p95": round(float(self.eval_auroc_tail_p95), 6),
            "eval_auroc_tail_p99": round(float(self.eval_auroc_tail_p99), 6),
            "ood_auroc_full": (
                round(float(self.ood_auroc_full), 6) if self.ood_auroc_full is not None else None
            ),
        }


@dataclass(frozen=True)
class NeuronPoleCatalog:
    """Self-contained verified IR for native gated-MLP neuron-pole discovery at one layer."""

    model_id: str
    layer_index: int
    mlp_dim: int
    num_train_tokens_bad: int
    num_train_tokens_good: int
    poles: tuple[NeuronPoleSummary, ...]
    sparse_eval_curve: tuple[SparseEvalPoint, ...] = ()
    metadata: tuple[tuple[str, str], ...] = ()

    def to_dict(self) -> dict[str, Any]:
        assert_valid_neuron_pole_catalog(self)
        return {
            "type": "neuron_pole_catalog",
            "model_id": self.model_id,
            "layer_index": self.layer_index,
            "mlp_dim": self.mlp_dim,
            "num_train_tokens_bad": self.num_train_tokens_bad,
            "num_train_tokens_good": self.num_train_tokens_good,
            "poles": [p.to_dict() for p in self.poles],
            "sparse_eval_curve": [pt.to_dict() for pt in self.sparse_eval_curve],
            "metadata": dict(sorted(self.metadata)),
        }


def verify_neuron_pole_catalog(catalog: NeuronPoleCatalog) -> list[str]:
    """Verify all structural and numerical invariants of a NeuronPoleCatalog."""
    violations: list[str] = []
    if not catalog.model_id.strip():
        violations.append("model_id must be non-empty")
    if catalog.layer_index < 0:
        violations.append(f"layer_index must be >= 0, got {catalog.layer_index}")
    if catalog.mlp_dim < 1:
        violations.append(f"mlp_dim must be >= 1, got {catalog.mlp_dim}")
    if catalog.num_train_tokens_bad < 1 or catalog.num_train_tokens_good < 1:
        violations.append("train token counts for bad and good must be >= 1")
    seen_keys: set[tuple[int, int]] = set()
    for p in catalog.poles:
        if not (0 <= p.neuron_id < catalog.mlp_dim):
            violations.append(f"neuron_id {p.neuron_id} out of range [0, {catalog.mlp_dim})")
        if p.sign not in (1, -1):
            violations.append(f"pole sign must be +1 or -1, got {p.sign!r}")
        key = (p.neuron_id, p.sign)
        if key in seen_keys:
            violations.append(f"duplicate neuron-pole {key}")
        seen_keys.add(key)
        if p.polarity not in {"stiff_mtl", "natural_prose"}:
            violations.append(f"invalid polarity {p.polarity!r}")
        if not _is_finite(p.cohens_d):
            violations.append(f"pole {key} has non-finite cohens_d")
        if not (0.0 <= p.fire_rate_bad <= 1.0 and 0.0 <= p.fire_rate_good <= 1.0):
            violations.append(f"pole {key} fire rates must be in [0, 1]")
        if not (0.0 <= p.p90 <= p.p95 + 1e-5 and p.p95 <= p.p99 + 1e-5 and p.p99 <= p.max_act + 1e-5):
            violations.append(
                f"pole {key} percentile ordering invalid: p90={p.p90}, p95={p.p95}, p99={p.p99}, max={p.max_act}"
            )
        if not (-1.0001 <= p.caa_cosine <= 1.0001):
            violations.append(f"pole {key} caa_cosine {p.caa_cosine} outside [-1, 1]")
    for pt in catalog.sparse_eval_curve:
        if pt.top_k < 1:
            violations.append(f"sparse_eval_curve top_k must be >= 1, got {pt.top_k}")
        for name, val in (
            ("eval_auroc_full", pt.eval_auroc_full),
            ("eval_auroc_tail_p95", pt.eval_auroc_tail_p95),
            ("eval_auroc_tail_p99", pt.eval_auroc_tail_p99),
        ):
            if not (0.0 <= val <= 1.0):
                violations.append(f"sparse_eval_curve {name}={val} outside [0, 1]")
    return violations


def assert_valid_neuron_pole_catalog(catalog: NeuronPoleCatalog) -> None:
    violations = verify_neuron_pole_catalog(catalog)
    if violations:
        raise NeuronVerificationError(violations)


def dump_neuron_pole_catalog_json(catalog: NeuronPoleCatalog) -> str:
    """Serialize a verified NeuronPoleCatalog to canonical UTF-8 JSON."""
    return json.dumps(catalog.to_dict(), ensure_ascii=False, sort_keys=True, indent=2) + "\n"


def load_neuron_pole_catalog_json(text: str) -> NeuronPoleCatalog:
    """Parse and verify a NeuronPoleCatalog from JSON text."""
    raw = json.loads(text)
    if not isinstance(raw, dict) or raw.get("type") != "neuron_pole_catalog":
        raise ValueError("Expected JSON object with type='neuron_pole_catalog'")
    poles = tuple(
        NeuronPoleSummary(
            neuron_id=int(p["neuron_id"]),
            sign=1 if int(p["sign"]) >= 0 else -1,
            polarity=p["polarity"],
            cohens_d=float(p["cohens_d"]),
            mean_bad=float(p["mean_bad"]),
            mean_good=float(p["mean_good"]),
            std_all=float(p["std_all"]),
            fire_rate_bad=float(p["fire_rate_bad"]),
            fire_rate_good=float(p["fire_rate_good"]),
            p90=float(p["p90"]),
            p95=float(p["p95"]),
            p99=float(p["p99"]),
            max_act=float(p["max_act"]),
            caa_cosine=float(p.get("caa_cosine", 0.0)),
            top_promoted_tokens=tuple(str(t) for t in p.get("top_promoted_tokens", ())),
            top_suppressed_tokens=tuple(str(t) for t in p.get("top_suppressed_tokens", ())),
            examples=tuple(
                NeuronPoleExample(
                    doc_id=str(ex["doc_id"]),
                    token_text=str(ex["token_text"]),
                    next_token_text=str(ex.get("next_token_text", "")),
                    context_snippet=str(ex["context_snippet"]),
                    activation=float(ex["activation"]),
                )
                for ex in p.get("examples", ())
            ),
        )
        for p in raw.get("poles", ())
    )
    curve = tuple(
        SparseEvalPoint(
            top_k=int(pt["top_k"]),
            eval_auroc_full=float(pt["eval_auroc_full"]),
            eval_auroc_tail_p95=float(pt["eval_auroc_tail_p95"]),
            eval_auroc_tail_p99=float(pt["eval_auroc_tail_p99"]),
            ood_auroc_full=(
                float(pt["ood_auroc_full"]) if pt.get("ood_auroc_full") is not None else None
            ),
        )
        for pt in raw.get("sparse_eval_curve", ())
    )
    meta_raw = raw.get("metadata", {})
    meta = tuple(sorted((str(k), str(v)) for k, v in meta_raw.items())) if isinstance(meta_raw, dict) else ()
    cat = NeuronPoleCatalog(
        model_id=str(raw["model_id"]),
        layer_index=int(raw["layer_index"]),
        mlp_dim=int(raw["mlp_dim"]),
        num_train_tokens_bad=int(raw["num_train_tokens_bad"]),
        num_train_tokens_good=int(raw["num_train_tokens_good"]),
        poles=poles,
        sparse_eval_curve=curve,
        metadata=meta,
    )
    assert_valid_neuron_pole_catalog(cat)
    return cat


@dataclass(frozen=True)
class NeuronPoleSpec:
    """Minimal specification for intervening on a single native MLP neuron-pole."""

    neuron_id: int
    sign: PoleSign
    polarity: PolePolarity
    threshold: float = 0.0
    scale: float = 1.0


def select_random_pole_specs(
    mlp_dim: int,
    template_specs: Sequence[NeuronPoleSpec],
    *,
    exclude_neuron_ids: set[int] | None = None,
    seed: int = 1234,
) -> tuple[NeuronPoleSpec, ...]:
    """Sample matched random neuron-poles copying thresholds/scales/polarities from a template."""
    if mlp_dim < 1:
        raise ValueError(f"mlp_dim must be >= 1, got {mlp_dim}")
    excluded = set(exclude_neuron_ids or ())
    available = [i for i in range(mlp_dim) if i not in excluded]
    if len(available) < len(template_specs):
        available = list(range(mlp_dim))
    rng = random.Random(seed)
    chosen = rng.sample(available, k=len(template_specs))
    out: list[NeuronPoleSpec] = []
    for nid, tmpl in zip(chosen, template_specs):
        sign: PoleSign = 1 if rng.random() >= 0.5 else -1
        out.append(
            NeuronPoleSpec(
                neuron_id=nid,
                sign=sign,
                polarity=tmpl.polarity,
                threshold=tmpl.threshold,
                scale=tmpl.scale,
            )
        )
    return tuple(out)


# ---------------------------------------------------------------------------
# Pure-PyTorch MLP Module Resolution & Causal Hooks (Lazy torch import)
# ---------------------------------------------------------------------------


def resolve_mlp_down_proj(layer: Any) -> tuple[Any, str]:
    """Locate the gated-MLP output projection ``down_proj`` inside a decoder layer.

    Hooking the *input* of ``down_proj`` via ``register_forward_pre_hook`` yields the exact
    post-gating neuron tensor ``z = act(gate_proj(x)) * up_proj(x)`` regardless of whether the
    backbone uses GeGLU (Gemma-4), SwiGLU (Qwen3/Llama), or a LoRA wrapper.
    """
    candidates = (
        ("mlp", "down_proj"),
        ("feed_forward", "down_proj"),
        ("feed_forward", "w2"),
        ("mlp", "w2"),
        ("mlp", "c_proj"),
        ("mlp", "fc2"),
    )
    for parent_attr, child_attr in candidates:
        parent = getattr(layer, parent_attr, None)
        if parent is not None:
            child = getattr(parent, child_attr, None)
            if child is not None:
                return child, f"{parent_attr}.{child_attr}"
    child_names = [name for name, _ in layer.named_children()] if hasattr(layer, "named_children") else []
    raise ValueError(
        f"Could not locate MLP down_proj on layer {type(layer).__name__} (children={child_names})"
    )


def _infer_module_device_and_dtype(module: Any) -> tuple[Any, Any]:
    import torch

    for param in module.parameters():
        dtype = param.dtype
        # bitsandbytes 4-bit weights are stored as uint8; compute dtype lives on compute_dtype or default fp16.
        if dtype in (torch.uint8, torch.int8):
            compute_dtype = getattr(module, "compute_dtype", None)
            if compute_dtype is None and hasattr(param, "quant_state") and param.quant_state is not None:
                compute_dtype = getattr(param.quant_state, "dtype", None)
            dtype = compute_dtype if compute_dtype is not None else torch.float16
        return param.device, dtype
    return torch.device("cpu"), torch.float32


def extract_down_proj_columns(
    down_proj: Any,
    neuron_indices: Sequence[int],
    mlp_dim: int,
) -> Any:
    """Extract exact residual-space write vectors ``W_down[:, j]`` via one-hot forward probing.

    Works identically for 4-bit quantized ``bnb.nn.Linear4bit``, standard ``nn.Linear``, and
    LoRA-wrapped projections without touching backend quantization internals.
    Returns a float32 tensor of shape ``(len(neuron_indices), d_model)`` on CPU.
    """
    import torch

    if not neuron_indices:
        return torch.empty((0, 0), dtype=torch.float32)

    device, dtype = _infer_module_device_and_dtype(down_proj)
    batch = len(neuron_indices)
    with torch.no_grad():
        eye = torch.zeros((batch + 1, mlp_dim), device=device, dtype=dtype)
        for row_idx, nid in enumerate(neuron_indices):
            eye[row_idx, int(nid)] = 1.0
        # Final row is the zero vector so any module bias cancels cleanly.
        out = down_proj(eye)
        if isinstance(out, tuple):
            out = out[0]
        out_f32 = out.detach().to(dtype=torch.float32)
        bias_vec = out_f32[-1:, :]
        cols = (out_f32[:-1, :] - bias_vec).cpu()
    return cols


def _resolve_lm_head_and_norm(model: Any) -> tuple[Any | None, Any | None]:
    """Best-effort resolution of final RMSNorm/LayerNorm and output unembedding head."""
    lm_head = None
    if hasattr(model, "get_output_embeddings"):
        try:
            lm_head = model.get_output_embeddings()
        except Exception:
            lm_head = None
    if lm_head is None:
        lm_head = getattr(model, "lm_head", None)

    norm = None
    for path in (
        ("model", "language_model", "norm"),
        ("language_model", "model", "norm"),
        ("model", "norm"),
        ("base_model", "model", "model", "language_model", "norm"),
        ("base_model", "model", "model", "norm"),
    ):
        cur = model
        ok = True
        for part in path:
            cur = getattr(cur, part, None)
            if cur is None:
                ok = False
                break
        if ok and cur is not None:
            norm = cur
            break
    return lm_head, norm


def compute_pole_logit_lens(
    model: Any,
    tokenizer: Any,
    write_vectors: Any,
    *,
    top_k: int = 8,
) -> list[tuple[tuple[str, ...], tuple[str, ...]]]:
    """Project neuron-pole write vectors ``s * W_down[:, j]`` through ``lm_head`` (logit lens).

    Returns ``[(top_promoted_tokens, top_suppressed_tokens), ...]`` aligned with ``write_vectors``.
    """
    import torch

    lm_head, norm = _resolve_lm_head_and_norm(model)
    if lm_head is None or write_vectors.numel() == 0:
        return [((), ()) for _ in range(int(write_vectors.shape[0]))]

    device, dtype = _infer_module_device_and_dtype(lm_head)
    results: list[tuple[tuple[str, ...], tuple[str, ...]]] = []
    with torch.no_grad():
        vecs = write_vectors.to(device=device, dtype=dtype)
        # Apply final norm if dimensions match, else project directly through lm_head.
        if norm is not None:
            try:
                norm_dev, norm_dtype = _infer_module_device_and_dtype(norm)
                normed = norm(vecs.to(device=norm_dev, dtype=norm_dtype))
                vecs_for_head = normed.to(device=device, dtype=dtype)
            except Exception:
                vecs_for_head = vecs
        else:
            vecs_for_head = vecs

        # Chunk to keep peak VRAM tiny on 16GB T4.
        chunk_size = 16
        for start in range(0, int(vecs_for_head.shape[0]), chunk_size):
            logits = lm_head(vecs_for_head[start : start + chunk_size]).detach().to(torch.float32)
            k_eff = min(top_k, int(logits.shape[-1]))
            top_pos = torch.topk(logits, k=k_eff, dim=-1).indices.cpu().tolist()
            top_neg = torch.topk(-logits, k=k_eff, dim=-1).indices.cpu().tolist()
            for pos_ids, neg_ids in zip(top_pos, top_neg):
                promoted = tuple(
                    tokenizer.decode([tid], skip_special_tokens=False).replace("\n", "\\n")
                    for tid in pos_ids
                )
                suppressed = tuple(
                    tokenizer.decode([tid], skip_special_tokens=False).replace("\n", "\\n")
                    for tid in neg_ids
                )
                results.append((promoted, suppressed))
    return results


def _format_context_snippet(text: str, char_start: int, char_end: int, window: int = 44) -> str:
    left = max(0, char_start - window)
    right = min(len(text), char_end + window)
    prefix = "..." if left > 0 else ""
    suffix = "..." if right < len(text) else ""
    return (
        prefix
        + text[left:char_start]
        + "[["
        + text[char_start:char_end]
        + "]]"
        + text[char_end:right]
        + suffix
    )


def discover_mlp_neuron_poles(
    model: Any,
    tokenizer: Any,
    *,
    model_id: str,
    layer_index: int,
    train_bad_texts: Sequence[str],
    train_good_texts: Sequence[str],
    eval_bad_texts: Sequence[str],
    eval_good_texts: Sequence[str],
    ood_bad_texts: Sequence[str] = (),
    ood_good_texts: Sequence[str] = (),
    caa_direction: Sequence[float] | None = None,
    doc_ids_bad: Sequence[str] | None = None,
    doc_ids_good: Sequence[str] | None = None,
    top_n_per_polarity: int = 24,
    top_examples: int = 6,
    sparse_k_grid: Sequence[int] = (8, 16, 32, 64, 128),
    batch_size: int = 8,
    max_length: int = 384,
    fire_threshold: float = 0.1,
    compute_logit_lens: bool = True,
) -> NeuronPoleCatalog:
    """Discover native gated-MLP neuron-poles separating stiff MTL from natural prose.

    Pass 1 (streaming on GPU): computes exact Cohen's d across all ``2 * mlp_dim`` neuron-poles
    without storing full activation matrices in RAM.
    Pass 2 (candidate subset only): collects exact empirical percentiles (p90/p95/p99/max),
    top-activating backward+forward context examples, held-out & OOD sparse-K AUROC curve
    (testing full activations vs. p95/p99 extreme tails), CAA cosine alignment, and logit lens.
    """
    import torch

    layers, layers_path = resolve_text_layers_with_path(model)
    if not (0 <= layer_index < len(layers)):
        raise ValueError(f"layer_index {layer_index} out of range [0, {len(layers)})")
    down_proj, mlp_subpath = resolve_mlp_down_proj(layers[layer_index])

    # Determine input device cleanly
    first_param = next(model.parameters(), None)
    input_device = first_param.device if first_param is not None else torch.device("cpu")

    captured: list[Any] = []

    def _capture_pre_hook(_module: Any, inputs: tuple[Any, ...]) -> None:
        if inputs and isinstance(inputs[0], torch.Tensor):
            captured.append(inputs[0].detach())

    def _iter_batches(texts: Sequence[str]) -> Any:
        for start in range(0, len(texts), batch_size):
            batch_texts = list(texts[start : start + batch_size])
            enc = tokenizer(
                batch_texts,
                return_tensors="pt",
                padding=True,
                truncation=True,
                max_length=max_length,
            )
            enc_gpu = {k: v.to(input_device) for k, v in enc.items()}
            captured.clear()
            with torch.no_grad():
                model(**enc_gpu, use_cache=False)
            if not captured:
                raise RuntimeError(
                    f"down_proj pre-hook did not fire on layer {layer_index} ({mlp_subpath})"
                )
            z = captured[0].to(dtype=torch.float32)  # [B, T, d_mlp]
            mask = enc_gpu["attention_mask"].bool()  # [B, T]
            yield start, batch_texts, enc, z, mask

    # ---- Pass 1: Exact streaming pole stats over probe_train ----
    sum_bad = sq_bad = fire_bad = max_bad = None
    sum_good = sq_good = fire_good = max_good = None
    n_bad = 0
    n_good = 0
    mlp_dim = 0

    handle = down_proj.register_forward_pre_hook(_capture_pre_hook)
    try:
        for is_bad, texts in ((True, train_bad_texts), (False, train_good_texts)):
            for _start, _btxt, _enc, z, mask in _iter_batches(texts):
                valid = z[mask]  # [N_tok, d_mlp]
                if valid.numel() == 0:
                    continue
                if mlp_dim == 0:
                    mlp_dim = int(valid.shape[-1])
                    dev = valid.device
                    zeros = lambda: torch.zeros((2 * mlp_dim,), device=dev, dtype=torch.float64)
                    sum_bad, sq_bad, fire_bad = zeros(), zeros(), zeros()
                    sum_good, sq_good, fire_good = zeros(), zeros(), zeros()
                    max_bad = torch.zeros((2 * mlp_dim,), device=dev, dtype=torch.float32)
                    max_good = torch.zeros((2 * mlp_dim,), device=dev, dtype=torch.float32)

                pos = torch.clamp(valid, min=0.0)
                neg = torch.clamp(-valid, min=0.0)
                poles_act = torch.cat([pos, neg], dim=-1)  # [N_tok, 2*d_mlp]
                n_tok = int(poles_act.shape[0])
                p64 = poles_act.to(dtype=torch.float64)
                if is_bad:
                    sum_bad += p64.sum(dim=0)
                    sq_bad += (p64 * p64).sum(dim=0)
                    fire_bad += (poles_act > fire_threshold).sum(dim=0).to(torch.float64)
                    max_bad = torch.maximum(max_bad, poles_act.max(dim=0).values)
                    n_bad += n_tok
                else:
                    sum_good += p64.sum(dim=0)
                    sq_good += (p64 * p64).sum(dim=0)
                    fire_good += (poles_act > fire_threshold).sum(dim=0).to(torch.float64)
                    max_good = torch.maximum(max_good, poles_act.max(dim=0).values)
                    n_good += n_tok

        if mlp_dim == 0 or n_bad == 0 or n_good == 0:
            raise RuntimeError("No valid training tokens captured during neuron-pole discovery")

        mean_bad_t = sum_bad / float(n_bad)
        mean_good_t = sum_good / float(n_good)
        var_bad_t = torch.clamp(sq_bad / float(n_bad) - mean_bad_t * mean_bad_t, min=0.0)
        var_good_t = torch.clamp(sq_good / float(n_good) - mean_good_t * mean_good_t, min=0.0)
        pooled_std_t = torch.sqrt(0.5 * (var_bad_t + var_good_t)).clamp_min(1e-6)
        cohens_d_t = (mean_bad_t - mean_good_t) / pooled_std_t
        n_total = float(n_bad + n_good)
        mean_all_t = (sum_bad + sum_good) / n_total
        std_all_t = torch.sqrt(
            torch.clamp((sq_bad + sq_good) / n_total - mean_all_t * mean_all_t, min=0.0)
        )
        fire_bad_rate = (fire_bad / float(n_bad)).cpu()
        fire_good_rate = (fire_good / float(n_good)).cpu()
        max_all_cpu = torch.maximum(max_bad, max_good).cpu()
        cohens_d_cpu = cohens_d_t.cpu()
        mean_bad_cpu = mean_bad_t.cpu()
        mean_good_cpu = mean_good_t.cpu()
        std_all_cpu = std_all_t.cpu()

        # Rank top candidates for Pass 2 (enough to cover max(sparse_k_grid) and top_n_per_polarity).
        max_k_needed = max(max(sparse_k_grid, default=32), top_n_per_polarity * 2)
        half_k = min(mlp_dim, max(top_n_per_polarity, max_k_needed))

        # Exclude virtually dead poles and strictly partition positive vs. negative Cohen's d
        active_mask = (fire_bad_rate >= 0.001) | (fire_good_rate >= 0.001)
        stiff_mask = active_mask & (cohens_d_cpu > 0.0)
        good_mask = active_mask & (cohens_d_cpu < 0.0)
        n_stiff_avail = int(stiff_mask.sum().item())
        n_good_avail = int(good_mask.sum().item())

        if n_stiff_avail > 0:
            d_for_stiff = torch.where(stiff_mask, cohens_d_cpu, torch.tensor(-1e9, dtype=torch.float64))
            top_stiff_idx = torch.topk(d_for_stiff, k=min(half_k, n_stiff_avail)).indices.tolist()
        else:
            top_stiff_idx = []
        if n_good_avail > 0:
            d_for_good = torch.where(good_mask, -cohens_d_cpu, torch.tensor(-1e9, dtype=torch.float64))
            top_good_idx = torch.topk(d_for_good, k=min(half_k, n_good_avail)).indices.tolist()
        else:
            top_good_idx = []

        # Ordered unique union of candidate pole indices (0..2*mlp_dim-1)
        cand_pole_ids: list[int] = []
        seen_c: set[int] = set()
        for pid in top_stiff_idx + top_good_idx:
            if pid not in seen_c:
                seen_c.add(pid)
                cand_pole_ids.append(int(pid))
        if not cand_pole_ids:
            raise RuntimeError("No active neuron-poles found separating bad vs. good texts")
        cand_nid = [pid if pid < mlp_dim else pid - mlp_dim for pid in cand_pole_ids]
        cand_sign = [1 if pid < mlp_dim else -1 for pid in cand_pole_ids]
        cand_nid_t = torch.tensor(cand_nid, device=input_device, dtype=torch.long)
        cand_sign_t = torch.tensor(cand_sign, device=input_device, dtype=torch.float32)

        # ---- Pass 2a: Exact percentiles + top examples on candidate poles over train ----
        all_cand_acts: list[Any] = []
        # Track top examples ONLY for top_n_per_polarity stiff + top_n_per_polarity good
        report_pole_ids = top_stiff_idx[:top_n_per_polarity] + top_good_idx[:top_n_per_polarity]
        report_pos_in_cand = {pid: cand_pole_ids.index(pid) for pid in report_pole_ids}
        # Heap-like small lists per report pole: list of (act, doc_id, tok_txt, next_tok_txt, snippet)
        best_examples: dict[int, list[tuple[float, str, str, str, str]]] = {
            pid: [] for pid in report_pole_ids
        }

        def _extract_cand_poles(z_tensor: Any) -> Any:
            selected = z_tensor.index_select(-1, cand_nid_t.to(z_tensor.device))
            return torch.clamp(selected * cand_sign_t.to(z_tensor.device), min=0.0)

        for is_bad, texts, doc_ids in (
            (True, train_bad_texts, doc_ids_bad),
            (False, train_good_texts, doc_ids_good),
        ):
            split_tag = "bad" if is_bad else "good"
            for start, btxt, enc, z, mask in _iter_batches(texts):
                cand_a = _extract_cand_poles(z)  # [B, T, C]
                valid_a = cand_a[mask].cpu()
                if valid_a.numel() > 0:
                    all_cand_acts.append(valid_a)
                cand_cpu = cand_a.cpu()
                mask_cpu = mask.cpu()
                ids_cpu = enc["input_ids"].cpu()
                for bi, raw_text in enumerate(btxt):
                    doc_id = (
                        str(doc_ids[start + bi])
                        if doc_ids is not None and (start + bi) < len(doc_ids)
                        else f"train:{split_tag}:{start + bi:04d}"
                    )
                    seq_len = int(mask_cpu[bi].sum().item())
                    if seq_len <= 1:
                        continue
                    # Skip position 0 (BOS/first token) when collecting interpretable examples
                    token_ids = ids_cpu[bi, :seq_len].tolist()
                    sub_acts = cand_cpu[bi, :seq_len, :]  # [seq_len, C]
                    # Compute char offsets lazily only if an example beats current threshold
                    offsets_cache: list[tuple[int, int]] | None = None
                    decoded_toks: list[str] | None = None
                    for pid, c_col in report_pos_in_cand.items():
                        col_vals = sub_acts[:, c_col]
                        # Skip pos 0 if seq_len > 2 so BOS doesn't dominate
                        search_slice = col_vals[1:] if seq_len > 2 else col_vals
                        offset_shift = 1 if seq_len > 2 else 0
                        peak_val, peak_rel = torch.max(search_slice, dim=0)
                        peak_f = float(peak_val.item())
                        if peak_f <= fire_threshold:
                            continue
                        ex_list = best_examples[pid]
                        if len(ex_list) >= top_examples and peak_f <= ex_list[-1][0]:
                            continue
                        tok_pos = int(peak_rel.item()) + offset_shift
                        if decoded_toks is None:
                            decoded_toks = [
                                tokenizer.decode([tid], skip_special_tokens=False) for tid in token_ids
                            ]
                        tok_txt = decoded_toks[tok_pos]
                        next_txt = (
                            decoded_toks[tok_pos + 1] if (tok_pos + 1) < len(decoded_toks) else "<EOS>"
                        )
                        if offsets_cache is None:
                            try:
                                off_enc = tokenizer(
                                    raw_text,
                                    return_offsets_mapping=True,
                                    truncation=True,
                                    max_length=max_length,
                                )
                                offsets_cache = list(off_enc["offset_mapping"])
                            except Exception:
                                offsets_cache = []
                        if tok_pos < len(offsets_cache) and offsets_cache[tok_pos][1] > offsets_cache[tok_pos][0]:
                            c0, c1 = offsets_cache[tok_pos]
                            snippet = _format_context_snippet(raw_text, int(c0), int(c1))
                        else:
                            left_s = "".join(decoded_toks[max(0, tok_pos - 6) : tok_pos])
                            right_s = "".join(decoded_toks[tok_pos + 1 : min(len(decoded_toks), tok_pos + 7)])
                            snippet = f"{left_s}[[{tok_txt}]]{right_s}"
                        ex_list.append((peak_f, doc_id, tok_txt, next_txt, snippet))
                        ex_list.sort(key=lambda item: item[0], reverse=True)
                        if len(ex_list) > top_examples:
                            del ex_list[top_examples:]

        stacked = torch.cat(all_cand_acts, dim=0)  # [N_train_tok, C]
        q_vals = torch.quantile(
            stacked,
            torch.tensor([0.90, 0.95, 0.99], dtype=torch.float32),
            dim=0,
        )  # [3, C]
        p90_cand = q_vals[0]
        p95_cand = q_vals[1]
        p99_cand = q_vals[2]
        max_cand = torch.maximum(stacked.max(dim=0).values, p99_cand)

        # ---- Pass 2b: Sparse-K held-out & OOD AUROC (Full vs. p95 tail vs. p99 tail) ----
        def _score_texts_by_cand(texts: Sequence[str]) -> tuple[Any, Any, Any]:
            """Return (full_means, tail_p95_means, tail_p99_means) of shape [len(texts), C]."""
            full_rows: list[Any] = []
            t95_rows: list[Any] = []
            t99_rows: list[Any] = []
            p95_d = p95_cand.to(input_device)
            p99_d = p99_cand.to(input_device)
            for _start, _btxt, _enc, z, mask in _iter_batches(texts):
                ca = _extract_cand_poles(z)  # [B, T, C]
                m_f = mask.unsqueeze(-1).to(torch.float32)
                denom = m_f.sum(dim=1).clamp_min(1.0)
                full_rows.append(((ca * m_f).sum(dim=1) / denom).cpu())
                ca95 = torch.where(ca > p95_d.to(ca.device), ca, torch.zeros_like(ca))
                ca99 = torch.where(ca > p99_d.to(ca.device), ca, torch.zeros_like(ca))
                t95_rows.append(((ca95 * m_f).sum(dim=1) / denom).cpu())
                t99_rows.append(((ca99 * m_f).sum(dim=1) / denom).cpu())
            return (
                torch.cat(full_rows, dim=0),
                torch.cat(t95_rows, dim=0),
                torch.cat(t99_rows, dim=0),
            )

        ev_bad_full, ev_bad_95, ev_bad_99 = _score_texts_by_cand(eval_bad_texts)
        ev_good_full, ev_good_95, ev_good_99 = _score_texts_by_cand(eval_good_texts)
        has_ood = bool(ood_bad_texts and ood_good_texts)
        if has_ood:
            ood_bad_full, _, _ = _score_texts_by_cand(ood_bad_texts)
            ood_good_full, _, _ = _score_texts_by_cand(ood_good_texts)
        else:
            ood_bad_full = ood_good_full = None

    finally:
        handle.remove()

    # Build sparse-K evaluation curve: weight each top-K pole by its signed train Cohen's d
    # (natural_prose = +|d|, stiff_mtl = -|d|, so higher score = more natural prose, matching label=1).
    cand_d_vec = torch.tensor([float(cohens_d_cpu[pid].item()) for pid in cand_pole_ids], dtype=torch.float32)
    cand_abs_order = torch.argsort(cand_d_vec.abs(), descending=True).tolist()
    eval_labels = [0] * len(eval_bad_texts) + [1] * len(eval_good_texts)
    ood_labels = [0] * len(ood_bad_texts) + [1] * len(ood_good_texts)

    sparse_curve: list[SparseEvalPoint] = []
    for k_req in sorted({int(k) for k in sparse_k_grid if int(k) >= 1}):
        k_eff = min(k_req, len(cand_abs_order))
        cols = cand_abs_order[:k_eff]
        w = (-cand_d_vec[cols])  # natural_prose (d<0) gets +weight; stiff_mtl (d>0) gets -weight

        def _auroc_for(b_mat: Any, g_mat: Any, labels: Sequence[int]) -> float:
            b_scores = (b_mat[:, cols] @ w).tolist()
            g_scores = (g_mat[:, cols] @ w).tolist()
            return compute_auroc(labels, b_scores + g_scores)

        ood_val = (
            _auroc_for(ood_bad_full, ood_good_full, ood_labels)
            if has_ood and ood_bad_full is not None and ood_good_full is not None
            else None
        )
        sparse_curve.append(
            SparseEvalPoint(
                top_k=k_eff,
                eval_auroc_full=_auroc_for(ev_bad_full, ev_good_full, eval_labels),
                eval_auroc_tail_p95=_auroc_for(ev_bad_95, ev_good_95, eval_labels),
                eval_auroc_tail_p99=_auroc_for(ev_bad_99, ev_good_99, eval_labels),
                ood_auroc_full=ood_val,
            )
        )

    # ---- Pass 3: Write-vector extraction, CAA cosine, and Logit Lens on reported poles ----
    rep_nids = [pid if pid < mlp_dim else pid - mlp_dim for pid in report_pole_ids]
    rep_signs: list[PoleSign] = [1 if pid < mlp_dim else -1 for pid in report_pole_ids]
    raw_cols = extract_down_proj_columns(down_proj, rep_nids, mlp_dim)  # [R, d_model]
    sign_col = torch.tensor(rep_signs, dtype=torch.float32).unsqueeze(-1)
    signed_writes = raw_cols * sign_col  # s * W_down[:, j]

    caa_cosines: list[float] = [0.0] * len(report_pole_ids)
    if caa_direction is not None and signed_writes.numel() > 0:
        caa_t = torch.tensor(list(caa_direction), dtype=torch.float32)
        caa_norm = float(caa_t.norm().item())
        if caa_norm > 1e-12 and int(caa_t.shape[0]) == int(signed_writes.shape[1]):
            caa_u = caa_t / caa_norm
            w_norms = signed_writes.norm(dim=-1).clamp_min(1e-12)
            cos_t = ((signed_writes @ caa_u) / w_norms).clamp(-1.0, 1.0)
            caa_cosines = [float(x) for x in cos_t.tolist()]

    logit_lens_rows = (
        compute_pole_logit_lens(model, tokenizer, signed_writes, top_k=8)
        if compute_logit_lens
        else [((), ()) for _ in report_pole_ids]
    )

    pole_summaries: list[NeuronPoleSummary] = []
    for idx_r, pid in enumerate(report_pole_ids):
        c_col = report_pos_in_cand[pid]
        d_val = float(cohens_d_cpu[pid].item())
        polarity: PolePolarity = "stiff_mtl" if d_val >= 0.0 else "natural_prose"
        promoted, suppressed = logit_lens_rows[idx_r]
        p90_v = float(p90_cand[c_col].item())
        p95_v = max(p90_v, float(p95_cand[c_col].item()))
        p99_v = max(p95_v, float(p99_cand[c_col].item()))
        max_v = max(p99_v, float(max_cand[c_col].item()), float(max_all_cpu[pid].item()))
        examples = tuple(
            NeuronPoleExample(
                doc_id=did,
                token_text=ttxt,
                next_token_text=ntxt,
                context_snippet=snip,
                activation=act,
            )
            for act, did, ttxt, ntxt, snip in best_examples[pid]
        )
        pole_summaries.append(
            NeuronPoleSummary(
                neuron_id=rep_nids[idx_r],
                sign=rep_signs[idx_r],
                polarity=polarity,
                cohens_d=d_val,
                mean_bad=float(mean_bad_cpu[pid].item()),
                mean_good=float(mean_good_cpu[pid].item()),
                std_all=float(std_all_cpu[pid].item()),
                fire_rate_bad=float(fire_bad_rate[pid].item()),
                fire_rate_good=float(fire_good_rate[pid].item()),
                p90=p90_v,
                p95=p95_v,
                p99=p99_v,
                max_act=max_v,
                caa_cosine=caa_cosines[idx_r],
                top_promoted_tokens=promoted,
                top_suppressed_tokens=suppressed,
                examples=examples,
            )
        )

    catalog = NeuronPoleCatalog(
        model_id=model_id,
        layer_index=layer_index,
        mlp_dim=mlp_dim,
        num_train_tokens_bad=n_bad,
        num_train_tokens_good=n_good,
        poles=tuple(pole_summaries),
        sparse_eval_curve=tuple(sparse_curve),
        metadata=(
            ("layers_path", layers_path),
            ("mlp_subpath", mlp_subpath),
            ("fire_threshold", str(fire_threshold)),
        ),
    )
    assert_valid_neuron_pole_catalog(catalog)
    return catalog


class NeuronPoleInterventionContext:
    """Context manager applying surgical neuron-pole interventions at ``mlp.down_proj`` input.

    Modes:
    - ``tail_zero`` (Goodfire extreme-spike ablation): for every ``stiff_mtl`` pole ``(j, s)``,
      whenever ``s * z_j > threshold``, set ``z_j <- 0`` (leaving normal activations untouched).
    - ``tail_clamp``: cap any ``stiff_mtl`` pole spike exceeding ``threshold`` at ``s * threshold``.
    - ``pole_steer``: suppress active ``stiff_mtl`` poles by ``alpha * damp`` AND add
      ``alpha * scale * s`` to ``natural_prose`` poles (can also be negative for control).
    """

    def __init__(
        self,
        model: Any,
        *,
        layer_index: int,
        specs: Sequence[NeuronPoleSpec],
        mode: NeuronInterventionMode = "tail_zero",
        alpha: float = 1.0,
        apply_to: ApplyScope = "generation",
    ) -> None:
        if mode not in {"tail_zero", "tail_clamp", "pole_steer"}:
            raise ValueError(f"Unsupported intervention mode {mode!r}")
        if apply_to not in {"all", "generation", "last_token"}:
            raise ValueError(f"Unsupported apply_to {apply_to!r}")
        if not _is_finite(alpha):
            raise ValueError(f"alpha must be finite, got {alpha!r}")
        if mode in {"tail_zero", "tail_clamp"} and alpha < 0.0:
            raise ValueError(f"{mode} requires alpha >= 0, got {alpha}")
        self._model = model
        self._layer_index = int(layer_index)
        self._specs = tuple(specs)
        self._mode = mode
        self._alpha = float(alpha)
        self._apply_to = apply_to
        self._handle: Any | None = None
        self.tokens_modified: int = 0
        self.spikes_triggered: int = 0

    def __enter__(self) -> "NeuronPoleInterventionContext":
        import torch

        layers, _ = resolve_text_layers_with_path(self._model)
        if not (0 <= self._layer_index < len(layers)):
            raise ValueError(f"layer_index {self._layer_index} out of range [0, {len(layers)})")
        down_proj, _ = resolve_mlp_down_proj(layers[self._layer_index])

        stiff_specs = [s for s in self._specs if s.polarity == "stiff_mtl"]
        good_specs = [s for s in self._specs if s.polarity == "natural_prose"]

        cache: dict[tuple[Any, Any], dict[str, Any]] = {}

        def _get_tensors(device: Any, dtype: Any) -> dict[str, Any]:
            key = (device, dtype)
            if key not in cache:
                cache[key] = {
                    "stiff_idx": torch.tensor([s.neuron_id for s in stiff_specs], device=device, dtype=torch.long),
                    "stiff_sign": torch.tensor([float(s.sign) for s in stiff_specs], device=device, dtype=dtype),
                    "stiff_thr": torch.tensor([float(s.threshold) for s in stiff_specs], device=device, dtype=dtype),
                    "stiff_scale": torch.tensor([float(s.scale) for s in stiff_specs], device=device, dtype=dtype),
                    "good_idx": torch.tensor([s.neuron_id for s in good_specs], device=device, dtype=torch.long),
                    "good_sign": torch.tensor([float(s.sign) for s in good_specs], device=device, dtype=dtype),
                    "good_scale": torch.tensor([float(s.scale) for s in good_specs], device=device, dtype=dtype),
                }
            return cache[key]

        def _pre_hook(_module: Any, inputs: tuple[Any, ...]) -> tuple[Any, ...] | None:
            if not inputs or not isinstance(inputs[0], torch.Tensor) or not self._specs or self._alpha == 0.0:
                return None
            z = inputs[0]
            if z.ndim != 3:
                return None
            seq_len = int(z.shape[1])
            if self._apply_to == "generation" and seq_len > 1:
                return None

            t = _get_tensors(z.device, z.dtype)
            out = z.clone()
            target_slice = out[:, -1:, :] if self._apply_to == "last_token" else out

            if self._mode in {"tail_zero", "tail_clamp"} and stiff_specs:
                idx = t["stiff_idx"]
                sgn = t["stiff_sign"]
                thr = t["stiff_thr"]
                vals = target_slice.index_select(-1, idx)
                pole_mag = vals * sgn  # positive when firing on the stiff pole
                exceeds = pole_mag > thr
                n_trig = int(exceeds.sum().item())
                if n_trig > 0:
                    self.spikes_triggered += n_trig
                    self.tokens_modified += int(target_slice.shape[0] * target_slice.shape[1])
                    if self._mode == "tail_zero":
                        # alpha=1.0 zeroes out spike; alpha in (0, 1) damps partially
                        damped = vals * (1.0 - min(1.0, self._alpha))
                        new_vals = torch.where(exceeds, damped, vals)
                    else:
                        excess = (pole_mag - thr).clamp_min(0.0)
                        new_vals = vals - min(1.0, self._alpha) * excess * sgn
                    target_slice.index_copy_(-1, idx, new_vals)
            elif self._mode == "pole_steer":
                self.tokens_modified += int(target_slice.shape[0] * target_slice.shape[1])
                # Positive alpha suppresses stiff_mtl poles & boosts natural_prose poles;
                # negative alpha does the reverse as a causal control.
                if stiff_specs:
                    idx = t["stiff_idx"]
                    sgn = t["stiff_sign"]
                    sc = t["stiff_scale"]
                    vals = target_slice.index_select(-1, idx)
                    if self._alpha > 0.0:
                        # Suppress stiff pole activations & nudge slightly against stiff sign
                        pole_mag = (vals * sgn).clamp_min(0.0)
                        delta = -min(1.0, self._alpha) * pole_mag * sgn
                        new_vals = vals + delta
                    else:
                        # Negative control: inject stiff pole activation
                        new_vals = vals + abs(self._alpha) * sc * sgn
                    target_slice.index_copy_(-1, idx, new_vals)
                if good_specs:
                    idx = t["good_idx"]
                    sgn = t["good_sign"]
                    sc = t["good_scale"]
                    vals = target_slice.index_select(-1, idx)
                    new_vals = vals + self._alpha * sc * sgn
                    target_slice.index_copy_(-1, idx, new_vals)

            if self._apply_to == "last_token":
                out[:, -1:, :] = target_slice
            else:
                out = target_slice
            return (out,) + tuple(inputs[1:])

        self._handle = down_proj.register_forward_pre_hook(_pre_hook)
        return self

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        if self._handle is not None:
            self._handle.remove()
            self._handle = None


@dataclass(frozen=True)
class TailKLReport:
    """Goodfire-style KL-divergence extreme-sparsity comparison (p99 vs p95 vs full pole ablation)."""

    layer_index: int
    top_k: int
    num_tokens_bad: int
    num_tokens_good: int
    kl_bad_p99: float
    kl_bad_p95: float
    kl_bad_full: float
    kl_bad_p99_fraction: float
    kl_bad_p95_fraction: float
    kl_good_p99: float
    kl_good_p95: float
    kl_good_full: float
    kl_bad_random_full: float
    spikes_bad_p99: int
    spikes_bad_p95: int
    spikes_bad_full: int

    def to_dict(self) -> dict[str, Any]:
        return {
            "type": "tail_kl_report",
            "layer_index": self.layer_index,
            "top_k": self.top_k,
            "num_tokens_bad": self.num_tokens_bad,
            "num_tokens_good": self.num_tokens_good,
            "kl_bad_p99": round(self.kl_bad_p99, 6),
            "kl_bad_p95": round(self.kl_bad_p95, 6),
            "kl_bad_full": round(self.kl_bad_full, 6),
            "kl_bad_p99_fraction": round(self.kl_bad_p99_fraction, 6),
            "kl_bad_p95_fraction": round(self.kl_bad_p95_fraction, 6),
            "kl_good_p99": round(self.kl_good_p99, 6),
            "kl_good_p95": round(self.kl_good_p95, 6),
            "kl_good_full": round(self.kl_good_full, 6),
            "kl_bad_random_full": round(self.kl_bad_random_full, 6),
            "spikes_bad_p99": self.spikes_bad_p99,
            "spikes_bad_p95": self.spikes_bad_p95,
            "spikes_bad_full": self.spikes_bad_full,
        }


def measure_tail_kl_sparsity(
    model: Any,
    tokenizer: Any,
    catalog: NeuronPoleCatalog,
    *,
    eval_bad_texts: Sequence[str],
    eval_good_texts: Sequence[str],
    top_k: int = 32,
    batch_size: int = 4,
    max_length: int = 256,
    random_seed: int = 42,
) -> TailKLReport:
    """Measure output-logit KL(P_base || P_ablated) at p99, p95, and full pole ablation.

    Directly tests Goodfire's extreme causal sparsity hypothesis vs. Leo Gao's mid-range critique.
    """
    import torch
    import torch.nn.functional as F

    stiff_poles = [p for p in catalog.poles if p.polarity == "stiff_mtl"][:top_k]
    if not stiff_poles:
        raise ValueError("catalog contains no stiff_mtl poles")

    specs_p99 = [
        NeuronPoleSpec(p.neuron_id, p.sign, "stiff_mtl", threshold=p.p99, scale=p.std_all)
        for p in stiff_poles
    ]
    specs_p95 = [
        NeuronPoleSpec(p.neuron_id, p.sign, "stiff_mtl", threshold=p.p95, scale=p.std_all)
        for p in stiff_poles
    ]
    specs_full = [
        NeuronPoleSpec(p.neuron_id, p.sign, "stiff_mtl", threshold=0.0, scale=p.std_all)
        for p in stiff_poles
    ]
    specs_rand = select_random_pole_specs(
        catalog.mlp_dim,
        specs_full,
        exclude_neuron_ids={p.neuron_id for p in catalog.poles},
        seed=random_seed,
    )

    first_param = next(model.parameters(), None)
    input_device = first_param.device if first_param is not None else torch.device("cpu")

    def _run_kl(texts: Sequence[str], arm_specs: Mapping[str, Sequence[NeuronPoleSpec]]) -> tuple[int, dict[str, float], dict[str, int]]:
        kl_sums = {name: 0.0 for name in arm_specs}
        spike_sums = {name: 0 for name in arm_specs}
        tok_total = 0
        for start in range(0, len(texts), batch_size):
            batch_texts = list(texts[start : start + batch_size])
            enc = tokenizer(
                batch_texts,
                return_tensors="pt",
                padding=True,
                truncation=True,
                max_length=max_length,
            )
            enc_gpu = {k: v.to(input_device) for k, v in enc.items()}
            mask = enc_gpu["attention_mask"].bool()
            n_tok = int(mask.sum().item())
            if n_tok == 0:
                continue
            tok_total += n_tok
            with torch.no_grad():
                base_out = model(**enc_gpu, use_cache=False)
                base_logits = base_out.logits if hasattr(base_out, "logits") else base_out
                base_log_p = F.log_softmax(base_logits[mask].to(torch.float32), dim=-1)
                base_p = base_log_p.exp()
                del base_out, base_logits
                for name, sp in arm_specs.items():
                    with NeuronPoleInterventionContext(
                        model,
                        layer_index=catalog.layer_index,
                        specs=sp,
                        mode="tail_zero",
                        alpha=1.0,
                        apply_to="all",
                    ) as ctx:
                        alt_out = model(**enc_gpu, use_cache=False)
                        alt_logits = alt_out.logits if hasattr(alt_out, "logits") else alt_out
                        alt_log_p = F.log_softmax(alt_logits[mask].to(torch.float32), dim=-1)
                        # KL(P_base || P_alt) = sum P_base * (log P_base - log P_alt)
                        kl_val = (base_p * (base_log_p - alt_log_p)).sum(dim=-1).clamp_min(0.0).sum().item()
                        kl_sums[name] += float(kl_val)
                        spike_sums[name] += int(ctx.spikes_triggered)
                        del alt_out, alt_logits, alt_log_p
                del base_log_p, base_p
        means = {name: (val / max(1, tok_total)) for name, val in kl_sums.items()}
        return tok_total, means, spike_sums

    n_bad, bad_kl, bad_sp = _run_kl(
        eval_bad_texts,
        {"p99": specs_p99, "p95": specs_p95, "full": specs_full, "rand_full": specs_rand},
    )
    n_good, good_kl, _ = _run_kl(
        eval_good_texts,
        {"p99": specs_p99, "p95": specs_p95, "full": specs_full},
    )
    denom = max(1e-12, bad_kl["full"])
    return TailKLReport(
        layer_index=catalog.layer_index,
        top_k=len(stiff_poles),
        num_tokens_bad=n_bad,
        num_tokens_good=n_good,
        kl_bad_p99=bad_kl["p99"],
        kl_bad_p95=bad_kl["p95"],
        kl_bad_full=bad_kl["full"],
        kl_bad_p99_fraction=min(1.0, bad_kl["p99"] / denom) if bad_kl["full"] > 1e-12 else 0.0,
        kl_bad_p95_fraction=min(1.0, bad_kl["p95"] / denom) if bad_kl["full"] > 1e-12 else 0.0,
        kl_good_p99=good_kl["p99"],
        kl_good_p95=good_kl["p95"],
        kl_good_full=good_kl["full"],
        kl_bad_random_full=bad_kl["rand_full"],
        spikes_bad_p99=bad_sp["p99"],
        spikes_bad_p95=bad_sp["p95"],
        spikes_bad_full=bad_sp["full"],
    )

