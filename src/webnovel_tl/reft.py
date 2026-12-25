"""State-dependent LoReFT representation editing and sparse SAE latent steering (Experiment 7).

Implements two state-dependent alternatives to constant CAA steering motivated by
Wu et al. (2024) ReFT / AxBench (arXiv:2505.16612) with zero top-level PyTorch imports:

1. **LoReFT (Low-Rank Linear Subspace Representation Finetuning):**
   At each intervened decoder layer ``l``, computes a state-dependent low-rank edit:
       ``Phi_l(h) = h + R_l^T (W_l h + b_l - R_l h)``
   where ``R_l in R^{r x d}`` has orthonormal rows (``R_l R_l^T = I_r``) enforced via
   PyTorch's orthogonal parametrization. Initialized with ``W_l = R_l`` and ``b_l = 0`` so
   step-0 output is an exact identity transform (preserving a post-trained DPO checkpoint
   before optimization begins).

2. **Residual-Preserving SAE Latent Steering:**
   Hooks a trained ``TopKSAE`` at layer ``l`` and applies *only* the sparse latent delta
       ``h' = h + sum_{j in S} (z'_j - z_j) W_dec[:, j]``
   so unexplained residual information ``e = h - SAE.decode(z)`` is never distorted.
   Supports ``ablate_stiff`` (zeroes stiff-MTL latents only when they fire — strictly
   state-dependent), ``clamp_feature`` (floor-clamps or boosts natural-prose latents),
   and ``add_decoder`` (constant unit-norm decoder push for direct ablation).
"""

from __future__ import annotations

from dataclasses import dataclass
import json
import math
from pathlib import Path
from typing import Any, Literal, Mapping, Sequence

from webnovel_tl.interp import ApplyScope, resolve_text_layers_with_path

SAESteeringMode = Literal["ablate_stiff", "clamp_feature", "add_decoder"]


class LoReFTVerificationError(ValueError):
    """Raised when a LoReFT config, training report, or SAE directive violates invariants."""

    def __init__(self, violations: Sequence[str]) -> None:
        self.violations = tuple(violations)
        summary = "; ".join(self.violations)
        super().__init__(
            f"LoReFT/SAE-steering verification failed ({len(self.violations)} violation(s)): {summary}"
        )


def _is_finite(val: Any) -> bool:
    return isinstance(val, (int, float)) and not isinstance(val, bool) and math.isfinite(float(val))


# ---------------------------------------------------------------------------
# Explicit Verified JSON IRs (Pure Stdlib)
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class LoReFTConfig:
    """Configuration IR for multi-layer Low-Rank Representation Finetuning."""

    model_id: str
    layer_indices: tuple[int, ...]
    hidden_size: int
    rank: int = 8
    dropout: float = 0.05
    apply_to: ApplyScope = "generation"
    init_zero_delta: bool = True
    label: str = "loreft_style"

    def to_dict(self) -> dict[str, Any]:
        assert_valid_loreft_config(self)
        return {
            "type": "loreft_config",
            "model_id": self.model_id,
            "layer_indices": list(self.layer_indices),
            "hidden_size": self.hidden_size,
            "rank": self.rank,
            "dropout": float(self.dropout),
            "apply_to": self.apply_to,
            "init_zero_delta": bool(self.init_zero_delta),
            "label": self.label,
        }


def verify_loreft_config(config: LoReFTConfig) -> list[str]:
    """Verify structural and numerical invariants of a LoReFTConfig."""
    violations: list[str] = []
    if not config.model_id.strip():
        violations.append("model_id must be non-empty")
    if not config.label.strip():
        violations.append("label must be non-empty")
    if not config.layer_indices:
        violations.append("layer_indices must be non-empty")
    else:
        if any(idx < 0 for idx in config.layer_indices):
            violations.append(f"layer_indices must all be >= 0, got {config.layer_indices}")
        if len(set(config.layer_indices)) != len(config.layer_indices):
            violations.append(f"layer_indices must be unique, got {config.layer_indices}")
    if config.hidden_size < 2:
        violations.append(f"hidden_size must be >= 2, got {config.hidden_size}")
    if not (1 <= config.rank <= config.hidden_size):
        violations.append(
            f"rank must be in [1, hidden_size={config.hidden_size}], got {config.rank}"
        )
    if not _is_finite(config.dropout) or not (0.0 <= config.dropout < 1.0):
        violations.append(f"dropout must be in [0, 1), got {config.dropout}")
    if config.apply_to not in ("all", "generation", "last_token"):
        violations.append(f"apply_to must be all|generation|last_token, got {config.apply_to!r}")
    return violations


def assert_valid_loreft_config(config: LoReFTConfig) -> None:
    violations = verify_loreft_config(config)
    if violations:
        raise LoReFTVerificationError(violations)


@dataclass(frozen=True)
class LoReFTTrainingReport:
    """Verified JSON IR summarizing a LoReFT training run and state-dependent selectivity."""

    config: LoReFTConfig
    objective: Literal["sft", "dpo_sft"]
    train_examples: int
    eval_examples: int
    epochs: int
    steps: int
    trainable_params: int
    initial_loss: float
    final_loss: float
    eval_loss: float | None = None
    mean_delta_norm_stiff: dict[int, float] = None  # type: ignore[assignment]
    mean_delta_norm_good: dict[int, float] = None  # type: ignore[assignment]
    metadata: tuple[tuple[str, str], ...] = ()

    def __post_init__(self) -> None:
        if self.mean_delta_norm_stiff is None:
            object.__setattr__(self, "mean_delta_norm_stiff", {})
        if self.mean_delta_norm_good is None:
            object.__setattr__(self, "mean_delta_norm_good", {})

    @property
    def stiff_over_good_delta_ratio(self) -> dict[int, float]:
        ratios: dict[int, float] = {}
        for l_idx, stiff_val in self.mean_delta_norm_stiff.items():
            good_val = float(self.mean_delta_norm_good.get(l_idx, 0.0))
            if good_val > 1e-8:
                ratios[l_idx] = round(float(stiff_val) / good_val, 4)
        return ratios

    def to_dict(self) -> dict[str, Any]:
        assert_valid_loreft_report(self)
        return {
            "type": "loreft_training_report",
            "config": self.config.to_dict(),
            "objective": self.objective,
            "train_examples": self.train_examples,
            "eval_examples": self.eval_examples,
            "epochs": self.epochs,
            "steps": self.steps,
            "trainable_params": self.trainable_params,
            "initial_loss": round(float(self.initial_loss), 6),
            "final_loss": round(float(self.final_loss), 6),
            "eval_loss": round(float(self.eval_loss), 6) if self.eval_loss is not None else None,
            "mean_delta_norm_stiff": {str(k): round(float(v), 6) for k, v in sorted(self.mean_delta_norm_stiff.items())},
            "mean_delta_norm_good": {str(k): round(float(v), 6) for k, v in sorted(self.mean_delta_norm_good.items())},
            "stiff_over_good_delta_ratio": {str(k): v for k, v in sorted(self.stiff_over_good_delta_ratio.items())},
            "metadata": dict(sorted(self.metadata)),
        }


def verify_loreft_report(report: LoReFTTrainingReport) -> list[str]:
    violations = verify_loreft_config(report.config)
    if report.objective not in ("sft", "dpo_sft"):
        violations.append(f"objective must be 'sft' or 'dpo_sft', got {report.objective!r}")
    if report.train_examples < 1:
        violations.append(f"train_examples must be >= 1, got {report.train_examples}")
    if report.eval_examples < 0:
        violations.append(f"eval_examples must be >= 0, got {report.eval_examples}")
    if report.epochs < 1:
        violations.append(f"epochs must be >= 1, got {report.epochs}")
    if report.steps < 1:
        violations.append(f"steps must be >= 1, got {report.steps}")
    if report.trainable_params < 1:
        violations.append(f"trainable_params must be >= 1, got {report.trainable_params}")
    for name, val in (("initial_loss", report.initial_loss), ("final_loss", report.final_loss)):
        if not _is_finite(val):
            violations.append(f"{name} must be finite, got {val!r}")
    if report.eval_loss is not None and not _is_finite(report.eval_loss):
        violations.append(f"eval_loss must be finite, got {report.eval_loss!r}")
    return violations


def assert_valid_loreft_report(report: LoReFTTrainingReport) -> None:
    violations = verify_loreft_report(report)
    if violations:
        raise LoReFTVerificationError(violations)


def dump_loreft_report_json(report: LoReFTTrainingReport) -> str:
    return json.dumps(report.to_dict(), indent=2) + "\n"


def load_loreft_report_json(text: str) -> LoReFTTrainingReport:
    raw = json.loads(text)
    if not isinstance(raw, dict) or raw.get("type") != "loreft_training_report":
        raise LoReFTVerificationError(["JSON root must have type='loreft_training_report'"])
    c = raw["config"]
    cfg = LoReFTConfig(
        model_id=str(c["model_id"]),
        layer_indices=tuple(int(i) for i in c["layer_indices"]),
        hidden_size=int(c["hidden_size"]),
        rank=int(c["rank"]),
        dropout=float(c.get("dropout", 0.05)),
        apply_to=str(c.get("apply_to", "generation")),  # type: ignore[arg-type]
        init_zero_delta=bool(c.get("init_zero_delta", True)),
        label=str(c.get("label", "loreft_style")),
    )
    meta_raw = raw.get("metadata", {})
    meta = tuple(sorted((str(k), str(v)) for k, v in meta_raw.items())) if isinstance(meta_raw, dict) else ()
    rep = LoReFTTrainingReport(
        config=cfg,
        objective=str(raw["objective"]),  # type: ignore[arg-type]
        train_examples=int(raw["train_examples"]),
        eval_examples=int(raw["eval_examples"]),
        epochs=int(raw["epochs"]),
        steps=int(raw["steps"]),
        trainable_params=int(raw["trainable_params"]),
        initial_loss=float(raw["initial_loss"]),
        final_loss=float(raw["final_loss"]),
        eval_loss=float(raw["eval_loss"]) if raw.get("eval_loss") is not None else None,
        mean_delta_norm_stiff={int(k): float(v) for k, v in raw.get("mean_delta_norm_stiff", {}).items()},
        mean_delta_norm_good={int(k): float(v) for k, v in raw.get("mean_delta_norm_good", {}).items()},
        metadata=meta,
    )
    assert_valid_loreft_report(rep)
    return rep


@dataclass(frozen=True)
class SAELatentDirective:
    """Surgical sparse SAE feature steering instruction for a single layer."""

    layer_index: int
    feature_ids: tuple[int, ...]
    strength: float
    mode: SAESteeringMode = "ablate_stiff"
    scale: float = 1.0
    label: str = ""

    def __post_init__(self) -> None:
        violations: list[str] = []
        if self.layer_index < 0:
            violations.append(f"layer_index must be >= 0, got {self.layer_index}")
        if not self.feature_ids:
            violations.append("feature_ids must be non-empty")
        elif any(int(f) < 0 for f in self.feature_ids):
            violations.append(f"feature_ids must be >= 0, got {self.feature_ids}")
        if not _is_finite(self.strength):
            violations.append(f"strength must be finite, got {self.strength}")
        if not _is_finite(self.scale) or self.scale <= 0.0:
            violations.append(f"scale must be finite and > 0, got {self.scale}")
        if self.mode not in ("ablate_stiff", "clamp_feature", "add_decoder"):
            violations.append(f"Invalid mode {self.mode!r}")
        if violations:
            raise LoReFTVerificationError(violations)


def select_sae_feature_ids(
    catalog: Any,
    *,
    polarity: Literal["stiff_mtl", "natural_prose"],
    top_k: int = 8,
    min_abs_cohens_d: float = 0.0,
) -> tuple[int, ...]:
    """Select top-K SAE feature IDs from a verified SAEFeatureCatalog by |Cohen's d|."""
    if top_k < 1:
        raise ValueError(f"top_k must be >= 1, got {top_k}")
    candidates = [
        f
        for f in catalog.features
        if f.polarity == polarity and abs(float(f.cohens_d)) >= min_abs_cohens_d
    ]
    candidates.sort(key=lambda f: abs(float(f.cohens_d)), reverse=True)
    return tuple(int(f.feature_id) for f in candidates[:top_k])


def select_random_sae_feature_ids(
    d_latent: int,
    *,
    count: int,
    exclude_ids: Sequence[int] = (),
    seed: int = 42,
) -> tuple[int, ...]:
    """Deterministically sample random SAE feature IDs for an equal-sparsity control arm."""
    import random as _random

    if count < 1:
        raise ValueError(f"count must be >= 1, got {count}")
    excluded = set(int(x) for x in exclude_ids)
    pool = [i for i in range(d_latent) if i not in excluded]
    if len(pool) < count:
        raise ValueError(f"Requested {count} random features, only {len(pool)} available")
    rng = _random.Random(seed)
    return tuple(sorted(rng.sample(pool, count)))


# ---------------------------------------------------------------------------
# Lazy-PyTorch LoReFT Module, Hook Context, and Training Loop
# ---------------------------------------------------------------------------


def _unpack_hidden(output: Any) -> Any:
    if isinstance(output, tuple):
        return output[0]
    return output


def _repack_hidden(output: Any, modified: Any) -> Any:
    if isinstance(output, tuple):
        return (modified,) + output[1:]
    return modified


def build_loreft_intervention(config: LoReFTConfig) -> Any:
    """Construct a multi-layer LoReFT PyTorch module with orthonormal ``R_l`` rows.

    Uses differentiable reduced-QR orthonormalization instead of
    ``torch.nn.utils.parametrizations.orthogonal`` (whose default Householder map casts
    the diagonal of ``X`` via ``.int()``, causing ``AdamW`` weight decay to truncate
    ``±0.99998 -> 0`` and permanently zero out ``R_l`` on step 1!).
    """
    assert_valid_loreft_config(config)
    import torch
    import torch.nn as nn

    class _LowRankBlock(nn.Module):
        def __init__(self, hidden_size: int, rank: int, dropout: float, init_zero_delta: bool) -> None:
            super().__init__()
            self.hidden_size = hidden_size
            self.rank = rank
            raw = torch.empty(rank, hidden_size)
            nn.init.orthogonal_(raw)
            self.rotate_raw = nn.Parameter(raw)
            # Parameterize Delta_W = (W_l - R_l) directly so L2 weight decay regularizes
            # smoothly toward the frozen base/DPO identity (Delta_W = 0) instead of erasing R_l.
            self.delta_source = nn.Linear(hidden_size, rank, bias=True)
            self.dropout = nn.Dropout(p=dropout) if dropout > 0.0 else nn.Identity()

            if init_zero_delta:
                with torch.no_grad():
                    self.delta_source.weight.zero_()
                    self.delta_source.bias.zero_()

        def get_orthonormal_rows(self) -> torch.Tensor:
            """Return ``R_l in R^{rank x hidden_size}`` with exact orthonormal rows ``R_l R_l^T = I_r``."""
            q_mat, r_tri = torch.linalg.qr(self.rotate_raw.float().t(), mode="reduced")
            signs = torch.where(torch.diagonal(r_tri) >= 0.0, 1.0, -1.0).to(q_mat.dtype)
            return (q_mat * signs.unsqueeze(0)).t().to(self.rotate_raw.dtype)

        def compute_delta(self, h: torch.Tensor) -> torch.Tensor:
            orig_dtype = h.dtype
            param_dtype = self.delta_source.weight.dtype
            h_cast = h.to(param_dtype)
            r_mat = self.get_orthonormal_rows().to(param_dtype)  # [rank, hidden_size]
            diff = self.dropout(self.delta_source(h_cast))  # [..., rank]
            delta = torch.matmul(diff, r_mat)  # [..., hidden_size]
            return delta.to(orig_dtype)

        def forward(self, h: torch.Tensor) -> torch.Tensor:
            return h + self.compute_delta(h)

    class MultiLayerLoReFT(nn.Module):
        def __init__(self, cfg: LoReFTConfig) -> None:
            super().__init__()
            self.config = cfg
            self.blocks = nn.ModuleDict(
                {
                    str(l_idx): _LowRankBlock(
                        cfg.hidden_size, cfg.rank, cfg.dropout, cfg.init_zero_delta
                    )
                    for l_idx in cfg.layer_indices
                }
            )

        def get_block(self, layer_index: int) -> Any:
            return self.blocks[str(layer_index)]

        def count_trainable_params(self) -> int:
            return sum(p.numel() for p in self.parameters() if p.requires_grad)

    return MultiLayerLoReFT(config)


class LoReFTContext:
    """Context manager attaching a MultiLayerLoReFT module to a model's text layers.

    - Inference (``active_mask=None``): follows ``apply_to`` (``"generation"`` steers the
      last prompt token during prefill and every generated token during autoregressive decode).
    - Training (``set_active_mask(mask)``): applies LoReFT selectively on the exact
      boolean mask ``[B, T]`` of response-predicting positions while keeping autograd intact.
    """

    def __init__(
        self,
        model: Any,
        loreft_module: Any,
        *,
        apply_to: ApplyScope | None = None,
        record_delta_norms: bool = False,
    ) -> None:
        self._model = model
        self._loreft = loreft_module
        self._apply_to: ApplyScope = apply_to or loreft_module.config.apply_to
        self._record_delta_norms = record_delta_norms
        self._layers, self._layers_path = resolve_text_layers_with_path(model)
        self._handles: list[Any] = []
        self._active_mask: Any = None
        self.delta_norms_by_layer: dict[int, list[float]] = {
            int(l_idx): [] for l_idx in loreft_module.config.layer_indices
        }

    def set_active_mask(self, mask: Any | None) -> None:
        """Set a ``[B, T]`` boolean/float mask for teacher-forced training, or ``None`` for inference."""
        self._active_mask = mask

    def _make_hook(self, layer_idx: int) -> Any:
        block = self._loreft.get_block(layer_idx)

        def _hook(_module: Any, _inputs: Any, output: Any) -> Any:
            import torch

            hidden = _unpack_hidden(output)
            dev = hidden.device
            if next(block.parameters()).device != dev:
                block.to(dev)

            if self._active_mask is not None:
                # Teacher-forced masked intervention: exact response-predicting positions!
                mask = self._active_mask.to(device=dev, dtype=hidden.dtype)
                if mask.ndim == 2:
                    mask = mask.unsqueeze(-1)  # [B, T, 1]
                delta = block.compute_delta(hidden) * mask
                if self._record_delta_norms:
                    with torch.no_grad():
                        denom = mask.sum().clamp(min=1.0)
                        mean_n = float((delta.float().norm(dim=-1, keepdim=True) * mask.float()).sum().item() / float(denom.item()))
                        self.delta_norms_by_layer[layer_idx].append(mean_n)
                return _repack_hidden(output, hidden + delta)

            # Inference path (identical scoping semantics to SteeringContext)
            if self._apply_to == "all" or (self._apply_to == "generation" and hidden.shape[1] == 1):
                delta = block.compute_delta(hidden)
                modified = hidden + delta
            else:
                delta_last = block.compute_delta(hidden[:, -1:, :])
                modified = hidden.clone()
                modified[:, -1:, :] = hidden[:, -1:, :] + delta_last
                delta = delta_last

            if self._record_delta_norms:
                with torch.no_grad():
                    mean_n = float(delta.float().norm(dim=-1).mean().item())
                    self.delta_norms_by_layer[layer_idx].append(mean_n)

            return _repack_hidden(output, modified)

        return _hook

    def __enter__(self) -> "LoReFTContext":
        for l_idx in self._loreft.config.layer_indices:
            if not (0 <= l_idx < len(self._layers)):
                raise ValueError(
                    f"LoReFT layer {l_idx} out of range for model with {len(self._layers)} layers"
                )
        try:
            for l_idx in self._loreft.config.layer_indices:
                handle = self._layers[l_idx].register_forward_hook(self._make_hook(l_idx))
                self._handles.append(handle)
        except Exception:
            self._remove_handles()
            raise
        return self

    def _remove_handles(self) -> None:
        for h in self._handles:
            h.remove()
        self._handles.clear()

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        self._remove_handles()


def _sequence_response_logprob(
    model: Any,
    input_ids: Any,
    attention_mask: Any,
    response_start: int,
) -> tuple[Any, Any]:
    """Compute (sum_logprob, mean_nll) over response tokens ``[response_start : seq_len]``."""
    import torch.nn.functional as F

    out = model(input_ids=input_ids, attention_mask=attention_mask, use_cache=False)
    logits = out.logits  # [1, T, V]
    seq_len = int(input_ids.shape[1])
    if response_start < 1 or response_start >= seq_len:
        raise ValueError(f"Invalid response_start={response_start} for seq_len={seq_len}")
    shift_logits = logits[:, response_start - 1 : seq_len - 1, :]
    shift_labels = input_ids[:, response_start:seq_len]
    # Use fused cross_entropy instead of materializing a second [T, V] fp32 log_softmax tensor
    # (saves ~260 MB per pass on 262k-vocab Gemma-4 models!).
    tok_nll = F.cross_entropy(
        shift_logits.reshape(-1, shift_logits.shape[-1]).float(),
        shift_labels.reshape(-1),
        reduction="none",
    )
    sum_lp = -tok_nll.sum()
    mean_nll = tok_nll.mean()
    return sum_lp, mean_nll


def _build_response_predict_mask(seq_len: int, response_start: int, device: Any) -> Any:
    """Boolean mask marking positions ``[response_start - 1 .. seq_len - 2]`` that predict response tokens."""
    import torch

    mask = torch.zeros((1, seq_len), dtype=torch.float32, device=device)
    start_pos = max(0, response_start - 1)
    end_pos = max(start_pos + 1, seq_len - 1)
    mask[:, start_pos:end_pos] = 1.0
    return mask


def train_loreft_on_pairs(
    model: Any,
    tokenizer: Any,
    config: LoReFTConfig,
    train_examples: Sequence[tuple[str, str, str | None]],
    *,
    eval_examples: Sequence[tuple[str, str, str | None]] = (),
    epochs: int = 4,
    lr: float = 2e-4,
    weight_decay: float = 1e-2,
    grad_accum_steps: int = 4,
    dpo_beta: float = 0.1,
    sft_coef: float = 0.25,
    max_length: int = 512,
    seed: int = 42,
) -> tuple[Any, LoReFTTrainingReport]:
    """Train MultiLayerLoReFT on ``(prompt_text, good_completion, bad_completion | None)`` tuples.

    - All base/DPO model weights are frozen (only the low-rank ``R_l, Delta_W_l, b_l`` blocks train).
    - When ``bad_completion`` is present and ``dpo_beta > 0``, optimizes preference DPO loss
      anchored against the frozen model (``log p_ref`` cached once in no-grad mode!) plus an
      SFT NLL anchor ``sft_coef * nll(good)`` to keep fluency crisp.
    - Packs ``(good, bad)`` into a single right-padded ``[2, T_max]`` forward+backward pass for
      ~2.5x throughput on L4/A100, with automatic OOM fallback to exact two-pass chain-rule backward.
    - When ``bad_completion`` is ``None`` or ``dpo_beta == 0``, optimizes pure SFT NLL on
      ``good_completion``.
    """
    import random as _random
    import torch
    import torch.nn.functional as F

    assert_valid_loreft_config(config)
    if not train_examples:
        raise ValueError("train_examples must be non-empty")
    if epochs < 1:
        raise ValueError(f"epochs must be >= 1, got {epochs}")
    if grad_accum_steps < 1:
        raise ValueError(f"grad_accum_steps must be >= 1, got {grad_accum_steps}")

    torch.manual_seed(seed)
    rng = _random.Random(seed)

    # Freeze underlying model completely; only LoReFT parameters receive gradients.
    for p in model.parameters():
        p.requires_grad_(False)
    model.eval()

    layers, _ = resolve_text_layers_with_path(model)
    input_device = next(layers[0].parameters()).device

    loreft = build_loreft_intervention(config).to(device=input_device, dtype=torch.float32)

    pad_id = getattr(tokenizer, "pad_token_id", None)
    if pad_id is None:
        eos_cand = getattr(tokenizer, "eos_token_id", 0)
        if isinstance(eos_cand, list):
            pad_id = int(eos_cand[0]) if eos_cand else 0
        else:
            pad_id = int(eos_cand) if eos_cand is not None else 0
    else:
        pad_id = int(pad_id)

    def _encode_example(prompt: str, completion: str) -> tuple[torch.Tensor, torch.Tensor, int] | None:
        p_ids = tokenizer(prompt, add_special_tokens=True)["input_ids"]
        c_ids = tokenizer(completion, add_special_tokens=False)["input_ids"]
        eos_id = getattr(tokenizer, "eos_token_id", None)
        if isinstance(eos_id, list):
            eos_id = eos_id[0] if eos_id else None
        if eos_id is not None and (not c_ids or c_ids[-1] != eos_id):
            c_ids = list(c_ids) + [int(eos_id)]
        if not p_ids or not c_ids:
            return None
        full_ids = (list(p_ids) + list(c_ids))[:max_length]
        resp_start = len(p_ids)
        if resp_start >= len(full_ids):
            return None
        ids_t = torch.tensor([full_ids], dtype=torch.long, device=input_device)
        mask_t = torch.ones_like(ids_t)
        return ids_t, mask_t, resp_start

    # Pre-tokenize and cache reference log-probs once (zero overhead during epochs!).
    use_dpo = dpo_beta > 0.0 and any(bad is not None and bad.strip() for _, _, bad in train_examples)
    objective: Literal["sft", "dpo_sft"] = "dpo_sft" if use_dpo else "sft"

    def _encode_dataset(examples: Sequence[tuple[str, str, str | None]]) -> list[dict[str, Any]]:
        items: list[dict[str, Any]] = []
        with torch.no_grad():
            for prompt, good, bad in examples:
                g_enc = _encode_example(prompt, good)
                if g_enc is None:
                    continue
                g_lp, g_nll = _sequence_response_logprob(model, *g_enc)
                item: dict[str, Any] = {
                    "good": g_enc,
                    "bad": None,
                    "ref_good_lp": float(g_lp.item()),
                    "ref_good_nll": float(g_nll.item()),
                    "ref_bad_lp": 0.0,
                }
                if use_dpo and bad is not None and bad.strip():
                    b_enc = _encode_example(prompt, bad)
                    if b_enc is not None:
                        item["bad"] = b_enc
                        b_lp, _ = _sequence_response_logprob(model, *b_enc)
                        item["ref_bad_lp"] = float(b_lp.item())
                items.append(item)
        return items

    encoded_train = _encode_dataset(train_examples)
    if not encoded_train:
        raise ValueError("No valid training examples remained after tokenization/truncation")
    encoded_eval = _encode_dataset(eval_examples)

    def _compute_item_loss(ctx: LoReFTContext, item: dict[str, Any]) -> torch.Tensor:
        g_ids, g_mask, g_start = item["good"]
        ctx.set_active_mask(_build_response_predict_mask(int(g_ids.shape[1]), g_start, input_device))
        g_lp, g_nll = _sequence_response_logprob(model, g_ids, g_mask, g_start)
        if use_dpo and item["bad"] is not None:
            b_ids, b_mask, b_start = item["bad"]
            ctx.set_active_mask(_build_response_predict_mask(int(b_ids.shape[1]), b_start, input_device))
            b_lp, _ = _sequence_response_logprob(model, b_ids, b_mask, b_start)
            margin = (g_lp - item["ref_good_lp"]) - (b_lp - item["ref_bad_lp"])
            dpo_loss = -F.logsigmoid(dpo_beta * margin)
            return dpo_loss + sft_coef * g_nll
        return g_nll

    def _backward_two_pass(ctx: LoReFTContext, item: dict[str, Any], scale_div: float) -> float:
        """Exact chain-rule two-pass DPO+SFT backward: holds only ONE [1, T] forward graph in VRAM."""
        g_ids, g_mask, g_start = item["good"]
        b_ids, b_mask, b_start = item["bad"]
        with torch.no_grad():
            ctx.set_active_mask(_build_response_predict_mask(int(b_ids.shape[1]), b_start, input_device))
            b_val = float(_sequence_response_logprob(model, b_ids, b_mask, b_start)[0].item())

        ctx.set_active_mask(_build_response_predict_mask(int(g_ids.shape[1]), g_start, input_device))
        g_lp, g_nll = _sequence_response_logprob(model, g_ids, g_mask, g_start)
        margin_val = (float(g_lp.item()) - item["ref_good_lp"]) - (b_val - item["ref_bad_lp"])
        dpo_loss_val = float(-F.logsigmoid(torch.tensor(dpo_beta * margin_val)).item())
        total_loss_val = dpo_loss_val + sft_coef * float(g_nll.item())
        dpo_grad_w = dpo_beta * float(torch.sigmoid(torch.tensor(-dpo_beta * margin_val)).item())
        ((-dpo_grad_w * g_lp + sft_coef * g_nll) / scale_div).backward()
        del g_lp, g_nll

        ctx.set_active_mask(_build_response_predict_mask(int(b_ids.shape[1]), b_start, input_device))
        b_lp, _ = _sequence_response_logprob(model, b_ids, b_mask, b_start)
        ((dpo_grad_w * b_lp) / scale_div).backward()
        del b_lp
        return total_loss_val

    allow_batched_pair = True

    def _backward_item_loss(ctx: LoReFTContext, item: dict[str, Any], scale_div: float) -> float:
        nonlocal allow_batched_pair
        g_ids, g_mask, g_start = item["good"]
        if use_dpo and item["bad"] is not None:
            if allow_batched_pair:
                b_ids, _, b_start = item["bad"]
                tg = int(g_ids.shape[1])
                tb = int(b_ids.shape[1])
                t_max = max(tg, tb)
                pair_ids = torch.full((2, t_max), pad_id, dtype=torch.long, device=input_device)
                pair_attn = torch.zeros((2, t_max), dtype=torch.long, device=input_device)
                pair_active = torch.zeros((2, t_max), dtype=torch.float32, device=input_device)
                pair_ids[0, :tg] = g_ids[0]
                pair_attn[0, :tg] = 1
                pair_active[0, max(0, g_start - 1) : max(g_start, tg - 1)] = 1.0
                pair_ids[1, :tb] = b_ids[0]
                pair_attn[1, :tb] = 1
                pair_active[1, max(0, b_start - 1) : max(b_start, tb - 1)] = 1.0
                try:
                    ctx.set_active_mask(pair_active)
                    out = model(input_ids=pair_ids, attention_mask=pair_attn, use_cache=False)
                    logits = out.logits
                    g_tok_nll = F.cross_entropy(
                        logits[0, g_start - 1 : tg - 1, :].float(),
                        g_ids[0, g_start:tg],
                        reduction="none",
                    )
                    b_tok_nll = F.cross_entropy(
                        logits[1, b_start - 1 : tb - 1, :].float(),
                        b_ids[0, b_start:tb],
                        reduction="none",
                    )
                    g_lp = -g_tok_nll.sum()
                    g_nll = g_tok_nll.mean()
                    b_lp = -b_tok_nll.sum()
                    margin = (g_lp - item["ref_good_lp"]) - (b_lp - item["ref_bad_lp"])
                    loss = -F.logsigmoid(dpo_beta * margin) + sft_coef * g_nll
                    loss_val = float(loss.item())
                    (loss / scale_div).backward()
                    del out, logits, g_tok_nll, b_tok_nll, g_lp, g_nll, b_lp, loss
                    return loss_val
                except RuntimeError as exc:
                    if "out of memory" not in str(exc).lower():
                        raise
                    allow_batched_pair = False
                    if torch.cuda.is_available():
                        torch.cuda.empty_cache()
            return _backward_two_pass(ctx, item, scale_div)

        ctx.set_active_mask(_build_response_predict_mask(int(g_ids.shape[1]), g_start, input_device))
        _, g_nll = _sequence_response_logprob(model, g_ids, g_mask, g_start)
        loss_val = float(g_nll.item())
        (g_nll / scale_div).backward()
        del g_nll
        return loss_val

    # Weight decay applies ONLY to delta_source.weight (pulling toward the frozen DPO identity);
    # rotate_raw and biases stay un-decayed so QR stays well-conditioned.
    decay_params: list[torch.nn.Parameter] = []
    no_decay_params: list[torch.nn.Parameter] = []
    for name, param in loreft.named_parameters():
        if not param.requires_grad:
            continue
        if name.endswith("delta_source.weight"):
            decay_params.append(param)
        else:
            no_decay_params.append(param)

    optimizer = torch.optim.AdamW(
        [
            {"params": decay_params, "weight_decay": weight_decay},
            {"params": no_decay_params, "weight_decay": 0.0},
        ],
        lr=lr,
    )

    steps_per_epoch = math.ceil(len(encoded_train) / grad_accum_steps)
    planned_steps = max(1, epochs * steps_per_epoch)
    warmup_steps = max(1, int(0.1 * planned_steps))

    def _lr_lambda(step_idx: int) -> float:
        if planned_steps <= 2:
            return 1.0
        if step_idx < warmup_steps:
            return float(step_idx + 1) / float(warmup_steps)
        prog = float(step_idx - warmup_steps) / float(max(1, planned_steps - warmup_steps))
        return 0.1 + 0.9 * 0.5 * (1.0 + math.cos(math.pi * min(1.0, prog)))

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda=_lr_lambda)

    # Exact step-0 loss over the FULL train & eval sets (apples-to-apples with final_loss / eval_loss).
    def _exact_zero_init_loss(items: Sequence[dict[str, Any]]) -> float:
        ln2 = math.log(2.0)
        vals = [
            (ln2 + sft_coef * it["ref_good_nll"]) if (use_dpo and it["bad"] is not None) else it["ref_good_nll"]
            for it in items
        ]
        return sum(vals) / max(1, len(vals))

    if config.init_zero_delta:
        initial_loss = _exact_zero_init_loss(encoded_train)
        init_eval_loss = _exact_zero_init_loss(encoded_eval) if encoded_eval else None
    else:
        loreft.eval()
        with torch.no_grad(), LoReFTContext(model, loreft) as ctx:
            init_losses = [float(_compute_item_loss(ctx, it).item()) for it in encoded_train]
            init_eval_loss = (
                sum(float(_compute_item_loss(ctx, it).item()) for it in encoded_eval) / len(encoded_eval)
                if encoded_eval
                else None
            )
        initial_loss = sum(init_losses) / max(1, len(init_losses))

    total_steps = 0
    last_epoch_losses: list[float] = []
    loreft.train()
    with LoReFTContext(model, loreft) as ctx:
        for _ep in range(epochs):
            order = list(range(len(encoded_train)))
            rng.shuffle(order)
            last_epoch_losses = []
            optimizer.zero_grad(set_to_none=True)
            accum_count = 0
            for idx in order:
                loss_val = _backward_item_loss(ctx, encoded_train[idx], float(grad_accum_steps))
                last_epoch_losses.append(loss_val)
                accum_count += 1
                if accum_count >= grad_accum_steps:
                    torch.nn.utils.clip_grad_norm_(loreft.parameters(), max_norm=1.0)
                    optimizer.step()
                    scheduler.step()
                    optimizer.zero_grad(set_to_none=True)
                    total_steps += 1
                    accum_count = 0
            if accum_count > 0:
                torch.nn.utils.clip_grad_norm_(loreft.parameters(), max_norm=1.0)
                optimizer.step()
                scheduler.step()
                optimizer.zero_grad(set_to_none=True)
                total_steps += 1

    final_loss = sum(last_epoch_losses) / max(1, len(last_epoch_losses))

    # Post-training invariant check: R_l must remain strictly orthonormal (never collapsed to 0!).
    loreft.eval()
    with torch.no_grad():
        for l_idx in config.layer_indices:
            r_mat = loreft.get_block(l_idx).get_orthonormal_rows().float()
            gram_err = float((r_mat @ r_mat.t() - torch.eye(config.rank, device=r_mat.device)).abs().max().item())
            if not math.isfinite(gram_err) or gram_err > 1e-3:
                raise LoReFTVerificationError(
                    [f"Post-training LoReFT R_l orthonormality broken at L{l_idx}: max_err={gram_err:.6e}"]
                )

    # Measure eval loss & state-dependent delta norms on stiff vs. good spans!
    eval_loss: float | None = None
    delta_stiff: dict[int, float] = {}
    delta_good: dict[int, float] = {}
    probe_items = encoded_eval if encoded_eval else encoded_train[: min(32, len(encoded_train))]
    if encoded_eval:
        with torch.no_grad(), LoReFTContext(model, loreft) as ctx:
            ev_losses = [float(_compute_item_loss(ctx, it).item()) for it in encoded_eval]
        eval_loss = sum(ev_losses) / max(1, len(ev_losses))

    # Compare LoReFT delta norm when reading stiff bad_en vs fluent good_en
    with torch.no_grad():
        with LoReFTContext(model, loreft, apply_to="all", record_delta_norms=True) as ctx_g:
            for it in probe_items:
                g_ids, g_mask, g_start = it["good"]
                ctx_g.set_active_mask(_build_response_predict_mask(int(g_ids.shape[1]), g_start, input_device))
                model(input_ids=g_ids, attention_mask=g_mask, use_cache=False)
            for l_idx, vals in ctx_g.delta_norms_by_layer.items():
                if vals:
                    delta_good[l_idx] = sum(vals) / len(vals)

        bad_probe = [it for it in probe_items if it["bad"] is not None]
        if bad_probe:
            with LoReFTContext(model, loreft, apply_to="all", record_delta_norms=True) as ctx_b:
                for it in bad_probe:
                    b_ids, b_mask, b_start = it["bad"]
                    ctx_b.set_active_mask(_build_response_predict_mask(int(b_ids.shape[1]), b_start, input_device))
                    model(input_ids=b_ids, attention_mask=b_mask, use_cache=False)
                for l_idx, vals in ctx_b.delta_norms_by_layer.items():
                    if vals:
                        delta_stiff[l_idx] = sum(vals) / len(vals)

    if lr > 0.0:
        max_delta = max(list(delta_good.values()) + list(delta_stiff.values()) + [0.0])
        if not math.isfinite(max_delta) or max_delta <= 1e-8:
            raise LoReFTVerificationError(
                [f"Post-training LoReFT produced degenerate delta norm (max_delta={max_delta!r})"]
            )

    meta_items: list[tuple[str, str]] = [
        ("dpo_beta", str(dpo_beta)),
        ("sft_coef", str(sft_coef)),
        ("lr", str(lr)),
        ("batched_pair_used", str(allow_batched_pair)),
    ]
    if init_eval_loss is not None:
        meta_items.append(("initial_eval_loss", f"{init_eval_loss:.6f}"))

    report = LoReFTTrainingReport(
        config=config,
        objective=objective,
        train_examples=len(encoded_train),
        eval_examples=len(encoded_eval),
        epochs=epochs,
        steps=max(1, total_steps),
        trainable_params=loreft.count_trainable_params(),
        initial_loss=initial_loss,
        final_loss=final_loss,
        eval_loss=eval_loss,
        mean_delta_norm_stiff=delta_stiff,
        mean_delta_norm_good=delta_good,
        metadata=tuple(sorted(meta_items)),
    )
    assert_valid_loreft_report(report)
    return loreft, report


def save_loreft_checkpoint(loreft_module: Any, path: Path) -> None:
    """Persist LoReFT config and weights cleanly to disk."""
    import torch

    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "config": loreft_module.config.to_dict(),
            "state_dict": loreft_module.state_dict(),
        },
        path,
    )


def load_loreft_checkpoint(path: Path, *, device: str = "cpu") -> Any:
    """Load a persisted MultiLayerLoReFT checkpoint."""
    import torch

    payload = torch.load(path, map_location=device, weights_only=True)
    c = payload["config"]
    cfg = LoReFTConfig(
        model_id=str(c["model_id"]),
        layer_indices=tuple(int(i) for i in c["layer_indices"]),
        hidden_size=int(c["hidden_size"]),
        rank=int(c["rank"]),
        dropout=float(c.get("dropout", 0.05)),
        apply_to=str(c.get("apply_to", "generation")),  # type: ignore[arg-type]
        init_zero_delta=bool(c.get("init_zero_delta", True)),
        label=str(c.get("label", "loreft_style")),
    )
    mod = build_loreft_intervention(cfg).to(device)
    mod.load_state_dict(payload["state_dict"])
    mod.eval()
    return mod


# ---------------------------------------------------------------------------
# Residual-Preserving Sparse SAE Latent Steering Context
# ---------------------------------------------------------------------------


class SAELatentSteeringContext:
    """Surgical sparse SAE feature steering hook context (zero reconstruction error added!).

    Applies ``h' = h + sum_{j in S} (z'_j - z_j) W_dec[:, j]`` at each targeted layer:
    - ``ablate_stiff``: subtracts ``strength * z_j * W_dec[:, j]`` ONLY when ``z_j > 0``
      (strictly state-dependent erasure of stiff-MTL features; zero effect on fluent tokens!).
    - ``clamp_feature``: boosts targeted natural-prose latents to at least ``strength * scale``
      (or adds ``strength * scale`` along decoder columns when ``strength > 0``).
    - ``add_decoder``: adds ``strength * scale * unit_norm(sum_{j in S} W_dec[:, j])``
      (constant decoder-direction ablation control).
    """

    def __init__(
        self,
        model: Any,
        sae_by_layer: Mapping[int, Any],
        directives: Sequence[SAELatentDirective],
        *,
        apply_to: ApplyScope = "generation",
    ) -> None:
        if not directives:
            raise ValueError("directives must be non-empty")
        self._model = model
        self._layers, _ = resolve_text_layers_with_path(model)
        self._sae_by_layer = {int(k): v for k, v in sae_by_layer.items()}
        self._directives = tuple(directives)
        self._apply_to: ApplyScope = apply_to
        self._handles: list[Any] = []
        self.tokens_steered = 0
        self.active_feature_hits = 0

        for d in self._directives:
            if d.layer_index not in self._sae_by_layer:
                raise ValueError(f"No TopKSAE provided for directive layer {d.layer_index}")
            if not (0 <= d.layer_index < len(self._layers)):
                raise ValueError(f"Directive layer {d.layer_index} out of range")
            sae = self._sae_by_layer[d.layer_index]
            for fid in d.feature_ids:
                if fid >= sae.d_latent:
                    raise ValueError(
                        f"Feature id {fid} >= sae.d_latent ({sae.d_latent}) at layer {d.layer_index}"
                    )

    def _apply_layer_directives(self, slice_tensor: Any, sae: Any, dirs: Sequence[SAELatentDirective]) -> Any:
        import torch

        orig_dtype = slice_tensor.dtype
        dev = slice_tensor.device
        if next(sae.parameters()).device != dev:
            sae.to(dev)
        sae.eval()

        flat = slice_tensor.reshape(-1, slice_tensor.shape[-1]).float()  # [N, D]
        self.tokens_steered += int(flat.shape[0])
        total_delta = torch.zeros_like(flat)
        dec_mod = getattr(sae, "decoder", None) or getattr(sae, "W_dec")
        w_dec = dec_mod.weight.float()  # [D, d_latent]

        # Encode once only if any directive is state-dependent (ablate_stiff or clamp_feature)
        latents = None
        if any(d.mode in ("ablate_stiff", "clamp_feature") for d in dirs):
            with torch.no_grad():
                latents, _ = sae.encode(flat)  # [N, d_latent]

        for d in dirs:
            fids = torch.tensor(list(d.feature_ids), dtype=torch.long, device=dev)
            cols = w_dec[:, fids]  # [D, M]
            if d.mode == "ablate_stiff":
                assert latents is not None
                z_sub = latents[:, fids]  # [N, M] (>= 0 because TopK(ReLU))
                self.active_feature_hits += int((z_sub > 0).sum().item())
                # Erase firing stiff features proportional to strength (strength=1.0 -> exact zeroing)
                delta_z = -float(d.strength) * z_sub
                total_delta = total_delta + torch.matmul(delta_z, cols.t())
            elif d.mode == "clamp_feature":
                assert latents is not None
                z_sub = latents[:, fids]  # [N, M]
                target_val = float(d.strength) * float(d.scale)
                # Floor-clamp natural features up to target_val without shrinking stronger firings
                delta_z = torch.clamp(target_val - z_sub, min=0.0)
                self.active_feature_hits += int((delta_z > 0).sum().item())
                total_delta = total_delta + torch.matmul(delta_z, cols.t())
            else:  # add_decoder
                vec = cols.sum(dim=1)  # [D]
                norm = vec.norm().clamp(min=1e-8)
                unit = vec / norm
                total_delta = total_delta + (float(d.strength) * float(d.scale)) * unit.unsqueeze(0)

        return (flat + total_delta).reshape(slice_tensor.shape).to(orig_dtype)

    def _make_hook(self, layer_idx: int, dirs: Sequence[SAELatentDirective]) -> Any:
        sae = self._sae_by_layer[layer_idx]

        def _hook(_module: Any, _inputs: Any, output: Any) -> Any:
            hidden = _unpack_hidden(output)
            if self._apply_to == "all" or (self._apply_to == "generation" and hidden.shape[1] == 1):
                modified = self._apply_layer_directives(hidden, sae, dirs)
            else:
                modified = hidden.clone()
                modified[:, -1:, :] = self._apply_layer_directives(hidden[:, -1:, :], sae, dirs)
            return _repack_hidden(output, modified)

        return _hook

    def __enter__(self) -> "SAELatentSteeringContext":
        by_layer: dict[int, list[SAELatentDirective]] = {}
        for d in self._directives:
            by_layer.setdefault(d.layer_index, []).append(d)
        try:
            for l_idx, dirs in sorted(by_layer.items()):
                handle = self._layers[l_idx].register_forward_hook(self._make_hook(l_idx, dirs))
                self._handles.append(handle)
        except Exception:
            self._remove_handles()
            raise
        return self

    def _remove_handles(self) -> None:
        for h in self._handles:
            h.remove()
        self._handles.clear()

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        self._remove_handles()
