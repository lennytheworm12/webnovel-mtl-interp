"""Tiny Top-K Sparse Autoencoder (SAE) for residual-stream feature discovery (Step 5).

Follows Gao et al. (2024) Top-K SAE best practices with zero top-level torch imports:
- Pre-encoder centering bias ``b_dec``: ``z = TopK(ReLU(W_enc(x - b_dec) + b_enc), k)``
- Unit-norm decoder columns enforced via post-step normalization + parallel gradient removal
- Optional AuxK dead-latent revival loss reconstructing the residual error ``x - x_hat``
- Explicit JSON IRs (``SAETrainingReport``, ``SAEFeatureCatalog``) with invariant verification
  so Colab GPU SAE training dumps clean feature catalogs inspectable offline.
"""

from __future__ import annotations

import json
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal, Sequence


class SAEVerificationError(ValueError):
    """Raised when an SAE config or serialized catalog violates invariants."""

    def __init__(self, violations: Sequence[str]) -> None:
        self.violations = tuple(violations)
        summary = "; ".join(self.violations)
        super().__init__(
            f"SAE verification failed ({len(self.violations)} violation(s)): {summary}"
        )


@dataclass(frozen=True)
class TopKSAEConfig:
    """Hyperparameters for a residual-stream Top-K Sparse Autoencoder."""

    d_in: int
    expansion_factor: int = 8
    k: int = 32
    aux_k: int | None = None
    aux_coef: float = 0.03125  # 1/32
    dead_steps_threshold: int = 200

    def __post_init__(self) -> None:
        if self.d_in < 1:
            raise ValueError(f"d_in must be >= 1, got {self.d_in}")
        if self.expansion_factor < 1:
            raise ValueError(f"expansion_factor must be >= 1, got {self.expansion_factor}")
        d_latent = self.d_in * self.expansion_factor
        if not (1 <= self.k <= d_latent):
            raise ValueError(f"k must be in [1, {d_latent}], got {self.k}")
        if self.aux_k is not None and not (1 <= self.aux_k <= d_latent):
            raise ValueError(f"aux_k must be in [1, {d_latent}], got {self.aux_k}")
        if self.aux_coef < 0.0 or not math.isfinite(self.aux_coef):
            raise ValueError(f"aux_coef must be finite and >= 0, got {self.aux_coef}")
        if self.dead_steps_threshold < 1:
            raise ValueError(
                f"dead_steps_threshold must be >= 1, got {self.dead_steps_threshold}"
            )

    @property
    def d_latent(self) -> int:
        return self.d_in * self.expansion_factor

    @property
    def effective_aux_k(self) -> int:
        if self.aux_k is not None:
            return self.aux_k
        return min(self.d_latent, self.k * 2)

    def to_dict(self) -> dict[str, Any]:
        return {
            "d_in": self.d_in,
            "expansion_factor": self.expansion_factor,
            "d_latent": self.d_latent,
            "k": self.k,
            "aux_k": self.effective_aux_k,
            "aux_coef": self.aux_coef,
            "dead_steps_threshold": self.dead_steps_threshold,
        }


@dataclass(frozen=True)
class SAETrainingReport:
    """Verified training metrics for a Top-K SAE run."""

    config: TopKSAEConfig
    num_tokens: int
    epochs: int
    steps: int
    initial_mse: float
    final_mse: float
    explained_variance: float
    mean_l0: float
    dead_latent_fraction: float

    def to_dict(self) -> dict[str, Any]:
        return {
            "type": "sae_training_report",
            "config": self.config.to_dict(),
            "num_tokens": self.num_tokens,
            "epochs": self.epochs,
            "steps": self.steps,
            "initial_mse": round(self.initial_mse, 6),
            "final_mse": round(self.final_mse, 6),
            "explained_variance": round(self.explained_variance, 6),
            "mean_l0": round(self.mean_l0, 4),
            "dead_latent_fraction": round(self.dead_latent_fraction, 6),
        }


@dataclass(frozen=True)
class SAEFeatureExample:
    """Single top-activating token context for human inspection of an SAE latent."""

    doc_id: str
    token_text: str
    context_snippet: str
    activation: float

    def to_dict(self) -> dict[str, Any]:
        return {
            "doc_id": self.doc_id,
            "token_text": self.token_text,
            "context_snippet": self.context_snippet,
            "activation": round(self.activation, 6),
        }


@dataclass(frozen=True)
class SAEFeatureSummary:
    """Discovered SAE latent ranked by selectivity between stiff MTL and natural prose."""

    feature_id: int
    polarity: Literal["stiff_mtl", "natural_prose"]
    cohens_d: float
    mean_bad: float
    mean_good: float
    fire_rate_bad: float
    fire_rate_good: float
    examples: tuple[SAEFeatureExample, ...] = ()

    def to_dict(self) -> dict[str, Any]:
        return {
            "feature_id": self.feature_id,
            "polarity": self.polarity,
            "cohens_d": round(self.cohens_d, 6),
            "mean_bad": round(self.mean_bad, 6),
            "mean_good": round(self.mean_good, 6),
            "fire_rate_bad": round(self.fire_rate_bad, 6),
            "fire_rate_good": round(self.fire_rate_good, 6),
            "examples": [ex.to_dict() for ex in self.examples],
        }


@dataclass(frozen=True)
class SAEFeatureCatalog:
    """Self-contained JSON IR describing a trained Top-K SAE and its top discovered features."""

    model_id: str
    layer_index: int
    training: SAETrainingReport
    features: tuple[SAEFeatureSummary, ...]

    def to_dict(self) -> dict[str, Any]:
        assert_valid_sae_catalog(self)
        return {
            "type": "sae_feature_catalog",
            "model_id": self.model_id,
            "layer_index": self.layer_index,
            "training": self.training.to_dict(),
            "features": [feat.to_dict() for feat in self.features],
        }


def verify_sae_catalog(catalog: SAEFeatureCatalog) -> list[str]:
    """Verify structural and numerical invariants of an SAEFeatureCatalog."""
    violations: list[str] = []
    if not catalog.model_id.strip():
        violations.append("model_id must be non-empty")
    if catalog.layer_index < 0:
        violations.append(f"layer_index must be >= 0, got {catalog.layer_index}")
    d_latent = catalog.training.config.d_latent
    seen_ids: set[int] = set()
    for feat in catalog.features:
        if not (0 <= feat.feature_id < d_latent):
            violations.append(f"feature_id {feat.feature_id} out of range [0, {d_latent})")
        if feat.feature_id in seen_ids:
            violations.append(f"duplicate feature_id {feat.feature_id}")
        seen_ids.add(feat.feature_id)
        if feat.polarity not in {"stiff_mtl", "natural_prose"}:
            violations.append(f"invalid polarity {feat.polarity!r}")
        if not (0.0 <= feat.fire_rate_bad <= 1.0 and 0.0 <= feat.fire_rate_good <= 1.0):
            violations.append(f"feature {feat.feature_id} firing rates must be in [0, 1]")
    return violations


def assert_valid_sae_catalog(catalog: SAEFeatureCatalog) -> None:
    violations = verify_sae_catalog(catalog)
    if violations:
        raise SAEVerificationError(violations)


def dump_sae_catalog_json(catalog: SAEFeatureCatalog) -> str:
    """Serialize a verified SAEFeatureCatalog to canonical UTF-8 JSON."""
    return json.dumps(catalog.to_dict(), ensure_ascii=False, sort_keys=True, indent=2) + "\n"


def load_sae_catalog_json(text: str) -> SAEFeatureCatalog:
    """Parse and verify an SAEFeatureCatalog from JSON text."""
    raw = json.loads(text)
    if not isinstance(raw, dict) or raw.get("type") != "sae_feature_catalog":
        raise ValueError("Expected JSON object with type='sae_feature_catalog'")
    tr = raw["training"]
    cfg_raw = tr["config"]
    cfg = TopKSAEConfig(
        d_in=int(cfg_raw["d_in"]),
        expansion_factor=int(cfg_raw["expansion_factor"]),
        k=int(cfg_raw["k"]),
        aux_k=int(cfg_raw["aux_k"]) if cfg_raw.get("aux_k") is not None else None,
        aux_coef=float(cfg_raw["aux_coef"]),
        dead_steps_threshold=int(cfg_raw["dead_steps_threshold"]),
    )
    report = SAETrainingReport(
        config=cfg,
        num_tokens=int(tr["num_tokens"]),
        epochs=int(tr["epochs"]),
        steps=int(tr["steps"]),
        initial_mse=float(tr["initial_mse"]),
        final_mse=float(tr["final_mse"]),
        explained_variance=float(tr["explained_variance"]),
        mean_l0=float(tr["mean_l0"]),
        dead_latent_fraction=float(tr["dead_latent_fraction"]),
    )
    features = tuple(
        SAEFeatureSummary(
            feature_id=int(f["feature_id"]),
            polarity=f["polarity"],
            cohens_d=float(f["cohens_d"]),
            mean_bad=float(f["mean_bad"]),
            mean_good=float(f["mean_good"]),
            fire_rate_bad=float(f["fire_rate_bad"]),
            fire_rate_good=float(f["fire_rate_good"]),
            examples=tuple(
                SAEFeatureExample(
                    doc_id=str(ex["doc_id"]),
                    token_text=str(ex["token_text"]),
                    context_snippet=str(ex["context_snippet"]),
                    activation=float(ex["activation"]),
                )
                for ex in f.get("examples", [])
            ),
        )
        for f in raw.get("features", [])
    )
    catalog = SAEFeatureCatalog(
        model_id=str(raw["model_id"]),
        layer_index=int(raw["layer_index"]),
        training=report,
        features=features,
    )
    assert_valid_sae_catalog(catalog)
    return catalog


# ---------------------------------------------------------------------------
# Lazy-PyTorch Top-K SAE Module, Training, and Feature Inspection
# ---------------------------------------------------------------------------


def build_topk_sae(config: TopKSAEConfig) -> Any:
    """Instantiate a PyTorch Top-K Sparse Autoencoder with unit-norm decoder columns."""
    import torch
    import torch.nn as nn
    import torch.nn.functional as F

    class _TopKSAE(nn.Module):
        def __init__(self, cfg: TopKSAEConfig) -> None:
            super().__init__()
            self.config = cfg
            self.d_in = cfg.d_in
            self.d_latent = cfg.d_latent
            self.k = cfg.k
            self.aux_k = cfg.effective_aux_k
            self.aux_coef = cfg.aux_coef

            self.b_dec = nn.Parameter(torch.zeros(self.d_in))
            self.encoder = nn.Linear(self.d_in, self.d_latent, bias=True)
            self.decoder = nn.Linear(self.d_latent, self.d_in, bias=False)

            # Tied initialization (decoder = encoder^T) normalized to unit decoder columns.
            with torch.no_grad():
                self.decoder.weight.copy_(self.encoder.weight.T)
                self.normalize_decoder_weights_()

        @torch.no_grad()
        def normalize_decoder_weights_(self) -> None:
            # decoder.weight has shape (d_in, d_latent); each column is a feature dictionary vector.
            norms = self.decoder.weight.norm(dim=0, keepdim=True).clamp(min=1e-8)
            self.decoder.weight.div_(norms)

        @torch.no_grad()
        def remove_parallel_decoder_grad_(self) -> None:
            grad = self.decoder.weight.grad
            if grad is None:
                return
            w = self.decoder.weight
            parallel = (grad * w).sum(dim=0, keepdim=True) * w
            grad.sub_(parallel)

        def encode(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
            centered = x - self.b_dec
            pre_acts = F.relu(self.encoder(centered))
            top_vals, top_idx = torch.topk(pre_acts, k=self.k, dim=-1)
            latents = torch.zeros_like(pre_acts)
            latents.scatter_(-1, top_idx, top_vals)
            return latents, pre_acts

        def decode(self, latents: torch.Tensor) -> torch.Tensor:
            return self.decoder(latents) + self.b_dec

        def forward(
            self,
            x: torch.Tensor,
            *,
            dead_mask: torch.Tensor | None = None,
        ) -> dict[str, torch.Tensor]:
            latents, pre_acts = self.encode(x)
            x_hat = self.decode(latents)
            residual = x - x_hat
            mse_loss = residual.pow(2).mean()

            aux_loss = torch.zeros((), device=x.device, dtype=x.dtype)
            if (
                dead_mask is not None
                and self.aux_coef > 0.0
                and bool(dead_mask.any().item())
            ):
                dead_pre = pre_acts.masked_fill(~dead_mask.unsqueeze(0), 0.0)
                n_dead = int(dead_mask.sum().item())
                k_aux = min(self.aux_k, n_dead)
                if k_aux > 0:
                    aux_vals, aux_idx = torch.topk(dead_pre, k=k_aux, dim=-1)
                    aux_latents = torch.zeros_like(pre_acts)
                    aux_latents.scatter_(-1, aux_idx, aux_vals)
                    # Reconstruct detached main residual using only dead latents.
                    aux_hat = self.decoder(aux_latents)
                    aux_loss = (residual.detach() - aux_hat).pow(2).mean()

            l0 = (latents > 0).float().sum(dim=-1).mean()
            total_var = (x - x.mean(dim=0, keepdim=True)).pow(2).mean().clamp(min=1e-8)
            explained_var = 1.0 - (mse_loss / total_var)
            return {
                "x_hat": x_hat,
                "latents": latents,
                "mse_loss": mse_loss,
                "aux_loss": aux_loss,
                "loss": mse_loss + self.aux_coef * aux_loss,
                "l0": l0,
                "explained_variance": explained_var,
            }

    return _TopKSAE(config)


def train_topk_sae(
    activations: Any,
    config: TopKSAEConfig,
    *,
    lr: float = 3e-4,
    batch_size: int = 512,
    epochs: int = 10,
    seed: int = 42,
    device: str | None = None,
) -> tuple[Any, SAETrainingReport]:
    """Train a Top-K SAE deterministically over a 2D tensor ``(N, d_in)`` of residual vectors."""
    import torch

    if lr <= 0.0:
        raise ValueError(f"lr must be > 0, got {lr}")
    if batch_size < 1:
        raise ValueError(f"batch_size must be >= 1, got {batch_size}")
    if epochs < 1:
        raise ValueError(f"epochs must be >= 1, got {epochs}")

    acts = torch.as_tensor(activations, dtype=torch.float32)
    if acts.ndim != 2 or acts.shape[1] != config.d_in:
        raise ValueError(
            f"Expected activations of shape (N, {config.d_in}), got {tuple(acts.shape)}"
        )
    num_tokens = int(acts.shape[0])
    if num_tokens < 2:
        raise ValueError(f"Need at least 2 token activations to train SAE, got {num_tokens}")

    target_device = torch.device(
        device if device is not None else ("cuda" if torch.cuda.is_available() else "cpu")
    )
    torch.manual_seed(seed)
    sae = build_topk_sae(config).to(target_device)

    # Initialize geometric median proxy b_dec to empirical dataset mean for fast convergence.
    with torch.no_grad():
        sae.b_dec.copy_(acts.mean(dim=0).to(target_device))

    optimizer = torch.optim.Adam(sae.parameters(), lr=lr)
    steps_since_fired = torch.zeros(config.d_latent, dtype=torch.long, device=target_device)

    # Measure initial MSE before any updates.
    with torch.no_grad():
        init_batch = acts[: min(num_tokens, batch_size)].to(target_device)
        initial_mse = float(sae(init_batch)["mse_loss"].item())

    gen = torch.Generator()
    gen.manual_seed(seed)
    total_steps = 0
    eff_batch = min(batch_size, num_tokens)

    sae.train()
    for _epoch in range(epochs):
        perm = torch.randperm(num_tokens, generator=gen)
        for start in range(0, num_tokens, eff_batch):
            batch_idx = perm[start : start + eff_batch]
            batch = acts[batch_idx].to(target_device)
            dead_mask = steps_since_fired >= config.dead_steps_threshold

            optimizer.zero_grad(set_to_none=True)
            out = sae(batch, dead_mask=dead_mask)
            out["loss"].backward()
            sae.remove_parallel_decoder_grad_()
            torch.nn.utils.clip_grad_norm_(sae.parameters(), max_norm=1.0)
            optimizer.step()
            sae.normalize_decoder_weights_()

            with torch.no_grad():
                fired = (out["latents"] > 0).any(dim=0)
                steps_since_fired = torch.where(
                    fired,
                    torch.zeros_like(steps_since_fired),
                    steps_since_fired + 1,
                )
            total_steps += 1

    # Final evaluation pass over the full dataset in bounded chunks.
    sae.eval()
    sq_err_sum = 0.0
    l0_sum = 0.0
    fired_any = torch.zeros(config.d_latent, dtype=torch.bool, device=target_device)
    data_mean = acts.mean(dim=0, keepdim=True)
    total_var_sum = float((acts - data_mean).pow(2).sum().item())

    with torch.no_grad():
        for start in range(0, num_tokens, eff_batch):
            batch = acts[start : start + eff_batch].to(target_device)
            out = sae(batch)
            sq_err_sum += float((batch - out["x_hat"]).pow(2).sum().item())
            l0_sum += float((out["latents"] > 0).float().sum(dim=-1).sum().item())
            fired_any |= (out["latents"] > 0).any(dim=0)

    final_mse = sq_err_sum / float(num_tokens * config.d_in)
    explained_var = 1.0 - (sq_err_sum / max(1e-8, total_var_sum))
    mean_l0 = l0_sum / float(num_tokens)
    dead_frac = float((~fired_any).float().mean().item())

    report = SAETrainingReport(
        config=config,
        num_tokens=num_tokens,
        epochs=epochs,
        steps=total_steps,
        initial_mse=initial_mse,
        final_mse=final_mse,
        explained_variance=explained_var,
        mean_l0=mean_l0,
        dead_latent_fraction=dead_frac,
    )
    return sae, report


def rank_translationese_features(
    sae: Any,
    good_activations: Any,
    bad_activations: Any,
    *,
    top_per_polarity: int = 15,
    batch_size: int = 512,
) -> list[SAEFeatureSummary]:
    """Rank SAE latents by effect size (Cohen's d) separating stiff MTL from natural prose."""
    import torch

    if top_per_polarity < 1:
        raise ValueError(f"top_per_polarity must be >= 1, got {top_per_polarity}")

    device = next(sae.parameters()).device
    sae.eval()

    def _encode_all(raw_acts: Any) -> torch.Tensor:
        tensor = torch.as_tensor(raw_acts, dtype=torch.float32)
        if tensor.ndim != 2 or tensor.shape[1] != sae.d_in:
            raise ValueError(f"Expected shape (N, {sae.d_in}), got {tuple(tensor.shape)}")
        chunks: list[torch.Tensor] = []
        with torch.no_grad():
            for start in range(0, tensor.shape[0], batch_size):
                lat, _ = sae.encode(tensor[start : start + batch_size].to(device))
                chunks.append(lat.cpu())
        return torch.cat(chunks, dim=0)

    z_good = _encode_all(good_activations)
    z_bad = _encode_all(bad_activations)

    mean_good = z_good.mean(dim=0)
    mean_bad = z_bad.mean(dim=0)
    var_good = z_good.var(dim=0, unbiased=False)
    var_bad = z_bad.var(dim=0, unbiased=False)
    pooled_std = torch.sqrt(0.5 * (var_good + var_bad)).clamp(min=1e-6)
    cohens_d = (mean_bad - mean_good) / pooled_std  # positive = stiff_mtl, negative = natural_prose

    fire_good = (z_good > 0).float().mean(dim=0)
    fire_bad = (z_bad > 0).float().mean(dim=0)

    # Filter out completely silent features.
    active_ids = [
        fid
        for fid in range(sae.d_latent)
        if float(fire_good[fid].item()) > 0.0 or float(fire_bad[fid].item()) > 0.0
    ]
    stiff_ids = sorted(
        (fid for fid in active_ids if float(cohens_d[fid].item()) > 0.0),
        key=lambda fid: float(cohens_d[fid].item()),
        reverse=True,
    )[:top_per_polarity]
    prose_ids = sorted(
        (fid for fid in active_ids if float(cohens_d[fid].item()) < 0.0),
        key=lambda fid: float(cohens_d[fid].item()),
    )[:top_per_polarity]

    summaries: list[SAEFeatureSummary] = []
    for fid in stiff_ids:
        summaries.append(
            SAEFeatureSummary(
                feature_id=fid,
                polarity="stiff_mtl",
                cohens_d=float(cohens_d[fid].item()),
                mean_bad=float(mean_bad[fid].item()),
                mean_good=float(mean_good[fid].item()),
                fire_rate_bad=float(fire_bad[fid].item()),
                fire_rate_good=float(fire_good[fid].item()),
            )
        )
    for fid in prose_ids:
        summaries.append(
            SAEFeatureSummary(
                feature_id=fid,
                polarity="natural_prose",
                cohens_d=float(cohens_d[fid].item()),
                mean_bad=float(mean_bad[fid].item()),
                mean_good=float(mean_good[fid].item()),
                fire_rate_bad=float(fire_bad[fid].item()),
                fire_rate_good=float(fire_good[fid].item()),
            )
        )
    return summaries


def collect_top_activating_examples(
    sae: Any,
    token_activations: Any,
    token_records: Sequence[tuple[str, str, str]],
    *,
    feature_ids: Sequence[int],
    top_n: int = 8,
    batch_size: int = 512,
) -> dict[int, tuple[SAEFeatureExample, ...]]:
    """Collect the top-N activating token snippets for each requested SAE feature_id.

    ``token_records`` contains 1-to-1 ``(doc_id, token_text, context_snippet)`` tuples.
    """
    import torch

    acts = torch.as_tensor(token_activations, dtype=torch.float32)
    if acts.ndim != 2 or acts.shape[0] != len(token_records):
        raise ValueError(
            f"token_activations rows ({acts.shape[0]}) must match token_records ({len(token_records)})"
        )
    if top_n < 1:
        raise ValueError(f"top_n must be >= 1, got {top_n}")
    if not feature_ids:
        return {}

    device = next(sae.parameters()).device
    sae.eval()
    target_ids = list(dict.fromkeys(int(fid) for fid in feature_ids))
    # Store (activation, row_idx) top-k per feature in bounded memory.
    best: dict[int, list[tuple[float, int]]] = {fid: [] for fid in target_ids}

    with torch.no_grad():
        for start in range(0, acts.shape[0], batch_size):
            lat, _ = sae.encode(acts[start : start + batch_size].to(device))
            lat_cpu = lat[:, target_ids].cpu()
            for col_idx, fid in enumerate(target_ids):
                col = lat_cpu[:, col_idx]
                nz = torch.nonzero(col > 0, as_tuple=False).flatten()
                if nz.numel() == 0:
                    continue
                vals = col[nz]
                k_take = min(top_n, int(nz.numel()))
                top_vals, top_pos = torch.topk(vals, k=k_take)
                for v, pos in zip(top_vals.tolist(), top_pos.tolist()):
                    row_idx = start + int(nz[pos].item())
                    best[fid].append((float(v), row_idx))
                if len(best[fid]) > top_n * 2:
                    best[fid].sort(key=lambda item: item[0], reverse=True)
                    best[fid] = best[fid][:top_n]

    result: dict[int, tuple[SAEFeatureExample, ...]] = {}
    for fid in target_ids:
        ranked = sorted(best[fid], key=lambda item: item[0], reverse=True)[:top_n]
        result[fid] = tuple(
            SAEFeatureExample(
                doc_id=token_records[row_idx][0],
                token_text=token_records[row_idx][1],
                context_snippet=token_records[row_idx][2],
                activation=val,
            )
            for val, row_idx in ranked
        )
    return result


def save_sae_checkpoint(sae: Any, path: Path) -> None:
    """Persist Top-K SAE config and weights cleanly to disk."""
    import torch

    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "config": sae.config.to_dict(),
            "state_dict": sae.state_dict(),
        },
        path,
    )


def load_sae_checkpoint(path: Path, *, device: str = "cpu") -> Any:
    """Load a persisted Top-K SAE checkpoint."""
    import torch

    payload = torch.load(path, map_location=device, weights_only=True)
    cfg_raw = payload["config"]
    cfg = TopKSAEConfig(
        d_in=int(cfg_raw["d_in"]),
        expansion_factor=int(cfg_raw["expansion_factor"]),
        k=int(cfg_raw["k"]),
        aux_k=int(cfg_raw["aux_k"]) if cfg_raw.get("aux_k") is not None else None,
        aux_coef=float(cfg_raw["aux_coef"]),
        dead_steps_threshold=int(cfg_raw["dead_steps_threshold"]),
    )
    sae = build_topk_sae(cfg).to(device)
    sae.load_state_dict(payload["state_dict"])
    sae.eval()
    return sae
