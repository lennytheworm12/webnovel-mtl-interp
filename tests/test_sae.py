"""Unit tests for webnovel_tl.sae Tiny Top-K Sparse Autoencoder library."""

from __future__ import annotations

from pathlib import Path

import pytest
import torch

from webnovel_tl.sae import (
    SAEFeatureCatalog,
    SAEVerificationError,
    TopKSAEConfig,
    assert_valid_sae_catalog,
    build_topk_sae,
    collect_top_activating_examples,
    dump_sae_catalog_json,
    load_sae_catalog_json,
    load_sae_checkpoint,
    rank_translationese_features,
    save_sae_checkpoint,
    train_topk_sae,
)


@pytest.mark.parametrize(
    ("kwargs", "match"),
    [
        ({"d_in": 0}, "d_in"),
        ({"d_in": 8, "expansion_factor": 0}, "expansion_factor"),
        ({"d_in": 8, "expansion_factor": 2, "k": 17}, "k must be in"),
        ({"d_in": 8, "expansion_factor": 2, "k": 4, "aux_coef": -0.1}, "aux_coef"),
    ],
)
def test_topk_sae_config_validation(kwargs: dict[str, object], match: str) -> None:
    with pytest.raises(ValueError, match=match):
        TopKSAEConfig(**kwargs)  # type: ignore[arg-type]


def test_topk_sae_enforces_exact_sparsity_unit_decoder_and_auxk_loss() -> None:
    torch.manual_seed(0)
    cfg = TopKSAEConfig(d_in=8, expansion_factor=4, k=3, aux_k=6, aux_coef=0.1)
    sae = build_topk_sae(cfg)

    # Decoder columns must start unit-normalized.
    col_norms = sae.decoder.weight.norm(dim=0)
    assert torch.allclose(col_norms, torch.ones_like(col_norms), atol=1e-5)

    x = torch.randn(16, 8)
    dead_mask = torch.zeros(cfg.d_latent, dtype=torch.bool)
    dead_mask[:8] = True
    out = sae(x, dead_mask=dead_mask)

    # Exact Top-K sparsity: at most k non-zero latents per token.
    per_tok_l0 = (out["latents"] > 0).sum(dim=-1)
    assert int(per_tok_l0.max().item()) <= cfg.k
    assert float(out["aux_loss"].item()) >= 0.0

    # Parallel gradient projection removes radial component along decoder columns.
    out["loss"].backward()
    sae.remove_parallel_decoder_grad_()
    radial = (sae.decoder.weight.grad * sae.decoder.weight).sum(dim=0)
    assert torch.allclose(radial, torch.zeros_like(radial), atol=1e-5)


def test_train_topk_sae_converges_ranks_features_and_roundtrips(tmp_path: Path) -> None:
    torch.manual_seed(42)
    d_in = 12
    # Construct synthetic sparse residual vectors from 6 ground-truth features:
    # features 0..2 fire predominantly on "bad" (stiff MTL), features 3..5 on "good" (natural prose).
    basis = torch.nn.functional.normalize(torch.randn(6, d_in), dim=-1)

    n_bad = 240
    n_good = 240
    bad_coeffs = torch.zeros(n_bad, 6)
    bad_coeffs[:, :3] = torch.rand(n_bad, 3) * 2.5 + 0.5
    bad_acts = bad_coeffs @ basis + 0.05 * torch.randn(n_bad, d_in)

    good_coeffs = torch.zeros(n_good, 6)
    good_coeffs[:, 3:] = torch.rand(n_good, 3) * 2.5 + 0.5
    good_acts = good_coeffs @ basis + 0.05 * torch.randn(n_good, d_in)

    all_acts = torch.cat([bad_acts, good_acts], dim=0)
    cfg = TopKSAEConfig(d_in=d_in, expansion_factor=4, k=4, dead_steps_threshold=5)

    sae, report = train_topk_sae(
        all_acts,
        cfg,
        lr=1e-2,
        batch_size=64,
        epochs=25,
        seed=42,
        device="cpu",
    )
    assert report.final_mse < report.initial_mse * 0.25
    assert report.explained_variance > 0.75
    assert report.mean_l0 <= float(cfg.k) + 1e-4

    # Feature ranking must discover clear stiff_mtl (cohens_d > 0) and natural_prose (cohens_d < 0) latents.
    ranked = rank_translationese_features(sae, good_acts, bad_acts, top_per_polarity=5)
    stiff_feats = [f for f in ranked if f.polarity == "stiff_mtl"]
    prose_feats = [f for f in ranked if f.polarity == "natural_prose"]
    assert stiff_feats and stiff_feats[0].cohens_d > 0.5
    assert prose_feats and prose_feats[0].cohens_d < -0.5

    records = [
        (f"doc_{i}", f"tok_{i}", f"snippet around [[tok_{i}]]")
        for i in range(all_acts.shape[0])
    ]
    top_ex = collect_top_activating_examples(
        sae,
        all_acts,
        records,
        feature_ids=[stiff_feats[0].feature_id, prose_feats[0].feature_id],
        top_n=4,
    )
    assert len(top_ex[stiff_feats[0].feature_id]) > 0
    assert len(top_ex[prose_feats[0].feature_id]) > 0

    # Checkpoint save & reload produces identical encodings.
    ckpt_path = tmp_path / "toy_sae.pt"
    save_sae_checkpoint(sae, ckpt_path)
    reloaded_sae = load_sae_checkpoint(ckpt_path, device="cpu")
    with torch.no_grad():
        lat1, _ = sae.encode(all_acts[:8])
        lat2, _ = reloaded_sae.encode(all_acts[:8])
    assert torch.allclose(lat1, lat2, atol=1e-6)

    # JSON catalog IR round-trip & verifier checks.
    catalog = SAEFeatureCatalog(
        model_id="google/gemma-4-E4B-it",
        layer_index=14,
        training=report,
        features=tuple(ranked),
    )
    reloaded_cat = load_sae_catalog_json(dump_sae_catalog_json(catalog))
    assert reloaded_cat.model_id == catalog.model_id
    assert len(reloaded_cat.features) == len(catalog.features)

    # Corrupt feature_id out of range must fail verification.
    bad_cat = SAEFeatureCatalog(
        model_id="m",
        layer_index=0,
        training=report,
        features=(
            stiff_feats[0].__class__(
                feature_id=9999,
                polarity="stiff_mtl",
                cohens_d=1.0,
                mean_bad=1.0,
                mean_good=0.0,
                fire_rate_bad=0.5,
                fire_rate_good=0.0,
            ),
        ),
    )
    with pytest.raises(SAEVerificationError, match="out of range"):
        assert_valid_sae_catalog(bad_cat)
