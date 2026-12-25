"""Hermetic CPU unit tests for LoReFT representation editing & residual-preserving SAE steering."""

from __future__ import annotations

from pathlib import Path
import pytest
import torch
import torch.nn as nn

from webnovel_tl.reft import (
    LoReFTConfig,
    LoReFTContext,
    LoReFTTrainingReport,
    LoReFTVerificationError,
    SAELatentDirective,
    SAELatentSteeringContext,
    build_loreft_intervention,
    dump_loreft_report_json,
    load_loreft_checkpoint,
    load_loreft_report_json,
    save_loreft_checkpoint,
    select_random_sae_feature_ids,
    select_sae_feature_ids,
    train_loreft_on_pairs,
    verify_loreft_config,
)
from webnovel_tl.sae import (
    SAEFeatureCatalog,
    SAEFeatureSummary,
    SAETrainingReport,
    TopKSAEConfig,
    build_topk_sae,
)


class _ToyBlock(nn.Module):
    def __init__(self, d: int) -> None:
        super().__init__()
        self.proj = nn.Linear(d, d)

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor]:
        return (x + 0.1 * torch.tanh(self.proj(x)),)


class _ToyCausalLM(nn.Module):
    def __init__(self, vocab: int = 40, d: int = 16, n_layers: int = 4) -> None:
        super().__init__()
        self.embed = nn.Embedding(vocab, d)
        self.model = nn.Module()
        self.model.layers = nn.ModuleList([_ToyBlock(d) for _ in range(n_layers)])
        self.lm_head = nn.Linear(d, vocab, bias=False)

    def forward(self, input_ids: torch.Tensor, attention_mask: torch.Tensor | None = None, use_cache: bool = False):
        h = self.embed(input_ids)
        for layer in self.model.layers:
            h = layer(h)[0]
        logits = self.lm_head(h)

        class _Out:
            pass

        out = _Out()
        out.logits = logits
        return out


class _ToyTokenizer:
    eos_token_id = 1

    def __call__(self, text: str, add_special_tokens: bool = True) -> dict[str, list[int]]:
        ids = [2 + (ord(ch) % 35) for ch in text]
        if add_special_tokens:
            ids = [0] + ids
        return {"input_ids": ids}


def test_loreft_config_and_report_ir_validation_and_roundtrip() -> None:
    bad_cfg = LoReFTConfig(model_id="", layer_indices=(1, 1), hidden_size=8, rank=12, dropout=1.2)
    violations = verify_loreft_config(bad_cfg)
    assert len(violations) >= 4

    cfg = LoReFTConfig(model_id="toy-lm", layer_indices=(1, 3), hidden_size=16, rank=4)
    rep = LoReFTTrainingReport(
        config=cfg,
        objective="dpo_sft",
        train_examples=12,
        eval_examples=4,
        epochs=2,
        steps=6,
        trainable_params=264,
        initial_loss=1.5,
        final_loss=0.8,
        eval_loss=0.9,
        mean_delta_norm_stiff={1: 0.42, 3: 0.60},
        mean_delta_norm_good={1: 0.14, 3: 0.20},
    )
    assert rep.stiff_over_good_delta_ratio == {1: 3.0, 3: 3.0}
    reloaded = load_loreft_report_json(dump_loreft_report_json(rep))
    assert reloaded.config == cfg
    assert reloaded.stiff_over_good_delta_ratio == {1: 3.0, 3: 3.0}


def test_loreft_exact_zero_init_identity_and_orthonormality() -> None:
    torch.manual_seed(7)
    cfg = LoReFTConfig(model_id="toy-lm", layer_indices=(1, 3), hidden_size=16, rank=4, dropout=0.0)
    mod = build_loreft_intervention(cfg)
    mod.eval()
    h = torch.randn(2, 5, 16)
    for l_idx in (1, 3):
        blk = mod.get_block(l_idx)
        r_mat = blk.get_orthonormal_rows()
        gram = r_mat @ r_mat.t()
        assert torch.allclose(gram, torch.eye(4), atol=1e-5)
        out = blk(h)
        assert torch.allclose(out, h, atol=1e-6)


def test_loreft_training_dpo_sft_freezes_base_and_converges(tmp_path: Path) -> None:
    torch.manual_seed(11)
    model = _ToyCausalLM(vocab=40, d=16, n_layers=4)
    tok = _ToyTokenizer()
    base_snapshot = {k: v.detach().clone() for k, v in model.state_dict().items()}

    train_ex = [
        ("KO: sword qi", "Natural blade.", "Stiff sword energy."),
        ("KO: senior bro", "Senior spoke.", "The senior brother spoke."),
        ("KO: dark night", "Night fell.", "The night fell darkly."),
        ("KO: inner force", "Qi surged.", "Inner power boiled."),
    ]
    eval_ex = [("KO: cold wind", "Wind bit.", "The wind was cold.")]
    cfg = LoReFTConfig(model_id="toy-lm", layer_indices=(1, 3), hidden_size=16, rank=4, dropout=0.0)

    loreft, report = train_loreft_on_pairs(
        model,
        tok,
        cfg,
        train_ex,
        eval_examples=eval_ex,
        epochs=6,
        lr=5e-2,
        grad_accum_steps=2,
        dpo_beta=0.2,
        sft_coef=0.5,
        seed=42,
    )
    assert report.objective == "dpo_sft"
    assert report.final_loss < report.initial_loss - 0.1
    assert report.eval_loss is not None
    assert report.trainable_params > 0
    # Regression guard for PyTorch householder orthogonal() + AdamW weight-decay zero-out bug:
    # R_l must remain strictly orthonormal and post-training deltas must be strictly non-zero!
    for l_idx in (1, 3):
        r_mat = loreft.get_block(l_idx).get_orthonormal_rows()
        assert torch.allclose(r_mat @ r_mat.t(), torch.eye(4), atol=1e-4)
        assert report.mean_delta_norm_good[l_idx] > 1e-3
        assert report.mean_delta_norm_stiff[l_idx] > 1e-3
        assert l_idx in report.stiff_over_good_delta_ratio

    # Base model weights must remain 100% untouched and no hooks may leak.
    for k, orig in base_snapshot.items():
        assert torch.equal(model.state_dict()[k], orig)
    for layer in model.model.layers:
        assert len(layer._forward_hooks) == 0

    # Checkpoint save/load exact parity.
    ckpt = tmp_path / "loreft.pt"
    save_loreft_checkpoint(loreft, ckpt)
    reloaded = load_loreft_checkpoint(ckpt)
    x = torch.randn(1, 3, 16)
    with torch.no_grad():
        assert torch.allclose(loreft.get_block(1)(x), reloaded.get_block(1)(x), atol=1e-6)
        assert torch.allclose(loreft.get_block(3)(x), reloaded.get_block(3)(x), atol=1e-6)


def test_loreft_inference_context_scoping_and_hook_cleanup() -> None:
    torch.manual_seed(3)
    model = _ToyCausalLM(vocab=40, d=16, n_layers=4)
    cfg = LoReFTConfig(model_id="toy-lm", layer_indices=(2,), hidden_size=16, rank=4, dropout=0.0)
    loreft = build_loreft_intervention(cfg)
    with torch.no_grad():
        loreft.get_block(2).delta_source.bias.fill_(0.5)

    ids_prefill = torch.tensor([[0, 5, 6, 7]], dtype=torch.long)
    with torch.no_grad():
        base_logits = model(ids_prefill).logits
        with LoReFTContext(model, loreft, apply_to="generation", record_delta_norms=True) as ctx:
            steered_logits = model(ids_prefill).logits
    assert len(model.model.layers[2]._forward_hooks) == 0
    assert len(ctx.delta_norms_by_layer[2]) == 1
    assert ctx.delta_norms_by_layer[2][0] > 0.0
    # Prefill with apply_to="generation" modifies ONLY the last prompt position!
    assert torch.allclose(base_logits[:, :-1, :], steered_logits[:, :-1, :], atol=1e-5)
    assert not torch.allclose(base_logits[:, -1:, :], steered_logits[:, -1:, :], atol=1e-5)


def test_sae_latent_steering_residual_preserving_and_state_dependent() -> None:
    torch.manual_seed(19)
    model = _ToyCausalLM(vocab=40, d=16, n_layers=4)
    sae_cfg = TopKSAEConfig(d_in=16, expansion_factor=2, k=4)
    sae = build_topk_sae(sae_cfg)
    sae.eval()

    # Construct a known unit decoder column for feature 0 and encoder that fires ONLY on +e_0.
    with torch.no_grad():
        sae.b_dec.zero_()
        sae.encoder.weight.zero_()
        sae.encoder.bias.zero_()
        sae.decoder.weight.zero_()
        for j in range(sae_cfg.d_latent):
            sae.decoder.weight[j % 16, j] = 1.0
        sae.encoder.weight[0, 0] = 1.0  # feature 0 detects positive dim-0 component
        sae.encoder.weight[1, 1] = 1.0

    # Test 1: ablate_stiff on feature 0 fires ONLY when dim-0 > 0, and leaves orthogonal signal intact!
    d_ablate = SAELatentDirective(layer_index=1, feature_ids=(0,), strength=1.0, mode="ablate_stiff")
    ctx = SAELatentSteeringContext(model, {1: sae}, [d_ablate], apply_to="all")

    h_fluent = torch.zeros(1, 2, 16)
    h_fluent[0, :, 0] = -2.0  # negative -> ReLU=0 -> stiff feature 0 does NOT fire!
    h_fluent[0, :, 7] = 3.5   # unexplained residual info outside SAE reconstruction
    out_fluent = ctx._apply_layer_directives(h_fluent, sae, [d_ablate])
    assert torch.allclose(out_fluent, h_fluent, atol=1e-6)  # ZERO edit on fluent tokens!

    h_stiff = torch.zeros(1, 2, 16)
    h_stiff[0, :, 0] = 2.5    # stiff feature 0 fires with z_0 = 2.5!
    h_stiff[0, :, 7] = 3.5    # unexplained residual info MUST be preserved!
    out_stiff = ctx._apply_layer_directives(h_stiff, sae, [d_ablate])
    assert torch.allclose(out_stiff[0, :, 0], torch.zeros(2), atol=1e-5)  # stiff feature erased!
    assert torch.allclose(out_stiff[0, :, 7], torch.full((2,), 3.5), atol=1e-5)  # residual preserved!

    # Test 2: clamp_feature boosts natural feature 1 up to target floor
    d_clamp = SAELatentDirective(layer_index=1, feature_ids=(1,), strength=2.0, mode="clamp_feature", scale=1.5)
    out_clamped = ctx._apply_layer_directives(h_fluent, sae, [d_clamp])
    assert torch.allclose(out_clamped[0, :, 1], torch.full((2,), 3.0), atol=1e-5)

    # Test 3: Context manager attaches & removes hooks cleanly during model forward
    ids = torch.tensor([[0, 3, 4]], dtype=torch.long)
    with SAELatentSteeringContext(model, {1: sae}, [d_ablate], apply_to="generation") as sctx:
        _ = model(ids)
        assert sctx.tokens_steered == 1  # last prompt token only during prefill!
    assert len(model.model.layers[1]._forward_hooks) == 0


def test_select_sae_feature_ids_and_random_control() -> None:
    cfg = TopKSAEConfig(d_in=8, expansion_factor=4, k=4)
    tr = SAETrainingReport(cfg, 100, 1, 5, 1.0, 0.2, 0.8, 4.0, 0.0)
    cat = SAEFeatureCatalog(
        model_id="toy",
        layer_index=11,
        training=tr,
        features=(
            SAEFeatureSummary(3, "stiff_mtl", 1.2, 2.0, 0.1, 0.2, 0.01),
            SAEFeatureSummary(9, "stiff_mtl", 2.5, 3.0, 0.1, 0.3, 0.01),
            SAEFeatureSummary(14, "natural_prose", -1.9, 0.1, 2.4, 0.01, 0.25),
        ),
    )
    assert select_sae_feature_ids(cat, polarity="stiff_mtl", top_k=2) == (9, 3)
    assert select_sae_feature_ids(cat, polarity="natural_prose", top_k=1) == (14,)
    rnd = select_random_sae_feature_ids(32, count=5, exclude_ids=(9, 3, 14), seed=7)
    assert len(rnd) == 5
    assert set(rnd).isdisjoint({9, 3, 14})

    with pytest.raises(LoReFTVerificationError):
        SAELatentDirective(layer_index=1, feature_ids=(), strength=1.0)
