"""Unit tests for Attention-vs-MLP attribution, per-head decomposition, and multi-layer combo steering."""

from __future__ import annotations

import pytest

from webnovel_tl.circuits import (
    CircuitAttributionReport,
    CircuitVerificationError,
    HeadAttribution,
    LayerComponentAttribution,
    LayerSteeringDirective,
    MultiLayerSteeringContext,
    attribute_attention_vs_mlp,
    dump_circuit_report_json,
    load_circuit_report_json,
    resolve_layer_attn_and_mlp_deltas,
)
from webnovel_tl.interp import DirectionArtifact


def test_circuit_report_roundtrip_and_verifier() -> None:
    rep = CircuitAttributionReport(
        model_id="google/gemma-4-E4B-it",
        target_layer=1,
        direction_label="overall_caa",
        comparison_kind="contrastive_eval",
        num_layers=2,
        num_examples=80,
        layers=(
            LayerComponentAttribution(0, attn_contrib=1.5, mlp_contrib=0.5),
            LayerComponentAttribution(1, attn_contrib=-0.5, mlp_contrib=2.5),
        ),
        heads=(
            HeadAttribution(0, 2, contrib=1.2),
            HeadAttribution(0, 1, contrib=0.3),
        ),
        metadata=(("pooling", "mean"),),
    )
    assert rep.total_attn_contrib == pytest.approx(1.0)
    assert rep.total_mlp_contrib == pytest.approx(3.0)
    assert rep.attn_abs_share == pytest.approx(2.0 / 5.0)
    dumped = dump_circuit_report_json(rep)
    loaded = load_circuit_report_json(dumped)
    assert loaded == rep
    assert loaded.heads[0].head_label == "L0.H2"

    bad = CircuitAttributionReport(
        model_id="m",
        target_layer=5,  # out of range
        direction_label="d",
        comparison_kind="c",
        num_layers=2,
        num_examples=1,
        layers=(),
    )
    with pytest.raises(CircuitVerificationError, match="target_layer"):
        dump_circuit_report_json(bad)


def test_attribute_attention_vs_mlp_and_multi_layer_combo_steering_with_tiny_torch_model() -> None:
    torch = pytest.importorskip("torch")
    nn = torch.nn

    class TinyRMSNorm(nn.Module):
        def __init__(self, d: int) -> None:
            super().__init__()
            self.weight = nn.Parameter(torch.zeros(d))

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            rms = torch.sqrt(x.pow(2).mean(dim=-1, keepdim=True) + 1e-6)
            return (x / rms) * (1.0 + self.weight)

    class TinySelfAttn(nn.Module):
        def __init__(self, d: int, num_heads: int = 2) -> None:
            super().__init__()
            self.num_heads = num_heads
            self.o_proj = nn.Linear(d, d, bias=False)
            with torch.no_grad():
                self.o_proj.weight.copy_(torch.eye(d))

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            # Head 0 passes dims [0:2], Head 1 passes dims [2:4]
            return self.o_proj(x)

    class TinyMLP(nn.Module):
        def __init__(self, d: int) -> None:
            super().__init__()
            self.fc = nn.Linear(d, d, bias=False)
            with torch.no_grad():
                self.fc.weight.zero_()
                # Layer MLP writes along dim 1 strongly when dim 1 is active
                self.fc.weight[1, 1] = 2.0

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            return self.fc(x)

    class TinyGemmaStyleLayer(nn.Module):
        def __init__(self, d: int) -> None:
            super().__init__()
            self.self_attn = TinySelfAttn(d, num_heads=2)
            self.post_attention_layernorm = TinyRMSNorm(d)
            self.mlp = TinyMLP(d)
            self.post_feedforward_layernorm = TinyRMSNorm(d)

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            x = x + self.post_attention_layernorm(self.self_attn(x))
            x = x + self.post_feedforward_layernorm(self.mlp(x))
            return x

    class TinyTokenizer:
        vocab = {"<pad>": 0, "bad": 1, "good": 2}

        def __call__(self, texts, return_tensors="pt", padding=True, truncation=True, max_length=16):
            rows = [[self.vocab.get(tok, 1) for tok in t.split()[:max_length]] for t in texts]
            ml = max(len(r) for r in rows)
            ids = [r + [0] * (ml - len(r)) for r in rows]
            mask = [[1] * len(r) + [0] * (ml - len(r)) for r in rows]
            return {"input_ids": torch.tensor(ids), "attention_mask": torch.tensor(mask)}

    class TinyModel(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.embed = nn.Embedding(3, 4)
            with torch.no_grad():
                self.embed.weight.zero_()
                self.embed.weight[1] = torch.tensor([-2.0, 0.1, 0.0, 0.0])  # bad -> neg dim 0
                self.embed.weight[2] = torch.tensor([2.0, 0.1, 0.0, 0.0])   # good -> pos dim 0
            self.model = nn.Module()
            self.model.layers = nn.ModuleList([TinyGemmaStyleLayer(4), TinyGemmaStyleLayer(4)])

        def forward(self, input_ids, attention_mask=None, use_cache=False):
            h = self.embed(input_ids)
            for lyr in self.model.layers:
                h = lyr(h)
            return h

    model = TinyModel().eval()
    tok = TinyTokenizer()
    a_mod, a_path, m_mod, m_path = resolve_layer_attn_and_mlp_deltas(model.model.layers[0])
    assert a_path == "post_attention_layernorm"
    assert m_path == "post_feedforward_layernorm"

    direction = DirectionArtifact(
        model_id="tiny-gemma",
        layer_index=1,
        hidden_size=4,
        method="caa",
        label="overall_caa",
        direction=(1.0, 0.0, 0.0, 0.0),
        mean_residual_norm=2.0,
    )
    rep = attribute_attention_vs_mlp(
        model,
        tok,
        model_id="tiny-gemma",
        direction=direction,
        bad_texts=["bad bad", "bad"],
        good_texts=["good good", "good"],
        top_attn_layers_for_heads=2,
        batch_size=2,
    )
    # Dim 0 is exclusively written by Attention Head 0 (dims [0:2]); MLP writes dim 1 (orthogonal to dim 0).
    assert rep.total_attn_contrib > 2.0
    assert abs(rep.total_mlp_contrib) < 1e-4
    # Per-head sum at layer 0 must closely match layer 0's attn_contrib!
    l0_heads = [h for h in rep.heads if h.layer_index == 0]
    assert sum(h.contrib for h in l0_heads) == pytest.approx(rep.layers[0].attn_contrib, rel=1e-3, abs=1e-3)
    h0 = next(h for h in l0_heads if h.head_index == 0)
    h1 = next(h for h in l0_heads if h.head_index == 1)
    assert h0.contrib > 1.0 and abs(h1.contrib) < 1e-4

    # Verify MultiLayerSteeringContext composes two distinct directions on L0 and L1 cleanly & cleans up
    d0 = DirectionArtifact("tiny", 0, 4, "caa", "dial", (0.0, 0.0, 1.0, 0.0), mean_residual_norm=1.0)
    d1 = DirectionArtifact("tiny", 1, 4, "caa", "idiom", (0.0, 0.0, 0.0, 1.0), mean_residual_norm=1.0)
    gen_ids = torch.tensor([[1]])
    base_out = model(gen_ids)
    with MultiLayerSteeringContext(
        model,
        [
            LayerSteeringDirective(layer_index=0, direction=d0, alpha=0.5, apply_to="generation"),
            LayerSteeringDirective(layer_index=1, direction=d1, alpha=0.7, apply_to="generation"),
        ],
    ):
        combo_out = model(gen_ids)
    assert float((combo_out - base_out)[0, 0, 3].item()) == pytest.approx(0.7, abs=1e-4)
    assert abs(float((combo_out - base_out)[0, 0, 2].item())) > 0.3
    # Cleanup guaranteed
    assert torch.allclose(model(gen_ids), base_out, atol=1e-6)
