"""Unit tests for native gated-MLP neuron-pole IR, discovery, and causal intervention hooks."""

from __future__ import annotations

import pytest

from webnovel_tl.neurons import (
    NeuronPoleCatalog,
    NeuronPoleExample,
    NeuronPoleInterventionContext,
    NeuronPoleSpec,
    NeuronPoleSummary,
    NeuronVerificationError,
    SparseEvalPoint,
    discover_mlp_neuron_poles,
    dump_neuron_pole_catalog_json,
    extract_down_proj_columns,
    load_neuron_pole_catalog_json,
    resolve_mlp_down_proj,
    select_random_pole_specs,
)


def _sample_catalog() -> NeuronPoleCatalog:
    return NeuronPoleCatalog(
        model_id="google/gemma-4-E4B-it",
        layer_index=11,
        mlp_dim=64,
        num_train_tokens_bad=1200,
        num_train_tokens_good=1200,
        poles=(
            NeuronPoleSummary(
                neuron_id=7,
                sign=1,
                polarity="stiff_mtl",
                cohens_d=1.85,
                mean_bad=2.4,
                mean_good=0.2,
                std_all=1.1,
                fire_rate_bad=0.62,
                fire_rate_good=0.05,
                p90=1.2,
                p95=2.1,
                p99=3.8,
                max_act=6.5,
                caa_cosine=-0.42,
                top_promoted_tokens=("(", "內", "功"),
                top_suppressed_tokens=("qi", "energy"),
                examples=(
                    NeuronPoleExample(
                        doc_id="stress:06:bad",
                        token_text="內",
                        next_token_text="功",
                        context_snippet="inner power ([[內]]功) boiled",
                        activation=6.5,
                    ),
                ),
            ),
            NeuronPoleSummary(
                neuron_id=7,
                sign=-1,
                polarity="natural_prose",
                cohens_d=-1.12,
                mean_bad=0.1,
                mean_good=1.4,
                std_all=0.8,
                fire_rate_bad=0.04,
                fire_rate_good=0.51,
                p90=0.9,
                p95=1.6,
                p99=2.7,
                max_act=4.1,
                caa_cosine=0.36,
                top_promoted_tokens=("didn", "'t", "felt"),
                top_suppressed_tokens=("Shiver",),
                examples=(),
            ),
        ),
        sparse_eval_curve=(
            SparseEvalPoint(
                top_k=8,
                eval_auroc_full=0.81,
                eval_auroc_tail_p95=0.77,
                eval_auroc_tail_p99=0.69,
                ood_auroc_full=0.74,
            ),
        ),
        metadata=(("mlp_subpath", "mlp.down_proj"),),
    )


def test_neuron_pole_catalog_roundtrip_and_same_neuron_opposite_poles() -> None:
    cat = _sample_catalog()
    dumped = dump_neuron_pole_catalog_json(cat)
    loaded = load_neuron_pole_catalog_json(dumped)
    assert loaded == cat
    assert loaded.poles[0].pole_label == "N7(+)"
    assert loaded.poles[1].pole_label == "N7(-)"


def test_neuron_pole_catalog_verifier_catches_bad_invariants() -> None:
    cat = _sample_catalog()
    bad_dup = NeuronPoleCatalog(
        model_id=cat.model_id,
        layer_index=cat.layer_index,
        mlp_dim=cat.mlp_dim,
        num_train_tokens_bad=10,
        num_train_tokens_good=10,
        poles=(cat.poles[0], cat.poles[0]),
    )
    with pytest.raises(NeuronVerificationError, match="duplicate neuron-pole"):
        dump_neuron_pole_catalog_json(bad_dup)

    bad_pct = NeuronPoleCatalog(
        model_id=cat.model_id,
        layer_index=cat.layer_index,
        mlp_dim=cat.mlp_dim,
        num_train_tokens_bad=10,
        num_train_tokens_good=10,
        poles=(
            NeuronPoleSummary(
                neuron_id=1,
                sign=1,
                polarity="stiff_mtl",
                cohens_d=0.5,
                mean_bad=1.0,
                mean_good=0.2,
                std_all=0.5,
                fire_rate_bad=0.3,
                fire_rate_good=0.1,
                p90=3.0,
                p95=2.0,  # invalid: p95 < p90
                p99=4.0,
                max_act=5.0,
            ),
        ),
    )
    with pytest.raises(NeuronVerificationError, match="percentile ordering"):
        dump_neuron_pole_catalog_json(bad_pct)


def test_select_random_pole_specs_excludes_signal_neurons_and_preserves_stats() -> None:
    templates = (
        NeuronPoleSpec(neuron_id=3, sign=1, polarity="stiff_mtl", threshold=2.5, scale=1.1),
        NeuronPoleSpec(neuron_id=5, sign=-1, polarity="natural_prose", threshold=1.8, scale=0.9),
    )
    rand_specs = select_random_pole_specs(
        mlp_dim=32,
        template_specs=templates,
        exclude_neuron_ids={3, 5},
        seed=99,
    )
    assert len(rand_specs) == 2
    assert all(s.neuron_id not in {3, 5} for s in rand_specs)
    assert [s.threshold for s in rand_specs] == [2.5, 1.8]
    assert [s.polarity for s in rand_specs] == ["stiff_mtl", "natural_prose"]


def test_gated_mlp_discovery_and_surgical_interventions_with_tiny_torch_model() -> None:
    torch = pytest.importorskip("torch")
    nn = torch.nn

    class TinyGatedMLP(nn.Module):
        def __init__(self, d_model: int, d_mlp: int) -> None:
            super().__init__()
            self.gate_proj = nn.Linear(d_model, d_mlp, bias=False)
            self.up_proj = nn.Linear(d_model, d_mlp, bias=False)
            self.down_proj = nn.Linear(d_mlp, d_model, bias=True)

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            z = torch.nn.functional.silu(self.gate_proj(x)) * self.up_proj(x)
            return self.down_proj(z)

    class TinyLayer(nn.Module):
        def __init__(self, d_model: int, d_mlp: int) -> None:
            super().__init__()
            self.mlp = TinyGatedMLP(d_model, d_mlp)

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            return x + self.mlp(x)

    class TinyTokenizer:
        vocab = {"<pad>": 0, "stiff": 1, "mtl": 2, "natural": 3, "prose": 4, "word": 5}
        inv = {v: k for k, v in vocab.items()}

        def __call__(self, texts, return_tensors="pt", padding=True, truncation=True, max_length=32, **_kw):
            if isinstance(texts, str):
                texts = [texts]
            rows = [[self.vocab.get(tok, 5) for tok in t.split()[:max_length]] for t in texts]
            max_l = max(len(r) for r in rows)
            ids = [r + [0] * (max_l - len(r)) for r in rows]
            mask = [[1] * len(r) + [0] * (max_l - len(r)) for r in rows]
            return {
                "input_ids": torch.tensor(ids, dtype=torch.long),
                "attention_mask": torch.tensor(mask, dtype=torch.long),
            }

        def decode(self, ids, skip_special_tokens=False):
            return "".join(self.inv.get(int(i), "?") for i in ids)

    class TinyLM(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.embed = nn.Embedding(6, 4)
            with torch.no_grad():
                self.embed.weight.zero_()
                self.embed.weight[1] = torch.tensor([3.0, 0.0, 0.0, 0.0])  # stiff
                self.embed.weight[2] = torch.tensor([2.5, 0.0, 0.0, 0.0])  # mtl
                self.embed.weight[3] = torch.tensor([0.0, 3.0, 0.0, 0.0])  # natural
                self.embed.weight[4] = torch.tensor([0.0, 2.5, 0.0, 0.0])  # prose
                self.embed.weight[5] = torch.tensor([0.0, 0.0, 1.0, 0.0])  # word

            layer = TinyLayer(4, 8)
            with torch.no_grad():
                layer.mlp.gate_proj.weight.zero_()
                layer.mlp.up_proj.weight.zero_()
                layer.mlp.down_proj.weight.zero_()
                layer.mlp.down_proj.bias.fill_(0.25)
                # Neuron 0 positive pole fires strongly on stiff/mtl tokens
                layer.mlp.gate_proj.weight[0, 0] = 2.0
                layer.mlp.up_proj.weight[0, 0] = 1.5
                # Neuron 0 negative pole fires strongly on natural/prose tokens! (dual-pole test)
                layer.mlp.gate_proj.weight[0, 1] = 2.0
                layer.mlp.up_proj.weight[0, 1] = -1.5
                # Distinct write column for neuron 0
                layer.mlp.down_proj.weight[:, 0] = torch.tensor([1.0, -2.0, 0.5, 0.0])
            self.model = nn.Module()
            self.model.layers = nn.ModuleList([layer])
            self.lm_head = nn.Linear(4, 6, bias=False)
            with torch.no_grad():
                self.lm_head.weight.zero_()
                self.lm_head.weight[1, 0] = 5.0  # promotes "stiff" along dim 0
                self.lm_head.weight[3, 1] = 5.0  # promotes "natural" along dim 1

        def forward(self, input_ids, attention_mask=None, use_cache=False):
            h = self.embed(input_ids)
            for lyr in self.model.layers:
                h = lyr(h)
            return self.lm_head(h)

    model = TinyLM().eval()
    tok = TinyTokenizer()

    down_proj, subpath = resolve_mlp_down_proj(model.model.layers[0])
    assert subpath == "mlp.down_proj"
    cols = extract_down_proj_columns(down_proj, [0], mlp_dim=8)
    assert torch.allclose(cols[0], torch.tensor([1.0, -2.0, 0.5, 0.0]), atol=1e-5)

    # Discover both poles of Neuron 0!
    cat = discover_mlp_neuron_poles(
        model,
        tok,
        model_id="tiny-gated-mlp",
        layer_index=0,
        train_bad_texts=["word stiff mtl", "stiff word mtl", "word stiff stiff", "mtl word stiff"],
        train_good_texts=["word natural prose", "natural word prose", "word natural natural", "prose word natural"],
        eval_bad_texts=["word stiff mtl", "mtl stiff word"],
        eval_good_texts=["word natural prose", "prose natural word"],
        caa_direction=[-1.0, 0.0, 0.0, 0.0],
        top_n_per_polarity=2,
        top_examples=2,
        sparse_k_grid=(1, 2),
        batch_size=2,
    )
    pole_map = {(p.neuron_id, p.sign): p for p in cat.poles}
    assert (0, 1) in pole_map and pole_map[(0, 1)].polarity == "stiff_mtl"
    assert (0, -1) in pole_map and pole_map[(0, -1)].polarity == "natural_prose"
    assert pole_map[(0, 1)].top_promoted_tokens[0] == "stiff"
    assert pole_map[(0, -1)].top_promoted_tokens[0] == "natural"
    assert cat.sparse_eval_curve[0].eval_auroc_full == pytest.approx(1.0)

    # Test tail_zero surgical intervention: prompt (seq_len=3) untouched under apply_to='generation',
    # single-token generation (seq_len=1) triggers extreme spike zeroing!
    stiff_spec = NeuronPoleSpec(neuron_id=0, sign=1, polarity="stiff_mtl", threshold=1.0, scale=1.0)
    prompt_ids = torch.tensor([[5, 1, 2]])
    gen_ids = torch.tensor([[1]])
    base_prompt_out = model(prompt_ids)
    base_gen_out = model(gen_ids)

    with NeuronPoleInterventionContext(
        model,
        layer_index=0,
        specs=[stiff_spec],
        mode="tail_zero",
        alpha=1.0,
        apply_to="generation",
    ) as ctx:
        steered_prompt_out = model(prompt_ids)
        steered_gen_out = model(gen_ids)
        assert ctx.spikes_triggered == 1

    assert torch.allclose(steered_prompt_out, base_prompt_out, atol=1e-6)
    assert not torch.allclose(steered_gen_out, base_gen_out, atol=1e-4)
    # Hook must be cleaned up after exit
    assert torch.allclose(model(gen_ids), base_gen_out, atol=1e-6)

    # Test Goodfire-style KL sparsity measurement
    from webnovel_tl.neurons import measure_tail_kl_sparsity

    kl_rep = measure_tail_kl_sparsity(
        model,
        tok,
        cat,
        eval_bad_texts=["word stiff mtl", "mtl stiff word"],
        eval_good_texts=["word natural prose", "prose natural word"],
        top_k=1,
        batch_size=2,
    )
    assert kl_rep.kl_bad_full > kl_rep.kl_good_full
    assert kl_rep.kl_bad_full > 0.0
    assert kl_rep.kl_bad_p95 >= 0.0
    assert kl_rep.to_dict()["type"] == "tail_kl_report"
