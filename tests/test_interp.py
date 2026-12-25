"""Unit tests for webnovel_tl.interp hooks, probes, steering, and JSON IRs."""

from __future__ import annotations

import math
from typing import Any

import pytest
import torch
import torch.nn as nn

from webnovel_tl.interp import (
    DirectionArtifact,
    InterpVerificationError,
    ResidualActivationCapture,
    SteeringContext,
    SteeringMode,
    XRayDocument,
    XRayToken,
    assert_valid_direction_artifact,
    assert_valid_xray_document,
    build_xray_document,
    compute_auroc,
    compute_cosine_matrix,
    dump_direction_json,
    dump_xray_json,
    extract_residual_activations,
    fit_caa_direction,
    fit_linear_probe,
    load_direction_json,
    load_xray_json,
    random_unit_direction,
    resolve_text_layers,
    resolve_text_layers_with_path,
    score_token_xray,
    verify_model_hooks,
)


# ---------------------------------------------------------------------------
# Lightweight Toy Models (Qwen3-like, Gemma4-multimodal-like, Peft-like)
# ---------------------------------------------------------------------------


class _ToyLayer(nn.Module):
    def __init__(self, hidden_size: int, *, return_tuple: bool = False) -> None:
        super().__init__()
        self.proj = nn.Linear(hidden_size, hidden_size, bias=False)
        nn.init.eye_(self.proj.weight)
        self.return_tuple = return_tuple

    def forward(self, x: torch.Tensor) -> Any:
        out = self.proj(x)
        if self.return_tuple:
            return (out, None)
        return out


class _ToyQwenModel(nn.Module):
    """Mimics Qwen3ForCausalLM (`model.layers`, tuple-returning layers)."""

    def __init__(
        self, vocab_size: int = 32, hidden_size: int = 8, num_layers: int = 4, return_tuple: bool = True
    ) -> None:
        super().__init__()
        self.model = nn.Module()
        self.model.embed_tokens = nn.Embedding(vocab_size, hidden_size)
        self.model.layers = nn.ModuleList(
            [_ToyLayer(hidden_size, return_tuple=return_tuple) for _ in range(num_layers)]
        )
        self.lm_head = nn.Linear(hidden_size, vocab_size, bias=False)

    def forward(self, input_ids: torch.Tensor, attention_mask: torch.Tensor | None = None, **kwargs: Any) -> torch.Tensor:
        del attention_mask, kwargs
        h = self.model.embed_tokens(input_ids)
        for layer in self.model.layers:
            out = layer(h)
            h = out[0] if isinstance(out, tuple) else out
        return self.lm_head(h)


class _ToyGemma4MultimodalModel(nn.Module):
    """Mimics Gemma4UnifiedForConditionalGeneration with vision/audio + language_model.layers."""

    def __init__(self, vocab_size: int = 32, hidden_size: int = 8, num_layers: int = 3) -> None:
        super().__init__()
        self.model = nn.Module()
        self.model.vision_tower = nn.Module()
        self.model.vision_tower.layers = nn.ModuleList([_ToyLayer(hidden_size) for _ in range(2)])
        self.model.audio_tower = nn.Module()
        self.model.audio_tower.layers = nn.ModuleList([_ToyLayer(hidden_size) for _ in range(2)])
        self.model.language_model = nn.Module()
        self.model.language_model.embed_tokens = nn.Embedding(vocab_size, hidden_size)
        self.model.language_model.layers = nn.ModuleList(
            [_ToyLayer(hidden_size, return_tuple=False) for _ in range(num_layers)]
        )
        self.lm_head = nn.Linear(hidden_size, vocab_size, bias=False)

    def forward(self, input_ids: torch.Tensor, attention_mask: torch.Tensor | None = None, **kwargs: Any) -> torch.Tensor:
        del attention_mask, kwargs
        h = self.model.language_model.embed_tokens(input_ids)
        for layer in self.model.language_model.layers:
            h = layer(h)
        return self.lm_head(h)


class _ToyPeftWrapper(nn.Module):
    """Mimics PeftModel exposing get_base_model()."""

    def __init__(self, inner: nn.Module) -> None:
        super().__init__()
        self._inner = inner

    def get_base_model(self) -> nn.Module:
        return self._inner

    def forward(self, *args: Any, **kwargs: Any) -> Any:
        return self._inner(*args, **kwargs)


class _ToyWhitespaceTokenizer:
    """Minimal deterministic tokenizer supporting both offset_mapping and decode."""

    all_special_ids = [0]

    def __call__(
        self,
        text: str,
        *,
        return_tensors: str = "pt",
        return_offsets_mapping: bool = False,
        add_special_tokens: bool = True,
    ) -> dict[str, Any]:
        del return_tensors
        ids: list[int] = [0] if add_special_tokens else []
        offsets: list[tuple[int, int]] = [(0, 0)] if add_special_tokens else []
        cursor = 0
        for word in text.split(" "):
            start = text.find(word, cursor)
            end = start + len(word)
            cursor = end
            tid = 1 + (sum(ord(ch) for ch in word) % 30)
            ids.append(tid)
            offsets.append((start, end))
        out: dict[str, Any] = {
            "input_ids": torch.tensor([ids], dtype=torch.long),
            "attention_mask": torch.ones((1, len(ids)), dtype=torch.long),
        }
        if return_offsets_mapping:
            out["offset_mapping"] = torch.tensor([offsets], dtype=torch.long)
        return out

    def decode(self, token_ids: list[int], skip_special_tokens: bool = False) -> str:
        del skip_special_tokens
        return f"tok_{token_ids[0]}"


# ---------------------------------------------------------------------------
# Pure Math & IR Tests
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("labels", "scores", "expected"),
    [
        ([0, 0, 1, 1], [0.1, 0.2, 0.8, 0.9], 1.0),
        ([0, 0, 1, 1], [0.9, 0.8, 0.2, 0.1], 0.0),
        ([0, 1, 0, 1], [0.5, 0.5, 0.5, 0.5], 0.5),
        ([0, 1, 0, 1], [0.1, 0.4, 0.35, 0.8], 1.0),
        ([0, 1, 0, 1], [0.1, 0.3, 0.5, 0.8], 0.75),
    ],
)
def test_compute_auroc_exact_and_ties(
    labels: list[int], scores: list[float], expected: float
) -> None:
    assert compute_auroc(labels, scores) == pytest.approx(expected, abs=1e-9)


def test_compute_auroc_rejects_degenerate_inputs() -> None:
    with pytest.raises(ValueError, match="non-empty"):
        compute_auroc([], [])
    with pytest.raises(ValueError, match="at least one positive"):
        compute_auroc([1, 1], [0.2, 0.8])
    with pytest.raises(ValueError, match="binary 0/1"):
        compute_auroc([0, 2], [0.1, 0.9])


def test_random_unit_direction_deterministic_and_unit_norm() -> None:
    d1 = random_unit_direction(16, seed=123)
    d2 = random_unit_direction(16, seed=123)
    d3 = random_unit_direction(16, seed=456)
    assert d1 == d2
    assert d1 != d3
    assert math.sqrt(sum(x * x for x in d1)) == pytest.approx(1.0, abs=1e-6)


def test_cosine_matrix_geometry() -> None:
    mat = compute_cosine_matrix(
        {
            "idiom": [1.0, 0.0, 0.0],
            "dialogue": [0.0, 2.0, 0.0],
            "syntax": [1.0, 1.0, 0.0],
        }
    )
    assert mat["idiom"]["idiom"] == pytest.approx(1.0, abs=1e-6)
    assert mat["idiom"]["dialogue"] == pytest.approx(0.0, abs=1e-6)
    assert mat["idiom"]["syntax"] == pytest.approx(math.sqrt(0.5), abs=1e-5)


def test_fit_caa_and_linear_probe_recover_direction_and_roundtrip_json() -> None:
    good = [[3.0 + 0.1 * i, 0.05 * i, -0.02 * i, 0.0] for i in range(12)]
    bad = [[-3.0 + 0.1 * i, -0.05 * i, 0.02 * i, 0.0] for i in range(12)]
    eval_good = [[2.5, 0.1, 0.0, 0.0], [3.2, -0.2, 0.1, 0.0]]
    eval_bad = [[-2.5, -0.1, 0.0, 0.0], [-3.1, 0.2, -0.1, 0.0]]

    caa_art, caa_met = fit_caa_direction(
        good,
        bad,
        model_id="google/gemma-4-E4B-it",
        layer_index=12,
        label="overall",
        eval_good=eval_good,
        eval_bad=eval_bad,
        metadata={"split": "unit"},
    )
    assert caa_art.direction[0] > 0.98
    assert caa_met.train_auroc == 1.0
    assert caa_met.eval_auroc == 1.0
    assert caa_met.eval_accuracy == 1.0

    # JSON round-trip preserves exact verified artifact.
    dumped = dump_direction_json(caa_art)
    reloaded = load_direction_json(dumped)
    assert reloaded == caa_art

    probe_art, probe_met = fit_linear_probe(
        good,
        bad,
        model_id="google/gemma-4-E4B-it",
        layer_index=12,
        label="overall",
        eval_good=eval_good,
        eval_bad=eval_bad,
    )
    assert probe_art.direction[0] > 0.95
    assert probe_met.eval_auroc == 1.0
    assert probe_met.eval_accuracy == 1.0


def test_orthogonalize_direction_gram_schmidt_invariants() -> None:
    from webnovel_tl.interp import orthogonalize_direction

    dial = DirectionArtifact(
        model_id="google/gemma-4-E4B-it",
        layer_index=26,
        hidden_size=4,
        method="caa",
        label="dialogue_honorific",
        direction=(1.0, 0.0, 0.0, 0.0),
        mean_residual_norm=100.0,
    )
    # Correlated direction with cosine -0.6 against dial
    idiom = DirectionArtifact(
        model_id="google/gemma-4-E4B-it",
        layer_index=26,
        hidden_size=4,
        method="caa",
        label="idiom_calque",
        direction=(-0.6, 0.8, 0.0, 0.0),
        mean_residual_norm=100.0,
    )
    perp = orthogonalize_direction(idiom, dial)
    dot_after = sum(a * b for a, b in zip(perp.direction, dial.direction))
    assert abs(dot_after) < 1e-12
    assert perp.direction[1] == pytest.approx(1.0, abs=1e-9)
    assert perp.label == "idiom_calque_perp_dialogue_honorific"
    assert dict(perp.metadata)["orthogonalized_against"] == "dialogue_honorific"
    # Parallel vector must fail cleanly rather than returning NaN
    with pytest.raises(ValueError, match="near-zero"):
        orthogonalize_direction(dial, dial)


def test_direction_and_xray_ir_verifiers_catch_corruption() -> None:
    non_unit = DirectionArtifact(
        model_id="m",
        layer_index=0,
        hidden_size=2,
        method="caa",
        label="x",
        direction=(2.0, 0.0),
        mean_residual_norm=1.0,
    )
    with pytest.raises(InterpVerificationError, match="unit-normalized"):
        assert_valid_direction_artifact(non_unit)

    bad_xray = XRayDocument(
        doc_id="d1",
        model_id="m",
        layer_index=0,
        direction_label="x",
        text="hello",
        tokens=(
            XRayToken(
                index=0,
                token_id=1,
                text="hello",
                char_start=0,
                char_end=99,
                raw_score=0.1,
                z_score=0.1,
                stiffness=-0.1,
            ),
        ),
        mean_stiffness=-0.1,
        max_stiffness=-0.1,
        p90_stiffness=-0.1,
    )
    with pytest.raises(InterpVerificationError, match="invalid char span"):
        assert_valid_xray_document(bad_xray)


# ---------------------------------------------------------------------------
# PyTorch Layer Resolution, Capture, Causal Steering, & X-Ray Tests
# ---------------------------------------------------------------------------


def test_resolve_text_layers_across_qwen_gemma4_and_peft() -> None:
    qwen = _ToyQwenModel(num_layers=4)
    q_layers, q_path = resolve_text_layers_with_path(qwen)
    assert len(q_layers) == 4
    assert q_path == "model.layers"

    gemma4 = _ToyGemma4MultimodalModel(num_layers=3)
    g_layers, g_path = resolve_text_layers_with_path(gemma4)
    assert len(g_layers) == 3
    assert g_path == "model.language_model.layers"
    assert "vision" not in g_path and "audio" not in g_path

    peft_gemma4 = _ToyPeftWrapper(gemma4)
    p_layers, p_path = resolve_text_layers_with_path(peft_gemma4)
    assert p_layers is g_layers
    assert p_path == "model.language_model.layers"
    assert resolve_text_layers(peft_gemma4) is g_layers


def test_residual_capture_pooling_and_hook_cleanup_on_exception() -> None:
    model = _ToyQwenModel(hidden_size=8, num_layers=3, return_tuple=True)
    input_ids = torch.tensor([[1, 2, 3, 0], [4, 5, 0, 0]], dtype=torch.long)
    mask = torch.tensor([[1, 1, 1, 0], [1, 1, 0, 0]], dtype=torch.long)

    full_acts = extract_residual_activations(model, input_ids, attention_mask=mask, pooling="none")
    mean_acts = extract_residual_activations(model, input_ids, attention_mask=mask, pooling="mean")
    last_acts = extract_residual_activations(model, input_ids, attention_mask=mask, pooling="last")

    assert set(full_acts.keys()) == {0, 1, 2}
    assert full_acts[1].shape == (2, 4, 8)
    assert mean_acts[1].shape == (2, 8)
    assert last_acts[1].shape == (2, 8)
    # Row 1 has length 2 -> last valid token is index 1.
    assert torch.allclose(last_acts[1][1], full_acts[1][1, 1])
    assert torch.allclose(mean_acts[1][1], full_acts[1][1, :2].mean(dim=0))

    # Hooks must be removed even when an exception occurs inside the context.
    with pytest.raises(RuntimeError, match="boom"):
        with ResidualActivationCapture(model):
            assert len(model.model.layers[0]._forward_hooks) == 1
            raise RuntimeError("boom")
    assert all(len(layer._forward_hooks) == 0 for layer in model.model.layers)


def test_steering_context_additive_positive_negative_and_directional_ablation() -> None:
    torch.manual_seed(0)
    model = _ToyGemma4MultimodalModel(hidden_size=4, num_layers=2)
    # Set deterministic embeddings: token 1 has negative v_hat projection (-2.0 = stiff MTL),
    # token 2 has positive v_hat projection (+3.0 = natural prose).
    with torch.no_grad():
        model.model.language_model.embed_tokens.weight.zero_()
        model.model.language_model.embed_tokens.weight[1] = torch.tensor([-2.0, 1.0, 0.0, 0.0])
        model.model.language_model.embed_tokens.weight[2] = torch.tensor([3.0, 1.0, 0.0, 0.0])

    input_ids = torch.tensor([[1, 2]], dtype=torch.long)
    v_hat = (1.0, 0.0, 0.0, 0.0)

    base = extract_residual_activations(model, input_ids, layer_indices=[1])[1]
    assert torch.allclose(base[0, 0], torch.tensor([-2.0, 1.0, 0.0, 0.0]))
    assert torch.allclose(base[0, 1], torch.tensor([3.0, 1.0, 0.0, 0.0]))

    # Additive positive steering (+0.5 * scale=2.0 -> +1.0 along dim 0 for all tokens).
    with SteeringContext(
        model, layer_indices=[0], direction=v_hat, alpha=0.5, scale=2.0, mode=SteeringMode.ADD
    ):
        pos = extract_residual_activations(model, input_ids, layer_indices=[1])[1]
    assert torch.allclose(pos[0, 0], torch.tensor([-1.0, 1.0, 0.0, 0.0]))
    assert torch.allclose(pos[0, 1], torch.tensor([4.0, 1.0, 0.0, 0.0]))

    # Negative steering control degrades both tokens along -v_hat.
    with SteeringContext(
        model, layer_indices=[0], direction=v_hat, alpha=-0.5, scale=2.0, mode=SteeringMode.ADD
    ):
        neg = extract_residual_activations(model, input_ids, layer_indices=[1])[1]
    assert torch.allclose(neg[0, 0], torch.tensor([-3.0, 1.0, 0.0, 0.0]))
    assert torch.allclose(neg[0, 1], torch.tensor([2.0, 1.0, 0.0, 0.0]))

    # Directional ablation (alpha=1.0) erases token 1's negative component (-2 -> 0)
    # while leaving token 2 (+3, already on natural-prose side) completely untouched!
    with SteeringContext(
        model, layer_indices=[0], direction=v_hat, alpha=1.0, mode=SteeringMode.ABLATE
    ):
        abl = extract_residual_activations(model, input_ids, layer_indices=[1])[1]
    assert torch.allclose(abl[0, 0], torch.tensor([0.0, 1.0, 0.0, 0.0]), atol=1e-5)
    assert torch.allclose(abl[0, 1], torch.tensor([3.0, 1.0, 0.0, 0.0]), atol=1e-5)

    # Generation scope on prefill (seq_len=2) only modifies the last token, not earlier prompt tokens.
    with SteeringContext(
        model,
        layer_indices=[0],
        direction=v_hat,
        alpha=1.0,
        scale=1.0,
        mode=SteeringMode.ADD,
        apply_to="generation",
    ):
        gen_prefill = extract_residual_activations(model, input_ids, layer_indices=[1])[1]
    assert torch.allclose(gen_prefill[0, 0], base[0, 0])
    assert torch.allclose(gen_prefill[0, 1], torch.tensor([4.0, 1.0, 0.0, 0.0]))

    # Negative alpha is rejected for ABLATE mode.
    with pytest.raises(ValueError, match="alpha >= 0.0"):
        SteeringContext(model, layer_indices=[0], direction=v_hat, alpha=-0.5, mode="ablate")


def test_score_token_xray_and_verify_model_hooks() -> None:
    torch.manual_seed(7)
    model = _ToyGemma4MultimodalModel(hidden_size=8, num_layers=3)
    tokenizer = _ToyWhitespaceTokenizer()

    report = verify_model_hooks(
        model,
        tokenizer,
        model_id="toy/gemma-4",
        prompt="Senior Sister stepped forward.",
        alpha=0.25,
    )
    assert report.layers_path == "model.language_model.layers"
    assert report.num_layers == 3
    assert report.hidden_size == 8
    assert report.hooks_cleaned_up is True
    assert report.steering_delta_l2 > 0.0
    assert len(report.layer_norms) == 3

    direction = DirectionArtifact(
        model_id="toy/gemma-4",
        layer_index=1,
        hidden_size=8,
        method="caa",
        label="overall",
        direction=random_unit_direction(8, seed=9),
        mean_residual_norm=1.0,
        score_mean=0.0,
        score_std=1.0,
    )
    xray = score_token_xray(
        model,
        tokenizer,
        "Senior Sister stepped forward.",
        direction,
        doc_id="sample_1",
    )
    assert len(xray.tokens) == 4
    assert [t.text for t in xray.tokens] == ["Senior", "Sister", "stepped", "forward."]
    # Round-trip JSON verification.
    reloaded = load_xray_json(dump_xray_json(xray))
    assert reloaded == xray

    # Direct builder check as well.
    built = build_xray_document(
        doc_id="direct_1",
        text="abc def",
        token_ids=[1, 2],
        token_texts=["abc", "def"],
        char_spans=[(0, 3), (4, 7)],
        token_hidden_states=[[1.0] * 8, [-1.0] * 8],
        direction=direction,
    )
    assert built.tokens[0].stiffness == pytest.approx(-built.tokens[1].stiffness, abs=1e-5)
