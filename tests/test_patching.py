"""Hermetic CPU unit tests for Phase B0.5 aligned causal activation patching & controls."""

from __future__ import annotations

import pytest
import torch
import torch.nn as nn

from webnovel_tl.patching import (
    AlignedPatchContext,
    PatchingVerificationError,
    capture_aligned_suffix_activations,
    dump_patching_report_json,
    load_patching_report_json,
    make_matched_norm_random_donor,
    run_causal_activation_patching,
)


class _WordTokenizer:
    def __init__(self, vocab: list[str]) -> None:
        self.vocab = list(vocab)
        self.tok2id = {w: i for i, w in enumerate(self.vocab)}
        self.pad_token_id = 0
        self.eos_token_id = 1

    def __call__(self, text: str, add_special_tokens: bool = True) -> dict[str, list[int]]:
        ids = [self.tok2id.get(tok, 2) for tok in text.strip().split()]
        if add_special_tokens:
            ids = [0] + ids
        return {"input_ids": ids}

    def decode(self, ids: list[int], skip_special_tokens: bool = False) -> str:
        return " ".join(self.vocab[i] for i in ids if not (skip_special_tokens and i in (0, 1)))


class _PatchableAttnMlpBlock(nn.Module):
    """Toy decoder block with explicit Gemma-style ``post_attention_layernorm`` and ``post_feedforward_layernorm``."""

    def __init__(self, layer_idx: int, d: int = 8) -> None:
        super().__init__()
        self.layer_idx = layer_idx
        self.post_attention_layernorm = nn.Identity()
        self.post_feedforward_layernorm = nn.Identity()
        self.dummy = nn.Parameter(torch.zeros(1))

    def forward(self, h: torch.Tensor) -> tuple[torch.Tensor]:
        attn_delta = torch.zeros_like(h)
        mlp_delta = torch.zeros_like(h)
        # Layer 1 attention copies semantic signal from HINT/WRONG_HINT tokens to every suffix position!
        if self.layer_idx == 1:
            has_hint = (h[:, :, 2].sum(dim=1, keepdim=True) > 0.5).float()
            has_wrong = (h[:, :, 3].sum(dim=1, keepdim=True) > 0.5).float()
            attn_delta[:, :, 0] = 5.0 * has_hint - 4.0 * has_wrong
            attn_delta[:, :, 1] = 2.0 * (1.0 - has_hint) + 3.0 * has_wrong
        h_mid = h + self.post_attention_layernorm(attn_delta)
        h_out = h_mid + self.post_feedforward_layernorm(mlp_delta)
        return (h_out,)


class _PatchableToyLM(nn.Module):
    def __init__(self, vocab_size: int, blind_id: int, foot_id: int, hint_id: int, wrong_hint_id: int) -> None:
        super().__init__()
        self.d = 8
        self.embed = nn.Embedding(vocab_size, self.d)
        with torch.no_grad():
            self.embed.weight.zero_()
            self.embed.weight[hint_id, 2] = 1.0
            self.embed.weight[wrong_hint_id, 3] = 1.0
        self.model = nn.Module()
        self.model.layers = nn.ModuleList([_PatchableAttnMlpBlock(i, self.d) for i in range(4)])
        self.lm_head = nn.Linear(self.d, vocab_size, bias=False)
        with torch.no_grad():
            self.lm_head.weight.zero_()
            self.lm_head.weight[blind_id, 0] = 2.0
            self.lm_head.weight[foot_id, 1] = 2.0

    def forward(self, input_ids: torch.Tensor, attention_mask: torch.Tensor | None = None, use_cache: bool = False):
        h = self.embed(input_ids)
        for layer in self.model.layers:
            h = layer(h)[0]

        class _Out:
            pass

        out = _Out()
        out.logits = self.lm_head(h)
        return out

    def generate(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor | None = None,
        max_new_tokens: int = 2,
        do_sample: bool = False,
        pad_token_id: int = 0,
    ) -> torch.Tensor:
        cur = input_ids
        for _ in range(max_new_tokens):
            logits = self.forward(cur).logits[:, -1, :]
            nxt = torch.argmax(logits, dim=-1, keepdim=True)
            cur = torch.cat([cur, nxt], dim=1)
        return cur


def test_aligned_causal_patching_different_prompt_lengths_and_controls() -> None:
    vocab = ["<pad>", "<eos>", "<unk>", "SRC", "EXTRA1", "EXTRA2", "HINT", "WRONG", "lower", "the", "blind", "foot"]
    tok = _WordTokenizer(vocab)
    model = _PatchableToyLM(
        len(vocab),
        blind_id=tok.tok2id["blind"],
        foot_id=tok.tok2id["foot"],
        hint_id=tok.tok2id["HINT"],
        wrong_hint_id=tok.tok2id["WRONG"],
    )

    # Donor prompt is intentionally 3 tokens LONGER than baseline prompt (testing aligned suffix patching!).
    rep = run_causal_activation_patching(
        model,
        tok,
        case_id="h446_c01",
        model_id="toy-lm",
        baseline_prompt="SRC",
        donor_prompt="HINT EXTRA1 EXTRA2 SRC",
        wrong_hint_prompt="WRONG EXTRA1 SRC",
        decision_prefix=" lower the",
        correct_continuations=(" blind",),
        wrong_continuations=(" foot",),
        donor_condition="oracle_hint",
        components=("residual", "attn", "mlp"),
        patch_positions=1,
        control_top_k=3,
        verify_generation=True,
        max_new_tokens=1,
        seed=42,
    )

    assert rep.baseline_margin < 0.0
    assert rep.donor_margin > 5.0
    # Layer 1 attention (or residual at L1..L3) must achieve exact ~100% recovery!
    assert rep.best_recovery_fraction is not None and rep.best_recovery_fraction >= 0.99
    l1_attn = next(r for r in rep.results if r.layer_index == 1 and r.component == "attn")
    l1_mlp = next(r for r in rep.results if r.layer_index == 1 and r.component == "mlp")
    assert l1_attn.margin_gain > 10.0
    assert abs(l1_mlp.margin_gain) < 1e-4  # MLP wrote nothing -> 0 recovery!

    # Controls on the best intervention must NOT match the real donor!
    best = next(r for r in rep.results if r.layer_index == rep.best_layer and r.component == rep.best_component)
    assert best.control_random_margin is not None
    assert best.control_wrong_hint_margin is not None
    assert best.patched_margin > best.control_random_margin + 3.0
    assert best.patched_margin > best.control_wrong_hint_margin + 8.0

    # Greedy generation verification should flip 'foot' -> 'blind'!
    assert rep.generation_check is not None
    assert rep.generation_check.baseline_text == "foot"
    assert rep.generation_check.donor_text == "blind"
    assert rep.generation_check.patched_text == "blind"
    assert rep.generation_check.wrong_hint_ctrl_text == "foot"

    # Zero leaked hooks across all layers and sub-modules!
    for layer in model.model.layers:
        assert len(layer._forward_hooks) == 0
        assert len(layer.post_attention_layernorm._forward_hooks) == 0
        assert len(layer.post_feedforward_layernorm._forward_hooks) == 0

    reloaded = load_patching_report_json(dump_patching_report_json(rep))
    assert reloaded.to_dict() == rep.to_dict()

    with pytest.raises(PatchingVerificationError):
        load_patching_report_json('{"type":"wrong"}')


def test_matched_norm_random_donor_and_hook_cleanup_on_exception() -> None:
    donor = torch.tensor([[[3.0, 4.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0]]])  # norm = 5.0
    rnd = make_matched_norm_random_donor(donor, seed=123)
    assert rnd.shape == donor.shape
    assert torch.allclose(rnd.norm(dim=-1), donor.norm(dim=-1), atol=1e-4)

    vocab = ["<pad>", "<eos>", "<unk>", "SRC", "HINT", "WRONG", "blind", "foot"]
    tok = _WordTokenizer(vocab)
    model = _PatchableToyLM(len(vocab), 6, 7, 4, 5)
    ids = torch.tensor([[0, 3]], dtype=torch.long)
    caps = capture_aligned_suffix_activations(model, ids, torch.ones_like(ids), suffix_len=1, layer_indices=[1])
    assert (1, "residual") in caps and caps[(1, "residual")].shape == (1, 1, 8)

    with pytest.raises(RuntimeError):
        with AlignedPatchContext(model, layer_index=1, component="residual", donor_suffix=caps[(1, "residual")]):
            raise RuntimeError("boom")
    assert len(model.model.layers[1]._forward_hooks) == 0
