"""Hermetic CPU unit tests for Phase B0.5 aligned causal activation patching, eligibility guards & controls."""

from __future__ import annotations

import pytest
import torch
import torch.nn as nn

from webnovel_tl.patching import (
    AlignedPatchContext,
    PatchingVerificationError,
    capture_aligned_suffix_activations,
    classify_donor_eligibility,
    dump_patching_report_json,
    load_patching_report_json,
    make_matched_norm_random_donor,
    run_causal_activation_patching,
)


class _SentencePieceToyTokenizer:
    def __init__(self, words: list[str]) -> None:
        self.vocab = ["<pad>", "<eos>", "<unk>", " "]
        for w in words:
            self.vocab.append(w)
            self.vocab.append("▁" + w)
        self.tok2id = {t: i for i, t in enumerate(self.vocab)}
        self.pad_token_id = 0
        self.eos_token_id = 1

    def __call__(self, text: str, add_special_tokens: bool = True) -> dict[str, list[int]]:
        ids: list[int] = []
        i, n = 0, len(text)
        while i < n:
            if text[i] == " ":
                j = i + 1
                while j < n and text[j] != " ":
                    j += 1
                if j > i + 1:
                    ids.append(self.tok2id.get("▁" + text[i + 1 : j], 2))
                    i = j
                else:
                    ids.append(self.tok2id[" "])
                    i += 1
            else:
                j = i
                while j < n and text[j] != " ":
                    j += 1
                ids.append(self.tok2id.get(text[i:j], 2))
                i = j
        if add_special_tokens:
            ids = [0] + ids
        return {"input_ids": ids}

    def decode(self, ids: list[int], skip_special_tokens: bool = False) -> str:
        out = []
        for i in ids:
            if skip_special_tokens and i in (0, 1):
                continue
            tok = self.vocab[i] if 0 <= i < len(self.vocab) else "<unk>"
            out.append(tok.replace("▁", " "))
        return "".join(out)


class _PatchableAttnMlpBlock(nn.Module):
    def __init__(self, layer_idx: int, d: int = 8) -> None:
        super().__init__()
        self.layer_idx = layer_idx
        self.post_attention_layernorm = nn.Identity()
        self.post_feedforward_layernorm = nn.Identity()
        self.dummy = nn.Parameter(torch.zeros(1))

    def forward(self, h: torch.Tensor) -> tuple[torch.Tensor]:
        attn_delta = torch.zeros_like(h)
        mlp_delta = torch.zeros_like(h)
        if self.layer_idx == 1:
            has_hint = (h[:, :, 2].sum(dim=1, keepdim=True) > 0.5).float()
            has_wrong = (h[:, :, 3].sum(dim=1, keepdim=True) > 0.5).float()
            has_unrel = (h[:, :, 4].sum(dim=1, keepdim=True) > 0.5).float()
            attn_delta[:, :, 0] = 5.0 * has_hint - 4.0 * has_wrong + 0.2 * has_unrel
            attn_delta[:, :, 1] = 2.0 * (1.0 - has_hint) + 3.0 * has_wrong
        h_mid = h + self.post_attention_layernorm(attn_delta)
        h_out = h_mid + self.post_feedforward_layernorm(mlp_delta)
        return (h_out,)


class _PatchableToyLM(nn.Module):
    def __init__(
        self, vocab_size: int, blind_id: int, foot_id: int, hint_id: int, wrong_hint_id: int, unrelated_id: int
    ) -> None:
        super().__init__()
        self.d = 8
        self.embed = nn.Embedding(vocab_size, self.d)
        with torch.no_grad():
            self.embed.weight.zero_()
            self.embed.weight[hint_id, 2] = 1.0
            self.embed.weight[wrong_hint_id, 3] = 1.0
            self.embed.weight[unrelated_id, 4] = 1.0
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


def test_p0_donor_eligibility_classifier_and_ineligible_donor_guards() -> None:
    assert classify_donor_eligibility(-2.0, +3.0, min_donor_gain=0.5) == (True, "eligible")
    assert classify_donor_eligibility(+1.0, +4.0, min_donor_gain=0.5) == (False, "baseline_not_failing")
    assert classify_donor_eligibility(-2.0, -4.0, min_donor_gain=0.5) == (False, "donor_not_succeeding")
    assert classify_donor_eligibility(-0.1, +0.2, min_donor_gain=0.5) == (False, "insufficient_margin_gain")

    tok = _SentencePieceToyTokenizer(["SRC", "HINT", "WRONG", "UNREL", "lower", "the", "blind", "foot"])
    model = _PatchableToyLM(
        len(tok.vocab),
        blind_id=tok.tok2id["▁blind"],
        foot_id=tok.tok2id["▁foot"],
        hint_id=tok.tok2id["HINT"],
        wrong_hint_id=tok.tok2id["WRONG"],
        unrelated_id=tok.tok2id["UNREL"],
    )

    # Failing donor (-4 vs baseline -2): MUST set donor_eligible=False and recovery_fraction=None everywhere!
    rep_bad = run_causal_activation_patching(
        model,
        tok,
        case_id="h446_c01",
        model_id="toy-lm",
        baseline_prompt="SRC",
        donor_prompt="WRONG SRC",
        decision_prefix=" lower the",
        correct_continuations=(" blind",),
        wrong_continuations=(" foot",),
        donor_condition="bad_donor",
        components=("residual",),
    )
    assert not rep_bad.donor_eligible
    assert rep_bad.donor_status == "donor_not_succeeding"
    assert rep_bad.best_recovery_fraction is None
    assert rep_bad.best_non_final_recovery_fraction is None
    assert all(r.recovery_fraction is None for r in rep_bad.results)

    # Passing baseline (control case): MUST set donor_status='baseline_not_failing' and recovery_fraction=None!
    rep_ctrl = run_causal_activation_patching(
        model,
        tok,
        case_id="h446_c24",
        model_id="toy-lm",
        baseline_prompt="HINT SRC",
        donor_prompt="HINT SRC",
        decision_prefix=" lower the",
        correct_continuations=(" blind",),
        wrong_continuations=(" foot",),
        donor_condition="control_check",
        components=("residual",),
    )
    assert not rep_ctrl.donor_eligible
    assert rep_ctrl.donor_status == "baseline_not_failing"
    assert rep_ctrl.best_recovery_fraction is None


def test_aligned_patching_with_identity_multiseed_unrelated_reverse_and_nonfinal_separation() -> None:
    tok = _SentencePieceToyTokenizer(
        ["SRC", "EXTRA1", "EXTRA2", "HINT", "WRONG", "UNREL", "lower", "the", "blind", "foot"]
    )
    model = _PatchableToyLM(
        len(tok.vocab),
        blind_id=tok.tok2id["▁blind"],
        foot_id=tok.tok2id["▁foot"],
        hint_id=tok.tok2id["HINT"],
        wrong_hint_id=tok.tok2id["WRONG"],
        unrelated_id=tok.tok2id["UNREL"],
    )

    rep = run_causal_activation_patching(
        model,
        tok,
        case_id="h446_c01",
        model_id="toy-lm",
        baseline_prompt="SRC",
        donor_prompt="HINT EXTRA1 EXTRA2 SRC",
        wrong_hint_prompt="WRONG EXTRA1 SRC",
        unrelated_donor_prompt="UNREL EXTRA1 SRC",
        decision_prefix=" lower the",
        correct_continuations=(" blind",),
        wrong_continuations=(" foot",),
        donor_condition="oracle_hint",
        components=("residual", "attn", "mlp"),
        patch_positions=1,
        control_top_k=3,
        random_control_seeds=(11, 22, 33),
        run_reverse_patching=True,
        verify_generation=True,
        max_new_tokens=1,
        seed=42,
    )

    assert rep.donor_eligible and rep.donor_status == "eligible"
    assert rep.identity_patch_max_abs_err < 1e-5
    assert rep.best_recovery_fraction is not None and rep.best_recovery_fraction >= 0.99
    # Non-final selection MUST never be final-layer residual (L3 residual)!
    assert rep.best_non_final_layer is not None
    assert not (rep.best_non_final_layer == 3 and rep.best_non_final_component == "residual")
    assert rep.best_non_final_recovery_fraction is not None and rep.best_non_final_recovery_fraction >= 0.99

    l1_attn = next(r for r in rep.results if r.layer_index == 1 and r.component == "attn")
    l1_mlp = next(r for r in rep.results if r.layer_index == 1 and r.component == "mlp")
    assert l1_attn.margin_gain > 10.0
    assert abs(l1_mlp.margin_gain) < 1e-4

    # Check ALL P1 controls on the winning non-final intervention:
    nf = next(
        r for r in rep.results
        if r.layer_index == rep.best_non_final_layer and r.component == rep.best_non_final_component
    )
    assert nf.control_random_mean_margin is not None and nf.control_random_max_margin is not None
    assert nf.control_random_max_margin >= nf.control_random_mean_margin - 1e-6
    assert nf.control_wrong_hint_margin is not None
    assert nf.control_unrelated_donor_margin is not None
    assert nf.patched_margin > nf.control_random_max_margin + 2.0
    assert nf.patched_margin > nf.control_wrong_hint_margin + 8.0
    assert nf.patched_margin > nf.control_unrelated_donor_margin + 8.0
    # Reverse patching (Run A -> Run B) must damage the successful donor!
    assert nf.reverse_patch_margin is not None and nf.reverse_patch_margin < 0.0
    assert nf.reverse_damage_fraction is not None and nf.reverse_damage_fraction >= 0.99

    # Greedy generation verification on the non-final layer!
    assert rep.generation_check is not None
    assert rep.generation_check.layer_index == rep.best_non_final_layer
    assert rep.generation_check.baseline_text == " foot"
    assert rep.generation_check.donor_text == " blind"
    assert rep.generation_check.patched_text == " blind"
    assert rep.generation_check.wrong_hint_ctrl_text == " foot"
    assert rep.generation_check.unrelated_donor_ctrl_text == " foot"

    for layer in model.model.layers:
        assert len(layer._forward_hooks) == 0
        assert len(layer.post_attention_layernorm._forward_hooks) == 0
        assert len(layer.post_feedforward_layernorm._forward_hooks) == 0

    reloaded = load_patching_report_json(dump_patching_report_json(rep))
    assert reloaded.to_dict() == rep.to_dict()

    with pytest.raises(PatchingVerificationError):
        load_patching_report_json('{"type":"wrong"}')


def test_matched_norm_random_donor_and_hook_cleanup_on_exception() -> None:
    donor = torch.tensor([[[3.0, 4.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0]]])
    rnd = make_matched_norm_random_donor(donor, seed=123)
    assert rnd.shape == donor.shape
    assert torch.allclose(rnd.norm(dim=-1), donor.norm(dim=-1), atol=1e-4)

    tok = _SentencePieceToyTokenizer(["SRC", "HINT", "WRONG", "UNREL", "blind", "foot"])
    model = _PatchableToyLM(len(tok.vocab), tok.tok2id["▁blind"], tok.tok2id["▁foot"], tok.tok2id["HINT"], tok.tok2id["WRONG"], tok.tok2id["UNREL"])
    ids = torch.tensor([[0, tok.tok2id["SRC"]]], dtype=torch.long)
    caps = capture_aligned_suffix_activations(model, ids, torch.ones_like(ids), suffix_len=1, layer_indices=[1])
    assert (1, "residual") in caps and caps[(1, "residual")].shape == (1, 1, 8)

    with pytest.raises(RuntimeError):
        with AlignedPatchContext(model, layer_index=1, component="residual", donor_suffix=caps[(1, "residual")]):
            raise RuntimeError("boom")
    assert len(model.model.layers[1]._forward_hooks) == 0
