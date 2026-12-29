"""Hermetic CPU unit tests for Phase B0.5 Logit Lens & source-vs-prefix grounding diagnostics."""

from __future__ import annotations

import pytest
import torch
import torch.nn as nn

from webnovel_tl.grounding import (
    GroundingVerificationError,
    compute_decision_logit_lens,
    dump_logit_lens_json,
    dump_perturbation_json,
    load_logit_lens_json,
    load_perturbation_json,
    measure_source_vs_prefix_grounding,
    score_continuation_margin,
    score_single_continuation_logprob,
)


class _WordTokenizer:
    """Deterministic whitespace+word tokenizer with exact decode for CPU unit tests."""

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
        out = []
        for i in ids:
            if skip_special_tokens and i in (0, 1):
                continue
            out.append(self.vocab[i] if 0 <= i < len(self.vocab) else "<unk>")
        return " ".join(out)


class _LateOverwriteToyLM(nn.Module):
    """4-layer toy causal LM that encodes 'blind' in Layer 1 and overwrites it with 'foot' in Layer 3.

    When the special token 'HINT' appears in the input, Layer 1 adds +4.0 along dim 0 ('blind'),
    and Layer 3 adds -3.0 along dim 0 only when 'HINT' is absent — simulating late-layer
    English fluency overwriting a middle-layer semantic representation!
    """

    def __init__(self, vocab_size: int, blind_id: int, foot_id: int, hint_id: int, clue_id: int) -> None:
        super().__init__()
        self.d = 8
        self.blind_id = blind_id
        self.foot_id = foot_id
        self.hint_id = hint_id
        self.clue_id = clue_id
        self.embed = nn.Embedding(vocab_size, self.d)
        with torch.no_grad():
            self.embed.weight.zero_()
            self.embed.weight[hint_id, 2] = 1.0
            self.embed.weight[clue_id, 3] = 1.0

        class _Layer(nn.Module):
            def __init__(self, layer_idx: int) -> None:
                super().__init__()
                self.layer_idx = layer_idx
                self.dummy = nn.Parameter(torch.zeros(1))

            def forward(self, h: torch.Tensor) -> tuple[torch.Tensor]:
                out = h.clone()
                has_hint = (h[:, :, 2].sum(dim=1, keepdim=True) > 0.5).float()
                has_clue = (h[:, :, 3].sum(dim=1, keepdim=True) > 0.5).float()
                if self.layer_idx == 1:
                    # Middle layer detects clue/hint -> writes strong 'blind' (dim 0)
                    out[:, :, 0] = out[:, :, 0] + 2.5 * has_clue + 4.0 * has_hint
                elif self.layer_idx == 3:
                    # Late layer fluency prior writes strong 'foot' (dim 1) unless hint dominates
                    out[:, :, 1] = out[:, :, 1] + 4.0 * (1.0 - 0.8 * has_hint)
                return (out,)

        self.model = nn.Module()
        self.model.layers = nn.ModuleList([_Layer(i) for i in range(4)])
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


def test_logit_lens_detects_middle_peak_and_late_overwrite_with_roundtrip() -> None:
    vocab = ["<pad>", "<eos>", "<unk>", "SRC", "CLUE", "HINT", "lower", "the", "blind", "foot", "bamboo"]
    tok = _WordTokenizer(vocab)
    model = _LateOverwriteToyLM(
        len(vocab),
        blind_id=tok.tok2id["blind"],
        foot_id=tok.tok2id["foot"],
        hint_id=tok.tok2id["HINT"],
        clue_id=tok.tok2id["CLUE"],
    )

    trace = compute_decision_logit_lens(
        model,
        tok,
        case_id="h446_c01",
        model_id="toy-lm",
        condition="original",
        prompt_text="SRC CLUE",
        decision_prefix=" lower the",
        correct_continuations=(" blind",),
        wrong_continuations=(" foot",),
    )
    # Layer 1 encoded 'blind' (+5.0 margin), then Layer 3 overwrote with 'foot' (-3.0 final margin)!
    assert trace.peak_correct_layer in (1, 2)
    assert trace.peak_margin > 2.0
    assert trace.final_margin < 0.0
    assert trace.late_layer_drop > 5.0
    for layer in model.model.layers:
        assert len(layer._forward_hooks) == 0

    reloaded = load_logit_lens_json(dump_logit_lens_json(trace))
    assert reloaded.to_dict() == trace.to_dict()

    with pytest.raises(GroundingVerificationError):
        load_logit_lens_json('{"type":"bad"}')


def test_source_vs_prefix_perturbation_and_multitoken_scoring() -> None:
    vocab = ["<pad>", "<eos>", "<unk>", "SRC", "CLUE", "HINT", "lower", "the", "blind", "foot", "bamboo"]
    tok = _WordTokenizer(vocab)
    model = _LateOverwriteToyLM(
        len(vocab),
        blind_id=tok.tok2id["blind"],
        foot_id=tok.tok2id["foot"],
        hint_id=tok.tok2id["HINT"],
        clue_id=tok.tok2id["CLUE"],
    )

    lp_single = score_single_continuation_logprob(model, tok, "SRC CLUE lower the", " blind")
    lp_multi = score_single_continuation_logprob(model, tok, "SRC CLUE lower the", " bamboo blind")
    assert lp_single < 0.0 and lp_multi < 0.0

    m_orig, _, _ = score_continuation_margin(model, tok, "SRC CLUE lower the", (" blind",), (" foot",))
    m_hint, _, _ = score_continuation_margin(model, tok, "HINT SRC CLUE lower the", (" blind",), (" foot",))
    assert m_hint > m_orig + 5.0

    res = measure_source_vs_prefix_grounding(
        model,
        tok,
        case_id="h446_c01",
        model_id="toy-lm",
        condition_prompts={
            "original": "SRC CLUE",
            "clue_removed": "SRC",
            "oracle_hint": "HINT SRC CLUE",
            "clue_frontloaded": "CLUE SRC CLUE",
        },
        decision_prefix=" lower the",
        correct_continuations=(" blind",),
        wrong_continuations=(" foot",),
    )
    assert res.source_sensitivity is not None and res.source_sensitivity > 1.0
    assert res.hint_gain is not None and res.hint_gain > 5.0
    reloaded = load_perturbation_json(dump_perturbation_json(res))
    assert reloaded.to_dict() == res.to_dict()
