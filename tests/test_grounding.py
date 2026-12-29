"""Hermetic CPU unit tests for Phase B0.5 Logit Lens, SentencePiece boundary guards & source/prefix grounding."""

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
    verify_continuation_tokenization_boundary,
)


class _SentencePieceToyTokenizer:
    """Realistic SentencePiece-style tokenizer (like Gemma) where leading spaces attach to words (`▁word`).

    Crucially reproduces the P0 dangling-space bug:
      - ``"lower the " + "blind"`` -> prompt ends with standalone ``" "`` token, while combined string
        merges ``" " + "blind"`` into ``"▁blind"`` so ``full_ids[:len(p_ids)] != p_ids``!
      - ``"lower the" + " blind"`` -> clean boundary ``[..., "▁the"] + ["▁blind"]`` with exact prefix match!
    """

    def __init__(self, words: list[str]) -> None:
        self.vocab = ["<pad>", "<eos>", "<unk>", " "]
        for w in words:
            self.vocab.append(w)
            self.vocab.append("▁" + w)
        self.tok2id = {t: i for i, t in enumerate(self.vocab)}
        self.pad_token_id = 0
        self.eos_token_id = 1

    def _tokenize(self, text: str) -> list[int]:
        ids: list[int] = []
        i = 0
        n = len(text)
        while i < n:
            if text[i] == " ":
                j = i + 1
                while j < n and text[j] != " ":
                    j += 1
                if j > i + 1:
                    piece = "▁" + text[i + 1 : j]
                    ids.append(self.tok2id.get(piece, 2))
                    i = j
                else:
                    ids.append(self.tok2id[" "])
                    i += 1
            else:
                j = i
                while j < n and text[j] != " ":
                    j += 1
                piece = text[i:j]
                ids.append(self.tok2id.get(piece, 2))
                i = j
        return ids

    def __call__(self, text: str, add_special_tokens: bool = True) -> dict[str, list[int]]:
        ids = self._tokenize(text)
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


class _LateOverwriteToyLM(nn.Module):
    """4-layer toy causal LM that encodes '▁blind' in Layer 1 and overwrites with '▁foot' in Layer 3."""

    def __init__(
        self,
        vocab_size: int,
        blind_id: int,
        foot_id: int,
        hint_id: int,
        clue_id: int,
        wrong_pref_id: int,
        corr_pref_id: int,
    ) -> None:
        super().__init__()
        self.d = 8
        self.embed = nn.Embedding(vocab_size, self.d)
        with torch.no_grad():
            self.embed.weight.zero_()
            self.embed.weight[hint_id, 2] = 1.0
            self.embed.weight[clue_id, 3] = 1.0
            self.embed.weight[wrong_pref_id, 4] = 1.0
            self.embed.weight[corr_pref_id, 5] = 1.0

        class _Layer(nn.Module):
            def __init__(self, layer_idx: int) -> None:
                super().__init__()
                self.layer_idx = layer_idx
                self.dummy = nn.Parameter(torch.zeros(1))

            def forward(self, h: torch.Tensor) -> tuple[torch.Tensor]:
                out = h.clone()
                has_hint = (h[:, :, 2].sum(dim=1, keepdim=True) > 0.5).float()
                has_clue = (h[:, :, 3].sum(dim=1, keepdim=True) > 0.5).float()
                has_wpref = (h[:, :, 4].sum(dim=1, keepdim=True) > 0.5).float()
                has_cpref = (h[:, :, 5].sum(dim=1, keepdim=True) > 0.5).float()
                if self.layer_idx == 1:
                    out[:, :, 0] = out[:, :, 0] + 2.5 * has_clue + 4.0 * has_hint + 3.0 * has_cpref
                elif self.layer_idx == 3:
                    out[:, :, 1] = out[:, :, 1] + 4.0 * (1.0 - 0.8 * has_hint) + 3.5 * has_wpref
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


def test_p0_sentencepiece_boundary_verifier_rejects_dangling_space() -> None:
    tok = _SentencePieceToyTokenizer(["SRC", "CLUE", "lower", "the", "blind", "foot"])
    # P0 bug reproduction: trailing space in prompt + space-less continuation MUST be rejected!
    with pytest.raises(GroundingVerificationError, match="dangling space"):
        verify_continuation_tokenization_boundary(tok, "SRC lower the ", "blind")

    # Canonical form: trailing space moved into continuation passes with exact token alignment!
    p_ids, c_ids = verify_continuation_tokenization_boundary(tok, "SRC lower the", " blind")
    assert c_ids == [tok.tok2id["▁blind"]]
    assert tok("SRC lower the blind")["input_ids"] == p_ids + c_ids


def test_logit_lens_detects_middle_peak_and_late_overwrite_with_roundtrip() -> None:
    tok = _SentencePieceToyTokenizer(["SRC", "CLUE", "HINT", "WPREF", "CPREF", "lower", "the", "blind", "foot", "bamboo"])
    model = _LateOverwriteToyLM(
        len(tok.vocab),
        blind_id=tok.tok2id["▁blind"],
        foot_id=tok.tok2id["▁foot"],
        hint_id=tok.tok2id["HINT"],
        clue_id=tok.tok2id["▁CLUE"],
        wrong_pref_id=tok.tok2id["▁WPREF"],
        corr_pref_id=tok.tok2id["▁CPREF"],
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
    assert trace.peak_correct_layer in (1, 2)
    assert trace.peak_margin > 2.0
    assert trace.final_margin < 0.0
    assert trace.late_layer_drop > 5.0
    for layer in model.model.layers:
        assert len(layer._forward_hooks) == 0

    reloaded = load_logit_lens_json(dump_logit_lens_json(trace))
    assert reloaded.to_dict() == trace.to_dict()


def test_source_vs_prefix_perturbation_and_multitoken_scoring() -> None:
    tok = _SentencePieceToyTokenizer(["SRC", "CLUE", "HINT", "WPREF", "CPREF", "lower", "the", "blind", "foot", "bamboo"])
    model = _LateOverwriteToyLM(
        len(tok.vocab),
        blind_id=tok.tok2id["▁blind"],
        foot_id=tok.tok2id["▁foot"],
        hint_id=tok.tok2id["HINT"],
        clue_id=tok.tok2id["▁CLUE"],
        wrong_pref_id=tok.tok2id["▁WPREF"],
        corr_pref_id=tok.tok2id["▁CPREF"],
    )

    lp_single = score_single_continuation_logprob(model, tok, "SRC CLUE lower the", " blind")
    lp_multi = score_single_continuation_logprob(model, tok, "SRC CLUE lower the", " bamboo blind")
    assert lp_single < 0.0 and lp_multi < 0.0

    m_orig, c_orig, w_orig = score_continuation_margin(
        model, tok, "SRC CLUE lower the", (" blind", " bamboo blind"), (" foot",), batch_continuations=True
    )
    m_seq, c_seq, w_seq = score_continuation_margin(
        model, tok, "SRC CLUE lower the", (" blind", " bamboo blind"), (" foot",), batch_continuations=False
    )
    assert abs(m_orig - m_seq) < 1e-5
    assert abs(c_orig - c_seq) < 1e-5
    assert abs(w_orig - w_seq) < 1e-5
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
        wrong_prefix_prompt="SRC CLUE WPREF lower the",
        corrected_prefix_prompt="SRC CLUE CPREF lower the",
    )
    assert res.source_sensitivity is not None and res.source_sensitivity > 1.0
    assert res.hint_gain is not None and res.hint_gain > 5.0
    assert res.prefix_override is not None and res.prefix_override > 4.0
    assert res.corrected_prefix_gain is not None and res.corrected_prefix_gain > 4.0
    reloaded = load_perturbation_json(dump_perturbation_json(res))
    assert reloaded.to_dict() == res.to_dict()
