"""Phase B0.5 Grounding Diagnostics: 48-Layer Logit Lens & Source-vs-Prefix Perturbation Sensitivity.

Design contract:
- Zero top-level PyTorch imports (pure-stdlib verified JSON IRs at import time; lazy torch inside
  ``compute_decision_logit_lens``, ``score_continuation_margin``, and ``measure_source_vs_prefix_grounding``).
- Enforces **strict canonical SentencePiece/BPE tokenization boundaries** by default
  (``verify_continuation_tokenization_boundary``): rejects dangling trailing spaces in prompts
  paired with space-less continuations and rejects boundary token merges where
  ``tokenize(prompt + cont)[:len(p_ids)] != p_ids``.
- Uses fused ``F.cross_entropy`` instead of materializing full ``[T, V]`` fp32 ``log_softmax`` tensors
  (critical for Gemma-4's 262,144-token vocabulary on 16-24 GB GPUs).
- Supports multi-token continuations via exact sequence log-probability summation and handles
  Gemma-style ``final_logit_softcapping`` automatically.
"""

from __future__ import annotations

from dataclasses import dataclass
import json
import math
from typing import Any, Mapping, Sequence

from webnovel_tl.interp import ResidualActivationCapture, resolve_text_layers_with_path
from webnovel_tl.neurons import _infer_module_device_and_dtype, _resolve_lm_head_and_norm


class GroundingVerificationError(ValueError):
    """Raised when a Logit Lens trace, perturbation report, or tokenization boundary violates invariants."""

    def __init__(self, violations: Sequence[str]) -> None:
        self.violations = tuple(violations)
        summary = "; ".join(self.violations)
        super().__init__(
            f"Grounding IR verification failed ({len(self.violations)} violation(s)): {summary}"
        )


def _is_finite(val: Any) -> bool:
    return isinstance(val, (int, float)) and not isinstance(val, bool) and math.isfinite(float(val))


def _logsumexp(vals: Sequence[float]) -> float:
    if not vals:
        raise ValueError("Cannot compute logsumexp of empty sequence")
    m = max(vals)
    return m + math.log(sum(math.exp(v - m) for v in vals))


# ---------------------------------------------------------------------------
# Explicit Verified JSON IRs (Pure Stdlib)
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class LayerLogitPoint:
    """Single-layer Logit Lens readout at the exact semantic decision position."""

    layer_index: int
    depth_frac: float
    correct_logprob: float
    wrong_logprob: float
    logit_margin: float
    top_token: str
    top_token_prob: float

    def to_dict(self) -> dict[str, Any]:
        return {
            "layer_index": self.layer_index,
            "depth_frac": round(float(self.depth_frac), 4),
            "correct_logprob": round(float(self.correct_logprob), 6),
            "wrong_logprob": round(float(self.wrong_logprob), 6),
            "logit_margin": round(float(self.logit_margin), 6),
            "top_token": self.top_token,
            "top_token_prob": round(float(self.top_token_prob), 6),
        }


@dataclass(frozen=True)
class LogitLensTrace:
    """Full layer-by-layer Logit Lens trace tracking correct vs. wrong semantic continuations."""

    case_id: str
    model_id: str
    condition: str
    decision_prefix: str
    correct_token_str: str
    wrong_token_str: str
    layers: tuple[LayerLogitPoint, ...]
    peak_correct_layer: int
    peak_margin: float
    final_margin: float
    late_layer_drop: float
    metadata: tuple[tuple[str, str], ...] = ()

    def to_dict(self) -> dict[str, Any]:
        assert_valid_logit_lens_trace(self)
        return {
            "type": "logit_lens_trace",
            "case_id": self.case_id,
            "model_id": self.model_id,
            "condition": self.condition,
            "decision_prefix": self.decision_prefix,
            "correct_token_str": self.correct_token_str,
            "wrong_token_str": self.wrong_token_str,
            "layers": [pt.to_dict() for pt in self.layers],
            "peak_correct_layer": self.peak_correct_layer,
            "peak_margin": round(float(self.peak_margin), 6),
            "final_margin": round(float(self.final_margin), 6),
            "late_layer_drop": round(float(self.late_layer_drop), 6),
            "metadata": dict(sorted(self.metadata)),
        }


def verify_logit_lens_trace(trace: LogitLensTrace) -> list[str]:
    violations: list[str] = []
    if not trace.case_id.strip():
        violations.append("case_id must be non-empty")
    if not trace.model_id.strip():
        violations.append("model_id must be non-empty")
    if not trace.condition.strip():
        violations.append("condition must be non-empty")
    if not trace.layers:
        violations.append("layers must be non-empty")
    else:
        idxs = [pt.layer_index for pt in trace.layers]
        if idxs != sorted(set(idxs)):
            violations.append("layer indices must be strictly increasing and unique")
        for pt in trace.layers:
            if not (0.0 <= pt.depth_frac <= 1.0):
                violations.append(f"L{pt.layer_index} depth_frac out of [0,1]: {pt.depth_frac}")
            for fname, v in (
                ("correct_logprob", pt.correct_logprob),
                ("wrong_logprob", pt.wrong_logprob),
                ("logit_margin", pt.logit_margin),
                ("top_token_prob", pt.top_token_prob),
            ):
                if not _is_finite(v):
                    violations.append(f"L{pt.layer_index} {fname} non-finite: {v!r}")
            if _is_finite(pt.top_token_prob) and not (0.0 <= pt.top_token_prob <= 1.0 + 1e-5):
                violations.append(f"L{pt.layer_index} top_token_prob out of [0,1]: {pt.top_token_prob}")
        if trace.peak_correct_layer not in idxs:
            violations.append(f"peak_correct_layer {trace.peak_correct_layer} not in layers")
    for fname, v in (
        ("peak_margin", trace.peak_margin),
        ("final_margin", trace.final_margin),
        ("late_layer_drop", trace.late_layer_drop),
    ):
        if not _is_finite(v):
            violations.append(f"{fname} must be finite, got {v!r}")
    return violations


def assert_valid_logit_lens_trace(trace: LogitLensTrace) -> None:
    violations = verify_logit_lens_trace(trace)
    if violations:
        raise GroundingVerificationError(violations)


def dump_logit_lens_json(trace: LogitLensTrace) -> str:
    return json.dumps(trace.to_dict(), ensure_ascii=False, indent=2) + "\n"


def load_logit_lens_json(text: str) -> LogitLensTrace:
    raw = json.loads(text)
    if not isinstance(raw, dict) or raw.get("type") != "logit_lens_trace":
        raise GroundingVerificationError(["JSON root must have type='logit_lens_trace'"])
    layers = tuple(
        LayerLogitPoint(
            layer_index=int(p["layer_index"]),
            depth_frac=float(p["depth_frac"]),
            correct_logprob=float(p["correct_logprob"]),
            wrong_logprob=float(p["wrong_logprob"]),
            logit_margin=float(p["logit_margin"]),
            top_token=str(p["top_token"]),
            top_token_prob=float(p["top_token_prob"]),
        )
        for p in raw.get("layers", ())
    )
    meta_raw = raw.get("metadata", {})
    meta = tuple(sorted((str(k), str(v)) for k, v in meta_raw.items())) if isinstance(meta_raw, dict) else ()
    trace = LogitLensTrace(
        case_id=str(raw["case_id"]),
        model_id=str(raw["model_id"]),
        condition=str(raw["condition"]),
        decision_prefix=str(raw["decision_prefix"]),
        correct_token_str=str(raw["correct_token_str"]),
        wrong_token_str=str(raw["wrong_token_str"]),
        layers=layers,
        peak_correct_layer=int(raw["peak_correct_layer"]),
        peak_margin=float(raw["peak_margin"]),
        final_margin=float(raw["final_margin"]),
        late_layer_drop=float(raw["late_layer_drop"]),
        metadata=meta,
    )
    assert_valid_logit_lens_trace(trace)
    return trace


@dataclass(frozen=True)
class PerturbationProbeResult:
    """Source-dependence vs. English-prefix sensitivity across controlled perturbations."""

    case_id: str
    model_id: str
    decision_prefix: str
    correct_continuations: tuple[str, ...]
    wrong_continuations: tuple[str, ...]
    condition_margins: Mapping[str, float]
    condition_correct_logprobs: Mapping[str, float]
    condition_wrong_logprobs: Mapping[str, float]
    source_sensitivity: float | None = None
    frontload_gain: float | None = None
    contradiction_drop: float | None = None
    hint_gain: float | None = None
    prefix_override: float | None = None
    corrected_prefix_gain: float | None = None
    metadata: tuple[tuple[str, str], ...] = ()

    def to_dict(self) -> dict[str, Any]:
        assert_valid_perturbation_result(self)
        return {
            "type": "perturbation_probe_result",
            "case_id": self.case_id,
            "model_id": self.model_id,
            "decision_prefix": self.decision_prefix,
            "correct_continuations": list(self.correct_continuations),
            "wrong_continuations": list(self.wrong_continuations),
            "condition_margins": {str(k): round(float(v), 6) for k, v in sorted(self.condition_margins.items())},
            "condition_correct_logprobs": {
                str(k): round(float(v), 6) for k, v in sorted(self.condition_correct_logprobs.items())
            },
            "condition_wrong_logprobs": {
                str(k): round(float(v), 6) for k, v in sorted(self.condition_wrong_logprobs.items())
            },
            "source_sensitivity": round(float(self.source_sensitivity), 6) if self.source_sensitivity is not None else None,
            "frontload_gain": round(float(self.frontload_gain), 6) if self.frontload_gain is not None else None,
            "contradiction_drop": round(float(self.contradiction_drop), 6) if self.contradiction_drop is not None else None,
            "hint_gain": round(float(self.hint_gain), 6) if self.hint_gain is not None else None,
            "prefix_override": round(float(self.prefix_override), 6) if self.prefix_override is not None else None,
            "corrected_prefix_gain": (
                round(float(self.corrected_prefix_gain), 6) if self.corrected_prefix_gain is not None else None
            ),
            "metadata": dict(sorted(self.metadata)),
        }


def verify_perturbation_result(res: PerturbationProbeResult) -> list[str]:
    violations: list[str] = []
    if not res.case_id.strip():
        violations.append("case_id must be non-empty")
    if not res.model_id.strip():
        violations.append("model_id must be non-empty")
    if not res.correct_continuations or not res.wrong_continuations:
        violations.append("correct_continuations and wrong_continuations must be non-empty")
    if not res.condition_margins:
        violations.append("condition_margins must be non-empty")
    for name, mapping in (
        ("condition_margins", res.condition_margins),
        ("condition_correct_logprobs", res.condition_correct_logprobs),
        ("condition_wrong_logprobs", res.condition_wrong_logprobs),
    ):
        for k, v in mapping.items():
            if not _is_finite(v):
                violations.append(f"{name}[{k!r}] must be finite, got {v!r}")
    for fname in (
        "source_sensitivity",
        "frontload_gain",
        "contradiction_drop",
        "hint_gain",
        "prefix_override",
        "corrected_prefix_gain",
    ):
        v = getattr(res, fname)
        if v is not None and not _is_finite(v):
            violations.append(f"{fname} must be finite or None, got {v!r}")
    return violations


def assert_valid_perturbation_result(res: PerturbationProbeResult) -> None:
    violations = verify_perturbation_result(res)
    if violations:
        raise GroundingVerificationError(violations)


def dump_perturbation_json(res: PerturbationProbeResult) -> str:
    return json.dumps(res.to_dict(), ensure_ascii=False, indent=2) + "\n"


def load_perturbation_json(text: str) -> PerturbationProbeResult:
    raw = json.loads(text)
    if not isinstance(raw, dict) or raw.get("type") != "perturbation_probe_result":
        raise GroundingVerificationError(["JSON root must have type='perturbation_probe_result'"])
    meta_raw = raw.get("metadata", {})
    meta = tuple(sorted((str(k), str(v)) for k, v in meta_raw.items())) if isinstance(meta_raw, dict) else ()
    res = PerturbationProbeResult(
        case_id=str(raw["case_id"]),
        model_id=str(raw["model_id"]),
        decision_prefix=str(raw["decision_prefix"]),
        correct_continuations=tuple(str(x) for x in raw["correct_continuations"]),
        wrong_continuations=tuple(str(x) for x in raw["wrong_continuations"]),
        condition_margins={str(k): float(v) for k, v in raw["condition_margins"].items()},
        condition_correct_logprobs={str(k): float(v) for k, v in raw["condition_correct_logprobs"].items()},
        condition_wrong_logprobs={str(k): float(v) for k, v in raw["condition_wrong_logprobs"].items()},
        source_sensitivity=float(raw["source_sensitivity"]) if raw.get("source_sensitivity") is not None else None,
        frontload_gain=float(raw["frontload_gain"]) if raw.get("frontload_gain") is not None else None,
        contradiction_drop=float(raw["contradiction_drop"]) if raw.get("contradiction_drop") is not None else None,
        hint_gain=float(raw["hint_gain"]) if raw.get("hint_gain") is not None else None,
        prefix_override=float(raw["prefix_override"]) if raw.get("prefix_override") is not None else None,
        corrected_prefix_gain=(
            float(raw["corrected_prefix_gain"]) if raw.get("corrected_prefix_gain") is not None else None
        ),
        metadata=meta,
    )
    assert_valid_perturbation_result(res)
    return res


# ---------------------------------------------------------------------------
# Strict Canonical Tokenization Boundary Verification
# ---------------------------------------------------------------------------


def verify_continuation_tokenization_boundary(
    tokenizer: Any,
    prompt_text: str,
    continuation: str,
    *,
    add_special_tokens: bool = True,
) -> tuple[list[int], list[int]]:
    """Verify canonical SentencePiece/BPE boundary and return ``(prompt_ids, continuation_ids)``.

    Rejects non-canonical tokenization boundaries (such as a prompt ending in a dangling space
    followed by a space-less continuation, which causes SentencePiece tokenizers like Gemma to
    merge the space into the continuation token and break ``full_ids[:len(p_ids)] == p_ids``!).
    """
    if not continuation:
        raise GroundingVerificationError(["Continuation must be non-empty"])
    if prompt_text.endswith(" ") and not continuation[0].isspace():
        raise GroundingVerificationError(
            [
                f"Non-canonical dangling space in prompt_text ending with {prompt_text[-16:]!r} "
                f"paired with space-less continuation {continuation!r}. Move the leading space into the continuation."
            ]
        )

    p_ids = list(tokenizer(prompt_text, add_special_tokens=add_special_tokens)["input_ids"])
    full_ids = list(tokenizer(prompt_text + continuation, add_special_tokens=add_special_tokens)["input_ids"])
    if not p_ids:
        raise GroundingVerificationError(["prompt_text produced zero tokens"])
    if len(full_ids) <= len(p_ids) or full_ids[: len(p_ids)] != p_ids:
        raise GroundingVerificationError(
            [
                f"Non-canonical tokenization boundary between prompt tail {prompt_text[-20:]!r} and "
                f"continuation {continuation!r}: full_ids[:len(p_ids)] != p_ids "
                f"(len(p_ids)={len(p_ids)}, len(full_ids)={len(full_ids)}). "
                "Adjust prefix/continuation whitespace so the boundary tokenizes cleanly without merging."
            ]
        )
    c_ids = full_ids[len(p_ids) :]
    return p_ids, c_ids


def _encode_prompt_and_continuation(
    tokenizer: Any,
    prompt_text: str,
    continuation: str,
    *,
    add_special_tokens: bool = True,
    strict_boundary: bool = True,
) -> tuple[list[int], list[int]]:
    """Tokenize ``prompt_text`` and ``continuation`` with optional strict boundary verification."""
    if strict_boundary:
        return verify_continuation_tokenization_boundary(
            tokenizer, prompt_text, continuation, add_special_tokens=add_special_tokens
        )
    p_ids = list(tokenizer(prompt_text, add_special_tokens=add_special_tokens)["input_ids"])
    full_ids = list(tokenizer(prompt_text + continuation, add_special_tokens=add_special_tokens)["input_ids"])
    if len(full_ids) > len(p_ids) and full_ids[: len(p_ids)] == p_ids:
        c_ids = full_ids[len(p_ids) :]
    else:
        c_ids = list(tokenizer(continuation, add_special_tokens=False)["input_ids"])
    if not c_ids:
        raise ValueError(f"Continuation {continuation!r} produced zero tokens")
    return p_ids, c_ids


# ---------------------------------------------------------------------------
# Lazy-PyTorch Log-Prob Scoring & 48-Layer Logit Lens
# ---------------------------------------------------------------------------


def _resolve_final_logit_softcap(model: Any) -> float | None:
    cfg = getattr(model, "config", None)
    text_cfg = getattr(cfg, "text_config", cfg)
    cap = getattr(text_cfg, "final_logit_softcapping", None)
    if cap is not None and isinstance(cap, (int, float)) and float(cap) > 0.0:
        return float(cap)
    return None


def score_single_continuation_logprob(
    model: Any,
    tokenizer: Any,
    prompt_text: str,
    continuation: str,
    *,
    add_special_tokens: bool = True,
    strict_boundary: bool = True,
) -> float:
    """Compute exact teacher-forced sequence log-probability ``log P(continuation | prompt_text)``."""
    import torch
    import torch.nn.functional as F

    layers, _ = resolve_text_layers_with_path(model)
    device = next(layers[0].parameters()).device
    p_ids, c_ids = _encode_prompt_and_continuation(
        tokenizer,
        prompt_text,
        continuation,
        add_special_tokens=add_special_tokens,
        strict_boundary=strict_boundary,
    )
    seq = p_ids + c_ids
    start = len(p_ids)
    ids_t = torch.tensor([seq], dtype=torch.long, device=device)
    attn_t = torch.ones_like(ids_t)
    with torch.no_grad():
        logits = model(input_ids=ids_t, attention_mask=attn_t, use_cache=False).logits
        shift_logits = logits[0, start - 1 : len(seq) - 1, :].float()
        shift_labels = ids_t[0, start : len(seq)]
        nll = F.cross_entropy(shift_logits, shift_labels, reduction="sum")
        return float(-nll.item())


def score_continuation_margin(
    model: Any,
    tokenizer: Any,
    prompt_text: str,
    correct_continuations: Sequence[str],
    wrong_continuations: Sequence[str],
    *,
    add_special_tokens: bool = True,
    strict_boundary: bool = True,
    batch_continuations: bool = True,
) -> tuple[float, float, float]:
    """Return ``(margin, correct_logprob_lse, wrong_logprob_lse)`` over continuation sets.

    When ``batch_continuations=True`` (default) and all candidates share the identical tokenized
    prompt prefix, evaluates all candidate continuations in a single right-padded forward pass
    (~5x faster during 48-layer activation patching while preserving exact causal semantics).
    """
    import torch
    import torch.nn.functional as F

    if not correct_continuations or not wrong_continuations:
        raise ValueError("correct_continuations and wrong_continuations must be non-empty")

    n_corr = len(correct_continuations)
    all_cands = list(correct_continuations) + list(wrong_continuations)
    encoded = [
        _encode_prompt_and_continuation(
            tokenizer,
            prompt_text,
            cand,
            add_special_tokens=add_special_tokens,
            strict_boundary=strict_boundary,
        )
        for cand in all_cands
    ]

    shared_prefix = len({tuple(p) for p, _ in encoded}) == 1
    if batch_continuations and len(encoded) > 1 and shared_prefix:
        layers, _ = resolve_text_layers_with_path(model)
        device = next(layers[0].parameters()).device
        pad_raw = getattr(tokenizer, "pad_token_id", None)
        if isinstance(pad_raw, int) and pad_raw >= 0:
            pad_id = pad_raw
        else:
            eos_raw = getattr(tokenizer, "eos_token_id", None)
            if isinstance(eos_raw, (list, tuple)) and eos_raw:
                pad_id = int(eos_raw[0])
            elif isinstance(eos_raw, int) and eos_raw >= 0:
                pad_id = eos_raw
            else:
                pad_id = 0

        seqs = [p + c for p, c in encoded]
        start = len(encoded[0][0])
        max_len = max(len(s) for s in seqs)
        ids_rows = [s + [pad_id] * (max_len - len(s)) for s in seqs]
        mask_rows = [[1] * len(s) + [0] * (max_len - len(s)) for s in seqs]
        ids_t = torch.tensor(ids_rows, dtype=torch.long, device=device)
        attn_t = torch.tensor(mask_rows, dtype=torch.long, device=device)

        with torch.no_grad():
            logits = model(input_ids=ids_t, attention_mask=attn_t, use_cache=False).logits
            all_lps: list[float] = []
            for row_i, seq in enumerate(seqs):
                seq_len = len(seq)
                shift_logits = logits[row_i, start - 1 : seq_len - 1, :].float()
                shift_labels = ids_t[row_i, start:seq_len]
                nll = F.cross_entropy(shift_logits, shift_labels, reduction="sum")
                all_lps.append(float(-nll.item()))
        c_lps = all_lps[:n_corr]
        w_lps = all_lps[n_corr:]
    else:
        c_lps = [
            score_single_continuation_logprob(
                model,
                tokenizer,
                prompt_text,
                c,
                add_special_tokens=add_special_tokens,
                strict_boundary=strict_boundary,
            )
            for c in correct_continuations
        ]
        w_lps = [
            score_single_continuation_logprob(
                model,
                tokenizer,
                prompt_text,
                w,
                add_special_tokens=add_special_tokens,
                strict_boundary=strict_boundary,
            )
            for w in wrong_continuations
        ]
    c_lse = _logsumexp(c_lps)
    w_lse = _logsumexp(w_lps)
    return c_lse - w_lse, c_lse, w_lse


def compute_decision_logit_lens(
    model: Any,
    tokenizer: Any,
    *,
    case_id: str,
    model_id: str,
    condition: str,
    prompt_text: str,
    decision_prefix: str,
    correct_continuations: Sequence[str],
    wrong_continuations: Sequence[str],
    add_special_tokens: bool = True,
    strict_boundary: bool = True,
    metadata: Mapping[str, str] | None = None,
) -> LogitLensTrace:
    """Project every decoder layer's final-position hidden state through ``norm -> lm_head``.

    Uses a single forward pass with ``ResidualActivationCapture`` to track whether the model
    encodes the correct semantic continuation in middle layers before late layers overwrite it.
    """
    import torch

    if not correct_continuations or not wrong_continuations:
        raise ValueError("correct_continuations and wrong_continuations must be non-empty")

    full_prompt = prompt_text + decision_prefix
    p_ids, c_first_ids = _encode_prompt_and_continuation(
        tokenizer,
        full_prompt,
        correct_continuations[0],
        add_special_tokens=add_special_tokens,
        strict_boundary=strict_boundary,
    )
    _, w_first_ids = _encode_prompt_and_continuation(
        tokenizer,
        full_prompt,
        wrong_continuations[0],
        add_special_tokens=add_special_tokens,
        strict_boundary=strict_boundary,
    )

    c_tok_ids: list[int] = []
    for cand in correct_continuations:
        _, tids = _encode_prompt_and_continuation(
            tokenizer,
            full_prompt,
            cand,
            add_special_tokens=add_special_tokens,
            strict_boundary=strict_boundary,
        )
        if tids[0] not in c_tok_ids:
            c_tok_ids.append(int(tids[0]))
    w_tok_ids: list[int] = []
    for cand in wrong_continuations:
        _, tids = _encode_prompt_and_continuation(
            tokenizer,
            full_prompt,
            cand,
            add_special_tokens=add_special_tokens,
            strict_boundary=strict_boundary,
        )
        if tids[0] not in w_tok_ids:
            w_tok_ids.append(int(tids[0]))

    layers, _ = resolve_text_layers_with_path(model)
    num_layers = len(layers)
    input_device = next(layers[0].parameters()).device
    lm_head, final_norm = _resolve_lm_head_and_norm(model)
    if lm_head is None:
        raise ValueError(f"Could not resolve lm_head on {type(model).__name__}")
    head_dev, head_dtype = _infer_module_device_and_dtype(lm_head)
    softcap = _resolve_final_logit_softcap(model)

    ids_t = torch.tensor([p_ids], dtype=torch.long, device=input_device)
    attn_t = torch.ones_like(ids_t)

    with torch.no_grad(), ResidualActivationCapture(
        model, layer_indices=list(range(num_layers)), detach_to_cpu=True, cast_float32=True
    ) as cap:
        _ = model(input_ids=ids_t, attention_mask=attn_t, use_cache=False)
        captured = dict(cap.activations)

    points: list[LayerLogitPoint] = []
    with torch.no_grad():
        for l_idx in range(num_layers):
            h_last = captured[l_idx][0, -1:, :]
            if final_norm is not None:
                norm_dev, norm_dtype = _infer_module_device_and_dtype(final_norm)
                h_proj = final_norm(h_last.to(device=norm_dev, dtype=norm_dtype)).to(
                    device=head_dev, dtype=head_dtype
                )
            else:
                h_proj = h_last.to(device=head_dev, dtype=head_dtype)
            logits = lm_head(h_proj)[0].float()
            if softcap is not None:
                logits = softcap * torch.tanh(logits / softcap)
            lse_all = float(torch.logsumexp(logits, dim=-1).item())
            c_lp = _logsumexp([float(logits[tid].item()) - lse_all for tid in c_tok_ids])
            w_lp = _logsumexp([float(logits[tid].item()) - lse_all for tid in w_tok_ids])
            top_val, top_idx = torch.max(logits, dim=-1)
            top_prob = float(math.exp(float(top_val.item()) - lse_all))
            top_str = tokenizer.decode([int(top_idx.item())], skip_special_tokens=False).replace("\n", "\\n")
            depth_frac = l_idx / max(1, num_layers - 1)
            points.append(
                LayerLogitPoint(
                    layer_index=l_idx,
                    depth_frac=depth_frac,
                    correct_logprob=c_lp,
                    wrong_logprob=w_lp,
                    logit_margin=c_lp - w_lp,
                    top_token=top_str,
                    top_token_prob=min(1.0, max(0.0, top_prob)),
                )
            )

    best_pt = max(points, key=lambda p: p.logit_margin)
    final_margin = points[-1].logit_margin
    c_str = tokenizer.decode([int(c_first_ids[0])], skip_special_tokens=False)
    w_str = tokenizer.decode([int(w_first_ids[0])], skip_special_tokens=False)
    trace = LogitLensTrace(
        case_id=case_id,
        model_id=model_id,
        condition=condition,
        decision_prefix=decision_prefix,
        correct_token_str=c_str,
        wrong_token_str=w_str,
        layers=tuple(points),
        peak_correct_layer=best_pt.layer_index,
        peak_margin=best_pt.logit_margin,
        final_margin=final_margin,
        late_layer_drop=best_pt.logit_margin - final_margin,
        metadata=tuple(sorted((str(k), str(v)) for k, v in (metadata or {}).items())),
    )
    assert_valid_logit_lens_trace(trace)
    return trace


def measure_source_vs_prefix_grounding(
    model: Any,
    tokenizer: Any,
    *,
    case_id: str,
    model_id: str,
    condition_prompts: Mapping[str, str],
    decision_prefix: str,
    correct_continuations: Sequence[str],
    wrong_continuations: Sequence[str],
    wrong_prefix_prompt: str | None = None,
    corrected_prefix_prompt: str | None = None,
    add_special_tokens: bool = True,
    strict_boundary: bool = True,
    metadata: Mapping[str, str] | None = None,
) -> PerturbationProbeResult:
    """Measure exact sequence-level semantic margins across source and prefix perturbations."""
    if "original" not in condition_prompts:
        raise ValueError("condition_prompts must include key 'original'")

    margins: dict[str, float] = {}
    c_lps: dict[str, float] = {}
    w_lps: dict[str, float] = {}
    for cond, base_prompt in condition_prompts.items():
        m, c_lp, w_lp = score_continuation_margin(
            model,
            tokenizer,
            base_prompt + decision_prefix,
            correct_continuations,
            wrong_continuations,
            add_special_tokens=add_special_tokens,
            strict_boundary=strict_boundary,
        )
        margins[cond] = m
        c_lps[cond] = c_lp
        w_lps[cond] = w_lp

    for extra_key, extra_prompt in (
        ("wrong_prefix", wrong_prefix_prompt),
        ("corrected_prefix", corrected_prefix_prompt),
    ):
        if extra_prompt is not None:
            m, c_lp, w_lp = score_continuation_margin(
                model,
                tokenizer,
                extra_prompt,
                correct_continuations,
                wrong_continuations,
                add_special_tokens=add_special_tokens,
                strict_boundary=strict_boundary,
            )
            margins[extra_key] = m
            c_lps[extra_key] = c_lp
            w_lps[extra_key] = w_lp

    orig_m = margins["original"]
    res = PerturbationProbeResult(
        case_id=case_id,
        model_id=model_id,
        decision_prefix=decision_prefix,
        correct_continuations=tuple(correct_continuations),
        wrong_continuations=tuple(wrong_continuations),
        condition_margins=margins,
        condition_correct_logprobs=c_lps,
        condition_wrong_logprobs=w_lps,
        source_sensitivity=(orig_m - margins["clue_removed"]) if "clue_removed" in margins else None,
        frontload_gain=(margins["clue_frontloaded"] - orig_m) if "clue_frontloaded" in margins else None,
        contradiction_drop=(orig_m - margins["clue_contradicted"]) if "clue_contradicted" in margins else None,
        hint_gain=(margins["oracle_hint"] - orig_m) if "oracle_hint" in margins else None,
        prefix_override=(orig_m - margins["wrong_prefix"]) if "wrong_prefix" in margins else None,
        corrected_prefix_gain=(margins["corrected_prefix"] - orig_m) if "corrected_prefix" in margins else None,
        metadata=tuple(sorted((str(k), str(v)) for k, v in (metadata or {}).items())),
    )
    assert_valid_perturbation_result(res)
    return res
