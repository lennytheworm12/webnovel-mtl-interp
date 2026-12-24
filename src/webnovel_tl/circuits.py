"""Attention-vs-MLP circuit attribution, per-head decomposition, and multi-layer combo steering.

Zero top-level PyTorch imports. Provides:
- Explicit verified JSON IRs (``LayerComponentAttribution``, ``HeadAttribution``,
  ``CircuitAttributionReport``) for measuring exactly which Attention blocks, MLP blocks,
  and individual Attention Heads write the translationese direction into the residual stream
  (both on contrastive pairs and during live From-Scratch vs. Bilingual MTL-Repair anchoring).
- ``resolve_layer_attn_and_mlp_deltas``: hooks ``post_attention_layernorm`` and
  ``post_feedforward_layernorm`` when present (Gemma 2/3/4) so captured deltas match the exact
  vectors added to the residual stream, falling back to ``self_attn`` / ``mlp`` on Qwen3/Llama.
- ``MultiLayerSteeringContext``: composes independent ``SteeringContext`` interventions across
  multiple layers simultaneously (e.g., ``dialogue_honorific`` at L11 + ``idiom_calque`` at L26).
"""

from __future__ import annotations

from contextlib import ExitStack
from dataclasses import dataclass
import json
import math
from typing import Any, Mapping, Sequence

from webnovel_tl.interp import (
    ApplyScope,
    DirectionArtifact,
    SteeringContext,
    SteeringMode,
    resolve_text_layers_with_path,
)


class CircuitVerificationError(ValueError):
    """Raised when a CircuitAttributionReport violates invariants."""

    def __init__(self, violations: Sequence[str]) -> None:
        self.violations = tuple(violations)
        summary = "; ".join(self.violations)
        super().__init__(
            f"Circuit IR verification failed ({len(self.violations)} violation(s)): {summary}"
        )


def _is_finite(val: Any) -> bool:
    return isinstance(val, (int, float)) and not isinstance(val, bool) and math.isfinite(float(val))


# ---------------------------------------------------------------------------
# Explicit Verified JSON IRs
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class LayerComponentAttribution:
    """Direct residual-stream attribution of Attention vs. MLP at one decoder layer."""

    layer_index: int
    attn_contrib: float
    mlp_contrib: float
    attn_mean_good: float = 0.0
    attn_mean_bad: float = 0.0
    mlp_mean_good: float = 0.0
    mlp_mean_bad: float = 0.0

    @property
    def total_contrib(self) -> float:
        return self.attn_contrib + self.mlp_contrib

    def to_dict(self) -> dict[str, Any]:
        return {
            "layer_index": self.layer_index,
            "attn_contrib": round(float(self.attn_contrib), 6),
            "mlp_contrib": round(float(self.mlp_contrib), 6),
            "total_contrib": round(float(self.total_contrib), 6),
            "attn_mean_good": round(float(self.attn_mean_good), 6),
            "attn_mean_bad": round(float(self.attn_mean_bad), 6),
            "mlp_mean_good": round(float(self.mlp_mean_good), 6),
            "mlp_mean_bad": round(float(self.mlp_mean_bad), 6),
        }


@dataclass(frozen=True)
class HeadAttribution:
    """Direct residual-stream attribution of one individual Attention Head ``(layer, head)``."""

    layer_index: int
    head_index: int
    contrib: float
    mean_good: float = 0.0
    mean_bad: float = 0.0

    @property
    def head_label(self) -> str:
        return f"L{self.layer_index}.H{self.head_index}"

    def to_dict(self) -> dict[str, Any]:
        return {
            "layer_index": self.layer_index,
            "head_index": self.head_index,
            "head_label": self.head_label,
            "contrib": round(float(self.contrib), 6),
            "mean_good": round(float(self.mean_good), 6),
            "mean_bad": round(float(self.mean_bad), 6),
        }


@dataclass(frozen=True)
class CircuitAttributionReport:
    """Verified JSON IR summarizing Attention-vs-MLP and per-head translationese writing."""

    model_id: str
    target_layer: int
    direction_label: str
    comparison_kind: str  # e.g. "contrastive_eval" or "mtl_anchoring_prompt"
    num_layers: int
    num_examples: int
    layers: tuple[LayerComponentAttribution, ...]
    heads: tuple[HeadAttribution, ...] = ()
    metadata: tuple[tuple[str, str], ...] = ()

    @property
    def total_attn_contrib(self) -> float:
        return sum(row.attn_contrib for row in self.layers if row.layer_index <= self.target_layer)

    @property
    def total_mlp_contrib(self) -> float:
        return sum(row.mlp_contrib for row in self.layers if row.layer_index <= self.target_layer)

    @property
    def attn_abs_share(self) -> float:
        a = sum(abs(row.attn_contrib) for row in self.layers if row.layer_index <= self.target_layer)
        m = sum(abs(row.mlp_contrib) for row in self.layers if row.layer_index <= self.target_layer)
        denom = a + m
        return (a / denom) if denom > 1e-12 else 0.5

    def to_dict(self) -> dict[str, Any]:
        assert_valid_circuit_report(self)
        return {
            "type": "circuit_attribution_report",
            "model_id": self.model_id,
            "target_layer": self.target_layer,
            "direction_label": self.direction_label,
            "comparison_kind": self.comparison_kind,
            "num_layers": self.num_layers,
            "num_examples": self.num_examples,
            "total_attn_contrib": round(float(self.total_attn_contrib), 6),
            "total_mlp_contrib": round(float(self.total_mlp_contrib), 6),
            "attn_abs_share": round(float(self.attn_abs_share), 6),
            "layers": [row.to_dict() for row in self.layers],
            "heads": [h.to_dict() for h in self.heads],
            "metadata": dict(sorted(self.metadata)),
        }


def verify_circuit_report(report: CircuitAttributionReport) -> list[str]:
    violations: list[str] = []
    if not report.model_id.strip():
        violations.append("model_id must be non-empty")
    if report.num_layers < 1:
        violations.append(f"num_layers must be >= 1, got {report.num_layers}")
    if not (0 <= report.target_layer < report.num_layers):
        violations.append(f"target_layer {report.target_layer} out of range [0, {report.num_layers})")
    if report.num_examples < 1:
        violations.append(f"num_examples must be >= 1, got {report.num_examples}")
    seen_layers: set[int] = set()
    for row in report.layers:
        if not (0 <= row.layer_index < report.num_layers):
            violations.append(f"layer row {row.layer_index} out of range [0, {report.num_layers})")
        if row.layer_index in seen_layers:
            violations.append(f"duplicate layer_index {row.layer_index}")
        seen_layers.add(row.layer_index)
        if not (_is_finite(row.attn_contrib) and _is_finite(row.mlp_contrib)):
            violations.append(f"layer {row.layer_index} has non-finite contrib")
    seen_heads: set[tuple[int, int]] = set()
    for h in report.heads:
        if not (0 <= h.layer_index < report.num_layers) or h.head_index < 0:
            violations.append(f"invalid head ({h.layer_index}, {h.head_index})")
        key = (h.layer_index, h.head_index)
        if key in seen_heads:
            violations.append(f"duplicate head {key}")
        seen_heads.add(key)
        if not _is_finite(h.contrib):
            violations.append(f"head {key} has non-finite contrib")
    return violations


def assert_valid_circuit_report(report: CircuitAttributionReport) -> None:
    violations = verify_circuit_report(report)
    if violations:
        raise CircuitVerificationError(violations)


def dump_circuit_report_json(report: CircuitAttributionReport) -> str:
    return json.dumps(report.to_dict(), ensure_ascii=False, sort_keys=True, indent=2) + "\n"


def load_circuit_report_json(text: str) -> CircuitAttributionReport:
    raw = json.loads(text)
    if not isinstance(raw, dict) or raw.get("type") != "circuit_attribution_report":
        raise ValueError("Expected JSON object with type='circuit_attribution_report'")
    layers = tuple(
        LayerComponentAttribution(
            layer_index=int(r["layer_index"]),
            attn_contrib=float(r["attn_contrib"]),
            mlp_contrib=float(r["mlp_contrib"]),
            attn_mean_good=float(r.get("attn_mean_good", 0.0)),
            attn_mean_bad=float(r.get("attn_mean_bad", 0.0)),
            mlp_mean_good=float(r.get("mlp_mean_good", 0.0)),
            mlp_mean_bad=float(r.get("mlp_mean_bad", 0.0)),
        )
        for r in raw.get("layers", ())
    )
    heads = tuple(
        HeadAttribution(
            layer_index=int(h["layer_index"]),
            head_index=int(h["head_index"]),
            contrib=float(h["contrib"]),
            mean_good=float(h.get("mean_good", 0.0)),
            mean_bad=float(h.get("mean_bad", 0.0)),
        )
        for h in raw.get("heads", ())
    )
    meta_raw = raw.get("metadata", {})
    meta = tuple(sorted((str(k), str(v)) for k, v in meta_raw.items())) if isinstance(meta_raw, dict) else ()
    rep = CircuitAttributionReport(
        model_id=str(raw["model_id"]),
        target_layer=int(raw["target_layer"]),
        direction_label=str(raw["direction_label"]),
        comparison_kind=str(raw["comparison_kind"]),
        num_layers=int(raw["num_layers"]),
        num_examples=int(raw["num_examples"]),
        layers=layers,
        heads=heads,
        metadata=meta,
    )
    assert_valid_circuit_report(rep)
    return rep


# ---------------------------------------------------------------------------
# Multi-Layer Heterogeneous Combo Steering
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class LayerSteeringDirective:
    """Single-layer steering instruction inside a ``MultiLayerSteeringContext``."""

    layer_index: int
    direction: DirectionArtifact | Sequence[float]
    alpha: float
    mode: SteeringMode = SteeringMode.ADD
    scale: float | None = None
    apply_to: ApplyScope = "generation"


class MultiLayerSteeringContext:
    """Compose heterogeneous steering interventions across multiple layers simultaneously."""

    def __init__(
        self,
        model: Any,
        directives: Sequence[LayerSteeringDirective],
    ) -> None:
        self._model = model
        self._directives = tuple(directives)
        self._stack: ExitStack | None = None

    def __enter__(self) -> "MultiLayerSteeringContext":
        stack = ExitStack()
        try:
            for d in self._directives:
                scale = (
                    d.scale
                    if d.scale is not None
                    else (d.direction.mean_residual_norm if isinstance(d.direction, DirectionArtifact) else 1.0)
                )
                stack.enter_context(
                    SteeringContext(
                        self._model,
                        layer_indices=[d.layer_index],
                        direction=d.direction,
                        alpha=d.alpha,
                        mode=d.mode,
                        scale=scale,
                        apply_to=d.apply_to,
                    )
                )
        except Exception:
            stack.close()
            raise
        self._stack = stack
        return self

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        if self._stack is not None:
            self._stack.close()
            self._stack = None


# ---------------------------------------------------------------------------
# Module Resolution & Direct Residual-Stream Attribution (Lazy PyTorch)
# ---------------------------------------------------------------------------


def resolve_layer_attn_and_mlp_deltas(layer: Any) -> tuple[Any, str, Any, str]:
    """Locate the exact modules whose outputs are added to the residual stream for Attention & MLP.

    On Gemma 2/3/4, ``post_attention_layernorm`` and ``post_feedforward_layernorm`` sit right
    before the residual addition; on Qwen3/Llama, ``self_attn`` and ``mlp`` add directly.
    """
    attn_mod = getattr(layer, "post_attention_layernorm", None)
    attn_path = "post_attention_layernorm"
    if attn_mod is None:
        for cand in ("self_attn", "attn", "attention"):
            m = getattr(layer, cand, None)
            if m is not None:
                attn_mod, attn_path = m, cand
                break

    mlp_mod = getattr(layer, "post_feedforward_layernorm", None)
    mlp_path = "post_feedforward_layernorm"
    if mlp_mod is None:
        for cand in ("mlp", "feed_forward", "ffn"):
            m = getattr(layer, cand, None)
            if m is not None:
                mlp_mod, mlp_path = m, cand
                break

    if attn_mod is None or mlp_mod is None:
        children = [name for name, _ in layer.named_children()] if hasattr(layer, "named_children") else []
        raise ValueError(
            f"Could not resolve attn/mlp residual modules on {type(layer).__name__} (children={children})"
        )
    return attn_mod, attn_path, mlp_mod, mlp_path


def _resolve_attn_o_proj_and_heads(layer: Any, model: Any) -> tuple[Any, Any | None, int]:
    """Return ``(o_proj_module, post_attn_norm_or_None, num_heads)`` for a decoder layer."""
    attn = getattr(layer, "self_attn", None) or getattr(layer, "attn", None) or getattr(layer, "attention", None)
    if attn is None:
        raise ValueError(f"Layer {type(layer).__name__} has no self_attn module")
    o_proj = getattr(attn, "o_proj", None) or getattr(attn, "out_proj", None) or getattr(attn, "c_proj", None)
    if o_proj is None:
        raise ValueError(f"Attention module {type(attn).__name__} has no o_proj")

    post_norm = getattr(layer, "post_attention_layernorm", None)

    num_heads = getattr(attn, "num_heads", None)
    if num_heads is None:
        cfg = getattr(attn, "config", None) or getattr(model, "config", None)
        text_cfg = getattr(cfg, "text_config", cfg)
        num_heads = getattr(text_cfg, "num_attention_heads", None)
    if num_heads is None or int(num_heads) < 1:
        raise ValueError(f"Could not infer num_attention_heads on {type(attn).__name__}")
    return o_proj, post_norm, int(num_heads)


def _unpack_tensor(output: Any) -> Any:
    import torch

    if isinstance(output, torch.Tensor):
        return output
    if isinstance(output, (tuple, list)) and output and isinstance(output[0], torch.Tensor):
        return output[0]
    raise TypeError(f"Expected Tensor or tuple(Tensor, ...), got {type(output).__name__}")


def _pool_positions(tensor_3d: Any, mask: Any, pooling: str) -> Any:
    """Pool ``[B, T, D]`` tensor to ``[B, D]`` via ``mean`` or ``last_token``."""
    import torch

    if pooling == "last_token":
        # Last non-pad token index per sequence
        lengths = mask.long().sum(dim=1).clamp_min(1) - 1
        batch_idx = torch.arange(tensor_3d.shape[0], device=tensor_3d.device)
        return tensor_3d[batch_idx, lengths, :]
    m_f = mask.unsqueeze(-1).to(tensor_3d.dtype)
    return (tensor_3d * m_f).sum(dim=1) / m_f.sum(dim=1).clamp_min(1.0)


def attribute_attention_vs_mlp(
    model: Any,
    tokenizer: Any,
    *,
    model_id: str,
    direction: DirectionArtifact,
    bad_texts: Sequence[str],
    good_texts: Sequence[str],
    comparison_kind: str = "contrastive_eval",
    pooling: str = "mean",
    top_attn_layers_for_heads: int = 4,
    batch_size: int = 8,
    max_length: int = 512,
) -> CircuitAttributionReport:
    """Compute exact Attention-vs-MLP direct attribution across layers + top-layer per-head attribution.

    For every layer ``l <= target_layer``, measures:
        ``contrib(l, comp) = E_good[delta_{l,comp} · v_hat] - E_bad[delta_{l,comp} · v_hat]``
    When ``comparison_kind == "mtl_anchoring_prompt"`` and ``pooling == "last_token"``,
    pass ``good_texts = from_scratch_prompts`` and ``bad_texts = bilingual_mtl_prompts`` so
    negative/positive shifts directly isolate which layers and heads drive MTL anchoring!
    """
    import torch

    layers, layers_path = resolve_text_layers_with_path(model)
    num_layers = len(layers)
    target_layer = direction.layer_index
    if not (0 <= target_layer < num_layers):
        raise ValueError(f"target_layer {target_layer} out of range [0, {num_layers})")

    first_param = next(model.parameters(), None)
    input_device = first_param.device if first_param is not None else torch.device("cpu")
    v_hat_cpu = torch.tensor(list(direction.direction), dtype=torch.float32)

    # Register forward hooks on all layers 0..target_layer
    attn_projs: dict[int, list[float]] = {l: [] for l in range(target_layer + 1)}
    mlp_projs: dict[int, list[float]] = {l: [] for l in range(target_layer + 1)}
    handles: list[Any] = []
    cur_mask: list[Any] = []
    attn_subpaths: set[str] = set()
    mlp_subpaths: set[str] = set()

    def _make_proj_hook(bucket: dict[int, list[float]], l_idx: int) -> Any:
        v_cache: dict[Any, Any] = {}

        def _hook(_mod: Any, _inp: Any, out: Any) -> None:
            t = _unpack_tensor(out).detach().to(torch.float32)
            mask = cur_mask[0].to(t.device)
            pooled = _pool_positions(t, mask, pooling)  # [B, D]
            if t.device not in v_cache:
                v_cache[t.device] = v_hat_cpu.to(t.device)
            dots = (pooled @ v_cache[t.device]).cpu().tolist()
            bucket[l_idx].extend(float(x) for x in dots)

        return _hook

    for l_idx in range(target_layer + 1):
        a_mod, a_path, m_mod, m_path = resolve_layer_attn_and_mlp_deltas(layers[l_idx])
        attn_subpaths.add(a_path)
        mlp_subpaths.add(m_path)
        handles.append(a_mod.register_forward_hook(_make_proj_hook(attn_projs, l_idx)))
        handles.append(m_mod.register_forward_hook(_make_proj_hook(mlp_projs, l_idx)))

    def _run_pass(texts: Sequence[str]) -> tuple[dict[int, float], dict[int, float]]:
        for l_idx in range(target_layer + 1):
            attn_projs[l_idx].clear()
            mlp_projs[l_idx].clear()
        for start in range(0, len(texts), batch_size):
            batch_texts = list(texts[start : start + batch_size])
            enc = tokenizer(
                batch_texts,
                return_tensors="pt",
                padding=True,
                truncation=True,
                max_length=max_length,
            )
            enc_gpu = {k: v.to(input_device) for k, v in enc.items()}
            cur_mask.clear()
            cur_mask.append(enc_gpu["attention_mask"].bool())
            with torch.no_grad():
                model(**enc_gpu, use_cache=False)
        a_mean = {l: (sum(vals) / max(1, len(vals))) for l, vals in attn_projs.items()}
        m_mean = {l: (sum(vals) / max(1, len(vals))) for l, vals in mlp_projs.items()}
        return a_mean, m_mean

    try:
        a_bad, m_bad = _run_pass(bad_texts)
        a_good, m_good = _run_pass(good_texts)
    finally:
        for h in handles:
            h.remove()

    layer_rows = tuple(
        LayerComponentAttribution(
            layer_index=l_idx,
            attn_contrib=a_good[l_idx] - a_bad[l_idx],
            mlp_contrib=m_good[l_idx] - m_bad[l_idx],
            attn_mean_good=a_good[l_idx],
            attn_mean_bad=a_bad[l_idx],
            mlp_mean_good=m_good[l_idx],
            mlp_mean_bad=m_bad[l_idx],
        )
        for l_idx in range(target_layer + 1)
    )

    # ---- Pass 2: Individual Attention Head Attribution on top |attn_contrib| layers ----
    top_attn_layers = sorted(
        layer_rows, key=lambda r: abs(r.attn_contrib), reverse=True
    )[: max(0, min(top_attn_layers_for_heads, len(layer_rows)))]

    head_rows: list[HeadAttribution] = []
    if top_attn_layers:
        selected_l = [r.layer_index for r in top_attn_layers]
        # Prepare per-layer head decomposition hooks (capturing o_proj input + full output + post_norm output)
        layer_meta: dict[int, tuple[Any, Any | None, int]] = {}
        for l_idx in selected_l:
            layer_meta[l_idx] = _resolve_attn_o_proj_and_heads(layers[l_idx], model)

        head_scores: dict[tuple[int, int], list[float]] = {
            (l_idx, h_idx): []
            for l_idx in selected_l
            for h_idx in range(layer_meta[l_idx][2])
        }

        # Cache per-layer post-norm effective weight via norm(ones) so RMS scaling is exact across Gemma & Qwen!
        norm_gain_cache: dict[int, Any | None] = {}
        for l_idx in selected_l:
            o_proj, post_norm, _ = layer_meta[l_idx]
            if post_norm is not None:
                p0 = next(post_norm.parameters(), None)
                ndev = p0.device if p0 is not None else input_device
                ndtype = p0.dtype if p0 is not None else torch.float32
                with torch.no_grad():
                    ones = torch.ones((1, 1, direction.hidden_size), device=ndev, dtype=ndtype)
                    norm_gain_cache[l_idx] = post_norm(ones).detach().to(torch.float32).squeeze(0).squeeze(0)
            else:
                norm_gain_cache[l_idx] = None

        o_inputs: dict[int, Any] = {}
        o_full_outs: dict[int, Any] = {}
        h_handles: list[Any] = []

        def _make_o_hook(l_idx: int) -> Any:
            def _hook(_mod: Any, inputs: tuple[Any, ...], output: Any) -> None:
                o_inputs[l_idx] = inputs[0].detach()
                o_full_outs[l_idx] = _unpack_tensor(output).detach()

            return _hook

        for l_idx in selected_l:
            o_proj = layer_meta[l_idx][0]
            h_handles.append(o_proj.register_forward_hook(_make_o_hook(l_idx)))

        def _run_head_pass(texts: Sequence[str]) -> dict[tuple[int, int], float]:
            for k in head_scores:
                head_scores[k].clear()
            for start in range(0, len(texts), batch_size):
                batch_texts = list(texts[start : start + batch_size])
                enc = tokenizer(
                    batch_texts,
                    return_tensors="pt",
                    padding=True,
                    truncation=True,
                    max_length=max_length,
                )
                enc_gpu = {k: v.to(input_device) for k, v in enc.items()}
                mask = enc_gpu["attention_mask"].bool()
                o_inputs.clear()
                o_full_outs.clear()
                with torch.no_grad():
                    model(**enc_gpu, use_cache=False)
                    for l_idx in selected_l:
                        o_proj, post_norm, n_heads = layer_meta[l_idx]
                        z_in = o_inputs[l_idx]  # [B, T, n_heads * head_dim]
                        full_pre = o_full_outs[l_idx].to(torch.float32)  # [B, T, D]
                        dev = z_in.device
                        v_dev = v_hat_cpu.to(dev)
                        head_dim = int(z_in.shape[-1]) // n_heads

                        # Zero-bias subtraction cleanly cancels any o_proj bias
                        zero_in = torch.zeros((1, 1, z_in.shape[-1]), device=dev, dtype=z_in.dtype)
                        bias_vec = _unpack_tensor(o_proj(zero_in)).detach().to(torch.float32)

                        if post_norm is not None and norm_gain_cache[l_idx] is not None:
                            rms = torch.sqrt(full_pre.pow(2).mean(dim=-1, keepdim=True) + 1e-6)
                            gain = norm_gain_cache[l_idx].to(dev)  # [D]
                            eff_scale = gain / rms  # [B, T, D]
                        else:
                            eff_scale = None

                        m_dev = mask.to(dev)
                        for h_idx in range(n_heads):
                            z_h = torch.zeros_like(z_in)
                            c0 = h_idx * head_dim
                            c1 = c0 + head_dim
                            z_h[:, :, c0:c1] = z_in[:, :, c0:c1]
                            h_out = _unpack_tensor(o_proj(z_h)).detach().to(torch.float32) - bias_vec
                            if eff_scale is not None:
                                h_out = h_out * eff_scale
                            pooled = _pool_positions(h_out, m_dev, pooling)
                            dots = (pooled @ v_dev).cpu().tolist()
                            head_scores[(l_idx, h_idx)].extend(float(x) for x in dots)
            return {k: (sum(v) / max(1, len(v))) for k, v in head_scores.items()}

        try:
            h_bad = _run_head_pass(bad_texts)
            h_good = _run_head_pass(good_texts)
        finally:
            for hh in h_handles:
                hh.remove()

        for (l_idx, h_idx) in sorted(h_good.keys()):
            head_rows.append(
                HeadAttribution(
                    layer_index=l_idx,
                    head_index=h_idx,
                    contrib=h_good[(l_idx, h_idx)] - h_bad[(l_idx, h_idx)],
                    mean_good=h_good[(l_idx, h_idx)],
                    mean_bad=h_bad[(l_idx, h_idx)],
                )
            )
        head_rows.sort(key=lambda r: abs(r.contrib), reverse=True)

    report = CircuitAttributionReport(
        model_id=model_id,
        target_layer=target_layer,
        direction_label=direction.label,
        comparison_kind=comparison_kind,
        num_layers=num_layers,
        num_examples=min(len(bad_texts), len(good_texts)),
        layers=layer_rows,
        heads=tuple(head_rows),
        metadata=(
            ("layers_path", layers_path),
            ("attn_subpaths", ",".join(sorted(attn_subpaths))),
            ("mlp_subpaths", ",".join(sorted(mlp_subpaths))),
            ("pooling", pooling),
        ),
    )
    assert_valid_circuit_report(report)
    return report
