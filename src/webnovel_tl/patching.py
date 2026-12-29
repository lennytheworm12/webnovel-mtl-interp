"""Phase B0.5 Aligned Causal Activation Patching (Residual / Attention / MLP + Controls).

Transplants internal activations from a successful run (``Run B``, e.g. oracle semantic hint
or front-loaded disambiguating clue) into a failing run (``Run A``, ordinary translation) at
**aligned generation-suffix positions** so prompts of completely different lengths can be
patched cleanly without index drift!

Includes built-in scientific controls:
- **Matched-norm isotropic random donor** at the exact same layer, component, and token offset.
- **Wrong-hint donor** (e.g. explicitly steering toward the incorrect homonym/gender) to confirm
  the patch is transferring specific semantic information rather than generic prompt-length noise.
- Optional **autoregressive generation check** at the winning ``(layer, component)``.
"""

from __future__ import annotations

from dataclasses import dataclass
import json
import math
from typing import Any, Literal, Mapping, Sequence

from webnovel_tl.circuits import resolve_layer_attn_and_mlp_deltas
from webnovel_tl.grounding import score_continuation_margin
from webnovel_tl.interp import resolve_text_layers_with_path

PatchComponent = Literal["residual", "attn", "mlp"]
VALID_PATCH_COMPONENTS: tuple[PatchComponent, ...] = ("residual", "attn", "mlp")


class PatchingVerificationError(ValueError):
    """Raised when an ActivationPatchingReport violates structural or numerical invariants."""

    def __init__(self, violations: Sequence[str]) -> None:
        self.violations = tuple(violations)
        summary = "; ".join(self.violations)
        super().__init__(
            f"Patching IR verification failed ({len(self.violations)} violation(s)): {summary}"
        )


def _is_finite(val: Any) -> bool:
    return isinstance(val, (int, float)) and not isinstance(val, bool) and math.isfinite(float(val))


# ---------------------------------------------------------------------------
# Explicit Verified JSON IRs (Pure Stdlib)
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class PatchLayerResult:
    """Causal patching score for a single ``(layer_index, component)`` intervention."""

    layer_index: int
    component: PatchComponent
    patched_margin: float
    margin_gain: float
    recovery_fraction: float | None = None
    control_random_margin: float | None = None
    control_wrong_hint_margin: float | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "layer_index": self.layer_index,
            "component": self.component,
            "patched_margin": round(float(self.patched_margin), 6),
            "margin_gain": round(float(self.margin_gain), 6),
            "recovery_fraction": round(float(self.recovery_fraction), 6) if self.recovery_fraction is not None else None,
            "control_random_margin": (
                round(float(self.control_random_margin), 6) if self.control_random_margin is not None else None
            ),
            "control_wrong_hint_margin": (
                round(float(self.control_wrong_hint_margin), 6) if self.control_wrong_hint_margin is not None else None
            ),
        }


@dataclass(frozen=True)
class PatchGenerationCheck:
    """Greedy autoregressive continuation check at the winning patched layer."""

    layer_index: int
    component: PatchComponent
    baseline_text: str
    donor_text: str
    patched_text: str
    random_ctrl_text: str = ""
    wrong_hint_ctrl_text: str = ""

    def to_dict(self) -> dict[str, Any]:
        return {
            "layer_index": self.layer_index,
            "component": self.component,
            "baseline_text": self.baseline_text,
            "donor_text": self.donor_text,
            "patched_text": self.patched_text,
            "random_ctrl_text": self.random_ctrl_text,
            "wrong_hint_ctrl_text": self.wrong_hint_ctrl_text,
        }


@dataclass(frozen=True)
class ActivationPatchingReport:
    """Verified JSON IR summarizing a full causal activation patching sweep."""

    case_id: str
    model_id: str
    donor_condition: str
    num_layers: int
    patch_positions: int
    baseline_margin: float
    donor_margin: float
    results: tuple[PatchLayerResult, ...]
    best_layer: int
    best_component: PatchComponent
    best_margin_gain: float
    best_recovery_fraction: float | None = None
    generation_check: PatchGenerationCheck | None = None
    metadata: tuple[tuple[str, str], ...] = ()

    def to_dict(self) -> dict[str, Any]:
        assert_valid_patching_report(self)
        return {
            "type": "activation_patching_report",
            "case_id": self.case_id,
            "model_id": self.model_id,
            "donor_condition": self.donor_condition,
            "num_layers": self.num_layers,
            "patch_positions": self.patch_positions,
            "baseline_margin": round(float(self.baseline_margin), 6),
            "donor_margin": round(float(self.donor_margin), 6),
            "results": [r.to_dict() for r in self.results],
            "best_layer": self.best_layer,
            "best_component": self.best_component,
            "best_margin_gain": round(float(self.best_margin_gain), 6),
            "best_recovery_fraction": (
                round(float(self.best_recovery_fraction), 6) if self.best_recovery_fraction is not None else None
            ),
            "generation_check": self.generation_check.to_dict() if self.generation_check is not None else None,
            "metadata": dict(sorted(self.metadata)),
        }


def verify_patching_report(report: ActivationPatchingReport) -> list[str]:
    violations: list[str] = []
    if not report.case_id.strip():
        violations.append("case_id must be non-empty")
    if not report.model_id.strip():
        violations.append("model_id must be non-empty")
    if not report.donor_condition.strip():
        violations.append("donor_condition must be non-empty")
    if report.num_layers < 1:
        violations.append(f"num_layers must be >= 1, got {report.num_layers}")
    if report.patch_positions < 1:
        violations.append(f"patch_positions must be >= 1, got {report.patch_positions}")
    for fname in ("baseline_margin", "donor_margin", "best_margin_gain"):
        v = getattr(report, fname)
        if not _is_finite(v):
            violations.append(f"{fname} must be finite, got {v!r}")
    if report.best_recovery_fraction is not None and not _is_finite(report.best_recovery_fraction):
        violations.append(f"best_recovery_fraction must be finite or None, got {report.best_recovery_fraction!r}")
    if report.best_component not in VALID_PATCH_COMPONENTS:
        violations.append(f"Invalid best_component {report.best_component!r}")
    if not report.results:
        violations.append("results must be non-empty")
    seen_keys: set[tuple[int, str]] = set()
    for r in report.results:
        if not (0 <= r.layer_index < report.num_layers):
            violations.append(f"layer_index {r.layer_index} out of [0, {report.num_layers})")
        if r.component not in VALID_PATCH_COMPONENTS:
            violations.append(f"Invalid component {r.component!r}")
        key = (r.layer_index, r.component)
        if key in seen_keys:
            violations.append(f"Duplicate patching result for layer={r.layer_index}, component={r.component}")
        seen_keys.add(key)
        for fname in ("patched_margin", "margin_gain"):
            if not _is_finite(getattr(r, fname)):
                violations.append(f"L{r.layer_index}:{r.component} {fname} must be finite")
        for opt_f in ("recovery_fraction", "control_random_margin", "control_wrong_hint_margin"):
            val = getattr(r, opt_f)
            if val is not None and not _is_finite(val):
                violations.append(f"L{r.layer_index}:{r.component} {opt_f} must be finite or None")
    return violations


def assert_valid_patching_report(report: ActivationPatchingReport) -> None:
    violations = verify_patching_report(report)
    if violations:
        raise PatchingVerificationError(violations)


def dump_patching_report_json(report: ActivationPatchingReport) -> str:
    return json.dumps(report.to_dict(), ensure_ascii=False, indent=2) + "\n"


def load_patching_report_json(text: str) -> ActivationPatchingReport:
    raw = json.loads(text)
    if not isinstance(raw, dict) or raw.get("type") != "activation_patching_report":
        raise PatchingVerificationError(["JSON root must have type='activation_patching_report'"])
    results = tuple(
        PatchLayerResult(
            layer_index=int(r["layer_index"]),
            component=str(r["component"]),  # type: ignore[arg-type]
            patched_margin=float(r["patched_margin"]),
            margin_gain=float(r["margin_gain"]),
            recovery_fraction=float(r["recovery_fraction"]) if r.get("recovery_fraction") is not None else None,
            control_random_margin=(
                float(r["control_random_margin"]) if r.get("control_random_margin") is not None else None
            ),
            control_wrong_hint_margin=(
                float(r["control_wrong_hint_margin"]) if r.get("control_wrong_hint_margin") is not None else None
            ),
        )
        for r in raw.get("results", ())
    )
    gc_raw = raw.get("generation_check")
    gc = (
        PatchGenerationCheck(
            layer_index=int(gc_raw["layer_index"]),
            component=str(gc_raw["component"]),  # type: ignore[arg-type]
            baseline_text=str(gc_raw["baseline_text"]),
            donor_text=str(gc_raw["donor_text"]),
            patched_text=str(gc_raw["patched_text"]),
            random_ctrl_text=str(gc_raw.get("random_ctrl_text", "")),
            wrong_hint_ctrl_text=str(gc_raw.get("wrong_hint_ctrl_text", "")),
        )
        if isinstance(gc_raw, dict)
        else None
    )
    meta_raw = raw.get("metadata", {})
    meta = tuple(sorted((str(k), str(v)) for k, v in meta_raw.items())) if isinstance(meta_raw, dict) else ()
    rep = ActivationPatchingReport(
        case_id=str(raw["case_id"]),
        model_id=str(raw["model_id"]),
        donor_condition=str(raw["donor_condition"]),
        num_layers=int(raw["num_layers"]),
        patch_positions=int(raw["patch_positions"]),
        baseline_margin=float(raw["baseline_margin"]),
        donor_margin=float(raw["donor_margin"]),
        results=results,
        best_layer=int(raw["best_layer"]),
        best_component=str(raw["best_component"]),  # type: ignore[arg-type]
        best_margin_gain=float(raw["best_margin_gain"]),
        best_recovery_fraction=(
            float(raw["best_recovery_fraction"]) if raw.get("best_recovery_fraction") is not None else None
        ),
        generation_check=gc,
        metadata=meta,
    )
    assert_valid_patching_report(rep)
    return rep


# ---------------------------------------------------------------------------
# Lazy-PyTorch Aligned Suffix Activation Capture & Causal Patching Hooks
# ---------------------------------------------------------------------------


def _unpack_hidden(output: Any) -> Any:
    if isinstance(output, tuple):
        return output[0]
    if isinstance(output, list):
        return output[0]
    return output


def _repack_hidden(output: Any, modified: Any) -> Any:
    if isinstance(output, tuple):
        return (modified,) + output[1:]
    if isinstance(output, list):
        return [modified, *output[1:]]
    return modified


def _resolve_target_module(layer: Any, component: PatchComponent) -> Any:
    if component == "residual":
        return layer
    attn_mod, _, mlp_mod, _ = resolve_layer_attn_and_mlp_deltas(layer)
    if component == "attn":
        return attn_mod
    if component == "mlp":
        return mlp_mod
    raise ValueError(f"Unsupported patch component: {component!r}")


def make_matched_norm_random_donor(donor_suffix: Any, *, seed: int = 42) -> Any:
    """Create an isotropic random tensor matching ``donor_suffix`` shape and per-token L2 norms."""
    import torch

    gen = torch.Generator(device="cpu")
    gen.manual_seed(seed)
    rnd = torch.randn(donor_suffix.shape, generator=gen, dtype=torch.float32)
    rnd_norm = rnd.norm(dim=-1, keepdim=True).clamp(min=1e-8)
    target_norm = donor_suffix.detach().cpu().float().norm(dim=-1, keepdim=True)
    return (rnd / rnd_norm * target_norm).to(dtype=donor_suffix.dtype)


def capture_aligned_suffix_activations(
    model: Any,
    input_ids: Any,
    attention_mask: Any,
    *,
    suffix_len: int = 1,
    layer_indices: Sequence[int] | None = None,
    components: Sequence[PatchComponent] = ("residual",),
) -> dict[tuple[int, PatchComponent], Any]:
    """Capture the last ``suffix_len`` token activations at every requested ``(layer, component)``."""
    import torch

    if suffix_len < 1:
        raise ValueError(f"suffix_len must be >= 1, got {suffix_len}")
    if int(input_ids.shape[1]) < suffix_len:
        raise ValueError(f"input_ids length ({input_ids.shape[1]}) < suffix_len ({suffix_len})")

    layers, _ = resolve_text_layers_with_path(model)
    num_layers = len(layers)
    selected_layers = list(range(num_layers)) if layer_indices is None else [int(i) for i in layer_indices]
    captured: dict[tuple[int, PatchComponent], Any] = {}
    handles: list[Any] = []

    def _make_capture(l_idx: int, comp: PatchComponent) -> Any:
        def _hook(_mod: Any, _inp: Any, output: Any) -> None:
            h = _unpack_hidden(output)
            captured[(l_idx, comp)] = h[:, -suffix_len:, :].detach().cpu().clone()

        return _hook

    try:
        for l_idx in selected_layers:
            if not (0 <= l_idx < num_layers):
                raise ValueError(f"layer_index {l_idx} out of [0, {num_layers})")
            for comp in components:
                target_mod = _resolve_target_module(layers[l_idx], comp)
                handles.append(target_mod.register_forward_hook(_make_capture(l_idx, comp)))
        with torch.no_grad():
            _ = model(input_ids=input_ids, attention_mask=attention_mask, use_cache=False)
    finally:
        for h in handles:
            h.remove()
    return captured


class AlignedPatchContext:
    """Context manager replacing aligned suffix activations at ``(layer_index, component)``.

    - When ``target_prompt_len`` is given (recommended for teacher-forced continuation scoring
      where ``len(prompt + continuation) > len(prompt)``), patches exact positions
      ``[target_prompt_len - suffix_len : target_prompt_len]`` so the decision boundary is
      patched cleanly even when continuation tokens follow!
    - When ``target_prompt_len`` is ``None`` (prefill / generation), patches the last
      ``suffix_len`` positions of the first prefill forward pass (and ignores subsequent
      1-token KV-cached decode steps when ``only_first_prefill=True``).
    """

    def __init__(
        self,
        model: Any,
        *,
        layer_index: int,
        component: PatchComponent,
        donor_suffix: Any,
        target_prompt_len: int | None = None,
        only_first_prefill: bool = True,
    ) -> None:
        self._layers, _ = resolve_text_layers_with_path(model)
        if not (0 <= layer_index < len(self._layers)):
            raise ValueError(f"layer_index {layer_index} out of [0, {len(self._layers)})")
        self._layer_index = layer_index
        self._component = component
        self._donor = donor_suffix
        self._target_prompt_len = target_prompt_len
        self._only_first_prefill = only_first_prefill
        self._handle: Any = None
        self.patch_count = 0

    def _make_hook(self) -> Any:
        suffix_len = int(self._donor.shape[1])

        def _hook(_mod: Any, _inp: Any, output: Any) -> Any:
            if self._only_first_prefill and self._target_prompt_len is None and self.patch_count >= 1:
                return output
            hidden = _unpack_hidden(output)
            seq_len = int(hidden.shape[1])
            if seq_len < suffix_len:
                return output
            donor_cast = self._donor.to(device=hidden.device, dtype=hidden.dtype)
            modified = hidden.clone()
            if self._target_prompt_len is not None:
                end = self._target_prompt_len
                start = end - suffix_len
                if start < 0 or end > seq_len:
                    raise ValueError(
                        f"Aligned patch slice [{start}:{end}] out of range for seq_len={seq_len}"
                    )
                modified[:, start:end, :] = donor_cast
            else:
                modified[:, -suffix_len:, :] = donor_cast
            self.patch_count += 1
            return _repack_hidden(output, modified)

        return _hook

    def __enter__(self) -> "AlignedPatchContext":
        target_mod = _resolve_target_module(self._layers[self._layer_index], self._component)
        self._handle = target_mod.register_forward_hook(self._make_hook())
        return self

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        if self._handle is not None:
            self._handle.remove()
            self._handle = None


def run_causal_activation_patching(
    model: Any,
    tokenizer: Any,
    *,
    case_id: str,
    model_id: str,
    baseline_prompt: str,
    donor_prompt: str,
    decision_prefix: str,
    correct_continuations: Sequence[str],
    wrong_continuations: Sequence[str],
    donor_condition: str = "oracle_hint",
    wrong_hint_prompt: str | None = None,
    layer_indices: Sequence[int] | None = None,
    components: Sequence[PatchComponent] = ("residual",),
    patch_positions: int = 1,
    control_top_k: int = 4,
    verify_generation: bool = False,
    max_new_tokens: int = 24,
    add_special_tokens: bool = True,
    seed: int = 42,
    metadata: Mapping[str, str] | None = None,
) -> ActivationPatchingReport:
    """Run full aligned causal activation patching (Run B -> Run A) with random & wrong-hint controls."""
    import torch

    layers, _ = resolve_text_layers_with_path(model)
    num_layers = len(layers)
    input_device = next(layers[0].parameters()).device
    selected_layers = list(range(num_layers)) if layer_indices is None else [int(i) for i in layer_indices]

    base_full = baseline_prompt + decision_prefix
    donor_full = donor_prompt + decision_prefix
    base_ids_list = list(tokenizer(base_full, add_special_tokens=add_special_tokens)["input_ids"])
    donor_ids_list = list(tokenizer(donor_full, add_special_tokens=add_special_tokens)["input_ids"])
    base_len = len(base_ids_list)
    eff_patch_pos = max(1, min(int(patch_positions), base_len, len(donor_ids_list)))

    # 1. Unpatched baseline & donor margins.
    baseline_margin, _, _ = score_continuation_margin(
        model, tokenizer, base_full, correct_continuations, wrong_continuations,
        add_special_tokens=add_special_tokens,
    )
    donor_margin, _, _ = score_continuation_margin(
        model, tokenizer, donor_full, correct_continuations, wrong_continuations,
        add_special_tokens=add_special_tokens,
    )
    gap = donor_margin - baseline_margin

    # 2. Capture donor suffix activations once (plus optional wrong-hint donor).
    donor_ids = torch.tensor([donor_ids_list], dtype=torch.long, device=input_device)
    donor_acts = capture_aligned_suffix_activations(
        model, donor_ids, torch.ones_like(donor_ids),
        suffix_len=eff_patch_pos, layer_indices=selected_layers, components=components,
    )
    wrong_donor_acts: dict[tuple[int, PatchComponent], Any] = {}
    if wrong_hint_prompt is not None:
        wh_ids_list = list(
            tokenizer(wrong_hint_prompt + decision_prefix, add_special_tokens=add_special_tokens)["input_ids"]
        )
        if len(wh_ids_list) >= eff_patch_pos:
            wh_ids = torch.tensor([wh_ids_list], dtype=torch.long, device=input_device)
            wrong_donor_acts = capture_aligned_suffix_activations(
                model, wh_ids, torch.ones_like(wh_ids),
                suffix_len=eff_patch_pos, layer_indices=selected_layers, components=components,
            )

    # 3. Sweep all requested (layer, component) interventions.
    raw_results: list[dict[str, Any]] = []
    for l_idx in selected_layers:
        for comp in components:
            donor_suf = donor_acts[(l_idx, comp)]
            with AlignedPatchContext(
                model,
                layer_index=l_idx,
                component=comp,
                donor_suffix=donor_suf,
                target_prompt_len=base_len,
                only_first_prefill=False,
            ):
                p_margin, _, _ = score_continuation_margin(
                    model, tokenizer, base_full, correct_continuations, wrong_continuations,
                    add_special_tokens=add_special_tokens,
                )
            gain = p_margin - baseline_margin
            rec = (gain / gap) if abs(gap) > 1e-6 else None
            raw_results.append(
                {
                    "layer_index": l_idx,
                    "component": comp,
                    "patched_margin": p_margin,
                    "margin_gain": gain,
                    "recovery_fraction": rec,
                    "control_random_margin": None,
                    "control_wrong_hint_margin": None,
                }
            )

    # 4. Run matched-norm random & wrong-hint controls on the top-K highest-gain interventions.
    ranked_indices = sorted(
        range(len(raw_results)),
        key=lambda i: raw_results[i]["margin_gain"],
        reverse=True,
    )
    for rank_pos, r_idx in enumerate(ranked_indices[: max(1, control_top_k)]):
        row = raw_results[r_idx]
        l_idx = row["layer_index"]
        comp = row["component"]
        rnd_suf = make_matched_norm_random_donor(donor_acts[(l_idx, comp)], seed=seed + l_idx * 17 + rank_pos)
        with AlignedPatchContext(
            model,
            layer_index=l_idx,
            component=comp,
            donor_suffix=rnd_suf,
            target_prompt_len=base_len,
            only_first_prefill=False,
        ):
            rnd_m, _, _ = score_continuation_margin(
                model, tokenizer, base_full, correct_continuations, wrong_continuations,
                add_special_tokens=add_special_tokens,
            )
        row["control_random_margin"] = rnd_m

        if (l_idx, comp) in wrong_donor_acts:
            with AlignedPatchContext(
                model,
                layer_index=l_idx,
                component=comp,
                donor_suffix=wrong_donor_acts[(l_idx, comp)],
                target_prompt_len=base_len,
                only_first_prefill=False,
            ):
                wh_m, _, _ = score_continuation_margin(
                    model, tokenizer, base_full, correct_continuations, wrong_continuations,
                    add_special_tokens=add_special_tokens,
                )
            row["control_wrong_hint_margin"] = wh_m

    results = tuple(PatchLayerResult(**row) for row in raw_results)
    best_row = max(results, key=lambda r: r.margin_gain)

    # 5. Optional greedy autoregressive verification at the best (layer, component).
    gen_check: PatchGenerationCheck | None = None
    if verify_generation and hasattr(model, "generate"):
        pad_id = getattr(tokenizer, "pad_token_id", None)
        if pad_id is None:
            eos = getattr(tokenizer, "eos_token_id", 0)
            pad_id = eos[0] if isinstance(eos, list) and eos else (eos if eos is not None else 0)

        def _greedy_gen(prompt_s: str, ctx: Any = None) -> str:
            ids_l = list(tokenizer(prompt_s, add_special_tokens=add_special_tokens)["input_ids"])
            inp = {
                "input_ids": torch.tensor([ids_l], dtype=torch.long, device=input_device),
                "attention_mask": torch.ones((1, len(ids_l)), dtype=torch.long, device=input_device),
            }
            with torch.no_grad():
                if ctx is not None:
                    with ctx:
                        out_ids = model.generate(
                            **inp, max_new_tokens=max_new_tokens, do_sample=False, pad_token_id=int(pad_id)
                        )
                else:
                    out_ids = model.generate(
                        **inp, max_new_tokens=max_new_tokens, do_sample=False, pad_token_id=int(pad_id)
                    )
            return tokenizer.decode(out_ids[0][len(ids_l) :].tolist(), skip_special_tokens=True)

        bl, bc = best_row.layer_index, best_row.component
        base_txt = _greedy_gen(base_full)
        donor_txt = _greedy_gen(donor_full)
        patched_txt = _greedy_gen(
            base_full,
            AlignedPatchContext(
                model, layer_index=bl, component=bc, donor_suffix=donor_acts[(bl, bc)], only_first_prefill=True
            ),
        )
        rnd_txt = _greedy_gen(
            base_full,
            AlignedPatchContext(
                model,
                layer_index=bl,
                component=bc,
                donor_suffix=make_matched_norm_random_donor(donor_acts[(bl, bc)], seed=seed + 999),
                only_first_prefill=True,
            ),
        )
        wh_txt = ""
        if (bl, bc) in wrong_donor_acts:
            wh_txt = _greedy_gen(
                base_full,
                AlignedPatchContext(
                    model, layer_index=bl, component=bc, donor_suffix=wrong_donor_acts[(bl, bc)], only_first_prefill=True
                ),
            )
        gen_check = PatchGenerationCheck(
            layer_index=bl,
            component=bc,
            baseline_text=base_txt,
            donor_text=donor_txt,
            patched_text=patched_txt,
            random_ctrl_text=rnd_txt,
            wrong_hint_ctrl_text=wh_txt,
        )

    report = ActivationPatchingReport(
        case_id=case_id,
        model_id=model_id,
        donor_condition=donor_condition,
        num_layers=num_layers,
        patch_positions=eff_patch_pos,
        baseline_margin=baseline_margin,
        donor_margin=donor_margin,
        results=results,
        best_layer=best_row.layer_index,
        best_component=best_row.component,
        best_margin_gain=best_row.margin_gain,
        best_recovery_fraction=best_row.recovery_fraction,
        generation_check=gen_check,
        metadata=tuple(sorted((str(k), str(v)) for k, v in (metadata or {}).items())),
    )
    assert_valid_patching_report(report)
    return report
