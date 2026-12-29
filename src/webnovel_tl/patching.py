"""Phase B0.5 Aligned Causal Activation Patching (Residual / Attention / MLP + Rigorous Controls).

Transplants internal activations from a successful run (``Run B``, e.g. oracle semantic hint
or front-loaded disambiguating clue) into a failing run (``Run A``, ordinary translation) at
**aligned generation-suffix positions** so prompts of completely different lengths can be
patched cleanly without index drift!

Enforces strict causal-interpretation hygiene:
- **Donor eligibility gate (P0):** Recovery fraction is computed ONLY when the baseline fails
  (``baseline_margin < 0``), the donor succeeds (``donor_margin > 0``), and the donor improves
  margin by at least ``min_donor_gain`` (default ``0.5`` nats). Raw margins are always retained,
  and ineligible donors are explicitly classified via ``DonorEligibilityStatus``.
- **Final-layer separation (P1):** Reports ``best_non_final_layer / component`` separately from
  final-layer residual replacement (which trivially overwrites output logits without localizing
  where semantic interpretation was computed).
- **Rigorous controls (P1):**
  - Identity patch sanity check (``Run A -> Run A``, verifying numerical precision ``< 1e-3``).
  - Multi-seed matched-norm isotropic random donor controls (mean & max across seeds).
  - Unrelated valid translation donor control (different Korean scene).
  - Wrong-hint donor control (semantic directionality check).
  - Reverse patching (``Run A -> Run B``, measuring *necessity* / ``reverse_damage_fraction``).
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

DonorEligibilityStatus = Literal[
    "eligible",
    "baseline_not_failing",
    "donor_not_succeeding",
    "insufficient_margin_gain",
]
VALID_DONOR_STATUSES: tuple[DonorEligibilityStatus, ...] = (
    "eligible",
    "baseline_not_failing",
    "donor_not_succeeding",
    "insufficient_margin_gain",
)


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


def classify_donor_eligibility(
    baseline_margin: float,
    donor_margin: float,
    *,
    min_donor_gain: float = 0.5,
) -> tuple[bool, DonorEligibilityStatus]:
    """Check whether a donor run qualifies for meaningful causal recovery measurement.

    Requires:
      1. Confirmed baseline semantic failure (``baseline_margin < 0.0``),
      2. Confirmed donor semantic success (``donor_margin > 0.0``),
      3. Strictly positive margin improvement ``donor_margin - baseline_margin >= min_donor_gain``.
    """
    if min_donor_gain <= 0.0 or not _is_finite(min_donor_gain):
        raise ValueError(f"min_donor_gain must be finite and > 0, got {min_donor_gain!r}")
    if baseline_margin >= 0.0:
        return False, "baseline_not_failing"
    if donor_margin <= 0.0:
        return False, "donor_not_succeeding"
    if (donor_margin - baseline_margin) < min_donor_gain:
        return False, "insufficient_margin_gain"
    return True, "eligible"


# ---------------------------------------------------------------------------
# Explicit Verified JSON IRs (Pure Stdlib)
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class PatchLayerResult:
    """Causal patching score & controls for a single ``(layer_index, component)`` intervention."""

    layer_index: int
    component: PatchComponent
    patched_margin: float
    margin_gain: float
    recovery_fraction: float | None = None
    control_random_mean_margin: float | None = None
    control_random_max_margin: float | None = None
    control_wrong_hint_margin: float | None = None
    control_unrelated_donor_margin: float | None = None
    reverse_patch_margin: float | None = None
    reverse_damage_fraction: float | None = None

    @property
    def control_random_margin(self) -> float | None:
        return self.control_random_mean_margin

    def to_dict(self) -> dict[str, Any]:
        return {
            "layer_index": self.layer_index,
            "component": self.component,
            "patched_margin": round(float(self.patched_margin), 6),
            "margin_gain": round(float(self.margin_gain), 6),
            "recovery_fraction": round(float(self.recovery_fraction), 6) if self.recovery_fraction is not None else None,
            "control_random_mean_margin": (
                round(float(self.control_random_mean_margin), 6)
                if self.control_random_mean_margin is not None
                else None
            ),
            "control_random_max_margin": (
                round(float(self.control_random_max_margin), 6)
                if self.control_random_max_margin is not None
                else None
            ),
            "control_wrong_hint_margin": (
                round(float(self.control_wrong_hint_margin), 6)
                if self.control_wrong_hint_margin is not None
                else None
            ),
            "control_unrelated_donor_margin": (
                round(float(self.control_unrelated_donor_margin), 6)
                if self.control_unrelated_donor_margin is not None
                else None
            ),
            "reverse_patch_margin": (
                round(float(self.reverse_patch_margin), 6) if self.reverse_patch_margin is not None else None
            ),
            "reverse_damage_fraction": (
                round(float(self.reverse_damage_fraction), 6) if self.reverse_damage_fraction is not None else None
            ),
        }


@dataclass(frozen=True)
class PatchGenerationCheck:
    """Greedy autoregressive continuation check at the selected patched layer."""

    layer_index: int
    component: PatchComponent
    baseline_text: str
    donor_text: str
    patched_text: str
    random_ctrl_text: str = ""
    wrong_hint_ctrl_text: str = ""
    unrelated_donor_ctrl_text: str = ""

    def to_dict(self) -> dict[str, Any]:
        return {
            "layer_index": self.layer_index,
            "component": self.component,
            "baseline_text": self.baseline_text,
            "donor_text": self.donor_text,
            "patched_text": self.patched_text,
            "random_ctrl_text": self.random_ctrl_text,
            "wrong_hint_ctrl_text": self.wrong_hint_ctrl_text,
            "unrelated_donor_ctrl_text": self.unrelated_donor_ctrl_text,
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
    donor_eligible: bool
    donor_status: DonorEligibilityStatus
    min_donor_gain: float
    identity_patch_max_abs_err: float
    results: tuple[PatchLayerResult, ...]
    best_layer: int
    best_component: PatchComponent
    best_margin_gain: float
    best_recovery_fraction: float | None = None
    best_non_final_layer: int | None = None
    best_non_final_component: PatchComponent | None = None
    best_non_final_margin_gain: float | None = None
    best_non_final_recovery_fraction: float | None = None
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
            "donor_eligible": bool(self.donor_eligible),
            "donor_status": self.donor_status,
            "min_donor_gain": round(float(self.min_donor_gain), 6),
            "identity_patch_max_abs_err": round(float(self.identity_patch_max_abs_err), 6),
            "results": [r.to_dict() for r in self.results],
            "best_layer": self.best_layer,
            "best_component": self.best_component,
            "best_margin_gain": round(float(self.best_margin_gain), 6),
            "best_recovery_fraction": (
                round(float(self.best_recovery_fraction), 6) if self.best_recovery_fraction is not None else None
            ),
            "best_non_final_layer": self.best_non_final_layer,
            "best_non_final_component": self.best_non_final_component,
            "best_non_final_margin_gain": (
                round(float(self.best_non_final_margin_gain), 6)
                if self.best_non_final_margin_gain is not None
                else None
            ),
            "best_non_final_recovery_fraction": (
                round(float(self.best_non_final_recovery_fraction), 6)
                if self.best_non_final_recovery_fraction is not None
                else None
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
    if report.donor_status not in VALID_DONOR_STATUSES:
        violations.append(f"Invalid donor_status {report.donor_status!r}")
    if report.donor_eligible != (report.donor_status == "eligible"):
        violations.append(
            f"donor_eligible={report.donor_eligible} inconsistent with donor_status={report.donor_status!r}"
        )
    for fname in ("baseline_margin", "donor_margin", "min_donor_gain", "identity_patch_max_abs_err", "best_margin_gain"):
        v = getattr(report, fname)
        if not _is_finite(v):
            violations.append(f"{fname} must be finite, got {v!r}")
    if _is_finite(report.identity_patch_max_abs_err) and report.identity_patch_max_abs_err < 0.0:
        violations.append("identity_patch_max_abs_err must be >= 0")
    if not report.donor_eligible and report.best_recovery_fraction is not None:
        violations.append("best_recovery_fraction must be None when donor_eligible=False")
    if not report.donor_eligible and report.best_non_final_recovery_fraction is not None:
        violations.append("best_non_final_recovery_fraction must be None when donor_eligible=False")
    if report.best_component not in VALID_PATCH_COMPONENTS:
        violations.append(f"Invalid best_component {report.best_component!r}")
    if report.best_non_final_layer is not None and report.best_non_final_component == "residual":
        if report.best_non_final_layer == report.num_layers - 1:
            violations.append("best_non_final_layer cannot be final-layer residual")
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
        if not report.donor_eligible and r.recovery_fraction is not None:
            violations.append(f"L{r.layer_index}:{r.component} recovery_fraction must be None when donor_eligible=False")
        for fname in ("patched_margin", "margin_gain"):
            if not _is_finite(getattr(r, fname)):
                violations.append(f"L{r.layer_index}:{r.component} {fname} must be finite")
        for opt_f in (
            "recovery_fraction",
            "control_random_mean_margin",
            "control_random_max_margin",
            "control_wrong_hint_margin",
            "control_unrelated_donor_margin",
            "reverse_patch_margin",
            "reverse_damage_fraction",
        ):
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
            control_random_mean_margin=(
                float(r["control_random_mean_margin"]) if r.get("control_random_mean_margin") is not None else None
            ),
            control_random_max_margin=(
                float(r["control_random_max_margin"]) if r.get("control_random_max_margin") is not None else None
            ),
            control_wrong_hint_margin=(
                float(r["control_wrong_hint_margin"]) if r.get("control_wrong_hint_margin") is not None else None
            ),
            control_unrelated_donor_margin=(
                float(r["control_unrelated_donor_margin"])
                if r.get("control_unrelated_donor_margin") is not None
                else None
            ),
            reverse_patch_margin=(
                float(r["reverse_patch_margin"]) if r.get("reverse_patch_margin") is not None else None
            ),
            reverse_damage_fraction=(
                float(r["reverse_damage_fraction"]) if r.get("reverse_damage_fraction") is not None else None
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
            unrelated_donor_ctrl_text=str(gc_raw.get("unrelated_donor_ctrl_text", "")),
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
        donor_eligible=bool(raw["donor_eligible"]),
        donor_status=str(raw["donor_status"]),  # type: ignore[arg-type]
        min_donor_gain=float(raw["min_donor_gain"]),
        identity_patch_max_abs_err=float(raw["identity_patch_max_abs_err"]),
        results=results,
        best_layer=int(raw["best_layer"]),
        best_component=str(raw["best_component"]),  # type: ignore[arg-type]
        best_margin_gain=float(raw["best_margin_gain"]),
        best_recovery_fraction=(
            float(raw["best_recovery_fraction"]) if raw.get("best_recovery_fraction") is not None else None
        ),
        best_non_final_layer=(
            int(raw["best_non_final_layer"]) if raw.get("best_non_final_layer") is not None else None
        ),
        best_non_final_component=(
            str(raw["best_non_final_component"]) if raw.get("best_non_final_component") is not None else None  # type: ignore[arg-type]
        ),
        best_non_final_margin_gain=(
            float(raw["best_non_final_margin_gain"]) if raw.get("best_non_final_margin_gain") is not None else None
        ),
        best_non_final_recovery_fraction=(
            float(raw["best_non_final_recovery_fraction"])
            if raw.get("best_non_final_recovery_fraction") is not None
            else None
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
    """Context manager replacing aligned suffix activations at ``(layer_index, component)``."""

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
    unrelated_donor_prompt: str | None = None,
    layer_indices: Sequence[int] | None = None,
    components: Sequence[PatchComponent] = ("residual",),
    patch_positions: int = 1,
    min_donor_gain: float = 0.5,
    control_top_k: int = 4,
    random_control_seeds: Sequence[int] = (101, 202, 303),
    run_reverse_patching: bool = True,
    verify_generation: bool = False,
    max_new_tokens: int = 24,
    add_special_tokens: bool = True,
    strict_boundary: bool = True,
    seed: int = 42,
    metadata: Mapping[str, str] | None = None,
) -> ActivationPatchingReport:
    """Run aligned causal activation patching with eligibility gates, identity check, and controls."""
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
    donor_len = len(donor_ids_list)
    eff_patch_pos = max(1, min(int(patch_positions), base_len, donor_len))

    # 1. Unpatched baseline & donor margins + strict eligibility classification (P0).
    baseline_margin, _, _ = score_continuation_margin(
        model, tokenizer, base_full, correct_continuations, wrong_continuations,
        add_special_tokens=add_special_tokens, strict_boundary=strict_boundary,
    )
    donor_margin, _, _ = score_continuation_margin(
        model, tokenizer, donor_full, correct_continuations, wrong_continuations,
        add_special_tokens=add_special_tokens, strict_boundary=strict_boundary,
    )
    donor_eligible, donor_status = classify_donor_eligibility(
        baseline_margin, donor_margin, min_donor_gain=min_donor_gain
    )
    gap = donor_margin - baseline_margin

    # 2. Capture baseline (for identity sanity check & reverse patching), donor, wrong-hint & unrelated donor.
    base_ids = torch.tensor([base_ids_list], dtype=torch.long, device=input_device)
    base_acts = capture_aligned_suffix_activations(
        model, base_ids, torch.ones_like(base_ids),
        suffix_len=eff_patch_pos, layer_indices=selected_layers, components=components,
    )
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
    unrelated_donor_acts: dict[tuple[int, PatchComponent], Any] = {}
    if unrelated_donor_prompt is not None:
        un_ids_list = list(
            tokenizer(unrelated_donor_prompt + decision_prefix, add_special_tokens=add_special_tokens)["input_ids"]
        )
        if len(un_ids_list) >= eff_patch_pos:
            un_ids = torch.tensor([un_ids_list], dtype=torch.long, device=input_device)
            unrelated_donor_acts = capture_aligned_suffix_activations(
                model, un_ids, torch.ones_like(un_ids),
                suffix_len=eff_patch_pos, layer_indices=selected_layers, components=components,
            )

    # 3. Identity patch numerical sanity check (Run A -> Run A at mid-layer).
    id_layer = selected_layers[len(selected_layers) // 2]
    id_comp = components[0]
    with AlignedPatchContext(
        model,
        layer_index=id_layer,
        component=id_comp,
        donor_suffix=base_acts[(id_layer, id_comp)],
        target_prompt_len=base_len,
        only_first_prefill=False,
    ):
        id_margin, _, _ = score_continuation_margin(
            model, tokenizer, base_full, correct_continuations, wrong_continuations,
            add_special_tokens=add_special_tokens, strict_boundary=strict_boundary,
        )
    identity_err = abs(id_margin - baseline_margin)

    # 4. Sweep all requested (layer, component) forward interventions (Run B -> Run A).
    raw_results: list[dict[str, Any]] = []
    for l_idx in selected_layers:
        for comp in components:
            with AlignedPatchContext(
                model,
                layer_index=l_idx,
                component=comp,
                donor_suffix=donor_acts[(l_idx, comp)],
                target_prompt_len=base_len,
                only_first_prefill=False,
            ):
                p_margin, _, _ = score_continuation_margin(
                    model, tokenizer, base_full, correct_continuations, wrong_continuations,
                    add_special_tokens=add_special_tokens, strict_boundary=strict_boundary,
                )
            gain = p_margin - baseline_margin
            # P0 guard: ONLY compute recovery_fraction when donor is strictly eligible!
            rec = (gain / gap) if donor_eligible else None
            raw_results.append(
                {
                    "layer_index": l_idx,
                    "component": comp,
                    "patched_margin": p_margin,
                    "margin_gain": gain,
                    "recovery_fraction": rec,
                    "control_random_mean_margin": None,
                    "control_random_max_margin": None,
                    "control_wrong_hint_margin": None,
                    "control_unrelated_donor_margin": None,
                    "reverse_patch_margin": None,
                    "reverse_damage_fraction": None,
                }
            )

    # 5. Run controls (multi-seed random, wrong-hint, unrelated-donor, reverse patch) on top-K
    #    non-final AND top-overall interventions so anti-selection-bias controls cover both!
    non_final_indices = [
        i for i, row in enumerate(raw_results)
        if not (row["layer_index"] == num_layers - 1 and row["component"] == "residual")
    ]
    ranked_overall = sorted(range(len(raw_results)), key=lambda i: raw_results[i]["margin_gain"], reverse=True)
    ranked_non_final = sorted(non_final_indices, key=lambda i: raw_results[i]["margin_gain"], reverse=True)

    control_targets: list[int] = []
    for idx in ranked_non_final[: max(1, control_top_k)] + ranked_overall[:2]:
        if idx not in control_targets:
            control_targets.append(idx)

    seeds_tuple = tuple(int(s) for s in random_control_seeds) or (seed,)
    for r_idx in control_targets:
        row = raw_results[r_idx]
        l_idx = row["layer_index"]
        comp = row["component"]

        # Multi-seed matched-norm random donor controls
        rnd_margins: list[float] = []
        for s_off in seeds_tuple:
            rnd_suf = make_matched_norm_random_donor(donor_acts[(l_idx, comp)], seed=seed + l_idx * 31 + s_off)
            with AlignedPatchContext(
                model, layer_index=l_idx, component=comp, donor_suffix=rnd_suf,
                target_prompt_len=base_len, only_first_prefill=False,
            ):
                rm, _, _ = score_continuation_margin(
                    model, tokenizer, base_full, correct_continuations, wrong_continuations,
                    add_special_tokens=add_special_tokens, strict_boundary=strict_boundary,
                )
            rnd_margins.append(rm)
        row["control_random_mean_margin"] = sum(rnd_margins) / len(rnd_margins)
        row["control_random_max_margin"] = max(rnd_margins)

        # Wrong-hint donor control
        if (l_idx, comp) in wrong_donor_acts:
            with AlignedPatchContext(
                model, layer_index=l_idx, component=comp, donor_suffix=wrong_donor_acts[(l_idx, comp)],
                target_prompt_len=base_len, only_first_prefill=False,
            ):
                wh_m, _, _ = score_continuation_margin(
                    model, tokenizer, base_full, correct_continuations, wrong_continuations,
                    add_special_tokens=add_special_tokens, strict_boundary=strict_boundary,
                )
            row["control_wrong_hint_margin"] = wh_m

        # Unrelated valid translation donor control
        if (l_idx, comp) in unrelated_donor_acts:
            with AlignedPatchContext(
                model, layer_index=l_idx, component=comp, donor_suffix=unrelated_donor_acts[(l_idx, comp)],
                target_prompt_len=base_len, only_first_prefill=False,
            ):
                un_m, _, _ = score_continuation_margin(
                    model, tokenizer, base_full, correct_continuations, wrong_continuations,
                    add_special_tokens=add_special_tokens, strict_boundary=strict_boundary,
                )
            row["control_unrelated_donor_margin"] = un_m

        # Reverse patching (Run A -> Run B, failed activation into successful donor: necessity test!)
        if run_reverse_patching:
            with AlignedPatchContext(
                model, layer_index=l_idx, component=comp, donor_suffix=base_acts[(l_idx, comp)],
                target_prompt_len=donor_len, only_first_prefill=False,
            ):
                rev_m, _, _ = score_continuation_margin(
                    model, tokenizer, donor_full, correct_continuations, wrong_continuations,
                    add_special_tokens=add_special_tokens, strict_boundary=strict_boundary,
                )
            row["reverse_patch_margin"] = rev_m
            row["reverse_damage_fraction"] = ((donor_margin - rev_m) / gap) if donor_eligible else None

    results = tuple(PatchLayerResult(**row) for row in raw_results)
    best_row = max(results, key=lambda r: r.margin_gain)
    non_final_results = [
        r for r in results if not (r.layer_index == num_layers - 1 and r.component == "residual")
    ]
    best_nf = max(non_final_results, key=lambda r: r.margin_gain) if non_final_results else None

    # 6. Optional greedy autoregressive verification at the best non-final intervention (preferring
    #    intermediate layers over trivial final-layer logit replacement!).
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

        target_for_gen = best_nf if best_nf is not None else best_row
        bl, bc = target_for_gen.layer_index, target_for_gen.component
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
        wh_txt = (
            _greedy_gen(
                base_full,
                AlignedPatchContext(
                    model, layer_index=bl, component=bc, donor_suffix=wrong_donor_acts[(bl, bc)], only_first_prefill=True
                ),
            )
            if (bl, bc) in wrong_donor_acts
            else ""
        )
        un_txt = (
            _greedy_gen(
                base_full,
                AlignedPatchContext(
                    model, layer_index=bl, component=bc, donor_suffix=unrelated_donor_acts[(bl, bc)], only_first_prefill=True
                ),
            )
            if (bl, bc) in unrelated_donor_acts
            else ""
        )
        gen_check = PatchGenerationCheck(
            layer_index=bl,
            component=bc,
            baseline_text=base_txt,
            donor_text=donor_txt,
            patched_text=patched_txt,
            random_ctrl_text=rnd_txt,
            wrong_hint_ctrl_text=wh_txt,
            unrelated_donor_ctrl_text=un_txt,
        )

    report = ActivationPatchingReport(
        case_id=case_id,
        model_id=model_id,
        donor_condition=donor_condition,
        num_layers=num_layers,
        patch_positions=eff_patch_pos,
        baseline_margin=baseline_margin,
        donor_margin=donor_margin,
        donor_eligible=donor_eligible,
        donor_status=donor_status,
        min_donor_gain=min_donor_gain,
        identity_patch_max_abs_err=identity_err,
        results=results,
        best_layer=best_row.layer_index,
        best_component=best_row.component,
        best_margin_gain=best_row.margin_gain,
        best_recovery_fraction=best_row.recovery_fraction,
        best_non_final_layer=best_nf.layer_index if best_nf is not None else None,
        best_non_final_component=best_nf.component if best_nf is not None else None,
        best_non_final_margin_gain=best_nf.margin_gain if best_nf is not None else None,
        best_non_final_recovery_fraction=best_nf.recovery_fraction if best_nf is not None else None,
        generation_check=gen_check,
        metadata=tuple(sorted((str(k), str(v)) for k, v in (metadata or {}).items())),
    )
    assert_valid_patching_report(report)
    return report
