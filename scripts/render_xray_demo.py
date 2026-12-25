#!/usr/bin/env python3
"""Render a single self-contained, plain-English interactive HTML demo from verified Part 2 IRs.

Zero external CDNs or backend required (GitHub Pages ready). Designed so both newcomers
and mechanistic-interpretability researchers can immediately understand:
1. Plain-English TL;DR banner summarizing the problem, X-Ray, and zero-retraining steering.
2. Interactive Translationese X-Ray with side-by-side Before (Raw Rough MTL) vs. After
   (LLM / Human Reference) comparisons, original Korean context, and plain-English hover verdicts.
3. Live alpha-slider causal steering gallery with clickable presets and control-arm proof.
4. 42-layer OOD Probe AUROC SVG chart + plain-English 3x3 sub-factor cosine matrix.
5. Tiny Top-K SAE monosemantic feature explorer with highlighted trigger tokens.

Privacy guardrail: pass ONLY public/synthetic benchmark passages (never private novels).
"""

from __future__ import annotations

import argparse
import html
import json
import sys
from pathlib import Path
from typing import Any, Mapping, Sequence

_REPO_ROOT = Path(__file__).resolve().parents[1]
_SRC_DIR = _REPO_ROOT / "src"
if str(_SRC_DIR) not in sys.path:
    sys.path.insert(0, str(_SRC_DIR))

from webnovel_tl.circuits import (  # noqa: E402
    CircuitAttributionReport,
    assert_valid_circuit_report,
    load_circuit_report_json,
)
from webnovel_tl.interp import XRayDocument, assert_valid_xray_document, load_xray_json  # noqa: E402
from webnovel_tl.neurons import (  # noqa: E402
    NeuronPoleCatalog,
    assert_valid_neuron_pole_catalog,
    load_neuron_pole_catalog_json,
)
from webnovel_tl.sae import SAEFeatureCatalog, assert_valid_sae_catalog, load_sae_catalog_json  # noqa: E402


def _safe_json_for_script(obj: Any) -> str:
    """Serialize JSON safely for embedding inside an HTML ``<script>`` tag."""
    return (
        json.dumps(obj, ensure_ascii=False)
        .replace("<", "\\u003c")
        .replace(">", "\\u003e")
        .replace("&", "\\u0026")
    )


def _render_probe_svg(layers: Sequence[Mapping[str, Any]]) -> str:
    """Render an inline responsive SVG chart of layer-by-layer probe AUROC."""
    if not layers:
        return ""
    width, height = 760, 270
    pad_l, pad_r, pad_t, pad_b = 56, 24, 24, 42
    plot_w = width - pad_l - pad_r
    plot_h = height - pad_t - pad_b
    max_layer = max(1, len(layers) - 1)

    def _x(idx: int) -> float:
        return pad_l + (idx / max_layer) * plot_w

    def _y(auroc: float) -> float:
        clamped = max(0.45, min(1.0, auroc))
        return pad_t + (1.0 - (clamped - 0.45) / 0.55) * plot_h

    probe_pts = " ".join(
        f"{_x(i):.1f},{_y(float(row.get('selection_auroc', row.get('probe_eval_auroc') or 0.5))):.1f}"
        for i, row in enumerate(layers)
    )
    caa_pts = " ".join(
        f"{_x(i):.1f},{_y(float(row.get('caa_eval_auroc') or 0.5)):.1f}"
        for i, row in enumerate(layers)
    )
    grid_lines = []
    for tick in (0.5, 0.6, 0.7, 0.8, 0.9, 1.0):
        yy = _y(tick)
        label = "0.5 (random)" if tick == 0.5 else f"{tick:.1f}"
        grid_lines.append(
            f'<line x1="{pad_l}" y1="{yy:.1f}" x2="{width - pad_r}" y2="{yy:.1f}" '
            f'stroke="#2a3142" stroke-dasharray="3,4" />'
            f'<text x="{pad_l - 8}" y="{yy + 4:.1f}" text-anchor="end" fill="#94a3b8" font-size="10.5">{label}</text>'
        )

    best_idx = max(
        range(len(layers)),
        key=lambda i: float(layers[i].get("selection_auroc", layers[i].get("probe_eval_auroc") or 0.0)),
    )
    best_val = float(
        layers[best_idx].get("selection_auroc", layers[best_idx].get("probe_eval_auroc") or 0.5)
    )
    bx, by = _x(best_idx), _y(best_val)

    return (
        f'<svg viewBox="0 0 {width} {height}" class="auroc-svg" role="img" aria-label="Layer AUROC sweep">'
        + "".join(grid_lines)
        + f'<polyline fill="none" stroke="#60a5fa" stroke-width="2" stroke-dasharray="5,4" points="{caa_pts}" />'
        + f'<polyline fill="none" stroke="#34d399" stroke-width="2.6" points="{probe_pts}" />'
        + f'<circle cx="{bx:.1f}" cy="{by:.1f}" r="5.5" fill="#f59e0b" stroke="#0f172a" stroke-width="2" />'
        + f'<text x="{min(width - 170, bx + 10):.1f}" y="{max(22, by - 8):.1f}" fill="#fbbf24" font-size="12" font-weight="600">'
        + f"Peak Layer L{best_idx} (AUROC {best_val:.3f})</text>"
        + f'<text x="{pad_l + plot_w / 2:.1f}" y="{height - 10}" text-anchor="middle" fill="#94a3b8" font-size="12">'
        + f"Model Layer Depth (Layer 0 = Input Words &rarr; Layer {len(layers) - 1} = Final Output)</text>"
        + "</svg>"
    )


def _render_dpo_shift_svgs(
    e4b_shift: Mapping[str, Any] | None,
    m12_shift: Mapping[str, Any] | None,
) -> tuple[str, str]:
    """Render side-by-side E4B (42L) vs 12B (48L) Stage 3 DPO shift & rotation SVGs."""
    if not e4b_shift or not m12_shift:
        return "", ""
    e_layers = list(e4b_shift.get("layers", ()))
    m_layers = list(m12_shift.get("layers", ()))
    if not e_layers or not m_layers:
        return "", ""

    w, h = 760, 260
    pl, pr, pt, pb = 56, 24, 24, 42
    pw, ph = w - pl - pr, h - pt - pb

    def _x(dep: float) -> float:
        return pl + max(0.0, min(1.0, dep)) * pw

    # Chart 1: Δh_dpo projection onto idiom_calque across normalized depth (0% -> 100%)
    y_min1, y_max1 = -2.5, 4.2
    def _y1(v: float) -> float:
        clamped = max(y_min1, min(y_max1, v))
        return pt + (1.0 - (clamped - y_min1) / (y_max1 - y_min1)) * ph

    e_pts1 = " ".join(f"{_x(float(r['depth_frac'])):.1f},{_y1(float(r['dh_prompt_proj']['idiom_calque'])):.1f}" for r in e_layers)
    m_pts1 = " ".join(f"{_x(float(r['depth_frac'])):.1f},{_y1(float(r['dh_prompt_proj']['idiom_calque'])):.1f}" for r in m_layers)
    grid1 = []
    for tick in (-2.0, -1.0, 0.0, 1.0, 2.0, 3.0, 4.0):
        yy = _y1(tick)
        sw = "1.5" if tick == 0.0 else "1"
        sc = "#64748b" if tick == 0.0 else "#2a3142"
        da = "" if tick == 0.0 else ' stroke-dasharray="3,4"'
        grid1.append(
            f'<line x1="{pl}" y1="{yy:.1f}" x2="{w - pr}" y2="{yy:.1f}" stroke="{sc}" stroke-width="{sw}"{da} />'
            f'<text x="{pl - 8}" y="{yy + 4:.1f}" text-anchor="end" fill="#94a3b8" font-size="10.5">{tick:+.0f}</text>'
        )
    svg_proj = (
        f'<svg viewBox="0 0 {w} {h}" class="auroc-svg" role="img" aria-label="DPO Idiom Shift by Depth">'
        + "".join(grid1)
        + f'<polyline fill="none" stroke="#f87171" stroke-width="2.4" points="{e_pts1}" />'
        + f'<polyline fill="none" stroke="#34d399" stroke-width="2.6" points="{m_pts1}" />'
        + f'<text x="{pl + 10}" y="{pt + 14}" fill="#34d399" font-size="11.5" font-weight="600">&mdash; Gemma-4-12B DPO (48L): upper-30% mean +1.44 (peak +3.93 @ L39)</text>'
        + f'<text x="{pl + 10}" y="{pt + 30}" fill="#f87171" font-size="11.5" font-weight="600">&mdash; Gemma-4-E4B DPO (42L): upper-30% mean &minus;0.42 (overall &minus;1.77)</text>'
        + f'<text x="{pl + pw / 2:.1f}" y="{h - 10}" text-anchor="middle" fill="#94a3b8" font-size="11.5">'
        + 'Normalized Layer Depth (0% = Input &rarr; 100% = Output) &middot; Residual Shift &Delta;h_dpo &middot; v_idiom</text></svg>'
    )

    # Chart 2: Subspace Rotation cos(v_base, v_dpo) on idiom_calque across normalized depth
    y_min2, y_max2 = 0.25, 1.02
    def _y2(v: float) -> float:
        clamped = max(y_min2, min(y_max2, v))
        return pt + (1.0 - (clamped - y_min2) / (y_max2 - y_min2)) * ph

    e_pts2 = " ".join(f"{_x(float(r['depth_frac'])):.1f},{_y2(float(r['cos_base_dpo']['idiom_calque'])):.1f}" for r in e_layers)
    m_pts2 = " ".join(f"{_x(float(r['depth_frac'])):.1f},{_y2(float(r['cos_base_dpo']['idiom_calque'])):.1f}" for r in m_layers)
    grid2 = []
    for tick in (0.3, 0.5, 0.7, 0.9, 1.0):
        yy = _y2(tick)
        grid2.append(
            f'<line x1="{pl}" y1="{yy:.1f}" x2="{w - pr}" y2="{yy:.1f}" stroke="#2a3142" stroke-dasharray="3,4" />'
            f'<text x="{pl - 8}" y="{yy + 4:.1f}" text-anchor="end" fill="#94a3b8" font-size="10.5">{tick:.1f}</text>'
        )
    svg_rot = (
        f'<svg viewBox="0 0 {w} {h}" class="auroc-svg" role="img" aria-label="DPO Subspace Rotation by Depth">'
        + "".join(grid2)
        + f'<polyline fill="none" stroke="#f87171" stroke-width="2.4" stroke-dasharray="5,4" points="{e_pts2}" />'
        + f'<polyline fill="none" stroke="#60a5fa" stroke-width="2.6" points="{m_pts2}" />'
        + f'<text x="{pl + 10}" y="{h - 52}" fill="#60a5fa" font-size="11.5" font-weight="600">&mdash; 12B DPO deeply rotates middle/upper idiom space (min cos = 0.349 @ L30)</text>'
        + f'<text x="{pl + 10}" y="{h - 68}" fill="#f87171" font-size="11.5" font-weight="600">- - E4B DPO stays unrotated (min cos = 0.915 @ L18; L11 = 0.995)</text>'
        + f'<text x="{pl + pw / 2:.1f}" y="{h - 10}" text-anchor="middle" fill="#94a3b8" font-size="11.5">'
        + 'Normalized Layer Depth (0% &rarr; 100%) &middot; Subspace Alignment cos(v_base, v_dpo)</text></svg>'
    )
    return svg_proj, svg_rot


def render_xray_demo_html(
    *,
    title: str,
    xray_docs: Sequence[XRayDocument],
    xray_groups: Sequence[Mapping[str, Any]] = (),
    alpha_gallery: Sequence[Mapping[str, Any]] = (),
    probe_sweep: Mapping[str, Any] | None = None,
    sae_catalog: SAEFeatureCatalog | None = None,
    neuron_catalogs: Sequence[NeuronPoleCatalog] = (),
    tail_kl_reports: Sequence[Mapping[str, Any]] = (),
    neuron_eval_stress: Mapping[str, Any] | None = None,
    neuron_eval_continuity: Mapping[str, Any] | None = None,
    circuit_reports: Sequence[CircuitAttributionReport] = (),
    combo_eval_stress: Mapping[str, Any] | None = None,
    combo_eval_continuity: Mapping[str, Any] | None = None,
    dpo_shift_e4b: Mapping[str, Any] | None = None,
    dpo_shift_12b: Mapping[str, Any] | None = None,
    dpo_gate_summary: Mapping[str, Any] | None = None,
    exp7_summary: Mapping[str, Any] | None = None,
    repo_url: str = "https://github.com/lennytheworm12/webnovel-mtl-interp",
) -> str:
    """Build a complete self-contained HTML string from verified interpretability artifacts."""
    if not xray_docs:
        raise ValueError("xray_docs must contain at least one XRayDocument")
    for doc in xray_docs:
        assert_valid_xray_document(doc)
    if sae_catalog is not None:
        assert_valid_sae_catalog(sae_catalog)
    for ncat in neuron_catalogs:
        assert_valid_neuron_pole_catalog(ncat)
    for crep in circuit_reports:
        assert_valid_circuit_report(crep)

    # Auto-synthesize simple single-document groups when explicit Before/After groups aren't supplied.
    resolved_groups: list[dict[str, Any]]
    if xray_groups:
        resolved_groups = [dict(g) for g in xray_groups]
    else:
        resolved_groups = [
            {
                "id": doc.doc_id,
                "title": doc.doc_id,
                "raw_ko": "",
                "note": "",
                "cards": [
                    {
                        "badge": doc.direction_label,
                        "badge_kind": "mtl" if doc.mean_stiffness > 0 else "good",
                        "doc_id": doc.doc_id,
                    }
                ],
            }
            for doc in xray_docs
        ]

    def _compact_neuron_catalog(ncat: NeuronPoleCatalog, per_pol: int = 8) -> dict[str, Any]:
        stiff = [p.to_dict() for p in ncat.poles if p.polarity == "stiff_mtl"][:per_pol]
        good = [p.to_dict() for p in ncat.poles if p.polarity == "natural_prose"][:per_pol]
        return {
            "layer_index": ncat.layer_index,
            "mlp_dim": ncat.mlp_dim,
            "sparse_eval_curve": [pt.to_dict() for pt in ncat.sparse_eval_curve],
            "poles": stiff + good,
        }

    def _compact_eval_tracks(raw_eval: Mapping[str, Any] | None) -> list[dict[str, Any]]:
        if not raw_eval:
            return []
        rows = []
        for tr in raw_eval.get("tracks", ()):
            lbl = str(tr.get("label", ""))
            if lbl == "mtl":
                continue
            rub = tr.get("rubric") or {}
            pw = tr.get("pairwise") or {}
            rows.append(
                {
                    "label": lbl,
                    "judge": rub.get("judge_score"),
                    "fluency": rub.get("english_fluency"),
                    "voice": rub.get("dialogue_voice"),
                    "idiom": rub.get("idiom_fidelity"),
                    "continuity": rub.get("cross_chunk_continuity"),
                    "no_omit": rub.get("no_omission_hallucination"),
                    "win_rate": pw.get("win_rate"),
                    "ci_low": pw.get("ci_low"),
                    "ci_high": pw.get("ci_high"),
                }
            )
        return rows

    payload = {
        "xray_docs": {d.doc_id: d.to_dict() for d in xray_docs},
        "xray_groups": resolved_groups,
        "alpha_gallery": list(alpha_gallery),
        "cosine_matrix": (probe_sweep or {}).get("subfactor_cosine_matrix", {}),
        "sae_features": [f.to_dict() for f in sae_catalog.features] if sae_catalog else [],
        "sae_training": sae_catalog.training.to_dict() if sae_catalog else None,
        "neuron_catalogs": [_compact_neuron_catalog(nc) for nc in neuron_catalogs],
        "tail_kl": [dict(k) for k in tail_kl_reports],
        "neuron_eval": {
            "stress": _compact_eval_tracks(neuron_eval_stress),
            "continuity": _compact_eval_tracks(neuron_eval_continuity),
        },
        "circuit_reports": [cr.to_dict() for cr in circuit_reports],
        "combo_eval": {
            "stress": _compact_eval_tracks(combo_eval_stress),
            "continuity": _compact_eval_tracks(combo_eval_continuity),
        },
        "exp7_summary": dict(exp7_summary) if exp7_summary else None,
    }
    probe_svg = _render_probe_svg((probe_sweep or {}).get("layers", ()))
    escaped_title = html.escape(title)
    escaped_repo = html.escape(repo_url)
    data_json = _safe_json_for_script(payload)

    probe_section = (
        f"""
    <section class="card" id="probe-section">
      <div class="sec-kicker">Step 3 &middot; Where Inside the Brain Does This Happen?</div>
      <h2>Layer-by-Layer Detection &amp; Orthogonal Sub-Circuits</h2>
      <p class="sub">
        We tested every layer of <strong>Gemma-4-E4B-it</strong> (42 layers total) to see how accurately a single linear compass
        separates stiff MTL from natural prose on <strong>unseen books</strong>.
        <span class="leg-inline"><span class="dot green"></span>Solid green: Unseen OOD Probe AUROC</span>
        <span class="leg-inline"><span class="dot blue"></span>Dashed blue: Contrastive Mean-Diff Eval AUROC</span>
      </p>
      {probe_svg}
      <div class="callout">
        <strong>Surprise discovery (table below):</strong> "Translationese" isn't one single knob.
        <strong>Literal Idioms / Calques</strong> and <strong>Robotic Dialogue / Honorifics</strong> have only
        <strong>0.082 cosine similarity</strong> at Layer 10&mdash;meaning they are nearly perpendicular circuits inside the model.
        That explains why rough MTL repair can make sentences grammatically smooth while still leaving character dialogue flat!
      </div>
      <div id="cosine-wrap"></div>
    </section>"""
        if probe_svg
        else ""
    )

    gallery_section = (
        """
    <section class="card" id="slider-section">
      <div class="sec-kicker">Step 2 &middot; Does This Direction Actually Control How the Model Writes?</div>
      <h2>Live Causal Steering (&alpha;-Slider Gallery &mdash; Zero Retraining!)</h2>
      <p class="sub">
        Instead of changing any model weights, we simply <strong>add a tiny nudge along our Layer 11 direction while the model writes each word</strong>.
        Drag left (<strong>&alpha; &lt; 0</strong>) to inject stiff MTL habits; drag right (<strong>&alpha; &gt; 0</strong>) to steer them out.
      </p>
      <div class="controls">
        <label class="field">Choose Example Passage
          <select id="gallery-select"></select>
        </label>
      </div>
      <div class="preset-row" id="preset-row"></div>
      <div class="slider-wrap">
        <div class="slider-head">
          <span>&larr; Force Stiff MTL</span>
          <strong id="alpha-badge"></strong>
          <span>Natural Literary Prose &rarr;</span>
        </div>
        <input id="alpha-slider" type="range" min="0" max="0" step="1" value="0" />
      </div>
      <div class="compare-stack">
        <div class="source-box" id="gallery-source"></div>
        <div class="output-box">
          <div class="box-label" id="gallery-out-label">Model Output</div>
          <div id="gallery-output"></div>
        </div>
      </div>
      <div class="metrics-row" id="gallery-metrics"></div>
      <div class="proof-strip">
        <div class="proof-item bad"><strong>Controls Failed as Expected:</strong> Negative steering (&alpha;=-0.10) dropped win rate to <strong>35.3%</strong> (Stress) / <strong>27.2%</strong> (Continuity); a random vector of the exact same size crashed to <strong>24.9% / 34.4%</strong>.</div>
        <div class="proof-item good"><strong>Steered Winners (0 weight updates):</strong> <strong>L11 &alpha;=+0.12</strong> hit <strong>57.9%</strong> win on Stress (+0.60 Voice, 0 hard leaks) &amp; <strong>66.8%</strong> win on unseen 48-line Continuity (all 4 rubric scores up). <strong>L26 &alpha;=+0.06</strong> hit <strong>66.95</strong> Judge (matching 12B!).</div>
      </div>
    </section>"""
        if alpha_gallery
        else ""
    )

    sae_section = (
        """
    <section class="card" id="sae-section">
      <div class="sec-kicker">Step 4 &middot; Zooming Into Individual Sparse Features</div>
      <h2>Tiny Top-K Sparse Autoencoder (Layer 11 Feature Explorer)</h2>
      <p class="sub">
        We trained a Top-K Sparse Autoencoder on 80,000 Layer-11 tokens to break activations into 10,240 interpretable "micro-features"
        (only 32 active per token), then ranked which features fire selectively on <strong>stiff MTL</strong> vs. <strong>natural English prose</strong>.
        The highlighted word is the exact token that made that feature fire.
      </p>
      <p class="sae-meta-pill" id="sae-meta"></p>
      <div class="sae-tabs">
        <button class="tab active" data-pol="stiff_mtl">Stiff MTL Features (Fire on Calques &amp; Leaks)</button>
        <button class="tab" data-pol="natural_prose">Natural Prose Features (Fire on Fluent Fiction)</button>
      </div>
      <div id="sae-list"></div>
    </section>"""
        if sae_catalog is not None
        else ""
    )

    dpo_svg_proj, dpo_svg_rot = _render_dpo_shift_svgs(dpo_shift_e4b, dpo_shift_12b)
    dpo_gate_tables = ""
    if dpo_gate_summary:
        parts = []
        for m in dpo_gate_summary.get("models", ()):
            rows_html = []
            for r in m.get("rows", ()):
                d_dpo = float(r["steered"]) - float(r["dpo"])
                d_rnd = float(r["steered"]) - float(r["rand_ctrl"])
                cls = ' class="winner"' if (d_dpo > 0.2 and d_rnd > 0.5) else ""
                rows_html.append(
                    f"<tr{cls}><td><strong>{html.escape(str(r['suite']))}</strong></td>"
                    f"<td>{r['base']:.2f}</td><td>{r['dpo']:.2f}</td>"
                    f"<td><strong>{r['steered']:.2f}</strong> ({r['steered_win']:.1f}%)</td>"
                    f"<td>{r['rand_ctrl']:.2f} ({r['rand_win']:.1f}%)</td>"
                    f"<td>{d_dpo:+.2f}</td><td><strong>{d_rnd:+.2f}</strong></td></tr>"
                )
            avg = m["avg_4suite"]
            cls_avg = ' class="winner"' if avg["delta_vs_rand"] > 1.0 else ' class="base-row"'
            rows_html.append(
                f"<tr{cls_avg}><td><strong>4-Suite Avg (232 segs)</strong></td>"
                f"<td><strong>{avg['base']:.2f}</strong></td><td><strong>{avg['dpo']:.2f}</strong></td>"
                f"<td><strong>{avg['steered']:.2f}</strong></td><td><strong>{avg['rand_ctrl']:.2f}</strong></td>"
                f"<td><strong>{avg['delta_vs_dpo']:+.2f}</strong></td><td><strong>{avg['delta_vs_rand']:+.2f}</strong></td></tr>"
            )
            parts.append(
                f'<h3 style="margin:14px 0 6px;font-size:1.0rem;">{html.escape(str(m["label"]))} '
                f'&mdash; Frozen Recipe: <code>{html.escape(str(m["frozen_recipe"]))}</code></h3>'
                f'<div class="table-scroll"><table class="showdown">'
                f'<tr><th>Suite (Segments, Split)</th><th>Base</th><th>DPO (0.0)</th><th>Frozen Steered (Win%)</th><th>Equal-Norm RandCtrl (Win%)</th><th>&Delta; vs DPO</th><th>&Delta; vs RandCtrl</th></tr>'
                + "".join(rows_html)
                + "</table></div>"
            )
        dpo_gate_tables = "".join(parts)

    exp7_section = (
        """
    <section class="card" id="exp7-section">
      <div class="sec-kicker">Step 8 &middot; Experiment 7 (arXiv:2505.16612): State-Dependent LoReFT vs. Sparse SAE Steering vs. 20-Shot Prompting</div>
      <h2>Can Dynamic Steering Beat 20-Shot Prompting on Post-Trained Stage 3 DPO R2 Models?</h2>
      <p class="sub">
        Following <a href="https://arxiv.org/abs/2505.16612" target="_blank" rel="noopener">Scalena et al. (2025, arXiv:2505.16612)</a>,
        we ran a 7-arm apples-to-apples showdown across <strong>232 segments (160 strictly blind OOD)</strong> on both
        <code>Gemma-4-E4B-it R2 DPO</code> (<code>L11+L26</code>) and <code>Gemma-4-12B-it R2 DPO</code> (<code>L9+L36</code>):
        unsteered baseline, zero-leakage <strong>20-Shot Direct / Contrastive Prompting</strong>, residual-preserving
        <strong>Sparse SAE Latent Steering</strong> (<code>AblateStiff</code>, <code>DualSteer</code>, equal-sparsity <code>RandCtrl</code>),
        and state-dependent <strong>QR-orthonormalized LoReFT</strong> (<code>rank=8</code>, frozen DPO weights, <code>1.0&times;</code> prompt tokens).
      </p>
      <div class="proof-strip" style="margin-bottom:14px">
        <div class="proof-item good">
          <strong>E4B R2 DPO (Under-Shifted Upper Layers &rarr; Dynamic Steering Shines):</strong>
          <code>LoReFT</code> (<code>81.9K</code> params, <code>1.0&times;</code> tokens) wins <strong>#1 Blind OOD (64.98, +1.60)</strong>,
          <strong>#1 Pairwise Win% (57.9%)</strong>, and <strong>#1 Fluency (3.91; 4.11 on OOD Idiom)</strong>&mdash;beating 20-Shot at 1/6th the prompt tokens!
          Because single-sentence LoReFT over-rewrote multi-chunk Continuity (<code>55.56</code>), strictly subtractive <code>SAE_AblateStiff</code> cleanly complements it as <strong>#1 Continuity (68.75, +1.95)</strong> &amp; <strong>#1 Drama (67.79, +1.28)</strong>.
        </div>
        <div class="proof-item bad">
          <strong>12B R2 DPO (Deeply Rotated Manifold &rarr; Only Subtractive SAE &amp; Prompting Stay Safe):</strong>
          On saturated 12B R2, uncapped additive/learned pushes destabilize generation (<code>SAE_DualSteer 14.59</code>, 4-epoch <code>L9 LoReFT 43.55</code>).
          Only <strong>scale-safe subtractive <code>SAE_AblateStiff</code></strong> stays <code>warn=0</code> everywhere (<strong>72.04</strong> 4-Suite Avg, <strong>+1.12</strong> vs RandCtrl; <strong>+2.63</strong> vs RandCtrl on Blind OOD!) alongside <strong>20-Shot Prompting</strong> (<code>72.34</code> Direct / <code>74.64</code> Contrastive Drama at <code>3.8&ndash;5.4&times;</code> tokens).
        </div>
      </div>
      <div class="kl-grid" id="exp7-meta-grid"></div>
      <div class="sae-tabs" id="exp7-model-tabs"></div>
      <div class="table-scroll"><table class="showdown" id="exp7-showdown-tbl"></table></div>
      <p class="sub" style="margin-top:8px;margin-bottom:0;font-size:0.83rem;">
        <strong>Inverted LoReFT Layer Asymmetry:</strong> On E4B R2 (under-shifted upper layers), LoReFT learned 17&times; heavier edits at <code>L26</code> (<code>35.30</code>) than <code>L11</code> (<code>2.04</code>).
        On 12B R2 (already DPO-rotated upper layers), it inverted to a tiny, +14% stiff-selective touch at <code>L36</code> (<code>0.82</code> fluent vs <code>0.93</code> stiff, ratio <code>1.140</code>) and <code>4.80</code> at early <code>L9</code> (which triggered sporadic casing/spacing drift on 12B).
      </p>
    </section>"""
        if exp7_summary
        else ""
    )

    dpo_section = (
        f"""
    <section class="card" id="dpo-section">
      <div class="sec-kicker">Step 7 &middot; Stage 3 DPO Subspace Shift (E4B 42L vs. 12B 48L) &amp; Anti-Overfitting OOD Gate</div>
      <h2>How Does DPO Change the Circuit &mdash; and When Does Constant Steering Stop Helping?</h2>
      <p class="sub">
        We swept all <strong>42 layers</strong> of fine-tuned <code>Gemma-4-E4B-it Stage 3 DPO</code> and all <strong>48 layers</strong> of
        <code>Gemma-4-12B-it Stage 3 DPO</code> toggling <code>disable_adapter()</code>, then ran a critic-proof anti-overfitting test:
        freeze <strong>one</strong> steering recipe from dev (Stress + Continuity) and evaluate it + an <strong>equal-norm random vector</strong>
        on <strong>160 strictly unseen blind OOD segments</strong> (<code>OOD Idiom</code> + <code>AIHub Drama</code>).
      </p>
      <div class="proof-strip" style="margin-bottom:14px">
        <div class="proof-item good">
          <strong>Why 12B DPO Crushed E4B DPO Internally:</strong>
          In the upper 30% of layers, <code>12B DPO</code> deeply rotated its idiom subspace (<code>min cos = 0.349 @ L30</code>) and pushed
          residual prompts <strong>massively positive</strong> (<code>mean +1.44</code>, peak <code>+3.93 @ L39</code>).
          By contrast, <code>E4B DPO</code> barely rotated (<code>min cos = 0.915</code>) and shifted the upper 30% <strong>negative</strong> (<code>mean &minus;1.77</code> overall), leaving wide steering headroom!
        </div>
        <div class="proof-item good">
          <strong>Three-Regime Scaling Law (Honest Control Proof):</strong>
          Constant CAA steering gives massive causal lift on <strong>Base E4B</strong> (<code>+13&ndash;20 pts</code> over RandCtrl),
          still delivers <strong>+4.78 pts over RandCtrl</strong> (<code>+1.15</code> over unsteered DPO) on <strong>E4B DPO</strong> across 232 segments,
          and <strong>saturates into noise on 12B DPO</strong> (<code>71.80</code> vs. <code>72.31</code> RandCtrl) once DPO absorbs the linear style axis&mdash;directly motivating input-dependent <strong>LoReFT</strong>!
        </div>
      </div>
      <div style="margin-bottom:12px;">{dpo_svg_proj}</div>
      <div style="margin-bottom:14px;">{dpo_svg_rot}</div>
      {dpo_gate_tables}
    </section>"""
        if (dpo_svg_proj or dpo_gate_tables)
        else ""
    )

    circuit_section = (
        """
    <section class="card" id="circuit-section">
      <div class="sec-kicker">Step 6 &middot; Inside the Circuit: Attention vs. MLPs &amp; Independent Multi-Knob Steering</div>
      <h2>Who Writes Style vs. MTL Anchoring &mdash; and Can We Stack Independent Knobs?</h2>
      <p class="sub">
        We decomposed Gemma-4&rsquo;s residual updates into <strong>Attention blocks</strong>, individual <strong>Attention Heads</strong>,
        and <strong>MLP blocks</strong> across layers, then tested steering our orthogonal sub-factor knobs
        (<code>Dialogue</code>, <code>Idiom</code>, <code>Syntax</code>) individually and stacked across Layers 11 &amp; 26 simultaneously.
      </p>
      <div class="proof-strip" style="margin-bottom:14px">
        <div class="proof-item good">
          <strong>Two Distinct Circuits Found:</strong>
          Reading/transforming prose style is <strong>75%&ndash;85% MLP-driven</strong> (peaking in <code>L8&ndash;L11</code> MLPs and a massive single-layer spike at <strong><code>L23 MLP (+10.21)</code></strong>).
          By contrast, live <strong>MTL Anchoring</strong> (when rough MTL sits in a Bilingual Repair prompt) flips completely to <strong>Attention (<code>+3.80</code> Attn vs. <code>&minus;0.24</code> MLP)</strong>, led by early copying heads <code>L0.H7</code>, <code>L0.H5</code>, and <code>L10.H2</code>!
        </div>
        <div class="proof-item good">
          <strong>Causal Double Dissociation &amp; New Records (0 Retraining!):</strong>
          Steering only <code>L11 Dialogue</code> jumps Voice <strong>+0.56</strong> without touching Idiom and sets a new unseen Continuity record (<strong>62.52</strong> Judge, <strong>67.4%</strong> win).
          Stacking orthogonal knobs (<code>L11 Dial + L26 Idiom</code>) hits an all-time <strong>3.82 Voice</strong> on Stress &amp; <strong>68.2% win</strong> on Continuity&mdash;and <strong>Bi-Repair + Orthogonal Combo</strong> surges to <strong>66.71 Judge / 3.88 Fluency / 3.19 Voice</strong>, defeating MTL Anchoring!
        </div>
      </div>
      <div class="sae-tabs" id="circuit-view-tabs"></div>
      <div id="circuit-svg-wrap" style="margin-bottom:10px;"></div>
      <div class="ll-row" id="circuit-heads-row" style="margin-bottom:16px;"></div>
      <h3 style="margin:14px 0 6px;font-size:1.02rem;">Sub-Factor &amp; Multi-Layer Combo Steering Scoreboard (<code>gemini-decision-2</code>)</h3>
      <div class="sae-tabs" id="combo-eval-tabs">
        <button class="tab active" data-csuite="stress">Stress Showdown (24 segs + Bilingual Repair)</button>
        <button class="tab" data-csuite="continuity">Unseen Continuity Showdown (48 segs)</button>
      </div>
      <div class="table-scroll"><table class="showdown" id="combo-showdown-tbl"></table></div>
    </section>"""
        if circuit_reports
        else ""
    )
    neuron_section = (
        """
    <section class="card" id="neuron-section">
      <div class="sec-kicker">Step 5 &middot; Empirical Showdown: Goodfire (&ldquo;Neurons Are Clean&rdquo;) vs. Leo Gao (SAE / Superposition)</div>
      <h2>Raw Gated-MLP Neuron-Poles vs. Top-K SAE vs. Dense CAA</h2>
      <p class="sub">
        Do we even need an SAE or dense residual vector, or do native gated-MLP <strong>neuron-poles</strong>
        (<code>+pole</code> / <code>&minus;pole</code> right before <code>mlp.down_proj</code>) already cleanly separate and control translationese?
        We tested <strong>20,480 raw neuron-poles</strong> on Layers 11 &amp; 26 head-to-head against our SAE and Dense CAA on the exact same <code>gemini-decision-2</code> benchmarks.
      </p>
      <div class="proof-strip" style="margin-bottom:14px">
        <div class="proof-item good">
          <strong>Where Goodfire Held Up (Statistical &amp; Tail Sparsity):</strong>
          At L11, the top <strong>5% (<code>p95</code>)</strong> spikes carry <strong>62.8%</strong> of full pole-ablation KL (<code>28.7%</code> in top 1%),
          and 128 raw poles hit <strong>0.784</strong> eval AUROC. At L26, just <strong>4 raw poles</strong> hit <strong>0.741</strong> OOD Stress AUROC (<code>0.790</code> at K=128) and trigger <strong>9&times;</strong> more KL than random poles.
        </div>
        <div class="proof-item bad">
          <strong>Where Leo Gao / Superposition Won (Causal &amp; Readability):</strong>
          Raw L11 neurons fire densely (<code>33&ndash;73%</code> of tokens vs. <code>&lt;3%</code> for SAE features) with small per-neuron CAA overlap (<code>|cos| &approx; 0.08&ndash;0.14</code>).
          Causally, <strong>all 19 native neuron-pole ablation &amp; steering arms sat at 47&ndash;53% win rate</strong> (matching random controls), while <strong>Dense CAA</strong> hit <strong>57.9%&ndash;67.8%</strong> on Stress and <strong>66.8%</strong> on unseen Continuity!
        </div>
      </div>
      <div class="kl-grid" id="neuron-kl-grid"></div>
      <div class="sae-tabs" id="neuron-eval-tabs">
        <button class="tab active" data-suite="stress">Causal Showdown: Stress (24 segs)</button>
        <button class="tab" data-suite="continuity">Causal Showdown: Unseen Continuity (48 segs)</button>
      </div>
      <div class="table-scroll"><table class="showdown" id="neuron-showdown-tbl"></table></div>
      <h3 style="margin:18px 0 6px;font-size:1.02rem;">Inspect Native MLP Neuron-Poles (Backward + Forward Next-Token Context &amp; Logit Lens)</h3>
      <p class="sub" style="margin-bottom:10px;">Compare raw neuron firing density and multilingual logit-lens tokens against the sparse Top-K SAE features in Step 4.</p>
      <div class="sae-tabs" id="neuron-layer-tabs"></div>
      <div class="sae-tabs" id="neuron-pol-tabs">
        <button class="tab active" data-npol="stiff_mtl">Stiff MTL Neuron-Poles (d &gt; 0, Negative CAA cos)</button>
        <button class="tab" data-npol="natural_prose">Natural Prose Neuron-Poles (d &lt; 0, Positive CAA cos)</button>
      </div>
      <div id="neuron-list"></div>
    </section>"""
        if neuron_catalogs
        else ""
    )

    return f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8" />
<meta name="viewport" content="width=device-width, initial-scale=1" />
<title>{escaped_title}</title>
<style>
  :root {{
    --bg: #0b1020; --card: #121a2e; --panel: #0d1424; --border: #23304d;
    --text: #e2e8f0; --muted: #94a3b8; --accent: #38bdf8;
    --bad: #ef4444; --good: #22c55e; --warn: #f59e0b;
  }}
  * {{ box-sizing: border-box; }}
  body {{ margin: 0; font-family: system-ui, -apple-system, Segoe UI, Roboto, sans-serif;
    background: var(--bg); color: var(--text); line-height: 1.55; padding: 28px 16px 72px; }}
  .wrap {{ max-width: 1020px; margin: 0 auto; display: flex; flex-direction: column; gap: 22px; }}
  a {{ color: var(--accent); text-decoration: none; }}
  a:hover {{ text-decoration: underline; }}

  header {{ display: flex; flex-direction: column; gap: 10px; }}
  .top-row {{ display: flex; justify-content: space-between; align-items: baseline; flex-wrap: wrap; gap: 10px; }}
  header h1 {{ margin: 0; font-size: 1.75rem; letter-spacing: -0.025em; }}
  .repo-link {{ font-size: 0.88rem; padding: 5px 12px; border: 1px solid var(--border);
    border-radius: 999px; background: var(--card); }}
  .subtitle {{ margin: 0; color: var(--muted); font-size: 0.98rem; max-width: 820px; }}

  .tldr-grid {{ display: grid; grid-template-columns: repeat(auto-fit, minmax(240px, 1fr)); gap: 12px; margin-top: 4px; }}
  .tldr-box {{ background: var(--card); border: 1px solid var(--border); border-radius: 12px; padding: 14px 16px; }}
  .tldr-num {{ font-size: 0.76rem; font-weight: 700; text-transform: uppercase; letter-spacing: 0.06em; color: var(--accent); margin-bottom: 4px; }}
  .tldr-box p {{ margin: 0; font-size: 0.88rem; color: #cbd5e1; }}

  .card {{ background: var(--card); border: 1px solid var(--border); border-radius: 14px; padding: 22px; }}
  .sec-kicker {{ font-size: 0.76rem; font-weight: 700; text-transform: uppercase; letter-spacing: 0.07em; color: var(--accent); margin-bottom: 4px; }}
  .card h2 {{ margin: 0 0 6px; font-size: 1.24rem; }}
  .sub {{ margin: 0 0 16px; color: var(--muted); font-size: 0.9rem; }}

  .controls {{ display: flex; flex-wrap: wrap; gap: 12px; align-items: center; margin-bottom: 14px; }}
  .field {{ display: flex; flex-direction: column; gap: 4px; font-size: 0.82rem; color: var(--muted); min-width: 280px; flex: 1; }}
  select {{ background: var(--panel); color: var(--text); border: 1px solid var(--border);
    border-radius: 8px; padding: 8px 12px; font-size: 0.92rem; }}

  .ko-banner {{ background: var(--panel); border-left: 3px solid var(--accent); border-radius: 8px;
    padding: 10px 14px; margin-bottom: 14px; font-size: 0.92rem; color: #cbd5e1; }}
  .ko-banner .ko-lbl {{ font-size: 0.75rem; text-transform: uppercase; letter-spacing: 0.05em; color: var(--accent); font-weight: 700; display: block; margin-bottom: 2px; }}
  .ko-note {{ margin-top: 4px; font-size: 0.84rem; color: var(--muted); }}

  .xray-grid {{ display: grid; grid-template-columns: repeat(auto-fit, minmax(300px, 1fr)); gap: 14px; }}
  .xray-panel {{ background: var(--panel); border: 1px solid var(--border); border-radius: 10px; padding: 14px; display: flex; flex-direction: column; gap: 10px; }}
  .xray-panel-head {{ display: flex; justify-content: space-between; align-items: center; flex-wrap: wrap; gap: 6px; }}
  .badge {{ font-size: 0.75rem; font-weight: 700; padding: 3px 9px; border-radius: 999px; letter-spacing: 0.02em; }}
  .badge.mtl {{ background: rgba(239,68,68,0.18); color: #fca5a5; border: 1px solid rgba(239,68,68,0.4); }}
  .badge.llm {{ background: rgba(56,189,248,0.16); color: #7dd3fc; border: 1px solid rgba(56,189,248,0.4); }}
  .badge.good {{ background: rgba(34,197,94,0.16); color: #86efac; border: 1px solid rgba(34,197,94,0.4); }}
  .score-tag {{ font-size: 0.8rem; color: var(--muted); }}
  .xray-canvas {{ font-size: 1.04rem; line-height: 1.95; white-space: pre-wrap; }}
  .tok {{ padding: 2px 3px; border-radius: 4px; cursor: pointer; transition: outline 0.1s; }}
  .tok:hover {{ outline: 1.5px solid #fff; }}

  .inspector {{ margin-top: 14px; display: flex; flex-wrap: wrap; align-items: center; gap: 12px; font-size: 0.88rem;
    color: var(--muted); background: var(--panel); border: 1px solid var(--border); border-radius: 8px; padding: 10px 14px; }}
  .inspector strong {{ color: var(--text); }}
  .verdict-bad {{ color: #fca5a5; font-weight: 600; }}
  .verdict-good {{ color: #86efac; font-weight: 600; }}
  .verdict-mid {{ color: #cbd5e1; font-weight: 600; }}
  .math-dim {{ font-size: 0.8rem; color: #64748b; margin-left: auto; }}

  .legend {{ display: flex; align-items: center; flex-wrap: wrap; gap: 10px; font-size: 0.83rem; color: var(--muted); margin-top: 10px; }}
  .legend-bar {{ width: 150px; height: 10px; border-radius: 999px;
    background: linear-gradient(90deg, rgba(34,197,94,0.7), rgba(148,163,184,0.12), rgba(239,68,68,0.8)); }}
  details.how-box {{ margin-top: 12px; background: var(--panel); border: 1px solid var(--border); border-radius: 10px; padding: 10px 14px; font-size: 0.87rem; color: #cbd5e1; }}
  details.how-box summary {{ cursor: pointer; font-weight: 600; color: var(--accent); list-style: none; }}
  details.how-box summary::-webkit-details-marker {{ display: none; }}
  details.how-box ul {{ margin: 8px 0 2px; padding-left: 18px; display: flex; flex-direction: column; gap: 6px; }}
  details.how-box li {{ color: #cbd5e1; }}

  .preset-row {{ display: flex; flex-wrap: wrap; gap: 6px; margin-bottom: 12px; }}
  .preset-btn {{ background: var(--panel); color: var(--muted); border: 1px solid var(--border);
    border-radius: 8px; padding: 5px 10px; cursor: pointer; font-size: 0.81rem; }}
  .preset-btn.active {{ color: var(--text); border-color: var(--accent); background: #172554; font-weight: 600; }}
  .slider-wrap {{ background: var(--panel); border: 1px solid var(--border); border-radius: 10px; padding: 12px 14px; margin-bottom: 12px; }}
  .slider-head {{ display: flex; justify-content: space-between; align-items: center; font-size: 0.82rem; color: var(--muted); margin-bottom: 6px; flex-wrap: wrap; gap: 6px; }}
  .slider-head strong {{ color: var(--accent); font-size: 0.92rem; }}
  input[type=range] {{ width: 100%; accent-color: var(--accent); cursor: pointer; }}

  .compare-stack {{ display: flex; flex-direction: column; gap: 10px; margin-bottom: 12px; }}
  .source-box, .output-box {{ background: var(--panel); border: 1px solid var(--border); border-radius: 10px;
    padding: 13px 15px; white-space: pre-wrap; }}
  .source-box {{ color: var(--muted); font-size: 0.9rem; }}
  .output-box {{ border-color: rgba(56,189,248,0.45); font-size: 1.05rem; }}
  .box-label {{ font-size: 0.74rem; text-transform: uppercase; letter-spacing: 0.06em; color: var(--accent); font-weight: 700; margin-bottom: 4px; }}
  .metrics-row {{ display: flex; flex-wrap: wrap; gap: 8px; margin-bottom: 12px; }}
  .pill {{ background: #1e293b; border: 1px solid var(--border); border-radius: 999px;
    padding: 4px 11px; font-size: 0.82rem; color: var(--text); }}

  .proof-strip {{ display: grid; grid-template-columns: repeat(auto-fit, minmax(280px, 1fr)); gap: 10px; }}
  .proof-item {{ border-radius: 10px; padding: 11px 13px; font-size: 0.84rem; color: #cbd5e1; }}
  .proof-item.bad {{ background: rgba(239,68,68,0.08); border: 1px solid rgba(239,68,68,0.28); }}
  .proof-item.good {{ background: rgba(34,197,94,0.08); border: 1px solid rgba(34,197,94,0.28); }}

  .leg-inline {{ display: inline-flex; align-items: center; gap: 5px; margin-left: 10px; font-size: 0.82rem; }}
  .dot {{ width: 10px; height: 10px; border-radius: 50%; display: inline-block; }}
  .dot.green {{ background: #34d399; }}
  .dot.blue {{ background: #60a5fa; }}
  .auroc-svg {{ width: 100%; height: auto; background: var(--panel); border: 1px solid var(--border); border-radius: 10px; }}
  .callout {{ margin-top: 14px; background: rgba(245,158,11,0.09); border: 1px solid rgba(245,158,11,0.32);
    border-radius: 10px; padding: 12px 14px; font-size: 0.88rem; color: #fde68a; }}
  table.cos {{ width: 100%; border-collapse: collapse; margin-top: 14px; font-size: 0.85rem; }}
  table.cos th, table.cos td {{ border: 1px solid var(--border); padding: 7px 9px; text-align: center; }}
  table.cos th {{ background: var(--panel); color: #cbd5e1; }}

  .sae-meta-pill {{ display: inline-block; background: var(--panel); border: 1px solid var(--border);
    border-radius: 999px; padding: 4px 12px; font-size: 0.82rem; color: var(--muted); margin: 0 0 12px; }}
  .sae-tabs {{ display: flex; flex-wrap: wrap; gap: 8px; margin-bottom: 12px; }}
  .tab {{ background: var(--panel); color: var(--muted); border: 1px solid var(--border);
    border-radius: 8px; padding: 7px 13px; cursor: pointer; font-size: 0.85rem; }}
  .tab.active {{ color: var(--text); border-color: var(--accent); background: #172554; font-weight: 600; }}
  .sae-card {{ background: var(--panel); border: 1px solid var(--border); border-radius: 10px;
    padding: 13px 14px; margin-bottom: 10px; }}
  .sae-head {{ display: flex; justify-content: space-between; flex-wrap: wrap; gap: 8px; margin-bottom: 8px; font-size: 0.88rem; }}
  .sae-ex {{ font-family: ui-monospace, SFMono-Regular, Consolas, monospace; font-size: 0.82rem;
    color: #cbd5e1; margin: 5px 0; line-height: 1.5; }}
  .hl-bad {{ background: rgba(239,68,68,0.38); color: #fff; padding: 1px 4px; border-radius: 4px; font-weight: 700; }}
  .hl-good {{ background: rgba(34,197,94,0.35); color: #fff; padding: 1px 4px; border-radius: 4px; font-weight: 700; }}
  .kl-grid {{ display: grid; grid-template-columns: repeat(auto-fit, minmax(280px, 1fr)); gap: 10px; margin-bottom: 14px; }}
  .kl-box {{ background: var(--panel); border: 1px solid var(--border); border-radius: 10px; padding: 12px 14px; font-size: 0.84rem; color: #cbd5e1; }}
  .kl-box strong {{ color: var(--text); }}
  .table-scroll {{ overflow-x: auto; margin-bottom: 12px; }}
  table.showdown {{ width: 100%; border-collapse: collapse; font-size: 0.83rem; }}
  table.showdown th, table.showdown td {{ border: 1px solid var(--border); padding: 6px 9px; text-align: right; white-space: nowrap; }}
  table.showdown th:first-child, table.showdown td:first-child {{ text-align: left; }}
  table.showdown th {{ background: var(--panel); color: #cbd5e1; }}
  table.showdown tr.winner {{ background: rgba(34,197,94,0.11); }}
  table.showdown tr.base-row {{ background: rgba(56,189,248,0.08); }}
  .ll-row {{ font-size: 0.8rem; color: var(--muted); margin: 4px 0 6px; display: flex; flex-wrap: wrap; gap: 5px; align-items: center; }}
  .tok-chip {{ background: #1e293b; border: 1px solid var(--border); border-radius: 5px; padding: 1px 6px; font-family: ui-monospace, Consolas, monospace; font-size: 0.78rem; color: #e2e8f0; }}
  .next-tag {{ color: #38bdf8; font-weight: 600; margin-left: 6px; }}
</style>
</head>
<body>
<div class="wrap">
  <header>
    <div class="top-row">
      <h1>{escaped_title}</h1>
      <a class="repo-link" href="{escaped_repo}" target="_blank" rel="noopener">View Code &amp; Full Results on GitHub &rarr;</a>
    </div>
    <p class="subtitle">
      Can we see &ldquo;stiff machine translation&rdquo; (translationese) inside a 4B LLM&rsquo;s neural activations&mdash;and steer it out at inference time with zero retraining?
    </p>
    <div class="tldr-grid">
      <div class="tldr-box">
        <div class="tldr-num">1 &middot; The MTL Anchoring Paradox</div>
        <p>Handing a small LLM rough Korean&rarr;English MTL improves literal coverage, yet rough phrasing <strong>anchors voice downward</strong> across 4/4 benchmarks.</p>
      </div>
      <div class="tldr-box">
        <div class="tldr-num">2 &middot; Translationese X-Ray</div>
        <p>Inside <strong>Layer 11</strong> (of 42), a single linear compass lights up <strong>red</strong> on leaked Hanja, robotic SFX, and literal calques (<code>0.752</code> error-span AUROC) and <strong>green</strong> on natural prose.</p>
      </div>
      <div class="tldr-box">
        <div class="tldr-num">3 &middot; Zero-Retraining Steering</div>
        <p>Nudging that direction during decoding lifts 4B quality from <strong>59.6 &rarr; 67.0</strong> (matching 12B!), boosts Voice <strong>+0.60</strong>, and beats unsteered base <strong>66.8%</strong> on unseen continuity.</p>
      </div>
    </div>
  </header>

  <section class="card">
    <div class="sec-kicker">Step 1 &middot; Compare Before (Raw Rough MTL) vs. After (Repaired / Human)</div>
    <h2>Interactive Translationese X-Ray</h2>
    <p class="sub">
      Every word below is colored using <strong>Gemma-4-E4B&rsquo;s own Layer-11 activations</strong> (not a rule-based spellchecker!).
      <strong>Red</strong> means the model internally flags that word as stiff machine translation; <strong>Green</strong> means natural literary English. Hover any word to inspect.
    </p>
    <div class="controls">
      <label class="field">Choose Example Passage (Before vs. After)
        <select id="xray-select"></select>
      </label>
    </div>
    <div class="ko-banner" id="xray-ko-banner" style="display:none"></div>
    <div class="xray-grid" id="xray-grid"></div>
    <div class="legend">
      <span><strong>Green:</strong> Natural English prose</span>
      <span class="legend-bar"></span>
      <span><strong>Red:</strong> Stiff MTL / translationese alarm</span>
    </div>
    <div class="inspector" id="xray-inspector">Hover over any highlighted word above to see how strongly it triggers the model&rsquo;s internal translationese alarm.</div>
    <details class="how-box">
      <summary>How does Gemma actually judge if a word is &ldquo;stiff&rdquo; or &ldquo;natural&rdquo;? (Click to expand)</summary>
      <ul>
        <li><strong>No judging prompt at all:</strong> We never ask Gemma &ldquo;is this awkward?&rdquo; We simply let it read a sentence and read out its hidden Layer-11 activations (2,560 numbers per token).</li>
        <li><strong>Subtracting matched pairs finds a &ldquo;style compass&rdquo;:</strong> We showed Gemma 320 matched pairs of the <em>exact same Korean story beat</em>&mdash;one rough MTL, one natural English&mdash;and subtracted their average Layer-11 states. Because plot, characters, and length match (<code>0.998</code> ratio), topic cancels out and leaves one pure &ldquo;stiff vs. natural&rdquo; arrow.</li>
        <li><strong>Why Gemma knows this internally:</strong> During pretraining, Gemma learned to track writing register so it can predict the next token accurately. Seeing leaked Hanja like <code>(&#20839;&#21151;)</code>, robotic SFX like <code>Shiver!</code>, or awkward calques flips its internal state into &ldquo;sloppy translation mode.&rdquo;</li>
        <li><strong>Why the word right after an error can also turn red:</strong> Gemma reads strictly left-to-right, so once a stiff token triggers the alarm, that signal naturally carries onto the next word too.</li>
      </ul>
    </details>
  </section>

  {gallery_section}
  {probe_section}
  {sae_section}
  {neuron_section}
  {circuit_section}
  {dpo_section}
  {exp7_section}
</div>
<script>
const DATA = {data_json};

function colorForStiffness(stiff) {{
  const clamped = Math.max(-2.5, Math.min(2.5, stiff));
  const mag = Math.abs(clamped) / 2.5;
  const alpha = (0.08 + 0.68 * mag).toFixed(3);
  return clamped >= 0 ? `rgba(239, 68, 68, ${{alpha}})` : `rgba(34, 197, 94, ${{alpha}})`;
}}

function plainVerdict(stiff) {{
  if (stiff >= 1.5) return {{ cls: "verdict-bad", txt: `Strong MTL alarm (+${{stiff.toFixed(2)}}σ stiffer than average)` }};
  if (stiff >= 0.4) return {{ cls: "verdict-bad", txt: `Mildly stiff / literal (+${{stiff.toFixed(2)}}σ)` }};
  if (stiff <= -1.0) return {{ cls: "verdict-good", txt: `Natural literary prose (${{stiff.toFixed(2)}}σ smoother)` }};
  if (stiff <= -0.3) return {{ cls: "verdict-good", txt: `Smooth English (${{stiff.toFixed(2)}}σ)` }};
  return {{ cls: "verdict-mid", txt: `Neutral (${{stiff >= 0 ? "+" : ""}}${{stiff.toFixed(2)}}σ)` }};
}}

function overallLabel(mean) {{
  if (mean >= 0.35) return `Avg Stiffness: +${{mean.toFixed(2)}} (Stiff MTL)`;
  if (mean <= -0.25) return `Avg Stiffness: ${{mean.toFixed(2)}} (Natural)`;
  return `Avg Stiffness: ${{mean >= 0 ? "+" : ""}}${{mean.toFixed(2)}} (Mixed)`;
}}

function renderXRayGroup(idx) {{
  const grp = DATA.xray_groups[idx];
  const koBanner = document.getElementById("xray-ko-banner");
  const grid = document.getElementById("xray-grid");
  const inspector = document.getElementById("xray-inspector");

  if (grp.raw_ko) {{
    koBanner.style.display = "block";
    koBanner.innerHTML = "";
    const lbl = document.createElement("span");
    lbl.className = "ko-lbl";
    lbl.textContent = "Original Korean Source";
    koBanner.appendChild(lbl);
    koBanner.appendChild(document.createTextNode(grp.raw_ko));
    if (grp.note) {{
      const note = document.createElement("div");
      note.className = "ko-note";
      note.textContent = grp.note;
      koBanner.appendChild(note);
    }}
  }} else {{
    koBanner.style.display = "none";
  }}

  grid.innerHTML = "";
  grp.cards.forEach((card) => {{
    const doc = DATA.xray_docs[card.doc_id];
    if (!doc) return;
    const panel = document.createElement("div");
    panel.className = "xray-panel";

    const head = document.createElement("div");
    head.className = "xray-panel-head";
    const badge = document.createElement("span");
    badge.className = `badge ${{card.badge_kind || "llm"}}`;
    badge.textContent = card.badge || doc.doc_id;
    const score = document.createElement("span");
    score.className = "score-tag";
    score.textContent = `${{overallLabel(doc.mean_stiffness)}} · Peak p90: ${{doc.p90_stiffness.toFixed(2)}}`;
    head.appendChild(badge);
    head.appendChild(score);
    panel.appendChild(head);

    const canvas = document.createElement("div");
    canvas.className = "xray-canvas";
    let cursor = 0;
    doc.tokens.forEach((tok) => {{
      if (tok.char_start > cursor) {{
        canvas.appendChild(document.createTextNode(doc.text.slice(cursor, tok.char_start)));
      }}
      const span = document.createElement("span");
      span.className = "tok";
      span.textContent = tok.text;
      span.style.backgroundColor = colorForStiffness(tok.stiffness);
      span.addEventListener("mouseenter", () => {{
        const v = plainVerdict(tok.stiffness);
        inspector.innerHTML = "";
        const wSpan = document.createElement("span");
        wSpan.innerHTML = `Word: <strong></strong>`;
        wSpan.querySelector("strong").textContent = `"${{tok.text}}"`;
        const bSpan = document.createElement("span");
        bSpan.className = v.cls;
        bSpan.textContent = v.txt;
        const mSpan = document.createElement("span");
        mSpan.className = "math-dim";
        mSpan.textContent = `Layer ${{doc.layer_index}} · z=${{tok.z_score.toFixed(2)}} · raw dot=${{tok.raw_score.toFixed(2)}}`;
        inspector.appendChild(wSpan);
        inspector.appendChild(bSpan);
        inspector.appendChild(mSpan);
      }});
      canvas.appendChild(span);
      cursor = Math.max(cursor, tok.char_end);
    }});
    if (cursor < doc.text.length) {{
      canvas.appendChild(document.createTextNode(doc.text.slice(cursor)));
    }}
    panel.appendChild(canvas);
    grid.appendChild(panel);
  }});
}}

(function initXRay() {{
  const sel = document.getElementById("xray-select");
  DATA.xray_groups.forEach((grp, i) => {{
    const opt = document.createElement("option");
    opt.value = String(i);
    opt.textContent = grp.title || grp.id;
    sel.appendChild(opt);
  }});
  sel.addEventListener("change", () => renderXRayGroup(Number(sel.value)));
  renderXRayGroup(0);
}})();

(function initGallery() {{
  if (!DATA.alpha_gallery || !DATA.alpha_gallery.length) return;
  const sel = document.getElementById("gallery-select");
  const slider = document.getElementById("alpha-slider");
  const badge = document.getElementById("alpha-badge");
  const srcEl = document.getElementById("gallery-source");
  const outEl = document.getElementById("gallery-output");
  const outLbl = document.getElementById("gallery-out-label");
  const metEl = document.getElementById("gallery-metrics");
  const presetRow = document.getElementById("preset-row");

  function renderStep() {{
    const item = DATA.alpha_gallery[Number(sel.value)];
    const stepIdx = Number(slider.value);
    const step = item.steps[stepIdx];
    badge.textContent = step.label;
    outLbl.textContent = `Output at: ${{step.label}}`;
    srcEl.textContent =
      "Original Korean: " + item.raw_ko +
      (item.rough_mtl ? "\\nRough MTL (Before): " + item.rough_mtl : "");
    outEl.textContent = step.text;
    metEl.innerHTML = "";
    Object.entries(step.metrics || {{}}).forEach(([k, v]) => {{
      const pill = document.createElement("span");
      pill.className = "pill";
      pill.textContent = `${{k}}: ${{v}}`;
      metEl.appendChild(pill);
    }});
    presetRow.querySelectorAll("button").forEach((btn, i) => {{
      btn.classList.toggle("active", i === stepIdx);
    }});
  }}

  function onPassageChange() {{
    const item = DATA.alpha_gallery[Number(sel.value)];
    slider.max = String(Math.max(0, item.steps.length - 1));
    // Default to base or voice-peak step so visitors see an engaging state immediately
    const defaultIdx = Math.min(item.steps.length - 1, Math.max(0, item.steps.length - 3));
    slider.value = String(defaultIdx);
    presetRow.innerHTML = "";
    item.steps.forEach((st, i) => {{
      const btn = document.createElement("button");
      btn.className = "preset-btn";
      btn.textContent = st.label.replace(" (Negative Control)", "").replace(" (CAA Steered)", "");
      btn.addEventListener("click", () => {{
        slider.value = String(i);
        renderStep();
      }});
      presetRow.appendChild(btn);
    }});
    renderStep();
  }}

  DATA.alpha_gallery.forEach((item, i) => {{
    const opt = document.createElement("option");
    opt.value = String(i);
    opt.textContent = item.title || item.id || `Passage ${{i + 1}}`;
    sel.appendChild(opt);
  }});
  sel.addEventListener("change", onPassageChange);
  slider.addEventListener("input", renderStep);
  onPassageChange();
}})();

(function initCosine() {{
  const wrap = document.getElementById("cosine-wrap");
  const mat = DATA.cosine_matrix || {{}};
  const prettyNames = {{
    overall_caa: "Overall Mean-Diff",
    overall_probe: "Overall Linear Probe",
    idiom_calque: "Literal Idioms & Calques",
    dialogue_honorific: "Robotic Dialogue & Honorifics",
    syntax_rhythm: "Choppy Korean Syntax",
  }};
  const keys = Object.keys(mat);
  if (!wrap || !keys.length) return;
  const tbl = document.createElement("table");
  tbl.className = "cos";
  const head = document.createElement("tr");
  const corner = document.createElement("th");
  corner.textContent = "Direction Cosine Similarity (L10)";
  head.appendChild(corner);
  keys.forEach((k) => {{
    const th = document.createElement("th");
    th.textContent = prettyNames[k] || k;
    head.appendChild(th);
  }});
  tbl.appendChild(head);
  keys.forEach((rowK) => {{
    const tr = document.createElement("tr");
    const th = document.createElement("th");
    th.textContent = prettyNames[rowK] || rowK;
    tr.appendChild(th);
    keys.forEach((colK) => {{
      const td = document.createElement("td");
      const val = Number(mat[rowK][colK]);
      td.textContent = val.toFixed(3);
      td.style.backgroundColor = `rgba(56, 189, 248, ${{(Math.abs(val) * 0.42).toFixed(3)}})`;
      tr.appendChild(td);
    }});
    tbl.appendChild(tr);
  }});
  wrap.appendChild(tbl);
}})();

(function initSAE() {{
  if (!DATA.sae_features || !DATA.sae_features.length) return;
  const meta = document.getElementById("sae-meta");
  const list = document.getElementById("sae-list");
  if (DATA.sae_training) {{
    const tr = DATA.sae_training;
    meta.textContent =
      `Layer 11 Top-K SAE · ${{tr.config.d_in}} dims -> ${{tr.config.d_latent.toLocaleString()}} sparse features (k=${{tr.config.k}}) · ` +
      `${{(tr.explained_variance * 100).toFixed(1)}}% variance explained · only ${{(tr.dead_latent_fraction * 100).toFixed(2)}}% dead features`;
  }}

  function appendHighlightedSnippet(parent, snippet, pol) {{
    const parts = snippet.split(/(\\[\\[.*?\\]\\])/g);
    parts.forEach((part) => {{
      if (part.startsWith("[[") && part.endsWith("]]")) {{
        const span = document.createElement("span");
        span.className = pol === "stiff_mtl" ? "hl-bad" : "hl-good";
        span.textContent = part.slice(2, -2);
        parent.appendChild(span);
      }} else {{
        parent.appendChild(document.createTextNode(part));
      }}
    }});
  }}

  function draw(pol) {{
    list.innerHTML = "";
    DATA.sae_features.filter((f) => f.polarity === pol).slice(0, 10).forEach((f) => {{
      const card = document.createElement("div");
      card.className = "sae-card";
      const hd = document.createElement("div");
      hd.className = "sae-head";
      const badPct = (f.fire_rate_bad * 100).toFixed(1);
      const goodPct = (f.fire_rate_good * 100).toFixed(1);
      const ratio = pol === "stiff_mtl"
        ? (f.fire_rate_bad / Math.max(0.0005, f.fire_rate_good)).toFixed(1) + "× more often in stiff MTL"
        : (f.fire_rate_good / Math.max(0.0005, f.fire_rate_bad)).toFixed(1) + "× more often in natural prose";
      hd.innerHTML =
        `<strong>Feature #${{f.feature_id}}</strong>` +
        `<span>${{ratio}} &middot; fires on ${{badPct}}% of MTL tokens vs ${{goodPct}}% of prose tokens</span>`;
      card.appendChild(hd);
      (f.examples || []).slice(0, 4).forEach((ex) => {{
        const p = document.createElement("div");
        p.className = "sae-ex";
        const act = document.createElement("span");
        act.style.color = "#64748b";
        act.textContent = `[act ${{ex.activation.toFixed(1)}}] `;
        p.appendChild(act);
        appendHighlightedSnippet(p, ex.context_snippet, pol);
        card.appendChild(p);
      }});
      list.appendChild(card);
    }});
  }}
  document.querySelectorAll(".sae-tabs .tab").forEach((btn) => {{
    btn.addEventListener("click", () => {{
      document.querySelectorAll(".sae-tabs .tab").forEach((b) => b.classList.remove("active"));
      btn.classList.add("active");
      draw(btn.dataset.pol);
    }});
  }});
  draw("stiff_mtl");
}})();

(function initNeurons() {{
  if (!DATA.neuron_catalogs || !DATA.neuron_catalogs.length) return;
  const klGrid = document.getElementById("neuron-kl-grid");
  const evalTbl = document.getElementById("neuron-showdown-tbl");
  const layerTabs = document.getElementById("neuron-layer-tabs");
  const listEl = document.getElementById("neuron-list");

  function appendHighlighted(parent, snippet, pol) {{
    const parts = snippet.split(/(\\[\\[.*?\\]\\])/g);
    parts.forEach((part) => {{
      if (part.startsWith("[[") && part.endsWith("]]")) {{
        const span = document.createElement("span");
        span.className = pol === "stiff_mtl" ? "hl-bad" : "hl-good";
        span.textContent = part.slice(2, -2);
        parent.appendChild(span);
      }} else {{
        parent.appendChild(document.createTextNode(part));
      }}
    }});
  }}

  if (klGrid) {{
    klGrid.innerHTML = "";
    DATA.neuron_catalogs.forEach((cat) => {{
      const kl = (DATA.tail_kl || []).find((k) => k.layer_index === cat.layer_index);
      const lastPt = (cat.sparse_eval_curve || []).slice(-1)[0];
      const firstPt = (cat.sparse_eval_curve || [])[0];
      const box = document.createElement("div");
      box.className = "kl-box";
      let htmlParts = `<strong>Layer ${{cat.layer_index}} Native MLP (${{cat.mlp_dim.toLocaleString()}} neurons = ${{(cat.mlp_dim * 2).toLocaleString()}} poles)</strong><br/>`;
      if (firstPt && lastPt) {{
        htmlParts += `Sparse AUROC: <strong>K=${{firstPt.top_k}}</strong> &rarr; eval ${{firstPt.eval_auroc_full.toFixed(3)}}` +
          (firstPt.ood_auroc_full != null ? ` (OOD ${{firstPt.ood_auroc_full.toFixed(3)}})` : "") +
          ` &middot; <strong>K=${{lastPt.top_k}}</strong> &rarr; eval ${{lastPt.eval_auroc_full.toFixed(3)}} (p99 tail ${{lastPt.eval_auroc_tail_p99.toFixed(3)}}` +
          (lastPt.ood_auroc_full != null ? `, OOD ${{lastPt.ood_auroc_full.toFixed(3)}}` : "") + `)<br/>`;
      }}
      if (kl) {{
        const ratio = kl.kl_bad_random_full > 1e-9 ? (kl.kl_bad_full / kl.kl_bad_random_full).toFixed(1) : "n/a";
        htmlParts += `KL Extreme Sparsity (top ${{kl.top_k}} stiff poles): <strong>${{(kl.kl_bad_p99_fraction * 100).toFixed(1)}}%</strong> in top 1% (p99), <strong>${{(kl.kl_bad_p95_fraction * 100).toFixed(1)}}%</strong> in top 5% (p95) &middot; <strong>${{ratio}}&times;</strong> random-pole KL`;
      }}
      box.innerHTML = htmlParts;
      klGrid.appendChild(box);
    }});
  }}

  function drawEvalTable(suite) {{
    if (!evalTbl) return;
    const rows = (DATA.neuron_eval && DATA.neuron_eval[suite]) || [];
    if (!rows.length) {{
      evalTbl.innerHTML = "";
      return;
    }}
    const isCont = suite === "continuity";
    evalTbl.innerHTML = "";
    const thead = document.createElement("tr");
    const cols = isCont
      ? ["Method / Arm", "Judge (0-100)", "Continuity", "Fluency", "Voice", "Win% vs Base [95% CI]"]
      : ["Method / Arm", "Judge (0-100)", "Idiom", "Fluency", "Voice", "No-Omit %", "Win% vs Base [95% CI]"];
    cols.forEach((c) => {{
      const th = document.createElement("th");
      th.textContent = c;
      thead.appendChild(th);
    }});
    evalTbl.appendChild(thead);
    rows.forEach((r) => {{
      const tr = document.createElement("tr");
      if (r.label.startsWith("Dense CAA")) tr.className = "winner";
      else if (r.label.startsWith("FS Base")) tr.className = "base-row";
      const ci = (r.ci_low != null && r.ci_high != null) ? ` [${{r.ci_low.toFixed(1)}}–${{r.ci_high.toFixed(1)}}%]` : "";
      const winStr = r.win_rate != null ? `${{r.win_rate.toFixed(1)}}%${{ci}}` : "-";
      const cells = isCont
        ? [r.label, r.judge != null ? r.judge.toFixed(2) : "-", r.continuity != null ? r.continuity.toFixed(2) : "-", r.fluency != null ? r.fluency.toFixed(2) : "-", r.voice != null ? r.voice.toFixed(2) : "-", winStr]
        : [r.label, r.judge != null ? r.judge.toFixed(2) : "-", r.idiom != null ? r.idiom.toFixed(2) : "-", r.fluency != null ? r.fluency.toFixed(2) : "-", r.voice != null ? r.voice.toFixed(2) : "-", r.no_omit != null ? `${{(r.no_omit * 100).toFixed(1)}}%` : "-", winStr];
      cells.forEach((val, idx) => {{
        const td = document.createElement("td");
        if (idx === 0 || idx === 1) {{
          const st = document.createElement("strong");
          st.textContent = val;
          td.appendChild(st);
        }} else {{
          td.textContent = val;
        }}
        tr.appendChild(td);
      }});
      evalTbl.appendChild(tr);
    }});
  }}

  document.querySelectorAll("#neuron-eval-tabs .tab").forEach((btn) => {{
    btn.addEventListener("click", () => {{
      document.querySelectorAll("#neuron-eval-tabs .tab").forEach((b) => b.classList.remove("active"));
      btn.classList.add("active");
      drawEvalTable(btn.dataset.suite);
    }});
  }});
  drawEvalTable("stress");

  let activeLayer = DATA.neuron_catalogs[0].layer_index;
  let activePol = "stiff_mtl";

  function drawPoles() {{
    const cat = DATA.neuron_catalogs.find((c) => c.layer_index === activeLayer) || DATA.neuron_catalogs[0];
    listEl.innerHTML = "";
    cat.poles.filter((p) => p.polarity === activePol).slice(0, 6).forEach((p) => {{
      const card = document.createElement("div");
      card.className = "sae-card";
      const hd = document.createElement("div");
      hd.className = "sae-head";
      hd.innerHTML =
        `<strong>Layer ${{cat.layer_index}} &middot; ${{p.pole_label}}</strong>` +
        `<span>d=${{p.cohens_d >= 0 ? "+" : ""}}${{p.cohens_d.toFixed(3)}} &middot; CAA cos=${{p.caa_cosine >= 0 ? "+" : ""}}${{p.caa_cosine.toFixed(3)}} &middot; ` +
        `fires on ${{(p.fire_rate_bad * 100).toFixed(1)}}% MTL vs ${{(p.fire_rate_good * 100).toFixed(1)}}% prose &middot; p99=${{p.p99.toFixed(2)}}</span>`;
      card.appendChild(hd);
      if (p.top_promoted_tokens && p.top_promoted_tokens.length) {{
        const ll = document.createElement("div");
        ll.className = "ll-row";
        const lbl = document.createElement("span");
        lbl.textContent = "Logit Lens promotes next:";
        ll.appendChild(lbl);
        p.top_promoted_tokens.slice(0, 6).forEach((tok) => {{
          const chip = document.createElement("span");
          chip.className = "tok-chip";
          chip.textContent = tok;
          ll.appendChild(chip);
        }});
        card.appendChild(ll);
      }}
      (p.examples || []).slice(0, 3).forEach((ex) => {{
        const row = document.createElement("div");
        row.className = "sae-ex";
        const act = document.createElement("span");
        act.style.color = "#64748b";
        act.textContent = `[act ${{ex.activation.toFixed(2)}}] `;
        row.appendChild(act);
        appendHighlighted(row, ex.context_snippet, activePol);
        if (ex.next_token_text) {{
          const nxt = document.createElement("span");
          nxt.className = "next-tag";
          nxt.textContent = `→ next: "${{ex.next_token_text}}"`;
          row.appendChild(nxt);
        }}
        card.appendChild(row);
      }});
      listEl.appendChild(card);
    }});
  }}

  if (layerTabs) {{
    layerTabs.innerHTML = "";
    DATA.neuron_catalogs.forEach((cat, i) => {{
      const btn = document.createElement("button");
      btn.className = "tab" + (i === 0 ? " active" : "");
      btn.textContent = `Layer ${{cat.layer_index}} Native MLP`;
      btn.addEventListener("click", () => {{
        layerTabs.querySelectorAll(".tab").forEach((b) => b.classList.remove("active"));
        btn.classList.add("active");
        activeLayer = cat.layer_index;
        drawPoles();
      }});
      layerTabs.appendChild(btn);
    }});
  }}
  document.querySelectorAll("#neuron-pol-tabs .tab").forEach((btn) => {{
    btn.addEventListener("click", () => {{
      document.querySelectorAll("#neuron-pol-tabs .tab").forEach((b) => b.classList.remove("active"));
      btn.classList.add("active");
      activePol = btn.dataset.npol;
      drawPoles();
    }});
  }});
  drawPoles();
}})();

(function initCircuits() {{
  if (!DATA.circuit_reports || !DATA.circuit_reports.length) return;
  const viewTabs = document.getElementById("circuit-view-tabs");
  const svgWrap = document.getElementById("circuit-svg-wrap");
  const headsRow = document.getElementById("circuit-heads-row");
  const comboTbl = document.getElementById("combo-showdown-tbl");

  function prettyTitle(cr) {{
    if (cr.comparison_kind === "mtl_anchoring_prompt") return `MTL Anchoring (L${{cr.target_layer}} Prompt Shift: Attn vs MLP)`;
    return `Prose Style Attribution (L${{cr.target_layer}} Contrastive Eval)`;
  }}

  function drawCircuitReport(idx) {{
    const cr = DATA.circuit_reports[idx];
    if (!cr || !svgWrap) return;
    const rows = cr.layers || [];
    const maxAbs = Math.max(0.5, ...rows.map((r) => Math.max(Math.abs(r.attn_contrib), Math.abs(r.mlp_contrib))));
    const w = 760, h = 235, padL = 48, padR = 16, padT = 26, padB = 34;
    const plotW = w - padL - padR;
    const plotH = h - padT - padB;
    const zeroY = padT + plotH * 0.65;
    const scaleUp = (zeroY - padT) / maxAbs;
    const scaleDn = (padT + plotH - zeroY) / maxAbs;
    const step = plotW / Math.max(1, rows.length);
    const barW = Math.max(4, step * 0.36);

    let bars = `<line x1="${{padL}}" y1="${{zeroY.toFixed(1)}}" x2="${{w - padR}}" y2="${{zeroY.toFixed(1)}}" stroke="#475569" stroke-width="1.2" />`;
    rows.forEach((r, i) => {{
      const cx = padL + i * step + step * 0.5;
      const aVal = r.attn_contrib;
      const mVal = r.mlp_contrib;
      const aH = Math.abs(aVal) * (aVal >= 0 ? scaleUp : scaleDn);
      const mH = Math.abs(mVal) * (mVal >= 0 ? scaleUp : scaleDn);
      const aY = aVal >= 0 ? zeroY - aH : zeroY;
      const mY = mVal >= 0 ? zeroY - mH : zeroY;
      bars += `<rect x="${{(cx - barW - 1).toFixed(1)}}" y="${{aY.toFixed(1)}}" width="${{barW.toFixed(1)}}" height="${{Math.max(1, aH).toFixed(1)}}" fill="#38bdf8" opacity="0.9"><title>L${{r.layer_index}} Attn: ${{aVal.toFixed(3)}}</title></rect>`;
      bars += `<rect x="${{(cx + 1).toFixed(1)}}" y="${{mY.toFixed(1)}}" width="${{barW.toFixed(1)}}" height="${{Math.max(1, mH).toFixed(1)}}" fill="#a78bfa" opacity="0.9"><title>L${{r.layer_index}} MLP: ${{mVal.toFixed(3)}}</title></rect>`;
      if (rows.length <= 14 || r.layer_index % 2 === 0 || r.layer_index === cr.target_layer) {{
        bars += `<text x="${{cx.toFixed(1)}}" y="${{h - 12}}" text-anchor="middle" fill="#94a3b8" font-size="10">L${{r.layer_index}}</text>`;
      }}
    }});
    const summaryTxt = `Total Attn: ${{cr.total_attn_contrib >= 0 ? "+" : ""}}${{cr.total_attn_contrib.toFixed(2)}}  |  Total MLP: ${{cr.total_mlp_contrib >= 0 ? "+" : ""}}${{cr.total_mlp_contrib.toFixed(2)}}  (Attn |share|: ${{(cr.attn_abs_share * 100).toFixed(1)}}%)`;
    svgWrap.innerHTML =
      `<svg viewBox="0 0 ${{w}} ${{h}}" class="auroc-svg" role="img" aria-label="Attention vs MLP attribution">` +
      `<rect x="${{padL}}" y="8" width="10" height="10" fill="#38bdf8" /><text x="${{padL + 14}}" y="17" fill="#cbd5e1" font-size="11">Attention</text>` +
      `<rect x="${{padL + 78}}" y="8" width="10" height="10" fill="#a78bfa" /><text x="${{padL + 92}}" y="17" fill="#cbd5e1" font-size="11">MLP</text>` +
      `<text x="${{w - padR}}" y="17" text-anchor="end" fill="#fbbf24" font-size="11" font-weight="600">${{summaryTxt}}</text>` +
      bars +
      `<text x="${{padL - 6}}" y="${{zeroY + 4}}" text-anchor="end" fill="#94a3b8" font-size="10">0</text>` +
      `</svg>`;

    if (headsRow) {{
      headsRow.innerHTML = "";
      const lbl = document.createElement("span");
      lbl.textContent = "Top Individual Attention Heads:";
      headsRow.appendChild(lbl);
      (cr.heads || []).slice(0, 6).forEach((hd) => {{
        const chip = document.createElement("span");
        chip.className = "tok-chip";
        chip.textContent = `${{hd.head_label}} (${{hd.contrib >= 0 ? "+" : ""}}${{hd.contrib.toFixed(2)}})`;
        headsRow.appendChild(chip);
      }});
    }}
  }}

  if (viewTabs) {{
    viewTabs.innerHTML = "";
    DATA.circuit_reports.forEach((cr, i) => {{
      const btn = document.createElement("button");
      btn.className = "tab" + (i === 0 ? " active" : "");
      btn.textContent = prettyTitle(cr);
      btn.addEventListener("click", () => {{
        viewTabs.querySelectorAll(".tab").forEach((b) => b.classList.remove("active"));
        btn.classList.add("active");
        drawCircuitReport(i);
      }});
      viewTabs.appendChild(btn);
    }});
    drawCircuitReport(0);
  }}

  function drawComboTable(suite) {{
    if (!comboTbl) return;
    const rows = (DATA.combo_eval && DATA.combo_eval[suite]) || [];
    if (!rows.length) {{
      comboTbl.innerHTML = "";
      return;
    }}
    const isCont = suite === "continuity";
    comboTbl.innerHTML = "";
    const thead = document.createElement("tr");
    const cols = isCont
      ? ["Method / Arm", "Judge (0-100)", "Continuity", "Fluency", "Voice", "Win% vs Base [95% CI]"]
      : ["Method / Arm", "Judge (0-100)", "Idiom", "Fluency", "Voice", "No-Omit %", "Win% vs Base [95% CI]"];
    cols.forEach((c) => {{
      const th = document.createElement("th");
      th.textContent = c;
      thead.appendChild(th);
    }});
    comboTbl.appendChild(thead);
    rows.forEach((r) => {{
      const tr = document.createElement("tr");
      if (r.label.includes("Sub L11 Dialogue") || r.label.includes("L11 Dial") || r.label.includes("Sub L11 Syntax")) tr.className = "winner";
      else if (r.label.startsWith("FS Base")) tr.className = "base-row";
      const ci = (r.ci_low != null && r.ci_high != null) ? ` [${{r.ci_low.toFixed(1)}}–${{r.ci_high.toFixed(1)}}%]` : "";
      const winStr = r.win_rate != null ? `${{r.win_rate.toFixed(1)}}%${{ci}}` : "-";
      const cells = isCont
        ? [r.label, r.judge != null ? r.judge.toFixed(2) : "-", r.continuity != null ? r.continuity.toFixed(2) : "-", r.fluency != null ? r.fluency.toFixed(2) : "-", r.voice != null ? r.voice.toFixed(2) : "-", winStr]
        : [r.label, r.judge != null ? r.judge.toFixed(2) : "-", r.idiom != null ? r.idiom.toFixed(2) : "-", r.fluency != null ? r.fluency.toFixed(2) : "-", r.voice != null ? r.voice.toFixed(2) : "-", r.no_omit != null ? `${{(r.no_omit * 100).toFixed(1)}}%` : "-", winStr];
      cells.forEach((val, idx) => {{
        const td = document.createElement("td");
        if (idx === 0 || idx === 1) {{
          const st = document.createElement("strong");
          st.textContent = val;
          td.appendChild(st);
        }} else {{
          td.textContent = val;
        }}
        tr.appendChild(td);
      }});
      comboTbl.appendChild(tr);
    }});
  }}

  document.querySelectorAll("#combo-eval-tabs .tab").forEach((btn) => {{
    btn.addEventListener("click", () => {{
      document.querySelectorAll("#combo-eval-tabs .tab").forEach((b) => b.classList.remove("active"));
      btn.classList.add("active");
      drawComboTable(btn.dataset.csuite);
    }});
  }});
  drawComboTable("stress");
}})();

(function initExp7() {{
  const exp7 = DATA.exp7_summary;
  if (!exp7 || !exp7.models || !exp7.models.length) return;
  const metaGrid = document.getElementById("exp7-meta-grid");
  const tabsEl = document.getElementById("exp7-model-tabs");
  const tbl = document.getElementById("exp7-showdown-tbl");

  if (metaGrid) {{
    metaGrid.innerHTML = "";
    exp7.models.forEach((m) => {{
      const lr = m.loreft_summary || {{}};
      const saes = (m.sae_summary || []).map((s) => `L${{s.layer}} EV=${{(s.explained_variance * 100).toFixed(1)}}% (dead ${{(s.dead_latent_fraction * 100).toFixed(1)}}%)`).join(" &middot; ");
      const dGood = Object.entries(lr.mean_delta_norm_good || {{}}).map(([k, v]) => `L${{k}}=${{Number(v).toFixed(2)}}`).join(", ");
      const ratios = Object.entries(lr.stiff_over_good_delta_ratio || {{}}).map(([k, v]) => `L${{k}}=${{Number(v).toFixed(3)}}`).join(", ");
      const box = document.createElement("div");
      box.className = "kl-box";
      box.innerHTML =
        `<strong>${{m.label}}</strong><br/>` +
        `Top-K SAEs (4&times;, k=32): ${{saes}}<br/>` +
        `QR LoReFT (<code>r=${{lr.rank}}</code>, <code>${{(lr.trainable_params || 0).toLocaleString()}}</code> params): ` +
        `loss <code>${{Number(lr.initial_loss).toFixed(3)}} &rarr; ${{Number(lr.final_loss).toFixed(3)}}</code> ` +
        `(eval <code>${{Number(lr.initial_eval_loss).toFixed(3)}} &rarr; ${{Number(lr.eval_loss).toFixed(3)}}</code>)<br/>` +
        `&Vert;&Delta;h&Vert;<sub>good</sub>: <code>${{dGood}}</code> &middot; stiff/good ratio: <code>${{ratios}}</code>`;
      metaGrid.appendChild(box);
    }});
  }}

  function drawModel(idx) {{
    const m = exp7.models[idx];
    if (!m || !tbl) return;
    tbl.innerHTML = "";
    const thead = document.createElement("tr");
    ["Arm (232 segs)", "Prompt Tok", "Warn", "Stress (24)", "Cont (48)", "OOD Idiom (60)", "Drama (100)", "Blind OOD (160)", "4-Suite Avg", "4-Suite Win%"].forEach((c) => {{
      const th = document.createElement("th");
      th.textContent = c;
      thead.appendChild(th);
    }});
    tbl.appendChild(thead);
    const baseOod = (m.arms[0] && m.arms[0].avg_ood_judge) || 0;
    m.arms.forEach((a) => {{
      const tr = document.createElement("tr");
      const isBase = a.arm === "Unsteered_0p0";
      const isBestOod = a.avg_ood_judge >= baseOod + 0.5 && a.total_warnings === 0 && !a.arm.includes("RandCtrl");
      const isSafeSae = a.arm.startsWith("SAE_AblateStiff") && a.total_warnings === 0;
      if (isBase) tr.className = "base-row";
      else if (isBestOod || isSafeSae) tr.className = "winner";
      const s = a.suites;
      const cells = [
        a.arm,
        `${{a.prompt_token_mult.toFixed(2)}}x`,
        String(a.total_warnings),
        s.stress.judge.toFixed(2),
        s.continuity.judge.toFixed(2),
        s.ood_idiom.judge.toFixed(2),
        s.ood_drama.judge.toFixed(2),
        `${{a.avg_ood_judge.toFixed(2)}} (${{(a.avg_ood_judge - baseOod) >= 0 ? "+" : ""}}${{(a.avg_ood_judge - baseOod).toFixed(2)}})`,
        a.avg_4suite_judge.toFixed(2),
        `${{a.avg_4suite_win.toFixed(1)}}%`,
      ];
      cells.forEach((val, ci) => {{
        const td = document.createElement("td");
        if (ci === 0 || ci === 7 || ci === 8) {{
          const st = document.createElement("strong");
          st.textContent = val;
          td.appendChild(st);
        }} else {{
          td.textContent = val;
        }}
        tr.appendChild(td);
      }});
      tbl.appendChild(tr);
    }});
  }}

  if (tabsEl) {{
    tabsEl.innerHTML = "";
    exp7.models.forEach((m, i) => {{
      const btn = document.createElement("button");
      btn.className = "tab" + (i === 0 ? " active" : "");
      btn.textContent = m.label;
      btn.addEventListener("click", () => {{
        tabsEl.querySelectorAll(".tab").forEach((b) => b.classList.remove("active"));
        btn.classList.add("active");
        drawModel(i);
      }});
      tabsEl.appendChild(btn);
    }});
    drawModel(0);
  }}
}})();
</script>
</body>
</html>
"""


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Render standalone HTML interactive X-Ray demo.")
    parser.add_argument("--xray-json", action="append", required=True, help="Verified XRayDocument JSON path(s).")
    parser.add_argument("--xray-groups-json", default=None, help="Optional Before/After paired XRay groups JSON.")
    parser.add_argument("--gallery-json", default=None, help="Optional alpha-slider gallery JSON.")
    parser.add_argument("--probe-sweep-json", default=None, help="Optional probe_sweep_*.json.")
    parser.add_argument("--sae-catalog-json", default=None, help="Optional sae_catalog_*.json.")
    parser.add_argument("--neuron-catalog-json", action="append", default=[], help="Optional neuron_poles_*.json (repeatable).")
    parser.add_argument("--tail-kl-json", action="append", default=[], help="Optional tail_kl_*.json (repeatable).")
    parser.add_argument("--neuron-eval-stress-json", default=None, help="Optional eval_neurons_stress.json.")
    parser.add_argument("--neuron-eval-continuity-json", default=None, help="Optional eval_neurons_continuity.json.")
    parser.add_argument("--circuit-report-json", action="append", default=[], help="Optional circuit_attr_*.json (repeatable).")
    parser.add_argument("--combo-eval-stress-json", default=None, help="Optional eval_combo_stress.json.")
    parser.add_argument("--combo-eval-continuity-json", default=None, help="Optional eval_combo_continuity.json.")
    parser.add_argument("--dpo-shift-e4b-json", default=None, help="Optional E4B 42-layer DPO shift JSON.")
    parser.add_argument("--dpo-shift-12b-json", default=None, help="Optional 12B 48-layer DPO shift JSON.")
    parser.add_argument("--dpo-gate-json", default=None, help="Optional 4-suite DPO anti-overfitting gate summary JSON.")
    parser.add_argument("--exp7-summary-json", default=None, help="Optional Experiment 7 (arXiv:2505.16612) showdown summary JSON.")
    parser.add_argument("--title", default="Translationese X-Ray & Causal Steering Demo")
    parser.add_argument("--output-html", required=True)
    args = parser.parse_args(argv)

    xray_docs = [
        load_xray_json(Path(p).read_text(encoding="utf-8-sig")) for p in args.xray_json
    ]
    xray_groups = (
        json.loads(Path(args.xray_groups_json).read_text(encoding="utf-8-sig"))
        if args.xray_groups_json
        else ()
    )
    gallery = (
        json.loads(Path(args.gallery_json).read_text(encoding="utf-8-sig"))
        if args.gallery_json
        else ()
    )
    probe_sweep = (
        json.loads(Path(args.probe_sweep_json).read_text(encoding="utf-8-sig"))
        if args.probe_sweep_json
        else None
    )
    sae_catalog = (
        load_sae_catalog_json(Path(args.sae_catalog_json).read_text(encoding="utf-8-sig"))
        if args.sae_catalog_json
        else None
    )
    neuron_catalogs = [
        load_neuron_pole_catalog_json(Path(p).read_text(encoding="utf-8-sig"))
        for p in args.neuron_catalog_json
    ]
    tail_kl_reports = [
        json.loads(Path(p).read_text(encoding="utf-8-sig"))
        for p in args.tail_kl_json
    ]
    neuron_eval_stress = (
        json.loads(Path(args.neuron_eval_stress_json).read_text(encoding="utf-8-sig"))
        if args.neuron_eval_stress_json
        else None
    )
    neuron_eval_continuity = (
        json.loads(Path(args.neuron_eval_continuity_json).read_text(encoding="utf-8-sig"))
        if args.neuron_eval_continuity_json
        else None
    )
    circuit_reports = [
        load_circuit_report_json(Path(p).read_text(encoding="utf-8-sig"))
        for p in args.circuit_report_json
    ]
    combo_eval_stress = (
        json.loads(Path(args.combo_eval_stress_json).read_text(encoding="utf-8-sig"))
        if args.combo_eval_stress_json
        else None
    )
    combo_eval_continuity = (
        json.loads(Path(args.combo_eval_continuity_json).read_text(encoding="utf-8-sig"))
        if args.combo_eval_continuity_json
        else None
    )
    dpo_shift_e4b = (
        json.loads(Path(args.dpo_shift_e4b_json).read_text(encoding="utf-8-sig"))
        if args.dpo_shift_e4b_json
        else None
    )
    dpo_shift_12b = (
        json.loads(Path(args.dpo_shift_12b_json).read_text(encoding="utf-8-sig"))
        if args.dpo_shift_12b_json
        else None
    )
    dpo_gate_summary = (
        json.loads(Path(args.dpo_gate_json).read_text(encoding="utf-8-sig"))
        if args.dpo_gate_json
        else None
    )
    exp7_summary = (
        json.loads(Path(args.exp7_summary_json).read_text(encoding="utf-8-sig"))
        if args.exp7_summary_json
        else None
    )

    rendered = render_xray_demo_html(
        title=args.title,
        xray_docs=xray_docs,
        xray_groups=xray_groups,
        alpha_gallery=gallery,
        probe_sweep=probe_sweep,
        sae_catalog=sae_catalog,
        neuron_catalogs=neuron_catalogs,
        tail_kl_reports=tail_kl_reports,
        neuron_eval_stress=neuron_eval_stress,
        neuron_eval_continuity=neuron_eval_continuity,
        circuit_reports=circuit_reports,
        combo_eval_stress=combo_eval_stress,
        combo_eval_continuity=combo_eval_continuity,
        dpo_shift_e4b=dpo_shift_e4b,
        dpo_shift_12b=dpo_shift_12b,
        dpo_gate_summary=dpo_gate_summary,
        exp7_summary=exp7_summary,
    )
    out_path = Path(args.output_html)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(rendered, encoding="utf-8")
    print(f"[done] Wrote standalone interactive HTML demo -> {out_path} ({len(rendered):,} bytes)", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
