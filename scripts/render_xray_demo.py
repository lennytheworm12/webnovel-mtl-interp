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

from webnovel_tl.interp import XRayDocument, assert_valid_xray_document, load_xray_json  # noqa: E402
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


def render_xray_demo_html(
    *,
    title: str,
    xray_docs: Sequence[XRayDocument],
    xray_groups: Sequence[Mapping[str, Any]] = (),
    alpha_gallery: Sequence[Mapping[str, Any]] = (),
    probe_sweep: Mapping[str, Any] | None = None,
    sae_catalog: SAEFeatureCatalog | None = None,
    repo_url: str = "https://github.com/lennytheworm12/webnovel-mtl-interp",
) -> str:
    """Build a complete self-contained HTML string from verified interpretability artifacts."""
    if not xray_docs:
        raise ValueError("xray_docs must contain at least one XRayDocument")
    for doc in xray_docs:
        assert_valid_xray_document(doc)
    if sae_catalog is not None:
        assert_valid_sae_catalog(sae_catalog)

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

    payload = {
        "xray_docs": {d.doc_id: d.to_dict() for d in xray_docs},
        "xray_groups": resolved_groups,
        "alpha_gallery": list(alpha_gallery),
        "cosine_matrix": (probe_sweep or {}).get("subfactor_cosine_matrix", {}),
        "sae_features": [f.to_dict() for f in sae_catalog.features] if sae_catalog else [],
        "sae_training": sae_catalog.training.to_dict() if sae_catalog else None,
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

    rendered = render_xray_demo_html(
        title=args.title,
        xray_docs=xray_docs,
        xray_groups=xray_groups,
        alpha_gallery=gallery,
        probe_sweep=probe_sweep,
        sae_catalog=sae_catalog,
    )
    out_path = Path(args.output_html)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(rendered, encoding="utf-8")
    print(f"[done] Wrote standalone interactive HTML demo -> {out_path} ({len(rendered):,} bytes)", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
