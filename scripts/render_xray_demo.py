#!/usr/bin/env python3
"""Render a single self-contained interactive HTML demo from verified Part 2 JSON IRs.

Zero external CDNs or backend required (GitHub Pages ready). Displays:
1. Interactive Translationese X-Ray token heatmap (hover any token for layer projection,
   z-score, stiffness, and matched deterministic error spans).
2. Live alpha-slider steering gallery (negative control -> base -> steered -> reference).
3. Optional layer-by-layer OOD Probe AUROC SVG chart + 3x3 sub-factor cosine matrix.
4. Optional Tiny Top-K SAE monosemantic feature explorer.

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
    width, height = 760, 260
    pad_l, pad_r, pad_t, pad_b = 52, 24, 20, 38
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
        grid_lines.append(
            f'<line x1="{pad_l}" y1="{yy:.1f}" x2="{width - pad_r}" y2="{yy:.1f}" '
            f'stroke="#2a3142" stroke-dasharray="3,4" />'
            f'<text x="{pad_l - 8}" y="{yy + 4:.1f}" text-anchor="end" fill="#8b95a7" font-size="11">{tick:.1f}</text>'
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
        + f'<text x="{min(width - 130, bx + 10):.1f}" y="{max(24, by - 8):.1f}" fill="#fbbf24" font-size="12" font-weight="600">'
        + f"l* = L{best_idx} ({best_val:.3f})</text>"
        + f'<text x="{pad_l + plot_w / 2:.1f}" y="{height - 8}" text-anchor="middle" fill="#94a3b8" font-size="12">'
        + f"Decoder Layer Index (0 .. {len(layers) - 1})</text>"
        + "</svg>"
    )


def render_xray_demo_html(
    *,
    title: str,
    xray_docs: Sequence[XRayDocument],
    alpha_gallery: Sequence[Mapping[str, Any]] = (),
    probe_sweep: Mapping[str, Any] | None = None,
    sae_catalog: SAEFeatureCatalog | None = None,
) -> str:
    """Build a complete self-contained HTML string from verified interpretability artifacts."""
    if not xray_docs:
        raise ValueError("xray_docs must contain at least one XRayDocument")
    for doc in xray_docs:
        assert_valid_xray_document(doc)
    if sae_catalog is not None:
        assert_valid_sae_catalog(sae_catalog)

    payload = {
        "xray_docs": [d.to_dict() for d in xray_docs],
        "alpha_gallery": list(alpha_gallery),
        "cosine_matrix": (probe_sweep or {}).get("subfactor_cosine_matrix", {}),
        "sae_features": [f.to_dict() for f in sae_catalog.features] if sae_catalog else [],
        "sae_training": sae_catalog.training.to_dict() if sae_catalog else None,
    }
    probe_svg = _render_probe_svg((probe_sweep or {}).get("layers", ()))
    escaped_title = html.escape(title)
    data_json = _safe_json_for_script(payload)

    probe_section = (
        f"""
    <section class="card" id="probe-section">
      <h2>Layer-by-Layer Translationese Localization &amp; Sub-Factor Geometry</h2>
      <p class="sub">Solid green: Linear Probe OOD AUROC &middot; Dashed blue: CAA Eval AUROC &middot; Gold dot: Peak layer l*</p>
      {probe_svg}
      <div id="cosine-wrap"></div>
    </section>"""
        if probe_svg
        else ""
    )

    gallery_section = (
        """
    <section class="card" id="slider-section">
      <h2>Live Causal Steering (&alpha;-Slider Gallery)</h2>
      <p class="sub">Drag from negative control (injected translationese) through base (0.0) to steered prose and frontier reference.</p>
      <div class="controls">
        <label>Passage <select id="gallery-select"></select></label>
        <label class="slider-label">Steering Arm: <strong id="alpha-badge"></strong>
          <input id="alpha-slider" type="range" min="0" max="0" step="1" value="0" />
        </label>
      </div>
      <div class="source-box" id="gallery-source"></div>
      <div class="output-box" id="gallery-output"></div>
      <div class="metrics-row" id="gallery-metrics"></div>
    </section>"""
        if alpha_gallery
        else ""
    )

    sae_section = (
        """
    <section class="card" id="sae-section">
      <h2>Tiny Top-K SAE Monosemantic Feature Explorer</h2>
      <p class="sub" id="sae-meta"></p>
      <div class="sae-tabs">
        <button class="tab active" data-pol="stiff_mtl">Top Stiff-MTL Features</button>
        <button class="tab" data-pol="natural_prose">Top Natural-Prose Features</button>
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
    --bg: #0b1020; --card: #121a2e; --border: #23304d;
    --text: #e2e8f0; --muted: #94a3b8; --accent: #38bdf8;
    --bad: #ef4444; --good: #22c55e; --warn: #f59e0b;
  }}
  * {{ box-sizing: border-box; }}
  body {{ margin: 0; font-family: system-ui, -apple-system, Segoe UI, Roboto, sans-serif;
    background: var(--bg); color: var(--text); line-height: 1.55; padding: 24px 16px 64px; }}
  .wrap {{ max-width: 980px; margin: 0 auto; display: flex; flex-direction: column; gap: 20px; }}
  header h1 {{ margin: 0 0 6px; font-size: 1.65rem; letter-spacing: -0.02em; }}
  header p {{ margin: 0; color: var(--muted); font-size: 0.95rem; }}
  .card {{ background: var(--card); border: 1px solid var(--border); border-radius: 14px; padding: 20px; }}
  .card h2 {{ margin: 0 0 6px; font-size: 1.15rem; }}
  .sub {{ margin: 0 0 14px; color: var(--muted); font-size: 0.88rem; }}
  .controls {{ display: flex; flex-wrap: wrap; gap: 14px; align-items: center; margin-bottom: 14px; }}
  select {{ background: #0f172a; color: var(--text); border: 1px solid var(--border);
    border-radius: 8px; padding: 6px 10px; font-size: 0.9rem; }}
  .slider-label {{ flex: 1; min-width: 240px; display: flex; flex-direction: column; gap: 4px; font-size: 0.9rem; }}
  input[type=range] {{ width: 100%; accent-color: var(--accent); }}
  .xray-canvas {{ background: #0d1424; border: 1px solid var(--border); border-radius: 10px;
    padding: 16px; font-size: 1.04rem; line-height: 1.9; white-space: pre-wrap; }}
  .tok {{ padding: 2px 3px; border-radius: 4px; cursor: pointer; transition: outline 0.1s; }}
  .tok:hover {{ outline: 1.5px solid #fff; }}
  .inspector {{ margin-top: 12px; display: flex; flex-wrap: wrap; gap: 12px; font-size: 0.86rem;
    color: var(--muted); background: #0d1424; border: 1px solid var(--border); border-radius: 8px; padding: 10px 12px; }}
  .inspector strong {{ color: var(--text); }}
  .legend {{ display: flex; align-items: center; gap: 8px; font-size: 0.82rem; color: var(--muted); margin-top: 8px; }}
  .legend-bar {{ width: 140px; height: 10px; border-radius: 999px;
    background: linear-gradient(90deg, rgba(34,197,94,0.65), rgba(148,163,184,0.12), rgba(239,68,68,0.75)); }}
  .source-box, .output-box {{ background: #0d1424; border: 1px solid var(--border); border-radius: 10px;
    padding: 14px; margin-bottom: 10px; white-space: pre-wrap; }}
  .source-box {{ color: var(--muted); font-size: 0.92rem; }}
  .output-box {{ font-size: 1.03rem; }}
  .metrics-row {{ display: flex; flex-wrap: wrap; gap: 8px; }}
  .pill {{ background: #1e293b; border: 1px solid var(--border); border-radius: 999px;
    padding: 4px 10px; font-size: 0.82rem; color: var(--text); }}
  .auroc-svg {{ width: 100%; height: auto; background: #0d1424; border: 1px solid var(--border); border-radius: 10px; }}
  table.cos {{ width: 100%; border-collapse: collapse; margin-top: 14px; font-size: 0.86rem; }}
  table.cos th, table.cos td {{ border: 1px solid var(--border); padding: 6px 8px; text-align: center; }}
  .sae-tabs {{ display: flex; gap: 8px; margin-bottom: 12px; }}
  .tab {{ background: #0f172a; color: var(--muted); border: 1px solid var(--border);
    border-radius: 8px; padding: 6px 12px; cursor: pointer; font-size: 0.86rem; }}
  .tab.active {{ color: var(--text); border-color: var(--accent); background: #172554; }}
  .sae-card {{ background: #0d1424; border: 1px solid var(--border); border-radius: 10px;
    padding: 12px; margin-bottom: 10px; }}
  .sae-head {{ display: flex; justify-content: space-between; flex-wrap: wrap; gap: 8px; margin-bottom: 6px; font-size: 0.88rem; }}
  .sae-ex {{ font-family: ui-monospace, SFMono-Regular, Consolas, monospace; font-size: 0.82rem;
    color: #cbd5e1; margin: 4px 0; }}
</style>
</head>
<body>
<div class="wrap">
  <header>
    <h1>{escaped_title}</h1>
    <p>Interactive mechanistic interpretability demo for Korean-to-English webnovel translationese localization &amp; causal steering.</p>
  </header>

  <section class="card">
    <h2>Interactive Translationese X-Ray</h2>
    <p class="sub">Hover any token to inspect its middle-layer residual projection onto the translationese direction (red = stiff MTL, green = natural prose).</p>
    <div class="controls">
      <label>Document <select id="xray-select"></select></label>
      <span class="pill" id="xray-summary"></span>
    </div>
    <div class="xray-canvas" id="xray-canvas"></div>
    <div class="legend">
      <span>Natural prose</span><span class="legend-bar"></span><span>Stiff MTL / translationese</span>
    </div>
    <div class="inspector" id="xray-inspector">Hover over a token above to inspect its exact residual projection.</div>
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
  const alpha = (0.08 + 0.62 * mag).toFixed(3);
  return clamped >= 0 ? `rgba(239, 68, 68, ${{alpha}})` : `rgba(34, 197, 94, ${{alpha}})`;
}}

function renderXRay(idx) {{
  const doc = DATA.xray_docs[idx];
  const canvas = document.getElementById("xray-canvas");
  const inspector = document.getElementById("xray-inspector");
  const summary = document.getElementById("xray-summary");
  summary.textContent = `${{doc.model_id}} · L${{doc.layer_index}} · mean=${{doc.mean_stiffness.toFixed(2)}} · p90=${{doc.p90_stiffness.toFixed(2)}}`;
  canvas.innerHTML = "";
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
      inspector.innerHTML =
        `<span>Token: <strong>${{tok.text.replace(/</g, "&lt;")}}</strong></span>` +
        `<span>Stiffness (-z): <strong>${{tok.stiffness.toFixed(3)}}</strong></span>` +
        `<span>Raw proj: <strong>${{tok.raw_score.toFixed(4)}}</strong></span>` +
        `<span>Span: <strong>[${{tok.char_start}}, ${{tok.char_end}})</strong></span>`;
    }});
    canvas.appendChild(span);
    cursor = Math.max(cursor, tok.char_end);
  }});
  if (cursor < doc.text.length) {{
    canvas.appendChild(document.createTextNode(doc.text.slice(cursor)));
  }}
}}

(function initXRay() {{
  const sel = document.getElementById("xray-select");
  DATA.xray_docs.forEach((doc, i) => {{
    const opt = document.createElement("option");
    opt.value = String(i);
    opt.textContent = `${{doc.doc_id}} (L${{doc.layer_index}}, mean=${{doc.mean_stiffness.toFixed(2)}})`;
    sel.appendChild(opt);
  }});
  sel.addEventListener("change", () => renderXRay(Number(sel.value)));
  renderXRay(0);
}})();

(function initGallery() {{
  if (!DATA.alpha_gallery || !DATA.alpha_gallery.length) return;
  const sel = document.getElementById("gallery-select");
  const slider = document.getElementById("alpha-slider");
  const badge = document.getElementById("alpha-badge");
  const srcEl = document.getElementById("gallery-source");
  const outEl = document.getElementById("gallery-output");
  const metEl = document.getElementById("gallery-metrics");

  function renderStep() {{
    const item = DATA.alpha_gallery[Number(sel.value)];
    const step = item.steps[Number(slider.value)];
    badge.textContent = step.label;
    srcEl.textContent = "KO: " + item.raw_ko + (item.rough_mtl ? "\\nMTL: " + item.rough_mtl : "");
    outEl.textContent = step.text;
    metEl.innerHTML = "";
    Object.entries(step.metrics || {{}}).forEach(([k, v]) => {{
      const pill = document.createElement("span");
      pill.className = "pill";
      pill.textContent = `${{k}}: ${{v}}`;
      metEl.appendChild(pill);
    }});
  }}

  function onPassageChange() {{
    const item = DATA.alpha_gallery[Number(sel.value)];
    slider.max = String(Math.max(0, item.steps.length - 1));
    slider.value = String(Math.floor(item.steps.length / 2));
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
  const keys = Object.keys(mat);
  if (!wrap || !keys.length) return;
  const tbl = document.createElement("table");
  tbl.className = "cos";
  const head = document.createElement("tr");
  head.appendChild(document.createElement("th"));
  keys.forEach((k) => {{
    const th = document.createElement("th");
    th.textContent = k;
    head.appendChild(th);
  }});
  tbl.appendChild(head);
  keys.forEach((rowK) => {{
    const tr = document.createElement("tr");
    const th = document.createElement("th");
    th.textContent = rowK;
    tr.appendChild(th);
    keys.forEach((colK) => {{
      const td = document.createElement("td");
      const val = Number(mat[rowK][colK]);
      td.textContent = val.toFixed(3);
      td.style.backgroundColor = `rgba(56, 189, 248, ${{(Math.abs(val) * 0.45).toFixed(3)}})`;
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
      `d_in=${{tr.config.d_in}} -> d_latent=${{tr.config.d_latent}} (k=${{tr.config.k}}) · ` +
      `R²=${{tr.explained_variance.toFixed(3)}} · dead=${{(tr.dead_latent_fraction * 100).toFixed(1)}}%`;
  }}
  function draw(pol) {{
    list.innerHTML = "";
    DATA.sae_features.filter((f) => f.polarity === pol).slice(0, 12).forEach((f) => {{
      const card = document.createElement("div");
      card.className = "sae-card";
      const hd = document.createElement("div");
      hd.className = "sae-head";
      hd.innerHTML =
        `<strong>Feature #${{f.feature_id}}</strong>` +
        `<span>Cohen's d=${{f.cohens_d.toFixed(2)}} · fire bad=${{(f.fire_rate_bad*100).toFixed(1)}}% vs good=${{(f.fire_rate_good*100).toFixed(1)}}%</span>`;
      card.appendChild(hd);
      (f.examples || []).slice(0, 4).forEach((ex) => {{
        const p = document.createElement("div");
        p.className = "sae-ex";
        p.textContent = `[${{ex.activation.toFixed(2)}}] ${{ex.context_snippet}}`;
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
    parser.add_argument("--gallery-json", default=None, help="Optional alpha-slider gallery JSON.")
    parser.add_argument("--probe-sweep-json", default=None, help="Optional probe_sweep_*.json.")
    parser.add_argument("--sae-catalog-json", default=None, help="Optional sae_catalog_*.json.")
    parser.add_argument("--title", default="Translationese X-Ray & Causal Steering Demo")
    parser.add_argument("--output-html", required=True)
    args = parser.parse_args(argv)

    xray_docs = [
        load_xray_json(Path(p).read_text(encoding="utf-8-sig")) for p in args.xray_json
    ]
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
