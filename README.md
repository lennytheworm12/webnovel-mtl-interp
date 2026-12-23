# webnovel-mtl-interp

**MTL-Repair Benchmarks, Residual-Stream Translationese X-Ray, Causal Activation Steering, and Tiny Top-K SAE Feature Discovery for Korean-to-English Webnovel Translation**

> **Privacy boundary:** This public repository contains only pure library code, unit tests, original synthetic Korean benchmarks (`benchmarks/`), reproducible experiment scripts (`scripts/`), and aggregate evaluation reports (`results/`). No copyrighted novel raws, private chapters, API keys, or model weights are tracked.

---

## Core Scientific Hypothesis

When a small 4B–8B model translates Korean webnovels from scratch, it splits limited capacity across four simultaneous jobs: idiom/vocabulary decoding, glossary fidelity, dropped-subject pronoun & honorific tracking, and literary English voice.

This project investigates a tight two-part question on **`google/gemma-4-E4B-it`** (and `Qwen/Qwen3-8B` confirmation):

1. **Part 1 — MTL-Repair & The Anchoring Paradox (Zero Training):**
   Does giving a small LLM a dirt-cheap rough machine translation (MTL) alongside the raw Korean + glossary offload literal decoding—or does the stiff MTL **anchor** the model's activations into translationese?
   We compare three strictly chunk-aligned decoding modes:
   - **From-Scratch:** `(raw_ko + glossary + rolling_tail) -> English`
   - **Bilingual MTL-Repair:** `(raw_ko + rough_mtl + glossary + rolling_tail) -> English`
   - **Monolingual MTL-Repair:** `(rough_mtl + English-only terminology guide + rolling_tail) -> English`
2. **Part 2 — Translationese X-Ray, Causal Steering & Tiny Top-K SAE:**
   Is *"stiff MTL / translationese"* vs. *"natural literary webnovel prose"* represented as a localized linear direction (or disentangled sub-factor subspace: *literal idioms/calques*, *robotic dialogue/honorifics*, *choppy syntax/rhythm*) in middle-layer residual space?
   - **Visualize** it token-by-token as a live stiffness heatmap validated against deterministic error spans and surface confounders (`char_len`, `is_punctuation`, `log_token_freq`).
   - **Causally steer it out at inference time** (norm-scaled CAA addition + directional MTL erasure, verified with negative steering and matched-norm random-vector controls) to lift `gemini-decision-2` quality & voice without sacrificing faithfulness (`No-Omit %` / Glossary %).
   - **Decompose** layer $l^*$ with a Tiny Top-K Sparse Autoencoder (`d -> 8d`, `k=32`, AuxK revival) to surface monosemantic translationese and literary-prose latents.

---

## Milestone 1 Results (Verified on Colab T4, `google/gemma-4-E4B-it` 4-bit NF4)

### 1. Forward-Hook & Causal Steering Verification (`results/mtl_repair_m1/hook_verify_gemma_4_e4b_it.json`)
- **Model class:** `Gemma4ForConditionalGeneration` (`transformers 5.27.1`)
- **Resolved text decoder path:** `model.language_model.layers` (**42** text layers, `hidden_size=2560`, cleanly excluding vision/audio towers)
- **Stability & safety:** All 42 residual layers finite in `fp16`, `steering_delta_l2 = 109.45` (layer 21 $\alpha=0.1 \to$ layer 41), `hooks_cleaned_up = true`, `peak_vram_gb = 8.68 GB`.

### 2. Part 1 MTL-Repair Scoreboard (`gemini-decision-2`, Anchor = `Qwen3-8B Base`)

All `Gemma-4-E4B-it` MTL-Repair runs completed with **`0` formatting warnings** and **`0` empty segments** (`max_chunk_paragraphs=8`, `repetition_penalty=1.08`, greedy decoding).

| Suite | Mode / Draft | Judge (0–100) | Idiom / Cont. | Fluency | Voice | No-Omit / Comp. | Win% vs `Qwen3-8B Base` |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| **`ko_webnovel_stress_v1`** *(24 segs)* | Raw `mtl` | 26.89 | 2.05 | 2.31 | 1.86 | 42.4% | 5.2% |
| | `NLLB-200-600M` | 14.10 | 1.25 | 1.83 | 1.39 | 33.0% | 1.3% |
| | `Gemma-4-E4B` From-Scratch | 59.58 | 3.52 | 3.63 | **3.10** | 52.4% | 74.6% |
| | `Gemma-4-E4B` **Bi-Repair (`raw mtl`)** | **61.09** | **3.69** | **3.69** | 2.99 | **55.9%** | **80.8%** |
| | `Gemma-4-E4B` Mono-Repair (`raw mtl`) | 48.20 | 2.70 | 3.50 | 3.09 | 18.2% | 42.8% |
| | `Gemma-4-E4B` Bi-Repair (`NLLB`) | 59.47 | 3.62 | **3.69** | 2.97 | 49.3% | 70.0% |
| | `Gemma-4-E4B` Mono-Repair (`NLLB`) | 27.84 | 1.41 | 3.34 | 1.80 | 9.4% | 1.8% |
| **`ko_long_context_continuity_v1`** *(48 segs)* | `NLLB-200-600M` | 11.35 | 1.54 | 1.45 | 1.38 | 1.40 | 1.4% |
| | `Gemma-4-E4B` From-Scratch | 57.99 | **3.26** | 3.32 | **3.11** | **3.62** | 59.1% |
| | `Gemma-4-E4B` **Bi-Repair (`NLLB`)** | **58.40** | 3.17 | **3.58** | 3.04 | 3.51 | **63.1%** |
| | `Gemma-4-E4B` Mono-Repair (`NLLB`) | 24.35 | 1.89 | 2.60 | 1.70 | 1.44 | 3.5% |
| **`ood_idiom_holdout`** *(60 segs)* | `NLLB-200-600M` | 34.65 | 1.42 | 2.90 | 2.51 | 13.7% | 5.7% |
| | `Gemma-4-E4B` **From-Scratch** | **61.18** | **2.98** | 3.60 | **3.29** | **68.1%** | **60.6%** |
| | `Gemma-4-E4B` Bi-Repair (`NLLB`) | 55.26 | 2.61 | 3.68 | 3.23 | 34.5% | 54.1% |
| | `Gemma-4-E4B` Mono-Repair (`NLLB`) | 46.43 | 1.80 | **3.74** | 2.98 | 9.4% | 17.1% |
| **`ood_aihub_drama_test`** *(100 segs)* | `NLLB-200-600M` | 34.78 | 2.31 | 2.37 | 2.33 | 13.7% | 12.0% |
| | `Gemma-4-E4B` **From-Scratch** | **61.76** | **3.71** | 3.27 | **3.44** | **63.3%** | **65.3%** |
| | `Gemma-4-E4B` Bi-Repair (`NLLB`) | 54.27 | 3.36 | **3.36** | 3.23 | 26.0% | 57.1% |
| | `Gemma-4-E4B` Mono-Repair (`NLLB`) | 41.59 | 2.38 | 3.08 | 2.66 | 8.8% | 17.0% |

#### Key Part 1 Finding — **The MTL Anchoring Paradox**
1. **High-coverage MTL helps Bilingual Repair beat From-Scratch — and Monolingual Repair lifts unreadable MTL by +21 pts:** On `ko_webnovel_stress_v1`, `Bi-Repair (raw mtl)` beats `From-Scratch` on Judge (`61.09` vs `59.58`), Pairwise Win% (`80.8%` vs `74.6%`), Idiom (`3.69` vs `3.52`), Fluency (`3.69` vs `3.63`), and No-Omit (`55.9%` vs `52.4%`). Without seeing Korean at all, `Mono-Repair (raw mtl)` lifts raw `mtl` from `26.89 -> 48.20` (`+21.31` pts).
2. **Yet MTL drafts systematically anchor Voice downward (4/4 suites) — and weak NLLB drafts drag Bilingual Repair down by `-5.9` to `-7.5` pts on OOD idioms & drama:** Even though `Bi-Repair` raises surface Fluency on **all 4 suites**, Voice drops on **all 4 suites** (`3.10->2.97/2.99`, `3.11->3.04`, `3.29->3.23`, `3.44->3.23`), and noisy NLLB drafts cut `No-Omit %` in half even with raw Korean sitting right in context. This directly motivates **Part 2**: localizing the translationese/anchoring direction in residual space and causally steering/ablating it out at inference time.

---

## Architecture & Repository Layout

Every stage communicates through explicit, verified JSON/JSONL intermediate representations (`ir.py`, `repair.py`, `interp.py`, `contrastive.py`, `sae.py`) with zero top-level PyTorch imports in the base package:

```text
src/webnovel_tl/
├── ir.py            # Verified ComparisonDocument / SegmentPair JSONL IR
├── translate.py     # Chunked context-conditioned translation + numbered line parser
├── repair.py        # Pure-stdlib Bilingual & Monolingual MTL-Repair + RepairChunk IR
├── interp.py        # Lazy-PyTorch text-layer hooks, CAA, linear probes, XRayDocument IR, SteeringContext
├── contrastive.py   # Matched ContrastivePair IR, length-balance & zero-leakage auditor
├── xray_eval.py     # Anti-BS X-Ray validation (error-span AUROC + surface confounder checks)
├── sae.py           # Tiny Top-K Sparse Autoencoder (AuxK revival, Cohen's d feature ranking)
├── bench.py         # Pure-stdlib chrF++ and deterministic webnovel failure detectors
├── readability.py   # Layer 1 static readability, honorific, pronoun & POV checks
└── judge.py         # Layer 2 calibrated gemini-decision-2 rubric & swapped pairwise A/B

scripts/
├── colab_model_utils.py       # Shared 4-bit NF4 loader for Gemma-4 & Qwen3 on Colab
├── run_mtl_repair_colab.py    # Part 1 hook verification + Bilingual/Monolingual MTL-Repair sweep
├── build_contrastive_pairs.py # Zero-leakage matched contrastive pair builder (4 sub-factors)
├── run_interp_colab.py        # Part 2 probe-sweep, xray-dump, and causal steer-sweep
├── run_sae_colab.py           # Step 5 layer-l* activation caching + Top-K SAE training
├── render_xray_demo.py        # Zero-dependency standalone HTML interactive X-Ray / slider demo
└── run_readability_eval.py    # Layer 1 static + Layer 2 gemini-decision-2 scorer

benchmarks/                    # Original public synthetic Korean test & seed suites
results/                       # Public hook telemetry, scoreboards, and contrastive audit stats
tests/                         # Fast hermetic unit tests (CPU PyTorch + pure-stdlib)
```

---

## Quickstart

```bash
# Install editable with dev dependencies and run full unit test suite
pip install -e ".[dev]"
python -m pytest -v

# Verify residual hooks on Colab / CUDA GPU
python scripts/run_mtl_repair_colab.py \
  --model google/gemma-4-E4B-it --hooks-only --output-dir outputs/

# Run Part 2 layer-sweep probing + 3x3 sub-factor geometry
python scripts/run_interp_colab.py probe-sweep \
  --model google/gemma-4-E4B-it \
  --pairs-jsonl data/interp/contrastive_pairs.jsonl \
  --output-dir outputs/interp/

# Render standalone GitHub-Pages-ready interactive HTML demo
python scripts/render_xray_demo.py \
  --xray-json outputs/interp/sample.xray.json \
  --probe-sweep-json outputs/interp/probe_sweep_gemma_4_e4b_it.json \
  --output-html docs/index.html
```

---

## Roadmap

- [x] **Milestone 1 (Core):** `repair.py`, `interp.py`, `Gemma-4-E4B-it` 42-layer hook verification, and 4-suite `gemini-decision-2` MTL-Repair benchmark establishing the Anchoring Paradox.
- [x] **Milestone 2 (Local Prep):** `contrastive.py` + audited `400`-pair zero-leakage dataset (`mean len_ratio = 0.998`), `xray_eval.py`, `sae.py`, Colab runners, and standalone HTML demo renderer.
- [ ] **Milestone 2 (GPU Runs on Colab):**
  - Layer-by-layer OOD Probe AUROC sweep + 3×3 sub-factor cosine similarity matrix on `Gemma-4-E4B-it`
  - Token-level Translationese X-Ray + Anti-BS error-span & confounder validation
  - Causal steering Pareto sweep (CAA $\alpha$, directional MTL erasure, negative & random-vector controls)
  - Tiny Top-K SAE (`d=2560 -> 20480`, `k=32`) feature discovery on layer $l^*$
  - Confirmation sweep on `Qwen/Qwen3-8B` + live GitHub Pages interactive demo (`docs/index.html`)

## License

MIT — see [LICENSE](LICENSE).
