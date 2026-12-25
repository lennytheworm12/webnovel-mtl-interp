# webnovel-mtl-interp

**MTL-Repair Benchmarks, Residual-Stream Translationese X-Ray, Causal Activation Steering, and Tiny Top-K SAE Feature Discovery for Korean-to-English Webnovel Translation**

**[Live Interactive Demo (GitHub Pages)](https://lennytheworm12.github.io/webnovel-mtl-interp/)** — explore the token-level Translationese X-Ray, live $\alpha$-slider causal steering gallery, 42-layer OOD AUROC curve, 3×3 sub-factor cosine matrix, and `L11` Top-K SAE feature explorer directly in your browser.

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
2. **Yet MTL drafts systematically anchor Voice downward (4/4 suites) — and weak NLLB drafts drag Bilingual Repair down by `-5.9` to `-7.5` pts on OOD idioms & drama:** Even though `Bi-Repair` raises surface Fluency on **all 4 suites**, Voice drops on **all 4 suites** (`3.10->2.97/2.99`, `3.11->3.04`, `3.29->3.23`, `3.44->3.23`), and noisy NLLB drafts cut `No-Omit %` in half even with raw Korean sitting right in context.

---

## Milestone 2 Results — Mechanistic Interpretability on `google/gemma-4-E4B-it`

Total Colab GPU compute across all 4 Part 2 stages (42-layer probing, token X-Ray, 24-arm causal steering, and Top-K SAE training): **`1.65 CU`** on Tesla T4 + **`$0.031`** `gemini-decision-2` API.

### 1. 42-Layer Probing & Sub-Factor Geometry (`results/part2_gemma4/probe_sweep_gemma_4_e4b_it.json`)
Trained on `320` fact-matched, length-balanced (`mean len_ratio = 0.998`) contrastive pairs and evaluated on `80` held-out pairs + `390` unseen real OOD pairs (`ood_wmt24pp_literary`, `ood_aihub_drama_test`, `ood_idiom_holdout`, `ko_webnovel_stress_v1`):
- **Two-lobe localization across 42 layers:**
  - **Early-mid lobe (`L10–L12`, ~26% depth):** `L10` peaks on OOD Linear Probe (**`0.724`** mean OOD AUROC; **`0.853`** eval, **`0.781`** WMT24++, **`0.749`** Idiom, **`0.844`** Stress raw MTL); `L11` peaks on OOD CAA (**`0.702`** mean OOD AUROC; **`0.799`** Stress CAA / **`0.849`** Stress probe).
  - **Mid-upper lobe (`L26–L28`, ~62–67% depth):** `L26` peaks on the upper lobe (`0.708` OOD probe, `0.816` Stress probe).
- **Sub-Factor Disentanglement (Cosine Similarity Matrix at `L10`):**

| Sub-Factor Direction | `idiom_calque` | `dialogue_honorific` | `syntax_rhythm` | `overall_caa` |
| :--- | ---: | ---: | ---: | ---: |
| **`idiom_calque`** | `1.000` | **`0.082`** | `0.413` | `0.651` |
| **`dialogue_honorific`** | **`0.082`** | `1.000` | `0.272` | `0.575` |
| **`syntax_rhythm`** | `0.413` | `0.272` | `1.000` | `0.815` |

> **Finding:** *"Translationese"* is **not** a single monolithic direction inside `Gemma-4-E4B-it`—**literal idioms/calques and robotic dialogue/honorifics are nearly orthogonal (`cos = 0.082`)**! That explains why MTL-Repair can lift surface fluency while leaving character voice anchored.

### 2. Token-Level Translationese X-Ray & Anti-BS Validation (`results/part2_gemma4/xray_validation_all.md`)
- **Mean internal stiffness mirrors Part 1 MTL anchoring** (zero supervision from Stress): `raw_mtl` **`+0.435`** $\to$ `Mono-Repair` `-0.140` $\to$ `Bi-Repair` `-0.386` $\to$ `From-Scratch` **`-0.402`**.
- **Anti-BS Validation (`120` docs / `2,198` tokens across 5 tracks):**
  - **Error-Span Token AUROC:** **`0.7523`** (**`+1.89σ`** stiffness lift on deterministic Hanja leaks, literal SFX, Romanized SFX, elder honorific downgrades, dangling conjunctions, and CJK leaks; `0.7204` on `raw_mtl` alone).
  - **Surface Confounders (Pearson $r$):** `char_len = -0.272`, `is_punct = +0.154`, `log_freq = +0.234` (weak — not a trivial surface heuristic).

### 3. Causal Activation Steering (Zero Weight Updates!)
Applying `SteeringContext` (`apply_to="generation"`, leaving raw Korean prompt KV-cache unperturbed) on **`ko_webnovel_stress_v1`** (`24` segs) and **`ko_long_context_continuity_v1`** (`48` segs), scored on `gemini-decision-2` anchored against unsteered `Gemma-4-E4B Base (0.0)`:

#### `ko_webnovel_stress_v1` (`results/part2_gemma4/eval_steer_stress.md`)

| Mode / Arm (`0` weight updates) | Judge (0–100) | Idiom | Fluency | Voice | No-Omit % | Hard Leaks | Glossary | Win% vs Base `[95% CI]` |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| `FS L11 Rand +0.08` *(random ctrl)* | **49.76** | 3.27 | 3.61 | 2.65 | 44.4% | 1 | 20/20 | **24.9%** `[22.5–27.2%]` |
| `FS L11 -0.10` *(negative ctrl)* | **54.44** | 3.29 | 3.40 | 2.90 | 48.7% | 1 | 20/20 | **35.3%** `[31.0–39.6%]` |
| `FS L11 -0.20` *(strong negative)* | **57.60** | 3.53 | 3.31 | **2.62** | 88.0% | 1 | 20/20 | **38.2%** `[19.1–57.3%]` |
| `FS Base (0.0)` *(anchor)* | **59.58** | 3.52 | 3.63 | 3.10 | 52.4% | 1 | 20/20 | **50.0%** |
| **`FS L11 +0.12`** *(Voice peak)* | **63.14** | 3.58 | 3.63 | **3.70** | 53.6% | **0** | **20/20** | **57.9%** `[50.8–65.0%]` |
| **`FS L26 +0.06`** *(Judge peak)* | **66.95** | **3.99** | **3.71** | 2.89 | **92.3%** | 1 | **20/20** | **67.8%** `[48.7–86.9%]` |
| `Bi-Repair Base (raw mtl)` | 61.09 | 3.69 | 3.69 | 2.99 | 55.9% | 1 | 20/20 | 58.0% `[57.2–58.7%]` |
| **`Bi-Repair L11 +0.06`** | **64.52** | **3.87** | **3.84** | **3.08** | **59.4%** | 1 | **20/20** | **60.5%** `[55.4–65.5%]` |
| `Mono-Repair Base (raw mtl)` | 48.20 | 2.70 | 3.50 | 3.09 | 18.2% | 0 | 11/20 | 10.1% `[6.1–14.1%]` |
| **`Mono-Repair L11 +0.06`** | **51.52** | 2.77 | 3.56 | **3.28** | 18.9% | **0** | 10/20 | **13.4%** `[12.1–14.7%]` |

#### `ko_long_context_continuity_v1` — Unseen 48-Segment Replication (`results/part2_gemma4/eval_steer_continuity.md`)

| Arm (`0` weight updates) | Judge (0–100) | Continuity | Fluency | Voice | Complete | Glossary | Win% vs Base `[95% CI]` |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| `L11 -0.10` *(negative ctrl)* | **51.26** (`-6.73`) | 3.17 | 2.93 | 2.78 | 3.34 | 21/21 | **27.2%** `[19.5–34.8%]` |
| `L11 Rand +0.08` *(random ctrl)* | **51.86** (`-6.13`) | 2.92 | 3.31 | 2.96 | 3.06 | 21/21 | **34.4%** `[32.1–38.3%]` |
| `FS Base (0.0)` *(anchor)* | **57.99** | 3.26 | 3.32 | 3.11 | 3.62 | 21/21 | **50.0%** |
| `L11 +0.08` | **59.48** (`+1.49`) | 3.30 | 3.43 | 3.15 | 3.65 | 21/21 | **62.0%** `[47.0–77.6%]` |
| **`L11 +0.12`** *(all 4 dims up!)* | **61.61** (**`+3.62`**) | **3.34** | **3.57** | **3.25** | **3.71** | **21/21** | **66.8%** **`[55.8–80.7%]`** |
| `L26 +0.06` | **58.79** (`+0.80`) | 3.31 | 3.34 | 3.14 | 3.63 | 21/21 | **61.9%** `[51.6–72.2%]` |
| `L26 +0.09` | **59.19** (`+1.20`) | 3.33 | 3.38 | 3.15 | 3.62 | 21/21 | **59.0%** `[49.3–68.8%]` |

> **Highlights:** `L11 +0.12` achieves statistically significant wins on **both** benchmarks (`57.9%` `[50.8–65.0%]` Stress with **`+0.60` Voice** and robotic `"Startled!"` erased; `66.8%` `[55.8–80.7%]` Continuity lifting all 4 sub-metrics with `100%` glossary), while `L26 +0.06` reaches **`66.95`** on Stress (nearly matching `Gemma-4-12B-it`'s `67.14`!). Meanwhile, `Bi-Repair L11 +0.06` lifts Bilingual MTL-Repair to **`64.52`** (`+3.43`), and `Mono-Repair L11 +0.06` lifts English-only repair Voice to **`3.28`** (exceeding unsteered `From-Scratch`). Both negative controls and matched-norm random controls reliably degrade quality on both suites.

### 4. Tiny Top-K SAE on Layer `L11` (`results/part2_gemma4/sae_catalog_gemma_4_e4b_it_L11.json`)
Trained `TopKSAE(2560 -> 10240, k=32, AuxK=64)` over `80,000` `L11` token activations on Colab T4 (`171.7s`): **`R² = 0.7975`**, `MSE: 0.688 -> 0.180`, `L0 = 32.0`, **`dead = 0.20%`**. Top ranked monosemantic features on `probe_eval`:
- **`#7036` (`stiff_mtl`, 6.0× higher on bad):** Hanja / parenthesized calque leaks (`weak meat strong eat ([[弱]]肉強食)`)
- **`#5508` (`stiff_mtl`, 4.3× higher on bad):** leaked Hangul parenthetical glosses (`(자괴지심)[[ was]]`)
- **`#9187` / `#7637` (`stiff_mtl`):** literal genitive & hyphenated Hanja-idiom calques (`strong-wood-receiving[[-]]life`)
- **`#2424` / `#8316` (`natural_prose`, up to 7.0× higher on good):** natural English contractions (`It'[[s]]`) avoided by stiff MTL—directly echoed by `L11 +0.12` rewriting `"does not make a loud commotion"` $\to$ `"doesn't make a scene"`.

### 5. Interactive Standalone HTML Demo (`docs/index.html`)
Open [`docs/index.html`](docs/index.html) directly in any browser (or visit **[GitHub Pages](https://lennytheworm12.github.io/webnovel-mtl-interp/)**) to explore:
1. **Interactive Before/After Translationese X-Ray** (paired synthetic Stress passages with token hover verdicts & plain-English guide),
2. **Live $\alpha$-Slider Gallery** (`L11 -0.20` $\to$ `Base` $\to$ `L11 +0.12` $\to$ `L26 +0.06` $\to$ `Human`),
3. **42-Layer OOD Probe AUROC Chart & 3×3 Sub-Factor Cosine Matrix**,
4. **Top-K SAE Monosemantic Feature Explorer**, and
5. **Native Gated-MLP Neuron-Poles vs. Top-K SAE vs. Dense CAA Showdown** (Goodfire vs. Leo Gao empirical test).

---

## Experiment 3 — Goodfire (*"Neurons Are Clean"*) vs. Leo Gao (SAE / Superposition) Empirical Showdown

Inspired by Goodfire's *"Neurons as an Interpretable Basis"* (Nov 2026) and Leo Gao's SAE/superposition rebuttal, we tested whether native gated-MLP **neuron-poles** (`+pole` / `-pole` hooked directly at `mlp.down_proj` input, `mlp_dim = 10,240` $\to$ `20,480` poles per layer) can match or replace our Top-K SAE and Dense CAA steering on `Gemma-4-E4B-it` (`results/part3_neurons/`):

### 1. Statistical & KL Extreme-Sparsity Results (Where Goodfire Held Up)
- **Layer 11 (`L11`):** Just `128` raw neuron-poles reach **`0.784`** held-out eval AUROC (`0.707` OOD Stress), and **100% of top stiff poles align negatively with Dense CAA (`cos = -0.06..-0.13`)** while **100% of top natural poles align positively (`cos = +0.01..+0.14`)**. Ablating top-32 stiff poles **only on their top `5%` (`p95`) extreme spikes** accounts for **`62.8%`** of full pole-ablation output KL (`28.7%` in the top `1%` `p99` alone).
- **Layer 26 (`L26`):** Just **4 raw neuron-poles** reach **`0.741`** OOD Stress AUROC (`128` poles $\to$ **`0.790`**), the **`p99` extreme tail alone (`0.686`) outperforms full activations (`0.668`)** on eval AUROC, and ablating top-32 stiff poles causes **`9.0×` more output KL than 32 random poles** (`0.00036` vs `0.00004`).

### 2. Causal Downstream Showdown (`gemini-decision-2`, Anchor = `FS Base (0.0)`) — Where Leo Gao / Superposition Won

| Method / Arm (`0` weight updates) | Stress Judge | Stress Voice | Stress Win% | Continuity Judge | Continuity Voice | Continuity Win% `[95% CI]` |
| :--- | ---: | ---: | ---: | ---: | ---: | --- |
| `FS Base (0.0)` *(anchor)* | `59.58` | `3.10` | `50.0%` | `57.99` | `3.11` | `50.0%` |
| **`Dense CAA L11 +0.12`** *(2,560-D superposed)* | **`63.14`** | **`3.70`** | **`57.9%`** | **`61.61`** | **`3.25`** | **`66.8%` `[55.8–80.7%]`** |
| **`Dense CAA L26 +0.06`** *(2,560-D superposed)* | **`66.95`** | `2.89` | **`67.8%`** | `58.79` | `3.14` | **`61.9%` `[51.6–72.2%]`** |
| `Neuron L11 Tail-Zero p99 (K=32)` | `59.34` | `2.99` | `51.4%` | `57.54` | `3.17` | `48.0%` `[41.2–54.9%]` |
| `Neuron L11 Tail-Zero p95 (K=32)` | `59.34` | `2.99` | `51.4%` | `57.83` | `3.19` | `50.8%` `[44.4–57.1%]` |
| `Neuron L11 Full Ablate (K=32)` | `59.94` | `2.95` | `51.4%` | `57.82` | `3.15` | `52.4%` `[46.0–58.1%]` |
| `Neuron L11 Dual-Pole K32 (+1.2)` | `60.98` | `3.01` | `52.7%` | `58.78` | `3.16` | `48.5%` `[37.8–56.8%]` |
| `Neuron L11 Rand Control K32 (+1.2)` | `59.11` | `2.97` | `52.8%` | `58.13` | `3.12` | `48.8%` `[37.3–56.9%]` |
| `Neuron L26 Dual-Pole K32 (+0.4)` | `59.64` | `2.93` | `51.5%` | `59.18` | `3.23` | `46.8%` `[38.5–55.3%]` |

> **Verdict:** Goodfire's extreme-tail sparsity shows up clearly in single-layer statistics (`62.8%` of L11 pole KL in top 5% spikes; `9×` KL specificity at L26). **However**, high-level literary style / translationese is genuinely **superposed across hundreds of small neuron projections** (`|cos| ≈ 0.08–0.14` per neuron, firing densely on `33–73%` of tokens vs `<3%` for our Top-K SAE features): all 19 native neuron-pole ablation and steering arms sat at **`47–53%` win rate** (indistinguishable from random-pole controls), failing to replicate Dense CAA's **`66.8%`** Continuity / **`67.8%`** Stress causal lift.

---

## Experiment 4 — Attention vs. MLP Circuits & Independent Multi-Knob Combo Steering

To find *which* modules inside `Gemma-4-E4B-it` write style vs. MTL anchoring—and whether stacking our orthogonal sub-factor knobs eliminates the Voice-vs-Accuracy trade-off—we ran direct residual attribution across all layers/heads and a 16-arm multi-knob steering sweep (`results/part4_circuits/`):

### 1. Two Distinct Internal Circuits: MLPs Write Style (`75%–85%`), Attention Drives MTL Anchoring!
- **Reading / transforming prose style (`contrastive_eval`):**
  - **Layer 11:** **`+5.50` MLP** vs **`+1.53` Attention** (`74.5%` MLP-driven; clustered in `L8–L11` MLPs + heads `L11.H4`, `L11.H6`, `L11.H5`).
  - **Layer 26:** **`+11.83` MLP** vs **`+1.63` Attention** (`85.1%` MLP-driven; dominated by a single giant **`L23 MLP (+10.21)`** block + `L23.H6`, `L23.H5`).
- **Live MTL Anchoring (`From-Scratch` vs. `Bilingual MTL-Repair` prompts at generation boundary):**
  - **Flips completely to Attention:** **`+3.80` Attention** vs **`-0.24` MLP**, driven by early copying heads **`L0.H7 (+4.39)`**, **`L0.H2 (-1.45)`**, **`L0.H5 (+1.24)`**, and **`L10.H2 (-0.41)`**.
- **Why `L26` had the Idiom-vs-Voice trade-off:** `cos(idiom_calque, dialogue_honorific)` is `+0.103` at `L11` and **`-0.146`** (slightly opposite!) at `L26`.

### 2. Causal Double Dissociation & New All-Time Records (`gemini-decision-2`, Zero Retraining!)

| Method / Arm (`0` weight updates) | Stress Judge | Stress Idiom | Stress Fluency | Stress Voice | Stress Win% | Continuity Judge | Continuity Win% `[95% CI]` |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| `FS Base (0.0)` *(anchor)* | `59.58` | `3.52` | `3.63` | `3.10` | `50.0%` | `57.99` | `50.0%` |
| `Combo Rand Ctrl (L11+L26)` | `43.98` | `2.96` | `3.57` | `2.62` | `16.8%` | `52.67` | `38.1%` `[30.8–44.0%]` |
| `Sub L11 Idiom +0.12` *(Idiom up, Voice down)* | `59.66` | **`3.63`** | `3.68` | `2.87` | `51.5%` | — | — |
| **`Sub L11 Dialogue +0.12`** *(Voice up, #1 Cont Judge!)* | `62.05` | `3.51` | `3.60` | **`3.66`** | **`58.0%`** | **`62.52`** | **`67.4%` `[55.2–78.1%]`** |
| **`Sub L11 Syntax +0.12`** *(Pron/Tense `52% → 71%`!)* | **`66.21`** | `3.61` | `3.76` | **`3.72`** | `55.8%` | — | — |
| **`Combo L11 Dial +0.10 / L26 Idiom +0.06`** *(All-time Voice & Cont Win%!)* | **`64.82`** | `3.67` | `3.66` | **`3.82`** | **`57.3%`** | `61.58` | **`68.2%` `[54.4–81.3%]`** |
| **`Combo L11 Dial +0.12 / L26 CAA +0.06`** | `63.57` | `3.55` | `3.70` | `3.75` | **`57.3%`** | **`62.42`** | **`66.5%` `[55.0–81.2%]`** |
| `Bi-Repair Base (raw mtl)` | `61.09` | `3.69` | `3.69` | `2.99` | `58.0%` | — | — |
| **`Bi Combo L11 Dial +0.08 / L26 CAA +0.06`** *(Defeats MTL Anchoring!)* | **`66.71`** | **`3.86`** | **`3.88`** | **`3.19`** | **`62.0%`** | — | — |

---

## Experiments 5 & 6 — Stage 3 DPO Subspace Shift (E4B 42L vs. 12B 48L) & Anti-Overfitting OOD Gate

What happens to the translationese circuit *after* full QLoRA Stage 3 DPO fine-tuning—and does constant additive steering still help across strictly unseen out-of-distribution (OOD) domains?

We swept **all 42 layers** of fine-tuned `Gemma-4-E4B-it Stage 3 DPO` and **all 48 layers** of `Gemma-4-12B-it Stage 3 DPO` (toggling `disable_adapter()`), implemented Gram-Schmidt orthogonalization (`orthogonalize_direction`) to separate anti-correlated upper-layer sub-factors, and ran a **critic-proof anti-overfitting gate**: freeze **one** winning dev recipe per model and evaluate it alongside an **equal-norm random-vector control** on **160 strictly unseen blind OOD segments** (`OOD Idiom (60)` + `AIHub Drama (100)`):

### 1. Full Layer-Alignment Comparison: Why 12B DPO Crushed E4B DPO Internally

| Checkpoint (Same DPO Dataset) | Min `cos(Base, DPO)` Overall | Min `cos(Base, DPO)` Idiom | Upper-30% Mean `Δh_overall` | Upper-30% Mean `Δh_idiom` | Upper-30% `cos(Idiom, Dial)` |
| :--- | ---: | ---: | ---: | ---: | ---: |
| `Gemma-4-E4B-it Stage 3 DPO` (42L) | `0.919` (`L18`) | `0.915` (`L18`) | **`-1.77`** | **`-0.42`** | `-0.184` |
| **`Gemma-4-12B-it Stage 3 DPO`** (48L) | **`0.414`** (`L28`) | **`0.349`** (`L30`) | **`+1.27`** | **`+1.44`** *(peak `+3.93 @ L39`)* | **`-0.532`** |

- **`12B Stage 3 DPO`** genuinely **rotated its middle-to-upper residual subspace** (`cos = 0.35–0.41`) and pushed prompts massively positive along `idiom_calque` (`+0.97` to `+3.93` across `L36–L46`), forging a new upper-layer naturalness representation (`dpo_stress_auroc` jumped from `0.46–0.54` on Base to `0.60–0.65` on DPO).
- **`E4B Stage 3 DPO`** barely rotated (`cos ≥ 0.915`) and shifted its entire upper 30% (`L25–L41`) **negative**—with only a localized `L19–L21` `+2.05` dialogue bump (explaining why E4B DPO improved Drama/Continuity while regressing on Stress and OOD Idiom!).

### 2. Critic-Proof 4-Suite Anti-Overfitting Gate (`gemini-decision-2`, 232 Segments, 160 Blind OOD)

#### `Gemma-4-E4B-it` Stage 3 DPO — Frozen Dev Recipe: `DPO Native L11 CAA +0.08`
| Suite | E4B Base | E4B DPO (`0.0`) | **Frozen Steered** | Equal-Norm `RandCtrl` | Δ vs DPO | Δ vs RandCtrl |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| Webnovel Stress (24, dev) | 59.58 | 58.37 | **66.16** (`62.2%` win) | 58.24 (`44.7%`) | **+7.79** | **+7.92** |
| Continuity (48, dev) | 57.99 | **66.53** | 64.36 (`42.4%` win) | 58.24 (`32.8%`) | -2.17 | **+6.12** |
| **OOD Idiom (60, blind)** | 61.18 | 57.47 | **57.79** (`48.7%` win) | 56.80 (`43.6%`) | **+0.32** | **+0.99** |
| **AIHub Drama (100, blind)** | 61.76 | **67.66** | 66.33 (`44.2%` win) | 62.22 (`39.5%`) | -1.33 | **+4.11** |
| **4-Suite Avg (232 segs)** | `60.13` | `62.51` | **`63.66`** | `58.88` | **`+1.15`** | **`+4.78`** |

#### `Gemma-4-12B-it` Stage 3 DPO — Frozen Dev Recipe: `DPO Native L9 Dialogue +0.10`
| Suite | 12B Base | 12B DPO (`0.0`) | **Frozen Steered** | Equal-Norm `RandCtrl` | Δ vs DPO | Δ vs RandCtrl |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| Webnovel Stress (24, dev) | 68.65 | **79.47** | 78.35 (`No-Omit 95.1%`) | 78.60 (`48.6%`) | -1.12 | -0.25 |
| Continuity (48, dev) | 63.52 | 69.54 | **72.49** (`57.0%` win) | **72.33** (`56.3%`) | +2.95 | +0.16 |
| **OOD Idiom (60, blind)** | 60.54 | 66.41 | 65.10 (`47.1%` win) | **66.90** (`49.9%`) | -1.31 | -1.80 |
| **AIHub Drama (100, blind)** | 65.28 | 71.29 | 71.24 (**`52.7%`** win) | **71.41** (`49.6%`) | -0.05 | -0.17 |
| **4-Suite Avg (232 segs)** | `64.50` | `71.68` | `71.80` | `72.31` | `+0.12` | **`-0.51`** |

> **Honest Verdict & Three-Regime Scaling Law:** Constant inference-time steering (`CAA`) delivers huge causal gains on **Base E4B** (`+13–20` pts over Random Control), remains causally effective on **E4B Stage 3 DPO** (**`+4.78`** pts over Random Control / `+1.15` over unsteered DPO across 232 segments, rescuing Stress `+7.79` & blind OOD Idiom `+0.32` while gently over-steering already-saturated Drama/Continuity), and **saturates into noise on `12B Stage 3 DPO`** (`71.80` vs. `72.31` equal-norm Random Control) once DPO has rotated and absorbed the global linear style axis directly into its weights. This cleanly motivates Experiment 7 below.

---

## Experiment 7 — Dynamic Steering Showdown (`arXiv:2505.16612`): State-Dependent `LoReFT` vs. Sparse `SAE` Steering vs. 20-Shot Prompting

Inspired by Scalena et al. (2025, [`arXiv:2505.16612`](https://arxiv.org/abs/2505.16612), *"Steering Large Language Models for Machine Translation Personalization"*), we tested whether **input-dependent** representation interventions (`LoReFT` and residual-preserving sparse `SAE` latent steering) can beat **20-shot prompting** on post-trained **Stage 3 DPO Round 2** checkpoints (`Gemma-4-E4B-it R2 DPO` at `L11+L26` and `Gemma-4-12B-it R2 DPO` at `L9+L36`, 4-bit NF4, `232` segments / `160` strictly blind OOD, `results/part7_axbench/`):

- **PyTorch `orthogonal()` + `AdamW` Gotcha Caught & Fixed:** PyTorch's default non-square `orthogonal()` parametrization uses Householder reflections with `X.diagonal().int()`, so the first `AdamW(weight_decay=1e-2)` step decayed `±1.0 → ±0.99998`, which `.int()` truncated to `0`—silently zeroing out `R_l`! Replacing it with differentiable reduced-QR orthonormalization (`R_l R_l^T = I_r`), trust-region decay on `ΔW_l`, warmup+cosine LR (`2e-4`), and batched `(good, bad)` pair passes resolved the bug cleanly (`tests/test_reft.py`).
- **Inverted Mechanistic Layer Asymmetry (Mirroring Exps 5 & 6):**
  - On **`E4B R2`** (`81,936` params, `loss 1.076 → 0.348`, `eval 1.066 → 0.482`): LoReFT put **17× heavier edits at `L26`** (`||Δh|| = 35.30`) than `L11` (`2.04`, stiff/good ratio `1.042`), directly compensating for E4B DPO's under-shifted upper layers.
  - On **`12B R2`** (`122,896` params, `loss 0.928 → 0.289`, `eval 0.908 → 0.502`): LoReFT **inverted completely**—placing an ultra-surgical `0.82` fluent / `0.93` stiff touch at `L36` (**`+14.0%` stiff selectivity**) and `4.80` at early `L9`.

### 1. `Gemma-4-E4B-it` Stage 3 DPO R2 (`L11 + L26`, 4-bit NF4)

| Arm (`0` base/DPO weight updates) | Prompt Tok | Warn | Stress (24) | Cont (48) | **OOD Idiom (60)** | **Drama (100)** | **Blind OOD (160)** | **4-Suite Avg** | **4-Suite Win%** |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `Unsteered_0p0` *(R2 DPO anchor)* | `1.00×` | 0 | 55.08 | 66.80 | 60.24 | 66.51 | 63.38 | 62.16 | 50.0% |
| `SAE_RandCtrl_L11_L26` *(equal-sparsity null)* | `1.00×` | 0 | 67.93\* | 66.32 | 61.25 | 65.40 | 63.33 (`-0.05`) | 65.22\* | 54.5%\* |
| `FewShot20_Direct` *(zero-leakage)* | `3.83×` | 0 | 51.38 | 63.99 | 63.68 | 64.86 | 64.27 (`+0.89`) | 60.98 | 44.3% |
| `FewShot20_Contrastive` *(zero-leakage)* | `5.45×` | 0 | 58.29 | 60.46 | **64.40** | 64.40 | 64.40 (`+1.02`) | 61.89 | 44.5% |
| **`SAE_AblateStiff_L11_L26`** *(zero-edit when fluent)* | **`1.00×`** | **0** | 53.81 | **68.75** | 60.04 | **67.79** | 63.92 (`+0.54`) | 62.60 | 50.3% |
| **`SAE_DualSteer_L11_L26`** *(ablate + floor-clamp)* | **`1.00×`** | **0** | 54.86 | 67.10 | 63.71 | 65.14 | 64.42 (`+1.04`) | 62.70 | 51.8% |
| **`LoReFT_L11_L26_r8`** *(`81.9K` params)* | **`1.00×`** | **0** | **67.42** | 55.56 | **64.36** | 65.60 | **64.98 (`+1.60`)** | **63.23** | **57.9%** |

*\*On 24-segment `Stress`, `SAE_RandCtrl` perturbed only 3/24 lines, where one lucky greedy flip fixed `seg 16` `"Grandfather" → "Senior Sister"`; across the 160 blind OOD segments it sits at exact null (`-0.05`).*

### 2. `Gemma-4-12B-it` Stage 3 DPO R2 (`L9 + L36`, 4-bit NF4)

| Arm (`0` base/DPO weight updates) | Prompt Tok | Warn | Stress (24) | Cont (48) | **OOD Idiom (60)** | **Drama (100)** | **Blind OOD (160)** | **4-Suite Avg** | **4-Suite Win%** |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `Unsteered_0p0` *(R2 DPO anchor)* | `1.00×` | 1 | 76.31 | **70.79** | **67.75** | 72.01 | 69.88 | 71.72 | 50.0% |
| `SAE_RandCtrl_L9_L36` *(equal-sparsity null)* | `1.00×` | 2 | 79.04 | 69.96 | 67.15 | 67.54 | 67.34 (`-2.54`) | 70.92 | 44.8% |
| **`FewShot20_Direct`** *(zero-leakage)* | `3.81×` | **0** | 78.29 | 70.63 | 67.24 | 73.19 | 70.22 (`+0.34`) | **72.34** | 49.6% |
| **`FewShot20_Contrastive`** *(zero-leakage)* | `5.41×` | **0** | **78.72** | 66.35 | 67.08 | **74.64** | **70.86 (`+0.98`)** | 71.70 | 49.0% |
| **`SAE_AblateStiff_L9_L36`** *(subtractive only)* | **`1.00×`** | **0** | 78.52 | 69.70 | 67.21 | 72.72 | 69.97 (`+0.09`, `+2.63` vs Rand) | **72.04** | 49.8% |
| `SAE_DualSteer_L9_L36` *(clamping collapse)* | `1.68×` | 30 | 13.42 | 11.71 | 13.83 | 19.38 | 16.61 | 14.59 | 1.1% |
| `LoReFT_L9_L36_r8` *(early-L9 casing drift)* | `1.04×` | 21 | 51.19 | 28.90 | 52.24 | 41.89 | 47.06 | 43.55 | 7.0% |

> **Honest Final Verdict across All 7 Experiments:**
> 1. **Under-shifted post-trained model (`E4B R2 DPO`):** **`LoReFT` (`81.9K` params, `1.0×` tokens)** wins **#1 Blind OOD (`64.98`, `+1.60`)**, **#1 Pairwise Win% (`57.9%`)**, and **#1 Fluency on all 4 suites (`3.91`, `4.11` OOD Idiom)**—beating 20-shot prompting at 1/6th the prompt tokens. Its single-sentence training caused pronoun/embellishment drift on multi-chunk `Continuity` (`55.56`), where strictly subtractive **`SAE_AblateStiff`** stepped in as **#1 Continuity (`68.75`, `+1.95`)** & **#1 Drama (`67.79`, `+1.28`)** by editing only `11/48` sentences!
> 2. **Saturated, deeply rotated model (`12B R2 DPO`):** Additive clamping (`SAE_DualSteer`) and unconstrained early-layer `LoReFT` (`L9 ||Δh||=4.80`) destabilize the tightly tuned 12B manifold (repetition/casing drift). **Subtractive `SAE_AblateStiff`** is the *only* zero-overhead representation method that stays **100% stable (`warn=0` on all 4 suites)** and improves on both unsteered `12B R2` (`71.72 → 72.04`, `Stress +2.21`, `Drama +0.71`) and equal-sparsity `SAE_RandCtrl` (`+1.12` 4-Suite / **`+2.63` Blind OOD**). Meanwhile, confirming `arXiv:2505.16612`, **20-Shot Prompting** remains the highest-ceiling lever on saturated `12B R2` (`FewShot20_Direct 72.34` 4-Suite Avg; `FewShot20_Contrastive 74.64` Drama / `70.86` Blind OOD), at a steep **`3.8×–5.4×` token overhead** and `-4.44` Continuity cost.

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
├── neurons.py       # Native gated-MLP neuron-pole discovery, logit lens, KL sparsity & causal hooks
├── circuits.py      # Attention-vs-MLP / per-head attribution & MultiLayerSteeringContext
├── reft.py          # State-dependent QR-orthonormalized LoReFT & residual-preserving SAE steering
├── fewshot.py       # Zero-leakage stratified 20-shot direct & contrastive prompt baseline
├── bench.py         # Pure-stdlib chrF++ and deterministic webnovel failure detectors
├── readability.py   # Layer 1 static readability, honorific, pronoun & POV checks
└── judge.py         # Layer 2 calibrated gemini-decision-2 rubric & swapped pairwise A/B

scripts/
├── colab_model_utils.py       # Shared 4-bit NF4 loader for Gemma-4 & Qwen3 on Colab
├── run_mtl_repair_colab.py    # Part 1 hook verification + Bilingual/Monolingual MTL-Repair sweep
├── build_contrastive_pairs.py # Zero-leakage matched contrastive pair builder (4 sub-factors)
├── run_interp_colab.py        # Part 2 probe-sweep, xray-dump, and causal steer-sweep
├── run_sae_colab.py           # Step 5 layer-l* activation caching + Top-K SAE training
├── run_neurons_colab.py       # Experiment 3 native gated-MLP neuron-pole discovery & causal showdown
├── run_circuits_colab.py      # Experiment 4 Attn-vs-MLP attribution & multi-knob combo steering
├── run_dpo_interp_colab.py    # Experiment 5 E4B Stage 3 DPO 42-layer subspace shift
├── run_dpo_full_protocol_colab.py # Experiment 6 12B DPO 48-layer shift & 4-suite anti-overfitting gate
├── run_exp7_axbench_colab.py  # Experiment 7 LoReFT vs. Sparse SAE steering vs. 20-Shot showdown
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
- [x] **Milestone 2 (`Gemma-4-E4B-it` Complete):**
  - Audited `400`-pair zero-leakage contrastive dataset (`mean len_ratio = 0.998`) + 42-layer OOD Probe AUROC sweep + 3×3 sub-factor cosine matrix (`cos(idiom, dialogue) = 0.082`)
  - Token-level Translationese X-Ray + Anti-BS validation (`0.7523` Error-Span AUROC, `+1.89σ` lift)
  - Causal steering Pareto sweeps on Stress (`L26 +0.06`: `66.95`, `L11 +0.12`: `+0.60` Voice, `Bi L11 +0.06`: `64.52`, `Mono L11 +0.06`: `51.52`) and Continuity (`L11 +0.12`: `61.61`, `66.8%` win `[55.8–80.7%]`) with verified negative & random-vector controls
  - Tiny Top-K SAE (`2560 -> 10240`, `k=32`, `R² = 0.7975`, `0.20%` dead) monosemantic feature catalog on `L11`
  - Standalone GitHub Pages interactive demo ([`docs/index.html`](docs/index.html))
- [x] **Experiment 3 (Goodfire vs. Leo Gao Empirical Showdown):** Native gated-MLP neuron-pole discovery (`L11` & `L26`, `20,480` poles/layer), KL-divergence extreme-sparsity audit (`62.8%` in top 5% spikes at L11; `9×` random KL at L26), and 19-arm causal showdown showing dense superposed CAA decisively outperforms 32–64 raw neuron-poles on `gemini-decision-2`.
- [x] **Experiment 4 (Circuit Attribution & Multi-Knob Combo Steering):** Proved style is `75–85%` MLP-driven (`L8–L11` + `L23 MLP +10.21`) while live MTL Anchoring flips to Attention (`+3.80` vs `-0.24`), proved causal double dissociation of `Dialogue` vs `Idiom` knobs, set new all-time records on Continuity (`62.52` / `68.2%` win), Stress Voice (`3.82`), and Bilingual MTL-Repair (`66.71` Judge / `3.88` Fluency / `3.19` Voice).
- [ ] **Milestone 5 (Cross-Architecture Confirmation):** Replicate key probe/steering findings on `Qwen/Qwen3-8B` and publish final X thread + GitHub Pages site.

## License

MIT — see [LICENSE](LICENSE).
