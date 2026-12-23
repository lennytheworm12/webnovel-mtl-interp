# Two-Layer Readability Benchmark: `ko_long_context_continuity_v1`

- **Segments:** 48
- **Rubric Mode:** `continuity` (`context_tail=3`)
- **Anchor Track (Pairwise A/B):** `Qwen3-8B Base`
- **`gemini-decision-2` Usage:** 52 requests | 75,570 input tokens (0 output tokens) | est. cost `$0.0076`

## Layer 1: Static Readability & Consistency

| Track | chrF++ | Glossary | Static Score | Hard Leaks | Rom SFX | Pron Err | Quotes | Outlier | Tense Drift | Slop | MATTR |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| `Qwen3-8B Base` | 42.72 | 21/21 (100.0%) | 100.00 | 0 | 0 | 0 | 0 | 0 | 0.000 | 0 | 0.838 |
| `NLLB-200-600M` | 27.85 | 1/21 (4.8%) | 61.67 | 0 | 0 | 1 | 1 | 0 | 0.000 | 0 | 0.773 |
| `Gemma-4-E4B From-Scratch` | 44.60 | 21/21 (100.0%) | 100.00 | 0 | 0 | 0 | 0 | 0 | 0.000 | 0 | 0.836 |
| `Gemma-4-E4B Bi-Repair (NLLB)` | 44.83 | 21/21 (100.0%) | 100.00 | 0 | 0 | 0 | 0 | 0 | 0.000 | 0 | 0.826 |
| `Gemma-4-E4B Mono-Repair (NLLB)` | 30.61 | 6/21 (28.6%) | 72.00 | 0 | 0 | 1 | 0 | 0 | 0.000 | 0 | 0.820 |

## Layer 2: Calibrated `gemini-decision-2` Rubric & Pairwise vs. `Qwen3-8B Base`

| Track | Judge (0-100) | Continuity (1-5) | Fluency (1-5) | Voice (1-5) | Complete (1-5) | Win% vs `Qwen3-8B Base` [95% CI] | Pos Bias Δ |
| --- | --- | --- | --- | --- | --- | --- | --- |
| `Qwen3-8B Base` | **50.68** | 3.08 | 3.39 | 2.68 | 2.75 | **50.0%** [50.0–50.0%] | +0.0% |
| `NLLB-200-600M` | **11.35** | 1.54 | 1.45 | 1.38 | 1.40 | **1.4%** [1.2–1.7%] | +0.2% |
| `Gemma-4-E4B From-Scratch` | **57.99** | 3.26 | 3.32 | 3.11 | 3.62 | **59.1%** [42.5–78.7%] | +2.5% |
| `Gemma-4-E4B Bi-Repair (NLLB)` | **58.40** | 3.17 | 3.58 | 3.04 | 3.51 | **63.1%** [41.7–84.5%] | -2.3% |
| `Gemma-4-E4B Mono-Repair (NLLB)` | **24.35** | 1.89 | 2.60 | 1.70 | 1.44 | **3.5%** [2.4–5.1%] | +0.2% |
