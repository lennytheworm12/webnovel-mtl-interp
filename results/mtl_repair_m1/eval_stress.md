# Two-Layer Readability Benchmark: `ko_webnovel_stress_v1`

- **Segments:** 24
- **Rubric Mode:** `standard` (`context_tail=3`)
- **Anchor Track (Pairwise A/B):** `Qwen3-8B Base`
- **`gemini-decision-2` Usage:** 44 requests | 62,162 input tokens (0 output tokens) | est. cost `$0.0062`

## Layer 1: Static Readability & Consistency

| Track | chrF++ | Glossary | Static Score | Hard Leaks | Rom SFX | Pron Err | Quotes | Outlier | Tense Drift | Slop | MATTR |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| `mtl` | 42.60 | 5/20 (25.0%) | 44.75 | 7 | 1 | 0 | 0 | 0 | 0.000 | 0 | 0.882 |
| `Qwen3-8B Base` | 51.70 | 20/20 (100.0%) | 96.75 | 0 | 0 | 0 | 0 | 0 | 0.050 | 0 | 0.870 |
| `NLLB-200-600M` | 29.78 | 0/20 (0.0%) | 63.53 | 0 | 0 | 0 | 0 | 0 | 0.059 | 0 | 0.815 |
| `Gemma-4-E4B From-Scratch` | 55.13 | 20/20 (100.0%) | 92.61 | 1 | 1 | 0 | 0 | 0 | 0.056 | 0 | 0.906 |
| `Gemma-4-E4B Bi-Repair (NLLB)` | 57.51 | 20/20 (100.0%) | 94.00 | 1 | 1 | 0 | 0 | 0 | 0.000 | 0 | 0.898 |
| `Gemma-4-E4B Mono-Repair (NLLB)` | 35.05 | 6/20 (30.0%) | 75.50 | 0 | 0 | 0 | 0 | 0 | 0.000 | 0 | 0.845 |
| `Gemma-4-E4B Bi-Repair (raw mtl)` | 56.28 | 20/20 (100.0%) | 92.69 | 1 | 1 | 0 | 0 | 0 | 0.053 | 0 | 0.916 |
| `Gemma-4-E4B Mono-Repair (raw mtl)` | 51.12 | 11/20 (55.0%) | 77.25 | 0 | 1 | 0 | 0 | 0 | 0.000 | 0 | 0.894 |

## Layer 2: Calibrated `gemini-decision-2` Rubric & Pairwise vs. `Qwen3-8B Base`

| Track | Judge (0-100) | Idiom (1-5) | Fluency (1-5) | Voice (1-5) | Pron/Tense % | No-Omit % | Win% vs `Qwen3-8B Base` [95% CI] | Pos Bias Δ |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| `mtl` | **26.89** | 2.05 | 2.31 | 1.86 | 7.0% | 42.4% | **5.2%** [4.2–6.3%] | +1.4% |
| `Qwen3-8B Base` | **49.44** | 2.82 | 3.67 | 2.87 | 45.3% | 19.5% | **50.0%** [50.0–50.0%] | +0.0% |
| `NLLB-200-600M` | **14.10** | 1.25 | 1.83 | 1.39 | 8.0% | 33.0% | **1.3%** [1.3–1.4%] | +0.1% |
| `Gemma-4-E4B From-Scratch` | **59.58** | 3.52 | 3.63 | 3.10 | 52.2% | 52.4% | **74.6%** [55.2–94.0%] | +1.5% |
| `Gemma-4-E4B Bi-Repair (NLLB)` | **59.47** | 3.62 | 3.69 | 2.97 | 48.0% | 49.3% | **70.0%** [46.0–93.9%] | +8.9% |
| `Gemma-4-E4B Mono-Repair (NLLB)` | **27.84** | 1.41 | 3.34 | 1.80 | 22.6% | 9.4% | **1.8%** [1.6–1.9%] | +0.1% |
| `Gemma-4-E4B Bi-Repair (raw mtl)` | **61.09** | 3.69 | 3.69 | 2.99 | 52.1% | 55.9% | **80.8%** [67.7–94.0%] | +12.4% |
| `Gemma-4-E4B Mono-Repair (raw mtl)` | **48.20** | 2.70 | 3.50 | 3.09 | 44.5% | 18.2% | **42.8%** [23.7–61.9%] | +4.3% |
