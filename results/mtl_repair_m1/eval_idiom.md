# Two-Layer Readability Benchmark: `ood_idiom_holdout`

- **Segments:** 60
- **Rubric Mode:** `standard` (`context_tail=0`)
- **Anchor Track (Pairwise A/B):** `Qwen3-8B Base`
- **`gemini-decision-2` Usage:** 65 requests | 70,909 input tokens (0 output tokens) | est. cost `$0.0071`

## Layer 1: Static Readability & Consistency

| Track | chrF++ | Glossary | Static Score | Hard Leaks | Rom SFX | Pron Err | Quotes | Outlier | Tense Drift | Slop | MATTR |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| `Qwen3-8B Base` | 30.65 | n/a | 96.59 | 0 | 0 | 0 | 0 | 0 | 0.136 | 0 | 0.886 |
| `NLLB-200-600M` | 27.65 | n/a | 95.83 | 0 | 0 | 0 | 0 | 0 | 0.167 | 0 | 0.830 |
| `Gemma-4-E4B From-Scratch` | 34.62 | n/a | 96.34 | 0 | 0 | 0 | 0 | 0 | 0.146 | 0 | 0.885 |
| `Gemma-4-E4B Bi-Repair (NLLB)` | 33.26 | n/a | 93.90 | 0 | 0 | 0 | 0 | 0 | 0.244 | 0 | 0.892 |
| `Gemma-4-E4B Mono-Repair (NLLB)` | 30.09 | n/a | 94.51 | 0 | 0 | 0 | 0 | 0 | 0.220 | 0 | 0.884 |

## Layer 2: Calibrated `gemini-decision-2` Rubric & Pairwise vs. `Qwen3-8B Base`

| Track | Judge (0-100) | Idiom (1-5) | Fluency (1-5) | Voice (1-5) | Pron/Tense % | No-Omit % | Win% vs `Qwen3-8B Base` [95% CI] | Pos Bias Δ |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| `Qwen3-8B Base` | **50.69** | 2.51 | 3.47 | 3.04 | 65.8% | 40.2% | **50.0%** [50.0–50.0%] | +0.0% |
| `NLLB-200-600M` | **34.65** | 1.42 | 2.90 | 2.51 | 83.3% | 13.7% | **5.7%** [4.5–7.1%] | +0.3% |
| `Gemma-4-E4B From-Scratch` | **61.18** | 2.98 | 3.60 | 3.29 | 85.9% | 68.1% | **60.6%** [54.0–67.2%] | +2.5% |
| `Gemma-4-E4B Bi-Repair (NLLB)` | **55.26** | 2.61 | 3.68 | 3.23 | 84.4% | 34.5% | **54.1%** [41.4–66.8%] | +4.1% |
| `Gemma-4-E4B Mono-Repair (NLLB)` | **46.43** | 1.80 | 3.74 | 2.98 | 89.8% | 9.4% | **17.1%** [11.8–21.9%] | +2.4% |
