# Two-Layer Readability Benchmark: `ood_aihub_drama_test`

- **Segments:** 100
- **Rubric Mode:** `standard` (`context_tail=0`)
- **Anchor Track (Pairwise A/B):** `Qwen3-8B Base`
- **`gemini-decision-2` Usage:** 117 requests | 120,487 input tokens (0 output tokens) | est. cost `$0.0120`

## Layer 1: Static Readability & Consistency

| Track | chrF++ | Glossary | Static Score | Hard Leaks | Rom SFX | Pron Err | Quotes | Outlier | Tense Drift | Slop | MATTR |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| `Qwen3-8B Base` | 48.50 | n/a | 92.27 | 0 | 0 | 0 | 0 | 0 | 0.309 | 0 | 0.881 |
| `NLLB-200-600M` | 49.72 | n/a | 90.42 | 0 | 0 | 0 | 0 | 0 | 0.383 | 0 | 0.815 |
| `Gemma-4-E4B From-Scratch` | 49.45 | n/a | 92.46 | 0 | 0 | 0 | 0 | 0 | 0.302 | 0 | 0.882 |
| `Gemma-4-E4B Bi-Repair (NLLB)` | 45.97 | n/a | 90.00 | 0 | 0 | 0 | 0 | 0 | 0.410 | 0 | 0.879 |
| `Gemma-4-E4B Mono-Repair (NLLB)` | 42.40 | n/a | 90.00 | 0 | 0 | 0 | 0 | 0 | 0.458 | 0 | 0.852 |

## Layer 2: Calibrated `gemini-decision-2` Rubric & Pairwise vs. `Qwen3-8B Base`

| Track | Judge (0-100) | Idiom (1-5) | Fluency (1-5) | Voice (1-5) | Pron/Tense % | No-Omit % | Win% vs `Qwen3-8B Base` [95% CI] | Pos Bias Δ |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| `Qwen3-8B Base` | **49.55** | 3.19 | 3.06 | 3.05 | 55.5% | 18.2% | **50.0%** [50.0–50.0%] | +0.0% |
| `NLLB-200-600M` | **34.78** | 2.31 | 2.37 | 2.33 | 67.0% | 13.7% | **12.0%** [7.1–17.5%] | +4.1% |
| `Gemma-4-E4B From-Scratch` | **61.76** | 3.71 | 3.27 | 3.44 | 59.3% | 63.3% | **65.3%** [59.7–70.3%] | +14.0% |
| `Gemma-4-E4B Bi-Repair (NLLB)` | **54.27** | 3.36 | 3.36 | 3.23 | 50.8% | 26.0% | **57.1%** [48.0–65.7%] | +10.2% |
| `Gemma-4-E4B Mono-Repair (NLLB)` | **41.59** | 2.38 | 3.08 | 2.66 | 64.3% | 8.8% | **17.0%** [9.1–26.5%] | +5.0% |
