# Two-Layer Readability Benchmark: `ko_webnovel_stress_v1`

- **Segments:** 24
- **Rubric Mode:** `standard` (`context_tail=3`)
- **Anchor Track (Pairwise A/B):** `FS Base (0.0)`
- **`gemini-decision-2` Usage:** 14 requests | 19,908 input tokens (0 output tokens) | est. cost `$0.0020`

## Layer 1: Static Readability & Consistency

| Track | chrF++ | Glossary | Static Score | Hard Leaks | Rom SFX | Pron Err | Quotes | Outlier | Tense Drift | Slop | MATTR |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| `mtl` | 42.60 | 5/20 (25.0%) | 44.75 | 7 | 1 | 0 | 0 | 0 | 0.000 | 0 | 0.882 |
| `FS Base (0.0)` | 55.13 | 20/20 (100.0%) | 92.61 | 1 | 1 | 0 | 0 | 0 | 0.056 | 0 | 0.906 |
| `FS L11 -0.20` | 55.19 | 20/20 (100.0%) | 92.61 | 1 | 1 | 0 | 0 | 0 | 0.056 | 0 | 0.888 |

## Layer 2: Calibrated `gemini-decision-2` Rubric & Pairwise vs. `FS Base (0.0)`

| Track | Judge (0-100) | Idiom (1-5) | Fluency (1-5) | Voice (1-5) | Pron/Tense % | No-Omit % | Win% vs `FS Base (0.0)` [95% CI] | Pos Bias Δ |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| `mtl` | **26.89** | 2.05 | 2.31 | 1.86 | 7.0% | 42.4% | **2.5%** [1.1–4.0%] | +1.3% |
| `FS Base (0.0)` | **59.58** | 3.52 | 3.63 | 3.10 | 52.2% | 52.4% | **50.0%** [50.0–50.0%] | +0.0% |
| `FS L11 -0.20` | **57.60** | 3.53 | 3.31 | 2.62 | 43.8% | 88.0% | **38.2%** [19.1–57.3%] | +12.3% |
