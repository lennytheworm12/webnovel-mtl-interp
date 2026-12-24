## Translationese X-Ray Anti-BS Validation

- **Documents / Tokens:** 120 docs / 2198 tokens (`56` inside deterministic error spans, `2142` clean)
- **Error-Span Token AUROC:** **0.7523** (mean stiffness lift: `+1.8896`)
- **Surface Confounder Checks (Pearson r with stiffness):** char_len=`-0.2717`, is_punct=`+0.1542`, log_freq=`+0.2339`
- **Deterministic Error Spans Matched:** `dangling_conjunction`=2, `elder_honorific_downgrade`=4, `hanja_paren_leak`=2, `literal_sfx`=4, `romanized_sfx`=4, `untranslated_cjk`=2
