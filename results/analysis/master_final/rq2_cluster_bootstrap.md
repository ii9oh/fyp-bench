## X11. MGSM problems as clusters: cluster-bootstrap sensitivity for the pooled maths and multilingual tests (W3a, examiner action M8)

Added on 2026-12-12 (W3a) by `scripts/analysis/final/rq2.py`. No new data.

**Why.** The six MGSM languages are translations of the same problems: in the frozen item files every MGSM problem appears in all 6 languages with the same `source_index` and gold answer (50 problems × 6 languages on the full set; 30 × 6 on the common 810-item set). The pooled maths and multilingual McNemar tests (RQ2) treat the 6 rows of a problem as independent, so they may overstate the effective sample size. GSM8K items are separate problems (source indices from 263 upwards; MGSM uses 250 GSM8K test problems, and no GSM8K question text matches an MGSM English question), so each GSM8K item is its own cluster.

**Method.** For each pooled maths and multilingual test of the RQ2 Holm families, whole problems are resampled with replacement with all their language rows (B = 200,000, seed 20261202); Δ* = Σ(version − anchor) ÷ number of resampled rows. The 95 % CI is the percentile interval. The two-sided p is taken from the same bootstrap, centred on the null: p = (1 + #{|Δ* − Δ| ≥ |Δ|}) ÷ (B + 1). Holm is then re-run over the same 16 tests per model, rule and item set, with the cluster p in place of the McNemar p for the 8 maths and multilingual tests (knowledge and commonsense keep their McNemar p; they are independent items). This is a sensitivity analysis; the McNemar results stay the reported results. The bootstrap p is not exact: its Monte Carlo SE, sqrt(p(1 − p)/B), is at most 0.0011 over these tests (column `mc_se_p_cluster`). The smallest possible cluster p is 1/(B + 1) ≈ 5.0e-06; 29 of the 168 unique cluster tests reach it, so their Holm cluster p values (7.5e-05 and 8.0e-05) are resolution limits, not estimates (the true p may be smaller). The Monte Carlo SE applies to the raw p; at the Holm level it is multiplied by the Holm factor (up to 16): at the 6 boundary tests (over the three rules) it is about 0.0016–0.0020, so the ±0.01 band spans about 5–6 Monte Carlo SEs. A first run with B = 10,000 gave verdicts near 0.05 that changed with the seed; B was therefore raised, and every test whose cluster Holm p lies within ±0.01 of 0.05 is marked as **boundary** (indeterminate) rather than counted as a clear verdict.

**Unique tests.** For Gemma 4 E2B, Phi-4-mini, Qwen3.5 4B the own item set is the common 810-item set, so their own-set families are identical to their 810-set families (checked: same items, b and c in all 16 tests). They are counted once, under the 810 set. That leaves 7 families per scoring rule (Llama 3.2 1B, Qwen3.5 2B on their own 1,050-item sets, and all 5 models on the 810 set): 112 tests per rule, of which 56 are pooled maths or multilingual tests; 336 and 168 over the three rules. The CSV keeps all rows and marks the duplicates (`duplicate_of_810` = 1).

**Table X11a.** Lenient scoring: Δ vs the anchor in points with the Newcombe CI (independent rows) and the cluster-bootstrap CI, and the Holm-adjusted p with the McNemar p (W1) and with the cluster p (unique tests). * = Holm p < 0.05; † = the Holm verdict changes; ‡ = boundary (cluster Holm p within ±0.01 of 0.05).

| item set | model | version | capability | n rows (clusters) | Δ | Newcombe CI | cluster CI | Holm p, McNemar | Holm p, cluster |
|---|---|---|---|---|---|---|---|---|---|
| own set | Llama 3.2 1B | Q4_K_M | maths | 450 (200) | -4.4 | [-8.6, -0.3] | [-8.6, -0.4] | 0.45 | 0.39 |
| own set | Llama 3.2 1B | Q4_K_M | multilingual | 300 (50) | -3.7 | [-8.3, +0.9] | [-8.3, +0.7] | 1 | 0.91 |
| own set | Llama 3.2 1B | Q4_K_M-imml | maths | 450 (200) | -2.0 | [-6.3, +2.3] | [-6.5, +2.4] | 1 | 1 |
| own set | Llama 3.2 1B | Q4_K_M-imml | multilingual | 300 (50) | -1.0 | [-5.8, +3.7] | [-6.0, +4.0] | 1 | 1 |
| own set | Llama 3.2 1B | Q3_K_M-imml | maths | 450 (200) | -7.3 | [-11.3, -3.4] | [-11.1, -3.7] | 0.0053* | 0.0022* |
| own set | Llama 3.2 1B | Q3_K_M-imml | multilingual | 300 (50) | -6.0 | [-10.4, -1.8] | [-9.7, -2.3] | 0.095 | 0.025*† |
| own set | Llama 3.2 1B | Q2_K-imml | maths | 450 (200) | -21.8 | [-26.0, -17.7] | [-27.1, -16.9] | 2.4e-22* | 8.0e-05* |
| own set | Llama 3.2 1B | Q2_K-imml | multilingual | 300 (50) | -15.3 | [-20.1, -10.9] | [-21.7, -9.7] | 5.7e-10* | 8.0e-05* |
| own set | Qwen3.5 2B | Q4_K_M | maths | 450 (200) | -9.8 | [-14.0, -5.4] | [-14.4, -5.2] | 1.6e-04* | 2.0e-04* |
| own set | Qwen3.5 2B | Q4_K_M | multilingual | 300 (50) | -9.3 | [-14.1, -4.5] | [-14.7, -4.0] | 0.0021* | 0.0077* |
| own set | Qwen3.5 2B | Q4_K_M-imml | maths | 450 (200) | +0.0 | [-4.2, +4.2] | [-4.1, +4.3] | 1 | 1 |
| own set | Qwen3.5 2B | Q4_K_M-imml | multilingual | 300 (50) | -3.3 | [-8.5, +1.8] | [-8.3, +1.7] | 1 | 1 |
| own set | Qwen3.5 2B | Q3_K_M-imml | maths | 450 (200) | -16.4 | [-21.3, -11.4] | [-22.1, -10.6] | 3.9e-09* | 7.5e-05* |
| own set | Qwen3.5 2B | Q3_K_M-imml | multilingual | 300 (50) | -19.0 | [-24.8, -13.0] | [-26.3, -11.7] | 2.7e-08* | 1.1e-04* |
| own set | Qwen3.5 2B | Q2_K-imml | maths | 450 (200) | -17.3 | [-22.2, -12.3] | [-22.5, -12.2] | 7.3e-10* | 7.5e-05* |
| own set | Qwen3.5 2B | Q2_K-imml | multilingual | 300 (50) | -17.0 | [-22.7, -11.1] | [-23.0, -11.0] | 4.3e-07* | 7.5e-05* |
| 810 set | Llama 3.2 1B | Q4_K_M | maths | 210 (60) | -2.9 | [-8.3, +2.5] | [-8.6, +2.8] | 1 | 1 |
| 810 set | Llama 3.2 1B | Q4_K_M | multilingual | 180 (30) | -2.2 | [-7.9, +3.3] | [-8.3, +3.9] | 1 | 1 |
| 810 set | Llama 3.2 1B | Q4_K_M-imml | maths | 210 (60) | +1.9 | [-3.7, +7.5] | [-3.8, +7.8] | 1 | 1 |
| 810 set | Llama 3.2 1B | Q4_K_M-imml | multilingual | 180 (30) | +0.6 | [-5.1, +6.3] | [-5.0, +6.7] | 1 | 1 |
| 810 set | Llama 3.2 1B | Q3_K_M-imml | maths | 210 (60) | -7.1 | [-12.2, -2.3] | [-11.9, -2.8] | 0.077 | 0.046*†‡ |
| 810 set | Llama 3.2 1B | Q3_K_M-imml | multilingual | 180 (30) | -5.6 | [-10.8, -0.6] | [-10.0, -1.1] | 0.46 | 0.21 |
| 810 set | Llama 3.2 1B | Q2_K-imml | maths | 210 (60) | -14.8 | [-20.5, -9.5] | [-22.2, -8.4] | 2.0e-06* | 0.0026* |
| 810 set | Llama 3.2 1B | Q2_K-imml | multilingual | 180 (30) | -11.7 | [-17.6, -6.2] | [-19.4, -5.0] | 7.4e-04* | 0.047*‡ |
| 810 set | Qwen3.5 2B | Q4_K_M | maths | 210 (60) | -11.4 | [-17.4, -5.3] | [-18.9, -4.5] | 0.0047* | 0.025* |
| 810 set | Qwen3.5 2B | Q4_K_M | multilingual | 180 (30) | -10.0 | [-16.2, -3.7] | [-17.8, -2.8] | 0.026* | 0.1† |
| 810 set | Qwen3.5 2B | Q4_K_M-imml | maths | 210 (60) | -1.0 | [-7.4, +5.5] | [-6.9, +5.5] | 1 | 1 |
| 810 set | Qwen3.5 2B | Q4_K_M-imml | multilingual | 180 (30) | -2.2 | [-9.4, +5.0] | [-8.9, +5.0] | 1 | 1 |
| 810 set | Qwen3.5 2B | Q3_K_M-imml | maths | 210 (60) | -13.8 | [-21.0, -6.4] | [-22.1, -5.4] | 0.0047* | 0.017* |
| 810 set | Qwen3.5 2B | Q3_K_M-imml | multilingual | 180 (30) | -13.9 | [-21.5, -6.1] | [-22.8, -5.0] | 0.008* | 0.032* |
| 810 set | Qwen3.5 2B | Q2_K-imml | maths | 210 (60) | -15.2 | [-22.1, -8.2] | [-22.9, -8.0] | 5.9e-04* | 0.002* |
| 810 set | Qwen3.5 2B | Q2_K-imml | multilingual | 180 (30) | -15.6 | [-23.0, -7.9] | [-23.9, -7.8] | 0.0017* | 0.0051* |
| 810 set | Gemma 4 E2B | Q4_K_M | maths | 210 (60) | -2.4 | [-8.6, +3.9] | [-7.9, +3.0] | 1 | 1 |
| 810 set | Gemma 4 E2B | Q4_K_M | multilingual | 180 (30) | -3.9 | [-10.8, +3.1] | [-10.0, +1.7] | 1 | 1 |
| 810 set | Gemma 4 E2B | Q4_K_M-imml | maths | 210 (60) | -1.4 | [-6.8, +4.0] | [-7.4, +4.5] | 1 | 1 |
| 810 set | Gemma 4 E2B | Q4_K_M-imml | multilingual | 180 (30) | -2.2 | [-8.0, +3.6] | [-8.9, +4.4] | 1 | 1 |
| 810 set | Gemma 4 E2B | Q3_K_M-imml | maths | 210 (60) | -2.9 | [-8.7, +3.1] | [-9.5, +3.7] | 1 | 1 |
| 810 set | Gemma 4 E2B | Q3_K_M-imml | multilingual | 180 (30) | -1.7 | [-8.1, +4.8] | [-8.9, +5.6] | 1 | 1 |
| 810 set | Gemma 4 E2B | Q2_K-imml | maths | 210 (60) | -9.0 | [-15.8, -2.1] | [-18.5, +0.0] | 0.19 | 0.75 |
| 810 set | Gemma 4 E2B | Q2_K-imml | multilingual | 180 (30) | -8.9 | [-16.1, -1.5] | [-19.4, +1.1] | 0.31 | 1 |
| 810 set | Phi-4-mini | Q4_K_M | maths | 210 (60) | -11.0 | [-16.5, -5.2] | [-16.1, -5.4] | 0.0029* | 0.0012* |
| 810 set | Phi-4-mini | Q4_K_M | multilingual | 180 (30) | -13.3 | [-19.7, -6.8] | [-19.4, -7.2] | 0.0013* | 4.4e-04* |
| 810 set | Phi-4-mini | Q4_K_M-imml | maths | 210 (60) | -5.2 | [-11.0, +0.6] | [-10.5, +0.0] | 0.65 | 0.42 |
| 810 set | Phi-4-mini | Q4_K_M-imml | multilingual | 180 (30) | -7.2 | [-13.7, -0.6] | [-13.3, -1.1] | 0.38 | 0.16 |
| 810 set | Phi-4-mini | Q3_K_M-imml | maths | 210 (60) | -11.9 | [-17.3, -6.3] | [-16.3, -7.2] | 5.0e-04* | 1.8e-04* |
| 810 set | Phi-4-mini | Q3_K_M-imml | multilingual | 180 (30) | -14.4 | [-20.4, -8.3] | [-19.4, -9.4] | 8.0e-05* | 7.5e-05* |
| 810 set | Phi-4-mini | Q2_K-imml | maths | 210 (60) | -25.2 | [-31.3, -18.7] | [-31.4, -19.0] | 1.9e-12* | 7.5e-05* |
| 810 set | Phi-4-mini | Q2_K-imml | multilingual | 180 (30) | -28.3 | [-35.2, -20.9] | [-35.6, -21.7] | 6.4e-12* | 7.5e-05* |
| 810 set | Qwen3.5 4B | Q4_K_M | maths | 116 (60) | -4.3 | [-11.6, +2.9] | [-10.4, +1.7] | 1 | 1 |
| 810 set | Qwen3.5 4B | Q4_K_M | multilingual | 86 (30) | -3.5 | [-12.1, +5.1] | [-10.5, +3.4] | 1 | 1 |
| 810 set | Qwen3.5 4B | Q4_K_M-imml | maths | 116 (60) | -3.4 | [-10.9, +4.0] | [-11.4, +4.4] | 1 | 1 |
| 810 set | Qwen3.5 4B | Q4_K_M-imml | multilingual | 86 (30) | -1.2 | [-9.8, +7.4] | [-10.5, +8.1] | 1 | 1 |
| 810 set | Qwen3.5 4B | Q3_K_M-imml | maths | 116 (60) | -4.3 | [-11.9, +3.3] | [-11.0, +2.7] | 1 | 1 |
| 810 set | Qwen3.5 4B | Q3_K_M-imml | multilingual | 86 (30) | -4.7 | [-14.0, +4.7] | [-12.8, +3.6] | 1 | 1 |
| 810 set | Qwen3.5 4B | Q2_K-imml | maths | 116 (60) | -9.5 | [-17.9, -1.0] | [-17.7, -1.7] | 0.61 | 0.34 |
| 810 set | Qwen3.5 4B | Q2_K-imml | multilingual | 86 (30) | -8.1 | [-18.1, +1.9] | [-17.6, +1.2] | 1 | 1 |

Source: `results/quant/acc/mac-<model>-<version>{,-mc,-math30}.jsonl`, `data/items/mgsm.jsonl` → `rq2_cluster_bootstrap.csv` (all three scoring rules; the CSV also has the item-level bootstrap CI and the Monte Carlo SE of each cluster p).

**Table X11b.** Holm verdicts per scoring rule and item set (unique tests): pooled maths + multilingual tests that are Holm-significant with the McNemar p and with the cluster p, the number whose verdict changes, how many of those are boundary, all boundary tests, and the number of knowledge/commonsense verdicts in the same families that change because the family's p values changed.

| scoring rule | item set | maths + multilingual tests | Holm-sig., McNemar | Holm-sig., cluster | verdicts changed | of which boundary | boundary tests (all) | knowledge/commonsense verdicts changed |
|---|---|---|---|---|---|---|---|---|
| lenient | own set (Llama 3.2 1B, Qwen3.5 2B) | 16 | 9 | 10 | 1 | 0 | 0 | 0 |
| lenient | 810 set (all 5 models) | 40 | 14 | 14 | 2 | 1 | 2 | 0 |
| strict | own set (Llama 3.2 1B, Qwen3.5 2B) | 16 | 9 | 10 | 1 | 1 | 1 | 0 |
| strict | 810 set (all 5 models) | 40 | 14 | 12 | 2 | 0 | 1 | 0 |
| capped=wrong | own set (Llama 3.2 1B, Qwen3.5 2B) | 16 | 9 | 10 | 1 | 1 | 1 | 0 |
| capped=wrong | 810 set (all 5 models) | 40 | 13 | 12 | 1 | 0 | 1 | 0 |

**Table X11c.** Holm-significant losses per version out of 20 tests (5 models × 4 capabilities, own item sets): with the McNemar p (W1, RQ2) → with the cluster p for maths and multilingual; in brackets, the number of these 20 tests whose cluster Holm p is boundary.

| scoring rule | Q4_K_M (stock) | Q4_K_M-imml | Q3_K_M-imml | Q2_K-imml |
|---|---|---|---|---|
| lenient | 5 → 5 | 0 → 0 | 6 → 7 | 10 → 10 |
| strict | 5 → 5 | 0 → 0 | 6 → 7 (1 boundary) | 11 → 10 |
| capped=wrong | 5 → 5 | 0 → 0 | 6 → 7 (1 boundary) | 10 → 10 |

**Findings.**

1. **8 of 336 unique Holm verdicts change (3 of 112 under lenient scoring)** when the pooled maths and multilingual tests use the cluster bootstrap (Table X11b): 4 lose and 4 gain Holm significance. 3 of the 8 changes (1 of the 3 lenient) are boundary (cluster Holm p within ±0.01 of 0.05), so only 5 (2 lenient) are clear changes.
   Changed verdicts (‡ = boundary): lenient, own set, Llama 3.2 1B Q3_K_M-imml multilingual: Holm p 0.095 → 0.025 (Δ -6.0); lenient, 810 set, Llama 3.2 1B Q3_K_M-imml maths: Holm p 0.077 → 0.046 (Δ -7.1)‡; lenient, 810 set, Qwen3.5 2B Q4_K_M multilingual: Holm p 0.026 → 0.1 (Δ -10.0); strict, own set, Llama 3.2 1B Q3_K_M-imml multilingual: Holm p 0.14 → 0.042 (Δ -5.7)‡; strict, 810 set, Qwen3.5 2B Q4_K_M maths: Holm p 0.015 → 0.078 (Δ -10.0); strict, 810 set, Gemma 4 E2B Q2_K-imml maths: Holm p 0.049 → 0.22 (Δ -10.0); capped=wrong, own set, Llama 3.2 1B Q3_K_M-imml multilingual: Holm p 0.14 → 0.042 (Δ -5.7)‡; capped=wrong, 810 set, Qwen3.5 2B Q4_K_M maths: Holm p 0.015 → 0.078 (Δ -10.0).
   Boundary tests whose verdict does not change (3): lenient, 810 set, Llama 3.2 1B Q2_K-imml multilingual: Holm p 7.4e-04 → 0.047 (Δ -11.7); strict, 810 set, Llama 3.2 1B Q3_K_M-imml maths: Holm p 0.077 → 0.057 (Δ -7.1); capped=wrong, 810 set, Llama 3.2 1B Q3_K_M-imml maths: Holm p 0.077 → 0.057 (Δ -7.1).
   Holm-significant losses per version, own sets, lenient (Table X11c): Q4_K_M (stock) 5 → 5 of 20; Q4_K_M-imml 0 → 0 of 20; Q3_K_M-imml 6 → 7 of 20; Q2_K-imml 10 → 10 of 20.
2. **Clustering widens the intervals little on average.** The SD of the cluster-bootstrap Δ is 0.80–1.40 times the SD of the item-level bootstrap Δ (median 1.04; lenient tests with at least one discordant pair; B = 200,000); in some tests it is not wider.
3. **Reading.** On average the dependence between the language rows of a problem does not inflate the precision of the pooled tests, but where the discordant rows concentrate in a few problems it does: the largest SD ratio, 1.40, is Gemma 4 E2B Q2_K-imml multilingual (810 set, b/c 31/15), McNemar p 0.026 against cluster p 0.098 (Holm 0.31 → 1). Verdicts move in both directions. With 30–50 MGSM problems the cluster bootstrap is itself approximate and can be liberal, so a verdict that changes should be read as borderline under either analysis, not as a corrected result. Per-language tests (one row per problem) are not affected. The cluster p is a sensitivity check and does not replace the McNemar tests reported in RQ2 (§3).

