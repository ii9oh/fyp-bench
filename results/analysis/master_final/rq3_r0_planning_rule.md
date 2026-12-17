## X10. The planning rule R0 beside R1 and R2 (W3a, examiner action M6)

Added on 2026-12-12 (W3a) by `scripts/analysis/final/rq3.py` from the same tests as the first-rung table of RQ3 (§4.2.1) (`rq3_ladder_tests.csv`; lenient, common 810-item set unless stated). No new data.

**Provenance.** `FYP Guide/04_EXPERIMENT_GUIDE.md` §8 says the "degrades first" rule must be fixed "before looking at data" and defines it as "the first bit-width at which a capability's drop vs reference exceeds a materiality threshold (e.g. ≥5 pp absolute) with the CI excluding zero". This is called R0 here. It is the only rule in this analysis that was written before the ladder data: file last modified 2026-10-06 08:19:27 UTC. The repository has no commit history, so this date rests on local file metadata only. The only result file older than that time is the withdrawn 30-item harness smoke test of one stock Q4_K_M file on the Mac (`results/raw/smoke-mac.jsonl`, 2026-10-06 04:30 to 2026-10-06 06:14 UTC; limitation 8), which contains no comparison between bit-widths. The first Mac accuracy row is dated 2026-11-30 (`results/quant/acc/`). R1 and R2 were written later, in the W1 analysis scripts (2026-12-09/10), after the results existed, so they are post hoc (RQ3 §4.1; limitation 10).

**Operational definition.** R0 = the first rung with Δ ≤ −5 points (rule R2) **and** a Newcombe paired 95 % CI upper bound < 0. Three points of interpretation are stated, not resolved: (1) the 5-point threshold is the plan's example ("e.g."); (2) the same plan asks for Holm correction in a separate bullet, and R0 as operationalised here has no multiplicity correction; (3) the plan does not name the CI; the Newcombe paired 95 % CI (the MASTER convention) is used, a choice made at analysis time. R1 (Holm-adjusted McNemar p < 0.05 and b > c, no threshold) is therefore a different rule, not a stricter copy of R0. R0 is reported on two ladders: (a) the imatrix ladder Q4_K_M-imml → Q3_K_M-imml → Q2_K-imml, as for R1; (b) with stock Q4_K_M counted as a second file at the 4-bit rung (4-bit = stock Q4_K_M or Q4_K_M-imml). Variant (b) and the strict and capped = wrong columns of Table X10b are post hoc sensitivity variants of R0, not part of the planned rule; only (a) under lenient scoring applies the plan's wording directly.

**Table X10a.** First rung per model × capability under R0 (imatrix ladder; and with stock Q4_K_M as a 4-bit rung), with Δ vs the anchor in points [Newcombe 95 % CI] at that rung, beside R1 and R2 (RQ3 §4.2.1). Lenient scoring, common 810-item set (Qwen3.5 4B: the 716 items its anchor completed).

| model | capability | n | R0, imatrix ladder | R0, stock Q4_K_M as 4-bit rung | R1 (Holm) | R2 (Δ ≤ −5) |
|---|---|---|---|---|---|---|
| Llama 3.2 1B | knowledge | 200 | Q2_K-imml: -11.0 [-18.3, -3.6] | Q2_K-imml (Q2_K-imml -11.0 [-18.3, -3.6]) | none | Q2_K-imml |
| Llama 3.2 1B | commonsense | 400 | Q2_K-imml: -5.8 [-10.1, -1.3] | Q2_K-imml (Q2_K-imml -5.8 [-10.1, -1.3]) | none | Q2_K-imml |
| Llama 3.2 1B | maths | 210 | Q3_K_M-imml: -7.1 [-12.2, -2.3] | Q3_K_M-imml (Q3_K_M-imml -7.1 [-12.2, -2.3]) | Q2_K-imml | Q3_K_M-imml |
| Llama 3.2 1B | multilingual | 180 | Q3_K_M-imml: -5.6 [-10.8, -0.6] | Q3_K_M-imml (Q3_K_M-imml -5.6 [-10.8, -0.6]) | Q2_K-imml | Q3_K_M-imml |
| Qwen3.5 2B | knowledge | 200 | Q2_K-imml: -17.0 [-23.9, -9.8] | Q2_K-imml (Q2_K-imml -17.0 [-23.9, -9.8]) | Q2_K-imml | Q2_K-imml |
| Qwen3.5 2B | commonsense | 400 | Q2_K-imml: -15.5 [-20.9, -9.9] | Q2_K-imml (Q2_K-imml -15.5 [-20.9, -9.9]) | Q2_K-imml | Q2_K-imml |
| Qwen3.5 2B | maths | 210 | Q3_K_M-imml: -13.8 [-21.0, -6.4] | 4-bit (Q4_K_M (stock) -11.4 [-17.4, -5.3]) | Q3_K_M-imml | Q3_K_M-imml |
| Qwen3.5 2B | multilingual | 180 | Q3_K_M-imml: -13.9 [-21.5, -6.1] | 4-bit (Q4_K_M (stock) -10.0 [-16.2, -3.7]) | Q3_K_M-imml | Q3_K_M-imml |
| Gemma 4 E2B | knowledge | 200 | none through Q2_K-imml | none through Q2_K-imml | none | Q2_K-imml |
| Gemma 4 E2B | commonsense | 400 | Q3_K_M-imml: -6.2 [-9.9, -2.6] | 4-bit (Q4_K_M (stock) -5.0 [-8.0, -2.0]) | Q3_K_M-imml | Q3_K_M-imml |
| Gemma 4 E2B | maths | 210 | Q2_K-imml: -9.0 [-15.8, -2.1] | Q2_K-imml (Q2_K-imml -9.0 [-15.8, -2.1]) | none | Q2_K-imml |
| Gemma 4 E2B | multilingual | 180 | Q2_K-imml: -8.9 [-16.1, -1.5] | Q2_K-imml (Q2_K-imml -8.9 [-16.1, -1.5]) | none | Q2_K-imml |
| Phi-4-mini | knowledge | 200 | none through Q2_K-imml | none through Q2_K-imml | none | none |
| Phi-4-mini | commonsense | 400 | Q2_K-imml: -13.0 [-17.3, -8.7] | Q2_K-imml (Q2_K-imml -13.0 [-17.3, -8.7]) | Q2_K-imml | Q2_K-imml |
| Phi-4-mini | maths | 210 | Q3_K_M-imml: -11.9 [-17.3, -6.3] | 4-bit (Q4_K_M (stock) -11.0 [-16.5, -5.2]) | Q3_K_M-imml | Q4_K_M-imml |
| Phi-4-mini | multilingual | 180 | Q4_K_M-imml: -7.2 [-13.7, -0.6] | 4-bit (Q4_K_M (stock) -13.3 [-19.7, -6.8]; Q4_K_M-imml -7.2 [-13.7, -0.6]) | Q3_K_M-imml | Q4_K_M-imml |
| Qwen3.5 4B | knowledge | 200 | Q2_K-imml: -11.0 [-18.1, -3.7] | Q2_K-imml (Q2_K-imml -11.0 [-18.1, -3.7]) | none | Q2_K-imml |
| Qwen3.5 4B | commonsense | 400 | none through Q2_K-imml | none through Q2_K-imml | none | none |
| Qwen3.5 4B | maths | 116 | Q2_K-imml: -9.5 [-17.9, -1.0] | Q2_K-imml (Q2_K-imml -9.5 [-17.9, -1.0]) | none | Q2_K-imml |
| Qwen3.5 4B | multilingual | 86 | none through Q2_K-imml | none through Q2_K-imml | none | Q2_K-imml |

**Table X10b.** Which capability falls first, per model and rule (ties listed). Columns 2–5: lenient. Columns 6–7: R0 on the imatrix ladder under the strict and capped = wrong scoring rules (common 810-item set).

| model | R0, imatrix ladder | R0, stock as 4-bit rung | R1 | R2 | R0 imatrix, strict | R0 imatrix, capped = wrong |
|---|---|---|---|---|---|---|
| Llama 3.2 1B | maths = multilingual at Q3_K_M-imml | maths = multilingual at Q3_K_M-imml | maths = multilingual at Q2_K-imml | maths = multilingual at Q3_K_M-imml | maths = multilingual at Q3_K_M-imml | maths = multilingual at Q3_K_M-imml |
| Qwen3.5 2B | maths = multilingual at Q3_K_M-imml | maths = multilingual at 4 bits | maths = multilingual at Q3_K_M-imml | maths = multilingual at Q3_K_M-imml | maths = multilingual at Q3_K_M-imml | maths = multilingual at Q3_K_M-imml |
| Gemma 4 E2B | commonsense at Q3_K_M-imml | commonsense at 4 bits | commonsense at Q3_K_M-imml | commonsense at Q3_K_M-imml | commonsense at Q3_K_M-imml | commonsense at Q3_K_M-imml |
| Phi-4-mini | multilingual at Q4_K_M-imml | maths = multilingual at 4 bits | maths = multilingual at Q3_K_M-imml | maths = multilingual at Q4_K_M-imml | multilingual at Q4_K_M-imml | multilingual at Q4_K_M-imml |
| Qwen3.5 4B | knowledge = maths at Q2_K-imml | knowledge = maths at Q2_K-imml | none | knowledge = maths = multilingual at Q2_K-imml | knowledge = maths = multilingual at Q2_K-imml | knowledge = maths = multilingual at Q2_K-imml |

Note on Table X10b: R0 uses a CI, as the plan wrote it, not the McNemar test (the plan does not name the CI; the Newcombe paired CI is used). In 1 R0 cell the CI excludes 0 but the exact McNemar p is ≥ 0.05 (the MASTER convention elsewhere lets the test decide in such cases; here R0 keeps the CI because the plan asks for a CI): Phi-4-mini multilingual at Q4_K_M-imml, capped = wrong, imatrix ladder (Δ -6.7 [-12.9, -0.3], b/c 23/11, McNemar p 0.058). Under the McNemar test this cell would not count as a fall at that rung.

Source: `results/quant/acc/mac-<model>-<version>{,-mc,-math30}.jsonl` → `rq3_ladder_tests.csv`, `rq3_first_degrade.csv` (columns `R0_*`).

**Findings.**

1. **The ordering survives the planning rule.** Maths or multilingual maths is first to fall, or tied first, in 4 of 5 models under R0 on the imatrix ladder (Llama 3.2 1B, Qwen3.5 2B, Phi-4-mini, Qwen3.5 4B), in 4 of 5 with stock Q4_K_M as a 4-bit rung (Llama 3.2 1B, Qwen3.5 2B, Phi-4-mini, Qwen3.5 4B), against 3 of 5 under R1 and 4 of 5 under R2 (Table X10b). Under R0 on the imatrix ladder with the strict and capped = wrong scoring rules the count is 4 and 4 of 5.
2. **The 4-bit imatrix result needs Holm.** Without a multiplicity correction, R0 already flags Phi-4-mini multilingual at Q4_K_M-imml (Δ -7.2 [-13.7, -0.6], b/c 25/12, McNemar p 0.047, Holm p 0.38). This test is not Holm-significant, so the W1 statement "0 of 20 Holm-significant losses at Q4_K_M-imml" (key finding 1) holds only with the Holm correction that the same plan asks for.
3. **With stock Q4_K_M as a rung, 3 models first fall at 4 bits, in the stock file** (Qwen3.5 2B, Gemma 4 E2B, Phi-4-mini): Qwen3.5 2B maths -11.4 [-17.4, -5.3]; Qwen3.5 2B multilingual -10.0 [-16.2, -3.7]; Gemma 4 E2B commonsense -5.0 [-8.0, -2.0]; Phi-4-mini maths -11.0 [-16.5, -5.2]; Phi-4-mini multilingual -13.3 [-19.7, -6.8]. This is consistent with key finding 1, where stock Q4_K_M, unlike Q4_K_M-imml, has Holm-significant losses.
4. **Status of the rules.** R0 is the planned rule; R1 is the primary rule of the W1 analysis and is post hoc; R2 is a post hoc effect-size rule. The thesis should report all three and should not describe R1 as fixed before the runs.

