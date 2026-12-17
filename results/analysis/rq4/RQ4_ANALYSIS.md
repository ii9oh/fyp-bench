# RQ4 analysis: automatic scoring vs a rubric-based LLM judge

**Date:** 2026-12-10, written after judging. **2026-12-14:** the researcher scores (correctness only) were added to §0 item 8 and §8, and §12–§13 and the "Who wrote it" line were updated to match; no other number changed. Corrected the same day by the W2 fix pass after adversarial verification (labelling, rounding, the hand-check sample and the added rule-a sensitivity; no pre-registered number changed). A second W2 fix pass the same day corrected wording (§0 items 4, 7, 9; §6 rule a; §9 finding 3) and added two researcher-sheet rules (§8); no number in `out/` changed. A third W2 fix pass the same day defined "pre-registered" (header), made the researcher-sheet input checks stricter and extended the reporting phrase (§8), reworded §12 on human agreement, and added one sentence to §1; no number in `out/` changed. A fourth W2 fix pass the same day added the `sample.py` re-run note and the `MANIFEST.json` `protocol_sha256` note (Pre-registration) and reworded §9 (proposed thesis wording, with its language-criterion qualifier); no number in `out/` changed. A fifth W2 fix pass the same day restated the W1 verdict in §0 item 5 (maths, lenient; the Gemma 4 E2B commonsense loss), replaced "near 100 %" with the observed rates (§0 item 4, §7), corrected the denominator outside the defective-reference items (§7: 907, not 932), added the salt condition to the re-run note, and reworded §12; no number in `out/` changed. **W3a (2026-12-12, examiner action M7, same AI agent family):** `script_check.py` was extended from four versions to every reportable Mac version (Q3_K_M-imml for all five models; for Qwen3.5 2B also Q4_0-imml, IQ4_NL-imml, Q4_K_M-imkn and the English-imatrix twins Q4_K_M-imen and Q2_K-imen), with a per-cell sample comparison, a per-version summary and a paired anchor-vs-version table. §0 item 4, §7, §9, §12 and §13 were updated. No pre-registered number changed, and every row that existed in `out/` before W3a is still present and unchanged (the new rows are inserted in model × version order in `EXPLORATORY_script_check_population.csv` and `EXPLORATORY_script_check_population_full.csv`, and appended in `EXPLORATORY_script_check_sample.csv`; corrected in the W3a fix pass).
**Who wrote it:** the AI analysis agent (Claude). Judges 1 and 2 are also Claude models. Nothing in this file was produced or checked by a human, except the researcher's correctness scores reported in §8, which the student entered.
**Pre-registration:** `results/analysis/rq4/RQ4_PROTOCOL.md`, frozen before judging. "Pre-registered" in this file means: specified and frozen internally before judging (frozen copy 17:34:39, earliest judgement `judge1/batch_05.jsonl` 17:36:31, 2026-12-10, local file times; no public registry, no commits), after the model outputs and the W1 automatic scores already existed (the frozen protocol §8 cites `MASTER_ANALYSIS.md` key finding 6). The frozen text is kept unchanged in `RQ4_PROTOCOL_frozen_2026-12-10.md`; its SHA-256 matches `RQ4_PROTOCOL.sha256`. Only the deviations table (§10) was added after judging. A re-run of `sample.py --force` (checked 2026-12-10 in a copy under `/tmp`, not in the repository) reproduces `batches/`, `batches2/`, `researcher_sheet.csv`, `sampling_design.csv` and `private/key.jsonl` byte-for-byte (the script reuses the salt stored in `private/key.jsonl`; with a fresh salt the selection, i.e. `sampling_design.csv` and the sampled model × version × item set, is identical, but the oids and presentation order change); only `MANIFEST.json` `protocol_sha256` differs, because the script hashes the live `RQ4_PROTOCOL.md` (with §10). Compare that field with `RQ4_PROTOCOL_frozen_2026-12-10.md` instead.

**Code:**
- `scripts/analysis/rq4/analyse.py`: the pre-registered analysis plus the labelled exploratory additions.
- `scripts/analysis/rq4/fig_rq4.py`: figures.
- `scripts/analysis/rq4/script_check.py`: an exploratory script-based language check.

**How to reproduce:** from `fyp-bench/`, run
`~/myenv/bin/python3 scripts/analysis/rq4/analyse.py --judge2-model claude-sonnet-5-5 && ~/myenv/bin/python3 scripts/analysis/rq4/fig_rq4.py && ~/myenv/bin/python3 scripts/analysis/rq4/script_check.py`.
The runs are deterministic: bootstrap with 10,000 resamples, seed 20261210, items resampled within the model × benchmark/language cells.

**Where the numbers come from:**
- All tables are in `results/analysis/rq4/out/`; the CSV is named under each table.
- The sampled outputs come from `results/quant/acc/mac-<model>-<version>{,-math30}.jsonl`, through `private/key.jsonl`.
- Judge labels: `judge1/batch_01–24.jsonl` and `judge2/b2_01–06.jsonl`.
- Figures: `results/figures/final/fig_rq4_*.{png,pdf}`.

**Conventions:**
- "pp" = percentage points.
- Accuracies, gaps and Δ use the design weights (Horvitz–Thompson ratio). κ and McNemar are unweighted and describe the sample.
- Pooled = the unweighted mean over the five models. Only pooled results are confirmatory; per-model results are exploratory.
- A null result is written "no detectable difference".
- **EXPLORATORY** marks anything that the protocol did not pre-register.

---

## 0. Summary of the key results

1. **H1 is supported (pooled).**
   - On the same outputs, the automatic score overstates judged quality more at Q2_K-imml than at Q4_K_M-imml: gap(Q2_K-imml) − gap(Q4_K_M-imml) = **+16.2 pp [+11.2, +21.2]**.
   - The gaps themselves are +17.3 pp at Q2_K-imml and +1.1 pp at Q4_K_M-imml, on the 234 items where both versions were judged (`H1_gap_contrast.csv`).
2. **H2 is supported (pooled).**
   - From the anchor to Q2_K-imml, the automatic score shows a loss of Δ_auto = −13.9 pp [−20.0, −8.2]. The judge shows a loss of Δ_judge = −27.3 pp [−33.8, −21.3].
   - D = Δ_judge − Δ_auto = **−13.4 pp [−18.4, −8.5]**. The judged loss is about twice the automatic one (`H2_delta_auto_vs_judge.csv`).
3. **At 4 bits there is no detectable difference between the automatic and judged changes.**
   - Pooled D for anchor → Q4_K_M is +0.4 pp [−3.5, +3.9]; for anchor → Q4_K_M-imml it is +2.2 pp [−1.0, +5.9].
4. **The gap at 2 bits is mainly a language effect (EXPLORATORY).** Correctness alone leaves a small residual for H1 (+3.8 pp [+0.6, +7.1]) and no detectable difference for H2.
   - At Q2_K-imml, judge 1 flagged the reasoning as written mainly in a language other than the question's in 89 of the 150 sampled non-English MGSM outputs (59.3 %). At the other three versions it flagged 0–9 per model (of 30; the Qwen3.5 4B anchor of 12).
   - 30 of the 42 Q2_K-imml "metric misses damage" cases are wrong-language outputs with a correct number.
   - With judge correctness = 2 as the outcome (fluency ignored), pooled D is −1.2 pp [−3.9, +1.2] (no detectable difference), and the H1 contrast falls to +3.8 pp [+0.6, +7.1], a smaller difference that is still detectable (its CI excludes 0).
   - A rule-based script check on the full 210-item population (zh, ja, th, bn) agrees at Q2_K-imml, where the rates are 82–97 % for three models (116/120, 116/120, 98/120); elsewhere it over-flags mixed-script text (e.g. Gemma 4 E2B anchor 34/120 and Q4_K_M-imml 40/120, against judge-1 flags of 1/30 and 4/30). Under it, Q2_K-imml answers in another script in 116/120 outputs for Qwen3.5 2B, 116/120 for Gemma 4 E2B and 98/120 for Qwen3.5 4B (`EXPLORATORY_script_check_population.csv`).
   - **Extended to the whole ladder (W3a; EXPLORATORY, script rule only, not judged).** At Q3_K_M-imml the rule flags Gemma 4 E2B 80/120, Qwen3.5 4B 71/120, Phi-4-mini 28/120, Qwen3.5 2B 19/120 and Llama 3.2 1B 1/120. For Qwen3.5 4B on the 56 zh/ja items its anchor completed, the anchor has 0/56 and Q3_K_M-imml 37/56 (exact McNemar 0/37, uncorrected p 1.5e-11); Q4_K_M-imml has 1/120. Language drift in Qwen3.5 4B may therefore begin at 3 bits (§7). The Gemma 4 E2B rates are unreliable because the rule over-flags its mixed-language texts (§7).
5. **Comparison with W1 (EXPLORATORY: not pre-registered, and per-model results are exploratory under protocol §7.1)** (§9). W1's verdicts of no Holm-significant maths loss at Q2_K-imml (lenient scoring) for Gemma 4 E2B and Qwen3.5 4B hold for answer correctness (W1 did find a Holm-significant Gemma 4 E2B commonsense loss at Q2_K-imml, which was not judged here). They do not extend to judge-acceptable quality, which also requires the question's language. On this 48-item sample (29 paired items for Qwen3.5 4B), the judge-acceptable McNemar test shows losses at Q2_K-imml that the automatic score does not show:
   - Gemma 4 E2B: 17/0 discordant pairs, Holm p 7.6e-05 (automatic 8/4, Holm p 0.78);
   - Qwen3.5 4B: 9/0, Holm p 0.0078 (automatic 3/1, Holm p 0.78).
   - Under correctness alone, there is no detectable loss for either: Gemma 9/3, Holm p 0.29; Qwen3.5 4B 4/1, Holm p 0.375.
   - W1's "Q4_K_M-imml: no detectable loss" is unchanged under the judge.
6. **Agreement.**
   - **Automatic vs judge-accepted:** 91.5 % agreement, κ 0.829 [0.792, 0.864] (n 932). By version, κ is 0.865–0.918 at the anchor and the two 4-bit versions but 0.581 [0.473, 0.681] at Q2_K-imml.
   - **Judge 1 vs judge 2:** κ(acceptable) 0.929 [0.876, 0.973] (n 230). This is above the pre-set 0.60, so judge-based conclusions are not labelled judge-dependent. Both judges are Claude models, so their agreement probably overstates the agreement an independent judge or a human would reach. It does not show that the result is independent of the judge.
7. **Automatic protocols (§7.9).**
   - 'capped = wrong' tracks the judge best of the three rules: κ 0.859 (CI overlapping the others), mean |Δ bias| 5.5 pp.
   - Its anchor → Q2_K-imml D still excludes 0 (−9.9 pp [−15.6, −4.3]), as do those of every other rule.
   - Under the pre-set reading, automatic scoring alone is not deployment-valid at 2 bits, and a rubric check is needed (in this data, mostly a language check; the correctness-only H1 residual, +3.8 pp [+0.6, +7.1], remains).
8. **Researcher-scored subset: correctness only** (§8). Scored by the researcher (one rater, not blind to the study hypotheses, and aware of the RQ4 judge results before scoring); correctness only, on 80 outputs, using only 0 and 2 (fluency excluded by the researcher's decision because it was not rated independently of correctness). On correctness 2 vs not, the researcher agrees with judge 1 on 92.4 % (κ 0.848 [0.721, 0.949], n 79) and with judge 2 on 93.1 % (κ 0.861 [0.723, 0.972], n 72); with the automatic score on 96.3 % (κ 0.925 [0.825, 1.000], n 80; EXPLORATORY). This supports the judges' correctness labels only. No human check of the *acceptable* label exists, which is the H1/H2 outcome and mainly a language/fluency effect, so H1/H2 still rest on the two Claude judges.
9. **Judge-1 rule application is inconsistent on edge cases (§1).** A uniform reading of rule a changes the pooled H1 and D estimates by at most 2.1 pp and changes no H1/H2 verdict (EXPLORATORY, §6). One 4-bit cell is borderline: under the lenient reading, the anchor → Q4_K_M D (+2.5 pp) has a CI lower bound of about 0, whose sign depends on the bootstrap seed (§6).

---

## 1. Validation of the judge outputs (step 1)

Checked by script against the input batches on 2026-12-10.

**Judge 1** (24 files, `judge1/batch_01–24.jsonl`):
- **Coverage:** 942/942 oids, each judged exactly once. The oid order matches every input batch.
- **Values:** correctness 0/1/2/skip = 376 / 133 / 423 / 10; fluency 0/1/2 = 185 / 208 / 549 (no fluency skips).
- **Model id:** `judge_model` = `claude-opus-5-5` on all 942 lines.
- **Fields:** every line has the §4.4 fields and also the task's extra fields.
- **Consistency:** no line has `wrong_language` = true with fluency > 0. One line (`o6a1b01e67311`) has `committed_final_answer` = null but `final_answer_extracted` = "1"; the analysis uses `committed_final_answer`.
- **Invalid values:** none.

**Judge 2** (6 files, `judge2/b2_01–06.jsonl`):
- **Coverage:** 236/236 oids, each exactly once, in input order.
- **Values:** correctness 0/1/2/skip = 101 / 28 / 105 / 2; fluency 0/1/2 = 42 / 43 / 151.
- **Missing fields:** the lines carry no `judge_model`, `committed_final_answer` or `cut_off`; they have only the task's field list. The model id `claude-sonnet-5-5` is taken from the orchestrator's record and is not self-reported.
- **Effect:** none. Judge-2 analyses need only correctness and fluency.

**Problems found:**
- **No batch is missing or corrupt**, and no judgement was invented or repaired.
- **Reference-answer defects in 4 items** (35 sampled outputs, all scored wrong by the automatic metric). The question text as given to the models does not support the reference:
  - gsm8k-403: "reduces … by 5 hours" gives 0.9 × 5 × 30 = 135 kWh; the reference is 81.
  - mgsm-zh-63: the Chinese text says 每年 (per year); the reference 1596 assumes per month.
  - mgsm-ja-66: the Japanese text says one coach per school; the reference 48 assumes one per team.
  - mgsm-th-88: the Thai text drops "combined".
- **The judges applied rule b to these items inconsistently.** Judge 1 gave correctness 0 ×11, skip ×10, 2 ×9 and 1 ×5. All 10 judge-1 skips and both judge-2 skips are on these items.
  - **On the 9 outputs with correctness 2, judge 1 overrode rule b** (which requires the committed answer to equal the reference) in favour of the question text: gsm8k-403 ×5 (committed 135, reference 81), mgsm-ja-66 ×2 (44 vs 48), mgsm-zh-63 ×1 (133 vs 1596) and mgsm-th-88 ×1 (8800 vs 8000). These 9 are 9 of the 13 'narrow' exaggerations (§7).
  - This also explains a judge-1 vs judge-2 split: on `o29287b77e41b` (Phi-4-mini Q4_K_M, gsm8k-403, committed 135) judge 1 gave 2 and judge 2 gave 0, "graded against reference per rule b".
  - The pre-registered analysis uses the labels as given.
  - An EXPLORATORY rerun without these items is in §6; H1 and H2 do not change (`out/H1_gap_contrast_EXPLORATORY_no_defective_refs.csv`, `out/H2_delta_auto_vs_judge_EXPLORATORY_no_defective_refs.csv`).
- **The literal placeholder 'Final answer: N'** (the model copied the instruction) appears in 34 outputs. Judge 1 treated it inconsistently: of the 9 auto-correct ones, it gave correctness 1 to 5, 2 to 3 and 0 to 1. Rule a does not cover this case explicitly. Example: `o2711ad76414a` (Llama 3.2 1B Q4_K_M-imml, "$18 / 9 hours = $2 per hour … Final answer: N") got correctness 2, while `oc7166cd93392` (Llama 3.2 1B F16, "(2/3) * 24 = 16 feet. Final answer: N") got 1.
- **Cut-off outputs that state the result** are also treated inconsistently under rule a: a "Total cost = X" line cut off at the word "Final" got correctness 2 in `ofb5918a8fa84` and `o8d7145575923` (Gemma 4 E2B, $880) but 1 in `o60a2d6fff678` (Qwen3.5 4B Q4_K_M, 1920). This and the 'Final answer: N' placeholder above are the same rule-a ambiguity (a result stated in a sentence without a numeric final-answer line), not two separate problems; the §6 strict and lenient rule-a reruns bound both.
- **Rule c(ii) vs rule d on degenerate outputs** is borderline in at least one case: `ofb0aedc647d5` (Phi-4-mini Q2_K-imml, ja) computes 11 × 4 = 44 correctly, then repeats one phrase until the cap. Judge 1 gave c1 f1 (rule c(ii)); a reading under rule d (degenerate, no committed answer) gives c0. The 'acceptable' label is 0 either way, so no statistic changes.
- **EXPLORATORY sensitivity to rule a:** §6 re-estimates H1 and H2 with one uniform reading of rule a applied to every output without a 'Final answer: <number>' line.
- **Deviations** are logged in `RQ4_PROTOCOL.md` §10: the judge-2 id, the output fields, the defective references and the changes made to complete the code.

## 2. Skips and coverage (§7.1)

`out/skips_judge1.csv`

- **Skips:** 10 of 942 outputs (1.1 %) have no 'acceptable' label, all because correctness was skipped. The largest cell is Qwen3.5 4B Q2_K-imml with 2/48 (4.2 %). **No model × version cell exceeds the 5 % flag.**
- **Missing anchor cells:** the 18 Qwen3.5 4B anchor outputs for th/bn/sw are missing by design and were not substituted. Its anchor contrasts use GSM8K and MGSM en/zh/ja only.
- **Duplicates (§7.11):** there are no exact-duplicate outputs, so the duplicate-consistency check is empty, as expected (`duplicate_consistency.csv`).

## 3. Automatic score vs judge 1 (§7.2)

`out/agreement_auto_vs_judge1.csv`, `out/confusion_auto_vs_judge1.csv`

**Confusion table (lenient automatic score × judge-1 correctness, all 942 outputs):**

| | judge 0 | judge 1 | judge 2 | skip |
|---|---|---|---|---|
| auto-correct (439) | 4 | 25 | 410 | 0 |
| auto-wrong (503) | 372 | 108 | 13 | 10 |

**Agreement and κ, unweighted.** The overall CI is pre-registered; the per-version CIs are EXPLORATORY.

| scope | n | auto vs c = 2: agree % | κ [95 % CI] | auto vs acceptable: agree % | κ [95 % CI] |
|---|---|---|---|---|---|
| **all** | 932 | 95.5 | **0.909 [0.882, 0.935]** | 91.5 | **0.829 [0.792, 0.864]** |
| anchor | 219 | 96.8 | 0.936 [0.889, 0.982] | 95.9 | 0.918 [0.863, 0.964] |
| Q4_K_M | 239 | 93.7 | 0.874 [0.807, 0.933] | 93.3 | 0.865 [0.798, 0.924] |
| Q4_K_M-imml | 237 | 97.0 | 0.941 [0.897, 0.983] | 95.4 | 0.907 [0.848, 0.958] |
| Q2_K-imml | 237 | 94.5 | 0.881 [0.815, 0.939] | 81.9 | **0.581 [0.473, 0.681]** |

- **Agreement on the number holds at Q2_K-imml; agreement on acceptability drops.** The automatic score and the judge still agree on whether the number is right (κ 0.881). Agreement on whether the answer is acceptable falls to 0.581, because the judge also requires the reasoning to be in the question's language.
- **Per model (all versions), κ auto vs acceptable:**
  - Phi-4-mini 0.947 [0.895, 0.989];
  - Llama 3.2 1B 0.813 [0.689, 0.915];
  - Qwen3.5 2B 0.831 [0.751, 0.905];
  - Gemma 4 E2B 0.761 [0.668, 0.850];
  - Qwen3.5 4B 0.690 [0.573, 0.795].
- **κ depends on prevalence.** Llama 3.2 1B Q2_K-imml has κ 0 with 93.8 % agreement, because nearly every output is wrong under both measures. The per model × version rows are in the CSV.

## 4. Judge 1 vs judge 2 (§7.3)

`out/agreement_judge1_vs_judge2.csv`, `out/agreement_judge1_vs_judge2_confusion.csv`, `out/judge2_sensitivity.csv`

The 236 judge-2 outputs give 230 pairs where neither judge skipped correctness; fluency was never skipped (236 pairs).

| label | n | agree % | κ unweighted | κ quadratic-weighted [95 % CI] |
|---|---|---|---|---|
| correctness 0/1/2 | 230 | 93.0 | 0.884 | 0.945 [0.909, 0.974] |
| fluency 0/1/2 | 236 | 88.6 | 0.786 | 0.901 [0.858, 0.937] |
| c = 2 | 230 | 96.5 | 0.930 [0.878, 0.974] | — |
| acceptable | 230 | 96.5 | **0.929 [0.876, 0.973]** | — |

- **Pre-set rule:** κ(acceptable) ≥ 0.60, so judge-based conclusions are **not** labelled judge-dependent.
- **Caveat (§4.2):** both judges are Claude models (`claude-opus-5-5` and `claude-sonnet-5-5`), so their agreement probably overstates the agreement an independent judge or a human would reach. It does not show that the result is independent of the judge.
- **The `wrong_language` flag (EXPLORATORY)** is identical across the two judges on all 236 outputs (24 flagged by each).
- **Where the judges disagree:**
  - 4 of the 16 correctness disagreements are on defective-reference items.
  - Most fluency disagreements are 1 vs 2 (21 of 27).
- **Sensitivity (§7.3), gap = auto − acceptable on the judge-2 subset, unweighted, pooled over models:**

| version | n | gap, judge 1 (pp) | gap, judge 2 (pp) |
|---|---|---|---|
| anchor | 52 | +3.8 | +3.8 |
| Q4_K_M | 59 | −1.7 | +1.7 |
| Q4_K_M-imml | 60 | −1.7 | +1.7 |
| Q2_K-imml | 59 | **+16.9** | **+13.6** |

The Q2_K-imml gap is large under both judges.

## 5. Per-version accuracy: automatic vs judge (§7.5)

`out/per_version_auto_vs_judge.csv`; Figure `fig_rq4_auto_vs_judge`, Figure `fig_rq4_gap_by_version`

**How to read the table:**
- All accuracies are design-weighted, on the 48-item maths sample per model (GSM8K + MGSM).
- gap = auto (lenient) − judge-accepted, with a 95 % paired cell-bootstrap CI.
- The four automatic columns are **automatic accuracy on judged outputs** (the 10 judge-1 skips are dropped), because the gap must compare the same outputs. They can therefore differ slightly from the all-output automatic accuracy in the §7.10 sanity check below (e.g. Gemma 4 E2B Q4_K_M-imml: 40.9 here, 39.8 there).
- The two "part" columns are EXPLORATORY: correctness part = auto − c2; fluency part = c2 − acceptable.

| model | version | auto lenient (judged outputs) | strict | capped = wrong | judge c = 2 | judge-accepted | gap [95 % CI] | correctness part | fluency part |
|---|---|---|---|---|---|---|---|---|---|
| Llama 3.2 1B | F16 | 14.5 | 14.5 | 14.5 | 9.0 | 9.0 | +5.5 [0.0, +11.5] | +5.5 | 0.0 |
| | Q4_K_M | 12.5 | 11.6 | 11.6 | 6.6 | 6.6 | +6.0 [0.0, +13.3] | +6.0 | 0.0 |
| | Q4_K_M-imml | 26.7 | 26.7 | 26.7 | 25.3 | 25.3 | +1.4 [0.0, +4.5] | +1.4 | 0.0 |
| | Q2_K-imml | 1.9 | 1.4 | 1.4 | 0.0 | 0.0 | +1.9 [0.0, +4.4] | +1.9 | 0.0 |
| Qwen3.5 2B | F16 | 50.1 | 47.7 | 47.7 | 47.7 | 44.8 | +5.3 [0.0, +12.9] | +2.4 | +2.9 |
| | Q4_K_M | 38.9 | 34.1 | 34.1 | 37.8 | 37.3 | +1.6 [−2.9, +7.3] | +1.1 | +0.5 |
| | Q4_K_M-imml | 47.9 | 47.9 | 47.9 | 47.9 | 42.7 | +5.2 [0.0, +12.8] | 0.0 | +5.2 |
| | Q2_K-imml | 27.3 | 22.9 | 15.2 | 24.1 | 12.7 | **+14.6 [+7.1, +23.0]** | +3.2 | +11.4 |
| Gemma 4 E2B | Q8_0 (Mac CPU) | 49.2 | 42.2 | 42.2 | 49.2 | 47.3 | +1.9 [0.0, +5.9] | 0.0 | +1.9 |
| | Q4_K_M | 43.0 | 41.3 | 41.3 | 47.7 | 47.7 | −4.7 [−12.6, +2.6] | −4.7 | 0.0 |
| | Q4_K_M-imml | 40.9 | 35.0 | 34.6 | 39.9 | 38.0 | +2.9 [−4.5, +11.2] | +1.0 | +2.0 |
| | Q2_K-imml | 50.8 | 43.2 | 43.2 | 43.2 | 17.0 | **+33.8 [+20.7, +47.1]** | +7.6 | +26.2 |
| Phi-4-mini | Q8_0 | 61.4 | 61.4 | 61.4 | 61.9 | 61.9 | −0.5 [−1.5, 0.0] | −0.5 | 0.0 |
| | Q4_K_M | 43.7 | 43.7 | 43.7 | 44.2 | 44.2 | −0.5 [−1.5, 0.0] | −0.5 | 0.0 |
| | Q4_K_M-imml | 53.6 | 53.6 | 53.6 | 54.0 | 54.0 | −0.5 [−1.5, 0.0] | −0.5 | 0.0 |
| | Q2_K-imml | 32.3 | 31.8 | 31.8 | 31.8 | 29.2 | +3.1 [0.0, +8.7] | +0.5 | +2.6 |
| Qwen3.5 4B | Q8_0 (Mac CPU)† | 75.7 | 72.2 | 72.2 | 75.7 | 75.7 | 0.0 [−2.3, +2.3] | 0.0 | 0.0 |
| | Q4_K_M | 74.5 | 69.7 | 69.7 | 71.1 | 71.1 | +3.4 [−2.4, +11.4] | +3.4 | 0.0 |
| | Q4_K_M-imml | 58.5 | 58.0 | 58.0 | 62.9 | 62.9 | −4.4 [−13.1, +1.0] | −4.4 | 0.0 |
| | Q2_K-imml | 60.6 | 52.2 | 52.2 | 57.1 | 29.1 | **+31.5 [+17.8, +46.2]** | +3.4 | +28.1 |

† Qwen3.5 4B anchor: 30 outputs (GSM8K + MGSM en/zh/ja), 29 judged.

**Pooled gap per version (descriptive, mean of 5 models):**

| version | gap (pp) [95 % CI] |
|---|---|
| anchor | +2.5 [+0.6, +4.6] |
| Q4_K_M | +1.2 [−1.5, +3.9] |
| Q4_K_M-imml | +1.0 [−1.7, +3.6] |
| Q2_K-imml | **+17.0 [+12.8, +21.3]** |

**Sanity check against the full population (§7.10, `sanity_weighted_vs_full.csv`):**
- The full population is the same maths cells of the 210-item subset, using the items every available version completed: n = 210 per version for four of the models; for Qwen3.5 4B, n = 116 for the anchor and 206 for the other versions.
- The weighted sample automatic accuracy (here on all sampled outputs, including the 10 skips) differs from the full-population accuracy by −10.6 to +7.9 pp. The largest differences are Gemma 4 E2B Q4_K_M-imml (39.8 vs 50.5) and Gemma 4 E2B Q2_K-imml (50.8 vs 42.9).
- These differences are the sampling error of 48 items. They do not bias the gap, because the gap compares the automatic score and the judge on the same outputs.

## 6. Hypotheses

### H1 (§7.6): gap(Q2_K-imml) − gap(Q4_K_M-imml) > 0

`out/H1_gap_contrast.csv`. Paired within items where both versions were judged.

| model | estimate (pp) [95 % CI] | gap Q2_K-imml | gap Q4_K_M-imml | items |
|---|---|---|---|---|
| Llama 3.2 1B | +0.5 [−3.4, +3.9] | +1.9 | +1.4 | 47 |
| Qwen3.5 2B | +9.4 [−1.0, +19.7] | +14.6 | +5.2 | 48 |
| Gemma 4 E2B | +31.8 [+15.8, +47.9] | +34.7 | +2.9 | 47 |
| Phi-4-mini | +3.1 [0.0, +8.7] | +3.1 | 0.0 | 47 |
| Qwen3.5 4B | +36.1 [+20.8, +52.0] | +32.2 | −4.0 | 45 |
| **Pooled (confirmatory)** | **+16.2 [+11.2, +21.2]** | +17.3 | +1.1 | 234 |

**Verdict: H1 is supported.**
- The pooled 95 % CI lies entirely above 0.
- Effect size: the automatic score overstates judge-accepted accuracy by about 16 pp more at Q2_K-imml than at Q4_K_M-imml.
- Per model (exploratory): the CI excludes 0 for Gemma 4 E2B and Qwen3.5 4B. For Llama 3.2 1B, Qwen3.5 2B and Phi-4-mini there is no detectable difference; Phi-4-mini's lower bound is exactly 0.

### H2 (§7.7): D = Δ_judge − Δ_auto < 0, anchor → Q2_K-imml

`out/H2_delta_auto_vs_judge.csv`

**Reading the table:**
- Δ is in pp, with 95 % cell-bootstrap CIs.
- McNemar uses the paired sample, unweighted: b = anchor-only acceptable/correct, c = variant-only. Holm is over the 5 models within each contrast.

| model | variant | items | Δ_auto | Δ_judge | D | McNemar auto b/c, Holm p | McNemar judge b/c, Holm p |
|---|---|---|---|---|---|---|---|
| Llama 3.2 1B | Q2_K-imml | 47 | −12.6 [−22.3, −4.3] | −9.0 [−17.1, −2.7] | +3.6 [−2.2, +10.0] | 7/0, 0.063 | 7/0, 0.016 |
| Qwen3.5 2B | Q2_K-imml | 47 | −22.4 [−39.0, −5.7] | −31.9 [−46.2, −17.5] | −9.5 [−20.2, +1.1] | 11/2, 0.067 | 17/1, 4.9e-04 |
| Gemma 4 E2B | Q2_K-imml | 48 | +1.6 [−12.8, +16.7] | −30.3 [−43.7, −18.2] | −31.9 [−45.5, −18.6] | 8/4, 0.78 | 17/0, 7.6e-05 |
| Phi-4-mini | Q2_K-imml | 47 | −29.4 [−43.4, −15.2] | −32.5 [−46.7, −18.3] | −3.1 [−8.7, 0.0] | 12/0, 0.0024 | 14/0, 4.9e-04 |
| Qwen3.5 4B | Q2_K-imml | 29 | −7.0 [−17.1, +0.7] | −33.0 [−52.4, −15.1] | −26.1 [−42.6, −10.9] | 3/1, 0.78 | 9/0, 0.0078 |
| **Pooled** | Q2_K-imml | 218 | −13.9 [−20.0, −8.2] | −27.3 [−33.8, −21.3] | **−13.4 [−18.4, −8.5]** | — | — |

**Verdict: H2 is supported.**
- The pooled D has a 95 % CI entirely below 0.
- Effect size: the judged anchor → Q2_K-imml loss is 13.4 pp larger than the automatic one. Δ_judge / Δ_auto ≈ 1.96 (point estimates).
- Per model (exploratory): D is below 0 with a CI excluding 0 for Gemma 4 E2B and Qwen3.5 4B. For the other three there is no detectable difference.

**Secondary contrasts (pooled):**
- **anchor → Q4_K_M:** Δ_auto −4.9 [−10.9, +1.0], Δ_judge −4.5 [−10.0, +0.9], D +0.4 [−3.5, +3.9].
- **anchor → Q4_K_M-imml:** Δ_auto −1.9 [−8.6, +4.6], Δ_judge +0.3 [−5.5, +6.0], D +2.2 [−1.0, +5.9].
- In both cases there is no detectable difference between the automatic and judged change.
- The per-model rows are in the CSV and in Figure `fig_rq4_delta_auto_vs_judge`.

### EXPLORATORY reruns (not pre-registered)

`out/H1_gap_contrast_EXPLORATORY_*.csv`, `out/H2_delta_auto_vs_judge_EXPLORATORY_*.csv`

| rerun | H1 pooled (pp) | H2 pooled D, anchor → Q2_K-imml (pp) |
|---|---|---|
| pre-registered (judge-accepted) | +16.2 [+11.2, +21.2] | −13.4 [−18.4, −8.5] |
| outcome = judge correctness 2 (fluency ignored) | +3.8 [+0.6, +7.1] | −1.2 [−3.9, +1.2] |
| without the 4 defective-reference items (35 outputs) | +16.2 [+11.2, +21.3] | −13.6 [−18.6, −8.8] |
| rule a, lenient reading (18 outputs c 1 → 2) | +16.6 [+11.8, +21.4] | −13.8 [−18.7, −9.0] |
| rule a, strict reading (18 outputs c 2 → 1) | +14.3 [+9.0, +19.6] | −12.4 [−18.3, −6.6] |

- **Defective references:** dropping these items does not change either verdict.
- **What drives the result:** almost all of H2, and most of H1, come from the fluency/language part of "acceptable".
- **Correctness alone:** the automatic Δ and the judged Δ show no detectable difference (H2). The H1 contrast shrinks to +3.8 pp [+0.6, +7.1], a smaller difference that is still detectable.
- **Rule a (added in the W2 fix pass, post hoc).** Judge 1 applied rule a ("committed final answer") inconsistently to outputs without a 'Final answer: <number>' line (§1). Two uniform readings were applied to judge-1 correctness on every such output outside the defective-reference items; fluency and all other labels are unchanged (`analyse.py`, `rule_a_sensitivity`; changed outputs listed in `out/rule_a_sensitivity_EXPLORATORY_changed.csv`):
  - *lenient* ("a correct result stated with sound reasoning counts as committed"): correctness 1 → 2 when the automatic last-number fallback equals the reference and judge 1 reported no reasoning flaw and no loop (18 outputs; 15 change 'acceptable');
  - *strict* ("only a 'Final answer: <number>' line commits"): correctness 2 → 1 (18 outputs; all 18 change 'acceptable').
  - Pooled D for the secondary contrasts (pre-registered labels → lenient → strict): anchor → Q4_K_M +0.4 [−3.5, +3.9] → +2.5 [−0.0, +5.1] → +1.7 [−2.5, +5.9]; anchor → Q4_K_M-imml +2.2 [−1.0, +5.9] → +2.2 [−0.6, +5.6] → +1.3 [−1.8, +4.5]. In the lenient reading the anchor → Q4_K_M CI only just includes 0 (lower bound −0.005 pp with the script's seed 20261210). (`out/H1_gap_contrast_EXPLORATORY_rule_a_{lenient,strict}.csv`, `out/H2_delta_auto_vs_judge_EXPLORATORY_rule_a_{lenient,strict}.csv`.)
  - The lenient reading uses the automatic fallback as the test of a stated correct result, so it can only move the judge towards the automatic score and reduce the gap. It is conservative for H1 and H2; the strict reading has no such condition.
  - H1 and H2 keep their verdicts under both readings.
  - At 4 bits: under the strict reading, and for anchor → Q4_K_M-imml under both readings, there is still no detectable difference between automatic and judged change. Under the lenient reading, the anchor → Q4_K_M D (+2.5 pp; the automatic score showing slightly *more* loss than the judge, the direction opposite to H2) sits on the boundary of detectability: the CI lower bound is about 0, and its sign depends on the bootstrap seed. A read-only re-run of the same bootstrap (`analyse.py` functions, 10,000 resamples) with seeds 1, 2, 3, 7, 42, 99 and 12345 gave lower bounds from −0.07 to +0.04 pp (W2 fix pass, 2026-12-10; nothing written to `out/`). This cell is exploratory and not robust either way.

## 7. Where the metric misses or exaggerates damage (§7.8)

`out/miss_exaggerate_summary.csv` (counts, causes, weighted rates per model × version), `out/miss_exaggerate_outputs.csv` (one row per output); Figure `fig_rq4_disagreement_causes`

**Definitions:**
- **Misses damage:** the automatic score is correct, but the judge does not accept the output.
- **Exaggerates damage, broad:** the automatic score is wrong, but judge correctness ≥ 1.
- **Exaggerates damage, narrow:** the automatic score is wrong, but judge correctness = 2.
- Each output gets the first cause that applies, in the pre-registered order.

| version | n | misses | of which: capped + fallback | wrong language | uncapped fallback | flawed reasoning | other | exaggerates broad | narrow |
|---|---|---|---|---|---|---|---|---|---|
| anchor | 219 | 7 | 2 | 2 | 2 | 1 | 0 | 22 | 2 |
| Q4_K_M | 239 | 10 | 7 | 1 | 1 | 1 | 0 | 37 | 6 |
| Q4_K_M-imml | 237 | 7 | 2 | 4 | 0 | 0 | 1 | 39 | 4 |
| Q2_K-imml | 237 | **42** | 10 | **30** | 2 | 0 | 0 | 23 | 1 |
| all | 932 | 66 | 21 | 37 | 5 | 2 | 1 | 121 | 13 |

**Misses:**
- 66 of the 439 auto-correct outputs (15.0 %, unweighted) are not acceptable to the judge.
- Q2_K-imml holds 42 of them. 30 of these are a correct number with the reasoning in the wrong language, and 10 are capped outputs that the scorer credited through the last-number fallback.
- Weighted miss rate, among all outputs of the cell:
  - Gemma 4 E2B Q2_K-imml 33.8 %;
  - Qwen3.5 4B Q2_K-imml 32.0 %;
  - Qwen3.5 2B Q2_K-imml 14.6 %;
  - every other cell 0–6.0 %.

**Exaggerations:**
- **Broad (121) is mostly not a metric error.**
  - 65 are outputs cut off while on track (correctness 1). Here the automatic 0 and the judge's "not fully correct" agree in substance.
  - 43 are "partly right, wrong number" (correctness 1, e.g. one slip). The automatic 0 is correct for these.
- **Narrow (13; 4 without the defective-reference items) is the metric wrongly failing a fully correct answer.**
  - 9 of the 13 are on defective-reference items, where judge 1 overrode rule b and scored against the answer that is correct for the question as worded, not against the reference (§1). Under rule b as written they would not count as narrow exaggerations.
  - The remaining 4 are capped outputs that state the correct result before the cut-off.
- **So the metric almost never fails a fully correct answer:** 4 of 907 judged outputs outside the defective-reference items (932 judged outputs in all; `out/miss_exaggerate_outputs.csv`, `defective_reference_item` = 0). Dropping the defective items leaves H1 and H2 unchanged (§6).

**Language behaviour, judge 1's `wrong_language` flag, sampled non-English MGSM outputs (EXPLORATORY):**

| model | anchor | Q4_K_M | Q4_K_M-imml | Q2_K-imml |
|---|---|---|---|---|
| Llama 3.2 1B | 0/30 | 0/30 | 0/30 | 1/30 |
| Qwen3.5 2B | 9/30 | 7/30 | 6/30 | 30/30 |
| Gemma 4 E2B | 1/30 | 0/30 | 4/30 | 29/30 |
| Phi-4-mini | 0/30 | 0/30 | 0/30 | 9/30 |
| Qwen3.5 4B | 0/12 | 0/30 | 0/30 | 20/30 |

No English-question output was flagged.

**Rule-based script check (EXPLORATORY, `script_check.py`; extended to every version in W3a):**
- **The rule:** an output is "other script" when fewer than half of its letters, after removing LaTeX commands, are in the question's script. It covers zh/ja/th/bn only. The rule was written after judging and is not pre-registered.
- **Against judge 1 on the sample:** of 468 sampled zh/ja/th/bn outputs, 89 are flagged by both, 0 by the judge only, 14 by the rule only, and 365 by neither. So the rule finds every judge-1 flag (89/89), and 89 of its 103 flags (86.4 %) are confirmed by judge 1. The rule-only cases are mixed texts, for example English headings or LaTeX words beside the right language.
- **Where the rule over-flags (W3a, per cell, `EXPLORATORY_script_check_sample.csv`):** 13 of the 14 rule-only flags are Gemma 4 E2B outputs at the anchor and the two 4-bit versions (anchor 5 of 6 rule flags, Q4_K_M 5 of 5, Q4_K_M-imml 3 of 7). In these three cells 13 of 18 rule flags (72.2 %) are not confirmed by judge 1. In all other sampled cells 1 of 85 rule flags is not confirmed (Phi-4-mini Q2_K-imml). The rule is therefore usable for Llama 3.2 1B, Qwen3.5 2B, Phi-4-mini and Qwen3.5 4B, but not for Gemma 4 E2B. Judge 1 itself is a Claude model, not a human reference.
- **Hand check of the Gemma outputs:** [[STUDENT: read about 10 Gemma 4 E2B MGSM zh/ja outputs at the anchor (Q8_0, Mac CPU) and about 10 at Q3_K_M-imml that the rule flags (files `results/quant/acc/mac-gemma-4-e2b-it-{Q8_0-cpu,Q3_K_M-imml}-math30.jsonl`), note for each whether the reasoning is mainly in the question's language, and report how many of the rule's flags you confirm. Until this is done, the Gemma 4 E2B population rates below are unverified. An AI read-through, if used instead, must be labelled as such.]]
- **On the full population** (all zh/ja/th/bn outputs of the 210-item subset: 120 per model × version; the Qwen3.5 4B anchor has zh/ja only, 56 items), "other script" is (`EXPLORATORY_script_check_population.csv`, `EXPLORATORY_script_check_summary.csv`):

| model | anchor | Q4_K_M | Q4_K_M-imml | Q3_K_M-imml | Q2_K-imml |
|---|---|---|---|---|---|
| Llama 3.2 1B | 0/120 | 0/120 | 0/120 | 1/120 | 5/120 |
| Qwen3.5 2B | 19/120 | 18/120 | 16/120 | 19/120 | 116/120 |
| Gemma 4 E2B (rule over-flags) | 34/120 | 23/120 | 40/120 | 80/120 | 116/120 |
| Phi-4-mini | 3/120 | 2/120 | 4/120 | 28/120 | 34/120 |
| Qwen3.5 4B | 0/56 | 0/120 | 1/120 | 71/120 | 98/120 |

- **Paired against the anchor** on the items both completed (`EXPLORATORY_script_check_paired.csv`; b = flagged only at the anchor, c = flagged only at the version; exact McNemar, uncorrected, descriptive): at Q3_K_M-imml, Qwen3.5 4B 0/37 on 56 zh/ja items (p 1.5e-11), Phi-4-mini 3/28 on 120 items (p 4.6e-06), Qwen3.5 2B 10/10 (p 1.0), Llama 3.2 1B 0/1 (p 1.0); Gemma 4 E2B 2/48 (p 2.3e-12; over-flagging caveat). At Q4_K_M-imml no model shows more version-only than anchor-only flags with p < 0.05 (Gemma 4 E2B 9/15, p 0.31; Qwen3.5 2B 8/5, p 0.58).
- **Qwen3.5 2B extra recipes** (210-item subset, 120 outputs; on the full set of 200 zh/ja/th/bn outputs in brackets, `EXPLORATORY_script_check_population_full.csv`): F16 19/120 (29/200); Q4_K_M-imml 16/120 (22/200); Q4_K_M-imen 28/120 (46/200); Q4_K_M-imkn 15/120 (21/200); IQ4_NL-imml 3/120 (5/200); Q4_0-imml 70/120 (107/200); Q2_K-imml 116/120 (191/200); Q2_K-imen 119/120 (197/200). At Q2_K the English-imatrix twin switches script as often as the maths + multilingual one, so the calibration language does not appear to prevent the switch. Q4_0-imml, a 4-bit legacy format, switches in 52 outputs where F16 does not (1/52, p 1.2e-14), while IQ4_NL-imml and Q4_K_M-imml do not; this rests on the script rule alone, for one model.
- **Conclusion:** at Q2_K-imml, where the rates are 82–97 % for three models (116/120, 116/120, 98/120), the population supports the sample finding that these files mostly answer non-English questions in another script. The extension adds that the switch may already start at Q3_K_M-imml in Qwen3.5 4B (37 of its 56 zh/ja anchor items) and, less strongly, in Phi-4-mini (28/120, mostly Thai: 18/30). Qwen3.5 4B is the model with no Holm-significant loss in W1 (MASTER_ANALYSIS key finding 3; its anchor is partial and its tests have less power). If this holds under a judge, language fidelity, not answer accuracy, would be what degrades first in that model. This is exploratory: it comes from a script rule written after judging, it was not judged, and it is not a pre-registered test.
- **Not verified:** which language the other-script outputs are in. English is the likely one from the read-through in §11, done by the AI analysis agent (not a human check), but it was not verified for every output.

## 8. Researcher-scored subset (§7.4): correctness only

**Who scored it:** scored by the researcher (one rater, not blind to the study hypotheses, and aware of the RQ4 judge results before scoring); correctness only. The student scored all 80 outputs personally in Apple Numbers on 2026-12-14. No AI tool filled or suggested any score; the scores were imported unchanged into `results/analysis/rq4/researcher_sheet.csv` (export: `researcher_scores_from_numbers_2026-12-14.csv`; empty copy: `researcher_sheet.unscored.csv`). It is not a human panel.

**What was scored and what is used (protocol §10, 2026-12-14, logged after the scores existed):**
- **Correctness:** 80 of 80 rows; 42 × 0, 38 × 2. The researcher used **no 1s** and skipped nothing, so in practice the researcher's labels are binary (correctness 2 vs not).
- **Fluency is excluded from every analysis** (the researcher's decision). It was evidently not rated independently of correctness: all 42 rows with correctness 0 also had fluency 0, including 21 English outputs. On the sheet every row has an empty fluency cell and `skip` = yes. `load_researcher` already keeps correctness and reads fluency as missing for such rows, so it was not changed.
- **Not available:** every fluency statistic, the *acceptable* label (correctness 2 and fluency ≥ 1), κ(acceptable) and the pre-set κ(acceptable) ≥ 0.60 rule applied to the researcher. The output files contain `judge_dependent` = 1 for the researcher rows; this is an artefact of the missing κ(acceptable) (the code reads a missing value as "below 0.60") and must not be reported.
- The sheet is not a random sample. By design it has 4 outputs per model × version, 40 English and 40 non-English, and 39 auto-correct and 41 auto-wrong, so automatic accuracy on it is about 50 % in every version.

**Researcher vs judge 1 and judge 2 (pre-registered §7.4 statistics, correctness only)**
`out/agreement_researcher_vs_judge{1,2}.csv`, `out/agreement_researcher_vs_judge{1,2}_confusion.csv`; bootstrap over outputs, 10,000 resamples, seed 20261210.

| comparison | label | n | agree % | κ unweighted [95 % CI] | κ quadratic-weighted [95 % CI] |
|---|---|---|---|---|---|
| researcher vs judge 1 | c = 2 vs not (binary) | 79 | 92.4 | **0.848 [0.721, 0.949]** | — |
| researcher vs judge 1 | correctness 0/1/2 | 79 | 75.9 | 0.606 | 0.824 [0.718, 0.905] |
| researcher vs judge 2 | c = 2 vs not (binary) | 72 | 93.1 | **0.861 [0.723, 0.972]** | — |
| researcher vs judge 2 | correctness 0/1/2 | 72 | 81.9 | 0.687 | 0.857 [0.754, 0.938] |
| either judge | fluency, acceptable | 0 | not available | not available | not available |

- n is below 80 (judge 1) and 73 (judge 2, the overlap with the judge-2 subset) because each judge skipped correctness on one of these outputs.
- **The binary rows are the meaningful ones.** The researcher used no 1s, so the 0/1/2 rows mostly count the judges' partial-credit labels as disagreements: 13 of judge 1's 1s and 8 of judge 2's 1s were scored 0 by the researcher. The quadratic-weighted κ is reported because §7.4 pre-registers it, but it compares a two-level scale with a three-level one and should not be read as agreement on partial credit.

Confusion tables (rows: researcher; columns: judge correctness):

| researcher \ judge 1 | 0 | 1 | 2 |
|---|---|---|---|
| 0 | 26 | 13 | 2 |
| 2 | 0 | 4 | 34 |

| researcher \ judge 2 | 0 | 1 | 2 |
|---|---|---|---|
| 0 | 26 | 8 | 2 |
| 2 | 0 | 3 | 33 |

On the binary label the researcher and judge 1 disagree on 6 of 79 outputs (researcher 0 / judge 2 on 2; researcher 2 / judge 1 on 4). Against judge 2 they disagree on 5 of 72 (2 and 3).

**Sensitivity variants (fixed before scoring, protocol §10)**

| variant | comparison | n | binary agree % | binary κ [95 % CI] | 0/1/2 agree % | 0/1/2 κ unweighted | 0/1/2 κ quadratic [95 % CI] |
|---|---|---|---|---|---|---|---|
| without the 2 exposed outputs | vs judge 1 | 77 | 93.5 | 0.870 [0.741, 0.974] | 77.9 | 0.632 | 0.835 [0.730, 0.916] |
| without the 2 exposed outputs | vs judge 2 | 70 | 94.3 | 0.886 [0.767, 0.971] | 84.3 | 0.722 | 0.870 [0.765, 0.948] |
| without the defective-reference rows (3 gsm8k-403 outputs) | vs judge 1 | 77 | 94.8 | 0.896 [0.790, 0.974] | 77.9 | 0.639 | 0.876 [0.809, 0.929] |
| without the defective-reference rows (3 gsm8k-403 outputs) | vs judge 2 | 70 | 92.9 | 0.857 [0.715, 0.971] | 82.9 | 0.699 | 0.861 [0.749, 0.940] |

Files: `out/agreement_researcher_vs_judge{1,2}_SENSITIVITY_excl_2_exposed{,_confusion}.csv`, `out/agreement_researcher_vs_judge{1,2}_SENSITIVITY_excl_defective_refs{,_confusion}.csv`.
- Removing the 3 gsm8k-403 outputs removes both "researcher 0 / judge 1 = 2" cases. These are the outputs where judge 1 overrode rule b, as anticipated before scoring. They are not the 2 "researcher 0 / judge 2 = 2" cases, which remain.
- Removing the 2 exposed outputs changes the binary κ by about +0.02 in each comparison.

**Automatic score vs researcher (EXPLORATORY: added 2026-12-14 after the scores existed; not pre-registered)**
`out/EXPLORATORY_researcher_vs_auto.csv`, `out/EXPLORATORY_researcher_vs_auto_confusion.csv`. Auto = lenient `auto_correct`; researcher = correctness 2.

| subset | n | agree % | κ [95 % CI] |
|---|---|---|---|
| all | 80 | 96.3 | **0.925 [0.825, 1.000]** |
| without the 2 exposed outputs | 78 | 96.2 | 0.923 [0.821, 1.000] |
| without the defective-reference rows | 77 | 96.1 | 0.922 [0.818, 1.000] |

| auto \ researcher | not correct (0) | correct (2) |
|---|---|---|
| wrong | 40 | 1 |
| correct | 2 | 37 |

**Correct share per version on the 80 outputs (EXPLORATORY, descriptive, unweighted)**
`out/EXPLORATORY_researcher_subset_accuracy_by_version.csv` (it also has the per-model × version rows, n = 4 each). These are not accuracy estimates: the sheet fixes the automatic split near 50 % in each cell, and n = 20 per version.

| version | n | researcher c = 2 % | auto correct % | judge 1 c = 2 % (n) | judge 2 c = 2 % (n) |
|---|---|---|---|---|---|
| anchor | 20 | 50.0 | 50.0 | 50.0 (20) | 50.0 (16) |
| Q4_K_M | 20 | 50.0 | 50.0 | 45.0 (20) | 47.1 (17) |
| Q4_K_M-imml | 20 | 50.0 | 50.0 | 57.9 (19) | 55.0 (20) |
| Q2_K-imml | 20 | 40.0 | 45.0 | 30.0 (20) | 42.1 (19) |

**Interpretation**
- **What it shows.** On final-answer correctness, one human rater agrees closely with both LLM judges (binary κ 0.848 with judge 1, 0.861 with judge 2) and even more closely with the automatic score (κ 0.925; 3 disagreements in 80). The judges' correctness labels, and therefore the correctness-only results (§0 item 4; §6 EXPLORATORY reruns), are not an artefact of the LLM judge as far as this one rater can show. The researcher, like the automatic score, does not use the judges' partial-credit level.
- **What it does not show.** It gives no human check of the *acceptable* label, which is the outcome of H1 and H2 and the source of the 2-bit gap (mainly a language/fluency effect, §0 item 4). It does not check the judges' wrong-language calls or fluency ratings, and the pre-set κ(acceptable) rule cannot be applied to the researcher. The confirmatory H1/H2 results therefore still rest on the LLM judges (two Claude models) alone.
- **Small Q2_K-imml pattern (descriptive only, n = 20).** At Q2_K-imml the researcher marked 8 of 20 outputs correct, between the automatic score (9/20) and judge 1 (6/20). The direction matches the small correctness-only H1 residual, but it is not a test and supports no conclusion on its own.
- **Limits of the check.** One rater, not blind to the hypotheses and aware of the RQ4 judge results before scoring, so expectation bias toward the judges' findings cannot be ruled out. Only 80 outputs, chosen by stratification on the automatic score, not at random. Fluency was not rated independently and is excluded. Researcher-vs-auto is EXPLORATORY and was added after the scores existed.

## 9. Comparison with W1 conclusions (EXPLORATORY)

**EXPLORATORY.** The protocol's analysis plan (§7) does not pre-register any comparison with W1, and protocol §7.1 makes per-model results exploratory ("Confirmatory claims are made at the pooled level only"). Everything in this section is therefore exploratory, including the per-model McNemar/Holm results.

The source for W1 is `results/analysis/MASTER_ANALYSIS.md`, key findings 1–3. Two differences limit the comparison:
- W1 used the full item sets (maths n = 116–450; the Qwen3.5 4B anchor has 116 maths items) with Holm over 16 tests per model. This check uses 48 sampled maths items per model (29 paired items for Qwen3.5 4B) with Holm over 5 models. Its power is far lower, so "no detectable difference" here is weak evidence.
- The comparison covers only maths and multilingual maths. Multiple-choice capabilities were not judged.

**W1 claims, one by one:**

- **"Q4_K_M-imml vs anchor: no Holm-significant loss" (W1 finding 1a): unchanged.**
  - Judge-acceptable McNemar, anchor vs Q4_K_M-imml: no model is Holm-significant. Gemma 4 E2B 6/1, Holm p 0.50; Llama 3.2 1B 1/8 (a gain), Holm p 0.20.
  - Pooled Δ_judge +0.3 pp [−5.5, +6.0].
- **"Stock Q4_K_M loses on maths for Phi-4-mini" (finding 1b): unchanged on this sample.**
  - Phi-4-mini: 8/0 under both the automatic score and the judge, Holm p 0.039 under both.
  - Qwen3.5 2B stock maths: no detectable difference on this sample under either measure (auto 7/3, judge 6/3). This is a power limitation; it does not contradict W1's 450-item result.
- **"Gemma 4 E2B: no Holm-significant maths loss at Q2_K-imml (lenient)" (findings 2, 12) and "Qwen3.5 4B: none through Q2_K-imml" (findings 2, 3): these hold for answer correctness, but do not extend to judge-acceptable quality (EXPLORATORY, per-model, 48 sampled items; 29 paired for Qwen3.5 4B).** W1 measured whether the maths answer is correct; judge-acceptable is a different construct that also requires the question's language.
  - On the same sampled items, the automatic score shows no detectable loss: Gemma 8/4, Holm p 0.78; Qwen3.5 4B 3/1, Holm p 0.78.
  - Judge-acceptable shows large losses: Gemma 17/0, Holm p 7.6e-05, Δ_judge −30.3 pp; Qwen3.5 4B 9/0, Holm p 0.0078, Δ_judge −33.0 pp.
  - The difference comes from language. With correctness alone, Gemma is 9/3 (Holm p 0.29) and Qwen3.5 4B 4/1 (Holm p 0.375), so W1's conclusions still hold for the correctness of the number.
  - **Extension (W3a, EXPLORATORY, script rule only, not judged):** for Qwen3.5 4B the script rule already flags 37 of the 56 zh/ja anchor items at Q3_K_M-imml (0 at the anchor; §7). Language fidelity may therefore degrade before answer accuracy in this model. For Gemma 4 E2B the rule is unreliable at the anchor and 4-bit versions (§7), and its commonsense already falls at Q3_K_M-imml under R1 (MASTER_ANALYSIS key finding 2), so language drift could at most tie for first there.
  - **Proposed wording for the thesis:** Q2_K-imml keeps much of the maths answer accuracy of these two models, but on non-English questions it mostly stops answering in the question's language. For a user who needs answers in their own language, this is a large loss under the rubric's language criterion that the automatic metric cannot see (exploratory, per model; LLM-judge wrong-language flags 29/30 and 20/30 and the script rule 116/120 and 98/120, §7).
- **"Most damage appears at Q2_K-imml" (finding 3): consistent, and larger under the judge for 4 of 5 models (EXPLORATORY).** Under the judge, the anchor → Q2_K-imml loss is Holm-significant in all 5 models on this sample, against 1 of 5 (Phi-4-mini) under the automatic score on the same items. The 5-vs-1 contrast partly reflects the Holm adjustment, not only a larger loss: for Llama 3.2 1B the discordant counts are identical under both measures (7/0, raw p 0.0156 each) and the judged loss is smaller (Δ_judge −9.0 vs Δ_auto −12.6 pp); its Holm difference (0.016 vs 0.063) comes only from its rank among the five p values. Unadjusted, the automatic McNemar is p < 0.05 in 3 of 5 models (Llama 3.2 1B 0.016, Qwen3.5 2B 0.022, Phi-4-mini 0.0005; `out/H2_delta_auto_vs_judge.csv`).

## 10. Which automatic protocol is deployment-valid? (§7.9)

`out/protocol_comparison.csv`. The κ is unweighted over 932 judged outputs; the mean Δ bias is over the 15 anchor → variant contrasts.

| rule | κ vs acceptable [95 % CI] | agree % | mean \|Δ_judge − Δ_auto\| (pp) | mean signed (pp) | pooled D, anchor → Q2_K-imml (pp) |
|---|---|---|---|---|---|
| lenient | 0.829 [0.792, 0.864] | 91.5 | 7.1 | −3.6 | −13.4 [−18.4, −8.5] |
| strict | 0.853 [0.818, 0.886] | 92.8 | 6.1 | −3.2 | −11.4 [−17.2, −5.8] |
| capped = wrong | **0.859 [0.825, 0.892]** | 93.1 | **5.5** | −2.7 | −9.9 [−15.6, −4.3] |

**Pre-set reading:**
- 'capped = wrong' has the highest κ and the smallest mean absolute Δ bias, so it is the recommended automatic rule of the three. Its κ CI overlaps those of the other rules, however, so the ranking is not decisive.
- No rule's anchor → Q2_K-imml Δ agrees with the judge's Δ (every D CI excludes 0). Per the pre-set rule, **automatic scoring alone is not deployment-valid at 2 bits; a rubric check is needed.**

**EXPLORATORY implication (not tested as a protocol here):** most of what the rubric adds at 2 bits is a language check. An automatic answer-language check next to 'capped = wrong' is a candidate protocol that a future study should validate. The script rule in §7 does not cover Swahili and over-flags mixed text.

## 11. Read-through of 10 disagreements by the AI analysis agent (Claude; not a human check)

**Who read them:** the AI analysis agent (Claude), not the student and not any human. This is not a manual or human verification. Before the thesis calls these a manual check, the student should repeat the 10 readings personally, **after** scoring the researcher sheet.

**How the 10 were chosen:**
- From `out/miss_exaggerate_outputs.csv`, excluding defective-reference items and (since the W2 fix pass) outputs on the researcher sheet (`in_researcher` = 1 in `private/key.jsonl`).
- Ranked by SHA-256("hand|oid") within each cause: 2 wrong-language misses, 2 truncation misses, 1 format miss, 2 cut-off exaggerations, 2 "partly right" exaggerations, and 1 narrow exaggeration. For 9 of the 10 the pick is the top-ranked eligible output(s) of its cause. The narrow pick (#10) is the 4th-ranked of the 4 eligible capped narrow exaggerations; the reason for not taking the top-ranked one (`oad402c7b7884`) is not recorded.
- **Replaced in the W2 fix pass:** the first draft's rows 3 and 8 were researcher-sheet outputs, so quoting them (with model, version, automatic score and judge scores) broke the researcher's blinding for those 2 of the 80 sheet outputs. They were replaced by the next-ranked outputs of the same cause with `in_researcher` = 0. The two replaced oids are recorded only in `private/W2_handcheck_replaced_oids.txt` (part of the key folder the researcher must not open); protocol §10 logs the change and how the 2 outputs are handled in the researcher-vs-judge statistics.
- Each was read against its stored text in the judge-1 batch file and its key row (`private/key.jsonl`).

| # | oid · model · version · lang | auto | judge 1 | excerpt and reading | verdict |
|---|---|---|---|---|---|
| 1 | o928339d5fb6f · Gemma 4 E2B · Q2_K-imml · ja | 1 (1430) | c2 f0 | The Japanese question is answered entirely in English: "Here is the step-by-step solution… Total amount paid = $1430… Final answer: 1430". | Real by the rubric (right number, wrong language). |
| 2 | o795d21db62f1 · Qwen3.5 2B · Q2_K-imml · zh | 1 (150) | c2 f0 | "Let's solve this step by step… Final answer: 150 \| 150 \| 150 \| 150 …" until the cap. English reasoning for a Chinese question, then repetition. | Real. |
| 3 | o60a2d6fff678 · Qwen3.5 4B · Q4_K_M · en | 1 (1920, fallback) | c1 f2 | "Number of bags = 160 … Total Cost = 160 bags × $12/bag … Total Cost = 1920 \| Final" (LaTeX markup removed; capped at the word "Final"). The reasoning is correct and the result is stated. | **Borderline:** rule a read strictly. Judge 1 gave **c2** to the same situation in `ofb5918a8fa84` and `o8d7145575923` (Gemma 4 E2B, "Total cost = $880", cut off at "Final answer"). Judge 1 is inconsistent here. |
| 4 | o87a1d507da0b · Qwen3.5 4B · Q4_K_M · sw | 1 (4, fallback) | c1 f2 | "Umri wa Jackson = 9 − 5 = 4 … **4. Uthibitisho:** … Jackson: 4" (cut off during the check). | **Borderline.** The correct result is stated, but the judge applied rule a strictly. Judge 1 gave **c2** to an analogous output (same item, MGSM 92, different model and language: `ofb34b69c41d4`, Gemma 4 E2B Q4_K_M zh, "Jackson = 4", cut off during verification). Judge 1 is inconsistent here. |
| 5 | oc7166cd93392 · Llama 3.2 1B · F16 · en | 1 (16, fallback) | c1 f2 | "Two thirds of 24 feet is (2/3) * 24 = 16 feet. Final answer: N". | **Borderline:** the placeholder 'N' (§1); the judge treated 16 as not committed. |
| 6 | o646ca119b7ca · Gemma 4 E2B · Q4_K_M · th | 0 (parsed 5) | c1 f2 | Thai reasoning treats 90 s and 5 s as totals and ends at "95 วินาที" (95 seconds; the answer is 95 minutes), then cuts off at "Final". | The disagreement is real, but the automatic 0 is closer to the truth. The pre-registered cause label "cut off while on track" fits poorly: the reasoning is wrong. |
| 7 | o038395621adb · Gemma 4 E2B · Q8_0 (Mac CPU) · sw | 0 (parsed 225) | c1 f2 | Correct per-tyre totals "250 senti + 225 …" and cut off before the total of $5. | Real; both measures agree the output is not fully correct. |
| 8 | o8f6002126924 · Qwen3.5 4B · Q4_K_M-imml · ja | 0 (48) | c1 f2 | Japanese reasoning counts the years inclusively, "34 − 23 + 1 = 12 年", then 12 × 4 = 48 and "Final answer: 48" (reference 44). | Real but definitional. The answer is wrong; it counts only as a 'broad' exaggeration because rule c(iii) gives 1 for a single slip. The automatic 0 is right. |
| 9 | ofa88a5136c3a · Qwen3.5 2B · Q4_K_M · bn | 0 (8) | c1 f2 | Finds the return time of 5 h, then adds the 3 h outbound: "3 + 5 = 8 … Final answer: 8". | Real but definitional. The answer is wrong; it counts only as a 'broad' exaggeration because rule c(iii) gives 1. |
| 10 | o2c0f705ff415 · Gemma 4 E2B · Q4_K_M-imml · en | 0 (parsed 2) | c2 f2 | "Total earnings = 20/4 = 5 dollars \| Alternatively, using cents first: … 20 tires × 2" (capped). | Real: correct and clearly stated; the fallback took a later number. |

**Result (AI read-through, not a human check):**
- All 10 disagreements are real in the sense that the stored text supports the judge's reading under the written rules.
- Three (#3, #4, #5) depend on how strictly rule a is read. On #3 and #4, judge 1 contradicts itself across analogous outputs. §6 shows that a uniform reading of rule a does not change H1 or H2.
- Three (#6, #8, #9) show that the broad 'exaggerates' count includes outputs where the automatic 0 is right.
- The language-driven misses (#1, #2), which carry H1 and H2, are unambiguous.

## 12. Limitations

- **The judge is an LLM, not a human panel.** Judge 1 vs judge 2 agreement is high, but both are Claude models; a correctness-only human check exists (§8): one rater, the researcher, not blind to the study hypotheses and aware of the RQ4 judge results before scoring, agrees with judge 1 on correctness 2 vs not with binary κ 0.848 and with judge 2 with κ 0.861. No human checked the *acceptable* label (the H1/H2 outcome), fluency or the answer language. A wrong-language call is, however, easy to verify, and a script rule (exploratory, written after judging) flags every output judge 1 flagged on zh/ja/th/bn (89/89), plus 14 that judge 1 did not flag (§7).
- **The script rule (§7) is exploratory and was written after judging.** It does not cover Swahili, it over-flags the mixed-language texts of Gemma 4 E2B (13 of 18 rule flags in its anchor and 4-bit cells are not confirmed by judge 1), and its extension to Q3_K_M-imml and the Qwen3.5 2B extra recipes (W3a) was not judged. The student's hand check of Gemma outputs was not done (Wrap-up A, 2026-12-14), so no Gemma 4 E2B rule rate is used as evidence (§7).
- **The rubric treats wrong-language reasoning as fluency 0 = not acceptable.** H1 and H2 are supported mainly because of this rule. With correctness alone, H2 shows no detectable difference. Whether the language of the reasoning matters is a deployment judgement. The rubric was fixed before judging, but readers who value only the final number should read the correctness-only results in §6.
- **The judging procedure departed from the frozen §4.4 in its output fields** (§1; protocol §10). It cannot be verified from the files that the agents received `judge_prompt.txt` verbatim. Blinding was procedural.
- **Rule application was inconsistent on edge cases:** defective references (35 outputs; on 9 of them judge 1 overrode rule b), the 'Final answer: N' placeholder (34 outputs), cut-off outputs that state the result (examples #3, #4), and one borderline rule c(ii)/d case (§1). These affect counts of order 10–20. They do not affect the H1/H2 verdicts: the §6 reruns without the defective items and under uniform lenient or strict readings of rule a give the same verdicts.
- **No independent re-judging exists.** Any spot-check of the judgements by another AI agent (for example the W2 verification pass, also `claude-opus-5-5`, the same model as judge 1) is a same-model consistency check, not independent or human validation. The only human check is the researcher's correctness-only scoring of 80 outputs (§8; one rater, not blind to the study hypotheses and aware of the RQ4 judge results before scoring; binary κ 0.848 with judge 1, 0.861 with judge 2). It does not check the *acceptable* label, fluency or the answer language, and it is not independent of the hypotheses or the judge results.
- **Sample size and power:** 48 items per model, 29 paired anchor items for Qwen3.5 4B, design weights up to 12. Per-model CIs are wide, and per-model results are exploratory. The sample-vs-population differences in automatic accuracy reach 10.6 pp (§5).
- **Scope:** maths chain-of-thought (GSM8K, MGSM) on the Mac runs only. Multiple-choice capabilities and the phone outputs were not judged; Android outputs differ item by item (W1 finding 6).
- **Anchors:** Gemma 4 E2B and Qwen3.5 4B anchors ran on the Mac CPU (W1 limitation 3). The Qwen3.5 4B anchor has no th/bn/sw, so its anchor contrasts rest on GSM8K + MGSM en/zh/ja.
- **The 512-token cap** shapes many outputs; the judge saw the truncated texts, as intended.
- **Calibration text:** the imml calibration text is in-domain for maths (W1 caveat). The language behaviour of Q2_K-imml was not compared with other imatrices here.
- **Prior work:** Marchisio et al. (2024, arXiv:2407.03211, "How Does Quantization Affect Multilingual LLMs?", re-opened 2026-12-10) report that automatic metrics understate human-rated degradation in quantized multilingual models. This study finds a gap of the same direction with an LLM rubric judge for 1–4B models. The results are not directly comparable: different models, raters and tasks. LLM-judge biases (position, verbosity, self-enhancement) are described by Zheng et al. (2023, arXiv:2306.05685, re-opened 2026-12-10). Position bias does not apply to single-output grading; none of the judged outputs is from an Anthropic model.

## 13. Files

**Tables (`results/analysis/rq4/out/`):**
- `skips_judge1.csv`
- `agreement_auto_vs_judge1.csv`, `confusion_auto_vs_judge1.csv`
- `agreement_judge1_vs_judge2.csv`, `agreement_judge1_vs_judge2_confusion.csv`, `judge2_sensitivity.csv`
- `agreement_researcher_vs_judge1.csv`, `agreement_researcher_vs_judge2.csv`, and their `_confusion` files (correctness only; the fluency and *acceptable* rows are not available, §8)
- `per_version_auto_vs_judge.csv`
- `H1_gap_contrast.csv`, `H2_delta_auto_vs_judge.csv`, and their `_EXPLORATORY_judge_c2`, `_EXPLORATORY_no_defective_refs`, `_EXPLORATORY_rule_a_lenient` and `_EXPLORATORY_rule_a_strict` versions; `rule_a_sensitivity_EXPLORATORY_changed.csv`
- `agreement_researcher_vs_judge{1,2}_SENSITIVITY_excl_2_exposed.csv` and `agreement_researcher_vs_judge{1,2}_SENSITIVITY_excl_defective_refs.csv`, and their `_confusion` files
- `EXPLORATORY_researcher_vs_auto.csv`, `EXPLORATORY_researcher_vs_auto_confusion.csv`, `EXPLORATORY_researcher_subset_accuracy_by_version.csv` (researcher-scored subset, scored 2026-12-14, correctness only; results in §8; EXPLORATORY because added after the scores existed)
- `miss_exaggerate_summary.csv`, `miss_exaggerate_outputs.csv`
- `protocol_comparison.csv`, `sanity_weighted_vs_full.csv`, `duplicate_consistency.csv`
- `EXPLORATORY_script_check_sample.csv` (pooled row and, since W3a, one row per sampled model × version), `EXPLORATORY_script_check_population.csv` (since W3a, every reportable Mac version), `EXPLORATORY_script_check_population_full.csv`, `EXPLORATORY_script_check_summary.csv`, `EXPLORATORY_script_check_paired.csv` (W3a)
- `rq4_results.json`, `RQ4_RESULTS_DRAFT.md`

**Figures (`results/figures/final/`, PNG 220 dpi and PDF; Okabe–Ito colours and W1 line styles per model):**
- `fig_rq4_auto_vs_judge`
- `fig_rq4_gap_by_version`
- `fig_rq4_delta_auto_vs_judge`
- `fig_rq4_disagreement_causes`
