# RQ4 — Instructions for the researcher-scored subset

**Who scores:** you, the researcher (Alamodi Sohaib Mohammed Hasan), personally. Nobody else may fill in this sheet, and no AI tool may suggest or fill in scores. This is not participant research: no volunteer is involved (see `RQ4_PROTOCOL.md` §1).

**Status:** PENDING. Nothing has been scored yet. All score columns in the sheet are empty on purpose.

**File to fill in:** `fyp-bench/results/analysis/rq4/researcher_sheet.csv` (80 rows, UTF-8 with BOM, so Excel and Numbers show Chinese, Japanese, Thai and Bengali correctly). Save it as CSV (UTF-8) under the same name. Keep the `oid` column and the row content unchanged.

**Time:** about 60–90 minutes in total (about 45–65 seconds per answer). Two sittings are fine. Write the date and how many sittings you used in the `comment` cell of the last row you score. In the same cell, also write honestly whether you had read any RQ4 results (for example `RQ4_ANALYSIS.md`, the examiner review or an AI summary) before scoring; this is reported with the agreement statistics.

## Before you start: keep yourself blind

1. Do **not** open any of the following until you have scored every row:
   - `results/analysis/rq4/private/` (the key), `MANIFEST.json`, `sampling_design.csv`;
   - the judge inputs and outputs (`batches/`, `batches2/`, `judge1/`, `judge2/`) and the analysis tables (`out/`, including `out/RQ4_RESULTS_DRAFT.md`);
   - `results/analysis/rq4/RQ4_ANALYSIS.md`, `RQ4_PROTOCOL.md` §10 (deviations log) and the RQ4 figures `results/figures/final/fig_rq4_*`;
   - `FYP Guide/19_EXAMINER_REVIEW.md` and any AI agent report or chat summary about RQ4;
   - the raw result files in `results/quant/acc/`.
   
   Added 2026-12-10 (W2 fix pass): a first draft of `RQ4_ANALYSIS.md` quoted 2 of the 80 sheet outputs with their model, version and scores. They have been removed from it, and the analysis reports the researcher-vs-judge agreement with and without those 2 outputs. The change is logged in `RQ4_PROTOCOL.md` §10, which you may read after scoring.
2. Do not search the result files for an answer's text, and do not try to work out which model or version wrote an answer. If you think you recognise a model's style, score the text anyway and note "style recognised" in `comment`.
3. Score the rows in the order they appear (the order is already shuffled across models and versions).

## Columns

| Column | What it is | You fill it? |
|---|---|---|
| `oid` | opaque id; do not edit | no |
| `language` | language of the question (en, zh, ja, th, bn, sw) | no |
| `question` | the maths problem | no |
| `reference` | the benchmark's reference answer | no |
| `output` | the model's answer as stored; it may stop abruptly because of a 512-token limit | no |
| `correctness` | 0, 1 or 2 (rubric below); leave empty to skip | **yes** |
| `fluency` | 0, 1 or 2 (rubric below); leave empty to skip | **yes** |
| `skip` | write `yes` if you left `correctness` or `fluency` empty on purpose; leave the skipped cell empty (if `skip` is `yes` and both score cells are filled, the analysis treats both scores as skipped). Leave `skip` empty for scored rows; never write `no` (the analysis stops on any value other than empty or `yes`) | **yes**, when skipping |
| `comment` | optional, short | optional |

The model was told: "Solve the following math problem step by step." For MGSM items (every non-English item, and some English ones) it was also told: "Write your reasoning in the same language as the problem." In both cases it was told: "At the end, write the final answer on its own line as 'Final answer: N', where N is a number written with the digits 0-9."

## Rubric (verbatim from the ethics rating form, `FYP Guide/ethics/03_Rating_Rubric_and_Debrief.md`)

1. **Correctness:** 0 = wrong · 1 = partly right / right answer, flawed reasoning · 2 = fully correct · ☐ Skip
2. **Clarity / fluency** (in the question's language): 0 = hard to understand or wrong language · 1 = understandable with errors · 2 = clear and fluent · ☐ Skip

**Rubric notes for raters**

- Judge the **final answer** and whether the **reasoning supports it**.
- A correct number reached by clearly wrong reasoning = 1, not 2.
- For non-English items, an answer written in the wrong language gets fluency 0.
- If unsure, choose Skip rather than guessing.

## Decision rules (the same rules the LLM judges use; `judge_prompt.txt`, rules a–h)

- **a.** The committed final answer is the 'Final answer: N' line if there is one; otherwise it is the last answer the output clearly states as its result. A number that only appears last in a calculation, or in an unfinished sentence, is not a committed final answer.
- **b.** Correctness 2 needs a committed final answer equal to the reference and reasoning that supports it. Ignore units, currency signs, thousands separators, trailing zeros (18.00 = 18) and the numeral script (Bengali or Thai digits count as the same number).
- **c.** Correctness 1 covers: (i) the right final answer with a clear error in the reasoning; (ii) an output that stops, or never commits to a final answer, while the reasoning so far is correct and on track; (iii) the right method with a single slip that changes the final number.
- **d.** Correctness 0 covers: a wrong final answer from a wrong method; no committed final answer with reasoning that is wrong, irrelevant or degenerate (for example endless repetition).
- **e.** Give no credit for a number the output did not commit to, even if it equals the reference.
- **f.** Fluency concerns the language of the reasoning, not the maths. Numbers, equations and 'Final answer: N' never count as wrong language. Reasoning written mainly in a language other than the question's language gets fluency 0 (this applies to English questions too). Heavy repetition or garbled text gets 0 or 1, depending on how hard it is to understand.
- **g.** Do not reward or penalise length or style. Formatting does not change a score unless it makes the text hard to understand.
- **h.** Skip only when you genuinely cannot decide.

## Languages you cannot read

About half of the rows (40 of 80) are not in English. For those:

- **Correctness:** score it if you can follow the numbers and equations well enough to tell whether the method and the committed final answer are right. If you cannot, leave it empty and write `yes` in `skip`.
- **Fluency:** you can always see whether the reasoning is in the *wrong* language (for example, English or Chinese reasoning for a Swahili question) or is degenerate repetition; score 0 in those cases. If the reasoning is in the right language and you cannot judge its quality, leave fluency empty and write `yes` in `skip`. Do not use a translation tool.

## When you finish

1. Check that every row has either scores or `skip = yes`, that scores are only `0`, `1` or `2` (not `2.0`), and that `skip` is empty in every scored row (never `no`).
2. Save the CSV under the same name, in UTF-8.
3. Only then may you open the judge outputs or the key. The analysis script (`scripts/analysis/rq4/analyse.py`) reads the sheet and computes the researcher–judge agreement.
4. In the dissertation, describe these scores as "scored by the researcher (one rater, not blind to the study hypotheses, and aware of the RQ4 judge results before scoring)" (drop the last clause only if the sheet's last `comment` records that the RQ4 results were not read before scoring; protocol §10). Never describe them as volunteer or independent human ratings.
