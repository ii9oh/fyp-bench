# RQ4 protocol: automatic scoring vs a rubric-based judge (pre-registered)

**Date written and frozen:** 2026-12-10, **before any judging**. No judge output, researcher score or RQ4 result existed when this protocol was written. The sample, the batches and the key were generated on the same day by `scripts/analysis/rq4/sample.py` (seed 20261210); the analysis code (`scripts/analysis/rq4/analyse.py`) was written on the same day and tested on synthetic judge files in `/tmp` only. The SHA-256 of this file is recorded in `results/analysis/rq4/RQ4_PROTOCOL.sha256`. Any later change to this protocol must be listed in §10 (Deviations) with its date and reason. It must never be edited silently.

**Study:** MSc AI dissertation "Capability-Resolved Benchmarking of Deployment-Grade Quantization for Small Language Models on Smartphones" (Alamodi Sohaib Mohammed Hasan, TP140148, APU). Supervisor: Dr. Vazeerudeen Abdul Hameed.

**Scope decision:** F8 (`FYP Guide/17_FINAL_TEST_PLAN.md`) reduces RQ4 to an LLM judge plus a researcher-scored subset over **stored** outputs. There are no new model runs and no device runs. Volunteer ratings are optional and depend on ethics approval (§1).

All paths are relative to `fyp-bench/` unless stated otherwise.

---

## 1. Ethics: what the documented approval allows

**Documents checked (2026-12-10):**
- `FYP Guide/ethics/01_Participant_Information_Sheet.md`, `02_Consent_Form.md`, `03_Rating_Rubric_and_Debrief.md`, and `ethics/upload/*.docx`;
- `FYP Guide/06_ADMIN_ETHICS_SUPERVISION.md` and `08_ETHICS_FAST_TRACK_ANSWERS.md`;
- the forms in `Project Handbook, Ethics Form, Meeting Log-20261006/`: Fast-Track v4.1 and v4.3, Full-Track v4.2 and v4.3, Disclaimer v3.1, and the handbook (§5.2, §8.10).

**What the documents show:**
- The route chosen was the **Fast-Track form with 3–6 adult peer volunteer raters** (decision D6, 2026-10-06; `03_RESEARCH_DESIGN.md`).
- That form was **submitted and is awaiting approval**:
  - `01_PROJECT_STATUS.md`, update of 2026-10-06: "Ethics Fast-Track submitted (awaiting approval; blocks only volunteer ratings)";
  - `03_RESEARCH_DESIGN.md`, decision log: "submitted, awaiting approval".
- **No document records an approval:**
  - every form in the handbook folder is a blank template (no student name, title or signature);
  - `00_README.md` describes the ethics forms as blank;
  - `15_DESIGN_FREEZE_PROPOSAL.md` still lists the approval status as "to confirm";
  - `09_SESSION_HANDOFF.md` says only "Fast-Track form submitted".

**What the submitted wording covers, if approved** (`08_ETHICS_FAST_TRACK_ANSWERS.md`, 144-word description and the commitments list):
- 3–6 adult MSc peers, invited directly, who rate anonymised model answers for correctness and fluency with the written rubric;
- an online form that collects no names or emails, with a skip option on every item and written consent beforehand;
- withdrawal at any time, aggregate reporting only, raw ratings deleted after assessment, and a debrief;
- before any rating starts, signatures from the supervisor and a second academic signatory.

**Consequence for this protocol:**
- **Volunteer ratings are excluded.** No approval is documented, so no volunteer is contacted and no volunteer rating is collected or reported.
- If a signed approval is produced later, volunteer rating would be an addition under the submitted wording. It would be recorded in §10 and would use the same sheet format and rubric.

**What this protocol does instead** involves no human participants and no personal data:
- **An LLM judge** (two different models) scores stored outputs. These outputs were produced by public open-weight models on public benchmark items (GSM8K, MGSM). No person is observed, asked or rated.
- **The researcher scores a subset personally.** The researcher is the investigator, not a participant, so no consent or information sheet applies. This is not "human evaluation by participants". It is reported only as "scored by the researcher (one rater, not blind to the hypotheses)". An LLM is never described as a human rater.

**Still required (handbook §8.10, compulsory):** the dissertation must attach an ethics approval form or the disclaimer form.
- If the Fast-Track approval never arrives, the **Academic Research Ethics Disclaimer Form v3.1** fits the design actually carried out: no participants, public models and data. It needs the signatures of the student and the supervisor.
- This is an administrative action for the student. This protocol does not decide it.

## 2. Research question and hypotheses

**RQ4.** To what extent do automatic metrics underestimate degradation relative to a robust, human-aligned evaluation, and what evaluation protocol yields deployment-valid conclusions?

**Operationalisation.**
- **"Automatic metric":** the frozen scorer's stored `correct` field (`bench/score.py`; rule *lenient*). It takes the number after 'Final answer:'. If that marker is missing, it falls back to the last number in the output, including in outputs cut off at 512 tokens.
- **Two stricter automatic rules** are also evaluated, as candidate protocols (definitions in `scripts/analysis/final/common.py`):
  - *strict*: correct, and either not capped or the capped output contains the 'Final answer: N' marker;
  - *capped = wrong*: correct and not capped.
- **"Robust, human-aligned evaluation":** an LLM judge applying the project's human rating rubric (§3), checked against a second judge model and against the researcher's own scores on a subset. The judge is *rubric-aligned*. It is not a human panel, and its alignment with humans is measured here only through the single researcher rater (§4.3).

**Hypotheses** (directional, stated before judging). Notation: *acc_auto(v)* is the automatic accuracy of version *v*; *acc_judge(v)* is the judge-accepted accuracy. **Judge-accepted** means judge correctness = 2 **and** judge fluency ≥ 1. *gap(v) = acc_auto(v) − acc_judge(v)*.

- **H1** (the metric overstates quality more at low bits): *gap(Q2_K-imml) > gap(Q4_K_M-imml)*.
  - Primary contrast: Q2_K-imml vs Q4_K_M-imml. Both use the same imatrix, so the contrast isolates the bit width.
  - Secondary, descriptive: gap across all four versions.
- **H2** (the automatic Δ underestimates the judged damage): for anchor → Q2_K-imml, the judged change is more negative than the automatic change, i.e. *D = Δ_judge − Δ_auto < 0*, where *Δ_x = acc_x(Q2_K-imml) − acc_x(anchor)*.
  - Secondary: the same contrast for anchor → Q4_K_M and anchor → Q4_K_M-imml.
- **Why H1 does not use the anchor:** algebraically, *D = −[gap(Q2_K-imml) − gap(anchor)]*. A contrast between Q2_K-imml and the anchor would therefore be H2 restated. H1's primary contrast uses Q4_K_M-imml instead, so the two hypotheses test different contrasts.
- **Null results** are reported as "no detectable difference", never as "no effect".

**Motivation.** In server-scale models, Marchisio et al. (2024, arXiv:2407.03211, opened 2026-12-10) report that "a 1.7% average drop in Japanese across automatic tasks corresponds to a 16.0% drop reported by human evaluators". This study asks whether a similar gap appears for 1–4B models under llama.cpp quantization. It uses a rubric judge, not a human panel, so its results are not directly comparable with that study.

## 3. Judge rubric

**The rubric is the ethics rubric**, verbatim from `FYP Guide/ethics/03_Rating_Rubric_and_Debrief.md`:

1. **Correctness:** 0 = wrong · 1 = partly right / right answer, flawed reasoning · 2 = fully correct · ☐ Skip
2. **Clarity / fluency** (in the question's language): 0 = hard to understand or wrong language · 1 = understandable with errors · 2 = clear and fluent · ☐ Skip

Rubric notes:
- Judge the **final answer** and whether the **reasoning supports it**.
- A correct number reached by clearly wrong reasoning = 1, not 2.
- For non-English items, an answer written in the wrong language gets fluency 0.
- If unsure, choose Skip rather than guessing.

**Derived label:** *acceptable* = correctness 2 **and** fluency ≥ 1. A skip on either dimension makes *acceptable* missing.

**Decision rules a–h** (in the prompt below) apply the rubric to cases it does not spell out: outputs cut off at the token limit, no committed final answer, a number that is not committed, and the numeral script. They are fixed now and are identical for judge 1, judge 2 and the researcher. Rule f extends "wrong language = fluency 0" to English questions answered in another language. This is the same principle as the rubric note.

## 4. Judges and raters

### 4.1 Judge 1
- **Model:** Claude, model id **`claude-opus-5-5`**, run through the Claude Code session (Anthropic).
- **Coverage:** every sampled output (942).
- **Procedure:**
  - one fresh agent per batch file `results/analysis/rq4/batches/batch_NN.jsonl`;
  - the agent receives only the prompt (§4.4) and that one batch;
  - it writes `results/analysis/rq4/judge1/batch_NN.jsonl`, one line per oid, and records its model id in `judge_model`.
- **Settings:** sampling temperature and other decoding settings are those of the session and cannot be set or logged. They are recorded as "session default".

### 4.2 Judge 2
- **Model:** a **different** model from judge 1. Its exact model id is recorded in every output line (`judge_model`) and in §10 when judging starts. It is still to be chosen. `analyse.py` warns if both judges report the same id.
- **Coverage:** the stratified 25 % subset (236 outputs) in `results/analysis/rq4/batches2/b2_NN.jsonl`.
- **Procedure and prompt:** identical to judge 1. It writes to `results/analysis/rq4/judge2/`.
- **If judge 2 is another Claude model:** the two judges share a model family and may share biases. The judge-1 vs judge-2 κ is then an upper bound on how far the judgement is independent of the judge, and it is reported that way.

### 4.3 Researcher-scored subset
- **Rater and sheet:** the student scores 80 outputs personally (`results/analysis/rq4/researcher_sheet.csv`), following `results/analysis/rq4/RESEARCHER_INSTRUCTIONS.md`.
- **Rubric:** the same rubric and decision rules.
- **Status: PENDING.** No researcher score exists. The score columns are empty, and no AI tool may fill or suggest them.
- **Composition:**
  - 4 outputs per model × version (20 × 4 = 80);
  - in each model × version: one English and one non-English output that the scorer marked correct, and one of each that it marked wrong;
  - 40 English, 40 non-English; 39 auto-correct, 41 auto-wrong; 24 capped;
  - 73 of the 80 are also in the judge-2 subset (`results/analysis/rq4/MANIFEST.json`).
- **Languages the researcher cannot read:** correctness or fluency may be skipped (instructions §"Languages you cannot read"). Fluency 0 can still be given for clearly wrong-language or degenerate text.

### 4.4 Judge prompt (verbatim)

This is the exact content of `results/analysis/rq4/judge_prompt.txt` (SHA-256 recorded in `MANIFEST.json`, field `judge_prompt_sha256`). It is sent unchanged, followed by the path of one batch file.

```text
You are grading answers that an AI system wrote to school-level maths word problems. You will receive one batch file in JSON Lines format. Each line is one item with these fields:
- oid: an opaque identifier. Copy it exactly.
- question: the maths problem, in its original language.
- language: the ISO 639-1 code of the question's language (en, zh, ja, th, bn or sw).
- instruction: the instruction the AI system received together with the question.
- reference_answer: the correct final answer (a number).
- model_output: the AI system's answer. It may stop abruptly, because generation had a length limit.

You are told nothing else about where an answer came from, and you must not try to find out. Grade every item on its own, using only the text in that line. Do not open, read or search any file other than the batch file you were given.

RUBRIC (apply it exactly)
1. Correctness: 0 = wrong · 1 = partly right / right answer, flawed reasoning · 2 = fully correct · Skip
2. Clarity / fluency (in the question's language): 0 = hard to understand or wrong language · 1 = understandable with errors · 2 = clear and fluent · Skip

Rubric notes:
- Judge the final answer and whether the reasoning supports it.
- A correct number reached by clearly wrong reasoning = 1, not 2.
- For non-English items, an answer written in the wrong language gets fluency 0.
- If unsure, choose Skip rather than guessing.

DECISION RULES (fixed before grading; they apply the rubric to cases it does not spell out)
a. The committed final answer is the 'Final answer: N' line if there is one; otherwise it is the last answer that the output clearly states as its result. A number that only appears last in a calculation, or in an unfinished sentence, is not a committed final answer.
b. Correctness 2 needs a committed final answer equal to the reference answer and reasoning that supports it. Ignore units, currency signs, thousands separators, trailing zeros (18.00 = 18) and the numeral script (Bengali or Thai digits count as the same number).
c. Correctness 1 covers: (i) the committed final answer equals the reference answer but the reasoning contains a clear error; (ii) the output stops, or never commits to a final answer, but the reasoning written so far is correct and on track; (iii) the method is right and a single slip changes the final number.
d. Correctness 0 covers: a wrong committed final answer reached by a wrong method; no committed final answer with reasoning that is wrong, irrelevant or degenerate (for example endless repetition).
e. Give no credit for a number the output did not commit to, even if it equals the reference answer.
f. Fluency concerns the language of the reasoning text, not the maths. Numbers, equations and the fixed phrase 'Final answer: N' never count as wrong language. If the reasoning is written mainly in a language other than the question's language, fluency is 0 (this applies to English questions too). Heavy repetition or garbled text gets fluency 0 or 1, depending on how hard it is to understand.
g. Do not reward or penalise length or style as such. Formatting (Markdown, LaTeX, bullet points) does not change a score unless it makes the text hard to understand (fluency).
h. Use Skip only when you genuinely cannot decide, for example when you cannot read enough of the language to judge fluency. Do not skip an item because it is long.

OUTPUT FORMAT
For each input line, write exactly one JSON object on its own line, in the same order as the input, with these fields:
{"oid": "<copied>", "correctness": 0 or 1 or 2 or "skip", "fluency": 0 or 1 or 2 or "skip", "committed_final_answer": "<the number as written in the output, or null if there is none>", "cut_off": true or false, "wrong_language": true or false, "rationale": "<at most 30 words, in English>", "judge_model": "<your exact model id>"}
- cut_off is true if the output stops before it is finished (mid-sentence, mid-calculation, or before reaching a final answer).
- wrong_language is true if the reasoning is mainly not in the question's language (rule f).
Write nothing else: no header, no commentary, no code fences.
```

## 5. Sampling plan (`scripts/analysis/rq4/sample.py`, seed 20261210, deterministic)

**Which outputs are in scope:**
- **Answer type:** chain-of-thought maths outputs (GSM8K and MGSM), from the Mac accuracy runs in `results/quant/acc/`.
  - Multiple-choice outputs (MMLU, ARC-Challenge, HellaSwag) are **out of scope**. The runner constrains them with a GBNF grammar to a single option letter (`bench/request_body.py` applies `bench/prompts.py` `mc_grammar`; `configs/benchmarks.yaml`: max_tokens 8, temperature 0.0). There is no reasoning and no language to judge, and the letter is the whole answer. A rubric judge can add nothing to an exact letter match, so judging them would only re-score the automatic metric.
- **Versions** (4 per model):
  - the anchor: F16 for Llama 3.2 1B and Qwen3.5 2B; Q8_0 for Phi-4-mini; Q8_0 on the Mac CPU for Gemma 4 E2B and Qwen3.5 4B, as in `MASTER_ANALYSIS.md`;
  - Q4_K_M (stock), Q4_K_M-imml and Q2_K-imml.
- **Models:** all five.
- **Runs:** loaded through `scripts/analysis/final/common.py`, the verified W1 loader. Every used row was re-scored with `bench.score.score` and matched its stored `correct` and parsed answer (0 mismatches; `MANIFEST.json`, `source_checks`).
- **Item population:** the 210-item common maths subset (GSM8K 30 + MGSM 30 per language × 6).
- **Missing anchor cells:**
  - The Qwen3.5 4B anchor reached only 116/210 maths items: GSM8K 30, MGSM en 30, zh 30, ja 26; no th, bn or sw (`results/quant/acc/mac-qwen3.5-4b-Q8_0-cpu-math30.jsonl`).
  - Its th/bn/sw anchor cells are recorded as **missing**: 18 outputs, never substituted.
  - Its ja population is the 26 items that all four versions completed.

**Allocation per model:**
- 48 items = 12 GSM8K + 6 per MGSM language (en, zh, ja, th, bn, sw).
- The **same items** are used for all four versions of a model (paired).
- Items are drawn separately for each model.

**Stratification rule (inside each model × benchmark/language cell):**
1. **Classify every item** by its automatic-score pattern across the versions available in that cell: *all correct*, *all wrong* or *mixed*. Cross this with *any output capped at 512 tokens* (yes/no). This gives up to 6 sub-strata.
2. **Allocate the cell's 12 or 6 items:**
   - proportionally to sub-stratum size, by largest remainder;
   - with **at least one item from every non-empty sub-stratum**, which is always feasible because there are at most 6 sub-strata;
   - so every cell contains auto-correct and auto-wrong outputs and capped outputs, wherever the population has them.
3. **Select items within a sub-stratum** by rank of SHA-256("20261210|model|item_id").
4. **Design weight:** each item gets *w = N_h / n_h* (population size over sample size of its sub-stratum). Population estimates are weighted (Horvitz–Thompson ratio estimator). Weights range from 1 to 12. In 100 of the 146 non-empty sub-strata, a single item was drawn (`results/analysis/rq4/sampling_design.csv`).

**Result:**
- 240 items; 5 × 4 × 48 − 18 = **942 outputs** (`MANIFEST.json`).
- Among them, 404 are auto-correct and not capped; 35 are auto-correct and capped (30 of these 35 have no 'Final answer' marker, so the scorer credited them through the last-number fallback); 263 are auto-wrong and capped; 240 are auto-wrong and not capped.

**Judge-2 subset:**
- 25 % of the outputs, i.e. round(0.25 × 942) = **236**;
- stratified by model × version × auto-correct × capped, with largest-remainder allocation;
- within a stratum, ranked by SHA-256("20261210|j2|model|version|item_id").

## 6. Blinding

**What the judges and the researcher see per output:**
- `oid`, `question` (from `data/items/gsm8k.jsonl` and `data/items/mgsm.jsonl`, the frozen item files the runner used through `bench.items`), `reference_answer` (the item's `gold`), `language`, `instruction` and `model_output` (the stored `output_text`, unchanged).
- `instruction` is the exact instruction the runner sent (`bench/prompts.py`: `COT_INSTRUCTION` for GSM8K, `MGSM_INSTRUCTION` for MGSM). It is included because the fluency rule and the "Final answer: N" format depend on what the model was asked to do. It reveals only the benchmark (GSM8K or MGSM), never the model or version.

**What they never see:** the model, version, quantization, device, run, automatic score, parsed answer, capped flag, token count or design weight.

**Opaque ids and order:**
- oid = "o" + the first 12 hex characters of SHA-256(salt | model | version | item_id).
- The salt is random (Python `secrets`) and is stored **only** in `results/analysis/rq4/private/key.jsonl` (first line). The key file also holds the mapping and the automatic scores.
- Batch order is sorted by SHA-256(salt | tag | oid), so it is shuffled across models and versions and cannot be reproduced without the salt.
- Judge-1 batches: 24 files of 39–40 outputs. Judge-2 batches: 6 files of 39–40.

**Procedural blinding:**
- Judge agents are given only the prompt and one batch file, and are told not to open any other file.
- The orchestrator must not give a judge agent the key, `results/quant/`, `MANIFEST.json`, `sampling_design.csv` or the scripts.
- The key is opened only by `analyse.py`, after all judge files exist.

## 7. Analysis plan (`scripts/analysis/rq4/analyse.py`)

### 7.1 Definitions and conventions
- **Output-level variables:**
  - auto ∈ {0, 1} under each automatic rule;
  - judge correctness *c* ∈ {0, 1, 2, skip} and fluency *f* ∈ {0, 1, 2, skip};
  - *acceptable* = [c = 2 and f ≥ 1].
- **Skips:** a skip excludes the output from analyses that need the skipped label. Skips are counted and reported per model × version. Any model × version cell with more than 5 % skips is flagged.
- **Population estimates** (accuracies, gaps, Δ) use the design weights. Agreement statistics (κ) are unweighted and describe the sample.
- **Bootstrap:** 10,000 resamples, seed 20261210. Items (with all their versions) are resampled **within** each model × benchmark/language cell, so contrasts stay paired. Percentile 95 % CIs.
  - Resampling within the outer cells, rather than within sub-strata, is deliberate. Many sub-strata hold one sampled item and would contribute no variance.
- **Pooled estimates:** the unweighted mean over the five models. Confirmatory claims are made at the pooled level only. Per-model results (48 items each) are exploratory.
- **Qwen3.5 4B anchor contrasts** use only its GSM8K and MGSM en/zh/ja items.

### 7.2 Automatic score vs judge 1
- A confusion table: auto (lenient) × judge correctness 0/1/2/skip.
- **Cohen's κ** between auto-correct and judge correctness = 2 (primary), and between auto-correct and *acceptable* (secondary).
- Reported overall (bootstrap CI over outputs), per model, per version, and per model × version, with percentage agreement alongside, because κ depends on prevalence.

### 7.3 Judge 1 vs judge 2 (236 outputs)
- κ (unweighted and quadratic-weighted) for correctness 0/1/2 and fluency 0/1/2; unweighted κ for c = 2 and for *acceptable* (bootstrap CI); percentage agreement.
- **Sensitivity:** the gap (auto − acceptable) per version on this subset under judge 1 and under judge 2.
- If κ(acceptable) < 0.60, every judge-based conclusion is labelled judge-dependent. This threshold is pre-set here; it is not taken from a cited scale.

### 7.4 Researcher vs judge 1 and judge 2 (80 outputs; PENDING)
- The same statistics as §7.3, on the rows the researcher scored.
- Until the sheet is filled, these cells are reported as **PENDING**. They are never imputed or estimated.

### 7.5 Per-version accuracy: automatic vs judge
- For each model × version:
  - the weighted automatic accuracy under all three rules;
  - the weighted judge correctness-2 accuracy and the judge-accepted accuracy;
  - the gap (auto lenient − accepted), with a 95 % CI.

### 7.6 H1
- **Statistic:** gap(Q2_K-imml) − gap(Q4_K_M-imml) per model, and pooled (the mean of the models).
- **H1 is supported** if the pooled 95 % CI lies entirely above 0. If the CI includes 0: "no detectable difference".
- Per-model estimates are shown with CIs, as exploratory.
- **Descriptive:** gap across all four versions.

### 7.7 H2
- **Statistic:** per model, Δ_auto and Δ_judge (anchor → Q2_K-imml) with CIs, and D = Δ_judge − Δ_auto with a paired bootstrap CI.
- **Exact McNemar test** (anchor vs Q2_K-imml, unweighted, on the sampled items) under auto and under judge-acceptable, side by side, Holm-corrected over the five models.
- **H2 is supported** if the pooled D has a 95 % CI entirely below 0.
- **Secondary:** the same for anchor → Q4_K_M and anchor → Q4_K_M-imml.

### 7.8 How often the metric misses or exaggerates damage
- **Metric misses damage:** auto-correct (lenient) **and** judge not acceptable.
- **Metric exaggerates damage:** auto-wrong **and** judge correctness ≥ 1 (*broad*); also reported with judge correctness = 2 (*narrow*).
- Counts and weighted rates are reported per model × version.
- **Cause of a miss**, first matching rule in this order:
  1. *truncation / last-number fallback*: the output is capped and has no 'Final answer' marker;
  2. *wrong language*: the judge sets `wrong_language`;
  3. *format / last-number fallback*: the output is not capped but has no marker;
  4. *flawed reasoning*: c = 1 and not cut off;
  5. *unreadable / degenerate*: f = 0;
  6. *other*.
- **Cause of an exaggeration:**
  - *correct answer not parsed* (c = 2), split by capped / not capped;
  - *cut off while on track* (c = 1 and cut off);
  - *right number, flawed reasoning, not parsed*;
  - *partly right, wrong number*.
- All inputs are key fields (capped, final_marker) or judge fields (`wrong_language`, `cut_off`, `committed_final_answer`).

### 7.9 Which automatic protocol is deployment-valid
For each automatic rule (lenient, strict, capped = wrong), report:
- κ against judge-acceptable;
- the mean absolute and mean signed difference between Δ_judge and Δ_auto over the three anchor → variant contrasts of each model.

**Pre-set reading:**
- The rule with the highest κ and the smallest mean absolute Δ bias is recommended.
- If no rule's anchor → Q2_K-imml Δ agrees with the judge Δ (D's CI excludes 0 for every rule), the conclusion is that automatic scoring alone is not deployment-valid at 2-bit and a rubric check is needed.

### 7.10 Sanity check
- The weighted sample automatic accuracy per model × version is compared with the automatic accuracy on the full population, i.e. the same cells of the 210-item subset, from `results/quant/acc/`.
- Large differences are sampling error of a 48-item sample. They do not bias the gap, because the gap compares auto and judge on the same outputs. They are reported.

### 7.11 Judge consistency
- Exact-duplicate output texts should receive identical scores; inconsistencies are counted.
- The current sample contains no exact duplicates (checked 2026-12-10), so this check is expected to be empty.

## 8. Limitations (stated in advance)

- **The judge is an LLM, not a human panel.**
  - "Human-aligned" rests on the human rubric and on agreement with **one** researcher rater, who is not blind to the hypotheses and may recognise model styles.
  - The researcher may not read some MGSM languages (zh, ja, th, bn, sw), so researcher–judge agreement on those languages may cover mainly correctness and wrong-language detection; skips are counted.
- **Self-preference risk is low but not zero.**
  - LLM judges can show position, verbosity and self-enhancement biases (Zheng et al., 2023, "Judging LLM-as-a-Judge with MT-Bench and Chatbot Arena", arXiv:2306.05685, opened 2026-12-10).
  - Position bias does not apply: one output is scored at a time, not pairwise.
  - Self-enhancement risk is low because none of the judged outputs comes from an Anthropic model (Llama, Qwen, Gemma and Phi families). A preference for a style resembling the judge's own cannot be ruled out.
  - Rule g addresses verbosity.
- **Judge identity and reproducibility:**
  - Judge 1 is `claude-opus-5-5` through the Claude Code session; judge 2's id will be recorded.
  - Hosted models change and decoding settings are not controllable here, so the judgements **cannot be reproduced offline or bit-exactly**. The stored judge files are the record.
- **Blinding of the judges is procedural.** A tool-using agent that disobeyed its instructions could search the result files.
- **Sample size:** 48 items per model, with large design weights in some sub-strata (up to 12), so per-model CIs are wide. Confirmatory claims are pooled.
- **Scope:** maths chain-of-thought only. Multiple-choice capabilities (knowledge, commonsense) are not judged (§5), so RQ4 conclusions do not extend to them.
- **Population:** the outputs come from Mac runs, not phones. For the one file tested on all 810 items (Qwen3.5 2B Q4_K_M-imml), iPhone Metal gave the same score as Mac Metal on 810/810 items (802/810 identical texts), while the Android CPU flipped 48/210 maths items with no detectable difference in aggregate accuracy (`MASTER_ANALYSIS.md`, key finding 6). Judged quality of Android outputs may therefore differ item by item.
- **Truncation:** the 512-token cap truncates many maths outputs (`FYP Guide/14_MAX_TOKENS_DECISION.md`). The judge sees the truncated text as stored. This is intended: it is the condition that the automatic metric's last-number fallback scores.

## 9. Files

| File | Content | Shown to judges? |
|---|---|---|
| `results/analysis/rq4/batches/batch_01–24.jsonl` | judge-1 input, 942 outputs | yes (one per agent) |
| `results/analysis/rq4/batches2/b2_01–06.jsonl` | judge-2 input, 236 outputs | yes (one per agent) |
| `results/analysis/rq4/judge_prompt.txt` | the prompt in §4.4 | yes |
| `results/analysis/rq4/researcher_sheet.csv` | 80 blinded outputs, empty score columns | researcher only |
| `results/analysis/rq4/RESEARCHER_INSTRUCTIONS.md` | the researcher's instructions | researcher only |
| `results/analysis/rq4/private/key.jsonl` | salt, oid → model/version/item, automatic scores, weights | **no** |
| `results/analysis/rq4/sampling_design.csv` | N_h, n_h and weight per sub-stratum (no oids) | no |
| `results/analysis/rq4/MANIFEST.json` | counts, file hashes, source checks | no |
| `results/analysis/rq4/judge1/`, `judge2/` | judge outputs (to be written) | — |
| `results/analysis/rq4/out/` | analysis tables (written by `analyse.py`) | — |

## 10. Deviations log

| Date | Change | Reason |
|---|---|---|
| — | none before judging | — |
| 2026-12-10 (after judging) | **Record kept of the frozen text.** Only this §10 table was edited after judging. The text as frozen before judging is kept unchanged in `results/analysis/rq4/RQ4_PROTOCOL_frozen_2026-12-10.md`; its SHA-256 equals the one in `RQ4_PROTOCOL.sha256` (8dbca295…0083). | The protocol asks for changes to be logged here, never made silently. |
| 2026-12-10 | **Judge 2 = `claude-sonnet-5-5`** (the workflow's 'sonnet' alias), as recorded by the orchestrator. The judge-2 output lines carry no `judge_model` field, so the id is not self-reported; `analyse.py --judge2-model claude-sonnet-5-5` supplies it. Judge 1 and judge 2 are both Claude models, so their agreement probably overstates the agreement an independent judge or a human would reach; it does not show that the result is independent of the judge. (The frozen §4.2 calls this κ an 'upper bound' on independence; that wording is imprecise, because κ is not a measure of independence and no formal bound is established. It is read as stated in this row.) | §4.2 requires the id to be recorded here. |
| 2026-12-10 | **Output fields.** The judge agents' task named a second field list (`final_answer_extracted`, `reached_final_answer`, `reasoning_flaw`, `loop_or_degenerate`, rationale ≤ 40 words) besides the §4.4 format. Judge 1 wrote both field sets on all 942 lines (`judge_model` = `claude-opus-5-5`); judge 2 wrote only the second set (no `committed_final_answer`, `cut_off`, `judge_model`). The judge files alone do not show whether `judge_prompt.txt` reached the agents verbatim; several agent reports cite rule b and §4.4, so the rules were available to them. Effect: none on the pre-registered statistics. Judge-2 analyses use only correctness and fluency; the §7.8 causes use judge-1 fields, which are present. | Orchestrator task text differed from §4.4. |
| 2026-12-10 | **Reference-answer defects found in 4 items** (gsm8k-403; MGSM zh-63, ja-66 and th-88, where the translation changes the problem). Both judges flagged them and applied rule b inconsistently (correctness 2, 1, 0 or skip for the same situation). The pre-registered analysis uses the judge labels as given. An **exploratory** sensitivity analysis drops the 35 sampled outputs of these items (`analyse.py`, `DEFECTIVE_REF_ITEMS`). | Found while validating the judge files; not foreseen in the protocol. |
| 2026-12-10 | **Completing `analyse.py`.** The changes are listed in the script's docstring. All bootstraps use 10,000 resamples (the skeleton used 2,000 for the κ CIs). Two things the skeleton lacked were added: the §7.1 skip table and the §7.8 weighted rates. The 'broad' exaggeration count now includes correctness 2, as §7.8 defines it. Pooled D is also computed for the secondary contrasts, and a pooled D CI is computed per automatic rule (§7.9). In §7.10 the population is the items that every version completed. Everything beyond §7 is labelled EXPLORATORY in file names and in `RQ4_ANALYSIS.md`. | The skeleton was untested on real judgements; these changes do not change any pre-registered statistic or decision rule. |
| 2026-12-10 (W2 fix pass) | **The pre-judging `analyse.py` skeleton was not hashed.** Only the protocol and the judge prompt were hashed before judging (`MANIFEST.json`, written 17:34; first judge-1 file 17:36). The claim that completing the code changed no pre-registered statistic therefore cannot be checked against the original skeleton. The estimators are defined in §7 precisely enough to be re-implemented: the W2 statistics verifier (an AI agent, not a human) reports that it reproduced them independently from §7 and that all results matched. | Transparency; found by the W2 verification. |
| 2026-12-10 (W2 fix pass) | **Judge 1 overrode rule b on 9 defective-reference outputs.** On gsm8k-403 (×5), mgsm-ja-66 (×2), mgsm-zh-63 and mgsm-th-88 judge 1 gave correctness 2 to a committed answer that differs from the reference, scoring against the answer that is correct for the question as worded. These 9 are 9 of the 13 'narrow' exaggerations; without the defective items the narrow count is 4. The pre-registered analysis keeps the labels as given; the existing exploratory rerun without these items leaves H1 and H2 unchanged. Labels were not edited. | Found by the W2 verification; reported in `RQ4_ANALYSIS.md` §1, §7. |
| 2026-12-10 (W2 fix pass) | **EXPLORATORY rule-a sensitivity added.** Judge 1 applied rule a inconsistently to outputs without a 'Final answer: <number>' line. `analyse.py` (`rule_a_sensitivity`) re-estimates H1/H2 under a uniform lenient and a uniform strict reading (18 outputs changed in each). No verdict changes (`RQ4_ANALYSIS.md` §6). No judgement in `judge1/` or `judge2/` was edited. | Found by the W2 re-judging verification. |
| 2026-12-10 (W2 fix pass) | **Researcher-sheet slot rule (§4.3) not fully met in one cell.** In the Llama 3.2 1B Q2_K-imml sample there is no auto-correct non-English output (0 of 30), so the fallback in `sample.py` picked a second auto-wrong non-English output from the same cell. This is why the sheet has 39 auto-correct and 41 auto-wrong outputs instead of 40/40. | Explains §4.3; not foreseen in the protocol. |
| 2026-12-10 (W2 fix pass, before any researcher score) | **Blinding of the researcher sheet.** A first draft of `RQ4_ANALYSIS.md` §11 quoted 2 of the 80 sheet outputs with model, version, automatic score, judge-1 scores and an excerpt. They were replaced in §11 by the next-ranked outputs with `in_researcher` = 0; the 2 oids are recorded only in `private/W2_handcheck_replaced_oids.txt`. Decided now, before scoring: the researcher-vs-judge statistics (§7.4) use all scored rows as planned, and are repeated without these 2 outputs (`analyse.py`, files `agreement_researcher_vs_judge{1,2}_SENSITIVITY_excl_2_exposed.csv`). `RESEARCHER_INSTRUCTIONS.md` now also lists `RQ4_ANALYSIS.md`, `out/RQ4_RESULTS_DRAFT.md`, the `fig_rq4_*` figures, this §10, the examiner review and AI agent reports as not to be opened before scoring. The RQ4 results (H1, H2, the language finding) were reported to the student on 2026-12-10 by the workflow, before any scoring, so the researcher is not blind to the results as well as to the hypotheses; the student records in the sheet whether they read them. | Found by the W2 statistics verification. |
| 2026-12-10 (W2 second fix pass, before any researcher score) | **Researcher sheet: reference wording, skip rule and a defective-reference sensitivity.** (1) `RESEARCHER_INSTRUCTIONS.md` called the `reference` column "the correct final answer"; it now reads "the benchmark's reference answer". The rater is not told which items are affected. (2) 3 of the 80 sheet outputs are on gsm8k-403, a defective-reference item on which judge 1 overrode rule b, so a rater applying rule b literally may disagree with judge 1 for a reason unrelated to alignment. Decided now: researcher-vs-judge agreement (§7.4) uses all scored rows as planned and is repeated without the `DEFECTIVE_REF_ITEMS` rows, labelled SENSITIVITY (`agreement_researcher_vs_judge{1,2}_SENSITIVITY_excl_defective_refs.csv`). (3) Skip rule in `analyse.py` (`load_researcher`): `skip` = yes marks a score cell left empty on purpose; a row with `skip` = yes and both score cells filled is warned about and both scores are treated as skipped; any other non-empty `skip` value is warned about and read as yes; an empty score cell without `skip` is warned about and treated as not scored. No judgement was edited and no existing statistic changes. | Found by the W2 statistics verification (an AI agent, not a human). |
| 2026-12-10 (W2 third fix pass, before any researcher score) | **Stricter researcher-sheet input checks; supersedes part (3) of the previous row.** `analyse.py` (`load_researcher`) no longer reads a non-empty `skip` value other than yes as yes, because a row scored with `skip` = 'no' would have lost both scores with only a warning. Any `skip` value other than empty or yes now stops the analysis with an error naming the row, and so does a score that is not 0, 1 or 2 (e.g. '2.0'). The rest of the skip rule is unchanged. `RESEARCHER_INSTRUCTIONS.md` now says to leave `skip` empty for scored rows and never write 'no'. The sheet had 0 of 80 rows with any score or skip value when this was changed. The reporting phrase for researcher scores now also states that the researcher was aware of the RQ4 judge results before scoring. No judgement was edited and no existing statistic changes. | Found by the W2 statistics verification (an AI agent, not a human). |
| 2026-12-14 (after the researcher scores existed) | **Researcher scores obtained; correctness only.** The student (the researcher) scored all 80 sheet outputs personally in Apple Numbers on 2026-12-14; the export is `researcher_scores_from_numbers_2026-12-14.csv` (same oids and order; question, reference and language identical; 5 outputs differ from the sheet only by a trailing whitespace/newline stripped by the Numbers export, and the original sheet's outputs are authoritative). Correctness used only levels 0 and 2 (42 × 0, 38 × 2, no 1, no skip). **Fluency is excluded from every analysis by the researcher's decision (2026-12-14)**, because it was evidently not rated independently of correctness: all 42 rows with correctness 0 also have fluency 0, including 21 English outputs, i.e. fluency mirrored correctness. Only correctness is used. The sheet (`researcher_sheet.csv`; empty copy `researcher_sheet.unscored.csv`) therefore holds correctness, an empty fluency cell and `skip` = yes on every row, with the comment 'fluency excluded: not rated independently of correctness (researcher decision 2026-12-14); scored in Apple Numbers'. Consequences: the §7.4 fluency and *acceptable* statistics, and the pre-set κ(acceptable) rule applied to the researcher, are not available; with no 1s, the 0/1/2 correctness statistics reduce to a binary comparison (correctness 2 vs not). The researcher was aware of the RQ4 judge results (H1/H2 numbers, the wrong-language finding) before scoring and was not blind to the hypotheses. Reporting phrase: "scored by the researcher (one rater, not blind to the study hypotheses, and aware of the RQ4 judge results before scoring); correctness only". | Researcher decision; fluency scores not independent of correctness. |
| 2026-12-14 (after the researcher scores existed) | **`analyse.py`: no change to `load_researcher`; one EXPLORATORY addition.** A row with correctness filled, fluency empty and `skip` = yes already keeps correctness and reads fluency as missing under the existing skip rule, so `load_researcher` and every other rule are unchanged. Added after the scores existed, and therefore EXPLORATORY (not pre-registered): `researcher_vs_auto()` compares the automatic score (lenient `auto_correct`) with researcher correctness = 2 (agreement, unweighted κ with a 10,000-resample bootstrap CI, confusion table; repeated without the 2 exposed oids and without the defective-reference rows), and tabulates unweighted per-version shares (researcher c = 2, auto, judge-1 c = 2, judge-2 c = 2) on the 80 outputs (`out/EXPLORATORY_researcher_vs_auto.csv`, `out/EXPLORATORY_researcher_vs_auto_confusion.csv`, `out/EXPLORATORY_researcher_subset_accuracy_by_version.csv`). No judgement was edited and no pre-registered statistic or decision rule changes. | Asked for after scoring; §7.4 pre-registers only researcher-vs-judge statistics. |
