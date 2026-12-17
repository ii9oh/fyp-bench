# fyp-bench

**Capability-Resolved Benchmarking of Deployment-Grade Quantization for Small Language Models on Smartphones**
Master of Science in Artificial Intelligence dissertation, Asia Pacific University of Technology & Innovation (APU), 2026.
Author: Alamodi Sohaib Mohammed Hasan (TP140148). Supervisor: Dr. Vazeerudeen Abdul Hameed.

This repository is the benchmark harness, the analysis code and the full result set of the study. Five open
small language models (Llama 3.2 1B, Qwen3.5 2B, Gemma 4 E2B, Phi-4-mini, Qwen3.5 4B) were converted to GGUF and
quantized with llama.cpp (commit `5e03bdd`) along a ladder of deployment-grade formats (Q8_0, stock Q4_K_M, and
importance-matrix Q4_K_M / Q3_K_M / Q2_K). They were then run with the same frozen item sets, prompts and scorer
on a MacBook Air M1, an iPhone 16 Pro and an Android phone (OUKITEL C51). Accuracy is resolved per capability
(knowledge, commonsense, maths, multilingual maths) instead of a single average, and is reported alongside
speed, memory, thermal state and energy. The on-device runs use the companion Flutter app
**FYP Bench** ([`ii9oh/fyp-bench-app`](https://github.com/ii9oh/fyp-bench-app)), which runs
llama.cpp's server code in-process on the phone.

Thesis: submitted to Asia Pacific University (APU) in December 2026; a link will be added when it is online.

## Research questions

- **RQ1.** What are the accuracy, latency, memory, and energy characteristics of open small language models
  (1–7B) when compressed with deployment-grade quantization methods and run on real mobile hardware?
- **RQ2.** How does quantization-induced degradation differ across task categories — general knowledge,
  mathematical reasoning, multilingual understanding, and commonsense reasoning — when models run on-device?
- **RQ3.** Which capabilities degrade first, at which bit-widths and under which methods, and how does this
  ordering differ across quantization methods and between Android and iPhone?
- **RQ4.** To what extent do automatic metrics underestimate degradation relative to a robust, human-aligned
  evaluation, and what evaluation protocol yields deployment-valid conclusions?

## Key results

Quoted from `results/analysis/MASTER_ANALYSIS.md`, section 1 (data freeze 2026-12-08). The full findings,
with their caveats, tests and source files, are in that file.

- "Two separate results at 4 bits. (a) Q4_K_M-imml vs anchor (F16 or Q8_0): 0 of 20 model × capability tests
  are Holm-significant. (b) Stock Q4_K_M vs anchor: 5 Holm-significant losses, in 3 of 5 models. Tested directly
  per capability (Holm over 4 capabilities), stock vs imatrix differs detectably only for Qwen3.5 2B maths
  (overall, uncorrected p < 0.05: 4 of 5 models, all gains; key finding 13)" (key finding 1)
- "Most of the measured damage appears at Q2_K-imml: 10 of 20 tests are Holm-significant losses, against 6 at
  Q3_K_M-imml and 0 at Q4_K_M-imml" (key finding 3)
- "For one file, iPhone Metal and Mac Metal gave the same score on all 810 items; between Mac Metal and the
  Android CPU about a fifth of maths items flip, while aggregate accuracy shows no detectable difference (61.0
  vs 62.0 %, Δ +1.0 [-0.9, +2.9] points, p 0.37)" (key finding 6)
- "The iPhone 16 Pro decodes 3.8–5.4× faster than the OUKITEL C51 on the same Q4_K_M-imml file" (key finding 9)
- "At Q4_K_M-imml on the OUKITEL, one item costs 165–582 J, and energy follows time" (key finding 11)

RQ4 (automatic score vs two LLM judges, plus a researcher-scored subset) is reported in
`results/analysis/rq4/RQ4_ANALYSIS.md`. The researcher-scored subset was scored on 2026-12-14, after judging and
after the first full thesis draft: the researcher scored 80 outputs of the judge-1 sample (correctness only) in
Apple Numbers. The original Numbers file is not published; the published chain starts at its CSV export:
`results/analysis/rq4/researcher_scores_from_numbers_2026-12-14.csv` (export) → `researcher_sheet.csv` (read by
`analyse.py`; correctness imported unchanged; fluency removed (skip=yes, comment) by the researcher's decision to
exclude fluency (RQ4_ANALYSIS.md §8); the output text is kept as issued, which differs from the export only by one
trailing space or newline the export dropped on 5 rows); `researcher_sheet.unscored.csv` is the empty sheet as
issued. The researcher-vs-judge and
researcher-vs-automatic results are in `results/analysis/rq4/out/agreement_researcher_*.csv` and
`results/analysis/rq4/out/EXPLORATORY_researcher_vs_auto*.csv` (RQ4_ANALYSIS.md §8). They are reported as "scored by
the researcher (one rater, not blind to the study hypotheses, and aware of the RQ4 judge results before scoring);
correctness only"; this is not a human panel. Thesis drafts dated before 2026-12-14 say this check was not carried
out; the files above supersede them.

## Repository layout

```
bench/                    harness package (Python, stdlib + datasets/requests/pyyaml)
  items.py                builds the frozen item sets -> data/items/*.jsonl + manifest.json (sha256 per file)
  prompts.py              one prompt template per benchmark (+ GBNF grammar for multiple choice)
  score.py                answer extraction + scoring (handles Bengali/Thai digits)
  request_body.py         the /v1/chat/completions body per item (shared by runner + export; pins date_string)
  runner.py               runs items against a llama-server endpoint, writes scored JSONL
  export_requests.py      writes requests/<name>.jsonl for the on-device FYP Bench app
  receive.py              stdlib HTTP receiver for app uploads -> results/app_inbox/
  ingest_app.py           scores app result files -> results/raw/<run_id>.jsonl
  parity.py, flips.py     item-by-item comparison of two result sets; flip-rate floors
  android_monitor.py      adb sampler: memory, battery current/voltage/temp -> energy per item
  summarize.py            accuracy (Wilson 95% CI) + latency/speed/energy per benchmark
configs/benchmarks.yaml   seed, items per benchmark, MGSM languages, generation limits
data/items/               frozen item sets (200 MMLU, 200 ARC-C, 200 HellaSwag, 150 GSM8K, 50 x 6 MGSM)
data/quant/               calibration and held-out KLD texts (built by scripts/quant/build_texts.py)
models/MODELS.md          model registry: HF repo @ revision, conversion, sha256 (weights are NOT included)
models/*/SHA256SUMS, models/recipes/RECIPES.tsv, models/hf/*.revision
models/**/*imatrix*.gguf  importance matrices used for the -imml/-imen/-imkn files (small, tracked)
requests/, plans/         request files and plan.json files pushed to the app
scripts/                  llama.cpp build, Android/iOS deploy, app push/pull, Mac server
scripts/quant/            calibration texts, ladder/recipe quantization, KLD, Mac accuracy runs
scripts/analysis/         ledger, final analysis (RQ1–RQ3, extras), RQ4 sampling/analysis, figures
scripts/release_audit.py  pre-publication audit (sizes, secrets, personal data, blobs)
ios/FYPBench/             early iOS harness app (XcodeGen project.yml; superseded by the Flutter app)
tests/                    pytest suite for bench/
docs/                     quantization recipes, review notes, app research notes
results/raw/              one scored JSONL per run (runner and app)
results/app_inbox/        unscored app uploads: <run>.jsonl, .meta.json, .samples.jsonl (thermal/energy)
results/quant/            Mac accuracy runs (acc/), llama.cpp logs, kld.csv
results/speed/            llama-bench sweeps and memory measurements
results/analysis/         MASTER_ANALYSIS.md, master_final/ tables, rq4/ (protocol, judges, scores, key)
results/figures/          figures (PNG + PDF)
```

Not in the repository: llama.cpp itself (fetched separately into `vendor/llama.cpp` at `5e03bdd`, step 2; it is
neither vendored nor a submodule), model weights (`*.gguf` except imatrix files, `*.safetensors`, including the F16
masters `models/gguf/<Base>-F16.gguf` that some analysis scripts read, see step 4), llama.cpp build directories,
the author's planning folder (`../FYP Guide/`, read by `build_ledger.py` and `rq3.py`), and `results/quant/base/*.kld` (F16 logit dumps for KL divergence, 242–725 MB each, 2.2 GB in
total; above GitHub's 100 MB file limit). The KLD bases are regenerated by `scripts/quant/kld.sh` from the F16
masters; `results/quant/kld.csv` holds the KLD numbers used in the analysis.

`results/analysis/rq4/private/key.jsonl` is the un-blinding key of the RQ4 judge sample. It was kept private
while the judges and the researcher scored the blinded batches. Judging and scoring are finished, so it is
published here on purpose: `scripts/analysis/rq4/analyse.py` needs it to reproduce the RQ4 results.

## How to reproduce

All commands run from the repository root. Paths with spaces must be quoted.

### 1. Environment

```bash
python3.12 -m venv ~/myenv
~/myenv/bin/pip install -r requirements.txt cmake ninja
# analysis extras (versions used for the thesis):
~/myenv/bin/pip install numpy==1.26.4 scipy==1.17.1 matplotlib==3.10.8 statsmodels==0.14.6 \
    pyarrow==24.0.0 python-docx==1.2.0
~/myenv/bin/python -m pytest -q
```

`requirements.txt` lists only the harness dependencies (datasets, requests, pyyaml, pytest); the tests in `tests/`
need nothing else. The GGUF header reader (`gguf`) used by `scripts/analysis/final/` is imported from
`vendor/llama.cpp/gguf-py`, so the analysis needs step 2 first.

### 2. llama.cpp at 5e03bdd

llama.cpp is not included in this repository (no submodule; `/vendor/` is git-ignored). Fetch it at the pinned
commit:

```bash
git clone https://github.com/ggml-org/llama.cpp vendor/llama.cpp
git -C vendor/llama.cpp checkout 5e03bdd8700948b9c41c54dd1b00f28a2aebc03f
git -C vendor/llama.cpp rev-parse --short HEAD      # must print 5e03bdd
scripts/build_llamacpp.sh                           # Mac (Metal) + Android (NDK) builds of the checked-out commit
```

Clone first: if `vendor/llama.cpp` is missing, `scripts/build_llamacpp.sh` clones llama.cpp master, and it only
checks out a specific commit when one is passed (`scripts/build_llamacpp.sh 5e03bdd8700948b9c41c54dd1b00f28a2aebc03f`).
The builds are only needed for new runs (step 5); the analysis needs only the `gguf-py` source.

### 3. Models

Weights are not redistributed. For each row of `models/MODELS.md`, download the HF repo at the pinned revision
(`models/hf/<model>.revision`), convert it to an F16 GGUF and quantize it as described there
(`scripts/make_model.sh`, `scripts/quant/prep_ladder.sh`, `scripts/quant/recipe.sh`; the imatrix files are in
`models/ladder/` and `models/recipes/`). Check every file against `models/MODELS.md` and
`models/ladder/SHA256SUMS`:

```bash
(cd models/ladder && shasum -a 256 -c SHA256SUMS)
```

Llama 3.2 1B comes from the ungated mirror `unsloth/Llama-3.2-1B-Instruct` (a mirror of `meta-llama/Llama-3.2-1B-Instruct`
under the same Llama 3.2 Community License); the pinned revision in `models/hf/Llama-3.2-1B-Instruct.revision`
exists only in that mirror, so no Hugging Face login is needed. The last line of `models/MODELS.md` is an older plan
note that still names meta-llama; use the mirror.

### 4. Analysis (no model runs; some scripts need files that are not published)

The outputs of every analysis script are already in `results/` (`results/analysis/MASTER_ANALYSIS.md`,
`results/analysis/master_final/`, `results/analysis/rq4/out/`, `results/figures/`), so they can be read without
re-running anything. Re-running them never runs a model, but not all of them work from a fresh clone.

Works from this repository alone (after step 1, and step 2 for `gguf-py`):

```bash
~/myenv/bin/python -m pytest -q                                                       # harness tests
~/myenv/bin/python3 scripts/analysis/final/calib_checks.py
~/myenv/bin/python3 scripts/analysis/final/guidance.py
~/myenv/bin/python3 scripts/analysis/rq4/analyse.py --judge2-model claude-sonnet-5-5  # RQ4 -> results/analysis/rq4/out/
~/myenv/bin/python3 scripts/analysis/rq4/fig_rq4.py
```

(`--judge2-model` only labels the stored judge-2 scores; `analyse.py` calls no API.)

Needs unpublished inputs:

```bash
bash scripts/analysis/final/run_all.sh          # RQ1–RQ3 + extras -> results/analysis/MASTER_ANALYSIS.md,
                                                #   results/analysis/master_final/, results/figures/final/
~/myenv/bin/python3 scripts/analysis/build_ledger.py --out /tmp/ledger.md         # experiment ledger
~/myenv/bin/python3 scripts/analysis/build_ledger.py --hash --out /tmp/ledger.md  # + re-hash every GGUF
```

- `run_all.sh` (its `test_common.py`, `inventory.py`, `rq1.py`, `rq2.py`, `rq3.py` and `extras.py` steps) reads
  parameter counts from the headers of the five F16 masters, `models/gguf/<Base>-F16.gguf`. These are model
  weights and are not published; rebuild them from the pinned HF revisions (step 3). Without them the scripts stop
  with `FileNotFoundError: no F16 master for <model>`.
- `rq3.py` (and so `run_all.sh`) also reads `../FYP Guide/04_EXPERIMENT_GUIDE.md` §8, the planning rule R0 written
  before the ladder data. `build_ledger.py` reads `../FYP Guide/01_PROJECT_STATUS.md` and other planning files,
  even when `--out` is given (without `--out` it writes into that folder). The planning folder sits next to this
  repository on the author's machine and is not published, so these two scripts cannot be re-run from a clone.
- `build_ledger.py --hash` also needs every GGUF under `models/`.

`run_all.sh` uses `$PY` (default `~/myenv/bin/python3`). RQ4 was internally pre-registered (frozen before judging; not
publicly registered): the frozen text is `results/analysis/rq4/RQ4_PROTOCOL_frozen_2026-12-10.md`, whose SHA-256 is
in `RQ4_PROTOCOL.sha256` (check with `shasum -a 256 RQ4_PROTOCOL_frozen_2026-12-10.md`; the `.sha256` file names
`RQ4_PROTOCOL.md`, so `shasum -c` reports a mismatch). `RQ4_PROTOCOL.md` is the same text plus the deviations
log (§10) added after judging; `scripts/analysis/rq4/sample.py` (seed 20261210) made the sample, batches
and key and does not need to be re-run.

### 5. New runs (optional; needs the models and devices)

Mac sanity check:

```bash
scripts/mac_server.sh models/spike/Llama-3.2-1B-Instruct-Q4_K_M.gguf     # terminal 1
python -m bench.runner --platform mac --device "MacBook Air M1 8GB" --runtime llama.cpp \
  --model llama-3.2-1b-instruct --method gguf --variant Q4_K_M --bits 4 \
  --quant-file models/spike/Llama-3.2-1B-Instruct-Q4_K_M.gguf --limit 5   # terminal 2
```

On-device runs with the FYP Bench app (unplugged):

```bash
python -m bench.export_requests --out requests/full.jsonl                         # prints count + sha256
export FYP_BENCH_TOKEN=$(python -c 'import secrets; print(secrets.token_urlsafe(16))')
python scripts/make_plan.py --plan-id <id> --requests full.jsonl \
  --job qwen3.5-2b Q4_K_M 4 models/gguf/Qwen3.5-2B-Q4_K_M.gguf 'kwargs={"enable_thinking": false}'
scripts/app_push.sh android plans/<id>.json models/gguf/Qwen3.5-2B-Q4_K_M.gguf      # or: ios
python -m bench.receive --port 8765 --out results/app_inbox/                      # "Upload all" in the app
python -m bench.ingest_app results/app_inbox/<run_id>.jsonl                       # -> results/raw/
python -m bench.summarize results/raw/<run_id>.jsonl
```

Protocol: nothing may sleep during a run (`caffeinate`, `svc power stayon true`, the app keeps the screen on);
airplane mode except Wi-Fi when needed; battery 50–90 %; cool-down between variants. Llama-3.x templates print
the date, so every request pins `chat_template_kwargs.date_string = "26 Jul 2024"`. Qwen3.5 runs with
`{"enable_thinking": false}`. Never edit `data/items/` (check `data/items/manifest.json`).

The `receiver_token` values in `plans/*.json` are one-off per-session tokens for the LAN receiver
(`bench/receive.py`); they only authorised uploads while that receiver ran and are kept as part of the record.

## Benchmark data and licences

`data/items/`, `data/quant/`, `requests/` and many files under `results/` contain text from these benchmarks.
That text stays under the original dataset licence; the MIT licence of this repository does not apply to it.

| Benchmark | Source used | Licence | Citation |
|---|---|---|---|
| MMLU | `cais/mmlu` (HF) | MIT (HF dataset card) | Hendrycks et al., "Measuring Massive Multitask Language Understanding", ICLR 2021 |
| ARC-Challenge | `allenai/ai2_arc` (HF) | CC BY-SA 4.0 (HF dataset card) | Clark et al., "Think you have Solved Question Answering? Try ARC, the AI2 Reasoning Challenge", arXiv:1803.05457, 2018 |
| HellaSwag | `Rowan/hellaswag` (HF) | MIT (HF dataset card, https://github.com/rowanz/hellaswag/blob/master/LICENSE) | Zellers et al., "HellaSwag: Can a Machine Really Finish Your Sentence?", ACL 2019 |
| GSM8K | `openai/gsm8k` (HF) | MIT (HF dataset card) | Cobbe et al., "Training Verifiers to Solve Math Word Problems", arXiv:2110.14168, 2021 |
| MGSM | `google-research/url-nlp` (`mgsm/mgsm_<lang>.tsv`) | see the original dataset licence | Shi et al., "Language Models are Multilingual Chain-of-Thought Reasoners", ICLR 2023 |

ARC-derived content (ARC-Challenge items and the ARC train/validation text in `data/quant/`) is CC BY-SA 4.0:
reuse requires attribution and the same licence. `data/quant/translations.jsonl` holds machine translations of
GSM8K training problems (made with `scripts/quant/translate.py`); they keep the GSM8K licence.

## Models and licences

Model weights are **not** redistributed; only their names, pinned revisions, conversion steps and SHA-256
checksums are. Model outputs in `results/` were produced under each model's licence. The licences below are as given
in thesis Table 3.4 and Table G.2 (model cards opened 2026-12-12); the model card at the pinned revision is
authoritative.

| Model | HF repo (revision in `models/hf/`) | Licence |
|---|---|---|
| Llama 3.2 1B Instruct | `unsloth/Llama-3.2-1B-Instruct` (ungated mirror of `meta-llama/Llama-3.2-1B-Instruct`) | Llama 3.2 Community License |
| Qwen3.5 2B, Qwen3.5 4B | `Qwen/Qwen3.5-2B`, `Qwen/Qwen3.5-4B` | Apache-2.0 |
| Gemma 4 E2B it | `google/gemma-4-E2B-it` | Apache-2.0 |
| Phi-4-mini-instruct | `microsoft/Phi-4-mini-instruct` | MIT |

The importance-matrix files under `models/` are activation statistics computed from these models on the
calibration texts in `data/quant/`; they contain no weights.

## Licence

The code and documentation written for this project are released under the MIT licence (see `LICENSE`),
Copyright (c) 2026 Alamodi Sohaib Mohammed Hasan. Third-party code keeps its own licence: llama.cpp (MIT,
Copyright the ggml authors) is not included in this repository; it is fetched separately into `vendor/llama.cpp`
(step 2) and is not covered by this repository's licence. Benchmark text and model outputs are covered by the licences listed above.

## Citation

If you use this code or data, please cite the dissertation (see also `CITATION.cff`):

```bibtex
@mastersthesis{alamodi2026capability,
  author = {Alamodi Sohaib Mohammed Hasan},
  title  = {Capability-Resolved Benchmarking of Deployment-Grade Quantization for Small Language Models on Smartphones},
  school = {Asia Pacific University of Technology \& Innovation},
  type   = {Master of Science in Artificial Intelligence dissertation},
  year   = {2026},
  url    = {https://github.com/ii9oh/fyp-bench}
}
```
