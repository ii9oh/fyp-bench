# Release checklist: fyp-bench (public GitHub)

Prepared 2026-12-14; revised the same day (llama.cpp is fetched separately, not a submodule; README step 4
states which analysis scripts need unpublished files; RQ4 researcher scores added). Run every command from the repository root:

```bash
cd "/Users/sohaib/Desktop/APU/Semester 2/RMCE/final assignment/fyp-bench"
```

Repository names (as stated in the thesis): `ii9oh/fyp-bench` (this harness) and `ii9oh/fyp-bench-app` (the
Flutter app in `~/Developer/fyp_bench`, its own repository; see its `docs/RELEASE_CHECKLIST.md`). The GitHub
user `ii9oh` is already filled in README.md and CITATION.cff.

## 0. Decisions (already made in the prepared files; change them if you disagree)

| Item | Decision | Why |
|---|---|---|
| `results/` | Tracked (929 files, 118 MB of the 152.7 MB) | It is the evidence. The thesis numbers are computed from it, plus parameter counts read from the F16 master GGUF headers (not published; README step 4). |
| `results/app_inbox/` | Tracked (129 files, 43 MB; was ignored before) | MASTER_ANALYSIS cites `*.meta.json` / `*.samples.jsonl` for thermal, energy and engine info. |
| `results/quant/base/*.kld` | Ignored (7 files, 242–725 MB each, 2.2 GB) | Above GitHub's 100 MB hard limit; regenerable with `scripts/quant/kld.sh`; `results/quant/kld.csv` holds the numbers. |
| `results/analysis/rq4/private/key.jsonl` | Tracked (0.7 MB) | Un-blinds the RQ4 sample; judging and scoring are finished, and `analyse.py` needs it. Stated in README. |
| Model weights (`*.gguf`, `*.safetensors`) | Ignored | Licences; 67 GB. Registry, revisions and sha256 are tracked. |
| imatrix files (7 files, 2.5–6.9 MB, 30 MB total) | Tracked | Below 10 MB each; needed to rebuild the imatrix GGUFs exactly; activation statistics, not weights. |
| `plans/*.json` `receiver_token` values (17) | Tracked | Per-session LAN upload tokens for `bench/receive.py`; useless once the receiver stopped. The audit lists them as WARN. |
| Apple team ID `LH6KSW2982` (`ios/FYPBench/project.yml`, `docs/app-research/06-flutter-native.md`) | Tracked | Team IDs are not secret (they are embedded in every signed app). Replace with a placeholder if you prefer. |
| Home paths (`/Users/sohaib/...`, 654 occurrences in 20 files, mostly logs) | Tracked | Harmless; they show where the runs were made. |
| `vendor/llama.cpp` | Not published; README step 2 clones it at 5e03bdd. Submodule conversion is optional (step 1) | The local clone is broken (`fatal: bad object HEAD`) and repairing it needs the network. |
| F16 masters `models/gguf/*-F16.gguf` and `../FYP Guide/` | Not published | Weights / private planning folder. README step 4 says `run_all.sh` and `build_ledger.py` need them; the RQ4 scripts, `calib_checks.py`, `guidance.py` and pytest do not. |
| `researcher_sheet.numbers` (original Apple Numbers sheet, `~/Downloads/`) | Not published (optional, step 1b) | README says the original Numbers file is not published and the chain starts at `researcher_scores_from_numbers_2026-12-14.csv`. |
| `app` (symlink to `~/Developer/fyp_bench`) | Ignored | The app is its own repository. |

## 1. vendor/llama.cpp: optional submodule conversion (skip by default)

Default (what README.md says now): `/vendor/` stays ignored and README step 2 clones llama.cpp and checks out
`5e03bdd8700948b9c41c54dd1b00f28a2aebc03f`. Nothing to do. Only follow the rest of this step if you want a
submodule instead; it needs the network.

Current state (checked 2026-12-14): `vendor/llama.cpp` is a nested, shallow git clone of
`https://github.com/ggml-org/llama.cpp` with HEAD = `5e03bdd8700948b9c41c54dd1b00f28a2aebc03f` (b11434), plus
~925 MB of local builds (`build-mac`, `build-android`, `build-ios`). It is NOT a submodule (no `.gitmodules` in
this repository) and is ignored by `.gitignore` (`/vendor/`). Its source files are identical to the app's clean
submodule `native/llama.cpp` at the same commit (`diff -rq`, builds excluded), so there are no local patches.
Its object store is incomplete (`git status` inside it fails with `fatal: bad object HEAD`: the pack file is
missing), so repair it first:

```bash
git -C vendor/llama.cpp fetch --depth 1 origin 5e03bdd8700948b9c41c54dd1b00f28a2aebc03f
git -C vendor/llama.cpp status --short | head          # must be empty (build*/ is ignored by llama.cpp)
git -C vendor/llama.cpp rev-parse HEAD                 # 5e03bdd8700948b9c41c54dd1b00f28a2aebc03f
git submodule add -f https://github.com/ggml-org/llama.cpp vendor/llama.cpp
#   -> "Adding existing repo at 'vendor/llama.cpp' to the index"; -f because /vendor/ is in .gitignore
git ls-files -s vendor/llama.cpp                       # 160000 5e03bdd8700948b9c41c54dd1b00f28a2aebc03f 0  vendor/llama.cpp
cat .gitmodules
```

The build directories stay on disk and are not committed (they are ignored inside llama.cpp itself).

If you do convert it, README.md must change too, or it will be wrong: step 2 back to
`git submodule update --init vendor/llama.cpp`, the layout block gets
`vendor/llama.cpp  llama.cpp @ 5e03bdd (git submodule)`, the "Not in the repository" paragraph and the Licence
section say "git submodule" instead of "fetched separately", the `.gitignore` comment above `/vendor/` is updated,
and step 5 below uses `git clone --recurse-submodules`.

## 1b. RQ4 researcher scores (original Numbers sheet optional; consistency checks required)

The researcher scored the 80-output sheet in Apple Numbers on 2026-12-14. The original file is outside the
repository (`~/Downloads/researcher_sheet.numbers`, 183,863 bytes, 13:24). README.md says it is not published and
that the chain starts at the CSV export, so nothing has to be copied. Optional: to publish it as well, copy it in
(copy, do not move) and then change the README RQ4 paragraph to name it as the first link of the chain:

```bash
cp -p ~/Downloads/researcher_sheet.numbers results/analysis/rq4/researcher_sheet.numbers
shasum -a 256 ~/Downloads/researcher_sheet.numbers results/analysis/rq4/researcher_sheet.numbers   # same hash
```

It contains only the sheet, document UUIDs and preview images (checked with `unzip -l`; no author or e-mail
field). `researcher_sheet.csv` is not a byte copy of the export: correctness is identical on all 80 rows, but
fluency was blanked, `skip` set to `yes` and a comment added on all 80 rows (fluency excluded, RQ4_ANALYSIS.md §8),
and the output text is the issued text (the export dropped one trailing space or newline on 5 rows). README states
this. Then check the RQ4 files agree with each other (all checked 2026-12-14 14:25 unless noted):

```bash
grep -n "PENDING" results/analysis/rq4/RQ4_ANALYSIS.md                  # must print nothing (OK at 14:25)
tail -1 results/analysis/rq4/out/agreement_researcher_vs_judge1.csv     # ...,80,79,...,done
tail -1 results/analysis/rq4/out/agreement_researcher_vs_judge2.csv     # ...,73,72,...,done
grep -n "Status" results/analysis/rq4/RESEARCHER_INSTRUCTIONS.md        # still "PENDING" (the sheet as issued, 2026-12-10)
```

`RESEARCHER_INSTRUCTIONS.md` still says "Status: PENDING. Nothing has been scored yet." That was true when it
was issued; either leave it as the issued record (README and RQ4_ANALYSIS.md §8 say the sheet was scored) or add
a dated line under it ("2026-12-14: scored; see RQ4_ANALYSIS.md §8"). Re-run step 3 afterwards.

Thesis: Section 5.5.5 of `FYP Guide/thesis/ch5_results.md` reported the researcher scores at 14:06 on
2026-12-14 (κ 0.848 vs judge 1, 0.861 vs judge 2), while earlier drafts said the check "was not carried out".
README.md says drafts before 2026-12-14 are superseded. If the version you submit or link does NOT contain
Section 5.5.5 with these numbers, change the README's RQ4 paragraph to say the researcher results are not in the
submitted thesis.

## 2. Placeholders

The GitHub user (`ii9oh`) is already filled in, matching the thesis (`https://github.com/ii9oh/fyp-bench` and
`https://github.com/ii9oh/fyp-bench-app`). Check that no placeholder is left (expect no output):

```bash
grep -rn "<github-user>" README.md CITATION.cff
```

When the thesis is online, replace `_link to be added_` in README.md and uncomment `url:` in CITATION.cff.
Check the author name split in CITATION.cff (family-names `Alamodi`, given-names `Sohaib Mohammed Hasan`).

## 3. Pre-push checks (must pass)

```bash
~/myenv/bin/python3 scripts/release_audit.py . --json /tmp/fyp-bench-audit.json
```

Required: `RESULT: PASS (0 secrets, no file > 100 MB)` and exit code 0. Expected on 2026-12-14 (14:25, after
the RQ4 update; without the optional Numbers copy): 1,099 files, 152.7 MB (`results/` 929 files); files > 100 MB: 0; files > 50 MB:
0; secret-type files: 0; secret patterns: 0; WARN LAN receiver tokens: 17 (plans/*.json, accepted above); review:
Apple team ID (2 files) and private IP addresses (32 values: `192.168.x.x` receiver URLs in plans/ and app meta
files, plus timestamp-like numbers in llama.cpp logs); home paths 654 in 20 files (noted). If you also copy the optional
Numbers file (step 1b): 1,100 files, ~152.9 MB, and one more binary blob (`researcher_sheet.numbers`, 0.2 MB). Add `--strict` to fail on the LAN
tokens as well.

The audit also lists README.md paths that will not be in the published tree (`WARN-README`). Expected, all
described in README as not published: `vendor/llama.cpp`, `vendor/llama.cpp/gguf-py` and
`results/quant/base/*.kld` ("on disk, not published"). Anything else is a README claim a fresh clone
cannot satisfy: fix it before pushing.

Also check by hand:

```bash
git status --porcelain --untracked-files=all | wc -l        # 1,099 (1,100 with the optional Numbers copy; no .gitmodules, no submodule)
git status --porcelain --untracked-files=all | grep -E '\.(gguf|safetensors|kld)$' | grep -v imatrix   # must print nothing
git check-ignore -v results/quant/base/eval_en.kld models/gguf/Qwen3.5-2B-Q4_K_M.gguf   # both ignored
~/myenv/bin/python -m pytest -q                              # harness tests still pass (131)
```

`tests/test_receive.py::test_stalled_upload_times_out_408_and_cleans_up` is timing-based and failed once
(leftover `.upload-*.tmp`) while other analysis jobs loaded the machine on 2026-12-14; it passed on re-run. If it
fails, re-run pytest on an idle machine before treating it as a real failure.

## 4. Commit and publish

```bash
git add -A
git commit -m "Public release: harness, analysis code and results for the MSc AI dissertation"
gh repo create fyp-bench --public --source . --remote origin --push \
  --description "Capability-resolved benchmarking of deployment-grade quantization for small language models on smartphones (MSc AI dissertation, APU 2026)"
```

Without `gh`, on github.com: New repository → name `fyp-bench` → Public → do NOT add a README, licence or
.gitignore → Create. Then:

```bash
git remote add origin https://github.com/ii9oh/fyp-bench.git
git branch -M main
git push -u origin main
```

Expected size: ~42 MB to push (gzip estimate of the ~152.7 MB in 1,099 files; most are JSONL/CSV/logs that compress
well); the largest tracked file is 6.9 MB (`models/ladder/Qwen3.5-4B-imatrix-ml.gguf`). No Git LFS needed.

## 5. After pushing

- On GitHub: the licence shows as MIT and "Cite this repository" appears (CITATION.cff). There is no
  `vendor/` folder (llama.cpp is fetched separately).
- Test a fresh clone, following README steps 2 and 4:

  ```bash
  git clone https://github.com/ii9oh/fyp-bench.git /tmp/fb && cd /tmp/fb
  ~/myenv/bin/python -m pytest -q                                          # 131 passed
  git clone https://github.com/ggml-org/llama.cpp vendor/llama.cpp
  git -C vendor/llama.cpp checkout 5e03bdd8700948b9c41c54dd1b00f28a2aebc03f
  ~/myenv/bin/python3 scripts/analysis/final/calib_checks.py && ~/myenv/bin/python3 scripts/analysis/final/guidance.py
  ~/myenv/bin/python3 scripts/analysis/rq4/analyse.py --judge2-model claude-sonnet-5-5 && ~/myenv/bin/python3 scripts/analysis/rq4/fig_rq4.py
  git status --short                                                       # RQ4 outputs should be unchanged
  ```

  `run_all.sh` and `build_ledger.py` are expected to fail in this clone (no F16 masters, no `FYP Guide/`), as
  README step 4 says.
- Optional: tag the thesis version (`git tag -a v1.0.0 -m "Thesis submission" && git push --tags`) and archive it
  on Zenodo for a DOI.
