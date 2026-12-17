# Quantization recipes (Qwen3.5 2B) — options 1 and 2

The goal is to make better quantized files using **only standard GGUF types**, so they stay deployable in stock llama.cpp and the app. Two levers:

1. **Speed-aware mixed precision.** For each tensor group, choose a type that the phone's CPU has a fast (repacked) kernel for. Spend extra bits only where the KL divergence to F16 drops most per MiB.
2. **Capability-aware imatrix calibration.** Build the importance matrix from maths and multilingual text instead of English only, and test whether multilingual maths survives low bits better.

Everything here runs on the Mac with no downloads. Phone speed checks come later with `scripts/android_sweep.sh b`.

## Data (no network; splits disjoint from the frozen items)

`scripts/quant/build_texts.py` reads the local HF cache.

| File | Content |
|---|---|
| `data/quant/calib_en.txt` | 96 GSM8K-train problems with worked solutions (English), plus 150 ARC-train items and 150 HellaSwag-train items |
| `data/quant/calib_ml.txt` | the same knowledge part, plus 36 English GSM8K-train problems and 12 problems × 5 languages (zh, ja, th, bn, sw) |
| `data/quant/eval_{en,zh,ja,th,bn,sw}.txt` | 8 held-out GSM8K-train problems, parallel across languages |
| `data/quant/eval_knowledge.txt` | 60 ARC-Challenge validation items and 60 MMLU validation items |

The non-English texts were translated by the model's own F16 master (`scripts/quant/translate.py`, greedy decoding, thinking off). The translations are fluent in zh and ja and rougher in th, bn and sw. This is a limitation: replace them with human or larger-model translations when on good internet.

The frozen items come from the GSM8K test split, the ARC test split, the HellaSwag validation split, the MMLU test split and MGSM, so none of them appear here.

## Metrics

`scripts/quant/kld.sh` reports these against the F16 master on each eval text (`results/quant/kld.csv`):

- mean KL divergence (KLD);
- "same top token" %;
- PPL(Q)/PPL(F16).

The KLD is a proxy. The real check is accuracy on the frozen items, scored first on the Mac and then on the phone.

## ARM fast paths (llama.cpp 5e03bdd, `ggml-cpu/repack.cpp`)

On a dotprod-only CPU such as the Unisoc T606 (no i8mm), these types are repacked:

- **repacked:** Q4_0 (4x4), IQ4_NL (4x4), Q4_K (8x4), Q5_K (8x4), Q6_K (8x4), Q8_0 (4x4)
- **not repacked:** Q3_K, Q2_K (Q2_K is repacked only on AVX-512) and the other IQ types

So stock Q3_K_M and Q2_K probably *lose* the fast prompt path on the phone. Check this with `android_sweep.sh b`.

The token embedding is tied (no `output.weight`) and is 26 % of the parameters. Stock recipes keep it at Q6_K.

## Results

### Round 1 (2026-11-25, Mac M1, `results/quant/kld.csv`)

The table shows mean KLD against F16; lower is better. `-imen` and `-imml` mean the English and the maths+multilingual imatrix (64 chunks each). Each KLD has a standard error of about 0.002–0.003 at 4 bits.

| Recipe | MiB | en | zh | ja | th | bn | sw | knowledge | mean |
|---|---|---|---|---|---|---|---|---|---|
| Q4_K_M | 1251 | .025 | .035 | .029 | .042 | .040 | .032 | .025 | .033 |
| Q4_K_M-imen | 1251 | .015 | .019 | .017 | .026 | .023 | .023 | .013 | .019 |
| Q4_K_M-imml | 1251 | .014 | .020 | .016 | .023 | .022 | .022 | .013 | .018 |
| IQ4_NL-imml | 1207 | .017 | .024 | .025 | .028 | .036 | .025 | .019 | .025 |
| Q4_0 | 1179 | .038 | .054 | .055 | .065 | .064 | .069 | .038 | .055 |
| Q4_0-imml | 1181 | .030 | .038 | .037 | .056 | .050 | .042 | .026 | .040 |
| Q3_K_M | 1075 | .108 | .130 | .144 | .167 | .159 | .141 | .080 | .133 |
| Q3_K_M-imen | 1075 | .061 | .082 | .091 | .118 | .130 | .088 | .058 | .090 |
| Q3_K_M-imml | 1075 | .064 | .080 | .081 | .113 | .122 | .080 | .058 | .085 |
| Q2_K | 944 | 1.57 | 1.73 | 1.42 | 2.00 | 1.76 | .92 | 1.48 | 1.55 |
| Q2_K-imen | 944 | .186 | .295 | .333 | .390 | .488 | .315 | .174 | .311 |
| Q2_K-imml | 944 | .196 | .290 | .284 | .359 | .412 | .296 | .188 | .289 |

Findings:

1. **An imatrix matters far more than anything else.** Without one, Q2_K is broken (KLD 1.55). With one it falls to about 0.3, and Q4_K_M improves by 40 %. Stock no-imatrix files are not a fair "deployment-grade" baseline. Most published GGUFs (bartowski, unsloth) are made with an imatrix.
2. **Maths+multilingual calibration helps the non-English texts a little, mostly at low bits.**
   - Q2_K: ja −15 %, bn −16 %, th −8 %, and English +5 %.
   - Q3_K_M: ja −11 %, sw −9 %.
   - At 4 bits the differences are within noise.
   - Caveat: the eval texts were translated by the same model, so this has to be confirmed with MGSM accuracy.
3. **Sensitivity (Q4_0 base, one group raised to Q8_0), KLD gain per extra MiB:**
   - Gated DeltaNet output projection `ssm_out`: 4.0e-4/MiB, the most sensitive by far;
   - first and last two blocks: 1.9e-4;
   - full-attention layers: 1.8e-4;
   - `ffn_down`: 7e-5; DeltaNet `attn_gate`: 7e-5; `ffn_up`: 6e-5; DeltaNet `attn_qkv`: 4e-5; `ffn_gate`: 4e-5;
   - token embedding Q6_K→Q8_0: 5e-6, about nothing. That suggests it can go *down* to fund the upgrades.

### Round 2 (`run_mac.sh mix`, all with the ml imatrix)

"hot" means `ssm_out` and the 6 full-attention layers at Q8_0. `e40` means the token embedding at Q4_0, `e4k` at Q4_K, and `eiq4` at IQ4_NL.

| Recipe | MiB | mean KLD | Compared with |
|---|---|---|---|
| Q4_K_M-imml (reference) | 1251 | .018 | — |
| m-q40-hot | 1266 | .025 | Q4_0-imml .040 → −37 % for +85 MiB |
| m-q40-hot-edge-e40 | 1237 | .030 | |
| m-q40-hot-e40 | 1141 | .038 | the 4-bit embedding erases the gain |
| m-q4km-e4k | 1126 | .026 | 10 % smaller than Q4_K_M, +40 % KLD |
| m-iq4-hot-eiq4 | 1166 | .028 | |

Findings:

4. **The tied token embedding must stay at Q6_K.** Raising it to Q8_0 gains nothing, but dropping it to 4 bits costs a lot, because it is also the output head. Finding 3's "can go down" is wrong.
5. **"hot" upgrades on Q4_0 work** (−37 % KLD for +7 % size), but still lose to **Q4_K_M-imml**. Q4_K_M already raises the sensitive tensors in its own way.
6. **The speed-aware idea depends on the phone.** Q4_K is repacked on dotprod (8x4), like Q4_0. If Q4_K_M runs as fast as Q4_0 on the T606, Q4_K_M-imml is the 4-bit pick and Q4_0-based mixes have no speed reason to exist. Phone test: `android_sweep.sh b` with Q4_K_M-imml, Q4_0-imml, m-q40-hot, IQ4_NL-imml and Q3_K_M-imml.

Disk note (2026-11-27): the `s-*` and `m-*` GGUFs except `m-q40-hot` were deleted after scoring. Rebuild any of them with the line in `models/recipes/RECIPES.tsv` (`scripts/quant/recipe.sh <name> <TYPE> <imatrix> <args>`).

## Phone speed (OUKITEL C51, 2026-11-27, `results/speed/20261127-231825-b.md`, llama-bench -t 8, pp128/tg64, tok/s)

| Qwen3.5 2B file | MiB | prompt | generate | mean KLD (Mac) |
|---|---|---|---|---|
| Q4_K_M (stock) | 1251 | 27.9 | 5.13 | .033 |
| Q4_K_M-imml | 1251 | 26.5 | 4.95 | .018 |
| Q4_0-imml | 1181 | 32.3 | 5.42 | .040 |
| m-q40-hot | 1266 | 31.5 | 5.04 | .025 |
| IQ4_NL-imml | 1207 | 30.3 | 5.24 | .025 |
| Q3_K_M-imml | 1075 | **14.3** | 5.43 | .085 |
| Q2_K-imml | 944 | **12.9** | 5.82 | .289 |

- The prediction from `repack.cpp` holds: **Q3_K and Q2_K lose the fast path, so prompt speed halves** even though the files are smaller. Generation gains only 6–13 %.
- Q4_0 is only **+16 % prompt / +6 % generation** over Q4_K_M, not the 2–3× from the handoff, because Q4_K is repacked too. IQ4_NL sits in between (+9 % / +2 %) at better quality than Q4_0.
- Stock and imml Q4_K_M use identical types, so their ~5 % gap is run-order/thermal drift. Repeat the runs in a different order before quoting differences under ~5 %.
- **Verdict on option 1:** speed-aware mixing buys at most about 15 % prompt speed for 40–100 % more KLD. Q4_K_M-imml is the 4-bit pick. IQ4_NL-imml is the best "fast" alternative.

## Accuracy check on the Mac (2026-11-30, all 450 frozen maths items: GSM8K 150 + MGSM 6×50, `results/quant/acc/`)

| Qwen3.5 2B | all | GSM8K | en | zh | ja | th | bn | sw |
|---|---|---|---|---|---|---|---|---|
| Q4_K_M (no imatrix) | 40.7 | 51 | 64 | 48 | 30 | 42 | 24 | 6 |
| Q4_K_M-imen | **52.7** | 75 | 72 | 54 | 38 | 52 | 24 | 10 |
| Q4_K_M-imml | 50.4 | 68 | 74 | 52 | 34 | 44 | 30 | 16 |
| Q2_K-imen | 33.1 | 53 | 44 | 38 | 22 | 20 | 10 | 6 |
| Q2_K-imml | 33.1 | 43 | 50 | 48 | 28 | 36 | 4 | 2 |

Paired exact McNemar tests on the same items:

| Comparison | Items | Right only in first | Right only in second | p |
|---|---|---|---|---|
| imen vs no imatrix | all | 79 | 25 | <0.0001 |
| imml vs no imatrix | all | 69 | 25 | <0.0001 |
| imml vs imen | all | 41 | 51 | 0.35 |
| imml vs imen | non-English MGSM | 25 | 26 | 1.0 |
| Q2_K imml vs imen | all | 63 | 63 | 1.0 |
| Q2_K imml vs imen | non-English MGSM | 30 | 19 | 0.15 |

Conclusions:

1. **The imatrix effect is real and large: about +10–12 points** on maths at Q4_K_M (p < 0.0001). Any study that quantizes without an imatrix understates what deployed files can do.
2. **The calibration *language* has no detectable effect on accuracy** (Q4: p = 0.35; Q2: p = 1.0). The KLD gains from multilingual calibration (finding 2) did not carry over to accuracy at this sample size.
3. **Answer churn is large even between near-identical files.** The two Q2_K files flip 126/450 items (28 %) at equal accuracy. The two Q4_K_M imatrix files flip 92/450 (20 %). This feeds novelty idea #1 (the noise floor): per-item flips must be compared against this floor before any single item is called "broken by quantization".
4. **F16 anchor (2026-12-01):** F16 scores **50.4 %** overall (GSM8K 61, en 70, zh 58, ja 46, th 50, bn 32, sw 14).

   | Variant | Accuracy | Right only in F16 | Right only in variant | Items that flip | p |
   |---|---|---|---|---|---|
   | Stock Q4_K_M | 40.7 % | 73 | 29 | 102 (23 %) | <0.0001 |
   | Q4_K_M-imen | 52.7 % | 42 | 52 | 94 (21 %) | 0.35 |
   | Q4_K_M-imml | 50.4 % | 46 | 46 | 92 (20 %) | 1.0 |
   | Q2_K (either imatrix) | 33.1 % | 111 | 33 | 144 (32 %) | <0.0001 |

   So stock (no-imatrix) Q4_K_M **loses about 10 points**, while an imatrix Q4_K_M is **statistically indistinguishable from F16**. Even so, it flips about 20 % of items in both directions: the per-item noise floor is large.
