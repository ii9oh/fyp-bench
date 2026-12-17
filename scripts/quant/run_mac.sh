#!/usr/bin/env bash
# Mac-side run of the recipe experiments (docs/QUANT_RECIPES.md). Resumable stage by stage.
# Usage: scripts/quant/run_mac.sh <imatrix|base|stock|calib|sens|all>
# Stop llama-server first (one model process at a time on the 8 GB Mac).
set -euo pipefail
cd "$(dirname "$0")/../.."
Q=scripts/quant
IMAT_CHUNKS="${IMAT_CHUNKS:-64}"
R=models/recipes
mkdir -p "$R" results/quant/logs

# A tag is done only when kld.csv has a complete row (7 non-empty fields) for every base text, so a tag
# cut off after some texts, or with an empty row from an old run, is re-run (REVIEW_2026-12-02 finding 2).
# Re-running such a tag appends a fresh full set; take the last row per (tag, text) when reading kld.csv.
done_tag() {
  local b n
  [ -f results/quant/kld.csv ] || return 1
  for b in results/quant/base/*.kld; do
    [ -f "$b" ] || return 1
    n=$(basename "$b" .kld); n="${n#eval_}"
    awk -F, -v t="$1" -v x="$n" '$1 == t && $2 == x && NF == 7 && $3 != "" && $4 != "" && $5 != "" && $6 != "" && $7 != "" { f = 1 }
      END { exit !f }' results/quant/kld.csv || return 1
  done
}
kld() { done_tag "$2" || $Q/kld.sh eval "$1" "$2"; }
# A recipe counts as built when the GGUF exists and, if its quantize log exists, that log reached the final
# "quant size" line; a file left by a killed pre-.part llama-quantize is rebuilt (REVIEW_2026-12-02 finding 10).
built() {
  local log="results/quant/logs/quantize-$1.log"
  [ -s "$R/Qwen3.5-2B-$1.gguf" ] && { [ ! -f "$log" ] || grep -q "quant size" "$log"; }
}
variant() {  # name type imatrix args...
  built "$1" || $Q/recipe.sh "$@"
  kld "$R/Qwen3.5-2B-$1.gguf" "$1"
}

imatrix() {
  for set in en ml; do
    [ -f "$R/imatrix-$set.gguf" ] && continue
    caffeinate -i vendor/llama.cpp/build-mac/bin/llama-imatrix -m models/gguf/Qwen3.5-2B-F16.gguf \
      -f "data/quant/calib_$set.txt" -o "$R/imatrix-$set.gguf" -c 512 -ngl 99 --chunks "$IMAT_CHUNKS" \
      > "results/quant/logs/imatrix-$set.log" 2>&1 || { tail -5 "results/quant/logs/imatrix-$set.log"; exit 1; }
    grep -m1 -i "chunks" "results/quant/logs/imatrix-$set.log" || true
  done
}

stock() {  # stock llama-quantize mixtures, no imatrix
  kld models/gguf/Qwen3.5-2B-Q4_K_M.gguf Q4_K_M
  kld models/gguf/Qwen3.5-2B-Q4_0.gguf Q4_0
  kld models/gguf/Qwen3.5-2B-Q3_K_M.gguf Q3_K_M
  variant IQ4_NL IQ4_NL -
  variant Q2_K Q2_K -
}

calib() {  # option 2: English vs maths+multilingual imatrix, same chunk count
  for set in en ml; do
    for t in Q4_K_M Q4_0 IQ4_NL Q3_K_M Q2_K; do
      variant "$t-im$set" "$t" "$R/imatrix-$set.gguf"
    done
  done
}

sens() {  # option 1: Q4_0 base, one tensor group raised to Q8_0 at a time
  variant s-q8-embd   Q4_0 - --token-embedding-type q8_0
  variant s-q8-down   Q4_0 - --tensor-type 'ffn_down=q8_0'
  variant s-q8-gate   Q4_0 - --tensor-type 'ffn_gate=q8_0'
  variant s-q8-up     Q4_0 - --tensor-type 'ffn_up=q8_0'
  variant s-q8-dnqkv  Q4_0 - --tensor-type 'attn_qkv=q8_0'          # Gated DeltaNet input projection
  variant s-q8-dngate Q4_0 - --tensor-type 'attn_gate=q8_0'
  variant s-q8-dnout  Q4_0 - --tensor-type 'ssm_out=q8_0'
  variant s-q8-attn   Q4_0 - --tensor-type 'attn_(q|k|v|output)\.=q8_0'   # the 6 full-attention layers
  variant s-q8-edges  Q4_0 - --tensor-type 'blk\.(0|1|22|23)\.=q8_0'  # first and last two blocks
}

mix() {  # option 1, round 2: spend bits where sens() showed the best KLD drop per MiB
  local im="$R/imatrix-ml.gguf" hot=(--tensor-type 'ssm_out=q8_0' --tensor-type 'attn_(q|k|v|output)\.=q8_0')
  variant m-q40-hot          Q4_0   "$im" "${hot[@]}"
  variant m-q40-hot-e40      Q4_0   "$im" "${hot[@]}" --token-embedding-type q4_0
  variant m-q40-hot-edge-e40 Q4_0   "$im" "${hot[@]}" --tensor-type 'blk\.(0|1|22|23)\.=q8_0' --token-embedding-type q4_0
  variant m-q4km-e4k         Q4_K_M "$im" --token-embedding-type q4_k
  variant m-iq4-hot-eiq4     IQ4_NL "$im" "${hot[@]}" --token-embedding-type iq4_nl
}

case "${1:-}" in
  imatrix) imatrix ;;
  base)    $Q/kld.sh base ;;
  stock)   stock ;;
  calib)   imatrix; calib ;;
  sens)    sens ;;
  mix)     mix ;;
  all)     imatrix; $Q/kld.sh base; stock; calib; sens ;;
  *)       sed -n '2,4p' "$0"; exit 2 ;;
esac
