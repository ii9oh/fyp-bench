#!/usr/bin/env bash
# Make one quantization recipe of Qwen3.5 2B from the F16 master (standard GGUF types only).
# Usage: scripts/quant/recipe.sh <name> <TYPE> <imatrix.gguf|-> [extra llama-quantize args...]
#   e.g. scripts/quant/recipe.sh q4_0+ffn_down8 Q4_0 - --tensor-type ffn_down=q8_0
# Output: models/recipes/Qwen3.5-2B-<name>.gguf; the command line goes to models/recipes/RECIPES.tsv.
set -euo pipefail
cd "$(dirname "$0")/../.."
[ $# -ge 3 ] || { sed -n '2,5p' "$0"; exit 2; }
NAME="$1"; TYPE="$2"; IMAT="$3"; shift 3
OUT="models/recipes/Qwen3.5-2B-$NAME.gguf"
mkdir -p models/recipes results/quant/logs
args=()
[ "$IMAT" = - ] || args+=(--imatrix "$IMAT")
args+=("$@")
# Quantize to $OUT.part and rename on success, so a killed or failed run never leaves a truncated $OUT
# that run_mac.sh would treat as built (REVIEW_2026-12-02 finding 10).
rm -f "$OUT.part"
trap 'rm -f "$OUT.part"' EXIT
vendor/llama.cpp/build-mac/bin/llama-quantize ${args[@]+"${args[@]}"} models/gguf/Qwen3.5-2B-F16.gguf "$OUT.part" "$TYPE" \
  > "results/quant/logs/quantize-$NAME.log" 2>&1 || { tail -5 "results/quant/logs/quantize-$NAME.log"; exit 1; }
[ ! -f "$OUT.part" ] || mv -f "$OUT.part" "$OUT"   # no file at all with --dry-run, as before
printf '%s\t%s\t%s\t%s\n' "$NAME" "$TYPE" "$IMAT" "$*" >> models/recipes/RECIPES.tsv
grep "quant size" "results/quant/logs/quantize-$NAME.log" | sed "s/^.*quant size/$NAME: size/"
