#!/usr/bin/env bash
# Build the core quantization ladder for one model from its F16 master (models/gguf/<NAME>-F16.gguf):
#   Q8_0 (on-device reference), Q4_K_M (stock, no imatrix), and with the maths+multilingual imatrix
#   (data/quant/calib_ml.txt, 64 x 512-token chunks, the same text as Qwen3.5 2B): Q4_K_M-imml, Q3_K_M-imml, Q2_K-imml.
# Usage: scripts/quant/prep_ladder.sh <NAME> [F16|Q8_0|Q4_K_M]
#   The second argument is the model the imatrix is computed with: F16 when it fits in Metal memory
#   (1-2B models), else Q8_0 (the 8 GB M1 cannot hold a 4B F16 master on the GPU).
# Outputs go to models/ladder/<NAME>-<TYPE>.gguf; sha256 lines are appended to models/ladder/SHA256SUMS.
set -euo pipefail
cd "$(dirname "$0")/../.."
NAME="$1"; IMSRC="${2:-F16}"
F16="models/gguf/$NAME-F16.gguf"; OUT=models/ladder; LOG=results/quant/logs
BIN=vendor/llama.cpp/build-mac/bin
mkdir -p "$OUT" "$LOG"
[ -f "$F16" ] || { echo "missing $F16" >&2; exit 1; }

quant() {  # quant <out-type-tag> <TYPE> [imatrix]
  local f="$OUT/$NAME-$1.gguf"
  [ -s "$f" ] && { echo "have $f"; return; }
  # the stock Q4_K_M already made by make_model.sh is the same command: hard-link it instead of a second copy
  if [ "$1" = Q4_K_M ] && [ -s "models/gguf/$NAME-Q4_K_M.gguf" ]; then
    ln "models/gguf/$NAME-Q4_K_M.gguf" "$f" && (cd "$OUT" && shasum -a 256 "$(basename "$f")" >> SHA256SUMS)
    echo "$NAME-Q4_K_M: linked from models/gguf"; return
  fi
  local im=(); [ -n "${3:-}" ] && im=(--imatrix "$3")
  "$BIN/llama-quantize" ${im[@]+"${im[@]}"} "$F16" "$f.part" "$2" > "$LOG/ladder-$NAME-$1.log" 2>&1 \
    || { tail -5 "$LOG/ladder-$NAME-$1.log"; rm -f "$f.part"; exit 1; }
  mv "$f.part" "$f"
  (cd "$OUT" && shasum -a 256 "$(basename "$f")" >> SHA256SUMS)
  grep "quant size" "$LOG/ladder-$NAME-$1.log" | sed "s/^.*quant size/$NAME-$1: size/"
}

quant Q8_0 Q8_0
quant Q4_K_M Q4_K_M
IM="$OUT/$NAME-imatrix-ml.gguf"
if [ ! -s "$IM" ]; then
  SRC="$F16"; [ "$IMSRC" != F16 ] && SRC="$OUT/$NAME-$IMSRC.gguf"   # Q8_0, or Q4_K_M when Q8_0 runs out of Metal memory
  caffeinate -i "$BIN/llama-imatrix" -m "$SRC" -f data/quant/calib_ml.txt -o "$IM.part" -c 512 -ngl 99 --chunks 64 \
    > "$LOG/ladder-$NAME-imatrix.log" 2>&1 || { tail -5 "$LOG/ladder-$NAME-imatrix.log"; rm -f "$IM.part"; exit 1; }
  mv "$IM.part" "$IM"
  echo "imatrix $NAME from $IMSRC done"
fi
quant Q4_K_M-imml Q4_K_M "$IM"
quant Q3_K_M-imml Q3_K_M "$IM"
quant Q2_K-imml Q2_K "$IM"
