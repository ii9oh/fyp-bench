#!/usr/bin/env bash
# Second pass of final_mac.sh after the 2026-12-04 failures: Llama re-download (the first was cut off),
# Gemma/Qwen 4B imatrix from Q4_K_M (Q8_0 ran out of Metal memory during llama-imatrix).
set -uo pipefail
cd "$(dirname "$0")/../.."
source ~/myenv/bin/activate
export PATH="$HOME/venvs/llama-convert/bin:$PATH"
L=models/ladder
log() { echo "[$(date '+%m-%d %H:%M')] $*"; }
acc() {
  local mn="$1" nm="$2"; shift 2
  local specs=()
  if [ "$nm" = Llama-3.2-1B-Instruct ]; then specs+=("F16=models/gguf/$nm-F16.gguf"); else specs+=("Q8_0=$L/$nm-Q8_0.gguf"); fi
  specs+=("Q4_K_M=$L/$nm-Q4_K_M.gguf" "Q4_K_M-imml=$L/$nm-Q4_K_M-imml.gguf" "Q3_K_M-imml=$L/$nm-Q3_K_M-imml.gguf" "Q2_K-imml=$L/$nm-Q2_K-imml.gguf")
  for set in "$@"; do MODEL_NAME="$mn" SET="$set" scripts/quant/mac_accuracy.sh "${specs[@]}"; done
}
log "llama download + convert"
[ -s models/gguf/Llama-3.2-1B-Instruct-F16.gguf ] || EXCLUDE='original/*' scripts/make_model.sh unsloth/Llama-3.2-1B-Instruct Llama-3.2-1B-Instruct Q4_K_M
if [ "$(stat -f %z models/gguf/Llama-3.2-1B-Instruct-F16.gguf 2>/dev/null || echo 0)" -gt 2000000000 ]; then
  scripts/quant/prep_ladder.sh Llama-3.2-1B-Instruct F16 && { log "llama accuracy"; acc llama-3.2-1b-instruct Llama-3.2-1B-Instruct mc math; }
else log "llama F16 missing or too small; skipped"; fi
for pair in "gemma-4-e2b-it gemma-4-E2B-it" "qwen3.5-4b Qwen3.5-4B"; do
  set -- $pair
  log "$1 ladder (imatrix from Q4_K_M)"; scripts/quant/prep_ladder.sh "$2" Q4_K_M || { log "ladder $2 failed"; continue; }
  log "$1 accuracy"; acc "$1" "$2" mc math30
done
log "done"
