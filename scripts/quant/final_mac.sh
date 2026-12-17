#!/usr/bin/env bash
# Final Mac test matrix (FYP Guide/17_FINAL_TEST_PLAN.md). Resumable: every step skips finished work.
#   Llama 3.2 1B: F16 anchor + ladder, all 1,050 items.
#   Gemma 4 E2B, Qwen3.5 4B, Phi-4-mini: Q8_0 anchor + ladder, 810 items (600 MC + 210 maths).
#   Qwen3.5 2B: Q8_0 file for the phones (its Mac ladder is already done).
set -uo pipefail
cd "$(dirname "$0")/../.."
source ~/myenv/bin/activate
export PATH="$HOME/venvs/llama-convert/bin:$PATH"
L=models/ladder
log() { echo "[$(date '+%m-%d %H:%M')] $*"; }

# 0. Llama 3.2 1B master from the ungated unsloth mirror of meta-llama/Llama-3.2-1B-Instruct (same weights)
if [ ! -s models/gguf/Llama-3.2-1B-Instruct-F16.gguf ]; then
  log "llama download + convert"
  EXCLUDE='original/*' scripts/make_model.sh unsloth/Llama-3.2-1B-Instruct Llama-3.2-1B-Instruct Q4_K_M || log "make_model failed"
fi

# 1. ladders
scripts/quant/prep_ladder.sh Llama-3.2-1B-Instruct F16 || log "ladder llama failed"
[ -s $L/Qwen3.5-2B-Q8_0.gguf ] || { vendor/llama.cpp/build-mac/bin/llama-quantize models/gguf/Qwen3.5-2B-F16.gguf $L/Qwen3.5-2B-Q8_0.gguf Q8_0 >/dev/null 2>&1 && (cd $L && shasum -a 256 Qwen3.5-2B-Q8_0.gguf >> SHA256SUMS); }

acc() {  # acc <model_name> <NAME> <sets...>; anchor F16 for Llama, Q8_0 otherwise
  local mn="$1" nm="$2"; shift 2
  local specs=()
  if [ "$nm" = Llama-3.2-1B-Instruct ]; then specs+=("F16=models/gguf/$nm-F16.gguf"); else specs+=("Q8_0=$L/$nm-Q8_0.gguf"); fi
  specs+=("Q4_K_M=$L/$nm-Q4_K_M.gguf" "Q4_K_M-imml=$L/$nm-Q4_K_M-imml.gguf" "Q3_K_M-imml=$L/$nm-Q3_K_M-imml.gguf" "Q2_K-imml=$L/$nm-Q2_K-imml.gguf")
  for set in "$@"; do MODEL_NAME="$mn" SET="$set" scripts/quant/mac_accuracy.sh "${specs[@]}"; done
}

log "llama accuracy"; acc llama-3.2-1b-instruct Llama-3.2-1B-Instruct mc math
for pair in "gemma-4-e2b-it gemma-4-E2B-it" "qwen3.5-4b Qwen3.5-4B" "phi-4-mini-instruct Phi-4-mini-instruct"; do
  set -- $pair
  log "$1 ladder"; scripts/quant/prep_ladder.sh "$2" Q8_0 || { log "ladder $2 failed"; continue; }
  log "$1 accuracy"; acc "$1" "$2" mc math30
done
log "done"
