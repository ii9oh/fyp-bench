#!/usr/bin/env bash
# Mac accuracy of quantization recipes on the frozen items (llama-server on the Mac, all items).
# Usage: scripts/quant/mac_accuracy.sh <tag=model.gguf> ...
#   e.g. scripts/quant/mac_accuracy.sh Q4_K_M-imml=models/recipes/Qwen3.5-2B-Q4_K_M-imml.gguf
# Env:
#   SET=math (default: gsm8k + mgsm, 450 items) | mc (mmlu + arc_challenge + hellaswag, 600 items) | math30 (210)
#   NGL=99 (default, Metal) | 0 (CPU only; the tag gets a "-cpu" suffix)
#   MODEL_NAME=qwen3.5-2b
# Port 8090, so an `adb forward tcp:8080` to the phone does not collide. Resumes partial files.
set -euo pipefail
cd "$(dirname "$0")/../.."
PORT=8090
SET="${SET:-math}"; NGL="${NGL:-99}"; MODEL_NAME="${MODEL_NAME:-qwen3.5-2b}"
case "$SET" in
  math) BENCHES="gsm8k mgsm"; N=450; SUFFIX="" ;;
  mc)   BENCHES="mmlu arc_challenge hellaswag"; N=600; SUFFIX="-mc" ;;
  math30) BENCHES="gsm8k mgsm --limit 30"; N=210; SUFFIX="-math30" ;;   # the 210-item cross-device maths subset
  *)    echo "SET must be math, mc or math30" >&2; exit 2 ;;
esac
ARGS="-c 4096 -ngl $NGL --jinja --cache-ram 0"
# -dev none: plain -ngl 0 still offloads prompt matmuls (batch >= 32) to Metal (REVIEW_2026-12-02 M1)
[ "$NGL" = 0 ] && ARGS="$ARGS -dev none"
DEVICE="MacBook M1"; [ "$NGL" = 0 ] && DEVICE="MacBook M1 CPU"
mkdir -p results/quant/acc results/quant/logs
for spec in "$@"; do
  TAG="${spec%%=*}"; MODEL="${spec#*=}"
  [ "$NGL" = 0 ] && TAG="$TAG-cpu"
  OUT="results/quant/acc/mac-$MODEL_NAME-$TAG$SUFFIX.jsonl"
  [ -f "$OUT" ] && [ "$(wc -l < "$OUT")" -ge "$N" ] && { echo "skip $TAG$SUFFIX"; continue; }
  case "$TAG" in *-im*|m-*|s-*) METHOD=gguf-imatrix ;; F16*) METHOD=fp16 ;; *) METHOD=gguf ;; esac
  case "$TAG" in
    F16*) BITS=16 ;;
    m-*|s-*) BITS=4 ;;   # mixed recipes on a Q4_0 base
    *) BITS=$(echo "$TAG" | sed -E 's/^[A-Z]*([0-9]).*/\1/') ;;
  esac
  case "$BITS" in ''|*[!0-9]*) echo "cannot derive bits from tag $TAG" >&2; continue ;; esac
  # never score whatever else is listening on the port (REVIEW_2026-12-02 #1)
  if curl -sf "http://127.0.0.1:$PORT/health" >/dev/null 2>&1; then echo "port $PORT busy; skipping $TAG" >&2; continue; fi
  vendor/llama.cpp/build-mac/bin/llama-server -m "$MODEL" $ARGS --host 127.0.0.1 --port $PORT \
    > "results/quant/logs/acc-server-$TAG$SUFFIX.log" 2>&1 &
  PID=$!
  ok=0
  for i in $(seq 1 180); do
    kill -0 $PID 2>/dev/null || break
    curl -sf "http://127.0.0.1:$PORT/health" >/dev/null && { ok=1; break; }
    sleep 1
  done
  [ "$ok" = 1 ] || { echo "server for $TAG did not come up" >&2; kill $PID 2>/dev/null || true; continue; }
  python -m bench.runner --base-url "http://127.0.0.1:$PORT" --benchmarks $BENCHES --platform mac \
    --device "$DEVICE" --runtime llama.cpp --model "$MODEL_NAME" --method "$METHOD" --variant "$TAG" \
    --bits "$BITS" --quant-file "$MODEL" --chat-template-kwargs '{"enable_thinking": false}' \
    --engine-args "$ARGS" --out "$OUT" --notes "quant recipe accuracy (docs/QUANT_RECIPES.md)" \
    > "results/quant/logs/acc-runner-$TAG$SUFFIX.log" 2>&1 || echo "runner failed for $TAG$SUFFIX"
  kill $PID 2>/dev/null || true; wait $PID 2>/dev/null || true
  echo "$TAG$SUFFIX: $(wc -l < "$OUT") rows"
done
