#!/usr/bin/env bash
# Unattended Android queue (phone on USB, airplane mode). Each step is resumable; rerun to continue.
#   1. memory: VmRSS/VmHWM of llama-server with and without mmap (Qwen 2B, Qwen 4B, Gemma E2B)
#   2. speed: Qwen 2B quant variants in reverse order (checks run-order/thermal drift)
#   3. cross-platform: Qwen 2B Q4_K_M-imml on the phone, MC 600 items + maths --limit 30 (210 items),
#      to compare item by item with the Mac runs in results/quant/acc/
#   4. cross-platform at low bits: Q2_K-imml, maths --limit 30
set -uo pipefail
cd "$(dirname "$0")/.."
source ~/myenv/bin/activate
DIR=/data/local/tmp/fyp
ENGINE="-c 4096 -t 8 --jinja --cache-ram 0"
R=models/recipes/Qwen3.5-2B
log() { echo "[$(date '+%H:%M:%S')] $*"; }
wait_phone() { until [ "$(adb get-state 2>/dev/null)" = device ]; do sleep 30; done; }

mem_check() {  # mem_check <gguf> <extra server args>
  local name; name=$(basename "$1")
  wait_phone
  adb shell "[ -f $DIR/models/$name ]" || adb push "$1" "$DIR/models/" >/dev/null
  adb shell "pkill -f llama-server" || true; sleep 2
  adb shell -n -T "cd $DIR; LD_LIBRARY_PATH=$DIR/bin setsid nohup ./bin/llama-server -m models/$name \
    --host 127.0.0.1 --port 8080 $ENGINE $2 > mem.log 2>&1 < /dev/null &"
  adb forward tcp:8080 tcp:8080 >/dev/null
  for i in $(seq 1 180); do curl -s localhost:8080/health | grep -q ok && break; sleep 2; done
  curl -s localhost:8080/v1/chat/completions -H 'Content-Type: application/json' \
    -d '{"messages":[{"role":"user","content":"Count from 1 to 20."}],"max_tokens":64,"temperature":0}' >/dev/null
  local pid; pid=$(adb shell pidof llama-server | tr -d '\r')
  echo "$name ${2:-default}: $(adb shell "grep -E 'VmRSS|VmHWM|RssFile|RssAnon' /proc/$pid/status" | tr -s ' \r\n' ' ')"
  adb shell "pkill -f llama-server" || true; sleep 3
}

phone_run() {  # phone_run <gguf> <out> <runner args...>
  local m="$1" out="$2"; shift 2
  wait_phone
  scripts/android_deploy.sh "$m" 8 >/dev/null 2>&1 || { log "deploy failed for $m"; return 1; }
  python -m bench.runner --base-url http://127.0.0.1:8080 --platform android --device "OUKITEL C51" \
    --runtime llama.cpp --quant-file "$m" --chat-template-kwargs '{"enable_thinking": false}' \
    --engine-args "$ENGINE" --android-monitor --out "$out" "$@"
  adb shell "pkill -f llama-server" || true
}

# wait for the Phi-4-mini parity job (it uses the phone)
while pgrep -f "phi4mini" >/dev/null || pgrep -f "ref-android-phi4mini" >/dev/null; do sleep 60; done
adb shell am force-stop com.sohaibalamodi.fypbenchapp 2>/dev/null || true

log "1. memory"
MEM=results/speed/mem-$(date +%Y%m%d).txt
for m in models/recipes/Qwen3.5-2B-Q4_K_M-imml.gguf models/gguf/Qwen3.5-4B-Q4_K_M.gguf models/gguf/gemma-4-E2B-it-Q4_K_M.gguf; do
  for extra in "" "--no-mmap"; do mem_check "$m" "$extra" | tee -a "$MEM"; done
done

log "2. speed, reverse order"
scripts/android_sweep.sh b $R-Q2_K-imml.gguf $R-Q3_K_M-imml.gguf $R-IQ4_NL-imml.gguf $R-m-q40-hot.gguf \
  $R-Q4_0-imml.gguf $R-Q4_K_M-imml.gguf models/gguf/Qwen3.5-2B-Q4_K_M.gguf

log "3. cross-platform, Q4_K_M-imml"
COMMON=(--model qwen3.5-2b --method gguf-imatrix --bits 4 --variant Q4_K_M-imml)
phone_run $R-Q4_K_M-imml.gguf results/quant/acc/android-qwen3.5-2b-Q4_K_M-imml-mc.jsonl \
  "${COMMON[@]}" --benchmarks mmlu arc_challenge hellaswag --notes "cross-platform vs Mac"
phone_run $R-Q4_K_M-imml.gguf results/quant/acc/android-qwen3.5-2b-Q4_K_M-imml-math30.jsonl \
  "${COMMON[@]}" --benchmarks gsm8k mgsm --limit 30 --notes "cross-platform vs Mac"

log "4. cross-platform, Q2_K-imml"
phone_run $R-Q2_K-imml.gguf results/quant/acc/android-qwen3.5-2b-Q2_K-imml-math30.jsonl \
  --model qwen3.5-2b --method gguf-imatrix --bits 2 --variant Q2_K-imml \
  --benchmarks gsm8k mgsm --limit 30 --notes "cross-platform vs Mac"
log "done"
