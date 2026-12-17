#!/usr/bin/env bash
# Peak memory of llama-server on the phone under different load modes (one short request each).
# Usage: scripts/android_memory.sh <model.gguf> "<extra args>" ["<extra args>" ...]
#   e.g. scripts/android_memory.sh models/gguf/Qwen3.5-4B-Q4_K_M.gguf "" "--load-mode none"
# This llama.cpp has no --no-mmap; --load-mode none replaces it. Appends to results/speed/mem-<date>.txt.
set -uo pipefail
cd "$(dirname "$0")/.."
[ $# -ge 2 ] || { sed -n '2,5p' "$0"; exit 2; }
MODEL="$1"; shift
DIR=/data/local/tmp/fyp
ENGINE="-c 4096 -t 8 --jinja --cache-ram 0"
OUT="results/speed/mem-$(date +%Y%m%d).txt"
NAME=$(basename "$MODEL")
adb shell "[ -f $DIR/models/$NAME ]" || adb push "$MODEL" "$DIR/models/" >/dev/null
for extra in "$@"; do
  adb shell "pkill -f llama-server" >/dev/null 2>&1; sleep 3
  adb shell -n -T "cd $DIR; LD_LIBRARY_PATH=$DIR/bin setsid nohup ./bin/llama-server -m models/$NAME \
    --host 127.0.0.1 --port 8080 $ENGINE $extra > mem.log 2>&1 < /dev/null &"
  adb forward tcp:8080 tcp:8080 >/dev/null
  ok=0
  for i in $(seq 1 240); do curl -s localhost:8080/health | grep -q ok && { ok=1; break; }; sleep 2; done
  if [ "$ok" != 1 ]; then
    echo "$NAME ${extra:-default}: server did not start; $(adb shell tail -3 $DIR/mem.log | tr '\r\n' '  ')" | tee -a "$OUT"
    continue
  fi
  curl -s localhost:8080/v1/chat/completions -H 'Content-Type: application/json' \
    -d '{"messages":[{"role":"user","content":"Count from 1 to 20."}],"max_tokens":64,"temperature":0}' >/dev/null
  pid=$(adb shell pidof llama-server | tr -d '\r')
  echo "$NAME ${extra:-default}: $(adb shell "grep -E 'VmRSS|VmHWM|RssFile|RssAnon' /proc/$pid/status" | tr -s ' \r\n' ' ')" | tee -a "$OUT"
done
adb shell "pkill -f llama-server" >/dev/null 2>&1 || true
