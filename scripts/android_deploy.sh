#!/usr/bin/env bash
# Push llama.cpp + one GGUF model to the phone and start llama-server on it.
# Usage: scripts/android_deploy.sh models/spike/Llama-3.2-1B-Instruct-Q4_K_M.gguf [threads]
# threads defaults to 8, the app's engine args (DESIGN D4, make_plan.py); outputs depend on
# it once the KV cache is >= 512 tokens, so reference runs must match the app.
# Then run bench.runner with --base-url http://127.0.0.1:8080 (USB, via adb forward)
# or http://<phone-ip>:8080 (Wi-Fi, needed for energy measurements), and pass the
# --engine-args line printed at the end so the thread count lands in every row.
set -euo pipefail
cd "$(dirname "$0")/.."
[ $# -ge 1 ] || { sed -n '2,9p' "$0"; exit 2; }
MODEL="$1"; THREADS="${2:-8}"
case "$THREADS" in ''|*[!0-9]*) echo "threads must be a number, got '$THREADS'" >&2; exit 2 ;; esac
ENGINE_ARGS="-c 4096 -t $THREADS --jinja --cache-ram 0"
[ "$THREADS" = 8 ] || echo "warning: -t $THREADS differs from the app's -t 8; not comparable with app runs" >&2
DIR=/data/local/tmp/fyp
BIN=vendor/llama.cpp/build-android/bin

adb shell "mkdir -p $DIR/bin $DIR/models"
adb push "$BIN"/llama-server "$BIN"/llama-cli "$BIN"/llama-bench "$BIN"/*.so "$DIR/bin/" >/dev/null
adb shell "chmod 755 $DIR/bin/llama-*"
NAME=$(basename "$MODEL")
adb shell "[ -f $DIR/models/$NAME ]" || adb push "$MODEL" "$DIR/models/" >/dev/null

# Keep the screen/CPU awake while plugged in or on Wi-Fi debugging; sleep stalls runs.
adb shell "svc power stayon true"
adb shell "pkill -f llama-server" || true
# `;` not `&&`: with `&&` the whole list is backgrounded in a subshell that keeps adb's
# stdout open, so adb never returns.
adb shell -n -T "cd $DIR; LD_LIBRARY_PATH=$DIR/bin setsid nohup ./bin/llama-server -m models/$NAME \
  --host 0.0.0.0 --port 8080 $ENGINE_ARGS > server.log 2>&1 < /dev/null &"
adb forward tcp:8080 tcp:8080
for i in $(seq 1 60); do curl -s localhost:8080/health | grep -q ok && break; sleep 1; done
curl -s localhost:8080/health; echo
echo "Device: $(adb shell getprop ro.product.model) | Android $(adb shell getprop ro.build.version.release)"
echo "Engine args: $ENGINE_ARGS"
echo "bench.runner flag: --engine-args '$ENGINE_ARGS'"
