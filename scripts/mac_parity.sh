#!/usr/bin/env bash
# Mac parity check for one GGUF: app engine (engine_cli) vs llama-server on the same requests.
# Usage: scripts/mac_parity.sh <model.gguf> <requests.jsonl> <out_dir>
set -euo pipefail
cd "$(dirname "$0")/.."
MODEL="$1"; REQ="$2"; OUT="$3"; ARGS="-c 4096 -ngl 99 --jinja --cache-ram 0"
# Not 8080: `adb forward tcp:8080` to the phone would answer instead of this server (REVIEW_2026-12-02 #11).
PORT="${PORT:-8091}"
curl -sf "http://127.0.0.1:$PORT/health" >/dev/null 2>&1 && { echo "port $PORT busy" >&2; exit 1; }
mkdir -p "$OUT"
E=~/Developer/fyp_bench/native/build-host/engine_cli
$E template "$MODEL" "$REQ" $ARGS > "$OUT/engine.prompts.jsonl" 2>"$OUT/engine.template.log"
$E chat "$MODEL" "$REQ" "$OUT/engine.chat.jsonl" $ARGS > "$OUT/engine.chat.log" 2>&1
vendor/llama.cpp/build-mac/bin/llama-server -m "$MODEL" $ARGS --port "$PORT" > "$OUT/server.log" 2>&1 &
PID=$!; trap 'kill $PID 2>/dev/null || true' EXIT
for i in $(seq 1 180); do curl -sf "http://127.0.0.1:$PORT/health" >/dev/null && break; sleep 1; done
python3 ~/Developer/fyp_bench/docs/parity-evidence/scripts/server_client.py "$REQ" "$OUT/server" "$PORT" > "$OUT/server.client.log" 2>&1
kill $PID; wait $PID 2>/dev/null || true
python3 -m bench.parity "$OUT/server.chat.jsonl" "$OUT/engine.chat.jsonl" | tee "$OUT/parity.txt" | tail -3
