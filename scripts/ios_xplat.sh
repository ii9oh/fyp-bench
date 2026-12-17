#!/usr/bin/env bash
# Copy of ios_reference.sh with OUT_DIR/OUT_SUFFIX (cross-platform accuracy runs on the iPhone llama-server).
# Usage: scripts/ios_reference.sh <iphone-ip> <spec> ...
#   spec = model_key:variant:method:bits:gguf:requests-kind(think|nothink):app-run-file|-[:extra runner args]
# The models must already be in the old app's Documents/models (devicectl copy to). One model per launch.
# Before each run: at least 120 s cooldown, then thermal_state 0 (nominal), like the app (DESIGN D16).
set -uo pipefail
cd "$(dirname "$0")/.."
source ~/myenv/bin/activate
IP="$1"; shift
BUNDLE=com.sohaibalamodi.fypbench
ENGINE="-c 4096 -ngl 99 --jinja --cache-ram 0"
log() { echo "[$(date '+%H:%M:%S')] $*"; }
thermal() { curl -s -m 5 "http://$IP:8081/metrics" | python -c 'import json,sys; print(json.load(sys.stdin)["thermal_state"])' 2>/dev/null; }

for spec in "$@"; do
  IFS=: read -r KEY VARIANT METHOD BITS GGUF KIND APPRUN EXTRA <<< "$spec"
  NAME=$(basename "$GGUF")
  OUT="${OUT_DIR:-results/raw}/ios-$KEY-$VARIANT${OUT_SUFFIX:-}.jsonl"
  log "$KEY $VARIANT: launch"
  xcrun devicectl device process launch --device SOHAIB --terminate-existing "$BUNDLE" --model "$NAME" >/dev/null 2>&1
  ok=0
  for i in $(seq 1 120); do curl -s -m 3 "http://$IP:8080/health" | grep -q ok && { ok=1; break; }; sleep 3; done
  [ "$ok" = 1 ] || { log "server did not come up for $KEY"; continue; }
  path=$(curl -s "http://$IP:8080/props" | python -c 'import json,sys; print(json.load(sys.stdin).get("model_path",""))')
  case "$path" in *"$NAME") ;; *) log "server reports $path, expected $NAME; skipping"; continue ;; esac
  sleep 120
  for i in $(seq 1 180); do [ "$(thermal)" = 0 ] && break; sleep 10; done
  log "$KEY $VARIANT: thermal $(thermal), running"
  IOSV="iOS $(curl -s "http://$IP:8081/metrics" | python -c 'import json,sys; print(json.load(sys.stdin)["ios_version"])')"
  KW=(); [ "$KIND" = nothink ] && KW=(--chat-template-kwargs '{"enable_thinking": false}')
  # shellcheck disable=SC2086
  python -m bench.runner --base-url "http://$IP:8080" --ios-monitor "http://$IP:8081" --platform ios \
    --device "iPhone 16 Pro" --os-version "$IOSV" --runtime llama.cpp --model "$KEY" --method "$METHOD" \
    --bits "$BITS" --variant "$VARIANT" --quant-file "$GGUF" ${KW[@]+"${KW[@]}"} --engine-args "$ENGINE" \
    --notes "llama-server reference (old FYPBench app) $(date +%F)" --out "$OUT" ${EXTRA:---limit 3} \
    > "results/logs/ref-ios-$KEY-$VARIANT.log" 2>&1 || log "runner exited non-zero for $KEY (see log)"
  log "$KEY $VARIANT: $(wc -l < "$OUT") rows"
  if [ "$APPRUN" != - ]; then
    python -m bench.parity "$OUT" "$APPRUN" | tail -3
  fi
done
