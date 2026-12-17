#!/usr/bin/env bash
# One-shot status of a running benchmark: latest progress line, results so far,
# and whether the phone server is alive (Android via adb, iPhone via its metrics port).
# Usage: scripts/status.sh [log-file]      (default: newest file in results/logs/)
# Live view instead: tail -f results/logs/<run>.log
cd "$(dirname "$0")/.."
LOG="${1:-$(ls -t results/logs/*.log 2>/dev/null | head -1)}"
echo "== Progress ($LOG)"
grep '^\[' "$LOG" | tail -1
pgrep -f "bench.runner" >/dev/null && echo "runner: RUNNING" || echo "runner: not running (finished or stopped)"
tail -1 "$LOG" | grep -q "results ->" && echo "run complete"

if adb get-state >/dev/null 2>&1; then
  echo "== Android"
  adb shell "pidof llama-server >/dev/null && echo 'server: up' || echo 'server: DOWN'; \
    dumpsys battery | grep -E ' level:|temperature:|USB powered:'; \
    dumpsys thermalservice | grep 'Thermal Status:'"
fi
if [ -n "${IPHONE_IP:-}" ]; then
  echo "== iPhone"
  curl -s -m 3 "http://$IPHONE_IP:8081/metrics" || echo "metrics endpoint not reachable"
  echo
fi
