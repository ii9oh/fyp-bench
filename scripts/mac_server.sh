#!/usr/bin/env bash
# Start llama-server on the Mac (Metal) for local checks. Keeps the Mac awake.
# Usage: scripts/mac_server.sh models/spike/Llama-3.2-1B-Instruct-Q4_K_M.gguf
set -euo pipefail
cd "$(dirname "$0")/.."
exec caffeinate -dims vendor/llama.cpp/build-mac/bin/llama-server -m "$1" \
  --host 127.0.0.1 --port 8080 -c 4096 --jinja -ngl 99 --cache-ram 0
