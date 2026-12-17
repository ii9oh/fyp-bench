#!/bin/bash
# Toolkit cross-check: bench.flips report per model over all non-empty Mac files (read-only).
cd "$(dirname "$0")/../../.."
O=results/analysis/master_2026-12-08
run(){ m=$1; base=$2; files=(); for f in results/quant/acc/mac-$m-*.jsonl; do [ -s "$f" ] && files+=("$f"); done
  ~/myenv/bin/python3 -m bench.flips report "${files[@]}" --baseline "$base" --out "$O/flips_$m.md" 2>&1 | tail -1; }
run qwen3.5-2b results/quant/acc/mac-qwen3.5-2b-F16.jsonl
run llama-3.2-1b-instruct results/quant/acc/mac-llama-3.2-1b-instruct-F16.jsonl
run phi-4-mini-instruct results/quant/acc/mac-phi-4-mini-instruct-Q8_0-mc.jsonl
run gemma-4-e2b-it results/quant/acc/mac-gemma-4-e2b-it-Q8_0-cpu-mc.jsonl
run qwen3.5-4b results/quant/acc/mac-qwen3.5-4b-Q8_0-cpu-mc.jsonl
