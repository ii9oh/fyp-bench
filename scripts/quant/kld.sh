#!/usr/bin/env bash
# KL divergence of a quantized GGUF against the F16 master, per held-out text (Mac, Metal).
# Usage:
#   scripts/quant/kld.sh base                      # once: F16 logits for every data/quant/eval_*.txt
#   scripts/quant/kld.sh eval <model.gguf> [tag]   # appends one row per eval text to results/quant/kld.csv
# Only one model process at a time on the 8 GB Mac: stop llama-server first.
set -euo pipefail
cd "$(dirname "$0")/../.."
PPL=vendor/llama.cpp/build-mac/bin/llama-perplexity
MASTER=models/gguf/Qwen3.5-2B-F16.gguf
BASE=results/quant/base
CSV=results/quant/kld.csv
ARGS=(-c 512 -b 512 -ngl 99 -t 4 --chunks 6)
mkdir -p "$BASE" results/quant/logs

case "${1:-}" in
  base)
    for f in data/quant/eval_*.txt; do
      n=$(basename "$f" .txt)
      [ -f "$BASE/$n.kld" ] && continue
      echo "base $n"
      # Write to .part and rename only after "Final estimate", so an interrupted run never leaves a
      # truncated $n.kld that later runs would skip (REVIEW_2026-12-02 finding 9).
      rm -f "$BASE/$n.kld.part"
      caffeinate -i "$PPL" -m "$MASTER" -f "$f" "${ARGS[@]}" --kl-divergence-base "$BASE/$n.kld.part" \
        > "results/quant/logs/base-$n.log" 2>&1 || { tail -5 "results/quant/logs/base-$n.log"; exit 1; }
      { [ -s "$BASE/$n.kld.part" ] && grep "Final estimate" "results/quant/logs/base-$n.log"; } \
        || { echo "base $n: no complete base file; see results/quant/logs/base-$n.log" >&2
             tail -5 "results/quant/logs/base-$n.log"; exit 1; }
      mv "$BASE/$n.kld.part" "$BASE/$n.kld"
    done ;;
  eval)
    MODEL="$2"; TAG="${3:-$(basename "$MODEL" .gguf)}"
    bases=("$BASE"/*.kld)
    [ -f "${bases[0]}" ] || { echo "no $BASE/*.kld; run 'kld.sh base' first" >&2; exit 1; }
    [ -f "$CSV" ] || echo "tag,text,size_mib,mean_kld,kld_err,same_top_pct,ppl_ratio" > "$CSV"
    SIZE=$(( $(stat -f %z "$MODEL") / 1048576 ))
    # llama-perplexity exits 0 when it cannot read the base file, so check every field, and append the
    # tag's rows only after all texts succeeded (REVIEW_2026-12-02 finding 2).
    rows=()
    for b in "${bases[@]}"; do
      n=$(basename "$b" .kld); log="results/quant/logs/$TAG-$n.log"
      caffeinate -i "$PPL" -m "$MODEL" "${ARGS[@]}" --kl-divergence-base "$b" --kl-divergence > "$log" 2>&1 \
        || { tail -5 "$log"; exit 1; }
      kld=$(awk '/^Mean    KLD:/ {print $3","$5}' "$log")
      top=$(awk '/^Same top p:/ {print $4}' "$log")
      ratio=$(awk '/^Mean PPL\(Q\)\/PPL\(base\)/ {print $4}' "$log")
      row="$TAG,${n#eval_},$SIZE,$kld,$top,$ratio"
      case "$kld" in ?*,?*) ;; *) kld= ;; esac   # "mean," without an error term counts as missing
      if [ -z "$kld" ] || [ -z "$top" ] || [ -z "$ratio" ] || [ "$(printf '%s' "$row" | awk -F, '{print NF}')" != 7 ]; then
        echo "$TAG $n: no complete KLD summary in $log; nothing appended to $CSV" >&2; tail -5 "$log"; exit 1
      fi
      echo "$row"
      rows+=("$row")
    done
    printf '%s\n' "${rows[@]}" >> "$CSV" ;;
  *) sed -n '2,6p' "$0"; exit 2 ;;
esac
