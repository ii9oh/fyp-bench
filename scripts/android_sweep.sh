#!/usr/bin/env bash
# llama-bench speed sweep on the Android phone (handoff §5 A1–A4, B).
# Usage: scripts/android_sweep.sh <stage> [model.gguf ...]
#   topo  core layout (max freq per CPU) to pick the big-core mask
#   a1    threads 2,4,6,8; big cores only (MASK, default 0xC0); prio 2; poll 0/50/100
#   a3    flash attention off/on at THREADS
#   a4    prompt batch sizes -ub 128,256,512 x -b 512,2048 at THREADS (pp512 only)
#   a5    KV cache f16 vs q8_0 (fa on) at THREADS
#   b     every given model at THREADS (compare quant types)
# Models default to the Llama 1B spike file. Phone plugged in, airplane mode, screen on.
# Results: results/speed/<date>-<stage>.md. With the emulator also attached, set ANDROID_SERIAL.
set -euo pipefail
cd "$(dirname "$0")/.."
[ $# -ge 1 ] || { sed -n '2,11p' "$0"; exit 2; }
STAGE="$1"; shift
MODELS=("$@"); [ ${#MODELS[@]} -gt 0 ] || MODELS=(models/spike/Llama-3.2-1B-Instruct-Q4_K_M.gguf)
THREADS="${THREADS:-8}"; MASK="${MASK:-0xC0}"; REPS="${REPS:-3}"
DIR=/data/local/tmp/fyp
BIN=vendor/llama.cpp/build-android/bin
OUT=results/speed; mkdir -p "$OUT"
TAG="$OUT/$(date +%Y%m%d-%H%M%S)-$STAGE"

need_phone() {  # wait up to 30 min for the phone (USB drop-outs happen); fail instead of logging empty runs
  local i
  for i in $(seq 1 120); do
    [ "$(adb get-state 2>/dev/null)" = device ] && return 0
    [ "$i" = 1 ] && echo "waiting for the phone..." >&2
    sleep 15
  done
  echo "phone not connected" >&2; exit 1
}

model() {
  need_phone
  [ "$(adb shell getprop ro.product.model | tr -d '\r')" != sdk_gphone64_arm64 ] || { echo "emulator, not the phone" >&2; exit 1; }
  adb shell "mkdir -p $DIR/bin $DIR/models"
  adb push "$BIN"/llama-bench "$BIN"/*.so "$DIR/bin/" >/dev/null
  adb shell "chmod 755 $DIR/bin/llama-bench"
  local m list=""
  for m in "${MODELS[@]}"; do
    adb shell "[ -f $DIR/models/$(basename "$m") ]" || adb push "$m" "$DIR/models/" >/dev/null
    list="$list${list:+,}models/$(basename "$m")"
  done
  echo "$list"
}

bench() {  # args passed to llama-bench; md to stdout and file
  local ms; ms=$(model) || exit 1
  adb shell "svc power stayon true"
  echo "# $STAGE: $*  (models $ms, $(date))" | tee -a "$TAG.md"
  adb shell "cd $DIR; LD_LIBRARY_PATH=bin ./bin/llama-bench -m $ms -r $REPS -o md $* 2>/dev/null" \
    | tee -a "$TAG.md"
  adb shell "cd $DIR; cat /sys/class/thermal/thermal_zone0/temp 2>/dev/null" | sed 's/^/soc_temp_mC: /' | tee -a "$TAG.md"
}

case "$STAGE" in
  topo)
    adb shell 'for c in /sys/devices/system/cpu/cpu[0-9]*; do echo "$(basename $c) $(cat $c/cpufreq/cpuinfo_max_freq)"; done'
    adb shell "grep -m1 Features /proc/cpuinfo" ;;
  a1)
    bench -p 128 -n 64 -t 2,4,6,8
    bench -p 128 -n 64 -t 2 -C "$MASK" --cpu-strict 1
    bench -p 128 -n 64 -t 8 --prio 2
    bench -p 128 -n 64 -t 8 --poll 0,50,100 ;;
  a3) bench -p 128 -n 64 -t "$THREADS" -fa off,on ;;
  a4) bench -p 512 -n 0 -t "$THREADS" -ub 128,256,512 -b 512,2048 ;;
  a5) bench -p 128 -n 64 -t "$THREADS" -fa on -ctk f16,q8_0 -ctv f16,q8_0 ;;
  b)  bench -p 128 -n 64 -t "$THREADS" ;;
  *)  echo "unknown stage $STAGE" >&2; exit 2 ;;
esac
echo "saved $TAG.md"
