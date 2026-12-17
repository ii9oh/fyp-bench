#!/usr/bin/env bash
# Push a plan, the requests files it names, and GGUF models to the FYP Bench app.
# Usage: scripts/app_push.sh <android|ios> <plan.json> [model.gguf ...]
#   Android: adb push to /sdcard/Android/data/<app id>/files/fyp_bench/   (ADB_SERIAL=... to pick a phone)
#   iOS:     xcrun devicectl copy to the app's Documents/fyp_bench/       (DEVICE=<name>, default SOHAIB)
# Requests files are looked up in the harness's requests/ (REQUESTS_DIR=... to override).
# Paths given on the command line or in REQUESTS_DIR are relative to the current directory.
# Models are checked against the plan's sha256 before pushing. Install and open the app once first.
# DRY_RUN=1 prints the device commands instead of running them.
set -euo pipefail
ROOT=$(cd "$(dirname "$0")/.." && pwd)
[ $# -ge 2 ] || { sed -n '2,9p' "$0"; exit 2; }
PLATFORM="$1"; PLAN="$2"; shift 2
APP_ID=com.sohaibalamodi.fypbenchapp
REQUESTS_DIR="${REQUESTS_DIR:-$ROOT/requests}"
DEVICE="${DEVICE:-SOHAIB}"
ANDROID_DIR="/sdcard/Android/data/$APP_ID/files/fyp_bench"
IOS_DIR="Documents/fyp_bench"
PY="${PYTHON:-python3}"

run() { if [ -n "${DRY_RUN:-}" ]; then echo "+ $*"; else "$@"; fi; }
adb_() { if [ -n "${ADB_SERIAL:-}" ]; then run adb -s "$ADB_SERIAL" "$@"; else run adb "$@"; fi; }
ios_copy() {  # ios_copy <local file> <path under Documents/fyp_bench>
  run xcrun devicectl device copy to --device "$DEVICE" --domain-type appDataContainer \
    --domain-identifier "$APP_ID" --source "$1" --destination "$IOS_DIR/$2" --quiet
}

case "$PLATFORM" in android|ios) ;; *) echo "platform must be android or ios" >&2; exit 2 ;; esac
[ -f "$PLAN" ] || { echo "no such plan: $PLAN" >&2; exit 1; }

# Requests file names one per line, then "<file>\t<sha256>" per job. Tabs and newlines, not
# spaces, separate fields so names with spaces survive; loops read line by line on fd 3
# (adb and devicectl would otherwise eat the loop's stdin).
REQUESTS=$("$PY" -c 'import json,sys; print("\n".join(sorted({j["requests"] for j in json.load(open(sys.argv[1]))["jobs"]})))' "$PLAN")
JOB_FILES=$("$PY" -c 'import json,sys; [print(j["file"] + "\t" + j["sha256"]) for j in json.load(open(sys.argv[1]))["jobs"]]' "$PLAN")
N_REQUESTS=0

while IFS= read -r r <&3; do
  [ -n "$r" ] || continue
  N_REQUESTS=$((N_REQUESTS + 1))
  [ -f "$REQUESTS_DIR/$r" ] || { echo "requests file missing: $REQUESTS_DIR/$r" >&2; exit 1; }
done 3<<<"$REQUESTS"
for m in "$@"; do
  [ -f "$m" ] || { echo "no such model: $m" >&2; exit 1; }
  want=$(awk -F'\t' -v f="$(basename "$m")" '$1 == f {print $2; exit}' <<<"$JOB_FILES")
  [ -n "$want" ] || { echo "$(basename "$m") is not a job file in $PLAN" >&2; exit 1; }
  got=$(shasum -a 256 "$m" | awk '{print $1}')
  awk -F'\t' -v f="$(basename "$m")" -v s="$got" '$1 == f && $2 != s {bad=1} END {exit bad}' <<<"$JOB_FILES" \
    || { echo "sha256 mismatch for $m: plan $want, file $got" >&2; exit 1; }
done

if [ "$PLATFORM" = android ]; then
  if [ -z "${DRY_RUN:-}" ]; then
    adb_ shell pm path "$APP_ID" >/dev/null || { echo "$APP_ID is not installed" >&2; exit 1; }
  fi
  adb_ shell mkdir -p "$ANDROID_DIR/requests" "$ANDROID_DIR/models" "$ANDROID_DIR/results"
  adb_ push "$PLAN" "$ANDROID_DIR/plan.json"
  while IFS= read -r r <&3; do
    [ -z "$r" ] || adb_ push "$REQUESTS_DIR/$r" "$ANDROID_DIR/requests/$r"
  done 3<<<"$REQUESTS"
  for m in "$@"; do
    name=$(basename "$m"); size=$(wc -c <"$m" | tr -d ' ')
    remote=""
    [ -z "${DRY_RUN:-}" ] && remote=$(adb_ shell "stat -c %s '$ANDROID_DIR/models/$name' 2>/dev/null" | tr -d '\r' || true)
    if [ "$remote" = "$size" ]; then echo "$name already on the phone"; else adb_ push "$m" "$ANDROID_DIR/models/$name"; fi
  done
else
  ios_copy "$PLAN" plan.json
  while IFS= read -r r <&3; do
    [ -z "$r" ] || ios_copy "$REQUESTS_DIR/$r" "requests/$r"
  done 3<<<"$REQUESTS"
  # devicectl skips files that have not changed.
  for m in "$@"; do ios_copy "$m" "models/$(basename "$m")"; done
fi

missing=$(awk -F'\t' '{print $1}' <<<"$JOB_FILES" | sort -u | while IFS= read -r f; do
  found=""; for m in "$@"; do [ "$(basename "$m")" = "$f" ] && found=1; done
  [ -n "$found" ] || echo "$f"; done)
echo "pushed $(basename "$PLAN"), $N_REQUESTS requests file(s), $# model(s) to $PLATFORM"
[ -z "$missing" ] || echo "not pushed this time (must already be on the device): $(tr '\n' ',' <<<"$missing" | sed 's/,$//; s/,/, /g')"
