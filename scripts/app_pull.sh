#!/usr/bin/env bash
# Pull the FYP Bench app's results/ into results/app_inbox/ (the same place bench.receive writes).
# Usage: scripts/app_pull.sh <android|ios>
#   Android: adb pull from /sdcard/Android/data/<app id>/files/fyp_bench/results/   (ADB_SERIAL=...)
#   iOS:     xcrun devicectl copy from the app's Documents/fyp_bench/results/      (DEVICE=<name>, default SOHAIB)
# INBOX=... overrides the destination (relative to the current directory).
# Then: python -m bench.ingest_app results/app_inbox/<run_id>.jsonl
set -euo pipefail
ROOT=$(cd "$(dirname "$0")/.." && pwd)
[ $# -eq 1 ] || { sed -n '2,7p' "$0"; exit 2; }
PLATFORM="$1"
APP_ID=com.sohaibalamodi.fypbenchapp
DEVICE="${DEVICE:-SOHAIB}"
INBOX="${INBOX:-$ROOT/results/app_inbox}"
case "$PLATFORM" in android|ios) mkdir -p "$INBOX" ;; esac

case "$PLATFORM" in
  android)
    ADB=(adb); [ -n "${ADB_SERIAL:-}" ] && ADB=(adb -s "$ADB_SERIAL")
    SRC="/sdcard/Android/data/$APP_ID/files/fyp_bench/results"
    FILES=$("${ADB[@]}" shell "ls '$SRC'" | tr -d '\r')
    [ -n "$FILES" ] || { echo "no results on the phone ($SRC)"; exit 0; }
    for f in $FILES; do "${ADB[@]}" pull "$SRC/$f" "$INBOX/$f" >/dev/null; done
    ;;
  ios)
    # devicectl copies the directory; flatten whatever layout it produces into the inbox.
    TMP=$(mktemp -d); trap 'rm -rf "$TMP"' EXIT
    xcrun devicectl device copy from --device "$DEVICE" --domain-type appDataContainer \
      --domain-identifier "$APP_ID" --source Documents/fyp_bench/results --destination "$TMP" --quiet
    FILES=$(cd "$TMP" && find . -type f ! -name '.*' -exec basename {} \;)
    [ -n "$FILES" ] || { echo "no results on the phone"; exit 0; }
    find "$TMP" -type f ! -name '.*' -exec cp {} "$INBOX/" \;
    ;;
  *) echo "platform must be android or ios" >&2; exit 2 ;;
esac
echo "pulled into $INBOX:"
for f in $FILES; do printf '  %-70s %s lines\n' "$f" "$(wc -l <"$INBOX/$f" | tr -d ' ')"; done
