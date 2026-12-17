#!/usr/bin/env bash
# Regenerate the whole W1 master analysis from results/ (read-only) in the fixed order:
#   foundation tests -> inventory -> calibration checks -> RQ1 -> RQ2 -> RQ3 -> Extras -> guidance (W3a) -> cross-section consistency -> assembly.
# Writes only results/analysis/master_final/, results/figures/final/ and results/analysis/MASTER_ANALYSIS.md.
# It never runs a model, llama.cpp binary, adb, xcrun or flutter.
# Usage (from anywhere): bash "fyp-bench/scripts/analysis/final/run_all.sh"
set -euo pipefail
cd "$(dirname "$0")/../../.."   # fyp-bench/
PY="${PY:-$HOME/myenv/bin/python3}"
export PYTHONDONTWRITEBYTECODE=1   # no __pycache__ next to the frozen tools
F=scripts/analysis/final
echo "== foundation tests";  "$PY" -m pytest -p no:cacheprovider "$F/test_common.py" -q
for s in inventory calib_checks rq1 rq2 rq3 extras guidance; do
  echo "== $s.py"
  "$PY" "$F/$s.py" > /dev/null
done
echo "== consistency.py";    "$PY" "$F/consistency.py"
echo "== assemble.py";       "$PY" "$F/assemble.py"
