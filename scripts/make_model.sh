#!/usr/bin/env bash
# Download a HF model at a pinned revision, convert it to an F16 GGUF master, delete the
# safetensors (re-downloadable from the pinned revision), and quantize the requested types.
# Usage: scripts/make_model.sh <hf_repo> <short_name> <TYPE>...   e.g. microsoft/Phi-4-mini-instruct Phi-4-mini-instruct Q4_K_M
# CONVERT_PY overrides the converter Python (Gemma 4 needs ~/venvs/llama-convert-tf5, transformers 5).
# EXCLUDE='original/*' skips files not needed for conversion (e.g. Meta's .pth copies).
set -euo pipefail
cd "$(dirname "$0")/.."
REPO="$1"; NAME="$2"; shift 2
HF=models/hf/$NAME; OUT=models/gguf
mkdir -p models/hf "$OUT" results/logs
REV=$(python3 -c "from huggingface_hub import HfApi; print(HfApi().model_info('$REPO').sha)")
echo "$REV" > "models/hf/$NAME.revision"
echo "== download $REPO @ $REV"
# Retry: on a slow or flaky connection hf download can stall or fail; it resumes partial files.
for attempt in $(seq 1 30); do
  if HF_HUB_DISABLE_XET=1 HF_HUB_DOWNLOAD_TIMEOUT=60 hf download "$REPO" --revision "$REV" --local-dir "$HF" ${EXCLUDE:+--exclude "$EXCLUDE"} >/dev/null; then break; fi
  echo "download attempt $attempt failed; retrying in 30 s"; sleep 30
  [ "$attempt" = 30 ] && { echo "download failed"; exit 1; }
done
# hf download can exit 0 after a dropped connection (seen 2026-12-04): check every file is complete first
python3 - "$REPO" "$REV" "$HF" <<'PY' || { echo "download incomplete"; exit 1; }
import os, sys
from huggingface_hub import HfApi
repo, rev, d = sys.argv[1:]
bad = [s.rfilename for s in HfApi().model_info(repo, revision=rev, files_metadata=True).siblings
       if s.rfilename.endswith((".safetensors", ".json")) and not s.rfilename.startswith("original/")
       and (not os.path.exists(os.path.join(d, s.rfilename)) or os.path.getsize(os.path.join(d, s.rfilename)) != s.size)]
print("incomplete:", bad) if bad else None
sys.exit(1 if bad else 0)
PY
echo "== convert to F16"
"${CONVERT_PY:-$HOME/venvs/llama-convert/bin/python}" vendor/llama.cpp/convert_hf_to_gguf.py "$HF" --outtype f16 --outfile "$OUT/$NAME-F16.gguf" \
  > "results/logs/convert-$NAME.log" 2>&1 || { tail -5 "results/logs/convert-$NAME.log"; exit 1; }
rm -rf "$HF"
for T in "$@"; do
  echo "== quantize $T"
  vendor/llama.cpp/build-mac/bin/llama-quantize "$OUT/$NAME-F16.gguf" "$OUT/$NAME-$T.gguf" "$T" \
    > "results/logs/quantize-$NAME-$T.log" 2>&1 || { tail -5 "results/logs/quantize-$NAME-$T.log"; exit 1; }
  shasum -a 256 "$OUT/$NAME-$T.gguf"
done
echo "== done ($REPO @ $REV)"
