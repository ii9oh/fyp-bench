#!/usr/bin/env bash
# Build llama.cpp for the Mac (Metal) and cross-compile it for Android (arm64-v8a).
# Usage: scripts/build_llamacpp.sh [commit]   (default: the commit already checked out)
set -euo pipefail
cd "$(dirname "$0")/.."
NDK="${ANDROID_NDK:-$HOME/Library/Android/sdk/ndk/27.0.12077973}"
# CPU features of the target phone. OUKITEL C51 (Cortex-A75/A55) has dotprod but not i8mm;
# a Snapdragon 8-series phone would use armv8.6-a+dotprod+i8mm+fp16.
ANDROID_ARM_ARCH="${ANDROID_ARM_ARCH:-armv8.2-a+dotprod+fp16}"
LC=vendor/llama.cpp

[ -d "$LC" ] || git clone https://github.com/ggml-org/llama.cpp "$LC"
if [ "${1:-}" ]; then git -C "$LC" fetch --depth 1 origin "$1" && git -C "$LC" checkout "$1"; fi
echo "llama.cpp commit: $(git -C "$LC" rev-parse --short HEAD)"

cmake -S "$LC" -B "$LC/build-mac" -G Ninja -DCMAKE_BUILD_TYPE=Release \
  -DCMAKE_OSX_ARCHITECTURES=arm64 -DLLAMA_OPENSSL=OFF -DLLAMA_BUILD_TESTS=OFF
cmake --build "$LC/build-mac" -j8 --target \
  llama-server llama-cli llama-bench llama-quantize llama-imatrix llama-perplexity

cmake -S "$LC" -B "$LC/build-android" -G Ninja -DCMAKE_BUILD_TYPE=Release \
  -DCMAKE_TOOLCHAIN_FILE="$NDK/build/cmake/android.toolchain.cmake" \
  -DANDROID_ABI=arm64-v8a -DANDROID_PLATFORM=android-28 \
  -DGGML_NATIVE=OFF -DGGML_CPU_ARM_ARCH="$ANDROID_ARM_ARCH" \
  -DGGML_OPENMP=OFF -DGGML_LLAMAFILE=OFF -DLLAMA_OPENSSL=OFF -DLLAMA_BUILD_TESTS=OFF
cmake --build "$LC/build-android" -j8 --target llama-server llama-cli llama-bench
