#!/usr/bin/env bash
# Build the FYPBench iOS app, install it, copy one GGUF model, and launch the server.
# Usage: scripts/ios_deploy.sh models/spike/Llama-3.2-1B-Instruct-Q4_K_M.gguf [device-name]
# Then: python -m bench.runner --platform ios --base-url http://<iphone-ip>:8080 \
#         --ios-monitor http://<iphone-ip>:8081 ...   (the IP is shown in the app)
# The phone must be unlocked for the launch step.
set -euo pipefail
cd "$(dirname "$0")/.."
MODEL="$1"; DEVICE="${2:-SOHAIB}"
BUNDLE=com.sohaibalamodi.fypbench
LC=vendor/llama.cpp
# DerivedData must live outside ~/Desktop: Desktop files carry extended attributes
# that make codesign fail ("resource fork, Finder information ... not allowed").
DERIVED="$HOME/Library/Developer/Xcode/DerivedData/FYPBench"

if [ ! -f "$LC/build-ios/tools/server/libllama-server-impl.a" ]; then
  cmake -S "$LC" -B "$LC/build-ios" -G Ninja -DCMAKE_BUILD_TYPE=Release \
    -DCMAKE_SYSTEM_NAME=iOS -DCMAKE_OSX_ARCHITECTURES=arm64 -DCMAKE_OSX_DEPLOYMENT_TARGET=17.0 \
    -DCMAKE_OSX_SYSROOT=iphoneos -DCMAKE_MACOSX_BUNDLE=OFF -DBUILD_SHARED_LIBS=OFF \
    -DGGML_METAL=ON -DGGML_METAL_EMBED_LIBRARY=ON -DGGML_OPENMP=OFF -DGGML_NATIVE=OFF \
    -DLLAMA_OPENSSL=OFF -DLLAMA_BUILD_TESTS=OFF -DLLAMA_BUILD_EXAMPLES=OFF -DLLAMA_BUILD_APP=OFF
  cmake --build "$LC/build-ios" --target llama-server-impl -j8
fi

UDID=$(xcrun devicectl device info details --device "$DEVICE" 2>/dev/null | awk '/udid:/ {print $3}')
(cd ios/FYPBench && xcodegen generate >/dev/null && xcodebuild -project FYPBench.xcodeproj \
  -scheme FYPBench -configuration Release -destination "platform=iOS,id=$UDID" \
  -derivedDataPath "$DERIVED" -allowProvisioningUpdates build -quiet)
xcrun devicectl device install app --device "$DEVICE" "$DERIVED/Build/Products/Release-iphoneos/FYPBench.app" >/dev/null

NAME=$(basename "$MODEL")
xcrun devicectl device copy to --device "$DEVICE" --domain-type appDataContainer \
  --domain-identifier "$BUNDLE" --source "$MODEL" --destination "Documents/models/$NAME" >/dev/null
xcrun devicectl device process launch --device "$DEVICE" --terminate-existing "$BUNDLE" --model "$NAME"
echo "Launched with $NAME — check the app screen for the endpoint IP."
