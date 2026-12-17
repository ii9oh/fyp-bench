# flutter-native

## Recommendation: (c) prebuilt native libraries, built by our own CMake wrapper and scripts
- **Android:** one self-contained `libfyp_engine.so`, with llama/ggml/common linked in statically, placed in `jniLibs/arm64-v8a`. Load it with `DynamicLibrary.open('libfyp_engine.so')`.
- **iOS:** two static archives, `libfyp_engine.a` (pulled in whole with `-force_load`) and `libllama_all.a` (merged with libtool). Both are linked into the Runner binary, and Dart reaches them with `DynamicLibrary.process()` (or `.executable()`).
- **Bindings:** written by hand with `lookupFunction`. No ffigen or build_runner, which fits the owner's no-codegen rule.

### Facts checked on this machine
- Flutter is 3.44.4 stable (Dart 3.12.2), from `/Users/sohaib/fvm/versions/3.44.4`. `flutter config` shows `enable-native-assets: (Not set)`.
- **Native assets are stable and on by default in 3.44.** In `packages/flutter_tools/lib/src/features.dart:197-204`, `nativeAssets` has `stable: FeatureChannelSetting(available: true, enabledByDefault: true)`. Flutter pins `hooks 1.0.2`, `code_assets 1.0.0` and `hooks_runner 1.1.1`.
- **Native assets only link dynamically.** `isolated/native_assets/targets.dart:239` sets `linkModePreference: LinkModePreference.dynamic`, and the iOS, Android and macOS code throws `Unsupported asset link mode` for anything else. On iOS, each dylib is wrapped in a `.framework` and codesigned inside the project `build/` directory (`ios/native_assets.dart:77-144`).
- **Swift Package Manager is on by default on stable 3.44** (`features.dart:215-222`). The `plugin_ffi` template only ships a podspec, so Flutter warns "does not have Swift Package Manager support" (`macos/darwin_dependency_management.dart:475`) and falls back to CocoaPods. CocoaPods 1.16.2 and xcodegen are installed.
- **Packages:**
  - `native_toolchain_c` (0.17.2 in pub-cache, 0.19.5 on pub.dev) cannot drive a CMake project.
  - `native_toolchain_cmake` 0.3.2 is a third-party package (rainyl). Its README says "Status: Experimental". It picks the newest NDK (28.2) unless `user_defines.android.ndk_version` is set.
  - Hooks only see an allowlisted environment (`PATH`, `HOME`, `ANDROID_HOME`, `ANDROID_NDK*`, `TMP*`; see `hooks_runner-1.1.1/.../build_runner.dart:588-620`).
- **Flutter defaults:** `flutter.ndkVersion = "28.2.13676358"`, `minSdkVersion = 24`, `compileSdk = 36`, AGP template 9.0.1. The Runner template sets iOS deployment target 13.0 and does not set `DEAD_CODE_STRIPPING` (Xcode's default is NO, per `Ld.xcspec`). Xcode's default for application targets is `STRIP_STYLE = all` (`ProductTypes.xcspec:39`).
- **Desktop is iCloud Drive (File Provider).** `~/Desktop` carries `com.apple.file-provider-domain-id: com.apple.CloudDocs...`. Flutter's `removeExtendedAttributes` (`ios/mac.dart:740-770`) only strips `com.apple.FinderInfo` and `com.apple.provenance`, and iOS builds go to `<project>/build/ios` (BUILD_DIR). `flutter config --build-dir` must be a relative path and applies globally, so it is not a fix.
- **llama.cpp checkout:** `fyp-bench/vendor/llama.cpp` is at commit `5e03bdd8700948b9c41c54dd1b00f28a2aebc03f` (tag `b11434`).
  - The earlier `build-android` was `BUILD_SHARED_LIBS=ON, GGML_OPENMP=OFF, GGML_CPU_ARM_ARCH=armv8.2-a+dotprod+fp16, KLEIDIAI=OFF`. Its libraries use 4 KB page alignment (`LOAD ... 0x1000`), have no `libc++_shared` (so `c++_static` is in use), and are about 4 MB of text for libllama once stripped (40 MB unstripped).
  - The earlier `build-ios` was static, `GGML_METAL=ON, METAL_EMBED_LIBRARY=ON, GGML_BLAS=ON` (Apple default), `OPENMP=OFF`.
  - Both used `~/myenv` cmake 4.4.4 with Ninja.
  - The Android SDK also has cmake 3.22.1 and NDKs 26.3, 27.0 and 28.2.
- **`examples/llama.android`** builds through Gradle `externalNativeBuild` with `add_subdirectory(llama.cpp)`. It forces `-DCMAKE_BUILD_TYPE=Release`, `BUILD_SHARED_LIBS=ON`, `GGML_BACKEND_DL=ON`, `GGML_CPU_ALL_VARIANTS=ON` and OpenMP+KleidiAI on arm64, with NDK 29, minSdk 33 and CMake 3.31.6. Those flags differ from the study's baseline flags.
- **The Python runner** calls llama-server `/v1/chat/completions` with `--jinja`, a `grammar` (GBNF for multiple choice), `seed: 0` and `chat_template_kwargs`. To render the same prompts and sample the same way, engine.cpp must link **llama-common** (`common_chat_templates_*` and `common_sampler`), not just `llama.h`.
- **Embedded Metal:** `GGML_METAL_EMBED_LIBRARY` puts the `.metal` **source** into `__DATA,__ggml_metallib` via `.incbin`, and it is compiled at runtime (`ggml-metal-device.m:352`, `newLibraryWithSource`). No `.metallib` needs bundling, but the first context init pays shader-compile time, so log load time separately and discard a warm-up item.
- **PIC:** llama.cpp only sets `POSITION_INDEPENDENT_CODE` when `BUILD_SHARED_LIBS` is on (`src/CMakeLists.txt:72`, `ggml/src/CMakeLists.txt:628`). Linking the static libs into a shared library therefore needs `CMAKE_POSITION_INDEPENDENT_CODE ON`.
- `LLAMA_SUBPROCESS` already defaults to OFF on iOS and Android.
- **Owner's current repo** (`Nuvai-CRM-App`) uses a pub `workspace:` with `resolution: workspace` and `.flutter-version` 3.44.4. `apps/mobile/ios` has no Podfile (SPM only), and it has no native code of its own.

### Comparison
| | (a) `plugin_ffi` local plugin | (b) native assets (`hook/build.dart`) | (c) prebuilt, recommended |
|---|---|---|---|
| Android | Gradle `externalNativeBuild` CMake. **Debug variant compiles llama.cpp at -O0** unless `-DCMAKE_BUILD_TYPE=Release` is forced. Rebuilds per variant and after every clean. Uses the app's `ndkVersion` (28.2), which is not the baseline's 27. | Hook drives CMake through the experimental `native_toolchain_cmake`. Flutter packages the `.so`. Cached by hook dependency hash. | Script builds once with the exact baseline flags. `.so` goes in `jniLibs`. No Gradle native build. |
| iOS | A podspec cannot run CMake, so you vendor a prebuilt xcframework anyway (which is just (c) inside a pod). Brings CocoaPods into an SPM-default app and triggers the SPM warning. | **Dynamic only.** The dylib becomes a `.framework` that Flutter codesigns in `build/`, which is exposed to the iCloud xattr problem. A hook running from Xcode may not have `~/myenv/bin` on `PATH`. | Static `.a` linked into Runner, so there is nothing extra to embed or codesign. Needs `-force_load` and `STRIP_STYLE=non-global`. |
| Dart side | `DynamicLibrary.open('x.framework/x')` / `open('libx.so')` | `@Native` and no library loading | `open('libfyp_engine.so')` on Android, `DynamicLibrary.process()` on iOS |
| Reproducibility (same flags as the CLI baseline) | weak (Gradle and NDK defaults leak in) | medium | **strong: one script with explicit flags and the commit compiled into the binary** |
| Iteration speed | slow (llama.cpp recompiled inside Gradle) | medium | fast (native rebuilt only when engine.cpp or the commit changes) |

**Why (c):**
- It is the only option where the native build is identical on both phones and identical to the earlier llama-server baseline (NDK 27, armv8.2-a+dotprod+fp16, OpenMP off, static Metal with embedded library).
- It adds no CocoaPods and no experimental package.
- It avoids the Gradle Debug-build trap.
- iOS ends up with a single binary and nothing extra to codesign.

**Keep (b) as the fallback** if a native-assets workflow is wanted later. That means `native_toolchain_cmake` with `user_defines: android: ndk_version: 27.0.12077973` and an absolute cmake path.

### Exact file layout
The real project directory must be outside iCloud: `~/Developer/fyp_bench_app`. Do not symlink it into Desktop. If the outputs also live outside iCloud, iCloud does not sync GBs of build output and GGUF files.
```
~/Developer/fyp_bench_app/
  .flutter-version                 # 3.44.4 (house pin)
  pubspec.yaml  l10n.yaml  analysis_options.yaml
  third_party/llama.cpp/           # git submodule pinned at 5e03bdd8700948b9c41c54dd1b00f28a2aebc03f (b11434)
  native/
    CMakeLists.txt                 # wraps llama.cpp + engine
    engine.h                       # C ABI (extern "C")
    engine.cpp                     # load / generate (common_chat_templates + common_sampler + grammar) / free / metrics
    exports.map                    # Android version script: { global: fyp_*; local: *; };
    build_android.sh  build_ios.sh
    build-android/ build-ios/      # gitignored CMake build dirs
    out/ios/libfyp_engine.a  out/ios/libllama_all.a           # gitignored
    out/android/libfyp_engine.unstripped.so                   # gitignored, kept for symbolication
  android/app/src/main/jniLibs/arm64-v8a/libfyp_engine.so     # produced by build_android.sh, gitignored
  android/app/build.gradle.kts     # minSdk = 28; defaultConfig { ndk { abiFilters += listOf("arm64-v8a") } }
  ios/Flutter/Native.xcconfig      # #include-d from Debug.xcconfig and Release.xcconfig
  ios/Runner/Runner.entitlements   # increased-memory-limit
  lib/core/ffi/engine_library.dart     # DynamicLibrary selection
  lib/core/ffi/engine_bindings.dart    # hand-written typedefs + lookupFunction (no ffigen)
  lib/core/ffi/engine_worker.dart      # long-lived worker isolate + message protocol
  lib/features/bench/...               # one screen, Riverpod Notifier/AsyncNotifier per house style
```

### native/CMakeLists.txt (essentials)
```cmake
cmake_minimum_required(VERSION 3.22)
project(fyp_engine C CXX)
set(CMAKE_CXX_STANDARD 17)
set(CMAKE_POSITION_INDEPENDENT_CODE ON)          # static llama/ggml going into a .so
set(LLAMA_DIR "${CMAKE_CURRENT_SOURCE_DIR}/../third_party/llama.cpp" CACHE PATH "")
set(BUILD_SHARED_LIBS OFF CACHE BOOL "" FORCE)
set(LLAMA_BUILD_COMMON ON CACHE BOOL "" FORCE)   # needed for jinja chat templates + common_sampler (parity with llama-server --jinja)
foreach(o LLAMA_BUILD_TESTS LLAMA_BUILD_TOOLS LLAMA_BUILD_EXAMPLES LLAMA_BUILD_SERVER LLAMA_BUILD_APP LLAMA_OPENSSL)
  set(${o} OFF CACHE BOOL "" FORCE)
endforeach()
add_subdirectory(${LLAMA_DIR} llama EXCLUDE_FROM_ALL)
if(ANDROID)
  add_library(fyp_engine SHARED engine.cpp)
  target_link_libraries(fyp_engine PRIVATE llama-common llama log)
  target_link_options(fyp_engine PRIVATE -Wl,-z,max-page-size=16384 -Wl,--exclude-libs,ALL
      -Wl,--gc-sections -Wl,--version-script=${CMAKE_CURRENT_SOURCE_DIR}/exports.map)
else()
  add_library(fyp_engine STATIC engine.cpp)
  target_link_libraries(fyp_engine PRIVATE llama-common llama)
endif()
target_compile_definitions(fyp_engine PRIVATE FYP_LLAMA_COMMIT="${FYP_LLAMA_COMMIT}" FYP_BUILD_FLAGS="${FYP_BUILD_FLAGS}")
```
In `engine.h`, every export uses `#define FYP_API extern "C" __attribute__((visibility("default"), used))`. Suggested API:
- `fyp_engine_info()` returns a JSON string with the commit, flags and registered backends, written into every results JSONL header.
- `fyp_engine_load(path, n_ctx, n_threads, n_gpu_layers)` returns a handle or null, with the error available through `fyp_last_error()`.
- `fyp_engine_generate(h, request_json, const int32_t* cancel, void(*on_progress)(int32_t))` returns a malloc'd result JSON containing text, prompt/gen tokens and t_load/t_prompt/t_gen in ms.
- `fyp_string_free(char*)` and `fyp_engine_free(h)`.
- `fyp_mem_footprint()`: iOS uses `task_info(TASK_VM_INFO).phys_footprint` plus `os_proc_available_memory()`; Android reads VmRSS/VmHWM from `/proc/self/status`.

### build_android.sh
```bash
set -euo pipefail; cd "$(dirname "$0")"
NDK=$HOME/Library/Android/sdk/ndk/27.0.12077973; CMAKE=$HOME/myenv/bin/cmake; NINJA=$HOME/myenv/bin/ninja
LLAMA_DIR=${LLAMA_DIR:-$PWD/../third_party/llama.cpp}; COMMIT=$(git -C "$LLAMA_DIR" rev-parse --short HEAD)
FLAGS="GGML_NATIVE=OFF;GGML_CPU_ARM_ARCH=armv8.2-a+dotprod+fp16;GGML_OPENMP=OFF;GGML_LLAMAFILE=OFF;GGML_CPU_KLEIDIAI=OFF"
$CMAKE -S . -B build-android -G Ninja -DCMAKE_MAKE_PROGRAM=$NINJA -DCMAKE_BUILD_TYPE=Release \
  -DCMAKE_TOOLCHAIN_FILE=$NDK/build/cmake/android.toolchain.cmake -DANDROID_ABI=arm64-v8a \
  -DANDROID_PLATFORM=android-28 -DANDROID_STL=c++_static -DLLAMA_DIR="$LLAMA_DIR" \
  -DGGML_NATIVE=OFF -DGGML_CPU_ARM_ARCH=armv8.2-a+dotprod+fp16 -DGGML_OPENMP=OFF -DGGML_LLAMAFILE=OFF \
  -DGGML_CPU_KLEIDIAI=OFF -DLLAMA_OPENSSL=OFF -DFYP_LLAMA_COMMIT=$COMMIT -DFYP_BUILD_FLAGS="$FLAGS"
$CMAKE --build build-android --target fyp_engine -j8
mkdir -p out/android ../android/app/src/main/jniLibs/arm64-v8a
cp build-android/libfyp_engine.so out/android/libfyp_engine.unstripped.so
$NDK/toolchains/llvm/prebuilt/darwin-x86_64/bin/llvm-strip --strip-unneeded \
  -o ../android/app/src/main/jniLibs/arm64-v8a/libfyp_engine.so build-android/libfyp_engine.so
```
Verify with:
- `llvm-nm -D --defined-only libfyp_engine.so | grep fyp_`: only `fyp_*` should be exported.
- `llvm-readelf -l`: LOAD alignment should be `0x4000`.
- `llvm-readelf -d`: NEEDED should only list libc/libm/libdl/liblog, with no libc++_shared.
- After `flutter build apk --release --target-platform android-arm64`, run `unzip -lv app-release.apk | grep libfyp_engine`. It should show **Stored** (uncompressed).

### build_ios.sh
```bash
set -euo pipefail; cd "$(dirname "$0")"
CMAKE=$HOME/myenv/bin/cmake; NINJA=$HOME/myenv/bin/ninja
LLAMA_DIR=${LLAMA_DIR:-$PWD/../third_party/llama.cpp}; COMMIT=$(git -C "$LLAMA_DIR" rev-parse --short HEAD)
$CMAKE -S . -B build-ios -G Ninja -DCMAKE_MAKE_PROGRAM=$NINJA -DCMAKE_BUILD_TYPE=Release \
  -DCMAKE_SYSTEM_NAME=iOS -DCMAKE_OSX_ARCHITECTURES=arm64 -DCMAKE_OSX_DEPLOYMENT_TARGET=17.0 \
  -DCMAKE_OSX_SYSROOT=iphoneos -DCMAKE_MACOSX_BUNDLE=OFF -DLLAMA_DIR="$LLAMA_DIR" \
  -DGGML_METAL=ON -DGGML_METAL_EMBED_LIBRARY=ON -DGGML_BLAS=ON -DGGML_OPENMP=OFF -DGGML_NATIVE=OFF \
  -DLLAMA_OPENSSL=OFF -DFYP_LLAMA_COMMIT=$COMMIT -DFYP_BUILD_FLAGS="GGML_METAL=ON;EMBED=ON;BLAS=ON;OPENMP=OFF"
$CMAKE --build build-ios --target fyp_engine -j8
mkdir -p out/ios && cp build-ios/libfyp_engine.a out/ios/
libtool -static -o out/ios/libllama_all.a $(find build-ios/llama -name '*.a')
```
`GGML_BLAS=ON` is set explicitly to match the earlier iOS build (it was the Apple default). Record it in the run metadata.

**ios/Flutter/Native.xcconfig**, added with `#include "Native.xcconfig"` to both `Debug.xcconfig` and `Release.xcconfig` (Profile uses Release):
```
FYP_NATIVE = $(PROJECT_DIR)/../native/out/ios
OTHER_LDFLAGS = $(inherited) -force_load $(FYP_NATIVE)/libfyp_engine.a $(FYP_NATIVE)/libllama_all.a -lc++ -framework Metal -framework MetalKit -framework Foundation -framework Accelerate
STRIP_STYLE = non-global
DEAD_CODE_STRIPPING = NO
CODE_SIGN_ENTITLEMENTS = Runner/Runner.entitlements
DEVELOPMENT_TEAM = LH6KSW2982
```
- Set `IPHONEOS_DEPLOYMENT_TARGET = 17.0` in all three configurations of `Runner.xcodeproj` (the template says 13.0). If a Podfile ever appears, also set `platform :ios, '17.0'` there.
- `Runner.entitlements` should contain only `com.apple.developer.kernel.increased-memory-limit = true`. `extended-virtual-addressing` is rejected for this team, so leave it out.
- Check at runtime that the entitlement took effect by logging `os_proc_available_memory()` at app start.

**Why `-force_load`, strip style and dead stripping matter on iOS:**
- Nothing in Runner references `fyp_*`, so without `-force_load` the linker never loads `engine.o` from the archive.
- With `STRIP_STYLE=all`, the release strip removes global symbols, so `lookupFunction` fails in Release and IPA builds only. `non-global` keeps them.
- `-dead_strip` in an executable does not keep unreferenced globals unless `-export_dynamic` is passed. Keep `DEAD_CODE_STRIPPING=NO` (already Xcode's default), or add `-Wl,-exported_symbol,_fyp_*`. This is an ld64 behaviour I am confident of but did not test here; the `nm` check below confirms it.
- `libllama_all.a` is linked without `-force_load`, so only objects it actually needs are pulled in. The Metal and BLAS backends are still pulled in because `ggml-backend-reg.cpp` references them under `GGML_USE_METAL`/`GGML_USE_BLAS`, and the embedded metallib symbols are referenced from `ggml-metal-device.m`.
- Verify after `flutter build ios --release` with `nm -gU build/ios/iphoneos/Runner.app/Runner | grep fyp_` or `xcrun dyld_info -exports`.

### Dart loading (hand-written, no codegen)
```dart
final DynamicLibrary engineLib = Platform.isAndroid
    ? DynamicLibrary.open('libfyp_engine.so')
    : DynamicLibrary.process();
```

### Build order
1. `git submodule add https://github.com/ggml-org/llama.cpp third_party/llama.cpp`, then `git -C third_party/llama.cpp checkout 5e03bdd8700948b9c41c54dd1b00f28a2aebc03f`.
2. Run `native/build_android.sh` and `native/build_ios.sh`. Re-run them only when engine.cpp or the commit changes; `flutter clean` does not touch `native/out`.
3. For Android: `fvm flutter build apk --release --target-platform android-arm64`, then `adb install`.
4. Copy models outside the app package: `adb push model.gguf /sdcard/Android/data/<appId>/files/models/` (the app reads it through `getExternalStorageDirectory` with no permission needed). On iOS, use `xcrun devicectl device copy to --domain-type appDataContainer ... Documents/models/` as `ios_deploy.sh` already does, with `UIFileSharingEnabled`.
5. For iOS: `fvm flutter build ios --release`, or `flutter run --release -d <udid>`. Because the project is outside iCloud, codesign has no File Provider xattrs to trip on.

### Android packaging and app size
- With minSdk 28, AGP's default `useLegacyPackaging=false` stores the `.so` uncompressed and page-aligned and loads it straight from the APK. Do **not** set `android:extractNativeLibs`.
- `abiFilters arm64-v8a` keeps only one ABI (libflutter included).
- The app's `ndkVersion` (Flutter default 28.2) is only used to strip the prebuilt `.so`. That is harmless, and the engine stays compiled with NDK 27 for parity with the baseline.
- Expected size: stripped `libfyp_engine.so` about 8–15 MB, plus about 6–10 MB added to the iOS Runner binary (embedded Metal source about 1 MB). These are estimates from the existing unstripped outputs (libllama text about 4 MB, ggml-base 7 MB, ggml-cpu 4.8 MB, common 83 MB unstripped).
- GGUF files are never bundled.

### Running long blocking FFI calls off the UI isolate
- **One long-lived worker isolate** (`Isolate.spawn` with a `SendPort`/`ReceivePort` handshake) owns the model handle for the whole run:
  - The UI side sends `load`, `runItem` and `dispose` commands.
  - The worker replies per item with result JSON plus timings.
  - `Isolate.run` per item is wrong here: it would reload the model every time and the handle would not survive between calls.
  - The UI should only ever see the handle as an int address, if at all.
- **Per-token progress (optional):**
  - Create a `NativeCallable<Void Function(Int32)>.listener(onProgress)` **on the UI isolate**.
  - Pass `callable.nativeFunction.address` (an int) to the worker, which passes `Pointer.fromAddress` to C. C calls it from the worker thread and the message is posted to the UI isolate's event loop.
  - Do not create the listener in the worker: its event loop is blocked during the FFI call, so callbacks would only arrive after the call returns.
  - `close()` the callable when done.
- **Cancel:** a `calloc<Int32>()` flag owned by the UI. Pass its address to C, which polls it per token (or wires it to the llama abort callback).
- Item-level progress messages are enough for the UI. Throttle per-token updates.
- `Isolate.run` is fine for one-off jobs such as hashing or parsing the JSONL items or building the export.

### Other notes
- Run benchmarks in `--release` or `--profile`. The native code is always Release, but debug Dart adds JIT and UI overhead.
- Log Metal shader compile time inside the first load and use one warm-up item. The Metal shader cache persists after the first launch, so the first launch should be reported separately.
- Device metrics that FFI cannot reach:
  - Android: `BatteryManager.BATTERY_PROPERTY_CURRENT_NOW` / `CAPACITY` and `PowerManager.currentThermalStatus` (API 29+).
  - iOS: `ProcessInfo.thermalState`, `UIDevice.batteryLevel` and `isIdleTimerDisabled`.
  - These need a small MethodChannel (Kotlin/Swift) or existing plugins. Memory can come from FFI.

## Key rules
- Use approach (c): prebuilt artifacts built by native/build_android.sh and native/build_ios.sh from one native/CMakeLists.txt that does add_subdirectory(llama.cpp); no plugin_ffi package and no hook/build.dart.
- Android: a single libfyp_engine.so (BUILD_SHARED_LIBS=OFF for llama/ggml/common, engine SHARED, ANDROID_STL=c++_static, CMAKE_POSITION_INDEPENDENT_CODE ON, -Wl,-z,max-page-size=16384, --exclude-libs,ALL plus a version script exporting only fyp_*). Copy it to android/app/src/main/jniLibs/arm64-v8a/ and load it with DynamicLibrary.open('libfyp_engine.so'). Do not set extractNativeLibs.
- Android build flags must match the baseline exactly: NDK 27.0.12077973, android-28, GGML_NATIVE=OFF, GGML_CPU_ARM_ARCH=armv8.2-a+dotprod+fp16, GGML_OPENMP=OFF, GGML_LLAMAFILE=OFF, GGML_CPU_KLEIDIAI=OFF, LLAMA_OPENSSL=OFF, Release, llama.cpp commit 5e03bdd (b11434).
- iOS: libfyp_engine.a linked with -force_load, plus libllama_all.a (libtool-merged) and -lc++ -framework Metal -framework MetalKit -framework Foundation -framework Accelerate, set in ios/Flutter/Native.xcconfig included from Debug.xcconfig and Release.xcconfig. Load with DynamicLibrary.process().
- iOS Release builds need STRIP_STYLE = non-global (Xcode's default for apps is 'all', which strips the fyp_* globals) and DEAD_CODE_STRIPPING = NO (or -Wl,-exported_symbol,_fyp_*). Verify with nm -gU Runner.app/Runner | grep fyp_.
- iOS build flags: CMAKE_SYSTEM_NAME=iOS, arm64, deployment target 17.0, sysroot iphoneos, BUILD_SHARED_LIBS=OFF, GGML_METAL=ON, GGML_METAL_EMBED_LIBRARY=ON, GGML_BLAS=ON (explicit, matches the earlier build), GGML_OPENMP=OFF. Set IPHONEOS_DEPLOYMENT_TARGET=17.0 in Runner.xcodeproj.
- The Flutter project must physically live outside iCloud-synced ~/Desktop (e.g. ~/Developer/fyp_bench_app). Flutter puts iOS BUILD_DIR in <project>/build and only strips FinderInfo/provenance xattrs, and --build-dir must be relative and is global.
- Link llama-common (LLAMA_BUILD_COMMON=ON) so engine.cpp can use common_chat_templates (jinja, enable_thinking) and common_sampler with the GBNF grammar and seed 0, giving prompt and sampling parity with the llama-server --jinja runs.
- Compile the llama.cpp commit and build flags into the engine (FYP_LLAMA_COMMIT / FYP_BUILD_FLAGS) and write fyp_engine_info() into every results JSONL header.
- Hand-written FFI bindings with lookupFunction; no ffigen or build_runner (house no-codegen rule).
- A long-lived worker isolate (Isolate.spawn + SendPort) owns the model handle. Do not use Isolate.run per item. Per-token progress uses NativeCallable.listener created on the UI isolate, with its address passed to the worker. Cancel is a calloc'd Int32 flag polled by C.
- Entitlement: only com.apple.developer.kernel.increased-memory-limit in Runner/Runner.entitlements with team LH6KSW2982. Never add extended-virtual-addressing. Confirm with os_proc_available_memory() at startup.
- Do not bundle GGUF models. Android: adb push to /sdcard/Android/data/<appId>/files/models. iOS: devicectl copy to the Documents/models app container.
- Benchmark in --release or --profile. Log first-load Metal shader compile time (the embedded source is compiled at runtime via newLibraryWithSource) and discard a warm-up item.

## Open questions
- Should the Flutter app be a standalone repo at ~/Developer/fyp_bench_app, or should the whole fyp-bench repo move out of iCloud Desktop? Either way, the app's build output must not be under ~/Desktop.
- Should llama.cpp be a git submodule inside the app pinned at 5e03bdd, or should LLAMA_DIR point at the existing fyp-bench/vendor/llama.cpp checkout on Desktop? Reading sources from Desktop works, but a submodule is more reproducible.
- Is the engine's prompt/sampling parity with llama-server (common_chat_templates + common_sampler, jinja, chat_template_kwargs, grammar, seed 0) required, so that earlier server-based results stay comparable? If not, engine.cpp could drop llama-common and use only llama.h (smaller binary).
- Keep GGML_BLAS=ON on iOS (matches the earlier build) or turn it OFF to make the backend set explicit? It must match whatever earlier iOS runs used.
- Android battery current, voltage and thermal status need a small Kotlin MethodChannel (BatteryManager, PowerManager), and iOS thermalState and batteryLevel need Swift. Is a tiny platform channel acceptable, or should existing plugins (battery_plus etc.) cover only what they can?
- Should the app's android ndkVersion be pinned to 27.0.12077973 to match the engine build, or left at Flutter's default 28.2.13676358 (only used to strip the prebuilt .so)?
- Not verified on device: whether ld64 keeps the unreferenced fyp_* globals when DEAD_CODE_STRIPPING is left at its default NO. Check with nm on the first Release build, and add -Wl,-exported_symbol,_fyp_* if any are missing.
