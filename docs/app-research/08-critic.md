# critic

## Completeness critique: FYP Bench Flutter app (read-only; claims checked against the files)

### A. Contradictions between the research agents, and how to resolve them

| # | Contradiction | Resolution |
|---|---|---|
| 1 | **Engine design.** llama-parity recommends Option A: server-context in-process, calling `post_chat_completions`. flutter-native designs a hand-written `engine.cpp` with `common_chat_templates` and `common_sampler` (effectively Option B), a long-lived worker isolate and per-token `NativeCallable.listener`. | Pick one. Neither agent noticed that a **proven precedent already exists**: `fyp-bench/ios/FYPBench/Sources/ServerShim.cpp` re-exports `llama_server(argc, argv)`, and the iOS smoke runs used it (it links `libllama-server-impl.a` and `libserver-context.a`). **Recommended (A0):** build that same shim into `libfyp_engine.so` / `.a` on both platforms. Start it once on a native pthread with `-m <abs> -c 4096 --jinja --host 127.0.0.1 --port 8080 (-t 8 \| -ngl 99) --log-file <appdir>`. Dart then POSTs the exact `runner.py` body to `127.0.0.1/v1/chat/completions` through `dart:io HttpClient`. This gives the server's post-parse logic for free: `server.cpp:168-190` does more than the n_parallel step (`kv_unified_per_slot` sizing, `model_alias`), which Option A would have to copy by hand. It also provides `/props` `build_info` (`runtime_build: "b1-5e03bdd"`) and `timings`. The worker-isolate and NativeCallable machinery goes away, because `runner.py` is non-streaming (`stream` is absent), so per-token callbacks are not needed. If an HTTP listener is unacceptable, use Option A. Do not use B. |
| 2 | **Android thread count:** 4 or 8? | Resolved by the data. Both `results/raw/smoke-android.jsonl` (notes: "dotprod build; t=8") and `results/logs/android-bench-dotprod.log` (threads 8) used **-t 8**. `scripts/android_deploy.sh` defaults to 4, which is a trap. Hard-code 8 and write it to provenance. |
| 3 | **Notifier vs AsyncNotifier.** dna-ui and procedure allow AsyncNotifier; real-code says Notifier only. | Follow the live code. Use `Notifier<ModelAsync<T>>`, import riverpod with `hide AsyncData, AsyncError, AsyncLoading, AsyncValue`, and use a `_generation` counter plus `scope.mounted` before and after each await (see `apps/mobile/lib/features/today/state/provider_today_mode.dart`). |
| 4 | **Widget variants.** Procedure says "enums not bool flags"; the live code uses named const constructors (`DefaultScaffold.form`, `DefaultSnackbar.confirmation`); the global CLAUDE.md says factory constructors. | Use named const constructors, as in the live code. |
| 5 | **Test doubles.** Procedure and the global CLAUDE.md say mocktail with setUpAll fallbacks; the live code uses hand-written `extends Fake implements X` for its own seams and mocktail only for SDK clients. | Follow the live code. Write Fakes for `ServiceEngine`, `ServiceDeviceMetrics` and `RepoBench`. Test the MethodChannel through `TestDefaultBinaryMessenger`. |
| 6 | **Global CLAUDE.md (Provider + ChangeNotifier, `ProviderX` classes) vs Nuvai (Riverpod, `providerX` finals).** Also, procedure says "app-dna is mechanism only, never authority". | The user's request names the Nuvai-CRM app-dna explicitly, so it overrides the global default. Precedence: live `Nuvai-CRM-App` code first, then `docs/build`, then `docs/app-dna`. Record this in an ADR and do not ask the user again. |
| 7 | **Results "header line"** (flutter-native: engine info in every JSONL header; device-apis: run header) vs the Python pipeline. | `summarize.py` does `r["benchmark"]` and `r["correct"]` on **every** line, so a header line raises KeyError. Put provenance in a sidecar `<runId>.meta.json`, or repeat the fields on each row as `runner.py` does. The rows must use `runner.py`'s exact schema (`run_id`, `platform`, `device`, `os_version`, `runtime`, `runtime_build`, `model`, `method`, `variant`, `bits`, `quant_file_sha256`, `benchmark`, `capability`, `language`, `item_id`, `output_text`, `finish_reason`, `prompt_tokens`, `output_tokens`, `ttft_ms`, `prefill_tps`, `decode_tps`, `wall_s`, `notes`, `request_id`, plus the monitor fields). |
| 8 | **Energy method.** device-apis integrates CURRENT_NOW (trapezoid, calibrated); the existing `android_monitor.py` computes `energy_j` from a CHARGE_COUNTER drop × voltage. | Log both. Keep `energy_j` defined exactly as in `android_monitor.py` for comparability, and add `energy_j_current_integral` as a new field. Python can then recompute from `<runId>.samples.jsonl`. |
| 9 | **mmap.** device-apis suggests `use_mmap=false`; parity requires the reference CLI. | Keep the default (mmap on). Turning it off changes nothing in the outputs but breaks "same CLI as the reference". Report RssAnon, RssFile and phys_footprint separately, plus an idle baseline taken before the model loads. The in-app RSS now includes the Flutter engine, whereas Android `peak_rss_mb` used to be the llama-server process alone. |
| 10 | **Warm-up item discard** (flutter-native) vs `runner.py`, which discards nothing. | The server already runs a warm-up decode at load. Send one unlogged warm-up request instead of dropping a real item, and record Metal first-load time in meta. |
| 11 | **ARB template.** The house template is `app_ar.arb`; the brief says English is fine. | Make `app_en.arb` the template and keep `app_ar.arb` with every key (cheap, about 20 strings), so that directional and bilingual tests and `check_arb` stay faithful. Record the template flip in an ADR. |
| 12 | **Theme folder.** Agents say `core/style`, `core/theme`, or nuvai_ui `style/` + `theme/`. | Pick one: `lib/core/style/` (tokens + `BenchTokens` ThemeExtension + `context.colours` extension). |

### B. Gaps (missing from all seven reports)

1. **Python side does not exist yet.**
   - (a) `bench/export_requests.py`: factor the `query()` body-building in `runner.py` into a shared function and emit `requests.jsonl` (`item_id` + exact body: messages, max_tokens, temperature 0.0, `seed: 0`, `cache_prompt: false`, grammar, chat_template_kwargs).
   - (b) An ingest/score step that adds `parsed_answer`, `gold` and `correct` through `score.score()`. The app does not score, but `summarize.py` needs `correct`.
   - (c) The stdlib receiver, if upload is kept.
   - (d) Mac-side verification against `data/items/manifest.json`.
2. **Hashing without `package:crypto`.** llama.cpp ships `vendor/hash/sha256` (`libvendor-hash.a`). Export `fyp_sha256_file()` from the engine for `quant_file_sha256` and the `requests.jsonl` hash, or let the Mac fill the hash keyed by filename and size.
3. **Date pinning is feasible.** `common/chat.cpp:1299-1301` applies chat_template_kwargs after `common_chat_extra_context()`, so `{"date_string": "\"12 Oct 2026\""}` (a JSON string) overrides the local date. It must go into `export_requests.py` for every Llama-3.x run, and the earlier smoke runs then differ in prompt. Decide before the real runs.
4. **Android manifest and gradle.**
   - INTERNET in the main manifest is needed even for loopback sockets.
   - Cleartext HTTP to the Mac needs `usesCleartextTraffic` or a network security config. Loopback is cleartext too.
   - `minSdk 28` to match `ANDROID_PLATFORM=android-28`.
   - `ndk.abiFilters 'arm64-v8a'` / `--target-platform android-arm64`.
   - Pin `ndkVersion`.
5. **iOS.**
   - Reusing bundle id `com.sohaibalamodi.fypbench` would replace the native FYPBench app and its `Documents/models`. Choose a new id (e.g. `.fypbenchflutter`) or replace it deliberately.
   - The increased-memory-limit entitlement is already proven on team LH6KSW2982 (`project.yml`), so that question is closed.
   - BLAS: the earlier `build-ios` contains `libggml-blas.a` (GGML_BLAS defaulted ON), so keep it ON.
   - ATS for an http IP upload is not verified. Test it, or drop upload.
6. **`llama_server()` / `common_params_parse` can call `exit()`** on bad arguments or a missing model, which kills the app. Validate paths in Dart before starting, and use `--log-file` so the failure is visible. One model per launch, as with the native FYPBench.
7. **House-style seams for things Nuvai never does.** The Nuvai code has no FFI, MethodChannel or Isolate.
   - Define `ServiceEngine` (FFI start, health, info) and `ServiceDeviceMetrics` (channel) as `Provider`s overridden in `ProviderScope`.
   - `RepoBench` (files + HTTP) returns `ResultOf<T>` and never throws.
   - Prune `FailureKind` to engine, io, http and format.
   - Add a `providerClock` injection, as in the live code.
   - Run lifecycle is a genuine mode enum (idle/preflight/running/paused/finished) in `StateBenchRun`, with `ModelAsync` used only for loads.
8. **The `fyp-bench` git repo has zero commits** ("main does not have any commits yet"). All research code and smoke results are unversioned. Recommend an initial commit, with the user's OK, before the app work starts.
9. **Location.** The app must live outside iCloud Desktop (e.g. `~/Developer/fyp_bench_app`); `ios_deploy.sh` already works around the xattr/codesign issue. llama.cpp: use a git submodule at 5e03bdd. Reading static libs from the Desktop is fine, but the `.app` bundle must not be built there.
10. **Simplicity.** Make `adb pull` / `devicectl copy` the primary transfer method. HTTP upload and `share_plus` are optional extras that grow the pubspec. Flutter 3.44.4 is installed through FVM (`~/fvm/default`), matching `.flutter-version` 3.44.4.
11. **Order and cooldown parity.** Iterate benchmarks in `ALL_BENCHMARKS` order, support `--cooldown`, resume by `item_id`, and append each line with a flush.
12. **"ultracode" in the user's request** matches no available skill or mode. Clarify (it may mean ultrathink or high-effort review).

### C. Risks to verify on device
- On iOS Release, `nm` must show the exported symbols (with the shim, only `fyp_llama_server` and `fyp_*` metrics).
- On the Unisoc T606, check CURRENT_NOW units and sign, and whether `getThermalHeadroom` returns NaN.
- Check that `/proc/self/clear_refs` can be written.
- Check that `adb pull` can read `Android/data/<pkg>` on this Android 14 build.
- Determinism check: replay 30 smoke items in the app (same day or pinned date) and diff `output_text` / `prompt_tokens` against `smoke-ios.jsonl` and `smoke-android.jsonl`. The Android baselines were USB-charging, so their energy fields are invalid as a reference.

## Key rules
- Precedence for house style: live Nuvai-CRM-App code > Nuvai docs/build > docs/app-dna; user's explicit pointer overrides global CLAUDE.md Provider default (record in ADR)
- Riverpod Notifier<ModelAsync<T>> only (no AsyncNotifier/StateNotifier/codegen), hide riverpod async types, generation counter + scope.mounted checks, injected providerClock
- Widget variants = named const constructors; own seams tested with hand-written Fakes, mocktail only for SDK clients
- Engine: reuse proven ServerShim pattern (fyp_llama_server -> llama_server(argc,argv)) in-process on both platforms, bound to 127.0.0.1, Dart POSTs exact runner.py bodies; non-streaming, so no per-token NativeCallable needed
- Reference CLI exactly: -c 4096 --jinja, -t 8 on Android (smoke notes prove t=8; deploy script default 4 is wrong), -ngl 99 on iOS; default mmap; llama.cpp 5e03bdd with identical build flags; GGML_BLAS ON on iOS
- Bodies come from Python-exported requests.jsonl (seed 0, cache_prompt false, grammar, chat_template_kwargs); pin date_string via chat_template_kwargs (kwargs override extra_context in chat.cpp:1299-1301)
- Results rows must match runner.py schema exactly; provenance in sidecar meta.json not a header line (summarize.py indexes benchmark/correct on every line); Python ingest adds parsed_answer/correct
- energy_j keeps android_monitor.py charge-counter definition; current integral is an extra field; raw samples to <runId>.samples.jsonl
- Android: INTERNET + cleartext config in main manifest, minSdk 28, arm64-v8a only, pinned NDK; iOS: new bundle id unless replacing native FYPBench deliberately
- Hash GGUF/requests via llama.cpp vendor/hash sha256 exported from engine, or Mac-side; no crypto package
- App project outside iCloud Desktop; adb pull/devicectl copy as primary transfer, HTTP upload optional

## Open questions
- Accept in-process llama_server() with a loopback HTTP listener (A0, proven on iOS) over server_routes direct calls (A)?
- Pin date_string for Llama-3.x in export_requests.py now (makes prompts differ from existing smoke runs)?
- Reuse bundle id com.sohaibalamodi.fypbench (replaces native FYPBench app and its models) or use a new id?
- Is the app the study's measurement path replacing runner.py+server, or must its outputs match prior server runs token-for-token?
- Keep HTTP upload + share_plus, or rely only on adb pull / devicectl copy?
- ARB: en template plus ar file (recommended) or English-only?
- May the uncommitted fyp-bench repo get an initial commit before work starts?
- What does 'ultracode' in the user's request refer to?
