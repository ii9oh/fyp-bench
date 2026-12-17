# dna-core

## House style for FYP Bench, from app-dna 01/02/03/04/14/15/16 plus the Nuvai corrections

**Precedence.** The app-dna pack audits qafelah_app. It is evidence of *mechanism*, not a standard (`Nuvai-CRM/docs/build/00-README.md` §2–4). The binding version is ADR 0008 (`docs/decisions/0008-riverpod-for-client-state.md`) + `docs/build/01-workspace.md` + `docs/build/03-recipes.md`, and the live code in `/Users/sohaib/Desktop/Nuvai/Code/Nuvai-CRM-App`. Where qafelah and Nuvai differ, use Nuvai.

### 1. Folder layout (what Nuvai actually ships, not the qafelah `domain/` shape)
qafelah: `lib/common/{components,widgets,models,network,service,style}` + `features/<f>/{domain(controller.dart,state.dart),models,repo,view/{screens,widgets}}`.
Nuvai has replaced that with:
```
lib/
├── main.dart            Future<void> main() => bootstrap();   // one entry point, no main_dev/main_prod
├── bootstrap.dart       ensureInitialized, FlutterError.onError -> dart:developer log, ProviderScope(overrides: [...])
├── app/app_<name>.dart  ConsumerWidget -> MaterialApp(.router) with theme/darkTheme/locale/delegates
├── core/
│   ├── config/model_config.dart     const ModelConfig.fromEnvironment() via String.fromEnvironment
│   ├── clients/                     injected clients + the guard (guard_postgrest.dart)
│   ├── l10n/{app_ar.arb,app_en.arb,l10n.dart,gen/}
│   ├── router/helper_routes.dart    route names (NOT on the widget)
│   └── services/service_*.dart
└── features/<f>/
    ├── models/   model_*.dart        (app-local only; shared ones go in packages/models)
    ├── repo/     repo_*.dart
    ├── state/    state_*.dart, notifier_*.dart (provider lives in the notifier file)
    └── view/{screens/screen_*.dart, widgets/*_widget.dart}
```
Rule kept from qafelah, with 0 violations there: **`view/` never imports `repo/`.** view → state → repo.

### 2. Naming: prefix goes on the class too (ADR 0008, build/01 §7)
| Class | File |
|---|---|
| `ModelBenchItem` | `model_bench_item.dart` |
| `StateBench` | `state_bench.dart` |
| `NotifierBench extends Notifier<StateBench>` | `notifier_bench.dart` |
| `providerBench` (top-level final, lowerCamel) | in the notifier file |
| `RepoBench` | `repo_bench.dart` |
| `ServiceDeviceMetrics` | `service_device_metrics.dart` |
| `ScreenBench` | `screen_bench.dart` |
| `HelperJsonl` | `helper_jsonl.dart` |
| `BenchRunPanelWidget` | `bench_run_panel_widget.dart` |
| `DefaultX` | design-system widget (`default_x.dart`) |
qafelah's role-only names (`controller.dart`/`state.dart`, `XNotifier`, `XSupa`) are superseded. Enums are UpperCamel with lowerCamel members. Files are snake_case. Keep typos out.

### 3. State (Nuvai correction: `Notifier`, hand-written, no codegen)
- `flutter_riverpod ^3.x`, **`NotifierProvider` + `Notifier<T>`**. No `StateNotifier` (legacy in 3.x), no `riverpod_generator`, no `@riverpod`. Nuvai declares `AsyncNotifier` as allowed, but the live code only uses `Notifier<State>` whose state holds `ModelAsync` fields. Nuvai's live code also never uses `autoDispose`.
- Explicitly typed provider declarations:
```dart
final NotifierProvider<NotifierBench, StateBench> providerBench =
    NotifierProvider<NotifierBench, StateBench>(NotifierBench.new);
```
- Import Riverpod hiding its async types, which clash with the hand-written ones:
```dart
import 'package:flutter_riverpod/flutter_riverpod.dart'
    hide AsyncData, AsyncError, AsyncLoading, AsyncValue;
```
- State class: `@immutable`, `const` constructor with defaults, `final` fields, explicit `copyWith`, **`==`/`hashCode`** (`setEquals`/`mapEquals`/`listEquals` for collections) and a `toString`. A nullable field that must be clearable gets a dedicated method (`withoutFailure()`), never `copyWith(x: null)`.
```dart
@immutable
class StateBench {
  const StateBench({this.items = const AsyncLoading<List<ModelBenchItem>>(), this.failure});
  final ModelAsync<List<ModelBenchItem>> items;
  final ModelFailure? failure;
  StateBench copyWith({ModelAsync<List<ModelBenchItem>>? items, ModelFailure? failure}) =>
      StateBench(items: items ?? this.items, failure: failure ?? this.failure);
  StateBench withoutFailure() => StateBench(items: items);
  @override bool operator ==(Object other) => other is StateBench && other.items == items && other.failure == failure;
  @override int get hashCode => Object.hash(items, failure);
}
```
- **`factory X.init()` is the qafelah idiom.** Nuvai uses a `const` default constructor, or a named const such as `const StateSession.unknown()`. Use the Nuvai form.
- **Status enums.** qafelah has 15 per-feature `{init, loading, error}` enums where `init` doubles as success; that is listed as an antipattern. Nuvai uses one sealed **`ModelAsync<T>`**: `AsyncLoading({previous, since})`, `AsyncReady(value, {asOf, isStale})`, `AsyncEmpty(EmptyReason)`, `AsyncFailed(failure, {previous})`, with `valueOrNull`. A plain enum is used only for a genuine domain mode (`SessionStatus`, `TodayMode`), e.g. `enum RunPhase { idle, loadingModel, running, cancelling, finished }`.
- Side-effect pattern. `build()` returns the initial state and schedules the load against this build's `Ref`, so a late result is dropped:
```dart
@override
StateBench build() {
  final scope = ref;
  unawaited(Future<void>.microtask(() => _load(scope)));
  return StateBench(items: AsyncLoading(since: _now()));
}
Future<void> _load(Ref scope) async {
  if (!scope.mounted) return;
  final result = await scope.read(providerRepoBench).loadItems();
  if (!scope.mounted) return;
  state = state.copyWith(items: switch (result) {
    Success(:final value) when value.isEmpty => AsyncEmpty(EmptyReason.firstRun),
    Success(:final value) => AsyncReady(value, asOf: _now()),
    Failure(:final failure) => AsyncFailed(failure, previous: state.items.valueOrNull),
  });
}
static DateTime _now() => DateTime.now().toUtc();
```
- A refresh keeps the previous value: `AsyncLoading(previous: state.value)`. A failure never empties what was already loaded.
- Errors travel **through state** (`AsyncFailed`/`failure` field). Do not use qafelah's `onError` callback + `BuildContext` in the notifier. One notifier per concern. No `TextEditingController`/`PageController` in state; those belong in a widget's `State`.
- Widgets: `ConsumerWidget` by default (`ConsumerStatefulWidget` only for local controllers), `ref.watch(providerX.select(...))` to narrow rebuilds, `ref.read(providerX.notifier)` for calls.

### 4. Models (build/03 recipe 5; live `packages/models/lib/src/tenancy/model_workspace.dart`)
Hand-written. `final class`, `const` constructor, private throwing `_parse`, and a public **`static ResultOf<X> fromJson(Object? json)`** that never throws. Also `toJson() => <String, Object?>{...}`, `copyWith`, `==`, `hashCode`, `toString`. No `as` casts: type-test with `is`/patterns. Timestamps are UTC (`DateTime.tryParse(v)?.toUtc()`, `toUtc().toIso8601String()`). snake_case JSON keys are mapped explicitly; enums cross the wire as strings via a `parse`/`wireValue` pair.
```dart
factory ModelBenchItem._parse(Object? json) {
  if (json is! Map<String, Object?>) throw const FormatException('ModelBenchItem');
  String text(String key) { final v = json[key]; if (v is String && v.isNotEmpty) return v; throw FormatException('ModelBenchItem.$key'); }
  return ModelBenchItem(id: text('id'), prompt: text('prompt'));
}
static ResultOf<ModelBenchItem> fromJson(Object? json) {
  try { return Success(ModelBenchItem._parse(json)); }
  on FormatException catch (e) { return Failure(ModelFailure(kind: FailureKind.unknown, reference: e.message)); }
}
```
Never wrap a whole `fromJson` in `catch (e) {}` (qafelah's silent half-populated models).

### 5. Result / error types (SupaResult replaced)
qafelah used freezed `SupaResult.success/failure` + a 19-variant `NetworkExceptions` + `.when`. Nuvai uses hand-written sealed types matched with Dart 3 `switch`:
```dart
sealed class ResultOf<T> { const ResultOf(); T? get valueOrNull => switch (this) { Success(:final value) => value, Failure<T>() => null }; }
final class Success<T> extends ResultOf<T> { const Success(this.value); final T value; }
final class Failure<T> extends ResultOf<T> { const Failure(this.failure); final ModelFailure failure; }
```
`ModelFailure({required FailureKind kind, providerReason, field, retryAfter, reference})` uses asserts: `unknown` requires a `reference`, `validation` requires a `field`.
Repo invariants: constructor-injected deps (`const RepoX(this.client, {this.guard = const GuardX()})`), **every method returns `Future<ResultOf<T>>` and never throws**, the body runs inside a guard that maps typed exceptions (`on TimeoutException`, `on SocketException`, `on Exception catch (e)`) to `FailureKind`s, and there is a `Provider<RepoX>` beside it:
```dart
final Provider<RepoBench> providerRepoBench = Provider<RepoBench>((Ref ref) => RepoBench(ref.watch(providerLlama)));
```
**Offline adaptation.** Swap `GuardPostgrest` for a `GuardNative`/`GuardInference`. It applies a time limit, catches `on TimeoutException`, `on FileSystemException`, `on PlatformException` and `on Exception`, and maps to a pruned app-local `FailureKind` (e.g. `modelMissing, modelLoad, outOfMemory, storage, timeout, cancelled, uploadFailed, unknown`). Prune the CRM kinds (tenant/RLS/provider) rather than copying them. Upload to the Mac is the only network op and reuses the same guard.

### 6. Imports, const, lints (root `Nuvai-CRM-App/analysis_options.yaml`)
- `include: package:very_good_analysis/analysis_options.yaml`, with `strict-casts/inference/raw-types: true`.
- Raised to **errors**: `avoid_print`, `always_use_package_imports`, `prefer_const_constructors`, `always_declare_return_types`.
- Also on: `prefer_const_*`, `sort_constructors_first`, `unawaited_futures`, `avoid_catches_without_on_clauses`, `avoid_catching_errors`, `public_member_api_docs`. Exclude `lib/core/l10n/gen/**`.
- Imports: **package-only**, never relative. Order is `dart:`, then `package:`. No barrel files in app code; a shared package may have one.
- `const` wherever it compiles (qafelah measured 2.8% and listed it as an antipattern). Constructors come first in the class, written `({super.key, required this.x})`. Logging is `dart:developer log`, never `print`.
- Every public member gets a `///` doc comment. Live code cites its spec section in these comments.

### 7. Theme, l10n, UI
- One `ThemeExtension` (`NuvaiTokens`) with groups colours/space/shape/motion/type, reached as `context.colours`, `context.space`, `context.shape`, `context.motion`. Light and dark are built together and `lerp` is implemented.
- **No raw `Color(`/`Colors.`/`TextStyle(`/`Duration(`/numeric `EdgeInsets`/`BoxShadow` outside the token layer.** A justified exception carries `// house:allow raw-duration — <reason>`.
- Directional only: `EdgeInsetsDirectional`, `AlignmentDirectional`, `TextAlign.start`.
- Async UI: every async region uses the loader/error/empty triad (`DefaultAsyncView`, which takes `skeleton`, `builder`, `emptyBuilder`, `failureBuilder`). All four branches are handled explicitly, and empty is not failure.
- Variants are enum params or factory constructors, never bool flags.
- l10n: `flutter gen-l10n` is allowed (it is not "codegen"). `l10n.yaml` sets `arb-dir: lib/core/l10n`, `template-arb-file: app_ar.arb`, `output-dir: lib/core/l10n/gen`, `nullable-getter: false`, `required-resource-attributes: true`. Text is read via the extension `context.l10n.key` (`core/l10n/l10n.dart`). Every ARB key carries a `"placeholders"` wrapper and a description. No user-facing literal strings.
- Config: `--dart-define` via `ModelConfig.fromEnvironment()`. Never hardcode the Mac upload URL. Bootstrap fails loudly if it is missing (or the screen asks for it).
- Tests: `test/` mirrors `lib/`, uses `mocktail`, arrange-act-assert, `ProviderContainer(overrides: [providerRepoX.overrideWithValue(fake)])`, and `addTearDown(container.dispose)`.

### 8. Recipes to follow (app-dna 15, adapted)
1. Model (R2/R5). 2. Repo returning `ResultOf` with an injected client and the guard (R3a/R7). 3. State + notifier (R3b/R4). 4. Screen via `ConsumerWidget`, four-branch view (R1/R3d). 5. ARB key in both files (R7/R4). 6. Test (R8/R11).

### 9. Antipatterns to avoid (app-dna 16 + 14)
- Lints off, or `flutter_lints` mis-nested. Verify with `grep very_good_analysis pubspec.lock`.
- Unused or undeclared deps. Pre-release pins. CLI tools as runtime deps.
- More than one colour system, raw colours, a broken dark stub.
- freezed or other codegen.
- Mixed relative/`package:` imports.
- get_it next to Riverpod, or service locators called from widgets. Use Riverpod `Provider`s, overridden in bootstrap.
- Per-feature status enums with `init`=success.
- Controllers in state. No `==` on state or models.
- Swallowed errors: `catch (e) {}`, empty `failure:`, `print(e)`.
- Errors passed by callback with a `BuildContext` in the notifier.
- `!` force-unwraps and `as` casts on JSON. Unguarded `DateTime.parse`. Non-UTC timestamps.
- Duplicated loader/empty/error widgets per feature.
- A `Sizer`-style global MediaQuery cache. Use `MediaQuery.sizeOf` / `LayoutBuilder`.
- I/O started from a sync getter inside `build()`.
- `.map().toList()` into a `Column` for long lists (use `ListView.builder`). Images without `cacheWidth`.
- Two `main` files. Committed secrets or hardcoded endpoints.
- Shipped `TODO: REMOVE` code, `throw UnimplementedError()` enum branches, commented-out code blocks, dead files.
- Committed `ios/build`/Pods/large blobs. Keep GGUF weights out of git and `.gitignore` them.
- Vague commits like "fixes". Use conventional, atomic commits.
- Physical left/right layout.
- `must_be_immutable` widgets carrying state.

### 10. What does not fit an offline, one-screen app
- **Monorepo packages** (`packages/models`, `nuvai_ui`, `nuvai_test`, `tools/`): overkill. Use one Flutter package, with `ModelAsync`/`ResultOf`/`ModelFailure` copied into `lib/core/state/` and a minimal token `ThemeExtension` in `lib/core/theme/`.
- **Tenancy, RLS, JWT claims, Dart Frog, Supabase, `connectivity_plus`, goldens matrix, house_rules tool, contrast proof:** not applicable.
- **go_router:** Nuvai's own pubspec defers it "until the route table needs it". One screen means a plain `MaterialApp(home: ScreenBench())` and no `helper_routes`.
- **GuardPostgrest → GuardInference:** llama.cpp calls are long-running, so the time limit must be per-item and configurable, plus cancellation. Heavy work goes off the UI isolate (FFI in an isolate, or a platform channel). The notifier must check `ref.mounted` between items.
- **The `build()` auto-load pattern:** fine for loading item sets. Starting a run must stay an explicit user action. Do not start a run from `build()`.
- **`AsyncEmpty`/`EmptyReason`:** only `firstRun`/`awaitingInput` matter (no item set or model chosen yet).
- **Arabic-first ARB template and six plural categories:** a CRM-product rule. For an English research tool, keep ARB + `context.l10n`; whether the template is `app_en.arb` (English only) is the owner's call.
- **Device metrics** (thermal, battery current, memory) need platform channels or plugins per OS. Wrap them as `ServiceDeviceMetrics` behind a `Provider` returning `ResultOf`, because some metrics are unavailable on some OEMs (Unisoc). Model "unavailable" as a null value, not a failure.
- **Output files:** JSONL writing goes in a repo/service with UTC ISO timestamps and hand-written `toJson`. The upload URL comes from `--dart-define` or user input.

## Key rules
- Riverpod 3 NotifierProvider + Notifier<StateX> with explicit provider type; no StateNotifier, no riverpod_generator, no freezed/json_serializable/build_runner (ADR 0008)
- Import riverpod with `hide AsyncData, AsyncError, AsyncLoading, AsyncValue` and use hand-written sealed ModelAsync<T> (AsyncLoading/AsyncReady/AsyncEmpty/AsyncFailed) instead of per-feature {init,loading,error} enums; plain enums only for genuine modes
- State classes: @immutable, const default constructor (not factory init()), final fields, copyWith, ==/hashCode (setEquals/mapEquals), dedicated withoutX() to clear nullables, no controllers in state
- Class prefix naming: ModelX/StateX/NotifierX/providerX/RepoX/ServiceX/ScreenX/HelperX/DefaultX/XWidget, files model_x.dart, state_x.dart, notifier_x.dart, repo_x.dart, screen_x.dart, x_widget.dart
- Layout lib/{main.dart,bootstrap.dart,app/,core/{config,clients,l10n,services},features/<f>/{models,repo,state,view/{screens,widgets}}}; view never imports repo
- Repos take deps via constructor, expose a Provider<RepoX>, return Future<ResultOf<T>> and never throw; body runs inside a guard mapping typed exceptions (on X catch) to ModelFailure(kind:...)
- Models: static ResultOf<X> fromJson(Object? json) over a private throwing _parse with is-checks (no `as`, no `!`), toJson Map<String,Object?>, copyWith, ==, hashCode, UTC timestamps
- Notifier load pattern: build() returns initial state and schedules _load(scope) via unawaited microtask; check scope.mounted before and after await; refresh keeps previous value
- very_good_analysis + strict casts/inference/raw-types; avoid_print, always_use_package_imports, prefer_const_constructors, always_declare_return_types as errors; package imports only; dart:developer log; /// docs on public members
- One ThemeExtension read via context.colours/space/shape/motion; no raw Color/Colors/TextStyle/Duration/numeric EdgeInsets outside the token layer; directional layout only
- Every async region renders loading/empty/error/data explicitly through the default_* triad; empty is not failure; errors via state, not callbacks with BuildContext
- ARB l10n via flutter gen-l10n into lib/core/l10n/gen with context.l10n extension; no literal user-facing strings; placeholders wrapper on every keyed arg
- Config via --dart-define (const ModelConfig.fromEnvironment()), one main.dart -> bootstrap(), ProviderScope overrides for things built before runApp
- Tests mirror lib/, mocktail, AAA, ProviderContainer overrides with addTearDown(container.dispose)

## Open questions
- The task brief asked for `features/<f>/{domain,models,repo,view,widgets}` and `common/`. That is the qafelah layout. Nuvai's live code uses `core/` and `features/<f>/{models,repo,state,view/{screens,widgets}}`. Recommend the Nuvai form; confirm.
- The brief also asked for a `factory init()` and status enums. Nuvai does neither: it uses a const default constructor and sealed ModelAsync. Confirm the Nuvai form rather than qafelah's.
- The owner's global CLAUDE.md says Provider + ChangeNotifier, and ADR 0008 states that Nuvai's Riverpod choice is deliberately off the global style. The user pointed at Nuvai/app-dna, so Riverpod Notifier is assumed. Confirm.
- ARB template language: Nuvai makes app_ar.arb the template. For an English-only research tool, should the template be app_en.arb with no Arabic file, or should both be kept?
- Should ModelAsync/ResultOf/ModelFailure be copied verbatim into lib/core/state/ (with a pruned FailureKind for on-device inference), or should FYP Bench depend on Nuvai's packages/models? Recommend copying and pruning, because the app should stay a single, dependency-free package.
- Lint strictness: should public_member_api_docs and the full very_good_analysis set apply to a one-screen research app, as they do in Nuvai?
- llama.cpp binding choice (FFI package vs platform channel) and isolate strategy are not covered by the house style and need a separate decision.
