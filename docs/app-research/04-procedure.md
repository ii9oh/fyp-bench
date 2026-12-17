# procedure

## Sources read (read-only)
- `/Users/sohaib/Desktop/Nuvai/Code/Nuvai-CRM/docs/build/{01-workspace,03-recipes,04-definition-of-done,06-session-preamble}.md`
- `/Users/sohaib/Desktop/Nuvai/Code/Nuvai-CRM/AGENTS.md`, `/Users/sohaib/Desktop/Nuvai/Code/Nuvai-CRM-App/AGENTS.md`
- Spot-checked the real code to see how the rules are applied: `Nuvai-CRM-App/analysis_options.yaml`, `apps/mobile/{pubspec.yaml,l10n.yaml}`, `apps/mobile/lib/features/workspace/{state,repo}/*`, `packages/models/lib/src/state/{model_async,result_of,model_failure}.dart`, `packages/nuvai_ui/lib/src/theme/nuvai_tokens.dart`, `apps/mobile/test/house_rules_test.dart`, `tools/house_rules.dart`, `git log`.

---

## 1. Layout for FYP Bench (one package; the Nuvai package split collapses into folders)
The Nuvai rule maps `models/` to framework-free, `nuvai_ui/` to presentation-only with no state, and `apps/` to features. For one small app, keep the same boundaries as folders:
```
fyp_bench/
├── AGENTS.md                 pointer + the non-negotiables for this app
├── analysis_options.yaml     very_good_analysis + 4 lints as errors (below)
├── l10n.yaml                 flutter gen-l10n (allowed: SDK plumbing, not model codegen)
├── pubspec.yaml              every dependency has a comment saying WHY; a "Notably absent" block at the bottom
├── tool/house_rules.dart     custom greps the analyzer can't do (optional but in-style)
├── lib/
│   ├── main.dart             one line: Future<void> main() => bootstrap();
│   ├── bootstrap.dart        init, then runApp(ProviderScope(child: AppBench()))
│   ├── app/app_bench.dart
│   ├── core/
│   │   ├── l10n/             app_en.arb (+ app_ar.arb if bilingual), gen/ output
│   │   ├── theme/            ONE ThemeExtension: colours/space/shape/motion/typography groups, light+dark, real lerp
│   │   ├── components/states/ default_loader.dart, default_error_state.dart, default_empty_state.dart (+ default_async_view.dart)
│   │   ├── state/            model_async.dart, result_of.dart, model_failure.dart (hand-written sealed types)
│   │   ├── services/         service_device_metrics.dart, service_export.dart …
│   │   └── helpers/          helper_*.dart (pure)
│   └── features/bench/
│       ├── models/           model_bench_item.dart, model_run_result.dart, model_device_sample.dart
│       ├── repo/             repo_items.dart (JSONL load), repo_inference.dart (llama.cpp FFI/plugin), repo_results.dart
│       ├── state/            state_bench.dart, notifier_bench.dart (+ providerBench top-level final)
│       └── view/
│           ├── screens/      screen_bench.dart     (the ONE screen)
│           └── widgets/      bench_progress_widget.dart, bench_controls_widget.dart …
└── test/                     mirrors lib/: test/features/bench/{state,repo,view}/…
```
- **`view/` never imports `repo/`**. A view reads state, and state calls a repo. This is the one layering rule carried over from qafelah unchanged.
- `core/state` and `features/*/models` import the Dart SDK only, with no `package:flutter`. Same rule as `packages/models`.
- `core/components` and `core/theme` hold no Riverpod and no I/O. Same rule as `nuvai_ui`.
- No barrel files in app code.

## 2. Naming table (ADR 0008, from 01-workspace.md §7)
The prefix goes on the **class and the file**. Files are `snake_case.dart`.
| Class | File | What |
|---|---|---|
| `ModelBenchItem` | `model_bench_item.dart` | data class, hand-written `fromJson`/`toJson`/`copyWith`/`==`/`hashCode` |
| `StateBench` | `state_bench.dart` | notifier state, `@immutable`, const ctor, value equality |
| `NotifierBench` | `notifier_bench.dart` | Riverpod `Notifier`/`AsyncNotifier` |
| `providerBench` | inside `notifier_bench.dart` | top-level final, lowerCamelCase |
| `RepoResults` | `repo_results.dart` | data access, dependency injected through the constructor |
| `ServiceExport` | `service_export.dart` | side-effectful service |
| `ScreenBench` | `screen_bench.dart` | full-screen route |
| `HelperJsonl` | `helper_jsonl.dart` | pure utility |
| `DefaultErrorState` | `default_error_state.dart` | design-system widget |
| `BenchProgressWidget` | `bench_progress_widget.dart` | feature-local widget |

## 3. The real code patterns to copy
**Provider + notifier** (no codegen, explicit generic types):
```dart
final NotifierProvider<NotifierBench, StateBench> providerBench =
    NotifierProvider<NotifierBench, StateBench>(NotifierBench.new);

class NotifierBench extends Notifier<StateBench> {
  @override
  StateBench build() => const StateBench();
}
final Provider<RepoResults> providerRepoResults =
    Provider<RepoResults>((Ref ref) => RepoResults(/* injected deps */));
```
**Repo returns a result and never throws** (`ResultOf<T>` = sealed `Success(value)` / `Failure(ModelFailure)`). The whole body is wrapped in a guard that converts exceptions into `ModelFailure(kind: FailureKind.x)`. No `rethrow`, no bare `catch (e) {}`. Use `on X catch` because `avoid_catches_without_on_clauses` is on.
**State branches**: sealed `ModelAsync<T>` with `AsyncLoading({previous, since})`, `AsyncReady(value, asOf)`, `AsyncEmpty(reason)`, `AsyncFailed(failure, previous)`. Match with Dart 3 `switch`, never `default`. **Empty is not failure.** There is no `bool isLoading` on a state class (a house rule bans it). Refresh keeps `previous` on screen. Clearable nullable fields get a dedicated `withoutX()` rather than `copyWith(x: null)`.
**Theme**: one `ThemeExtension` (`NuvaiTokens`-style) with groups, a `factory .resolve(...)`, `copyWith`, a real `lerp` (a `lerp` that returns `this` makes the theme snap), and `==`. Read it with a `BuildContext` extension: `context.colours.bgActionPrimary`, `context.space…`, `context.motion…`.
**Riverpod import quirk**: the real code imports `flutter_riverpod` with `hide AsyncData, AsyncError, AsyncLoading, AsyncValue` so it doesn't clash with the house `ModelAsync` subclasses.

## 4. Recipes (adapted)
- **Screen (R3)**: `features/<f>/view/screens/screen_<name>.dart` composes existing components and invents none. State goes in `state/` as `StateX` + `NotifierX` + `providerX`. Every async **region** (not the whole screen) gets all four branches through `DefaultAsyncView` / the triad. Every string goes through ARB. The error state has a real retry `VoidCallback`.
- **Model (R5)**: `model_<name>.dart`, hand-written JSON with **no unguarded `as` on JSON** (parse defensively and return a typed failure, never crash in a list builder). Timestamps are UTC `DateTime` (`DateTime.now().toUtc()`). No Flutter import. Doc comment on every public member.
- **String (R4)**: add the key to the template ARB first, with a `description` and a `"placeholders"` wrapper. The same key goes in the other ARB, and a missing key fails CI. Counted strings use plurals (English `one`/`other` plus `=0` where needed; Arabic needs all six if Arabic is used). `l10n.yaml`: `nullable-getter: false`, `required-resource-attributes: true`, `untranslated-messages-file`, `use-escaping: true`, `output-dir: lib/core/l10n/gen`, `header: "// dart format off\n// coverage:ignore-file"`.
- **Component (R2)**: `default_<name>.dart`. StatelessWidget, `const` ctor first (`sort_constructors_first`), `({super.key, required this.x})`. **Variants are enums, never boolean flags.** Every state is covered. Colour, space, radius and duration all come from tokens; a raw `Color`, a numeric `EdgeInsets` or a bare `Duration` is a violation. Directional APIs only. Doc comments.
- **Test (R11)**: mirror `test/features/<f>/…`. `mocktail`, AAA, `setUpAll` for `registerFallbackValue`, fresh mocks in `setUp`. Fakes are injected through the repo constructor, plus `ProviderScope(overrides: [...])`. A house rule ships with a planted-violation test and an anti-vacuity check that asserts the scan found files.

## 5. analysis_options.yaml (copy as-is)
```yaml
include: package:very_good_analysis/analysis_options.yaml
analyzer:
  language: {strict-casts: true, strict-inference: true, strict-raw-types: true}
  errors:
    avoid_print: error
    always_use_package_imports: error
    prefer_const_constructors: error
    always_declare_return_types: error
  exclude: ["**/*.g.dart", "**/*.freezed.dart"]
linter:
  rules:
    prefer_const_constructors_in_immutables: true
    prefer_const_declarations: true
    prefer_const_literals_to_create_immutables: true
    sort_constructors_first: true
    unawaited_futures: true
    avoid_catches_without_on_clauses: true
    avoid_catching_errors: true
    public_member_api_docs: true
```

## 6. Definition of done: commands (in CI order)
```bash
flutter pub get
dart format --output=none --set-exit-if-changed lib test tool
flutter analyze            # or: dart analyze lib test tool
dart run tool/house_rules.dart   # if implemented; otherwise the grep equivalents below
flutter test
flutter build apk --debug && flutter build ios --no-codesign   # build proof per platform
```
Minimal grep stand-ins for the house rules, all expected to return nothing outside `core/theme/`:
- raw colour: `Color(0x`, `Colors.`
- physical layout: `EdgeInsets.only(left|right`, `Alignment.centerLeft`, `Positioned(left:`, `TextAlign.left|right`
- numeric `EdgeInsets.` and `Duration(` outside tokens
- `print(`
- `catch (e) {}`
- `bool isLoading`
- any `freezed|json_serializable|build_runner` in pubspec
- `Text('` literals in `view/`

## 7. Per-change checklist (04 §2, minus tenancy/money)
- [ ] format, analyze and tests are green, **and you ran them** ("evidence, then the claim").
- [ ] No `print`, no bare `catch (e) {}`, no unguarded `as` on JSON, no `dynamic` to get past a type error.
- [ ] No raw colour, no physical left/right layout API, no numeric `EdgeInsets`/`Duration` outside the token layer.
- [ ] No user-facing string outside ARB.
- [ ] No secret in the diff. A `.env.example`, if one exists, has empty values only.
- [ ] No `TODO: REMOVE`, no commented-out code, no stubs.
- [ ] Doc citations in comments point at files that exist.
- [ ] Atomic commit with a conventional message.

Screen extras (04 §3.3):
- [ ] All four async branches per region, visually distinct.
- [ ] Both themes, and 200% text scale (house rule: never clamp the text scaler below 200%).
- [ ] Reduced motion swaps the motion group.
- [ ] Turn the network off / exercise the failure branch once (here: corrupt the JSONL, fail the model load).

## 8. Commits and branches
- Conventional `type(scope): summary`. From the real log: `fix(ui): …`, `docs(repo): …`, `fix(tools): …`, `merge(p8): …`. Lower-case, imperative/descriptive.
- One logical change per commit. The body says **why** when the diff already says what. Antipatterns named: 23% of commits reading "fixes", and one commit touching 457 files.
- Work on a branch (`phase/<id>-<slug>`) and finish with CI green, not a push to main. Phase-gated: done means the exit criteria pass, not that it compiles.

## 9. Documentation expectations
- `AGENTS.md` at the root: pointer, settled rules, read order.
- `PHASES.md`: phase list plus exit criteria.
- `docs/decisions/NNNN-*.md` ADR for any genuine choice (e.g. llama.cpp binding choice, Riverpod vs Provider). An ADR, not a paragraph in a commit message.
- Library-level `///` doc on every file explaining its purpose and the rule it implements. `public_member_api_docs` on everything public.
- `pubspec.yaml`: a comment per dependency justifying it, exact pins where behaviour matters, and a trailing "Notably absent, and not by oversight" block. Keep it small, and avoid a dependency where a few lines will do.
- Docs are fixed **before** the code: a code change that contradicts the docs is a code defect.
- `docs/app-dna` is evidence for **mechanism only**, never authority. Do not carry forward its antipatterns: 2.8% `const`, mixed imports, `print`, bare catch, force-unwraps, no tests/CI, committed secrets, 48 raw colour constants, `StateNotifierProvider`.

## Key rules
- Riverpod Notifier/AsyncNotifier only (not StateNotifier); hand-written @immutable State classes with const ctor, copyWith, ==, hashCode; a withoutX() clearer instead of copyWith(x: null); no freezed/json_serializable/build_runner (flutter gen-l10n is allowed)
- Prefix on class AND file: ModelX/model_x.dart, StateX, NotifierX, providerX (lowerCamel top-level final in the notifier file), RepoX, ServiceX, ScreenX, HelperX, DefaultX (design-system), XWidget (feature-local)
- Feature-first: lib/core/{l10n,theme,components/states,state,services,helpers} + lib/features/<f>/{models,repo,state,view/screens,view/widgets}; view/ never imports repo/
- Models and state types import the Dart SDK only (no package:flutter); the UI/theme layer holds no Riverpod or I/O
- Repos take dependencies via the constructor, return sealed ResultOf<T> (Success/Failure(ModelFailure)), never throw, no rethrow, no bare catch; use `on X catch`
- Every async region uses sealed ModelAsync (Loading{previous,since}/Ready{asOf}/Empty{reason}/Failed{previous}) rendered via DefaultAsyncView + the default_loader/default_error_state(onRetry)/default_empty_state triad; empty is not failure; no bool isLoading
- One ThemeExtension with token groups (colours/typography/space/shape/motion), light+dark, a real lerp, read via a context.colours extension; no Color(0x..)/Colors.*, numeric EdgeInsets or bare Duration outside the theme
- Directional layout only: EdgeInsetsDirectional, AlignmentDirectional, PositionedDirectional, BorderRadiusDirectional, TextAlign.start/end
- No user-facing string literal; ARB with description + placeholders; both ARBs carry every key; plurals declared; l10n.yaml nullable-getter:false, required-resource-attributes:true, untranslated-messages-file
- Components: StatelessWidget, const ctor first, variants as enums not bool flags, every state covered, doc comments on public members
- analysis_options: very_good_analysis + strict-casts/inference/raw-types; avoid_print, always_use_package_imports, prefer_const_constructors, always_declare_return_types as errors; public_member_api_docs, avoid_catches_without_on_clauses, unawaited_futures, sort_constructors_first on; exclude *.g.dart/*.freezed.dart
- DoD order: flutter pub get -> dart format --set-exit-if-changed -> analyze -> house-rule checks -> flutter test -> build; evidence before claiming done
- Tests mirror lib/ under test/features/<f>/; mocktail, AAA, setUpAll for fallback values, setUp for fresh mocks; house-rule checks have planted-violation tests and an anti-vacuity check
- Conventional commits type(scope): summary, one logical change each, body explains why; work on a branch, CI green before merge
- Docs: AGENTS.md pointer, PHASES.md exit criteria, ADRs for real choices, library-level /// docs per file, pubspec comments justifying each dependency plus a 'notably absent' block; app-dna is mechanism only, never authority

## Open questions
- State management conflict: the global CLAUDE.md says Provider + ChangeNotifier with ProviderX class names, while the Nuvai pack (ADR 0008) and the task say Riverpod Notifier with NotifierX/providerX. The task brief chose Riverpod; should the owner confirm?
- l10n: Nuvai makes Arabic the ARB template (app_ar.arb first, six plural forms). For an English-only research tool, use app_en.arb as the template with no Arabic, or keep the bilingual setup for house-style fidelity?
- Monorepo (packages/models + packages/ui) or a single package with folder boundaries? The single package is recommended for a one-screen app.
- Implement a tool/house_rules.dart scanner (in the Nuvai style, with tests) or rely on grep checks in a script/CI?
- Routing: one screen needs no router. Confirm no go_router (the global style says Navigator 1.0 by default; Nuvai uses go_router).
- Token values: no generator (palette.py/prove.py) exists for this app. Should a small hand-authored semantic palette with light+dark be acceptable, recorded in an ADR?
- Is git/CI expected for the FYP repo (branch-per-phase, GitHub Actions running the DoD), or only local DoD runs?
