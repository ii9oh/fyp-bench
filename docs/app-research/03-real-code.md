# real-code

Source inspected: `/Users/sohaib/Desktop/Nuvai/Code/Nuvai-CRM-App`. Nothing was modified. Where this conflicts with the global CLAUDE.md (Provider/ChangeNotifier, `ColorTokens`, Navigator 1.0), the newer code in this repo is the more authoritative source.

## 1. Workspace and pins
- **Flutter version:** `.flutter-version` is `3.44.4`.
- **Root `pubspec.yaml`:** it is a pub workspace (`name: nuvai_workspace`, `publish_to: none`, `environment: sdk: ^3.12.0`). Members are `packages/models`, `packages/nuvai_ui`, `packages/nuvai_test`, `apps/gallery`, `apps/mobile` and `tools`.
- **Member pubspecs:** each has `resolution: workspace`, `sdk: ^3.12.0`, `flutter: ">=3.44.0"`, and a long `#` comment justifying every dependency and every deliberate absence.
- **Locked versions** (from `pubspec.lock`):

| Package | Version |
|---|---|
| flutter_riverpod / riverpod | 3.4.3 (`^3.4.3`) |
| go_router | 18.0.2 |
| intl | 0.20.2 |
| shared_preferences | 2.5.6 |
| supabase_flutter | 2.18.2 |
| connectivity_plus | 7.3.2 (pinned exactly) |
| very_good_analysis | 9.0.0 |
| mocktail | 1.0.5 |
| test | ^1.25.0 (resolves to 1.31.0) |
| analyzer (tools only) | 12.1.0 |

- **Not used:** no freezed, json_serializable, build_runner, riverpod_generator, bloc, google_fonts or flutter_animate.
- **`apps/mobile/pubspec.yaml`:** `flutter: generate: true` (for gen-l10n) and `uses-material-design: true`. Dev dependencies are `flutter_test`, `mocktail`, `nuvai_test`, `nuvai_tools` and `very_good_analysis`.
- **Entry point:** one only, `lib/main.dart` → `Future<void> main() => bootstrap();`. Flavour comes from `--dart-define`, so there are no `main_dev`/`main_prod` files.

## 2. Lints (root `analysis_options.yaml`, inherited by every package)
```yaml
include: package:very_good_analysis/analysis_options.yaml
analyzer:
  language: { strict-casts: true, strict-inference: true, strict-raw-types: true }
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
- `apps/mobile/analysis_options.yaml` includes `../../analysis_options.yaml` and excludes `lib/core/l10n/gen/**`.
- **What the lints force:**
  - Imports are always `package:` imports, never relative.
  - Public members carry `///` docs.
  - `print` is banned; use `dart:developer` `log(...)` instead.
  - Fire-and-forget calls are wrapped in `unawaited(...)`.
  - Every `catch` is a typed `on X catch`.
- **CI** (`.github/workflows/ci.yml`):
  - `dart format --output=none --set-exit-if-changed`
  - `dart analyze --fatal-infos`
  - `dart run tools/lint_tokens.dart`, `dart run tools/house_rules.dart`, `dart run tools/check_arb.dart`
  - `flutter test --exclude-tags golden`

## 3. Folder layout and file/class naming (`apps/mobile/lib`)
```
lib/main.dart, lib/bootstrap.dart, lib/app/app_mobile.dart (AppMobile)
lib/core/{clients/client_supabase.dart, clients/guard_postgrest.dart, config/model_config.dart,
          l10n/{app_ar.arb, app_en.arb, l10n.dart, gen/}, router/{router_mobile.dart, helper_routes.dart},
          services/service_language.dart, service_sign_out.dart …}
lib/features/<feature>/{repo/repo_<x>.dart, state/state_<x>.dart, state/notifier_<x>.dart,
          state/provider_<x>.dart, models/…, view/screens/screen_<x>.dart, view/widgets/<feature>_<x>_widget.dart,
          view/helper_<x>_labels.dart}
```
- **Prefix rule:** the noun prefix goes on both the file name and the class name.

| File | Class |
|---|---|
| `state_workspace.dart` | `StateWorkspace` |
| `notifier_memberships.dart` | `NotifierMemberships` |
| `repo_memberships.dart` | `RepoMemberships` |
| `screen_workspaces.dart` | `ScreenWorkspaces` |
| `service_language.dart` | `ServiceLanguage` |
| `helper_routes.dart` | `HelperRoutes` (an `abstract final class` of `static const String` paths) |
| `model_config.dart` | `ModelConfig` |
| `today_cold_section_widget.dart` | `TodayColdSectionWidget` |

- **Private in-file widgets:** `_WorkspaceRowWidget`, `_FailureWidget`.
- **Provider variables:** prefixed with `provider`, e.g. `providerMemberships`, `providerRepoMemberships`, `providerServiceSignOut`, `providerSession`, `providerRouter`.
- **Barrels:** only the shared packages have one (`package:models/models.dart`, `package:nuvai_ui/nuvai_ui.dart`). App code has none.
- **File headers:** every file opens with a `///` library doc and `library;`.

## 4. State: Riverpod 3 `Notifier` with a hand-written `ModelAsync`
- No `AsyncNotifier` or `StateNotifier` is used. Async state is `Notifier<ModelAsync<T>>`, using the house sealed type from `packages/models`.
- Riverpod's own async types are hidden at every import:
```dart
import 'package:flutter_riverpod/flutter_riverpod.dart'
    hide AsyncData, AsyncError, AsyncLoading, AsyncValue;
```
- **Provider and notifier** (`apps/mobile/lib/features/workspace/state/notifier_memberships.dart`):
```dart
final NotifierProvider<NotifierMemberships, ModelAsync<List<ModelMembership>>>
providerMemberships =
    NotifierProvider<NotifierMemberships, ModelAsync<List<ModelMembership>>>(
      NotifierMemberships.new,
    );

class NotifierMemberships extends Notifier<ModelAsync<List<ModelMembership>>> {
  @override
  ModelAsync<List<ModelMembership>> build() {
    ...
    final scope = ref;
    unawaited(Future<void>.microtask(() => _load(scope)));
    return AsyncLoading<List<ModelMembership>>(since: _now());
  }

  Future<void> refresh() async {
    state = AsyncLoading<List<ModelMembership>>(previous: state.valueOrNull, since: _now());
    await _load(ref);
  }

  Future<void> _load(Ref scope) async {
    if (!scope.mounted) return;
    final result = await scope.read(providerRepoMemberships).fetchMemberships();
    if (!scope.mounted) return;
    state = switch (result) {
      Success(:final value) when value.isEmpty =>
        AsyncEmpty<List<ModelMembership>>(EmptyReason.firstRun, asOf: _now()),
      Success(:final value) => AsyncReady<List<ModelMembership>>(value, asOf: _now()),
      Failure(:final failure) => AsyncFailed<List<ModelMembership>>(failure, previous: state.valueOrNull),
    };
  }

  static DateTime _now() => DateTime.now().toUtc();
}
```
- **Multi-field state class** (`state_workspace.dart`): `@immutable class StateWorkspace` with:
  - a `const` constructor with defaults (`this.workspace = const AsyncLoading<ModelWorkspace>()`);
  - `final` fields, including `ModelAsync<T>` fields and a `ModelFailure? failure`;
  - computed getters;
  - an explicit `copyWith` and, where needed, a `withoutFailure()`;
  - `==` and `hashCode` written by hand (`setEquals`/`mapEquals`, `Object.hash`), plus `toString`.
  - Named constructors: `const StateSession.unknown()`, `StateGallery.initial()`.
  - Enum status fields such as `enum SessionStatus { unknown, signedOut, noWorkspace, signedIn }`.
  - A `bool isLoading` is banned (house rule 15); use `ModelAsync` instead.
- **Simple notifier example** (`core/services/service_language.dart`):
```dart
class NotifierLanguage extends Notifier<NuvaiLocale?> {
  @override
  NuvaiLocale? build() => ref.watch(providerServiceLanguage).read();
  Future<void> choose(NuvaiLocale locale) async { await ref.read(providerServiceLanguage).write(locale); state = locale; }
}
```
- **Values that can't be built inside a provider** use a provider that throws until `bootstrap` overrides it:
```dart
final Provider<ServiceLanguage> providerServiceLanguage = Provider<ServiceLanguage>((Ref ref) {
  throw StateError('providerServiceLanguage was read before bootstrap() overrode it.');
});
```
- **`bootstrap.dart`** does the setup in this order:
  1. `WidgetsFlutterBinding.ensureInitialized()`
  2. `FlutterError.onError = (d) { log(d.exceptionAsString(), stackTrace: d.stack); }`
  3. `const config = ModelConfig.fromEnvironment()`
  4. awaits the async setup (Supabase, `SharedPreferences.getInstance()`)
  5. `runApp(ProviderScope(overrides: [providerConfig.overrideWithValue(config), ... providerServiceLanguage.overrideWithValue(ServiceLanguage(preferences))], child: const AppMobile()))`
- **Derived read-only values** are plain providers: `final Provider<StateToday> providerToday = Provider<StateToday>((Ref ref) {...})`. Narrow watches use `ref.watch(providerX.select(...))`.
- **Rules followed:** one notifier per concern, and listeners use `ref.listen` / `ref.listenManual`.

## 5. Shared types in `packages/models`
- Plain Dart with no dependencies at all (`dependencies: {}`, not even `meta`).
- `lib/src/<area>/model_*.dart`, `helper_*.dart` and `fixture_*.dart`, all exported from `lib/models.dart`.
- **`ModelAsync<T>`** (`lib/src/state/model_async.dart`):
  - `sealed class ModelAsync<T>` with `T? get valueOrNull`.
  - Four `final class` cases: `AsyncLoading({previous, since})`, `AsyncReady(value, {asOf, isStale})`, `AsyncEmpty(EmptyReason reason, {asOf})`, `AsyncFailed(ModelFailure failure, {previous})`.
  - `enum EmptyReason { firstRun, filtered, awaitingInput, completed, unavailable }`.
- **`ResultOf<T>`** (`result_of.dart`): `sealed class ResultOf<T>` with `final class Success<T>(this.value)` and `final class Failure<T>(this.failure)`.
- **`ModelFailure`** (`model_failure.dart`):
  - `ModelFailure({required FailureKind kind, providerReason, field, retryAfter, reference})`, with asserts and a `fromJson` factory.
  - `FailureKind` has 19 values (offline, timeout, unreachable, …, storage, unknown). `unknown` requires a `reference`.
- **Model style** (`tenancy/model_membership.dart`): `final class ModelMembership` with:
  - a `const` constructor;
  - a private `factory ModelMembership._parse(Object? json)` that type-checks each field and throws `FormatException('ModelMembership.tenant_id')`;
  - a public `static ResultOf<ModelMembership> fromJson(Object? json)` that catches `on FormatException catch (e)` and returns `Failure(ModelFailure(kind: FailureKind.unknown, reference: e.message))`;
  - `listFromJson`, `copyWith`, and `Map<String, Object?> toJson()`;
  - `==`, `hashCode` and `toString` written by hand.
- **Enums** have a static `parse(Object?)` and a `wireValue` getter.
- `packages/models/analysis_options.yaml` turns off `avoid_equals_and_hash_code_on_mutable_classes` because `@immutable` would require `meta`.

## 6. Repositories and error handling
`features/workspace/repo/repo_memberships.dart`:
```dart
class RepoMemberships {
  const RepoMemberships(this.client, {this.guard = const GuardPostgrest()});
  final SupabaseClient client;
  final GuardPostgrest guard;
  Future<ResultOf<List<ModelMembership>>> fetchMemberships() => guard(() async {
    ...
    final rows = await client.rpc<Object?>(function);
    return ModelMembership.listFromJson(rows);
  });
}

final Provider<RepoMemberships> providerRepoMemberships =
    Provider<RepoMemberships>((Ref ref) => RepoMemberships(ref.watch(providerSupabase)));
```
- **Repo rules:** a repo never throws. Its body runs inside a guard that maps exceptions to `ModelFailure`.
- **The guard** is `core/clients/guard_postgrest.dart`. Its `call<T>()` runs the body with a time limit and maps exceptions to `Failure`:
  - `on TimeoutException` → `timeout`
  - `on SocketException` → `offline`
  - `on TlsException` → `unreachable`
  - `on Exception catch (error)` → mapped by Postgres code
  - `on Error` → `unknown` with a reference
- **Where exceptions may be named:** provider exception types may appear only under `/repo/` (house rule 14).
- **Dependency injection:** the client comes in through the constructor; the provider is declared at the bottom of the file.

## 7. Theme and tokens (`packages/nuvai_ui`)
- **The one `ThemeExtension`** is `NuvaiTokens` (`lib/src/theme/nuvai_tokens.dart`). It holds the groups `colours`, `typography`, `space`, `shape` and `motion`, built by `factory NuvaiTokens.resolve(NuvaiResolution key)`, with hand-written `copyWith`, `lerp`, `==` and `hashCode`.
- **Access is through a `BuildContext` extension** (this is how widgets read tokens):
```dart
extension NuvaiTokensContext on BuildContext {
  NuvaiTokens get tokens => Theme.of(this).extension<NuvaiTokens>()!;
  NuvaiColours get colours => tokens.colours;
  NuvaiTypography get typography => tokens.typography;
  NuvaiSpace get space => tokens.space;
  NuvaiShape get shape => tokens.shape;
  NuvaiMotion get motion => tokens.motion;
}
```
  In widgets: `final space = context.space; final colours = context.colours; SizedBox(height: space.gapGroup)`, `EdgeInsetsDirectional.symmetric(horizontal: context.space.padScreenX, vertical: context.space.gapGroup)`, `colours.iconSecondary`.
- **`NuvaiColours`:** an `@immutable` class with about 94 `final Color` semantic fields, e.g. `bgCanvas`, `bgSurface`, `textPrimary`, `textSecondary`, `borderHairline`, `bgActionPrimary`, `textOnActionPrimary`, `bgSelected`. It has `static const NuvaiColours light/dark` and `factory NuvaiColours.resolve(key)`. Raw `Color(0x…)` appears only in this file.
- **`NuvaiSpace`:**
  - private `const double _s0.._s48` on a 2/4/6/8/12/16/24/32/40/48 grid;
  - semantic getters: `gapGlyph`, `gapIconLabel`, `gapInline`, `gapStack`, `gapGroup`, `gapBlock`, `gapSection`, `gapZone`, `padRowX`, `padCardX/Y`, `padControlX/Y`, `padDialog`, `iconSizeSmall/Large`;
  - density-resolved fields: `padScreenX`, `padCellY`.
- **Theme assembly:**
  - `abstract final class NuvaiTheme { static ThemeData resolve(NuvaiResolution key) }` builds `ThemeData(useMaterial3: true, colorScheme: colorScheme(...), extensions: [tokens], splashFactory: NoSplash.splashFactory, fontFamily: nuvaiFontFamily, ...)`, with `light`/`dark` getters.
  - The key is `NuvaiResolution(brightness:, density: NuvaiDensity.cosy, reduceMotion:)`.
  - The font is bundled Cairo (variable `wght`). google_fonts is not used.
- **Components** live in `lib/src/components/<group>/default_*.dart`:
  - Groups are states, actions, display, feedback, inputs, navigation, overlays, text, and so on.
  - Variants are named constructors, not boolean flags: `DefaultButton.primary/secondary/subtle/danger`, `DefaultLoader.inControl()/.refresh()`, `DefaultScaffold.list/record/form/board`, `DefaultAppBar.root/child`, `DefaultText.displaySmall/titleMedium/bodyMedium/label/caption/mono(text: ...)`, `DefaultListRow.single/double`, `DefaultCard.plain/pressable`, `DefaultEmptyState(reason:, headline:)` / `.line`, `DefaultErrorState(failure:, headline:, body:, retryLabel:, onRetry:)`, `DefaultActionBar.single/pair`, `DefaultSkeleton.row(count:)`.
  - The async triad is wrapped by `DefaultAsyncView<T>(state: ModelAsync<T>, builder:, skeleton: SkeletonShape.rows(count:), emptyBuilder:, failureBuilder:, loadingAnnouncement:, loadedAnnouncement:)`.
- **Scope:** nuvai_ui has no state management. Gallery and mobile screens use only nuvai_ui widgets (house rules 102 and 202: `DefaultText`, never bare `Text`; 203: `DefaultScaffold`, never a raw `Scaffold`).

## 8. Strings and l10n
- **`apps/mobile/l10n.yaml`:** `arb-dir: lib/core/l10n`, `template-arb-file: app_ar.arb` (Arabic is the template), `output-dir: lib/core/l10n/gen`, `output-class: AppLocalizations`, `nullable-getter: false`, `required-resource-attributes: true`, `use-escaping: true`, `untranslated-messages-file: l10n_untranslated.json`, `header: "// dart format off\n// coverage:ignore-file"`.
- **Access** is through an extension in `lib/core/l10n/l10n.dart`:
```dart
export 'package:mobile/core/l10n/gen/app_localizations.dart';
extension AppLocalizationsContext on BuildContext {
  AppLocalizations get l10n => AppLocalizations.of(this);
}
```
  Usage: `final l10n = context.l10n; ... title: l10n.authWorkspaceTitle`, or with arguments, `l10n.authWorkspaceAnnouncementLoaded(memberships.length)`.
- **ARB format:**
  - Keys are `<area><Screen><Kind><Name>` camelCase, e.g. `authSignInLabelIdentifier`, `authWelcomeActionSignIn`, `homeSectionTitleGoingCold`.
  - Every key in `app_ar.arb` has an `@key` `description`; placeholders are typed (`"type": "String"`, `"example"`).
  - `app_en.arb` carries values only (plus placeholders).
- **`check_arb` gates:**
  - 27: every key is in both languages
  - 28: counted strings declare all six Arabic plural categories
  - 29: placeholders are typed
  - 30: every `FailureKind` and empty state has its words
  - 31: key shape
  - 32: banned words
- **No literal user-facing strings:** house rule 9. Formatting goes through `HelperFormat` and bidi through `HelperBidi.auto(name)` (rules 7 and 8).
- **`MaterialApp.router`** sets `locale:`, `supportedLocales: [Locale('ar'), Locale('en')]`, delegates `[AppLocalizations.delegate, GlobalMaterialLocalizations.delegate, GlobalWidgetsLocalizations.delegate, GlobalCupertinoLocalizations.delegate]`, and clamps text scale only above 2.0 in `builder`.

## 9. Widgets and screens
- **Screens:** `ScreenX extends ConsumerWidget` (`build(BuildContext context, WidgetRef ref)`), or `ConsumerStatefulWidget` with a private state class when there is local mutable state.
- **Constructor style:** `const X({required this.a, this.b, super.key})`. `super.key` comes last, because very_good_analysis puts required parameters first and `sort_constructors_first` applies.
- **Constants:** static constants live on the widget, e.g. `static const int cap = 3;` and `static const Key skeletonKey = ValueKey<String>('today.cold.skeleton');`.
- **Layout:** directional APIs only (`EdgeInsetsDirectional`, `AlignmentDirectional`); `left`/`right` fail house rule 3.
- **Pattern-matching style:** `switch (state) { AsyncEmpty() => 0, AsyncReady(:final value) => value.totalCount, ... }`.
- **Router:** `providerRouter` is a `Provider<GoRouter>`, and paths are `HelperRoutes.today` and similar. A one-screen app would not need go_router; the repo's pubspec comment says "`go_router` until the route table needs it".

## 10. House rules (`tools/lib/src/house_rules.dart`)
Each package's `test/house_rules_test.dart` runs `runHouseRules(findRoot(), only: 'apps/mobile/')` and creates one `test` per rule. Rule ids:

| Gate | Rule ids |
|---|---|
| 3 | physical-layout |
| 5 | raw-colour, raw-text-style, raw-duration, raw-curve, raw-shadow, raw-measurement (no raw values outside the token layer) |
| 6 | font-size, letter-spacing (type comes from slots) |
| 7 | bidi-api |
| 8 | direct-formatter |
| 9 | user-visible-string |
| 10 | image-semantics, bare-gesture-detector |
| 11 | fixed-height-text, text-scaler-clamp |
| 12 | animation-duration, banned-curve |
| 13 | progress-outside-states (progress indicators only in `components/states/`) |
| 14 | provider-exception (only in `/repo/`) |
| 15 | is-loading-flag |
| 16 | icon-outside-set (icons only from `NuvaiIcons`) |
| 17 | state-management-in-nuvai-ui |
| 18 | excluded-semantics-around-a-control |
| 102 | undeclared-component (every component is a nuvai_ui component) |
| 120 | opacity-on-text |
| 200 | dev-package-dependency / dev-package-import (test support is dev-only) |
| 202 | bare-text |
| 203 | raw-scaffold |

- **Opt-out:** a line comment `// house:allow <id> — <reason>`, e.g. `// house:allow raw-duration — ...` on `static const Duration requestTimeLimit = Duration(seconds: 30);`.

## 11. Tests
- **Layout:** tests mirror `lib/` (`test/features/<feature>/{state,repo,view}/..._test.dart`, `test/core/...`). Shared helpers are in `test/support/` (`fake_repo_today.dart`, `overrides_today.dart` returning `List<Override>`, `checks_screen.dart` with a11y expectations such as `expectTargetsAtLeast44`).
- **Notifier tests:** build a `ProviderContainer(overrides: [providerSession.overrideWith(() => _NotifierSessionFake(world)), providerRepoMemberships.overrideWithValue(_FakeRepo(world))])`, then `addTearDown(container.dispose)`, `container.listen(provider, (_, _) {})` and `await pumpEventQueue()`.
- **Fakes:** a hand-written `class _FakeRepo extends Fake implements RepoMemberships { @override Future<ResultOf<...>> fetchMemberships() async {...} }`, plus a mutable `_World` holder created fresh in `setUp(() => world = _World())`. mocktail (`class _MockClient extends Mock implements SupabaseClient {}`) is used only in repo tests to mock the SDK client.
- **Structure:** `group('…', () { test('plain-English sentence', () async {...}); })`, with `const` fixtures at the top of `main()` and `FixtureStrings.arabicName/mixedName/latinName` from models.
- **Widget tests:**
  - `setUpAll(loadNuvaiFonts)`
  - `tester.view..physicalSize = const Size(360, 640)..devicePixelRatio = 1`, then `addTearDown(tester.view.reset)`
  - `pumpWidget(ProviderScope(overrides: [...], child: MaterialApp(theme: NuvaiTheme.resolve(const NuvaiResolution(brightness: Brightness.light, density: NuvaiDensity.cosy)), locale:, supportedLocales: AppLocalizations.supportedLocales, localizationsDelegates: [...])))`
  - the same cases run in both `Locale('ar')` and `Locale('en')`
  - `AppLocalizations.of(tester.element(...))` to look up expected strings.
- **Goldens:** tagged `golden` in `dart_test.yaml`, run only in a pinned Linux container, and excluded locally with `--exclude-tags golden`.

## 12. Two state styles in the repo
- **`apps/mobile` (the product):** Riverpod `Notifier`.
- **`apps/gallery`:** has no Riverpod. It uses `NotifierGallery extends ChangeNotifier` with `_replace(next)` and `notifyListeners`, an `InheritedNotifier` named `ScopeGallery`, and an `@immutable StateGallery` with `.initial()` and `copyWith`. Its folders are `app/`, `state/`, `notifiers/`, `screens/`, `components/*_widget.dart` and `helpers/`. This is closer in size to a one-screen app, but the product pattern is `apps/mobile`.

## Key rules
- Pub workspace layout: root pubspec has `workspace:` members, and each member has `resolution: workspace`, `sdk: ^3.12.0`, `flutter: ">=3.44.0"`; Flutter is pinned to 3.44.4 in `.flutter-version`.
- Analysis is very_good_analysis 9.0.0 plus strict-casts, strict-inference and strict-raw-types; avoid_print, always_use_package_imports, prefer_const_constructors and always_declare_return_types are errors; public_member_api_docs, sort_constructors_first, unawaited_futures and avoid_catches_without_on_clauses are on.
- Use flutter_riverpod ^3.4.3 Notifier only, with no AsyncNotifier, StateNotifier or codegen. Async state is `Notifier<ModelAsync<T>>` using the house sealed AsyncLoading/AsyncReady/AsyncEmpty/AsyncFailed, and Riverpod's async types are hidden at import (`hide AsyncData, AsyncError, AsyncLoading, AsyncValue`).
- Providers are top-level, explicitly typed and prefixed `provider`: `final NotifierProvider<NotifierX, StateX> providerX = NotifierProvider<NotifierX, StateX>(NotifierX.new);`. Repos and services use `Provider<RepoX>((Ref ref) => RepoX(ref.watch(providerClient)))`.
- Prefixes go on both file and class names: StateX/state_x.dart, NotifierX/notifier_x.dart, RepoX/repo_x.dart, ScreenX/screen_x.dart, ServiceX, HelperX, ModelX, DefaultX (UI kit), feature-prefixed `*_widget.dart` in view/widgets/.
- Feature layout is `lib/features/<f>/{repo,state,view/screens,view/widgets}` plus `lib/core/{clients,config,l10n,router,services}`, with `lib/app/app_<name>.dart`, `lib/bootstrap.dart`, and a one-line `lib/main.dart`.
- State classes are `@immutable` with a const constructor and defaults, final fields, and hand-written copyWith, ==, hashCode and toString. A `bool isLoading` is never used; use ModelAsync.
- Repos never throw: they return `ResultOf<T>` (Success/Failure(ModelFailure)), the body runs in a guard with typed `on X catch`, and exception types appear only under /repo/.
- Models are hand-written: a private `_parse` that throws FormatException with a field reference, a public static `fromJson` returning ResultOf, toJson as `Map<String, Object?>`, enums with `parse`/`wireValue`, and no dependencies in the models package.
- No raw colours, durations, text styles or EdgeInsets numbers in widgets. Tokens come from the one ThemeExtension NuvaiTokens via `context.colours.*`, `context.space.*`, `context.typography`, `context.shape`, `context.motion`.
- Use directional APIs only (EdgeInsetsDirectional, AlignmentDirectional).
- Strings come from ARB via `context.l10n.key`. app_ar.arb is the template; the l10n.yaml output-dir is lib/core/l10n/gen with nullable-getter false; every key has an @description and typed placeholders.
- UI uses DefaultX components with named-constructor variants (DefaultText.bodyMedium, DefaultButton.primary, DefaultScaffold.form, DefaultLoader.inControl) and the loading/error/empty triad via DefaultAsyncView, DefaultErrorState and DefaultEmptyState. Bare Text and raw Scaffold are banned on surfaces.
- Bootstrap does async init before runApp and injects values via `ProviderScope(overrides: [providerX.overrideWithValue(...)])`; the provider throws StateError if read before it is overridden. FlutterError.onError logs via dart:developer `log`.
- Tests mirror lib/. Notifier tests use ProviderContainer with overrides plus addTearDown(dispose) and pumpEventQueue; fakes are hand-written `extends Fake implements RepoX` with a `_World` holder reset in setUp. mocktail is only for mocking SDK clients. Widget tests run in both ar and en with NuvaiTheme.resolve and full localization delegates.
- Every file opens with a `///` library doc and `library;`. Comments explain why, and each dependency in a pubspec is justified in a comment.
- CI runs `dart format --set-exit-if-changed`, `dart analyze --fatal-infos`, the house_rules/lint_tokens/check_arb tools, and `flutter test --exclude-tags golden`.

## Open questions
- The FYP app is standalone, outside the Nuvai monorepo, so it cannot depend on nuvai_ui, models or nuvai_tools. Should it copy a minimal NuvaiTokens-style ThemeExtension, plus ModelAsync/ResultOf/ModelFailure, into its own lib/core (or a local package), and only mirror the house rules as analysis options?
- The Nuvai code is Arabic-first (app_ar.arb is the template). For FYP Bench, should the template be English (app_en.arb) and English-only, given that English UI is acceptable?
- Should the single screen use Riverpod Notifier (the mobile app pattern) or ChangeNotifier plus InheritedNotifier (the apps/gallery pattern)? The task text says Riverpod Notifier/AsyncNotifier, while the global CLAUDE.md says Provider/ChangeNotifier.
- Does the FYP app need go_router at all? The house comment says to add go_router only when the route table needs it, so one screen probably means plain MaterialApp.
- Should very_good_analysis 9.0.0 and the strict analyzer settings be adopted in full, including public_member_api_docs (which forces `///` docs on every public member)?
