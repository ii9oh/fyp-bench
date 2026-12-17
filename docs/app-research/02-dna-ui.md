# dna-ui

## Sources read
All of app-dna 05, 07, 08, 11, 12, 13 and build/02-where-to-look.md §4. I also checked the current code in `/Users/sohaib/Desktop/Nuvai/Code/Nuvai-CRM-App` to see how Sohaib actually builds today. The app-dna chapters audit **qafelah_app**, and they mostly record what NOT to do. build/02 §4 says app-dna is "mechanism only, never authority". It is still worth opening for: how ARB plurals and placeholders are declared, the double-submit contract, the sheet-over-dialog idiom, the recipes, and the antipatterns. build/00-README §4 settles three disagreements:
| qafelah does | Nuvai (the house way) does |
|---|---|
| 48 raw colour constants across 3 classes | Semantic tokens through **one** `ThemeExtension`, no raw colour outside the token layer |
| Supabase called straight from repos | (n/a offline) |
| `StateNotifierProvider` | Riverpod `Notifier`/`AsyncNotifier`, hand-written state, **no codegen** |

---
## 1. Design system (what to copy, scaled down)
**The real pattern** (`packages/nuvai_ui/lib/src/theme/nuvai_tokens.dart`, `nuvai_theme.dart`):
- **One** `@immutable` `ThemeExtension<XTokens>` holds nested typed groups: `colours`, `typography`, `space`, `shape`, `motion`. The code explains why it is one extension and not five: lerp safety and a single lookup.
- A `factory XTokens.resolve(key)` resolves every token once, when the theme is built, never inside a widget. `copyWith`, `lerp` (with `if (other == null) return this;`) and `==`/`hashCode` are hand-written.
- Widgets read tokens only through a `BuildContext` extension:
```dart
extension BenchTokensContext on BuildContext {
  BenchTokens get tokens => Theme.of(this).extension<BenchTokens>()!; // ! deliberate: missing ext = config error
  BenchColours get colours => tokens.colours;
  BenchTypography get typography => tokens.typography;
  BenchSpace get space => tokens.space;
  BenchShape get shape => tokens.shape;
}
```
- The group accessor is named `typography`, not `type`, because `ThemeExtension` already declares `type`. `copyWith`, `lerp`, `hashCode` and `toString` are also forbidden as token names.
- `abstract final class BenchTheme { static ThemeData resolve(BenchResolution key) {...} static ThemeData get light / get dark }` builds `ThemeData(useMaterial3: true, brightness:, colorScheme: colorScheme(b, colours), extensions: [tokens], scaffoldBackgroundColor: colours.bgCanvas, splashFactory: NoSplash.splashFactory, fontFamily: ..., textTheme: _textTheme(tokens.typography, colours), dialogTheme: DialogThemeData(barrierColor: colours.bgScrim), bottomSheetTheme: BottomSheetThemeData(modalBarrierColor: colours.bgScrim))`.
- **Every `ColorScheme` role is mapped from a semantic token**, for example `primary: c.bgAccentSolid`, `error: c.bgDangerSolid`, `surface: c.bgCanvas`, `onSurface: c.textPrimary`, `outline: c.borderDefault`, `outlineVariant: c.borderHairline`, `surfaceTint: c.bgCanvas` (this kills M3 tint), and `shadow`/`scrim` from tokens, never pure black. The `TextTheme` is also built from the typography tokens, so stock Material widgets come out on-brand.
- **Colour naming** is semantic, prefixed `bg*`/`text*`/`border*`/`icon*`. Examples: `bgCanvas`, `bgSunken`, `bgSurface`, `bgSurfaceHover`, `bgScrim`, `textPrimary`, `textSecondary`, `textPlaceholder`, `textDisabled`, `textAccent`, `borderHairline`, `borderDefault`, `borderStrong`, `borderFocus`, `bgActionPrimary`, `textOnActionPrimary`, `bgActionDisabled`, `bgDangerSolid`, `textDanger`, `bgDangerSubtle`, `iconSecondary`. Raw hex values exist **only** inside the colours file, as `static const light` / `static const dark` instances.
- **Typography slots**: `displayXL`, `displayLarge`, `displayMedium`, `displaySmall`, `titleLarge`, `titleMedium`, `titleSmall`, `bodyLarge`, `bodyMedium`, `bodyStrong`, `rowPrimary`, `rowSecondary`, `label`, `labelSmall`, `mono` (tabular numerals; useful for timings and metrics). The font is bundled (Cairo variable) with `fontFamilyFallback`, and the OFL licence is registered through `LicenseRegistry.addLicense` in bootstrap.
- **Space and shape**: named doubles, never `const SizedBox` widgets as in qafelah's `spaces.dart`. Shape tokens are `radiusOverlay`, `radiusCard`, `radiusControl`, `radiusChip`, `radiusPill`, `borderWidthHairline`, `borderWidthControl`, `borderWidthEmphasis`. qafelah's effective rhythm was 4/8/12/16/24/32, and the global CLAUDE.md grid agrees.
- **Components** live under `components/<family>/default_*.dart` with named-constructor variants, not boolean flags. Examples: `DefaultLoader.inControl()` / `.refresh()`, `DefaultSkeleton.line/row/card`, `DefaultEmptyState(...)` / `.line(...)`, `DefaultButton`. For this app, keep a handful in `lib/core/components/`: `default_button.dart`, `default_card.dart`, `default_loader.dart`, `default_error_state.dart`, `default_empty_state.dart`, and maybe `default_metric_row.dart`.
- **Light/dark**: provide both `theme:` and `darkTheme:` and leave `themeMode` at its default, which is system. The real app passes `themeAnimationDuration`/`Curve` from motion tokens. Never hardcode `ThemeMode.light`, and never ship a placeholder dark scheme (qafelah's dark scheme had 8 of 11 slots set to the same typo hex and `Brightness.light`).
- **Resolution key**: `MaterialApp(theme: BenchTheme.resolve(key(Brightness.light)), darkTheme: BenchTheme.resolve(key(Brightness.dark)))`, where the key includes `reduceMotion: MediaQuery.disableAnimationsOf(context)`. Text scale is clamped only above 2.0: `builder: (c, child) => MediaQuery(data: MediaQuery.of(c).copyWith(textScaler: MediaQuery.textScalerOf(c).clamp(maxScaleFactor: 2)), child: child ?? const SizedBox.shrink())`.

## 2. ARB localisation (real config, `apps/mobile/l10n.yaml`)
```yaml
arb-dir: lib/core/l10n
template-arb-file: app_ar.arb        # Nuvai/qafelah: Arabic is the template. For an English-only research app use app_en.arb as template.
output-localization-file: app_localizations.dart
output-class: AppLocalizations
output-dir: lib/core/l10n/gen
nullable-getter: false               # no `!` at call sites
required-resource-attributes: true   # every key needs an @key description
untranslated-messages-file: l10n_untranslated.json
use-escaping: true
header: "// dart format off\n// coverage:ignore-file"
```
- In the pubspec, set `flutter: generate: true` and depend on `flutter_localizations: sdk`, `intl`. gen-l10n is allowed; it is SDK plumbing, not the banned model codegen.
- Exclude the generated files in the app's `analysis_options.yaml`: `analyzer: exclude: [lib/core/l10n/gen/**]`.
- The `lib/core/l10n/l10n.dart` access extension:
```dart
import 'package:flutter/widgets.dart';
import 'package:bench/core/l10n/gen/app_localizations.dart';
export 'package:bench/core/l10n/gen/app_localizations.dart';
extension AppLocalizationsContext on BuildContext {
  AppLocalizations get l10n => AppLocalizations.of(this);
}
```
- Consume strings as `context.l10n.benchRunAction`, never as `AppLocalizations.of(context)!`, and never as a literal string in a `Text`.
- **ARB format**: start each file with `"@@locale": "ar"` / `"en"`. Every key in the template gets an `@key` block with a `description`. **Placeholders must use the `placeholders` wrapper** (qafelah's 28 keys without it produced `Object` parameters):
```json
"benchItemProgress": "Item {done} of {total}",
"@benchItemProgress": {"description": "Progress line during a run", "placeholders": {"done": {"type": "int"}, "total": {"type": "int"}}}
```
- Plurals are full ICU. Arabic needs `one/two/few/many/other` (the Nuvai pack also adds zero), and English needs `one/other`.
- Key naming is `<feature><Element><Qualifier>` in camelCase, for example `authSignInTitle` or `authCodeBody`.
- If a key is missing from a non-template ARB, gen-l10n silently inlines the template string. The real repo has a CI step (`tools/check_arb.dart`) that checks key parity both ways.
- **Wiring**: `supportedLocales: const [Locale('ar'), Locale('en')]`, plus `localizationsDelegates: const [AppLocalizations.delegate, GlobalMaterialLocalizations.delegate, GlobalWidgetsLocalizations.delegate, GlobalCupertinoLocalizations.delegate]`. Never set direction by hand. The locale decides it through `GlobalWidgetsLocalizations`.
- **RTL discipline** (even if the app is English-only): use `EdgeInsetsDirectional`, `AlignmentDirectional`, `PositionedDirectional`, `BorderRadiusDirectional` and `TextAlign.start/end`. Never hardcode `TextDirection.rtl` (qafelah had 17 such sites). Never use the `Localizations(locale: Locale('en'))` island hack.
- **Persisted locale (if added)**: `ServiceLanguage(SharedPreferences)` is injected. A `providerServiceLanguage` throws until bootstrap overrides it. `NotifierLanguage extends Notifier<NuvaiLocale?>` uses `build() => ref.watch(providerServiceLanguage).read()`, and `MaterialApp` reads `locale: localeOf(ref.watch(providerLanguage))`.
- **Numbers**: format through `intl` `NumberFormat`. qafelah never did and mixed `٣` with `3`.

## 3. Loading / error / empty triad
**The house shape** is a sealed `ModelAsync<T>` in `packages/models/lib/src/state/model_async.dart`, hand-written, with no freezed:
```dart
sealed class ModelAsync<T> { const ModelAsync();
  T? get valueOrNull => switch (this) { AsyncReady<T>(:final value) => value, AsyncLoading<T>(:final previous) => previous, AsyncFailed<T>(:final previous) => previous, AsyncEmpty<T>() => null }; }
final class AsyncLoading<T> extends ModelAsync<T> { const AsyncLoading({this.previous, this.since}); ... == / hashCode }
final class AsyncReady<T>  extends ModelAsync<T> { const AsyncReady(this.value, {this.asOf, this.isStale = false}); ... }
// + AsyncFailed<T>(ModelFailure failure, {previous}), AsyncEmpty<T>(EmptyReason reason)
enum EmptyReason { firstRun, filtered, awaitingInput, completed, unavailable }
```
`DefaultAsyncView<T>({required ModelAsync<T> state, required builder, required skeleton, required emptyBuilder, required failureBuilder})` switches over all four branches with **no `default`**, and it owns the timing floors (400 ms floor, 1300 ms, 10 s slow path).

**Component contracts:**
- `DefaultLoader` has only `.inControl()` (16 px, inside a pressed button, replacing its label) and `.refresh()`. **A full-screen spinner is banned**, and full screens use a skeleton instead. It is wrapped in `ExcludeSemantics` and coloured by tokens (`IconTheme` colour or `colours.iconSecondary`).
- `DefaultErrorState({required failure, required headline, required body, retryLabel, onRetry, isRetrying, ...})` always offers a real retry button. This generalises qafelah's `ErrorTrips({message, onRefresh})`.
- `DefaultEmptyState({reason, headline, body, glyph, actionLabel, onAction})`, with a `.line()` variant.
- `DefaultSkeleton.line/row/card(count:)`.

**Rules:**
- Empty is distinct from error. qafelah's `game_slot` rendered the two identically.
- Never use a bare `CircularProgressIndicator` outside the states folder (house rule 13: `progress-outside-states`). No `isLoading` boolean (house rule 15).
- **Double-submit contract**: the first line of every mutating method is a guard (`if (state is AsyncLoading) return;`), and the button reflects busy state through `DefaultLoader.inControl()`. Copy both halves.
- Errors are snackbars, confirmations are sheets, and dialogs are only for destructive confirms.
- Long lists use `ListView.builder`, never `.map().toList()` inside a `Column`.
- **For FYP Bench**: model the run as `ModelAsync<ModelRunSummary>`. Load model/items gives the skeleton, the run gives in-button busy plus a progress meter, failure gives `DefaultErrorState` with retry, and "no item set picked" gives `DefaultEmptyState(reason: EmptyReason.awaitingInput)`.

## 4. Testing (qafelah had none; this is the corrected approach)
- **Mirror layout**: `test/features/<feature>/state/..._test.dart`, `.../view/screen_..._test.dart`, `test/support/` for fakes and overrides, plus a `test/house_rules_test.dart`. Dev dependencies: `flutter_test`, `mocktail` (no mockito, no codegen), `very_good_analysis`.
- **Seams**: constructor injection, with services exposed as `Provider`s that `ProviderScope(overrides: [...])` replaces in tests. Bootstrap uses the same mechanism:
```dart
runApp(ProviderScope(overrides: [providerServiceLanguage.overrideWithValue(ServiceLanguage(prefs))], child: const AppBench()));
```
For Bench, the llama.cpp runner, device-metrics reader, file/exporter and uploader should each be an abstract `Service*` behind a `Provider`, faked in tests.
- **Value equality** on state and model classes (hand-written `==`/`hashCode`), so an assertion is one line.
- **Host helper**, from `packages/nuvai_ui/test/support/component_host.dart`:
```dart
Widget componentHost(Widget child, {TextDirection direction = TextDirection.ltr, Brightness brightness = Brightness.light, bool reducedMotion = false, double textScale = 1}) => MaterialApp(
  theme: BenchTheme.resolve(BenchResolution(brightness: brightness, reduceMotion: reducedMotion)),
  home: Builder(builder: (context) => MediaQuery(data: MediaQuery.of(context).copyWith(disableAnimations: reducedMotion, textScaler: TextScaler.linear(textScale)),
    child: Directionality(textDirection: direction, child: Scaffold(body: Center(child: child))))));
const bothDirections = [TextDirection.ltr, TextDirection.rtl];
```
For screens, the app-dna prescribes a `pumpApp` that wires `ProviderScope` + `MaterialApp` + l10n delegates + a fixed `Locale`.
- **What to test**: notifier unit tests over every state transition, with `ProviderContainer` and overrides (`addTearDown(container.dispose)`). A widget test per triad branch, in light and dark, LTR and RTL, and at text scale 2.0. Unit tests for JSONL parse/serialise round-trips and the metrics model. Goldens are optional for this app.

## 5. Lint / analysis (the real root `analysis_options.yaml`)
```yaml
include: package:very_good_analysis/analysis_options.yaml
analyzer:
  language: {strict-casts: true, strict-inference: true, strict-raw-types: true}
  errors: {avoid_print: error, always_use_package_imports: error, prefer_const_constructors: error, always_declare_return_types: error}
  exclude: ["**/*.g.dart", "**/*.freezed.dart", "lib/core/l10n/gen/**"]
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
- Verify the lint package actually resolves: `grep very_good_analysis pubspec.lock`. qafelah's `flutter_lints` was mis-nested and never resolved, so no lints ran.
- CI and local gates: `dart format --output=none --set-exit-if-changed .`, `flutter analyze --fatal-infos`, `flutter test`.
- No lint can see a raw `Color`. Nuvai uses a house-rules scanner (`tools/lib/src/house_rules.dart`), run as a test, that flags `raw-colour`, `raw-text-style`, `raw-duration`, `raw-measurement`, `physical-layout`, `user-visible-string`, `progress-outside-states`, `is-loading-flag` and `bare-text`. The opt-out comment is `// house:allow <id> — <reason>`. A minimal version for Bench is a `test/house_rules_test.dart` that greps `lib/` outside `core/style/` for `Color(0x`, `Colors.`, `EdgeInsets.only(left|right`, `TextDirection.rtl` and `print(`.
- Logging uses `dart:developer` `log(...)`, never `print`. No empty `catch (e) {}`: catch with an `on` clause, and use `rethrow` where needed.

## 6. Tooling, FVM, entry point
- **Flutter pin**: qafelah used FVM `.fvmrc` (`{"flutter": "3.38.6"}`). The current Nuvai repo pins with `.flutter-version` = `3.44.4`, and CI checks the pin (`tools/check_flutter_pin.py`, `subosito/flutter-action` with `flutter-version: '3.44.4'`). Pin one exact version in one place and run commands as `fvm flutter ...` if using FVM. The Dart SDK constraint in Nuvai is `^3.12.0`, with `flutter: ">=3.44.0"`.
- **One entry point**: `lib/main.dart` is `Future<void> main() => bootstrap();`. `bootstrap()` runs `WidgetsFlutterBinding.ensureInitialized()`, sets `FlutterError.onError` to a `dart:developer` log call, registers font licences, awaits `SharedPreferences.getInstance()`, then calls `runApp(ProviderScope(overrides: [...], child: const AppBench()))`.
- Configuration comes in through `--dart-define`, read by a `ModelConfig.fromEnvironment()` const class, never through duplicated `main_*.dart` files. qafelah had two ~175-line mains differing by 4 lines.
- **Document the commands in the README.** qafelah documented none. Typical set:
```
fvm install && fvm flutter pub get
fvm flutter gen-l10n
fvm flutter analyze --fatal-infos && fvm flutter test
fvm dart run flutter_launcher_icons
fvm dart run flutter_native_splash:create
fvm flutter build apk --release / fvm flutter build ipa --release
```
- The pubspec carries a comment block explaining each dependency, plus a "Notably absent, and not by oversight" section listing the packages deliberately left out.
- **Versioning**: bump `version: x.y.z+n` monotonically. qafelah's build number went backwards three times.

## 7. Platform, icons, splash (keep it minimal)
- **Icons**: `flutter_launcher_icons` configured in exactly **one** place, either a `flutter_launcher_icons:` block in the pubspec or a root yaml file, not three copies that disagree. Use a **PNG source with alpha**, not the `.jpg` qafelah used. Set `adaptive_icon_background` and `adaptive_icon_foreground` for Android and `remove_alpha_ios: true`. Include no `web`/`windows`/`macos` placeholder blocks.
- **Splash**: `flutter_native_splash` in one config, with `color` + `image`, plus `color_dark`/`image_dark` and an `android_12:` section (qafelah had none). There is no need for `preserve()`/`remove()` if bootstrap is fast, and there should be no network awaits before `runApp`. qafelah awaited two network round-trips before the first frame.
- **Identifiers**: one reverse-DNS id shared by Android `applicationId` and iOS bundle id (qafelah's two differed and the Android one was not reverse-DNS). Delete unused `web/`, `windows/`, `linux/` and `macos/` scaffolding.
- **Permissions and orientation**: for an offline app, request no notification permissions and no ATT. Declare only the permissions actually needed: a battery-stats read if any, and network only for the upload to the Mac. Lock orientation to portrait deliberately with `SystemChrome.setPreferredOrientations` in bootstrap, and only if wanted. qafelah's lock lived in a dead file.
- **Release signing**: guard `key.properties` both on load and on use, so a fresh clone still configures.
- Keep platform branching narrow and concentrated in services (`Platform.isIOS` only inside `Service*` classes, for example the metrics reader).

## 8. Naming (observed in Nuvai-CRM-App/apps/mobile)
- **Files**: `screen_*.dart`, `notifier_*.dart`, `state_*.dart`, `provider_*.dart`, `repo_*.dart`, `service_*.dart`, `helper_*.dart`, `model_*.dart`, `*_widget.dart`, `default_*.dart`.
- **Classes put the kind first**: `ServiceLanguage`, `NotifierLanguage`, `ModelConfig`, `ScreenBench`, `AppMobile`. Providers are `providerX` top-level finals.
- **Layout**: `lib/core/{l10n,services,config,router}`, `lib/features/<f>/{repo,state,view/screens,view/widgets,models}`, and `lib/app/app_<surface>.dart`.
- Imports are always `package:`; there are no barrel files in app code.

## 9. Antipatterns to avoid (from app-dna 05/07/08/12/13/16)
- **Colour and style**:
  - Multiple colour sources (`ColorScheme` plus `ExtraColors` plus `AppColors`).
  - `Colors.grey.shade*`: 632 uses in qafelah.
  - Raw `Color(0x..)` in widgets.
  - A broken dark scheme.
  - Hardcoded `themeMode: ThemeMode.light`.
- **Layout**:
  - Spacing defined as `SizedBox` widget constants.
  - Inline `EdgeInsets` literals.
  - Reaching for `getIt` to read a static `Sizer` that captures `MediaQuery` once. Use `MediaQuery.sizeOf(context)` or `LayoutBuilder` instead.
- **Fonts**: undeclared font families, scrambled weight maps, bundled dead fonts.
- **Localisation**:
  - Hardcoded user-facing strings (qafelah had 396).
  - `@key` metadata without the `placeholders` wrapper.
  - A committed `desiredFileName.txt` placeholder file.
  - Hardcoded RTL, and physical-direction APIs (only 25% of qafelah's layout code was directional).
- **States**:
  - Duplicated per-feature empty, error and loading widgets (four empty widgets with four visual languages).
  - Bare spinners.
  - Per-feature status enums instead of one async model.
  - No retry on failures reported by snackbar.
  - No timeouts: wrap llama.cpp and upload futures in `.timeout`.
- **Code hygiene**:
  - Empty `catch (e) {}` blocks.
  - `print`.
  - A `main.dart` that is 100% commented out.
  - Unused dependencies (qafelah had 15).
  - Freezed used for only 2 files.
  - Mixed relative and `package:` imports.
- **State lifecycle**:
  - `TextEditingController`s held in state and never disposed.
  - I/O fired from a getter called in `build()`.
- **Repo and tooling**:
  - Lints declared but never resolved.
  - No CI.
  - Committed build outputs and zips.
  - Secrets in source.
  - The template counter test left in place, so `flutter test` fails.

## Key rules
- One ThemeExtension<BenchTokens> with nested groups (colours/typography/space/shape/motion), hand-written copyWith/lerp/==, resolved once via factory .resolve(key); widgets read only via context.colours / context.typography / context.space / context.shape
- No raw Color(0x..)/Colors.* outside the colours file; ColorScheme roles and TextTheme are mapped FROM tokens; scrims and shadows come from tokens, never pure black
- Ship both theme and darkTheme (no hardcoded ThemeMode.light); clamp textScaler only above 2.0 in MaterialApp.builder; respect MediaQuery.disableAnimationsOf
- ARB l10n via flutter gen-l10n (allowed, not banned codegen): l10n.yaml with arb-dir lib/core/l10n, output-dir lib/core/l10n/gen, nullable-getter: false, required-resource-attributes: true; @@locale in each ARB; placeholders always inside a 'placeholders' wrapper with types; consume via context.l10n extension, never literals or AppLocalizations.of(context)!
- Directional APIs only (EdgeInsetsDirectional/AlignmentDirectional/TextAlign.start); never hardcode TextDirection.rtl; locale decides direction
- One async model: sealed ModelAsync<T> {AsyncLoading, AsyncReady, AsyncFailed, AsyncEmpty} hand-written with ==; exhaustive switch with no default; empty distinct from error
- Triad: DefaultLoader only .inControl()/.refresh() (no full-screen spinner; use DefaultSkeleton), DefaultErrorState always with real retry, DefaultEmptyState with EmptyReason; no bare CircularProgressIndicator outside states folder; no isLoading bool
- Double-submit: guard first line of every mutating notifier method AND show busy state in the button
- Riverpod Notifier/AsyncNotifier, hand-written state, no codegen, no StateNotifier; services as Provider overridden in ProviderScope (bootstrap and tests use same seam)
- Lints: very_good_analysis + strict-casts/inference/raw-types; avoid_print, always_use_package_imports, prefer_const_constructors, always_declare_return_types as errors; avoid_catches_without_on_clauses; exclude l10n/gen; verify the lint package is in pubspec.lock
- Single entry: main.dart -> bootstrap(); config via --dart-define, no duplicated main_*.dart; FlutterError.onError -> dart:developer log; no print, no empty catch
- Pin the Flutter version in one place (.fvmrc for FVM, or .flutter-version as Nuvai does) and document the commands in the README
- Tests mirror lib/, use mocktail plus a componentHost/pumpApp helper (theme + l10n delegates + fixed locale + direction + textScale), test both directions/brightness and text scale 2.0; add a house_rules_test grepping lib/ for raw colours/physical APIs/print
- Icons and splash each configured in ONE place, PNG-with-alpha source, adaptive icon, dark splash and android_12 section; no network awaits before runApp
- Naming: file and class prefixes screen_/notifier_/state_/provider_/repo_/service_/helper_/model_/default_ and *_widget; classes ServiceX/NotifierX/ModelX/ScreenX; providerX finals; package: imports only, no barrels in app code

## Open questions
- Should the one-screen app ship ARB in both ar and en with app_ar.arb as the template (house rule), or en-only with app_en.arb as the template, since the task says English UI is acceptable?
- Should the design tokens be a local lib/core/style/ copy (a mini BenchTokens), or should the app depend on packages/nuvai_ui from Nuvai-CRM-App (Cairo font, Nuvai palette)? A local copy seems right for an independent FYP app.
- Pin the Flutter version with FVM .fvmrc (qafelah style) or .flutter-version (current Nuvai style), and which version: 3.44.4 to match Nuvai?
- Global ~/.claude/CLAUDE.md says Provider+ChangeNotifier for Jai-family apps, but the user asked for the Nuvai/app-dna way (Riverpod Notifier, no codegen). Confirm Riverpod 3.x flutter_riverpod is intended.
- Should the full house_rules scanner and CI workflow (GitHub Actions) be replicated, or is a minimal house_rules_test.dart plus a format/analyze/test script enough for an MSc app?
- Lock orientation to portrait, and include flutter_native_splash at all for a research tool?
