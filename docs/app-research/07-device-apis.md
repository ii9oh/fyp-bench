# device-apis

## Platform spec: device metrics, keep-alive and results transfer for FYP Bench (read-only research; no files changed)

Things I checked directly:
- `apps/mobile` in Nuvai-CRM-App runs Flutter 3.44.4 with the iOS implicit-engine and UIScene template. `AppDelegate: FlutterAppDelegate, FlutterImplicitEngineDelegate` registers plugins in `didInitializeImplicitFlutterEngine`. `MainActivity : FlutterActivity()` is empty.
- Only the debug and profile Android manifests declare INTERNET. The main manifest does not.
- House naming, taken from `service_language.dart` and `notifier_session.dart`: `ServiceX` classes, typed top-level `providerX`, `NotifierX extends Notifier<StateX>`, `ref.onDispose`, library doc comments, no codegen.

### 0. Dependencies (versions read from the pub.dev API on 2026-10-20)
```yaml
flutter_riverpod: ^3.4.3   # house standard (ADR 0008)
path_provider: ^2.1.6      # documents dir + Android getExternalStorageDirectory()
share_plus: ^13.3.1        # re-exports XFile, ShareParams, ShareResult(Status), so no cross_file dep
# optional: wakelock_plus: ^1.8.1 (needs sdk>=3.12, flutter>=3.44)
```
Leave these out:
- `battery_plus` 7.1.2: it has no current or voltage readings.
- `thermal` 1.2.2.
- `device_info_plus` 13.3.0: the channel's `deviceInfo` covers it.
- `http` 1.6.0: `dart:io` HttpClient is enough.
- `disable_battery_optimization`.
- `crypto`: integrity is checked with a byte count plus a line count instead.

**wakelock_plus vs a native call.** I read the source of wakelock_plus 1.8.1. On Android it calls `window.addFlags/clearFlags(FLAG_KEEP_SCREEN_ON)`. On iOS it sets `UIApplication.sharedApplication.idleTimerDisabled`. It only keeps the screen awake, never a partial CPU wakelock, and needs no permissions. We already own a channel, so a `setKeepAwake` method does the same in about 3 native lines and saves a dependency. That is my recommendation. wakelock_plus is an exact drop-in if a package is preferred.

### 1. Channel contract: `fyp_bench/device_metrics`, one MethodChannel
| method | args | returns |
|---|---|---|
| `snapshot` | none | `Map<String,Object?>`: one flat snapshot (keys below) |
| `deviceInfo` | none | map, read once per run and written to the run header |
| `setKeepAwake` | `{enabled: bool}` | null |
| `resetPeakRss` (Android only, optional) | none | bool. Writes `5` to `/proc/self/clear_refs` to reset VmHWM per item. SELinux may refuse it, so the result is only true when it worked |

Snapshot keys. Any value may be `null`. NaN and the `MIN_VALUE` "unsupported" markers become `null` natively, because `jsonEncode` throws on NaN.
- Common:
  - `platform` ('android'|'ios')
  - `tNs`: native monotonic clock. Android uses `SystemClock.elapsedRealtimeNanos()`; iOS uses `DispatchTime.now().uptimeNanoseconds`.
  - `thermalStatus`: Android 0..6 (NONE, LIGHT, MODERATE, SEVERE, CRITICAL, EMERGENCY, SHUTDOWN); iOS 0..3 (nominal, fair, serious, critical).
  - `batteryLevelPct` (double)
  - `batteryState` ('charging'|'discharging'|'full'|'not_charging'|'unplugged'|'unknown')
  - `plugged` (bool)
  - `powerSave`: Android `isPowerSaveMode`; iOS `isLowPowerModeEnabled`.
- Android only:
  - `currentNowRaw`, `chargeCounterUah`, `energyCounterNwh`, `voltageRaw`, `batteryTempDeciC`, `thermalHeadroom`
  - `vmRssKb`, `vmHwmKb`, `rssAnonKb`, `rssFileKb`, `rssShmemKb`, `vmSwapKb`, `nativeHeapBytes`, `sysAvailMemBytes`
- iOS only: `physFootprintBytes`, `physFootprintPeakBytes`, `residentBytes`, `availableMemBytes` (`os_proc_available_memory`).

Native code sends **raw** values. Units are normalised in Dart, and raw values are written to the samples file so Python can redo the normalisation.

### 2. Android (Kotlin, API 28–34). Files: `android/app/src/main/kotlin/<appId path>/MainActivity.kt` and `DeviceMetricsHandler.kt`
```kotlin
class MainActivity : FlutterActivity() {
  override fun configureFlutterEngine(flutterEngine: FlutterEngine) {
    super.configureFlutterEngine(flutterEngine)
    MethodChannel(flutterEngine.dartExecutor.binaryMessenger, DeviceMetricsHandler.CHANNEL)
      .setMethodCallHandler(DeviceMetricsHandler(this))
  }
}

class DeviceMetricsHandler(private val activity: Activity) : MethodChannel.MethodCallHandler {
  companion object { const val CHANNEL = "fyp_bench/device_metrics" }
  private val ctx = activity.applicationContext
  private val battery = ctx.getSystemService(BatteryManager::class.java)
  private val power = ctx.getSystemService(PowerManager::class.java)
  private val am = ctx.getSystemService(ActivityManager::class.java)
  private var headroomAtNs = 0L; private var headroom: Float? = null

  override fun onMethodCall(call: MethodCall, result: MethodChannel.Result) = when (call.method) {
    "snapshot" -> result.success(snapshot())
    "deviceInfo" -> result.success(deviceInfo())
    "setKeepAwake" -> {
      val on = call.argument<Boolean>("enabled") == true
      if (on) activity.window.addFlags(WindowManager.LayoutParams.FLAG_KEEP_SCREEN_ON)
      else activity.window.clearFlags(WindowManager.LayoutParams.FLAG_KEEP_SCREEN_ON)
      result.success(null)
    }
    "resetPeakRss" -> result.success(runCatching { File("/proc/self/clear_refs").writeText("5") }.isSuccess)
    else -> result.notImplemented()
  }

  private fun Int.orNull() = takeIf { it != Int.MIN_VALUE }
  private fun Long.orNull() = takeIf { it != Long.MIN_VALUE }

  private fun snapshot(): Map<String, Any?> {
    val now = SystemClock.elapsedRealtimeNanos()
    // null receiver + system-only sticky broadcast: no RECEIVER_* flag needed on API 34
    val b = ctx.registerReceiver(null, IntentFilter(Intent.ACTION_BATTERY_CHANGED))
    val level = b?.getIntExtra(BatteryManager.EXTRA_LEVEL, -1) ?: -1
    val scale = b?.getIntExtra(BatteryManager.EXTRA_SCALE, -1) ?: -1
    val plugged = (b?.getIntExtra(BatteryManager.EXTRA_PLUGGED, 0) ?: 0) != 0
    val mem = ActivityManager.MemoryInfo().also { am.getMemoryInfo(it) }
    val proc = procStatusKb()
    return mapOf(
      "platform" to "android", "tNs" to now,
      "currentNowRaw" to battery.getIntProperty(BatteryManager.BATTERY_PROPERTY_CURRENT_NOW).orNull(),
      "chargeCounterUah" to battery.getIntProperty(BatteryManager.BATTERY_PROPERTY_CHARGE_COUNTER).orNull(),
      "energyCounterNwh" to battery.getLongProperty(BatteryManager.BATTERY_PROPERTY_ENERGY_COUNTER).orNull(),
      "voltageRaw" to b?.getIntExtra(BatteryManager.EXTRA_VOLTAGE, -1)?.takeIf { it > 0 },
      "batteryTempDeciC" to b?.getIntExtra(BatteryManager.EXTRA_TEMPERATURE, Int.MIN_VALUE)?.orNull(),
      "batteryLevelPct" to if (level >= 0 && scale > 0) level * 100.0 / scale else null,
      "batteryState" to statusName(b?.getIntExtra(BatteryManager.EXTRA_STATUS, -1) ?: -1),
      "plugged" to plugged,
      "thermalStatus" to if (Build.VERSION.SDK_INT >= 29) power.currentThermalStatus else null,
      "thermalHeadroom" to headroom(now),
      "powerSave" to power.isPowerSaveMode,
      "vmRssKb" to proc["VmRSS"], "vmHwmKb" to proc["VmHWM"], "rssAnonKb" to proc["RssAnon"],
      "rssFileKb" to proc["RssFile"], "rssShmemKb" to proc["RssShmem"], "vmSwapKb" to proc["VmSwap"],
      "nativeHeapBytes" to Debug.getNativeHeapAllocatedSize(),
      "sysAvailMemBytes" to mem.availMem,
    )
  }

  // Docs: "no benefit to calling more than about once per second … may return NaN". Cache at 1 Hz.
  private fun headroom(now: Long): Double? {
    if (Build.VERSION.SDK_INT < 30) return null
    if (now - headroomAtNs >= 1_000_000_000L) {
      headroomAtNs = now
      headroom = power.getThermalHeadroom(0).takeUnless { it.isNaN() }
    }
    return headroom?.toDouble()
  }

  private fun procStatusKb(): Map<String, Long> {
    val wanted = setOf("VmRSS", "VmHWM", "RssAnon", "RssFile", "RssShmem", "VmSwap")
    val out = HashMap<String, Long>(8)
    File("/proc/self/status").forEachLine { line ->
      val i = line.indexOf(':'); if (i <= 0) return@forEachLine
      val k = line.substring(0, i)
      if (k in wanted) line.substring(i + 1).trim().substringBefore(' ').toLongOrNull()?.let { out[k] = it }
    }
    return out
  }

  private fun statusName(s: Int) = when (s) {
    BatteryManager.BATTERY_STATUS_CHARGING -> "charging"; BatteryManager.BATTERY_STATUS_DISCHARGING -> "discharging"
    BatteryManager.BATTERY_STATUS_FULL -> "full"; BatteryManager.BATTERY_STATUS_NOT_CHARGING -> "not_charging"
    else -> "unknown" }

  private fun deviceInfo(): Map<String, Any?> = mapOf(
    "platform" to "android", "manufacturer" to Build.MANUFACTURER, "model" to Build.MODEL,
    "socModel" to if (Build.VERSION.SDK_INT >= 31) Build.SOC_MODEL else Build.HARDWARE,
    "osVersion" to Build.VERSION.RELEASE, "sdkInt" to Build.VERSION.SDK_INT,
    "cpuCores" to Runtime.getRuntime().availableProcessors(),
    "totalRamBytes" to ActivityManager.MemoryInfo().also { am.getMemoryInfo(it) }.totalMem,
    "sustainedPerfSupported" to power.isSustainedPerformanceModeSupported,
    "brightness" to runCatching { Settings.System.getInt(ctx.contentResolver, Settings.System.SCREEN_BRIGHTNESS) }.getOrNull(),
  )
}
```
The handler runs on the platform main thread. Each call costs well under 1 ms, which is fine at 2 Hz.

**Facts and conventions.** The developer.android.com quotes below were checked against the live page.
- **CURRENT_NOW**: "Instantaneous battery current in microamperes". By AOSP convention a positive value means current flowing into the battery, so discharge is negative.
  - Vendors differ in practice. Some report mA. Some report discharge as positive. Many fuel gauges, especially budget ones, refresh only every ~1–10 s or return a moving average.
  - Unisoc T606 / OUKITEL C51: I could not verify the units or sign. **Calibrate on the device; do not assume.**
  - Calibration at run start (device unplugged, screen on, idle, 10 samples): `unit = |median| >= 10_000 ? µA : mA`, because even an idle phone with the screen on draws ≥ ~80 mA. `dischargeSign = sign(median)`. Write both into the run header.
  - Cross-check once with `adb shell cat /sys/class/power_supply/battery/current_now` and `adb shell dumpsys battery`, then plug in and confirm the sign flips.
  - Record `currentDistinct`, the number of distinct raw values per window, to expose a stale gauge.
- **getIntProperty / getLongProperty**: an unsupported property returns `Integer.MIN_VALUE` (targetSdk ≥ 28) or `Long.MIN_VALUE`. CHARGE_COUNTER is in µAh and ENERGY_COUNTER in nWh. ENERGY_COUNTER is often unsupported on budget devices. CHARGE_COUNTER is often coarse but works as a run-level check: ΔQ × mean V.
- **EXTRA_VOLTAGE** is normally mV, but normalise it in Dart: `>100000` means µV, `<100` means V. **The sticky intent only refreshes when healthd broadcasts**, every ~60 s or on change. Voltage therefore lags; it moves slowly (3.7–4.4 V), giving an estimated 2–5% energy error. Document this as a limitation.
- **EXTRA_TEMPERATURE** is in tenths of °C. On Unisoc it is the always-available fallback for thermal. `getCurrentThermalStatus` (API 29) may sit at 0, and `getThermalHeadroom` (API 30) may return NaN, if the vendor's thermal HAL is minimal. App-side reads of `/sys/class/thermal/*` are generally SELinux-blocked; adb can read them.
- **Memory**: read `/proc/self/status`. It is cheap and has no rate limit, and you can do it either in Kotlin (as above, which keeps the contract to one map) or in Dart with `File('/proc/self/status')`; the cost is the same.
  - Avoid `Debug.getMemoryInfo()` / `Debug.getPss()` at 2 Hz. They walk smaps, which is slow when large mmaps exist.
  - Avoid `ActivityManager.getProcessMemoryInfo()`: since API 29 it is rate-limited and returns cached data.
  - `Debug.getNativeHeapAllocatedSize()` is cheap, and the llama.cpp CPU KV cache and buffers are malloc'd, so it is worth logging.
  - `dart:io ProcessInfo.currentRss/maxRss` works on both platforms but is RSS only. On iOS it is not phys_footprint.
  - **The mmap caveat (important for the method chapter).** With llama.cpp `use_mmap=true`, the GGUF weights are clean file-backed pages:
    - On Android they count in VmRSS, inside `RssFile`.
    - On iOS they do **not** count in `phys_footprint`.
    - So log RssAnon and RssFile separately. Compare Android RssAnon with iOS footprint, or run both with `use_mmap=false` (see open questions).
- **Keep-alive**:
  - FLAG_KEEP_SCREEN_ON on a foreground, visible activity is enough. With the screen on there is no Doze, and app-standby does not apply to a foreground app.
  - **No foreground service.** An Android 14 FGS needs a typed `foregroundServiceType` and has no benefit while the activity is visible.
  - **No battery-optimisation exemption is needed.** If the OEM kills the app anyway, use `adb shell dumpsys deviceidle whitelist +<appId>`, with zero code and no `REQUEST_IGNORE_BATTERY_OPTIMIZATIONS`.
  - Do not enable sustained-performance mode (it changes what is being measured). Log only whether it is supported.
- **Manifest**: add `<uses-permission android:name="android.permission.INTERNET"/>` to **main** `AndroidManifest.xml`; the template has it only in debug and profile, and benchmarks should run in release. No cleartext config is needed for `dart:io` HTTP: Flutter added an insecure-socket policy in 2.0 and reverted it in 2.2.

### 3. iOS (Swift). Put the code in `ios/Runner/AppDelegate.swift`
Keep it in `AppDelegate.swift` so `project.pbxproj` does not need hand-editing. A separate `DeviceMetricsPlugin.swift` is fine only if it is added to the Runner target through Xcode.
```swift
import Flutter
import UIKit
import os

@main
@objc class AppDelegate: FlutterAppDelegate, FlutterImplicitEngineDelegate {
  // didFinishLaunching unchanged
  func didInitializeImplicitFlutterEngine(_ engineBridge: FlutterImplicitEngineBridge) {
    GeneratedPluginRegistrant.register(with: engineBridge.pluginRegistry)
    if let r = engineBridge.pluginRegistry.registrar(forPlugin: "DeviceMetricsPlugin") {
      DeviceMetricsPlugin.register(with: r)
    }
  }
}

final class DeviceMetricsPlugin: NSObject, FlutterPlugin {
  static func register(with registrar: FlutterPluginRegistrar) {
    let channel = FlutterMethodChannel(name: "fyp_bench/device_metrics", binaryMessenger: registrar.messenger())
    registrar.addMethodCallDelegate(DeviceMetricsPlugin(), channel: channel)
    UIDevice.current.isBatteryMonitoringEnabled = true   // else batteryLevel == -1
  }

  func handle(_ call: FlutterMethodCall, result: @escaping FlutterResult) {
    switch call.method {
    case "snapshot": result(snapshot())
    case "deviceInfo": result(deviceInfo())
    case "setKeepAwake":
      UIApplication.shared.isIdleTimerDisabled = ((call.arguments as? [String: Any])?["enabled"] as? Bool) ?? false
      result(nil)
    default: result(FlutterMethodNotImplemented)
    }
  }

  private func snapshot() -> [String: Any?] {
    let d = UIDevice.current
    let vm = vmInfo()
    let state: String
    switch d.batteryState { case .unplugged: state = "unplugged"; case .charging: state = "charging"
                            case .full: state = "full"; default: state = "unknown" }
    return [
      "platform": "ios", "tNs": Int(clamping: DispatchTime.now().uptimeNanoseconds),
      "thermalStatus": ProcessInfo.processInfo.thermalState.rawValue,      // 0 nominal…3 critical
      "batteryLevelPct": d.batteryLevel < 0 ? nil : Double(d.batteryLevel) * 100,
      "batteryState": state, "plugged": d.batteryState == .charging || d.batteryState == .full,
      "powerSave": ProcessInfo.processInfo.isLowPowerModeEnabled,
      "physFootprintBytes": vm.map { Int(clamping: $0.phys_footprint) },
      "physFootprintPeakBytes": vm.map { Int(clamping: $0.ledger_phys_footprint_peak) },
      "residentBytes": vm.map { Int(clamping: $0.resident_size) },
      "availableMemBytes": Int(clamping: os_proc_available_memory()),   // headroom to the jetsam limit
    ]
  }

  private func vmInfo() -> task_vm_info_data_t? {
    var info = task_vm_info_data_t()
    var count = mach_msg_type_number_t(MemoryLayout<task_vm_info_data_t>.size / MemoryLayout<integer_t>.size)
    let kr = withUnsafeMutablePointer(to: &info) {
      $0.withMemoryRebound(to: integer_t.self, capacity: Int(count)) {
        task_info(mach_task_self_, task_flavor_t(TASK_VM_INFO), $0, &count)
      }
    }
    return kr == KERN_SUCCESS ? info : nil
  }

  private func deviceInfo() -> [String: Any?] {
    var u = utsname(); uname(&u)
    let machine = withUnsafeBytes(of: &u.machine) { String(decoding: $0.prefix { $0 != 0 }, as: UTF8.self) } // "iPhone17,1"
    return ["platform": "ios", "model": machine, "osVersion": UIDevice.current.systemVersion,
            "cpuCores": ProcessInfo.processInfo.activeProcessorCount,
            "totalRamBytes": Int(clamping: ProcessInfo.processInfo.physicalMemory),
            "brightness": Double(UIScreen.main.brightness)]
  }
}
```
**Notes:**
- `phys_footprint` is the number Xcode's memory gauge and jetsam use.
- `ledger_phys_footprint_peak` is the process-lifetime peak and cannot be reset. Per-item peaks therefore come from samples.
- If a large model hits jetsam, consider the `com.apple.developer.kernel.increased-memory-limit` entitlement, which needs a paid team.
- `batteryLevel` granularity has historically been 5% steps. Log the raw float and don't assume.
- **iOS has no public current or voltage API.** On iPhone, energy is either per-run Δlevel × nominal capacity (flag it as a coarse estimate) or an external cross-check with Instruments **Power Profiler** (`xcrun xctrace list templates` shows it with the local Xcode 26.6).
- Low Power Mode throttles CPU and GPU, so refuse to start a run if `powerSave == true` (same rule on Android).
- `isIdleTimerDisabled` must be set on the main thread, which channel handlers already run on.
- No background modes are needed. **Metal cannot submit GPU work from the background**, so the run must pause on `AppLifecycleState.paused` (see the Dart rules).
- Info.plist additions:
  - `UIFileSharingEnabled` = true and `LSSupportsOpeningDocumentsInPlace` = true. Documents then show up in Finder → iPhone → Files and in the Files app.
  - `NSLocalNetworkUsageDescription`: iOS Local Network privacy applies to every socket, including `dart:io`.
  - `NSAppTransportSecurity` → `NSAllowsLocalNetworking` = true. Apple's docs say this covers unqualified domains, `.local` and IP literals, and that iOS 17+ blocks IP literals by default. `dart:io` does not consult ATS, but declare it anyway as a statement of intent.

### 4. Dart side (Riverpod Notifier, hand-written models, no codegen)
Suggested files:
- `lib/core/services/service_device_metrics.dart`
- `lib/core/services/service_metrics_sampler.dart`
- `lib/core/services/service_results_transfer.dart`
- `lib/features/bench/models/model_metrics_snapshot.dart`, `model_metrics_window.dart`, `model_current_calibration.dart`
```dart
/// Wraps the one channel. Injected so tests hand in a mocked messenger.
class ServiceDeviceMetrics {
  const ServiceDeviceMetrics(this.channel);
  final MethodChannel channel;
  Future<ModelMetricsSnapshot> snapshot() async => ModelMetricsSnapshot.fromMap(
      (await channel.invokeMapMethod<String, Object?>('snapshot'))!);
  Future<Map<String, Object?>> deviceInfo() async =>
      (await channel.invokeMapMethod<String, Object?>('deviceInfo'))!;
  Future<void> setKeepAwake({required bool enabled}) =>
      channel.invokeMethod<void>('setKeepAwake', <String, Object?>{'enabled': enabled});
  Future<bool> resetPeakRss() async =>
      Platform.isAndroid && (await channel.invokeMethod<bool>('resetPeakRss') ?? false);
}

final Provider<ServiceDeviceMetrics> providerServiceDeviceMetrics = Provider<ServiceDeviceMetrics>(
    (Ref ref) => const ServiceDeviceMetrics(MethodChannel('fyp_bench/device_metrics')));

/// Decided once per run from 10 unplugged idle samples; written to the run header.
class ModelCurrentCalibration {
  const ModelCurrentCalibration({required this.microampsPerUnit, required this.dischargeSign});
  final int microampsPerUnit; // 1 (µA, AOSP) or 1000 (vendor mA)
  final int dischargeSign;    // -1 (AOSP) or +1 (vendor-inverted)
  factory ModelCurrentCalibration.fromIdle(List<int> raws) {
    final s = [...raws]..sort(); final m = s[s.length ~/ 2];
    return ModelCurrentCalibration(microampsPerUnit: m.abs() >= 10000 ? 1 : 1000, dischargeSign: m < 0 ? -1 : 1);
  }
  double? dischargeAmps(int? raw) => raw == null ? null : raw * dischargeSign * microampsPerUnit / 1e6;
}
double? voltsFromRaw(int? raw) => raw == null ? null : raw > 100000 ? raw / 1e6 : raw > 100 ? raw / 1e3 : raw.toDouble();

/// Pure accumulator, unit-testable without a channel.
class AccumulatorWindow {
  AccumulatorWindow(this.calibration);
  final ModelCurrentCalibration? calibration; // null on iOS
  ModelMetricsSnapshot? first, prev; double energyJ = 0, coveredS = 0;
  int peakMem = 0, samples = 0, thermalMax = 0; final Set<int> currents = <int>{}; bool pluggedAny = false;
  void add(ModelMetricsSnapshot s) {
    if (prev != null && s.tNs <= prev!.tNs) return;          // monotonic only (tick vs mark race)
    first ??= s; samples++;
    peakMem = max(peakMem, s.primaryMemBytes ?? 0);          // Android vmRss*1024 / iOS physFootprint
    thermalMax = max(thermalMax, s.thermalStatus ?? 0); pluggedAny |= s.plugged ?? false;
    if (s.currentNowRaw != null) currents.add(s.currentNowRaw!);
    final p = _watts(s), pp = prev == null ? null : _watts(prev!);
    if (p != null && pp != null) { final dt = (s.tNs - prev!.tNs) / 1e9; energyJ += (p + pp) / 2 * dt; coveredS += dt; }
    prev = s;
  }
  double? _watts(ModelMetricsSnapshot s) {
    final a = calibration?.dischargeAmps(s.currentNowRaw); final v = voltsFromRaw(s.voltageRaw);
    return a == null || v == null ? null : a * v;
  }
  ModelMetricsWindow result() => ModelMetricsWindow(/* durationS, samples, peakMemBytes, peakRssAnonKb, vmHwmEndKb,
      energyJ (null on iOS), energyCoverage = coveredS/durationS, meanPowerW, thermalStart/End/Max,
      headroomStart/End/Max, batteryTempStart/End, batteryLevelStart/End, chargeCounterStart/End,
      currentDistinct, pluggedAny, powerSaveAny */);
}

/// 500 ms sampler. Timer.periodic does not await, so ticks are skipped (and counted) while a call is in flight.
class ServiceMetricsSampler {
  ServiceMetricsSampler(this._service, {this.interval = const Duration(milliseconds: 500)});
  final ServiceDeviceMetrics _service; final Duration interval;
  Timer? _timer; bool _inFlight = false; int skippedTicks = 0;
  AccumulatorWindow? _window; ModelCurrentCalibration? calibration;
  void Function(ModelMetricsSnapshot)? onSample;             // -> samples.jsonl writer + live UI
  void start() => _timer ??= Timer.periodic(interval, (_) => _tick());
  Future<void> _tick() async {
    if (_inFlight) { skippedTicks++; return; }
    _inFlight = true;
    try { _take(await _service.snapshot()); } on PlatformException { skippedTicks++; } finally { _inFlight = false; }
  }
  void _take(ModelMetricsSnapshot s) { _window?.add(s); onSample?.call(s); }
  Future<void> openWindow() async { await _service.resetPeakRss(); _window = AccumulatorWindow(calibration); _take(await _service.snapshot()); }
  Future<ModelMetricsWindow> closeWindow() async { _take(await _service.snapshot()); final w = _window!; _window = null; return w.result(); }
  void dispose() { _timer?.cancel(); _timer = null; }
}

final Provider<ServiceMetricsSampler> providerServiceMetricsSampler = Provider<ServiceMetricsSampler>((Ref ref) {
  final sampler = ServiceMetricsSampler(ref.watch(providerServiceDeviceMetrics));
  ref.onDispose(sampler.dispose);
  return sampler;
});
```
The run notifier `NotifierBenchRun extends Notifier<StateBenchRun>` does the following:
1. Preflight: refuse the run if `plugged` or `powerSave` is set, and warn if `thermalStatus > 0`.
2. Calibrate from 10 idle samples, and log a 60 s idle baseline power.
3. Call `setKeepAwake(true)` and `start()`.
4. For each item: `openWindow` → generate → `closeWindow` → append one results line and **flush** it.
5. At the end: `setKeepAwake(false)` and `dispose()`.

It listens via `AppLifecycleListener`. On `paused` it stops between items (and marks the in-flight item `aborted`); on resume it continues from the last completed `item_id`.

### 5. Getting results to the Mac
Write results to a writable directory:
- Android: `getExternalStorageDirectory()`, which is `/storage/emulated/0/Android/data/<appId>/files/results/`. It needs no permission, and adb can pull from it for any build type.
- iOS: `getApplicationDocumentsDirectory()/results/`.

Files: `<runId>.jsonl` holds results (a header line, then one line per item). `<runId>.samples.jsonl` holds every raw snapshot tagged with `item_id`, about 5 MB for 3 h at 2 Hz, so Python can redo the integration.

**(1) Share sheet.**
```dart
final r = await SharePlus.instance.share(ShareParams(files: [XFile(path, mimeType: 'application/x-ndjson')], subject: 'FYP Bench $runId'));
// r.status: ShareResultStatus.success | dismissed | unavailable
```
- iPhone → AirDrop to the Mac is the best route.
- Android has no AirDrop, so use Drive or mail. Fall back to `text/plain` if Android lists too few share targets.
- `sharePositionOrigin` is needed only on iPad.

**(2) LAN HTTP POST with `dart:io`.** You must set `contentLength`, because Python's BaseHTTPRequestHandler does not handle chunked uploads.
```dart
final client = HttpClient()..connectionTimeout = const Duration(seconds: 5);
try {
  final req = await client.postUrl(endpoint);             // from --dart-define=RECEIVER_URL, editable in UI
  final len = await file.length();
  req.headers..contentType = ContentType('application', 'x-ndjson', charset: 'utf-8')
             ..set('X-Token', token)..set('X-File-Name', file.uri.pathSegments.last);
  req.contentLength = len;
  await req.addStream(file.openRead());
  final res = await req.close().timeout(const Duration(seconds: 60));
  final receipt = jsonDecode(await res.transform(utf8.decoder).join()) as Map<String, Object?>;
  if (res.statusCode != HttpStatus.created || receipt['bytes'] != len || receipt['lines'] != localLineCount) throw ...;
} finally { client.close(force: true); }
```
Mac receiver `tools/receiver.py`, standard library only:
- Uses `ThreadingHTTPServer` with `POST /upload`.
- Checks `X-Token` and validates `X-File-Name` against `^[A-Za-z0-9._-]{1,128}\.jsonl$`.
- Requires `Content-Length` and caps the body at 1 GiB.
- Runs `json.loads` on every line and returns 422 if any fails.
- Writes to a temp file then `os.replace` into `results/`, never overwriting an existing file (suffix instead).
- Replies 201 `{"bytes":…, "lines":…}`.

To run it: `python3 -I tools/receiver.py --port 8765 --token …` on the Mac. Get the Mac's IP with `ipconfig getifaddr en0` and allow the macOS firewall prompt. University Wi‑Fi often isolates clients from each other; if so, join the Mac to the phone's hotspot.

**(3) Pull with cables.**
- Android:
  - `adb pull /sdcard/Android/data/<appId>/files/results/ ./runs/android/`
  - If the file sits in internal `app_flutter`, only a debuggable build works: `adb exec-out run-as <appId> cat app_flutter/results/<f> > <f>`.
- iOS (I checked these flags against the local `devicectl` help):
```
xcrun devicectl list devices
xcrun devicectl device info files --device <UDID> --domain-type appDataContainer --domain-identifier <bundleId> --subdirectory Documents/results
xcrun devicectl device copy from --device <UDID> --domain-type appDataContainer --domain-identifier <bundleId> --source Documents/results/<runId>.jsonl --destination ./runs/ios/<runId>.jsonl
```
This needs a development-signed install. Finder file sharing (the Info.plist keys above) also works with no CLI.

### 6. Tests (house style: mocktail, AAA, fresh `setUp`)
- `ServiceDeviceMetrics`: use `TestDefaultBinaryMessengerBinding.instance.defaultBinaryMessenger.setMockMethodCallHandler`.
- `AccumulatorWindow` (pure unit tests): trapezoid energy with known samples, rejection of non-monotonic `tNs`, peak memory, `null` power giving `energyJ` null on iOS, calibration of µA vs mA and of sign.
- `voltsFromRaw` units.

Sources:
- [Flutter breaking changes: Network Policy, introduced 2.0, reverted 2.2](https://docs.flutter.dev/release/breaking-changes)
- [engine PR #20733](https://github.com/flutter-team-archive/engine/pull/20733)
- [Apple NSAllowsLocalNetworking](https://developer.apple.com/documentation/bundleresources/information-property-list/nsapptransportsecurity/nsallowslocalnetworking)
- [Android BatteryManager](https://developer.android.com/reference/android/os/BatteryManager)
- [Android PowerManager.getThermalHeadroom](https://developer.android.com/reference/android/os/PowerManager#getThermalHeadroom(int))
- [pub.dev share_plus](https://pub.dev/packages/share_plus)
- [pub.dev wakelock_plus](https://pub.dev/packages/wakelock_plus)

## Key rules
- One MethodChannel 'fyp_bench/device_metrics' with methods snapshot, deviceInfo, setKeepAwake{enabled} and resetPeakRss (Android only, optional). snapshot returns one flat map of raw values; NaN and Int/Long.MIN_VALUE become null natively because jsonEncode throws on NaN.
- Native code sends raw values; Dart normalises units, and the raw values are also written to <runId>.samples.jsonl so Python can redo the integration.
- Android current: CURRENT_NOW is documented as microamperes with discharge negative, but calibrate per run from 10 unplugged idle samples (unit = |median| >= 10000 ? uA : mA; sign = sign(median)) and write both into the run header. Verify once with adb (cat /sys/class/power_supply/battery/current_now, then plug in and watch the sign flip).
- Android voltage comes from the ACTION_BATTERY_CHANGED sticky intent (registerReceiver(null, filter) needs no RECEIVER_* flag). It is usually mV but refreshes only every ~60 s or on change; normalise units in Dart and document the staleness. Temperature is in tenths of a degree C.
- getThermalHeadroom(0) is API 30+: cache it at 1 Hz because faster calls may return NaN. getCurrentThermalStatus is API 29+; on Unisoc both may be degenerate, so battery temperature is the always-available fallback.
- Memory on Android: parse /proc/self/status (VmRSS, VmHWM, RssAnon, RssFile, RssShmem, VmSwap) plus Debug.getNativeHeapAllocatedSize(). Never call Debug.getMemoryInfo/getPss or ActivityManager.getProcessMemoryInfo at 2 Hz (slow, or rate-limited since API 29).
- Memory on iOS: phys_footprint and ledger_phys_footprint_peak via task_info(TASK_VM_INFO), plus os_proc_available_memory(). With llama.cpp use_mmap the weights count in Android RSS (RssFile) but not in iOS phys_footprint, so log RssAnon separately.
- Keep-alive: FLAG_KEEP_SCREEN_ON on Android and isIdleTimerDisabled on iOS, through setKeepAwake (wakelock_plus 1.8.1 does exactly this, verified in its source). No foreground service, no battery-optimisation exemption, no background modes. Pause between items on AppLifecycleState.paused, because iOS Metal cannot submit GPU work from the background.
- Refuse to start a run if the phone is plugged in or in power-save / Low Power Mode, and warn if thermalStatus > 0 at start. Record a 60 s idle baseline and the screen brightness in the run header.
- Inference must run off the UI isolate; otherwise the 500 ms Timer.periodic sampler is starved. The sampler skips a tick (and counts it) while a call is in flight, and openWindow/closeWindow take a synchronous boundary sample. The accumulator integrates trapezoidally on native tNs and ignores non-monotonic samples.
- Per-item energy is noisy for items under ~2 s because the fuel gauge refreshes slowly; report per-item energy with a coverage figure, but analyse J/token per task set or per run.
- Append each results line and flush it immediately; resume from the last completed item_id after a kill.
- Dependencies: flutter_riverpod ^3.4.3, path_provider ^2.1.6, share_plus ^13.3.1 (re-exports XFile). Upload with dart:io HttpClient. No http, battery_plus, device_info_plus, thermal, crypto or disable_battery_optimization.
- The Android main AndroidManifest.xml must declare INTERNET (the template has it only in debug and profile). iOS Info.plist needs NSLocalNetworkUsageDescription, NSAllowsLocalNetworking, UIFileSharingEnabled and LSSupportsOpeningDocumentsInPlace.
- HTTP upload must set request.contentLength (the Python BaseHTTPRequestHandler cannot read chunked bodies). The receiver is stdlib-only: token header, filename regex, JSON check on every line, atomic os.replace, and a reply of 201 {bytes, lines} that the app checks against its own counts.
- Android results go to getExternalStorageDirectory()/results, so adb pull works for any build type. iOS results go to Documents/results and are pulled with 'xcrun devicectl device copy from --domain-type appDataContainer --domain-identifier <bundleId> --source Documents/results/<f>'.
- iOS registration under the Flutter 3.44 implicit-engine template: inside didInitializeImplicitFlutterEngine, call engineBridge.pluginRegistry.registrar(forPlugin:) and then DeviceMetricsPlugin.register(with:). Keep the plugin class in AppDelegate.swift unless it is added to the Runner target through Xcode.
- House naming: ServiceDeviceMetrics, ServiceMetricsSampler, ModelMetricsSnapshot/ModelMetricsWindow/ModelCurrentCalibration, NotifierBenchRun/StateBenchRun, typed top-level providerX, ref.onDispose(dispose). Hand-written fromMap/toJson, no codegen.

## Open questions
- Use llama.cpp use_mmap=false on both platforms so the weights count as anonymous memory everywhere and peak memory compares across platforms? The alternative is to keep mmap and compare Android RssAnon against iOS phys_footprint.
- OUKITEL C51 / Unisoc T606: CURRENT_NOW units and sign, how often it refreshes, and whether getThermalHeadroom returns NaN all need checking on the device itself; I could not verify them remotely.
- Does /proc/self/clear_refs (writing 5 to reset VmHWM per item) succeed under Android 14 SELinux for an untrusted app? resetPeakRss is written to report false if not.
- iOS energy: accept per-run battery-level delta as a coarse estimate, or add an Instruments Power Profiler (Xcode 26.6) cross-check session as the method-chapter reference?
- Which llama.cpp Flutter binding will be used? It decides whether inference runs on a background isolate or a native thread; it must not block the UI isolate that runs the sampler.
- How will the receiver URL be supplied: a --dart-define default plus an editable text field (not persisted), or should shared_preferences be added to persist it?
- Is per-item energy needed in the report, or only J/token per task set? This decides whether 500 ms sampling is enough or a longer idle-subtracted window per item set is preferable.
