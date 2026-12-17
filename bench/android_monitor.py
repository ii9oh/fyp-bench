"""Background sampler for an Android phone running llama-server.

Uses only sources a non-rooted phone allows (sysfs power_supply is permission-denied on
many devices, e.g. the OUKITEL C51):
  - /proc/<pid>/status          server memory (VmRSS / VmHWM)
  - dumpsys battery             level, voltage (mV), temperature (0.1 °C), charge counter (µAh)
  - dumpsys thermalservice      Android thermal status (0 = none … 6 = shutdown) + SoC temp

Energy is estimated from the drop in the battery charge counter × voltage. The counter
moves in coarse steps, so per-item energy is unreliable for short items — aggregate it
per batch (see summarize). Measure energy with the USB cable unplugged (adb over Wi-Fi);
a connected cable charges the phone.
"""
import re
import subprocess
import threading
import time

_PROBE = (
    "pid=$(pidof {proc}); "
    "grep -E 'VmRSS|VmHWM' /proc/$pid/status 2>/dev/null; "
    "dumpsys battery | grep -E ' level:| voltage:| temperature:|Charge counter:|USB powered:'; "
    "dumpsys thermalservice | grep -E 'Thermal Status:|mName=soc'"
)

_FIELDS = {
    "VmRSS": "rss_kb", "VmHWM": "hwm_kb", "level": "battery_pct", "voltage": "voltage_mv",
    "temperature": "battery_temp_dc", "Charge counter": "charge_uah", "Thermal Status": "thermal_status",
}


def parse_probe(out):
    sample = {}
    for line in out.splitlines():
        line = line.strip()
        if ":" in line and not line.startswith("Temperature{"):
            key, _, value = line.partition(":")
            key = key.strip()
            if key == "USB powered":
                sample["usb_powered"] = value.strip() == "true"
                continue
            match = re.match(r"\s*(-?\d+)", value)
            if key in _FIELDS and match:
                sample[_FIELDS[key]] = int(match.group(1))
        elif line.startswith("Temperature{") and "soc" in line:
            match = re.search(r"mValue=([\d.]+)", line)
            if match:
                sample["soc_temp_c"] = float(match.group(1))
    return sample


class AndroidMonitor:
    def __init__(self, serial=None, process="llama-server", interval=1.0):
        self.adb = ["adb"] + (["-s", serial] if serial else [])
        self.cmd = _PROBE.format(proc=process)
        self.interval = interval
        self.samples = []
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._loop, daemon=True)

    def _probe(self):
        out = subprocess.run(
            self.adb + ["shell", self.cmd], capture_output=True, text=True, timeout=15
        ).stdout
        return parse_probe(out) | {"t": time.time()}

    def _loop(self):
        while not self._stop.is_set():
            try:
                self.samples.append(self._probe())
            except Exception:
                pass
            self._stop.wait(self.interval)

    def start(self):
        self._thread.start()
        return self

    def stop(self):
        self._stop.set()
        self._thread.join(timeout=5)

    def window(self, t0, t1):
        """Aggregate the samples between t0 and t1 (epoch seconds)."""
        win = [s for s in self.samples if t0 <= s["t"] <= t1]
        if not win and self.samples:
            # Short items can fall between polls (a probe takes ~2 s); use the latest sample.
            win = [self.samples[-1]]
        if not win:
            return {}
        first, last = win[0], win[-1]
        mems = [s["hwm_kb"] for s in win if "hwm_kb" in s]
        energy = None
        if "charge_uah" in first and "charge_uah" in last and "voltage_mv" in last:
            drop_uah = first["charge_uah"] - last["charge_uah"]
            energy = round(drop_uah * 1e-6 * 3600 * last["voltage_mv"] * 1e-3, 3)
        return {
            "energy_j": energy,
            "charge_uah_start": first.get("charge_uah"),
            "charge_uah_end": last.get("charge_uah"),
            "peak_rss_mb": round(max(mems) / 1024, 1) if mems else None,
            "thermal_start": first.get("thermal_status"),
            "thermal_end": last.get("thermal_status"),
            "soc_temp_c_start": first.get("soc_temp_c"),
            "soc_temp_c_end": last.get("soc_temp_c"),
            "battery_pct_start": first.get("battery_pct"),
            "battery_pct_end": last.get("battery_pct"),
            "usb_powered": last.get("usb_powered"),
            "n_samples": len(win),
        }
