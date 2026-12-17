"""Background sampler for the iPhone FYPBench app (GET /metrics on port 8081).

iOS exposes no per-process power reading, so energy is not measured here; battery level
(1% steps) is logged per item and energy is estimated over long batches instead.
"""
import threading
import time

import requests


class IOSMonitor:
    def __init__(self, metrics_url, interval=0.5):
        self.url = metrics_url.rstrip("/")
        self.interval = interval
        self.samples = []
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._loop, daemon=True)

    def _loop(self):
        while not self._stop.is_set():
            try:
                self.samples.append(requests.get(f"{self.url}/metrics", timeout=5).json() | {"t": time.time()})
            except Exception:
                pass
            self._stop.wait(self.interval)

    def start(self):
        self._thread.start()
        return self

    def stop(self):
        self._stop.set()
        self._thread.join(timeout=5)

    def reset_peak(self):
        """Call before each item so peak_footprint_mb is per item, not per run."""
        try:
            requests.post(f"{self.url}/reset-peak", timeout=5)
        except Exception:
            pass

    def window(self, t0, t1):
        win = [s for s in self.samples if t0 <= s["t"] <= t1]
        try:
            # One extra poll after the item so short items still get a reading.
            last = requests.get(f"{self.url}/metrics", timeout=5).json()
            win.append(last)
        except Exception:
            pass
        if not win:
            return {}
        return {
            "peak_rss_mb": round(max(s["peak_footprint_mb"] for s in win), 1),
            "thermal_start": win[0]["thermal_state"],
            "thermal_end": win[-1]["thermal_state"],
            "battery_pct_start": round(win[0]["battery_level"] * 100),
            "battery_pct_end": round(win[-1]["battery_level"] * 100),
            "low_power_mode": win[-1]["low_power_mode"],
            "n_samples": len(win),
        }
