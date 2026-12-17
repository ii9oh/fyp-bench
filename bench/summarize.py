"""Summarise one or more results files: accuracy (Wilson 95% CI) and speed per benchmark.

Rows are grouped by (source, platform, device, model, method, variant, benchmark), so app
and tethered runner.py runs, different phones and gguf vs gguf-imatrix files stay apart.
`source` is "app" for rows written by ingest_app and "runner" otherwise.
Energy leaves out rows measured on USB power or in test mode (usb_powered true, or
"charging_override" in notes); the energy_n column counts the rows it averages.

Usage: python -m bench.summarize results/raw/*.jsonl
"""
import argparse
import json
import math
from collections import defaultdict
from statistics import mean, median

CHARGING_NOTE = "charging_override"


def wilson(k, n, z=1.96):
    if n == 0:
        return (0.0, 0.0)
    p = k / n
    denom = 1 + z * z / n
    centre = (p + z * z / (2 * n)) / denom
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / denom
    return centre - half, centre + half


def energy_valid(row):
    """False for rows whose energy reading is meaningless (charging or test mode)."""
    return row.get("usb_powered") is not True and CHARGING_NOTE not in str(row.get("notes") or "")


def group_key(row):
    bench = row["benchmark"] + (f"-{row['language']}" if row["benchmark"] == "mgsm" else "")
    return (row.get("source", "runner"), row["platform"], row["device"], row["model"],
            row["method"], row["variant"], bench)


def load_groups(paths):
    groups = defaultdict(list)
    for path in paths:
        # Text-mode iteration splits on newlines only (not U+2028 etc.), like the writers.
        with open(path, encoding="utf-8") as f:
            for line in f:
                if line.strip():
                    r = json.loads(line)
                    groups[group_key(r)].append(r)
    return groups


def summary(rows):
    n, k = len(rows), sum(r["correct"] for r in rows)
    lo, hi = wilson(k, n)
    ttft = median(r["ttft_ms"] for r in rows if r.get("ttft_ms") is not None) if any(r.get("ttft_ms") for r in rows) else float("nan")
    dec = median(r["decode_tps"] for r in rows if r.get("decode_tps")) if any(r.get("decode_tps") for r in rows) else float("nan")
    wall = mean(r["wall_s"] for r in rows)
    energies = [r["energy_j"] for r in rows if r.get("energy_j") is not None and energy_valid(r)]
    return {"n": n, "k": k, "lo": lo, "hi": hi, "ttft": ttft, "dec": dec, "wall": wall,
            "energy": mean(energies) if energies else None, "energy_n": len(energies)}


def main(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument("files", nargs="+")
    args = p.parse_args(argv)

    groups = load_groups(args.files)
    header = (f"{'source':6s} {'platform':8s} {'device':18s} {'model':26s} {'method':12s} {'variant':10s} "
              f"{'benchmark':14s} {'n':>4s} {'acc':>6s} {'95% CI':>15s} {'ttft_ms':>8s} {'dec_tps':>8s} "
              f"{'wall_s':>7s} {'energy_j':>8s} {'energy_n':>8s}")
    print(header)
    print("-" * len(header))
    for key in sorted(groups):
        s = summary(groups[key])
        energy = f"{s['energy']:8.1f}" if s["energy"] is not None else f"{'-':>8s}"
        source, platform, device, model, method, variant, bench = key
        print(f"{source:6s} {platform:8s} {device:18s} {model:26s} {method:12s} {variant:10s} {bench:14s} "
              f"{s['n']:4d} {s['k'] / s['n']:6.1%} [{s['lo']:5.1%}, {s['hi']:5.1%}] {s['ttft']:8.0f} "
              f"{s['dec']:8.1f} {s['wall']:7.1f} {energy} {s['energy_n']:8d}")


if __name__ == "__main__":
    main()
