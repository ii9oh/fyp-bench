"""RQ1 device metrics: latency, memory, energy, thermal (read-only).

Inputs: results/raw/2026*.jsonl (app rows), results/app_inbox/*.meta.json + *.samples.jsonl,
results/quant/acc/mac-* (Mac host speed), llama-bench numbers transcribed from
results/speed/*.md (cited per value below), results/speed/mem-20261202.txt.
Outputs: results/analysis/master_2026-12-08/device.md/.json, fig08..fig11.
"""
import datetime as dt
import glob
import json
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from scripts.analysis.master.common import *  # noqa

BATT_MAH = 5150  # OUKITEL C51 capacity used in 01_PROJECT_STATUS.md energy cross-checks

# llama-bench pp128 / tg64 tok/s on the OUKITEL C51 (-t 8), from results/speed/*.md
LB = {
    "llama-3.2-1b-instruct": {"Q8_0": (34.76, 5.78), "Q4_K_M": (50.42, 8.62), "Q4_K_M-imml": (50.35, 9.02),
                              "Q3_K_M-imml": (21.99, 9.37), "Q2_K-imml": (18.82, 10.33)},  # 20261205-222015-b.md
    "qwen3.5-2b": {"Q8_0": (24.26, 3.50), "Q4_K_M": (27.81, 5.14), "Q4_K_M-imml": (26.60, 4.90),
                   "Q3_K_M-imml": (14.45, 5.39), "Q2_K-imml": (12.98, 5.85),  # 20261205-152925-b.md
                   "IQ4_NL-imml": (30.02, 5.22), "Q4_0-imml": (32.28, 5.22)},  # 20261202-020917-b.md
    "phi-4-mini-instruct": {"Q8_0 (-lm none)": (8.04, 0.74), "Q4_K_M": (13.62, 2.92), "Q4_K_M-imml": (13.67, 2.97),
                            "Q3_K_M-imml": (7.39, 3.10), "Q2_K-imml": (5.38, 3.44)},  # 20261205-153642-b.md, -phi-q8.md
    "gemma-4-e2b-it": {"Q4_K_M": (19.68, 4.05), "Q4_K_M-imml": (20.48, 4.03), "Q3_K_M-imml": (10.41, 4.30),
                       "Q2_K-imml": (8.41, 4.15)},  # 20261206-141210-b.md
    "qwen3.5-4b": {"Q4_K_M": (8.17, 2.33), "Q4_K_M-imml": (10.59, 2.23), "Q3_K_M-imml": (5.61, 2.46),
                   "Q2_K-imml": (5.05, 2.70)},  # 20261206-142305-b.md
}
# Peak RSS (GB, decimal from kB) after one request, results/speed/mem-20261202.txt
MEM = {"Qwen3.5 2B Q4_K_M-imml": {"mmap (default)": 2739744, "--load-mode none": 1912304},
       "Qwen3.5 4B Q4_K_M": {"mmap (default)": 5781288, "--load-mode none": 3598440},
       "Gemma 4 E2B Q4_K_M": {"mmap (default)": 4770852, "--load-mode none": 3842856, "--lazy-mode on": 3061608,
                              "--load-mode none --lazy-mode on": 1961856}}


def ts(s):
    return dt.datetime.fromisoformat(s.replace("Z", "+00:00"))


def load_samples(stem):
    p = os.path.join(INBOX, stem + ".samples.jsonl")
    out = []
    if os.path.exists(p):
        for line in open(p):
            try:
                out.append(json.loads(line))
            except json.JSONDecodeError:
                pass
    return out


runs = []
for p in sorted(glob.glob(os.path.join(RAW, "2026*.jsonl"))):
    stem = os.path.basename(p)[:-6]
    rows = list(read_rows(p).values())
    if len(rows) != 30:
        continue  # the 810-item iPhone run is backgrounded/resumed: timing invalid (01_PROJECT_STATUS)
    r0 = rows[0]
    meta = json.load(open(os.path.join(INBOX, stem + ".meta.json"))) if os.path.exists(os.path.join(INBOX, stem + ".meta.json")) else {}
    S = load_samples(stem)
    long_ = [r for r in rows if (r.get("output_tokens") or 0) >= 32]
    dec = [r["decode_tps"] for r in long_ if r.get("decode_tps")]
    pre = [r["prefill_tps"] for r in rows if r.get("prefill_tps") and (r.get("prompt_tokens") or 0) >= 50]
    third = max(1, len(dec) // 3)
    d = {"run": stem, "platform": r0["platform"], "model": r0["model"], "variant": r0["variant"],
         "sha": r0["quant_file_sha256"], "n": len(rows), "correct": sum(r["correct"] for r in rows),
         "usb": sum(bool(r.get("usb_powered")) for r in rows), "notes": r0.get("notes", ""),
         "s_item": float(np.mean([r["wall_s"] for r in rows])),
         "s_item_maths": float(np.mean([r["wall_s"] for r in rows if r["benchmark"] in ("gsm8k", "mgsm")])),
         "ttft_ms_med": float(np.median([r["ttft_ms"] for r in rows if r.get("ttft_ms")])),
         "decode_med": float(np.median(dec)) if dec else float("nan"),
         "prefill_med": float(np.median(pre)) if pre else float("nan"),
         "decode_first": float(np.mean(dec[:third])) if dec else float("nan"),
         "decode_last": float(np.mean(dec[-third:])) if dec else float("nan"),
         "out_tokens": int(sum(r.get("output_tokens") or 0 for r in rows)),
         "minutes": (ts(meta["finished_at"]) - ts(meta["started_at"])).total_seconds() / 60 if meta.get("finished_at") else float("nan"),
         "resumes": meta.get("resumes"), "load_ms": (meta.get("timings") or {}).get("load_ms")}
    if r0["platform"] == "android":
        d["peak_rss_gb"] = max((r.get("peak_rss_mb") or 0) for r in rows) / 1000
        e = [r.get("energy_j_current_integral") for r in rows]
        d["energy_j"] = float(sum(x for x in e if x)) if all(x is not None for x in e) else None
        d["unplugged"] = d["usb"] == 0 and "unplugged" in d["notes"]
        th = [s.get("thermal_status") for s in S if s.get("thermal_status") is not None]
        tc = [s["temp_dc"] / 10 for s in S if s.get("temp_dc") is not None]
        cap = [s["capacity_pct"] for s in S if s.get("capacity_pct") is not None]
        d["thermal_max"] = max(th) if th else None
        d["thermal_ge2_pct"] = 100 * np.mean([t >= 2 for t in th]) if th else None
        d["temp_start"], d["temp_end"] = (tc[0], tc[-1]) if tc else (None, None)
        d["temp_max"] = max(tc) if tc else None
        d["pct_start"], d["pct_end"] = (cap[0], cap[-1]) if cap else (None, None)
        # sample-based integral over the whole run (discharge current, uA * V)
        ss = [s for s in S if s.get("current_now_raw") is not None and s.get("voltage_mv")]
        if len(ss) > 2 and d["unplugged"]:
            t = np.array([s["t_ns"] for s in ss]) / 1e9
            i_a = -np.array([s["current_now_raw"] for s in ss]) / 1e6
            v = np.array([s["voltage_mv"] for s in ss]) / 1e3
            d["sample_mah"] = float(np.trapz(i_a, t) / 3.6)
            d["sample_j"] = float(np.trapz(i_a * v, t))
            d["sample_span_min"] = float((t[-1] - t[0]) / 60)
            d["gauge_mah"] = (cap[0] - cap[-1]) * BATT_MAH / 100 if cap else None
    else:
        fp = [s.get("footprint_peak_b") for s in S if s.get("footprint_peak_b")]
        d["footprint_peak_gb"] = max(fp) / 1e9 if fp else max((r.get("peak_rss_mb") or 0) for r in rows) / 1000
        th = [s.get("thermal_state") for s in S if s.get("thermal_state") is not None]
        d["thermal_max"] = max(th) if th else None
        d["thermal_ge2_pct"] = 100 * np.mean([t >= 2 for t in th]) if th else None
        bl = [s["battery_level"] for s in S if s.get("battery_level") is not None]
        d["pct_start"], d["pct_end"] = (100 * bl[0], 100 * bl[-1]) if bl else (None, None)
    runs.append(d)

# Mac host speed (Metal), maths items, from the accuracy files
R = mac_runs()
mac_speed = {}
for (m, v), rows in R.items():
    long_ = [r for r in rows.values() if (r.get("output_tokens") or 0) >= 32 and r.get("decode_tps")]
    pre = [r["prefill_tps"] for r in rows.values() if r.get("prefill_tps") and (r.get("prompt_tokens") or 0) >= 50]
    if long_:
        mac_speed[f"{m}|{v}"] = (float(np.median([r["decode_tps"] for r in long_])), float(np.median(pre)),
                                 float(np.mean([r["wall_s"] for r in rows.values() if r["benchmark"] in ("gsm8k", "mgsm")])))

# Mac accuracy for J/correct projection (all items of the run)
accj = json.load(open(os.path.join(OUT, "accuracy.json")))

md = ["# Device metrics (auto-generated by scripts/analysis/master/device.py)\n\n"]
md.append("## D1. iPhone 16 Pro app runs (30 items, Metal, test mode)\n\n"
          "Decode = median tok/s over items with >= 32 output tokens; prefill = median over prompts >= 50 tokens; "
          "first/last = mean decode of the first and last third of those items (thermal drift). Footprint = "
          "phys_footprint peak, which excludes mmapped weights. Thermal: 0 nominal, 1 fair, 2 serious, 3 critical.\n\n")
rows_out = []
for d in runs:
    if d["platform"] != "ios":
        continue
    rows_out.append([SHORT[d["model"]], d["variant"], f"{bpw(d['model'], d['variant']):.2f}", f"{d['minutes']:.1f}",
                     f"{d['s_item']:.1f}", f"{d['s_item_maths']:.1f}", f"{d['ttft_ms_med']:.0f}", f"{d['prefill_med']:.0f}",
                     f"{d['decode_med']:.1f}", f"{d['decode_first']:.1f} -> {d['decode_last']:.1f}",
                     f"{d['footprint_peak_gb']:.2f}", d["thermal_max"], f"{d['thermal_ge2_pct']:.0f}",
                     "USB" if d["usb"] == 30 else ("battery" if d["usb"] == 0 else f"mixed {d['usb']}/30"), d["run"][:15]])
md.append(md_table(["Model", "Variant", "BPW", "Run min", "s/item", "s/maths item", "TTFT ms (med)", "Prefill tok/s",
                    "Decode tok/s", "Decode first->last", "Footprint GB", "Max thermal", "% samples >= serious",
                    "Power", "Run"], rows_out))

md.append("\n## D2. Android OUKITEL C51 app runs (30 items, CPU, 8 threads)\n\n")
rows_out = []
for d in runs:
    if d["platform"] != "android":
        continue
    rows_out.append([SHORT[d["model"]], d["variant"], f"{d['minutes']:.1f}", f"{d['s_item']:.1f}", f"{d['s_item_maths']:.1f}",
                     f"{d['ttft_ms_med']:.0f}", f"{d['prefill_med']:.1f}", f"{d['decode_med']:.2f}",
                     f"{d['decode_first']:.2f} -> {d['decode_last']:.2f}", f"{d['peak_rss_gb']:.2f}", d["thermal_max"],
                     f"{d['temp_start']}->{d['temp_end']} (max {d['temp_max']})" if d["temp_start"] else "–",
                     "unplugged" if d["unplugged"] else "USB", d["run"][:15]])
md.append(md_table(["Model", "Variant", "Run min", "s/item", "s/maths item", "TTFT ms", "Prefill tok/s", "Decode tok/s",
                    "Decode first->last", "Peak RSS GB", "Max thermal", "Battery temp C", "Power", "Run"], rows_out))

md.append("\n## D3. Android energy (unplugged runs; current integral = sum of per-item `energy_j_current_integral`)\n\n"
          f"Gauge cross-check = battery-% drop x {BATT_MAH} mAh (+/-1 % resolution at each end = +/-{BATT_MAH//100} mAh). "
          "J/correct (phone) = run energy / items right on the phone (n=30, noisy); J/correct (projected) = J/item / "
          "Mac accuracy of the same variant on all its items.\n\n")
rows_out = []
J = {"runs": runs, "mac_speed": mac_speed}
for d in runs:
    if d["platform"] != "android" or not d.get("unplugged") or d.get("energy_j") is None:
        continue
    jitem = d["energy_j"] / d["n"]
    macacc = accj["acc"].get(d["model"], {}).get(d["variant"], {}).get("all", [float("nan")])[0] / 100
    d["j_item"] = jitem
    d["j_correct_phone"] = d["energy_j"] / d["correct"] if d["correct"] else float("nan")
    d["j_correct_proj"] = jitem / macacc if macacc == macacc else float("nan")
    d["j_token"] = d["energy_j"] / d["out_tokens"]
    d["mean_w"] = d["energy_j"] / sum(1 for _ in range(1)) / (d["s_item"] * d["n"])
    gm = d.get("gauge_mah")
    rows_out.append([SHORT[d["model"]], d["variant"], d["run"][:15], f"{d['minutes']:.1f}", f"{d['energy_j']/1000:.2f}",
                     f"{jitem:.0f}", f"{d['correct']}/30", f"{d['j_correct_phone']:.0f}", f"{100*macacc:.1f}",
                     f"{d['j_correct_proj']:.0f}", f"{d['j_token']:.2f}", f"{d['mean_w']:.2f}",
                     f"{d.get('sample_mah', float('nan')):.0f} / {d.get('sample_j', float('nan'))/1000:.2f} kJ over {d.get('sample_span_min', float('nan')):.0f} min", f"{d['pct_start']}->{d['pct_end']} = {gm:.0f}" if gm is not None else "–",
                     f"{100*(gm - d['sample_mah'])/gm:+.0f}%" if gm else "–", d["thermal_max"],
                     f"{d['peak_rss_gb']:.1f}"])
md.append(md_table(["Model", "Variant", "Run", "min", "kJ", "J/item", "Phone correct", "J/correct (phone)", "Mac acc %",
                    "J/correct (projected)", "J/output token", "Mean W (inference)", "Whole-run sample integral (mAh / kJ / span)",
                    "Gauge % -> mAh", "Gauge minus integral", "Max thermal", "Peak RSS GB"], rows_out))

md.append("\n## D4. Android llama-bench (pp128 / tg64 tok/s, -t 8), file size and BPW\n\n")
rows_out = []
for m in MODELS:
    for v, (pp, tg) in LB[m].items():
        vv = v.split(" ")[0]
        rows_out.append([SHORT[m], v, f"{size_gib(m, vv):.2f}", f"{bpw(m, vv):.2f}", f"{pp:.1f}", f"{tg:.2f}"])
md.append(md_table(["Model", "Variant", "GiB", "BPW", "pp128 tok/s", "tg64 tok/s"], rows_out))
md.append("\nRatio Q3_K_M-imml / Q4_K_M-imml prompt speed (no ARM repack for Q3/Q2 K-quants): " + ", ".join(
    f"{SHORT[m]} {LB[m]['Q3_K_M-imml'][0]/LB[m]['Q4_K_M-imml'][0]:.2f} (Q2 {LB[m]['Q2_K-imml'][0]/LB[m]['Q4_K_M-imml'][0]:.2f})" for m in MODELS) + "\n")
md.append("\nRatio Q2_K-imml / Q4_K_M-imml decode speed: " + ", ".join(
    f"{SHORT[m]} {LB[m]['Q2_K-imml'][1]/LB[m]['Q4_K_M-imml'][1]:.2f}" for m in MODELS) + "\n")
md.append("\nFile size Q2_K-imml / Q4_K_M-imml: " + ", ".join(
    f"{SHORT[m]} {size_gib(m, 'Q2_K-imml')/size_gib(m, 'Q4_K_M-imml'):.2f}" for m in MODELS) + "\n")

md.append("\n## D5. Android load-mode memory (peak RSS after one request, results/speed/mem-20261202.txt)\n\n")
rows_out = []
for k, dd in MEM.items():
    base = dd["mmap (default)"]
    for mode, kb in dd.items():
        rows_out.append([k, mode, f"{kb/1e6:.2f}", f"{100*(kb-base)/base:+.0f}%"])
md.append(md_table(["File", "Load mode", "Peak RSS GB", "vs default"], rows_out))

md.append("\n## D6. Mac M1 host speed (Metal unless -cpu; maths items, from the accuracy files)\n\n")
rows_out = [[k.split("|")[0], k.split("|")[1], f"{v[0]:.1f}", f"{v[1]:.0f}", f"{v[2]:.1f}"] for k, v in sorted(mac_speed.items())]
md.append(md_table(["Model", "Variant", "Decode tok/s (med)", "Prefill tok/s (med)", "s/maths item"], rows_out))

# --------------------------------------------------------------- figures
plt.rcParams.update({"font.size": 9, "axes.spines.top": False, "axes.spines.right": False})
fig, axes = plt.subplots(1, 3, figsize=(15, 3.8))
for m in MODELS:
    ios = [d for d in runs if d["platform"] == "ios" and d["model"] == m and d["run"] >= "20261204"]
    ios = sorted({d["variant"]: d for d in ios}.values(), key=lambda d: -bpw(m, d["variant"]))
    axes[0].plot([bpw(m, d["variant"]) for d in ios], [d["decode_med"] for d in ios], marker=MODEL_MARK[m], color=MODEL_COLOR[m], label=SHORT[m])
    vs = [v for v in LB[m] if v.split(" ")[0] in ("Q8_0", "Q4_K_M-imml", "Q3_K_M-imml", "Q2_K-imml") and "lm none" not in v]
    axes[1].plot([bpw(m, v) for v in vs], [LB[m][v][1] for v in vs], marker=MODEL_MARK[m], color=MODEL_COLOR[m])
    axes[2].plot([bpw(m, v) for v in vs], [LB[m][v][0] for v in vs], marker=MODEL_MARK[m], color=MODEL_COLOR[m])
for ax, t in zip(axes, ["iPhone 16 Pro app: decode tok/s (median, maths items)", "OUKITEL C51 llama-bench: tg64 tok/s", "OUKITEL C51 llama-bench: pp128 tok/s"]):
    ax.set_xscale("log", base=2); ax.set_xticks([2, 3, 4, 8]); ax.set_xticklabels(["2", "3", "4", "8"])
    ax.set_xlabel("Effective bits per weight"); ax.set_title(t); ax.grid(alpha=0.3)
axes[0].set_ylabel("tokens / s")
axes[0].legend(frameon=False, fontsize=8)
fig.suptitle("Speed vs bits (imatrix ladder + 8-bit; Android Q8_0 only for 1-2B models)", y=1.02)
savefig(fig, "fig08_speed_vs_bits"); plt.close(fig)

en = [d for d in runs if d.get("j_item")]
en = sorted({d["model"]: d for d in en}.values(), key=lambda d: MODELS.index(d["model"]))
fig, axes = plt.subplots(1, 2, figsize=(11, 3.6))
x = np.arange(len(en))
for ax, key, lab in [(axes[0], "j_item", "Energy per item (J)"), (axes[1], "j_correct_proj", "Energy per correct answer (J, projected)")]:
    vals = [d[key] for d in en]
    ax.bar(x, vals, color=[MODEL_COLOR[d["model"]] for d in en])
    ax.errorbar(x, [v * 1.06 for v in vals], yerr=[[v * 0.06 for v in vals], [v * 0.06 for v in vals]], fmt="none", color="black", capsize=3)
    ax.set_xticks(x); ax.set_xticklabels([f"{SHORT[d['model']]}\n{d['variant']}" for d in en], fontsize=8)
    ax.set_ylabel(lab); ax.grid(axis="y", alpha=0.3)
fig.suptitle("Android energy (unplugged, current integral; bar = measured, whisker = +0 to +12% gauge-bias range)")
savefig(fig, "fig09_energy_android"); plt.close(fig)

fig, axes = plt.subplots(1, 2, figsize=(12, 3.8))
labs, vals, cols = [], [], []
pal = [OI["grey"], OI["blue"], OI["sky"], OI["green"]]
for k, dd in MEM.items():
    for j, (mode, kb) in enumerate(dd.items()):
        labs.append(f"{k}\n{mode}"); vals.append(kb / 1e6); cols.append(pal[j])
axes[0].barh(range(len(vals)), vals, color=cols)
axes[0].set_yticks(range(len(vals))); axes[0].set_yticklabels(labs, fontsize=7); axes[0].invert_yaxis()
axes[0].set_xlabel("Peak RSS (GB), OUKITEL C51"); axes[0].set_title("Load mode vs memory")
for m in MODELS:
    vs = [v for v in ["Q8_0", "Q4_K_M-imml", "Q3_K_M-imml", "Q2_K-imml"]]
    axes[1].plot([bpw(m, v) for v in vs], [size_gib(m, v) for v in vs], marker=MODEL_MARK[m], color=MODEL_COLOR[m], label=SHORT[m])
axes[1].set_xlabel("Effective bits per weight (16 x size / F16 size)"); axes[1].set_ylabel("File size (GiB)")
axes[1].set_title("File size vs bits (Gemma's per-layer embeddings barely shrink)"); axes[1].legend(frameon=False, fontsize=8); axes[1].grid(alpha=0.3)
savefig(fig, "fig10_memory"); plt.close(fig)

fig, axes = plt.subplots(1, 2, figsize=(12, 3.8))
ios = [d for d in runs if d["platform"] == "ios" and d["run"] >= "20261204"]
for m in MODELS:
    dd = sorted([d for d in ios if d["model"] == m], key=lambda d: -bpw(m, d["variant"]))
    axes[0].plot([bpw(m, d["variant"]) for d in dd], [d["thermal_ge2_pct"] for d in dd], marker=MODEL_MARK[m], color=MODEL_COLOR[m], label=SHORT[m])
    axes[1].plot([bpw(m, d["variant"]) for d in dd], [100 * (d["decode_last"] / d["decode_first"] - 1) for d in dd], marker=MODEL_MARK[m], color=MODEL_COLOR[m])
for ax in axes:
    ax.set_xscale("log", base=2); ax.set_xticks([2, 3, 4, 8]); ax.set_xticklabels(["2", "3", "4", "8"]); ax.set_xlabel("Effective bits per weight"); ax.grid(alpha=0.3)
axes[0].set_ylabel("% of samples at thermal state >= serious"); axes[0].legend(frameon=False, fontsize=8)
axes[1].set_ylabel("Decode change, last vs first third (%)")
fig.suptitle("iPhone 16 Pro thermal behaviour per 30-item run (mixed USB/battery power; see D1)")
savefig(fig, "fig11_thermal_iphone"); plt.close(fig)

with open(os.path.join(OUT, "device.md"), "w") as fh:
    fh.write("".join(md))
with open(os.path.join(OUT, "device.json"), "w") as fh:
    json.dump(J, fh, indent=1, default=float)
print("ok")
