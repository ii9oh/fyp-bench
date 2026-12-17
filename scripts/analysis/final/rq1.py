#!/usr/bin/env python3
"""RQ1 — accuracy and efficiency per model × version × device.

Writes (only):
  results/analysis/master_final/rq1_efficiency.md
  results/analysis/master_final/rq1_*.csv, rq1_numbers.json
  results/figures/final/fig_rq1_{speed_vs_bpw,accuracy_vs_size,energy,ios_thermal}.{png,pdf}

Read-only over results/ (accuracy files, app runs, llama-bench files) and models/ (GGUF headers and sizes only).
Deterministic: no random numbers are used in this section. Run from fyp-bench/:
  ~/myenv/bin/python3 scripts/analysis/final/rq1.py
"""
import json
import math
import os
import statistics
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import common as C  # noqa: E402
import rq1_helpers as H  # noqa: E402

OUT = C.OUT_DIR
NUM = {}  # every headline number, written to rq1_numbers.json for verification


def f1(x, d=1):
    return "–" if x is None or (isinstance(x, float) and math.isnan(x)) else f"{x:,.{d}f}"


def pct1(x, d=1):
    return "–" if x is None else f"{100 * x:.{d}f}"


def short_rid(rid):
    return rid[:15]


def model_of_label(m):
    return C.MODEL_LABEL[m]


# =============================================================================== checks

def checks():
    """Re-scoring and metadata checks over every accuracy run and every app run used here."""
    n_acc = bad_acc = 0
    for r in C.runs().values():
        n, bad = C.rescore_check(r.rows)
        n_acc += n
        bad_acc += len(bad)
        if C.metadata_check(r.rows):
            raise ValueError(f"metadata mismatch in {r}")
    n_app, bad_app = H.app_rescore()
    NUM["rescore"] = dict(acc_rows=n_acc, acc_mismatch=bad_acc, app_rows=n_app, app_mismatch=len(bad_app))
    if bad_acc or bad_app:
        raise ValueError(f"re-scoring mismatch: acc {bad_acc}, app {len(bad_app)}")
    return n_acc, n_app


# =============================================================================== Table A (Mac accuracy)

BENCH_STRATA = ["bench:mmlu", "bench:arc_challenge", "bench:hellaswag", "bench:gsm8k", "bench:mgsm"]


def acc_rows(run, subset=None, rule="lenient"):
    return {s: C.accuracy(run, rule, subset, None if s == "overall" else s) for s in ["overall"] + BENCH_STRATA}


def table_a():
    S = C.item_sets()
    md, csv_rows = [], []
    hdr = ["model", "version", "backend", "items", "overall, model's full set", "overall, COMMON810 (n)",
           "MMLU", "ARC-C", "HellaSwag", "GSM8K", "MGSM", "maths n (GSM8K / MGSM)", "source"]
    rows_core, rows_extra = [], []
    acc810 = {}
    for m in C.MODELS:
        for v in C.ladder(m, extras=True):
            r = C.get_run(m, v)
            if not r.reportable:
                continue
            a = acc_rows(r)
            c810 = C.accuracy(r, "lenient", "COMMON810")
            acc810[(m, v)] = c810
            nm = (a["bench:gsm8k"]["n"], a["bench:mgsm"]["n"])
            row = [model_of_label(m), C.variant_label(v), r.backend, r.n, C.acc_cell(a["overall"]),
                   f"{C.acc_cell(c810)} ({c810['n']})",
                   *[C.acc_cell(a[s]) for s in BENCH_STRATA], f"{nm[0]} / {nm[1]}", r.source()]
            (rows_core if v in C.ladder(m) else rows_extra).append(row)
            for s in ["overall"] + BENCH_STRATA + [f"lang:{l}" for l in C.LANGS] + [f"cap:{c}" for c in C.CAPABILITIES]:
                for subset in (None, "COMMON810"):
                    x = C.accuracy(r, "lenient", subset, None if s == "overall" else s)
                    csv_rows.append([m, v, r.backend, "full" if subset is None else subset, s, x["k"], x["n"],
                                     round(100 * x["acc"], 2) if x["n"] else "", round(100 * x["lo"], 2) if x["n"] else "",
                                     round(100 * x["hi"], 2) if x["n"] else "", "; ".join(r.files)])
    # Android CPU cross-device run (complete, 810 items)
    ra = C.get_run("qwen3.5-2b", "Q4_K_M-imml", "android")
    a = acc_rows(ra)
    c810 = C.accuracy(ra, "lenient", "COMMON810")
    rows_extra.append([model_of_label("qwen3.5-2b"), "Q4_K_M-imml (Android phone, llama-server)", ra.backend, ra.n,
                       C.acc_cell(a["overall"]), f"{C.acc_cell(c810)} ({c810['n']})",
                       *[C.acc_cell(a[s]) for s in BENCH_STRATA],
                       f"{a['bench:gsm8k']['n']} / {a['bench:mgsm']['n']}", ra.source()])
    for s in ["overall"] + BENCH_STRATA:
        x = C.accuracy(ra, "lenient", None, None if s == "overall" else s)
        csv_rows.append(["qwen3.5-2b", "Q4_K_M-imml", ra.backend, "full", s, x["k"], x["n"], round(100 * x["acc"], 2),
                         round(100 * x["lo"], 2), round(100 * x["hi"], 2), "; ".join(ra.files)])
    C.write_csv(os.path.join(OUT, "rq1_accuracy_mac.csv"),
                ["model", "version", "backend", "item_set", "stratum", "k", "n", "acc_pct", "wilson_lo", "wilson_hi",
                 "source"], csv_rows)
    md.append("### Table A1. Mac accuracy, core ladder (lenient scoring, % [Wilson 95 % CI])\n")
    md.append(C.md_table(hdr, rows_core))
    md.append("\n### Table A1b. Mac accuracy, Qwen3.5 2B extra recipes and the Android cross-device run (lenient)\n")
    md.append(C.md_table(hdr, rows_extra))
    md.append(
        "\nNotes to A1/A1b. *Full set* = 1,050 items for Llama 3.2 1B and Qwen3.5 2B (MMLU 200, ARC-C 200, HellaSwag 200, "
        "GSM8K 150, MGSM 6 × 50); 810 items for Gemma 4 E2B, Phi-4-mini and Qwen3.5 4B (the 600 MC items + GSM8K 30 + "
        "MGSM 6 × 30). *COMMON810* = " + C.SUBSET_TEXT["COMMON810"] + "; it is the set to use when comparing models. "
        "The Qwen3.5 4B anchor (Q8_0 on the Mac CPU) has only 716 of these items (" + C.ANCHOR_NOTE["qwen3.5-4b"] + "). "
        "The Gemma 4 E2B anchor also ran on the Mac CPU (" + C.ANCHOR_NOTE["gemma-4-e2b-it"] + "). Per-benchmark cells "
        "use the model's full set; the maths n column gives their size. Q4_K_M-imml-cpu and F16-rep have maths items only "
        "(450). Q2_K-imkn (" + C.NOT_REPORTABLE[("mac", "qwen3.5-2b", "Q2_K-imkn")] + ") and the Android Q2_K run ("
        + C.NOT_REPORTABLE[("android", "qwen3.5-2b", "Q2_K-imml")] + ") are not reported. Scoring: "
        + C.RULE_TEXT["lenient"] + ". Wilson interval with z = 1.96. All cells also in `results/analysis/master_final/"
        "rq1_accuracy_mac.csv` (with per-language and per-capability strata on both item sets).\n")

    # A2: maths on the 210-item subset (cross-model, common items)
    md.append("### Table A2. Cross-model view on COMMON810 (lenient, % [Wilson 95 % CI])\n")
    rows = []
    for m in C.MODELS:
        for v in C.ladder(m):
            r = C.get_run(m, v)
            cells = []
            for s in ["overall", "cap:knowledge", "cap:commonsense", "bench:gsm8k", "bench:mgsm"]:
                x = C.accuracy(r, "lenient", "COMMON810", None if s == "overall" else s)
                cells.append(f"{C.acc_cell(x)} (n={x['n']})")
            anc = C.anchor_run(m)
            ids = C.common_ids(anc, r, subset="COMMON810")
            ya, yv = C.accuracy(anc, "lenient", ids=ids), C.accuracy(r, "lenient", ids=ids)
            d = "–" if v == C.ANCHOR[m] else f"{100 * (yv['acc'] - ya['acc']):+.1f} (n={len(ids)})"
            rows.append([model_of_label(m), C.variant_label(v)] + cells + [d])
    md.append(C.md_table(["model", "version", "overall", "knowledge (MMLU)", "commonsense (ARC-C + HellaSwag)",
                          "GSM8K", "MGSM (6 languages pooled)",
                          "overall Δ vs anchor, points, on the items both completed (n)"], rows))
    md.append("\nSource: the same `results/quant/acc/` files as Table A1, restricted to COMMON810 "
              "(`requests/xplat810-nothink.jsonl`). n < 810 only for the Qwen3.5 4B anchor (716). The Δ column is the "
              "descriptive point difference (version − anchor); its paired test (exact McNemar with Holm) belongs to "
              "RQ2.\n")

    # A3: three scoring rules
    md.append("### Table A3. Overall accuracy under the three scoring rules, and the maths cap rate (model's full set)\n")
    rows, csv3 = [], []
    for m in C.MODELS:
        for v in C.ladder(m):
            r = C.get_run(m, v)
            x = {rule: C.accuracy(r, rule) for rule in C.RULES}
            xm = {rule: C.accuracy(r, rule, None, "cap:maths") for rule in C.RULES}
            cr = C.cap_rate(r, None, "cap:maths")
            rows.append([model_of_label(m), C.variant_label(v), r.n, C.acc_cell(x["lenient"]), C.acc_cell(x["strict"]),
                         C.acc_cell(x["capped_wrong"]), f"{pct1(xm['lenient']['acc'])} / {pct1(xm['strict']['acc'])} / "
                         f"{pct1(xm['capped_wrong']['acc'])}", f"{cr['k']}/{cr['n']} ({pct1(cr['rate'])})"])
            csv3.append([m, v, r.n] + [round(100 * x[k]["acc"], 2) for k in C.RULES]
                        + [round(100 * xm[k]["acc"], 2) for k in C.RULES] + [cr["k"], cr["n"]])
    md.append(C.md_table(["model", "version", "items", "lenient", "strict", "capped = wrong",
                          "maths only: lenient / strict / capped = wrong", "maths answers capped at 512 tokens"], rows))
    md.append("\nRules: " + "; ".join(C.RULE_TEXT[k] for k in C.RULES) + ". Capped = `finish_reason == \"length\"`. "
              "MC answers are grammar-limited to 8 tokens and are never capped in these runs, so the rules differ only on "
              "maths. Source: Table A1 files. CSV: `rq1_accuracy_rules.csv`.\n")
    C.write_csv(os.path.join(OUT, "rq1_accuracy_rules.csv"),
                ["model", "version", "items", "overall_lenient", "overall_strict", "overall_capped_wrong",
                 "maths_lenient", "maths_strict", "maths_capped_wrong", "maths_capped_k", "maths_n"], csv3)
    # check: no MC row is capped
    mc_capped = sum(C.cap_rate(C.get_run(m, v), "MC600")["k"] for m in C.MODELS for v in C.ladder(m))
    NUM["mc_capped_rows"] = mc_capped
    if mc_capped:
        md[-1] = md[-1].replace("are never capped in these runs", f"are capped in {mc_capped} rows")
    return "\n".join(md), acc810


# =============================================================================== Table B (phones)

def ios_tables():
    L = H.ios_ladder_runs()
    if len(L) != 25:
        raise ValueError(f"expected 25 iOS ladder runs, found {len(L)}")
    md, csv_rows = [], []
    hdr = ["model", "version", "run_id", "power (samples)", "resumed", "prefill tok/s (agg)", "decode tok/s agg / mean",
           "TTFT median (ms)", "s per item, MC (n) / maths (n)", "peak phys_footprint (MiB)", "thermal max",
           "share of item samples at state ≥ 2 (%)", "decode first → last item with ≥ 32 tokens (tok/s)",
           "correct of 30 (identity only)", "vs Mac run of the same file: flips / items, identical texts"]
    rows = []
    order = [(m, v) for m in C.MODELS for v in ["F16", "Q8_0", "Q4_K_M", "Q4_K_M-imml", "Q3_K_M-imml", "Q2_K-imml"]]
    for k in order:
        if k not in L:
            continue
        a = L[k]
        M = a["metrics"]
        sec = H.per_type_seconds(a)
        dd = H.decode_drift(a)
        tw = H.mac_twin(a)
        idt = H.identity(a, tw[0]) if tw else None
        res = a["resumes"] > 0
        rows.append([
            model_of_label(k[0]), k[1] + (" (not the F16 anchor)" if k[1] == "Q8_0" and C.ANCHOR[k[0]] == "F16" else ""),
            f"`{short_rid(a['rid'])}`", M["power"], "yes (time/thermal not valid)" if res else "no",
            f1(M["pre_agg"]), f"{f1(M['dec_agg'])} / {f1(M['dec_mean'])}", f1(M["ttft_med"], 0),
            f"{f1(sec['MC']['mean'], 2)} ({sec['MC']['n']}) / {f1(sec['maths']['mean'], 1)} ({sec['maths']['n']})"
            + (" †" if res else ""),
            f1(M["mem_mib"], 0), M["th_max"],
            (f1(100 * M["th_ge2_items"]) + (" †" if res else "")),
            (f"{f1(dd['first'][2])} → {f1(dd['last'][2])} (−{pct1(dd['drop'], 0)} %)" + (" †" if res else "")
             if dd else "–"),
            f"{M['k']}/{M['n']}",
            (f"{idt['flips']}/{idt['n']}, {idt['same_text']}/{idt['n']} ({idt['backend']}, {C.variant_label(idt['run'].variant)})"
             if idt else "no Mac run of this file")])
        csv_rows.append(["ios", k[0], k[1], a["rid"], H.plan_of(a), M["mode"], M["power"], a["resumes"], M["pre_agg"],
                         M["dec_agg"], M["dec_mean"], M["ttft_med"], sec["MC"]["mean"], sec["maths"]["mean"],
                         M["sum_wall_min"], M["mem_mib"], "", "", M["th_max"], M["th_ge2_items"], M["th_ge2"],
                         dd["first"][2] if dd else "", dd["last"][2] if dd else "", M["k"], M["n"],
                         idt["flips"] if idt else "", idt["same_text"] if idt else "", idt["n"] if idt else "",
                         "; ".join(a["source"])])
    # W2 fix R5-SF1 (completeness): the power note is computed from the samples (iOS battery_state 1 = unplugged)
    lad = [(k, L[k]) for k in order if k in L]
    modes = {a["metrics"]["mode"] for _, a in lad}
    onb = [(k, a) for k, a in lad if (a["metrics"]["on_battery_share"] or 0) > 0]
    assert all(set(s.get("battery_state") for s in a["samples"]) <= {2, 3} for k, a in lad if (k, a) not in onb)
    power_note = (
        f"Power: all {len(lad)} iPhone ladder runs were in the app's test mode (meta `charging_override` true), which "
        f"allows but does not require USB power" if modes == {"test"} else
        f"Power: ladder run modes {', '.join(sorted(modes))}") + (
        f"; {len(onb)} of them were partly or wholly on battery (`battery_state` 1 in the samples): "
        + ", ".join(f"{C.MODEL_LABEL[k[0]]} {k[1]} (`{short_rid(a['rid'])}`, "
                    f"on battery in {100 * a['metrics']['on_battery_share']:.0f} % of samples" + (", resumed" if a["resumes"] else "") + ")"
                    for k, a in onb)
        + "; the other " + f"{len(lad) - len(onb)} were on USB power throughout (power column)." if onb else
        "; none was on battery (power column).")
    md.append("### Table B1. iPhone 16 Pro ladder runs (FYP Bench app, Metal, 30 items each)\n")
    md.append(C.md_table(hdr, rows))
    md.append(
        "\nSources: per run `results/raw/<run_id>.jsonl` (rows), `results/app_inbox/<run_id>.meta.json` and "
        "`results/app_inbox/<run_id>.samples.jsonl` (run_id prefix shown; full ids in `rq1_app_runs.csv`). Metrics are "
        "`build_ledger.app_metrics()` (ledger b). *Prefill agg* = Σ prompt_tokens ÷ Σ(prompt_tokens ÷ prefill_tps). "
        "*Decode agg* = Σ output_tokens ÷ Σ(output_tokens ÷ decode_tps) over items with > 1 output token = total "
        "generated tokens ÷ total generation time (headline). *Decode mean* = plain mean of the per-item `decode_tps` "
        "over the same items; it gives a 2-token MC answer the same weight as a 512-token maths answer and is higher than "
        "agg in most iOS runs. *TTFT* = median `ttft_ms` = llama-server `timings.prompt_ms` (prefill time inside the "
        "server, not a client-side wall-clock time). *s per item* = mean of the rows' `wall_s` (9 MC items, 21 maths "
        "items). *Peak phys_footprint* = max sampled `phys_footprint` from the first `baseline` sample on; it excludes "
        "clean mmapped weights and is **not comparable** with Android VmRSS. *Thermal*: iOS `ProcessInfo.thermalState` "
        "0 nominal, 1 fair, 2 serious, 3 critical; max from the first `baseline` sample on; share ≥ 2 over the samples "
        "tagged with an item id (excludes the cool-down wait, idle baseline, load and warm-up). *Decode first → last*: "
        "the first and last item in execution order with ≥ 32 output tokens; the two items differ (the later one has a "
        "longer prompt), so the drop mixes the thermal state with a longer KV context. *Correct of 30* is shown only "
        "to identify the run (Wilson CI about ±17 points; never a capability result). *Flips* = items scored "
        "differently from the Mac run of the same GGUF (same sha256); the Gemma and Qwen3.5 4B Q8_0 files have only a "
        "Mac **CPU** run, so their comparison crosses backends (Qwen3.5 4B: only 21 of its 30 items exist in the partial "
        "anchor). The Llama 3.2 1B and Qwen3.5 2B ladders used Q8_0 on the phone in place of the F16 anchor, and no Mac "
        "run of these two Q8_0 files exists. † Resumed runs (meta `resumes` = 1): valid accuracy, but wall time, "
        "thermal and battery figures span the interruption and are not valid. " + power_note + "\n")

    # other iOS runs
    rows2 = []
    for a in C.discover_apps():
        if a["platform"] != "ios" or H.plan_of(a).startswith("ios-ladder"):
            continue
        M = a["metrics"]
        sec = H.per_type_seconds(a)
        tw = H.mac_twin(a)
        idt = H.identity(a, tw[0]) if tw else None
        rows2.append([model_of_label(a["model"]), a["variant"], f"`{short_rid(a['rid'])}`", H.plan_of(a), M["power"],
                      a["resumes"], a["n"], f1(M["pre_agg"]), f"{f1(M['dec_agg'])} / {f1(M['dec_mean'])}",
                      f1(M["ttft_med"], 0),
                      f"{f1(sec['MC']['mean'], 2)} / {f1(sec['maths']['mean'], 1)}", f1(M["mem_mib"], 0), M["th_max"],
                      f1(100 * M["th_ge2_items"]) + (" †" if a["resumes"] else ""),
                      (f"{idt['flips']}/{idt['n']}, {idt['same_text']}/{idt['n']}" if idt else "–")])
        csv_rows.append(["ios", a["model"], a["variant"], a["rid"], H.plan_of(a), M["mode"], M["power"], a["resumes"],
                         M["pre_agg"], M["dec_agg"], M["dec_mean"], M["ttft_med"], sec["MC"]["mean"],
                         sec["maths"]["mean"], M["sum_wall_min"], M["mem_mib"], "", "", M["th_max"], M["th_ge2_items"],
                         M["th_ge2"], "", "", M["k"], M["n"], idt["flips"] if idt else "",
                         idt["same_text"] if idt else "", idt["n"] if idt else "", "; ".join(a["source"])])
    md.append("### Table B2. Other iPhone app runs (parity, unplugged thermal and the 810-item cross-device run)\n")
    md.append(C.md_table(["model", "version", "run_id", "plan", "power (samples)", "resumes", "items",
                          "prefill tok/s (agg)", "decode tok/s agg / mean", "TTFT median (ms)",
                          "s per item MC / maths", "peak phys_footprint (MiB)", "thermal max",
                          "share of item samples at state ≥ 2 (%)", "vs Mac (Metal): flips, identical texts"], rows2))
    md.append("\nSources and definitions as Table B1. The Llama 3.2 1B Q4_K_M parity run used the bartowski spike file "
              "(sha 6f85a640a97c), which has no Mac accuracy run. † resumed (thermal not valid).\n")
    return "\n".join(md), csv_rows, L


def android_tables(csv_rows):
    md = []
    rows = []
    apps = [a for a in C.discover_apps() if a["platform"] == "android"]
    for a in apps:
        M = a["metrics"]
        sec = H.per_type_seconds(a)
        tw = H.mac_twin(a)
        idt = H.identity(a, tw[0]) if tw else None
        spike = a["sha"].startswith("6f85a640a97c")
        rows.append([model_of_label(a["model"]), a["variant"] + (" (bartowski spike file)" if spike else ""),
                     f"`{short_rid(a['rid'])}`", M["mode"], M["power"], f1(M["pre_agg"]),
                     f"{f1(M['dec_agg'])} / {f1(M['dec_mean'])}", f1(M["ttft_med"], 0),
                     f"{f1(sec['MC']['mean'], 2)} / {f1(sec['maths']['mean'], 1)}", f1(M["mem_mib"], 0),
                     f1(M["anon_mib"], 0), M["th_max"], f1(100 * M["th_ge2_items"]), f"{M['k']}/{M['n']}",
                     (f"{idt['flips']}/{idt['n']}, {idt['same_text']}/{idt['n']} ({idt['backend']})" if idt else
                      "no Mac run of this file")])
        csv_rows.append(["android", a["model"], a["variant"], a["rid"], H.plan_of(a), M["mode"], M["power"], a["resumes"],
                         M["pre_agg"], M["dec_agg"], M["dec_mean"], M["ttft_med"], sec["MC"]["mean"],
                         sec["maths"]["mean"], M["sum_wall_min"], "", M["mem_mib"], M["anon_mib"], M["th_max"],
                         M["th_ge2_items"], M["th_ge2"], "", "", M["k"], M["n"], idt["flips"] if idt else "",
                         idt["same_text"] if idt else "", idt["n"] if idt else "", "; ".join(a["source"])])
    md.append("### Table B3. OUKITEL C51 app runs (FYP Bench app, CPU `-t 8`, 30 items each)\n")
    md.append(C.md_table(["model", "version", "run_id", "mode", "power (samples)", "prefill tok/s (agg)",
                          "decode tok/s agg / mean", "TTFT median (ms)", "s per item MC / maths",
                          "peak VmRSS (MiB)", "peak RssAnon (MiB)", "thermal max", "share of item samples at state ≥ 2 (%)",
                          "correct of 30 (identity only)", "vs Mac run of the same file: flips, identical texts"], rows))
    md.append(
        "\nSources: `results/raw/<run_id>.jsonl`, `results/app_inbox/<run_id>.meta.json` and `.samples.jsonl`. "
        "Definitions as Table B1, except: *peak VmRSS* includes the mmapped weight pages and *RssAnon* excludes them "
        "(max over samples from the first `baseline` sample on); **never compare VmRSS with iOS phys_footprint** (the "
        "nearest cross-platform pair is RssAnon vs phys_footprint, and even that is approximate). *Thermal*: Android "
        "`PowerManager.currentThermalStatus` 0 none, 1 light, 2 moderate, 3 severe, 4 critical. *Mode*: test = "
        "`charging_override` true (USB power, 0 % of samples on battery); unplugged = energy run (Table C1). The two "
        "October Llama runs used the bartowski spike Q4_K_M file (sha 6f85a640a97c), not the ladder file. Flips against "
        "the Mac Metal run are the CPU-vs-Metal backend floor (maths answers are long greedy generations), not a phone "
        "defect.\n")
    return "\n".join(md), apps


def bench_table():
    lb = H.ladder_bench()
    rows, csvr = [], []
    by_model = {}
    for (m, tag), x in lb.items():
        by_model.setdefault(m, {})[tag] = x
    ratio_txt = []
    for m in C.MODELS:
        d = by_model.get(m, {})
        ref = d.get("Q4_K_M-imml")
        for tag in H.LADDER_TAGS:
            if tag not in d:
                continue
            x = d[tag]
            b = C.bpw_for(m, tag)
            rp = x["pp"]["tps"] / ref["pp"]["tps"]
            rt = x["tg"]["tps"] / ref["tg"]["tps"]
            amb = x["pp"]["ambiguous"]
            rows.append([model_of_label(m), tag + (" ‡" if amb else ""), f"{b['bpw']:.2f}", f"{x['pp']['size_mib']:,.0f}",
                         f"{x['pp']['tps']:.2f} ± {x['pp']['sd']:.2f}", f"{x['tg']['tps']:.2f} ± {x['tg']['sd']:.2f}",
                         f"{rp:.2f}×", f"{rt:.2f}×", f"`{x['pp']['file']}`", x["pp"]["mac"]])
            csvr.append([m, tag, round(b["bpw"], 4), b["tensor_src"], x["pp"]["size_mib"], x["pp"]["tps"], x["pp"]["sd"],
                         x["tg"]["tps"], x["tg"]["sd"], round(rp, 4), round(rt, 4), x["pp"]["file"],
                         x["pp"]["mac"].replace("`", ""), amb])
    q8 = H.phi_q8_lm_none()
    pp = next(r for r in q8 if r["test"] == "pp128")
    tg = next(r for r in q8 if r["test"] == "tg64")
    b = C.bpw_for("phi-4-mini-instruct", "Q8_0")
    rows.append([model_of_label("phi-4-mini-instruct"), "Q8_0 (`-lm none`) §", f"{b['bpw']:.2f}",
                 f"{pp['size_mib']:,.0f}", f"{pp['tps']:.2f} ± {pp['sd']:.2f}", f"{tg['tps']:.2f} ± {tg['sd']:.2f}",
                 "–", "–", f"`{pp['file']}`", pp["mac"]])
    csvr.append(["phi-4-mini-instruct", "Q8_0 (-lm none)", round(b["bpw"], 4), b["tensor_src"], pp["size_mib"], pp["tps"],
                 pp["sd"], tg["tps"], tg["sd"], "", "", pp["file"], pp["mac"].replace("`", ""), False])
    C.write_csv(os.path.join(OUT, "rq1_llama_bench.csv"),
                ["model", "phone_file_tag", "bpw", "bpw_tensor_bytes_source", "printed_size_mib", "pp128_tps", "pp128_sd",
                 "tg64_tps", "tg64_sd", "pp_ratio_vs_Q4_K_M-imml", "tg_ratio_vs_Q4_K_M-imml", "speed_file", "mac_file",
                 "ambiguous_file"], csvr)
    # repeats
    rep_rows = []
    for (m, tag), x in lb.items():
        rs = x["repeats"]
        whens = sorted({r["when"] for r in rs})
        if len(whens) < 2:
            continue
        for test in ("pp128", "tg64"):
            vals = [(r["when"], r["tps"], r["sd"], r["file"]) for r in rs if r["test"] == test]
            vs = [v[1] for v in vals]
            NUM["bench_repeat_max_spread"] = max(NUM.get("bench_repeat_max_spread", 0), (max(vs) - min(vs)) / min(vs))
            rep_rows.append([model_of_label(m), tag, test, len(vals),
                             "; ".join(f"{v[1]:.2f} ± {v[2]:.2f} (`{os.path.basename(v[3])}`)" for v in vals),
                             f"{100 * (max(vs) - min(vs)) / min(vs):.1f} %"])
    md = ["### Table B4. llama-bench on the OUKITEL C51: every ladder file (pp128 / tg64, tok/s, mean ± sd)\n",
          C.md_table(["model", "version (phone file)", "BPW", "printed size (MiB)", "pp128", "tg64",
                      "pp128 vs Q4_K_M-imml", "tg64 vs Q4_K_M-imml", "speed file (latest sweep)",
                      "Mac file (ledger d2 rule)"], rows),
          "\nSources: the `results/speed/*.md` files named in the table (`scripts/android_sweep.sh` stage b, "
          "`-p 128 -n 64 -t 8`, llama-bench 5e03bdd, CPU, phone on USB, `-r 3` by script default). Row → file mapping "
          "by position in the header's model list (ledger d1 rule, `build_ledger.speed_blocks`); file identity by the "
          "ledger d2 rule (`build_ledger.resolve_phone_file`). When a file was benchmarked in several b sweeps, the latest "
          "sweep is shown (repeats in Table B5). BPW: " + C.BPW_TEXT + " Printed size = llama-bench `size` (tensor "
          "bytes; GiB values converted at 1,024 MiB per GiB). ‡ **Ambiguous file**: the Llama 3.2 1B \"Q4_K_M\" row is "
          "probably the bartowski spike file (sha 6f85a640a97c), not the ladder file (sha 0060df406df0); no push of "
          "this name is logged (ledger d2), so treat it as unresolved. The two files have the same tensor type and "
          "differ by 160 B on disk. § Phi-4-mini Q8_0 ran once, by hand, with `--load-mode none` (`-lm none`) because "
          "mmap would double its memory; it is not comparable with the other rows, and its tg64 standard deviation "
          "(0.57) is 77 % of the mean. Not benchmarked: the F16 anchors (Llama, Qwen3.5 2B) and Q8_0 of Gemma 4 E2B and "
          "Qwen3.5 4B (no row in any speed file). CSV: `rq1_llama_bench.csv`.\n",
          "### Table B5. llama-bench repeat consistency (files benchmarked in more than one b sweep)\n",
          C.md_table(["model", "version", "test", "sweeps", "values (speed file)", "max − min, % of min"], rep_rows),
          "\nSame sources and mapping as Table B4. The spread between sweeps of the same file is the measurement "
          "noise to keep in mind when reading Table B4 (single runs of `-r 3`).\n"]
    return "\n".join(md), by_model


def device_gap(L, apps):
    """Q4_K_M-imml decode/prefill: iPhone ladder run vs Android unplugged energy run."""
    rows = []
    out = {}
    for m in C.MODELS:
        i = L.get((m, "Q4_K_M-imml"))
        an = [a for a in apps if a["model"] == m and a["variant"] == "Q4_K_M-imml" and a["metrics"]["mode"] == "unplugged"]
        if not i or len(an) != 1:
            continue
        a = an[0]
        di, da = i["metrics"]["dec_agg"], a["metrics"]["dec_agg"]
        pi, pa = i["metrics"]["pre_agg"], a["metrics"]["pre_agg"]
        out[m] = dict(ios_dec=di, and_dec=da, ratio=di / da, ios_pre=pi, and_pre=pa, pre_ratio=pi / pa,
                      ios_run=i["rid"], and_run=a["rid"], ios_th_ge2=i["metrics"]["th_ge2_items"],
                      ios_mode=i["metrics"]["mode"], ios_onb=i["metrics"]["on_battery_share"])
        rows.append([model_of_label(m), f"{di:.1f}", f"{da:.1f}", f"{di / da:.1f}×", f"{pi:.1f}", f"{pa:.1f}",
                     f"{pi / pa:.1f}×", f"`{short_rid(i['rid'])}`, `{short_rid(a['rid'])}`"])
    # W2 fix R5-SF2 (completeness): power of the iPhone runs computed from the samples, not hard-coded
    onb = [m for m in out if (out[m]["ios_onb"] or 0) > 0]
    onb_txt = (" (" + ", ".join(f"the {C.MODEL_LABEL[m]} one ran on battery in {100 * out[m]['ios_onb']:.0f} % of its "
                                f"samples" for m in onb) + "; the others on USB power throughout)") if onb else ""
    assert all((out[m]["ios_onb"] or 0) == 0 for m in out if m not in onb)
    md = ["### Table B6. Device gap at Q4_K_M-imml (same GGUF on both phones; app runs, 30 identical items)\n",
          C.md_table(["model", "iPhone decode agg (tok/s)", "OUKITEL decode agg (tok/s)", "ratio", "iPhone prefill agg",
                      "OUKITEL prefill agg", "ratio", "runs (iPhone, OUKITEL)"], rows),
          "\nSources: Table B1 and Table B3 runs (`results/raw/<run_id>.jsonl`). Agg definitions as Table B1. The "
          f"iPhone runs are test-mode ladder runs{onb_txt}, the OUKITEL runs are the unplugged "
          "energy runs. The phones generate different texts for the maths items (Metal vs CPU), so the token counts "
          "differ; the agg rate is total tokens ÷ total generation time on each phone.\n"]
    NUM["device_gap"] = out
    return "\n".join(md), out


# =============================================================================== Table B7 (Mac timing, W1 fix MF1)

def mac_speed_table():
    """Mac M1 timing per model x version x backend, from the stored rows of the Mac accuracy runs (a by-product of the
    harness, which sends one request at a time to llama-server). Definitions as the ledger's app_metrics:
    decode agg = sum(output_tokens) / sum(output_tokens / decode_tps) over rows with > 1 output token and
    decode_tps > 0; decode mean = mean of decode_tps over the same rows; prefill agg = sum(prompt_tokens) /
    sum(prompt_tokens / prefill_tps); TTFT = median ttft_ms; s per item = mean wall_s per item type."""
    rows_out, csv_rows = [], []
    for m in C.MODELS:
        for v in C.ladder(m, extras=True):
            r = C.runs().get(("mac", m, v))
            if r is None or not r.reportable:
                continue
            R = list(r.rows.values())
            dec = [x for x in R if (x.get("output_tokens") or 0) > 1 and (x.get("decode_tps") or 0) > 0]
            pre = [x for x in R if (x.get("prompt_tokens") or 0) > 0 and (x.get("prefill_tps") or 0) > 0]
            tt = [x["ttft_ms"] for x in R if x.get("ttft_ms") is not None]
            mc = [x["wall_s"] for x in R if H.item_type(x["item_id"]) == "MC" and x.get("wall_s") is not None]
            ma = [x["wall_s"] for x in R if H.item_type(x["item_id"]) != "MC" and x.get("wall_s") is not None]
            slow = [x for x in dec if x["decode_tps"] < 1.0]
            dagg = sum(x["output_tokens"] for x in dec) / sum(x["output_tokens"] / x["decode_tps"] for x in dec) if dec else None
            dmean = statistics.mean(x["decode_tps"] for x in dec) if dec else None
            pagg = sum(x["prompt_tokens"] for x in pre) / sum(x["prompt_tokens"] / x["prefill_tps"] for x in pre) if pre else None
            note = []
            if r.backend.startswith("CPU"):
                note.append("Mac CPU" + (" anchor (Metal ran out of memory)" if v == C.ANCHOR[m] else " run"))
            if slow:
                why = ("the CPU run swapped on the 8 GB Mac (handoff §4)" if (m, v) == ("qwen3.5-4b", "Q8_0-cpu")
                       else "cause not recorded")
                note.append(f"{len(slow)} rows decoded at < 1 tok/s "
                            f"({min(x['decode_tps'] for x in slow):.3f}–{max(x['decode_tps'] for x in slow):.3f}; "
                            f"{why}); agg and mean include them")
            args = sorted({x.get("engine_args") or "" for x in R})
            rec = dict(model=m, version=v, backend=r.backend, n=len(R), n_dec=len(dec), pre_agg=pagg, dec_agg=dagg,
                       dec_mean=dmean, ttft_med=statistics.median(tt) if tt else None,
                       s_mc=statistics.mean(mc) if mc else None, s_ma=statistics.mean(ma) if ma else None,
                       n_mc=len(mc), n_ma=len(ma), note="; ".join(note), args=" | ".join(args), files=r.files)
            rows_out.append(rec)
            csv_rows.append([m, v, r.backend, rec["n"], rec["n_dec"],
                             *(("" if rec[k] is None else round(rec[k], 3))
                               for k in ("pre_agg", "dec_agg", "dec_mean", "ttft_med", "s_mc", "s_ma")),
                             rec["n_mc"], rec["n_ma"], rec["args"], rec["note"], ";".join(r.files)])
    C.write_csv(os.path.join(OUT, "rq1_mac_speed.csv"),
                ["model", "version", "backend", "n_rows", "n_rows_decode", "prefill_agg_tps", "decode_agg_tps",
                 "decode_mean_tps", "ttft_median_ms", "s_per_MC_item_mean", "s_per_maths_item_mean", "n_MC", "n_maths",
                 "engine_args", "note", "source"], csv_rows)

    def g(x, d=1):
        return "–" if x is None else f"{x:.{d}f}"
    md = ["### Table B7. Mac M1 timing per model × version × backend (by-product of the accuracy harness)\n",
          C.md_table(["model", "version", "backend", "rows (with decode)", "prefill agg tok/s", "decode agg tok/s",
                      "decode mean tok/s", "median TTFT (ms)", "s per MC item (n)", "s per maths item (n)", "note"],
                     [[C.MODEL_LABEL[x["model"]], C.variant_label(x["version"]), x["backend"],
                       f"{x['n']} ({x['n_dec']})", g(x["pre_agg"]), g(x["dec_agg"]), g(x["dec_mean"]),
                       g(x["ttft_med"], 0), f"{g(x['s_mc'], 2)} ({x['n_mc']})", f"{g(x['s_ma'], 1)} ({x['n_ma']})",
                       x["note"] or "–"] for x in rows_out]),
          "\nSources: the `prefill_tps`, `decode_tps`, `ttft_ms` and `wall_s` fields of every row of "
          "`results/quant/acc/mac-<model>-<version>{,-mc,-math30,-cpu}.jsonl` (one file set per row; listed in "
          "`rq1_mac_speed.csv` with the engine arguments). Definitions as the ledger (`build_ledger.app_metrics`): "
          "decode agg = Σ output tokens ÷ Σ (output tokens ÷ decode_tps) over rows with > 1 output token; decode mean "
          "= the mean of the per-row rates over the same rows. MC rows have 2 output tokens, so they count in both: "
          "they barely move the agg rate (maths answers carry almost all tokens) but they pull the mean, which is why "
          "agg and mean differ. Prefill agg likewise over prompt tokens. These are timings of the accuracy harness "
          "(llama-server on the Mac, one request at a time), not a controlled speed benchmark: there is no "
          "warm-up or thermal control, MC and maths files ran at different times and the item mix differs between the 1,050- and "
          "810-item models, so compare versions within a model and backend only. The Gemma 4 E2B and Qwen3.5 4B "
          "anchors ran on the Mac CPU (Metal ran out of memory), so their timings are not comparable with the Metal "
          "rows. The phones' speed figures are in Tables B1, B3, B4 and B6.\n"]
    return "\n".join(md), rows_out


def coverage_table():
    """W1 fix SF1: which metric exists for which version on which device (number of the 5 models with data)."""
    vers = ["F16", "Q8_0", "Q4_K_M", "Q4_K_M-imml", "Q3_K_M-imml", "Q2_K-imml"]
    apps = [a for a in C.discover_apps() if a["n"] == 30]
    lb = H.ladder_bench()

    def mac(v):
        return sum(1 for m in C.MODELS if C.runs().get(("mac", m, v if v != "Q8_0" else ("Q8_0" if m == "phi-4-mini-instruct" else "Q8_0-cpu"))) is not None)

    def app(plat, v, unplugged=False):
        ms = {a["model"] for a in apps if a["platform"] == plat and a["variant"] == v
              and (not unplugged or a["metrics"]["mode"] == "unplugged")}
        return len(ms)

    rows = []
    for v in vers:
        rows.append([v, mac(v), app("ios", v), app("android", v), app("android", v, True),
                     sum(1 for m in C.MODELS if (m, v) in lb)])
    md = ["### Table B8. Data coverage: number of the 5 models with each measurement, per version and device\n",
          C.md_table(["version", "Mac: accuracy + harness timing (Table B7)",
                      "iPhone 16 Pro app (30 items): speed, s per item, memory, thermal state",
                      "OUKITEL C51 app (30 items): speed, s per item, memory, thermal status",
                      "OUKITEL C51 unplugged app run: energy", "OUKITEL C51 llama-bench pp128/tg64"], rows),
          "\nCounted from `results/quant/acc/mac-*.jsonl` (Mac Q8_0 column: Phi-4-mini on Metal, Gemma 4 E2B and "
          "Qwen3.5 4B on the Mac CPU), `results/raw/2026*-{ios,android}-*.jsonl` with `results/app_inbox/` (30-item "
          "app runs; 'unplugged' = meta `charging_override` false) and `results/speed/*-b.md` (Table B4). The "
          "OUKITEL app ran only Q4_K_M (stock; for Llama 3.2 1B the bartowski spike file) and Q4_K_M-imml, so Android "
          "seconds per item, memory (VmRSS / RssAnon) and thermal status exist only at 4 bits; Q8_0, Q3_K_M-imml and "
          "Q2_K-imml have llama-bench speed only, and F16 was never run on either phone. The planned Qwen3.5 2B "
          "Q2_K-imml energy run (17_FINAL_TEST_PLAN) was never made, so energy exists only at 4 bits (the one Q4_K_M energy run is the October Llama 3.2 1B run on the bartowski "
          "spike file). iOS gives no "
          "energy figure; the iPhone ran Q8_0 for every model (in place of F16 for Llama 3.2 1B and Qwen3.5 2B). The Mac "
          "harness records no memory, energy or thermal data, so the Mac contributes accuracy and harness timing only.\n"]
    return "\n".join(md)


# =============================================================================== Table C (energy)

def energy_table(apps):
    un = [a for a in apps if a["metrics"]["mode"] == "unplugged"]
    # Method bias: whole-run integral vs battery gauge, in runs whose gauge dropped by >= 10 points.
    bias = []
    for a in un:
        M = a["metrics"]
        drop = M["batt_first"] - M["batt_last"]
        if drop >= 10:
            bias.append(M["E_mAh"] / M["gauge_mAh"] - 1)
    rmin, rmax = min(bias), max(bias)  # e.g. -0.117, -0.070
    fac_lo, fac_hi = 1 / (1 + rmax), 1 / (1 + rmin)
    NUM["energy_bias"] = dict(n_runs=len(bias), r_min=rmin, r_max=rmax, factor_lo=fac_lo, factor_hi=fac_hi)
    rows, csvr, out = [], [], {}
    for a in un:
        M = a["metrics"]
        n = a["n"]
        k = M["k"]
        tok = H.output_tokens(a)
        Ei = M["Ei_J"]
        lo, hi = C.wilson(k, n)
        jpi = Ei / n
        jpc = Ei / k if k else None
        jpc_samp = (Ei / (n * hi), Ei / (n * lo)) if lo > 0 else (Ei / (n * hi), None)
        drop = M["batt_first"] - M["batt_last"]
        spike = a["sha"].startswith("6f85a640a97c")
        rec = dict(rid=a["rid"], model=a["model"], variant=a["variant"], spike=spike, n=n, k=k, tokens=tok,
                   E_whole=M["E_J"], E_base=M.get("Eb_J"), E_items=Ei, E_rows=M["E_rows"], mAh_whole=M["E_mAh"],
                   mAh_items=M["Ei_mAh"], span=M["span_min"], jpi=jpi, jpi_whole=M["E_J"] / n, jpc=jpc,
                   jpc_samp=jpc_samp, jpt=Ei / tok, gauge=M["gauge_mAh"], drop=drop, ratio=M["E_mAh"] / M["gauge_mAh"] - 1,
                   jpi_range=(jpi, jpi * fac_hi), jpc_range=((jpc, jpc * fac_hi) if jpc else None),
                   wait=M["cool_waited0"], P=M["P_mean"], P_items=Ei / M["Ei_cov"], items_cov_s=M["Ei_cov"],
                   dec_agg=M["dec_agg"])
        out[a["rid"]] = rec
        rows.append([model_of_label(a["model"]), a["variant"] + (" (spike file, Oct)" if spike else ""),
                     f"`{short_rid(a['rid'])}`", f"{rec['span']:.1f}", f"{rec['E_whole']:,.0f}", f"{Ei:,.0f}",
                     f"{rec['E_rows']:,.0f}", f"{rec['P_items']:.2f}", f"{rec['mAh_items']:,.0f} / {rec['mAh_whole']:,.0f}",
                     f"{jpi:.0f} (to {jpi * fac_hi:.0f})",
                     f"{k}/{n} = {_acc(k, n)}",
                     (f"{jpc:,.0f} (to {jpc * fac_hi:,.0f}); sampling {jpc_samp[0]:,.0f}–"
                      + (f"{jpc_samp[1]:,.0f}" if jpc_samp[1] else "∞")) if jpc else "–",
                     f"{tok:,}", f"{Ei / tok:.2f}",
                     f"{M['batt_first']} → {M['batt_last']} % = {rec['gauge']:,.0f} ± 52 mAh",
                     f"{100 * rec['ratio']:+.1f} %" + (" (drop < 10 points: gauge too coarse)" if drop < 10 else "")])
        csvr.append([a["model"], a["variant"], a["rid"], spike, rec["span"], rec["E_whole"], rec["E_base"], Ei, rec["E_rows"], rec["P_items"],
                     rec["mAh_whole"], rec["mAh_items"], n, k, jpi, jpi * fac_lo, jpi * fac_hi, rec["jpi_whole"], jpc or "",
                     (jpc * fac_lo) if jpc else "", (jpc * fac_hi) if jpc else "", jpc_samp[0], jpc_samp[1] or "",
                     tok, Ei / tok, M["batt_first"], M["batt_last"], rec["gauge"], rec["ratio"], rec["wait"],
                     "; ".join(a["source"])])
    C.write_csv(os.path.join(OUT, "rq1_energy.csv"),
                ["model", "variant", "run_id", "spike_file", "span_min", "E_whole_J", "E_from_baseline_J", "E_items_J",
                 "E_sum_per_item_app_J", "mean_power_items_W", "mAh_whole", "mAh_items", "n_items", "k_correct", "J_per_item",
                 "J_per_item_gauge_lo", "J_per_item_gauge_hi", "J_per_item_whole_run", "J_per_correct",
                 "J_per_correct_gauge_lo", "J_per_correct_gauge_hi", "J_per_correct_sampling_lo",
                 "J_per_correct_sampling_hi", "output_tokens", "J_per_output_token", "battery_first_pct",
                 "battery_last_pct", "gauge_mAh", "integral_vs_gauge", "cooldown_wait_s", "source"], csvr)
    md = ["### Table C1. Energy on the OUKITEL C51, unplugged app runs (30 items each)\n",
          C.md_table(["model", "version", "run_id", "sample span (min)", "whole-run energy (J)", "items-only energy (J)",
                      "Σ per-item app values (J)", "mean power over item samples (W)", "mAh items-only / whole-run",
                      "J per item, items-only (upper end of the method-bias range)", "correct of 30 (Wilson 95 % CI)",
                      "J per correct answer (upper end of the method-bias range); sampling range from the Wilson CI",
                      "output tokens (30 items)", "J per output token (items-only)", "battery gauge (Δ % × 5,150 mAh)",
                      "whole-run integral vs gauge"], rows),
          f"\nSources: per run `results/app_inbox/<run_id>.samples.jsonl` (current, voltage and tags every 0.5 s), "
          f"`results/app_inbox/<run_id>.meta.json` (calibration, cool-down) and `results/raw/<run_id>.jsonl` (rows); "
          f"computed with `build_ledger.integrate()` (ledger b-energy). *Whole-run* = trapezoid integral of |I|·V over "
          f"all samples (cool-down wait, idle baseline, load, warm-up and items); its cool-down wait is 640 s for "
          f"Qwen3.5 4B and 120 s for the other runs, so whole-run values are **not like-for-like** across models. "
          f"*Items-only* = the same integral over pairs of samples both tagged with an item id (excludes every wait, "
          f"load and warm-up): use it to compare models. *Σ per-item app values* = Σ of the rows' "
          f"`energy_j_current_integral` (computed on the phone per item window); it differs from items-only by at most "
          f"{max(abs(r['E_items'] - r['E_rows']) for r in out.values()):.1f} J per run. *Mean power* = items-only "
          f"energy ÷ the seconds covered by item-sample pairs. J per item = items-only ÷ 30. J per correct = items-only ÷ correct answers among the same 30 items; "
          f"**n = 30 is small**, so the sampling range (items-only ÷ (30 × Wilson upper/lower bound)) is wide and is "
          f"shown next to the estimate. J per output token = items-only ÷ Σ output tokens (it also carries the prefill "
          f"energy). *Gauge* = (first − last `capacity_pct`) × 5,150 mAh ÷ 100 (5,150 mAh is the nominal capacity from "
          f"01_PROJECT_STATUS, not measured); `capacity_pct` is an integer, so ±1 % = ±52 mAh. **Method bias**: in the "
          f"{len(bias)} runs whose gauge dropped by ≥ 10 points, the whole-run integral reads {100 * -rmax:.1f}–"
          f"{100 * -rmin:.1f} % below the gauge. If the gauge (with the nominal capacity) is right, "
          f"the true energy is the integral × 1 ÷ (1 + r) for r from {100 * rmin:+.1f} % to {100 * rmax:+.1f} %, i.e. "
          f"×{fac_lo:.3f} to ×{fac_hi:.3f}; if the integral is right, the point value holds. The *method-bias range* "
          f"therefore runs from the integral (×1) to ×{fac_hi:.3f}; the table gives its upper end as \"to …\" "
          f"(`rq1_energy.csv` also has the ×{fac_lo:.3f} value)." f" The charge counter is not used (it reads its 1 µAh floor in most runs; ledger b-energy). The "
          f"October Llama run is the stock bartowski spike file and predates the December protocol. No other Android "
          f"version has an energy run (the planned Qwen3.5 2B Q2_K-imml run was not made). CSV: `rq1_energy.csv`.\n"]
    # per item type
    mc_tok_max = max(r.get("output_tokens") or 0 for a in un for k, r in a["items"].items() if H.item_type(k) == "MC")
    NUM["mc_tok_max_energy_runs"] = mc_tok_max
    rows2 = []
    for a in un:
        e = H.per_type_energy(a)
        sec = H.per_type_seconds(a)
        rows2.append([model_of_label(a["model"]), a["variant"] + (" (spike, Oct)" if a["sha"].startswith("6f85a640a97c") else ""),
                      f"`{short_rid(a['rid'])}`", f"{e['MC']['mean']:.1f} ({e['MC']['n']})",
                      f"{e['maths']['mean']:.0f} ({e['maths']['n']})", f"{sec['MC']['mean']:.2f}",
                      f"{sec['maths']['mean']:.1f}", f"{e['maths']['sum'] / (e['MC']['sum'] + e['maths']['sum']) * 100:.1f} %"])
        out[a["rid"]]["per_type"] = e
    md += ["### Table C2. Energy per item type (Σ per-item app values, same runs)\n",
           C.md_table(["model", "version", "run_id", "mean J per MC item (n)", "mean J per maths item (n)",
                       "mean s per MC item", "mean s per maths item", "maths share of item energy"], rows2),
           "\nSource: `energy_j_current_integral` and `wall_s` of the rows in `results/raw/<run_id>.jsonl`. MC answers "
           f"are at most {mc_tok_max} output tokens in these runs, maths answers are chain-of-thought up to 512 tokens, so maths dominates the energy of a "
           "30-item run. The 30-item mix (9 MC, 21 maths) is not the mix of the 810-item set, so J per item depends on "
           "this mix.\n",
           "iOS: there is no energy figure. iOS gives apps no current or power reading; the app records only "
           "`thermal_state` and `battery_level` (5 % steps), so the iPhone runs report thermal state only (Table B1).\n"]
    NUM["energy"] = {k: {kk: vv for kk, vv in v.items() if kk not in ("per_type",)} for k, v in out.items()}
    return "\n".join(md), out, (fac_lo, fac_hi, rmin, rmax, len(bias))


def _acc(k, n):
    lo, hi = C.wilson(k, n)
    return f"{100 * (k / n):.1f} [{100 * lo:.1f}, {100 * hi:.1f}]"  # same rounding as common.pct


# =============================================================================== figures

STOCK_DX = 0.12  # x shift (BPW) of the unconnected stock Q4_K_M marker in Figure 1


def fig_speed_vs_bpw(by_model, L):
    plt = C.apply_style()
    fig, axes = plt.subplots(1, 3, figsize=(11.5, 3.9))
    panels = [("pp", "Android llama-bench pp128 (tok/s)", "a  OUKITEL C51, prompt processing (pp128)"),
              ("tg", "Android llama-bench tg64 (tok/s)", "b  OUKITEL C51, generation (tg64)")]
    for ax, (key, ylab, title) in zip(axes[:2], panels):
        for m in C.MODELS:
            d = by_model.get(m, {})
            # Phi-4-mini and Qwen3.5 4B overlap at Q2_K-imml in panel a: the same fixed x offset as in panel c is used
            # at Q2_K-imml in panels a and b (W1 fix FN2; stated in the caption)
            pts = sorted(((C.bpw_for(m, t)["bpw"] + (PANEL_C_DX.get(m, 0.0) if t == "Q2_K-imml" else 0.0),
                           d[t][key]["tps"], d[t][key]["sd"], t, d[t][key]["ambiguous"])
                          for t in d), key=lambda p: (p[0], H.LADDER_TAGS.index(p[3])))
            # the line joins Q8_0 / F16 and the imatrix ladder only; stock Q4_K_M is an unconnected marker shifted
            # right by STOCK_DX in BPW and drawn on top (W1 fixes S1, S2)
            line = [p for p in pts if p[3] != "Q4_K_M"]
            ax.plot([p[0] for p in line], [p[1] for p in line], color=C.MODEL_COLOR[m], ls=C.MODEL_LINESTYLE[m],
                    lw=1.6, zorder=2, label=C.MODEL_LABEL[m])
            for x, y, sd, t, amb in pts:
                st = t == "Q4_K_M"
                x = x + (STOCK_DX if st else 0)
                ax.errorbar(x, y, yerr=sd, fmt="none", ecolor=C.MODEL_COLOR[m], elinewidth=1, capsize=2, zorder=2)
                ax.plot(x, y, marker=C.VARIANT_MARKER[t], ms=7, mfc="white" if amb else C.MODEL_COLOR[m],
                        mec=C.MODEL_COLOR[m] if amb else ("#222222" if st else "white"),
                        mew=1.8 if amb else (1.0 if st else 0.8), ls="none", zorder=4 if st else 3)
        ax.set_xlabel("bits per weight (BPW)")
        ax.set_ylabel(ylab)
        ax.set_title(title, loc="left")
        ax.set_ylim(bottom=0)
    ax = axes[2]
    for m in C.MODELS:
        pts = []
        for (mm, v), a in L.items():
            if mm != m:
                continue
            # panel c only: Phi-4-mini and Qwen3.5 4B overlap at Q8_0 and at stock Q4_K_M, so they get a small fixed
            # x offset there (W1 fix FS1; stated in the caption)
            dx = PANEL_C_DX.get(m, 0.0) if v in ("Q8_0", "Q4_K_M", "Q2_K-imml") else 0.0
            pts.append((C.bpw_for(m, v)["bpw"] + dx, a["metrics"]["dec_agg"], v, a["resumes"] > 0))
        pts.sort(key=lambda p: (p[0], H.LADDER_TAGS.index(p[2])))
        line = [p for p in pts if p[2] != "Q4_K_M"]
        ax.plot([p[0] for p in line], [p[1] for p in line], color=C.MODEL_COLOR[m], ls=C.MODEL_LINESTYLE[m], lw=1.6,
                label=C.MODEL_LABEL[m], zorder=2)
        for x, y, v, res in pts:
            st = v == "Q4_K_M"
            ax.plot(x + (STOCK_DX if st else 0), y, marker=C.VARIANT_MARKER[v], ms=7,
                    mfc="white" if res else C.MODEL_COLOR[m],
                    mec=C.MODEL_COLOR[m] if res else ("#222222" if st else "white"),
                    mew=1.8 if res else (1.0 if st else 0.8), ls="none", zorder=4 if st else 3)
    ax.set_xlabel("bits per weight (BPW)")
    ax.set_ylabel("iPhone app decode, aggregate (tok/s)")
    ax.set_title("c  iPhone 16 Pro, app decode (30 items)", loc="left")
    ax.set_ylim(bottom=0)
    from matplotlib.lines import Line2D
    h_models = [Line2D([], [], color=C.MODEL_COLOR[m], ls=C.MODEL_LINESTYLE[m], lw=1.6, label=C.MODEL_LABEL[m])
                for m in C.MODELS]
    h_var = [Line2D([], [], color=C.NEUTRAL["ink"], marker=C.VARIANT_MARKER[t], ls="none", ms=6, label=t)
             for t in ["Q8_0", "Q4_K_M", "Q4_K_M-imml", "Q3_K_M-imml", "Q2_K-imml"]]
    h_var[0].set_label("Q8_0 (square)")
    h_var[1].set_label(f"Q4_K_M stock (not joined; +{STOCK_DX} BPW)")
    h_var.append(Line2D([], [], color=C.NEUTRAL["muted"], marker="o", mfc="white", ls="none", ms=6,
                        label="hollow: ambiguous file (a, b) / resumed run (c)"))
    fig.legend(handles=h_models + h_var, loc="lower center", ncol=6, bbox_to_anchor=(0.5, -0.12), frameon=False)
    fig.tight_layout()
    return C.save_fig(fig, "fig_rq1_speed_vs_bpw")


PANEL_C_DX = {"phi-4-mini-instruct": -0.08, "qwen3.5-4b": +0.08}  # BPW offsets: Q2_K-imml in all panels; Q8_0 / stock in (c)
STOCK_DGIB = 0.06  # x shift (GiB) of the unconnected stock Q4_K_M marker in Figure 2


def fig_accuracy_vs_size(acc810):
    plt = C.apply_style()
    fig, ax = plt.subplots(figsize=(7.2, 4.6))
    for m in C.MODELS:
        pts = []
        for v in C.ladder(m):
            a = acc810[(m, v)]
            b = C.bpw_for(m, v)
            pts.append((b["gib"], 100 * a["acc"], 100 * a["lo"], 100 * a["hi"], v, a["n"]))
        pts.sort()
        anc = C.ANCHOR[m]
        partial_anchor = acc810[(m, anc)]["n"] != 810
        # stock Q4_K_M is not joined (W1 fix S1); an anchor measured on fewer items is not joined to the 810-item
        # line (W1 fix FM1): it is joined only to the versions re-scored on the anchor's own items (hollow)
        line = [p for p in pts if p[4] != "Q4_K_M" and not (partial_anchor and p[4] == anc)]
        ax.plot([p[0] for p in line], [p[1] for p in line], color=C.MODEL_COLOR[m], ls=C.MODEL_LINESTYLE[m], lw=1.6,
                zorder=2)
        if partial_anchor:
            ra = C.get_run(m, anc)
            sub = []
            for v in C.ladder(m):
                if v == anc:
                    continue
                rv = C.get_run(m, v)
                ids = C.common_ids(ra, rv, subset="COMMON810")
                a = C.accuracy(rv, "lenient", ids=ids)
                NUM[f"fig2 {m} {v} on anchor items"] = (a["k"], a["n"], round(100 * a["acc"], 2))
                sub.append((C.bpw_for(m, v)["gib"] + (STOCK_DGIB if v == "Q4_K_M" else 0), 100 * a["acc"], v))
            a0 = acc810[(m, anc)]
            NUM[f"fig2 {m} {anc} anchor"] = (a0["k"], a0["n"], round(100 * a0["acc"], 2))
            sub.sort()
            jl = [q for q in sub if q[2] != "Q4_K_M"] + [(C.bpw_for(m, anc)["gib"], 100 * a0["acc"], anc)]
            ax.plot([q[0] for q in jl], [q[1] for q in jl], color=C.MODEL_COLOR[m], ls=":", lw=1.2, zorder=2)
            for x, y, v in sub:
                ax.plot(x, y, marker=C.VARIANT_MARKER[v], ms=6, mfc="white", mec=C.MODEL_COLOR[m], mew=1.2,
                        ls="none", zorder=3)
        for x, y, lo, hi, v, n in pts:
            if v == "Q4_K_M":
                x = x + STOCK_DGIB
            ax.errorbar(x, y, yerr=[[y - lo], [hi - y]], fmt="none", ecolor=C.MODEL_COLOR[m], elinewidth=1, capsize=2)
            partial = n != 810
            ax.plot(x, y, marker=C.VARIANT_MARKER[v], ms=7, mfc="white" if partial else C.MODEL_COLOR[m],
                    mec=C.MODEL_COLOR[m] if partial else "white", mew=1.4 if partial else 0.8, ls="none", zorder=3)
        xe, ye = pts[-1][0], pts[-1][1]
        off, ha = ((0, 11), "center") if m == "qwen3.5-2b" else ((7, 0), "left")
        ax.annotate(C.MODEL_LABEL[m], (xe, ye), xytext=off, textcoords="offset points", va="center", ha=ha,
                    fontsize=8, color=C.NEUTRAL["ink"])
    from matplotlib.lines import Line2D
    h = [Line2D([], [], color=C.MODEL_COLOR[m], ls=C.MODEL_LINESTYLE[m], lw=1.6, label=C.MODEL_LABEL[m]) for m in C.MODELS]
    h += [Line2D([], [], color=C.NEUTRAL["ink"], marker=C.VARIANT_MARKER[t], ls="none", ms=6,
                 label={"F16": "anchor (F16 / Q8_0)", "Q4_K_M": f"Q4_K_M stock (not joined; +{STOCK_DGIB} GiB)"}.get(t, t)) for t in ["F16", "Q4_K_M", "Q4_K_M-imml", "Q3_K_M-imml",
                                                                          "Q2_K-imml"]]
    h.append(Line2D([], [], color=C.NEUTRAL["muted"], marker="s", mfc="white", ls=":", ms=6,
                    label="hollow + dotted: Qwen3.5 4B on the anchor's 716 items"))
    ax.legend(handles=h, loc="lower right", ncol=2, fontsize=7.5)
    ax.set_xlabel("weights size (GiB, tensor bytes)")
    ax.set_ylabel("Mac accuracy on COMMON810 (%, lenient)")
    ax.set_xlim(0, max(C.bpw_for(m, C.ANCHOR[m])["gib"] for m in C.MODELS) + 0.9)
    ax.set_ylim(0, 100)
    fig.tight_layout()
    return C.save_fig(fig, "fig_rq1_accuracy_vs_size")


def fig_energy(E, fac):
    plt = C.apply_style()
    recs = [r for r in E.values() if not r["spike"]]
    recs.sort(key=lambda r: C.MODELS.index(r["model"]))
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.4), sharey=True)
    ys = list(range(len(recs)))[::-1]
    for ax, key, rng, title, xl in [
            (axes[0], "jpi", "jpi_range", "a  Energy per item (items-only integral)", "J per item"),
            (axes[1], "jpc", "jpc_range", "b  Energy per correct answer (30 phone items)", "J per correct answer")]:
        for y, r in zip(ys, recs):
            col = C.MODEL_COLOR[r["model"]]
            if key == "jpc":
                lo, hi = r["jpc_samp"]
                ax.plot([lo, hi if hi else ax.get_xlim()[1]], [y, y], color=col, lw=1, alpha=0.9, zorder=1)
                ax.plot([lo, lo], [y - 0.12, y + 0.12], color=col, lw=1)
                if hi:
                    ax.plot([hi, hi], [y - 0.12, y + 0.12], color=col, lw=1)
            a, b = r[rng]
            ax.plot([a, b], [y, y], color=col, lw=6, alpha=0.45, solid_capstyle="butt", zorder=2)
            ax.plot(r[key], y, marker="o", ms=7, color=col, mec="white", mew=0.8, zorder=3)
            ax.annotate(f"{r[key]:,.0f}", (r[key], y), xytext=(0, 7), textcoords="offset points", ha="center",
                        fontsize=7.5, color=C.NEUTRAL["ink"])
        ax.set_title(title, loc="left")
        ax.set_xlabel(xl + " (J)")
        ax.set_xlim(left=0)
        ax.grid(axis="y", visible=False)
    axes[0].set_yticks(ys)
    axes[0].set_yticklabels([f"{C.MODEL_LABEL[r['model']]}\n(k = {r['k']}/30)" for r in recs])
    from matplotlib.lines import Line2D
    h = [Line2D([], [], color=C.NEUTRAL["muted"], marker="o", ls="none", ms=6, label="current integral (point)"),
         Line2D([], [], color=C.NEUTRAL["muted"], lw=6, alpha=0.45,
                label=f"method-bias range (integral ×1 to ×{fac[1]:.3f})"),
         Line2D([], [], color=C.NEUTRAL["muted"], lw=1, label="sampling range of k/30 (Wilson 95 %), panel b")]
    fig.legend(handles=h, loc="lower center", ncol=3, bbox_to_anchor=(0.5, -0.1), frameon=False)
    fig.tight_layout()
    return C.save_fig(fig, "fig_rq1_energy")


PANEL_C_MARKER = {"llama-3.2-1b-instruct": "o", "qwen3.5-2b": "s", "gemma-4-e2b-it": "^",
                  "phi-4-mini-instruct": "D", "qwen3.5-4b": "v"}


def fig_ios_thermal(L):
    plt = C.apply_style()
    import matplotlib.gridspec as gridspec
    fig = plt.figure(figsize=(12, 7.2))
    gs = gridspec.GridSpec(3, 5, height_ratios=[1.25, 0.7, 1.15], hspace=0.75, wspace=0.32)
    per_item_rows = []
    dec_max = max(r["decode_tps"] for (m, v), a in L.items() if v == "Q4_K_M-imml" for r in a["rows"]
                  if (r.get("output_tokens") or 0) >= 32)
    for j, m in enumerate(C.MODELS):
        a = L[(m, "Q4_K_M-imml")]
        th = H.item_thermal(a)
        col = C.MODEL_COLOR[m]
        ax = fig.add_subplot(gs[0, j])
        xs, ys = [], []
        for i, r in enumerate(a["rows"], 1):
            per_item_rows.append([m, "Q4_K_M-imml", a["rid"], i, r["item_id"], H.item_type(r["item_id"]),
                                  r.get("output_tokens"), r.get("prompt_tokens"), r.get("decode_tps"),
                                  th.get(r["item_id"])])
            if (r.get("output_tokens") or 0) >= 32:
                xs.append(i)
                ys.append(r["decode_tps"])
        ax.plot(xs, ys, color=col, ls=C.MODEL_LINESTYLE[m], lw=1.4, marker="o", ms=4)
        ax.set_ylim(0, dec_max * 1.08)
        ax.set_xlim(0.5, 30.5)
        ax.set_title(f"{C.MODEL_LABEL[m]}", loc="left", fontsize=9)
        if j == 0:
            ax.set_ylabel("decode (tok/s)\nitems with ≥ 32 tokens")
        ax.set_xlabel("item index")
        ax2 = fig.add_subplot(gs[1, j])
        idx = list(range(1, len(a["rows"]) + 1))
        tv = [th.get(r["item_id"]) for r in a["rows"]]
        ax2.step(idx, tv, where="mid", color=col, lw=1.6)
        ax2.set_ylim(-0.3, 3.3)
        ax2.set_yticks([0, 1, 2, 3])
        ax2.set_xlim(0.5, 30.5)
        if j == 0:
            ax2.set_yticklabels(["0 nominal", "1 fair", "2 serious", "3 critical"], fontsize=7)
            ax2.set_ylabel("thermal state\n(max per item)")
        else:
            ax2.set_yticklabels([])
        ax2.set_xlabel("item index")
    # summary: share >= 2 over item samples for every non-resumed ladder run
    ax = fig.add_subplot(gs[2, :])
    vers = ["Q8_0", "Q4_K_M", "Q4_K_M-imml", "Q3_K_M-imml", "Q2_K-imml"]
    off = {m: (k - 2) * 0.13 for k, m in enumerate(C.MODELS)}
    excluded = []
    for (m, v), a in L.items():
        if a["resumes"]:
            excluded.append(f"{C.MODEL_LABEL[m]} {v}")
            continue
        x = vers.index(v) + off[m]
        # version is on the x axis, so the marker shape encodes the MODEL here (second encoding besides colour,
        # W1 fix S7: Gemma green and Qwen3.5 4B purple are close under deuteranopia)
        ax.plot(x, 100 * a["metrics"]["th_ge2_items"], marker=PANEL_C_MARKER[m], ms=7, color=C.MODEL_COLOR[m],
                mec="#222222", mew=0.6, ls="none", clip_on=False)  # values near 100 % not clipped (W1 fix R3-FS2)
    from matplotlib.lines import Line2D
    ax.legend(handles=[Line2D([], [], color=C.MODEL_COLOR[m], marker=PANEL_C_MARKER[m], mec="#222222", mew=0.6,
                              ls="none", ms=6, label=C.MODEL_LABEL[m]) for m in C.MODELS],
              loc="lower right", ncol=5, fontsize=7.5, title="model (colour and marker shape)", title_fontsize=7.5)
    ax.set_xticks(range(len(vers)))
    ax.set_xticklabels(vers)
    ax.set_ylim(50, 100)
    ax.set_ylabel("item samples at\nstate ≥ 2 'serious' (%)")
    ax.set_xlabel("version (Q8_0 = anchor for Gemma, Phi, Qwen3.5 4B; stands in for F16 for Llama, Qwen3.5 2B)")
    ax.set_title("c  Share of item samples at thermal state ≥ 2, every non-resumed iPhone ladder run", loc="left")
    fig.text(0.02, 0.985, "a  Decode rate per item (item index = execution order), Q4_K_M-imml runs", fontsize=10, va="top")
    fig.text(0.02, 0.605, "b  Thermal state per item (same runs)", fontsize=10, va="top")
    C.write_csv(os.path.join(OUT, "rq1_ios_items.csv"),
                ["model", "variant", "run_id", "index", "item_id", "type", "output_tokens", "prompt_tokens", "decode_tps",
                 "thermal_state_max"], per_item_rows)
    return C.save_fig(fig, "fig_rq1_ios_thermal"), excluded


# =============================================================================== main

def main():
    n_acc, n_app = checks()
    text_a, acc810 = table_a()
    text_b1, app_csv, L = ios_tables()
    text_b3, apps = android_tables(app_csv)
    C.write_csv(os.path.join(OUT, "rq1_app_runs.csv"),
                ["platform", "model", "variant", "run_id", "plan", "mode", "power", "resumes", "prefill_agg_tps",
                 "decode_agg_tps", "decode_mean_tps", "ttft_median_ms", "s_per_MC_item_mean", "s_per_maths_item_mean",
                 "sum_item_wall_min", "ios_phys_footprint_peak_mib", "android_vmrss_peak_mib",
                 "android_rssanon_peak_mib", "thermal_max", "thermal_share_ge2_item_samples",
                 "thermal_share_ge2_from_baseline", "decode_first_ge32", "decode_last_ge32", "k_correct", "n_items",
                 "flips_vs_mac", "identical_texts_vs_mac", "n_common_vs_mac", "source"], app_csv)
    text_b4, by_model = bench_table()
    text_b6, gap = device_gap(L, apps)
    text_b7, mac_speed = mac_speed_table()
    text_c, E, fac = energy_table(apps)
    figs = {}
    figs["speed"] = fig_speed_vs_bpw(by_model, L)
    figs["acc"] = fig_accuracy_vs_size(acc810)
    figs["energy"] = fig_energy(E, fac)
    figs["thermal"], excluded = fig_ios_thermal(L)

    # ---------------------------------------------------------------- numbers for the findings
    lb = H.ladder_bench()
    pp_ratio = {m: (lb[(m, "Q3_K_M-imml")]["pp"]["tps"] / lb[(m, "Q4_K_M-imml")]["pp"]["tps"],
                    lb[(m, "Q2_K-imml")]["pp"]["tps"] / lb[(m, "Q4_K_M-imml")]["pp"]["tps"],
                    lb[(m, "Q2_K-imml")]["tg"]["tps"] / lb[(m, "Q4_K_M-imml")]["tg"]["tps"]) for m in C.MODELS}
    NUM["pp_tg_ratio_vs_imml"] = pp_ratio
    q3 = [v[0] for v in pp_ratio.values()]
    q2 = [v[1] for v in pp_ratio.values()]
    tg2 = [v[2] for v in pp_ratio.values()]
    gem = (C.bpw_for("gemma-4-e2b-it", "Q4_K_M"), C.bpw_for("gemma-4-e2b-it", "Q2_K-imml"))
    oth = {m: 1 - C.bpw_for(m, "Q2_K-imml")["tensor_bytes"] / C.bpw_for(m, "Q4_K_M")["tensor_bytes"]
           for m in C.MODELS if m != "gemma-4-e2b-it"}
    gem_shrink = 1 - gem[1]["tensor_bytes"] / gem[0]["tensor_bytes"]
    NUM["size_shrink_q4_to_q2"] = dict(gemma=gem_shrink, others=oth)
    ios_nonres = [a for a in L.values() if not a["resumes"]]
    sh = [a["metrics"]["th_ge2_items"] for a in ios_nonres]
    maxes = {a["metrics"]["th_max"] for a in L.values()}
    drops = [H.decode_drift(a)["drop"] for a in ios_nonres]
    NUM["ios_thermal"] = dict(n_runs=len(ios_nonres), share_min=min(sh), share_max=max(sh),
                              share_median=statistics.median(sh), max_states=sorted(maxes), drop_min=min(drops),
                              drop_max=max(drops))
    dec_rec = [r for r in E.values() if not r["spike"]]
    jpi = {r["model"]: r["jpi"] for r in dec_rec}
    pw = {r["model"]: r["P_items"] for r in dec_rec}
    NUM["items_mean_power_W"] = pw
    jpc = {r["model"]: r["jpc"] for r in dec_rec}
    NUM["jpi"], NUM["jpc"] = jpi, jpc
    ident = []
    for a in L.values():
        tw = H.mac_twin(a)
        if tw and tw[0].backend.startswith("Metal"):
            ident.append(H.identity(a, tw[0]))
    NUM["ios_identity_metal"] = dict(pairs=len(ident), flips=sum(i["flips"] for i in ident),
                                     items=sum(i["n"] for i in ident), same=sum(i["same_text"] for i in ident))
    # accuracy span
    a810 = {m: {v: acc810[(m, v)] for v in C.ladder(m)} for m in C.MODELS}
    NUM["acc810"] = {m: {v: dict(k=x["k"], n=x["n"], acc=x["acc"], lo=x["lo"], hi=x["hi"]) for v, x in d.items()}
                     for m, d in a810.items()}
    # Pareto-style reading: smallest file within each model whose 810-accuracy point estimate is >= anchor's lower CI?
    # (descriptive only; tests are in RQ2)

    def acc_s(m, v):
        x = a810[m][v]
        return f"{100 * x['acc']:.1f} [{100 * x['lo']:.1f}, {100 * x['hi']:.1f}]"

    anchors = {m: 100 * a810[m][C.ANCHOR[m]]["acc"] for m in C.MODELS}
    anchor_spread = max(anchors.values()) - min(anchors.values())
    # within-model comparisons on the items each model's anchor completed (COMMON810; 716 for the Qwen3.5 4B anchor)
    def acc_on_anchor_ids(m, v):
        ids = C.common_ids(C.anchor_run(m), C.get_run(m, v), subset="COMMON810")
        return C.accuracy(C.get_run(m, v), "lenient", ids=ids)["acc"]
    within = {m: 100 * (max(acc_on_anchor_ids(m, v) for v in C.ladder(m)[:4])
                        - min(acc_on_anchor_ids(m, v) for v in C.ladder(m)[:4])) for m in C.MODELS}
    q2gap = {m: 100 * (acc_on_anchor_ids(m, C.ANCHOR[m]) - acc_on_anchor_ids(m, "Q2_K-imml")) for m in C.MODELS}
    lowest = {m: min(C.ladder(m), key=lambda v: a810[m][v]["acc"]) for m in C.MODELS}
    if any(v != "Q2_K-imml" for v in lowest.values()):
        raise ValueError(f"finding 1 wording needs Q2_K-imml lowest everywhere: {lowest}")
    # W1 fix S1/S8: the spread on the 716 items every anchor completed (the Qwen3.5 4B anchor lacks MGSM th/bn/sw)
    ids716 = C.common_ids(*[C.anchor_run(m) for m in C.MODELS], subset="COMMON810")
    anchors716 = {}
    for m in C.MODELS:
        x = C.accuracy(C.anchor_run(m), "lenient", ids=ids716)
        lo_, hi_ = C.wilson(x["k"], x["n"])
        anchors716[m] = dict(k=x["k"], n=x["n"], acc=100 * x["acc"], lo=100 * lo_, hi=100 * hi_)
    spread716 = max(a["acc"] for a in anchors716.values()) - min(a["acc"] for a in anchors716.values())
    NUM["finding1"] = dict(anchors=anchors, anchor_spread=anchor_spread, within_anchor_to_q3=within, q2_gap=q2gap,
                           anchors_716=anchors716, anchor_spread_716=spread716, n_716=len(ids716))
    ii = NUM["ios_identity_metal"]
    eb = NUM["energy_bias"]
    order_jpi = sorted(jpi, key=jpi.get)
    llq = lb[("llama-3.2-1b-instruct", "Q4_K_M")]["pp"]["ambiguous"]
    # W2 fix R5-SF4 / R5-SF2 (overclaim, completeness): exact mode / power counts instead of 'most' / 'mostly'
    nr_modes = {a["metrics"]["mode"] for a in ios_nonres}
    nr_onb = [a for a in ios_nonres if (a["metrics"]["on_battery_share"] or 0) > 0]
    assert nr_modes == {"test"}, nr_modes
    gap_modes = {g["ios_mode"] for g in gap.values()}
    gap_onb = [m for m, g in gap.items() if (g["ios_onb"] or 0) > 0]
    assert gap_modes == {"test"}, gap_modes
    gap_pw = (f"all {len(gap)} iPhone runs were in test mode ({len(gap) - len(gap_onb)} on USB power throughout"
              + "".join(f", the {C.MODEL_LABEL[m]} one on battery in {100 * gap[m]['ios_onb']:.0f} % of its samples"
                        for m in gap_onb) + ")")
    findings = [
        # 1 accuracy
        f"**On the Mac, the choice of model moves accuracy more than the choice of version down to Q3_K_M-imml; "
        f"Q2_K-imml is the least accurate version of every model.** On the {len(ids716)} COMMON810 items that every "
        f"anchor completed (the Qwen3.5 4B anchor has no MGSM th, bn, sw), the anchors score "
        + ", ".join(f"{C.MODEL_LABEL[m]} {anchors716[m]['acc']:.1f}" for m in C.MODELS)
        + f" % (lenient), a spread of {spread716:.1f} points (on each anchor's own items: "
        f"{acc_s('llama-3.2-1b-instruct', 'F16')} for Llama 3.2 1B F16, n = 810, to {acc_s('qwen3.5-4b', 'Q8_0-cpu')} "
        f"for Qwen3.5 4B Q8_0 on the Mac CPU, n = {a810['qwen3.5-4b']['Q8_0-cpu']['n']}; these two ends use different "
        f"item sets); "
        f"within one model, the anchor, Q4_K_M, Q4_K_M-imml and Q3_K_M-imml lie within {min(within.values()):.1f}–"
        f"{max(within.values()):.1f} points of each other (on the items the anchor completed; "
        + ", ".join(f"{C.MODEL_LABEL[m]} {within[m]:.1f}" for m in C.MODELS)
        + f"). Q2_K-imml is {min(q2gap.values()):.1f}–{max(q2gap.values()):.1f} points below the anchor ("
        + ", ".join(f"{C.MODEL_LABEL[m]} {q2gap[m]:.1f}" for m in C.MODELS)
        + "; Table A2; `results/quant/acc/mac-<model>-<version>{,-mc|-math30}.jsonl`). These are point estimates; the "
        "paired tests against the anchor (McNemar, Holm) are in RQ2.",
        # 2 speed on android
        f"**On the OUKITEL C51 CPU, Q3_K_M and Q2_K are slower at prompt processing, not faster.** llama-bench pp128 "
        f"relative to Q4_K_M-imml is ×{min(q3):.2f}–×{max(q3):.2f} at Q3_K_M-imml and ×{min(q2):.2f}–×{max(q2):.2f} "
        f"at Q2_K-imml across the 5 models, while tg64 is only ×{min(tg2):.2f}–×{max(tg2):.2f} at Q2_K-imml (Table B4; "
        f"`results/speed/20261205-222015-b.md`, `20261205-152925-b.md`, `20261205-153642-b.md`, `20261206-141210-b.md`, "
        f"`20261206-142305-b.md`). Gemma 4 E2B's weights shrink only {100 * gem_shrink:.1f} % from Q4_K_M to Q2_K-imml "
        f"(others {100 * min(oth.values()):.1f}–{100 * max(oth.values()):.1f} %; GGUF headers / quantize logs).",
        # 3 device gap
        f"**The iPhone 16 Pro decodes {min(g['ratio'] for g in gap.values()):.1f}–{max(g['ratio'] for g in gap.values()):.1f}× "
        f"faster than the OUKITEL C51 on the same Q4_K_M-imml file** (sustained 30-item app rates, one run per phone "
        f"and model; {gap_pw} and at thermal state ≥ 2 for most items, the OUKITEL ran "
        f"unplugged; the generated texts and token counts differ between the Metal and CPU runs; aggregate decode "
        + ", ".join(f"{C.MODEL_LABEL[m]} {g['ios_dec']:.1f} vs {g['and_dec']:.1f} tok/s" for m, g in gap.items())
        + "; Table B6; runs: iPhone " + ", ".join(f"`{g['ios_run'][:15]}`" for g in gap.values()) + "; OUKITEL "
        + ", ".join(f"`{g['and_run'][:15]}`" for g in gap.values())
        + " in `results/raw/<run_id>.jsonl` and `results/app_inbox/<run_id>.*`, full ids in `rq1_app_runs.csv`). On the iPhone, a file scores almost "
        f"exactly as on the Mac Metal run: {ii['flips']} flips in {ii['items']} items over "
        f"{ii['pairs']} Metal-vs-Metal ladder pairs, with {ii['same']} identical texts (Table B1).",
        # 4 thermal
        f"**Every non-resumed iPhone ladder run reached `thermalState` 2 ('serious') and none reached 3.** Only the OS "
        f"thermal state was recorded (no temperature or clock), so this is a reported state, not a measured "
        f"throttling mechanism; all {len(ios_nonres)} non-resumed ladder runs were in test mode, which allows charging "
        f"and may add heat ({len(ios_nonres) - len(nr_onb)} on USB power throughout, {len(nr_onb)} partly or wholly on "
        f"battery; Table B1 power column). Over the "
        f"{len(ios_nonres)} non-resumed ladder runs, {100 * min(sh):.1f}–{100 * max(sh):.1f} % (median "
        f"{100 * statistics.median(sh):.1f} %) of the item samples were at state ≥ 2, and decode fell by "
        f"{100 * min(drops):.0f}–{100 * max(drops):.0f} % from the first to the last item with ≥ 32 output tokens (a "
        f"drop that also includes a longer prompt; Table B1, Figure 4; `results/app_inbox/*-ios-*.samples.jsonl`).",
        # 5 energy
        f"**Energy per item at Q4_K_M-imml on the OUKITEL ranges from {min(jpi.values()):.0f} J to "
        f"{max(jpi.values()):.0f} J: " + ", ".join(f"{C.MODEL_LABEL[m]} {jpi[m]:.0f} J" for m in order_jpi)
        + f"** (items-only current integral ÷ 30; Table C1; `results/app_inbox/<run>.samples.jsonl`). Mean power over "
        f"the item samples is {min(pw.values()):.2f}–{max(pw.values()):.2f} W in all five runs, so the energy per item "
        f"follows the time spent per item (energy = mean power × time). The gauge "
        f"cross-check suggests the integral reads {100 * -eb['r_max']:.1f}–{100 * -eb['r_min']:.1f} % low "
        f"({eb['n_runs']} runs), so the true values may be up to ×{eb['factor_hi']:.3f} higher (×{eb['factor_lo']:.3f}–×{eb['factor_hi']:.3f} if the "
        f"gauge is right). This range is a consistency check, not a correction: it scales with the true battery "
        f"capacity, which was not measured (the gauge uses the nominal {C.BL.BATTERY_MAH:,} mAh; a capacity about 10 % "
        f"below nominal would remove most of it). There is one unplugged 30-item run per model, and the phone's charge "
        f"counter is unusable for most runs (it sits at its 1 µAh floor; handoff §4). "
        f"Per correct answer: " + ", ".join(f"{C.MODEL_LABEL[m]} {jpc[m]:,.0f} J" for m in order_jpi)
        + " — with only 30 items, these ratios have wide sampling ranges (Table C1).",
    ]
    NUM["findings_inputs"] = dict(q3=(min(q3), max(q3)), q2=(min(q2), max(q2)), tg2=(min(tg2), max(tg2)))

    # ---------------------------------------------------------------- markdown
    q4i = [L[(m, "Q4_K_M-imml")] for m in C.MODELS]
    mc_rows = [(i, r) for a in q4i for i, r in enumerate(a["rows"], 1) if H.item_type(r["item_id"]) == "MC"]
    if sorted({i for i, _ in mc_rows}) != list(range(1, 10)):
        raise ValueError("Figure 4 caption assumes the MC items are items 1-9")
    ios_mc_tok = (min(r["output_tokens"] for _, r in mc_rows), max(r["output_tokens"] for _, r in mc_rows))
    capf = {}
    capf["speed"] = (
        "**Figure 1** (`results/figures/final/fig_rq1_speed_vs_bpw.png`, `.pdf`): speed against bits per weight. (a) "
        "llama-bench pp128 and (b) tg64 on the OUKITEL C51 (mean ± sd of `-r 3`, one sweep per model; n = "
        f"{sum(len(d) for d in by_model.values())} files: 5 ladder steps of Llama 3.2 1B and Qwen3.5 2B including "
        "Q8_0, 4 of Gemma 4 E2B, Phi-4-mini and Qwen3.5 4B; the Phi Q8_0 `-lm none` row is left out). In every panel "
        "the line joins Q8_0 (where measured) and the imatrix ladder Q4_K_M-imml → Q3_K_M-imml → Q2_K-imml; stock "
        f"Q4_K_M (downward triangle, dark edge) is not joined and is drawn {STOCK_DX} BPW to the right of its true "
        "BPW (it has the same BPW as Q4_K_M-imml) so that it is not hidden. The hollow Llama "
        "3.2 1B Q4_K_M triangle in (a) and (b) is the ambiguous, probably-spike file. (c) iPhone 16 Pro app decode (aggregate = Σ tokens "
        "÷ Σ generation time; n = 25 ladder runs of 30 items; hollow = resumed run: Phi-4-mini Q4_K_M, Gemma 4 E2B "
        "Q8_0, Qwen3.5 4B Q8_0). Phi-4-mini and Qwen3.5 4B overlap at Q2_K-imml (BPW "
        f"{C.bpw_for('phi-4-mini-instruct', 'Q2_K-imml')['bpw']:.4f} and {C.bpw_for('qwen3.5-4b', 'Q2_K-imml')['bpw']:.4f}; all panels) and, in "
        "(c), also at Q8_0 and at stock Q4_K_M, so their points there are shifted by −0.08 BPW (Phi-4-mini) and "
        "+0.08 BPW (Qwen3.5 4B). BPW = 8 × tensor bytes ÷ parameters (Q4_K_M and Q4_K_M-imml share one BPW). Sources: "
        "`results/speed/20261205-222015-b.md`, `20261205-152925-b.md`, `20261205-153642-b.md`, `20261206-141210-b.md`, "
        "`20261206-142305-b.md`; `results/raw/2026*-ios-*.jsonl` (Table B1 runs); BPW from `rq1_llama_bench.csv` / "
        "`inventory_bpw.csv` sources.")
    capf["acc"] = (
        "**Figure 2** (`fig_rq1_accuracy_vs_size`): Mac accuracy (lenient, Wilson 95 % CI) on COMMON810 against "
        "weights size (tensor bytes, GiB) for the 25 core-ladder versions; n = 810 items per filled point. The "
        "Qwen3.5 4B anchor has only 716 of the 810 items (no MGSM th, bn, sw), so it is drawn hollow and is **not** "
        "joined to the Qwen3.5 4B 810-item line; it is joined (dotted line) only to hollow points that re-score the "
        "Qwen3.5 4B versions on the same 716 items (no CI drawn for these; values in `rq1_numbers.json`, keys "
        "'fig2 qwen3.5-4b …'), so the dotted line is like-for-like, and the Qwen3.5 4B 810-item line (its model line "
        "style, dash-dot-dot, as in the legend) is not joined to the anchor. Anchors: F16 (Llama 3.2 1B, Qwen3.5 2B), Q8_0 (Phi-4-mini), Q8_0 on the Mac CPU "
        "(Gemma 4 E2B, Qwen3.5 4B). Each line joins the anchor and the imatrix ladder (Q4_K_M-imml, Q3_K_M-imml, "
        f"Q2_K-imml); stock Q4_K_M (downward triangle) is not joined and is drawn {STOCK_DGIB} GiB to the right of "
        "its true size (equal to Q4_K_M-imml). Gemma's sizes include its per-layer embeddings. Source: "
        "`results/quant/acc/mac-<model>-<version>{,-mc|-math30}.jsonl`; sizes from GGUF headers or quantize logs "
        "(`inventory_bpw.csv`).")
    capf["energy"] = (
        "**Figure 3** (`fig_rq1_energy`): energy on the OUKITEL C51 at Q4_K_M-imml, one unplugged 30-item app run per "
        "model (n = 5 runs). (a) J per item = items-only current integral ÷ 30; (b) J per correct answer = items-only "
        "integral ÷ correct answers among the 30 items (k shown on the axis). Dot = current integral; thick bar = "
        f"method-bias range from the integral (×1) to ×{fac[1]:.3f} (the integral reads {100 * -fac[3]:.1f}–{100 * -fac[2]:.1f} % "
        f"below the battery gauge in the {fac[4]} runs with a ≥ 10-point gauge drop); thin line in (b) = sampling "
        "range from the Wilson 95 % CI of k/30. Sources: `results/app_inbox/20261205-193403-…`, `20261202-120320-…`, "
        "`20261206-120435-…`, `20261205-131444-…`, `20261206-130424-…` `.samples.jsonl` and `.meta.json`; "
        "`results/raw/<same run>.jsonl`.")
    capf["thermal"] = (
        "**Figure 4** (`fig_rq1_ios_thermal`): iPhone 16 Pro thermal behaviour. (a) Per-item decode rate "
        "(`decode_tps`) of the items with ≥ 32 output tokens and (b) the maximum `thermal_state` among the samples "
        "tagged with each item, in execution order, for the 5 Q4_K_M-imml ladder runs (30 items each; items 1–9 are MC "
        f"answers of {ios_mc_tok[0] if ios_mc_tok[0] == ios_mc_tok[1] else f'{ios_mc_tok[0]}–{ios_mc_tok[1]}'} output tokens "
        "and are not shown in a). (c) Share of item samples at state ≥ 2 for the "
        f"{len(ios_nonres)} non-resumed ladder runs; the 3 resumed runs ({', '.join(excluded)}) are left out because "
        "their samples span the interruption; in (c) the version is on the x axis and each model has its own colour and marker shape (circle Llama 3.2 1B, square Qwen3.5 2B, up-triangle Gemma 4 E2B, diamond Phi-4-mini, down-triangle Qwen3.5 4B). Items differ in prompt length and language, so (a) mixes the thermal state with "
        "item content. Sources: `results/raw/2026*-ios-*.jsonl` and `results/app_inbox/2026*-ios-*.samples.jsonl` (Table "
        "B1 runs); per-item values in `rq1_ios_items.csv`.")

    md = ["# RQ1 — Accuracy and efficiency per model × version × device\n",
          "Generated by `scripts/analysis/final/rq1.py` (helpers `rq1_helpers.py`, shared `common.py`); do not edit by "
          "hand. Paths are relative to `fyp-bench/`. Accuracy comes from the Mac (decision F1); the phones give speed, "
          "memory, thermal and energy, and their 30-item accuracy is used only to identify runs and check identity with "
          "the Mac. Re-scoring check: every stored `correct` was reproduced by the frozen scorer `bench/score.py` "
          f"({n_acc:,} accuracy rows, {n_app:,} app rows, 0 mismatches).\n",
          "## Findings\n"]
    md += [f"{i}. {t}" for i, t in enumerate(findings, 1)]
    md.append("")
    md.append("## 1. Mac accuracy\n")
    md.append(text_a)
    md.append("\n## 2. Speed, memory, thermal: phones, and Mac harness timing\n")
    md.append(text_b1)
    md.append(text_b3)
    md.append(text_b4)
    md.append(text_b6)
    md.append(text_b7)
    md.append(coverage_table())
    md.append("\n## 3. Energy (Android only)\n")
    md.append(text_c)
    md.append("\n## 4. Figures\n")
    for k, p in (("speed", "fig_rq1_speed_vs_bpw"), ("acc", "fig_rq1_accuracy_vs_size"), ("energy", "fig_rq1_energy"),
                 ("thermal", "fig_rq1_ios_thermal")):
        md.append(f"![{p}](../../figures/final/{p}.png)\n")
        md.append(capf[k] + "\n")
    md.append("## Limitations of this section\n")
    lim = [
        "Phone accuracy comes from 30-item runs (9 MC + 21 maths). It identifies runs and checks identity with the "
        "Mac; a Wilson 95 % interval on k/30 is about ±17 points wide, so it is never a capability result. All "
        "capability claims use the Mac runs.",
        "The Qwen3.5 4B anchor (Q8_0, Mac CPU) has maths for 116 of 210 items (no MGSM th, bn, sw), so its COMMON810 "
        "accuracy is on 716 items; the Gemma 4 E2B and Qwen3.5 4B anchors ran on the Mac CPU while their other versions "
        "ran on Metal.",
        "Accuracy uses a 512-token output cap; Table A3 shows the strict and capped = wrong rules next to the lenient "
        "one. The Q2_K-imml maths numbers depend on the rule.",
        "llama-bench rows are single sweeps of `-r 3` with the phone on USB. Repeats of the same file in different "
        f"sweeps differ by up to {100 * NUM['bench_repeat_max_spread']:.1f} % (Table B5). The "
        "Llama 3.2 1B Q4_K_M row is probably the bartowski spike file, not the ladder file (unresolved; ledger d2). No "
        "F16 anchor and no Gemma or Qwen3.5 4B Q8_0 file was benchmarked on the OUKITEL; Phi-4-mini Q8_0 only with "
        "`-lm none`, which is unstable.",
        "iPhone speeds come from app rows only (no iPhone or Mac llama-bench files exist). The iPhone ladder ran in "
        "test mode; some 2026-12-04 runs ran on battery anyway. Three resumed ladder runs (four with the 810-item "
        "cross-device run) give no valid wall time or thermal figures. Decode drift compares two different items (longer prompt later), so it is not a pure thermal "
        "effect.",
        "Energy exists only for one Android version per model (Q4_K_M-imml, plus the October stock spike-file run of "
        "Llama). It rests on the phone's current sensor with its own calibration per run; the gauge cross-check uses a "
        "nominal 5,150 mAh capacity that was not measured. iOS gives no energy figure.",
        "J per item and J per correct depend on the 30-item mix (21 of 30 are chain-of-thought maths items), not on "
        "the 810-item mix. J per correct rests on k between "
        f"{min(r['k'] for r in E.values())} and {max(r['k'] for r in E.values())} correct answers out of 30.",
        "Memory: iOS `phys_footprint` and Android VmRSS measure different things and are never compared; peak values "
        "are from the first `baseline` sample on.",
        "Coverage is uneven (Table B8): Android app metrics (seconds per item, memory, thermal) and energy exist only "
        "for Q4_K_M and Q4_K_M-imml; Q8_0, Q3_K_M-imml and Q2_K-imml have only llama-bench speed on the OUKITEL.",
        "Mac timing (Table B7) is a by-product of the accuracy harness, not a controlled benchmark; it is reported for "
        "completeness and used only to compare versions within one model and backend. The Mac harness records no memory, "
        "energy or thermal data (its rows carry only token counts, ttft_ms, prefill_tps, decode_tps and wall_s), so the "
        "Mac contributes accuracy and harness timing only.",
    ]
    md += [f"- {x}" for x in lim]
    md.append("")
    text = "\n".join(md)
    C.write_text(os.path.join(OUT, "rq1_efficiency.md"), text)
    C.write_text(os.path.join(OUT, "rq1_numbers.json"), json.dumps(NUM, indent=1, default=str, sort_keys=True))
    print("wrote", os.path.join(OUT, "rq1_efficiency.md"))
    for k, v in figs.items():
        print("fig", v)
    print(json.dumps({k: NUM[k] for k in ("rescore", "energy_bias", "ios_thermal", "ios_identity_metal",
                                          "pp_tg_ratio_vs_imml", "size_shrink_q4_to_q2", "jpi", "jpc")},
                     indent=1, default=str))
    for i, t in enumerate(findings, 1):
        print(i, t, "\n")


if __name__ == "__main__":
    main()
