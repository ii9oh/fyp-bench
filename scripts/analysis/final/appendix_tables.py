#!/usr/bin/env python3
"""Appendix C tables (Tables C.3 onwards) for the dissertation, generated from the verified CSVs.

Run from fyp-bench/ with
    ~/myenv/bin/python3 scripts/analysis/final/appendix_tables.py                      # print the Markdown block
    ~/myenv/bin/python3 scripts/analysis/final/appendix_tables.py --write-into FILE    # replace the marked block
    ~/myenv/bin/python3 scripts/analysis/final/appendix_tables.py --check FILE         # exit 1 if FILE differs

FILE is the thesis appendix (FYP Guide/thesis/appendices.md). Only the text between the two marker lines
BEGIN_MARK and END_MARK is generated; everything else in FILE is hand-written and left untouched.

Inputs (read-only): results/analysis/master_final/*.csv (written by run_all.sh) and results/analysis/rq4/out/*.csv
(written by scripts/analysis/rq4/analyse.py). One exception: the Mac harness timings of Table C.18 (and the Mac cost
cells of the guidance table) are recomputed at full precision from the stored rows of results/quant/acc/mac-*.jsonl
through common.runs() (read-only), because rq1_mac_speed.csv keeps only three decimals and printing two decimals from
it would round twice; the recomputed values are checked against the CSV. The script never reads raw, app_inbox, speed
or logs directly, never runs a model, llama.cpp binary, adb, xcrun or flutter, and writes nothing under results/.

Rounding rule (to match MASTER_ANALYSIS.md): every accuracy, Δ, Wilson and Newcombe interval and McNemar p is
recomputed from the integer counts in the CSVs (k, n, b, c) with the frozen helpers in common.py, and the recomputed
value is checked against the CSV value (assertions below). Values printed to one decimal are therefore rounded once,
from full precision, never from a CSV value that was already rounded to two decimals. Measurements without counts
(speed, memory, energy, thermal, RQ4 design-weighted estimates) are printed from the CSV values, which carry full
precision, except (i) the llama-bench columns (two decimals as printed by llama-bench itself; the speed ratios are
recomputed from those printed means) and (ii) the Mac harness timings and the guidance cost cells, which are taken from
the full-precision sources named above instead of the rounded CSV columns.
"""
import argparse
import math
import os
import re
import sys

import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import common as C  # noqa: E402  frozen W1 helpers (wilson, newcombe_paired_ci, mcnemar, holm, fmt_p, labels)
import rq1_helpers as H  # noqa: E402  read-only helpers of rq1.py (item_type)
import statistics  # noqa: E402

ROOT = C.ROOT
MF = os.path.join(ROOT, "results", "analysis", "master_final")
RQ4 = os.path.join(ROOT, "results", "analysis", "rq4", "out")
BEGIN_MARK = "<!-- BEGIN appendix_tables.py output: do not edit by hand; regenerate with --write-into -->"
END_MARK = "<!-- END appendix_tables.py output -->"
MINUS = "−"
FIRST_TABLE = 3  # Tables C.1 and C.2 are hand-written (moved from Chapter 4)

MODELS = C.MODELS
ML = C.MODEL_LABEL
CAPS = ["cap:knowledge", "cap:commonsense", "cap:maths", "cap:multilingual"]
CAP_LABEL = {"cap:knowledge": "knowledge", "cap:commonsense": "commonsense", "cap:maths": "maths",
             "cap:multilingual": "multilingual"}
BENCH = ["bench:mmlu", "bench:arc_challenge", "bench:hellaswag", "bench:gsm8k", "bench:mgsm"]
BENCH_LABEL = {"bench:mmlu": "MMLU", "bench:arc_challenge": "ARC-Challenge", "bench:hellaswag": "HellaSwag",
               "bench:gsm8k": "GSM8K", "bench:mgsm": "MGSM"}
LANGS = ["lang:en", "lang:zh", "lang:ja", "lang:th", "lang:bn", "lang:sw"]
SPIKE_SHA12 = "6f85a640a97c"  # third-party bartowski Q4_K_M file (ledger g, spike row)


# ------------------------------------------------------------------ formatting helpers

def neg(s):
    """Typographic minus for a leading '-' (numbers only; p values keep their 'e-' exponent)."""
    return MINUS + s[1:] if s.startswith("-") else s


def f1(x, d=1):
    if x is None or (isinstance(x, float) and math.isnan(x)):
        return "–"
    return neg(f"{x:.{d}f}")


def sg(x, d=1):
    """Signed, e.g. +3.0 / −4.4."""
    if x is None or (isinstance(x, float) and math.isnan(x)):
        return "–"
    s = f"{x:+.{d}f}"
    if float(s) == 0:  # exact or rounded zero: no sign (as in RQ4_ANALYSIS.md)
        return f"{0:.{d}f}"
    return neg(s)


def thou(x, d=0):
    if x is None or (isinstance(x, float) and math.isnan(x)):
        return "–"
    return neg(f"{x:,.{d}f}")


def pval(p):
    if p is None or (isinstance(p, float) and math.isnan(p)):
        return "–"
    return C.fmt_p(float(p))


def pval_half_up(p):
    """2 significant digits, halves rounded up: the convention of RQ4_ANALYSIS.md (e.g. 0.0625 -> 0.063)."""
    if p is None or (isinstance(p, float) and math.isnan(p)):
        return "–"
    if p < 0.001:
        return C.fmt_p(float(p))
    from decimal import Decimal, ROUND_HALF_UP
    dp = Decimal(repr(float(p)))
    q = Decimal(1).scaleb(dp.adjusted() - 1)
    out = dp.quantize(q, rounding=ROUND_HALF_UP)
    return format(out.normalize(), "f")


def acc_ci(k, n):
    if not n:
        return "–"
    lo, hi = C.wilson(k, n)
    return f"{100 * (k / n):.1f} [{100 * lo:.1f}, {100 * hi:.1f}]"


def vlabel(v):
    return C.variant_label(v)


def table(header, rows):
    out = ["| " + " | ".join(header) + " |", "|" + "|".join("---" for _ in header) + "|"]
    for r in rows:
        assert len(r) == len(header), (header, r)
        out.append("| " + " | ".join(str(c).replace("|", "\\|") for c in r) + " |")
    return "\n".join(out)


def close(a, b, tol):
    return (isinstance(a, float) and math.isnan(a) and isinstance(b, float) and math.isnan(b)) or abs(a - b) <= tol


def paired(k_anchor, k_variant, b, c, n):
    """Δ (variant − anchor) and Newcombe CI as fractions, from integer counts."""
    n11 = k_anchor - b
    assert n11 == k_variant - c and n11 >= 0, (k_anchor, k_variant, b, c, n)
    n00 = n - n11 - b - c
    assert n00 >= 0
    lo, hi = C.newcombe_paired_ci(n11, c, b, n00)
    return (c - b) / n, lo, hi


def rd(name, base=MF):
    return pd.read_csv(os.path.join(base, name))


def model_order(df, col="model"):
    df = df.copy()
    df["_m"] = df[col].map({m: i for i, m in enumerate(MODELS)})
    return df


# ------------------------------------------------------------------ document builder

class Doc:
    def __init__(self):
        self.parts = []
        self.k = FIRST_TABLE - 1
        self.keys = {}

    def next(self):
        self.k += 1
        return f"C.{self.k}"

    def add(self, text):
        self.parts.append(text.strip("\n"))

    def tab(self, intro, caption, header, rows, notes, src, key=None):
        """Intro sentence (must name the table), caption above, table, notes, source comment."""
        num = self.next()
        if key:
            self.keys[key] = num
        intro = intro.replace("{T}", f"Table {num}")
        assert f"Table {num}" in intro
        block = [intro, "", f"Table {num}: {caption}", "", table(header, rows)]
        if notes:
            block += ["", notes]
        block += ["", f"<!-- src: {src} -->"]
        self.add("\n".join(block))

    def text(self):
        out = "\n\n".join(self.parts) + "\n"
        for key, num in self.keys.items():
            out = out.replace("{ref:" + key + "}", f"Table {num}")
        assert "{ref:" not in out, re.findall(r"\{ref:[^}]*\}", out)
        return out


# ------------------------------------------------------------------ C.x sections

def sec_files(doc):
    doc.add("## C.2 Model Files and Bits per Weight")
    fs = model_order(rd("extras_file_sizes.csv"))
    bpw = rd("rq2_bpw.csv")[["model", "variant", "params"]]
    params = {}
    for r in bpw.itertuples():  # one parameter count per model (all files of a model share it)
        assert params.setdefault(r.model, int(r.params)) == int(r.params), r
    order = ["F16", "Q8_0", "Q4_K_M", "Q4_K_M-imml", "Q3_K_M-imml", "Q2_K-imml", "Q4_0-imml", "IQ4_NL-imml",
             "Q4_K_M-imen", "Q2_K-imen", "Q4_K_M-imkn"]
    fs["_v"] = fs["version"].map({v: i for i, v in enumerate(order)})
    fs = fs.sort_values(["_m", "_v"])
    q4 = {r.model: r.tensor_bytes for r in fs.itertuples() if r.version == "Q4_K_M"}
    rows = []
    for r in fs.itertuples():
        size_mib = r.tensor_bytes / 2 ** 20
        bpw = 8 * r.tensor_bytes / params[r.model]
        pct = 100 * (r.tensor_bytes / q4[r.model] - 1)
        assert close(bpw, r.bpw, 6e-5) and close(pct, r.pct_vs_Q4_K_M, 0.006), (r.model, r.version)
        if pd.isna(r.file_bytes):
            file_b = "–"
        elif str(r.file_src).endswith("on disk"):
            file_b = thou(r.file_bytes)
        else:  # deleted file: size known only in whole MiB (results/quant/kld.csv)
            file_b = f"≈ {thou(r.file_bytes)}"
        rel = "reference" if r.version == "Q4_K_M" else ("0.0" if abs(pct) < 0.05 else sg(pct))
        rows.append([ML[r.model], vlabel(r.version), f"{params[r.model]:,}", f"{bpw:.2f}", thou(size_mib),
                     file_b, rel])
    doc.tab(
        "{T} lists every core-ladder model file (F16 to Q2_K-imml for each model): its measured bits per weight "
        "(BPW), the size of its weight tensors and, where the file is still on disk, its size in bytes. The BPW of "
        "the five additional Qwen3.5 2B recipes is given in the note.",
        "Model files: parameters, measured bits per weight and size",
        ["Model", "Version", "Parameters (F16 master)", "BPW", "Tensor data (MiB)", "File size (bytes)",
         "Tensor data vs Q4_K_M (%)"],
        rows,
        "Note. BPW = 8 × tensor bytes ÷ parameters, from the GGUF header or, for deleted files, from the size "
        "printed by `llama-quantize` in the build log. File size: exact bytes for files still on disk; \"≈\" = "
        "deleted file whose size is known only in whole MiB (results/quant/kld.csv); \"–\" = deleted, size not "
        "recorded (SHA-256 kept for every deleted file; Appendix G). Q4_K_M and Q4_K_M-imml share one tensor layout, so their sizes differ only "
        "by metadata. The Gemma 4 E2B files shrink little at low bits because about half of the parameters sit in "
        "the per-layer embedding table, which is stored as Q6_K in every file from Q4_K_M down to Q2_K-imml "
        "(extras_gemma_breakdown.csv). " + extras_bpw_note(),
        "results/analysis/master_final/extras_file_sizes.csv (tensor_src and file_src columns name the GGUF "
        "header or build log of each row), rq2_bpw.csv (params) and extras_gemma_breakdown.csv (per-layer "
        "embedding type); BPW and percentages recomputed from tensor bytes and checked; as MASTER_ANALYSIS.md "
        "Table M.73; BPW of the additional Qwen3.5 2B recipes from rq2_bpw.csv (tensor_bytes and params, recomputed "
        "and checked against its bpw column).")


def extras_bpw_note():
    b = rd("rq2_bpw.csv")
    parts = []
    for v in ["Q4_0-imml", "IQ4_NL-imml", "Q4_K_M-imen", "Q2_K-imen", "Q4_K_M-imkn"]:
        r = b[(b.model == "qwen3.5-2b") & (b.variant == v)].iloc[0]
        bpw = 8 * int(r.tensor_bytes) / int(r.params)
        assert close(bpw, float(r.bpw), 6e-5), (v, bpw, r.bpw)
        parts.append(f"{vlabel(v)} {bpw:.2f}")
    return ("BPW of the additional Qwen3.5 2B recipes, whose accuracy is in {ref:acc_full} and {ref:extras} (files "
            "deleted; tensor size from the `llama-quantize` build log): " + ", ".join(parts) + ".")


def acc_lookup():
    a = rd("rq1_accuracy_mac.csv")
    d = {}
    for r in a.itertuples():
        d[(r.model, r.version, r.backend, r.item_set, r.stratum)] = (int(r.k), int(r.n), r.acc_pct, r.wilson_lo,
                                                                     r.wilson_hi)
    # self-check: printed values recomputed from k/n agree with the CSV (2-decimal) values
    for key, (k, n, acc, lo, hi) in d.items():
        if n == 0:
            continue
        wl, wh = C.wilson(k, n)
        assert close(100 * (k / n), acc, 0.006) and close(100 * wl, lo, 0.006) and close(100 * wh, hi, 0.006), key
    return a, d


RUN_ORDER = ["F16", "Q8_0", "Q8_0-cpu", "Q4_K_M", "Q4_K_M-imml", "Q3_K_M-imml", "Q2_K-imml", "Q4_0-imml",
             "IQ4_NL-imml", "Q4_K_M-imen", "Q2_K-imen", "Q4_K_M-imkn", "Q4_K_M-imml-cpu", "F16-rep"]


def run_rows(a):
    runs = a[["model", "version", "backend"]].drop_duplicates()
    runs = model_order(runs)
    runs["_v"] = runs["version"].map({v: i for i, v in enumerate(RUN_ORDER)})
    runs["_b"] = (runs["backend"] == "CPU (T606)").astype(int)
    return runs.sort_values(["_m", "_b", "_v"])


def run_label(model, version, backend):
    if backend == "CPU (T606)":
        return f"{vlabel(version)} (OUKITEL C51, llama-server)"
    return vlabel(version)


def sec_accuracy(doc):
    doc.add("## C.3 Accuracy")
    a, d = acc_lookup()
    runs = run_rows(a)
    rows = []
    for r in runs.itertuples():
        k, n = d[(r.model, r.version, r.backend, "full", "overall")][:2]
        cells = [ML[r.model], run_label(r.model, r.version, r.backend), r.backend, f"{k}/{n}", acc_ci(k, n)]
        for s in BENCH:
            key = (r.model, r.version, r.backend, "full", s)
            cells.append(acc_ci(*d[key][:2]) if key in d and d[key][1] else "–")
        rows.append(cells)
    doc.tab(
        "{T} gives the accuracy of every reported accuracy run on its full item set, overall and per benchmark. "
        "It is the per-benchmark basis of Sections 5.2 and 5.3.",
        "Accuracy per model, version and benchmark on each run's full item set (lenient scoring, % [Wilson 95 % CI])",
        ["Model", "Version", "Backend", "Correct / items", "Overall", "MMLU", "ARC-Challenge", "HellaSwag", "GSM8K",
         "MGSM"],
        rows,
        "Note. Full item set = 1,050 items for Llama 3.2 1B and Qwen3.5 2B (MMLU, ARC-Challenge and HellaSwag 200 "
        "each, GSM8K 150, MGSM 6 × 50) and 810 items for the other models (the same 600 multiple-choice items, "
        "GSM8K 30, MGSM 6 × 30). The Qwen3.5 4B anchor completed 716 items (MGSM: en 30, zh 30, ja 26; no th, bn "
        "or sw). Q4_K_M-imkn, Q4_K_M-imml (Mac CPU) and F16 (repeat) are maths-only runs (450 items); the last two "
        "are noise-floor runs, not versions. Backend: Metal (M1) and CPU (M1) = MacBook Air M1 (8 GB); CPU (T606) "
        "= OUKITEL C51 (Unisoc T606) driven over USB by the Mac runner. \"–\" = not run.",
        "results/analysis/master_final/rq1_accuracy_mac.csv (item_set = full; accuracies and Wilson intervals "
        "recomputed from k and n and checked against the CSV); per-run files in its source column "
        "(results/quant/acc/*.jsonl); same values as MASTER_ANALYSIS.md Tables M.1 and M.2.",
        key="acc_full")

    rows = []
    for r in runs.itertuples():
        if r.version in ("Q4_K_M-imkn", "Q4_K_M-imml-cpu", "F16-rep") or r.backend == "CPU (T606)":
            continue
        if r.model == "qwen3.5-2b" and r.version in ("Q4_0-imml", "IQ4_NL-imml", "Q4_K_M-imen", "Q2_K-imen"):
            continue
        k, n = d[(r.model, r.version, r.backend, "COMMON810", "overall")][:2]
        cells = [ML[r.model], vlabel(r.version), f"{acc_ci(k, n)} (n = {n})"]
        for s in CAPS:
            kk, nn = d[(r.model, r.version, r.backend, "COMMON810", s)][:2]
            cells.append(f"{acc_ci(kk, nn)} (n = {nn})")
        rows.append(cells)
    doc.tab(
        "{T} repeats the core ladder on the common 810-item set, the set used for every cross-model comparison, "
        "resolved by capability; it supplies the confidence intervals for Table 5.1.",
        "Accuracy per capability on the common 810-item set, core ladder (lenient scoring, % [Wilson 95 % CI])",
        ["Model", "Version", "Overall", "Knowledge (MMLU)", "Commonsense (ARC-Challenge + HellaSwag)",
         "Maths (GSM8K + MGSM)", "Multilingual (MGSM)"],
        rows,
        "Note. Common 810-item set = the 600 multiple-choice items + GSM8K 30 + MGSM 6 × 30 "
        "(`requests/xplat810-nothink.jsonl`). n < 810 only for the Qwen3.5 4B anchor (716 items; maths 116, "
        "multilingual 86).",
        "results/analysis/master_final/rq1_accuracy_mac.csv (item_set = COMMON810, strata overall and cap:*); "
        "recomputed from k and n; overall column as MASTER_ANALYSIS.md Table M.3.")

    # The OUKITEL C51 llama-server run has no lang:* strata in rq1_accuracy_mac.csv; its per-language counts are the
    # B side (Android CPU) of the Mac Metal vs Android CPU pairs in rq3_xdevice_pairs.csv (its full item set is the
    # common 810-item set), checked against its MGSM total in rq1_accuracy_mac.csv.
    xp = rd("rq3_xdevice_pairs.csv")
    xp = xp[(xp.A == "Mac Metal") & (xp.B == "Android CPU") & (xp.item_set == "COMMON810")]
    android_lang = {r.stratum: (int(r.k_B), int(r.n)) for r in xp.itertuples() if r.stratum.startswith("lang:")}
    km, nm = d[("qwen3.5-2b", "Q4_K_M-imml", "CPU (T606)", "full", "bench:mgsm")][:2]
    assert sorted(android_lang) == sorted(LANGS) and sum(k for k, _ in android_lang.values()) == km and \
        sum(n for _, n in android_lang.values()) == nm, (android_lang, km, nm)
    rows = []
    for r in runs.itertuples():
        if r.version in ("Q4_K_M-imml-cpu", "F16-rep"):
            continue
        cells = [ML[r.model], run_label(r.model, r.version, r.backend)]
        for s in LANGS:
            key = (r.model, r.version, r.backend, "full", s)
            if key in d and d[key][1]:
                k, n = d[key][:2]
                cells.append(f"{100 * (k / n):.1f} ({k}/{n})")
            elif r.backend == "CPU (T606)":
                k, n = android_lang[s]
                cells.append(f"{100 * (k / n):.1f} ({k}/{n})")
            else:
                cells.append("–")
        rows.append(cells)
    doc.tab(
        "{T} breaks MGSM accuracy down by language. With 26–50 items per cell, these values are descriptive.",
        "MGSM accuracy per language on each run's full item set (lenient scoring, % (correct/items))",
        ["Model", "Version", "English (en)", "Chinese (zh)", "Japanese (ja)", "Thai (th)", "Bengali (bn)",
         "Swahili (sw)"],
        rows,
        "Note. The same problems are used in every language of a model (parallel items). \"–\" = no item of "
        "that language completed (the Qwen3.5 4B anchor has no th, bn or sw items). The OUKITEL C51 llama-server "
        "row covers its 30 items per language on the common 810-item set.",
        "results/analysis/master_final/rq1_accuracy_mac.csv (item_set = full, strata lang:*); OUKITEL C51 "
        "llama-server row: rq3_xdevice_pairs.csv (A = Mac Metal, B = Android CPU, COMMON810, lang:*, k_B and n; "
        "run file results/quant/acc/android-qwen3.5-2b-Q4_K_M-imml-math30.jsonl), checked against its MGSM total "
        "(69/180) in rq1_accuracy_mac.csv.")

    ru = model_order(rd("rq1_accuracy_rules.csv"))
    ru["_v"] = ru["version"].map({v: i for i, v in enumerate(RUN_ORDER)})
    ru = ru.sort_values(["_m", "_v"])
    # maths counts per rule (own item set); multiple-choice items are never capped, so the overall count under a
    # stricter rule = overall lenient count − (maths lenient count − maths count under that rule)
    mk = {}
    for r in rd("extras_cap_accuracy_rules.csv").itertuples():
        if r.item_set == "own items":
            mk[(r.model, r.version)] = (int(r.k_lenient), int(r.k_strict), int(r.k_capped_wrong), int(r.n))
    a_full = {(m, v): (k, n) for (m, v, b, s, st), (k, n, *_x) in d.items() if s == "full" and st == "overall"
              and b != "CPU (T606)" and v not in ("Q4_K_M-imml-cpu", "F16-rep")}
    rows = []
    for r in ru.itertuples():
        k, n = a_full[(r.model, r.version)]
        kl, ks, kc, nm = mk[(r.model, r.version)]
        assert nm == int(r.maths_n) and n == int(r.items)
        ok_s, ok_c = k - (kl - ks), k - (kl - kc)
        for got, want in ((100 * (k / n), r.overall_lenient), (100 * (ok_s / n), r.overall_strict),
                          (100 * (ok_c / n), r.overall_capped_wrong), (100 * (kl / nm), r.maths_lenient),
                          (100 * (ks / nm), r.maths_strict), (100 * (kc / nm), r.maths_capped_wrong)):
            assert close(got, want, 0.006), (r.model, r.version, got, want)
        rows.append([ML[r.model], vlabel(r.version), f"{n:,}", f"{100 * (k / n):.1f}", f"{100 * (ok_s / n):.1f}",
                     f"{100 * (ok_c / n):.1f}",
                     f"{100 * (kl / nm):.1f} / {100 * (ks / nm):.1f} / {100 * (kc / nm):.1f}",
                     f"{int(r.maths_capped_k)}/{nm} ({100 * (r.maths_capped_k / nm):.1f})"])
    doc.tab(
        "{T} shows how the three scoring rules change overall and maths accuracy, and how often maths answers hit "
        "the 512-token output cap.",
        "Accuracy under the three scoring rules and the maths cap rate (each model's full item set, %)",
        ["Model", "Version", "Items", "Overall, lenient", "Overall, strict", "Overall, capped = wrong",
         "Maths: lenient / strict / capped = wrong", "Maths answers capped at 512 tokens (%)"],
        rows,
        "Note. Lenient = the frozen scorer's stored result (Appendix D.2; a capped answer is scored on its last "
        "number); strict = correct and either not capped or containing the 'Final answer: N' marker; capped = "
        "wrong = correct and not capped. Multiple-choice answers are limited to 8 tokens and never capped, so the "
        "rules differ only on maths.",
        "results/analysis/master_final/rq1_accuracy_rules.csv (cap counts; every percentage recomputed from counts "
        "in rq1_accuracy_mac.csv and extras_cap_accuracy_rules.csv and checked against it); as MASTER_ANALYSIS.md "
        "Table M.4.")


def tests_frame():
    t = rd("rq2_tests_vs_anchor.csv")
    # recompute Δ, Newcombe CI and exact McNemar p from counts and check against the CSV
    out = []
    for r in t.itertuples():
        if int(r.n_common) == 0:  # Qwen3.5 4B anchor has no th/bn/sw items
            out.append((float("nan"),) * 4)
            continue
        dlt, lo, hi = paired(int(r.k_anchor), int(r.k_variant), int(r.b_anchor_only_right),
                             int(r.c_variant_only_right), int(r.n_common))
        p = C.mcnemar(int(r.b_anchor_only_right), int(r.c_variant_only_right))
        assert close(dlt, r.delta, 1e-6) and close(lo, r.newcombe_lo, 1e-6) and close(hi, r.newcombe_hi, 1e-6), r
        assert close(p, r.p_mcnemar_exact, 1e-9), r
        out.append((dlt, lo, hi, p))
    t["d"], t["lo"], t["hi"], t["p"] = zip(*out)
    # recompute Holm within each named family and check
    for (m, iset, rule, fam), g in t[t.holm_family.str.contains("tests")].groupby(
            ["model", "item_set", "rule", "holm_family"]):
        assert not g["p"].isna().any()
        adj = C.holm(list(g["p"]))
        for (idx, row), a in zip(g.iterrows(), adj):
            assert close(a, row.p_holm, 1e-9), (m, iset, rule, fam, row.variant, row.stratum)
    return t


def test_rows(t, models, variants, strata, item_set, rule, holm=True):
    rows = []
    for m in models:
        for v in variants:
            for s in strata:
                g = t[(t.model == m) & (t.variant == v) & (t.stratum == s) & (t.item_set == item_set)
                      & (t.rule == rule)]
                if g.empty:
                    continue
                r = g.iloc[0]
                cells = [ML[m], vlabel(r.anchor), vlabel(v), CAP_LABEL.get(s, s), str(int(r.n_common)),
                         f"{100 * (r.k_anchor / r.n_common):.1f} → {100 * (r.k_variant / r.n_common):.1f}",
                         f"{int(r.b_anchor_only_right)}/{int(r.c_variant_only_right)}",
                         f"{sg(100 * r.d)} [{sg(100 * r.lo)}, {sg(100 * r.hi)}]", pval(r.p)]
                if holm:
                    cells.append(pval(r.p_holm))
                rows.append(cells)
    return rows


def sec_tests(doc):
    doc.add("## C.4 Paired Tests Against the Anchor")
    t = tests_frame()
    head = ["Model", "Anchor", "Version", "Capability", "Items (n)", "Accuracy anchor → version (%)",
            "b/c", "Δ pp [Newcombe 95 % CI]", "Exact McNemar p", "Holm p (16 tests)"]
    note = ("Note. Paired on the items both runs completed. b = items only the anchor answered correctly; c = items "
            "only the version answered correctly; Δ = version − anchor in percentage points (pp). Holm family = the "
            "16 tests of one model (4 versions × 4 capabilities) under one rule and item set. Holm p ≥ 0.05 means no "
            "detectable difference, not no effect.")
    core = C.CORE_STEPS
    doc.tab(
        "{T} lists all 80 primary tests of RQ2: each quantized version against its model's anchor, per capability, "
        "on the model's own full item set. Table 5.4 counts the Holm-significant losses among them.",
        "Version versus anchor per capability, own full item set, lenient scoring",
        head, test_rows(t, MODELS, core, CAPS, "own_full_set", "lenient"), note,
        "results/analysis/master_final/rq2_tests_vs_anchor.csv (item_set own_full_set, rule lenient); Δ, Newcombe "
        "interval, exact p and Holm p recomputed from k_anchor, k_variant, b, c and n and checked against the CSV.",
        key="own")
    doc.tab(
        "{T} repeats the same tests on the common 810-item set, on which the first-degrading-rung rules of RQ3 "
        "({ref:first} and Table 5.5) operate.",
        "Version versus anchor per capability, common 810-item set, lenient scoring",
        head, test_rows(t, MODELS, core, CAPS, "COMMON810", "lenient"), note,
        "results/analysis/master_final/rq2_tests_vs_anchor.csv (item_set COMMON810, rule lenient); recomputed and "
        "checked as above.",
        key="c810")
    rows = []
    for rule in ("strict", "capped_wrong"):
        for r in test_rows(t, MODELS, core, ["cap:maths", "cap:multilingual"], "own_full_set", rule):
            rows.append([{"strict": "strict", "capped_wrong": "capped = wrong"}[rule]] + r)
    doc.tab(
        "{T} gives the maths and multilingual tests under the two stricter scoring rules; knowledge and commonsense "
        "are omitted because multiple-choice answers are never capped, so their tests are identical to "
        "{ref:own}.",
        "Version versus anchor for maths and multilingual maths under the strict and capped = wrong rules, own full "
        "item set",
        ["Rule"] + head, rows,
        note + " Under each stricter rule the family again holds 16 tests; its knowledge and commonsense tests "
               "equal those in {ref:own}.",
        "results/analysis/master_final/rq2_tests_vs_anchor.csv (item_set own_full_set, rules strict and "
        "capped_wrong); recomputed and checked as above.")
    extras = ["Q4_0-imml", "IQ4_NL-imml", "Q4_K_M-imen", "Q2_K-imen", "Q4_K_M-imkn"]
    rows = test_rows(t, ["qwen3.5-2b"], extras, CAPS, "own_full_set", "lenient")
    doc.tab(
        "{T} tests the five additional Qwen3.5 2B recipes against F16. They form their own Holm family of 18 tests "
        "and are supplementary to the core ladder.",
        "Qwen3.5 2B additional recipes versus F16, own full item set, lenient scoring",
        head[:-1] + ["Holm p (18 tests)"], rows,
        "Note. Definitions as in {ref:own}. Q4_K_M-imkn (importance matrix from knowledge text) was run on the 450 "
        "maths items only, hence two tests. -imen = English importance matrix; -imml = maths and multilingual "
        "importance matrix (Chapter 4).",
        "results/analysis/master_final/rq2_tests_vs_anchor.csv (holm_family 'Qwen 2B extras vs F16, 18 tests'); "
        "recomputed and checked as above; as MASTER_ANALYSIS.md Table M.39.",
        key="extras")

    # exploratory per-benchmark and per-language matrices (uncorrected)
    for strata, labels, what, intro in (
            (BENCH, BENCH_LABEL, "benchmark",
             "{T} resolves the tests by benchmark (exploratory; uncorrected p)."),
            (LANGS, {s: s.split(":")[1] for s in LANGS}, "MGSM language",
             "{T} resolves the MGSM tests by language. Cells of 26–50 items can reach significance only for large "
             "losses, so these results are descriptive (Section 5.3.2).")):
        rows = []
        for m in MODELS:
            for v in core:
                cells = [ML[m], vlabel(v)]
                for s in strata:
                    s2 = {"bench:mmlu": "cap:knowledge", "bench:mgsm": "cap:multilingual"}.get(s, s)
                    g = t[(t.model == m) & (t.variant == v) & (t.stratum == s2) & (t.item_set == "own_full_set")
                          & (t.rule == "lenient")]
                    if g.empty or int(g.iloc[0].n_common) == 0:
                        cells.append("–")
                        continue
                    r = g.iloc[0]
                    cells.append(f"{sg(100 * r.d)} ({int(r.b_anchor_only_right)}/{int(r.c_variant_only_right)}, "
                                 f"n {int(r.n_common)}, p {pval(r.p)})")
                rows.append(cells)
        doc.tab(
            intro,
            f"Δ versus anchor per {what}, own full item set, lenient scoring (pp (b/c, n, uncorrected exact "
            f"McNemar p))",
            ["Model", "Version"] + [labels[s] for s in strata], rows,
            ("Note. Exploratory: p values are not corrected for multiplicity. MMLU and MGSM equal the knowledge "
             "and multilingual tests of {ref:own} (same items)." if what == "benchmark" else
             "Note. Exploratory: p values are not corrected for multiplicity. \"–\" = no paired items (Qwen3.5 4B "
             "anchor: no th, bn or sw items)."),
            "results/analysis/master_final/rq2_tests_vs_anchor.csv (item_set own_full_set, rule lenient, strata "
            + ("bench:arc_challenge, bench:hellaswag, bench:gsm8k; MMLU = cap:knowledge and MGSM = "
               "cap:multilingual, the same items" if what == "benchmark" else "lang:*") +
            "); recomputed and checked as above.")


def sec_rq3(doc):
    doc.add("## C.5 What Degrades First")
    fd = model_order(rd("rq3_first_degrade.csv"))
    fd = fd[(fd.rule == "lenient") & (fd.item_set == "COMMON810")]
    fd["_c"] = fd["capability"].map({c: i for i, c in enumerate(CAPS)})
    fd = fd.sort_values(["_m", "_c"])
    t = tests_frame()
    rows = []
    for _, r in fd.iterrows():
        g = t[(t.model == r["model"]) & (t.variant == "Q4_K_M") & (t.stratum == r["capability"])
              & (t.item_set == "COMMON810") & (t.rule == "lenient")].iloc[0]
        assert close(100 * g.d, r["stock_Q4_K_M_delta_pts"], 0.006) and close(g.p_holm, r["stock_Q4_K_M_p_holm"],
                                                                             1e-5)
        rows.append([ML[r["model"]], CAP_LABEL[r["capability"]], r["R0_first_delta_le_-5_and_ci_hi_lt_0"],
                     r["R1_first_holm_sig_loss"], r["R2_first_delta_le_-5"], sg(100 * g.d), pval(g.p_holm)])
    doc.tab(
        "{T} gives, for each model and capability, the first rung of the imatrix ladder (Q4_K_M-imml → "
        "Q3_K_M-imml → Q2_K-imml) at which accuracy falls under each of the three rules of Section 3.9.4; "
        "Table 5.5 summarises it.",
        "First degrading rung per model and capability under rules R0, R1 and R2 (common 810-item set, lenient "
        "scoring)",
        ["Model", "Capability", "R0: Δ ≤ −5 pp and CI upper bound < 0", "R1: first Holm-significant loss",
         "R2: first Δ ≤ −5 pp", "Stock Q4_K_M Δ (pp)", "Stock Q4_K_M Holm p"],
        rows,
        "Note. \"none\" = no rung meets the rule. Stock Q4_K_M is not on the imatrix ladder; its Δ and Holm p are "
        "shown for comparison (from the tests in {ref:c810}).",
        "results/analysis/master_final/rq3_first_degrade.csv (rule lenient, item_set COMMON810); the tests "
        "behind each rung are in {ref:c810}.",
        key="first")

    sv = model_order(rd("rq3_stock_vs_imatrix.csv"))
    sv["_c"] = sv["stratum"].map({c: i for i, c in enumerate(CAPS)})
    sv = sv.sort_values(["_m", "_c"])
    rows = []
    for r in sv.itertuples():
        dlt, lo, hi = paired(int(r.k_stock), int(r.k_imml), int(r.b_stock_only), int(r.c_imml_only), int(r.n))
        p = C.mcnemar(int(r.b_stock_only), int(r.c_imml_only))
        assert close(100 * dlt, r.delta_pts, 0.006) and close(100 * lo, r.newcombe_lo, 0.006) and \
            close(100 * hi, r.newcombe_hi, 0.006) and close(p, r.p, 1e-6), r
        rows.append([ML[r.model], CAP_LABEL[r.stratum], str(int(r.n)),
                     f"{100 * (r.k_stock / r.n):.1f} → {100 * (r.k_imml / r.n):.1f}",
                     f"{int(r.b_stock_only)}/{int(r.c_imml_only)}", f"{sg(100 * dlt)} [{sg(100 * lo)}, {sg(100 * hi)}]",
                     pval(p), pval(r.p_holm_4)])
    doc.tab(
        "{T} compares stock Q4_K_M with Q4_K_M-imml directly, the comparison behind Section 5.4.2.",
        "Stock Q4_K_M versus Q4_K_M-imml per capability (common 810-item set, lenient scoring)",
        ["Model", "Capability", "Items (n)", "Accuracy stock → imatrix (%)", "b/c", "Δ pp [Newcombe 95 % CI]",
         "Exact McNemar p", "Holm p (4 tests)"],
        rows,
        "Note. b = stock-only correct, c = imatrix-only correct; Δ = imatrix − stock. Holm family = the four "
        "capabilities of one model. The importance-matrix text contains GSM8K, ARC and HellaSwag training items, "
        "so gains on those benchmarks may partly reflect in-domain calibration (Chapter 3).",
        "results/analysis/master_final/rq3_stock_vs_imatrix.csv; Δ, Newcombe interval and p recomputed from the "
        "counts and checked; as MASTER_ANALYSIS.md Table M.48.")

    cl = rd("extras_calibration_language.csv")
    cl = cl[cl.rule == "lenient"]
    rows = []
    item_label = {"overall": "overall", "knowledge": "knowledge", "commonsense": "commonsense", "maths": "maths"}
    for r in cl.itertuples():
        n = int(r.n)
        k_imml = round(r.acc_imml * n / 100)
        k_imen = round(r.acc_imen * n / 100)
        assert close(100 * (k_imml / n), r.acc_imml, 0.006) and close(100 * (k_imen / n), r.acc_imen, 0.006), r
        dlt, lo, hi = paired(k_imml, k_imen, int(r.b_imml_only), int(r.c_imen_only), n)
        p = C.mcnemar(int(r.b_imml_only), int(r.c_imen_only))
        assert close(100 * dlt, r.delta_pts, 0.006) and close(100 * lo, r.newcombe_lo, 0.006) and \
            close(100 * hi, r.newcombe_hi, 0.006) and close(p, r.p, 1e-4), r
        z = C.NormalDist().inv_cdf
        psi = (int(r.b_imml_only) + int(r.c_imen_only)) / n
        mde = 100 * (z(0.975) + z(0.80)) * math.sqrt(psi / n)
        assert close(mde, r.mde80_pts, 0.006), r
        dag = "†" if int(r.mde_exceeds_psi) else ""
        assert bool(dag) == (mde > 100 * psi)
        rows.append([r.bits, item_label.get(r.items, r.items), f"{n:,}", f"{100 * (k_imml / n):.1f}",
                     f"{100 * (k_imen / n):.1f}", f"{int(r.b_imml_only)}/{int(r.c_imen_only)}",
                     f"{sg(100 * dlt)} [{sg(100 * lo)}, {sg(100 * hi)}]", pval(p), pval(r.p_holm_4cap),
                     f1(mde) + dag])
    doc.tab(
        "{T} compares the two calibration languages for Qwen3.5 2B at 4 and 2 bits.",
        "Qwen3.5 2B: maths-and-multilingual (imml) versus English (imen) importance matrix, all 1,050 items, "
        "lenient scoring",
        ["Bits", "Items", "n", "imml (%)", "imen (%)", "b/c", "Δ = imen − imml, pp [Newcombe 95 % CI]",
         "Exact McNemar p", "Holm p (4 capabilities)", "Approximate MDE at 80 % power (pp)"],
        rows,
        "Note. b = imml-only correct, c = imen-only correct. MDE = (z(0.975) + z(0.80)) × √(ψ/n), with z(0.975) + "
        "z(0.80) ≈ 1.96 + 0.84 (exact normal quantiles used) and ψ the observed discordant share (normal approximation, slightly optimistic). Holm is applied only to the four capability "
        "rows; \"–\" for other rows. † = the MDE exceeds ψ, which no difference can reach (|Δ| ≤ ψ), so the "
        "formula breaks down for that cell.",
        "results/analysis/master_final/extras_calibration_language.csv (rule lenient); counts recovered as "
        "round(acc × n / 100) and checked; Δ, interval and p recomputed; as MASTER_ANALYSIS.md Table M.67.")


def sha_by_run():
    s = {}
    for f, col in (("rq3_ios_identity.csv", "ios_run"), ("rq3_android_app_vs_mac.csv", "android_run")):
        for r in rd(f).itertuples():
            s[getattr(r, col)] = r.sha12
    return s


def app_version(run_id, variant, shas):
    return "Q4_K_M (bartowski file)" if shas.get(run_id) == SPIKE_SHA12 else vlabel(variant)


_MAC_FULL = {}


def mac_speed_full():
    """Mac harness timings at full precision, (model, version) -> dict; definitions of rq1.mac_speed_table().
    Read-only over results/quant/acc/mac-*.jsonl via common.runs(); every value is checked against
    rq1_mac_speed.csv (three decimals)."""
    if _MAC_FULL:
        return _MAC_FULL
    csv = rd("rq1_mac_speed.csv").set_index(["model", "version"])
    for m in MODELS:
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
            x = dict(pre=sum(y["prompt_tokens"] for y in pre) / sum(y["prompt_tokens"] / y["prefill_tps"] for y in pre),
                     dec=sum(y["output_tokens"] for y in dec) / sum(y["output_tokens"] / y["decode_tps"] for y in dec),
                     ttft=statistics.median(tt), s_mc=statistics.mean(mc) if mc else None,
                     s_ma=statistics.mean(ma), n_mc=len(mc), n_ma=len(ma))
            c = csv.loc[(m, v)]
            for k, col in (("pre", "prefill_agg_tps"), ("dec", "decode_agg_tps"), ("ttft", "ttft_median_ms"),
                           ("s_mc", "s_per_MC_item_mean"), ("s_ma", "s_per_maths_item_mean")):
                if x[k] is None:
                    assert pd.isna(c[col]), (m, v, col)
                else:
                    assert close(x[k], float(c[col]), 0.00051), (m, v, col, x[k], c[col])
            assert x["n_mc"] == int(c["n_MC"]) and x["n_ma"] == int(c["n_maths"]), (m, v)
            _MAC_FULL[(m, v)] = x
    assert len(_MAC_FULL) == len(csv), (len(_MAC_FULL), len(csv))
    return _MAC_FULL


def sec_efficiency(doc):
    doc.add("## C.6 Speed, Memory, Energy and Thermal Behaviour")
    lb = model_order(rd("rq1_llama_bench.csv"))
    order = ["Q8_0", "Q4_K_M", "Q4_K_M-imml", "Q3_K_M-imml", "Q2_K-imml", "Q4_0-imml", "IQ4_NL-imml",
             "Q4_K_M-imen", "Q2_K-imen", "Q4_K_M-imkn"]
    lb["_v"] = lb["phone_file_tag"].map({v: i for i, v in enumerate(order)})
    lb = lb.sort_values(["_m", "_v"])
    ref = {r["model"]: (r["pp128_tps"], r["tg64_tps"]) for _, r in lb.iterrows()
           if r["phone_file_tag"] == "Q4_K_M-imml"}
    rows = []
    for _, r in lb.iterrows():
        tag = r["phone_file_tag"]
        if bool(r["ambiguous_file"]):
            assert tag == "Q4_K_M" and SPIKE_SHA12 in str(r["mac_file"]), r["mac_file"]
            lab = "Q4_K_M (file identity ambiguous; probably the bartowski file)"
        else:
            lab = "Q8_0 (`--load-mode none`, unstable)" if tag == "Q8_0 (-lm none)" else vlabel(tag)
        rp, rt = r["pp_ratio_vs_Q4_K_M-imml"], r["tg_ratio_vs_Q4_K_M-imml"]
        if not pd.isna(rp):  # recompute the ratios from the printed means (the CSV keeps four decimals)
            rp2, rt2 = r["pp128_tps"] / ref[r["model"]][0], r["tg64_tps"] / ref[r["model"]][1]
            assert close(rp2, rp, 5.1e-5) and close(rt2, rt, 5.1e-5), (r["model"], tag, rp, rp2, rt, rt2)
            rp, rt = rp2, rt2
        rows.append([ML[r["model"]], lab, f"{r['bpw']:.2f}",
                     f"{r['pp128_tps']:.2f} ± {r['pp128_sd']:.2f}", f"{r['tg64_tps']:.2f} ± {r['tg64_sd']:.2f}",
                     "–" if pd.isna(rp) else f"{rp:.2f}", "–" if pd.isna(rt) else f"{rt:.2f}",
                     os.path.basename(r["speed_file"])])
    doc.tab(
        "{T} lists the `llama-bench` speed of every ladder file benchmarked on the OUKITEL C51 (Unisoc T606), the "
        "source of "
        "the prompt-speed finding in Section 5.2.2.",
        "llama-bench on the OUKITEL C51 (Unisoc T606), CPU, 8 threads, phone plugged in (tokens/s, mean ± s.d. as "
        "printed by llama-bench)",
        ["Model", "Version", "BPW", "Prompt (pp128)", "Generation (tg64)", "pp128 ÷ Q4_K_M-imml",
         "tg64 ÷ Q4_K_M-imml", "Speed file (results/speed/)"],
        rows,
        "Note. One sweep per file unless stated; repeats of one file in different sweeps differed by up to 34.3 %, "
        "so small differences are not resolved (MASTER_ANALYSIS.md Table M.9). \"File identity ambiguous\" = the "
        "phone copy of this name could not be matched to one Mac file by hash (ledger d2); it is probably the "
        "third-party bartowski file, which was quantized with an importance matrix, so the row is not labelled "
        "stock. Phi-4-mini Q8_0 ran only with `--load-mode none` and is not comparable. No F16 file and no "
        "Gemma 4 E2B or Qwen3.5 4B Q8_0 file was benchmarked on this phone. Ratios are computed from the printed "
        "mean speeds.",
        "results/analysis/master_final/rq1_llama_bench.csv (speed_file column names the results/speed/*.md "
        "file; mac_file and ambiguous_file columns give the file identity); as MASTER_ANALYSIS.md Table M.8.")

    ms = model_order(rd("rq1_mac_speed.csv"))
    ms["_v"] = ms["version"].map({v: i for i, v in enumerate(RUN_ORDER)})
    ms = ms.sort_values(["_m", "_v"])
    full = mac_speed_full()
    rows = []
    for r in ms.itertuples():
        x = full[(r.model, r.version)]
        rows.append([ML[r.model], vlabel(r.version), r.backend, f1(x["pre"]), f1(x["dec"]),
                     thou(x["ttft"]), "–" if x["s_mc"] is None else f"{x['s_mc']:.2f}", f1(x["s_ma"]),
                     f"{x['n_mc']} / {x['n_ma']}"])
    doc.tab(
        "{T} reports the timing recorded by the accuracy harness on the MacBook Air M1 (8 GB). It is a by-product "
        "of the accuracy runs, used only for the Mac row of the deployment guidance.",
        "Mac timing per model, version and backend (accuracy harness, llama-server)",
        ["Model", "Version", "Backend", "Prefill tok/s (aggregate)", "Decode tok/s (aggregate)",
         "TTFT median (ms)", "s per MC item", "s per maths item", "Items MC / maths"],
        rows,
        "Note. Aggregate decode = Σ output tokens ÷ Σ generation time; prefill excluded. The Mac ran other "
        "processes and runs were not thermally controlled, so these values are indicative.",
        "results/analysis/master_final/rq1_mac_speed.csv (engine_args and source columns); every value recomputed "
        "at full precision from the rows of the run files named in its source column (results/quant/acc/mac-*.jsonl, "
        "read-only, definitions of rq1.mac_speed_table) and checked against the three-decimal CSV values; as "
        "MASTER_ANALYSIS.md Table M.11.")

    ar = rd("rq1_app_runs.csv")
    shas = sha_by_run()
    xb = {r.ios_run: bool(r.cross_backend) for r in rd("rq3_ios_identity.csv").itertuples() if r.common}
    for plat, title, mem_head in (("ios", "iPhone 16 Pro (FYP Bench application, Metal)", "Peak phys_footprint (MiB)"),
                                  ("android", "OUKITEL C51 (Unisoc T606) (FYP Bench application, CPU, 8 threads)",
                                   "Peak VmRSS / RssAnon (MiB)")):
        g = model_order(ar[ar.platform == plat])
        g["_v"] = g["variant"].map({v: i for i, v in enumerate(RUN_ORDER)})
        g = g.sort_values(["_m", "run_id"])
        rows = []
        for r in g.itertuples():
            if plat == "ios":
                mem = thou(r.ios_phys_footprint_peak_mib)
            else:
                mem = f"{thou(r.android_vmrss_peak_mib)} / {thou(r.android_rssanon_peak_mib)}"
            ident = "–" if pd.isna(r.flips_vs_mac) else \
                f"{int(r.flips_vs_mac)} / {int(r.n_common_vs_mac)}, {int(r.identical_texts_vs_mac)}"
            if plat == "ios" and xb.get(r.run_id):
                ident += " (vs Mac CPU, cross-backend)"
            rows.append([ML[r.model], app_version(r.run_id, r.variant, shas), f"`{r.run_id[:15]}`", r.mode,
                         r.power, str(int(r.resumes)), f1(r.prefill_agg_tps), f1(r.decode_agg_tps),
                         thou(r.ttft_median_ms), mem, str(int(r.thermal_max)),
                         f1(100 * r.thermal_share_ge2_item_samples), f"{int(r.k_correct)}/{int(r.n_items)}", ident])
        doc.tab(
            "{T} lists every application run on the " + ("iPhone 16 Pro" if plat == "ios" else
                                                          "OUKITEL C51 (Unisoc T606)") +
            " with its speed, memory and thermal record.",
            f"Application runs on the {title}",
            ["Model", "Version", "Run", "Mode", "Power (as reported in samples)", "Resumes",
             "Prefill tok/s (agg.)", "Decode tok/s (agg.)", "TTFT median (ms)", mem_head, "Thermal max",
             "Item samples at thermal state ≥ 2 (%)", "Correct (identity check only)",
             "vs Mac run of the same file: flips / items, identical texts"],
            rows,
            "Note. Test mode allows USB power and was not always plugged in (Section 4.7.1); power is what the "
            "device reported. Correct answers on 30 items are an identity check, not an accuracy estimate (decision "
            "F1). Resumes ≥ 1 = the run was interrupted and resumed, so its timing and thermal values are not valid. "
            + ("iOS thermal state (ProcessInfo.thermalState): 0 nominal, 1 fair, 2 serious, 3 critical. "
               if plat == "ios" else
               "Android thermal status (PowerManager): 0 none, 1 light, 2 moderate, 3 severe, 4 critical, 5 emergency, 6 shutdown. VmRSS "
               "includes memory-mapped weight pages and RssAnon excludes them, so VmRSS is not comparable with the "
               "iPhone's phys_footprint. ") +
            ("\"–\" in the last column = no Mac run of that file (Llama 3.2 1B and Qwen3.5 2B Q8_0, which were not "
             "run on the Mac, and the bartowski file). The Gemma 4 E2B and Qwen3.5 4B Q8_0 runs are compared with the "
             "Mac CPU run of the same file, because their Mac Metal runs ran out of memory, so that comparison also "
             "changes the backend." if plat == "ios" else
             "\"–\" in the last column = no Mac run of that file (the bartowski file). The other runs are compared "
             "with the Mac Metal run of the same file, so the comparison also changes the backend (CPU against "
             "Metal)."),
            "results/analysis/master_final/rq1_app_runs.csv (per-run sources: results/raw/<run>.jsonl, "
            "results/app_inbox/<run>.meta.json and .samples.jsonl); bartowski label from the sha12 column of "
            "rq3_ios_identity.csv / rq3_android_app_vs_mac.csv (6f85a640a97c); as MASTER_ANALYSIS.md "
            + ("Tables M.5 and M.6; cross-backend flag: rq3_ios_identity.csv (cross_backend)." if plat == "ios" else "Table M.7."))

    en = model_order(rd("rq1_energy.csv"))
    en = en.sort_values(["run_id"])
    rows = []
    for r in en.itertuples():
        ver = "Q4_K_M (bartowski file)" if bool(r.spike_file) else vlabel(r.variant)
        rows.append([ML[r.model], ver, f"`{r.run_id[:15]}`", f1(r.span_min), thou(r.E_items_J),
                     f"{r.mean_power_items_W:.2f}", f"{thou(r.J_per_item)} (to {thou(r.J_per_item_gauge_hi)})",
                     f"{int(r.k_correct)}/{int(r.n_items)}",
                     f"{thou(r.J_per_correct)} (sampling {thou(r.J_per_correct_sampling_lo)}–"
                     f"{thou(r.J_per_correct_sampling_hi)})", f"{int(r.output_tokens):,}",
                     f"{r.J_per_output_token:.2f}",
                     f"{int(r.battery_first_pct)} → {int(r.battery_last_pct)}", sg(100 * r.integral_vs_gauge)])
    doc.tab(
        "{T} gives the energy of the six unplugged runs on the OUKITEL C51 (Unisoc T606); Table 5.3 uses its "
        "Q4_K_M-imml rows.",
        "Energy on the OUKITEL C51 (Unisoc T606), unplugged application runs of 30 items",
        ["Model", "Version", "Run", "Sample span (min)", "Items-only energy (J)", "Mean power over items (W)",
         "J per item (upper end of method-bias range)", "Correct of 30", "J per correct answer (sampling range)",
         "Output tokens", "J per output token", "Battery (%) first → last", "Whole-run integral vs gauge (%)"],
        rows,
        "Note. Items-only energy = trapezoid integral of |current| × voltage over sample pairs tagged with an "
        "item (waits, load and warm-up excluded). Method-bias range: in the four runs whose battery gauge fell by "
        "at least 10 points, the integral read 7.0–11.7 % below the gauge (nominal 5,150 mAh capacity, not "
        "measured), so the true value may be up to 1.132 × the integral. The sampling range divides by the Wilson "
        "95 % bounds of 30 items. Gauge comparisons for drops below 10 points are too coarse to interpret. Energy "
        "exists only for 4-bit files on Android.",
        "results/analysis/master_final/rq1_energy.csv (per-run sources in its source column; integral computed "
        "by build_ledger.integrate(), ledger b-energy); as MASTER_ANALYSIS.md Table M.13.")

    th = model_order(rd("extras_ios_thermal.csv"))
    th = th.sort_values(["_m", "run"])
    rows = []
    for r in th.itertuples():
        rows.append([ML[r.model], app_version(r.run, r.variant, shas), f"`{r.run[:15]}`", r.mode, r.power,
                     f1(100 * r.share_ge2_items), f1(r.s_to_state2),
                     f"{f1(r.first_decode_tps)} → {f1(r.last_decode_tps)}", sg(r.decode_change_pct, 0)])
    doc.tab(
        "{T} shows how quickly each iPhone 16 Pro run reached thermal state 2 (serious) and how far decoding "
        "slowed between the first and last long answers (Section 5.2.5).",
        "iPhone 16 Pro thermal state and decode drift per application run",
        ["Model", "Version", "Run", "Mode", "Power", "Item samples at state ≥ 2 (%)",
         "Seconds from first item sample to state 2", "Decode tok/s, first → last item with ≥ 32 output tokens",
         "Change (%)"],
        rows,
        "Note. The 28 non-resumed 30-item runs (resumed runs span an interruption). Every run reached state 2 "
        "(serious) during its items and none reached state 3. The first and last long items are gsm8k-263 and "
        "mgsm-sw-20, and the later one has the longer prompt, so the decode change mixes the thermal state with a "
        "longer context; whether it is thermal throttling is not measured.",
        "results/analysis/master_final/extras_ios_thermal.csv (per-run sources in its source column); as "
        "MASTER_ANALYSIS.md §5.8.")


def sec_xdevice(doc):
    doc.add("## C.7 Cross-Device Consistency")
    x = rd("rq3_xdevice_pairs.csv")
    for r in x.itertuples():
        if r.n:
            lo, hi = C.wilson(int(r.flips), int(r.n))
            assert close(100 * lo, r.flip_lo, 0.006) and close(100 * hi, r.flip_hi, 0.006), r
    strata = ["overall", "cap:knowledge", "cap:commonsense", "cap:maths", "cap:multilingual"]
    pairs = x[["A", "B", "item_set"]].drop_duplicates().itertuples()
    rows = []
    for p in pairs:
        cells = [p.A, p.B, p.item_set]
        for s in strata:
            g = x[(x.A == p.A) & (x.B == p.B) & (x.item_set == p.item_set) & (x.stratum == s)]
            if g.empty:
                cells.append("–")
                continue
            r = g.iloc[0]
            cells.append(f"{int(r.flips)}/{int(r.n)} ({f1(100 * (r.flips / r.n))} %), {int(r.identical_text)} "
                         f"identical; {int(r.A_only)}/{int(r.B_only)}, p {pval(r.p_mcnemar)}")
        rows.append(cells)
    doc.tab(
        "{T} compares the outputs of one GGUF file, Qwen3.5 2B Q4_K_M-imml, item by item across device and "
        "backend pairs; Table 5.6 summarises it.",
        "Item-level agreement of one file (Qwen3.5 2B Q4_K_M-imml) across devices and backends, with a same-device "
        "repeat control (Qwen3.5 2B F16)",
        ["Run A", "Run B", "Item set", "Overall", "Knowledge", "Commonsense", "Maths", "Multilingual"],
        rows,
        "Note. Cell = score flips / paired items (flip rate), number of identical output texts; A-only/B-only "
        "correct and exact McNemar p for the accuracy difference. Mac CPU ran maths items only, so its "
        "multiple-choice cells are empty and its overall cell covers the maths items. The last two rows are same-device controls on the Mac (Metal versus CPU "
        "on 450 maths items; F16 run repeated on Metal). The Wilson intervals of the flip rates are in the CSV.",
        "results/analysis/master_final/rq3_xdevice_pairs.csv (flip intervals recomputed and checked); as "
        "MASTER_ANALYSIS.md §4.3.1–4.3.2.",
        key="xdev")

    da = rd("rq3_device_accuracy.csv")
    rows = []
    for r in da.itertuples():
        assert close(100 * (r.k / r.n), r.acc_pct, 0.006), r
        rows.append([r.device, CAP_LABEL.get(r.stratum, r.stratum.replace("bench:", "").replace("lang:", "MGSM ")),
                     f"{int(r.k)}/{int(r.n)}", acc_ci(int(r.k), int(r.n)), pval(r.p_vs_mac_metal)])
    doc.tab(
        "{T} gives the accuracy of the same file on each device and backend, with the paired test against Mac "
        "Metal.",
        "Accuracy of Qwen3.5 2B Q4_K_M-imml per device and backend (common 810-item set, lenient scoring)",
        ["Device and backend", "Stratum", "Correct / items", "Accuracy % [Wilson 95 % CI]",
         "Exact McNemar p vs Mac Metal"],
        rows,
        "Note. No detectable difference in accuracy means p ≥ 0.05; it does not mean identical answers (see "
        "{ref:xdev} for flips).",
        "results/analysis/master_final/rq3_device_accuracy.csv (sources column names the run files).")

    io = model_order(rd("rq3_ios_identity.csv"))
    an = model_order(rd("rq3_android_app_vs_mac.csv"))
    rows = []
    for r in io.sort_values(["_m", "ios_run"]).itertuples():
        if not r.common:
            res = r.comparator
        else:
            res = f"{int(r.flips)} / {int(r.common)} flips, {int(r.identical_text)} identical texts"
            if bool(r.cross_backend):
                assert str(r.comparator).startswith("Mac CPU"), r.comparator
                res += " (vs Mac CPU, cross-backend)"
            else:
                assert str(r.comparator).startswith("Mac Metal"), r.comparator
        rows.append(["iPhone 16 Pro", ML[r.model], app_version(r.ios_run, r.variant, shas_cache()),
                     f"`{r.ios_run[:15]}`", r.sha12, res])
    for r in an.sort_values(["_m", "android_run"]).itertuples():
        if not r.common:
            res = r.comparator
        else:
            assert r.comparator == "Mac Metal", r.comparator
            res = f"{int(r.flips)} / {int(r.common)} flips, {int(r.identical_text)} identical texts"
        rows.append(["OUKITEL C51", ML[r.model], app_version(r.android_run, r.variant, shas_cache()),
                     f"`{r.android_run[:15]}`", r.sha12, res])
    doc.tab(
        "{T} compares every phone application run (the 30-item runs and the 810-item iPhone run) with the Mac run "
        "of the same file (same SHA-256), which is the identity check of decision F1.",
        "Phone application runs versus the Mac run of the same file",
        ["Phone", "Model", "Version", "Run", "SHA-256 prefix", "Result vs Mac run of the same file (backend)"],
        rows,
        "Note. The comparator is the Mac Metal run of the same file, except for the Gemma 4 E2B and Qwen3.5 4B Q8_0 "
        "iPhone runs, marked \"vs Mac CPU, cross-backend\": their Mac Metal runs ran out of memory, so they are "
        "compared with the Mac CPU run. The other iPhone rows compare the same Metal backend on two devices. The "
        "OUKITEL C51 runs the CPU path, which quantizes activations to 8 bits, so text differences are expected "
        "there (Section 2.7.3).",
        "results/analysis/master_final/rq3_ios_identity.csv (comparator and cross_backend columns) and "
        "rq3_android_app_vs_mac.csv; as MASTER_ANALYSIS.md §4.3.4–4.3.5.")

    pa = model_order(rd("rq3_parity.csv"))
    pa = pa.sort_values(["platform", "_m", "app_run"])
    rows = []
    for r in pa.itertuples():
        rows.append([r.platform.replace("ios", "iPhone 16 Pro").replace("android", "OUKITEL C51"), ML[r.model],
                     app_version(r.app_run, r.variant, shas_cache()), f"`{r.app_run[:15]}`",
                     "yes" if bool(r.designated) else "no", os.path.basename(r.reference),
                     f"{int(r.identical_text)}/{int(r.common)}", f"{int(r.identical_tokens)}/{int(r.common)}",
                     str(int(r.score_flips))])
    doc.tab(
        "{T} lists the parity checks between the application and the server reference on the same phone "
        "(stock `llama-server` on Android; an earlier in-app `llama_server()` on iOS; Sections 4.4 and 4.6.1).",
        "Application versus the server reference on the same phone and file",
        ["Phone", "Model", "Version", "Application run", "Designated pair", "Reference file (results/raw/)",
         "Identical texts", "Identical token counts", "Score flips"],
        rows,
        "Note. Designated pair = the one file per model and phone fixed in advance as the parity test.",
        "results/analysis/master_final/rq3_parity.csv; as MASTER_ANALYSIS.md §4.3.3 and Table 4.4.")

    nf = model_order(rd("rq3_noise_floor_labels.csv"))
    nf["_v"] = nf["variant_vs_anchor"].map({v: i for i, v in enumerate(C.CORE_STEPS)})
    rows = []
    for (floor, m, v), g in nf.sort_values(["floor", "_m", "_v"]).groupby(["floor", "model", "variant_vs_anchor"],
                                                                           sort=False):
        cells = [{"android_cpu_810": "OUKITEL C51 CPU vs Mac Metal (810 items)",
                  "mac_cpu_450": "Mac CPU vs Mac Metal (450 maths items)"}[floor], ML[m], vlabel(v)]
        for s in CAPS:
            h = g[g.stratum == s]
            if h.empty:
                cells.append("–")
                continue
            r = h.iloc[0]
            cells.append(f"{int(r.flips)}/{int(r.n)} vs {int(r.floor_flips)}/{int(r.floor_n)}: {r.paired_label} "
                         f"(Holm p {pval(r.paired_p_holm)})" if not pd.isna(r.paired_p_holm) else
                         f"{int(r.flips)}/{int(r.n)} vs {int(r.floor_flips)}/{int(r.floor_n)}: {r.label}")
        rows.append(cells)
    doc.tab(
        "{T} compares the number of items each quantized version flips against its anchor with the number of "
        "items that flip between backends for one file (the noise floor), per capability (Section 5.4.4).",
        "Quantization flips against the noise floor",
        ["Noise floor", "Model", "Version vs anchor", "Knowledge", "Commonsense", "Maths", "Multilingual"],
        rows,
        "Note. Cell = quantization flips / items vs floor flips / items, then the label of the paired rule: exact "
        "McNemar test of quantization-only against floor-only flips on the shared items, Holm-adjusted over the "
        "strata of the model × version pair (\"above floor\" = significantly more quantization flips; \"below "
        "floor\" = significantly fewer). A flip counts changes in both directions, so it does not measure accuracy "
        "loss ({ref:own} and {ref:c810} do). Both floors come from one file, Qwen3.5 2B Q4_K_M-imml; for the "
        "other models the paired rule pairs different models on the same items and is only indicative, and flip "
        "rates are limited by base accuracy (Llama 3.2 1B). For Gemma 4 E2B and Qwen3.5 4B the anchor ran on the "
        "Mac CPU, so their quantization flips also contain a backend change. Part of the Android floor may be "
        "session-to-session variation on the OUKITEL C51 CPU rather than the backend change alone (Appendix G.5; "
        "MASTER_ANALYSIS.md RQ3 key finding 6, Table M.55).",
        "results/analysis/master_final/rq3_noise_floor_labels.csv (columns paired_label, paired_p_holm); floor runs "
        "results/quant/acc/mac-qwen3.5-2b-Q4_K_M-imml{,-mc,-cpu}.jsonl and "
        "android-qwen3.5-2b-Q4_K_M-imml-{mc,math30}.jsonl; as MASTER_ANALYSIS.md Tables M.49 and M.50.")


_SHAS = {}


def shas_cache():
    if not _SHAS:
        _SHAS.update(sha_by_run())
    return _SHAS


def guidance_costs_full():
    """(device, model, version) -> decode, s_mc, s_ma, mem, energy at full precision, selected exactly as
    guidance.device_evidence() selects them (read-only CSV inputs plus mac_speed_full())."""
    E = {}
    app = rd("rq1_app_runs.csv")
    for r in app.itertuples():
        if r.platform == "ios" and str(r.plan).startswith("ios-ladder"):
            k = ("iphone", r.model, r.variant)
            assert k not in E, k
            E[k] = dict(decode=r.decode_agg_tps, s_mc=r.s_per_MC_item_mean, s_ma=r.s_per_maths_item_mean,
                        mem=r.ios_phys_footprint_peak_mib, energy=None, resumed=int(r.resumes) > 0)
    for _, r in rd("rq1_llama_bench.csv").iterrows():
        E[("android", r["model"], r["phone_file_tag"])] = dict(decode=float(r["tg64_tps"]), s_mc=None, s_ma=None,
                                                                mem=None, energy=None)
    for r in app.itertuples():
        k = ("android", r.model, r.variant)
        if r.platform != "android" or k not in E:
            continue
        want = (r.variant == "Q4_K_M-imml" and r.mode == "unplugged") or (r.variant == "Q4_K_M" and r.mode == "test")
        if not want or "app_run" in E[k]:
            continue
        E[k].update(app_run=r.run_id, s_mc=r.s_per_MC_item_mean, s_ma=r.s_per_maths_item_mean,
                    mem=r.android_vmrss_peak_mib, resumed=int(r.resumes) > 0)
    for r in rd("rq1_energy.csv").itertuples():
        k = ("android", r.model, r.variant)
        if k in E:
            E[k]["energy"] = r.J_per_item
    for (m, v), x in mac_speed_full().items():
        if C.runs()[("mac", m, v)].backend.startswith("Metal"):
            E[("mac", m, v)] = dict(decode=x["dec"], s_mc=x["s_mc"], s_ma=x["s_ma"], mem=None, energy=None)
    for k, x in E.items():  # NaN -> None
        for f in ("s_mc", "s_ma", "mem", "energy"):
            if x.get(f) is not None and isinstance(x[f], float) and math.isnan(x[f]):
                x[f] = None
    return E


def sec_guidance(doc):
    doc.add("## C.8 Deployment Guidance")
    g = rd("guidance.csv")
    g = g[g.decode_floor_tps == "5.0"]
    cand = rd("guidance_candidates.csv").set_index(["device", "task", "model", "version"])
    dev = {"iphone": "iPhone 16 Pro", "android": "OUKITEL C51", "mac": "MacBook Air M1 (8 GB)"}
    task = {"knowledge": "knowledge", "commonsense": "commonsense", "en_maths": "English maths",
            "ml_maths": "multilingual maths"}
    full = guidance_costs_full()
    rows = []
    any_resumed = False
    for r in g.itertuples():
        assert close(100 * (r.k / r.n), r.acc_pct, 0.006), r
        c = cand.loc[(r.device, r.task, r.model, r.version)]
        x = full[(r.device, r.model, r.version)]
        kind = "s_mc" if r.task in ("knowledge", "commonsense") else "s_ma"
        spi_v, mem_v, en_v = x.get(kind), x.get("mem"), x.get("energy")
        # the guidance CSVs keep 3 (time, decode) or 1 (memory, energy) decimals: check, then print full precision
        for got, want, tol in ((spi_v, c.s_per_item_task_kind, 0.00051), (mem_v, c.memory_mib, 0.051),
                               (en_v, c.energy_J_per_item, 0.051), (x["decode"], r.decode_tps, 0.00051)):
            assert (got is None and pd.isna(want)) or close(got, float(want), tol), (r.device, r.model, r.version,
                                                                                      got, want)
        mem = "–" if mem_v is None else thou(mem_v)
        energy = "–" if en_v is None else thou(en_v)
        spi = "–" if spi_v is None else f"{spi_v:.2f}"
        p = "–" if pd.isna(r.p_mcnemar_vs_recommended) else pval(r.p_mcnemar_vs_recommended)
        same = {1: "yes", 0: "no"}.get(int(r.same_recommendation_under_capped_wrong), "–")
        # resumed app run (Table C.19): mark it, as MASTER_ANALYSIS.md Table M.87 does
        dag = " †" if x.get("resumed") else ""
        any_resumed = any_resumed or bool(dag)
        rows.append([dev[r.device], task[r.task], r.role, ML[r.model], vlabel(r.version), f"{int(r.k)}/{int(r.n)}",
                     acc_ci(int(r.k), int(r.n)), p, f"{x['decode']:.2f}", r.decode_source + dag, spi, mem, energy,
                     same])
    doc.tab(
        "{T} gives the full record behind Table 5.8: accuracy with its interval, the comparison with the "
        "recommended file and the costs measured on each device.",
        "Recommended file per device and task at a decode floor of 5 tokens per second, with costs",
        ["Device", "Task", "Role", "Model", "Version", "Correct / items", "Accuracy % [Wilson 95 % CI]",
         "Exact McNemar p vs recommended", "Decode tok/s", "Decode source", "s per item of this kind",
         "Peak memory (MiB)", "Energy (J per item)", "Same choice under capped = wrong"],
        rows,
        "Note. Accuracy is measured on the Mac (common 810-item set, lenient). Memory is peak phys_footprint on "
        "the iPhone and peak VmRSS on the OUKITEL C51; energy exists only for OUKITEL C51 Q4_K_M-imml runs. The "
        "OUKITEL C51 decode floor uses llama-bench tg64, which is higher than the sustained application rate "
        "(ratio 0.71–0.95), so OUKITEL C51 picks near the floor may not hold in sustained use. \"Not offered "
        "(language fidelity)\" = the file answers most non-English maths questions in another script. The rule "
        "and its tie-breaks were chosen after the results were known (Section 3.9.7)." +
        (" † = resumed application run (Table C.19): its per-item times are measured per row, but its total wall "
         "time and thermal history are not comparable (MASTER_ANALYSIS.md Table M.87), and resumed runs are not "
         "timing evidence (MASTER_ANALYSIS.md Limitations), so its decode rate and time per item are indicative "
         "only." if any_resumed else ""),
        "results/analysis/master_final/guidance.csv (decode_floor_tps 5.0) joined with guidance_candidates.csv; "
        "cost cells printed from their full-precision sources (as guidance.device_evidence: iPhone ladder runs and "
        "OUKITEL app runs in rq1_app_runs.csv, OUKITEL decode = llama-bench tg64 in rq1_llama_bench.csv, energy "
        "J_per_item in rq1_energy.csv, Mac = full-precision harness timings as in Table C.18) and checked against "
        "the rounded guidance_candidates.csv / guidance.csv values; app/tg64 ratios: guidance_app_tg64_ratios.csv; "
        "as MASTER_ANALYSIS.md Table M.87 (which prints one decimal).")


def sec_rq4(doc):
    doc.add("## C.9 RQ4: Automatic Scoring Versus the Rubric-Based LLM Judge")
    pv = model_order(rd("per_version_auto_vs_judge.csv", RQ4))
    vo = {"ANCHOR": 0, "Q4_K_M": 1, "Q4_K_M-imml": 2, "Q2_K-imml": 3}
    pv["_v"] = pv["vkey"].map(vo)
    pv["_m"] = pv["_m"].fillna(len(MODELS))  # pooled rows last
    pv = pv.sort_values(["_m", "_v"])
    rows = []
    for r in pv.itertuples():
        pooled = r.model.startswith("POOLED")
        if pooled:
            lab, ver, nj = "Pooled (mean of 5 models)", ("anchor" if r.vkey == "ANCHOR" else vlabel(r.version)), \
                f"– / {int(r.n_outputs)}"
        else:
            lab, ver, nj = ML[r.model], vlabel(r.version), f"{int(r.n_judged)}/{int(r.n_outputs)}"
        rows.append([lab, ver, nj, f1(100 * r.auto_lenient), f1(100 * r.auto_strict) if not pooled else "–",
                     f1(100 * r.auto_capped_wrong) if not pooled else "–", f1(100 * r.judge_c2),
                     f1(100 * r.judge_acceptable),
                     f"{sg(100 * r.gap_lenient)} [{sg(100 * r.gap_lo)}, {sg(100 * r.gap_hi)}]"])
    doc.tab(
        "{T} compares, for every model and version, the automatic maths accuracy with the accuracy accepted by "
        "the rubric-based LLM judge on the same sampled outputs.",
        "Automatic versus judge-accepted maths accuracy per model and version (design-weighted, %)",
        ["Model", "Version", "Judged / sampled outputs", "Automatic, lenient", "Automatic, strict",
         "Automatic, capped = wrong", "Judge correctness = 2", "Judge-accepted", "Gap = lenient − accepted, pp "
                                                                                 "[95 % CI]"],
        rows,
        "Note. 48 GSM8K and MGSM items per model, the same items for all four versions (Qwen3.5 4B anchor: 30 "
        "outputs, no th, bn or sw). Judge-accepted = correctness 2 and fluency ≥ 1 (judge 1, claude-opus-5-5). "
        "Accuracies use design weights; automatic values are on the judged outputs. CI = 10,000-resample "
        "bootstrap within model × benchmark/language cells (seed 20261210). Per-model values are exploratory; only "
        "pooled values are confirmatory. Pooled rows = unweighted mean over the five models (descriptive; outputs "
        "column gives the sampled outputs pooled).",
        "results/analysis/rq4/out/per_version_auto_vs_judge.csv (written by scripts/analysis/rq4/analyse.py); as "
        "RQ4_ANALYSIS.md §5.")

    ag = rd("agreement_auto_vs_judge1.csv", RQ4)
    ag = ag[ag.model == "all"]
    ag["_v"] = ag["version"].map(vo)
    rows = []
    for r in ag.sort_values("_v").itertuples():
        rows.append([vlabel(r.version) if r.version != "ANCHOR" else "anchor", str(int(r.n)),
                     f"{r.kappa_auto_vs_c2:.3f} [{r.kappa_auto_vs_c2_lo:.3f}, {r.kappa_auto_vs_c2_hi:.3f}]",
                     f1(100 * r.agree_auto_vs_c2),
                     f"{r.kappa_auto_vs_acceptable:.3f} [{r.kappa_auto_vs_acceptable_lo:.3f}, "
                     f"{r.kappa_auto_vs_acceptable_hi:.3f}]", f1(100 * r.agree_auto_vs_acceptable)])
    jj = rd("agreement_judge1_vs_judge2.csv", RQ4).iloc[0]
    notes = ("Note. Unweighted Cohen's κ over the sampled outputs of the five models, with a bootstrap 95 % CI "
             "(exploratory per version). Judge 1 versus judge 2 (claude-sonnet-5-5) on the 236-output subset: "
             f"κ for the binary label \"correctness = 2\" {jj.c2_kappa:.3f} [{jj.c2_kappa_lo:.3f}, {jj.c2_kappa_hi:.3f}] "
             f"(n = {int(jj.c2_n)}); κ for acceptable {jj.acceptable_kappa:.3f} [{jj.acceptable_kappa_lo:.3f}, "
             f"{jj.acceptable_kappa_hi:.3f}] (agreement {100 * jj.acceptable_agree:.1f} %); quadratic-weighted κ "
             f"for correctness {jj.correctness_kappa_quadratic:.3f} and for fluency "
             f"{jj.fluency_kappa_quadratic:.3f}. Both judges are Claude models, so their agreement probably "
             "overstates the agreement an independent judge or a human would reach. Researcher-versus-judge "
             "agreement (correctness only) is given in Table C.33.")
    doc.tab(
        "{T} reports agreement between the automatic score and judge 1 by version; the agreement between the two "
        "judges is given in its note.",
        "Agreement between the automatic score (lenient) and judge 1, by version",
        ["Version", "Outputs", "κ auto vs correctness = 2 [95 % CI]", "Agreement (%)",
         "κ auto vs acceptable [95 % CI]", "Agreement (%)"],
        rows, notes,
        "results/analysis/rq4/out/agreement_auto_vs_judge1.csv (model = all) and agreement_judge1_vs_judge2.csv; "
        "as RQ4_ANALYSIS.md §3–4.")

    h1 = model_order(rd("H1_gap_contrast.csv", RQ4).fillna({"model": "POOLED"}))
    h2 = rd("H2_delta_auto_vs_judge.csv", RQ4)
    h2 = h2[h2.primary == 1]
    rows = []
    for m in MODELS + ["POOLED"]:
        a = h1[h1.model.str.startswith("POOLED")] if m == "POOLED" else h1[h1.model == m]
        b = h2[h2.model.str.startswith("POOLED")] if m == "POOLED" else h2[h2.model == m]
        a, b = a.iloc[0], b.iloc[0]
        lab = "Pooled (mean of 5 models; confirmatory)" if m == "POOLED" else ML[m]
        mc = "–" if pd.isna(b.mcnemar_auto_b) else \
            f"{int(b.mcnemar_auto_b)}/{int(b.mcnemar_auto_c)}, {pval_half_up(b.p_auto_holm)}"
        mj = "–" if pd.isna(b.mcnemar_judge_b) else \
            f"{int(b.mcnemar_judge_b)}/{int(b.mcnemar_judge_c)}, {pval_half_up(b.p_judge_holm)}"
        rows.append([lab, f"{sg(100 * a.estimate)} [{sg(100 * a.lo)}, {sg(100 * a.hi)}] (n {int(a.n_items)})",
                     f"{sg(100 * b.delta_auto)} [{sg(100 * b.delta_auto_lo)}, {sg(100 * b.delta_auto_hi)}]",
                     f"{sg(100 * b.delta_judge)} [{sg(100 * b.delta_judge_lo)}, {sg(100 * b.delta_judge_hi)}]",
                     f"{sg(100 * b.D)} [{sg(100 * b.D_lo)}, {sg(100 * b.D_hi)}] (n {int(b.n_items)})", mc, mj])
    doc.tab(
        "{T} gives the two pre-registered hypotheses per model and pooled; Table 5.7 reports the pooled row.",
        "RQ4 hypotheses H1 and H2 per model and pooled (pp, 95 % CI)",
        ["Model", "H1: gap(Q2_K-imml) − gap(Q4_K_M-imml)", "H2: Δ automatic, anchor → Q2_K-imml",
         "Δ judge-accepted", "D = Δ judge − Δ automatic", "McNemar automatic b/c, Holm p",
         "McNemar judge b/c, Holm p"],
        rows,
        "Note. H1 is supported if the pooled CI lies above 0; H2 if the pooled D lies below 0. Per-model rows are "
        "exploratory. McNemar tests are unweighted on the sampled items, Holm-corrected over the five models; b = "
        "anchor-only correct or acceptable, c = version-only.",
        "results/analysis/rq4/out/H1_gap_contrast.csv and H2_delta_auto_vs_judge.csv (primary = 1); as "
        "RQ4_ANALYSIS.md §6.")

    pc = rd("protocol_comparison.csv", RQ4)
    rows = []
    for r in pc.itertuples():
        rows.append([{"lenient": "lenient", "strict": "strict", "capped_wrong": "capped = wrong"}[r.rule],
                     str(int(r.n)), f"{r.kappa_vs_acceptable:.3f} [{r.kappa_lo:.3f}, {r.kappa_hi:.3f}]",
                     f1(100 * r.agree_vs_acceptable), f1(100 * r.mean_abs_delta_bias), sg(100 * r.mean_delta_bias),
                     f"{sg(100 * r.pooled_D_Q2)} [{sg(100 * r.pooled_D_Q2_lo)}, {sg(100 * r.pooled_D_Q2_hi)}]"])
    doc.tab(
        "{T} compares the three automatic scoring rules as evaluation protocols against the judge (Section 5.5.4).",
        "Automatic scoring rules compared against judge-accepted labels",
        ["Rule", "Outputs", "κ vs acceptable [95 % CI]", "Agreement (%)",
         "Mean |Δ judge − Δ automatic| (pp, 15 contrasts)", "Mean signed bias (pp)",
         "Pooled D, anchor → Q2_K-imml (pp) [95 % CI]"],
        rows,
        "Note. A negative D means the automatic rule understates the judged loss. No rule's pooled D interval "
        "includes 0.",
        "results/analysis/rq4/out/protocol_comparison.csv; as RQ4_ANALYSIS.md §10.")

    # Researcher-scored subset (scored 2026-12-14; correctness only, fluency excluded: RQ4_PROTOCOL.md §10).
    subsets = [("", "all scored outputs"), ("_SENSITIVITY_excl_2_exposed", "without the 2 exposed outputs"),
               ("_SENSITIVITY_excl_defective_refs", "without the defective-reference outputs")]
    rows = []
    conf = {}

    def pct(share, n):
        """Agreement % from the count behind the share, rounded half-up once (as in RQ4_ANALYSIS.md §8)."""
        from decimal import Decimal, ROUND_HALF_UP
        k = round(share * n)
        assert abs(k / n - share) < 1e-9
        return str((Decimal(100 * k) / Decimal(n)).quantize(Decimal("0.1"), rounding=ROUND_HALF_UP))
    for j in (1, 2):
        for suf, lab in subsets:
            r = rd(f"agreement_researcher_vs_judge{j}{suf}.csv", RQ4).iloc[0]
            assert int(r.fluency_n) == 0 and int(r.acceptable_n) == 0   # fluency excluded: no acceptable label
            assert int(r.c2_n) == int(r.correctness_n)
            rows.append([f"Judge {j}", lab, str(int(r.c2_n)), pct(r.c2_agree, int(r.c2_n)),
                         f"{r.c2_kappa:.3f} [{r.c2_kappa_lo:.3f}, {r.c2_kappa_hi:.3f}]",
                         pct(r.correctness_agree, int(r.correctness_n)),
                         f"{r.correctness_kappa_quadratic:.3f} [{r.correctness_kappa_quadratic_lo:.3f}, "
                         f"{r.correctness_kappa_quadratic_hi:.3f}]"])
        cf = rd(f"agreement_researcher_vs_judge{j}_confusion.csv", RQ4)
        conf[j] = {(int(a.researcher), int(getattr(a, f"judge{j}"))): int(a.n) for a in cf.itertuples()}
    ra = rd("EXPLORATORY_researcher_vs_auto.csv", RQ4).set_index("subset")
    for key, (suf, lab) in zip(["all", "excl_2_exposed", "excl_defective_refs"], subsets):
        r = ra.loc[key]
        rows.append(["Automatic, lenient (exploratory)", lab, str(int(r.n)), pct(r.agree, int(r.n)),
                     f"{r.kappa_auto_vs_researcher_c2:.3f} [{r.kappa_lo:.3f}, {r.kappa_hi:.3f}]", "–", "–"])
    ac = rd("EXPLORATORY_researcher_vs_auto_confusion.csv", RQ4)
    ac = {(int(a.auto_correct), int(a.researcher_c2)): int(a.n) for a in ac[ac.subset == "all"].itertuples()}

    def cell(d, k):
        return d.get(k, 0)
    notes = ("Note. Scored by the researcher (one rater, not blind to the study hypotheses, and aware of the RQ4 judge "
             "results before scoring); correctness only. 80 outputs of the judge-1 sample, 4 per model × version (one "
             "English and one non-English output that the automatic score marked correct, and one of each that it "
             "marked wrong), shown with model, version and automatic score hidden. The researcher used only "
             "correctness 0 and 2 and skipped none. Fluency was excluded because it was not rated independently of "
             "correctness (every output with correctness 0 also had fluency 0, English outputs included), so no "
             "fluency, acceptable-label or κ(acceptable) statistic exists for the researcher. Binary = correctness 2 "
             "versus not; 0/1/2 rows compare the researcher's two levels with the judges' three and mostly count the "
             "judges' partial-credit labels as disagreements. n is below 80 (judge 1) and 73 (judge 2 overlap) where "
             "the judge skipped correctness. Researcher 0 against judge 1 correctness 0/1/2: "
             f"{cell(conf[1], (0, 0))}/{cell(conf[1], (0, 1))}/{cell(conf[1], (0, 2))}; researcher 2: "
             f"{cell(conf[1], (2, 0))}/{cell(conf[1], (2, 1))}/{cell(conf[1], (2, 2))}. Against judge 2: "
             f"{cell(conf[2], (0, 0))}/{cell(conf[2], (0, 1))}/{cell(conf[2], (0, 2))} and "
             f"{cell(conf[2], (2, 0))}/{cell(conf[2], (2, 1))}/{cell(conf[2], (2, 2))}. Automatic wrong: researcher "
             f"0 on {cell(ac, (0, 0))}, 2 on {cell(ac, (0, 1))}; automatic correct: researcher 0 on {cell(ac, (1, 0))}, "
             f"2 on {cell(ac, (1, 1))}. Unweighted Cohen's κ (binary) and quadratic-weighted κ (0/1/2) with a "
             "10,000-resample bootstrap 95 % CI over outputs (seed 20261210). The researcher-versus-automatic rows "
             "were added after the scores existed and are exploratory; the two sensitivity variants were fixed "
             "before scoring.")
    doc.tab(
        "{T} gives the agreement of the researcher's correctness scores with both judges and with the automatic "
        "score (Section 5.5.5).",
        "Researcher-scored subset: agreement on correctness with judge 1, judge 2 and the automatic score",
        ["Compared with", "Outputs", "n", "Binary agreement (%)", "Binary κ [95 % CI]", "0/1/2 agreement (%)",
         "0/1/2 quadratic-weighted κ [95 % CI]"],
        rows, notes,
        "results/analysis/rq4/out/agreement_researcher_vs_judge1.csv, agreement_researcher_vs_judge2.csv, their "
        "_SENSITIVITY_excl_2_exposed and _SENSITIVITY_excl_defective_refs variants and _confusion.csv files, "
        "EXPLORATORY_researcher_vs_auto.csv and EXPLORATORY_researcher_vs_auto_confusion.csv (written by "
        "scripts/analysis/rq4/analyse.py); as RQ4_ANALYSIS.md §8.")

    bv = rd("EXPLORATORY_researcher_subset_accuracy_by_version.csv", RQ4)
    bv = bv[bv.model == "POOLED"]
    rows = []
    for r in bv.itertuples():
        assert int(r.n_researcher) == int(r.n_auto) == int(r.n)
        rows.append([vlabel(r.version) if r.version != "ANCHOR" else "anchor", str(int(r.n)),
                     f1(100 * r.researcher_c2), f1(100 * r.auto_correct),
                     f"{f1(100 * r.judge1_c2)} ({int(r.n_judge1)})", f"{f1(100 * r.judge2_c2)} ({int(r.n_judge2)})"])
    doc.tab(
        "{T} shows the share of the 80 outputs marked correct by each rater, per version.",
        "Researcher-scored subset: share marked correct per version (exploratory, descriptive, %)",
        ["Version", "Outputs", "Researcher, correctness 2", "Automatic, lenient", "Judge 1, correctness 2 (n)",
         "Judge 2, correctness 2 (n)"],
        rows,
        "Note. Unweighted shares over the five models (4 outputs per model and version). The subset was built so "
        "that about half of each cell is automatic-correct, so these are not accuracy estimates. Added after the "
        "scores existed; exploratory.",
        "results/analysis/rq4/out/EXPLORATORY_researcher_subset_accuracy_by_version.csv (model = POOLED; the file "
        "also has per-model rows); as RQ4_ANALYSIS.md §8.")


# ------------------------------------------------------------------ main

def build():
    doc = Doc()
    sec_files(doc)
    sec_accuracy(doc)
    sec_tests(doc)
    sec_rq3(doc)
    sec_efficiency(doc)
    sec_xdevice(doc)
    sec_guidance(doc)
    sec_rq4(doc)
    return BEGIN_MARK + "\n\n" + doc.text() + "\n" + END_MARK


def splice(path, block):
    with open(path, encoding="utf-8") as f:
        text = f.read()
    i, j = text.find(BEGIN_MARK), text.find(END_MARK)
    if i < 0 or j < 0 or j < i:
        raise SystemExit(f"markers not found in {path}")
    return text[:i] + block + text[j + len(END_MARK):]


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--write-into", metavar="FILE")
    ap.add_argument("--check", metavar="FILE")
    args = ap.parse_args()
    block = build()
    if args.write_into:
        new = splice(args.write_into, block)
        with open(args.write_into, "w", encoding="utf-8") as f:
            f.write(new)
        n_tab = len([ln for ln in block.splitlines() if re.match(r"Table C\.\d+: ", ln)])
        print(f"wrote {n_tab} tables into {args.write_into}")
    elif args.check:
        with open(args.check, encoding="utf-8") as f:
            cur = f.read()
        if splice(args.check, block) != cur:
            print("appendix tables are OUT OF DATE", file=sys.stderr)
            sys.exit(1)
        print("appendix tables up to date")
    else:
        sys.stdout.write(block + "\n")


if __name__ == "__main__":
    main()
