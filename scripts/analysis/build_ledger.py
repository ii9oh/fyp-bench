#!/usr/bin/env python3
"""Build the experiment ledger, FYP Guide/18_EXPERIMENT_LEDGER.md, from the result files.

Read-only over fyp-bench/results/, fyp-bench/models/, fyp-bench/requests/, fyp-bench/data/items/ and the
FYP Guide planning docs. It never runs a model, llama.cpp binary, adb, xcrun or flutter. The only process it
starts is `python -m bench.parity` (a pure-Python comparison of two result files). The only file it writes
is the --out file, and it refuses an --out path under results/ or models/. Re-run from fyp-bench/:

    ~/myenv/bin/python3 scripts/analysis/build_ledger.py --hash     # authoritative: also sha256 every GGUF on disk (reads ~75 GB)
    ~/myenv/bin/python3 scripts/analysis/build_ledger.py --out /tmp/ledger_fast.md   # fast check, no re-hashing

Only the --hash output is authoritative for model-file hashes. Without --hash, the files that have no recorded
hash (the F16 masters) cannot be checked: their cells say "not verified this run" and their result files are
attributed by file name only. Everything else is identical between the two modes.

The output is deterministic: no wall-clock timestamp is written; the only date in it is the newest
modification time among the primary input files under results/, so two runs over unchanged inputs (with the same
flags) give byte-identical files.

Sections: (a) accuracy runs, (b) app runs, (c) parity, repeats and cross-device pairs, (d) llama-bench speed,
(e) memory / load modes, (f) KLD, (g) model files, (h) gaps and incidents, (i) checks of numbers quoted in the
planning docs, (j) inventory of every file under results/.
"""
import argparse
import collections
import csv
import datetime as dt
import glob
import hashlib
import json
import math
import os
import re
import statistics
import subprocess
import sys

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
GUIDE = os.path.abspath(os.path.join(ROOT, "..", "FYP Guide"))
sys.path.insert(0, ROOT)
from bench import parity as parity_mod  # noqa: E402  (the compare() used by `python -m bench.parity`)
from bench.flips import mcnemar_exact  # noqa: E402  (exact two-sided McNemar, integer arithmetic)


def R(*p):
    return os.path.join(ROOT, *p)


def rel(p):
    return os.path.relpath(p, ROOT)


# OUKITEL C51 battery capacity as used in 01_PROJECT_STATUS.md (2026-10-26 and 2026-12-02 entries). It is an input
# constant, not measured and not recorded in any result file; the ledger text says so (BATTERY_SOURCE).
BATTERY_MAH = 5150
BATTERY_SOURCE = ("5,150 mAh = the OUKITEL C51 battery capacity used in 01_PROJECT_STATUS (2026-10-26 and 2026-12-02 "
                  "entries), taken as the nominal rating; it is not measured and not recomputed from any result file "
                  "(from 01_PROJECT_STATUS, not recomputed). The real capacity of this battery may differ, which scales "
                  "every gauge figure and every *integral vs gauge* percentage by the same factor")
Z95 = 1.959964
MODEL_ORDER = ["llama-3.2-1b-instruct", "qwen3.5-2b", "gemma-4-e2b-it", "phi-4-mini-instruct", "qwen3.5-4b"]
MODEL_FILE = {"llama-3.2-1b-instruct": "Llama-3.2-1B-Instruct", "qwen3.5-2b": "Qwen3.5-2B",
              "gemma-4-e2b-it": "gemma-4-E2B-it", "phi-4-mini-instruct": "Phi-4-mini-instruct",
              "qwen3.5-4b": "Qwen3.5-4B"}
FILE_MODEL = {v: k for k, v in MODEL_FILE.items()}
HF_REPO = {"Llama-3.2-1B-Instruct": "unsloth/Llama-3.2-1B-Instruct", "Qwen3.5-2B": "Qwen/Qwen3.5-2B",
           "Qwen3.5-4B": "Qwen/Qwen3.5-4B", "Phi-4-mini-instruct": "microsoft/Phi-4-mini-instruct",
           "gemma-4-E2B-it": "google/gemma-4-E2B-it"}
# Model used to compute each ladder imatrix (prep_ladder.sh 2nd argument). Evidence: results/logs/final_mac3.log
# "imatrix Llama-3.2-1B-Instruct from F16 done", "imatrix gemma-4-E2B-it from Q4_K_M done", "imatrix Qwen3.5-4B
# from Q4_K_M done"; results/logs/final_mac.log "imatrix Phi-4-mini-instruct from Q8_0 done".
IMSRC = {"Llama-3.2-1B-Instruct": "F16", "Phi-4-mini-instruct": "Q8_0", "gemma-4-E2B-it": "Q4_K_M",
         "Qwen3.5-4B": "Q4_K_M"}
VARIANT_ORDER = ["F16", "F16-rep", "Q8_0", "Q8_0-cpu", "Q4_K_M", "Q4_K_M-imml", "Q4_K_M-imml-cpu", "Q4_K_M-imen",
                 "Q4_K_M-imkn", "Q4_0-imml", "IQ4_NL-imml", "Q3_K_M-imml", "Q2_K-imml", "Q2_K-imen", "Q2_K-imkn"]
BENCH = ["mmlu", "arc_challenge", "hellaswag", "gsm8k", "mgsm"]
BENCH_LABEL = {"mmlu": "MMLU", "arc_challenge": "ARC-C", "hellaswag": "HellaSwag", "gsm8k": "GSM8K", "mgsm": "MGSM"}
LANGS = ["en", "zh", "ja", "th", "bn", "sw"]
MC = {"mmlu", "arc_challenge", "hellaswag"}
MATH = {"gsm8k", "mgsm"}
SET_LABEL = {"MC600": "MC 600 (MMLU 200 + ARC-C 200 + HellaSwag 200)",
             "MATH450": "maths 450 (GSM8K 150 + MGSM 6×50)",
             "MATH210": "maths 210 (GSM8K 30 + MGSM 6×30, the xplat810 maths subset)",
             "SMOKE30": "smoke 30 (3 per MC benchmark, 3 GSM8K, 3 × 6 MGSM)",
             "XPLAT810": "xplat 810 (MC 600 + maths 210)"}
ANDROID_THERMAL = "Android `PowerManager.currentThermalStatus`: 0 none, 1 light, 2 moderate, 3 severe, 4 critical"
IOS_THERMAL = "iOS `ProcessInfo.thermalState`: 0 nominal, 1 fair, 2 serious, 3 critical"

CLAIMS = []  # (section, doc + location, what, claimed, recomputed text, verdict)


# ------------------------------------------------------------------ generic helpers

def read_jsonl(path):
    rows, bad = [], 0
    with open(path, encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            try:
                rows.append(json.loads(line))
            except json.JSONDecodeError:
                bad += 1
    return rows, bad


def read_lines(path):
    """Lines split on "\n" only, so line numbers match `grep -n` / `wc -l` (text-mode reading would also split on the
    lone carriage returns that progress bars leave in some console logs)."""
    with open(path, encoding="utf-8", errors="replace", newline="") as f:
        return [l[:-1] if l.endswith("\r") else l for l in f.read().split("\n")]


_LLAMA_FIRST = None


def llama_first_convert():
    """Evidence that the first Llama 3.2 1B download + conversion (2026-12-04, `results/logs/final_mac.log`) produced an
    F16 file that does not load, and that the step was redone on 2026-12-05 (`results/logs/final_mac3.log`).
    Returns 1-based line numbers (as `grep -n`) and hashes, or None when the logs are missing. Cached."""
    global _LLAMA_FIRST
    if _LLAMA_FIRST is not None:
        return _LLAMA_FIRST or None
    p1, p3 = R("results", "logs", "final_mac.log"), R("results", "logs", "final_mac3.log")
    if not (os.path.exists(p1) and os.path.exists(p3)):
        _LLAMA_FIRST = {}
        return None
    a, b = read_lines(p1), read_lines(p3)

    def first(lines, rx, start=0):
        return next((i + 1 for i in range(start, len(lines)) if re.search(rx, lines[i])), None)
    s1 = first(a, r"llama download \+ convert")
    d1 = first(a, r"^== done \(unsloth/Llama-3\.2-1B-Instruct", s1 or 0)
    q1 = first(a, r"^[0-9a-f]{64}\s+models/gguf/Llama-3\.2-1B-Instruct-Q4_K_M\.gguf", s1 or 0)
    s3 = first(b, r"llama download \+ convert")
    d3 = first(b, r"^== done \(unsloth/Llama-3\.2-1B-Instruct", s3 or 0)
    q3 = first(b, r"^[0-9a-f]{64}\s+models/gguf/Llama-3\.2-1B-Instruct-Q4_K_M\.gguf", s3 or 0)
    nup = [i + 1 for i, l in enumerate(a) if re.search(r"did not come up", l)]
    ev = dict(
        start=s1, done=d1, q4_line=q1, q4_sha=a[q1 - 1].split()[0] if q1 else "",
        start_txt=a[s1 - 1].strip() if s1 else "",
        q8_zero=first(a, r"Llama-3\.2-1B-Instruct-Q8_0: size\s+=\s+0\.00 MiB", s1 or 0),
        tok_embd=first(a, r"token_embd\.weight' not found", s1 or 0),
        ladder_failed=first(a, r"ladder llama failed", s1 or 0),
        not_up=nup, redo_start=s3, redo_done=d3, redo_q4_line=q3,
        redo_q4_sha=b[q3 - 1].split()[0] if q3 else "", redo_txt=b[s3 - 1].strip() if s3 else "")
    fl = [v for v in (ev["q8_zero"], ev["tok_embd"], ev["ladder_failed"]) if v] + [v for v in nup if (s1 or 0) < v]
    ev["fail_first"], ev["fail_last"] = (min(fl), max(fl)) if fl else (None, None)
    _LLAMA_FIRST = ev if all(ev[k] for k in ("start", "tok_embd", "ladder_failed", "redo_start", "redo_done")) else {}
    return _LLAMA_FIRST or None


def complete(row):
    return (isinstance(row, dict) and isinstance(row.get("item_id"), str) and row.get("correct") in (0, 1)
            and not isinstance(row.get("correct"), float) and isinstance(row.get("output_text"), str))


def by_item(rows):
    """item_id -> first complete row (later duplicates ignored, as bench.flips and bench.parity do)."""
    out = {}
    for r in rows:
        if complete(r) and r["item_id"] not in out:
            out[r["item_id"]] = r
    return out


def wilson(k, n, z=Z95):
    if n == 0:
        return float("nan"), float("nan")
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return 100 * (c - h), 100 * (c + h)


def pct(k, n, d=1):
    return "–" if not n else f"{100 * k / n:.{d}f}"


def share(k, n):
    """Percent share with 0 decimals, but with 1 decimal when rounding would show a present state as 0 % or a
    not-quite-complete one as 100 % (e.g. 30 of 6,197 samples = 0.5 %, not 0 %)."""
    if not n:
        return "–"
    v = 100 * k / n
    if (0 < k < n) and (round(v) in (0, 100)):
        t = f"{v:.1f}"
        return "<0.1" if t == "0.0" else (">99.9" if t == "100.0" else t)
    return f"{v:.0f}"


def acc_ci(k, n):
    if not n:
        return "–"
    lo, hi = wilson(k, n)
    return f"{100 * k / n:.1f} [{lo:.1f}, {hi:.1f}]"


def cell(xs, d=1):
    """'acc% (n)' for a list of rows."""
    if not xs:
        return "–"
    return f"{100 * sum(x['correct'] for x in xs) / len(xs):.{d}f} ({len(xs)})"


def fmt(x, d=1, dash="–"):
    if x is None or (isinstance(x, float) and math.isnan(x)):
        return dash
    return f"{x:,.{d}f}"


def fmt_p(p):
    return "–" if p is None else (f"{p:.2g}" if p >= 0.001 else f"{p:.1e}")


def md_table(header, rows):
    out = ["| " + " | ".join(str(c).replace("|", "\\|") for c in header) + " |", "|" + "|".join("---" for _ in header) + "|"]
    for r in rows:
        if len(r) != len(header):  # GitHub-flavoured Markdown silently drops extra cells and pads missing ones
            raise ValueError(f"table row has {len(r)} cells, header has {len(header)}: {r[:3]}")
        out.append("| " + " | ".join(str(c).replace("|", "\\|").replace("\n", " ") for c in r) + " |")
    return "\n".join(out)


def sort_key_mv(model, variant):
    mi = MODEL_ORDER.index(model) if model in MODEL_ORDER else 99
    vi = VARIANT_ORDER.index(variant) if variant in VARIANT_ORDER else 98
    return mi, vi, variant or ""


def parse_iso(s):
    return dt.datetime.fromisoformat(s.replace("Z", "+00:00")) if s else None


def date_range(rows):
    ts = sorted(r.get("timestamp", "")[:16].replace("T", " ") for r in rows if r.get("timestamp"))
    if not ts:
        return "–"
    return ts[0] if ts[0][:10] == ts[-1][:10] and ts[0] == ts[-1] else f"{ts[0]} → {ts[-1]}"


def capped(r):
    return r.get("finish_reason") == "length"


def sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 22), b""):
            h.update(chunk)
    return h.hexdigest()


def p_match(claimed, p):
    """A quoted p value matches when p rounds to it (1 significant figure for 'ae-b', else its decimals)."""
    c = float(claimed)
    if "e" in claimed:
        return float(f"{p:.0e}") == c
    dec = len(claimed.split(".")[1]) if "." in claimed else 0
    return round(p, dec) == c


def claim(section, where, what, claimed, candidates, tol=None, note=""):
    """Record a check of a number quoted in a planning doc.

    candidates: list of (definition, value). Verdicts, in this order (the section (i) text defines them):
    - "matches (d)": the value under d rounds to the claimed value (|v - claimed| <= half a unit of the last quoted
      digit); with tol=0 (counts) it must equal the claimed value exactly;
    - "≈ within ±tol ...": only for tol wider than half a unit, used where the doc's own wording is approximate
      ("about", "≈"); the value lies within ±tol but no definition rounds to the claimed value;
    - "≈ within one unit ...": within one unit of the last quoted digit but not equal after rounding (not for tol=0);
    - "**DIFFERS**": none of the above."""
    s = str(claimed).replace(",", "")
    num = float(re.findall(r"-?\d+(?:\.\d+)?", s)[0])
    dec = len(s.split(".")[1]) if "." in s else 0
    unit = 10 ** -dec
    half = 0.5 * unit + 1e-9
    vals = [(d, v) for d, v in candidates if v is not None]
    hits = [(d, v) for d, v in vals if abs(v - num) <= (1e-9 if tol == 0 else half)]
    wide = [(d, v) for d, v in vals if abs(v - num) <= tol + 1e-9] if tol is not None and tol > half else []
    near = [(d, v) for d, v in vals if abs(v - num) < unit] if tol != 0 else []

    def show(v):
        # one digit more than quoted; two more when one more ends in 5 and would hide the rounding direction
        t1 = fmt(v, dec + 1)
        return fmt(v, dec + 2) if t1.endswith("5") else t1
    shown = "; ".join(f"{d} = " + ("not computed" if v is None else (show(v) if isinstance(v, float) else str(v)))
                      for d, v in candidates)
    tol_txt = "" if tol is None else f"{tol:g}"
    if not vals:
        verdict = "cannot recompute"
    elif hits:
        verdict = f"matches ({hits[0][0]})"
    elif wide:
        verdict = (f"≈ within the ±{tol_txt} tolerance allowed for the doc's approximate wording ({wide[0][0]}); "
                   "no definition rounds to the quoted value")
    elif near:
        verdict = f"≈ within one unit of the last quoted digit ({near[0][0]}; the doc truncated or rounded differently)"
    else:
        verdict = "**DIFFERS**"
    CLAIMS.append((section, where, what, str(claimed), shown + (f" — {note}" if note else ""), verdict))


def claim_counts():
    """Count the (i) verdicts; every claim falls in exactly one class."""
    v = [c[5] for c in CLAIMS]
    n = dict(all=len(v), match=sum(x.startswith("matches") for x in v),
             approx_tol=sum(x.startswith("≈ within the ±") for x in v),
             approx_unit=sum(x.startswith("≈ within one unit") for x in v),
             diff=sum(x == "**DIFFERS**" for x in v), cannot=sum(x == "cannot recompute" for x in v))
    n["approx"] = n["approx_tol"] + n["approx_unit"]
    if n["match"] + n["approx"] + n["diff"] + n["cannot"] != n["all"]:
        raise ValueError("unclassified verdict in (i): " + repr([x for x in v if not (
            x.startswith(("matches", "≈ within the ±", "≈ within one unit")) or x in ("**DIFFERS**", "cannot recompute"))]))
    return n


# ------------------------------------------------------------------ item sets

def load_itemsets():
    items = {}
    for path in sorted(glob.glob(R("data", "items", "*.jsonl"))):
        for line in open(path, encoding="utf-8"):
            if line.strip():
                it = json.loads(line)
                items[it["item_id"]] = (it["benchmark"], it.get("language"))

    def ids(name):
        return [json.loads(l)["item_id"] for l in open(R("requests", name), encoding="utf-8") if l.strip()]
    x810 = ids("xplat810-nothink.jsonl")
    sets = {
        "MC600": {i for i, (b, _) in items.items() if b in MC},
        "MATH450": {i for i, (b, _) in items.items() if b in MATH},
        "XPLAT810": set(x810),
        "SMOKE30": set(ids("smoke30-nothink.jsonl")),
    }
    sets["MATH210"] = sets["XPLAT810"] & sets["MATH450"]
    checks = {
        "items": len(items),
        "x810_mc_eq_mc600": (sets["XPLAT810"] & sets["MC600"]) == sets["MC600"],
        "math210": len(sets["MATH210"]),
        "smoke30_eq_smoke30_think": set(ids("smoke30.jsonl")) == sets["SMOKE30"],
    }
    return items, sets, checks


# ------------------------------------------------------------------ backends

def backend_of(platform, engine_args, device=""):
    ea = engine_args if isinstance(engine_args, str) else " ".join(engine_args or [])
    if platform == "android":
        return "CPU (T606)"
    if platform == "ios":
        return "Metal (A18 Pro)"
    if "-dev none" in ea or "-ngl 0" in ea:
        return "CPU (M1)"
    if "-ngl 99" in ea:
        return "Metal (M1)"
    return "Metal (M1)?" if "CPU" not in (device or "") else "CPU (M1)?"


# ------------------------------------------------------------------ (a) accuracy runs

def parse_acc_stem(stem):
    platform, rest = stem.split("-", 1)
    model = next((m for m in sorted(MODEL_FILE, key=len, reverse=True) if rest.startswith(m + "-")), None)
    tail = rest[len(model) + 1:] if model else rest
    for suf, key in (("-math30", "MATH210"), ("-mc", "MC600"), ("-rep", "MATH450")):
        if tail.endswith(suf):
            return platform, model, tail[: -len(suf)], suf, key
    return platform, model, tail, "", "MATH450"


def load_acc(sets):
    runs = []
    for path in sorted(glob.glob(R("results", "quant", "acc", "*.jsonl"))):
        stem = os.path.basename(path)[:-6]
        rows, bad = read_jsonl(path)
        items = by_item(rows)
        platform, model_n, variant_n, suf, key = parse_acc_stem(stem)
        first = rows[0] if rows else {}
        model = first.get("model") or model_n
        variant = first.get("variant") or (variant_n + ("-rep" if suf == "-rep" else ""))
        eas = collections.Counter(str(r.get("engine_args")) for r in rows)
        rids = list(dict.fromkeys(r.get("run_id") for r in rows))
        shas = sorted({r.get("quant_file_sha256") or "" for r in rows})
        exp = sets[key]
        ts = [parse_iso(r["timestamp"]) for r in rows if r.get("timestamp")]
        gaps = [(b - a).total_seconds() / 3600 for a, b in zip(ts, ts[1:])]
        runs.append(dict(
            path=path, stem=stem, rows=rows, items=items, bad=bad, suffix=suf, set_key=key, expected=exp,
            platform=first.get("platform") or platform, model=model, variant=variant,
            sha=shas[0] if len(shas) == 1 else "", shas=shas,
            builds=sorted({r.get("runtime_build", "") for r in rows}),
            devices=sorted({r.get("device", "") for r in rows}),
            backend=backend_of(first.get("platform") or platform, first.get("engine_args"), first.get("device")) if rows else
            ("Metal (M1), attempted" if platform == "mac" else "–"),
            engine_args=eas, run_ids=rids, dates=date_range(rows),
            dup=len([r for r in rows if complete(r)]) - len(items),
            incomplete_rows=len([r for r in rows if not complete(r)]),
            missing=sorted(exp - set(items)), extra=sorted(set(items) - exp),
            max_gap_h=max(gaps) if gaps else None,
            notes=sorted({str(r.get("notes")) for r in rows}),
        ))
    return runs


def acc_status(r):
    if not r["rows"]:
        return "EMPTY (0 rows)"
    n, N = len(r["items"]), len(r["expected"])
    s = "complete" if n == N and not r["extra"] else f"INCOMPLETE {n}/{N}"
    if r["extra"]:
        s += f"; {len(r['extra'])} items outside the set"
    if len(r["engine_args"]) > 1:
        s += "; mixed engine args"
    if len(r["shas"]) > 1:
        s += "; MIXED sha256"
    return s


def acc_groups(acc):
    """Merge the files of one GGUF on one platform/backend under one variant label (e.g. -mc + maths)."""
    groups = collections.OrderedDict()
    for r in sorted(acc, key=lambda r: (r["platform"], sort_key_mv(r["model"], r["variant"]), r["stem"])):
        if not r["rows"]:
            continue
        key = (r["platform"], r["backend"], r["model"], r["variant"], r["sha"])
        g = groups.setdefault(key, dict(platform=r["platform"], backend=r["backend"], model=r["model"],
                                        variant=r["variant"], sha=r["sha"], files=[], items={}, overlap=0))
        g["files"].append(r["stem"])
        for k, v in r["items"].items():
            if k in g["items"]:
                g["overlap"] += 1
            else:
                g["items"][k] = v
    return groups


def bench_rows(items, b, lang=None):
    return [x for x in items.values() if x.get("benchmark") == b and (lang is None or x.get("language") == lang)]


def section_a(acc, groups, sets, setchecks):
    out = ["## (a) Accuracy runs (`results/quant/acc/*.jsonl`)\n",
           "One file per model × variant × item set, written by `bench/runner.py` against llama-server "
           "(`scripts/quant/mac_accuracy.sh`, `run_mac.sh`, `final_mac.sh`, `final_mac2.sh`; the Android cross-device "
           "files by `scripts/overnight_android.sh` over USB). Item sets are rebuilt here from `data/items/*.jsonl` "
           f"({setchecks['items']} items) and `requests/xplat810-nothink.jsonl`; the xplat810 MC items "
           f"{'equal' if setchecks['x810_mc_eq_mc600'] else 'DO NOT equal'} the full MC 600 and its maths subset has "
           f"{setchecks['math210']} items.\n",
           "### (a1) Identity, completeness and provenance per file\n"]
    rows = []
    for i, r in enumerate(sorted(acc, key=lambda r: (r["platform"], sort_key_mv(r["model"], r["variant"]), r["suffix"])), 1):
        n = len(r["items"])
        ea = "; ".join(f"`{k}`" + (f" ×{c}" if len(r["engine_args"]) > 1 else "") for k, c in r["engine_args"].items())
        rows.append([i, f"`{r['stem']}.jsonl`", f"{r['platform']} / {r['backend']}", r["model"], r["variant"],
                     r["set_key"], f"{len(r['rows'])}", f"{n}/{len(r['expected'])}", r["dup"],
                     f"{len(r['missing'])}/{len(r['extra'])}", len(r["run_ids"]),
                     (r["sha"][:12] if r["sha"] else ("; ".join(s[:12] for s in r["shas"]) or "–")),
                     ", ".join(r["builds"]) or "–", ea or "–", r["dates"], acc_status(r)])
    out.append(md_table(["#", "file", "platform / backend", "model", "variant (rows)", "item set", "rows",
                         "unique complete / expected", "dup rows", "missing / extra ids", "segments (run_ids)",
                         "sha256[:12] (rows)", "runtime_build", "engine_args", "first → last row (UTC)", "status"], rows))
    out.append("\nDefinitions. *rows* = JSON lines in the file. *unique complete* = distinct `item_id`s whose row has a "
               "0/1 `correct` and a string `output_text` (first occurrence kept). *expected* = size of the item set "
               "implied by the file name (`-mc` → MC600, `-math30` → MATH210, otherwise MATH450). *missing / extra* = ids "
               "of the set with no row / rows outside the set. *segments* = distinct `run_id`s, i.e. the number of "
               "runner invocations that wrote into the file (a value above 1 means the run was resumed). Backend: "
               "`-ngl 99` = Metal (M1), `-ngl 0 -dev none` = CPU (M1), Android rows = CPU (T606, `-t 8`). Item sets: "
               + "; ".join(f"{k} = {v}" for k, v in SET_LABEL.items()) + ".\n")

    out.append("### (a2) Accuracy per file: overall, per benchmark, per MGSM language, cap rate\n")
    rows = []
    for r in sorted(acc, key=lambda r: (r["platform"], sort_key_mv(r["model"], r["variant"]), r["suffix"])):
        it = r["items"]
        n = len(it)
        if not n:
            rows.append([f"`{r['stem']}`", 0] + ["–"] * (3 + len(BENCH) + len(LANGS)))
            continue
        k = sum(x["correct"] for x in it.values())
        cap = sum(capped(x) for x in it.values())
        strict = sum(x["correct"] and not capped(x) for x in it.values())
        rows.append([f"`{r['stem']}`", n, acc_ci(k, n)]
                    + [cell(bench_rows(it, b)) for b in BENCH]
                    + [cell(bench_rows(it, "mgsm", lg)) for lg in LANGS]
                    + [f"{cap} ({pct(cap, n)} %)", pct(strict, n)])
    out.append(md_table(["file", "n", "acc % [Wilson 95 % CI]", *[BENCH_LABEL[b] for b in BENCH],
                         *[f"MGSM {lg}" for lg in LANGS], "capped (finish_reason = length)", "strict acc %"], rows))
    mc_rows = mc_cap = 0
    for path in sorted(glob.glob(R("results", "quant", "acc", "*.jsonl"))) + sorted(glob.glob(R("results", "raw", "*.jsonl"))):
        for x in read_jsonl(path)[0]:
            if x.get("benchmark") in MC:
                mc_rows += 1
                mc_cap += capped(x)
    mt = collections.Counter()
    for l in open(R("requests", "xplat810-nothink.jsonl"), encoding="utf-8"):
        if l.strip():
            q = json.loads(l)
            mt[("MC" if q.get("benchmark") in MC else "maths", (q.get("body") or {}).get("max_tokens"))] += 1
    out.append("\nCells are `accuracy % (n items)`. Lenient accuracy = the scorer's `correct` (F4). *Capped* = rows with "
               "`finish_reason == \"length\"`, i.e. the answer hit its output cap: `max_tokens` = 512 for maths and 8 for "
               "MC (`configs/benchmarks.yaml` `cot` / `mc`; `requests/xplat810-nothink.jsonl`: "
               + ", ".join(f"{n} {k} items at {t}" for (k, t), n in sorted(mt.items())) + "). "
               f"MC rows capped: {mc_cap} of the {mc_rows:,} MC rows in all `results/quant/acc/*.jsonl` and "
               "`results/raw/*.jsonl` files, so in practice the cap rate is a maths-only figure. *Strict* = correct and not "
               "capped (F4 sensitivity analysis). Wilson intervals use z = 1.96.\n")

    out.append("### (a3) Accuracy per GGUF and backend (the files of one model × variant × sha256 × backend merged)\n")
    rows = []
    for g in groups.values():
        it = g["items"]
        n = len(it)
        mc = [x for x in it.values() if x["benchmark"] in MC]
        ma = [x for x in it.values() if x["benchmark"] in MATH]
        m210 = [x for x in ma if x["item_id"] in sets["MATH210"]]
        com = [x for x in it.values() if x["benchmark"] in ("arc_challenge", "hellaswag")]
        k = sum(x["correct"] for x in it.values())
        rows.append([g["platform"], g["backend"], g["model"], g["variant"], g["sha"][:12],
                     ", ".join(f"`{f}`" for f in g["files"]) + (f" (OVERLAP {g['overlap']})" if g["overlap"] else ""),
                     n, acc_ci(k, n), cell(bench_rows(it, "mmlu")), cell(com), cell(mc),
                     cell(bench_rows(it, "gsm8k")), cell(bench_rows(it, "mgsm")), cell(ma),
                     pct(sum(x["correct"] and not capped(x) for x in ma), len(ma)) if ma else "–",
                     pct(sum(capped(x) for x in ma), len(ma)) if ma else "–",
                     cell(m210), pct(sum(x["correct"] and not capped(x) for x in m210), len(m210)) if m210 else "–"])
    out.append(md_table(["platform", "backend", "model", "variant", "sha256[:12]", "files", "items", "acc % [95 % CI]",
                         "knowledge (MMLU)", "commonsense (ARC-C + HellaSwag)", "MC all", "GSM8K", "MGSM",
                         "maths lenient", "maths strict %", "maths capped %", "maths210 lenient", "maths210 strict %"], rows))
    q4a = next((g for g in groups.values() if g["model"] == "qwen3.5-4b" and g["variant"] == "Q8_0-cpu"), None)
    q4a_txt = ""
    if q4a:
        q4m = [x for x in q4a["items"].values() if x["benchmark"] in MATH and x["item_id"] in sets["MATH210"]]
        q4l = [lg for lg in LANGS if not any(x.get("language") == lg and x["benchmark"] == "mgsm" for x in q4m)]
        q4a_txt = (f" **Exception:** the Qwen3.5 4B `Q8_0-cpu` anchor covers only {len(q4m)}/{len(sets['MATH210'])} maths210 "
                   f"items (no MGSM {', '.join(q4l)}) and {len(q4a['items'])} items in total, not 810, so its maths210 and "
                   "overall columns are not comparable with the other 810-item rows; compare it only on common items.")
    out.append("\n`maths210` restricts the maths items to MATH210, the subset run for Gemma 4 E2B, Phi-4-mini and Qwen3.5 4B, "
               "so it is the only maths column comparable across all five models." + q4a_txt + " Files are merged only when they "
               "share platform, backend, variant label and sha256 and their item ids do not overlap (OVERLAP would be "
               "shown).\n")
    return "\n".join(out)


def section_a4(sets):
    out = ["### (a4) October 2026 smoke pilot (`results/raw/smoke-*.jsonl`) — CONFOUNDED, withdrawn\n",
           "These four 30-item runs (Llama 3.2 1B Q4_K_M, the bartowski spike file) predate the pinned prompt date "
           "(\"26 Jul 2024\", 01_PROJECT_STATUS 2026-10-20) and the `--cache-ram 0` flag. The Llama chat template prints "
           "the current date, so prompts differ between days. They are kept for the record and are **not** used for "
           "any platform claim (01_PROJECT_STATUS 2026-12-02 corrections). No `engine_args` were recorded in their rows.\n"]
    rows = []
    for path in sorted(glob.glob(R("results", "raw", "smoke-*.jsonl"))):
        rs, _ = read_jsonl(path)
        it = by_item(rs)
        f = rs[0] if rs else {}
        miss = sorted(sets["SMOKE30"] - set(it))
        rows.append([f"`{os.path.basename(path)}`", f.get("platform"), f.get("device"), f.get("variant"),
                     f"{len(it)}/30" + (f" (missing {len(miss)}: {', '.join(miss)})" if miss else ""),
                     acc_ci(sum(x["correct"] for x in it.values()), len(it)), date_range(rs),
                     (f.get("quant_file_sha256") or "")[:12], f.get("notes")])
    out.append(md_table(["file", "platform", "device", "variant", "rows / 30", "acc % [95 % CI]", "rows written (UTC)",
                         "sha256[:12]", "notes (row field)"], rows))
    return "\n".join(out)


def claims_a(groups, acc):
    """Numbers quoted in 16_RESULTS_SNAPSHOT §1, 01_PROJECT_STATUS and REPORT_2026-12-02 about Qwen3.5 2B on the Mac."""
    def grp(variant, model="qwen3.5-2b", backend="Metal (M1)"):
        return next((g for g in groups.values() if g["model"] == model and g["variant"] == variant
                     and g["backend"] == backend and g["platform"] == "mac"), None)
    snap = {  # 16_RESULTS_SNAPSHOT_2026-12-02.md §1 table: MMLU, ARC, HellaSwag, GSM8K, MGSM, All
        "F16": (66.5, 83.0, 58.0, 61.3, 45.0, 61.1), "Q4_K_M": (62.0, 81.5, 50.5, 50.7, 35.7, 54.4),
        "Q4_K_M-imen": (65.0, 81.0, 57.0, 74.7, 41.7, 61.2), "Q4_K_M-imml": (65.0, 80.0, 57.5, 68.0, 41.7, 60.2),
        "IQ4_NL-imml": (65.5, 81.5, 62.5, 49.3, 30.7, 55.7), "Q4_0-imml": (62.5, 84.0, 58.5, 58.7, 34.0, 57.1),
        "Q3_K_M-imml": (62.5, 80.0, 55.5, 50.0, 26.0, 52.3), "Q2_K-imen": (51.5, 69.0, 47.5, 52.7, 23.3, 46.2),
        "Q2_K-imml": (49.5, 66.5, 43.5, 43.3, 28.0, 44.6)}
    for v, vals in snap.items():
        g = grp(v)
        if not g:
            continue
        it = g["items"]
        for b, cv in zip(BENCH, vals):
            xs = bench_rows(it, b)
            claim("a", "16_RESULTS_SNAPSHOT §1", f"Qwen3.5 2B {v} {BENCH_LABEL[b]} %", f"{cv:.1f}",
                  [(f"{len(xs)} items", 100 * sum(x['correct'] for x in xs) / len(xs) if xs else None)])
        claim("a", "16_RESULTS_SNAPSHOT §1", f"Qwen3.5 2B {v} All %", f"{vals[5]:.1f}",
              [(f"{len(it)} items", 100 * sum(x['correct'] for x in it.values()) / len(it))])
    f16 = grp("F16")
    for v, b0, c0, p0 in (("Q4_K_M-imml", 70, 60, "0.43"), ("Q4_K_M", 119, 48, "4e-8"), ("IQ4_NL-imml", 109, 52, "8e-6"),
                          ("Q4_0-imml", 118, 76, "0.003"), ("Q3_K_M-imml", 168, 75, "2e-9"), ("Q2_K-imml", 256, 82, "6e-22")):
        g = grp(v)
        if not (f16 and g):
            continue
        com = [k for k in f16["items"] if k in g["items"]]
        b = sum(f16["items"][k]["correct"] == 1 and g["items"][k]["correct"] == 0 for k in com)
        c = sum(f16["items"][k]["correct"] == 0 and g["items"][k]["correct"] == 1 for k in com)
        claim("a", "16_RESULTS_SNAPSHOT §1", f"F16 vs {v}: right only in F16 ({len(com)} common items)", str(b0), [("count", float(b))], tol=0)
        claim("a", "16_RESULTS_SNAPSHOT §1", f"F16 vs {v}: right only in {v}", str(c0), [("count", float(c))], tol=0)
        p = mcnemar_exact(b, c)
        CLAIMS.append(("a", "16_RESULTS_SNAPSHOT §1", f"F16 vs {v}: McNemar p", p0, f"exact McNemar p = {p:.2g}",
                       "matches" if p_match(p0, p) else "**DIFFERS**"))

    def maths(v):
        g = grp(v)
        if not g:
            return None, 0
        ma = [x for x in g["items"].values() if x["benchmark"] in MATH]
        return (100 * sum(x["correct"] for x in ma) / len(ma) if ma else None), len(ma)
    for v, cv, where in (("Q4_K_M", "40.7", "01_PROJECT_STATUS 2026-11-28"), ("Q4_K_M-imen", "52.7", "01_PROJECT_STATUS 2026-11-28"),
                         ("Q4_K_M-imml", "50.4", "01_PROJECT_STATUS 2026-11-28"), ("F16", "50.4", "01_PROJECT_STATUS 2026-11-28"),
                         ("Q2_K-imml", "33.1", "01_PROJECT_STATUS 2026-11-28"), ("Q4_K_M-imkn", "52.9", "01_PROJECT_STATUS 2026-12-02")):
        val, n = maths(v)
        claim("a", where, f"Qwen3.5 2B {v} maths accuracy % (450 items)", cv, [(f"{n} maths items", val)])
    g = grp("Q4_K_M-imkn")
    if g:
        for b, cv in (("gsm8k", "67.3"), ("mgsm", "45.7")):
            xs = bench_rows(g["items"], b)
            claim("a", "01_PROJECT_STATUS 2026-12-02", f"Q4_K_M-imkn {BENCH_LABEL[b]} %", cv,
                  [(f"{len(xs)} items", 100 * sum(x['correct'] for x in xs) / len(xs) if xs else None)])
    f = next((r for r in acc if r["stem"] == "mac-qwen3.5-2b-F16"), None)
    if f:
        it = list(f["items"].values())
        cap = [x for x in it if capped(x)]
        nc = [x for x in it if not capped(x)]
        claim("a", "01_PROJECT_STATUS 2026-12-02 / REPORT_2026-12-02 finding 6", "F16 maths capped (of 450)", "159",
              [("rows with finish_reason=length", float(len(cap)))], tol=0)
        claim("a", "01_PROJECT_STATUS 2026-12-02", "F16 capped answers that are correct %", "6.9",
              [("correct among capped", 100 * sum(x["correct"] for x in cap) / len(cap) if cap else None)])
        claim("a", "01_PROJECT_STATUS 2026-12-02", "F16 non-capped answers that are correct %", "74.2",
              [("correct among not capped", 100 * sum(x["correct"] for x in nc) / len(nc) if nc else None)])
        for lg, cv in (("sw", "28"), ("ja", "22"), ("bn", "21")):
            claim("a", "01_PROJECT_STATUS 2026-12-02", f"F16 capped MGSM {lg} (of 50)", cv,
                  [("count", float(sum(capped(x) for x in it if x.get("language") == lg and x["benchmark"] == "mgsm")))], tol=0)
    q2 = next((r for r in acc if r["stem"] == "mac-qwen3.5-2b-Q2_K-imml"), None)
    if q2:
        claim("a", "01_PROJECT_STATUS 2026-12-02", "Q2_K-imml maths capped (of 450)", "301",
              [("count", float(sum(capped(x) for x in q2["items"].values())))], tol=0)
    q4 = next((r for r in acc if r["stem"] == "mac-qwen3.5-4b-Q8_0-cpu-math30"), None)
    if q4:
        claim("a", "01_PROJECT_STATUS 2026-12-07 / 21 §C.4", "Qwen3.5 4B Q8_0 anchor maths items done (of 210)", "116",
              [("unique complete rows", float(len(q4["items"])))], tol=0)
    k = next((r for r in acc if r["stem"] == "mac-qwen3.5-2b-Q2_K-imkn"), None)
    if k:
        claim("a", "01_PROJECT_STATUS 2026-12-02 / 21 §C.4", "Q2_K-imkn maths items done (of 450)", "54",
              [("unique complete rows", float(len(k["items"])))], tol=0)
    a2 = next((r for r in acc if r["stem"] == "android-qwen3.5-2b-Q2_K-imml-math30"), None)
    if a2:
        claim("a", "01_PROJECT_STATUS 2026-12-02 / 21 §C.4", "Android Q2_K cross-device maths items done (of 210)", "9",
              [("unique complete rows", float(len(a2["items"])))], tol=0)


# ------------------------------------------------------------------ (b) app runs

def load_app_runs(sets):
    runs = []
    for mpath in sorted(glob.glob(R("results", "app_inbox", "*.meta.json"))):
        meta = json.load(open(mpath, encoding="utf-8"))
        rid = meta["run_id"]
        raw = R("results", "raw", rid + ".jsonl")
        inbox = R("results", "app_inbox", rid + ".jsonl")
        rows_raw, bad = read_jsonl(raw) if os.path.exists(raw) else ([], 0)
        rows_inbox, _ = read_jsonl(inbox) if os.path.exists(inbox) else ([], 0)
        spath = R("results", "app_inbox", rid + ".samples.jsonl")
        samples, _ = read_jsonl(spath) if os.path.exists(spath) else ([], 0)
        job = meta.get("job") or {}
        req = job.get("requests", "")
        rp = R("requests", req)
        exp_ids = [json.loads(l)["item_id"] for l in open(rp, encoding="utf-8") if l.strip()] if req and os.path.exists(rp) else []
        same = (len(rows_raw) == len(rows_inbox) and all(a.get("item_id") == b.get("item_id") and a.get("output_text") == b.get("output_text")
                                                       for a, b in zip(rows_raw, rows_inbox)))
        runs.append(dict(meta=meta, rid=rid, rows=rows_raw, items=by_item(rows_raw), samples=samples,
                         expected=set(exp_ids), raw_path=raw, scored=os.path.exists(raw), raw_eq_inbox=same,
                         platform=meta.get("platform"), model=job.get("model"), variant=job.get("variant"),
                         sha=job.get("sha256") or (rows_raw[0].get("quant_file_sha256") if rows_raw else ""),
                         requests=req, file=job.get("file")))
    return runs


def valid_amps(raw, cal):
    if raw is None or not cal:
        return None
    mult = 1 if cal.get("unit") == "uA" else 1000
    sign = cal.get("discharge_sign")
    if raw != 0 and (1 if raw > 0 else -1) != sign:
        return None
    return abs(raw) * mult / 1e6


def volts(mv):
    return None if mv is None else (mv / 1e6 if mv > 100000 else mv / 1e3)


def integrate(samples, cal, keep=lambda s: True):
    """Trapezoid integral of |I|·V and of |I| over t_ns, exactly as the app's ModelMetricsWindow.aggregate:
    samples whose t_ns is not after the last kept one are dropped; a pair with a missing reading or a reading
    with the charge sign is skipped. `keep` restricts the pairs to samples that both satisfy it."""
    kept = []
    for s in samples:
        if s.get("t_ns") is None:
            continue
        if kept and s["t_ns"] <= kept[-1]["t_ns"]:
            continue
        kept.append(s)
    J = C = cov = 0.0
    for p, q in zip(kept, kept[1:]):
        if not (keep(p) and keep(q)):
            continue
        a0, a1 = valid_amps(p.get("current_now_raw"), cal), valid_amps(q.get("current_now_raw"), cal)
        v0, v1 = volts(p.get("voltage_mv")), volts(q.get("voltage_mv"))
        if None in (a0, a1, v0, v1):
            continue
        d = (q["t_ns"] - p["t_ns"]) / 1e9
        J += (a0 * v0 + a1 * v1) / 2 * d
        C += (a0 + a1) / 2 * d
        cov += d
    return J, C / 3.6, cov  # J, mAh, seconds covered


def app_metrics(a):
    m, S, rows, items = a["meta"], a["samples"], a["rows"], a["items"]
    plat = a["platform"]
    x = {}
    x["mode"] = "test" if m.get("charging_override") else "unplugged"
    if plat == "android":
        pl = collections.Counter(s.get("plugged") for s in S)
        onb = pl.get(0, 0)
        x["power"] = f"on battery {pct(onb, len(S), 0)} % of samples" + ("" if onb == len(S) else
                     " (" + ", ".join(f"plugged={k}: {v}" for k, v in sorted(pl.items(), key=lambda kv: str(kv[0])) if k != 0) + ")")
        x["on_battery_share"] = onb / len(S) if S else None
    else:
        bs = collections.Counter(s.get("battery_state") for s in S)
        names = {0: "unknown", 1: "unplugged", 2: "charging", 3: "full"}
        x["power"] = ", ".join(f"{names.get(k, k)} {pct(v, len(S), 0)} %" for k, v in sorted(bs.items(), key=lambda kv: str(kv[0])))
        x["on_battery_share"] = bs.get(1, 0) / len(S) if S else None
    x["usb_rows"] = sum(1 for r in rows if r.get("usb_powered") is True)
    t0, t1 = parse_iso(m.get("started_at")), parse_iso(m.get("finished_at"))
    x["wall_min"] = (t1 - t0).total_seconds() / 60 if t0 and t1 else None
    ts = [s["t_ns"] for s in S if s.get("t_ns") is not None]
    diffs = [b - a for a, b in zip(ts, ts[1:])]
    x["t_resets"] = sum(1 for d in diffs if d <= 0)
    x["span_min"] = (ts[-1] - ts[0]) / 6e10 if ts and not x["t_resets"] else None
    x["active_min"] = sum(d for d in diffs if 0 < d <= 10e9) / 6e10 if diffs else None
    x["pauses"] = [d / 6e10 for d in diffs if d > 10e9]
    x["sum_wall_min"] = sum(r.get("wall_s") or 0 for r in rows) / 60
    dec = [r for r in items.values() if (r.get("output_tokens") or 0) > 1 and (r.get("decode_tps") or 0) > 0]
    x["dec_mean"] = statistics.mean(r["decode_tps"] for r in dec) if dec else None
    x["dec_agg"] = (sum(r["output_tokens"] for r in dec) / sum(r["output_tokens"] / r["decode_tps"] for r in dec)) if dec else None
    x["dec_first"] = rows[0].get("decode_tps") if rows else None
    x["dec_last"] = rows[-1].get("decode_tps") if rows else None
    pre = [r for r in items.values() if (r.get("prompt_tokens") or 0) > 0 and (r.get("prefill_tps") or 0) > 0]
    x["pre_agg"] = (sum(r["prompt_tokens"] for r in pre) / sum(r["prompt_tokens"] / r["prefill_tps"] for r in pre)) if pre else None
    tt = [r["ttft_ms"] for r in items.values() if r.get("ttft_ms") is not None]
    x["ttft_med"] = statistics.median(tt) if tt else None
    x["ttft_mean"] = statistics.mean(tt) if tt else None
    x["row_peak_max"] = max((r.get("peak_rss_mb") or 0 for r in rows), default=None)
    x["row_peak_first"] = rows[0].get("peak_rss_mb") if rows else None
    x["row_peak_last"] = rows[-1].get("peak_rss_mb") if rows else None
    # Peak memory window: from the run's first `baseline` sample to the end. The samples before it are taken while
    # the app is still releasing the previous run's model, so their maximum describes the previous run.
    b0 = next((i for i, s in enumerate(S) if s.get("tag") == "baseline"), None)
    W = S[b0:] if b0 is not None else S
    x["mem_window_ok"] = b0 is not None
    mkey, mdiv = ("vm_rss_kb", 1024) if plat == "android" else ("phys_footprint_b", 2**20)
    allv = [(s.get(mkey) or 0) / mdiv for s in S]
    x["mem_whole_mib"] = max(allv, default=0)
    x["mem_whole_idx"] = allv.index(x["mem_whole_mib"]) if allv else None
    x["mem_pre_min"] = min(allv[:b0]) if b0 else None
    x["mem_pre_n"] = b0 or 0
    if plat == "android":
        x["mem_mib"] = max((s.get("vm_rss_kb") or 0 for s in W), default=0) / 1024
        x["anon_mib"] = max((s.get("rss_anon_kb") or 0 for s in W), default=0) / 1024
        th = [s.get("thermal_status") for s in S if s.get("thermal_status") is not None]
        temps = [s["temp_dc"] / 10 for s in S if s.get("temp_dc") is not None]
        x["temp_first"], x["temp_last"], x["temp_max"] = (temps[0], temps[-1], max(temps)) if temps else (None, None, None)
        caps = [s["capacity_pct"] for s in S if s.get("capacity_pct") is not None]
        x["batt_first"], x["batt_last"] = (caps[0], caps[-1]) if caps else (None, None)
        ccs = [s for s in S if s.get("charge_counter_uah") is not None]
        cc = [s["charge_counter_uah"] for s in ccs]
        x["cc_distinct"] = len(set(cc))
        x["cc_first"], x["cc_last"] = (cc[0], cc[-1]) if cc else (None, None)
        vend = next((volts(s.get("voltage_mv")) for s in reversed(S) if s.get("voltage_mv")), None)
        stuck = [i for i, v in enumerate(cc) if v == 1]
        x["cc_J"] = (cc[0] - cc[-1]) * 1e-6 * 3600 * vend if cc and vend and not stuck else None
        x["cc_mAh"] = (cc[0] - cc[-1]) / 1000 if cc and not stuck else None
        x["cc_rows_J"] = sum(r.get("energy_j") or 0 for r in rows)
        if not cc:
            x["cc_text"] = "no readings"
        elif len(stuck) == len(cc):
            x["cc_text"] = "1 µAh (the counter's floor) in every sample: unusable"
        elif stuck and stuck[0] == 0:
            x["cc_text"] = f"reads 1 µAh from the first sample ({len(stuck)} of {len(cc)} samples at 1 µAh): unusable"
        else:
            # Compare the counter with the current integral over the same samples (the window before the floor).
            last_i = (stuck[0] - 1) if stuck else len(cc) - 1
            win = None
            if last_i > 0 and x["mode"] == "unplugged" and m.get("calibration") and ccs[0].get("t_ns") is not None \
                    and ccs[last_i].get("t_ns") is not None:
                t_a, t_b = ccs[0]["t_ns"], ccs[last_i]["t_ns"]
                _, w_mah, _ = integrate(S, m["calibration"], keep=lambda s, a=t_a, b=t_b: a <= s["t_ns"] <= b)
                c_mah = (cc[0] - cc[last_i]) / 1000
                win = (c_mah, w_mah, (t_b - t_a) / 6e10)
            wtxt = (f"counter {win[0]:.1f} mAh vs current integral {win[1]:.1f} mAh over the same "
                    f"{win[2]:.1f} min (counter / integral = {win[0] / win[1]:.3f})") if win and win[1] else ""
            if stuck:
                s0 = ccs[stuck[0]]
                x["cc_text"] = (f"{x['cc_distinct']} distinct values: decrements from {cc[0]:,} to {cc[last_i]:,} µAh over "
                                f"the first {(ccs[last_i]['t_ns'] - ccs[0]['t_ns']) / 6e10:.1f} min ({wtxt}), then reads its "
                                f"floor of 1 µAh from {(s0['t_ns'] - ccs[0]['t_ns']) / 6e10:.1f} min (capacity "
                                f"{s0.get('capacity_pct')} %) to the end: usable only for that first window")
            else:
                x["cc_text"] = (f"{x['cc_distinct']} distinct values, {cc[0]:,} → {cc[-1]:,} µAh = {x['cc_mAh']:.1f} mAh / "
                                f"{x['cc_J']:,.0f} J (drop × last V); Σ per-item `energy_j` = {x['cc_rows_J']:,.0f} J"
                                + (f"; {wtxt}" if wtxt else ""))
        x["row_temp_start"] = rows[0].get("battery_temp_c_start") if rows else None
        if x["mode"] == "unplugged" and m.get("calibration"):
            cal = m["calibration"]
            J, mah, cov = integrate(S, cal)
            ids = set(items)
            Ji, mahi, covi = integrate(S, cal, keep=lambda s: s.get("tag") in ids)
            # Split at the first `baseline` sample: before it is the pre-run cool-down wait (untagged samples).
            tb = S[b0]["t_ns"] if b0 is not None and S[b0].get("t_ns") is not None else None
            if tb is not None:
                Jb, mahb, covb = integrate(S, cal, keep=lambda s, t=tb: s["t_ns"] >= t)
                Jp, mahp, covp = integrate(S, cal, keep=lambda s, t=tb: s["t_ns"] <= t)
                x.update(Eb_J=Jb, Eb_mAh=mahb, Ep_J=Jp, Ep_cov=covp)
            x["cool_waited"] = [(sg.get("cooldown") or {}).get("waited_s") for sg in (m.get("segments") or [])]
            x.update(E_J=J, E_mAh=mah, E_cov=cov, Ei_J=Ji, Ei_mAh=mahi, Ei_cov=covi,
                     E_rows=sum(r.get("energy_j_current_integral") or 0 for r in rows),
                     I_mean=(mah * 3.6 / cov) if cov else None, P_mean=(J / cov) if cov else None,
                     idle_W=(m.get("idle_baseline") or {}).get("mean_power_w"),
                     idle_A=(m.get("idle_baseline") or {}).get("mean_current_a"))
            if caps:
                x["gauge_mAh"] = (caps[0] - caps[-1]) * BATTERY_MAH / 100
                x["ratio"] = mah / x["gauge_mAh"] if x["gauge_mAh"] else None
    else:
        x["mem_mib"] = max((s.get("phys_footprint_b") or 0 for s in W), default=0) / 2**20
        x["anon_mib"] = None
        th = [s.get("thermal_state") for s in S if s.get("thermal_state") is not None]
        bl = [s["battery_level"] for s in S if s.get("battery_level") is not None]
        x["batt_first"], x["batt_last"] = (round(bl[0] * 100), round(bl[-1] * 100)) if bl else (None, None)
        x["temp_first"] = x["temp_last"] = x["temp_max"] = None
    # Thermal windows. *whole* = every sample in the file, including the untagged pre-run cool-down wait, which
    # starts at the previous run's thermal state and whose length varies per run: not comparable across runs.
    # *base* = from the first `baseline` sample on (the peak-memory window; for resumed runs it still holds the later
    # segments' waits). *items* = samples tagged with one of the run's item ids (excludes every wait, load, warm-up).
    tkey = "thermal_status" if plat == "android" else "thermal_state"
    item_ids = set(items)

    def th_stats(ss):
        t = [s.get(tkey) for s in ss if s.get(tkey) is not None]
        c = collections.Counter(t)
        return dict(max=max(t) if t else None, n=c, len=len(t),
                    dist=" ".join(f"{k}:{share(v, len(t))}%" for k, v in sorted(c.items())) if t else "–",
                    ge2=(sum(v for k, v in c.items() if k >= 2) / len(t)) if t else None)
    tw, tb_, ti = th_stats(S), th_stats(W), th_stats([s for s in S if s.get("tag") in item_ids])
    assert tw["len"] == len(th)
    x["th_max"], x["th_dist"], x["th_n"], x["th_ge2"] = tb_["max"], tb_["dist"], tb_["n"], tb_["ge2"]
    x["th_max_whole"], x["th_dist_whole"], x["th_n_whole"], x["th_ge2_whole"] = tw["max"], tw["dist"], tw["n"], tw["ge2"]
    x["th_max_items"], x["th_dist_items"], x["th_n_items"], x["th_ge2_items"] = ti["max"], ti["dist"], ti["n"], ti["ge2"]
    x["cool_waited0"] = ((m.get("segments") or [{}])[0].get("cooldown") or {}).get("waited_s")
    x["n"] = len(items)
    x["k"] = sum(r["correct"] for r in items.values())
    segs = m.get("segments") or []
    x["segments"] = len(segs)
    order = [r.get("item_id") for r in rows]
    x["seg_text"] = "; ".join(
        f"seg{i + 1} started {s.get('started_at', '')[5:16].replace('T', ' ')} UTC at row "
        f"{(order.index(s.get('first_item_id')) + 1) if s.get('first_item_id') in order else '?'} (`{s.get('first_item_id')}`), "
        f"meta rows_appended {s.get('rows_appended')}, idle-baseline battery {(s.get('idle_baseline') or {}).get('battery_pct_start')} %, "
        f"backgrounded retries {s.get('backgrounded_retries')}" for i, s in enumerate(segs))
    x["seg_bounds"] = [order.index(s.get("first_item_id")) if s.get("first_item_id") in order else None for s in segs]
    return x


APP_SRC = ("`fyp-bench/app/lib/features/bench/models/{}`; `fyp-bench/app` is a symlink to the app repository "
           "`~/Developer/fyp_bench`, outside `results/` and not in the inventory (j)")


def dec_dir_text(apps, M):
    """How the per-item mean of decode_tps compares with agg (Σ tokens ÷ Σ generation time), per platform (computed)."""
    parts = []
    for plat, name in (("ios", "iOS"), ("android", "Android")):
        d = [M[a["rid"]]["dec_mean"] / M[a["rid"]]["dec_agg"] - 1 for a in apps
             if a["platform"] == plat and M[a["rid"]]["dec_mean"] and M[a["rid"]]["dec_agg"]]
        if not d:
            continue
        hi, lo = sum(1 for v in d if v > 0), sum(1 for v in d if v < 0)
        eq = len(d) - hi - lo
        parts.append(f"in the {len(d)} {name} runs the *mean* is higher than *agg* in {hi} and lower in {lo}"
                     + (f" (equal in {eq})" if eq else "")
                     + f" (*mean* / *agg* − 1 from {100 * min(d):+.1f} % to {100 * max(d):+.1f} %)")
    return ("; ".join(parts) + ".") if parts else "no run has decode rates."


def section_b(apps):
    odd = collections.Counter()  # iOS battery_level readings that are not a multiple of 5 %
    odd_runs = set()
    for a in apps:
        if a["platform"] == "ios":
            for s in a["samples"]:
                v = s.get("battery_level")
                if v is not None and round(v * 100) % 5:
                    odd[round(v * 100)] += 1
                    odd_runs.add(a["rid"])
    M = {a["rid"]: app_metrics(a) for a in apps}
    odd_txt = ("" if not odd else "; exception: " + ", ".join(f"{n} samples at {k} %" for k, n in sorted(odd.items()))
               + " in " + ", ".join(f"`{r}`" for r in sorted(odd_runs)) + ", as the battery ran down")
    out = ["## (b) App runs (FYP Bench Flutter app; in-process llama.cpp server code, build b11434-5e03bdd87)\n",
           "Sources per run: `results/app_inbox/<run_id>.meta.json` (status, plan, job, engine args, calibration, segments), "
           "`results/app_inbox/<run_id>.samples.jsonl` (monitor samples every 0.5 s, tagged with the item being run, "
           "`baseline`, `warmup` or null) and the scored rows `results/raw/<run_id>.jsonl` (`bench.ingest_app`). The "
           "unscored upload `results/app_inbox/<run_id>.jsonl` is checked to hold the same item ids and texts in the same "
           "order (column *raw = inbox*).\n",
           "**Mode** comes from the meta field `charging_override` (`true` = *test mode*: the app allows USB power, energy "
           "is not valid; `false` = *unplugged* energy run). **Power (samples)** is what the phone actually reported: "
           "Android `plugged` (`BatteryManager.EXTRA_PLUGGED`, 0 = on battery, 2 = USB), iOS `battery_state` "
           "(`UIDevice.BatteryState`: 1 unplugged, 2 charging, 3 full). Test mode does not imply the cable was in. "
           "**Durations**: *meta wall* = `finished_at − started_at`; *sample span* = first → last sample (`t_ns`), which also "
           "covers the idle baseline, cool-down, sha256 check and load before `started_at`; *active* = Σ of sample gaps of "
           "0–10 s (excludes pauses and resumes); *Σ item* = Σ of the rows' `wall_s`. **Decode tok/s**: a row's `decode_tps` "
           "is llama-server `timings.predicted_per_second`, i.e. generated tokens ÷ generation-phase time, prefill "
           "excluded (`bench/runner.py`; the app copies the same field, " + APP_SRC.format("model_result_row.dart") + "). *mean* = mean of the "
           "rows' `decode_tps` over items with >1 output token; *agg* = Σ output_tokens / Σ(output_tokens / decode_tps) over "
           "the same items (total tokens ÷ total generation time). The *mean* gives the 2-token MC answers, whose per-item "
           "rate is noisy, the same weight as a 512-token maths answer, so it can differ from *agg* in either direction: "
           + dec_dir_text(apps, M) + " Use *agg* as the headline decode figure. **Prefill agg** is the same for prompt tokens (`timings.prompt_per_second`). **TTFT** = median of "
           "`ttft_ms` = llama-server `timings.prompt_ms`, the prefill time as timed inside llama-server; requests are "
           "non-streaming, so this is not a client-side wall-clock time to the first token (HTTP and request handling "
           "are not included). "
           "**Peak memory**: Android = max sampled `VmRSS` (includes mmapped weight pages) / max sampled `RssAnon`; iOS = "
           "max sampled `phys_footprint` (excludes clean mmapped weights): VmRSS and phys_footprint are not comparable across "
           "platforms. For a cross-platform comparison use Android `RssAnon` vs iOS `phys_footprint`, which both leave the "
           "clean mmapped weights out (the app's own note: `rss_anon_mb` is \"the comparable column across platforms\", "
           + APP_SRC.format("model_metrics_window.dart") + "); even that pair is only approximate, because the two OSes "
           "account memory differently. MiB = 2^20 B. "
           "**Window:** the maximum is taken over the samples from the run's first `baseline` sample to the end of the "
           "file (idle baseline, sha256 check, load, warm-up, items and, for resumed runs, the later segments). The "
           "untagged samples before the first `baseline` sample (the pre-run cool-down wait, meta "
           "`segments[0].cooldown.waited_s`) are excluded: their first seconds can still hold the previous run's model "
           "while the app releases it, so their maximum can describe the previous run, not this one (see the note "
           "under each table). The iOS samples also carry `footprint_peak_b`, a process-lifetime peak that carries over "
           "from earlier runs in the same app session; it is not used. "
           f"**Thermal**: {ANDROID_THERMAL}; {IOS_THERMAL}; the distribution is the share of samples at each state (0 decimals; 1 decimal where a present state would "
           "otherwise round to 0 % or 100 %). **Thermal windows:** the *max* and the first share column use the same "
           "window as peak memory (from the run's first `baseline` sample to the end of the file; for resumed runs this "
           "still includes the later segments' cool-down waits); the *item samples only* column uses only the samples "
           "tagged with one of the run's item ids, so it excludes every cool-down wait, idle baseline, load and warm-up. "
           "The share over the *whole file* is not reported in the tables: it also counts the untagged pre-run cool-down, "
           "which starts at the previous run's thermal state and whose length (meta `segments[0].cooldown.waited_s`) "
           "varies per run (" + ", ".join(
               f"{name} {min(ws):,}–{max(ws):,} s" for name, ws in (
                   (nm, [M[a['rid']]['cool_waited0'] for a in apps if a['platform'] == pl and M[a['rid']]['cool_waited0'] is not None])
                   for pl, nm in (("android", "Android"), ("ios", "iOS"))) if ws) + "), so it partly measures the previous run "
           "and the length of the wait and is not comparable across runs (see the note under each table). Use the *item "
           "samples only* share to compare runs. "
           "**Battery** = first → last sample (Android `capacity_pct`; iOS `battery_level` × 100, which iOS reports in 5 % "
           "steps" + odd_txt + "). **Battery °C** (Android `temp_dc`/10) first → last sample (max).\n"]
    for plat, title in (("android", "OUKITEL C51 (Android 14, Unisoc T606, CPU, `-t 8`)"),
                        ("ios", "iPhone 16 Pro (iOS, A18 Pro, Metal, `-ngl 99`)")):
        rows = []
        for a in sorted((x for x in apps if x["platform"] == plat), key=lambda x: x["rid"]):
            x, m = M[a["rid"]], a["meta"]
            exp = len(a["expected"])
            st = m.get("status")
            flag = "" if (st == "done" and exp and x["n"] == exp and set(a["items"]) == a["expected"]) else " ⚠"
            dur = f"{fmt(x['wall_min'])} / {fmt(x['span_min']) if x['span_min'] is not None else 't_ns reset'} / {fmt(x['active_min'])} / {fmt(x['sum_wall_min'])}"
            mem = f"{fmt(x['mem_mib'], 0)}" + (f" / {fmt(x['anon_mib'], 0)}" if x["anon_mib"] is not None else "")
            temp = (f"{fmt(x['temp_first'])} → {fmt(x['temp_last'])} ({fmt(x['temp_max'])})" if x["temp_first"] is not None else "–")
            rows.append([f"`{a['rid']}`", m.get("plan_id"), a["model"], a["variant"], a["sha"][:12],
                         f"{x['mode']} / {x['power']}; usb rows {x['usb_rows']}/{len(a['rows'])}",
                         f"{st}{flag}", f"{x['n']}/{exp}", "yes" if a["raw_eq_inbox"] else "**NO**",
                         f"{x['segments']} (resumes {m.get('resumes', 0)})", dur,
                         f"{fmt(x['dec_mean'])} / {fmt(x['dec_agg'])}", fmt(x["pre_agg"]), fmt(x["ttft_med"], 0), mem,
                         f"{x['th_max']} ({x['th_dist']})", x["th_dist_items"], temp,
                         f"{x['batt_first']} → {x['batt_last']}", acc_ci(x["k"], x["n"])])
        hdr = ["run_id", "plan", "model", "variant", "sha256[:12]", "mode (meta) / power (samples)", "status",
               "rows / expected", "raw = inbox", "segments", "minutes: meta wall / sample span / active / Σ item",
               "decode tok/s mean / agg", "prefill tok/s agg", "TTFT median ms",
               "peak MiB " + ("VmRSS / RssAnon" if plat == "android" else "phys_footprint") + " (from first baseline sample)",
               "thermal max (share per state), from first baseline sample", "thermal share per state, item samples only",
               "battery °C first → last (max)", "battery % first → last", "acc % [95 % CI]"]
        out.append(f"\n### (b-{plat}) {title}\n")
        out.append(md_table(hdr, rows))
        prev_rid = {}
        ordered = sorted((x for x in apps if x["platform"] == plat), key=lambda x: x["rid"])
        for p_, q_ in zip(ordered, ordered[1:]):
            prev_rid[q_["rid"]] = p_["rid"]
        lo = [a for a in ordered if not M[a["rid"]]["mem_window_ok"]]
        hi = [a for a in ordered if M[a["rid"]]["mem_window_ok"] and M[a["rid"]]["mem_whole_mib"] - M[a["rid"]]["mem_mib"] >= 0.05]
        unit = "`VmRSS`" if plat == "android" else "`phys_footprint`"
        if hi:
            out.append(f"\nPeak-memory window: in {len(hi)} of {len(ordered)} runs the whole-file maximum of {unit} lies in "
                       "the untagged samples before the first `baseline` sample and **includes the previous run's leftover "
                       "memory**, so it is not reported as this run's peak: " + "; ".join(
                           f"`{a['rid']}` whole-file max {fmt(M[a['rid']]['mem_whole_mib'])} MiB at sample index "
                           f"{M[a['rid']]['mem_whole_idx']}, one of the {M[a['rid']]['mem_pre_n']} pre-baseline (cool-down) "
                           f"samples, which go down to {fmt(M[a['rid']]['mem_pre_min'])} MiB, vs "
                           f"{fmt(M[a['rid']]['mem_mib'])} MiB from the first baseline sample on (largest row `peak_rss_mb` "
                           f"{fmt(M[a['rid']]['row_peak_max'])}); previous run `{prev_rid.get(a['rid'], '–')}` peaked at "
                           f"{fmt(M[prev_rid[a['rid']]]['mem_mib']) if a['rid'] in prev_rid else '–'} MiB"
                           for a in hi) + f". In the other {len(ordered) - len(hi) - len(lo)} runs the two maxima are equal.")
        else:
            out.append(f"\nPeak-memory window: in all {len(ordered)} runs the whole-file maximum of {unit} equals the maximum "
                       "from the first `baseline` sample on.")
        if lo:
            out[-1] += (" Runs with no `baseline` sample (whole file used): " + ", ".join(f"`{a['rid']}`" for a in lo) + ".")
        # Thermal windows (see the definition above).
        def fpc(v):
            return "–" if v is None else fmt(100 * v)
        tdiff = [a for a in ordered if M[a["rid"]]["th_max_whole"] != M[a["rid"]]["th_max"]]
        out.append("\nThermal window: " + (f"in all {len(ordered)} runs the whole-file thermal max equals the max from the "
                                             "first `baseline` sample on." if not tdiff else
                                             "the whole-file thermal max differs from the max from the first `baseline` "
                                             "sample on in " + ", ".join(f"`{a['rid']}` ({M[a['rid']]['th_max_whole']} vs "
                                                                         f"{M[a['rid']]['th_max']})" for a in tdiff) + "."))
        nr = [a for a in ordered if not a["meta"].get("resumes") and M[a["rid"]]["th_ge2_whole"] is not None]

        def rng(key, runs):
            v = [100 * M[a["rid"]][key] for a in runs if M[a["rid"]][key] is not None]
            return f"{min(v):.1f}–{max(v):.1f} %, median {statistics.median(v):.1f} %" if v else "–"
        if nr:
            lo_r = min(nr, key=lambda a: M[a["rid"]]["th_ge2_whole"])
            out[-1] += (f" Share of samples at state ≥ 2 over the {len(nr)} runs that were not resumed (meta `resumes` = 0): "
                       f"whole file {rng('th_ge2_whole', nr)}; from the first `baseline` sample {rng('th_ge2', nr)}; item "
                       f"samples only {rng('th_ge2_items', nr)}. The lowest whole-file share is `{lo_r['rid']}` "
                       f"({fpc(M[lo_r['rid']]['th_ge2_whole'])} %; cool-down wait {M[lo_r['rid']]['cool_waited0']} s "
                       f"with {M[lo_r['rid']]['mem_pre_n']:,} samples before the first `baseline` sample; "
                       f"{fpc(M[lo_r['rid']]['th_ge2'])} % from the first `baseline` sample, "
                       f"{fpc(M[lo_r['rid']]['th_ge2_items'])} % over item samples only).")
        out[-1] += (" Per run, share of samples at state ≥ 2 as whole file / from first `baseline` sample / item samples only "
                   "(%; cool-down wait `waited_s` of segment 1): " + "; ".join(
                       f"`{a['rid'][:15]}` {fpc(M[a['rid']]['th_ge2_whole'])} / {fpc(M[a['rid']]['th_ge2'])} / "
                       f"{fpc(M[a['rid']]['th_ge2_items'])} ({M[a['rid']]['cool_waited0']} s"
                       + (", resumed" if a["meta"].get("resumes") else "") + ")"
                       for a in ordered if M[a["rid"]]["th_ge2_whole"] is not None) + ".")
        segtxt = [(a["rid"], M[a["rid"]]["seg_text"], M[a["rid"]]["pauses"], M[a["rid"]]["t_resets"])
                  for a in sorted(apps, key=lambda a: a["rid"]) if a["platform"] == plat and M[a["rid"]]["segments"] > 1]
        if segtxt:
            out.append("\nResumed runs (meta `segments`): " + " ".join(
                f"`{r}`: {t}; sample pauses > 10 s: {', '.join(fmt(p) + ' min' for p in ps) or 'none'}"
                f"{'; t_ns went backwards ' + str(tr) + '× (device restart)' if tr else ''}." for r, t, ps, tr in segtxt))

    out.append("\n### (b-energy) Android unplugged runs: energy and battery cross-check\n")
    rows = []
    for a in sorted(apps, key=lambda x: x["rid"]):
        x = M[a["rid"]]
        if a["platform"] != "android" or "E_J" not in x:
            continue
        cal = a["meta"].get("calibration") or {}
        rows.append([f"`{a['rid']}`", a["model"], a["variant"], f"{cal.get('unit')}, sign {cal.get('discharge_sign')}, median {cal.get('median_raw')}",
                     fmt(x["span_min"]), f"{fmt(x['E_cov'], 0)} s", f"{fmt(x['E_J'], 0)} J / {fmt(x['E_mAh'], 0)} mAh",
                     (", ".join("–" if w is None else f"{w:,}" for w in x["cool_waited"]) or "–")
                     + (f" s; {fmt(x.get('Ep_J'), 0)} J over {fmt(x.get('Ep_cov'), 0)} s "
                        f"({fmt(100 * x['Ep_J'] / x['E_J'], 1)} % of whole run)" if x.get("Ep_J") is not None and x["E_J"] else ""),
                     f"{fmt(x.get('Eb_J'), 0)} J / {fmt(x.get('Eb_mAh'), 0)} mAh",
                     f"{fmt(x['I_mean'], 3)} A / {fmt(x['P_mean'], 2)} W", f"{fmt(x['Ei_J'], 0)} J / {fmt(x['Ei_mAh'], 0)} mAh",
                     f"{fmt(x['E_rows'], 0)} J", f"{x['batt_first']} → {x['batt_last']} % = {fmt(x.get('gauge_mAh'), 0)} ± {fmt(BATTERY_MAH / 100, 0)} mAh",
                     f"{fmt(100 * (x['ratio'] - 1), 1)} %" if x.get("ratio") else "–",
                     x["cc_text"],
                     f"{fmt(x['idle_A'], 3)} A / {fmt(x['idle_W'], 2)} W",
                     f"{x['th_max']} ({x['th_dist']}); items only: {x['th_dist_items']}"])
    out.append(md_table(["run_id", "model", "variant", "current calibration (unit, discharge sign, idle median raw)",
                         "sample span min", "integral covers", "**whole-run current integral**",
                         "cool-down wait (meta `waited_s` per segment); integral before the first `baseline` sample",
                         "integral from the first `baseline` sample", "mean |I| / P over run",
                         "items-only integral (recomputed)", "Σ per-item app values", "battery gauge (Δ% × 5,150 mAh nominal)",
                         "integral vs gauge", "charge counter", "idle baseline (meta)",
                         "thermal max (share per state) from first baseline sample; share over item samples only"], rows))
    big = [(M[a["rid"]]["batt_first"] - M[a["rid"]]["batt_last"], M[a["rid"]]["ratio"]) for a in apps
           if a["platform"] == "android" and M[a["rid"]].get("ratio")]
    lo_d = [r for d, r in big if d >= 10]
    hi_d = [(d, r) for d, r in big if d < 10]
    bias_note = ""
    if lo_d:
        bias_note = (f"In the {len(lo_d)} runs whose gauge dropped by ≥ 10 % (drops {', '.join(str(d) for d, _ in sorted(big) if d >= 10)} %) "
                     f"the integral reads {fmt(100 * (1 - max(lo_d)), 1)}–{fmt(100 * (1 - min(lo_d)), 1)} % below the gauge; "
                     + (f"in the {len(hi_d)} runs with a drop of only {', '.join(str(d) for d, _ in sorted(hi_d))} % it reads "
                        f"{', '.join('+' + fmt(100 * (r - 1), 1) for _, r in sorted(hi_d))} % above it, where the ±1 % gauge "
                        f"resolution is {fmt(100 / max(d for d, _ in hi_d), 0)}–{fmt(100 / min(d for d, _ in hi_d), 0)} % of the drop, "
                        "so the gauge is too coarse to measure the bias in those runs." if hi_d else ""))
    er = [(a["rid"], M[a["rid"]]) for a in sorted(apps, key=lambda a: a["rid"])
          if a["platform"] == "android" and "E_J" in M[a["rid"]]]
    waits = collections.Counter(tuple(x["cool_waited"]) for _, x in er)
    pre = [(r, x) for r, x in er if x.get("Ep_J") is not None]
    cool_note = ""
    if er:
        common = waits.most_common(1)[0][0]
        odd_w = [(r, x) for r, x in er if tuple(x["cool_waited"]) != common]
        cool_note = (" **Cool-down.** The whole-run integral includes the pre-run cool-down wait, and that wait is not the "
                     f"same in every run: meta `waited_s` is {', '.join(str(w) for w in common)} s in {waits[common]} of "
                     f"{len(er)} runs" + ("".join(f", {', '.join(str(w) for w in x['cool_waited'])} s in `{r}`" for r, x in odd_w))
                     + ". " + (f"The integral over the samples before the first `baseline` sample is "
                               + "; ".join(f"{fmt(x['Ep_J'], 0)} J ({fmt(100 * x['Ep_J'] / x['E_J'], 1)} %) in `{r}`" for r, x in pre)
                               + ". " if pre else "")
                     + "So the whole-run values are not like-for-like across models. *From the first `baseline` sample* = "
                     "the same integral restricted to pairs of samples at or after the first `baseline` sample (the window "
                     "used for peak memory in b); for resumed runs it still contains the later segments' waits. "
                     "**For cross-model comparison use the items-only integral** (or Σ per-item app values), which "
                     "excludes every wait, load and warm-up.")
    out.append("\nDefinitions. *Whole-run current integral* = trapezoid integral over all samples of the run (idle baseline, "
               "cool-down, sha256 check, load, warm-up and items) of |I|·V (J) and |I| (mAh = A·s / 3.6), with I = "
               "|`current_now_raw`| × unit (µA) read through the run's idle calibration, V = `voltage_mv`/1000, and the same "
               "rules as the app (" + APP_SRC.format("model_metrics_window.dart") + "): samples not later than the previous one are dropped; a pair "
               "with a reading of the charging sign is skipped. *Items-only* = the same integral restricted to pairs of "
               "samples both tagged with an item id; *Σ per-item app values* = Σ of the rows' `energy_j_current_integral` "
               "(computed on the phone per item window)." + cool_note + " *Gauge* = (first − last `capacity_pct`) × 5,150 mAh / 100. "
               + BATTERY_SOURCE + ". `capacity_pct` is an integer, so the true drop lies within ±1 % of the reported drop "
               f"(±{BATTERY_MAH / 100:.1f} mAh, shown as ±{BATTERY_MAH / 100:.0f}). *Integral vs gauge* = whole-run mAh / gauge mAh − 1. "
               + bias_note +
               " *Charge counter* = `charge_counter_uah` over the run's samples; energy = drop × last voltage as in "
               "`bench/android_monitor.py` (only when the counter never reads 1 µAh, its floor value: where it moves, it "
               "decrements to a floor of 1 µAh and then stays there). Energy of test-mode runs is not computed (USB "
               "power). The Oct run is Llama 3.2 1B *stock* Q4_K_M (bartowski spike file, sha 6f85a640a97c); the December runs "
               "are the Q4_K_M-imml ladder files.")
    return "\n".join(out), M


def claims_b(apps, M):
    by = {a["rid"]: a for a in apps}

    def g(prefix):
        rid = next((r for r in sorted(M) if r.startswith(prefix)), None)
        return rid, (M.get(rid) if rid else None)
    S1 = "01_PROJECT_STATUS"

    def th_c(x):
        return [("share of samples ≥ 2, whole file (includes the pre-run cool-down)", 100 * x["th_ge2_whole"]),
                ("from the first baseline sample", 100 * x["th_ge2"]),
                ("item samples only", 100 * x["th_ge2_items"])]

    def th_note(x, quoted, tol):
        ok = [d for d, v in th_c(x) if abs(v - quoted) <= tol + 1e-9]
        strict = [d for d, v in th_c(x) if abs(v - quoted) <= 0.5 + 1e-9]
        whole = th_c(x)[0][0]
        if ok == [whole]:
            return ("matches only on the whole-file share, which includes the pre-run cool-down wait "
                    f"({x['cool_waited0']} s) and is not comparable across runs; quote the item-samples-only share instead")
        if strict == [whole]:
            return (f"all three windows lie within the ±{tol} tolerance of this approximate figure, but only the whole-file "
                    f"share, which includes the pre-run cool-down wait ({x['cool_waited0']} s), rounds to {quoted}; quote "
                    "the item-samples-only share instead")
        if len(ok) == len(th_c(x)) and tol > 0.5:
            near = min(th_c(x), key=lambda dv: abs(dv[1] - quoted))[0]
            return (f"approximate figure: all three windows lie within the ±{tol} tolerance and none rounds to {quoted} "
                    f"at integer precision; the closest is the {'whole-file share' if near == whole else near}. The doc's "
                    "\"of the run\" most likely means the whole file (closest value), which includes the pre-run cool-down wait "
                    f"({x['cool_waited0']} s); quote the item-samples-only share ({fmt(100 * x['th_ge2_items'])} %) instead"
                    if not strict else "")
        return ""

    def mem_c(x):
        return [("max row peak_rss_mb / 1000 (doc convention)", x["row_peak_max"] / 1000 if x["row_peak_max"] else None),
                ("max sampled MiB / 1024 = GiB", x["mem_mib"] / 1024), ("max sampled MiB / 1000", x["mem_mib"] / 1000)]
    rid, x = g("20261026-125921")
    if x:
        claim("b", f"{S1} 2026-10-26", "Android test run duration min", "17.8", [("meta wall", x["wall_min"]), ("sample span", x["span_min"])])
        claim("b", f"{S1} 2026-10-26", "Android test run decode tok/s (about 8)", "8", [("item mean", x["dec_mean"])])
    rid, x = g("20261026-134927")
    if x:
        claim("b", f"{S1} 2026-10-26", "Android unplugged run duration min", "18.6", [("meta wall", x["wall_min"]), ("sample span", x["span_min"])])
        claim("b", f"{S1} 2026-10-26", "peak RSS first item MB", "1924", [("row peak_rss_mb, first row (MiB)", x["row_peak_first"])])
        claim("b", f"{S1} 2026-10-26", "peak RSS last item MB", "1960", [("row peak_rss_mb, last row (MiB)", x["row_peak_last"])])
        claim("b", f"{S1} 2026-10-26", "battery temperature start °C", "32", [("first sample", x["temp_first"])])
        claim("b", f"{S1} 2026-10-26", "battery temperature end °C", "42", [("last sample", x["temp_last"]), ("max", x["temp_max"])])
        claim("b", f"{S1} 2026-10-26", "current integral J", "4899", [("Σ per-item app values", x.get("E_rows")),
                                                                    ("items-only recomputed", x.get("Ei_J")), ("whole run", x.get("E_J"))],
              note="the October entry used the per-item sum; the December entries use the whole-run integral")
        claim("b", f"{S1} 2026-10-26", "charge counter energy J", "3225", [("drop × last voltage (whole run)", x.get("cc_J")),
                                                                         ("Σ per-item energy_j (charge counter)", x.get("cc_rows_J"))])
        claim("b", f"{S1} 2026-10-26", "charge counter mAh", "213.8", [("drop µAh / 1000", x.get("cc_mAh"))])
        claim("b", f"{S1} 2026-10-26", "battery drop mAh (100→96 %)", "206", [("Δ% × 5150/100", x.get("gauge_mAh"))])
        claim("b", f"{S1} 2026-10-26", "idle baseline mA", "246", [("meta idle_baseline.mean_current_a × 1000", (x.get("idle_A") or 0) * 1000 if x.get("idle_A") else None)])
    rid, x = g("20261128-074738")
    if x:
        claim("b", f"{S1} 2026-11-28", "Qwen2B-imml test run min", "34", [("meta wall", x["wall_min"])])
        claim("b", f"{S1} 2026-11-28", "decode tok/s", "4.6", [("item mean", x["dec_mean"]), ("agg = Σ tokens ÷ Σ generation time", x["dec_agg"])])
        claim("b", f"{S1} 2026-11-28", "peak RSS GB", "2.9", mem_c(x))
        claim("b", f"{S1} 2026-11-28", "battery temperature start °C", "28.7", [("first sample", x["temp_first"]), ("first row battery_temp_c_start", x["row_temp_start"])])
        claim("b", f"{S1} 2026-11-28", "battery temperature end °C", "41.1", [("last sample", x["temp_last"]), ("max", x["temp_max"])])
    rid, x = g("20261130-124756")
    if x:
        claim("b", f"{S1} 2026-11-28 (Qwen 4B)", "Qwen4B test run min", "71", [("meta wall", x["wall_min"])])
        claim("b", f"{S1} 2026-11-28 (Qwen 4B)", "decode tok/s", "2.1", [("item mean", x["dec_mean"]), ("agg = Σ tokens ÷ Σ generation time", x["dec_agg"])])
        claim("b", f"{S1} 2026-11-28 (Qwen 4B)", "peak RSS GB", "5.6", mem_c(x))
    rid, x = g("20261201-111732")
    if x:
        claim("b", f"{S1} 2026-11-28 (Gemma)", "Gemma test run min", "45", [("meta wall", x["wall_min"])])
        claim("b", f"{S1} 2026-11-28 (Gemma)", "decode tok/s", "3.5", [("item mean", x["dec_mean"]), ("agg = Σ tokens ÷ Σ generation time", x["dec_agg"])])
        claim("b", f"{S1} 2026-11-28 (Gemma)", "peak RSS GB", "5.0", mem_c(x))
    for pre, name, mins, kj, mah, gauge, gb, t0, t1, b0, b1, where in (
            ("20261202-120320", "Qwen3.5 2B", "39", "9.658", "670", "721", "2.9", "32", "45", "87", "73", "2026-12-02 / 2026-12-05 table"),
            ("20261205-131444", "Phi-4-mini", "56.8", "14.2", "1001", "1133", "5.3", "37", "47", "86", "64", "2026-12-05"),
            ("20261205-193403", "Llama 1B", "21.4", "5.154", "340", "258", "2.0", "30", "40", "99", "94", "2026-12-05"),
            ("20261206-120435", "Gemma E2B", "51", "11.5", "779", "876", "5.0", None, None, "98", "81", "2026-12-05 table"),
            ("20261206-130424", "Qwen3.5 4B", "84", "18.0", "1299", "1442", "5.8", None, None, "81", "53", "2026-12-05 table")):
        rid, x = g(pre)
        if not x:
            continue
        w = f"{S1} {where}"
        claim("b", w, f"{name} energy run minutes", mins, [("sample span", x["span_min"]), ("meta wall", x["wall_min"])])
        claim("b", w, f"{name} current integral kJ", kj, [("whole run", x["E_J"] / 1000), ("items only", x["Ei_J"] / 1000)],
              note=f"whole run − quoted = {x['E_J'] - 1000 * float(kj):+.1f} J")
        claim("b", w, f"{name} current integral mAh", mah, [("whole run", x["E_mAh"]), ("items only", x["Ei_mAh"])])
        claim("b", w, f"{name} gauge mAh", gauge, [("Δ% × 5150/100", x.get("gauge_mAh"))])
        claim("b", w, f"{name} battery % start", b0, [("first sample", float(x["batt_first"]))])
        claim("b", w, f"{name} battery % end", b1, [("last sample", float(x["batt_last"]))])
        claim("b", w, f"{name} peak RSS GB", gb, mem_c(x))
        if t0:
            claim("b", w, f"{name} battery °C start", t0, [("first sample", x["temp_first"])])
            claim("b", w, f"{name} battery °C end", t1, [("last sample", x["temp_last"]), ("max", x["temp_max"])])
    for pre, name, mins, kj in (("20261205-193403", "Llama 1B", "21", "5.2"), ("20261202-120320", "Qwen3.5 2B", "39", "9.7"),
                                ("20261205-131444", "Phi-4-mini", "57", "14.2")):
        rid, x = g(pre)
        if x:
            claim("b", f"{S1} 2026-12-05 table", f"{name} energy run minutes (table)", mins, [("sample span", x["span_min"]), ("meta wall", x["wall_min"])])
            claim("b", f"{S1} 2026-12-05 table", f"{name} current integral kJ (table)", kj, [("whole run", x["E_J"] / 1000)])
    rid, x = g("20261202-120320")
    if x:
        claim("b", f"{S1} 2026-12-02", "Qwen2B energy run mean draw A", "1.03", [("mAh × 3.6 / covered s", x["I_mean"])])
        claim("b", f"{S1} 2026-12-02", "Qwen2B thermal status 2, share of run %", "20", th_c(x), tol=2.5, note=th_note(x, 20, 2.5))
        claim("b", f"{S1} 2026-12-02", "Qwen2B gauge J (721 mAh)", "10415", [("gauge mAh × 3.6 × mean V", None)],
              note="not recomputed: the doc converts mAh to J with an unstated voltage")
    rid, x = g("20261205-131444")
    if x:
        claim("b", f"{S1} 2026-12-05", "Phi thermal status 3 samples", "150",
              [("samples with thermal_status = 3, whole file", float(x["th_n_whole"].get(3, 0))),
               ("from the first baseline sample", float(x["th_n"].get(3, 0))),
               ("item samples only", float(x["th_n_items"].get(3, 0)))], tol=0,
              note="Android status 3 is SEVERE, not critical (critical = 4)")
    rid, x = g("20261205-193403")
    if x:
        claim("b", f"{S1} 2026-12-05", "Llama thermal max", "1", [("max thermal_status", float(x["th_max"]))], tol=0)
    ratios = [M[r]["ratio"] for r in sorted(M) if M[r].get("ratio") and by[r]["platform"] == "android" and (M[r]["batt_first"] or 0) < 99]
    if ratios:
        lo, hi = 100 * (1 - max(ratios)), 100 * (1 - min(ratios))
        CLAIMS.append(("b", f"{S1} 2026-12-05", "current integral reads 7–12 % below the gauge (runs not starting near full)",
                       "7–12", f"{fmt(lo, 1)}–{fmt(hi, 1)} % below over {len(ratios)} runs starting below 99 %",
                       "matches" if round(lo) >= 7 and round(hi) <= 12 else "**DIFFERS**"))
    for pre, name, mins, dec, gb in (("20261202-200137", "Llama 1B", "3.0", "45", "0.40"), ("20261202-200827", "Qwen3.5 2B-imml", "6.9", "25", "0.53"),
                                     ("20261202-202217", "Gemma 4 E2B", "9.9", "20", "0.43"), ("20261202-204003", "Phi-4-mini", "12.4", "12", "0.82"),
                                     ("20261202-210050", "Qwen3.5 4B", "17.7", "10", "0.88")):
        rid, x = g(pre)
        if not x:
            continue
        w = f"{S1} 2026-12-03 iOS table"
        claim("b", w, f"iOS {name} time min", mins, [("meta wall", x["wall_min"])])
        claim("b", w, f"iOS {name} decode tok/s", dec, [("item mean", x["dec_mean"]), ("agg = Σ tokens ÷ Σ generation time", x["dec_agg"])])
        claim("b", w, f"iOS {name} footprint GB", gb, mem_c(x))
        claim("b", w, f"iOS {name} reached thermal state 2", "2", [("max thermal_state", float(x["th_max"]))], tol=0)
    rid, x = g("20261202-230751")
    if x:
        w = f"{S1} 2026-12-03 iOS unplugged"
        claim("b", w, "minutes", "6.1", [("meta wall", x["wall_min"])])
        claim("b", w, "decode first item", "30.6", [("first row decode_tps", x["dec_first"])])
        claim("b", w, "decode last item", "21.8", [("last row decode_tps", x["dec_last"])])
        claim("b", w, "decode mean", "26.7", [("item mean", x["dec_mean"])])
        claim("b", w, "max footprint MB", "520", [("max sampled phys_footprint MiB", x["mem_mib"])])
        claim("b", w, "thermal state 2 share %", "62", th_c(x), note=th_note(x, 62, 0.5))
        claim("b", w, "battery start %", "80", [("first sample", float(x["batt_first"]))])
        claim("b", w, "battery end %", "80", [("last sample", float(x["batt_last"]))])


# ------------------------------------------------------------------ (c) parity and pairs

def pair_stats(A, B, keys=None):
    com = [k for k in A if k in B] if keys is None else [k for k in keys if k in A and k in B]
    same = sum(A[k]["output_text"] == B[k]["output_text"] for k in com)
    b = sum(A[k]["correct"] == 1 and B[k]["correct"] == 0 for k in com)
    c = sum(A[k]["correct"] == 0 and B[k]["correct"] == 1 for k in com)
    return dict(n=len(com), same=same, b=b, c=c, ka=sum(A[k]["correct"] for k in com), kb=sum(B[k]["correct"] for k in com),
                p=mcnemar_exact(b, c))


def strata(items):
    out = [("all", None), ("MC (MMLU+ARC+HS)", lambda x: x["benchmark"] in MC),
           ("commonsense (ARC+HS)", lambda x: x["benchmark"] in ("arc_challenge", "hellaswag")),
           ("maths (GSM8K+MGSM)", lambda x: x["benchmark"] in MATH)]
    out += [(BENCH_LABEL[b], (lambda bb: lambda x: x["benchmark"] == bb)(b)) for b in BENCH]
    out += [(f"MGSM {lg}", (lambda ll: lambda x: x["benchmark"] == "mgsm" and x.get("language") == ll)(lg)) for lg in LANGS]
    return out


def section_c(apps, acc, groups, M, sets):
    out = ["## (c) Parity, repeats and cross-device pairs\n",
           "### (c1) App vs llama-server on the same phone (`python -m bench.parity APP REF`)\n",
           "Each `results/raw/ref-*.jsonl` (llama-server on the phone: Android via `adb`, iOS via the old native FYPBench "
           "app, `scripts/ios_reference.sh`) is paired with every app run on the same platform with the same GGUF sha256. "
           "`bench.parity` is run as a subprocess here (its `PARITY:` line and exit code are quoted) and its `compare()` "
           "gives the counts: *same text* = identical `output_text`; *same tokens* = identical (`prompt_tokens`, "
           "`output_tokens`). The designated parity pair of each phone × model is marked ★ (the app run made for parity, "
           "per 01_PROJECT_STATUS).\n"]
    designated = {"20261026-125921", "20261128-074738", "20261130-124756", "20261201-111732", "20261201-204448",
                  "20261202-200137", "20261202-200827", "20261202-202217", "20261202-204003", "20261202-210050"}
    refs = []
    for path in sorted(glob.glob(R("results", "raw", "ref-*.jsonl"))):
        rs, _ = read_jsonl(path)
        f = rs[0] if rs else {}
        refs.append(dict(path=path, rows=rs, items=by_item(rs), platform=f.get("platform"), model=f.get("model"),
                         variant=f.get("variant"), sha=f.get("quant_file_sha256") or "", notes=f.get("notes", ""),
                         engine_args=f.get("engine_args"), dates=date_range(rs)))
    rows, notes = [], []
    for ref in refs:
        cands = [a for a in apps if a["platform"] == ref["platform"] and a["sha"] == ref["sha"]]
        if not cands:
            rows.append([f"`{os.path.basename(ref['path'])}`", ref["model"], ref["variant"], ref["sha"][:12], ref["dates"],
                         "(no app run with this sha256)", "–", "–", "–", "–", "–"])
        for a in sorted(cands, key=lambda a: a["rid"]):
            proc = subprocess.run([sys.executable, "-m", "bench.parity", a["raw_path"], ref["path"], "--show", "0"],
                                  cwd=ROOT, capture_output=True, text=True)
            verdict = next((l for l in proc.stdout.splitlines() if l.startswith("PARITY:")), "PARITY: ?")
            res = parity_mod.compare(parity_mod.load(a["raw_path"]), parity_mod.load(ref["path"]))
            n = len(res["common"])
            eng = " ".join((a["meta"].get("engine_args") or [])[2:])
            star = "★ " if a["rid"][:15] in designated else ""
            real = [k for k in res["diverged"] if k in res["common"]]
            if real:
                bounds = M[a["rid"]].get("seg_bounds") or []
                order = [r.get("item_id") for r in a["rows"]]
                A_, B_ = parity_mod.load(a["raw_path"]), parity_mod.load(ref["path"])
                desc = []
                for k in real:
                    pos = order.index(k) if k in order else None
                    seg = sum(1 for b in bounds if b is not None and pos is not None and pos >= b) if bounds else 1
                    desc.append(f"`{k}` (row {pos + 1 if pos is not None else '?'}, segment {seg}; tokens app {A_[k][1:]} vs ref {B_[k][1:]}; "
                                f"score app {a['items'][k]['correct'] if k in a['items'] else '?'} vs ref "
                                f"{by_item(ref['rows'])[k]['correct'] if k in by_item(ref['rows']) else '?'})")
                notes.append(f"`{a['rid']}` vs `{os.path.basename(ref['path'])}`: {len(real)} of {len(res['common'])} common items differ: "
                             + "; ".join(desc) + ".")
            rows.append([f"`{os.path.basename(ref['path'])}`", ref["model"], ref["variant"], ref["sha"][:12], ref["dates"],
                         f"{star}`{a['rid']}` ({M[a['rid']]['mode']}; `{eng}`)", n,
                         f"{len(res['same_text'])}/{n}", f"{len(res['same_tokens'])}/{n}",
                         f"{verdict.replace('PARITY: ', '')} (exit {proc.returncode})", f"{len(res['only_a'])}/{len(res['only_b'])}"])
    out.append(md_table(["reference", "model", "variant", "sha256[:12]", "reference rows written (UTC)", "app run (mode; engine args)",
                         "common items", "same text", "same tokens", "bench.parity verdict", "only app / only ref"], rows))
    if notes:
        out.append("\n**Pairs that are not identical on their common items:** " + " ".join(notes) +
                   " Every other app run is identical to its reference on all common items.")
    out.append("\nNotes: `ref-android-pinned.jsonl` has no `engine_args` in its rows (notes: \"date pinned; t=8; USB charging\"); "
               "it predates `--cache-ram 0`, which does not change outputs (01_PROJECT_STATUS 2026-10-26). A verdict NOT "
               "IDENTICAL with common < app rows only means the app run has more items than the 30-item reference (the 810-item run).\n")

    # (c2) repeats and the withdrawn pilot
    out.append("### (c2) Same-device repeats and the withdrawn October pilot\n")
    smoke = {os.path.basename(p)[6:-6]: by_item(read_jsonl(p)[0]) for p in sorted(glob.glob(R("results", "raw", "smoke-*.jsonl")))}
    refpin = next((by_item(r["rows"]) for r in refs if r["path"].endswith("ref-android-pinned.jsonl")), {})
    q2f16 = next((g for g in groups.values() if g["model"] == "qwen3.5-2b" and g["variant"] == "F16" and g["platform"] == "mac"), None)
    q2rep = next((g for g in groups.values() if g["model"] == "qwen3.5-2b" and g["variant"] == "F16-rep"), None)
    pairs = []
    if q2f16 and q2rep:
        pairs.append(("Mac Metal Qwen3.5 2B F16 vs F16-rep (same file, repeat)", q2f16["items"], q2rep["items"], "valid repeat"))
    if "android" in smoke and "android-repeat" in smoke:
        pairs.append(("smoke-android vs smoke-android-repeat (same phone, same file)", smoke["android"], smoke["android-repeat"],
                      "pilot (real date in prompt; check prompt_tokens)"))
    for a_, b_ in (("mac", "ios"), ("mac", "android"), ("ios", "android")):
        if a_ in smoke and b_ in smoke:
            pairs.append((f"smoke-{a_} vs smoke-{b_}", smoke[a_], smoke[b_], "CONFOUNDED (unpinned date), withdrawn"))
    if "android" in smoke and refpin:
        pairs.append(("smoke-android (real date) vs ref-android-pinned (pinned date), same phone + file", smoke["android"], refpin,
                      "shows the date confound"))
    rows = []
    for name, A, B, status in pairs:
        s = pair_stats(A, B)
        com = [k for k in A if k in B]
        sp = sum(A[k].get("prompt_tokens") == B[k].get("prompt_tokens") for k in com)
        rows.append([name, s["n"], f"{s['same']}/{s['n']}", f"{sp}/{s['n']}", f"{s['b'] + s['c']} ({s['b']}/{s['c']})",
                     f"{pct(s['ka'], s['n'])} / {pct(s['kb'], s['n'])}", fmt_p(s["p"]), status])
    out.append(md_table(["pair", "common items", "same text", "same prompt_tokens", "score flips (A-only / B-only right)",
                         "acc % A / B", "McNemar p", "status"], rows))
    if all(k in smoke for k in ("mac", "ios", "android")):
        com = [k for k in smoke["mac"] if k in smoke["ios"] and k in smoke["android"]]
        dis = sum(len({smoke[d][k]["correct"] for d in ("mac", "ios", "android")}) > 1 for k in com)
        out.append(f"\nOctober three-device pilot: items whose score is not the same on Mac, iPhone and Android = **{dis}/{len(com)}** "
                   "(the withdrawn \"7/30\" figure of 01_PROJECT_STATUS 2026-10-18).")
        CLAIMS.append(("c", "01_PROJECT_STATUS 2026-10-18 (withdrawn 2026-12-02)", "items scored differently across Mac, iPhone, Android",
                       "7/30", f"{dis}/{len(com)}", "matches" if dis == 7 and len(com) == 30 else "**DIFFERS**"))
    if "android" in smoke and refpin:
        s = pair_stats(smoke["android"], refpin)
        CLAIMS.append(("c", "01_PROJECT_STATUS 2026-12-02", "real vs pinned date, same phone and file: texts differ", "22/30",
                       f"{s['n'] - s['same']}/{s['n']}", "matches" if (s["n"] - s["same"], s["n"]) == (22, 30) else "**DIFFERS**"))
        CLAIMS.append(("c", "01_PROJECT_STATUS 2026-12-02", "real vs pinned date: scores differ", "6/30",
                       f"{s['b'] + s['c']}/{s['n']}", "matches" if (s["b"] + s["c"], s["n"]) == (6, 30) else "**DIFFERS**"))
    if q2f16 and q2rep:
        s = pair_stats(q2f16["items"], q2rep["items"])
        CLAIMS.append(("c", "16_RESULTS_SNAPSHOT §2", "F16 vs F16 repeat on Mac Metal: maths flips", "0/450",
                       f"{s['b'] + s['c']}/{s['n']} (text identical {s['same']}/{s['n']})",
                       "matches" if s["b"] + s["c"] == 0 and s["n"] == 450 else "**DIFFERS**"))

    # (c3) cross-device 810
    out.append("\n### (c3) Cross-device set: Qwen3.5 2B Q4_K_M-imml, one GGUF on four backends (+ F16 vs Q4 for scale)\n")
    ios810 = next((a for a in apps if a["rid"].startswith("20261203-174731")), None)

    def grp(platform, backend, variant, model="qwen3.5-2b"):
        return next((g for g in groups.values() if g["platform"] == platform and g["backend"] == backend
                     and g["variant"] == variant and g["model"] == model), None)
    runs = collections.OrderedDict()
    if ios810:
        runs["iPhone Metal (app)"] = ios810["items"]
    for lab, pl, be, v in (("Mac Metal", "mac", "Metal (M1)", "Q4_K_M-imml"), ("Android CPU", "android", "CPU (T606)", "Q4_K_M-imml"),
                           ("Mac CPU", "mac", "CPU (M1)", "Q4_K_M-imml-cpu")):
        g = grp(pl, be, v)
        if g:
            runs[lab] = g["items"]
    f16 = grp("mac", "Metal (M1)", "F16")
    srcs = {"iPhone Metal (app)": f"`results/raw/{ios810['rid']}.jsonl`" if ios810 else "",
            "Mac Metal": "`mac-qwen3.5-2b-Q4_K_M-imml(-mc)`", "Android CPU": "`android-qwen3.5-2b-Q4_K_M-imml-mc/-math30`",
            "Mac CPU": "`mac-qwen3.5-2b-Q4_K_M-imml-cpu` (maths only)"}
    out.append("Runs: " + "; ".join(f"{k} = {srcs[k]} ({len(v)} items)" for k, v in runs.items()) +
               ". Every pair is compared on the items both have, restricted to the 810 xplat items. *Flips* = items scored "
               "right in one run and wrong in the other (A-only / B-only right); *text same* = identical `output_text`.\n")
    x810 = sets["XPLAT810"]
    labels = list(runs)
    pairlist = [(labels[i], labels[j]) for i in range(len(labels)) for j in range(i + 1, len(labels))]
    if f16 and "Mac Metal" in runs:
        pairlist.append(("Mac Metal F16 (for scale)", "Mac Metal"))
        runs["Mac Metal F16 (for scale)"] = f16["items"]
    rows = []
    stats_c3 = {}
    for A_, B_ in pairlist:
        A, B = runs[A_], runs[B_]
        for sname, pred in strata(None):
            keys = [k for k in A if k in B and k in x810 and (pred is None or pred(A[k]))]
            if not keys:
                continue
            s = pair_stats(A, B, keys)
            stats_c3[(A_, B_, sname)] = s
            rows.append([f"{A_} vs {B_}", sname, s["n"], f"{s['same']} ({pct(s['same'], s['n'])} %)",
                         f"{s['b'] + s['c']} ({s['b']}/{s['c']})", pct(s["b"] + s["c"], s["n"]),
                         f"{pct(s['ka'], s['n'])} / {pct(s['kb'], s['n'])}", fmt_p(s["p"])])
    out.append(md_table(["pair (A vs B)", "stratum", "common items", "text same", "flips (A-only / B-only right)", "flip %",
                         "acc % A / B", "McNemar p"], rows))
    # snapshot claims
    def sc(a, b, s, field):
        st = stats_c3.get((a, b, s)) or stats_c3.get((b, a, s))
        if not st:
            return None
        return 100 * (st["b"] + st["c"]) / st["n"] if field == "flip" else st
    snap4 = [("iPhone Metal (app)", "Mac Metal", "all", "0.0"), ("iPhone Metal (app)", "Android CPU", "MC (MMLU+ARC+HS)", "2.0"),
             ("iPhone Metal (app)", "Android CPU", "GSM8K", "16.7"), ("iPhone Metal (app)", "Android CPU", "MGSM", "23.9"),
             ("Mac Metal", "Android CPU", "MC (MMLU+ARC+HS)", "2.0"), ("Mac Metal", "Android CPU", "GSM8K", "16.7"),
             ("Mac Metal", "Android CPU", "MGSM", "23.9"), ("iPhone Metal (app)", "Mac CPU", "GSM8K", "3.3"),
             ("iPhone Metal (app)", "Mac CPU", "MGSM", "21.1"), ("Mac CPU", "Android CPU", "GSM8K", "20.0"),
             ("Mac CPU", "Android CPU", "MGSM", "19.4"), ("Mac Metal F16 (for scale)", "Mac Metal", "MC (MMLU+ARC+HS)", "6.3"),
             ("Mac Metal F16 (for scale)", "Mac Metal", "GSM8K", "13.3"), ("Mac Metal F16 (for scale)", "Mac Metal", "MGSM", "24.4")]
    for a, b, s, cv in snap4:
        claim("c", "16_RESULTS_SNAPSHOT §4", f"{a} vs {b}: {s} flip %", cv, [("810-item set", sc(a, b, s, "flip"))])
    for lab, cv in (("iPhone Metal (app)", "61.0"), ("Mac Metal", "61.0"), ("Android CPU", "62.0")):
        if lab in runs:
            ks = [k for k in runs[lab] if k in x810]
            claim("c", "16_RESULTS_SNAPSHOT §4", f"{lab} accuracy on the 810 items %", cv,
                  [(f"{len(ks)} items", 100 * sum(runs[lab][k]["correct"] for k in ks) / len(ks) if ks else None)])
    # §2 Mac Metal vs Mac CPU on all 450 maths items
    if "Mac Metal" in runs and "Mac CPU" in runs:
        A, B = runs["Mac Metal"], runs["Mac CPU"]
        for b_, cv in (("gsm8k", "17.3"), ("mgsm", "18.7")):
            keys = [k for k in A if k in B and A[k]["benchmark"] == b_]
            s = pair_stats(A, B, keys)
            claim("c", "16_RESULTS_SNAPSHOT §2", f"Mac Metal vs Mac CPU (all 450 maths) {BENCH_LABEL[b_]} flip %", cv,
                  [(f"{s['n']} items", 100 * (s['b'] + s['c']) / s['n'] if s['n'] else None)])
        keys = [k for k in A if k in B]
        s = pair_stats(A, B, keys)
        CLAIMS.append(("c", "16_RESULTS_SNAPSHOT §2", "Metal vs CPU (Mac, 450 maths): A-only vs B-only right, p", "49 vs 33, p = 0.10",
                       f"{s['b']} vs {s['c']}, p = {fmt_p(s['p'])} (n = {s['n']})",
                       "matches" if (s["b"], s["c"]) == (49, 33) else "**DIFFERS**"))
    if "Mac Metal" in runs and "Android CPU" in runs:
        A, B = runs["Mac Metal"], runs["Android CPU"]
        keys = [k for k in A if k in B and A[k]["benchmark"] == "mgsm"]
        s = pair_stats(A, B, keys)
        CLAIMS.append(("c", "01_PROJECT_STATUS 2026-12-02 / 16 §2", "Mac Metal vs Android CPU, MGSM: Mac-only vs Android-only right (21 vs 22, p = 1.0)",
                       "21 vs 22", f"{s['b']} vs {s['c']}, p = {fmt_p(s['p'])} (n = {s['n']})",
                       "matches" if (s["b"], s["c"]) == (21, 22) else "**DIFFERS**"))

    def txt_diff(a, b, s_):
        st = stats_c3.get((a, b, s_)) or stats_c3.get((b, a, s_))
        return 100 * (st["n"] - st["same"]) / st["n"] if st else None
    for a, b, s_, cv, w in (("Mac Metal", "Android CPU", "GSM8K", "100", "§2 (97–100 %)"), ("Mac Metal", "Android CPU", "MGSM", "97", "§2 (97–100 %)"),
                            ("Mac CPU", "Android CPU", "GSM8K", "93", "§2/§4 (93–97 %)"), ("Mac CPU", "Android CPU", "MGSM", "97", "§2/§4 (93–97 %)"),
                            ("iPhone Metal (app)", "Mac Metal", "GSM8K", "3", "§4 (3–4 %)"), ("iPhone Metal (app)", "Mac Metal", "MGSM", "4", "§4 (3–4 %)"),
                            ("iPhone Metal (app)", "Mac CPU", "GSM8K", "100", "§4 (95–100 %)"), ("iPhone Metal (app)", "Mac CPU", "MGSM", "95", "§4 (95–100 %)")):
        claim("c", f"16_RESULTS_SNAPSHOT {w}", f"{a} vs {b}: {s_} output texts that differ %", cv, [("810-item set", txt_diff(a, b, s_))])
    for b_, cv in (("mmlu", "3.0"), ("arc_challenge", "0.5"), ("hellaswag", "2.5")):
        claim("c", "16_RESULTS_SNAPSHOT §2 (MC 0.5–3.0 %)", f"Mac Metal vs Android CPU {BENCH_LABEL[b_]} flip %", cv,
              [("810-item set", sc("Mac Metal", "Android CPU", BENCH_LABEL[b_], "flip"))])
    if "Mac Metal" in runs and "Mac CPU" in runs:
        A, B = runs["Mac Metal"], runs["Mac CPU"]
        keys = [k for k in A if k in B]
        s = pair_stats(A, B, keys)
        claim("c", "16_RESULTS_SNAPSHOT §2", "Mac Metal vs Mac CPU: maths output texts that differ % (450)", "95",
              [(f"{s['n']} items", 100 * (s['n'] - s['same']) / s['n'] if s['n'] else None)])
    for v, mc_lo, mc_hi, g_, m_ in (("Q4_K_M-imml", "4.0", "7.5", "20.0", "20.7"), ("Q4_K_M", "6.5", "13.5", "30.7", "18.7"),
                                    ("Q2_K-imml", "24.5", "43.5", "38.0", "29.0")):
        g = grp("mac", "Metal (M1)", v)
        if not (f16 and g):
            continue
        A, B = f16["items"], g["items"]
        fr = {}
        for b_ in BENCH:
            keys = [k for k in A if k in B and A[k]["benchmark"] == b_]
            st = pair_stats(A, B, keys)
            fr[b_] = 100 * (st["b"] + st["c"]) / st["n"] if st["n"] else None
        mcv = [fr[b_] for b_ in ("mmlu", "arc_challenge", "hellaswag")]
        claim("c", "16_RESULTS_SNAPSHOT §2", f"F16 vs {v} (Mac, 1,050 items): lowest MC benchmark flip %", mc_lo, [("min over MMLU/ARC/HS", min(mcv))])
        claim("c", "16_RESULTS_SNAPSHOT §2", f"F16 vs {v} (Mac, 1,050 items): highest MC benchmark flip %", mc_hi, [("max over MMLU/ARC/HS", max(mcv))])
        claim("c", "16_RESULTS_SNAPSHOT §2", f"F16 vs {v} (Mac): GSM8K flip % (150)", g_, [("150 items", fr["gsm8k"])])
        claim("c", "16_RESULTS_SNAPSHOT §2", f"F16 vs {v} (Mac): MGSM flip % (300)", m_, [("300 items", fr["mgsm"])])

    # (c4) every same-sha pair
    out.append("\n### (c4) Every pair of runs of the same GGUF (sha256) from different sources or backends\n")
    out.append("Groups: each accuracy group of (a3), each app run, each reference. Smoke runs are excluded (unpinned date). "
               "Pairs are compared on their common complete items. This includes the 30-item accuracy-identity spot "
               "checks of every phone ladder run against the Mac (F1: Metal = Metal is expected to give 0 flips; Android "
               "CPU vs Mac Metal is the backend noise floor).\n")
    G = []
    for g in groups.values():
        G.append(dict(label=f"{g['platform']} {g['backend']} {g['variant']}", sha=g["sha"], model=g["model"], items=g["items"]))
    for a in sorted(apps, key=lambda a: a["rid"]):
        G.append(dict(label=f"app {a['rid']}", sha=a["sha"], model=a["model"], items=a["items"]))
    for ref in refs:
        G.append(dict(label=f"ref {os.path.basename(ref['path'])[:-6]}", sha=ref["sha"], model=ref["model"], items=ref["items"]))
    rows = []
    for i in range(len(G)):
        for j in range(i + 1, len(G)):
            A, B = G[i], G[j]
            if not A["sha"] or A["sha"] != B["sha"]:
                continue
            com = [k for k in A["items"] if k in B["items"]]
            if not com:
                continue
            s = pair_stats(A["items"], B["items"])
            mcq = [k for k in com if A["items"][k]["benchmark"] in MC]
            mth = [k for k in com if A["items"][k]["benchmark"] in MATH]
            fl = lambda ks: sum(A["items"][k]["correct"] != B["items"][k]["correct"] for k in ks)  # noqa: E731
            tx = lambda ks: sum(A["items"][k]["output_text"] == B["items"][k]["output_text"] for k in ks)  # noqa: E731
            rows.append([A["model"], A["sha"][:12], A["label"], B["label"], s["n"], f"{s['same']}/{s['n']}",
                         f"{fl(mcq)}/{len(mcq)} (text same {tx(mcq)})", f"{fl(mth)}/{len(mth)} (text same {tx(mth)})",
                         f"{s['b']}/{s['c']}", fmt_p(s["p"])])
    rows.sort(key=lambda r: (MODEL_ORDER.index(r[0]) if r[0] in MODEL_ORDER else 9, r[1], r[2], r[3]))
    out.append(md_table(["model", "sha256[:12]", "A", "B", "common", "text same", "MC flips / n", "maths flips / n",
                         "A-only / B-only right", "McNemar p"], rows))
    # F1 summary: every phone app run vs the Mac run of the same file
    summ = collections.OrderedDict()
    for r in rows:
        a_, b_ = r[2], r[3]
        if not a_.startswith("mac ") or not b_.startswith("app "):
            continue
        kind = ("iPhone app" if "-ios-" in b_ else "Android app") + " vs " + ("Mac Metal" if "Metal" in a_ else "Mac CPU")
        n_ = int(r[4])
        flips = sum(int(x) for x in r[8].split("/"))
        same = int(r[5].split("/")[0])
        d = summ.setdefault(kind, [0, 0, 0, 0, []])
        d[0] += 1
        d[1] += n_
        d[2] += flips
        d[3] += same
        d[4].append(f"{same}/{n_}")
    out.append("\n**Accuracy-identity spot checks (F1), summed over the table above** (each phone app run against the Mac run of the "
               "same GGUF, on their common items):\n")
    out.append(md_table(["comparison", "pairs", "items compared", "score flips", "texts identical", "text-identical per pair"],
                        [[k, v[0], v[1], v[2], f"{v[3]} ({pct(v[3], v[1])} %)", ", ".join(v[4])] for k, v in summ.items()]))
    out.append("\nPhone runs whose file has no Mac run (no pair possible): " + ", ".join(
        f"`{a['rid']}`" for a in sorted(apps, key=lambda a: a["rid"])
        if not any(g["sha"] == a["sha"] for g in groups.values() if g["platform"] == "mac")) + ".")
    return "\n".join(out), refs


# ------------------------------------------------------------------ (d) speed

EXTRA_COLS = [("-C", "cpu_mask"), ("--cpu-strict", "cpu_strict"), ("--poll", "poll"), ("-lm", "load_mode"), ("-fa", "fa"),
              ("-b ", "n_batch"), ("-ub", "n_ubatch")]


def parse_speed_md(path):
    """Blocks of (header comment, column names or None, rows as cell lists)."""
    blocks, cur = [], None
    for line in open(path, encoding="utf-8"):
        s = line.rstrip("\n")
        if s.startswith("# "):
            cur = dict(header=s[2:], cols=None, rows=[], other=[])
            blocks.append(cur)
        elif s.startswith("|") and cur is not None:
            cells = [c.strip() for c in s.strip().strip("|").split("|")]
            if set(s.replace("|", "").strip()) <= set("-: "):
                continue
            if cells[0] == "model":
                cur["cols"] = cells
            else:
                cur["rows"].append(cells)
        elif s.strip() and cur is not None:
            cur["other"].append(s.strip())
    return blocks


def size_mib(s):
    m = re.match(r"([\d.]+) (MiB|GiB)", s or "")
    if not m:
        return None
    return float(m.group(1)) * (1024 if m.group(2) == "GiB" else 1)


def push_index():
    """Model files pushed to the phone, from the sweep console logs: phone basename -> [(sweep date, local path, bytes)].

    A push line precedes the '# stage: ... (models ..., <date>)' header of the sweep that used it."""
    idx = collections.defaultdict(list)
    logs = sorted(glob.glob(R("results", "speed", "*.log"))) + [R("results", "logs", "android_ladder_speed.log"),
                                                                R("results", "logs", "overnight_android.log")]
    for p in logs:
        if not os.path.exists(p):
            continue
        pending = []
        for line in open(p, encoding="utf-8", errors="replace"):
            m = re.match(r"(models/\S+\.gguf): 1 file pushed.*\((\d+) bytes", line)
            if m:
                pending.append((m.group(1), int(m.group(2))))
                continue
            h = re.match(r"# [\w-]+: .*?\(models .*, (\w{3} \w{3}\s+\d+ [\d:]+ \S+ \d{4})\)", line)
            hh = re.match(r"# [\w-]+:", line)
            if h or hh:
                when = parse_date(h.group(1)) if h else None
                for lp, n in pending:
                    idx[os.path.basename(lp)].append((when, lp, n, rel(p)))
                pending = []
    return idx


def kept_sweeps():
    """Sweeps whose console log is kept: [dict(when, log, stage, line, models (basenames), pushed (basenames))], in log
    order. A header without '(models ..., <date>)' (the `b-lm-none` run) is kept with when=None and models=[].

    Same logs and parsing as push_index(); a sweep's pushes are the push lines just before its header."""
    out = []
    logs = sorted(glob.glob(R("results", "speed", "*.log"))) + [R("results", "logs", "android_ladder_speed.log"),
                                                                R("results", "logs", "overnight_android.log")]
    for p in logs:
        if not os.path.exists(p):
            continue
        pending = []
        for ln, line in enumerate(open(p, encoding="utf-8", errors="replace"), 1):
            m = re.match(r"(models/\S+\.gguf): 1 file pushed", line)
            if m:
                pending.append(os.path.basename(m.group(1)))
                continue
            h = re.match(r"# [\w-]+: .*?\(models (.*), (\w{3} \w{3}\s+\d+ [\d:]+ \S+ \d{4})\)", line)
            hh = re.match(r"# ([\w-]+):", line)
            if hh:
                out.append(dict(when=parse_date(h.group(2)) if h else None, log=rel(p), stage=hh.group(1), line=ln,
                                models=[os.path.basename(x) for x in h.group(1).split(",") if x] if h else [],
                                pushed=set(pending)))
                pending = []
    return out


def phone_dir_evidence(phone, when, first_use):
    """What the kept console logs say about a phone file name: is this sweep's log kept, was the name already on the
    phone at its first logged use, and the last kept sweep before `when` that re-used earlier files without pushing
    them again (the phone's model directory was intact then)."""
    ks = kept_sweeps()
    parts = []
    own = [k for k in ks if when and k["when"] == when]
    if own:
        parts.append(f"the kept console log of this sweep (`{own[0]['log']}`) has "
                     + ("a push of this name" if phone in own[0]["pushed"] else "no push of this name"))
    else:
        parts.append("no console log of this sweep is kept"
                     + (f" ({when.strftime('%Y-%m-%d %H:%M:%S')} +03:00)" if when else " (it has no date)")
                     + ", so the absence of a push line is not evidence either way")
    first = first_use.get(phone)
    fk = [k for k in ks if first and k["when"] == first and phone in k["models"]]
    if fk and phone not in fk[0]["pushed"]:
        parts.append(f"the name was already on the phone before its first logged use ({first.strftime('%Y-%m-%d %H:%M:%S')} "
                     f"+03:00): the kept log `{fk[0]['log']}` of that sweep has no push of it")
    if when and first and when > first:
        ev = []
        for k in sorted((k for k in ks if k["when"]), key=lambda k: k["when"]):
            if not (first < k["when"] < when):
                continue
            old = [mm for mm in k["models"] if mm not in k["pushed"] and first_use.get(mm) and first_use[mm] < k["when"]]
            if old:
                ev.append((k, old))
        if ev:
            last_log = ev[-1][0]["log"]
            ev = [(k, old) for k, old in ev if k["log"] == last_log]
            k_last = ev[-1][0]
            pushed = sorted({x for k, _ in ev for x in k["pushed"]})
            kept = sorted({x for _, old in ev for x in old})
            other = sorted({x for k in ks if k["log"] == last_log for x in k["pushed"]} - set(pushed))
            gap = (when - k_last["when"]).total_seconds()
            gap_txt = (f"{gap:.0f} s" if gap < 120 else f"{gap / 60:.0f} min" if gap < 7200 else f"{gap / 3600:.1f} h")
            parts.append(f"the last kept log before this sweep is `{last_log}`; in it, the sweeps that re-listed files of "
                         "earlier sweeps ("
                         + ", ".join(f"{k['stage']} at {k['when'].strftime('%Y-%m-%d %H:%M:%S')}" for k, _ in ev)
                         + " +03:00) pushed "
                         + (("only " + ", ".join(f"`{x}`" for x in pushed)) if pushed else "no model file")
                         + f" and did not push again the {len(kept)} earlier "
                         + ("file" if len(kept) == 1 else "files") + " they listed ("
                         + ", ".join(f"`{x}`" for x in kept) + "), so the phone's model directory was intact "
                         f"{gap_txt} before this sweep"
                         + (f" (the log's other sweeps pushed {len(other)} other model "
                            + ("file" if len(other) == 1 else "files")
                            + (": " + ", ".join(f"`{x}`" for x in other) if len(other) <= 3 else "") + ")" if other else ""))
    return "; ".join(parts)


def parse_date(s):
    s = re.sub(r"\s+", " ", s.strip())
    s = re.sub(r" ([+-]\d{2})( \d{4})$", r" \g<1>00\2", s)  # '+03' -> '+0300'
    try:
        return dt.datetime.strptime(s, "%a %b %d %H:%M:%S %z %Y")
    except ValueError:
        return None


def speed_blocks():
    """Every llama-bench block of results/speed/*.md with its parsed header."""
    out = []
    for path in sorted(glob.glob(R("results", "speed", "*.md"))):
        for blk in parse_speed_md(path):
            h = blk["header"]
            m = re.match(r"([\w-]+): (.*?)\s*(?:\(models (.*), (\w{3} \w{3}\s+\d+ [\d:]+ \S+ \d{4})\))?$", h)
            blk.update(path=path, stage=m.group(1) if m else "?", args=(m.group(2) if m else h).strip(),
                       models=[x for x in (m.group(3).split(",") if m and m.group(3) else []) if x],
                       when=parse_date(m.group(4)) if m and m.group(4) else None)
            out.append(blk)
    return out


def section_d(model_files):
    out = ["## (d) llama-bench speed on the OUKITEL C51 (`results/speed/*.md`, written by `scripts/android_sweep.sh`)\n",
           "Phone plugged in over USB, airplane mode, screen on (per the header comment of `scripts/android_sweep.sh`; "
           "the phone state is not logged per run); llama-bench build 5e03bdd, CPU backend, `-r $REPS` with the script "
           "default `REPS=3` (it can be overridden by an environment variable and the value is not written to the result "
           "files, so 3 repetitions is the default, not a logged fact); values `mean ± sd` tok/s. `pp128` = prompt processing of 128 tokens, `tg64` = generation of "
           "64 tokens. **Row → phone file.** llama-bench prints the model *type*, not the file; it runs the `-m a,b,c` list "
           "in order with all tests per model, so rows are mapped by position: row i belongs to model ⌊i / (rows ÷ models)⌋ "
           "of the header's model list. Two header-less files are mapped by their header text "
           "(`20261205-phi-q8.md`: Phi Q8_0) or by the script default (`20261128-a1-rest.md`: the only Llama file on the "
           "phone). Each row is then checked: *type* = the printed type matches the file's quant type; *size* = the printed "
           "tensor size is 6 MiB above to 36 MiB below the file size (the rest is GGUF metadata; ±6 MiB print rounding); "
           "the check prints *size ok (+N MiB)* with N = file size − printed size in MiB, so it passes when −6 ≤ N ≤ +36. "
           "Stock and imatrix files of one type differ by a few hundred bytes, so neither check separates them: for those the "
           "positional mapping is the only evidence. **Phone file → Mac file** is in (d2).\n",
           "### (d1) Every llama-bench row\n"]
    pushes = push_index()
    blocks = speed_blocks()
    first_use = {}
    for blk in blocks:
        for mname in blk["models"]:
            b = os.path.basename(mname)
            if blk["when"] and (b not in first_use or blk["when"] < first_use[b]):
                first_use[b] = blk["when"]
    rows, unmapped, mapping = [], 0, collections.OrderedDict()
    for blk in blocks:
        h, when = blk["header"], blk["when"]
        wtxt = when.strftime("%Y-%m-%d %H:%M") if when else "–"
        if not blk["rows"]:
            rows.append([f"`{os.path.basename(blk['path'])}`", blk["stage"], f"`{blk['args']}`", wtxt,
                         "(no rows: " + ("; ".join(blk["other"]) or "the run printed nothing") + ")"] + [""] * 7)
            continue
        cols = blk["cols"]
        if cols is None:  # header-less block (manual runs appended without the table header)
            extra = [name for flag, name in EXTRA_COLS if flag in blk["args"] + " "]
            n = len(blk["rows"][0])
            cols = ["model", "size", "params", "backend", "threads"] + extra[: max(0, n - 7)] + ["test", "t/s"]
            if len(cols) != n:
                cols = ["model", "size", "params", "backend"] + [f"col{i}" for i in range(4, n - 2)] + ["test", "t/s"]
        models = blk["models"]
        per = len(blk["rows"]) // len(models) if models and len(blk["rows"]) % len(models) == 0 else None
        if models and per is None:  # truncated block (e.g. the phone dropped off USB): rows follow the list order
            per = 2 * len([a for a in re.findall(r"-t ([\d,]+)", blk["args"])[0].split(",")]) if re.search(r"-t ([\d,]+)", blk["args"]) else None
        for i, cells in enumerate(blk["rows"]):
            r = dict(zip(cols, cells))
            if per:
                phone, how = os.path.basename(models[min(i // per, len(models) - 1)]), "position"
            elif "Phi Q8_0" in h:
                phone, how = "Phi-4-mini-instruct-Q8_0.gguf", "header text"
            elif not models and "llama 1B" in r.get("model", ""):
                phone, how = "Llama-3.2-1B-Instruct-Q4_K_M.gguf", "script default"
            else:
                phone, how = "UNMAPPED", "–"
                unmapped += 1
            mapping.setdefault((phone, when), []).append(os.path.basename(blk["path"]))
            qt = re.search(r"(IQ4_NL|Q4_K_M|Q3_K_M|Q2_K|Q4_0|Q8_0|F16)", phone)
            want = {"Q4_K_M": "Q4_K - Medium", "Q3_K_M": "Q3_K - Medium", "Q2_K": "Q2_K - Medium", "Q4_0": "Q4_0",
                    "Q8_0": "Q8_0", "IQ4_NL": "IQ4_NL", "F16": "F16"}.get(qt.group(1)) if qt else None
            if "-m-q40" in phone:
                want = "Q4_0"
            tchk = "–" if not want else ("ok" if want in r.get("model", "") else "**MISMATCH**")
            src = resolve_phone_file(phone, when, pushes, model_files, first_use)
            bs = size_mib(r.get("size"))
            sizes = sorted({c["bytes"] for c in src["cands"] if c["bytes"]})
            if bs is None or not sizes:
                schk = "no file size known"
            else:
                diffs = [b / 2**20 - bs for b in sizes]
                ok = [d for d in diffs if -6 <= d <= 36]
                schk = ("ok (+" + ", +".join(f"{d:.0f}" for d in ok) + " MiB)") if len(ok) == len(diffs) else \
                    f"**MISMATCH** ({', '.join(f'{d:+.0f}' for d in diffs)} MiB)"
            extra = " ".join(f"{k}={v}" for k, v in r.items() if k not in ("model", "size", "params", "backend", "test", "t/s"))
            rows.append([f"`{os.path.basename(blk['path'])}`", blk["stage"], f"`{blk['args']}`", wtxt, f"`{phone}` ({how})",
                         src["short"], r.get("model"), r.get("size"), extra, r.get("test"), r.get("t/s"),
                         f"type {tchk}; size {schk}"])
    out.append(md_table(["file", "stage", "llama-bench args", "sweep start (+03:00)", "phone model file (mapping)",
                         "Mac file (see d2)", "printed type", "printed size", "params", "test", "t/s", "checks"], rows))
    out.append(f"\nRows that could not be mapped to a file: {unmapped}. `20261127-230924-a1.md` holds only 3 rows (the phone "
               "dropped off USB during the sweep: `sweep-20261127.log` shows `adb: no devices`) and `20261127-231144-a1.md` "
               "holds none; the A1 sweep was repeated in `20261128-103318-a1.md`. No Mac or iPhone llama-bench result files "
               "exist (the Mac numbers in 01_PROJECT_STATUS 2026-11-24 were read off the console). `results/logs/"
               "android-bench-dotprod.log` holds the October dotprod check (pp128 / tg32, no model list, not tabulated here).")

    out.append("\n### (d2) Which Mac file was on the phone under each name\n")
    out.append("`android_sweep.sh` pushes a model only if no file of that *name* exists in `/data/local/tmp/fyp/models` "
               "(`adb shell \"[ -f ... ]\" || adb push`), and the push lines survive only in the kept console logs "
               "(`results/speed/*.log`, `results/logs/android_ladder_speed.log`). Rule used here: (1) the last logged push of "
               "that name before the sweep; else (2) the only Mac file of that name; else (3) if several Mac files share the "
               "name, the one that existed (file mtime) when the name was first used on the phone, because the script never "
               "overwrites; this is marked *probable*. Hashes from (g). Console logs are kept only for the sweeps started at "
               + ", ".join(f"{k['stage']} {k['when'].strftime('%Y-%m-%d %H:%M:%S')} (`{k['log']}`)"
                           for k in sorted((k for k in kept_sweeps() if k["when"]), key=lambda k: k["when"]))
               + " (+03:00)"
               + "".join(f", plus the undated `{k['stage']}` run at `{k['log']}` L{k['line']}"
                         for k in kept_sweeps() if not k["when"])
               + "; for every other sweep a missing push line is not evidence either way.\n")
    rows = []
    for (phone, when), files in mapping.items():
        src = resolve_phone_file(phone, when, pushes, model_files, first_use)
        rows.append([f"`{phone}`", when.strftime("%Y-%m-%d %H:%M") if when else "–", ", ".join(f"`{f}`" for f in dict.fromkeys(files)),
                     src["long"], src["short"]])
    out.append(md_table(["phone file name", "sweep start (+03:00)", "speed file(s)", "evidence", "Mac file → sha256[:12]"], rows))
    return "\n".join(out)


def resolve_phone_file(phone, when, pushes, model_files, first_use):
    cands = model_files.get(phone, [])
    src = None
    for w, lp, nbytes, logp in sorted(pushes.get(phone, []), key=lambda t: (t[0] is None, t[0] or 0)):
        if w is None or when is None or w <= when:
            src = (lp, nbytes, logp, w)
    if src:
        relp = src[0].replace("models/", "", 1)
        c = next((c for c in cands if c["path"] == relp), None)
        sha = c["sha"][:12] if c and c["sha"] else "?"
        return dict(cands=[dict(path=relp, bytes=src[1], sha=sha)],
                    short=f"`{relp}` → {sha}",
                    long=f"pushed from `{src[0]}` ({src[1]:,} B) in `{src[2]}`" + (f" before the {src[3].strftime('%Y-%m-%d %H:%M')} sweep" if src[3] else ""))
    shas = sorted({c["sha"] for c in cands if c["sha"]})
    if len(shas) <= 1 and cands:
        c = cands[0]
        links = "" if len(cands) == 1 else " (hard links: " + ", ".join(f"`{x['path']}`" for x in cands) + ")"
        return dict(cands=cands[:1], short=f"`{c['path']}` → {c['sha'][:12] or '?'}",
                    long=f"no push of this name in a kept log"
                    + ("" if any(when and k["when"] == when for k in kept_sweeps()) else " (no console log of this sweep is kept)")
                    + f"; only one Mac file has this name: `{c['path']}`{links}"
                    + (f", {c['bytes']:,} B" if c["bytes"] else ", deleted (size not recorded)"))
    if not cands:
        return dict(cands=[], short="?", long="no Mac file of this name known")
    first = first_use.get(phone)
    existed = [c for c in cands if c.get("mtime") is None or (first and c["mtime"] <= first.timestamp())]
    desc = "; ".join(f"`{c['path']}` {c['sha'][:12]} ({c['bytes']:,} B, mtime "
                     f"{dt.datetime.fromtimestamp(c['mtime'], dt.timezone.utc).strftime('%Y-%m-%d %H:%M')} UTC)" if c.get("mtime") else f"`{c['path']}` {c['sha'][:12]}"
                     for c in cands)
    if existed and len({c["sha"] for c in existed}) == 1:
        c = existed[0]
        return dict(cands=cands, short=f"**AMBIGUOUS**, probably `{c['path']}` → {c['sha'][:12]}",
                    long=f"no push of this name in any kept log; {len(cands)} Mac files share the name: {desc}. Logs: "
                    + phone_dir_evidence(phone, when, first_use) + f". At the name's first logged use on the phone "
                    f"({first.strftime('%Y-%m-%d %H:%M')} +03:00), and so whenever it was pushed before that, only "
                    f"`{c['path']}` existed on the Mac (file mtimes), and the script never overwrites a file of the same "
                    "name, so it is the probable file unless the phone directory was cleared later (not logged)")
    return dict(cands=cands, short="**AMBIGUOUS**", long=f"no push in a kept log; candidates: {desc}")


def claims_d():
    """Speed numbers quoted in 01_PROJECT_STATUS, looked up by exact md rows (mapping by position)."""
    want = [  # (file, row index within file, test, quoted value, where)
        ("20261205-152925-b.md", 0, "24.3", "Qwen 2B Q8_0 pp128"), ("20261205-152925-b.md", 1, "3.5", "Qwen 2B Q8_0 tg64"),
        ("20261205-152925-b.md", 2, "27.8", "Qwen 2B Q4_K_M pp128"), ("20261205-152925-b.md", 4, "26.6", "Qwen 2B imml pp128"),
        ("20261205-152925-b.md", 6, "14.5", "Qwen 2B Q3 pp128"), ("20261205-152925-b.md", 8, "13.0", "Qwen 2B Q2 pp128"),
        ("20261205-152925-b.md", 9, "5.9", "Qwen 2B Q2 tg64"),
        ("20261205-153642-b.md", 0, "13.6", "Phi Q4 pp128"), ("20261205-153642-b.md", 2, "13.7", "Phi imml pp128"),
        ("20261205-153642-b.md", 4, "7.4", "Phi Q3 pp128"), ("20261205-153642-b.md", 6, "5.4", "Phi Q2 pp128"),
        ("20261205-phi-q8.md", 0, "8.0", "Phi Q8_0 -lm none pp128"), ("20261205-phi-q8.md", 1, "0.7", "Phi Q8_0 -lm none tg64"),
        ("20261205-222015-b.md", 0, "34.8", "Llama Q8_0 pp128"), ("20261205-222015-b.md", 1, "5.8", "Llama Q8_0 tg64"),
        ("20261205-222015-b.md", 2, "50.4", "Llama Q4_K_M pp128"), ("20261205-222015-b.md", 3, "8.6", "Llama Q4_K_M tg64"),
        ("20261205-222015-b.md", 5, "9.0", "Llama imml tg64"), ("20261205-222015-b.md", 6, "22.0", "Llama Q3 pp128"),
        ("20261205-222015-b.md", 8, "18.8", "Llama Q2 pp128"), ("20261205-222015-b.md", 9, "10.3", "Llama Q2 tg64"),
        ("20261206-141210-b.md", 0, "19.7", "Gemma Q4 pp128"), ("20261206-141210-b.md", 2, "20.5", "Gemma imml pp128"),
        ("20261206-141210-b.md", 4, "10.4", "Gemma Q3 pp128"), ("20261206-141210-b.md", 6, "8.4", "Gemma Q2 pp128"),
        ("20261206-142305-b.md", 2, "10.6", "Qwen 4B imml pp128"), ("20261206-142305-b.md", 4, "5.6", "Qwen 4B Q3 pp128"),
        ("20261206-142305-b.md", 6, "5.1", "Qwen 4B Q2 pp128"),
        ("20261128-103318-a1.md", 6, "50.3", "Llama 8 threads pp128 (A1)"), ("20261128-103318-a1.md", 7, "9.2", "Llama 8 threads tg64 (A1)"),
        ("20261206-142305-b.md", 0, "8.2", "Qwen 4B Q4_K_M pp128, lower end of '8.2–10.6' (2026-12-05 entry)"),
        ("20261127-233057-b.md", 0, "10.6", "Qwen 4B Q4_K_M pp128, upper end of '8.2–10.6' (2026-12-05 entry; 10.59 is the imml row of 20261206-142305-b.md)"),
        ("20261127-233057-b.md", 4, "18.6", "Gemma Q4_K_M pp128 (2026-11-28 entry)"), ("20261127-233057-b.md", 0, "11.0", "Qwen 4B Q4_K_M pp128 (2026-11-28 entry)"),
    ]
    cache = {}
    for f, i, cv, what in want:
        if f not in cache:
            cache[f] = [r for b in parse_speed_md(R("results", "speed", f)) for r in b["rows"]]
        rs = cache[f]
        v = float(rs[i][-1].split("±")[0]) if i < len(rs) else None
        claim("d", "01_PROJECT_STATUS 2026-11-28 / 2026-12-05", f"{what} tok/s", cv, [(f"{f} row {i + 1}", v)])


# ------------------------------------------------------------------ (e) memory

def section_e():
    out = ["## (e) Memory and load-mode tests (OUKITEL C51, `scripts/android_memory.sh`)\n",
           "Sources: `results/speed/mem-20261202.txt` (all 11 lines) and `results/logs/android_memory.log` (the same 5 "
           "`--load-mode` / `--lazy-mode` lines, duplicated). Each line = llama-server on the phone, one load and one short "
           "request, then `/proc/<pid>/status`. VmHWM = process high-water mark of resident memory. MiB = kB / 1024 "
           "(`/proc` kB are KiB). Lines with no numbers are the three `--no-mmap` attempts: they printed nothing, and the "
           "cause was not recorded.\n"]
    src = R("results", "speed", "mem-20261202.txt")
    logp = R("results", "logs", "android_memory.log")
    loglines = {l.strip() for l in open(logp, encoding="utf-8")} if os.path.exists(logp) else set()
    rows, vals = [], {}
    for line in open(src, encoding="utf-8"):
        line = line.strip()
        m = re.match(r"(\S+\.gguf) (.*?):\s*(.*)$", line)
        if not m:
            continue
        v = dict((k, int(x)) for k, x in re.findall(r"(\w+):\s+(\d+) kB", m.group(3)))
        vals[(m.group(1), m.group(2))] = v
        base = vals.get((m.group(1), "default"), {}).get("VmHWM")
        red = f"{100 * (v['VmHWM'] / base - 1):+.1f} %" if v and base and m.group(2) != "default" else "–"
        g = lambda k: f"{v[k] / 1024:,.0f}" if k in v else "–"  # noqa: E731
        rows.append([f"`{m.group(1)}`", f"`{m.group(2)}`", g("VmHWM"), g("VmRSS"), g("RssAnon"), g("RssFile"), red,
                     "" if v else "no output", "both files" if line in loglines else "mem-20261202.txt only"])
    out.append(md_table(["model file (phone)", "load mode", "VmHWM MiB", "VmRSS MiB", "RssAnon MiB", "RssFile MiB",
                         "VmHWM vs default", "note", "present in"], rows))
    for f, mode, cv, what in (("Qwen3.5-2B-Q4_K_M-imml.gguf", "--load-mode none", "-30", "Qwen 2B"),
                              ("Qwen3.5-4B-Q4_K_M.gguf", "--load-mode none", "-38", "Qwen 4B"),
                              ("gemma-4-E2B-it-Q4_K_M.gguf", "--load-mode none --lazy-mode on", "-59", "Gemma (none + lazy)")):
        a, b = vals.get((f, "default"), {}), vals.get((f, mode), {})
        claim("e", "16_RESULTS_SNAPSHOT §3 / 01_PROJECT_STATUS 2026-12-02", f"{what} VmHWM change %", cv,
              [("VmHWM ratio − 1", 100 * (b["VmHWM"] / a["VmHWM"] - 1) if a and b else None)])
    for f, mode, cv in (("Qwen3.5-2B-Q4_K_M-imml.gguf", "default", "2.74"), ("Qwen3.5-2B-Q4_K_M-imml.gguf", "--load-mode none", "1.91"),
                        ("Qwen3.5-4B-Q4_K_M.gguf", "default", "5.78"), ("Qwen3.5-4B-Q4_K_M.gguf", "--load-mode none", "3.60"),
                        ("gemma-4-E2B-it-Q4_K_M.gguf", "default", "4.77"), ("gemma-4-E2B-it-Q4_K_M.gguf", "--load-mode none", "3.84"),
                        ("gemma-4-E2B-it-Q4_K_M.gguf", "--load-mode none --lazy-mode on", "1.96")):
        v = vals.get((f, mode), {}).get("VmHWM")
        claim("e", "16_RESULTS_SNAPSHOT §3", f"{f} {mode} peak GB", cv,
              [("VmHWM kB / 10^6 (doc convention)", v / 1e6 if v else None), ("GiB = kB / 2^20", v / 2**20 if v else None),
               ("GB = kB × 1024 / 10^9", v * 1024 / 1e9 if v else None)])
    return "\n".join(out)


# ------------------------------------------------------------------ (f) KLD

def section_f():
    path = R("results", "quant", "kld.csv")
    out = ["## (f) KL divergence vs the F16 master — Qwen3.5 2B recipes (`results/quant/kld.csv`, written by "
           "`scripts/quant/kld.sh eval`, which `scripts/quant/run_mac.sh` calls)\n",
           "Each row of kld.csv = one recipe (tag) × one evaluation text: `llama-perplexity --kl-divergence` of the quantized "
           "file against the F16 logits saved in `results/quant/base/eval_<text>.kld`. kld.sh parses each per-text log: "
           "*mean KLD* (and its error) from the `Mean    KLD:` line (mean over tokens); *same top %* from the `Same top p:` "
           "line (share of positions with the same top token); *PPL ratio* from the `Mean PPL(Q)/PPL(base)` line. The mean "
           "columns are unweighted means over the texts. When a (tag, text) appears more than once the last row is used "
           "(kld.sh appends a fresh set when a tag is evaluated again). Sizes are the GGUF file sizes in MiB, floored "
           "(kld.sh: `stat -f %z` bytes ÷ 1,048,576, integer division). "
           "The non-English eval texts were machine-translated by Qwen3.5 2B F16 itself (docs/QUANT_RECIPES.md).\n"]
    data = collections.OrderedDict()
    texts = []
    dups = 0
    for r in csv.DictReader(open(path, encoding="utf-8")):
        d = data.setdefault(r["tag"], {})
        if r["text"] in d:
            dups += 1
        d[r["text"]] = r
        if r["text"] not in texts:
            texts.append(r["text"])
    rows = []
    for tag, d in sorted(data.items(), key=lambda kv: (float(next(iter(kv[1].values()))["size_mib"]), kv[0])):
        k = [float(d[t]["mean_kld"]) for t in texts if t in d]
        st = [float(d[t]["same_top_pct"]) for t in texts if t in d]
        pr = [float(d[t]["ppl_ratio"]) for t in texts if t in d]
        rows.append([f"`{tag}`", next(iter(d.values()))["size_mib"],
                     *[f"{float(d[t]['mean_kld']):.4f}" if t in d else "–" for t in texts],
                     f"{sum(k) / len(k):.4f}", f"{sum(st) / len(st):.1f}", f"{sum(pr) / len(pr):.3f}", f"{len(d)}/{len(texts)}"])
    out.append(md_table(["tag", "size MiB", *[f"KLD {t}" for t in texts], "mean KLD", "mean same-top %", "mean PPL ratio",
                         "texts"], rows))
    out.append(f"\n{len(data)} tags × {len(texts)} texts; duplicate (tag, text) rows: {dups}.")
    for tag, cv in (("Q4_K_M-imkn", "0.020"), ("Q4_K_M-imml", "0.018")):
        d = data.get(tag, {})
        k = [float(d[t]["mean_kld"]) for t in texts if t in d]
        claim("f", "01_PROJECT_STATUS 2026-12-02", f"{tag} mean KLD", cv, [("mean over texts", sum(k) / len(k) if k else None)])
    return "\n".join(out)


# ------------------------------------------------------------------ (g) model files

def collect_model_files(do_hash):
    """Every GGUF known from the hash lists, MODELS.md and the disk, keyed by path relative to models/."""
    files = collections.OrderedDict()

    def add(relp, **kw):
        f = files.setdefault(relp, dict(path=relp, recorded={}, bytes=None, on_disk=False, inode=None, computed=None, sha=""))
        for k, v in kw.items():
            if k == "recorded":
                f["recorded"].update(v)
            elif v is not None:
                f[k] = v
        return f
    for line in open(R("models", "ladder", "SHA256SUMS"), encoding="utf-8"):
        if line.strip():
            s, n = line.split()
            add("ladder/" + os.path.basename(n), recorded={"ladder/SHA256SUMS": s})
    for line in open(R("models", "recipes", "SHA256SUMS.deleted-2026-12-07"), encoding="utf-8"):
        if line.strip():
            s, n = line.split()
            add("recipes/" + os.path.basename(n), recorded={"recipes/SHA256SUMS.deleted-2026-12-07": s})
    for line in open(R("models", "MODELS.md"), encoding="utf-8"):
        m = re.search(r"\| (\S+/[^|\s]+\.gguf) \| ([0-9a-f]{64}) \|", line)
        if m:
            add(m.group(1), recorded={"MODELS.md": m.group(2)})
        m2 = re.search(r"\| (\S+/[^|\s]+\.gguf) \| \(master", line)
        if m2:
            add(m2.group(1))
    meta = R("models", "spike", ".cache", "huggingface", "download", "Llama-3.2-1B-Instruct-Q4_K_M.gguf.metadata")
    if os.path.exists(meta):
        lines = open(meta).read().split()
        if len(lines) >= 2:
            add("spike/Llama-3.2-1B-Instruct-Q4_K_M.gguf", recorded={"spike HF-cache metadata (etag)": lines[1]})
    for p in sorted(glob.glob(R("models", "*", "*.gguf"))):
        st = os.stat(p)
        add(os.path.relpath(p, R("models")), on_disk=True, bytes=st.st_size, inode=st.st_ino, mtime=st.st_mtime)
    hcache = {}
    for f in files.values():
        if do_hash and f["on_disk"]:
            p = R("models", f["path"])
            if f["inode"] not in hcache:
                hcache[f["inode"]] = sha256_file(p)
            f["computed"] = hcache[f["inode"]]
    # hard links share recorded hashes
    by_inode = collections.defaultdict(list)
    for f in files.values():
        if f["inode"] is not None:
            by_inode[f["inode"]].append(f)
    for grp in by_inode.values():
        rec = {}
        for f in grp:
            rec.update(f["recorded"])
        for f in grp:
            for k, v in rec.items():
                if k not in f["recorded"]:
                    f["recorded"][k + " (hard link)"] = v
            f["links"] = [g["path"] for g in grp if g is not f]
    for f in files.values():
        vals = set(f["recorded"].values())
        f["sha"] = f["computed"] or (next(iter(vals)) if len(vals) == 1 else "")
        f["conflict"] = len(vals) > 1 or (f["computed"] and vals and f["computed"] not in vals)
    return files


def provenance(f, revs, recipes):
    path = f["path"]
    d, name = path.split("/", 1)
    stem = name[:-5]
    base = next((b for b in sorted(HF_REPO, key=len, reverse=True) if stem.startswith(b + "-")), None)
    tag = stem[len(base) + 1:] if base else stem
    if d == "spike":
        rev = open(R("models", "spike", ".cache", "huggingface", "download", name + ".metadata")).read().split()[0] \
            if os.path.exists(R("models", "spike", ".cache", "huggingface", "download", name + ".metadata")) else "?"
        return ("Llama-3.2-1B-Instruct", "Q4_K_M (bartowski)", f"bartowski/Llama-3.2-1B-Instruct-GGUF @ {rev[:12]} (pre-quantized; "
                "spike and parity artefact only, F7)", f"`hf download bartowski/Llama-3.2-1B-Instruct-GGUF {name} --revision {rev}`")
    if stem.startswith("imatrix-"):
        return ("Qwen3.5-2B", tag, f"Qwen3.5 2B imatrix on `data/quant/calib_{tag.split('-')[1]}.txt`, computed with "
                "`models/gguf/Qwen3.5-2B-F16.gguf` (`scripts/quant/run_mac.sh` imatrix stage for en/ml; "
                "`results/quant/logs/imatrix-know.log` shows F16 tensor sizes)", "kept on disk")
    if tag == "imatrix-ml":
        return (base, tag, f"`llama-imatrix` on `data/quant/calib_ml.txt`, 64 × 512-token chunks, computed with the "
                f"{IMSRC.get(base, 'F16')} file", "kept on disk")
    rev = revs.get(base, "?")
    lf = llama_first_convert() if base == "Llama-3.2-1B-Instruct" else None
    if tag == "F16":
        note = ""
        if lf:
            note = (f". **This recipe failed once:** the first download + conversion on 2026-12-04 "
                    f"(`results/logs/final_mac.log`: download + convert L{lf['start']}–L{lf['done']}; the failures follow "
                    f"at L{lf['fail_first']}–L{lf['fail_last']}) gave an F16 file that does not load "
                    f"(L{lf['tok_embd']}: `token_embd.weight` not found); it was redone on 2026-12-05 "
                    f"(`results/logs/final_mac3.log` L{lf['redo_start']}–L{lf['redo_done']}), and the file on disk is "
                    "the 12-05 one. After a rebuild, check that the F16 loads and that its sha256 equals the one "
                    "in this table, see (h2)")
        return (base, tag, f"{HF_REPO[base]} @ {rev[:12]} → `convert_hf_to_gguf.py --outtype f16` (llama.cpp 5e03bdd)",
                f"download {HF_REPO[base]} at revision `{rev}` (models/hf/{base}.revision), then "
                "`convert_hf_to_gguf.py --outtype f16`. Note: `scripts/make_model.sh` resolves the *current* HF revision, "
                "not the recorded one, so pin it by hand" + note)
    if d == "recipes":
        t = next((r for r in recipes if r[0] == tag), None)
        if t:
            im = t[2]
            return (base, tag, f"recipe `{tag}`: {t[1]}, imatrix {'none' if im == '-' else '`' + im + '`'}"
                    + (f", `{t[3]}`" if t[3] else "") + " from the F16 master",
                    f"`scripts/quant/recipe.sh {tag} {t[1]} {im}{(' ' + t[3]) if t[3] else ''}`")
        return (base, tag, "recipe not in RECIPES.tsv", "?")
    if d == "gguf" and tag in ("Q4_0", "Q3_K_M"):
        return (base, tag, "early stock file from the F16 master (2026-11-24 speed tuning), no imatrix",
                f"`vendor/llama.cpp/build-mac/bin/llama-quantize models/gguf/{base}-F16.gguf <out> {tag}`")
    if tag == "Q4_K_M":
        return (base, tag, "stock Q4_K_M from the F16 master (no imatrix), by `scripts/make_model.sh`"
                + ("; the ladder copy is a hard link" if f.get("links") else "")
                + (f"; made on 2026-12-05 (`results/logs/final_mac3.log` L{lf['redo_q4_line']}: sha "
                   f"`{lf['redo_q4_sha'][:12]}`), not the unused 2026-12-04 file (sha `{lf['q4_sha'][:12]}`, "
                   f"`results/logs/final_mac.log` L{lf['q4_line']}), see (h2)" if lf and lf["redo_q4_line"] and lf["q4_line"] else ""),
                f"`llama-quantize models/gguf/{base}-F16.gguf <out> Q4_K_M` (make_model.sh's quantize step)")
    if tag == "Q8_0":
        if base == "Qwen3.5-2B":
            return (base, tag, "stock Q8_0 from the F16 master", "`scripts/quant/final_mac.sh` line 21 "
                    "(`llama-quantize models/gguf/Qwen3.5-2B-F16.gguf models/ladder/Qwen3.5-2B-Q8_0.gguf Q8_0`)")
        return (base, tag, "stock Q8_0 from the F16 master", f"`scripts/quant/prep_ladder.sh {base} {IMSRC.get(base, 'F16')}`")
    if tag.endswith("-imml"):
        return (base, tag, f"{tag[:-5]} with `models/ladder/{base}-imatrix-ml.gguf` (imatrix from the {IMSRC.get(base, 'F16')} file)",
                f"`scripts/quant/prep_ladder.sh {base} {IMSRC.get(base, 'F16')}` (reuses the kept imatrix)")
    return (base or "?", tag, "?", "?")


def section_g(acc, apps, refs, files, do_hash):
    out = ["## (g) Model files: provenance, sha256, on disk or deleted, how to rebuild\n",
           "Sources: `models/MODELS.md`, `models/ladder/SHA256SUMS`, `models/recipes/SHA256SUMS.deleted-2026-12-07`, "
           "`models/recipes/RECIPES.tsv`, `models/hf/*.revision`, the HF-cache metadata of the bartowski spike file, the "
           "files on disk, and the `quant_file_sha256` of every result row / `job.sha256` of every app run. llama.cpp "
           "commit 5e03bdd for conversion and quantization. "
           + ("**sha256 recomputed on this run (`--hash`)** for every file on disk (hard links hashed once)." if do_hash else
              "**Not authoritative: this run did not re-hash the files on disk (no `--hash`).** The recorded hashes are "
              "shown; files with no recorded hash (the F16 masters) are marked *not verified this run* and their result "
              "files are attributed by file name only. Re-run with `--hash` for the authoritative table.") + "\n"]
    revs = {os.path.basename(p)[:-9]: open(p).read().strip() for p in sorted(glob.glob(R("models", "hf", "*.revision")))}
    recipes = [(l.rstrip("\n").split("\t") + ["", "", "", ""])[:4] for l in open(R("models", "recipes", "RECIPES.tsv"), encoding="utf-8") if l.strip()]
    used = collections.defaultdict(list)
    for r in acc:
        for s in r["shas"]:
            if s:
                used[s].append(f"acc:{r['stem']}")
    for a in apps:
        if a["sha"]:
            used[a["sha"]].append(f"app:{a['rid'][:15]}")
    for ref in refs:
        if ref["sha"]:
            used[ref["sha"]].append(f"ref:{os.path.basename(ref['path'])[4:-6]}")
    for p in sorted(glob.glob(R("results", "raw", "smoke-*.jsonl"))):
        rs, _ = read_jsonl(p)
        if rs and rs[0].get("quant_file_sha256"):
            used[rs[0]["quant_file_sha256"]].append(f"smoke:{os.path.basename(p)[6:-6]}")
    # Fast mode only: result files that name a file with no recorded hash, by file name (accuracy rows: the expected
    # name `<Model>-<variant without -cpu/-rep>.gguf`, as in g3; app runs: `job.file`).
    by_name = collections.defaultdict(list)
    for r in acc:
        if r["rows"]:
            vb = r["variant"].replace("-cpu", "").replace("-rep", "")
            by_name[f"{MODEL_FILE.get(r['model'], r['model'])}-{vb}.gguf"].append((f"acc:{r['stem']}", r["sha"]))
    for a in apps:
        if a["file"]:
            by_name[a["file"]].append((f"app:{a['rid'][:15]}", a["sha"]))
    unverified = {} if do_hash else {f["path"]: f for f in files.values() if f["on_disk"] and not f["recorded"]}
    rows = []
    for f in sorted(files.values(), key=lambda f: (f["path"].split("/")[0], f["path"])):
        base, tag, prov, rebuild = provenance(f, revs, recipes)
        rec = "; ".join(f"{k}: `{v[:16]}`" for k, v in sorted(f["recorded"].items())) or "none recorded"
        if do_hash and f["on_disk"]:
            vals = set(f["recorded"].values())
            ver = "= recorded" if vals and f["computed"] in vals else (f"`{f['computed'][:16]}` (no recorded hash)" if not vals else f"**≠ recorded** `{f['computed'][:16]}`")
        else:
            ver = "–" if not f["on_disk"] else "not hashed this run"
        status = "on disk" if f["on_disk"] else ("deleted, hash kept" if f["recorded"] else "deleted, NO hash")
        u = used.get(f["sha"], []) if f["sha"] else []
        if f["path"] in unverified:
            un = [k for k, _ in by_name.get(os.path.basename(f["path"]), [])]
            ucell = (f"not verified this run (no recorded hash; run --hash). By file name only: {len(un)}: "
                     + ", ".join(un[:6]) + (" …" if len(un) > 6 else "")) if un else "not verified this run (no recorded hash; run --hash)"
        else:
            ucell = f"{len(u)}: " + ", ".join(u[:6]) + (" …" if len(u) > 6 else "") if u else "0"
        rows.append([f"`{f['path']}`", base, tag, status, f"{f['bytes']:,}" if f["bytes"] else "–", rec + (" **CONFLICT**" if f["conflict"] else ""),
                     ver, ucell, prov, rebuild])
    out.append(md_table(["file (under models/)", "model", "variant", "status", "bytes", "recorded sha256[:16] (source)",
                         "sha256 recomputed", "result files with this sha256", "provenance", "rebuild"], rows))
    # result hashes vs file hashes
    known = collections.defaultdict(list)
    for f in files.values():
        for v in set(f["recorded"].values()) | ({f["computed"]} if f["computed"] else set()):
            known[v].append(f["path"])
    rows = []
    for s in sorted(used):
        paths = sorted(set(known.get(s, [])))
        if paths:
            mcell = ", ".join(f"`{p}`" for p in paths)
        else:
            cand = sorted({p for p in unverified for nm, lst in by_name.items() if os.path.basename(p) == nm
                           for k, sh in lst if sh == s})
            mcell = ("not verified this run (no recorded hash; run --hash). By file name: " + ", ".join(f"`{p}`" for p in cand)
                     if cand else "**NO FILE HASH MATCHES**")
        rows.append([f"`{s[:16]}`", mcell, len(used[s]), ", ".join(sorted(set(x.split(':')[0] for x in used[s])))])
    out.append("\n### (g2) Every sha256 recorded in a result file, matched to the model files\n")
    out.append(md_table(["result sha256[:16]", "model file(s) with this hash", "result files", "kinds"], rows))
    # expected-file check for accuracy runs
    rows = []
    for r in acc:
        if not r["rows"]:
            continue
        vbase = r["variant"].replace("-cpu", "").replace("-rep", "")
        name = f"{MODEL_FILE.get(r['model'], r['model'])}-{vbase}.gguf"
        cands = [p for p in files if p.endswith("/" + name)]
        ok = [p for p in cands if r["sha"] and r["sha"] in (set(files[p]["recorded"].values()) | ({files[p]["computed"]} if files[p]["computed"] else set()))]
        rows.append([f"`{r['stem']}`", f"`{name}`", ", ".join(f"`{c}`" for c in cands) or "–",
                     f"match (`{ok[0]}`)" if ok else ("not verified this run (no recorded hash; run --hash)" if cands and all(c in unverified for c in cands) else "**MISMATCH / unknown**")])
    for a in sorted(apps, key=lambda a: a["rid"]):
        cands = [p for p in files if a["file"] and p.endswith("/" + a["file"])]
        ok = [p for p in cands if a["sha"] in (set(files[p]["recorded"].values()) | ({files[p]["computed"]} if files[p]["computed"] else set()))]
        rows.append([f"app `{a['rid']}`", f"`{a['file']}`", ", ".join(f"`{c}`" for c in cands) or "–",
                     f"match (`{ok[0]}`)" if ok else ("not verified this run (no recorded hash; run --hash)" if cands and all(c in unverified for c in cands) else "**MISMATCH / unknown**")])
    out.append("\n### (g3) Does each run's sha256 equal the hash of the file it names?\n")
    out.append("Accuracy rows do not name their file; the expected name is `<Model>-<variant without -cpu/-rep>.gguf`. "
               "App metas name the file in `job.file`. The early (October) Android Llama runs used the bartowski spike file.\n")
    out.append(md_table(["run", "expected file name", "candidate files", "sha256 check"], rows))
    out.append("\nHF revisions (`models/hf/*.revision`): " + "; ".join(f"{k} @ `{v}`" for k, v in sorted(revs.items())) + ".")
    out.append("\nRebuilds should be byte-identical (same llama.cpp commit, same F16 master, the kept imatrix files) but this "
               "has not been tested: check any rebuilt file against the sha256 above before use. The deleted files were "
               "removed on 2026-12-07 for disk space (01_PROJECT_STATUS 2026-12-07).")
    return "\n".join(out)


# ------------------------------------------------------------------ (h) gaps and incidents

INCIDENTS = [  # (what, regex in FYP Guide/01_PROJECT_STATUS.md)
    ("Android pilot read 0 J: phone charging over USB from 2 %", r"Energy read 0 J"),
    ("Phone disconnected before the dotprod build was benchmarked", r"phone disconnected"),
    ("Play Store background updates slowed decoding → airplane mode, auto-updates off", r"Google Play background updates"),
    ("llama-server prompt cache grew memory 7–17 MB/item → `--cache-ram 0` added", r"host prompt cache grew"),
    ("Mac disk was the bottleneck (16 GB free)", r"Disk is now the bottleneck"),
    ("Qwen3.5 4B peak RSS 5.6 GB on the 8 GB phone", r"peak RSS \*\*5\.6 GB"),
    ("Smoke runs confounded by the unpinned prompt date (7/30 withdrawn)", r"confounded and must be re-measured"),
    ("Imatrix calibration texts contain GSM8K-train solutions (in-domain, not leakage)", r"GSM8K-train worked solutions"),
    ("Android charge counter read 1 µAh, its floor (method dropped, F6)", r"stuck at 1 µAh"),
    ("Q2_K-imkn stopped at 54/450 when all jobs were halted", r"stopped at 54/450"),
    ("All background jobs stopped on 2026-12-02 at the user's request", r"All background jobs stopped"),
    ("iOS battery % too coarse for short runs (80 → 80 %)", r"battery level read 80"),
    ("iOS app pauses when backgrounded; interrupted item re-run", r"pauses when backgrounded"),
    ("iPhone ladder interrupted: devices ran out of battery; app resumed", r"ran out of battery"),
    ("Mac Q8_0 of Gemma / Qwen 4B out of Metal memory → CPU anchors (`Q8_0-cpu`)", r"ran out of Metal memory"),
    ("USB pulls failed: stuck CoreDevice error, fixed by restarting the iPhone", r"CoreDevice"),
    ("App reinstalled once to free iPhone storage (after backing up 66 files)", r"reinstalled once"),
    ("Disk housekeeping: recipe and finished ladder GGUFs deleted, hashes kept", r"Disk housekeeping"),
    ("Qwen3.5 4B Q8_0 CPU anchor stopped at 116/210 maths (swap, ~0.1 tok/s)", r"stopped at 116/210"),
    ("Phi-4-mini Q8_0 on Android unstable at the memory limit (`-lm none`)", r"unstable at the memory limit"),
]
LOG_EVENTS = [
    ("connection aborted / RemoteDisconnected", r"RemoteDisconnected\("),
    ("adb: no devices (phone off USB)", r"adb: no devices"),
    ("runner failed", r"runner failed for"),
    ("model failed to load", r"failed to load model"),
    ("llama-server did not come up", r"did not come up"),
    ("HTTP read timeout", r"Read timed out"),
    ("download error / retry", r"Error while downloading|download attempt \d+ failed"),
    ("Metal out of memory", r"kIOGPUCommandBufferCallbackErrorOutOfMemory"),
    ("Metal fit failure", r"failed to fit params"),
    ("HTTP 500 from llama-server", r"500 Server Error"),
]


def section_h(acc, apps, M, files, sets):
    out = ["## (h) Gaps, incomplete runs and protocol incidents\n",
           "### (h1) Detected automatically from the result files\n"]
    fm = R("results", "logs", "final_mac.log")
    fm_lines = read_lines(fm) if os.path.exists(fm) else []
    g_start = next((i for i, l in enumerate(fm_lines) if re.search(r"gemma-4-e2b-it ladder", l)), None)
    g_end = next((i for i, l in enumerate(fm_lines) if g_start is not None and i > g_start and re.search(r"ladder gemma-4-E2B-it failed", l)), None)
    g_oom = [i + 1 for i in range(g_start or 0, (g_end or -1) + 1) if g_start is not None and g_end is not None
             and re.search(r"OutOfMemory|failed to eval", fm_lines[i])]
    gemma_oom = (f" For Gemma, `results/logs/final_mac.log` L{g_oom[0]}–L{g_oom[-1]}, followed by L{g_end + 1} "
                 f"(\"{fm_lines[g_end].strip()}\"), shows Metal "
                 "`compute_imatrix : failed to eval` and `kIOGPUCommandBufferCallbackErrorOutOfMemory` when the Q8_0 file was "
                 "used to compute the imatrix on 2026-12-04; its own accuracy-attempt console log is not kept (the tag's log "
                 "is rewritten with `>` by `scripts/quant/mac_accuracy.sh` lines 40/53, and Qwen3.5 4B ran the same tag later)."
                 ) if g_oom else ""
    rows = []
    for r in sorted(acc, key=lambda r: r["stem"]):
        n = len(r["items"])
        if not r["rows"]:
            why = ("0 rows: the Metal (`-ngl 99`) attempt of this Q8_0 file failed. The surviving console logs "
                   "`results/quant/logs/acc-server-Q8_0-mc.log` / `-math30.log` (overwritten by the last model that used the "
                   "tag, Qwen3.5 4B) show `failed to fit params to free device memory` and `kIOGPUCommandBufferCallbackError"
                   "OutOfMemory`; the runner got HTTP 500. Superseded by the `-cpu` file."
                   + (gemma_oom if "gemma" in r["stem"] else "")) if "Q8_0" in r["stem"] else "0 rows"
            rows.append([f"`{rel(r['path'])}`", why])
        elif n != len(r["expected"]):
            rows.append([f"`{rel(r['path'])}`", f"incomplete: {n}/{len(r['expected'])} items of {r['set_key']} "
                         f"(missing e.g. {', '.join(r['missing'][:3])})"])
        if len(r["engine_args"]) > 1:
            rows.append([f"`{rel(r['path'])}`", "engine args changed within the file: " +
                         "; ".join(f"{c} rows `{k}`" for k, c in r["engine_args"].items())
                         + ("; rows note: " + " | ".join(r["notes"]) if len(r["notes"]) > 1 else "")])
        if len(r["run_ids"]) > 1:
            rows.append([f"`{rel(r['path'])}`", f"resumed: {len(r['run_ids'])} runner invocations wrote into this file "
                         f"(run_ids {', '.join(x[:15] for x in r['run_ids'])}); longest gap between consecutive rows "
                         f"{fmt(r['max_gap_h'])} h; each item appears once ({r['dup']} duplicates)"])
        if r["dup"]:
            rows.append([f"`{rel(r['path'])}`", f"{r['dup']} duplicate item rows (first kept)"])
    for a in sorted(apps, key=lambda a: a["rid"]):
        m, x = a["meta"], M[a["rid"]]
        if m.get("status") != "done" or (a["expected"] and set(a["items"]) != a["expected"]):
            rows.append([f"`{a['rid']}`", f"app run status {m.get('status')}, {x['n']}/{len(a['expected'])} rows"])
        if x["segments"] > 1:
            rows.append([f"`{a['rid']}`", f"resumed ({x['segments']} segments): {x['seg_text']}. Accuracy rows are valid; "
                         "wall time, battery and thermal span the interruption"])
        if x["mode"] == "test" and (x.get("on_battery_share") or 0) > 0:
            rows.append([f"`{a['rid']}`", f"test-mode flag set, but the phone was on battery for {fmt(100 * x['on_battery_share'], 0)} % "
                         f"of samples ({x['power']}); battery {x['batt_first']} → {x['batt_last']} %"])
        if not a["scored"]:
            rows.append([f"`{a['rid']}`", "no scored copy in results/raw"])
        if not a["raw_eq_inbox"]:
            rows.append([f"`{a['rid']}`", "results/raw rows differ from the app_inbox upload"])
    out.append(md_table(["file / run", "issue (evidence)"], rows))

    out.append("\n### (h2) Gaps and incidents listed in 21_NEXT_SESSION_PROMPT.md §C.4, with the evidence in the files\n")
    q4 = next((r for r in acc if r["stem"] == "mac-qwen3.5-4b-Q8_0-cpu-math30"), None)
    q4_cov = []
    if q4:
        exp = [i for i in sorted(sets["MATH210"])]
        for lab, pred in (("GSM8K", lambda i: i.startswith("gsm8k-")),
                          *[(f"MGSM {lg}", (lambda ll: lambda i: i.startswith(f"mgsm-{ll}-"))(lg)) for lg in LANGS]):
            q4_cov.append((lab, sum(1 for i in q4["items"] if pred(i)), sum(1 for i in exp if pred(i))))
    imkn = next((r for r in acc if r["stem"] == "mac-qwen3.5-2b-Q2_K-imkn"), None)
    a2 = next((r for r in acc if r["stem"] == "android-qwen3.5-2b-Q2_K-imml-math30"), None)
    cpu_anchor = [r for r in acc if "Q8_0-cpu" in r["stem"]]
    mac_math = [(r["stem"], sum(capped(x) for x in r["items"].values()), len(r["items"])) for r in acc
                if r["platform"] == "mac" and r["set_key"] != "MC600" and r["items"]]
    capr = sorted(((100 * c / n), s) for s, c, n in mac_math)
    tot_c, tot_n = sum(c for _, c, _ in mac_math), sum(n for _, _, n in mac_math)
    ios = [a for a in apps if a["platform"] == "ios"]
    before = [a for a in ios if a["rid"] < "20261207"]
    deleted = [f for f in files.values() if not f["on_disk"] and f["recorded"]]
    tr = R("results", "quant", "translate.log")
    trn = sum(1 for l in open(tr, encoding="utf-8") if re.match(r"\[\d+/\d+\]", l)) if os.path.exists(tr) else 0
    trhead = open(tr, encoding="utf-8").readline().strip() if os.path.exists(tr) else ""
    trlines = [l.strip() for l in open(tr, encoding="utf-8")] if os.path.exists(tr) else []
    trcalib = sum(1 for l in trlines if re.match(r"\[\d+/\d+\] calib-", l))
    treval = sum(1 for l in trlines if re.match(r"\[\d+/\d+\] eval-", l))
    trlen = [l.split()[1] for l in trlines if re.match(r"\[\d+/\d+\] ", l) and l.endswith(" length")]
    adb_lines = sum(len(re.findall(r"adb: no devices", open(p, encoding="utf-8", errors="replace").read()))
                    for p in sorted(glob.glob(R("results", "speed", "*.log"))) + [R("results", "logs", "overnight_android.log")] if os.path.exists(p))
    resume = R("results", "logs", "android_q4_resume.log")
    resume_head = open(resume, encoding="utf-8").readline().strip() if os.path.exists(resume) else ""
    phi = next((a for a in apps if a["rid"].startswith("20261204-201443")), None)
    phi8 = next((a for a in apps if a["rid"].startswith("20261204-193530")), None)
    phi_note = ""
    phi_ref = R("results", "raw", "ref-ios-phi-4-mini-instruct-Q4_K_M.jsonl")
    if phi and os.path.exists(phi_ref):
        res = parity_mod.compare(parity_mod.load(phi["raw_path"]), parity_mod.load(phi_ref))
        order = [r["item_id"] for r in phi["rows"]]
        b2 = (M[phi["rid"]].get("seg_bounds") or [None, None])[1]
        after = [k for k in res["diverged"] if b2 is not None and k in order and order.index(k) >= b2]
        phi_note = (f"Against the iOS llama-server reference, {len(res['diverged'])} of {len(res['common'])} items differ "
                    f"({', '.join(res['diverged'])}), {len(after)} of them after the restart (segment 2, {len(order) - b2 if b2 is not None else '?'} items); "
                    "every other iOS run of a file with a reference is identical to it (c1). ")
    cc_runs = [(a["rid"][:15], M[a["rid"]]["cc_text"], a["rid"]) for a in sorted(apps, key=lambda a: a["rid"])
               if a["platform"] == "android" and M[a["rid"]]["mode"] == "unplugged"]
    q2energy = [a for a in apps if a["platform"] == "android" and a["model"] == "qwen3.5-2b" and a["variant"] == "Q2_K-imml"]
    q8phone = [a for a in sorted(apps, key=lambda a: a["rid"]) if a["platform"] == "ios" and a["variant"] == "Q8_0"
               and a["model"] in ("llama-3.2-1b-instruct", "qwen3.5-2b")]
    lf0 = llama_first_convert()
    old_q4_seen = bool(lf0) and (any(lf0["q4_sha"] in r["shas"] for r in acc) or any(a["sha"] == lf0["q4_sha"] for a in apps)
                                 or any(lf0["q4_sha"] in set(f["recorded"].values()) | {f.get("computed")} for f in files.values())
                                 or any(read_jsonl(p)[0][:1] and read_jsonl(p)[0][0].get("quant_file_sha256") == lf0["q4_sha"]
                                        for p in glob.glob(R("results", "raw", "ref-*.jsonl"))))
    gaps = [
        ["Qwen3.5 4B Q8_0 anchor maths incomplete",
         f"`{rel(q4['path'])}`: {len(q4['items'])}/210 unique items, {len(q4['run_ids'])} runner invocations; "
         f"{sum(c for k, c in q4['engine_args'].items() if '--no-repack' in k)} rows with `--no-repack` (row note: "
         f"\"{next((n for n in q4['notes'] if 'no-repack' in n), '')}\"). Coverage: "
         + ", ".join(f"{lab} {n}/{N}" for lab, n, N in q4_cov) + ". **The anchor has no Thai, Bengali or Swahili items**, "
         "so Qwen 4B anchor-vs-quant maths comparisons cover GSM8K, MGSM en, zh and part of ja only. "
         "`results/quant/logs/acc-runner-Q8_0-cpu-math30-r7.log` shows ~0.1 tok/s and ~1,700–3,600 s per item. MC 600/600 "
         "complete. The iPhone ran the same file (`20261207-164734-ios-qwen3.5-4b-Q8_0`, 30/30)." if q4 else "file missing"],
        ["Gemma 4 E2B and Qwen3.5 4B anchors on the Mac CPU, not Metal",
         "; ".join(f"`{r['stem']}`: {len(r['items'])} rows, engine args `{next(iter(r['engine_args']))}`" for r in cpu_anchor)
         + ". The Metal attempts are the four 0-row `*-Q8_0-mc/-math30` files (see h1). Anchor-vs-quant pairs for these two "
         "models therefore mix the CPU and Metal backends (part of their maths flips is the backend floor, c3)."],
        ["Phone anchors of the 1–2B models are Q8_0, not F16",
         "The Mac anchors of Llama 3.2 1B and Qwen3.5 2B are F16, but their iPhone ladder runs used Q8_0 as the top rung: "
         + "; ".join(f"`{a['rid']}` (sha {a['sha'][:12]}; Mac accuracy runs with this sha256: "
                     f"{sum(1 for r in acc if r['rows'] and r['sha'] == a['sha'])})" for a in q8phone)
         + ". No Mac run of these Q8_0 files exists, so the F1 phone-vs-Mac identity check is impossible for these two "
         "anchors, and phone speed/thermal figures for the anchor rung are for Q8_0, not for the F16 file whose accuracy "
         "is reported."],
        ["Llama 3.2 1B: first download + conversion (2026-12-04) unusable, redone 2026-12-05 (not in 21 §C.4 or "
         "01_PROJECT_STATUS)",
         (lambda lf: (
             f"`results/logs/final_mac.log`: download + convert L{lf['start']} (\"{lf['start_txt']}\") to L{lf['done']}; "
             f"the failures follow at L{lf['fail_first']}–L{lf['fail_last']}: the F16 converted from this download does not load (L{lf['tok_embd']}: `check_tensor_dims: tensor 'token_embd.weight' not found`; "
             f"L{lf['q8_zero']}: Q8_0 `size = 0.00 MiB`), so L{lf['ladder_failed']} \"ladder llama failed\" and "
             f"{len(lf['not_up'])} \"server for … did not come up\" lines follow (L{lf['not_up'][0]}–L{lf['not_up'][-1]}). "
             f"The stock Q4_K_M quantized from it has sha256 `{lf['q4_sha'][:12]}` (L{lf['q4_line']}); "
             + ("no accuracy row, app run or reference has this sha256, and no recorded or recomputed model-file hash "
                "equals it (g, g2). " if not old_q4_seen else "**this sha256 appears in a result or model hash: check (g2)**. ")
             + "The whole step was redone: `results/logs/final_mac3.log` "
             f"L{lf['redo_start']} (\"{lf['redo_txt']}\") to L{lf['redo_done']} (Q4_K_M sha `{lf['redo_q4_sha'][:12]}`, "
             f"L{lf['redo_q4_line']}). Every Llama 3.2 1B ladder result uses the 2026-12-05 files (F16 and ladder "
             "hashes in (g)); the October/parity Llama runs use the bartowski spike file. No number is affected, but "
             "the F16 rebuild recipe in (g) failed once.") if lf else "logs missing")(llama_first_convert())],
        ["Q2_K-imkn (optional control)", f"`{rel(imkn['path'])}`: {len(imkn['items'])}/450 maths items, no MC file." if imkn else "file missing"],
        ["Android Q2_K cross-device (optional)", f"`{rel(a2['path'])}`: {len(a2['items'])}/210 maths items, no MC file." if a2 else "file missing"],
        ["512-token output cap",
         f"Mac maths files: {tot_c}/{tot_n} answers capped overall ({pct(tot_c, tot_n)} %); per file "
         f"{fmt(capr[0][0])} % (`{capr[0][1]}`) to {fmt(capr[-1][0])} % (`{capr[-1][1]}`). Kept at 512 for consistency (F4); "
         "strict scoring (capped = wrong) is in (a2)/(a3)."],
        ["Imatrix calibration / eval texts translated by Qwen3.5 2B itself",
         f"`docs/QUANT_RECIPES.md` (\"The non-English texts were translated by the model's own F16 master\"); "
         f"`results/quant/translate.log` starts \"{trhead}\" and logs {trn} translations ({trcalib} `calib-*`, {treval} `eval-*`), "
         f"{len(trlen)} of which stopped at the 700-token limit (finish `length`): {', '.join(trlen)}; these were dropped from the "
         "texts (`scripts/quant/build_texts.py` keeps only `finish_reason == \"stop\"`). The KLD eval texts in (f) "
         "and the calibration text of every `-imml` file are therefore partly machine-translated by the 2B model."],
        ["USB dropouts",
         f"{adb_lines} `adb: no devices` lines in `results/speed/*.log` + `results/logs/overnight_android.log`; "
         "`overnight_android.log` ends with `RemoteDisconnected` then `adb: no devices`; the Android Q4_K_M-imml maths file "
         f"was finished by a second invocation (`android_q4_resume.log`: \"{resume_head}\"); 2 run_ids in "
         "`android-qwen3.5-2b-Q4_K_M-imml-math30.jsonl`."],
        ["Battery deaths and resumes",
         (f"`{phi['rid']}` (iOS Phi Q4_K_M): segment 1 idle baseline battery {(phi['meta']['segments'][0].get('idle_baseline') or {}).get('battery_pct_start')} → "
          f"{(phi['meta']['segments'][0].get('idle_baseline') or {}).get('battery_pct_end')} %, "
          f"resumed next morning at {(phi['meta']['segments'][1].get('idle_baseline') or {}).get('battery_pct_start')} % from item "
          f"`{phi['meta']['segments'][1].get('first_item_id')}`; t_ns went backwards {M[phi['rid']]['t_resets']}× (phone restarted). "
          if phi else "") +
         phi_note +
         (f"The run before it (`{phi8['rid']}`, Phi Q8_0) drained the battery {M[phi8['rid']]['batt_first']} → {M[phi8['rid']]['batt_last']} % "
          f"while the test-mode flag was on but the phone was {M[phi8['rid']]['power']}. " if phi8 else "") +
         "Other resumes: " + "; ".join(f"`{a['rid']}` ({M[a['rid']]['segments']} segments)" for a in sorted(apps, key=lambda a: a["rid"])
                                       if M[a["rid"]]["segments"] > 1 and a is not phi) + " (causes not recorded in the meta; the 810-item run's "
         "segment 2 records 2 backgrounded retries)."],
        ["Full disk: finished files deleted, hashes kept",
         f"{len(deleted)} GGUFs listed in a hash file are no longer on disk ({len([f for f in deleted if f['path'].startswith('recipes/')])} "
         f"recipes, {len([f for f in deleted if f['path'].startswith('ladder/')])} ladder); see (g). "
         "`models/recipes/SHA256SUMS.deleted-2026-12-07`."],
        ["iOS CoreDevice error, fixed by restarting the iPhone",
         "Only in 01_PROJECT_STATUS 2026-12-07; no result file records it (no file under results/ contains \"CoreDevice\")."],
        ["App reinstalls (21 §C.4 says two)",
         f"01_PROJECT_STATUS 2026-12-07 documents **one** reinstall, after a backup of 66 files; the iOS app runs before "
         f"2026-12-07 are {len(before)} runs × 3 files = {3 * len(before)} files, consistent with that backup. A second "
         "reinstall is not documented in any file found."],
        ["Energy method",
         "Current integral primary (F6), cross-checked with the battery gauge (b-energy). Charge counter per unplugged "
         "Android run: " + "; ".join(f"`{r}` (start {M[r2]['batt_first']} %): {t}" for r, t, r2 in cc_runs) + ". So the "
         "counter moves only when the run starts near full charge (≥ 98 %). Where it moves it decrements; in the Gemma run it "
         "reached a floor of 1 µAh and stayed there (times above), and it reads that floor in every sample of the runs that "
         "started lower. It behaves like a counter that runs down to a floor, not a frozen reading, but it cannot be used "
         "for most runs. iOS: no energy figure (battery % in 5 % steps, except the 1 % readings noted in (b), and thermal state)."],
        ["Qwen3.5 2B Q2_K-imml energy run on Android (planned in 17_FINAL_TEST_PLAN, 'Also Qwen 2B at Q2_K-imml')",
         "not run: no Android app run with this variant exists" if not q2energy else f"present: {q2energy[0]['rid']}"],
        ["October 7/30 cross-device pilot", "withdrawn: confounded by the unpinned prompt date; recomputed in (c2)."],
        ["Design frozen by the researcher", "F1–F9 in `FYP Guide/17_FINAL_TEST_PLAN.md` (2026-12-04); no supervisor meeting possible."],
        ["Mac parity runs for Qwen3.5 4B and Gemma", "never run (01_PROJECT_STATUS 2026-12-02); both models are verified app = "
         "llama-server on both phones (c1). `results/logs/mac_parity_new.log` is empty."],
        ["Android Q8_0 of the 4–5B models", "not run (memory); Phi Q8_0 speed only with `-lm none` (`20261205-phi-q8.md`, "
         "tg64 0.74 ± 0.57 tok/s, unstable)."],
        ["Mac and iPhone llama-bench", "no result files: speed on Apple devices comes from the app rows only."],
    ]
    out.append(md_table(["gap / incident", "evidence"], gaps))

    out.append("\n### (h3) Incidents recorded in `FYP Guide/01_PROJECT_STATUS.md` (line numbers)\n")
    status_lines = read_lines(os.path.join(GUIDE, "01_PROJECT_STATUS.md"))
    rows = []
    for what, rx in INCIDENTS:
        hits = [i + 1 for i, l in enumerate(status_lines) if re.search(rx, l)]
        rows.append([what, ", ".join(f"L{h}" for h in hits) if hits else "NOT FOUND"])
    out.append(md_table(["incident", "01_PROJECT_STATUS.md line(s)"], rows))

    out.append("\n### (h4) Error events in the console logs (`results/logs/*.log`, `results/speed/*.log`, `results/quant/logs/*.log`)\n")
    out.append("Note: `results/quant/logs/acc-runner-<tag>.log` and `acc-server-<tag>.log` are named by variant tag only, so "
               "each holds the console of the **last** model run with that tag; earlier models' logs were overwritten.\n")
    rows = []
    for p in sorted(glob.glob(R("results", "logs", "*.log")) + glob.glob(R("results", "speed", "*.log")) + glob.glob(R("results", "quant", "logs", "*.log"))):
        text = read_lines(p)
        for name, rx in LOG_EVENTS:
            hits = [i + 1 for i, l in enumerate(text) if re.search(rx, l)]
            if hits:
                rows.append([f"`{rel(p)}`", name, len(hits), ", ".join(f"L{h}" for h in hits[:6]) + (" …" if len(hits) > 6 else "")])
    out.append(md_table(["log", "event", "count", "lines"], rows))
    return "\n".join(out)


# ------------------------------------------------------------------ (i) claims

def section_i(apps, M):
    below = [(a["rid"], M[a["rid"]]["row_peak_max"], M[a["rid"]]["mem_mib"]) for a in sorted(apps, key=lambda a: a["rid"])
             if M[a["rid"]]["row_peak_max"] and M[a["rid"]]["mem_mib"] - M[a["rid"]]["row_peak_max"] >= 0.5]
    below_txt = ("; ".join(f"`{r}`: rows {fmt(rp, 0)} MiB, samples {fmt(sm, 0)} MiB" for r, rp, sm in below)
                 if below else "no run")
    out = ["## (i) Numbers quoted in the planning docs, recomputed\n",
           "Each row is a number from `01_PROJECT_STATUS.md`, `16_RESULTS_SNAPSHOT_2026-12-02.md` or "
           "`results/analysis/REPORT_2026-12-02.md`, recomputed here from the result files with every plausible definition. "
           "The recomputed value is shown to one digit more than quoted (two more where one more would end in 5 and hide "
           "the rounding direction). Verdicts: *matches (d)* = the value under definition d rounds to the quoted value; a "
           "value exactly half a unit away (such as 257.50 for a quoted 258) counts as rounding to it; counts must be "
           "equal exactly. The rows built by hand have a bare *matches* and their own test: McNemar p values match when the exact p "
           "rounds to the quoted figures; the \"7–12 %\" range matches when the recomputed range, rounded to whole "
           "percent, lies inside it; the flip and count pairs (\"7/30\", \"22/30\", \"6/30\", \"0/450\", \"49 vs 33\", "
           "\"21 vs 22\") must be equal exactly, and in the \"49 vs 33, p = 0.10\" row only the counts are tested (the p "
           "is shown). *≈ within the ±t tolerance allowed for the doc's approximate wording (d)* = used only where the doc "
           "itself says \"about\" or \"≈\" and a tolerance t wider than half a unit of the last quoted digit was set for "
           "that row: the value under d lies within ±t, but no definition rounds to the quoted value; *≈ within one unit "
           "of the last quoted digit (d)* = within one unit, but not equal after rounding (the doc truncated or rounded "
           "differently); **DIFFERS** = no definition lies within any of these; *cannot recompute* = no definition can be "
           "computed from the result files. A value that meets only the wider tolerance is never counted as *matches*.\n"]
    rows = [[s, w, what, c, rc, v] for s, w, what, c, rc, v in CLAIMS]
    out.append(md_table(["sec", "doc", "quantity", "quoted", "recomputed", "verdict"], rows))
    n = claim_counts()
    out.append(f"\n{n['all']} quoted numbers checked: {n['match']} match; {n['approx']} match only approximately "
               f"({n['approx_tol']} within a stated tolerance for approximate wording, {n['approx_unit']} within one unit "
               f"of the last quoted digit); {n['diff']} differ; {n['cannot']} cannot be recomputed from the result files.")
    out.append("\n**Conventions found in the docs** (not errors in the data, but to be fixed in the thesis):\n"
               "1. Memory quoted as \"GB\" is MiB / 1000 of the *largest per-item* `peak_rss_mb` (or VmHWM kB / 10^6), "
               "neither GB nor GiB; and the per-item maximum can be below the run's sampled maximum (from the first "
               f"baseline sample on, see b): {below_txt}. Report MiB with the definition.\n"
               "2. Durations: the energy runs are quoted as the sample span (includes baseline, cool-down, load); the other "
               "runs as meta wall time (`started_at` → `finished_at`).\n"
               "3. The October energy figure (4,899 J) is the sum of per-item values; the December figures are whole-run "
               "integrals (whole run ≈ 1–4 % more).\n"
               "4. Android thermal status 3 is *severe* (critical is 4); iOS thermal state 2 is *serious*, 3 *critical*.\n"
               "5. Thermal shares quoted in the docs (\"about 20 % of the run\", \"62 % of the samples\") are shares over the "
               "whole samples file, which includes the pre-run cool-down wait; that share is not comparable across runs. "
               "Quote the item-samples-only share and name the window (b).\n"
               "6. Decode rates: the doc rates checked above match the per-item *mean*; this ledger's *agg* (Σ output tokens ÷ Σ generation "
               "time) is a third quantity besides the output-token-weighted arithmetic mean of `decode_tps` (Σ "
               "output_tokens·decode_tps ÷ Σ output_tokens), and the three differ. Name the definition with every rate.")
    return "\n".join(out)


# ------------------------------------------------------------------ (j) inventory

def classify(relp, info):
    """(section, description) for a path relative to results/."""
    b = os.path.basename(relp)
    d = os.path.dirname(relp)
    if d == "quant/acc":
        return ("a", "EMPTY accuracy file (0 rows): failed Metal attempt, see (h1)" if info["lines"] == 0 else "accuracy run rows")
    if d == "raw":
        if b.startswith("ref-"):
            return ("c1", "llama-server reference on the phone (parity)")
        if b.startswith("smoke-"):
            return ("a4/c2", "October smoke pilot rows (CONFOUNDED, withdrawn)")
        return ("b", "scored app-run rows (`bench.ingest_app`)")
    if d == "app_inbox":
        if b.endswith(".meta.json"):
            return ("b", "app run meta (status, job, engine args, calibration, segments)")
        if b.endswith(".samples.jsonl"):
            return ("b", "app monitor samples (0.5 s)")
        return ("b", "unscored app rows as uploaded (scored copy in raw/)")
    if d == "speed":
        if b.startswith("mem-"):
            return ("e", "memory / load-mode test output")
        if b.endswith(".md"):
            return ("d", "llama-bench markdown output")
        return ("d", "console log of `scripts/android_sweep.sh`")
    if relp == "quant/kld.csv":
        return ("f", "KLD per recipe × text")
    if d == "quant/base":
        return ("f", f"F16 reference logits for KLD, text `{b[5:-4]}`")
    if d == "quant":
        return ("f/g", {"run_mac.log": "console of `scripts/quant/run_mac.sh` (imatrix, base logits, KLD stages)",
                        "run_mix.log": "console of the mixed-precision recipe stage (sizes + KLD rows)",
                        "server-f16.log": "llama-server log of the Qwen3.5 2B F16 master (translation server)",
                        "translate.log": "`scripts/quant/translate.py` progress: texts translated by Qwen3.5 2B F16"}.get(b, "quant log"))
    if d == "quant/logs":
        m = re.match(r"(.+)-eval_(\w+)\.log$", b)
        if b.startswith("acc-runner-"):
            return ("a", f"runner console, last Mac accuracy run with tag `{b[11:-4]}` (overwritten per model)")
        if b.startswith("acc-server-"):
            return ("a", f"llama-server console, last Mac accuracy run with tag `{b[11:-4]}` (overwritten per model)")
        if b.startswith("base-eval_"):
            return ("f", f"F16 base-logit run, text `{b[10:-4]}`")
        if m:
            return ("f", f"llama-perplexity KLD log, recipe `{m.group(1)}`, text `{m.group(2)}`")
        if b.startswith("quantize-"):
            return ("g", f"llama-quantize log, Qwen3.5 2B recipe `{b[9:-4]}`")
        if b.startswith("ladder-") and b.endswith("-imatrix.log"):
            return ("g", f"llama-imatrix log for `{b[7:-12]}` (prep_ladder.sh)")
        if b.startswith("ladder-"):
            return ("g", f"llama-quantize log, ladder file `{b[7:-4]}` (prep_ladder.sh)")
        if b.startswith("imatrix-"):
            return ("g", f"llama-imatrix log, Qwen3.5 2B `calib_{b[8:-4]}`")
        if b.startswith("mac_accuracy") or b.startswith("overnight_mac"):
            return ("a", "Mac accuracy queue console (file list / row counts / KLD rows)")
        return ("?", "quant log")
    if d == "logs":
        desc = {
            "android-bench-dotprod.log": "October dotprod llama-bench check (pp128 / tg32)",
            "android_ladder_speed.log": "console of the 2026-12-05 Android ladder speed sweeps (push lines)",
            "android_memory.log": "load-mode memory lines (same as mem-20261202.txt lines 7–11)",
            "android_q4_resume.log": "second invocation that finished the Android Q4_K_M-imml maths file",
            "final_mac.log": "final Mac queue console (Llama download retries, ladders, accuracy)",
            "final_mac2.log": "final Mac queue 2 console (empty)",
            "final_mac3.log": "final Mac queue 3 console (Llama download, ladders, imatrix sources)",
            "final_mac_q8cpu.log": "Q8_0-cpu anchor queue console",
            "ios_reference_parity.log": "iOS llama-server reference + parity console",
            "ios_xplat.log": "iOS cross-device script console (empty; the 810 run used the app)",
            "mac_parity_new.log": "Mac parity for Qwen 4B / Gemma (empty: never run)",
            "overnight_android.log": "overnight Android cross-device queue console (ends with a USB drop)",
            "receiver.log": "upload receiver console (contains a session token; not quoted)",
            "receive_ios_final.log": "upload receiver console, final iOS pulls (contains a session token; not quoted)",
            "two-models.log": "make_model.sh console: start of the Gemma 4 E2B download (4 lines)",
        }
        if b in desc:
            return ("h", desc[b])
        if b.startswith("final_mac_q8cpu_resume"):
            return ("h", "Q8_0-cpu anchor resume console")
        if b.startswith("ref-"):
            return ("c1", "console of the llama-server reference run")
        if b.startswith("convert-") or b.startswith("quantize-") or b.startswith("quant-") or b.startswith("make") or b.startswith("download-"):
            return ("g", "model download / conversion / quantization console")
        if "parity" in b:
            return ("c1", "parity check console")
        if b.startswith("smoke-"):
            return ("a4", "October smoke run console")
        return ("?", "log")
    if d == "analysis":
        return ("–", "2026-12-02 analysis report (superseded snapshot; numbers re-checked in (i) where quoted)")
    if d == "analysis/master_2026-12-08":
        return ("–", "**UNVERIFIED draft** from the stopped 2026-12-08 workflow")
    if d == "figures":
        return ("–", "2026-12-02 figure (`scripts/analysis/make_figures.py`), superseded")
    if d == "figures/final":
        return ("–", "**UNVERIFIED draft** figure from the stopped 2026-12-08 workflow")
    return ("?", "UNCLASSIFIED")


def inventory():
    inv = []
    for dp, dn, fn in os.walk(R("results")):
        dn.sort()
        for f in sorted(fn):
            p = os.path.join(dp, f)
            relp = os.path.relpath(p, R("results"))
            st = os.stat(p)
            lines = None
            if f.endswith((".jsonl", ".json", ".md", ".log", ".txt", ".csv")):
                no_eol = False
                with open(p, "rb") as fh:
                    lines = 0
                    last = b""
                    for last in fh:
                        lines += 1
                    no_eol = bool(last) and not last.endswith(b"\n")
            else:
                no_eol = False
            inv.append(dict(rel=relp, bytes=st.st_size, mtime=st.st_mtime, lines=lines, sha=sha256_file(p), no_eol=no_eol))
    inv.sort(key=lambda x: x["rel"])
    for x in inv:
        x["sec"], x["desc"] = classify(x["rel"], x)
        if x["bytes"] == 0 and "EMPTY" not in x["desc"]:
            x["desc"] += " — EMPTY file (0 bytes)"
    return inv


def section_j(inv):
    out = ["## (j) Inventory: every file under `fyp-bench/results/`\n",
           "One row per file (`find results -type f`), with its size, line count (text files), sha256[:12] (so a later "
           "change to any result file is visible), the ledger section that covers it and what it is. *Lines* = "
           "newline-separated lines, counting a final line that has no trailing newline; for such files this is "
           "`wc -l` + 1 (" + (", ".join(f"`{x['rel']}`" for x in inv if x.get("no_eol")) or "none") + ").\n"]
    rows = [[f"`{x['rel']}`", f"{x['bytes']:,}", "–" if x["lines"] is None else x["lines"], x["sha"][:12], x["sec"], x["desc"]]
            for x in inv]
    out.append(md_table(["path (under results/)", "bytes", "lines", "sha256[:12]", "section", "what it is"], rows))
    unc = [x["rel"] for x in inv if x["sec"] == "?"]
    out.append(f"\nFiles: {len(inv)}; unclassified: {len(unc)}" + (": " + ", ".join(unc) if unc else "."))
    return "\n".join(out)


# ------------------------------------------------------------------ main

def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--out", default=os.path.join(GUIDE, "18_EXPERIMENT_LEDGER.md"))
    p.add_argument("--hash", action="store_true", help="recompute sha256 of every GGUF on disk (reads ~75 GB)")
    a = p.parse_args(argv)
    out_real = os.path.realpath(a.out)
    for protected in (R("results"), R("models")):
        pr = os.path.realpath(protected)
        if out_real == pr or out_real.startswith(pr + os.sep):
            p.error(f"refusing to write --out under {protected} (read-only inputs): {a.out}")

    items, sets, setchecks = load_itemsets()
    acc = load_acc(sets)
    groups = acc_groups(acc)
    apps = load_app_runs(sets)
    inv = inventory()
    files = collect_model_files(a.hash)
    model_files = collections.defaultdict(list)  # phone basename -> Mac candidates
    for f in files.values():
        model_files[os.path.basename(f["path"])].append(dict(path=f["path"], sha=f["sha"], bytes=f["bytes"], mtime=f.get("mtime")))

    claims_a(groups, acc)
    sec_a = section_a(acc, groups, sets, setchecks) + "\n\n" + section_a4(sets)
    sec_b, M = section_b(apps)
    claims_b(apps, M)
    sec_c, refs = section_c(apps, acc, groups, M, sets)
    sec_d = section_d(model_files)
    claims_d()
    sec_e = section_e()
    sec_f = section_f()
    sec_g = section_g(acc, apps, refs, files, a.hash)
    sec_h = section_h(acc, apps, M, files, sets)
    sec_i = section_i(apps, M)
    sec_j = section_j(inv)

    derived = ("analysis/", "figures/")  # reports and figures made from the results, incl. the unverified 2026-12-08 drafts
    primary = [x for x in inv if not x["rel"].startswith(derived)]
    newest = max(primary, key=lambda x: x["mtime"])
    newest_t = dt.datetime.fromtimestamp(newest["mtime"], dt.timezone.utc).strftime("%Y-%m-%d %H:%M UTC")
    n_draft = sum(1 for x in inv if x["rel"].startswith(("analysis/master_2026-12-08/", "figures/final/")))
    bydir = collections.Counter("/".join(x["rel"].split("/")[:2]) if x["rel"].count("/") >= 2 else x["rel"].split("/")[0]
                                for x in inv)
    n_and = [x for x in apps if x["platform"] == "android"]
    n_ios = [x for x in apps if x["platform"] == "ios"]
    speed_rows = sum(len(b["rows"]) for p_ in glob.glob(R("results", "speed", "*.md")) for b in parse_speed_md(p_))
    kld_tags = len({r["tag"] for r in csv.DictReader(open(R("results", "quant", "kld.csv"), encoding="utf-8"))})
    head = [
        "# 18 — Experiment ledger (generated — do not edit by hand)\n",
        "Generated by `fyp-bench/scripts/analysis/build_ledger.py`" + (" `--hash`" if a.hash else "") +
        f". Input snapshot: {len(inv)} files under `fyp-bench/results/`; newest primary result file modified {newest_t} "
        f"(`{newest['rel']}`; the derived `analysis/` and `figures/` directories are excluded from this date). The inventory "
        f"(j) includes {n_draft} **unverified draft** files in `results/analysis/master_2026-12-08/` and "
        "`results/figures/final/` from the workflow stopped on 2026-12-08; W1 will replace them, so re-run this script "
        "with `--hash` after W1. The script only reads result and model files; every number below is computed from the "
        "file named in its table or row, except input constants that are marked as such (the 5,150 mAh battery "
        "capacity in b-energy). "
        + ("This file was generated with `--hash` and is the authoritative version." if a.hash else
           "**This file was generated WITHOUT `--hash`: it is a fast check, not the authoritative ledger** (section g "
           "cannot verify the files that have no recorded hash).") +
        " Re-run it after any change; only the `--hash` output is authoritative:\n",
        "```\ncd fyp-bench\n~/myenv/bin/python3 scripts/analysis/build_ledger.py --hash   # authoritative: re-hashes every GGUF on disk (minutes)\n"
        "~/myenv/bin/python3 scripts/analysis/build_ledger.py --out /tmp/ledger_fast.md   # fast check without re-hashing\n```\n",
        "**Sections.** (a) accuracy runs on the Mac and the Android cross-device files: completeness, provenance, accuracy "
        "per benchmark and MGSM language, cap rate; (a4) the withdrawn October pilot. (b) app runs on both phones: mode, "
        "power, durations, speed, memory, thermal, battery, energy. (c) app vs llama-server parity (`bench.parity`), repeats, "
        "the 810-item cross-device set, every same-file pair. (d) llama-bench speed rows mapped to files. (e) memory / "
        "load modes. (f) KLD. (g) model files: provenance, hashes, deleted or on disk, rebuild commands. (h) gaps and "
        "incidents with evidence. (i) numbers quoted in the planning docs, recomputed. (j) inventory of every result file.\n",
        "**Headline counts**\n",
        md_table(["what", "count"], [
            ["result files under results/ (all)", len(inv)],
            *[[f"… in `results/{k}/`" if "." not in k else f"… `results/{k}`", v] for k, v in sorted(bydir.items())],
            ["accuracy files (results/quant/acc)", f"{len(acc)}: {sum(1 for r in acc if r['rows'])} non-empty, "
             f"{sum(1 for r in acc if not r['rows'])} empty; {sum(1 for r in acc if acc_status(r).startswith('complete'))} complete, "
             f"{sum(1 for r in acc if acc_status(r).startswith('INCOMPLETE'))} incomplete"],
            ["accuracy runs after merging -mc + maths files (a3)", len(groups)],
            ["scored accuracy rows (unique items, all files)", f"{sum(len(r['items']) for r in acc):,}"],
            ["app runs (meta files)", f"{len(apps)}: Android {len(n_and)} ({sum(1 for x in n_and if M[x['rid']]['mode'] == 'test')} test, "
             f"{sum(1 for x in n_and if M[x['rid']]['mode'] == 'unplugged')} unplugged), iOS {len(n_ios)} "
             f"({sum(1 for x in n_ios if M[x['rid']]['mode'] == 'test')} test, {sum(1 for x in n_ios if M[x['rid']]['mode'] == 'unplugged')} unplugged)"],
            ["app-run scored rows", f"{sum(len(x['items']) for x in apps):,}"],
            ["llama-server references (raw/ref-*)", len(refs)],
            ["October smoke files (raw/smoke-*, withdrawn)", len(glob.glob(R("results", "raw", "smoke-*.jsonl")))],
            ["llama-bench files / rows", f"{len(glob.glob(R('results', 'speed', '*.md')))} / {speed_rows}"],
            ["memory test lines (mem-20261202.txt)", sum(1 for l in open(R("results", "speed", "mem-20261202.txt")) if ".gguf" in l)],
            ["KLD tags × texts", f"{kld_tags} × 7"],
            ["model files known (g): on disk / deleted with hash / deleted without hash",
             f"{sum(1 for f in files.values() if f['on_disk'])} / {sum(1 for f in files.values() if not f['on_disk'] and f['recorded'])} / "
             f"{sum(1 for f in files.values() if not f['on_disk'] and not f['recorded'])}"],
            ["quoted numbers checked in (i): match / ≈ approximate / differ / cannot recompute",
             (lambda n: f"{n['all']}: {n['match']} / {n['approx']} / {n['diff']} / {n['cannot']}")(claim_counts())],
        ]),
        "",
    ]
    parts = [*head, sec_a, sec_b, sec_c, sec_d, sec_e, sec_f, sec_g, sec_h, sec_i, sec_j]
    text = "\n\n".join(p_.strip("\n") for p_ in parts) + "\n"
    with open(a.out, "w", encoding="utf-8") as f:
        f.write(text)
    print(f"wrote {a.out} ({len(text):,} chars; {len(CLAIMS)} claims: " + ", ".join(f"{k} {v}" for k, v in claim_counts().items() if k != "all") + ")")


if __name__ == "__main__":
    main()
