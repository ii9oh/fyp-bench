#!/usr/bin/env python3
"""Helpers for the RQ1 section (scripts/analysis/final/rq1.py). Read-only over results/ and models/ (headers/sizes).

Everything app-related reuses the verified W0 ledger functions (build_ledger.py) through common.py:
- app runs and their metrics: common.discover_apps() -> build_ledger.load_app_runs + app_metrics
  (energy = trapezoid current integral; thermal windows; peak-memory window from the first 'baseline' sample;
  decode tok/s 'dec_mean' and 'dec_agg');
- llama-bench rows: build_ledger.speed_blocks() (positional row -> file mapping, as in ledger d1) and
  build_ledger.resolve_phone_file() (phone file -> Mac file, as in ledger d2; flags AMBIGUOUS names).
"""
import collections
import functools
import os
import re
import statistics
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import common as C  # noqa: E402

BL = C.BL
MC_BENCH = {"mmlu", "arc_challenge", "hellaswag"}
LADDER_TAGS = ["F16", "Q8_0", "Q4_K_M", "Q4_K_M-imml", "Q3_K_M-imml", "Q2_K-imml"]


def item_type(item_id):
    return "MC" if C.items()[item_id]["benchmark"] in MC_BENCH else "maths"


# ------------------------------------------------------------------ app runs

def ios_ladder_runs():
    """(model, variant) -> app run for the 25 iPhone ladder runs (meta plan id starts with 'ios-ladder')."""
    out = collections.OrderedDict()
    for a in C.discover_apps():
        plan = a["meta"].get("plan_id") or a["meta"].get("plan") or ""
        if a["platform"] == "ios" and plan.startswith("ios-ladder"):
            k = (a["model"], a["variant"])
            if k in out:
                raise ValueError(f"two iOS ladder runs for {k}")
            out[k] = a
    return out


def plan_of(a):
    return a["meta"].get("plan_id") or a["meta"].get("plan") or ""


def per_type_seconds(a):
    """Mean and median of the rows' wall_s per item type (MC / maths), over the run's unique complete items."""
    out = {}
    for t in ("MC", "maths"):
        w = [r["wall_s"] for k, r in a["items"].items() if item_type(k) == t and r.get("wall_s") is not None]
        out[t] = dict(n=len(w), mean=statistics.mean(w) if w else None, median=statistics.median(w) if w else None)
    return out


def output_tokens(a):
    return sum(r.get("output_tokens") or 0 for r in a["items"].values())


def per_type_energy(a):
    """Σ of the rows' energy_j_current_integral (per-item window, computed on the phone) per item type."""
    out = {}
    for t in ("MC", "maths"):
        e = [r.get("energy_j_current_integral") for k, r in a["items"].items() if item_type(k) == t]
        out[t] = dict(n=len(e), sum=sum(x or 0 for x in e), mean=(sum(x or 0 for x in e) / len(e)) if e else None)
    return out


def decode_drift(a, min_tokens=32):
    """(first, last) row in execution order with >= min_tokens output tokens: (item_id, tokens, decode_tps)."""
    rows = [r for r in a["rows"] if (r.get("output_tokens") or 0) >= min_tokens and r.get("decode_tps")]
    if not rows:
        return None
    f, l = rows[0], rows[-1]
    return dict(first=(f["item_id"], f["output_tokens"], f["decode_tps"], f.get("prompt_tokens")),
                last=(l["item_id"], l["output_tokens"], l["decode_tps"], l.get("prompt_tokens")),
                drop=1 - l["decode_tps"] / f["decode_tps"])


def item_thermal(a):
    """item_id -> max thermal state over the samples tagged with that item (iOS thermal_state / Android
    thermal_status)."""
    key = "thermal_state" if a["platform"] == "ios" else "thermal_status"
    out = {}
    for s in a["samples"]:
        t = s.get("tag")
        if t in a["items"] and s.get(key) is not None:
            out[t] = max(out.get(t, -1), s[key])
    return out


def mac_twin(a):
    """The Mac accuracy run(s) of the same GGUF (sha256): [(Run)], Metal first, then CPU."""
    c = [r for r in C.runs().values() if r.platform == "mac" and r.sha and r.sha == a["sha"]]
    return sorted(c, key=lambda r: (r.backend != "metal", r.variant))


def identity(a, run):
    """Phone run vs a Mac run of the same file, on the common items: score flips and identical output texts."""
    ids = sorted(set(a["items"]) & set(run.rows))
    flips = sum(int(a["items"][i]["correct"]) != int(run.rows[i]["correct"]) for i in ids)
    same = sum(a["items"][i].get("output_text") == run.rows[i].get("output_text") for i in ids)
    return dict(n=len(ids), flips=flips, same_text=same, backend=run.backend, run=run)


def app_rescore():
    """Re-score every app row with the frozen scorer: (rows checked, mismatching (run, item) pairs)."""
    n, bad = 0, []
    for a in C.discover_apps():
        k, b = C.rescore_check(a["items"])
        n += k
        bad += [(a["rid"], i) for i in b]
    return n, bad


# ------------------------------------------------------------------ llama-bench (Android, OUKITEL C51)

def _tps(cell):
    m = re.match(r"([\d.]+) ± ([\d.]+)", cell or "")
    return (float(m.group(1)), float(m.group(2))) if m else (None, None)


@functools.lru_cache(maxsize=None)
def _resolver():
    pushes = BL.push_index()
    files = BL.collect_model_files(False)  # no hashing: recorded hashes only (mapping evidence as in ledger d2)
    model_files = collections.defaultdict(list)
    for f in files.values():
        model_files[os.path.basename(f["path"])].append(f)
    blocks = BL.speed_blocks()
    first_use = {}
    for blk in blocks:
        for mname in blk["models"]:
            b = os.path.basename(mname)
            if blk["when"] and (b not in first_use or blk["when"] < first_use[b]):
                first_use[b] = blk["when"]
    return pushes, model_files, first_use, blocks


def bench_rows():
    """Every pp128/tg64 llama-bench row of a 'b' sweep (`-p 128 -n 64 -t 8`) plus the header-less Phi Q8_0 `-lm none`
    run, mapped to its phone file by position (ledger d1 rule) and resolved to a Mac file (ledger d2 rule).
    Returns a list of dicts: file (speed .md), when, phone, test, tps, sd, size_mib, mac (ledger short text),
    ambiguous (bool), args."""
    pushes, model_files, first_use, blocks = _resolver()
    out = []
    for blk in blocks:
        if not blk["rows"]:
            continue
        is_b = blk["stage"] == "b" and blk["args"].strip() == "-p 128 -n 64 -t 8"
        is_phi_q8 = "Phi Q8_0" in blk["header"]
        if not (is_b or is_phi_q8):
            continue
        models = blk["models"]
        per = len(blk["rows"]) // len(models) if models and len(blk["rows"]) % len(models) == 0 else None
        for i, cells in enumerate(blk["rows"]):
            if is_b:
                if not per:
                    raise ValueError(f"cannot map rows of {blk['path']}")
                phone = os.path.basename(models[i // per])
            else:
                phone = "Phi-4-mini-instruct-Q8_0.gguf"
            test, tps = cells[-2], cells[-1]
            mean, sd = _tps(tps)
            src = BL.resolve_phone_file(phone, blk["when"], pushes, model_files, first_use)
            out.append(dict(file=C.rel(blk["path"]), when=blk["when"], phone=phone, test=test, tps=mean, sd=sd,
                            size_mib=BL.size_mib(cells[1]), printed_type=cells[0], args=blk["args"],
                            mac=src["short"], ambiguous="AMBIGUOUS" in src["short"],
                            lm_none=is_phi_q8))
    return out


def phone_tag(phone):
    """(model id, tag) for a phone file name, or (None, None)."""
    base = phone[:-5] if phone.endswith(".gguf") else phone
    for m, f in C.MODEL_FILE.items():
        if base.startswith(f + "-"):
            return m, base[len(f) + 1:]
    return None, None


def ladder_bench():
    """(model, tag) -> dict(pp=row, tg=row) from the LATEST 'b' sweep that ran that ladder file
    (tags Q8_0, Q4_K_M, Q4_K_M-imml, Q3_K_M-imml, Q2_K-imml), plus 'repeats' = all b-sweep rows of that file."""
    rows = bench_rows()
    out = collections.OrderedDict()
    for m in C.MODELS:
        for tag in LADDER_TAGS:
            rs = [r for r in rows if phone_tag(r["phone"]) == (m, tag) and not r["lm_none"]]
            if not rs:
                continue
            last = max(r["when"] for r in rs)
            sel = [r for r in rs if r["when"] == last]
            pp = [r for r in sel if r["test"] == "pp128"]
            tg = [r for r in sel if r["test"] == "tg64"]
            if len(pp) != 1 or len(tg) != 1:
                raise ValueError(f"expected one pp128 and one tg64 row for {m} {tag} at {last}")
            out[(m, tag)] = dict(pp=pp[0], tg=tg[0], repeats=sorted(rs, key=lambda r: (r["when"], r["test"])))
    return out


def phi_q8_lm_none():
    return [r for r in bench_rows() if r["lm_none"]]
