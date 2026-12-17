#!/usr/bin/env python3
"""RQ3: what degrades first, and cross-device consistency.

Writes results/analysis/master_final/rq3_degrades_first.md, rq3_*.csv / rq3_summary.json, the bench.flips reports in
results/analysis/master_final/flips/, and figures fig_rq3_* in results/figures/final/.
Read-only over results/. Deterministic (fixed bootstrap seed common.SEED). Never runs a model or a device tool;
the only subprocess is `python -m bench.flips report` (an analysis script over the result files).
Run from fyp-bench/:  ~/myenv/bin/python3 scripts/analysis/final/rq3.py
"""
import collections
import json
import os
import subprocess
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import common as C  # noqa: E402
import rq3_helpers as H  # noqa: E402
from bench import flips as BF  # noqa: E402  frozen analysis toolkit (cross-check only)
from bench import parity as BP  # noqa: E402  frozen parity tool

OUT = C.OUT_DIR
MD = os.path.join(OUT, "rq3_degrades_first.md")
FLIPS_DIR = os.path.join(OUT, "flips")
SUBSET = "COMMON810"
CAPS = C.HOLM_STRATA  # cap:knowledge, cap:commonsense, cap:maths, cap:multilingual
CAP_NAME = {s: s.split(":")[1] for s in CAPS}
SHORT = {"Q4_K_M": "Q4_K_M (stock)", "Q4_K_M-imml": "Q4_K_M-imml", "Q3_K_M-imml": "Q3_K_M-imml",
         "Q2_K-imml": "Q2_K-imml", None: "none"}
RUNG_SHORT = {"Q4_K_M-imml": "Q4_K_M-imml", "Q3_K_M-imml": "Q3_K_M-imml", "Q2_K-imml": "Q2_K-imml", None: "none"}
IPHONE_810 = "20261203-174731"
SUMMARY = {}


def pts(x, d=1):
    return "–" if x is None or (isinstance(x, float) and np.isnan(x)) else f"{100 * x:+.{d}f}"


def pc(k, n, d=1):
    return "–" if not n else f"{100 * (k / n):.{d}f}"  # same rounding as common.pct


def ci_txt(lo, hi, d=1):
    return f"[{100 * lo:.{d}f}, {100 * hi:.{d}f}]"


def fp(p):
    return C.fmt_p(p)


def rate_cell(k, n):
    lo, hi = C.wilson(k, n)
    return "–" if not n else f"{k}/{n} = {100 * (k / n):.1f} {ci_txt(lo, hi)}"  # same rounding as common.pct


# ============================================================ data checks

def data_checks():
    """Re-score every row used in this section with bench.score and check item metadata."""
    used = []
    for m in C.MODELS:
        used += [r for _, r in C.ladder_runs(m)]
    used += [C.get_run("qwen3.5-2b", "F16-rep"), C.get_run("qwen3.5-2b", "Q4_K_M-imml-cpu"),
             C.get_run("qwen3.5-2b", "Q4_K_M-imml", "android")]
    n_rows = n_bad = n_meta = 0
    for r in used:
        n, bad = C.rescore_check(r.rows)
        n_rows += n
        n_bad += len(bad)
        n_meta += len(C.metadata_check(r.rows))
    apps = C.discover_apps()
    for a in apps:
        n, bad = C.rescore_check(a["items"])
        n_rows += n
        n_bad += len(bad)
        n_meta += len(C.metadata_check(a["items"]))
    for p, _, _ in C.discover_refs():
        rr = H.ref_run(p)
        n, bad = C.rescore_check(rr.rows)
        n_rows += n
        n_bad += len(bad)
        n_meta += len(C.metadata_check(rr.rows))
    incomplete = [r.label for r in used if not r.complete]
    return dict(acc_runs=len(used), app_runs=len(apps), refs=len(C.discover_refs()), rows=n_rows, rescore_bad=n_bad,
                meta_bad=n_meta, incomplete=incomplete)


# ============================================================ part 2 first (the floor is needed by part 1)

def device_runs():
    apps = {a["rid"][:15]: a for a in C.discover_apps()}
    iph = H.app_run(apps[IPHONE_810])
    iph.label = "iPhone Metal (app)"
    mm = H.acc_run(C.get_run("qwen3.5-2b", "Q4_K_M-imml"))
    mm.label = "Mac Metal"
    mc = H.acc_run(C.get_run("qwen3.5-2b", "Q4_K_M-imml-cpu"))
    mc.label = "Mac CPU"
    an = H.acc_run(C.get_run("qwen3.5-2b", "Q4_K_M-imml", "android"))
    an.label = "Android CPU"
    return dict(iph=iph, mm=mm, mc=mc, an=an)


def part2_xdevice(D):
    pairs = [("iph", "mm"), ("mm", "mc"), ("mm", "an"), ("mc", "an"), ("iph", "an"), ("iph", "mc")]
    out = []
    for a, b in pairs:
        for s in H.DEVICE_STRATA:
            st = H.same_file_pair(D[a], D[b], subset=SUBSET, stratum=s)
            if st["n"] == 0:
                continue
            st.update(A=D[a].label, B=D[b].label, a=a, b=b, stratum=s, subset=SUBSET,
                      source=D[a].files + D[b].files)
            out.append(st)
    # Mac Metal vs Mac CPU on all 450 maths items (the full maths set both completed)
    full = []
    for s in ["overall", "cap:maths", "cap:multilingual", "bench:gsm8k"] + [f"lang:{l}" for l in C.LANGS]:
        st = H.same_file_pair(D["mm"], D["mc"], subset="ALL1050", stratum=s)
        st.update(A="Mac Metal", B="Mac CPU", a="mm", b="mc", stratum=s, subset="ALL1050 (450 maths)",
                  source=D["mm"].files + D["mc"].files)
        full.append(st)
    return out, full


def device_accuracy(D, xd):
    rows = []
    for key in ["iph", "mm", "an", "mc"]:
        for s in ["overall", "cap:knowledge", "cap:commonsense", "cap:maths", "cap:multilingual"]:
            if key == "mc" and s == "overall":
                continue  # Mac CPU has maths items only: an 'overall' row would be maths, not comparable
            a = C.accuracy(D[key], "lenient", SUBSET, s)
            if not a["n"]:
                continue
            vs = None
            if key != "mm":
                vs = next(x for x in xd if {x["a"], x["b"]} == {key, "mm"} and x["stratum"] == s)
            rows.append(dict(device=D[key].label, key=key, stratum=s, **a, vs_mac=vs, source=D[key].files))
    return rows


def repeat_pair():
    a = H.acc_run(C.get_run("qwen3.5-2b", "F16"))
    b = H.acc_run(C.get_run("qwen3.5-2b", "F16-rep"))
    out = []
    for s in ["overall", "cap:maths", "cap:multilingual", "bench:gsm8k"]:
        st = H.same_file_pair(a, b, stratum=s)
        st.update(stratum=s, source=a.files + b.files)
        out.append(st)
    return out, a, b


def same_device_repeats(min_common=10):
    """Every pair of runs of the same GGUF on the same device and backend (any source: harness accuracy run, app run,
    llama-server reference), on their common items. Groups: Mac Metal, iPhone Metal, Android CPU."""
    pool = collections.defaultdict(list)  # (device, sha) -> [PairedRun]
    for (plat, m, v), r in C.runs().items():
        if not r.reportable:
            continue
        dev = "Mac M1 Metal" if (plat == "mac" and r.backend.startswith("Metal")) else (
            "OUKITEL C51 CPU" if plat == "android" else None)
        if dev:
            pr = H.acc_run(r)
            pr.label = f"harness run `{r.variant}` ({', '.join(os.path.basename(f) for f in r.files)})"
            pool[(dev, r.sha)].append(pr)
    for a in C.discover_apps():
        dev = "iPhone 16 Pro Metal" if a["platform"] == "ios" else "OUKITEL C51 CPU"
        pr = H.app_run(a)
        pr.label = f"app `{a['rid']}`"
        pool[(dev, a["sha"])].append(pr)
    for p, _, _ in C.discover_refs():
        rr = H.ref_run(p)
        dev = "iPhone 16 Pro Metal" if rr.platform == "ios" else "OUKITEL C51 CPU"
        rr.label = f"llama-server ref `{os.path.basename(p)}`"
        pool[(dev, rr.sha)].append(rr)
    out = []
    for (dev, sha), rs in pool.items():
        for i in range(len(rs)):
            for j in range(i + 1, len(rs)):
                st = H.same_file_pair(rs[i], rs[j])
                if st["n"] < min_common:
                    continue
                ma = [k for k in st["ids"] if C.items()[k]["benchmark"] in ("gsm8k", "mgsm")]
                sm = H.same_file_pair(rs[i], rs[j], ids=ma)
                st.update(device=dev, sha=sha[:12], model=rs[i].model, A=rs[i].label, B=rs[j].label,
                          kinds=(rs[i].kind, rs[j].kind), ma_flips=sm["flips"], ma_n=sm["n"],
                          ma_same=sm["same_text"], source=rs[i].files + rs[j].files)
                out.append(st)
    order = {"Mac M1 Metal": 0, "iPhone 16 Pro Metal": 1, "OUKITEL C51 CPU": 2}
    out.sort(key=lambda x: (order[x["device"]], C.MODELS.index(x["model"]), x["sha"], x["A"], x["B"]))
    return out


def smoke_item_check():
    """On the 21 maths items of the 30-item app request set: Qwen 2B Mac Metal vs the 810-item Android harness run,
    and each model's anchor vs Q4_K_M-imml (Mac), to show how often these particular items flip."""
    apps = [a for a in C.discover_apps() if a["n"] == 30]
    ids = sorted({i for a in apps for i in a["items"]})
    ma = [i for i in ids if C.items()[i]["benchmark"] in ("gsm8k", "mgsm")]
    mm = H.acc_run(C.get_run("qwen3.5-2b", "Q4_K_M-imml"))
    an = H.acc_run(C.get_run("qwen3.5-2b", "Q4_K_M-imml", "android"))
    dev = H.same_file_pair(mm, an, ids=ma)
    quant = {}
    for m in C.MODELS:
        a, r = C.anchor_run(m), C.get_run(m, "Q4_K_M-imml")
        quant[m] = C.compare(a, r, "lenient", subset=frozenset(ma), boot=0)
    return dict(n_items=len(ids), ma_ids=ma, dev=dev, quant=quant)


def mc_capped_count():
    """(capped MC rows, MC rows) over every reportable Mac / Android accuracy run."""
    mc = C.item_sets()["MC600"]
    k = n = 0
    for r in C.runs().values():
        if not r.reportable:
            continue
        for i, row in r.rows.items():
            if i in mc:
                n += 1
                k += C.is_capped(row)
    return k, n


def parity_pairs():
    apps = C.discover_apps()
    refs = [H.ref_run(p) for p, _, _ in C.discover_refs()]
    out = []
    for a in apps:
        for r in refs:
            if r.platform == a["platform"] and r.sha == a["sha"]:
                ar = H.app_run(a)
                st = H.same_file_pair(ar, r)
                # cross-check with the frozen bench.parity tool on the same two files
                pa = BP.load(os.path.join(C.ROOT, ar.files[0]))
                pb = BP.load(os.path.join(C.ROOT, r.files[0]))
                res = BP.compare(pa, pb)
                common = len(res["common"])
                same_text_bp = len(res["same_text"])
                same_tok_bp = len(res["same_tokens"])
                if (common, same_text_bp, same_tok_bp) != (st["n"], st["same_text"], st["same_tokens"]):
                    raise AssertionError(f"bench.parity disagrees for {a['rid']} vs {r.files[0]}")
                st.update(rid=a["rid"], platform=a["platform"], model=a["model"], variant=a["variant"],
                          sha=a["sha"][:12], ref=r.files[0], designated=a["rid"][:15] in H.DESIGNATED_PARITY,
                          app_n=a["n"], resumes=a["resumes"], bp_identical=res["identical"], source=ar.files + r.files)
                out.append(st)
    out.sort(key=lambda x: (not x["designated"], x["platform"], C.MODELS.index(x["model"]), x["rid"]))
    return out


def mac_runs_by_sha():
    """sha -> list of Mac accuracy runs (any backend) of that GGUF."""
    d = collections.defaultdict(list)
    for (plat, m, v), r in C.runs().items():
        if plat == "mac" and r.reportable:
            d[r.sha].append(r)
    return d


def ios_identity():
    """Every iOS app run vs the Mac run(s) of the same GGUF, on their common items."""
    by_sha = mac_runs_by_sha()
    out = []
    for a in C.discover_apps():
        if a["platform"] != "ios":
            continue
        ladder = a["n"] == 30 and a["rid"] >= "20261204"
        macs = by_sha.get(a["sha"], [])
        metal = [r for r in macs if r.backend.startswith("Metal")]
        cpu = [r for r in macs if r.backend.startswith("CPU")]
        comp = metal[0] if metal else (cpu[0] if cpu else None)
        rec = dict(rid=a["rid"], model=a["model"], variant=a["variant"], sha=a["sha"][:12], n_app=a["n"],
                   resumes=a["resumes"], ladder=ladder, role=("ladder" if ladder else
                                                               ("810-item cross-device" if a["n"] == 810 else
                                                                "parity / unplugged")))
        if comp is None:
            rec.update(comparator="no Mac run of this file", n=0)
        else:
            ar = H.app_run(a)
            st = H.same_file_pair(ar, H.acc_run(comp))
            mc_ids = [i for i in st["ids"] if C.items()[i]["benchmark"] in ("mmlu", "arc_challenge", "hellaswag")]
            ma_ids = [i for i in st["ids"] if i not in set(mc_ids)]
            st_mc = H.same_file_pair(ar, H.acc_run(comp), ids=mc_ids)
            st_ma = H.same_file_pair(ar, H.acc_run(comp), ids=ma_ids)
            rec.update(st)
            rec.update(comparator=f"Mac {comp.backend.split()[0]} `{comp.variant}`", cross_backend=not metal,
                       mc_flips=st_mc["flips"], mc_n=st_mc["n"], ma_flips=st_ma["flips"], ma_n=st_ma["n"],
                       source=ar.files + comp.files)
        out.append(rec)
    out.sort(key=lambda x: (not x["ladder"], C.MODELS.index(x["model"]),
                            ["Q8_0", "Q4_K_M", "Q4_K_M-imml", "Q3_K_M-imml", "Q2_K-imml"].index(x["variant"]),
                            x["rid"]))
    return out


def android_vs_mac():
    """Android app runs (CPU) vs the Mac Metal run of the same GGUF (30-item runs)."""
    by_sha = mac_runs_by_sha()
    out = []
    for a in C.discover_apps():
        if a["platform"] != "android":
            continue
        metal = [r for r in by_sha.get(a["sha"], []) if r.backend.startswith("Metal")]
        rec = dict(rid=a["rid"], model=a["model"], variant=a["variant"], sha=a["sha"][:12], n_app=a["n"],
                   mode=a["metrics"]["mode"])
        if not metal:
            rec.update(comparator="no Mac run of this file (bartowski spike file)", n=0)
            out.append(rec)
            continue
        ar = H.app_run(a)
        mr = H.acc_run(metal[0])
        st = H.same_file_pair(mr, ar)
        rec.update(st)
        per = {}
        for s in CAPS:
            ids = [i for i in st["ids"] if C.in_stratum(i, s)]
            per[s] = H.same_file_pair(mr, ar, ids=ids)
        rec.update(per=per, comparator="Mac Metal", source=mr.files + ar.files)
        out.append(rec)
    out.sort(key=lambda x: (C.MODELS.index(x["model"]), x["rid"]))
    return out


# ============================================================ part 1

def part1_ladder():
    """Holm families per model (16 tests) for each scoring rule on COMMON810 (∩ anchor items); lenient with the
    bootstrap CI as well. Plus the full-set (1,050) sensitivity for Llama and Qwen 2B (lenient)."""
    T = {}
    for rule in C.RULES:
        for m in C.MODELS:
            recs = C.ladder_tests(m, rule, subset=SUBSET, boot=(C.BOOT if rule == "lenient" else 0))
            T[(rule, SUBSET, m)] = recs
    for m in ["llama-3.2-1b-instruct", "qwen3.5-2b"]:
        T[("lenient", "ALL1050", m)] = C.ladder_tests(m, "lenient", subset=None, boot=0)
    return T


def by_stratum_variant(recs):
    d = collections.defaultdict(dict)
    for r in recs:
        d[r["stratum"]][r["variant"]] = r
    return d


def first_rungs(T):
    F = {}
    for key, recs in T.items():
        rule, subset, m = key
        bsv = by_stratum_variant(recs)
        for s in CAPS:
            d = bsv[s]
            r0s, r0s_files = H.first_rung_with_stock(d, H.r0_planning)
            F[(rule, subset, m, s)] = dict(r1=H.first_rung(d, H.r1_holm_loss), r2=H.first_rung(d, H.r2_effect),
                                           stock=d["Q4_K_M"], recs=d,
                                           r0=H.first_rung(d, H.r0_planning),  # W3a (M6): planning rule
                                           r0s=r0s, r0s_files=r0s_files)
    return F


def overall_context(m):
    """Overall accuracy change vs the anchor on COMMON810 (outside the Holm family; uncorrected p)."""
    a = C.anchor_run(m)
    return {v: C.compare(a, C.get_run(m, v), "lenient", SUBSET, "overall", boot=0) for v in C.CORE_STEPS}


def exploratory_strata():
    """Per benchmark and per MGSM language, lenient, COMMON810, uncorrected p (not in the Holm family)."""
    out = []
    strata = [f"bench:{b}" for b in C.BENCHMARKS] + [f"lang:{l}" for l in C.LANGS]
    for m in C.MODELS:
        a = C.anchor_run(m)
        for s in strata:
            d = {}
            for v in C.CORE_STEPS:
                x = C.compare(a, C.get_run(m, v), "lenient", SUBSET, s, boot=0)
                x.update(model=m, variant=v, stratum=s, source=a.files + C.get_run(m, v).files)
                d[v] = x
            n = d["Q4_K_M-imml"]["n"]
            out.append(dict(model=m, stratum=s, n=n, recs=d,
                            r1=H.first_rung(d, H.r1_raw_loss) if n else None,
                            r2=H.first_rung(d, H.r2_effect) if n else None))
    return out


def stock_vs_imatrix():
    out = {}
    for m in C.MODELS:
        st, im = C.get_run(m, "Q4_K_M"), C.get_run(m, "Q4_K_M-imml")
        recs = []
        for s in CAPS:
            x = C.compare(st, im, "lenient", SUBSET, s)
            x.update(model=m, stratum=s, source=st.files + im.files)
            recs.append(x)
        for x, q in zip(recs, C.holm([x["p"] for x in recs])):
            x["p_holm"] = q
        # the same 4-test family under capped = wrong (cap caveat for the imatrix gain)
        cw = [C.compare(st, im, "capped_wrong", SUBSET, s) for s in CAPS]
        for x, y, q in zip(recs, cw, C.holm([y["p"] for y in cw])):
            y["p_holm"] = q
            x["cw"] = y
        cwa = [C.compare(st, im, "capped_wrong", None, s, boot=0) for s in CAPS]  # all items both runs have
        for x, y, q in zip(recs, cwa, C.holm([y["p"] for y in cwa])):
            y["p_holm"] = q
            x["cw_all"] = y
        out[m] = recs
    return out


IMML_CAVEAT = ("The imml calibration text (`data/quant/calib_ml.txt`) contains GSM8K-train worked solutions and "
               "ARC-/HellaSwag-train items (in-domain for maths, multilingual and commonsense; docs/QUANT_RECIPES.md)")


def cw_note(x):
    """'the maths gain stays Holm-significant under capped = wrong (…)' for one stock-vs-imatrix record."""
    y, z = x["cw"], x["cw_all"]

    def verb(r):
        return "Holm-significant" if r["p_holm"] < 0.05 else "not Holm-significant"
    return (f"under capped = wrong the {CAP_NAME[x['stratum']]} gain is {verb(y)} on this {y['n']}-item set "
            f"({y['b']}/{y['c']}, Δ {pts(y['delta'])} pts, Holm p {fp(y['p_holm'])})"
            + (f"{' but' if verb(z) != verb(y) else ' and'} {verb(z)} on all {z['n']} {CAP_NAME[x['stratum']]} items ({z['b']}/{z['c']}, Δ {pts(z['delta'])} "
               f"pts, Holm p {fp(z['p_holm'])}; master §5.9)" if z["n"] != y["n"] else ""))


def flip_flags(a, b, subset=None, stratum=None):
    """item id -> True if the item's lenient score differs between runs a and b (their common items)."""
    ids = C.common_ids(a, b, subset=subset, stratum=stratum)
    return dict(zip(ids, (C.vector(a, ids) != C.vector(b, ids)).tolist()))


def paired_vs_floor(qa, qb, fflags, subset=None, stratum=None):
    """The primary rule of the frozen bench.flips.floor_summary, re-implemented on this script's strata: on the items
    the quantization pair (qa, qb) shares with the floor pair, an exact McNemar test of items that flip only under
    quantization (quant_only) against items that flip only in the floor pair (floor_only)."""
    q = flip_flags(qa, qb, subset, stratum)
    sh = [i for i in q if i in fflags]
    qo = sum(1 for i in sh if q[i] and not fflags[i])
    fo = sum(1 for i in sh if fflags[i] and not q[i])
    both = sum(1 for i in sh if fflags[i] and q[i])
    return dict(n=len(sh), q_only=qo, f_only=fo, both=both, p=C.mcnemar(qo, fo))


def paired_label(pr, q_flips, q_n, f_flips, f_n, min_n=10):
    """bench.flips verdict order: the paired test decides when it has >= min_n shared items (Holm p < 0.05 within the
    quantization pair's family), otherwise the conservative CI rule."""
    if pr["n"] >= min_n:
        if pr["p_holm"] < H.ALPHA:
            return "above floor" if pr["q_only"] > pr["f_only"] else "below floor"
        return "within floor"
    return H.floor_label(q_flips, q_n, f_flips, f_n) + " (CI rule)"


def floor_labels(T, floor, D):
    """Android floor (Mac Metal vs Android CPU, COMMON810): CI-rule label and paired-rule label (Holm over the 4
    capabilities of each model x version pair) for every core version against its anchor."""
    fflags = {s: flip_flags(D["mm"], D["an"], SUBSET, s) for s in CAPS}
    out = []
    for m in C.MODELS:
        bsv = by_stratum_variant(T[("lenient", SUBSET, m)])
        a = C.anchor_run(m)
        for v in C.CORE_STEPS:
            row = dict(model=m, variant=v, cells={})
            b_ = C.get_run(m, v)
            prs = {s: paired_vs_floor(a, b_, fflags[s], SUBSET, s) for s in CAPS}
            for s, q in zip(CAPS, C.holm([prs[s]["p"] for s in CAPS])):
                prs[s]["p_holm"] = q
            for s in CAPS:
                r = bsv[s][v]
                f = floor[s]
                row["cells"][s] = dict(flips=r["flip"]["flips"], n=r["n"], lo=r["flip"]["ci"][0],
                                       hi=r["flip"]["ci"][1], b=r["b"], c=r["c"],
                                       label=H.floor_label(r["flip"]["flips"], r["n"], f["flips"], f["n"]),
                                       paired=prs[s],
                                       plabel=paired_label(prs[s], r["flip"]["flips"], r["n"], f["flips"], f["n"]))
            out.append(row)
    return out


MACCPU_STRATA = ["cap:maths", "cap:multilingual"]


def maccpu_floor(D):
    """Second floor: the same GGUF (Qwen3.5 2B Q4_K_M-imml) on Mac Metal vs Mac CPU, all 450 maths items. Applied to
    all five models on the maths items each anchor pair has (450 for Llama 3.2 1B / Qwen3.5 2B, 210 for Gemma 4 E2B /
    Phi-4-mini, 116 for Qwen3.5 4B; all inside the floor's 450): CI rule and paired rule (Holm over the 2 strata of
    each model x version pair)."""
    fl = {}
    for s in MACCPU_STRATA:
        x = H.same_file_pair(D["mm"], D["mc"], stratum=s)
        fl[s] = dict(flips=x["flips"], n=x["n"], flags=flip_flags(D["mm"], D["mc"], None, s))
    rows = []
    for m in C.MODELS:
        a = C.anchor_run(m)
        for v in C.CORE_STEPS:
            b_ = C.get_run(m, v)
            cells = {}
            for s in MACCPU_STRATA:
                x = C.compare(a, b_, "lenient", None, s, boot=0)
                pr = paired_vs_floor(a, b_, fl[s]["flags"], None, s)
                cells[s] = dict(flips=x["flip"]["flips"], n=x["n"], ci=x["flip"]["ci"], b=x["b"], c=x["c"],
                                acc_anchor=x["acc_anchor"], paired=pr,
                                label=H.floor_label(x["flip"]["flips"], x["n"], fl[s]["flips"], fl[s]["n"]))
            for s, q in zip(MACCPU_STRATA, C.holm([cells[s]["paired"]["p"] for s in MACCPU_STRATA])):
                cells[s]["paired"]["p_holm"] = q
            for s in MACCPU_STRATA:
                c = cells[s]
                c["plabel"] = paired_label(c["paired"], c["flips"], c["n"], fl[s]["flips"], fl[s]["n"])
            rows.append(dict(model=m, variant=v, cells=cells,
                             source=a.files + b_.files))
    return {s: dict(flips=fl[s]["flips"], n=fl[s]["n"]) for s in MACCPU_STRATA}, rows


# ============================================================ bench.flips CLI reports (cross-check + artefacts)

def run_flips_cli(D, rep_a, rep_b, ios_rows):
    os.makedirs(FLIPS_DIR, exist_ok=True)
    acc = lambda s: os.path.join(C.ACC_DIR, s + ".jsonl")  # noqa: E731
    q2 = "mac-qwen3.5-2b-"
    files = [acc(q2 + "F16"), acc(q2 + "F16-mc"), acc(q2 + "F16-rep"),
             acc(q2 + "Q4_K_M-imml"), acc(q2 + "Q4_K_M-imml-mc"), acc(q2 + "Q4_K_M-imml-cpu"),
             acc("android-qwen3.5-2b-Q4_K_M-imml-mc"), acc("android-qwen3.5-2b-Q4_K_M-imml-math30"),
             os.path.join(C.ROOT, D["iph"].files[0]),
             acc(q2 + "Q4_K_M"), acc(q2 + "Q4_K_M-mc"), acc(q2 + "Q3_K_M-imml"), acc(q2 + "Q3_K_M-imml-mc"),
             acc(q2 + "Q2_K-imml"), acc(q2 + "Q2_K-imml-mc")]
    MM, MC_, AN, IP = acc(q2 + "Q4_K_M-imml"), acc(q2 + "Q4_K_M-imml-cpu"), acc("android-qwen3.5-2b-Q4_K_M-imml-mc"), files[8]
    F16 = acc(q2 + "F16")
    args = [sys.executable, "-m", "bench.flips", "report", *files,
            "--parity", f"{IP},{MM}", "--parity", f"{MM},{MC_}", "--parity", f"{MM},{AN}",
            "--parity", f"{MC_},{AN}", "--parity", f"{F16},{acc(q2 + 'F16-rep')}",
            "--floor", f"android_cpu={MM},{AN}", "--floor", f"mac_cpu={MM},{MC_}",
            "--quant", f"{F16},{acc(q2 + 'Q4_K_M')}", "--quant", f"{F16},{MM}",
            "--quant", f"{F16},{acc(q2 + 'Q3_K_M-imml')}", "--quant", f"{F16},{acc(q2 + 'Q2_K-imml')}",
            "--out", os.path.join(FLIPS_DIR, "rq3_xdevice_qwen2b.md")]
    res1 = subprocess.run(args, cwd=C.ROOT, capture_output=True, text=True)
    if res1.returncode:
        raise RuntimeError(res1.stderr)
    # parity: every app run with a same-platform, same-sha llama-server reference (no merging)
    par_files, par_pairs = [], []
    for p in parity_rows_cache:
        a, r = os.path.join(C.ROOT, p["source"][0]), os.path.join(C.ROOT, p["ref"])
        for f in (a, r):
            if f not in par_files:
                par_files.append(f)
        par_pairs += ["--parity", f"{a},{r}"]
    res2 = subprocess.run([sys.executable, "-m", "bench.flips", "report", "--no-merge", *par_files, *par_pairs,
                           "--out", os.path.join(FLIPS_DIR, "rq3_parity_app_vs_server.md")],
                          cwd=C.ROOT, capture_output=True, text=True)
    if res2.returncode:
        raise RuntimeError(res2.stderr)
    # iOS ladder identity: every iOS app run with a Mac run of the same GGUF
    id_files, id_pairs = [], []
    for x in ios_rows:
        if not x.get("n"):
            continue
        for f in x["source"]:
            f = os.path.join(C.ROOT, f)
            if f not in id_files:
                id_files.append(f)
        id_pairs += ["--parity", f"{os.path.join(C.ROOT, x['source'][0])},{os.path.join(C.ROOT, x['source'][1])}"]
    res3 = subprocess.run([sys.executable, "-m", "bench.flips", "report", *id_files, *id_pairs,
                           "--out", os.path.join(FLIPS_DIR, "rq3_ios_vs_mac_identity.md")],
                          cwd=C.ROOT, capture_output=True, text=True)
    if res3.returncode:
        raise RuntimeError(res3.stderr)
    names = ("rq3_xdevice_qwen2b.md", "rq3_parity_app_vs_server.md", "rq3_ios_vs_mac_identity.md")
    # The frozen tool writes its run time into line 1; replace it so a re-run is byte-identical (W1 fix SF4).
    # bench/flips.py itself is not edited.
    import re as _re
    for f in names:
        fp_ = os.path.join(FLIPS_DIR, f)
        with open(fp_, encoding="utf-8") as fh:
            txt = fh.read()
        txt = _re.sub(r"^# Paired-item flip report \(\d{4}-\d{2}-\d{2} \d{2}:\d{2}\)",
                      "# Paired-item flip report (run time removed by scripts/analysis/final/rq3.py for "
                      "reproducibility)", txt, count=1)
        C.write_text(fp_, txt)
    return [C.rel(os.path.join(FLIPS_DIR, f)) for f in names]


parity_rows_cache = []


def crosscheck_bench_flips(D, xd):
    """Recompute the four requested device pairs with bench.flips.Run / pair_stats (the frozen toolkit) and assert
    equality of n, flips, A-only / B-only and identical texts with this script's numbers (overall, COMMON810)."""
    def bf_run(r):
        runs = [BF.Run(os.path.join(C.ROOT, f)) for f in r.files]
        return BF.merge_runs(runs)[0] if len(runs) > 1 else runs[0]
    R = {k: bf_run(D[k]) for k in D}
    sets = C.item_sets()[SUBSET]
    checked = 0
    for x in xd:
        if x["stratum"] != "overall":
            continue
        a, b = R[x["a"]], R[x["b"]]
        ids = [i for i in BF.common_items(a, b) if i in sets]
        s = BF.pair_stats([a.rows[i] for i in ids], [b.rows[i] for i in ids], boot=0)
        got = (s["n"], s["flips"], s["a_only"], s["b_only"], s["n"] - s["text_flips"])
        mine = (x["n"], x["flips"], x["a_only"], x["b_only"], x["same_text"])
        if got != mine:
            raise AssertionError(f"bench.flips disagrees for {x['A']} vs {x['B']}: {got} vs {mine}")
        checked += 1
    return checked


# ============================================================ figures

def fig_first_degrade(F, Toverall):
    plt = C.apply_style()
    from matplotlib.patches import Patch
    ramp = {"Q4_K_M-imml": "#0d3770", "Q3_K_M-imml": "#1c5cab", "Q2_K-imml": "#86b6ef", None: "#f0efec"}
    ink = {"Q4_K_M-imml": "white", "Q3_K_M-imml": "white", "Q2_K-imml": C.NEUTRAL["ink"], None: C.NEUTRAL["ink"]}
    fig, ax = plt.subplots(figsize=(10.5, 6.6))
    ax.grid(False)
    for i, m in enumerate(C.MODELS):
        for j, s in enumerate(CAPS):
            f = F[("lenient", SUBSET, m, s)]
            r1 = f["r1"]
            ax.add_patch(plt.Rectangle((j, i), 1, 1, facecolor=ramp[r1], edgecolor="white", linewidth=2))
            if r1:
                rec = f["recs"][r1]
                l1 = f"{SHORT[r1]}\nΔ {pts(rec['delta'])} pts, Holm p {fp(rec['p_holm'])}"
            else:
                rec = f["recs"]["Q2_K-imml"]
                l1 = f"none through Q2_K-imml\n(at Q2_K-imml: Δ {pts(rec['delta'])} pts,\nHolm p {fp(rec['p_holm'])})"
            st = f["stock"]
            sig = "Holm-sig. loss" if (st["p_holm"] < 0.05 and st["b"] > st["c"]) else "n.s."
            l2 = f"Δ ≤ −5 first at: {RUNG_SHORT[f['r2']]}\nstock Q4_K_M: Δ {pts(st['delta'])} ({sig})"
            ax.text(j + 0.5, i + 0.31, l1.replace("-", "−").replace("Q2_K−imml", "Q2_K-imml")
                    .replace("Q3_K_M−imml", "Q3_K_M-imml").replace("Q4_K_M−imml", "Q4_K_M-imml"),
                    ha="center", va="center", fontsize=7.4, color=ink[r1])
            ax.text(j + 0.5, i + 0.79, l2.replace("Δ -", "Δ −"), ha="center", va="center", fontsize=6.8,
                    color=ink[r1])
    ax.set_xlim(0, 4)
    ax.set_ylim(len(C.MODELS), 0)
    ax.set_xticks([j + 0.5 for j in range(4)])
    n_lbl = []
    for s in CAPS:
        nm = {m: F[("lenient", SUBSET, m, s)]["recs"]["Q2_K-imml"]["n"] for m in C.MODELS}
        main_n = collections.Counter(nm.values()).most_common(1)[0][0]
        odd = [f"{C.MODEL_LABEL[m]} {n}" for m, n in nm.items() if n != main_n]
        n_lbl.append(f"{CAP_NAME[s]}\n(n = {main_n}" + (f"; {', '.join(odd)})" if odd else ")"))
    ax.set_xticklabels(n_lbl)
    ax.set_yticks([i + 0.5 for i in range(len(C.MODELS))])
    ax.set_yticklabels([f"{C.MODEL_LABEL[m]}\n(anchor {C.variant_label(C.ANCHOR[m])})" for m in C.MODELS])
    ax.tick_params(length=0)
    for sp in ax.spines.values():
        sp.set_visible(False)
    ax.set_title("First imatrix rung with a Holm-significant loss vs the anchor (rule R1), lenient scoring, "
                 "common 810-item set", fontsize=9, loc="left")
    handles = [Patch(facecolor=ramp[k], edgecolor="#bbbbbb", label=SHORT[k] if k else "no significant loss "
                     "through Q2_K-imml") for k in ["Q4_K_M-imml", "Q3_K_M-imml", "Q2_K-imml", None]]
    ax.legend(handles=handles, loc="upper center", bbox_to_anchor=(0.5, -0.12), ncol=4, fontsize=7.5,
              title="first rung with a Holm-significant loss (darker = earlier)", title_fontsize=7.5)
    paths = C.save_fig(fig, "fig_rq3_first_degrade")
    plt.close(fig)
    return paths


def fig_noise_floor(hw, T, floor):
    plt = C.apply_style()
    from matplotlib.lines import Line2D
    rows = []  # (label, kind, model, variant, {stratum: (k, n)})
    for h in hw:
        rows.append((h["label"], "hw", None, None, h["cells"]))
    for m in C.MODELS:
        bsv = by_stratum_variant(T[("lenient", SUBSET, m)])
        for v in C.CORE_STEPS:
            rows.append((f"{C.MODEL_LABEL[m]} · {C.variant_label(v)}", "q", m, v,
                         {s: (bsv[s][v]["flip"]["flips"], bsv[s][v]["n"]) for s in CAPS}))
    fig, axes = plt.subplots(1, 4, figsize=(11.5, 8.2), sharey=True)
    y = np.arange(len(rows))
    for ax, s in zip(axes, CAPS):
        f = floor[s]
        flo, fhi = C.wilson(f["flips"], f["n"])
        ax.axvspan(100 * flo, 100 * fhi, color="#d9d9d9", alpha=0.6, lw=0, zorder=0)
        ax.axvline(100 * f["flips"] / f["n"], color=C.NEUTRAL["muted"], lw=1, zorder=1)
        for yi, (lab, kind, m, v, cells) in zip(y, rows):
            if s not in cells or not cells[s][1]:
                continue
            k, n = cells[s]
            lo, hi = C.wilson(k, n)
            col = C.NEUTRAL["ink"] if kind == "hw" else C.MODEL_COLOR[m]
            mk = "o" if kind == "hw" else C.VARIANT_MARKER[v]
            ax.plot([100 * lo, 100 * hi], [yi, yi], color=col, lw=1.6, zorder=2)
            ax.plot(100 * k / n, yi, marker=mk, color=col, ms=6.5, mec="white", mew=1.0, zorder=3,
                    mfc=col)
        ax.set_title(f"{CAP_NAME[s]}", fontsize=9.5)
        ax.set_xlabel("items whose score flips (%)")
        ax.set_xlim(left=0)
        ax.axhline(len(hw) - 0.5, color=C.NEUTRAL["muted"], lw=0.6)
    axes[0].set_yticks(y)
    axes[0].set_yticklabels([r[0] for r in rows], fontsize=7)
    axes[0].set_ylim(len(rows) - 0.5, -0.5)
    for t, (lab, kind, m, v, c) in zip(axes[0].get_yticklabels(), rows):
        t.set_color(C.NEUTRAL["ink"] if kind == "hw" else C.NEUTRAL["ink"])
        if kind == "hw":
            t.set_fontweight("bold")
    handles = [Line2D([], [], color=C.NEUTRAL["ink"], marker="o", lw=1.6, label="same GGUF on two backends/devices, or "
                      "a repeat (top block)")]
    handles += [Line2D([], [], color=C.MODEL_COLOR[m], lw=1.6, label=C.MODEL_LABEL[m]) for m in C.MODELS]
    handles += [Line2D([], [], color=C.NEUTRAL["muted"], marker=C.VARIANT_MARKER[v], lw=0, label=C.variant_label(v))
                for v in C.CORE_STEPS]
    handles += [plt.Rectangle((0, 0), 1, 1, color="#d9d9d9", label="floor: Mac Metal vs Android CPU, Wilson 95 % CI")]
    fig.legend(handles=handles, loc="lower center", ncol=4, fontsize=7.5, bbox_to_anchor=(0.5, -0.06))
    fig.suptitle("Per-item score flips: same file on another backend (top block) vs quantized version against its "
                 "anchor (Mac). Bars = Wilson 95 % CI; common 810-item set", fontsize=9.5, x=0.01, ha="left")
    fig.tight_layout(rect=(0, 0.03, 1, 0.97))
    paths = C.save_fig(fig, "fig_rq3_noise_floor")
    plt.close(fig)
    return paths


def fig_device_agreement(acc_rows):
    plt = C.apply_style()
    from matplotlib.lines import Line2D
    strata = ["overall", "cap:knowledge", "cap:commonsense", "cap:maths", "cap:multilingual"]
    devs = [("iph", "iPhone 16 Pro, Metal (app)", "o", True), ("mm", "Mac M1, Metal", "s", True),
            ("an", "OUKITEL C51, CPU", "^", False), ("mc", "Mac M1, CPU", "D", False)]
    col = C.MODEL_COLOR["qwen3.5-2b"]
    fig, ax = plt.subplots(figsize=(8.2, 4.2))
    off = {"iph": -0.24, "mm": -0.08, "an": 0.08, "mc": 0.24}
    for j, s in enumerate(strata):
        for key, lab, mk, filled in devs:
            r = next((x for x in acc_rows if x["key"] == key and x["stratum"] == s), None)
            if r is None:
                continue
            x = j + off[key]
            ax.plot([x, x], [100 * r["lo"], 100 * r["hi"]], color=col, lw=1.6)
            ax.plot(x, 100 * r["acc"], marker=mk, ms=7, color=col, mfc=col if filled else "white", mew=1.6)
    ns = []
    for s in strata:
        n = next(x["n"] for x in acc_rows if x["key"] == "mm" and x["stratum"] == s)
        ns.append(f"{C.STRATUM_LABEL[s]}\n(n = {n})")
    ax.set_xticks(range(len(strata)))
    ax.set_xticklabels(ns)
    ax.set_ylabel("accuracy (%), Wilson 95 % CI")
    ax.set_ylim(0, 100)
    ax.grid(axis="x", visible=False)
    handles = [Line2D([], [], color=col, marker=mk, mfc=col if filled else "white", mew=1.6, lw=0, ms=7, label=lab)
               for _, lab, mk, filled in devs]
    ax.legend(handles=handles, loc="upper right", ncol=2, fontsize=7.5)
    ax.set_title("Qwen3.5 2B Q4_K_M-imml, one GGUF on four device/backend combinations (common 810-item set; "
                 "Mac CPU: maths only)", fontsize=9, loc="left")
    paths = C.save_fig(fig, "fig_rq3_device_agreement")
    plt.close(fig)
    return paths


# ============================================================ markdown

def build_markdown(ctx):
    T, F, OV, EX, SVI, FL, floor = (ctx[k] for k in ("T", "F", "OV", "EX", "SVI", "FL", "floor"))
    SDR, SMK, MCCAP = ctx["sdr"], ctx["smk"], ctx["mc_capped"]
    xd, xd_full, dacc, rep, par, ios, andr, hw = (ctx[k] for k in ("xd", "xd_full", "dacc", "rep", "par", "ios",
                                                                   "andr", "hw"))
    chk, cli, figs = ctx["chk"], ctx["cli"], ctx["figs"]
    L = []
    A = L.append
    src_acc = "`results/quant/acc/mac-<model>-<variant>{,-mc|-math30}.jsonl`"

    def xget(a, b, s, rows=xd):
        return next(x for x in rows if x["a"] == a and x["b"] == b and x["stratum"] == s)

    # ---------- numbers for the findings
    first = {m: min([F[("lenient", SUBSET, m, s)]["r1"] for s in CAPS if F[("lenient", SUBSET, m, s)]["r1"]],
                    key=H.IMATRIX_RUNGS.index, default=None) for m in C.MODELS}
    firstcaps = {m: [CAP_NAME[s] for s in CAPS if first[m] and F[("lenient", SUBSET, m, s)]["r1"] == first[m]]
                 for m in C.MODELS}
    cnt = collections.Counter(c for m in C.MODELS for c in firstcaps[m])
    none_models = [C.MODEL_LABEL[m] for m in C.MODELS if first[m] is None]
    SUMMARY["first_rung_R1"] = {m: dict(rung=first[m], capabilities=firstcaps[m]) for m in C.MODELS}
    SUMMARY["first_capability_count_R1"] = dict(cnt)

    ip_mm = xget("iph", "mm", "overall")
    mm_an = xget("mm", "an", "overall")
    mm_an_ma = xget("mm", "an", "cap:maths")
    mm_an_k = xget("mm", "an", "cap:knowledge")
    mm_an_c = xget("mm", "an", "cap:commonsense")
    mm_mc_ma = xget("mm", "mc", "cap:maths")
    mc_an_ma = xget("mc", "an", "cap:maths")
    mm_mc_450 = next(x for x in xd_full if x["stratum"] == "overall")
    rep_all = rep[0]
    ladder_ios = [x for x in ios if x["ladder"]]
    metal_ios = [x for x in ios if x.get("n") and not x.get("cross_backend")]
    tot_flips = sum(x["flips"] for x in metal_ios)
    tot_n = sum(x["n"] for x in metal_ios)
    tot_same = sum(x["same_text"] for x in metal_ios)
    lad_metal = [x for x in ladder_ios if x.get("n") and not x.get("cross_backend")]
    lad_flips = sum(x["flips"] for x in lad_metal)
    lad_n = sum(x["n"] for x in lad_metal)
    lad_same = sum(x["same_text"] for x in lad_metal)
    des = [p for p in par if p["designated"]]
    des_ident = sum(p["same_text"] == p["n"] and p["same_tokens"] == p["n"] for p in des)
    lab_ct = collections.Counter((s, c["label"]) for r in FL for s, c in r["cells"].items())
    plab_ct = collections.Counter((s, c["plabel"].replace(" (CI rule)", "")) for r in FL for s, c in r["cells"].items())
    MCF, MCR = ctx["MCF"], ctx["MCR"]
    SUMMARY.update(iphone_vs_mac_metal_810=dict(n=ip_mm["n"], flips=ip_mm["flips"], same_text=ip_mm["same_text"]),
                   mac_metal_vs_android_810=dict(n=mm_an["n"], flips=mm_an["flips"], a_only=mm_an["a_only"],
                                                 b_only=mm_an["b_only"], p=mm_an["p"], acc_mac=mm_an["k_a"] / mm_an["n"],
                                                 acc_android=mm_an["k_b"] / mm_an["n"]),
                   floor={CAP_NAME[s]: dict(flips=floor[s]["flips"], n=floor[s]["n"]) for s in CAPS},
                   ios_metal_pairs=dict(pairs=len(metal_ios), flips=tot_flips, n=tot_n, same_text=tot_same),
                   ios_ladder_metal=dict(runs=len(lad_metal), flips=lad_flips, n=lad_n, same_text=lad_same),
                   parity_designated=dict(pairs=len(des), identical=des_ident),
                   floor_label_counts={f"{CAP_NAME[s]}|{l}": v for (s, l), v in sorted(lab_ct.items())},
                   floor_label_counts_paired={f"{CAP_NAME[s]}|{l}": v for (s, l), v in sorted(plab_ct.items())},
                   maccpu_floor={CAP_NAME[s]: MCF[s] for s in MACCPU_STRATA},
                   maccpu_floor_labels=[dict(model=r["model"], variant=r["variant"], stratum=s,
                                             flips=c["flips"], n=c["n"], label=c["label"], plabel=c["plabel"],
                                             q_only=c["paired"]["q_only"], f_only=c["paired"]["f_only"],
                                             p_holm=c["paired"]["p_holm"])
                                        for r in MCR for s, c in r["cells"].items()])

    # ---------- header
    A("# RQ3 — What degrades first, and cross-device consistency\n")
    A("Generated by `scripts/analysis/final/rq3.py` (helpers: `scripts/analysis/final/rq3_helpers.py`, "
      "`scripts/analysis/final/common.py`); do not edit by hand. Every number is computed from the files named next "
      "to it. Paths are relative to `fyp-bench/`. Accuracy and flip rates are % with Wilson 95 % CIs. Δ = version − "
      "anchor in percentage points (pts). p = exact two-sided McNemar on the items both runs completed; b = "
      "anchor-only-right, c = version-only-right. \"No detectable difference\" means p ≥ 0.05 under the stated "
      "correction (Holm-adjusted p wherever a Holm family is named; uncorrected otherwise); it does not show that "
      "the effect is zero.\n")

    # ---------- findings
    A("## Findings\n")
    r_q2 = F[("lenient", SUBSET, "qwen3.5-2b", "cap:multilingual")]["recs"]["Q3_K_M-imml"]
    r_phi = F[("lenient", SUBSET, "phi-4-mini-instruct", "cap:multilingual")]["recs"]["Q3_K_M-imml"]
    r_gem = F[("lenient", SUBSET, "gemma-4-e2b-it", "cap:commonsense")]["recs"]["Q3_K_M-imml"]
    q4k = F[("lenient", SUBSET, "qwen3.5-4b", "cap:knowledge")]["recs"]["Q2_K-imml"]
    caps_order = sorted(cnt.items(), key=lambda kv: (-kv[1], kv[0]))
    top_cap, top_n = caps_order[0]
    n_models = len(C.MODELS)
    assert cnt["maths"] == top_n, "finding 1 heading assumes maths is (jointly) most often first"
    all_first = [k for k, v in cnt.items() if v == n_models]
    q4imml_losses = [(m, s) for m in C.MODELS for s in CAPS
                     if F[("lenient", SUBSET, m, s)]["recs"]["Q4_K_M-imml"]["p_holm"] < 0.05
                     and F[("lenient", SUBSET, m, s)]["recs"]["Q4_K_M-imml"]["b"] > F[("lenient", SUBSET, m, s)]["recs"]["Q4_K_M-imml"]["c"]]
    q4b_any = [s for s in CAPS if F[("lenient", SUBSET, "qwen3.5-4b", s)]["r1"]]
    A(f"1. **Maths (with its subset, multilingual MGSM) falls first in {cnt['maths']} of {n_models} models; "
      f"{'no capability falls first in all of them' if not all_first else 'it falls first in all of them'}.** "
      f"Under rule R1 (first imatrix rung with a Holm-significant loss, lenient scoring, common 810-item set), the "
      f"capabilities that fall first are: " + "; ".join(f"{C.MODEL_LABEL[m]} {' = '.join(firstcaps[m])} at "
                                                         f"{SHORT[first[m]]}" if first[m] else
                                                         f"{C.MODEL_LABEL[m]} none (no Holm-significant loss "
                                                         f"through Q2_K-imml)" for m in C.MODELS)
      + f". Count across models (ties counted for each tied capability): "
      + ", ".join(f"{k} {v}" for k, v in caps_order) + f". Examples: Qwen3.5 2B multilingual at Q3_K_M-imml "
      f"Δ {pts(r_q2['delta'])} pts (b/c {r_q2['b']}/{r_q2['c']}, n = {r_q2['n']}, Holm p {fp(r_q2['p_holm'])}); "
      f"Phi-4-mini multilingual Δ {pts(r_phi['delta'])} (b/c {r_phi['b']}/{r_phi['c']}, Holm p {fp(r_phi['p_holm'])}); "
      f"Gemma 4 E2B commonsense Δ {pts(r_gem['delta'])} (b/c {r_gem['b']}/{r_gem['c']}, Holm p "
      f"{fp(r_gem['p_holm'])}). "
      + ("Qwen3.5 4B shows no Holm-significant loss on any capability even at Q2_K-imml " if not q4b_any else "")
      + f"(largest Q2_K-imml loss: knowledge Δ {pts(q4k['delta'])}, b/c {q4k['b']}/{q4k['c']}, uncorrected p "
      f"{fp(q4k['p'])}, Holm p {fp(q4k['p_holm'])}). Holm-significant losses at Q4_K_M-imml: "
      f"{len(q4imml_losses)} of {n_models * len(CAPS)} model × capability tests. Source: {src_acc}; Tables 1–4, "
      f"`results/analysis/master_final/rq3_ladder_tests.csv`.")
    ip_k = next(r for r in FL if r["model"] == "qwen3.5-2b" and r["variant"] == "Q4_K_M-imml")["cells"]
    know_r1 = [(m, F[("lenient", SUBSET, m, "cap:knowledge")]["r1"]) for m in C.MODELS
               if F[("lenient", SUBSET, m, "cap:knowledge")]["r1"]]
    assert cnt["knowledge"] == 0, "finding 2 heading assumes knowledge is never first"
    stock_sig = [(m, s) for m in C.MODELS for s in CAPS
                 if F[("lenient", SUBSET, m, s)]["stock"]["p_holm"] < 0.05
                 and F[("lenient", SUBSET, m, s)]["stock"]["b"] > F[("lenient", SUBSET, m, s)]["stock"]["c"]]
    r2first = {}
    for m in C.MODELS:
        rr = [F[("lenient", SUBSET, m, s_)]["r2"] for s_ in CAPS if F[("lenient", SUBSET, m, s_)]["r2"]]
        if rr:
            best = min(rr, key=H.IMATRIX_RUNGS.index)
            r2first[m] = (best, [CAP_NAME[s_] for s_ in CAPS if F[("lenient", SUBSET, m, s_)]["r2"] == best])
    kn_r2 = [m for m in r2first if "knowledge" in r2first[m][1]]
    svi_sig = [(m, x) for m in C.MODELS for x in SVI[m] if x["p_holm"] < 0.05]
    svi_ns = [(m, next(x for x in SVI[m] if x["stratum"] == s_)) for m, s_ in stock_sig
              if next(x for x in SVI[m] if x["stratum"] == s_)["p_holm"] >= 0.05]
    SUMMARY["knowledge_first_R2"] = [dict(model=m, rung=r2first[m][0], capabilities=r2first[m][1]) for m in kn_r2]
    A(f"2. **Under rule R1, knowledge (MMLU) is never the first capability to fall; under R2 it "
      + (f"ties first in {', '.join(C.MODEL_LABEL[m] for m in kn_r2)}" if kn_r2 else "is never first either")
      + f". Stock Q4_K_M has Holm-significant losses where Q4_K_M-imml has none, but the direct stock-vs-imatrix test "
      f"is Holm-significant in only {len(svi_sig)} cell" + ("s" if len(svi_sig) != 1 else "") + ".** "
      f"Knowledge reaches a Holm-significant loss in {len(know_r1)} of {n_models} models ("
      + ", ".join(f"{C.MODEL_LABEL[m]} at {SHORT[v]}, Δ "
                  f"{pts(F[('lenient', SUBSET, m, 'cap:knowledge')]['recs'][v]['delta'])} pts" for m, v in know_r1)
      + "). R1 depends on n: knowledge has n = 200 against commonsense n = 400, so a knowledge loss must be larger "
      "to reach significance (limitation 'Rule dependence'). Under R2 (first rung with Δ ≤ −5 pts) "
      + "; ".join(f"{C.MODEL_LABEL[m]}: {' = '.join(r2first[m][1])} at {SHORT[r2first[m][0]]}" for m in C.MODELS
                  if m in r2first)
      + f" (Table 3). Stock Q4_K_M (no imatrix) shows a Holm-significant loss in {len(stock_sig)} model × capability "
      f"cells: " + "; ".join(f"{C.MODEL_LABEL[m]} {CAP_NAME[s_]} ({pts(F[('lenient', SUBSET, m, s_)]['stock']['delta'])}"
                             + (("; Holm-significant under lenient scoring only: Holm p "
                                 + " / ".join(fp(F[(rl, SUBSET, m, s_)]['stock']['p_holm']) for rl in C.RULES)
                                 + " lenient / strict / capped = wrong")
                                if any(F[(rl, SUBSET, m, s_)]['stock']['p_holm'] >= 0.05 for rl in C.RULES) else "")
                             + ")" for m, s_ in stock_sig)
      + f"; Q4_K_M-imml shows {len(q4imml_losses)}. Tested directly (Table 8, Holm over 4 capabilities), stock → "
      f"Q4_K_M-imml is Holm-significant only for "
      + "; ".join(f"{C.MODEL_LABEL[m]} {CAP_NAME[x['stratum']]} ({pts(x['delta'])} pts, {x['b']}/{x['c']}, Holm p "
                  f"{fp(x['p_holm'])})" for m, x in svi_sig)
      + ". " + IMML_CAVEAT + "; " + "; ".join(cw_note(x) for m, x in svi_sig)
      + ". For " + "; ".join(f"{C.MODEL_LABEL[m]} {CAP_NAME[x['stratum']]} ({C.fmt_delta(x['delta'], x['delta_ci_newcombe'])}, "
                              f"{x['b']}/{x['c']}, p {fp(x['p'])}, "
                              f"Holm p {fp(x['p_holm'])}"
                              + ("; the CI excludes 0 although p ≥ 0.05: borderline"
                                 if (x['delta_ci_newcombe'][0] > 0 or x['delta_ci_newcombe'][1] < 0)
                                 and x['p'] >= 0.05 else "")
                              + ")" for m, x in svi_ns)
      + " the direct difference is not detectable, so the contrast in verdicts against the anchor does not by itself "
      f"show that the imatrix is better. Source: {src_acc}; Tables 1, 3 and 8.")
    _n11 = mm_an["k_a"] - mm_an["a_only"]
    _n00 = mm_an["n"] - mm_an["a_only"] - mm_an["b_only"] - _n11
    agg_lo, agg_hi = C.newcombe_paired_ci(_n11, mm_an["b_only"], mm_an["a_only"], _n00)
    agg_d = (mm_an["b_only"] - mm_an["a_only"]) / mm_an["n"]
    SUMMARY["mac_metal_vs_android_810"].update(delta=agg_d, newcombe=[agg_lo, agg_hi])
    A(f"3. **For one file, iPhone Metal and Mac Metal gave the same scores on all {ip_mm['n']} items; a CPU backend "
      f"flips about a fifth of maths items, while aggregate accuracy shows no detectable difference "
      f"({pc(mm_an['k_a'], mm_an['n'])} vs {pc(mm_an['k_b'], mm_an['n'])} %, Δ {pts(agg_d)} "
      f"[{100 * agg_lo:+.1f}, {100 * agg_hi:+.1f}] points, p {fp(mm_an['p'])}).** Qwen3.5 2B Q4_K_M-imml, same GGUF: "
      f"iPhone vs Mac Metal {ip_mm['flips']}/{ip_mm['n']} flips, {ip_mm['same_text']}/{ip_mm['n']} identical texts. "
      f"Mac Metal vs Android CPU: maths {rate_cell(mm_an_ma['flips'], mm_an_ma['n'])} % flips, knowledge "
      f"{rate_cell(mm_an_k['flips'], mm_an_k['n'])} %, commonsense {rate_cell(mm_an_c['flips'], mm_an_c['n'])} %; "
      f"aggregate b/c {mm_an['a_only']}/{mm_an['b_only']}, n = {mm_an['n']}. Mac Metal vs Mac CPU "
      f"maths {rate_cell(mm_mc_ma['flips'], mm_mc_ma['n'])} %; Mac CPU vs Android CPU maths "
      f"{rate_cell(mc_an_ma['flips'], mc_an_ma['n'])} %. Part of the Android-side flips may be session-to-session "
      f"variation (finding 6). Sources: "
      f"`{D_SRC['iph']}`, `results/quant/acc/mac-qwen3.5-2b-Q4_K_M-imml{{,-mc,-cpu}}.jsonl`, "
      f"`results/quant/acc/android-qwen3.5-2b-Q4_K_M-imml-{{mc,math30}}.jsonl`; Tables 10–11.")
    above_ma = lab_ct[("cap:maths", "above floor")]
    above_mc = lab_ct[("cap:knowledge", "above floor")] + lab_ct[("cap:commonsense", "above floor")]
    above_ml = lab_ct[("cap:multilingual", "above floor")]
    mc_q2 = [r for r in MCR if r["model"] == "qwen3.5-2b"]
    mc_above = [(r, r["cells"]["cap:maths"]) for r in MCR if r["cells"]["cap:maths"]["label"] == "above floor"]
    mc_pabove = [(r, r["cells"]["cap:maths"]) for r in MCR if r["cells"]["cap:maths"]["plabel"] == "above floor"]
    phi2 = next(r for r in FL if r["model"] == "phi-4-mini-instruct" and r["variant"] == "Q2_K-imml")["cells"]["cap:maths"]
    phi2h = F[("lenient", SUBSET, "phi-4-mini-instruct", "cap:maths")]["recs"]["Q2_K-imml"]
    phi2m = next(r for r in MCR if r["model"] == "phi-4-mini-instruct" and r["variant"] == "Q2_K-imml")["cells"]["cap:maths"]
    assert not any(c["plabel"] == "above floor" or c["label"] == "above floor"
                   for r in MCR if r["model"] in ("gemma-4-e2b-it", "qwen3.5-4b") for c in r["cells"].values()), \
        "text says no Gemma / Qwen3.5 4B version is above the Mac CPU floor"
    assert all(r["cells"]["cap:maths"]["label"] == r["cells"]["cap:maths"]["plabel"] == "above floor"
               for r in MCR if r["model"] == "qwen3.5-2b" and r["variant"] in ("Q3_K_M-imml", "Q2_K-imml")), \
        "figure caption says Qwen3.5 2B Q3/Q2 maths above the Mac CPU floor under both rules"
    assert phi2m["plabel"] == "above floor" and phi2m["label"] == "above floor", "text says Phi Q2 maths above Mac CPU floor"
    fm = floor["cap:maths"]
    SUMMARY["floor4"] = dict(above_mc=above_mc)
    A(f"4. **On maths, a backend change alone flips about a fifth of items, the same order as quantization. On the "
      f"{fm['n']}-item Android floor no maths flip rate exceeds the floor under the CI rule "
      f"({above_ma} of 20), but against the Mac CPU floor ({pc(MCF['cap:maths']['flips'], MCF['cap:maths']['n'])} % "
      f"on {MCF['cap:maths']['n']} maths items, applied to all 20 pairs on their own maths items) {len(mc_above)} of "
      f"20 do under the CI rule: "
      + ", ".join(f"{C.MODEL_LABEL[r['model']]} {r['variant']} ({pc(c['flips'], c['n'])} %, n = {c['n']})"
                  for r, c in mc_above)
      + f". On multiple choice, {above_mc} of 40 "
      f"flip rates exceed the Android floor (CI rule).** Floor (Qwen3.5 2B Q4_K_M-imml, Mac Metal vs Android CPU): "
      f"maths {rate_cell(fm['flips'], fm['n'])} %, knowledge "
      f"{rate_cell(floor['cap:knowledge']['flips'], floor['cap:knowledge']['n'])} %, commonsense "
      f"{rate_cell(floor['cap:commonsense']['flips'], floor['cap:commonsense']['n'])} %. Counts over the 20 model × "
      f"version pairs (Table 9), CI rule / paired rule: maths {above_ma} / {plab_ct[('cap:maths', 'above floor')]} "
      f"above; multilingual {above_ml} / {plab_ct[('cap:multilingual', 'above floor')]}; knowledge "
      f"{lab_ct[('cap:knowledge', 'above floor')]} / {plab_ct[('cap:knowledge', 'above floor')]}; commonsense "
      f"{lab_ct[('cap:commonsense', 'above floor')]} / {plab_ct[('cap:commonsense', 'above floor')]}. The CI rule "
      "(non-overlapping Wilson CIs) is the fallback rule of the frozen `bench.flips.floor_summary`; its primary rule is "
      "the paired McNemar test of quantization-only vs floor-only flips, reported beside it. The verdicts depend on "
      f"the floor: against the Mac CPU floor (Table 9b) the paired rule puts {len(mc_pabove)} of 20 maths pairs above it: "
      + (", ".join(f"{C.MODEL_LABEL[r['model']]} {r['variant']} ({c['paired']['q_only']}/{c['paired']['f_only']}, "
                   f"Holm p {fp(c['paired']['p_holm'])})" for r, c in mc_pabove) or "none")
      + ". Within-floor does not mean equal: flip rates count changes in both directions and say "
      f"nothing about accuracy loss, which the McNemar tests of Part 1 measure; e.g. Phi-4-mini Q2_K-imml maths is "
      f"'within the Android floor' ({phi2['flips']}/{phi2['n']} flips) although it loses {pts(phi2h['delta'])} pts "
      f"({phi2h['b']}/{phi2h['c']}, Holm p {fp(phi2h['p_holm'])}); against the Mac CPU floor it is above "
      f"(paired {phi2m['paired']['q_only']}/{phi2m['paired']['f_only']}, Holm p {fp(phi2m['paired']['p_holm'])}). "
      "For Gemma 4 E2B and Qwen3.5 4B, whose anchors ran on the Mac CPU, the Mac CPU floor is the closer match; it "
      "puts no version of either model above it. Backend flips are balanced (aggregate "
      f"{mm_an['a_only']}/{mm_an['b_only']}), quantization flips at low bits are often one-sided. Flip rates also depend "
      "on base accuracy, so comparing every model with the one Qwen3.5 2B floor is only indicative, and the Gemma "
      "4 E2B and Qwen3.5 4B anchor pairs also cross a backend (Mac CPU anchor). A repeat on Mac Metal is exact "
      f"(Qwen3.5 2B F16, {rep_all['flips']}/{rep_all['n']} maths flips); on the Android CPU, sessions of the same "
      "file differ (finding 6). Per-item maths effects are therefore cleanest to read within Mac Metal. Prior art: Singh (2026) "
      "reports that a non-quantization change flips as many items as quantization (novelty of this point: "
      "low–moderate; 11_FINDINGS_PRIOR_ART §11.3 #4). Source: Tables 9 and 9b, "
      "`results/analysis/master_final/rq3_noise_floor_labels.csv`.")
    and_flips = sum(x["flips"] for x in andr if x.get("n"))
    and_n = sum(x["n"] for x in andr if x.get("n"))
    A(f"5. **The app reproduces llama-server on both phones ({des_ident}/{len(des)} designated pairs); the iPhone app "
      f"reproduces Mac Metal scores ({tot_flips}/{tot_n:,} flips); the Android app does not reproduce the Mac per "
      f"item ({and_flips}/{and_n} flips over {len([x for x in andr if x.get('n')])} runs, Table 15).** App vs "
      f"llama-server on the same phone: "
      f"{des_ident}/{len(des)} designated pairs (5 models × 2 phones) identical in text and token counts. iPhone "
      f"ladder runs vs Mac Metal on the same 30 items: {lad_flips} flips in {lad_n} items over {len(lad_metal)} runs "
      f"({lad_same}/{lad_n} identical texts); over every iPhone run with a Mac Metal run of the same GGUF: "
      f"{tot_flips}/{tot_n} flips in {len(metal_ios)} pairs. Sources: `results/raw/*.jsonl`, "
      f"`results/raw/ref-*.jsonl`, {src_acc}; Tables 13–15.")
    and_h = [x for x in SDR if x["device"] == "OUKITEL C51 CPU" and "harness" in x["A"] + x["B"]]
    and_o = [x for x in SDR if x["device"] == "OUKITEL C51 CPU" and "harness" not in x["A"] + x["B"]]
    mac_r = [x for x in SDR if x["device"] == "Mac M1 Metal"]
    ios_r = [x for x in SDR if x["device"] == "iPhone 16 Pro Metal"]
    SUMMARY["same_device_repeats"] = dict(
        mac=[(x["n"], x["same_text"], x["flips"]) for x in mac_r],
        ios=dict(pairs=len(ios_r), n=sum(x["n"] for x in ios_r), same=sum(x["same_text"] for x in ios_r),
                 flips=sum(x["flips"] for x in ios_r)),
        android_app_ref=dict(pairs=len(and_o), n=sum(x["n"] for x in and_o), same=sum(x["same_text"] for x in and_o),
                             flips=sum(x["flips"] for x in and_o)),
        android_harness=[(x["B"], x["n"], x["same_text"], x["flips"], x["ma_flips"], x["ma_n"]) for x in and_h])
    hx = and_h[0] if and_h else None
    assert sum(x["prompt_mismatch"] for x in SDR) == 0, "Table 12b note assumes equal prompt token counts"
    _resumed = {a["rid"]: a for a in C.discover_apps() if a["resumes"]}
    _ios_diff = [x for x in ios_r if x["same_text"] < x["n"]]
    _ios_res = sorted({r for x in _ios_diff for r in _resumed if r in x["A"] or r in x["B"]})
    assert all(any(r in x["A"] or r in x["B"] for r in _resumed) for x in _ios_diff), "a non-resumed iPhone pair differs"
    assert sum(x["flips"] for x in ios_r) == 0 and rep_all["flips"] == 0
    _ios_txt = (f"iPhone {sum(x['same_text'] for x in ios_r)}/{sum(x['n'] for x in ios_r)}"
                + (", the " + str(sum(x['n'] - x['same_text'] for x in _ios_diff)) + " differences all in the resumed "
                   + " / ".join(f"{C.MODEL_LABEL[_resumed[r]['model']]} {C.variant_label(_resumed[r]['variant'])} run "
                                f"`{r[:15]}`" for r in _ios_res) if _ios_diff else ""))
    A(f"6. **Repeats on one device and backend: Metal repeats scores exactly (texts: Mac "
      f"{rep_all['same_text']}/{rep_all['n']}; {_ios_txt}); the Android CPU repeats exactly within the "
      f"app and llama-server sessions, but the 810-item harness session differs from them.** Mac Metal F16 repeat: "
      f"{rep_all['flips']}/{rep_all['n']} flips, {rep_all['same_text']}/{rep_all['n']} identical texts. iPhone, "
      f"every same-file app/reference pair: {sum(x['same_text'] for x in ios_r)}/{sum(x['n'] for x in ios_r)} "
      f"identical texts, {sum(x['flips'] for x in ios_r)} flips ({len(ios_r)} pairs). Android app/app and "
      f"app/llama-server pairs: {sum(x['same_text'] for x in and_o)}/{sum(x['n'] for x in and_o)} identical texts "
      f"({len(and_o)} pairs). But the Android harness run used as the floor (`android-qwen3.5-2b-Q4_K_M-imml-*`, "
      f"2026-12-01/02) matches the same file's app and llama-server runs on only "
      + (f"{hx['same_text']}/{hx['n']} texts ({hx['flips']} score flip{'s' if hx['flips'] != 1 else ''}, "
            f"{hx['ma_flips']}/{hx['ma_n']} on maths)"
         if hx else "–")
      + " with the same engine arguments and prompt token counts. The cause is not recorded in the result files, "
      "so part of the Mac-vs-Android floor may be session-to-session variation on the Android CPU, not only the "
      "Metal-vs-CPU difference. Sources: Table 12.")
    A("")
    assert ip_mm["flips"] == 0, "framing text says iPhone = Mac Metal on all items of the 810-item file"
    A("**Framing for the thesis.** RQ3 originally asked \"Android vs iPhone\". The measured answer: aggregate "
      f"accuracy shows no detectable difference between devices (one file, {mm_an['n']} items: Mac Metal vs Android "
      f"CPU Δ {pts(agg_d)} [{100 * agg_lo:+.1f}, {100 * agg_hi:+.1f}] points, {mm_an['a_only']}/{mm_an['b_only']}, "
      f"p {fp(mm_an['p'])}; no equivalence margin was set); per-item outputs "
      "vary between backends (Metal vs CPU) and, on Android, between sessions of the same file and backend (finding "
      f"6); Apple Metal on the phone and on the laptop gave the same scores on all {ip_mm['n']} items for one file, "
      f"and {tot_flips} flips in {tot_n:,} items over {len(metal_ios)} same-file pairs. Whether the "
      "difference between the two CPUs (Apple M1 and Unisoc T606, both AArch64) comes from their kernels or "
      "instruction-set features is an untested hypothesis. Evidence: one model and one file (Qwen3.5 2B Q4_K_M-imml) "
      "on 810 items, plus 30-item checks on all five models (Tables 14–15).\n")

    # ---------- definitions
    A("## 1. Definitions and analysis rules\n")
    A(f"- **Capabilities:** {C.CAPABILITY_TEXT}. Maths contains multilingual (MGSM is in both), so these two "
      "often fall together; they are not independent.")
    A(f"- **Item set (primary):** {C.SUBSET_TEXT['COMMON810']}. Every comparison uses the items both runs completed. "
      "The Qwen3.5 4B anchor has 716 of these items (maths 116: GSM8K 30, MGSM en 30, zh 30, ja 26; no th, bn, sw), "
      "so its maths n = 116 and multilingual n = 86. Llama 3.2 1B and Qwen3.5 2B also have all 1,050 items; the "
      "1,050-item results are a sensitivity check (Table 6).")
    A("- **Anchors:** " + "; ".join(f"{C.MODEL_LABEL[m]} = {C.ANCHOR_NOTE[m]}" for m in C.MODELS) + ".")
    A(f"- **Scoring rules:** {C.RULE_TEXT['lenient']}; {C.RULE_TEXT['strict']}; {C.RULE_TEXT['capped_wrong']}. "
      "Primary = lenient.")
    A(f"- **Holm family (Part 1):** {C.HOLM_FAMILY_TEXT} Each scoring rule and each item set has its own family. "
      "Holm is valid under any dependence, including the maths ⊃ multilingual overlap.")
    A("- **Provenance of the rules (post hoc, not pre-registered):** the W1 plan (21_NEXT_SESSION_PROMPT §B, "
      "2026-12-08) asked only for 'the bit-width at which each capability first falls significantly'; it is the "
      "source of the research question, not of the rule definitions. The working rules below (R1, R2 and the two "
      "noise-floor label rules) were written in the W1 analysis scripts (`scripts/analysis/final/rq3.py`, "
      "2026-12-09/10). When they were written, the uncorrected results (handoff K2) and an unverified draft with "
      "Holm-corrected first-significant-drop tables (`results/analysis/master_2026-12-08/accuracy.md` §A2–A3, "
      "2026-12-08) already existed.")
    A("- **Planning rule R0 (written before the ladder data; added in W3a):** `FYP Guide/04_EXPERIMENT_GUIDE.md` §8 "
      "(file last modified 2026-10-06) planned \"the first bit-width at which a capability's drop vs reference exceeds "
      "a materiality threshold (e.g. ≥5 pp absolute) with the CI excluding zero\". R0 = R2 plus a Newcombe 95 % CI "
      "upper bound < 0, without Holm. It is reported beside R1 and R2, on the imatrix ladder and with stock Q4_K_M as "
      "a 4-bit rung, in `rq3_r0_planning_rule.md` (MASTER_ANALYSIS §5.10) and in the R0 columns of "
      "`rq3_first_degrade.csv`.")
    A("- **Rule R1 (primary; written in W1, post hoc, not pre-registered):** walk the imatrix ladder Q4_K_M-imml → "
      "Q3_K_M-imml → Q2_K-imml. For each model × capability, the *first rung that degrades* is the first rung with "
      "Holm-adjusted p < 0.05 **and** b > c (a loss). If no rung qualifies: \"none through Q2_K-imml\". A later rung "
      "is not required to stay significant.")
    A("- **Rule R2 (secondary, effect size):** the first rung of the same ladder whose point estimate Δ ≤ −5 pts. "
      "No test is involved.")
    A("- **Stock Q4_K_M** (no imatrix) is reported separately, in the same Holm family.")
    A("- **Ranking:** for each model, the capabilities whose R1 rung is the earliest rung reached by any "
      "capability are \"first to fall\". Ties are listed, not broken. A model with no R1 rung has no first "
      "capability.")
    A(f"- **Per benchmark and per MGSM language (exploratory):** the same rules, but with uncorrected p (not in the "
      f"Holm family). With n = 30 per language, an exact McNemar test needs at least "
      f"{H.min_discordant_for_significance()} discordant items, all in one direction, to reach p < 0.05, so these "
      "rows have little power.")
    A("- **Noise floor:** the per-item flip rate of one GGUF on two backends: Qwen3.5 2B Q4_K_M-imml, Mac Metal vs "
      "Android CPU, on the common 810-item set (per capability). Of the three measured cross-backend pairs it is the "
      "only one that covers all four capabilities. A second floor, Mac Metal vs Mac CPU on all 450 maths items, is "
      "applied to all five models on the maths items each anchor pair has (450, 210 or 116; Table 9b); it is the "
      "closer floor for Gemma 4 E2B and Qwen3.5 4B, whose anchors ran on the Mac CPU. **Label rules (written in the W1 scripts, post hoc, not pre-registered; see provenance above):** "
      "(a) CI rule: a quantization flip rate (anchor vs version, same capability) is *above floor* when its Wilson "
      "95 % CI lies entirely above the floor's Wilson 95 % CI, *below floor* when entirely below, otherwise *within "
      "floor*; this is the fallback rule of `bench.flips.floor_summary`. (b) Paired rule, the primary rule of "
      "`bench.flips.floor_summary`: on the items shared with the floor pair, an exact McNemar test of items that "
      "flip only under quantization against items that flip only in the floor pair, Holm over the capabilities of "
      "the model × version pair; above / below at Holm p < 0.05, otherwise within. Both are reported. Non-overlap "
      "of two 95 % CIs is a strict criterion, so 'within floor' does not mean there is no quantization effect, and "
      "a flip rate is undirected: it is not a measure of accuracy loss. On Mac Metal one repeat of one file "
      f"(Qwen3.5 2B F16) gave {rep_all['flips']}/{rep_all['n']} maths flips (Table 12), so Metal-vs-Metal quantization "
      "flips (every anchor pair except Gemma 4 E2B and Qwen3.5 4B, whose anchors ran on the Mac CPU) are unlikely "
      "to be run-to-run noise on that backend, if the one F16 repeat is representative of other files and models. "
      "This is descriptive, not a test, and it was not tested for "
      "multiple choice or for the Android CPU, where sessions of the same file differ (Table 12b).")
    A("- **Flip:** an item scored right in one run and wrong in the other. **Identical text:** byte-identical "
      "`output_text`.\n")

    # ---------- Part 1
    A("## 2. Part 1 — What degrades first\n")
    A("### 2.1 First degrading rung per model × capability (lenient, common 810-item set)\n")
    rows = []
    for m in C.MODELS:
        for s in CAPS:
            f = F[("lenient", SUBSET, m, s)]
            d = f["recs"]
            cells = []
            for v in C.CORE_STEPS:
                r = d[v]
                star = "**" if (r["p_holm"] < 0.05) else ""
                cells.append(f"{star}{pts(r['delta'])}{star} ({r['b']}/{r['c']}; {fp(r['p_holm'])})")
            rows.append([C.MODEL_LABEL[m], CAP_NAME[s], d["Q4_K_M"]["n"],
                         f"{pc(d['Q4_K_M']['k_anchor'], d['Q4_K_M']['n'])}"] + cells
                        + [SHORT[f["r1"]], SHORT[f["r2"]]])
    A("**Table 1.** Δ vs anchor in pts (b/c; Holm p). Bold = Holm p < 0.05 (gain or loss).\n")
    A(C.md_table(["model", "capability", "n", "anchor acc %", "Q4_K_M (stock)", "Q4_K_M-imml", "Q3_K_M-imml",
                  "Q2_K-imml", "R1: first Holm-sig. loss", "R2: first Δ ≤ −5"], rows))
    A(f"\nSource: {src_acc} (anchor and version of each model; the exact files of every row are in "
      "`rq3_ladder_tests.csv`). Holm family = 16 tests per model (4 versions × 4 capabilities), lenient scoring, common "
      "810-item set. Gemma 4 E2B and Qwen3.5 4B anchors ran on the Mac CPU and their versions on Metal, so their "
      "discordant counts include the backend floor (Table 10). Δ CIs (Newcombe and bootstrap, seed "
      f"{C.SEED}, B = {C.BOOT}) are in `rq3_ladder_tests.csv` and Table 2.\n")

    A("**Table 2.** Effect sizes at the R1 rung (or at Q2_K-imml when R1 = none), lenient, common 810-item set.\n")
    rows = []
    for m in C.MODELS:
        for s in CAPS:
            f = F[("lenient", SUBSET, m, s)]
            v = f["r1"] or "Q2_K-imml"
            r = f["recs"][v]
            rows.append([C.MODEL_LABEL[m], CAP_NAME[s], v + ("" if f["r1"] else " (no R1 rung)"), r["n"],
                         f"{pc(r['k_anchor'], r['n'])} → {pc(r['k_variant'], r['n'])}",
                         fmt_ci(r["delta"], r["delta_ci_newcombe"]), fmt_ci(r["delta"], r["delta_ci_boot"]),
                         f"{r['b']}/{r['c']}", fp(r["p"]), fp(r["p_holm"])])
    A(C.md_table(["model", "capability", "rung", "n", "acc % anchor → version", "Δ pts [Newcombe 95 % CI]",
                  "Δ pts [bootstrap 95 % CI]", "b/c", "p", "Holm p"], rows))
    A(f"\nSource: as Table 1. Bootstrap = paired percentile bootstrap over items, B = {C.BOOT}, seed {C.SEED}.\n")
    ovr = []
    for m in C.MODELS:
        ovr.append([C.MODEL_LABEL[m]] + [f"{pts(OV[m][v]['delta'])} ({OV[m][v]['b']}/{OV[m][v]['c']}; "
                                         f"{fp(OV[m][v]['p'])})" for v in C.CORE_STEPS] + [OV[m]["Q4_K_M"]["n"]])
    A("Context, outside the Holm family: overall accuracy change vs the anchor on all common items (Δ pts; b/c; "
      "uncorrected p).\n")
    A(C.md_table(["model"] + [C.variant_label(v) for v in C.CORE_STEPS] + ["n"], ovr))
    A(f"\nSource: {src_acc}.\n")

    A("### 2.2 Which capability falls first (ranking)\n")
    rows = []
    for m in C.MODELS:
        order = sorted(CAPS, key=lambda s: H.IMATRIX_RUNGS.index(F[("lenient", SUBSET, m, s)]["r1"])
                       if F[("lenient", SUBSET, m, s)]["r1"] else 99)
        groups = collections.OrderedDict()
        for s in order:
            groups.setdefault(F[("lenient", SUBSET, m, s)]["r1"], []).append(CAP_NAME[s])
        txt = " → ".join(f"{' = '.join(g)} ({RUNG_SHORT[k]})" if k else f"[{', '.join(g)}: none]"
                         for k, g in groups.items())
        r2g = collections.OrderedDict()
        for s in sorted(CAPS, key=lambda s: H.IMATRIX_RUNGS.index(F[("lenient", SUBSET, m, s)]["r2"])
                        if F[("lenient", SUBSET, m, s)]["r2"] else 99):
            r2g.setdefault(F[("lenient", SUBSET, m, s)]["r2"], []).append(CAP_NAME[s])
        txt2 = " → ".join(f"{' = '.join(g)} ({RUNG_SHORT[k]})" if k else f"[{', '.join(g)}: none]"
                          for k, g in r2g.items())
        rows.append([C.MODEL_LABEL[m], txt, ", ".join(firstcaps[m]) or "none", txt2])
    A("**Table 3.** Order in which capabilities fall, per model (\" = \" marks a tie; rung in brackets).\n")
    A(C.md_table(["model", "R1 order (Holm-significant loss)", "first to fall (R1)", "R2 order (Δ ≤ −5 pts)"], rows))
    r2first = {}
    for m in C.MODELS:
        rs = [F[("lenient", SUBSET, m, s)]["r2"] for s in CAPS if F[("lenient", SUBSET, m, s)]["r2"]]
        fr = min(rs, key=H.IMATRIX_RUNGS.index) if rs else None
        r2first[m] = [CAP_NAME[s] for s in CAPS if fr and F[("lenient", SUBSET, m, s)]["r2"] == fr]
    cnt2 = collections.Counter(c for m in C.MODELS for c in r2first[m])
    uniq = collections.Counter(firstcaps[m][0] for m in C.MODELS if len(firstcaps[m]) == 1)
    rows = [[CAP_NAME[s], cnt[CAP_NAME[s]], uniq[CAP_NAME[s]], cnt2[CAP_NAME[s]]] for s in CAPS]
    rows.append(["no capability (no R1 rung)", len(none_models), "–", sum(1 for m in C.MODELS if not r2first[m])])
    A("\n**Table 4.** How often each capability is first to fall, across the 5 models.\n")
    A(C.md_table(["capability", "first to fall, R1 (ties counted for each)", "uniquely first, R1",
                  "first to fall, R2 (ties counted)"], rows))
    A(f"\nSource: Table 1. Models with no R1 rung: {', '.join(none_models) or 'none'}. Because MGSM belongs to both "
      "maths and multilingual, a maths/multilingual tie is expected whenever MGSM drives the maths loss.\n")

    A("### 2.3 Sensitivity to the scoring rule\n")
    rows = []
    for m in C.MODELS:
        for s in CAPS:
            r = [F[(rule, SUBSET, m, s)] for rule in C.RULES]
            stk = [x["stock"]["p_holm"] < 0.05 and x["stock"]["delta"] < 0 for x in r]
            rows.append([C.MODEL_LABEL[m], CAP_NAME[s]] + [f"{SHORT[x['r1']]} / {RUNG_SHORT[x['r2']]}" for x in r]
                        + ["same" if len({x["r1"] for x in r}) == 1 else "**differs**"]
                        + [" / ".join(fp(x["stock"]["p_holm"]) for x in r)
                           + ("" if len(set(stk)) == 1 else " **differs**")])
    A("**Table 5.** R1 rung / R2 rung under each scoring rule (common 810-item set; each rule its own Holm family). "
      "Last column: Holm p of stock Q4_K_M vs the anchor under lenient / strict / capped = wrong (same family); "
      "**differs** = Holm-significant loss under some rules only.\n")
    A(C.md_table(["model", "capability", "lenient", "strict", "capped = wrong", "R1 across rules",
                  "stock Q4_K_M Holm p (L / S / C)"], rows))
    A(f"\nSource: {src_acc}; `finish_reason` and `output_text` of each row. Capped multiple-choice rows (8-token "
      f"limit) across all Mac and Android accuracy runs: {MCCAP[0]} of {MCCAP[1]}, so knowledge and commonsense "
      "cannot change between rules; only maths and multilingual can.\n")

    A("### 2.4 Sensitivity to the item set (Llama 3.2 1B and Qwen3.5 2B, all 1,050 items)\n")
    rows = []
    for m in ["llama-3.2-1b-instruct", "qwen3.5-2b"]:
        for s in CAPS:
            f8, fa = F[("lenient", SUBSET, m, s)], F[("lenient", "ALL1050", m, s)]
            r = fa["recs"][fa["r1"] or "Q2_K-imml"]
            rows.append([C.MODEL_LABEL[m], CAP_NAME[s], r["n"], SHORT[f8["r1"]], SHORT[fa["r1"]],
                         f"{pts(r['delta'])} ({r['b']}/{r['c']}; Holm {fp(r['p_holm'])})", SHORT[fa["r2"]],
                         f"{pts(fa['stock']['delta'])} (Holm {fp(fa['stock']['p_holm'])})"])
    A("**Table 6.** R1 on the 810-item set vs on all 1,050 items (lenient; the 1,050-item set is its own 16-test "
      "Holm family).\n")
    A(C.md_table(["model", "capability", "n (1,050 set)", "R1, 810 set", "R1, 1,050 set",
                  "Δ at the 1,050 R1 rung (or Q2_K-imml)", "R2, 1,050 set", "stock Q4_K_M Δ, 1,050 set"], rows))
    A(f"\nSource: `results/quant/acc/mac-{{llama-3.2-1b-instruct,qwen3.5-2b}}-<variant>{{,-mc}}.jsonl`.\n")

    A("### 2.5 Per benchmark and per MGSM language (exploratory, uncorrected p)\n")
    strata = [f"bench:{b}" for b in C.BENCHMARKS] + [f"lang:{l}" for l in C.LANGS]
    rows = []
    for s in strata:
        row = [C.STRATUM_LABEL[s]]
        for m in C.MODELS:
            e = next(x for x in EX if x["model"] == m and x["stratum"] == s)
            if not e["n"]:
                row.append("n = 0 (not computable)")
                continue
            q2 = e["recs"]["Q2_K-imml"]
            row.append(f"{RUNG_SHORT[e['r1']]} / {RUNG_SHORT[e['r2']]} (n {e['n']}; Q2 {pts(q2['delta'])}, "
                       f"p {fp(q2['p'])})")
        rows.append(row)
    A("**Table 7.** First rung with an uncorrected-significant loss / first rung with Δ ≤ −5 pts; in brackets n and "
      "the Q2_K-imml Δ with its uncorrected p. Lenient, common 810-item set.\n")
    A(C.md_table(["stratum"] + [C.MODEL_LABEL[m] for m in C.MODELS], rows))
    A(f"\nSource: {src_acc}; all values per rung in `rq3_bench_lang_tests.csv`. GSM8K has n = 30 and each MGSM "
      "language n = 30 here (Qwen3.5 4B: ja 26, th/bn/sw 0 because its anchor stopped at 116/210 maths items). These "
      "rows are not Holm-corrected and have low power; use them to describe, not to rank.\n")

    A("### 2.6 Stock vs imatrix at Q4_K_M\n")
    rows = []
    for m in C.MODELS:
        for x in SVI[m]:
            rows.append([C.MODEL_LABEL[m], CAP_NAME[x["stratum"]], x["n"],
                         f"{pc(x['k_anchor'], x['n'])} → {pc(x['k_variant'], x['n'])}", f"{x['b']}/{x['c']}",
                         fmt_ci(x["delta"], x["delta_ci_newcombe"]), fp(x["p"]), fp(x["p_holm"])])
    A("**Table 8.** Q4_K_M stock → Q4_K_M-imml (b = stock-only-right, c = imatrix-only-right; Δ = imatrix − stock). "
      "Holm over the 4 capabilities within each model (a separate family of 4 tests per model). Lenient, common "
      "810-item set; both versions ran on Mac Metal.\n")
    A(C.md_table(["model", "capability", "n", "acc % stock → imatrix", "b/c", "Δ pts [Newcombe 95 % CI]", "p",
                  "Holm p (4 tests)"], rows))
    A(f"\nSource: `results/quant/acc/mac-<model>-Q4_K_M{{,-mc|-math30}}.jsonl` vs "
      "`…-Q4_K_M-imml{,-mc|-math30}.jsonl`.\n")
    _sig = [(m, x) for m in C.MODELS for x in SVI[m] if x["p_holm"] < 0.05]
    A("**Caveat.** " + IMML_CAVEAT + "; " + "; ".join(f"{C.MODEL_LABEL[m]}: " + cw_note(x) for m, x in _sig)
      + ". Capped = wrong counts a maths answer that hit the 512-token cap as wrong.\n")

    A("### 2.7 Quantization flips against the backend noise floor\n")
    A("**Table 9.** Share of items whose score flips between the anchor and each version (Wilson 95 % CI), the "
      "accuracy direction (b/c = anchor-only / version-only right) and two floor labels against the Android floor: "
      "CI = the conservative CI rule (fallback rule of `bench.flips.floor_summary`); P = the paired rule (primary "
      "rule of `bench.flips.floor_summary`: exact McNemar of quantization-only vs floor-only flips on shared items, "
      "Holm over the 4 capabilities of the model × version pair). Lenient, common 810-item set.\n")
    rows = [["**floor: Qwen3.5 2B Q4_K_M-imml, Mac Metal vs Android CPU**", ""]
            + [rate_cell(floor[s]["flips"], floor[s]["n"]) for s in CAPS]]
    for r in FL:
        rows.append([C.MODEL_LABEL[r["model"]], C.variant_label(r["variant"])]
                    + [f"{r['cells'][s]['flips']}/{r['cells'][s]['n']} = {pc(r['cells'][s]['flips'], r['cells'][s]['n'])} "
                       f"{ci_txt(r['cells'][s]['lo'], r['cells'][s]['hi'])}; b/c {r['cells'][s]['b']}/"
                       f"{r['cells'][s]['c']}; CI: **{r['cells'][s]['label']}**; P: {r['cells'][s]['paired']['q_only']}/"
                       f"{r['cells'][s]['paired']['f_only']}, Holm p {fp(r['cells'][s]['paired']['p_holm'])}, "
                       f"**{r['cells'][s]['plabel']}**"
                       for s in CAPS])
    A(C.md_table(["model", "version vs anchor", "knowledge", "commonsense", "maths", "multilingual"], rows))
    n_below_ci = sum(v for (s_, l), v in lab_ct.items() if l == "below floor")
    n_below_p = sum(v for (s_, l), v in plab_ct.items() if l == "below floor")
    assert all(r["model"] == "llama-3.2-1b-instruct" for r in FL for c in r["cells"].values()
               if "below floor" in (c["label"], c["plabel"])), "text says all below-floor cells are Llama 3.2 1B"
    lab_rows = [[CAP_NAME[s]] + [lab_ct[(s, l)] for l in ("above floor", "within floor", "below floor")]
                + [plab_ct[(s, l)] for l in ("above floor", "within floor", "below floor")] for s in CAPS]
    A("\nLabel counts over the 20 model × version pairs:\n")
    A(C.md_table(["capability", "CI rule: above", "CI rule: within", "CI rule: below", "paired rule: above",
                  "paired rule: within", "paired rule: below"], lab_rows))
    A(f"\nSources: floor = `results/quant/acc/mac-qwen3.5-2b-Q4_K_M-imml{{,-mc}}.jsonl` vs "
      f"`results/quant/acc/android-qwen3.5-2b-Q4_K_M-imml-{{mc,math30}}.jsonl`; quantization pairs = {src_acc}. "
      "How to read it. (1) A flip rate counts changes in both directions, so it says nothing about accuracy loss; the "
      "b/c split and the McNemar tests of Part 1 measure loss. A large, one-sided loss can sit 'within floor' (e.g. "
      "Phi-4-mini Q2_K-imml maths is within this Android floor but above the Mac CPU floor, Table 9b). (2) Flip rates are limited by base accuracy (a model that gets few items right "
      "has few items to lose), so applying one Qwen3.5 2B floor to Llama 3.2 1B (maths accuracy about 18 %) or "
      f"Qwen3.5 4B (about 80 %) is only indicative; the below-floor cells (all Llama 3.2 1B: {n_below_ci} under the "
      f"CI rule, {n_below_p} under the paired rule) are consistent with this. "
      "(3) The paired rule pairs each item's quantization flip with the same item's floor flip; for models other "
      "than Qwen3.5 2B this pairs different models on the same items and is only indicative. (4) The floor is "
      "measured on one model and one file in one Android session (finding 6); the other models' backend floors on "
      "multiple choice and maths are only spot-checked on 30 items (Table 15). For Gemma 4 E2B and Qwen3.5 4B the "
      "anchor ran on the Mac CPU, so their 'quantization' flips also contain a backend change. The frozen tool's own "
      f"report (`python -m bench.flips report --floor … --quant …`, Qwen3.5 2B) is in `{cli[0]}`; its strata use the "
      "rows' own `capability` field, where math = GSM8K only, and its Holm family is all strata of a pair, so its "
      "rows differ from this table's maths.\n")
    A("**Table 9b.** Second floor: the same GGUF (Qwen3.5 2B Q4_K_M-imml) on Mac Metal vs Mac CPU, all 450 maths "
      "items, applied to all five models on the maths items each anchor pair has (n per cell: 450 / 300 for Llama "
      "3.2 1B and Qwen3.5 2B; 210 / 180 for Gemma 4 E2B and Phi-4-mini; 116 / 86 for Qwen3.5 4B; all inside the "
      "floor's 450). The CI rule compares each cell's rate with the floor's 450-item rate; the paired rule uses the "
      "cell's items. Same columns and rules as Table 9; the paired rule's Holm family = the 2 strata of the model × "
      "version pair. For Gemma 4 E2B and Qwen3.5 4B (Mac CPU anchors) this is the closer floor.\n")
    rows = [["**floor: Qwen3.5 2B Q4_K_M-imml, Mac Metal vs Mac CPU**", ""]
            + [rate_cell(MCF[s]["flips"], MCF[s]["n"]) for s in MACCPU_STRATA]]
    for r in MCR:
        rows.append([C.MODEL_LABEL[r["model"]], C.variant_label(r["variant"])]
                    + [f"{c['flips']}/{c['n']} = {pc(c['flips'], c['n'])} {ci_txt(*c['ci'])}; b/c {c['b']}/{c['c']}; "
                       f"CI: **{c['label']}**; P: {c['paired']['q_only']}/{c['paired']['f_only']}, Holm p "
                       f"{fp(c['paired']['p_holm'])}, **{c['plabel']}**"
                       for c in (r["cells"][s] for s in MACCPU_STRATA)])
    A(C.md_table(["model", "version vs anchor", "maths (floor n = 450)", "multilingual (floor n = 300)"], rows))
    mc_lab = collections.Counter((s, c["label"]) for r in MCR for s, c in r["cells"].items())
    mc_plab = collections.Counter((s, c["plabel"].replace(" (CI rule)", "")) for r in MCR for s, c in r["cells"].items())
    A("\nLabel counts over the 20 model × version pairs (Mac CPU floor):\n")
    A(C.md_table(["capability", "CI rule: above", "CI rule: within", "CI rule: below", "paired rule: above",
                  "paired rule: within", "paired rule: below"],
                 [[CAP_NAME[s]] + [mc_lab[(s, l)] for l in ("above floor", "within floor", "below floor")]
                  + [mc_plab[(s, l)] for l in ("above floor", "within floor", "below floor")] for s in MACCPU_STRATA]))
    A("\nSources: floor = `results/quant/acc/mac-qwen3.5-2b-Q4_K_M-imml.jsonl` vs "
      "`results/quant/acc/mac-qwen3.5-2b-Q4_K_M-imml-cpu.jsonl`; quantization pairs = "
      "`results/quant/acc/mac-<model>-<version>{,-math30}.jsonl` (anchor and version; Gemma 4 E2B and Qwen3.5 4B anchors "
      "= `mac-<model>-Q8_0-cpu{,-math30}.jsonl`). Values also in "
      "`rq3_noise_floor_labels.csv` (floor = mac_cpu_450).\n")

    A(f"![Figure RQ3.1]({os.path.relpath(figs['first'][0], OUT)})\n")
    A(f"**Figure RQ3.1:** For each model (rows) and capability (columns), the first imatrix rung (Q4_K_M-imml → "
      "Q3_K_M-imml → Q2_K-imml) whose accuracy loss against the model's anchor is Holm-significant (rule R1; darker = "
      "earlier; grey = none through Q2_K-imml), with Δ (pts) and Holm p at that rung; the second line gives the first "
      "rung with Δ ≤ −5 pts (R2) and the stock Q4_K_M Δ with its Holm verdict. Lenient scoring, common 810-item set; "
      "n per capability: knowledge 200, commonsense 400, maths 210 (Qwen3.5 4B 116), multilingual 180 (Qwen3.5 4B 86). "
      f"Source: {src_acc}; values in `rq3_ladder_tests.csv`. Files: `results/figures/final/fig_rq3_first_degrade.png` "
      "and `.pdf`.\n")
    A(f"![Figure RQ3.2]({os.path.relpath(figs['floor'][0], OUT)})\n")
    A("**Figure RQ3.2:** Share of items whose score flips (dots; bars = Wilson 95 % CI), per capability. Top block "
      "(black): the same GGUF on two backends/devices or repeated (Qwen3.5 2B, except the last row, which pools the "
      "one unplugged Q4_K_M-imml Android app run per model vs the Mac Metal run of the same file; "
      + "; ".join(f"{h['label']}: " + ", ".join(f"{CAP_NAME[s]} n = {h['cells'][s][1]}" for s in CAPS if s in h['cells'] and h['cells'][s][1])
                  for h in hw)
      + "). Lower block: each quantized version against its model's anchor on the Mac (colour = model, marker = "
      "version), n as in Table 9. Grey band and line = the floor (Mac Metal vs Android CPU) and its Wilson CI. "
      "The band is the Android floor under the CI rule only. Against the 450-item Mac CPU floor (Table 9b), or under "
      "the paired rule of `bench.flips`, some verdicts differ (e.g. Qwen3.5 2B Q3_K_M-imml and Q2_K-imml maths are "
      "above the Mac CPU floor under both rules). The 'Mac Metal vs Mac CPU' row uses the 210 maths items of the "
      "common 810-item set, not the 450 of Table 9b. "
      f"Sources: Table 9 and Tables 10–12, 15. Files: `results/figures/final/fig_rq3_noise_floor.png` and `.pdf`.\n")

    # ---------- Part 2
    A("## 3. Part 2 — Cross-device consistency\n")
    A("### 3.1 One GGUF on four device/backend combinations (Qwen3.5 2B Q4_K_M-imml)\n")
    A("Runs (sha256 `0f8c01e36b0a`): iPhone 16 Pro Metal (FYP Bench app, 810 items, resumed once: accuracy valid) = "
      f"`{D_SRC['iph']}`; Mac M1 Metal = `results/quant/acc/mac-qwen3.5-2b-Q4_K_M-imml{{,-mc}}.jsonl`; Mac M1 CPU "
      "(maths only, 450 items) = `results/quant/acc/mac-qwen3.5-2b-Q4_K_M-imml-cpu.jsonl`; OUKITEL C51 CPU (810 "
      "items) = `results/quant/acc/android-qwen3.5-2b-Q4_K_M-imml-{mc,math30}.jsonl`. All pairs on the common "
      "810-item set.\n")
    rows = []
    for x in xd:
        if x["a"] == "iph" and x["b"] in ("an", "mc"):
            continue  # identical in score to the Mac Metal pairs (iPhone = Mac Metal on every item); kept in the CSV
        if x["stratum"] not in ("overall", "cap:knowledge", "cap:commonsense", "cap:maths", "cap:multilingual",
                                "bench:gsm8k") and not x["stratum"].startswith("lang:"):
            continue
        rows.append([f"{x['A']} vs {x['B']}", C.STRATUM_LABEL[x["stratum"]], x["n"],
                     f"{x['same_text']} ({pc(x['same_text'], x['n'])} %)", rate_cell(x["flips"], x["n"]),
                     f"{x['a_only']}/{x['b_only']}", f"{pc(x['k_a'], x['n'])} / {pc(x['k_b'], x['n'])}", fp(x["p"])])
    A("**Table 10.** Same-file pairs per stratum: identical texts, score flips (Wilson 95 % CI), A-only/B-only right, "
      "accuracy A / B, exact McNemar p (uncorrected).\n")
    A(C.md_table(["pair (A vs B)", "stratum", "n", "identical text", "flips = % [95 % CI]", "A-only/B-only",
                  "acc % A / B", "p"], rows))
    A("\nSources: the four runs listed above. iPhone vs Android CPU and iPhone vs Mac CPU are in "
      "`rq3_xdevice_pairs.csv`; because iPhone = Mac Metal on every item score, their score flips equal those of the "
      "Mac Metal pairs (their identical-text counts differ slightly). Mac CPU has maths items only, so its 'overall' "
      "row equals its maths row. p values are "
      "uncorrected; with no Holm correction a difference is easier to detect, so 'no detectable difference' here is "
      "the conservative reading.\n")
    rows = [[f"Mac Metal vs Mac CPU (450 maths items)", C.STRATUM_LABEL[x["stratum"]], x["n"],
             f"{x['same_text']} ({pc(x['same_text'], x['n'])} %)", rate_cell(x["flips"], x["n"]),
             f"{x['a_only']}/{x['b_only']}", f"{pc(x['k_a'], x['n'])} / {pc(x['k_b'], x['n'])}", fp(x["p"])]
            for x in xd_full]
    A("**Table 10b.** Mac Metal vs Mac CPU on all 450 maths items (the larger set both runs completed).\n")
    A(C.md_table(["pair", "stratum", "n", "identical text", "flips = % [95 % CI]", "A-only/B-only", "acc % A / B",
                  "p"], rows))
    A("\nSource: `results/quant/acc/mac-qwen3.5-2b-Q4_K_M-imml.jsonl` vs `…-Q4_K_M-imml-cpu.jsonl`.\n")
    rows = []
    for r in dacc:
        vs = r["vs_mac"]
        rows.append([r["device"], C.STRATUM_LABEL[r["stratum"]], f"{r['k']}/{r['n']}", C.acc_cell(r),
                     "–" if vs is None else f"{vs['a_only'] if vs['a'] == 'mm' else vs['b_only']}/"
                                            f"{vs['b_only'] if vs['a'] == 'mm' else vs['a_only']}",
                     "–" if vs is None else fp(vs["p"])])
    A("**Table 11.** Aggregate accuracy per device (Wilson 95 % CI) and the paired McNemar test against Mac Metal "
      "(b = Mac-Metal-only-right, c = device-only-right; uncorrected p). Lenient, common 810-item set (Mac CPU: maths "
      "items only).\n")
    A(C.md_table(["device / backend", "stratum", "k/n", "accuracy % [95 % CI]", "b/c vs Mac Metal", "p"], rows))
    A("\nSources: as Table 10.\n")
    A(f"![Figure RQ3.3]({os.path.relpath(figs['device'][0], OUT)})\n")
    A("**Figure RQ3.3:** Accuracy (%, Wilson 95 % CI) of one GGUF (Qwen3.5 2B Q4_K_M-imml, sha256 0f8c01e36b0a) on "
      "iPhone 16 Pro Metal (app), Mac M1 Metal, OUKITEL C51 CPU and Mac M1 CPU, per stratum of the common 810-item "
      "set (n: overall 810, knowledge 200, commonsense 400, maths 210, multilingual 180; Mac CPU has maths items "
      "only). Filled markers = Metal, open = CPU. Sources: as Table 11; data `rq3_device_accuracy.csv`. Files: "
      "`results/figures/final/fig_rq3_device_agreement.png` and `.pdf`.\n")

    A("### 3.2 Same file, same backend, repeated\n")
    rows = [[C.STRATUM_LABEL[x["stratum"]], x["n"], f"{x['same_text']}/{x['n']}", f"{x['same_tokens']}/{x['n']}",
             rate_cell(x["flips"], x["n"]), f"{pc(x['k_a'], x['n'])} / {pc(x['k_b'], x['n'])}"] for x in rep]
    A("**Table 12.** Qwen3.5 2B F16 (sha256 d6b8d943bbce) run twice on Mac Metal (maths items only).\n")
    A(C.md_table(["stratum", "n", "identical text", "identical token counts", "flips = % [95 % CI]",
                  "acc % run 1 / run 2"], rows))
    A("\nSource: `results/quant/acc/mac-qwen3.5-2b-F16.jsonl` vs `results/quant/acc/mac-qwen3.5-2b-F16-rep.jsonl`. "
      "This repeat is of the F16 file, not of Q4_K_M-imml.\n")
    rows = []
    for x in SDR:
        rows.append([x["device"], C.MODEL_LABEL[x["model"]], x["sha"], x["A"], x["B"], x["n"],
                     f"{x['same_text']}/{x['n']}", f"{x['same_tokens']}/{x['n']}", f"{x['ma_same']}/{x['ma_n']}",
                     f"{x['flips']} ({x['a_only']}/{x['b_only']})", f"{x['ma_flips']}/{x['ma_n']}"])
    A("**Table 12b.** Every pair of runs of the same GGUF (sha256) on the same device and backend, from any source "
      "(harness accuracy run on the Mac or through `adb` on the phone, FYP Bench app run, llama-server reference), "
      "on their common items (pairs with ≥ 10 common items). Flips: total (A-only/B-only right).\n")
    A(C.md_table(["device / backend", "model", "sha256[:12]", "run A", "run B", "common", "identical text",
                  "identical tokens", "identical maths texts", "score flips", "maths flips"], rows))
    A("\nSources: `results/quant/acc/*.jsonl`, `results/raw/<run id>.jsonl`, `results/raw/ref-*.jsonl` as named. "
      "The harness Android run (`results/quant/acc/android-qwen3.5-2b-Q4_K_M-imml-{mc,math30}.jsonl`, written "
      "2026-12-01/02 by `scripts/overnight_android.sh` with engine arguments `-c 4096 -t 8 --jinja --cache-ram 0`, "
      "build `b1-5e03bdd`) is the only same-device pair family that is not text-identical; the app runs report build "
      "`b11434-5e03bdd87` and the llama-server reference also reports `b1-5e03bdd` and matches the app. Prompt token "
      "counts are equal in every pair, so the prompts are the same. Why that session differs is not recorded; no "
      "model can be run to test it.\n")

    A("### 3.3 App vs llama-server on the same phone\n")
    rows = []
    for p in par:
        rows.append([("★ " if p["designated"] else "") + p["rid"], p["platform"], C.MODEL_LABEL[p["model"]],
                     p["variant"], p["sha"], f"`{p['ref']}`", p["n"], f"{p['same_text']}/{p['n']}",
                     f"{p['same_tokens']}/{p['n']}", p["flips"],
                     "identical" if p["same_text"] == p["n"] and p["same_tokens"] == p["n"] else "**differs**"])
    A("**Table 13.** Every app run paired with the llama-server reference of the same GGUF on the same phone "
      "(★ = the designated parity pair of that phone × model). Counts on the common items; the bench.parity "
      "`compare()` counts were checked equal to this script's.\n")
    A(C.md_table(["app run (`results/raw/<id>.jsonl`)", "phone", "model", "version", "sha256[:12]", "reference",
                  "common items", "identical text", "identical tokens", "score flips", "verdict"], rows))
    diff = [p for p in par if not (p["same_text"] == p["n"] and p["same_tokens"] == p["n"])]
    A("\nSources: `results/raw/<app run>.jsonl` and the reference named in each row. Designated pairs identical: "
      f"{des_ident}/{len(des)}. Non-identical pairs: "
      + ("; ".join(f"{p['rid']} ({p['n'] - p['same_text']} texts differ, {p['flips']} score flips; resumed run = "
                   f"{'yes' if p['resumes'] else 'no'})" for p in diff) or "none")
      + ". The Android Llama 3.2 1B pair ran without `--cache-ram 0` (handoff F5). The Llama pairs on both phones "
      "use the bartowski spike file (sha256 6f85a640a97c), not the ladder file. bench.flips parity report: "
      f"`{cli[1]}`.\n")

    A("### 3.4 iPhone ladder runs vs the Mac on the same 30 items (accuracy identity, F1)\n")
    rows = []
    for x in ios:
        if not x["ladder"]:
            continue
        if not x.get("n"):
            rows.append([x["rid"], C.MODEL_LABEL[x["model"]], x["variant"], x["sha"], x["comparator"], "–", "–", "–",
                         "–", "not computable"])
            continue
        rows.append([x["rid"], C.MODEL_LABEL[x["model"]], x["variant"], x["sha"], x["comparator"], x["n"],
                     f"{x['same_text']}/{x['n']}", f"{x['mc_flips']}/{x['mc_n']}", f"{x['ma_flips']}/{x['ma_n']}",
                     f"{x['a_only']}/{x['b_only']}" + (" (cross-backend)" if x.get("cross_backend") else "")])
    A("**Table 14.** The 25 iPhone ladder runs (5 models × 5 versions, 30 items each) vs the Mac run of the same GGUF "
      "(sha256 match) on their common items. A-only = iPhone-only-right, B-only = Mac-only-right.\n")
    A(C.md_table(["iPhone run (`results/raw/<id>.jsonl`)", "model", "version", "sha256[:12]", "Mac comparator",
                  "common", "identical text", "MC flips / n", "maths flips / n", "A-only/B-only"], rows))
    nocomp = [x for x in ladder_ios if not x.get("n")]
    xb = [x for x in ladder_ios if x.get("cross_backend")]
    rows = []
    for x in ios:
        if x["ladder"] or not x.get("n"):
            continue
        rows.append([x["rid"], x["role"], C.MODEL_LABEL[x["model"]], x["variant"], x["comparator"], x["n"],
                     f"{x['same_text']}/{x['n']}", x["flips"]])
    A(f"\nMetal vs Metal ladder runs: {len(lad_metal)}, {lad_flips} flips in {lad_n} items, {lad_same}/{lad_n} "
      f"identical texts. Not computable: {len(nocomp)} runs ("
      + ", ".join(f"{C.MODEL_LABEL[x['model']]} {x['variant']}" for x in nocomp)
      + ": no Mac run of these Q8_0 files exists). Cross-backend (Mac CPU anchor file): "
      + ", ".join(f"{C.MODEL_LABEL[x['model']]} {x['variant']} {x['flips']}/{x['n']} flips" for x in xb)
      + f". Other iPhone runs with a Mac run of the same GGUF:\n")
    A(C.md_table(["iPhone run", "role", "model", "version", "Mac comparator", "common", "identical text", "flips"],
                 rows))
    A(f"\nAll iPhone-vs-Mac-Metal same-file pairs together: {len(metal_ios)} pairs, {tot_flips} flips in {tot_n} "
      f"items, {tot_same}/{tot_n} ({pc(tot_same, tot_n)} %) identical texts. Flipping pairs: "
      + ("; ".join(f"`results/raw/{x['rid']}.jsonl` ({x['a_only']}/{x['b_only']})" for x in metal_ios if x["flips"])
         or "none")
      + f". Sources: `results/raw/2026*-ios-*.jsonl`, {src_acc}; bench.flips report `{cli[2]}`.\n")

    A("### 3.5 Android app runs vs Mac Metal on 30 items, all five models\n")
    rows = []
    pool = collections.Counter()
    for x in andr:
        if not x.get("n"):
            rows.append([x["rid"], C.MODEL_LABEL[x["model"]], x["variant"], x["mode"], x["comparator"]] + ["–"] * 6)
            continue
        per = x["per"]
        rows.append([x["rid"], C.MODEL_LABEL[x["model"]], x["variant"], x["mode"], x["n"],
                     f"{x['same_text']}/{x['n']}"]
                    + [f"{per[s]['flips']}/{per[s]['n']}" for s in CAPS] + [f"{x['a_only']}/{x['b_only']}"])
    A("**Table 15.** Every Android app run (OUKITEL C51 CPU, 30 items) vs the Mac Metal run of the same GGUF. A-only = "
      "Mac-only-right, B-only = Android-only-right.\n")
    A(C.md_table(["Android run (`results/raw/<id>.jsonl`)", "model", "version", "mode", "common", "identical text",
                  "knowledge flips", "commonsense flips", "maths flips", "multilingual flips", "A-only/B-only"], rows))
    imml = [x for x in andr if x.get("n") and x["variant"] == "Q4_K_M-imml" and x["mode"] == "unplugged"]
    for x in imml:
        for s in CAPS:
            pool[(s, "k")] += x["per"][s]["flips"]
            pool[(s, "n")] += x["per"][s]["n"]
    SUMMARY["android_app_vs_mac_pooled_imml_unplugged"] = {CAP_NAME[s]: dict(flips=pool[(s, "k")], n=pool[(s, "n")])
                                                          for s in CAPS}
    A("\nPooled over the one unplugged Q4_K_M-imml run per model ("
      + ", ".join(C.MODEL_LABEL[x["model"]] for x in imml) + "): "
      + "; ".join(f"{CAP_NAME[s]} {rate_cell(pool[(s, 'k')], pool[(s, 'n')])}" for s in CAPS)
      + ". Each model contributes the same 30 items, so pooled items are not independent across models. Sources: "
        f"`results/raw/<run>.jsonl`, {src_acc}.\n")
    A(f"For scale, on the same {len(SMK['ma_ids'])} maths items: the Qwen3.5 2B harness Android run vs Mac Metal "
      f"flips {SMK['dev']['flips']}/{SMK['dev']['n']} (vs "
      f"{rate_cell(floor['cap:maths']['flips'], floor['cap:maths']['n'])} % on all 210 maths items), and each "
      f"model's anchor vs Q4_K_M-imml on the Mac flips: "
      + ", ".join(f"{C.MODEL_LABEL[m]} {SMK['quant'][m]['b'] + SMK['quant'][m]['c']}/{SMK['quant'][m]['n']}"
                  for m in C.MODELS)
      + ". So the 30-item checks show that the Android CPU changes texts for every model, but they cannot "
        "estimate the size of the backend floor for the other four models. Source: `rq3_android_app_vs_mac.csv`, the files above.\n")

    # ---------- checks and limitations
    A("## 4. Data checks\n")
    A(f"- Re-scoring every row used here with the frozen `bench/score.py` reproduced the stored `correct` field and "
      f"the parsed answer: {chk['rows']} rows ({chk['acc_runs']} Mac/Android accuracy runs, {chk['app_runs']} app "
      f"runs, {chk['refs']} llama-server references), {chk['rescore_bad']} mismatches; item metadata (benchmark, "
      f"language) disagreements with `data/items/*.jsonl`: {chk['meta_bad']}.")
    A(f"- Incomplete runs among those used: {', '.join(chk['incomplete']) or 'none'} (the Qwen3.5 4B anchor, 716/810 "
      "items; every comparison uses common items only).")
    A(f"- The four requested device pairs were recomputed with the frozen `bench.flips` functions (`Run`, "
      f"`merge_runs`, `pair_stats`); n, flips, A-only/B-only and identical texts agree ({ctx['xcheck']} pairs). The "
      f"bench.flips CLI reports are `{cli[0]}`, `{cli[1]}` and `{cli[2]}` (bootstrap 2,000, seed {C.SEED}).")
    A("- Not used: the Android Qwen3.5 2B Q2_K-imml cross-device run (`results/quant/acc/android-qwen3.5-2b-Q2_K-imml-"
      "math30.jsonl`, 9/210 items; incomplete, excluded) and the Q2_K-imkn run (54/450).\n")

    A("## Limitations of this section\n")
    A("- **One file carries the cross-device result.** The 810-item backend comparison is one model and one GGUF "
      "(Qwen3.5 2B Q4_K_M-imml). The other four models are checked only on 30 items (9 MC, 21 maths), so their "
      "backend floors have wide CIs (Table 15).")
    A("- **The floor labels depend on the rule and the floor.** 'Within floor' under the CI rule requires overlapping "
      "95 % CIs, a strict criterion; it does not show that quantization has no effect. The paired rule and the Mac "
      "CPU floor give different verdicts (Tables 9, 9b). The floor comes from one Qwen3.5 2B file in one Android "
      "session and is applied to all models, whose flip rates are bounded by different base accuracies.")
    A("- **Two anchors ran on another backend.** Gemma 4 E2B and Qwen3.5 4B anchors ran on the Mac CPU and their "
      "versions on Metal, so their paired tests mix quantization and backend noise. The one file run on both Mac "
      f"backends scored {pc(mm_mc_450['k_b'], mm_mc_450['n'])} % on the CPU vs {pc(mm_mc_450['k_a'], mm_mc_450['n'])} % "
      f"on Metal over {mm_mc_450['n']} maths items (b/c {mm_mc_450['a_only']}/{mm_mc_450['b_only']}, p "
      f"{fp(mm_mc_450['p'])}; Table 10b): no detectable difference, but a CPU deficit of a few points cannot be "
      "excluded, and it would bias these two models' maths Δ toward smaller losses.")
    A("- **Qwen3.5 4B maths is partial.** Its anchor has 116/210 maths items and no Thai, Bengali or Swahili, so its "
      "maths and multilingual tests have less power (n = 116 and 86), and its per-language rows for th/bn/sw are not "
      "computable.")
    A("- **Small strata.** GSM8K (n = 30) and each MGSM language (n = 30) in the 810-item set have little power; "
      "per-language results are exploratory and uncorrected. A rung with no detectable loss is not evidence of no "
      "loss.")
    A("- **Rule dependence.** 'First rung' depends on the chosen ladder (three imatrix rungs), α = 0.05, the Holm "
      "family and sample size; capabilities with more items (commonsense, n = 400) reach significance at smaller Δ "
      "than knowledge (n = 200) or multilingual (n = 180). R2 (Δ ≤ −5 pts) is given to separate effect size from "
      "power.")
    A("- **Maths ⊃ multilingual.** MGSM items are in both capabilities, so their R1 rungs are correlated and a tie "
      "between them is partly by construction.")
    A("- **The 512-token cap.** Maths answers are often cut at 512 tokens; Table 5 shows R1 under the strict and "
      "capped = wrong rules.")
    A("- **Phones' own accuracy.** The phones' 30-item accuracy is an identity check, not a capability result "
      "(a 30-item Wilson CI is about ±17 pts). Two iPhone Q8_0 rungs (Llama 3.2 1B, Qwen3.5 2B) have no Mac run of "
      "the same file, so their identity could not be checked.")
    A("- **Resumed runs.** The 810-item iPhone run and three 30-item iPhone runs were resumed after an interruption; "
      "their accuracy is valid (the interrupted item was re-run) but they are not timing evidence.\n")
    return "\n".join(L)


def fmt_ci(d, ci):
    return f"{pts(d)} [{pts(ci[0])}, {pts(ci[1])}]"


D_SRC = {}


# ============================================================ CSV / JSON

def write_tables(ctx):
    T = ctx["T"]
    hdr = ["rule", "item_set", "model", "anchor", "variant", "stratum", "n", "k_anchor", "k_variant", "acc_anchor_pct",
           "acc_variant_pct", "b_anchor_only", "c_variant_only", "delta_pts", "newcombe_lo", "newcombe_hi", "boot_lo",
           "boot_hi", "p_mcnemar", "p_holm", "holm_m", "flips", "flip_pct", "flip_lo", "flip_hi", "sources"]
    rows = []
    for (rule, subset, m), recs in T.items():
        for r in recs:
            bl, bh = r["delta_ci_boot"]
            rows.append([rule, subset, m, r["anchor"], r["variant"], r["stratum"], r["n"], r["k_anchor"],
                         r["k_variant"], round(100 * r["acc_anchor"], 2), round(100 * r["acc_variant"], 2), r["b"],
                         r["c"], round(100 * r["delta"], 2), round(100 * r["delta_ci_newcombe"][0], 2),
                         round(100 * r["delta_ci_newcombe"][1], 2),
                         "" if np.isnan(bl) else round(100 * bl, 2), "" if np.isnan(bh) else round(100 * bh, 2),
                         r["p"], r["p_holm"], r["holm_m"], r["flip"]["flips"], round(100 * r["flip"]["rate"], 2),
                         round(100 * r["flip"]["ci"][0], 2), round(100 * r["flip"]["ci"][1], 2),
                         ";".join(r["source"]),
                         ("bootstrap degenerate (no discordant pairs): use the Newcombe CI" if r["n"] and r["b"] + r["c"] == 0 and not np.isnan(bl) else "")])
    out = [C.write_csv(os.path.join(OUT, "rq3_ladder_tests.csv"), *C.with_ci_test_flag(hdr + ["boot_note"], rows,
                                                                                        "p_mcnemar"))]
    F = ctx["F"]
    # W3a (M6): the R0 columns are appended after the W1 columns, which are unchanged
    rows = [[rule, subset, m, s, f["r1"] or "none", f["r2"] or "none", round(100 * f["stock"]["delta"], 2),
             f["stock"]["p_holm"], f["r0"] or "none", f["r0s"] or "none", "+".join(f["r0s_files"])]
            for (rule, subset, m, s), f in F.items()]
    out.append(C.write_csv(os.path.join(OUT, "rq3_first_degrade.csv"),
                           ["rule", "item_set", "model", "capability", "R1_first_holm_sig_loss", "R2_first_delta_le_-5",
                            "stock_Q4_K_M_delta_pts", "stock_Q4_K_M_p_holm", "R0_first_delta_le_-5_and_ci_hi_lt_0",
                            "R0_incl_stock_first_rung", "R0_incl_stock_files_at_rung"], rows))
    rows = []
    for e in ctx["EX"]:
        for v, r in e["recs"].items():
            rows.append([e["model"], e["stratum"], v, r["n"], r["k_anchor"], r["k_variant"], r["b"], r["c"],
                         round(100 * r["delta"], 2) if r["n"] else "", r["p"], e["r1"] or "none", e["r2"] or "none",
                         ";".join(r["source"])])
    out.append(C.write_csv(os.path.join(OUT, "rq3_bench_lang_tests.csv"),
                           ["model", "stratum", "variant", "n", "k_anchor", "k_variant", "b", "c", "delta_pts",
                            "p_uncorrected", "first_raw_sig_loss", "first_delta_le_-5", "sources"], rows))
    rows = []
    for m, recs in ctx["SVI"].items():
        for x in recs:
            rows.append([m, x["stratum"], x["n"], x["k_anchor"], x["k_variant"], x["b"], x["c"],
                         round(100 * x["delta"], 2), round(100 * x["delta_ci_newcombe"][0], 2),
                         round(100 * x["delta_ci_newcombe"][1], 2), round(100 * x["delta_ci_boot"][0], 2),
                         round(100 * x["delta_ci_boot"][1], 2), x["p"], x["p_holm"],
                         x["cw"]["n"], x["cw"]["b"], x["cw"]["c"], round(100 * x["cw"]["delta"], 2), x["cw"]["p"],
                         x["cw"]["p_holm"], ";".join(x["source"])])
    # cw_* = the same 810-set test under capped = wrong, Holm over the 4 capabilities (W1 fix R3-S3 / R3-SF1)
    out.append(C.write_csv(os.path.join(OUT, "rq3_stock_vs_imatrix.csv"), *C.with_ci_test_flag(
                           ["model", "stratum", "n", "k_stock", "k_imml", "b_stock_only", "c_imml_only",
                            "delta_pts", "newcombe_lo", "newcombe_hi", "boot_lo", "boot_hi", "p", "p_holm_4",
                            "cw_n", "cw_b_stock_only", "cw_c_imml_only", "cw_delta_pts", "cw_p", "cw_p_holm_4",
                            "sources"], rows, "p")))
    rows = []
    for r in ctx["FL"]:
        for s, c in r["cells"].items():
            f = ctx["floor"][s]
            pr = c["paired"]
            rows.append(["android_cpu_810", r["model"], r["variant"], s, c["flips"], c["n"], c["b"], c["c"],
                         round(100 * c["lo"], 2), round(100 * c["hi"], 2), f["flips"], f["n"], c["label"], pr["n"],
                         pr["q_only"], pr["f_only"], pr["both"], pr["p"], pr["p_holm"], c["plabel"]])
    for r in ctx["MCR"]:
        for s, c in r["cells"].items():
            f = ctx["MCF"][s]
            pr = c["paired"]
            rows.append(["mac_cpu_450", r["model"], r["variant"], s, c["flips"], c["n"], c["b"], c["c"],
                         round(100 * c["ci"][0], 2), round(100 * c["ci"][1], 2), f["flips"], f["n"], c["label"],
                         pr["n"], pr["q_only"], pr["f_only"], pr["both"], pr["p"], pr["p_holm"], c["plabel"]])
    out.append(C.write_csv(os.path.join(OUT, "rq3_noise_floor_labels.csv"),
                           ["floor", "model", "variant_vs_anchor", "stratum", "flips", "n", "b_anchor_only",
                            "c_variant_only", "flip_lo_pct", "flip_hi_pct", "floor_flips", "floor_n", "label",
                            "paired_n", "quant_only", "floor_only", "both", "paired_p", "paired_p_holm",
                            "paired_label"], rows))
    rows = []
    for x in ctx["xd"] + ctx["xd_full"]:
        rows.append([x["A"], x["B"], x["subset"], x["stratum"], x["n"], x["same_text"], x["same_tokens"],
                     x["prompt_mismatch"], x["flips"], round(100 * x["flip_rate"], 2), round(100 * x["flip_ci"][0], 2),
                     round(100 * x["flip_ci"][1], 2), x["a_only"], x["b_only"], x["k_a"], x["k_b"], x["p"],
                     ";".join(x["source"])])
    for x in ctx["rep"]:
        rows.append(["Mac Metal F16", "Mac Metal F16 (repeat)", "all", x["stratum"], x["n"], x["same_text"],
                     x["same_tokens"], x["prompt_mismatch"], x["flips"], round(100 * x["flip_rate"], 2),
                     round(100 * x["flip_ci"][0], 2), round(100 * x["flip_ci"][1], 2), x["a_only"], x["b_only"],
                     x["k_a"], x["k_b"], x["p"], ";".join(x["source"])])
    out.append(C.write_csv(os.path.join(OUT, "rq3_xdevice_pairs.csv"),
                           ["A", "B", "item_set", "stratum", "n", "identical_text", "identical_tokens",
                            "prompt_token_mismatch", "flips", "flip_pct", "flip_lo", "flip_hi", "A_only", "B_only",
                            "k_A", "k_B", "p_mcnemar", "sources"], rows))
    rows = [[r["device"], r["stratum"], r["k"], r["n"], round(100 * r["acc"], 2), round(100 * r["lo"], 2),
             round(100 * r["hi"], 2), "" if r["vs_mac"] is None else r["vs_mac"]["p"], ";".join(r["source"])]
            for r in ctx["dacc"]]
    out.append(C.write_csv(os.path.join(OUT, "rq3_device_accuracy.csv"),
                           ["device", "stratum", "k", "n", "acc_pct", "lo", "hi", "p_vs_mac_metal", "sources"], rows))
    rows = [[p["rid"], p["designated"], p["platform"], p["model"], p["variant"], p["sha"], p["ref"], p["n"],
             p["same_text"], p["same_tokens"], p["flips"], p["bp_identical"], p["resumes"]] for p in ctx["par"]]
    out.append(C.write_csv(os.path.join(OUT, "rq3_parity.csv"),
                           ["app_run", "designated", "platform", "model", "variant", "sha12", "reference", "common",
                            "identical_text", "identical_tokens", "score_flips", "bench_parity_identical_whole_file",
                            "resumes"], rows))
    rows = [[x["rid"], x["role"], x["model"], x["variant"], x["sha"], x["comparator"], x.get("n", 0),
             x.get("same_text", ""), x.get("flips", ""), x.get("a_only", ""), x.get("b_only", ""),
             x.get("mc_flips", ""), x.get("mc_n", ""), x.get("ma_flips", ""), x.get("ma_n", ""),
             x.get("cross_backend", ""), x["resumes"]] for x in ctx["ios"]]
    out.append(C.write_csv(os.path.join(OUT, "rq3_ios_identity.csv"),
                           ["ios_run", "role", "model", "variant", "sha12", "comparator", "common", "identical_text",
                            "flips", "ios_only_right", "mac_only_right", "mc_flips", "mc_n", "maths_flips", "maths_n",
                            "cross_backend", "resumes"], rows))
    rows = []
    for x in ctx["andr"]:
        base = [x["rid"], x["model"], x["variant"], x["mode"], x["sha"], x["comparator"], x.get("n", 0),
                x.get("same_text", ""), x.get("flips", ""), x.get("a_only", ""), x.get("b_only", "")]
        rows.append(base + ([x["per"][s]["flips"] for s in CAPS] + [x["per"][s]["n"] for s in CAPS]
                            if x.get("n") else [""] * 8))
    out.append(C.write_csv(os.path.join(OUT, "rq3_android_app_vs_mac.csv"),
                           ["android_run", "model", "variant", "mode", "sha12", "comparator", "common",
                            "identical_text", "flips", "mac_only_right", "android_only_right"]
                           + [f"flips_{CAP_NAME[s]}" for s in CAPS] + [f"n_{CAP_NAME[s]}" for s in CAPS], rows))
    out.append(C.write_text(os.path.join(OUT, "rq3_summary.json"), json.dumps(SUMMARY, indent=1, sort_keys=True,
                                                                                default=str)))
    return out


# ============================================================ W3a (examiner action M6): planning rule R0

R0_MD = os.path.join(OUT, "rq3_r0_planning_rule.md")
R0_PLAN = os.path.join(C.GUIDE, "04_EXPERIMENT_GUIDE.md")
R0_PLAN_MTIME_RECORDED = "2026-10-06 08:19:27 UTC"  # stat on 2026-12-12 (11:19:27 local, +03:00); no commits exist
R0_QUOTE = ("the first bit-width at which a capability's drop vs reference exceeds a materiality threshold "
            "(e.g. ≥5 pp absolute) with the CI excluding zero")
R0_RUNGS = ["4-bit", "Q3_K_M-imml", "Q2_K-imml"]


def _first_caps(rungs, order):
    """rungs: capability -> rung or None. Returns (earliest rung, [capabilities at it]) or (None, [])."""
    hit = [r for r in rungs.values() if r]
    if not hit:
        return None, []
    first = min(hit, key=order.index)
    return first, [CAP_NAME[s] for s in CAPS if rungs[s] == first]


def r0_fragment(F):
    """Markdown fragment (extras conventions: '## X10.', 'Table X10a') merged into MASTER_ANALYSIS §5 by assemble.py,
    plus SUMMARY['R0']. Every number comes from F (rq3_ladder_tests.csv / rq3_first_degrade.csv)."""
    import datetime
    with open(R0_PLAN, encoding="utf-8") as f:
        plan = f.read()
    assert R0_QUOTE in plan, "planning rule text not found in 04_EXPERIMENT_GUIDE.md"
    assert "fix before looking at data" in plan and "Correct for multiple comparisons (Holm)" in plan
    mt = datetime.datetime.fromtimestamp(os.stat(R0_PLAN).st_mtime, datetime.timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC")
    mt_note = (f"file last modified {mt}" if mt == R0_PLAN_MTIME_RECORDED else
               f"file last modified {R0_PLAN_MTIME_RECORDED} when checked on 2026-12-12; it has been modified since "
               f"(now {mt}), so the date can no longer be read from the file")
    # earliest result rows: the withdrawn smoke test, and the first ladder accuracy row
    smoke = [json.loads(l) for l in open(os.path.join(C.RESULTS, "raw", "smoke-mac.jsonl"), encoding="utf-8") if l.strip()]
    sm_ts = sorted(r["timestamp"] for r in smoke if r.get("timestamp"))
    import glob
    first_acc = min(json.loads(l)["timestamp"] for fn in glob.glob(os.path.join(C.ACC_DIR, "mac-*.jsonl"))
                    for l in open(fn, encoding="utf-8") if '"timestamp"' in l)
    lab = {None: "none", "4-bit": "4 bits"}
    L = []
    A = L.append
    A("## X10. The planning rule R0 beside R1 and R2 (W3a, examiner action M6)\n")
    A("Added on 2026-12-12 (W3a) by `scripts/analysis/final/rq3.py` from the same tests as the first-rung table of RQ3 (§4.2.1) "
      "(`rq3_ladder_tests.csv`; lenient, common 810-item set unless stated). No new data.\n")
    A(f"**Provenance.** `FYP Guide/04_EXPERIMENT_GUIDE.md` §8 says the \"degrades first\" rule must be fixed \"before "
      f"looking at data\" and defines it as \"{R0_QUOTE}\". This is called R0 here. It is the only rule in this "
      f"analysis that was written before the ladder data: {mt_note}. The repository has no commit history, so this "
      "date rests on local file metadata only. The only result file older than that time is the withdrawn 30-item "
      f"harness smoke test of one stock Q4_K_M file on the Mac (`results/raw/smoke-mac.jsonl`, {sm_ts[0][:16].replace("T", " ")} to "
      f"{sm_ts[-1][:16].replace("T", " ")} UTC; limitation 8), which contains no comparison between bit-widths. The first Mac "
      f"accuracy row is dated {first_acc[:10]} (`results/quant/acc/`). R1 and R2 were written later, in the W1 "
      "analysis scripts (2026-12-09/10), after the results existed, so they are post hoc (RQ3 §4.1; limitation 10).\n")
    A("**Operational definition.** R0 = the first rung with Δ ≤ −5 points (rule R2) **and** a Newcombe paired 95 % "
      "CI upper bound < 0. Three points of interpretation are stated, not resolved: (1) the 5-point threshold is the "
      "plan's example (\"e.g.\"); (2) the same plan asks for Holm correction in a separate bullet, and R0 as "
      "operationalised here has no multiplicity correction; (3) the plan does not name the CI; the Newcombe paired "
      "95 % CI (the MASTER convention) is used, a choice made at analysis time. R1 (Holm-adjusted McNemar p < 0.05 "
      "and b > c, no threshold) is therefore a different rule, not a stricter copy of R0. R0 is reported on two "
      "ladders: (a) the imatrix ladder Q4_K_M-imml → Q3_K_M-imml → Q2_K-imml, as for R1; (b) with stock Q4_K_M "
      "counted as a second file at the 4-bit rung (4-bit = stock Q4_K_M or Q4_K_M-imml). Variant (b) and the strict "
      "and capped = wrong columns of Table X10b are post hoc sensitivity variants of R0, not part of the planned rule; "
      "only (a) under lenient scoring applies the plan's wording directly.\n")

    def cell(r):
        lo, hi = r["delta_ci_newcombe"]
        return f"{pts(r['delta'])} {ci_txt(lo, hi)}"

    rows, per_model, R0S = [], {}, {}
    for m in C.MODELS:
        g = {s: F[("lenient", SUBSET, m, s)] for s in CAPS}
        for s in CAPS:
            f = g[s]
            d = f["recs"]
            r0c = f"{f['r0']}: {cell(d[f['r0']])}" if f["r0"] else "none through Q2_K-imml"
            if f["r0s"]:
                r0sc = f"{f['r0s']} (" + "; ".join(f"{SHORT[v]} {cell(d[v])}" for v in f["r0s_files"]) + ")"
            else:
                r0sc = "none through Q2_K-imml"
            rows.append([C.MODEL_LABEL[m], CAP_NAME[s], d["Q4_K_M-imml"]["n"], r0c, r0sc, SHORT[f["r1"]],
                         SHORT[f["r2"]]])
        res = {}
        for rule in C.RULES:
            gg = {s: F[(rule, SUBSET, m, s)] for s in CAPS}
            res[(rule, "r0")] = _first_caps({s: gg[s]["r0"] for s in CAPS}, H.IMATRIX_RUNGS)
            res[(rule, "r0s")] = _first_caps({s: gg[s]["r0s"] for s in CAPS}, R0_RUNGS)
            res[(rule, "r1")] = _first_caps({s: gg[s]["r1"] for s in CAPS}, H.IMATRIX_RUNGS)
            res[(rule, "r2")] = _first_caps({s: gg[s]["r2"] for s in CAPS}, H.IMATRIX_RUNGS)
        per_model[m] = res
    A("**Table X10a.** First rung per model × capability under R0 (imatrix ladder; and with stock Q4_K_M as a 4-bit "
      "rung), with Δ vs the anchor in points [Newcombe 95 % CI] at that rung, beside R1 and R2 (RQ3 §4.2.1). "
      "Lenient scoring, common 810-item set (Qwen3.5 4B: the 716 items its anchor completed).\n")
    A(C.md_table(["model", "capability", "n", "R0, imatrix ladder", "R0, stock Q4_K_M as 4-bit rung", "R1 (Holm)",
                  "R2 (Δ ≤ −5)"], rows))

    def fc(x):
        r, caps = x
        return "none" if r is None else f"{' = '.join(caps)} at {lab.get(r, r)}"

    rows = [[C.MODEL_LABEL[m], fc(per_model[m][("lenient", "r0")]), fc(per_model[m][("lenient", "r0s")]),
             fc(per_model[m][("lenient", "r1")]), fc(per_model[m][("lenient", "r2")]),
             fc(per_model[m][("strict", "r0")]), fc(per_model[m][("capped_wrong", "r0")])] for m in C.MODELS]
    A("\n**Table X10b.** Which capability falls first, per model and rule (ties listed). Columns 2–5: lenient. "
      "Columns 6–7: R0 on the imatrix ladder under the strict and capped = wrong scoring rules (common 810-item set).\n")
    A(C.md_table(["model", "R0, imatrix ladder", "R0, stock as 4-bit rung", "R1", "R2", "R0 imatrix, strict",
                  "R0 imatrix, capped = wrong"], rows))
    # W3a fix (SF5): R0 cells of Table X10b where the Newcombe CI excludes 0 but the exact McNemar p is >= 0.05
    cap_of = {v: k for k, v in CAP_NAME.items()}
    disagree = []
    for m in C.MODELS:
        for rule in C.RULES:
            for key, col in (("r0", "imatrix ladder"), ("r0s", "stock as 4-bit rung")):
                if key == "r0s" and rule != "lenient":
                    continue  # not shown in Table X10b
                r, caps = per_model[m][(rule, key)]
                for cn in (caps if r is not None else []):
                    f = F[(rule, SUBSET, m, cap_of[cn])]
                    for v in (f["r0s_files"] if key == "r0s" else [f["r0"]]):
                        x = f["recs"][v]
                        if H.r0_planning(x) and x["p"] >= 0.05:
                            disagree.append((m, rule, col, cn, v, x))
    if disagree:
        A("\nNote on Table X10b: R0 uses a CI, as the plan wrote it, not the McNemar test (the plan does not name "
          "the CI; the Newcombe paired CI is used). In "
          f"{len(disagree)} R0 {'cell' if len(disagree) == 1 else 'cells'} the CI excludes 0 but the exact McNemar p is ≥ 0.05 (the MASTER convention "
          "elsewhere lets the test decide in such cases; here R0 keeps the CI because the plan asks for a CI): "
          + "; ".join(f"{C.MODEL_LABEL[m]} {cn} at {SHORT[v]}, { {"lenient": "lenient", "strict": "strict", "capped_wrong": "capped = wrong"}[rule]}, {col} (Δ {cell(x)}, "
                      f"b/c {x['b']}/{x['c']}, McNemar p {fp(x['p'])})" for m, rule, col, cn, v, x in disagree)
          + (". Under the McNemar test this cell would not count as a fall at that rung.\n" if len(disagree) == 1 else
             ". Under the McNemar test these cells would not count as a fall at that rung.\n"))

    A(("" if disagree else "\n") + "Source: `results/quant/acc/mac-<model>-<version>{,-mc,-math30}.jsonl` → "
      "`rq3_ladder_tests.csv`, `rq3_first_degrade.csv` (columns `R0_*`).\n")

    def mm_first(key, rule="lenient"):
        return [m for m in C.MODELS if set(per_model[m][(rule, key)][1]) & {"maths", "multilingual"}]
    cnt = {k: mm_first(k) for k in ("r0", "r0s", "r1", "r2")}
    cnt_rules = {rule: mm_first("r0", rule) for rule in C.RULES}
    # 4-bit hits under R0
    hits4 = [(m, s, F[("lenient", SUBSET, m, s)]["recs"][v], v) for m in C.MODELS for s in CAPS
             for v in ("Q4_K_M-imml", "Q4_K_M") if H.r0_planning(F[("lenient", SUBSET, m, s)]["recs"][v])]
    imml4 = [(m, s, r) for m, s, r, v in hits4 if v == "Q4_K_M-imml"]
    stock4 = [(m, s, r) for m, s, r, v in hits4 if v == "Q4_K_M"]
    assert all(r["p_holm"] >= 0.05 for _, _, r in imml4)  # text: 'none is Holm-significant'
    stock_models = sorted({m for m, _, _ in stock4}, key=C.MODELS.index)
    nm = lambda ms: ", ".join(C.MODEL_LABEL[m] for m in ms) or "none"
    A("**Findings.**\n")
    A(f"1. **The ordering survives the planning rule.** Maths or multilingual maths is first to fall, or tied first, "
      f"in {len(cnt['r0'])} of 5 models under R0 on the imatrix ladder ({nm(cnt['r0'])}), in {len(cnt['r0s'])} of 5 "
      f"with stock Q4_K_M as a 4-bit rung ({nm(cnt['r0s'])}), against {len(cnt['r1'])} of 5 under R1 and "
      f"{len(cnt['r2'])} of 5 under R2 (Table X10b). Under R0 on the imatrix ladder with the strict and capped = "
      f"wrong scoring rules the count is {len(cnt_rules['strict'])} and {len(cnt_rules['capped_wrong'])} of 5.")
    if imml4:
        A("2. **The 4-bit imatrix result needs Holm.** Without a multiplicity correction, R0 already flags "
          + "; ".join(f"{C.MODEL_LABEL[m]} {CAP_NAME[s]} at Q4_K_M-imml (Δ {cell(r)}, b/c {r['b']}/{r['c']}, "
                      f"McNemar p {fp(r['p'])}, Holm p {fp(r['p_holm'])})" for m, s, r in imml4)
          + (". This test is not" if len(imml4) == 1 else ". None of these tests is") + " Holm-significant, so the W1 statement \"0 of 20 Holm-significant losses at "
          "Q4_K_M-imml\" (key finding 1) holds only with the Holm correction that the same plan asks for.")
    else:
        A("2. **No 4-bit imatrix file meets R0.**")
    A(f"3. **With stock Q4_K_M as a rung, {len(stock_models)} models first fall at 4 bits, in the stock file** "
      f"({nm(stock_models)}): "
      + "; ".join(f"{C.MODEL_LABEL[m]} {CAP_NAME[s]} {cell(r)}" for m, s, r in stock4)
      + ". This is consistent with key finding 1, where stock Q4_K_M, unlike Q4_K_M-imml, has Holm-significant "
      "losses.")
    A("4. **Status of the rules.** R0 is the planned rule; R1 is the primary rule of the W1 analysis and is post hoc; "
      "R2 is a post hoc effect-size rule. The thesis should report all three and should not describe R1 as fixed "
      "before the runs.\n")
    SUMMARY["R0"] = dict(plan_file_mtime=mt, maths_or_multilingual_first=dict(
        (k, [C.MODEL_LABEL[m] for m in v]) for k, v in cnt.items()),
        maths_or_multilingual_first_R0_by_scoring_rule={k: len(v) for k, v in cnt_rules.items()},
        imml4_hits=[dict(model=m, capability=CAP_NAME[s], delta=r["delta"], ci=list(r["delta_ci_newcombe"]),
                         p=r["p"], p_holm=r["p_holm"]) for m, s, r in imml4],
        stock4_hits=[dict(model=m, capability=CAP_NAME[s], delta=r["delta"], ci=list(r["delta_ci_newcombe"]))
                     for m, s, r in stock4],
        first=dict((C.MODEL_LABEL[m], {f"{rule}:{k}": per_model[m][(rule, k)] for (rule, k) in per_model[m]})
                   for m in C.MODELS))
    return "\n".join(L) + "\n"


# ============================================================ main

def main():
    chk = data_checks()
    if chk["rescore_bad"] or chk["meta_bad"]:
        raise SystemExit(f"data check failed: {chk}")
    D = device_runs()
    D_SRC["iph"] = D["iph"].files[0]
    xd, xd_full = part2_xdevice(D)
    xcheck = crosscheck_bench_flips(D, xd)
    floor = {}
    for s in CAPS:
        x = next(x for x in xd if x["a"] == "mm" and x["b"] == "an" and x["stratum"] == s)
        floor[s] = dict(flips=x["flips"], n=x["n"])
    dacc = device_accuracy(D, xd)
    rep, ra, rb = repeat_pair()
    par = parity_pairs()
    parity_rows_cache.extend(par)
    ios = ios_identity()
    andr = android_vs_mac()

    T = part1_ladder()
    F = first_rungs(T)
    OV = {m: overall_context(m) for m in C.MODELS}
    EX = exploratory_strata()
    SVI = stock_vs_imatrix()
    FL = floor_labels(T, floor, D)
    MCF, MCR = maccpu_floor(D)

    # hardware rows for the floor figure (same GGUF, Qwen3.5 2B; common 810-item set)
    def cells(a, b):
        return {s: (x["flips"], x["n"]) for x in xd if x["a"] == a and x["b"] == b for s in CAPS
                if x["stratum"] == s and x["n"]}
    rep810 = {}
    for s in CAPS:
        st = H.same_file_pair(ra, rb, subset=SUBSET, stratum=s)
        if st["n"]:
            rep810[s] = (st["flips"], st["n"])
    imml = [x for x in andr if x.get("n") and x["variant"] == "Q4_K_M-imml" and x["mode"] == "unplugged"]
    pooled = {s: (sum(x["per"][s]["flips"] for x in imml), sum(x["per"][s]["n"] for x in imml)) for s in CAPS}
    hw = [dict(label="Mac Metal repeat, F16 (same backend)", cells=rep810),
          dict(label="iPhone Metal vs Mac Metal", cells=cells("iph", "mm")),
          dict(label="Mac Metal vs Android CPU (floor)", cells=cells("mm", "an")),
          dict(label="Mac Metal vs Mac CPU", cells=cells("mm", "mc")),
          dict(label="Mac CPU vs Android CPU", cells=cells("mc", "an")),
          dict(label="Android vs Mac Metal, 5 models × 30 items", cells=pooled)]

    figs = dict(first=fig_first_degrade(F, OV), floor=fig_noise_floor(hw, T, floor),
                device=fig_device_agreement(dacc))
    ctx = dict(sdr=same_device_repeats(), smk=smoke_item_check(), mc_capped=mc_capped_count(), T=T, F=F, OV=OV, EX=EX, SVI=SVI, FL=FL, floor=floor, MCF=MCF, MCR=MCR, xd=xd, xd_full=xd_full, dacc=dacc, rep=rep,
               par=par, ios=ios, andr=andr, hw=hw, chk=chk, xcheck=xcheck, figs=figs)
    ctx["cli"] = run_flips_cli(D, ra, rb, ios)
    md = build_markdown(ctx)
    r0md = r0_fragment(F)  # W3a (M6); before write_tables so that SUMMARY['R0'] reaches rq3_summary.json
    tables = write_tables(ctx)
    tables.append(C.write_text(R0_MD, r0md))
    C.write_text(MD, md)
    print("wrote", C.rel(MD))
    for p in tables + [p for v in figs.values() for p in v]:
        print("wrote", C.rel(p))
    for p in ctx["cli"]:
        print("wrote", p)


if __name__ == "__main__":
    main()
