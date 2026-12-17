#!/usr/bin/env python3
"""W1 section RQ2: per-capability accuracy versus bits per weight, per model.

Reads only results/quant/acc/*.jsonl (Mac accuracy runs), data/items/*.jsonl, requests/xplat810-nothink.jsonl and the
BPW sources named by common.bpw_for (GGUF headers, results/quant/logs/*.log, results/speed/*.md). Writes only:
  results/analysis/master_final/rq2_capabilities.md
  results/analysis/master_final/rq2_*.csv, rq2_summary.json
  results/figures/final/fig_rq2_{capability_vs_bpw,delta_heatmap,mgsm_languages}.{png,pdf}
Deterministic (bootstrap seed common.SEED). Run from fyp-bench/:
  ~/myenv/bin/python3 scripts/analysis/final/rq2.py
"""
import collections
import json
import math
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import common as C  # noqa: E402
import rq2_helpers as H  # noqa: E402

MD = os.path.join(C.OUT_DIR, "rq2_capabilities.md")
CAPS = ["cap:knowledge", "cap:commonsense", "cap:maths", "cap:multilingual"]
CAP_SHORT = {"cap:knowledge": "knowledge", "cap:commonsense": "commonsense", "cap:maths": "maths",
             "cap:multilingual": "multilingual"}
FINE = ["bench:arc_challenge", "bench:hellaswag", "bench:gsm8k"] + [f"lang:{l}" for l in C.LANGS]
FINE_LABEL = {"bench:arc_challenge": "ARC-C", "bench:hellaswag": "HellaSwag", "bench:gsm8k": "GSM8K",
              **{f"lang:{l}": f"MGSM {l}" for l in C.LANGS}}
MATH_STRATA = ["cap:maths", "cap:multilingual", "bench:gsm8k"] + [f"lang:{l}" for l in C.LANGS]
RULE_SHORT = {"lenient": "lenient", "strict": "strict", "capped_wrong": "capped=wrong"}
ALPHA = 0.05
# Qwen 2B extra recipes that are quantization variants (the CPU run and the F16 repeat are noise-floor runs, RQ3).
EXTRAS = ["Q4_0-imml", "IQ4_NL-imml", "Q4_K_M-imen", "Q2_K-imen", "Q4_K_M-imkn"]


def f1(x):
    return "–" if x is None or (isinstance(x, float) and math.isnan(x)) else f"{100 * x:.1f}"


def verdict(p):
    return p < ALPHA


# ====================================================================== computation

def compute():
    R = {}
    # ---- integrity: re-score every row of every run used here with the frozen scorer
    used = []
    for m in C.MODELS:
        used += [r for _, r in C.ladder_runs(m)]
    used += [C.get_run("qwen3.5-2b", v) for v in EXTRAS]
    nrows, bad = 0, []
    for r in used:
        n, b = C.rescore_check(r.rows)
        nrows += n
        bad += [(r.label, i) for i in b]
    meta_bad = sum(len(C.metadata_check(r.rows)) for r in used)
    R["rescore"] = dict(runs=len(used), rows=nrows, mismatches=len(bad), metadata_mismatches=meta_bad)
    mc = [r.rows[i] for r in used for i in r.ids(subset="MC600")]
    R["mc_capped"] = (sum(C.is_capped(x) for x in mc), len(mc), sum(1 for r in used if r.ids(subset="MC600")))

    # ---- BPW
    R["bpw"] = {(m, v): C.bpw_for(m, v) for m in C.MODELS for v in C.ladder(m)}
    R["bpw"].update({("qwen3.5-2b", v): C.bpw_for("qwen3.5-2b", v) for v in EXTRAS})

    # ---- accuracy on the own full set, on COMMON810, and on the items common with the anchor
    strata = ["overall"] + CAPS + FINE
    acc_full, acc_810, acc_ac = {}, {}, {}
    for m in C.MODELS:
        a = C.anchor_run(m)
        for v, r in C.ladder_runs(m) + ([(v, C.get_run(m, v)) for v in EXTRAS] if m == "qwen3.5-2b" else []):
            for rule in C.RULES:
                for s in strata:
                    acc_full[(m, v, rule, s)] = C.accuracy(r, rule, stratum=s)
                    acc_810[(m, v, rule, s)] = C.accuracy(r, rule, subset="COMMON810", stratum=s)
                    acc_ac[(m, v, rule, s)] = C.accuracy(r, rule, ids=C.common_ids(a, r, stratum=s))
    R.update(acc_full=acc_full, acc_810=acc_810, acc_ac=acc_ac)

    # ---- paired tests vs anchor
    tf, t810, fine_full, fine_810 = {}, {}, {}, {}
    for rule in C.RULES:
        for m in C.MODELS:
            tf[(rule, m)] = C.ladder_tests(m, rule)                       # Holm family: 16 tests, own full set
            t810[(rule, m)] = C.ladder_tests(m, rule, subset="COMMON810")  # Holm family: 16 tests, 810 set
            fine_full[(rule, m)] = C.ladder_tests(m, rule, strata=FINE, holm_family=False)
            fine_810[(rule, m)] = C.ladder_tests(m, rule, subset="COMMON810", strata=FINE, holm_family=False)
    R.update(tf=tf, t810=t810, fine_full=fine_full, fine_810=fine_810)

    # ---- Qwen 2B extras vs F16 (own Holm family: every extra × every capability it has items for)
    a = C.anchor_run("qwen3.5-2b")
    ext = {}
    for rule in C.RULES:
        recs = []
        for v in EXTRAS:
            r = C.get_run("qwen3.5-2b", v)
            for s in CAPS:
                if not r.ids(stratum=s):
                    continue
                x = C.compare(a, r, rule, None, s)
                x.update(model="qwen3.5-2b", anchor=a.variant, variant=v, stratum=s, rule=rule, source=a.files + r.files)
                recs.append(x)
        for x, q in zip(recs, C.holm([x["p"] for x in recs])):
            x["p_holm"], x["holm_m"] = q, len(recs)
        ext[rule] = recs
    R["extras"] = ext

    # ---- maths cap rates (own full set)
    R["cap"] = {(m, v): C.cap_rate(r, stratum="cap:maths") for m in C.MODELS for v, r in C.ladder_runs(m)}
    # backend flip rate of the one file run on Metal and on the Mac CPU (for the anchor-backend limitation)
    g, c = C.get_run("qwen3.5-2b", "Q4_K_M-imml"), C.get_run("qwen3.5-2b", "Q4_K_M-imml-cpu")
    ids = C.common_ids(g, c)
    R["backend_flip"] = C.flip_rate(C.vector(g, ids), C.vector(c, ids))
    _x = C.compare(g, c, "lenient", None, None, boot=0)  # b = Metal-only right, c = CPU-only right, Δ = CPU − Metal
    assert _x["n"] == R["backend_flip"]["n"]
    R["backend_flip"].update(acc_metal=_x["acc_anchor"], acc_cpu=_x["acc_variant"], delta=_x["delta"],
                             delta_ci=_x["delta_ci_newcombe"], b=_x["b"], c=_x["c"], p=_x["p"])
    # Qwen 4B: missing anchor languages and the two lowest-scoring MGSM languages of each non-anchor version
    a4 = C.anchor_run("qwen3.5-4b")
    missing = [l for l in C.LANGS if not a4.ids(stratum=f"lang:{l}")]
    lows = []
    for v in C.CORE_STEPS:
        accs = sorted(C.LANGS, key=lambda l: acc_full[("qwen3.5-4b", v, "lenient", f"lang:{l}")]["acc"])
        lows.append(set(accs[:2]))
    common_low = sorted(set.intersection(*lows), key=C.LANGS.index)
    R["q4b_low"] = dict(missing=missing, common_low=common_low if len(common_low) == 2 and set(common_low) <= set(missing)
                        else None)

    # ---- Holm-verdict changes across scoring rules (same tests, each rule its own family)
    changes = []
    for m in C.MODELS:
        by = {rule: {(x["variant"], x["stratum"]): x for x in tf[(rule, m)]} for rule in C.RULES}
        for key in by["lenient"]:
            vs = {rule: verdict(by[rule][key]["p_holm"]) for rule in C.RULES}
            if len(set(vs.values())) > 1:
                changes.append(("holm", m, key, {rule: by[rule][key] for rule in C.RULES}))
        byf = {rule: {(x["variant"], x["stratum"]): x for x in fine_full[(rule, m)]} for rule in C.RULES}
        for key in byf["lenient"]:
            if byf["lenient"][key]["n"] == 0:
                continue
            vs = {rule: verdict(byf[rule][key]["p"]) for rule in C.RULES}
            if len(set(vs.values())) > 1:
                changes.append(("raw", m, key, {rule: byf[rule][key] for rule in C.RULES}))
    R["changes"] = changes
    # same Holm-verdict check on the common 810-item set (each rule its own 16-test family per model)
    changes810 = []
    for m in C.MODELS:
        by = {rule: {(x["variant"], x["stratum"]): x for x in t810[(rule, m)]} for rule in C.RULES}
        for key in by["lenient"]:
            if len({verdict(by[rule][key]["p_holm"]) for rule in C.RULES}) > 1:
                changes810.append((m, key, {rule: by[rule][key] for rule in C.RULES}))
    R["changes810"] = changes810

    # ---- Holm 810 vs full-set verdict differences (Llama, Qwen 2B only differ)
    diff810 = []
    for m in C.MODELS:
        f = {(x["variant"], x["stratum"]): x for x in tf[("lenient", m)]}
        g = {(x["variant"], x["stratum"]): x for x in t810[("lenient", m)]}
        for k in f:
            if verdict(f[k]["p_holm"]) != verdict(g[k]["p_holm"]):
                diff810.append((m, k, f[k], g[k]))
    R["diff810"] = diff810

    # ---- power: the smallest |Δ| that can reach p < 0.05 with exact McNemar = all discordant pairs one way
    # every n of the lenient own-set tests (capability, per-benchmark and per-language), built from the data rather
    # than hard-coded (W1 fix R4-N2: the hard-coded tuple missed n = 150, the core-ladder GSM8K tests)
    test_ns = sorted({x["n"] for (rule, m), recs in list(tf.items()) + list(fine_full.items()) if rule == "lenient"
                      for x in recs if x["n"]})
    assert {26, 30, 50, 86, 116, 180, 200, 210, 300, 400, 450} <= set(test_ns), test_ns
    print("rq2 power table n:", test_ns, file=sys.stderr)
    mmin = next(k for k in range(1, 50) if C.mcnemar(k, 0) < ALPHA)
    R["power"] = dict(m_min=mmin, p_at_m_min=C.mcnemar(mmin, 0),
                      rows=[(n, mmin / n, C.wilson(n // 2, n)) for n in test_ns])
    # observed Newcombe CI widths of the per-language tests (lenient, own full set and 810 set)
    hw = collections.defaultdict(list)
    for (rule, m), recs in fine_full.items():
        if rule != "lenient":
            continue
        for x in recs:
            if x["stratum"].startswith("lang:") and x["n"]:
                lo, hi = x["delta_ci_newcombe"]
                hw[x["n"]].append((hi - lo) / 2)
    R["power"]["obs_halfwidth"] = {n: (min(v), float(np.median(v)), max(v), len(v)) for n, v in sorted(hw.items())}
    # Holm (W1 fix S3): the most significant test of a 16-test family must have p < 0.05 / 16
    a16 = ALPHA / 16
    mmin_h = next(k for k in range(1, 60) if C.mcnemar(k, 0) < a16)
    R["power"].update(m_min_holm=mmin_h, alpha_holm1=a16, p_at_m_min_holm=C.mcnemar(mmin_h, 0))
    # approximate MDE at 80 % power from the observed discordant share psi = (b + c) / n of the lenient own-set
    # tests with that n (capability tests and per-benchmark / per-language tests; median over tests):
    # MDE = (z_{1-a/2} + z_0.8) * sqrt(psi / n), the formula of extras_helpers.mde_paired (normal approximation)
    from statistics import NormalDist
    z = NormalDist().inv_cdf
    psi = collections.defaultdict(list)
    for (rule, m), recs in list(tf.items()) + list(fine_full.items()):
        if rule != "lenient":
            continue
        for x in recs:
            if x["n"]:
                psi[x["n"]].append((x["b"] + x["c"]) / x["n"])
    mde = {}
    for n in [r[0] for r in R["power"]["rows"]]:
        if psi.get(n):
            ps = float(np.median(psi[n]))
            mde[n] = (ps, len(psi[n]), (z(1 - ALPHA / 2) + z(0.8)) * math.sqrt(ps / n),
                      (z(1 - a16 / 2) + z(0.8)) * math.sqrt(ps / n))
    R["power"]["mde80"] = mde
    # exact power of the exact McNemar test at those MDEs (W1 fix R2-S2: the normal formula is slightly optimistic)
    import extras_helpers as XH
    R["power"]["mde80_exact_power"] = {n: (XH.mcnemar_exact_power(n, v[0], v[2], ALPHA),
                                           XH.mcnemar_exact_power(n, v[0], v[3], a16)) for n, v in mde.items()}
    return R


# ====================================================================== W3a (examiner action M8): MGSM clusters

CLUSTER_MD = os.path.join(C.OUT_DIR, "rq2_cluster_bootstrap.md")
CLUSTER_STRATA = ["cap:maths", "cap:multilingual"]


def cluster_of(item_id):
    """MGSM rows of the same problem in different languages share a cluster ('mgsm-<lang>-<k>' -> 'mgsm:<k>'; the
    item files give the same meta.source_index and gold for the 6 rows). Every other item is its own cluster (the
    GSM8K items have source indices >= 263, outside MGSM's 250 GSM8K-test problems, and share no question text)."""
    p = item_id.split("-")
    return f"mgsm:{p[2]}" if p[0] == "mgsm" else item_id


CLUSTER_BOOT = 200_000  # W3a fix (MF2): with B = 10,000 verdicts near 0.05 depended on the seed
CLUSTER_CHUNK = 5_000
BOUNDARY = 0.01  # a cluster Holm p within ±0.01 of 0.05 is reported as 'boundary' (indeterminate)


def cluster_bootstrap(ya, yv, ids, boot=CLUSTER_BOOT, seed=C.SEED):
    """Cluster (problem-level) percentile bootstrap of Δ = mean(yv − ya): resample clusters with replacement, keep all
    their rows; Δ* = Σ diff / Σ rows. Two-sided p from the null-centred bootstrap distribution:
    p = (1 + #{|Δ* − Δ| ≥ |Δ|}) / (B + 1); Monte Carlo SE of p = sqrt(p(1 − p)/B). Draws are made in chunks.
    Returns (lo, hi, p, n_clusters, sd_cluster, sd_item, mc_se_p)."""
    d = np.asarray(yv, dtype=float) - np.asarray(ya, dtype=float)
    keys = [cluster_of(i) for i in ids]
    uniq = sorted(set(keys))
    idx = {k: j for j, k in enumerate(uniq)}
    J = len(uniq)
    cs, cn = np.zeros(J), np.zeros(J)
    for k, x in zip(keys, d):
        cs[idx[k]] += x
        cn[idx[k]] += 1
    est = d.mean()
    rng = np.random.default_rng(seed)
    rng2 = np.random.default_rng(seed + 1)  # item-level bootstrap with the same B, for the SD ratio
    dstar, istar = np.empty(boot), np.empty(boot)
    for a in range(0, boot, CLUSTER_CHUNK):
        b = min(boot, a + CLUSTER_CHUNK)
        dr = rng.integers(0, J, size=(b - a, J))
        dstar[a:b] = cs[dr].sum(axis=1) / cn[dr].sum(axis=1)
        istar[a:b] = d[rng2.integers(0, d.size, size=(b - a, d.size))].mean(axis=1)
    p = (1 + int((np.abs(dstar - est) >= abs(est) - 1e-12).sum())) / (boot + 1) if est != 0 else 1.0
    return (float(np.quantile(dstar, 0.025)), float(np.quantile(dstar, 0.975)), float(p), J,
            float(dstar.std(ddof=1)), float(istar.std(ddof=1)), float(math.sqrt(p * (1 - p) / boot)))


def family_key(x):
    return (x["variant"], x["stratum"], x["n"], x["b"], x["c"], tuple(x.get("ids") or ()))


def own_is_810(R, rule, m):
    """True if the model's own item set is the common 810-item set (all 16 tests of the two families identical)."""
    return [family_key(x) for x in R["tf"][(rule, m)]] == [family_key(x) for x in R["t810"][(rule, m)]]


def is_boundary(q):
    return abs(q - ALPHA) < BOUNDARY


def cluster_sensitivity(R):
    """For every Holm family of RQ2 (rule x item set x model, 16 tests), replace the McNemar p of the pooled maths and
    multilingual tests by the cluster-bootstrap p, re-run Holm over the same 16 tests and compare the verdicts."""
    out = []
    for rule in C.RULES:
        for subset, key in ((None, "tf"), ("COMMON810", "t810")):
            for m in C.MODELS:
                recs = R[key][(rule, m)]
                a = C.anchor_run(m)
                newp = []
                for x in recs:
                    if x["stratum"] in CLUSTER_STRATA and x["n"]:
                        v = C.get_run(m, x["variant"])
                        ya, yv = C.vector(a, x["ids"], rule), C.vector(v, x["ids"], rule)
                        assert int(((ya == 1) & (yv == 0)).sum()) == x["b"] and int(((ya == 0) & (yv == 1)).sum()) == x["c"]
                        lo, hi, p, J, sdc, sdi, se = cluster_bootstrap(ya, yv, x["ids"])
                        x["cluster"] = dict(lo=lo, hi=hi, p=p, J=J, sd_c=sdc, sd_i=sdi, se=se,
                                            mgsm=sum(1 for i in x["ids"] if i.startswith("mgsm-")))
                        newp.append(p)
                    else:
                        newp.append(x["p"])
                for x, q in zip(recs, C.holm(newp)):
                    if "cluster" in x:
                        c = x["cluster"]
                        c["p_holm"] = q
                        out.append(dict(rule=rule, item_set="own_full_set" if subset is None else subset, model=m,
                                        anchor=x["anchor"], variant=x["variant"], stratum=x["stratum"], n=x["n"],
                                        n_clusters=c["J"], n_mgsm_rows=c["mgsm"], b=x["b"], c=x["c"],
                                        delta=x["delta"], newcombe_lo=x["delta_ci_newcombe"][0],
                                        newcombe_hi=x["delta_ci_newcombe"][1], item_boot_lo=x["delta_ci_boot"][0],
                                        item_boot_hi=x["delta_ci_boot"][1], cluster_lo=c["lo"], cluster_hi=c["hi"],
                                        sd_ratio=(c["sd_c"] / c["sd_i"] if c["sd_i"] else float("nan")),
                                        p_mcnemar=x["p"], p_cluster=c["p"], mc_se_p_cluster=c["se"],
                                        p_holm_mcnemar=x["p_holm"], p_holm_cluster=q,
                                        sig_mcnemar=int(x["p_holm"] < ALPHA), sig_cluster=int(q < ALPHA),
                                        boundary_cluster=int(is_boundary(q)),
                                        duplicate_of_810=int(subset is None and own_is_810(R, rule, m)),
                                        source="; ".join(x["source"])))
    # the knowledge / commonsense tests keep their McNemar p, but their Holm-adjusted p can move with the family
    return out


def write_cluster(rows):
    hdr = list(rows[0])
    C.write_csv(os.path.join(C.OUT_DIR, "rq2_cluster_bootstrap.csv"), hdr + ["verdict_changed"],
                [[(round(r[k], 6) if isinstance(r[k], float) and k not in ("p_mcnemar", "p_cluster", "p_holm_mcnemar",
                                                                          "p_holm_cluster", "mc_se_p_cluster") else r[k]) for k in hdr]
                 + [int(r["sig_mcnemar"] != r["sig_cluster"])] for r in rows])


def cluster_md(rows, R):
    """Markdown fragment (extras conventions: '## X11.', 'Table X11a') merged into MASTER_ANALYSIS §5 by assemble.py.
    Counts are over unique tests: for Gemma 4 E2B, Phi-4-mini and Qwen3.5 4B the own item set is the 810 set, so their
    own-set families duplicate their 810-set families and are counted once (W3a fix)."""
    f1p = lambda x: f"{100 * x:+.1f}"
    ci = lambda lo, hi: f"[{100 * lo:+.1f}, {100 * hi:+.1f}]"
    sname = lambda sb: sb.replace("own_full_set", "own set").replace("COMMON810", "810 set")
    L = []
    w = L.append
    dup = {(rule, m): own_is_810(R, rule, m) for rule in C.RULES for m in C.MODELS}
    own_models = [m for m in C.MODELS if not dup[("lenient", m)]]
    assert all(dup[(r, m)] == dup[("lenient", m)] for r in C.RULES for m in C.MODELS)
    # verdict changes in the full Holm families (unique families only), incl. knowledge/commonsense
    fam_changes, QF, near = [], {}, []
    for rule in C.RULES:
        for subset, key in ((None, "tf"), ("COMMON810", "t810")):
            for m in C.MODELS:
                recs = R[key][(rule, m)]
                newp = [x["cluster"]["p"] if "cluster" in x else x["p"] for x in recs]
                for x, q in zip(recs, C.holm(newp)):
                    QF[(rule, subset, m, x["variant"], x["stratum"])] = (x, q)
                    if subset is None and dup[(rule, m)]:
                        continue
                    sb = "own_full_set" if subset is None else subset
                    if (x["p_holm"] < ALPHA) != (q < ALPHA):
                        fam_changes.append((rule, sb, m, x, q))
                    elif "cluster" in x and is_boundary(q):
                        near.append((rule, sb, m, x, q))
    uniq_rows = [r for r in rows if not r["duplicate_of_810"]]
    n_tests = sum(len(R[key][(rule, m)]) for rule in C.RULES for key in ("tf", "t810") for m in C.MODELS
                  if not (key == "tf" and dup[(rule, m)]))
    n_cl = len(uniq_rows)
    n_fam = len(own_models) + len(C.MODELS)
    ratios = [r["sd_ratio"] for r in uniq_rows if r["b"] + r["c"] > 0 and not math.isnan(r["sd_ratio"])]
    len_ = [r for r in uniq_rows if r["rule"] == "lenient"]
    lr = [r["sd_ratio"] for r in len_ if r["b"] + r["c"] > 0]
    se_max = max(r["mc_se_p_cluster"] for r in uniq_rows)
    # W3a fix (SF-R6): resolution floor of the bootstrap p and the Monte Carlo SE at the Holm level
    p_floor = 1 / (CLUSTER_BOOT + 1)
    at_floor = [r for r in uniq_rows if r["p_cluster"] <= p_floor * (1 + 1e-9)]
    holm_floor = sorted({C.fmt_p(r["p_holm_cluster"]) for r in at_floor})
    bnd_se = [r["mc_se_p_cluster"] * r["p_holm_cluster"] / r["p_cluster"] for r in uniq_rows if r["boundary_cluster"]]
    w("## X11. MGSM problems as clusters: cluster-bootstrap sensitivity for the pooled maths and multilingual tests "
      "(W3a, examiner action M8)\n")
    w("Added on 2026-12-12 (W3a) by `scripts/analysis/final/rq2.py`. No new data.\n")
    w("**Why.** The six MGSM languages are translations of the same problems: in the frozen item files every MGSM "
      "problem appears in all 6 languages with the same `source_index` and gold answer (50 problems × 6 languages on "
      "the full set; 30 × 6 on the common 810-item set). The pooled maths and multilingual McNemar tests (RQ2) treat "
      "the 6 rows of a problem as independent, so they may overstate the effective sample size. GSM8K items are "
      "separate problems (source indices from 263 upwards; MGSM uses 250 GSM8K test problems, and no GSM8K question "
      "text matches an MGSM English question), so each GSM8K item is its own cluster.\n")
    w(f"**Method.** For each pooled maths and multilingual test of the RQ2 Holm families, whole problems are resampled "
      f"with replacement with all their language rows (B = {CLUSTER_BOOT:,}, seed {C.SEED}); Δ* = Σ(version − anchor) "
      "÷ number of resampled rows. The 95 % CI is the percentile interval. The two-sided p is taken from the same "
      "bootstrap, centred on the null: p = (1 + #{|Δ* − Δ| ≥ |Δ|}) ÷ (B + 1). Holm is then re-run over the same 16 "
      "tests per model, rule and item set, with the cluster p in place of the McNemar p for the 8 maths and "
      "multilingual tests (knowledge and commonsense keep their McNemar p; they are independent items). This is a "
      "sensitivity analysis; the McNemar results stay the reported results. The bootstrap p is not exact: its Monte "
      f"Carlo SE, sqrt(p(1 − p)/B), is at most {se_max:.4f} over these tests (column `mc_se_p_cluster`). The smallest "
      f"possible cluster p is 1/(B + 1) ≈ {p_floor:.1e}; {len(at_floor)} of the {n_cl} unique cluster tests reach it, so "
      f"their Holm cluster p values ({' and '.join(holm_floor)}) are resolution limits, not estimates (the true p may be "
      "smaller). The Monte Carlo SE applies to the raw p; at the Holm level it is multiplied by the Holm factor (up to "
      f"16): at the {len(bnd_se)} boundary tests (over the three rules) it is about {min(bnd_se):.4f}–{max(bnd_se):.4f}, "
      f"so the ±{BOUNDARY} band spans about {BOUNDARY / max(bnd_se):.0f}–{BOUNDARY / min(bnd_se):.0f} Monte Carlo SEs. A first run "
      "with B = 10,000 gave verdicts near 0.05 that changed with the seed; B was therefore raised, and every test whose "
      f"cluster Holm p lies within ±{BOUNDARY} of 0.05 is marked as **boundary** (indeterminate) rather than counted "
      "as a clear verdict.\n")
    w(f"**Unique tests.** For {', '.join(C.MODEL_LABEL[m] for m in C.MODELS if dup[('lenient', m)])} the own item set "
      "is the common 810-item set, so their own-set families are identical to their 810-set families (checked: same "
      "items, b and c in all 16 tests). They are counted once, under the 810 set. That leaves "
      f"{n_fam} families per scoring rule ({', '.join(C.MODEL_LABEL[m] for m in own_models)} on their own 1,050-item "
      f"sets, and all 5 models on the 810 set): {n_tests // 3} tests per rule, of which {n_cl // 3} are pooled maths or "
      f"multilingual tests; {n_tests} and {n_cl} over the three rules. The CSV keeps all rows and marks the duplicates "
      "(`duplicate_of_810` = 1).\n")
    w("**Table X11a.** Lenient scoring: Δ vs the anchor in points with the Newcombe CI (independent rows) and the "
      "cluster-bootstrap CI, and the Holm-adjusted p with the McNemar p (W1) and with the cluster p (unique tests). "
      f"* = Holm p < 0.05; † = the Holm verdict changes; ‡ = boundary (cluster Holm p within ±{BOUNDARY} of 0.05).\n")
    rows_t = []
    for subset in ("own_full_set", "COMMON810"):
        for r in [x for x in len_ if x["item_set"] == subset]:
            ch = ("†" if r["sig_mcnemar"] != r["sig_cluster"] else "") + ("‡" if r["boundary_cluster"] else "")
            rows_t.append([sname(subset), C.MODEL_LABEL[r["model"]], r["variant"], CAP_SHORT[r["stratum"]],
                           f"{r['n']} ({r['n_clusters']})", f1p(r["delta"]), ci(r["newcombe_lo"], r["newcombe_hi"]),
                           ci(r["cluster_lo"], r["cluster_hi"]),
                           f"{C.fmt_p(r['p_holm_mcnemar'])}{'*' if r['sig_mcnemar'] else ''}",
                           f"{C.fmt_p(r['p_holm_cluster'])}{'*' if r['sig_cluster'] else ''}{ch}"])
    w(C.md_table(["item set", "model", "version", "capability", "n rows (clusters)", "Δ", "Newcombe CI",
                  "cluster CI", "Holm p, McNemar", "Holm p, cluster"], rows_t))
    w("\nSource: `results/quant/acc/mac-<model>-<version>{,-mc,-math30}.jsonl`, `data/items/mgsm.jsonl` → "
      "`rq2_cluster_bootstrap.csv` (all three scoring rules; the CSV also has the item-level bootstrap CI and the "
      "Monte Carlo SE of each cluster p).\n")
    rows_t = []
    for rule in C.RULES:
        for subset in ("own_full_set", "COMMON810"):
            rr = [r for r in uniq_rows if r["rule"] == rule and r["item_set"] == subset]
            fc = [x for x in fam_changes if x[0] == rule and x[1] == subset]
            rows_t.append([RULE_SHORT[rule],
                           (f"own set ({', '.join(C.MODEL_LABEL[m] for m in own_models)})" if subset == "own_full_set"
                            else "810 set (all 5 models)"),
                           len(rr), sum(r["sig_mcnemar"] for r in rr), sum(r["sig_cluster"] for r in rr),
                           sum(r["sig_mcnemar"] != r["sig_cluster"] for r in rr),
                           sum(1 for r in rr if r["sig_mcnemar"] != r["sig_cluster"] and r["boundary_cluster"]),
                           sum(1 for r in rr if r["boundary_cluster"]),
                           len([x for x in fc if x[3]["stratum"] not in CLUSTER_STRATA])])
    w("**Table X11b.** Holm verdicts per scoring rule and item set (unique tests): pooled maths + multilingual tests "
      "that are Holm-significant with the McNemar p and with the cluster p, the number whose verdict changes, how many "
      "of those are boundary, all boundary tests, and the number of knowledge/commonsense verdicts in the same "
      "families that change because the family's p values changed.\n")
    w(C.md_table(["scoring rule", "item set", "maths + multilingual tests", "Holm-sig., McNemar", "Holm-sig., cluster",
                  "verdicts changed", "of which boundary", "boundary tests (all)",
                  "knowledge/commonsense verdicts changed"], rows_t))
    # Holm-significant losses per version (all 4 capabilities, 5 models = 20 tests), own sets, each rule
    rows_t, LOSS = [], {}
    for rule in C.RULES:
        for v in C.CORE_STEPS:
            xs = [QF[(rule, None, m, v, st)] for m in C.MODELS for st in CAPS]
            a = sum(1 for x, q in xs if x["p_holm"] < ALPHA and x["b"] > x["c"])
            b = sum(1 for x, q in xs if q < ALPHA and x["b"] > x["c"])
            nb = sum(1 for x, q in xs if "cluster" in x and is_boundary(q))
            LOSS[(rule, v)] = (a, b, len(xs), nb)
        rows_t.append([RULE_SHORT[rule]] + [f"{LOSS[(rule, v)][0]} → {LOSS[(rule, v)][1]}"
                                            + (f" ({LOSS[(rule, v)][3]} boundary)" if LOSS[(rule, v)][3] else "")
                                            for v in C.CORE_STEPS])
    w("\n**Table X11c.** Holm-significant losses per version out of 20 tests (5 models × 4 capabilities, own item sets): "
      "with the McNemar p (W1, RQ2) → with the cluster p for maths and multilingual; in brackets, the number of these "
      "20 tests whose cluster Holm p is boundary.\n")
    w(C.md_table(["scoring rule"] + [C.variant_label(v) for v in C.CORE_STEPS], rows_t))
    w("")
    tot = len(fam_changes)
    tot_l = [x for x in fam_changes if x[0] == "lenient"]
    lost = [x for x in fam_changes if x[3]["p_holm"] < ALPHA]
    chb = [x for x in fam_changes if is_boundary(x[4])]
    chb_l = [x for x in tot_l if is_boundary(x[4])]
    txt = lambda r, sb, m, x, q: (f"{RULE_SHORT[r]}, {sname(sb)}, {C.MODEL_LABEL[m]} {x['variant']} "
                                  f"{CAP_SHORT[x['stratum']]}: Holm p {C.fmt_p(x['p_holm'])} → {C.fmt_p(q)} "
                                  f"(Δ {f1p(x['delta'])})")
    w("**Findings.**\n")
    w(f"1. **{tot} of {n_tests} unique Holm verdicts change ({len(tot_l)} of {n_tests // 3} under lenient scoring)** "
      f"when the pooled maths and multilingual tests use the cluster bootstrap (Table X11b): {len(lost)} lose and "
      f"{tot - len(lost)} gain Holm significance. {len(chb)} of the {tot} changes ({len(chb_l)} of the {len(tot_l)} "
      f"lenient) are boundary (cluster Holm p within ±{BOUNDARY} of 0.05), so only {tot - len(chb)} "
      f"({len(tot_l) - len(chb_l)} lenient) are clear changes.")
    if fam_changes:
        w("   Changed verdicts (‡ = boundary): " + "; ".join(
            txt(*f) + ("‡" if is_boundary(f[4]) else "") for f in fam_changes) + ".")
    if near:
        w(f"   Boundary tests whose verdict does not change ({len(near)}): " + "; ".join(txt(*f) for f in near) + ".")
    lv = {v: LOSS[("lenient", v)] for v in C.CORE_STEPS}
    w("   Holm-significant losses per version, own sets, lenient (Table X11c): " + "; ".join(
        f"{C.variant_label(v)} {a} → {b} of {n}" + (f" ({nb} boundary)" if nb else "")
        for v, (a, b, n, nb) in lv.items()) + ".")
    w(f"2. **Clustering widens the intervals little on average.** The SD of the cluster-bootstrap Δ is {min(lr):.2f}–{max(lr):.2f} "
      f"times the SD of the item-level bootstrap Δ (median {float(np.median(lr)):.2f}; lenient tests with at least one "
      f"discordant pair; B = {CLUSTER_BOOT:,})" + (", i.e. the language rows of one problem tend to change together."
                                                  if min(lr) > 1 else "; in some tests it is not wider."))
    mx = max((r for r in len_ if r["b"] + r["c"] > 0), key=lambda r: r["sd_ratio"])
    w("3. **Reading.** On average the dependence between the language rows of a problem does not inflate the "
      "precision of the pooled tests, but where the discordant rows concentrate in a few problems it does: the "
      f"largest SD ratio, {mx['sd_ratio']:.2f}, is {C.MODEL_LABEL[mx['model']]} {mx['variant']} "
      f"{CAP_SHORT[mx['stratum']]} ({sname(mx['item_set'])}"
      f", b/c {mx['b']}/{mx['c']}), McNemar p {C.fmt_p(mx['p_mcnemar'])} against cluster p {C.fmt_p(mx['p_cluster'])} "
      f"(Holm {C.fmt_p(mx['p_holm_mcnemar'])} → {C.fmt_p(mx['p_holm_cluster'])}). Verdicts move in both directions. "
      "With 30–50 MGSM problems the cluster bootstrap is itself approximate and can be liberal, so a verdict that changes "
      "should be read as borderline under either analysis, not as a corrected result. Per-language tests (one row per "
      "problem) are not affected. The cluster p is a sensitivity check and does not replace the McNemar tests reported "
      "in RQ2 (§3).\n")
    SUM = dict(losses_per_version={f"{r}:{v}": list(LOSS[(r, v)]) for (r, v) in LOSS}, boot=CLUSTER_BOOT,
               boundary_halfwidth=BOUNDARY, n_tests_clustered=n_cl, n_tests_in_families=n_tests,
               n_families_per_rule=n_fam, duplicate_own_set_models=[m for m in C.MODELS if dup[("lenient", m)]],
               verdict_changes=tot, verdict_changes_lenient=len(tot_l), verdict_changes_boundary=len(chb),
               verdict_changes_lenient_boundary=len(chb_l), n_lost=len(lost),
               boundary_unchanged=len(near), boundary_unchanged_lenient=len([x for x in near if x[0] == "lenient"]),
               max_mc_se_p=se_max,
               changes=[dict(rule=r, item_set=sb, model=m, variant=x["variant"], stratum=x["stratum"],
                             p_holm_mcnemar=x["p_holm"], p_holm_cluster=q, boundary=is_boundary(q))
                        for r, sb, m, x, q in fam_changes],
               sd_ratio_lenient=[min(lr), float(np.median(lr)), max(lr)],
               sd_ratio_all=[min(ratios), float(np.median(ratios)), max(ratios)])
    return "\n".join(L) + "\n", SUM


# ====================================================================== tables (CSV / JSON)

def write_tables(R):
    rows = []
    for (m, v, rule, s), a in R["acc_full"].items():
        b = R["acc_810"][(m, v, rule, s)]
        c = R["acc_ac"][(m, v, rule, s)]
        rec = R["bpw"][(m, v)]
        rows.append([m, v, round(rec["bpw"], 4), rule, s, a["k"], a["n"], round(a["acc"], 6) if a["n"] else "",
                     round(a["lo"], 6) if a["n"] else "", round(a["hi"], 6) if a["n"] else "",
                     b["k"], b["n"], round(b["acc"], 6) if b["n"] else "",
                     round(b["lo"], 6) if b["n"] else "", round(b["hi"], 6) if b["n"] else "",
                     c["k"], c["n"], round(c["acc"], 6) if c["n"] else "",
                     "; ".join(C.get_run(m, v).files)])
    C.write_csv(os.path.join(C.OUT_DIR, "rq2_accuracy.csv"),
                ["model", "variant", "bpw", "rule", "stratum", "k_full", "n_full", "acc_full", "lo_full", "hi_full",
                 "k_810", "n_810", "acc_810", "lo_810", "hi_810", "k_anchor_common", "n_anchor_common",
                 "acc_anchor_common", "source_files"], rows)

    rows = []

    def add(recs, subset, family):
        for x in recs:
            nl, nh = x["delta_ci_newcombe"]
            bl, bh = x["delta_ci_boot"]
            rows.append([x["model"], x["anchor"], x["variant"], subset, x["rule"], x["stratum"], x["n"], x["k_anchor"],
                         x["k_variant"], x["b"], x["c"], round(x["delta"], 6) if x["n"] else "",
                         "" if math.isnan(nl) else round(nl, 6), "" if math.isnan(nh) else round(nh, 6),
                         "" if math.isnan(bl) else round(bl, 6), "" if math.isnan(bh) else round(bh, 6),
                         x["p"] if x["n"] else "", x.get("p_holm", ""), x.get("holm_m", ""), family,
                         "; ".join(x["source"]),
                         ("bootstrap degenerate (no discordant pairs): use the Newcombe CI" if x["n"] and x["b"] + x["c"] == 0 and not math.isnan(bl) else "")])
    for rule in C.RULES:
        for m in C.MODELS:
            add(R["tf"][(rule, m)], "own_full_set", "per model, 16 tests (4 versions x 4 capabilities), own full set")
            add(R["t810"][(rule, m)], "COMMON810", "per model, 16 tests (4 versions x 4 capabilities), 810 set")
            add(R["fine_full"][(rule, m)], "own_full_set", "none (uncorrected)")
            add(R["fine_810"][(rule, m)], "COMMON810", "none (uncorrected)")
        add(R["extras"][rule], "own_full_set", f"Qwen 2B extras vs F16, {len(R['extras'][rule])} tests")
    C.write_csv(os.path.join(C.OUT_DIR, "rq2_tests_vs_anchor.csv"), *C.with_ci_test_flag(
                ["model", "anchor", "variant", "item_set", "rule", "stratum", "n_common", "k_anchor", "k_variant",
                 "b_anchor_only_right", "c_variant_only_right", "delta", "newcombe_lo", "newcombe_hi", "boot_lo",
                 "boot_hi", "p_mcnemar_exact", "p_holm", "holm_m", "holm_family", "source_files", "boot_note"], rows,
                "p_mcnemar_exact"))

    rows = [[m, v, rec["file"], round(rec["bpw"], 4), rec["params"], round(rec["tensor_bytes"]), rec["tensor_src"],
             rec["params_src"]] for (m, v), rec in R["bpw"].items()]
    C.write_csv(os.path.join(C.OUT_DIR, "rq2_bpw.csv"),
                ["model", "variant", "gguf", "bpw", "params", "tensor_bytes", "tensor_bytes_source", "params_source"],
                rows)


# ====================================================================== figures

def bpw(R, m, v):
    return R["bpw"][(m, v)]["bpw"]


STOCK_SHIFT = 1.07  # x factor for the hollow stock Q4_K_M marker in Figure RQ2-1


def _logx(ax, lo=3.3, hi=18.5):
    ax.set_xscale("log", base=2)
    ax.set_xlim(lo, hi)
    ticks = [t for t in (4, 5, 6, 8, 16) if lo <= t <= hi]
    ax.set_xticks(ticks)
    ax.set_xticklabels([str(t) for t in ticks])
    ax.xaxis.set_minor_locator(__import__("matplotlib").ticker.NullLocator())


def fig_capability_vs_bpw(R):
    plt = C.apply_style()
    from matplotlib.lines import Line2D
    fig, axes = plt.subplots(2, 3, figsize=(11.5, 7.4), sharey=True)
    axes = axes.ravel()
    dodge = dict(zip(CAPS, [0.982, 0.994, 1.006, 1.018]))
    imat = [v for v in C.CORE_STEPS if v != "Q4_K_M"]
    for ax, m in zip(axes, C.MODELS):
        anc = C.ANCHOR[m]
        for s in CAPS:
            col = C.CAPABILITY_COLOR[CAP_SHORT[s]]
            seq = [anc] + imat
            xs = [bpw(R, m, v) * dodge[s] for v in seq]
            accs = [R["acc_ac"][(m, v, "lenient", s)] for v in seq]
            ax.plot(xs, [100 * a["acc"] for a in accs], color=col, lw=1.6, zorder=2)
            for x, v, a in zip(xs, seq, accs):
                ax.errorbar(x, 100 * a["acc"], yerr=[[100 * (a["acc"] - a["lo"])], [100 * (a["hi"] - a["acc"])]],
                            fmt=C.VARIANT_MARKER[v], color=col, ms=8 if v == anc else 6, mfc=col,
                            mec="#222222" if v == anc else "white", mew=1.4 if v == anc else 0.8, elinewidth=0.9,
                            capsize=0, zorder=3)
            # stock Q4_K_M: same BPW as Q4_K_M-imml, drawn hollow and shifted RIGHT by 7 % (toward the anchor,
            # whose BPW is >= 8.5), so it can never sit on the next lower rung (W1 fix F2: Gemma's Q3_K_M-imml rung
            # is only 7 % below its Q4_K_M BPW)
            a = R["acc_ac"][(m, "Q4_K_M", "lenient", s)]
            x = bpw(R, m, "Q4_K_M") * dodge[s] * STOCK_SHIFT
            ax.errorbar(x, 100 * a["acc"], yerr=[[100 * (a["acc"] - a["lo"])], [100 * (a["hi"] - a["acc"])]],
                        fmt="v", color=col, mfc="white", mec=col, mew=1.4, ms=6, elinewidth=0.9, capsize=0, zorder=3)
        ax.set_title(C.MODEL_LABEL[m], color="#222222", loc="left", fontweight="bold")
        ax.axvline(bpw(R, m, anc), color="#bbbbbb", lw=0.8, zorder=1)
        ax.text(bpw(R, m, anc) * 1.04, 3, "anchor\n" + C.variant_label(anc).replace(" (Mac CPU)", "\n(Mac CPU)"),
                fontsize=7, color="#555555", va="bottom")
        _logx(ax, 3.3, bpw(R, m, anc) * 1.3)
        ax.set_ylim(0, 100)
        ax.tick_params(labelleft=True)
        ax.set_xlabel("bits per weight (log scale)")
        n = {s: R["acc_ac"][(m, anc, "lenient", s)]["n"] for s in CAPS}
        note = "n = " + ", ".join(f"{CAP_SHORT[s][:4]}. {n[s]}" for s in CAPS)
        ax.text(0.02, 0.98, note, transform=ax.transAxes, fontsize=6.8, va="top", color="#555555")
    for ax in axes[[0, 3]]:
        ax.set_ylabel("accuracy (%), Wilson 95 % CI")
    axes[4].set_ylabel("accuracy (%), Wilson 95 % CI")
    leg = axes[5]
    leg.axis("off")
    h1 = [Line2D([], [], color=C.CAPABILITY_COLOR[CAP_SHORT[s]], marker="o", lw=1.6, label=CAP_SHORT[s] + " ("
                 + {"cap:knowledge": "MMLU", "cap:commonsense": "ARC-C + HellaSwag", "cap:maths": "GSM8K + MGSM",
                    "cap:multilingual": "MGSM, 6 languages"}[s] + ")") for s in CAPS]
    h2 = [Line2D([], [], color="#444444", marker="s", ls="", mec="#222222", mew=1.4, ms=8, label="anchor (F16 or Q8_0)"),
          Line2D([], [], color="#444444", marker="v", ls="", mfc="white", mew=1.4, label="Q4_K_M stock (hollow, shifted right 7 %)"),
          Line2D([], [], color="#444444", marker="o", ls="", label="Q4_K_M-imml"),
          Line2D([], [], color="#444444", marker="^", ls="", label="Q3_K_M-imml"),
          Line2D([], [], color="#444444", marker="D", ls="", label="Q2_K-imml")]
    l1 = leg.legend(handles=h1, title="capability (colour; not the model colours)", loc="upper left", alignment="left")
    leg.add_artist(l1)
    leg.legend(handles=h2, title="version (marker)", loc="lower left", alignment="left")
    fig.suptitle("Accuracy by capability versus bits per weight (Mac, lenient scoring, items common with the anchor)",
                 x=0.01, ha="left", fontsize=11)
    fig.tight_layout()
    paths = C.save_fig(fig, "fig_rq2_capability_vs_bpw")
    plt.close(fig)
    return paths


def fig_delta_heatmap(R):
    plt = C.apply_style()
    from matplotlib.colors import LinearSegmentedColormap, TwoSlopeNorm
    from matplotlib.patches import Rectangle
    rows, labels, models = [], [], []
    for m in C.MODELS:
        by = {(x["variant"], x["stratum"]): x for x in R["tf"][("lenient", m)]}
        for v in C.CORE_STEPS:
            rows.append([by[(v, s)] for s in CAPS])
            labels.append(f"{C.MODEL_LABEL[m]} · {C.variant_label(v)}")
            models.append(m)
    D = np.array([[100 * x["delta"] for x in r] for r in rows])
    vmax = 5 * math.ceil(np.abs(D).max() / 5)
    cmap = LinearSegmentedColormap.from_list("div", [C.OKABE_ITO["vermillion"], "#f0efec", C.OKABE_ITO["blue"]])
    norm = TwoSlopeNorm(vmin=-vmax, vcenter=0, vmax=vmax)
    fig, ax = plt.subplots(figsize=(8.4, 8.6))
    im = ax.imshow(D, cmap=cmap, norm=norm, aspect="auto")
    ax.grid(False)
    for i, r in enumerate(rows):
        for j, x in enumerate(r):
            sig = x["p_holm"] < ALPHA
            txt = f"{100 * x['delta']:+.1f}" + ("*" if sig else "")
            dark = abs(100 * x["delta"]) > 0.72 * vmax
            ax.text(j, i, txt, ha="center", va="center", fontsize=8.5, fontweight="bold" if sig else "normal",
                    color="white" if dark else "#222222")
            if sig:
                ax.add_patch(Rectangle((j - 0.48, i - 0.46), 0.96, 0.92, fill=False, ec="#222222", lw=1.3))
    ax.set_xticks(range(len(CAPS)))
    ax.set_xticklabels([CAP_SHORT[s] for s in CAPS])
    ax.xaxis.tick_top()
    ax.set_yticks(range(len(labels)))
    ax.set_yticklabels(labels, fontsize=8)
    ax.tick_params(axis="y", pad=4, length=0)
    for k in range(1, len(C.MODELS)):
        ax.axhline(4 * k - 0.5, color="white", lw=3)
    # No model colour chips: in this figure vermillion/blue mean loss/gain, not Phi-4-mini / Qwen3.5 2B (W1 fix S4).
    ax.set_xlim(-0.5, len(CAPS) - 0.5)
    for sp in ax.spines.values():
        sp.set_visible(False)
    cb = fig.colorbar(im, ax=ax, fraction=0.04, pad=0.02)
    cb.set_label("Δ accuracy vs anchor (percentage points)")
    cb.outline.set_visible(False)
    ax.set_title("Δ accuracy vs the model's anchor (lenient scoring; paired, items common with the anchor)\n"
                 "* and box = Holm-adjusted exact McNemar p < 0.05 (family: 16 tests per model)",
                 fontsize=9.5, loc="left", pad=28)
    fig.text(0.01, 0.005, "Qwen3.5 4B: maths n = 116, multilingual n = 86 (its Q8_0 anchor has no MGSM th, bn, sw). "
             "Gemma 4 E2B and Qwen3.5 4B anchors ran on the Mac CPU, their other versions on Metal.",
             fontsize=7.5, color="#555555", ha="left", va="bottom")
    fig.tight_layout(rect=(0, 0.02, 1, 1))
    paths = C.save_fig(fig, "fig_rq2_delta_heatmap")
    plt.close(fig)
    return paths


def fig_mgsm_languages(R):
    plt = C.apply_style()
    from matplotlib.lines import Line2D
    fig, axes = plt.subplots(2, 3, figsize=(11.5, 7.0), sharey=True)
    dodge = dict(zip(C.MODELS, [0.976, 0.988, 1.0, 1.012, 1.024]))
    imat = [v for v in C.CORE_STEPS if v != "Q4_K_M"]
    drawn = []  # (ax, lang, model, version, x, y, ms) in drawing order, for the overlap check below
    for ax, l in zip(axes.ravel(), C.LANGS):
        s = f"lang:{l}"
        for m in C.MODELS:
            col, ls = C.MODEL_COLOR[m], C.MODEL_LINESTYLE[m]
            anc = C.ANCHOR[m]
            seq = [v for v in [anc] + imat if R["acc_810"][(m, v, "lenient", s)]["n"]]
            xs = [bpw(R, m, v) * dodge[m] for v in seq]
            accs = [R["acc_810"][(m, v, "lenient", s)] for v in seq]
            ax.plot(xs, [100 * a["acc"] for a in accs], color=col, ls=ls, lw=1.5, zorder=2)
            for x, v, a in zip(xs, seq, accs):
                ax.errorbar(x, 100 * a["acc"], yerr=[[100 * (a["acc"] - a["lo"])], [100 * (a["hi"] - a["acc"])]],
                            fmt=C.VARIANT_MARKER[v], color=col, ms=7 if v == anc else 5,
                            mec="#222222" if v == anc else "white", mew=1.2 if v == anc else 0.6,
                            elinewidth=0.7, alpha=0.95, ecolor=col, capsize=0, zorder=3)
                drawn.append((ax, l, m, v, x, 100 * a["acc"], 7 if v == anc else 5))
        ax.set_title(f"MGSM {l}", loc="left", fontweight="bold", color="#222222")
        _logx(ax)
        ax.set_ylim(-2, 104)
        ax.set_yticks(range(0, 101, 20))
        ax.tick_params(labelleft=True)
        ax.set_xlabel("bits per weight (log scale)")
        if l in ("th", "bn", "sw"):
            ax.text(0.98, 0.98, "no Qwen3.5 4B anchor items", transform=ax.transAxes, ha="right", va="top",
                    fontsize=7, color="#555555")
        if l == "ja":
            ax.text(0.98, 0.98, "Qwen3.5 4B anchor: n = 26", transform=ax.transAxes, ha="right", va="top",
                    fontsize=7, color="#555555")
    for ax in axes[:, 0]:
        ax.set_ylabel("accuracy (%), Wilson 95 % CI")
    h = [Line2D([], [], color=C.MODEL_COLOR[m], ls=C.MODEL_LINESTYLE[m], lw=1.8, label=C.MODEL_LABEL[m])
         for m in C.MODELS]
    h += [Line2D([], [], color="#444444", marker="s", ls="", mec="#222222", label="anchor"),
          Line2D([], [], color="#444444", marker="o", ls="", label="Q4_K_M-imml"),
          Line2D([], [], color="#444444", marker="^", ls="", label="Q3_K_M-imml"),
          Line2D([], [], color="#444444", marker="D", ls="", label="Q2_K-imml")]
    fig.legend(handles=h, loc="lower center", ncol=9, fontsize=7.5, bbox_to_anchor=(0.5, -0.005))
    fig.suptitle("MGSM accuracy per language versus bits per weight (Mac, lenient, 810-item set: 30 items per "
                 "language per version)", x=0.01, ha="left", fontsize=11)
    fig.tight_layout(rect=(0, 0.04, 1, 1))
    # W1 fix FN1: a marker of an earlier-drawn model that is covered by a later model's marker (centres closer than
    # 0.8 × the mean marker size, in points on the final layout) is drawn again, smaller, on top; listed in the caption
    over = []
    for i, (ax, l, m, v, x, y, ms) in enumerate(drawn):
        px = ax.transData.transform((x, y))
        for ax2, l2, m2, v2, x2, y2, ms2 in drawn[i + 1:]:
            if ax2 is not ax or m2 == m:
                continue
            d_pt = float(np.hypot(*(ax.transData.transform((x2, y2)) - px))) * 72 / fig.dpi
            if d_pt < 0.8 * (ms + ms2) / 2:
                over.append((l, m, v, y, m2, v2, y2))
                ax.plot(x, y, marker=C.VARIANT_MARKER[v], color=C.MODEL_COLOR[m], ms=0.5 * ms, mec="#222222",
                        mew=0.5, ls="none", zorder=5)
                break
    R["mgsm_fig_overlaps"] = over
    paths = C.save_fig(fig, "fig_rq2_mgsm_languages")
    plt.close(fig)
    return paths


# ====================================================================== markdown

def cell(a):
    return C.acc_cell(a) + (f" ({a['n']})" if a["n"] else "")


def test_cell(x, holm=True):
    if not x["n"]:
        return "– (no common items)"
    s = f"{100 * x['delta']:+.1f} ({x['b']}/{x['c']}, p {C.fmt_p(x['p'])}"
    if holm:
        s += f", p_H {C.fmt_p(x['p_holm'])}"
    s += ")"
    return ("**" + s + "**") if (x["p_holm"] if holm else x["p"]) < ALPHA else s


def src_list(m, variants):
    return "; ".join(C.get_run(m, v).source() for v in variants)


def build_md(R, figs):
    L = []
    w = L.append
    S = R["summary"]
    w("# RQ2 — Which capabilities degrade, and at how many bits? (per-capability accuracy versus bits per weight)\n")
    w("Generated by `scripts/analysis/final/rq2.py` (imports `scripts/analysis/final/common.py`); do not edit by hand. "
      "All paths are relative to `fyp-bench/`. Accuracy runs: `results/quant/acc/mac-<model>-<variant>{,-mc,-math30}"
      ".jsonl` (Mac; Metal except the Gemma and Qwen3.5 4B Q8_0 anchors, which ran on the Mac CPU). Machine-readable "
      "tables: `results/analysis/master_final/rq2_accuracy.csv`, `rq2_tests_vs_anchor.csv`, `rq2_bpw.csv`, "
      "`rq2_summary.json`.\n")
    w("## Findings\n")
    for i, t in enumerate(S["findings"], 1):
        w(f"{i}. {t}")
    w("")

    w("## Definitions\n")
    w(f"- **Capabilities.** {C.CAPABILITY_TEXT}. Maths and multilingual overlap (MGSM is in both).")
    w("- **Accuracy** = k/n in %, with a Wilson 95 % interval, written `acc [lo, hi] (n)`.")
    w("- **Paired test** = exact two-sided McNemar (binomial test on the discordant pairs, `bench.flips.mcnemar_exact`) "
      "on the items both runs completed. **b** = anchor-only-right, **c** = variant-only-right. "
      "**Δ** = variant − anchor on those common items, in points; its 95 % CI is the Newcombe (method 10) paired "
      "interval (a paired bootstrap over items, seed 20261202, B = 10,000, is in `rq2_tests_vs_anchor.csv`).")
    w(f"- **Holm.** {C.HOLM_FAMILY_TEXT} Each scoring rule is its own family. The 810-set tables use the same 16 tests "
      "restricted to the 810 set, again one family per model. Significance = p < 0.05 under the stated correction "
      "(Holm-adjusted p wherever a Holm family is named; uncorrected otherwise); a non-significant test is "
      "reported as \"no detectable difference\", never as \"no effect\".")
    w("- **MGSM dependence (added in W3a).** The pooled maths and multilingual McNemar tests treat the 6 language rows "
      "of an MGSM problem as independent. A cluster-bootstrap sensitivity analysis (problems resampled with all their "
      "language rows) is in `rq2_cluster_bootstrap.md` (MASTER_ANALYSIS §5.11) and `rq2_cluster_bootstrap.csv`; the "
      "McNemar results below remain the reported results.")
    w(f"- **Scoring rules** (only maths is affected: {R['mc_capped'][0]} of the {R['mc_capped'][1]:,} multiple-choice "
      f"rows of the {R['mc_capped'][2]} runs used here are capped):")
    for r in C.RULES:
        w(f"  - {C.RULE_TEXT[r]}.")
    w(f"- **Bits per weight (BPW).** {C.BPW_TEXT} Q4_K_M and Q4_K_M-imml have the same tensor types and so the same "
      "BPW. Per-file BPW and its source: `results/analysis/master_final/rq2_bpw.csv`.")
    w(f"- **Anchors.** " + "; ".join(f"{C.MODEL_LABEL[m]}: {C.ANCHOR_NOTE[m]}" for m in C.MODELS) + ".")
    w(f"- **Integrity check.** Re-scoring every row of the {R['rescore']['runs']} runs used here with the frozen "
      f"`bench.score.score` reproduced the stored `correct` and `parsed_answer` on {R['rescore']['rows']:,} rows with "
      f"{R['rescore']['mismatches']} mismatches; item benchmark/language metadata mismatches: "
      f"{R['rescore']['metadata_mismatches']}.\n")

    # ------------------------------------------------------------------ per model
    w("## 1. Per model: accuracy by capability and version, and Δ against the anchor\n")
    tno = 0
    for m in C.MODELS:
        anc = C.ANCHOR[m]
        lad = C.ladder(m)
        a_run = C.anchor_run(m)
        full = len(a_run.expected)
        w(f"### 1.{C.MODELS.index(m) + 1} {C.MODEL_LABEL[m]} (anchor: {C.variant_label(anc)})\n")
        if m == "qwen3.5-4b":
            miss = [l for l in C.LANGS if not a_run.ids(stratum=f"lang:{l}")]
            nl = {l: len(a_run.ids(stratum=f"lang:{l}")) for l in C.LANGS}
            w(f"The anchor run is partial: {a_run.n} of {full} items; maths {len(a_run.ids(stratum='cap:maths'))}/210 "
              f"(GSM8K {len(a_run.ids(stratum='bench:gsm8k'))}, MGSM " +
              ", ".join(f"{l} {nl[l]}" for l in C.LANGS if nl[l]) + f"); **no anchor items for MGSM "
              f"{', '.join(miss)}**. All Δ tests use only these common items (maths n = "
              f"{len(a_run.ids(stratum='cap:maths'))}, multilingual n = {len(a_run.ids(stratum='cap:multilingual'))}), "
              f"so the Qwen3.5 4B maths and multilingual Δ exclude {', '.join(miss)}, which include "
              f"{' and '.join(R['q4b_low']['common_low'])}, the two lowest-scoring MGSM languages of every other "
              "Qwen3.5 4B version (Table RQ2-18).\n")
        tno += 1
        assert tno == H.T_ACC[C.MODELS.index(m)]
        w(f"**Table RQ2-{tno}. {C.MODEL_LABEL[m]}: accuracy (%) by capability, own full item set "
          f"({full:,} items), lenient scoring.**\n")
        hdr = ["version", "BPW", "overall", "knowledge", "commonsense", "maths", "multilingual (MGSM)"]
        rows = []
        for v in lad:
            rows.append([C.variant_label(v), f"{bpw(R, m, v):.2f}"] +
                        [cell(R["acc_full"][(m, v, "lenient", s)]) for s in ["overall"] + CAPS])
        w(C.md_table(hdr, rows))
        note = ""
        if m == "qwen3.5-4b":
            ac = {v: R["acc_ac"][(m, v, "lenient", "cap:maths")] for v in C.CORE_STEPS}
            am = {v: R["acc_ac"][(m, v, "lenient", "cap:multilingual")] for v in C.CORE_STEPS}
            note = (" The anchor row uses 716 items (maths 116, multilingual 86: no MGSM th, bn, sw, the hardest "
                    "languages), the version rows 810, so the maths and multilingual columns are not like for like. "
                    "On the anchor's items the versions score: maths "
                    + ", ".join(f"{C.variant_label(v)} {100 * ac[v]['acc']:.1f}" for v in C.CORE_STEPS)
                    + "; multilingual " + ", ".join(f"{C.variant_label(v)} {100 * am[v]['acc']:.1f}" for v in C.CORE_STEPS)
                    + " (paired comparison in the Δ table below).")
        w(f"\nSources: {src_list(m, lad)}. BPW: `rq2_bpw.csv`. Cells: accuracy [Wilson 95 % CI] (n items).{note}\n")

        tno += 1
        assert tno == H.T_FINE[C.MODELS.index(m)]
        w(f"**Table RQ2-{tno}. {C.MODEL_LABEL[m]}: accuracy (%) per benchmark and per MGSM language, own full item "
          "set, lenient.**\n")
        hdr = ["version"] + [FINE_LABEL[s] for s in FINE]
        rows = [[C.variant_label(v)] + [cell(R["acc_full"][(m, v, "lenient", s)]) for s in FINE] for v in lad]
        w(C.md_table(hdr, rows))
        w(f"\nSources: as Table RQ2-{tno - 1}. MMLU = knowledge and pooled MGSM = multilingual in Table RQ2-{tno - 1}."
          + (" \"–\" = no items in the anchor run." if m == "qwen3.5-4b" else "") + "\n")

        tno += 1
        assert tno == H.T_DELTA[C.MODELS.index(m)]
        w(f"**Table RQ2-{tno}. {C.MODEL_LABEL[m]}: Δ vs {C.variant_label(anc)} by capability (lenient), paired exact "
          "McNemar on common items, Holm within the model (16 tests).**\n")
        hdr = ["version", "capability", "n common", "anchor %", "variant %", "Δ points [Newcombe 95 % CI]", "b/c",
               "p (raw)", "p (Holm)", "Holm p < 0.05"]
        rows = []
        for x in R["tf"][("lenient", m)]:
            rows.append([C.variant_label(x["variant"]), CAP_SHORT[x["stratum"]], x["n"], f1(x["acc_anchor"]),
                         f1(x["acc_variant"]), C.fmt_delta(x["delta"], x["delta_ci_newcombe"]), f"{x['b']}/{x['c']}",
                         C.fmt_p(x["p"]), C.fmt_p(x["p_holm"]),
                         ("**yes, loss**" if x["delta"] < 0 else "**yes, gain**") if x["p_holm"] < ALPHA else "no"])
        w(C.md_table(hdr, rows))
        w(f"\nSources: {src_list(m, lad)}. b = anchor-only-right, c = variant-only-right. Holm family = the 16 rows of "
          "this table.\n")

        tno += 1
        assert tno == H.T_LANG[C.MODELS.index(m)]
        w(f"**Table RQ2-{tno}. {C.MODEL_LABEL[m]}: Δ vs anchor per benchmark and per MGSM language (lenient), cell = "
          "Δ points (b/c, raw p); uncorrected, bold = raw p < 0.05.**\n")
        by = {(x["variant"], x["stratum"]): x for x in R["fine_full"][("lenient", m)]}
        hdr = ["version"] + [f"{FINE_LABEL[s]} (n {by[(C.CORE_STEPS[0], s)]['n']})" for s in FINE]
        rows = [[C.variant_label(v)] + [test_cell(by[(v, s)], holm=False) for s in FINE] for v in C.CORE_STEPS]
        w(C.md_table(hdr, rows))
        w(f"\nSources: as Table RQ2-{tno - 1}. These {len(C.CORE_STEPS) * len(FINE)} tests are not multiplicity-"
          "corrected; read them as descriptive.\n")

    # ------------------------------------------------------------------ cross-model on 810
    w("## 2. Cross-model comparison on the common 810-item set\n")
    w(f"Item set: {C.SUBSET_TEXT['COMMON810']}. For Llama 3.2 1B and Qwen3.5 2B this is a subset of their 1,050 items "
      "(GSM8K 30 of 150, MGSM 30 of 50 per language); the Qwen3.5 4B anchor has 716 of the 810 items.\n")
    tno += 1
    assert tno == H.T_810ACC
    w(f"**Table RQ2-{tno}. Accuracy (%) by capability on the 810 set, lenient.**\n")
    hdr = ["model", "version", "BPW", "overall", "knowledge", "commonsense", "maths", "multilingual"]
    rows = []
    for m in C.MODELS:
        for v in C.ladder(m):
            rows.append([C.MODEL_LABEL[m], C.variant_label(v), f"{bpw(R, m, v):.2f}"] +
                        [cell(R["acc_810"][(m, v, "lenient", s)]) for s in ["overall"] + CAPS])
    w(C.md_table(hdr, rows))
    w("\nSources: the 25 core-ladder runs `results/quant/acc/mac-<model>-<variant>{,-mc,-math30}.jsonl` listed in "
      "§1, restricted to the 810 item ids of `requests/xplat810-nothink.jsonl`. Accuracies across models on this set "
      "share items, so they are directly comparable, except the Qwen3.5 4B anchor (716 items; its maths and "
      "multilingual cells lack MGSM th, bn and sw, so they are not comparable with the other rows; see the note to the "
      "Qwen3.5 4B accuracy table for the versions on the anchor's items).\n")
    tno += 1
    assert tno == H.T_810D
    w(f"**Table RQ2-{tno}. Δ vs anchor on the 810 set (lenient), cell = Δ points (b/c, raw p, Holm p); bold = Holm p "
      "< 0.05; Holm family = the 16 tests of that model on this set.**\n")
    hdr = ["model", "version"] + [f"{CAP_SHORT[s]}" for s in CAPS]
    rows = []
    for m in C.MODELS:
        by = {(x["variant"], x["stratum"]): x for x in R["t810"][("lenient", m)]}
        for v in C.CORE_STEPS:
            rows.append([C.MODEL_LABEL[m], C.variant_label(v)] + [test_cell(by[(v, s)]) for s in CAPS])
    w(C.md_table(hdr, rows))
    n810 = {m: {s: next(x["n"] for x in R["t810"][("lenient", m)] if x["stratum"] == s) for s in CAPS} for m in C.MODELS}
    w("\nCommon n per capability: " + "; ".join(
        f"{C.MODEL_LABEL[m]} " + "/".join(str(n810[m][s]) for s in CAPS) for m in C.MODELS)
      + " (knowledge/commonsense/maths/multilingual). Sources: as Table RQ2-" + str(tno - 1) + ".")
    if R["diff810"]:
        w("\nHolm verdicts that differ between the full 1,050-item set (§1) and the 810 set (Llama 3.2 1B and Qwen3.5 2B "
          "only; smaller n on the 810 set):\n")
        for m, (v, s), f, g in R["diff810"]:
            w(f"- {C.MODEL_LABEL[m]} {C.variant_label(v)} {CAP_SHORT[s]}: full set Δ {100 * f['delta']:+.1f} "
              f"(n {f['n']}, {f['b']}/{f['c']}, p_H {C.fmt_p(f['p_holm'])}) vs 810 set Δ {100 * g['delta']:+.1f} "
              f"(n {g['n']}, {g['b']}/{g['c']}, p_H {C.fmt_p(g['p_holm'])}).")
    w("")

    # ------------------------------------------------------------------ scoring sensitivity
    w("## 3. Scoring-rule sensitivity for maths (lenient / strict / capped = wrong)\n")
    tno += 1
    assert tno == H.T_CAP
    w(f"**Table RQ2-{tno}. Maths cap rate (finish_reason = length, max_tokens 512) per version, own full set.**\n")
    hdr = ["model"] + [C.variant_label(v).replace(" (Mac CPU)", "") if i else "anchor" for i, v in
                       enumerate([None] + C.CORE_STEPS)]
    rows = []
    for m in C.MODELS:
        row = [C.MODEL_LABEL[m]]
        for v in C.ladder(m):
            c = R["cap"][(m, v)]
            row.append(f"{c['k']}/{c['n']} ({100 * c['rate']:.1f} %)")
        rows.append(row)
    w(C.md_table(hdr, rows))
    w("\nSources: the maths files `results/quant/acc/mac-<model>-<variant>{.jsonl,-math30.jsonl}` (field "
      "`finish_reason`). Anchor column = F16 (Llama, Qwen 2B) or Q8_0 (others; Gemma and Qwen 4B on the Mac CPU).\n")
    tno += 1
    assert tno == H.T_SENS
    w(f"**Table RQ2-{tno}. Maths and multilingual Δ vs anchor under the three scoring rules (own full set); cell = Δ "
      "points (b/c, Holm p); bold = Holm p < 0.05. Holm family = the model's 16 capability tests under that rule.**\n")
    hdr = ["model", "version", "capability", "anchor % (len / strict / capped=wrong)", "lenient", "strict",
           "capped=wrong"]
    rows = []
    for m in C.MODELS:
        by = {rule: {(x["variant"], x["stratum"]): x for x in R["tf"][(rule, m)]} for rule in C.RULES}
        for v in C.CORE_STEPS:
            for s in ["cap:maths", "cap:multilingual"]:
                xs = [by[rule][(v, s)] for rule in C.RULES]
                cells = []
                for x in xs:
                    t = f"{100 * x['delta']:+.1f} ({x['b']}/{x['c']}, {C.fmt_p(x['p_holm'])})"
                    cells.append("**" + t + "**" if x["p_holm"] < ALPHA else t)
                rows.append([C.MODEL_LABEL[m], C.variant_label(v), CAP_SHORT[s],
                             " / ".join(f1(x["acc_anchor"]) for x in xs)] + cells)
    w(C.md_table(hdr, rows))
    w("\nSources: as §1. Knowledge and commonsense are identical under the three rules (no capped MC rows), so they are "
      "not repeated; they stay in each rule's Holm family.\n")
    w("**Do any significance verdicts change with the scoring rule?**\n")
    hol = [c for c in R["changes"] if c[0] == "holm"]
    raw = [c for c in R["changes"] if c[0] == "raw"]
    if not hol:
        w(f"- Capability level (Holm, 5 models × 16 tests × 3 rules): **no verdict changes**.")
    else:
        w(f"- Capability level (Holm, 5 models × 16 tests per rule): **{len(hol)} verdict change(s)**:")
        for _, m, (v, s), d in hol:
            w(f"  - {C.MODEL_LABEL[m]} {C.variant_label(v)} {CAP_SHORT[s]}: " + "; ".join(
                f"{RULE_SHORT[r]} Δ {100 * d[r]['delta']:+.1f} ({d[r]['b']}/{d[r]['c']}, p_H {C.fmt_p(d[r]['p_holm'])})"
                for r in C.RULES) + ".")
    if not raw:
        w("- Per-benchmark / per-language level (raw p): no verdict changes.")
    else:
        w(f"- Per-benchmark / per-language level (GSM8K and MGSM per language, raw p, uncorrected): **{len(raw)} "
          "verdict change(s)**:")
        for _, m, (v, s), d in raw:
            w(f"  - {C.MODEL_LABEL[m]} {C.variant_label(v)} {FINE_LABEL[s]} (n {d['lenient']['n']}): " + "; ".join(
                f"{RULE_SHORT[r]} Δ {100 * d[r]['delta']:+.1f} ({d[r]['b']}/{d[r]['c']}, p {C.fmt_p(d[r]['p'])})"
                for r in C.RULES) + ".")
    w("\nAll three rules for every stratum (including per language) are in `rq2_tests_vs_anchor.csv` (column `rule`).\n")

    # ------------------------------------------------------------------ Qwen 2B extras
    w("## 4. Supplement: Qwen3.5 2B extra recipes against F16\n")
    tno += 1
    assert tno == H.T_EXTRA
    w(f"**Table RQ2-{tno}. Qwen3.5 2B extra recipes: accuracy (%) by capability (own full set, lenient) and Δ vs F16 "
      "(b/c, raw p, Holm p). Holm family = the "
      f"{len(R['extras']['lenient'])} tests of this table (separate from the core-ladder family).**\n")
    hdr = ["version", "BPW", "knowledge", "commonsense", "maths", "multilingual"]
    by = {(x["variant"], x["stratum"]): x for x in R["extras"]["lenient"]}
    rows = []
    for v in EXTRAS:
        row = [C.variant_label(v), f"{bpw(R, 'qwen3.5-2b', v):.2f}"]
        for s in CAPS:
            a = R["acc_full"][("qwen3.5-2b", v, "lenient", s)]
            row.append("–" if not a["n"] else cell(a) + "; Δ " + test_cell(by[(v, s)]))
        rows.append(row)
    w(C.md_table(hdr, rows))
    w(f"\nSources: {src_list('qwen3.5-2b', ['F16'] + EXTRAS)}. Q4_K_M-imkn (imatrix without maths text) has maths items "
      "only. Not included: Q4_K_M-imml on the Mac CPU and the F16 repeat (backend noise floor, RQ3), and Q2_K-imkn "
      "(stopped at 54/450 items; not reportable).\n")

    # ------------------------------------------------------------------ power
    P = R["power"]
    w("## 5. Sample size and power\n")
    w(f"With the exact two-sided McNemar test, p < 0.05 needs at least {P['m_min']} discordant pairs all in one "
      f"direction (p = {C.fmt_p(P['p_at_m_min'])} at {P['m_min']}/0). So the smallest Δ that can reach significance "
      f"is {P['m_min']}/n, and only when the variant gains no item at all; with gains as well, the needed Δ is larger. "
      "Holm makes the bar higher still (Holm column below).\n")
    tno += 1
    assert tno == H.T_POWER
    w(f"**Table RQ2-{tno}. Smallest possible significant |Δ| (uncorrected and under Holm), the Wilson 95 % CI "
      "half-width at 50 % accuracy, and an approximate minimum detectable difference (MDE) at 80 % power, by n.**\n")
    M = P["mde80"]
    EP = P["mde80_exact_power"]
    def _mc(n, j):
        if n not in M:
            return "–"
        bad = "†" if M[n][2 + j] > M[n][0] else ""  # MDE > ψ is impossible (|Δ| ≤ ψ)
        if bad:  # W1 fix R3-SF1/S5: the power function clamps q to 1, i.e. it gives the power at |Δ| = ψ
            return f"{100 * M[n][2 + j]:.1f}{bad} (max. power {EP[n][j]:.2f}, at |Δ| = ψ)"
        return f"{100 * M[n][2 + j]:.1f} (power {EP[n][j]:.2f})"
    rows = [[n, f"{100 * d:.1f}", f"{100 * P['m_min_holm'] / n:.1f}", f"±{100 * (hi - lo) / 2:.1f}",
             (f"{M[n][0]:.2f} ({M[n][1]})" if n in M else "–"), _mc(n, 0), _mc(n, 1)] for n, d, (lo, hi) in P["rows"]]
    ok = [n for n in M if M[n][2] <= M[n][0] and M[n][3] <= M[n][0]]
    broken = sorted(n for n in M if M[n][2] > M[n][0])
    broken16 = sorted(n for n in M if M[n][3] > M[n][0])
    assert all(EP[n][0] < 0.8 for n in broken) and all(EP[n][1] < 0.8 for n in broken16)  # text: 'below 0.80'
    big = [n for n in ok if n >= 80]
    w(C.md_table(["n (items)", f"smallest significant |Δ|, uncorrected (points, b/c = {P['m_min']}/0)",
                  f"smallest Holm-significant |Δ| as the family's most significant test (points, b/c = "
                  f"{P['m_min_holm']}/0, p < 0.05/16)", "Wilson half-width at k = n/2 (points)",
                  "median observed discordant share ψ (tests)",
                  "approx. MDE at 80 % power, α = 0.05 (points; exact power of the exact test at it)",
                  "approx. MDE at 80 % power, α = 0.05/16 (points; exact power at it)"], rows))
    w(f"\nThe Holm column: in a 16-test family the smallest p is compared with 0.05/16 = {P['alpha_holm1']:.6f}, which "
      f"needs at least {P['m_min_holm']} one-directional discordant pairs (p = {C.fmt_p(P['p_at_m_min_holm'])} at "
      f"{P['m_min_holm']}/0); later tests in the Holm order face a looser bar. MDE = (z(1 − α/2) + z(0.80)) × "
      "√(ψ / n), the normal-approximation formula of `extras_helpers.mde_paired`, with ψ = (b + c) / n taken as the "
      "median over the lenient own-set tests of that n in `rq2_tests_vs_anchor.csv` (capability, benchmark and "
      "language tests). It is a normal approximation to the exact test. Dropping the Δ² term makes it conservative "
      "(more so as the MDE approaches ψ), while the exact McNemar test is itself conservative; the exact power of the "
      "exact test at each printed MDE (`extras_helpers.mcnemar_exact_power`) shows the net effect. At α = 0.05 and "
      f"n ≥ {min(big)} it is {min(EP[n][0] for n in big):.2f}–{max(EP[n][0] for n in big):.2f}, so the MDE is "
      f"slightly optimistic; at α = 0.05/16 and n ≥ {min(big)} it is {min(EP[n][1] for n in big):.2f}–"
      f"{max(EP[n][1] for n in big):.2f}. † = the MDE exceeds ψ, which is impossible because |Δ| ≤ ψ, so the formula "
      f"breaks down there (α = 0.05: n = {', '.join(map(str, broken))}; α = 0.05/16: n = "
      f"{', '.join(map(str, broken16))}). In † cells the power shown is at the largest possible |Δ| = ψ (all "
      "discordant pairs one-directional): even then it is below 0.80, so at these n and ψ no shift reaches 80 % "
      "power; use the smallest-significant |Δ| columns there. The MDE is also approximate because ψ "
      "varies by version (larger at Q2_K-imml). '–' = no test of this n.")
    w("\nObserved Newcombe 95 % CI half-width of the per-language Δ (lenient, own full set; min / median / max over "
      "tests): " + "; ".join(f"n = {n}: {100 * a:.1f} / {100 * b:.1f} / {100 * c:.1f} points ({k} tests)"
                             for n, (a, b, c, k) in P["obs_halfwidth"].items()) +
      ". Source: `rq2_tests_vs_anchor.csv`.\n")
    w("Per-language n is 50 (Llama, Qwen 2B, full set) or 30 (810 set, and the only set for Gemma, Phi and Qwen 4B; "
      f"26 for Qwen 4B ja, 0 for its th/bn/sw anchor). At these n only losses of {100 * P['m_min'] / 50:.0f}–"
      f"{100 * P['m_min'] / 26:.0f} points or more (n = 50, 30, 26) can reach significance, so a non-significant per-language result "
      "does not show that a language is robust.\n")

    # ------------------------------------------------------------------ figures
    w("## 6. Figures\n")
    cap_n = "; ".join(f"{C.MODEL_LABEL[m]} " + "/".join(
        str(R["acc_ac"][(m, C.ANCHOR[m], "lenient", s)]["n"]) for s in CAPS) for m in C.MODELS)
    w(f"![Figure RQ2-1](../../figures/final/fig_rq2_capability_vs_bpw.png)\n")
    w("**Figure RQ2-1: accuracy by capability versus bits per weight, one panel per model.** Mac, lenient scoring. "
      "x = measured BPW of the GGUF (log2 scale); y = accuracy in % with Wilson 95 % CIs; colour = capability "
      "(knowledge = MMLU, violet; commonsense = ARC-C + HellaSwag, sky blue; maths = GSM8K + MGSM, olive; "
      "multilingual = MGSM, wine), a palette kept separate from the model colours, so colours in this figure do not "
      "denote models; the line joins "
      "the anchor (black-edged square, grey vertical line) and the imatrix ladder Q4_K_M-imml → Q3_K_M-imml → "
      "Q2_K-imml; the hollow downward triangle is stock Q4_K_M, which has the same BPW as Q4_K_M-imml and is drawn "
      "shifted right by 7 % (×1.07 in BPW, toward the anchor, so it cannot cover the next lower rung); capabilities are also shifted by up to ±1.8 % in x so that their bars do not overlap. Each panel "
      "uses the items each version shares with the model's anchor, so all points of a panel use one item set. n per "
      f"capability (knowledge/commonsense/maths/multilingual): {cap_n}; Qwen3.5 4B maths and multilingual exclude "
      "MGSM th, bn and sw. Source: the 25 core-ladder runs `results/quant/acc/mac-<model>-<variant>{,-mc,-math30}"
      ".jsonl`; BPW from `rq2_bpw.csv`. Data: `rq2_accuracy.csv` (columns `*_anchor_common`). The CIs are per version "
      "(unpaired); overlap is not the test. Significance comes from the paired McNemar tests on common items "
      "(Figure RQ2-2; Tables RQ2-3, -7, -11, -15, -19), which are much more sensitive (e.g. a Holm-significant loss "
      "can have CIs that overlap the anchor's).\n")
    w(f"![Figure RQ2-2](../../figures/final/fig_rq2_delta_heatmap.png)\n")
    w("**Figure RQ2-2: Δ accuracy against the anchor, model × version (rows) × capability (columns).** Mac, lenient. "
      "Cell = Δ in points (variant − anchor) on the items both runs completed (n as in Tables RQ2-3, -7, -11, -15, "
      "-19); colour: vermillion = loss, blue = gain, grey = 0, symmetric scale. * and a black box = Holm-adjusted "
      "exact McNemar p < 0.05 within the model (16 tests per model). Here colour encodes only "
      "the sign and size of Δ; it does not denote models (vermillion and blue are also model colours elsewhere, so "
      "rows are identified by their labels only). Source: the 25 core-ladder runs `results/quant/acc/mac-*.jsonl`; data: "
      "`rq2_tests_vs_anchor.csv` (rule = lenient, item_set = own_full_set, strata cap:*).\n")
    w(f"![Figure RQ2-3](../../figures/final/fig_rq2_mgsm_languages.png)\n")
    w("**Figure RQ2-3: MGSM accuracy per language versus bits per weight, all five models.** Mac, lenient, the 810-item "
      "set: n = 30 items per language per version (Qwen3.5 4B anchor: en 30, zh 30, ja 26, th/bn/sw none). x = "
      "BPW (log2); y = accuracy % with Wilson 95 % CIs (half-width up to ±" + f"{100 * (C.wilson(15, 30)[1] - C.wilson(15, 30)[0]) / 2:.1f}" + " points at n = 30); colour and line style = "
      "model; marker = version (square = anchor, circle = Q4_K_M-imml, triangle = Q3_K_M-imml, diamond = Q2_K-imml; "
      "stock Q4_K_M is omitted here for legibility and is in Table RQ2-2/-6/-10/-14/-18 and `rq2_accuracy.csv`); "
      "models are shifted by ±2.4 % in x. Where a later model's marker would still cover an earlier one, the "
      "covered marker is drawn again at half size on top ("
      + ("; ".join(f"MGSM {l}: {C.MODEL_LABEL[m]} {C.variant_label(v)} ({y:.1f} %) under {C.MODEL_LABEL[m2]} "
                   f"{C.variant_label(v2)} ({y2:.1f} %)" for l, m, v, y, m2, v2, y2 in R["mgsm_fig_overlaps"])
         or "none") + "). Source: the -math30 files and the maths files of the 25 core-ladder runs "
      "(`results/quant/acc/mac-*.jsonl`), restricted to `requests/xplat810-nothink.jsonl`; data: `rq2_accuracy.csv` "
      "(columns `*_810`). The CIs are per version (unpaired); overlap is not the test. Significance comes from the "
      "paired McNemar tests on common items (per-language rows, uncorrected, in `rq2_tests_vs_anchor.csv` and Tables "
      "RQ2-3, -7, -11, -15, -19).\n")

    # ------------------------------------------------------------------ limitations
    w("## Limitations of this section\n")
    for t in S["limitations"]:
        w(f"- {t}")
    w("")
    return "\n".join(L)


# ====================================================================== findings text (numbers pulled from R)

def summarize(R):
    def T(m, v, s, rule="lenient", key="tf"):
        return next(x for x in R[key][(rule, m)] if x["variant"] == v and x["stratum"] == s)

    def d(x):
        return f"{100 * x['delta']:+.1f}"

    # Holm-significant counts per version across models (lenient, own full set)
    sig = collections.defaultdict(list)
    for m in C.MODELS:
        for x in R["tf"][("lenient", m)]:
            if x["p_holm"] < ALPHA:
                sig[x["variant"]].append((m, x))
    out = {}
    out["sig_counts"] = {v: [(m, x["stratum"], round(100 * x["delta"], 1), x["p_holm"]) for m, x in sig[v]]
                         for v in C.CORE_STEPS}
    R["summary_data"] = out
    return out


def main():
    R = compute()
    summ = summarize(R)
    write_tables(R)
    figs = [fig_capability_vs_bpw(R), fig_delta_heatmap(R), fig_mgsm_languages(R)]
    R["summary"] = H.text(R)  # findings and limitations, written from the computed numbers
    md = build_md(R, figs)
    C.write_text(MD, md)
    crow = cluster_sensitivity(R)  # W3a (M8)
    write_cluster(crow)
    cmd, csum = cluster_md(crow, R)
    C.write_text(CLUSTER_MD, cmd)
    js = dict(rescore=R["rescore"], sig_counts=summ["sig_counts"], findings=R["summary"]["findings"],
              changes=[(k, m, list(key), {r: dict(delta=d[r]["delta"], b=d[r]["b"], c=d[r]["c"], p=d[r]["p"],
                                                  p_holm=d[r].get("p_holm")) for r in C.RULES})
                       for k, m, key, d in R["changes"]],
              power=dict(m_min=R["power"]["m_min"]), cluster_bootstrap_W3a=csum)
    C.write_text(os.path.join(C.OUT_DIR, "rq2_summary.json"), json.dumps(js, indent=1, default=float))
    print("wrote", C.rel(MD))
    for p in figs:
        print("wrote", *[C.rel(x) for x in p])
    return R


if __name__ == "__main__":
    main()
