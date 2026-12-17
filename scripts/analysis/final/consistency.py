#!/usr/bin/env python3
"""Cross-section consistency check for the W1 master analysis.

Reads only the CSV tables written by rq1.py, rq2.py, rq3.py, extras.py and inventory.py in
results/analysis/master_final/ and checks that every quantity reported by more than one section has the same value
(counts exactly; p values and rates to a relative tolerance of 1e-6 or the rounding of the CSV).
Writes results/analysis/master_final/consistency_checks.csv and returns a summary used by assemble.py.
Exit code 1 if any check fails. Run from fyp-bench/ with ~/myenv/bin/python3.
"""
import csv
import math
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import common as C  # noqa: E402

D = C.OUT_DIR


def load(name):
    with open(os.path.join(D, name), encoding="utf-8") as f:
        return list(csv.DictReader(f))


def close(a, b, tol):
    a, b = float(a), float(b)
    if math.isnan(a) and math.isnan(b):
        return True
    return abs(a - b) <= tol * max(1.0, abs(a), abs(b))


class Checker:
    def __init__(self):
        self.rows = []  # (group, key, field, value A, value B, ok)

    def eq(self, group, key, field, a, b, tol=None):
        ok = (str(a) == str(b)) if tol is None else close(a, b, tol)
        self.rows.append([group, key, field, a, b, "ok" if ok else "MISMATCH"])
        return ok

    def summary(self):
        groups = {}
        for g, *_rest, ok in self.rows:
            n, bad = groups.get(g, (0, 0))
            groups[g] = (n + 1, bad + (ok != "ok"))
        return groups


def check_accuracy(K):
    """A. Accuracy k/n: rq1_accuracy_mac.csv vs rq2_accuracy.csv (lenient), full set and COMMON810."""
    r1 = {(x["model"], x["version"], x["item_set"], x["stratum"]): x for x in load("rq1_accuracy_mac.csv")
          if "T606" not in x["backend"]}  # Mac runs only (RQ2 has no Android run)
    for x in load("rq2_accuracy.csv"):
        if x["rule"] != "lenient":
            continue
        for iset, kk, nn in (("full", "k_full", "n_full"), ("COMMON810", "k_810", "n_810")):
            key = (x["model"], x["variant"], iset, x["stratum"])
            if key in r1 and x[nn] not in ("", "0"):
                K.eq("A accuracy k/n: RQ1 vs RQ2", "|".join(key), "k/n", f"{r1[key]['k']}/{r1[key]['n']}",
                     f"{x[kk]}/{x[nn]}")


def check_ladder_tests(K):
    """B. Version-vs-anchor McNemar/Holm: rq2_tests_vs_anchor.csv vs rq3_ladder_tests.csv (cap:* strata)."""
    r2 = {}
    for x in load("rq2_tests_vs_anchor.csv"):
        if x["stratum"].startswith("cap:"):
            iset = {"COMMON810": "COMMON810", "own_full_set": "OWN"}[x["item_set"]]
            r2[(x["rule"], iset, x["model"], x["variant"], x["stratum"])] = x
    for y in load("rq3_ladder_tests.csv"):
        iset = "OWN" if y["item_set"] == "ALL1050" else y["item_set"]
        key = (y["rule"], iset, y["model"], y["variant"], y["stratum"])
        x = r2.get(key)
        if x is None:
            K.eq("B ladder tests: RQ2 vs RQ3", "|".join(key), "present in RQ2", "yes", "no")
            continue
        k = "|".join(key)
        K.eq("B ladder tests: RQ2 vs RQ3", k, "n", x["n_common"], y["n"])
        K.eq("B ladder tests: RQ2 vs RQ3", k, "b/c", f"{x['b_anchor_only_right']}/{x['c_variant_only_right']}",
             f"{y['b_anchor_only']}/{y['c_variant_only']}")
        K.eq("B ladder tests: RQ2 vs RQ3", k, "p", x["p_mcnemar_exact"], y["p_mcnemar"], 1e-6)
        K.eq("B ladder tests: RQ2 vs RQ3", k, "Holm p", x["p_holm"], y["p_holm"], 1e-6)


def check_cap_tests(K):
    """C. Maths tests under each rule: extras_cap_mcnemar.csv vs rq2_tests_vs_anchor.csv (own full set)."""
    r2 = {(x["rule"], x["model"], x["variant"]): x for x in load("rq2_tests_vs_anchor.csv")
          if x["item_set"] == "own_full_set" and x["stratum"] == "cap:maths"}
    for y in load("extras_cap_mcnemar.csv"):
        if y["items"] != "all common maths":
            continue
        key = (y["rule"], y["model"], y["version"])
        x = r2[key]
        k = "|".join(key)
        K.eq("C maths tests by rule: RQ2 vs Extras", k, "n", x["n_common"], y["n"])
        K.eq("C maths tests by rule: RQ2 vs Extras", k, "b/c",
             f"{x['b_anchor_only_right']}/{x['c_variant_only_right']}", f"{y['b_anchor_only']}/{y['c_variant_only']}")
        K.eq("C maths tests by rule: RQ2 vs Extras", k, "Holm p", x["p_holm"], y["p_holm"], 2e-3)


def check_imatrix(K):
    """D. Stock vs imatrix Q4_K_M: rq3_stock_vs_imatrix.csv (810 set) vs extras_imatrix_effect.csv (own set);
    compared where the two item sets coincide (Gemma, Phi, Qwen3.5 4B: own set = 810 set)."""
    ex = {(x["model"], x["stratum"]): x for x in load("extras_imatrix_effect.csv") if x["rule"] == "lenient"}
    excw = {(x["model"], x["stratum"]): x for x in load("extras_imatrix_effect.csv") if x["rule"] == "capped_wrong"}
    for y in load("rq3_stock_vs_imatrix.csv"):
        if y["model"] in ("llama-3.2-1b-instruct", "qwen3.5-2b"):
            continue
        x = ex[(y["model"], y["stratum"])]
        k = f"{y['model']}|{y['stratum']}"
        K.eq("D stock vs imatrix: RQ3 vs Extras", k, "n", x["n"], y["n"])
        K.eq("D stock vs imatrix: RQ3 vs Extras", k, "b/c", f"{x['b_stock_only']}/{x['c_imml_only']}",
             f"{y['b_stock_only']}/{y['c_imml_only']}")
        K.eq("D stock vs imatrix: RQ3 vs Extras", k, "Holm p (4 capabilities)", x["p_holm_4cap"], y["p_holm_4"], 2e-3)
        # capped = wrong columns (W1 fix R3-S3)
        xc = excw[(y["model"], y["stratum"])]
        K.eq("D stock vs imatrix: RQ3 vs Extras", k, "capped=wrong b/c", f"{xc['b_stock_only']}/{xc['c_imml_only']}",
             f"{y['cw_b_stock_only']}/{y['cw_c_imml_only']}")
        K.eq("D stock vs imatrix: RQ3 vs Extras", k, "capped=wrong Holm p (4 capabilities)", xc["p_holm_4cap"],
             y["cw_p_holm_4"], 2e-3)


def check_thermal(K):
    """E. iPhone thermal share and decode drift: rq1_app_runs.csv vs extras_ios_thermal.csv."""
    r1 = {x["run_id"]: x for x in load("rq1_app_runs.csv") if x["platform"] == "ios"}
    for y in load("extras_ios_thermal.csv"):
        x = r1[y["run"]]
        K.eq("E iPhone thermal: RQ1 vs Extras", y["run"], "share of item samples at state >= 2",
             float(x["thermal_share_ge2_item_samples"]), y["share_ge2_items"], 1e-12)
        if x["decode_first_ge32"]:  # RQ1 computes the drift for the 25 ladder runs only
            K.eq("E iPhone thermal: RQ1 vs Extras", y["run"], "decode first long item",
                 x["decode_first_ge32"], y["first_decode_tps"], 1e-9)
            K.eq("E iPhone thermal: RQ1 vs Extras", y["run"], "decode last long item",
                 x["decode_last_ge32"], y["last_decode_tps"], 1e-9)


def check_energy(K):
    """F. Android energy: rq1_energy.csv vs extras_energy_bias.csv (whole-run integral and integral vs gauge)."""
    r1 = {x["run_id"]: x for x in load("rq1_energy.csv")}
    for y in load("extras_energy_bias.csv"):
        x = r1[y["run"]]
        K.eq("F energy: RQ1 vs Extras", y["run"], "whole-run J", x["E_whole_J"], y["integral_J"], 1e-4)
        K.eq("F energy: RQ1 vs Extras", y["run"], "integral vs gauge (%)", 100 * float(x["integral_vs_gauge"]),
             y["bias_pct"], 1e-3)
        K.eq("F energy: RQ1 vs Extras", y["run"], "gauge mAh", x["gauge_mAh"], y["gauge_mAh"], 1e-6)


def check_speed(K):
    """G. llama-bench speed and BPW: rq1_llama_bench.csv vs extras_speed.csv; BPW also vs rq2_bpw.csv."""
    ex = {(x["model"], x["version"]): x for x in load("extras_speed.csv")}
    bp = {(x["model"], x["variant"]): x for x in load("rq2_bpw.csv")}
    for x in load("rq1_llama_bench.csv"):
        key = (x["model"], x["phone_file_tag"])
        if key not in ex:
            continue
        y = ex[key]
        k = "|".join(key)
        for f1, f2 in (("pp128_tps", "pp128"), ("tg64_tps", "tg64"), ("pp_ratio_vs_Q4_K_M-imml",
                       "pp_ratio_vs_Q4_K_M-imml"), ("tg_ratio_vs_Q4_K_M-imml", "tg_ratio_vs_Q4_K_M-imml"),
                       ("bpw", "bpw")):
            K.eq("G speed/BPW: RQ1 vs Extras", k, f2, x[f1], y[f2], 1e-6)
        if key in bp:
            K.eq("G speed/BPW: RQ1 vs RQ2", k, "bpw", x["bpw"], bp[key]["bpw"], 1e-6)


def check_rules(K):
    """H. Maths accuracy under the three rules and cap counts: rq1_accuracy_rules.csv vs extras_cap_*.csv."""
    ex = {(x["model"], x["version"]): x for x in load("extras_cap_accuracy_rules.csv") if x["item_set"] == "own items"}
    cr = {(x["model"], x["version"]): x for x in load("extras_cap_rates.csv")
          if x["item_set"] == "own items" and x["stratum"] == "cap:maths"}
    for x in load("rq1_accuracy_rules.csv"):
        key = (x["model"], x["version"])
        if key not in ex:
            continue
        k = "|".join(key)
        for rule in ("lenient", "strict", "capped_wrong"):
            K.eq("H scoring rules: RQ1 vs Extras", k, f"maths {rule} %", x[f"maths_{rule}"], ex[key][f"{rule}_pct"],
                 1e-3)
        K.eq("H scoring rules: RQ1 vs Extras", k, "maths capped k/n", f"{x['maths_capped_k']}/{x['maths_n']}",
             f"{cr[key]['capped']}/{cr[key]['n']}")


def check_rq2_rq1_rules(K):
    """I. Strict and capped = wrong accuracy: rq1_accuracy_rules.csv vs rq2_accuracy.csv (own full set, overall)."""
    r2 = {(x["model"], x["variant"], x["rule"]): x for x in load("rq2_accuracy.csv") if x["stratum"] == "overall"}
    for x in load("rq1_accuracy_rules.csv"):
        for rule in ("lenient", "strict", "capped_wrong"):
            key = (x["model"], x["version"], rule)
            if key in r2:
                K.eq("I overall accuracy by rule: RQ1 vs RQ2", "|".join(key), "overall %", x[f"overall_{rule}"],
                     100 * float(r2[key]["acc_full"]), 1e-3)


def run():
    K = Checker()
    for fn in (check_accuracy, check_ladder_tests, check_cap_tests, check_imatrix, check_thermal, check_energy,
               check_speed, check_rules, check_rq2_rq1_rules):
        fn(K)
    C.write_csv(os.path.join(D, "consistency_checks.csv"), ["group", "key", "field", "value_a", "value_b", "result"],
                K.rows)
    return K


if __name__ == "__main__":
    K = run()
    bad = [r for r in K.rows if r[-1] != "ok"]
    for g, (n, nb) in sorted(K.summary().items()):
        print(f"{g}: {n} checks, {nb} mismatches")
    for r in bad[:40]:
        print("MISMATCH", r)
    sys.exit(1 if bad else 0)
