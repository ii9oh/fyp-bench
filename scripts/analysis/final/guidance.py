#!/usr/bin/env python3
"""W3a (examiner action M11): deployment-guidance table, device tier x task type -> recommended model and version.

Reads the Mac accuracy runs through common.py (results/quant/acc/, read-only) and the RQ1 tables written by rq1.py
(results/analysis/master_final/rq1_app_runs.csv, rq1_llama_bench.csv, rq1_mac_speed.csv, rq1_energy.csv), which are
computed from results/raw, results/app_inbox and results/speed. Writes only:
  results/analysis/master_final/guidance.csv            (one row per device x task x speed floor x recommendation)
  results/analysis/master_final/guidance_candidates.csv (every candidate with its evidence and eligibility)
  results/analysis/master_final/guidance.md             (fragment merged into MASTER_ANALYSIS §5 by assemble.py)
  results/analysis/master_final/guidance_app_tg64_ratios.csv, guidance_oukitel_sustained.json (W3a fix: OUKITEL
                                                        app decode vs llama-bench tg64; read by assemble.py KF18)
Deterministic; no bootstrap. Never runs a model or a device tool. Run from fyp-bench/ after rq1.py:
  ~/myenv/bin/python3 scripts/analysis/final/guidance.py

The rule (written in W3a, after all results were known, i.e. post hoc; stated in the output):
  candidates  = the 20 quantized core files (5 models x Q4_K_M, Q4_K_M-imml, Q3_K_M-imml, Q2_K-imml);
  fits memory = the file completed a run on that device (iPhone: the 30-item ladder app run; OUKITEL C51: the
                llama-bench sweep; Mac: the Metal accuracy run);
  fast enough = decode rate on that device >= the speed floor (iPhone: ladder app run, aggregate decode tok/s;
                OUKITEL C51: llama-bench tg64; Mac: harness aggregate decode tok/s);
  recommended = the eligible file with the highest Mac accuracy (lenient, common 810-item set) on the task's items;
  economical alternative = among eligible files whose accuracy shows no detectable difference from the recommended
                one (paired exact McNemar on the same items, uncorrected p >= 0.05), the one with the highest decode
                rate on that device, listed only if it decodes >= 10 % faster than the recommended file.
"""
import csv
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import common as C  # noqa: E402
import extras_helpers as XH  # noqa: E402

D = C.OUT_DIR
CANDIDATE_VERSIONS = C.CORE_STEPS  # Q4_K_M, Q4_K_M-imml, Q3_K_M-imml, Q2_K-imml
FLOOR_MAIN = 5.0
FLOORS = [None, 2.0, 5.0, 10.0]
NEAR = 0.10  # a decode rate within ±10 % of the floor is flagged as near the floor
ECON_GAIN = 1.10  # an economical alternative is listed only if it decodes >= 10 % faster than the recommended file
DEVICES = [("iphone", "iPhone 16 Pro (Metal, FYP Bench app)"),
           ("android", "OUKITEL C51 (Unisoc T606, CPU)"),
           ("mac", "MacBook Air M1 (8 GB, Metal)")]
TASKS = [("knowledge", "knowledge MC (MMLU)", "cap:knowledge", "MC"),
         ("commonsense", "commonsense MC (ARC-C + HellaSwag)", "cap:commonsense", "MC"),
         ("en_maths", "English maths (GSM8K + MGSM en)", None, "maths"),
         ("ml_maths", "multilingual maths (MGSM, 6 languages)", "cap:multilingual", "maths")]
ALPHA = 0.05
# W3a fix: language fidelity of multilingual-maths files (RQ4 exploratory script check; judge-1 sample where sampled)
RQ4_OUT = os.path.join(C.RESULTS, "analysis", "rq4", "out")
OTHER_SWEEP = "results/speed/20261202-020917-b.md"  # second llama-bench sweep of the Qwen3.5 2B 4-bit files


def load(name):
    with open(os.path.join(D, name), encoding="utf-8") as f:
        return list(csv.DictReader(f))


def fnum(x):
    return float(x) if x not in ("", None) else None


def task_ids(run, task):
    """Item ids of the task on the common 810-item set that the run completed."""
    key, _, stratum, _ = next(t for t in TASKS if t[0] == task)
    if stratum:
        return run.ids("COMMON810", stratum)
    return [i for i in run.ids("COMMON810") if C.in_stratum(i, "bench:gsm8k") or C.in_stratum(i, "lang:en")]


def device_evidence():
    """(device, model, version) -> dict(fits, decode, decode_src, s_mc, s_maths, mem, mem_measure, energy, notes)."""
    E = {}
    app = load("rq1_app_runs.csv")
    for r in app:
        if r["platform"] == "ios" and r["plan"].startswith("ios-ladder"):
            k = ("iphone", r["model"], r["variant"])
            assert k not in E, k
            E[k] = dict(fits=True, decode=fnum(r["decode_agg_tps"]), decode_src=f"app ladder run {r['run_id'][:15]}",
                        s_mc=fnum(r["s_per_MC_item_mean"]), s_maths=fnum(r["s_per_maths_item_mean"]),
                        mem=fnum(r["ios_phys_footprint_peak_mib"]), mem_measure="peak phys_footprint MiB",
                        energy=None, resumed=int(r["resumes"] or 0) > 0, src=r["source"].split(";")[0].strip())
    for r in load("rq1_llama_bench.csv"):
        v = r["phone_file_tag"]
        if v not in CANDIDATE_VERSIONS:
            continue
        k = ("android", r["model"], v)
        E[k] = dict(fits=True, decode=fnum(r["tg64_tps"]), decode_src="llama-bench tg64", pp128=fnum(r["pp128_tps"]),
                    s_mc=None, s_maths=None, mem=None, mem_measure="", energy=None, resumed=False,
                    ambiguous=(r["ambiguous_file"] == "True"), src=r["speed_file"])
    # Android app runs (30 items): unplugged Q4_K_M-imml energy runs, and the test-mode stock Q4_K_M runs
    for r in app:
        if r["platform"] != "android":
            continue
        k = ("android", r["model"], r["variant"])
        if k not in E:
            continue
        want = (r["variant"] == "Q4_K_M-imml" and r["mode"] == "unplugged") or \
               (r["variant"] == "Q4_K_M" and r["mode"] == "test")
        if not want or "app_run" in E[k]:
            continue
        E[k].update(app_run=r["run_id"], s_mc=fnum(r["s_per_MC_item_mean"]), s_maths=fnum(r["s_per_maths_item_mean"]),
                    mem=fnum(r["android_vmrss_peak_mib"]), mem_measure="peak VmRSS MiB", app_decode=fnum(r["decode_agg_tps"]),
                    app_src=r["source"].split(";")[0].strip())
    for r in load("rq1_energy.csv"):
        k = ("android", r["model"], r["variant"])
        if k in E and r["variant"] in CANDIDATE_VERSIONS:
            E[k]["energy"] = fnum(r["J_per_item"])
            E[k]["energy_spike"] = r["spike_file"] == "True"
    for r in load("rq1_mac_speed.csv"):
        if r["version"] in CANDIDATE_VERSIONS and r["backend"].startswith("Metal"):
            E[("mac", r["model"], r["version"])] = dict(
                fits=True, decode=fnum(r["decode_agg_tps"]), decode_src="Mac harness, aggregate decode",
                s_mc=fnum(r["s_per_MC_item_mean"]), s_maths=fnum(r["s_per_maths_item_mean"]), mem=None,
                mem_measure="", energy=None, resumed=False, src=r["source"].split(";")[0])
    for dev, _ in DEVICES:
        for m in C.MODELS:
            for v in CANDIDATE_VERSIONS:
                assert (dev, m, v) in E, f"no {dev} evidence for {m} {v}"
    return E


def accuracy_table():
    """(model, version, task) -> dict(k, n, acc, lo, hi, ids) on COMMON810 (lenient) and the capped = wrong k."""
    A = {}
    for m in C.MODELS:
        for v in CANDIDATE_VERSIONS:
            run = C.get_run(m, v)
            for t, *_ in TASKS:
                ids = task_ids(run, t)
                a = C.accuracy(run, "lenient", ids=ids)
                a_cw = C.accuracy(run, "capped_wrong", ids=ids)
                A[(m, v, t)] = dict(a, ids=ids, run=run, acc_cw=a_cw["acc"], k_cw=a_cw["k"])
    for t, *_ in TASKS:  # every candidate is scored on the same items
        sets = {tuple(A[(m, v, t)]["ids"]) for m in C.MODELS for v in CANDIDATE_VERSIONS}
        assert len(sets) == 1, f"candidates differ in items for {t}"
    return A


def holm_loss_table():
    """(model, version, task) -> (Holm-significant loss vs the anchor?, Δ, Holm p) from rq2_tests_vs_anchor.csv."""
    cap = {"knowledge": "cap:knowledge", "commonsense": "cap:commonsense", "en_maths": "cap:maths",
           "ml_maths": "cap:multilingual"}
    out = {}
    for r in load("rq2_tests_vs_anchor.csv"):
        if r["item_set"] == "own_full_set" and r["rule"] == "lenient" and r["holm_family"].startswith("per model, 16"):
            for t, st in cap.items():
                if r["stratum"] == st:
                    out[(r["model"], r["variant"], t)] = (
                        float(r["p_holm"]) < ALPHA and int(r["b_anchor_only_right"]) > int(r["c_variant_only_right"]),
                        float(r["delta"]), float(r["p_holm"]))
    return out


def language_fidelity():
    """(model, version) -> dict(k, n, k_anchor, anchor, p, flag, judge_k, judge_n) for zh/ja/th/bn MGSM answers.
    k = answers the exploratory script rule flags as written in another script (EXPLORATORY_script_check_paired.csv,
    paired with the model's anchor on the same items); judge_k/judge_n = answers judge 1 flags as wrong-language in
    the RQ4 sample (EXPLORATORY_script_check_sample.csv), where the file was sampled. flag = the version has more
    flagged answers than its anchor with exact McNemar p < 0.05 (uncorrected)."""
    def rd(name):
        with open(os.path.join(RQ4_OUT, name), encoding="utf-8") as f:
            return list(csv.DictReader(f))
    out, zhja = {}, {}
    paired = rd("EXPLORATORY_script_check_paired.csv")
    for r in paired:
        if r["languages"] == "zh/ja":
            zhja[(r["model"], r["version"])] = int(r["n_common"])
    for r in paired:
        if r["languages"] != "zh/ja/th/bn":
            continue
        ao, vo = int(r["anchor_only"]), int(r["version_only"])
        mv = (r["model"], r["version"])
        out[mv] = dict(
            k=int(r["other_script_version"]), n=int(r["n_common"]), k_anchor=int(r["other_script_anchor"]),
            anchor=r["anchor"], p=float(r["p_mcnemar_exact_uncorrected"]),
            flag=vo > ao and float(r["p_mcnemar_exact_uncorrected"]) < ALPHA, judge_k=None, judge_n=None,
            # W3a fix (SF-R2): the paired count covers zh/ja only when the anchor completed no th/bn item
            scope="zh/ja only, the anchor lacks th/bn" if zhja.get(mv) == int(r["n_common"]) else "zh/ja/th/bn")
    for r in rd("EXPLORATORY_script_check_summary.csv"):  # the version's own rate on all 4 languages (common set)
        if r["item_set"] == "MATH210" and (r["model"], r["version"]) in out:
            out[(r["model"], r["version"])].update(k_all4=int(r["other_script_all4"]), n_all4=int(r["n_all4"]))
    rates = {}
    for r in rd("EXPLORATORY_script_check_sample.csv"):
        parts = r["scope"].split()
        cnt = {k: int(r[k]) for k in ("rule1_judge1", "rule1_judge0", "rule0_judge1", "rule0_judge0")}
        if len(parts) == 2:  # pooled sample row: agreement of the script rule with judge 1 (RQ4 analysis §7)
            rates["all"] = cnt
        elif len(parts) == 4:
            rates[(parts[2], parts[3])] = cnt
            if (parts[2], parts[3]) in out:
                o = out[(parts[2], parts[3])]
                o["judge_k"], o["judge_n"] = cnt["rule1_judge1"] + cnt["rule0_judge1"], int(r["n"])
    for m in C.MODELS:
        for v in CANDIDATE_VERSIONS:
            assert (m, v) in out, f"no language-fidelity row for {m} {v}"
            assert out[(m, v)]["n_all4"] == 120, (m, v)
    return out, rates


def lang_cell(LF, mv):
    x = LF[mv]
    t = (f"wrong-script answers {x['k']}/{x['n']} vs anchor {x['anchor']} {x['k_anchor']}/{x['n']} "
         f"(p {C.fmt_p(x['p'])}, script rule")
    if x["scope"] != "zh/ja/th/bn":
        t += f"; {x['scope']}; version {x['k_all4']}/{x['n_all4']} on all four"
    t += ")"
    if x["judge_k"] is not None:
        t += f"; judge 1 (rubric-based LLM judge, a Claude model) sample {x['judge_k']}/{x['judge_n']} wrong language"
    if mv[0] == "gemma-4-e2b-it":
        t += "; rule over-flags Gemma 4 E2B"
    return ("**language-fidelity warning:** " if x["flag"] else "language: ") + t


def recommend(A, E, dev, task, floor, rule="lenient", LF=None):
    cands = [(m, v) for m in C.MODELS for v in CANDIDATE_VERSIONS if E[(dev, m, v)]["fits"]]
    elig = [(m, v) for m, v in cands if floor is None or E[(dev, m, v)]["decode"] >= floor]
    if not elig:
        return None
    acc = (lambda mv: A[(mv[0], mv[1], task)]["acc"]) if rule == "lenient" else \
          (lambda mv: A[(mv[0], mv[1], task)]["acc_cw"])
    # highest accuracy; ties broken by the higher decode rate on the device (stated in the rule text)
    best = max(elig, key=lambda mv: (acc(mv), E[(dev,) + mv]["decode"]))
    ties = [mv for mv in elig if acc(mv) == acc(best)]
    bs = A[best + (task,)]
    nodiff, dropped = [], []
    for mv in elig:
        x = C.compare(bs["run"], A[mv + (task,)]["run"], rule, set(bs["ids"]), None, boot=0)
        assert x["n"] == bs["n"]
        if mv == best or x["p"] >= ALPHA:
            if mv != best and task == "ml_maths" and LF is not None and LF[mv]["flag"]:
                dropped.append((mv, x))  # W3a fix: a language-flagged file is not offered as an alternative
                continue
            nodiff.append((mv, x))
    def pick(pool):
        e = max(pool, key=lambda t: (E[(dev,) + t[0]]["decode"], acc(t[0])))
        return (best, None) if E[(dev,) + e[0]]["decode"] < ECON_GAIN * E[(dev,) + best]["decode"] else e
    econ = pick(nodiff)
    raw = pick(nodiff + dropped)  # what the rule would offer without the language-fidelity filter
    dropped = [raw] if raw[0] != econ[0] and raw in dropped else []
    near = [mv for mv in cands if floor is not None and abs(E[(dev,) + mv]["decode"] - floor) <= NEAR * floor]
    return dict(best=best, econ=econ, n_elig=len(elig), n_cands=len(cands), n_nodiff=len(nodiff), ties=ties,
                near=near, elig=elig, dropped=dropped)


def acc_cell(a):
    return f"{a['k']}/{a['n']} = {100 * a['acc']:.1f} [{100 * a['lo']:.1f}, {100 * a['hi']:.1f}]"


def lab(mv):
    return f"{C.MODEL_LABEL[mv[0]]} {C.variant_label(mv[1])}"


def cost_cell(e, kind):
    s = e["s_mc"] if kind == "MC" else e["s_maths"]
    parts = [f"{e['decode']:.1f} tok/s ({e['decode_src'].split(',')[0]})"]
    parts.append(f"{s:.1f} s/{kind} item" if s is not None else f"s/{kind} item not measured")
    if e.get("mem") is not None:
        parts.append(f"{e['mem']:.0f} MiB {e['mem_measure'].replace(' MiB', '')}")
    if e.get("energy") is not None:
        parts.append(f"{e['energy']:.0f} J/item" + (" (spike file)" if e.get("energy_spike") else ""))
    flags = []
    if e.get("resumed"):
        flags.append("resumed run: total wall time and thermal history not comparable; per-item times are per row")
    if e.get("ambiguous"):
        flags.append("llama-bench file ambiguous (probably the spike file)")
    return "; ".join(parts) + (f" [{'; '.join(flags)}]" if flags else "")


def main():
    E = device_evidence()
    A = accuracy_table()
    HL = holm_loss_table()
    LF, LFR = language_fidelity()
    assert all((m, v, t) in HL for m in C.MODELS for v in CANDIDATE_VERSIONS for t, *_ in TASKS)
    app = load("rq1_app_runs.csv")
    q8 = {r["model"]: fnum(r["decode_agg_tps"]) for r in app if r["platform"] == "ios"
          and r["plan"].startswith("ios-ladder") and r["variant"] == "Q8_0"}
    assert set(q8) == set(C.MODELS) and all(E[("iphone", m, "Q4_K_M-imml")]["decode"] > q8[m] for m in C.MODELS)
    q2app = E[("android", "qwen3.5-2b", "Q4_K_M-imml")]
    with open(os.path.join(D, "rq1_numbers.json"), encoding="utf-8") as f:
        spread = 100 * __import__("json").load(f)["bench_repeat_max_spread"]
    cand_rows = []
    for dev, _ in DEVICES:
        for t, tl, _, kind in TASKS:
            for m in C.MODELS:
                for v in CANDIDATE_VERSIONS:
                    e, a = E[(dev, m, v)], A[(m, v, t)]
                    cand_rows.append([dev, t, m, v, a["k"], a["n"], round(100 * a["acc"], 2), round(100 * a["lo"], 2),
                                      round(100 * a["hi"], 2), round(100 * a["acc_cw"], 2), int(e["fits"]),
                                      round(e["decode"], 3), e["decode_src"],
                                      "" if (e["s_mc"] if kind == "MC" else e["s_maths"]) is None else
                                      round(e["s_mc"] if kind == "MC" else e["s_maths"], 3),
                                      "" if e.get("mem") is None else round(e["mem"], 1), e.get("mem_measure", ""),
                                      "" if e.get("energy") is None else round(e["energy"], 1),
                                      int(bool(e.get("resumed"))), int(bool(e.get("ambiguous"))),
                                      "; ".join(a["run"].files), e.get("src", "")])
    C.write_csv(os.path.join(D, "guidance_candidates.csv"),
                ["device", "task", "model", "version", "k", "n", "acc_pct", "wilson_lo", "wilson_hi",
                 "acc_capped_wrong_pct", "fits_memory_completed_run", "decode_tps", "decode_source",
                 "s_per_item_task_kind", "memory_mib", "memory_measure", "energy_J_per_item", "resumed_run",
                 "ambiguous_bench_file", "accuracy_sources", "device_source"], cand_rows)

    G, rows = {}, []
    for dev, dl in DEVICES:
        for t, tl, _, kind in TASKS:
            for floor in FLOORS:
                r = recommend(A, E, dev, t, floor, LF=LF)
                rcw = recommend(A, E, dev, t, floor, rule="capped_wrong", LF=LF)
                G[(dev, t, floor)] = (r, rcw)
                if r is None:
                    rows.append([dev, t, "none" if floor is None else floor, "none eligible", "", "", "", "", "", "",
                                 "", "", "", "", "", "", "", 0, "", "", "", "", "", "", "", "", "", ""])
                    continue
                roles = [("recommended", r["best"], None), ("economical alternative", r["econ"][0], r["econ"][1])]
                if t == "ml_maths":  # W3a fix (SF-R3): the file the language check removed keeps a CSV row
                    roles += [("not offered (language fidelity)", mv, x) for mv, x in r["dropped"]]
                for role, mv, x in roles:
                    if role == "economical alternative" and mv == r["best"]:
                        continue
                    a, e = A[mv + (t,)], E[(dev,) + mv]
                    rows.append([dev, t, "none" if floor is None else floor, role, mv[0], mv[1], a["k"], a["n"],
                                 round(100 * a["acc"], 2), round(100 * a["lo"], 2), round(100 * a["hi"], 2),
                                 "" if x is None else x["b"], "" if x is None else x["c"],
                                 "" if x is None else x["p"], round(e["decode"], 3), e["decode_src"],
                                 int(rcw is not None and rcw["best"] == r["best"]), r["n_elig"],
                                 "; ".join(lab(z) for z in r["near"]), int(HL[mv + (t,)][0])]
                                + ([LF[mv]["k"], LF[mv]["n"], LF[mv]["k_anchor"], LF[mv]["p"], int(LF[mv]["flag"]),
                                    LF[mv]["scope"], LF[mv]["k_all4"], LF[mv]["n_all4"]]
                                   if t == "ml_maths" else ["", "", "", "", "", "", "", ""]))
    C.write_csv(os.path.join(D, "guidance.csv"),
                ["device", "task", "decode_floor_tps", "role", "model", "version", "k", "n", "acc_pct", "wilson_lo",
                 "wilson_hi", "b_recommended_only", "c_alternative_only", "p_mcnemar_vs_recommended", "decode_tps",
                 "decode_source", "same_recommendation_under_capped_wrong", "n_eligible", "near_floor_files",
                 "holm_sig_loss_vs_own_anchor", "wrong_script_k_zh_ja_th_bn", "wrong_script_n",
                 "wrong_script_k_anchor", "wrong_script_p_mcnemar_vs_anchor", "language_fidelity_flag",
                 "wrong_script_languages_paired", "wrong_script_k_version_all4", "wrong_script_n_version_all4"], rows)

    # ---------------- markdown fragment
    L = []
    w = L.append
    w("## X12. Deployment guidance: device tier × task → model and version (W3a, examiner action M11)\n")
    w("Added on 2026-12-12 (W3a) by `scripts/analysis/final/guidance.py`. No new data: Mac accuracy from "
      "`results/quant/acc/` and device costs from the RQ1 tables (`rq1_app_runs.csv`, `rq1_llama_bench.csv`, "
      "`rq1_mac_speed.csv`, `rq1_energy.csv`). Outputs: `guidance.csv`, `guidance_candidates.csv`.\n")
    w("**Rule (written after all results were known, i.e. post hoc).**\n")
    w("1. **Candidates:** the 20 quantized core files (5 models × Q4_K_M, Q4_K_M-imml, Q3_K_M-imml, Q2_K-imml). Q8_0 "
      "is left out: its Mac accuracy exists only as the anchor of 3 models (2 of them on the Mac CPU, one of these "
      "with an incomplete maths run); Q4_K_M-imml shows no Holm-significant loss against any anchor (key finding 1); "
      "and on the iPhone Q4_K_M-imml decodes faster than Q8_0 in every model ("
      + ", ".join(f"{C.MODEL_LABEL[m]} {E[('iphone', m, 'Q4_K_M-imml')]['decode']:.1f} vs {q8[m]:.1f}" for m in C.MODELS)
      + " tok/s; `rq1_app_runs.csv`).")
    w("2. **Fits memory:** the file completed a run on the device: the 30-item ladder app run on the iPhone 16 Pro, "
      "the llama-bench sweep on the OUKITEL C51, the Metal accuracy run on the MacBook Air M1 (8 GB). All 20 "
      "candidates fit on all three devices by this criterion.")
    w(f"3. **Fast enough:** decode rate on the device ≥ a floor. Main table: {FLOOR_MAIN:.0f} tok/s, a researcher "
      "choice, not derived from a user study; Table X12b shows no floor, 2 and 10 tok/s. Decode source: iPhone = "
      "aggregate decode rate of the ladder app run; OUKITEL C51 = llama-bench tg64 (the only measure for every file; "
      f"the sustained app rate is lower, e.g. Qwen3.5 2B Q4_K_M-imml {q2app['app_decode']:.1f} vs "
      f"{q2app['decode']:.1f} tok/s); Mac = aggregate decode rate of the accuracy harness.")
    w("4. **Recommended:** the eligible file with the highest Mac accuracy on the task's items (lenient scoring, "
      "common 810-item set: knowledge = MMLU 200; commonsense = ARC-C + HellaSwag 400; English maths = GSM8K 30 + "
      "MGSM en 30; multilingual maths = MGSM 6 × 30). Ties go to the faster file.")
    w("5. **Economical alternative:** among eligible files whose accuracy shows no detectable difference from the "
      "recommended file (paired exact McNemar on the same items, uncorrected p ≥ 0.05), the one with the highest "
      f"decode rate on the device, listed only if it decodes at least {100 * (ECON_GAIN - 1):.0f} % faster than the "
      "recommended file. No detectable difference is not equivalence: the tests have no equivalence margin.")
    ra = LFR["all"]
    g_cells = [("gemma-4-e2b-it", C.ANCHOR["gemma-4-e2b-it"]), ("gemma-4-e2b-it", "Q4_K_M"),
               ("gemma-4-e2b-it", "Q4_K_M-imml")]
    g_fl = sum(LFR[c]["rule1_judge1"] + LFR[c]["rule1_judge0"] for c in g_cells)
    g_un = sum(LFR[c]["rule1_judge0"] for c in g_cells)
    zj = [mv for mv in [(m, v) for m in C.MODELS for v in CANDIDATE_VERSIONS] if LF[mv]["scope"] != "zh/ja/th/bn"]
    zj_models = sorted({m for m, _ in zj}, key=C.MODELS.index)
    w("6. **Language fidelity (multilingual maths; added in the W3a fix pass):** for zh/ja/th/bn MGSM answers the "
      "table reports how many the exploratory script rule of RQ4 flags as written in another script, against the "
      "model's anchor on the same items (exact McNemar, uncorrected; `results/analysis/rq4/out/"
      "EXPLORATORY_script_check_paired.csv`), and the wrong-language count of judge 1 (the rubric-based LLM judge of "
      "RQ4, a Claude model, not a human reference) where RQ4 sampled the file (`EXPLORATORY_script_check_sample.csv`). "
      "A file with significantly more flagged answers than its anchor carries a **language-fidelity warning** and is "
      "not offered as an economical alternative; the recommended file is still chosen by accuracy alone. The script "
      "rule is exploratory and does not cover Swahili. Against judge 1 on the RQ4 sample it finds every judge-1 flag "
      f"({ra['rule1_judge1']}/{ra['rule1_judge1'] + ra['rule0_judge1']}), and {ra['rule1_judge1']} of its "
      f"{ra['rule1_judge1'] + ra['rule1_judge0']} flags are confirmed by judge 1; it over-flags Gemma 4 E2B, where "
      f"{g_un} of {g_fl} flags in the anchor and 4-bit cells are not confirmed (RQ4 analysis §7). "
      + (f"For {', '.join(C.MODEL_LABEL[m] for m in zj_models)} the paired count covers zh/ja only, because the "
         "anchor completed no th or bn item; the cell then also gives the version's own count on all four languages "
         "(`EXPLORATORY_script_check_summary.csv`, not paired)." if zj else ""))
    w("7. **Cost evidence** is reported, not used for selection: seconds per item from the app runs (30 items; "
      "OUKITEL only at 4 bits), peak memory (iPhone `phys_footprint`, all files; OUKITEL VmRSS, 4-bit app runs only; "
      "the two measures are not comparable), and energy (OUKITEL Q4_K_M-imml only, items-only current integral ÷ 30).")
    w("8. **Evidence column (not a filter):** whether the recommended file has a Holm-significant loss against its "
      "own anchor on that capability (RQ2, own item sets, lenient; English maths uses the maths test).\n")

    main_rows = []
    for dev, dl in DEVICES:
        for t, tl, _, kind in TASKS:
            r, rcw = G[(dev, t, FLOOR_MAIN)]
            if r is None:
                main_rows.append([dl, tl, "0", "–", "–", "–", "–", "–"])
                continue
            b = r["best"]
            econ_mv, ex = r["econ"]
            hl = HL[b + (t,)]
            hl_txt = (f"yes (Δ {100 * hl[1]:+.1f}, Holm p {C.fmt_p(hl[2])})" if hl[0] else "no")
            econ = "–" if econ_mv == b else (f"{lab(econ_mv)}: {acc_cell(A[econ_mv + (t,)])}, b/c {ex['b']}/{ex['c']}, "
                                             f"p {C.fmt_p(ex['p'])}; {cost_cell(E[(dev,) + econ_mv], kind)}"
                                             + (f"; {lang_cell(LF, econ_mv)}" if t == "ml_maths" else ""))
            if t == "ml_maths" and r["dropped"]:
                econ += (" (not offered for language fidelity: " + "; ".join(
                    f"{lab(mv)}: {acc_cell(A[mv + (t,)])}, b/c {x['b']}/{x['c']}, p {C.fmt_p(x['p'])}, "
                    f"{E[(dev,) + mv]['decode']:.1f} tok/s; {lang_cell(LF, mv)}" for mv, x in r["dropped"]) + ")")
            same_cw = "yes" if rcw and rcw["best"] == b else f"no ({lab(rcw['best'])})"
            main_rows.append([dl, tl, f"{r['n_elig']} of {r['n_cands']}", f"**{lab(b)}**: {acc_cell(A[b + (t,)])}"
                              + (f"; {lang_cell(LF, b)}" if t == "ml_maths" else ""),
                              hl_txt, cost_cell(E[(dev,) + b], kind), econ, same_cw])
    w(f"**Table X12a.** Recommendation per device and task at a decode floor of {FLOOR_MAIN:.0f} tok/s. Accuracy = "
      "Mac, lenient, k/n = % [Wilson 95 % CI]. Cost = decode rate on the device (source), seconds per item of that "
      "kind (30-item app run), peak memory and energy where measured. Last column: does capped = wrong scoring "
      "choose the same file?\n")
    w(C.md_table(["device", "task", "eligible files", "recommended (Mac accuracy)",
                  "Holm-sig. loss vs own anchor (RQ2)", "cost on the device",
                  "economical alternative (no detectable difference)", "same under capped = wrong"], main_rows))
    w("\nSource: `guidance.csv`, `guidance_candidates.csv` (every candidate with its evidence); accuracy from "
      "`results/quant/acc/mac-<model>-<version>{,-mc,-math30}.jsonl`; costs from the RQ1 tables named above.\n")

    sens = []
    for dev, dl in DEVICES:
        for t, tl, _, kind in TASKS:
            cells = []
            for floor in FLOORS:
                r, _ = G[(dev, t, floor)]
                cells.append("none eligible" if r is None else f"{lab(r['best'])} ({r['n_elig']})"
                             + ("‡" if t == "ml_maths" and LF[r["best"]]["flag"] else ""))
            sens.append([dl, tl] + cells)
    w("**Table X12b.** Sensitivity to the decode floor: recommended file (number of eligible files; ‡ = "
      "language-fidelity warning, multilingual maths only).\n")
    w(C.md_table(["device", "task", "no floor", "≥ 2 tok/s", "≥ 5 tok/s", "≥ 10 tok/s"], sens))
    w("")

    # findings, computed
    near_main = {(dev, t): G[(dev, t, FLOOR_MAIN)][0]["near"] for dev, _ in DEVICES for t, *_ in TASKS
                 if G[(dev, t, FLOOR_MAIN)][0]}
    near_files = sorted({mv for v in near_main.values() for mv in v}, key=lambda mv: (C.MODELS.index(mv[0]), mv[1]))
    bests = {(dev, t): G[(dev, t, FLOOR_MAIN)][0]["best"] for dev, _ in DEVICES for t, *_ in TASKS
             if G[(dev, t, FLOOR_MAIN)][0]}
    vers = sorted({b[1] for b in bests.values()}, key=CANDIDATE_VERSIONS.index)
    and_elig = sorted({mv[0] for t, *_ in TASKS for mv in (G[("android", t, FLOOR_MAIN)][0] or {}).get("elig", [])},
                      key=C.MODELS.index)
    imml_e = {m: E[("android", m, "Q4_K_M-imml")] for m in C.MODELS}
    X6 = __import__("json").load(open(os.path.join(D, "rq3_summary.json"), encoding="utf-8"))
    osw = {}
    for nm, row in XH.speed_rows(OTHER_SWEEP).items():
        if nm == "Qwen3.5-2B-Q4_K_M-imml.gguf":
            osw["Q4_K_M-imml"] = row["tg"]
        elif nm == "Qwen3.5-2B-Q4_K_M.gguf":
            osw["Q4_K_M"] = row["tg"]
    assert set(osw) == {"Q4_K_M", "Q4_K_M-imml"}, osw
    # W3a fix (SF-R4): app/tg64 ratios over every OUKITEL 30-item app run of a candidate file whose llama-bench file
    # is not ambiguous (all power modes), written to guidance_app_tg64_ratios.csv
    rruns, amb_runs = [], []
    for r in app:
        if r["platform"] != "android" or r["variant"] not in CANDIDATE_VERSIONS:
            continue
        e = E.get(("android", r["model"], r["variant"]))
        if e is None:
            continue
        if e.get("ambiguous"):
            amb_runs.append((r["model"], r["variant"]))
            continue
        rruns.append(dict(run_id=r["run_id"], model=r["model"], version=r["variant"], mode=r["mode"],
                          app_decode=fnum(r["decode_agg_tps"]), tg64=e["decode"],
                          ratio=fnum(r["decode_agg_tps"]) / e["decode"], src=r["source"].split(";")[0].strip(),
                          tg64_src=e["src"]))
    C.write_csv(os.path.join(D, "guidance_app_tg64_ratios.csv"),
                ["run_id", "model", "version", "power_mode", "app_decode_agg_tps", "llama_bench_tg64_tps",
                 "app_over_tg64", "app_source", "tg64_source"],
                [[x["run_id"], x["model"], x["version"], x["mode"], round(x["app_decode"], 3), x["tg64"],
                  round(x["ratio"], 4), x["src"], x["tg64_src"]] for x in rruns])
    ratios = [x["ratio"] for x in rruns]
    modes = sorted({x["mode"] for x in rruns})
    q2rs = sorted(((x["ratio"], x["mode"]) for x in rruns if x["model"] == "qwen3.5-2b"), key=lambda t: t[0])
    sel = [x for x in rruns if (x["version"] == "Q4_K_M-imml" and x["mode"] == "unplugged")
           or (x["version"] == "Q4_K_M" and x["mode"] == "test")]
    excl_sel = [x for x in rruns if x not in sel]
    q2_elig = [v for v in CANDIDATE_VERSIONS if E[("android", "qwen3.5-2b", v)]["decode"] >= FLOOR_MAIN]
    llama_amb = [v for v in CANDIDATE_VERSIONS if E[("android", "llama-3.2-1b-instruct", v)].get("ambiguous")]
    llama_low_all = min(CANDIDATE_VERSIONS, key=lambda v: E[("android", "llama-3.2-1b-instruct", v)]["decode"])
    llama_low_na = min((v for v in CANDIDATE_VERSIONS if v not in llama_amb),
                       key=lambda v: E[("android", "llama-3.2-1b-instruct", v)]["decode"])
    sub = lambda v, rr: E[("android", "qwen3.5-2b", v)]["decode"] * rr
    C.write_text(os.path.join(D, "guidance_oukitel_sustained.json"), __import__("json").dumps(dict(
        ratio_min=min(ratios), ratio_max=max(ratios), n_runs=len(ratios), power_modes=modes,
        qwen2b_ratios=[[x, m] for x, m in q2rs],
        qwen2b_picks_tg64={v: E[("android", "qwen3.5-2b", v)]["decode"] for v in q2_elig},
        floor=FLOOR_MAIN), indent=1) + "\n")
    shown = set()
    for dev, _ in DEVICES:
        r = G[(dev, "ml_maths", FLOOR_MAIN)][0]
        if r:
            shown |= {r["best"], r["econ"][0]} | {mv for mv, _ in r["dropped"]}
    lf_named = [mv for mv in sorted(shown, key=lambda mv: (C.MODELS.index(mv[0]), CANDIDATE_VERSIONS.index(mv[1])))
                if LF[mv]["flag"]]
    w("**Findings.**\n")
    dev_short = {"iphone": "iPhone 16 Pro", "android": "OUKITEL C51", "mac": "MacBook Air M1"}
    per_v = {v: [k for k, b in bests.items() if b[1] == v] for v in vers}
    per_m = {m: sum(1 for b in bests.values() if b[0] == m) for m in C.MODELS}
    assert all(bests[("iphone", t)] == bests[("mac", t)] for t, *_ in TASKS)
    assert all(bests[("android", t)][0] == "qwen3.5-2b" for t, *_ in TASKS)
    w(f"1. **Recommended versions.** Across the {len(bests)} device × task cells at {FLOOR_MAIN:.0f} tok/s (Table X12a): "
      + "; ".join(f"{C.variant_label(v)} {len(per_v[v])} ("
                  + ", ".join(f"{dev_short[d]} {n}" for d in dev_short
                              if (n := sum(1 for k in per_v[v] if k[0] == d)))
                  + ")" for v in sorted(vers, key=lambda v: -len(per_v[v])))
      + ". By model: " + ", ".join(f"{C.MODEL_LABEL[m]} {n}" for m, n in per_m.items() if n)
      + ". The iPhone 16 Pro and the Mac give the same picks (every file is eligible on both); the OUKITEL C51 "
      "floor alone moves the picks to Qwen3.5 2B files"
      + (", including its only Q2_K-imml pick." if "Q2_K-imml" in vers else "."))
    w(f"2. **The OUKITEL C51 is the binding constraint.** At {FLOOR_MAIN:.0f} tok/s (llama-bench tg64) only "
      f"{' and '.join(C.MODEL_LABEL[m] for m in and_elig)} files are eligible on it; Q4_K_M-imml decodes at "
      + ", ".join(f"{C.MODEL_LABEL[m]} {imml_e[m]['decode']:.1f}" for m in C.MODELS)
      + " tok/s there, and one item costs "
      + ", ".join(f"{C.MODEL_LABEL[m]} {imml_e[m]['energy']:.0f} J" for m in C.MODELS if imml_e[m].get("energy"))
      + " at Q4_K_M-imml (30-item unplugged app runs).")
    w("3. **Near the floor:** " + ("; ".join(f"{lab(mv)} ({E[(dev,) + mv]['decode']:.2f} tok/s on the "
                                             f"{'OUKITEL C51' if dev == 'android' else ('iPhone' if dev == 'iphone' else 'Mac')})"
                                             for dev in ("iphone", "android", "mac") for mv in near_files
                                             if abs(E[(dev,) + mv]["decode"] - FLOOR_MAIN) <= NEAR * FLOOR_MAIN)
                                  or "none")
      + f" lie within ±{100 * NEAR:.0f} % of the {FLOOR_MAIN:.0f} tok/s floor. llama-bench repeats of the same file "
      f"differ by up to {spread:.1f} % (MASTER_ANALYSIS key finding 8), so eligibility near the floor is not stable. "
      f"This matters for the OUKITEL multilingual-maths cell: in the main sweep stock Q4_K_M "
      f"({E[('android', 'qwen3.5-2b', 'Q4_K_M')]['decode']:.2f} tok/s) is eligible and Q4_K_M-imml "
      f"({E[('android', 'qwen3.5-2b', 'Q4_K_M-imml')]['decode']:.2f}) is not, but in the second sweep of the same "
      f"two files (`{OTHER_SWEEP}`, same SHA-256 per the ledger) Q4_K_M-imml measures {osw['Q4_K_M-imml']:.2f} and "
      f"stock Q4_K_M {osw['Q4_K_M']:.2f} tok/s, which reverses their eligibility. The excluded Q4_K_M-imml file is "
      f"{100 * (A[('qwen3.5-2b', 'Q4_K_M-imml', 'ml_maths')]['acc'] - A[('qwen3.5-2b', 'Q4_K_M', 'ml_maths')]['acc']):.1f} "
      f"percentage points more accurate on multilingual maths "
      f"({acc_cell(A[('qwen3.5-2b', 'Q4_K_M-imml', 'ml_maths')])} vs {acc_cell(A[('qwen3.5-2b', 'Q4_K_M', 'ml_maths')])}).\n")
    w("**Caveats.** (1) Accuracy is measured on the Mac. It transfers almost per item to the iPhone (same Metal "
      f"backend: near-identical per-item scores, {X6['iphone_vs_mac_metal_810']['flips']}/"
      f"{X6['iphone_vs_mac_metal_810']['n']} flips for one file and {X6['ios_metal_pairs']['flips']} flips in "
      f"{X6['ios_metal_pairs']['n']:,} items over {X6['ios_metal_pairs']['pairs']} iPhone-vs-Mac pairs; RQ3 §4.3, "
      "key finding 6), but to the OUKITEL CPU only in aggregate, for one file "
      "(about a fifth of maths items flip; key finding 6). (2) One greedy run per file; CIs cover item sampling only. "
      "(3) Phone speed, memory and energy come from single 30-item runs (iPhone ladder runs at thermal state 2, key "
      "finding 10); OUKITEL speed for most files is one llama-bench sweep. The OUKITEL floor uses llama-bench tg64, "
      "which is higher than the sustained app decode rate: over all "
      f"{len(ratios)} OUKITEL 30-item app runs of candidate files whose llama-bench file is not ambiguous "
      f"({' and '.join(modes)} power modes mixed; the {len(amb_runs)} runs of "
      + ", ".join(sorted({lab(mv) for mv in amb_runs}))
      + f", whose llama-bench row is ambiguous, left out; `guidance_app_tg64_ratios.csv`) the app rate is "
      f"{min(ratios):.2f}–{max(ratios):.2f} × tg64 (e.g. "
      + "; ".join(f"{lab(mv)} {E[('android',) + mv]['app_decode']:.2f} vs {E[('android',) + mv]['decode']:.2f}"
                  for mv in (("llama-3.2-1b-instruct", "Q4_K_M-imml"), ("qwen3.5-2b", "Q4_K_M-imml")))
      + " tok/s). The cost column of Table X12a uses one app run per file (Q4_K_M-imml: the unplugged energy run; "
      "stock Q4_K_M: the test-mode run); over those "
      f"{len(sel)} runs the range is {min(x['ratio'] for x in sel):.2f}–{max(x['ratio'] for x in sel):.2f}, and the "
      + "; ".join(f"{x['mode']}-mode {lab((x['model'], x['version']))} run ({x['run_id'][:15]}) gives {x['ratio']:.2f}"
                  for x in excl_sel)
      + ". Applied to the eligible Qwen3.5 2B files (an extrapolation; their app rates were not measured), "
      + "; ".join(f"the Qwen3.5 2B {m}-mode ratio ({x:.2f}) gives "
                     + ", ".join(f"{C.variant_label(v)} {sub(v, x):.2f}" for v in q2_elig) + " tok/s" for x, m in q2rs)
      + f"; and the lowest ratio ({min(ratios):.2f}) gives "
      + ", ".join(f"{C.variant_label(v)} {sub(v, min(ratios)):.2f}" for v in q2_elig)
      + f" tok/s, while every Llama 3.2 1B file stays above {FLOOR_MAIN:.0f} tok/s even at the lowest ratio (lowest "
      f"{E[('android', 'llama-3.2-1b-instruct', llama_low_all)]['decode'] * min(ratios):.2f}, from "
      f"{C.variant_label(llama_low_all)}"
      + (f", whose llama-bench row is the ambiguous one; without it the lowest is "
         f"{E[('android', 'llama-3.2-1b-instruct', llama_low_na)]['decode'] * min(ratios):.2f}, "
         f"{C.variant_label(llama_low_na)}" if llama_low_all in llama_amb else "")
      + "). Under sustained app rates the OUKITEL recommendations may therefore reduce to Llama 3.2 1B files, "
      "possibly with Qwen3.5 2B Q2_K-imml (the ≥ 10 tok/s column of Table X12b shows the extreme case of a single "
      "Llama 3.2 1B file). (4) Energy exists only on the OUKITEL at "
      "4 bits. (5) English maths has n = 60 and multilingual maths n = 180, so many files show no detectable "
      "difference from the recommended one; the economical alternative is often as defensible as the "
      "recommendation. (6) Maths accuracy is accuracy within a 512-token output cap and does not check the answer "
      "language: at low bits several files answer non-English questions in another language (RQ4 analysis §7, "
      "exploratory). Rule item 6 therefore flags the multilingual-maths rows: "
      + "; ".join(f"{lab(mv)} {LF[mv]['k']}/{LF[mv]['n']} vs anchor {LF[mv]['k_anchor']}/{LF[mv]['n']}"
                  + (f" (judge 1, rubric-based LLM judge, sample {LF[mv]['judge_k']}/{LF[mv]['judge_n']})"
                     if LF[mv]["judge_k"] is not None else "")
                  for mv in lf_named)
      + ". (7) The rule, its floor and its tie-breaks were chosen after the results were known.\n")
    C.write_text(os.path.join(D, "guidance.md"), "\n".join(L) + "\n")
    for r in main_rows:
        print(" | ".join(str(x) for x in r))
    print("wrote", C.rel(os.path.join(D, "guidance.md")))


if __name__ == "__main__":
    main()
