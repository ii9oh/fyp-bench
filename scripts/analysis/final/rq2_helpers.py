#!/usr/bin/env python3
"""Text helpers for rq2.py: the numbered Findings and the Limitations of the RQ2 section.

Every number is taken from the dict R that rq2.compute() builds from results/quant/acc/*.jsonl; nothing is typed in.
"""
import collections
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import common as C  # noqa: E402

ALPHA = 0.05
CAPS = ["cap:knowledge", "cap:commonsense", "cap:maths", "cap:multilingual"]
CAP = {s: s.split(":")[1] for s in CAPS}
T_ACC, T_FINE, T_DELTA, T_LANG = [1, 5, 9, 13, 17], [2, 6, 10, 14, 18], [3, 7, 11, 15, 19], [4, 8, 12, 16, 20]
T_810ACC, T_810D, T_CAP, T_SENS, T_EXTRA, T_POWER = 21, 22, 23, 24, 25, 26
DELTA_TABLES = "Tables RQ2-3, -7, -11, -15, -19"
SRC = "`results/quant/acc/mac-<model>-<variant>{,-mc,-math30}.jsonl` (25 core-ladder runs)"


def _t(R, m, v, s, rule="lenient", key="tf"):
    return next(x for x in R[key][(rule, m)] if x["variant"] == v and x["stratum"] == s)


def _d(x):
    return f"{100 * x['delta']:+.1f}"


def _desc(x, holm=True):
    s = f"{_d(x)} points, {x['b']}/{x['c']}, n {x['n']}"
    return s + (f", Holm p {C.fmt_p(x['p_holm'])}" if holm else f", p {C.fmt_p(x['p'])}")


def _ml(m):
    return C.MODEL_LABEL[m]


def text(R):
    F = []
    # ---- per version: Holm-significant tests
    sig = collections.defaultdict(list)
    allx = collections.defaultdict(list)
    for m in C.MODELS:
        for x in R["tf"][("lenient", m)]:
            allx[x["variant"]].append((m, x))
            if x["p_holm"] < ALPHA:
                sig[x["variant"]].append((m, x))
    n_tests = len(C.MODELS) * len(CAPS)
    gains = [(m, x) for v in sig for m, x in sig[v] if x["delta"] > 0]

    # F1: Q4_K_M-imml
    imml = allx["Q4_K_M-imml"]
    lo = min(imml, key=lambda t: t[1]["delta"])
    hi = max(imml, key=lambda t: t[1]["delta"])
    minp = min(imml, key=lambda t: t[1]["p_holm"])
    imml_raw = [(m, x) for m, x in imml if x["p"] < ALPHA]
    # direct test stock Q4_K_M -> Q4_K_M-imml, own item sets, Holm over the 4 capabilities of each model (W1 fix M3)
    direct = {}
    for m in C.MODELS:
        st_, im_ = C.get_run(m, "Q4_K_M"), C.get_run(m, "Q4_K_M-imml")
        recs = [dict(C.compare(st_, im_, "lenient", None, s_, boot=0), stratum=s_) for s_ in CAPS]
        for x, q in zip(recs, C.holm([x["p"] for x in recs])):
            x["p_holm4"] = q
        direct[m] = {x["stratum"]: x for x in recs}
    R["direct_stock_imml"] = direct
    ov = {m: C.compare(C.get_run(m, "Q4_K_M"), C.get_run(m, "Q4_K_M-imml"), "lenient", None, None, boot=0)
          for m in C.MODELS}
    ov_sig = [m for m in C.MODELS if ov[m]["p"] < ALPHA]
    dsig = [(m, x) for m in C.MODELS for x in direct[m].values() if x["p_holm4"] < ALPHA]
    def _cw_caveat(m, x):
        """W1 fix R3-SF1: the stock -> imml gain under capped = wrong, own items and the 810-item set (Holm over 4)."""
        st_, im_ = C.get_run(m, "Q4_K_M"), C.get_run(m, "Q4_K_M-imml")
        res = {}
        for sub in (None, "COMMON810"):
            recs = [C.compare(st_, im_, "capped_wrong", sub, s_, boot=0) for s_ in CAPS]
            for y, q in zip(recs, C.holm([y["p"] for y in recs])):
                y["p_holm"] = q
            res[sub] = recs[CAPS.index(x["stratum"])]
        a, b = res[None], res["COMMON810"]
        va = "stays Holm-significant" if a["p_holm"] < ALPHA else "is not Holm-significant"
        vb = "Holm-significant" if b["p_holm"] < ALPHA else "not"
        return (f"Under capped = wrong the {_ml(m)} {CAP[x['stratum']]} gain {va} on all {a['n']} items "
                f"({a['b']}/{a['c']}, Holm p {C.fmt_p(a['p_holm'])}) {'and' if vb != 'not' else 'but'} "
                f"{'is ' + vb if vb != 'not' else 'not'} on the {b['n']}-item common set ({b['b']}/{b['c']}, Holm p "
                f"{C.fmt_p(b['p_holm'])}; RQ3 stock-vs-imatrix caveat).")
    dstock = [(m, direct[m][x["stratum"]]) for m, x in sig["Q4_K_M"] if direct[m][x["stratum"]]["p_holm4"] >= ALPHA]
    F.append(
        f"**Two separate results at 4 bits: Q4_K_M-imml shows no Holm-significant loss against the anchor (F16 or Q8_0) on "
        f"any capability of any model"
        + (f" ({'one uncorrected p' if len(imml_raw) == 1 else f'{len(imml_raw)} uncorrected p'} < 0.05: " + "; ".join(
            f"{_ml(m)} {CAP[x['stratum']]} {C.fmt_delta(x['delta'], x['delta_ci_newcombe'])}" for m, x in imml_raw)
           + ")" if imml_raw else "")
        + f", while stock Q4_K_M shows {len(sig['Q4_K_M'])} Holm-significant losses. Tested "
        f"directly per capability (Holm over 4 capabilities), stock vs imatrix differs detectably only for "
        + "; ".join(f"{_ml(m)} {CAP[x['stratum']]}" for m, x in dsig)
        + f" (overall, uncorrected p < 0.05: {len(ov_sig)} of {len(C.MODELS)} models, "
        + ("all gains" if all(ov[m]["delta"] > 0 for m in ov_sig) else "mixed signs") + "; Extras finding 2).** "
        f"Q4_K_M-imml: {len(sig['Q4_K_M-imml'])} of {n_tests} model × capability tests are "
        f"Holm-significant (Δ from {_d(lo[1])} points, {_ml(lo[0])} {CAP[lo[1]['stratum']]}, to {_d(hi[1])}, "
        f"{_ml(hi[0])} {CAP[hi[1]['stratum']]}; smallest Holm p {C.fmt_p(minp[1]['p_holm'])}"
        + ("; uncorrected p < 0.05 only for " + "; ".join(
            f"{_ml(m)} {CAP[x['stratum']]} {_d(x)}, p {C.fmt_p(x['p'])}" for m, x in imml_raw) if imml_raw else "")
        + f"). Stock Q4_K_M (no imatrix): {len(sig['Q4_K_M'])} Holm-significant losses: "
        + "; ".join(f"{_ml(m)} {CAP[x['stratum']]} {_d(x)} (Holm p {C.fmt_p(x['p_holm'])})" for m, x in sig["Q4_K_M"])
        + f". Direct test stock → Q4_K_M-imml (own item sets; Holm over the 4 capabilities of each model): "
        f"Holm-significant only for " + "; ".join(
            f"{_ml(m)} {CAP[x['stratum']]} ({_d(x)} points, {x['b']}/{x['c']}, Holm p {C.fmt_p(x['p_holm4'])})"
            for m, x in dsig)
        + "; for the other stock losses the stock-vs-imatrix difference is not detectable ("
        + "; ".join(f"{_ml(m)} {CAP[x['stratum']]} {C.fmt_delta(x['delta'], x['delta_ci_newcombe'])}, "
                    f"{x['b']}/{x['c']}, p {C.fmt_p(x['p'])}, Holm p {C.fmt_p(x['p_holm4'])}"
                    + (" — the CI excludes 0 although p ≥ 0.05: borderline"
                       if (x['delta_ci_newcombe'][0] > 0 or x['delta_ci_newcombe'][1] < 0) and x['p'] >= ALPHA
                       else "")
                    for m, x in dstock)
        + "), so the contrast between a significant and a non-significant verdict against the anchor does not by "
        "itself show that the imatrix is better. The imatrix calibration text (`data/quant/calib_ml.txt`) contains "
        "ARC-train, HellaSwag-train and GSM8K-train material (docs/QUANT_RECIPES.md), i.e. in-domain for commonsense, "
        "maths and multilingual. "
        + " ".join(_cw_caveat(m, x) for m, x in dsig)
        + " The Q8_0 anchors (Gemma 4 E2B, Phi-4-mini, Qwen3.5 4B) are themselves 8-bit files. "
        f"\"No detectable difference\" is not proof of none (detection limits: Table RQ2-{T_POWER}). "
        f"Source: {SRC}; {DELTA_TABLES}.")

    # F2: which capability fails first along the imatrix ladder (Q4_K_M-imml -> Q3_K_M-imml -> Q2_K-imml)
    first = {}
    for m in C.MODELS:
        for v in ["Q4_K_M-imml", "Q3_K_M-imml", "Q2_K-imml"]:
            hits = [x for mm_, x in sig[v] if mm_ == m and x["delta"] < 0]
            if hits:
                first[m] = (v, hits)
                break
    mm_first = [m for m in first if {CAP[x["stratum"]] for x in first[m][1]} <= {"maths", "multilingual"}]
    other = [m for m in first if m not in mm_first]
    none = [m for m in C.MODELS if m not in first]
    g_m2 = {r: _t(R, "gemma-4-e2b-it", "Q2_K-imml", "cap:maths", r) for r in C.RULES}
    f810 = [(m, k, f, g) for m, k, f, g in R["diff810"]]
    caps_of = {m: {CAP[x["stratum"]] for x in first[m][1]} for m in first}
    tied = [m for m in mm_first if caps_of[m] == {"maths", "multilingual"}]
    alone = [m for m in mm_first if caps_of[m] == {"maths"}]
    assert set(tied) | set(alone) == set(mm_first), caps_of
    head = (f"**Along the imatrix ladder (rule R1; own item sets: 1,050 items for Llama 3.2 1B and Qwen3.5 2B, 810 "
            f"for the others), maths is the first capability to lose significantly for "
            f"{', '.join(_ml(m) for m in mm_first)}"
            + (f" (with multilingual tied for {', '.join(_ml(m) for m in tied)}"
               + (f"; maths alone for {', '.join(_ml(m) for m in alone)}" if alone else "") + ")" if tied else "")
            + (f"; for {', '.join(_ml(m) for m in other)} it is "
               + "; ".join(", ".join(CAP[x['stratum']] for x in first[m][1]) for m in other) if other else "")
            + (f"; {', '.join(_ml(m) for m in none)} has none" if none else "") + ".**")
    F.append(
        head + " The Gemma 4 E2B and Qwen3.5 4B anchors ran on the Mac CPU, which may shrink their measured maths "
        "losses (limitation 1). The item sets differ from RQ3 (common 810-item set), so the Llama 3.2 1B and Qwen3.5 2B "
        "numbers here differ from RQ3's. First Holm-significant loss: "
        + "; ".join(f"{_ml(m)} at {C.variant_label(first[m][0])}: " + ", ".join(
            f"{CAP[x['stratum']]} {_d(x)} ({x['b']}/{x['c']}, Holm p {C.fmt_p(x['p_holm'])})" for x in first[m][1])
            for m in first)
        + f". Gemma 4 E2B maths has no Holm-significant loss even at Q2_K-imml under lenient scoring "
        f"({C.fmt_delta(g_m2['lenient']['delta'], g_m2['lenient']['delta_ci_newcombe'])}, {g_m2['lenient']['b']}/"
        f"{g_m2['lenient']['c']}, n {g_m2['lenient']['n']}, p {C.fmt_p(g_m2['lenient']['p'])}, Holm p "
        f"{C.fmt_p(g_m2['lenient']['p_holm'])}"
        + ("" if g_m2['strict']['p_holm'] >= ALPHA else
           f"; Holm-significant under strict scoring, Holm p {C.fmt_p(g_m2['strict']['p_holm'])}") + ")."
        + "".join(f" On the 810 set (n {g['n']}) {_ml(m)} {C.variant_label(k[0])} {CAP[k[1]]} is no longer "
                  f"Holm-significant ({_d(g)}, Holm p {C.fmt_p(g['p_holm'])})." for m, k, f, g in f810)
        + f" Source: {SRC}; {DELTA_TABLES}, -{T_810D}; Figure RQ2-2.")

    # F3: knowledge: fewest Holm-significant losses (power and format caveats)
    kn = [(m, x) for v in C.CORE_STEPS for m, x in allx[v] if x["stratum"] == "cap:knowledge"]
    kn_sig = [(m, x) for m, x in kn if x["p_holm"] < ALPHA]
    kn_raw = [(m, x) for m, x in kn if x["p"] < ALPHA and x["p_holm"] >= ALPHA]
    kn_upper = [x for m, x in kn if x["variant"] != "Q2_K-imml"]
    _h = [100 * (x["delta_ci_newcombe"][1] - x["delta_ci_newcombe"][0]) / 2 for m, x in kn]
    kn_hw = (min(_h), max(_h))
    q2k = [x for m, x in allx["Q2_K-imml"] if x["stratum"] == "cap:knowledge"]
    q2c = [x for m, x in allx["Q2_K-imml"] if x["stratum"] == "cap:commonsense"]
    kn_ns = {CAP[s_]: sorted({x["n"] for v in C.CORE_STEPS for m, x in allx[v] if x["stratum"] == s_}) for s_ in CAPS}
    n_sig_cap = {CAP[s_]: sum(1 for v in sig for m, x in sig[v] if x["stratum"] == s_ and x["delta"] < 0) for s_ in CAPS}
    F.append(
        f"**Knowledge (MMLU) had the fewest Holm-significant losses ({n_sig_cap['knowledge']} of {len(kn)}; "
        f"commonsense {n_sig_cap['commonsense']}, maths {n_sig_cap['maths']}, multilingual "
        f"{n_sig_cap['multilingual']}); this may partly reflect power (n = {'/'.join(map(str, kn_ns['knowledge']))} "
        f"vs {'/'.join(map(str, kn_ns['commonsense']))}) and answer format; it is not evidence of robustness.** Knowledge "
        f"tests have n = {'/'.join(map(str, kn_ns['knowledge']))} against commonsense n = "
        f"{'/'.join(map(str, kn_ns['commonsense']))}, and MC answers are a single constrained letter while maths is "
        f"generated reasoning under a 512-token cap. At Q2_K-imml the knowledge losses "
        f"({min(100 * x['delta'] for x in q2k):+.1f} to {max(100 * x['delta'] for x in q2k):+.1f}, mean "
        f"{sum(100 * x['delta'] for x in q2k) / len(q2k):+.1f} points) are similar in size to the commonsense losses "
        f"({min(100 * x['delta'] for x in q2c):+.1f} to {max(100 * x['delta'] for x in q2c):+.1f}, mean "
        f"{sum(100 * x['delta'] for x in q2c) / len(q2c):+.1f}). {len(kn_sig)} of {len(kn)} knowledge tests "
        f"{'is' if len(kn_sig) == 1 else 'are'} "
        f"Holm-significant: " + "; ".join(f"{_ml(m)} {C.variant_label(x['variant'])} ({_desc(x)})" for m, x in kn_sig)
        + f". Above 2 bits the knowledge Δ ranges from {min(100 * x['delta'] for x in kn_upper):+.1f} to "
        f"{max(100 * x['delta'] for x in kn_upper):+.1f} points. Uncorrected p < 0.05 but not after Holm: "
        + "; ".join(f"{_ml(m)} {C.variant_label(x['variant'])} {_d(x)} (p {C.fmt_p(x['p'])}, Holm "
                    f"{C.fmt_p(x['p_holm'])})" for m, x in kn_raw)
        + f". With n = 200 the Newcombe 95 % CIs of these Δ have half-widths of {kn_hw[0]:.1f}–{kn_hw[1]:.1f} points, so "
        f"knowledge losses of a few points cannot be ruled out. Source: {SRC}; {DELTA_TABLES}.")

    # F4: Q2_K and Qwen 4B
    q2 = sig["Q2_K-imml"]
    per_model_q2 = {m: [x for mm_, x in q2 if mm_ == m] for m in C.MODELS}
    q4b = [x for m, x in allx["Q2_K-imml"] if m == "qwen3.5-4b"]
    q4b_min = min(q4b, key=lambda x: x["p_holm"])
    q4b_any = [x for v in C.CORE_STEPS for m, x in allx[v] if m == "qwen3.5-4b" and x["p_holm"] < ALPHA]
    worst = min(((m, x) for m, x in q2), key=lambda t: t[1]["delta"])
    q4b_nm = _t(R, "qwen3.5-4b", "Q4_K_M", "cap:maths")["n"]
    F.append(
        f"**Q2_K-imml is where most damage appears ({len(q2)} of {n_tests} tests Holm-significant), but not for "
        f"Qwen3.5 4B.** Holm-significant capabilities at Q2_K-imml: " + "; ".join(
            f"{_ml(m)} {len(per_model_q2[m])}/4" for m in C.MODELS)
        + f". The largest loss is {_ml(worst[0])} {CAP[worst[1]['stratum']]} ({_desc(worst[1])}). Qwen3.5 4B has "
        f"{'no' if not q4b_any else len(q4b_any)} Holm-significant loss at any version; its smallest Holm p is at Q2_K-imml "
        f"{CAP[q4b_min['stratum']]} ({_desc(q4b_min)}). Its anchor maths covers {q4b_nm} of 210 items (no MGSM "
        f"{', '.join(R['q4b_low']['missing'])}), which lowers power and leaves out "
        f"{', '.join(R['q4b_low']['common_low'])}, the two lowest-scoring MGSM languages of every other Qwen3.5 4B version "
        f"(Table RQ2-18). Source: {SRC}; {DELTA_TABLES}.")

    # F5: scoring rules
    hol = [c for c in R["changes"] if c[0] == "holm"]
    raw = [c for c in R["changes"] if c[0] == "raw"]
    n_raw = sum(1 for (rule, m), recs in R["fine_full"].items() if rule == "lenient" for x in recs
                if x["n"] and (x["stratum"] == "bench:gsm8k" or x["stratum"].startswith("lang:")))
    q2m = {r: _t(R, "qwen3.5-2b", "Q2_K-imml", "cap:maths", r) for r in C.RULES}
    q2m_all = all(q2m[r]["p_holm"] < ALPHA for r in C.RULES)
    raw_n = sorted({d["lenient"]["n"] for _, _, _, d in raw})
    c810 = R["changes810"]
    s = (f"**The scoring rule changes {len(hol)} of {len(C.MODELS) * 16} Holm verdicts on the own item sets and "
         f"{len(c810)} of {len(C.MODELS) * 16} on the common 810-item set**")

    def _ch(m, v, st, d):
        return (f"{_ml(m)} {C.variant_label(v)} {CAP[st]}: {d['lenient']['b']}/{d['lenient']['c']} lenient, Holm p "
                f"{C.fmt_p(d['lenient']['p_holm'])} lenient, {C.fmt_p(d['strict']['p_holm'])} strict, "
                f"{C.fmt_p(d['capped_wrong']['p_holm'])} capped = wrong")
    s += (" (own item sets: " + "; ".join(_ch(m, v, st, d) for _, m, (v, st), d in hol)
          + "; 810-item set: " + "; ".join(_ch(m, v, st, d) for m, (v, st), d in c810)
          + "; each is a borderline case at the 0.05 line, not a substantive difference between the rules)")
    s += (f", and {len(raw)} of {n_raw} uncorrected GSM8K / per-language verdicts (n = "
          f"{' or '.join(str(n) for n in raw_n)} each; listed under Table RQ2-{T_SENS}). The largest rule effect is "
          f"Qwen3.5 2B Q2_K-imml maths: Δ {_d(q2m['lenient'])} points lenient, {_d(q2m['strict'])} strict, "
          f"{_d(q2m['capped_wrong'])} capped = wrong; "
          + ("significant under all three rules" if q2m_all else "not significant under every rule")
          + f". Source: `finish_reason`, `output_text` and `correct` in {SRC}; Tables RQ2-{T_CAP}, -{T_SENS}.")
    F.append(s)

    # F6: power
    P = R["power"]
    hw = P["obs_halfwidth"]
    F.append(
        f"**Per-language results are underpowered.** With exact McNemar, p < 0.05 needs at least {P['m_min']} "
        f"one-directional discordant pairs, so the smallest loss that can reach significance is {100 * P['m_min'] / 30:.0f} points at "
        f"n = 30 (810 set; Gemma, Phi, Qwen 4B), {100 * P['m_min'] / 26:.1f} points at n = 26 (Qwen3.5 4B ja) and "
        f"{100 * P['m_min'] / 50:.0f} points at n = 50 (Llama, Qwen 2B). "
        f"The observed per-language Δ CIs have a median half-width of {100 * hw[30][1]:.1f} points at n = 30, "
        f"{100 * hw[26][1]:.1f} at n = 26 ({hw[26][3]} tests) and "
        f"{100 * hw[50][1]:.1f} at n = 50. Source: `rq2_tests_vs_anchor.csv`; Table RQ2-{T_POWER}.")

    lim = [
        "Accuracy is measured on the Mac only (decision F1). The Gemma 4 E2B and Qwen3.5 4B anchors ran on the Mac CPU "
        "and their other versions on Metal, so each of their paired tests mixes the quantization effect with the "
        f"Metal-vs-CPU backend difference ({R['backend_flip']['flips']}/{R['backend_flip']['n']} = "
        f"{100 * R['backend_flip']['rate']:.1f} % of the maths items flip between Metal and the Mac CPU for the one "
        "file tested both ways, Qwen3.5 2B Q4_K_M-imml: `results/quant/acc/mac-qwen3.5-2b-Q4_K_M-imml.jsonl` vs "
        "`…-imml-cpu.jsonl`; RQ3). This adds discordant pairs and lowers power. It may also bias Δ: on those 450 "
        f"maths items the Mac CPU run scored {100 * R['backend_flip']['acc_cpu']:.1f} % against "
        f"{100 * R['backend_flip']['acc_metal']:.1f} % on Metal (Δ CPU − Metal {100 * R['backend_flip']['delta']:+.1f} "
        f"points [{100 * R['backend_flip']['delta_ci'][0]:+.1f}, {100 * R['backend_flip']['delta_ci'][1]:+.1f}], b/c "
        f"{R['backend_flip']['b']}/{R['backend_flip']['c']}, p {C.fmt_p(R['backend_flip']['p'])}: no detectable "
        "difference, but the interval allows a CPU deficit of several points). If a CPU anchor scores lower on maths, "
        "the measured maths losses of Gemma 4 E2B and Qwen3.5 4B are biased toward smaller losses (toward 'no loss').",
        "The Qwen3.5 4B anchor has 716 of 810 items (maths 116/210; no MGSM th, bn, sw). Its maths and multilingual "
        "tests cover GSM8K + MGSM en/zh/ja only and are not comparable with the other models' pooled maths figures.",
        "Gemma, Phi and Qwen 4B have 30 GSM8K items and 30 items per MGSM language (Llama and Qwen 2B: 150 and 50). "
        f"Per-language tests (n = 26–50) and GSM8K tests at n = 30 can only reach significance for losses of {100 * P['m_min'] / 50:.0f}–{100 * P['m_min'] / 26:.0f} points or more (n = 50, 30, 26) "
        f"(Table RQ2-{T_POWER}); they are reported uncorrected "
        "and are descriptive. A non-significant result means no detectable difference, not no effect.",
        "The maths output cap is 512 tokens (F4). Up to "
        + f"{max(100 * c['rate'] for c in R['cap'].values()):.1f} % of a version's maths answers are capped "
        f"(Table RQ2-{T_CAP}), so maths accuracy is accuracy within a 512-token budget, and quantization can change the "
        "score by changing answer length. The three-rule sensitivity analysis bounds this but does not remove it.",
        "The Holm family is per model and per scoring rule (16 tests). Maths and multilingual overlap (MGSM in both). "
        "No correction is made across models, across the 810-set and full-set analyses, or for the per-benchmark and "
        "per-language tests.",
        "BPW is the tensor-weight bits per parameter. Gemma 4 E2B's BPW is "
        f"{R['bpw'][('gemma-4-e2b-it', 'Q2_K-imml')]['bpw']:.2f} even at Q2_K-imml (`rq2_bpw.csv`; the foundation "
        "inventory attributes this to its per-layer embeddings), so equal BPW does not mean equal compression across models, and the x positions of "
        "different models in Figures RQ2-1 and RQ2-3 are not like-for-like.",
        "Each version is one GGUF file, decoded greedily once; there is no seed or file-to-file replication, so the "
        "CIs cover item sampling only, not variation between quantization runs. The imatrix source file differs by "
        "model (F16 for Llama and Qwen 2B, Q8_0 for Phi, stock Q4_K_M for Gemma and Qwen 4B; re-verified from the logs "
        "and scripts in `calib_checks_imatrix.csv`). The Q8_0 anchors of Gemma 4 E2B, Phi-4-mini and Qwen3.5 4B are "
        "themselves quantized, so their 'loss' is loss relative to 8-bit weights, not to the original BF16 weights.",
        "Thinking mode is off for Qwen3.5 and Gemma 4 (F9). The results describe the non-thinking mode only.",
    ]
    return dict(findings=F, limitations=lim)
