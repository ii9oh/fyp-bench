"""Independent recomputation of device-hours for 15_DESIGN_FREEZE_PROPOSAL.md (read-only on results/)."""
import json, statistics as st, os, sys
R = "/Users/sohaib/Desktop/APU/Semester 2/RMCE/final assignment/fyp-bench/results"
def load(p):
    o = []
    for l in open(os.path.join(R, p)):
        try: o.append(json.loads(l))
        except Exception: pass
    return o
MCB = {"mmlu", "arc_challenge", "hellaswag"}
def stats(rows):
    g = lambda bs: [r["wall_s"] for r in rows if r["benchmark"] in bs]
    return dict(mc=st.mean(g(MCB)), gsm=st.mean(g({"gsm8k"})), mgsm=st.mean(g({"mgsm"})),
                ma=st.mean(g({"gsm8k", "mgsm"})))
AND = {"llama": "raw/20261026-134927-android-llama-3.2-1b-instruct-Q4_K_M.jsonl",
       "q2b": "raw/20261128-074738-android-qwen3.5-2b-Q4_K_M-imml.jsonl",
       "gemma": "raw/20261201-111732-android-gemma-4-e2b-it-Q4_K_M.jsonl",
       "phi": "raw/20261201-204448-android-phi-4-mini-instruct-Q4_K_M.jsonl",
       "q4b": "raw/20261130-124756-android-qwen3.5-4b-Q4_K_M.jsonl"}
MOD = list(AND)
# MC prompt-length correction: all 600 MC items vs the 9 pilot items (Mac, Qwen tokenizer)
macmc = load("quant/acc/mac-qwen3.5-2b-Q4_K_M-imml-mc.jsonl")
pil = {"mmlu-107", "mmlu-124", "mmlu-394", "arc-MCAS_2006_9_44", "arc-Mercury_7166425", "arc-Mercury_7186568",
       "hellaswag-712", "hellaswag-951", "hellaswag-1085"}
k = st.mean(r["prompt_tokens"] for r in macmc) / st.mean(r["prompt_tokens"] for r in macmc if r["item_id"] in pil)
print("MC prompt factor", round(k, 3))
A = {m: stats(load(p)) for m, p in AND.items()}
ios = stats(load("raw/smoke-ios.jsonl"))
# per-item times (mc, gsm, mgsm) under two schemes: pooled maths (as proposal) and stratified
def triple(s, strat):
    return (s["mc"] * k, s["gsm"] if strat else s["ma"], s["mgsm"] if strat else s["ma"])
NS = {"210": (90, 30, 90), "420": (180, 60, 180), "1050": (600, 150, 300)}
def h(t, n): return (n[0] * t[0] + n[1] * t[1] + n[2] * t[2]) / 3600
# Mac Qwen 2B measured (full set)
def macstats(tag):
    a = load(f"quant/acc/mac-qwen3.5-2b-{tag}.jsonl") + load(f"quant/acc/mac-qwen3.5-2b-{tag}-mc.jsonl")
    return stats(a)
qm, fm = macstats("Q4_K_M-imml"), macstats("F16")
print("Mac Qwen2B imml full h", round(h((qm["mc"], qm["gsm"], qm["mgsm"]), NS["1050"]), 3),
      "F16", round(h((fm["mc"], fm["gsm"], fm["mgsm"]), NS["1050"]), 3))
smac = stats(load("raw/smoke-mac.jsonl"))
# Phi Mac parity evidence (llama-server and engine runs, same Mac, 2026-11-03)
def pe(f):
    rows = [json.loads(l) for l in open(os.path.expanduser(f"~/Developer/fyp_bench/docs/parity-evidence/phi-4-mini/{f}"))]
    w = lambda p: [r["wall_ms"] / 1000 for r in rows if r["item_id"].startswith(p)]
    mc = w("mmlu") + w("arc") + w("hellaswag")
    return dict(mc=st.mean(mc), gsm=st.mean(w("gsm8k")), mgsm=st.mean(w("mgsm")), ma=st.mean(w("gsm8k") + w("mgsm")))
phi_srv, phi_eng = pe("server.chat.jsonl"), pe("engine.chat.jsonl")
print("Phi Mac server", {a: round(b, 2) for a, b in phi_srv.items()}, "engine", {a: round(b, 2) for a, b in phi_eng.items()})

for strat in (False, True):
    print("\n#### scheme:", "STRATIFIED (GSM8K and MGSM separately)" if strat else "POOLED (proposal)")
    AT = {m: triple(A[m], strat) for m in MOD}
    L = AT["llama"]; IT = triple(ios, strat)
    I = {m: tuple(IT[j] * AT[m][j] / L[j] for j in range(3)) for m in MOD}
    Q = AT["q2b"]; QM = (qm["mc"], qm["gsm"], qm["mgsm"]) if strat else (qm["mc"], qm["ma"], qm["ma"])
    Mac = {m: tuple(QM[j] * AT[m][j] / Q[j] for j in range(3)) for m in MOD}
    Mac["llama"] = (smac["mc"], IT[1], IT[2])
    MacAlt = dict(Mac)
    Mac["phi"] = triple(phi_srv, strat)
    MacEng = dict(Mac); MacEng["phi"] = triple(phi_eng, strat)
    for m in MOD:
        print(f"  {m:6s} OUK 210 {h(AT[m],NS['210']):.2f} 420 {h(AT[m],NS['420']):.2f} 1050 {h(AT[m],NS['1050']):.2f} | iPhone {h(I[m],NS['1050']):.2f} | Mac {h(Mac[m],NS['1050']):.2f} (Android-ratio {h(MacAlt[m],NS['1050']):.2f}, engine-run {h(MacEng[m],NS['1050']):.2f})")
    # variant factors: own derivation from llama-bench (20261127-231825-b.md) and Mac output tokens
    pp0, tg0 = 26.50, 4.95
    out = {"Q4_K_M-im": 398.28, "Q4_K_M": 407.73, "Q2_K-im": 435.38, "Q8_0": 408.49, "Q6_K-im": 408.49,
           "Q3_K_M-im": 410, "Q4_0-im": 410, "IQ4_NL-im": 410}
    sizes = {"Q8_0": 1.94e9 * 8.5 / 8, "Q4_K_M": 1312164800}
    spd = {"Q4_K_M-im": (26.50, 4.95), "Q4_K_M": (26.50, 4.95),  # same-speed file (12-02 sweep: 26.69/5.00 vs 26.07/4.97)
           "Q8_0": (26.50, 4.95 * 1312164800 / sizes["Q8_0"]), "Q6_K-im": (26.50, 4.95 * 1312164800 / (1.94e9 * 6.5625 / 8)),
           "Q4_0-im": (32.26, 5.42), "IQ4_NL-im": (30.33, 5.24), "Q3_K_M-im": (14.26, 5.43), "Q2_K-im": (12.90, 5.82)}
    PM, PA = 148.19, 140
    def t(v): pp, tg = spd[v]; return (PM / pp + 2 / tg, PA / pp + out[v] / tg)
    b = t("Q4_K_M-im")
    AF = {v: (t(v)[0] / b[0], t(v)[1] / b[1]) for v in spd}
    if not strat: print("  CPU factors", {v: (round(a, 2), round(c, 2)) for v, (a, c) in AF.items()})
    fmf, fma = fm["mc"] / qm["mc"], fm["ma"] / qm["ma"]
    MF = {"F16": (fmf, fma), "Q8_0": (1, fma), "Q6_K-im": (1, fma), "Q4_K_M-im": (1, 1)}
    for v in ["Q4_K_M", "Q4_0-im", "IQ4_NL-im", "Q3_K_M-im", "Q2_K-im"]: MF[v] = (1, 1.2)
    def hv(T, F, m, v, n): f = F[v]; return (n[0] * T[m][0] * f[0] + (n[1] * T[m][1] + n[2] * T[m][2]) * f[1]) / 3600
    CORE = ["Q8_0", "Q4_K_M", "Q4_K_M-im", "Q3_K_M-im", "Q2_K-im"]
    FULLL = ["Q8_0", "Q6_K-im", "Q4_K_M", "Q4_K_M-im", "Q4_0-im", "IQ4_NL-im", "Q3_K_M-im", "Q2_K-im"]
    BIG = {"gemma", "phi", "q4b"}
    def mac_tot(T, lad): return sum(hv(T, MF, m, v, NS["1050"]) for m in MOD for v in lad) + sum(hv(T, MF, m, "F16", NS["1050"]) for m in ("llama", "q2b"))
    def ios_tot(lad, mods=MOD, skip_big_q8=False):
        return sum(hv(I, MF, m, v, NS["1050"]) for m in mods for v in lad if not (skip_big_q8 and v == "Q8_0" and m in BIG))
    def and_tot(mods, lad, n): return sum(hv(AT, AF, m, v, NS[n]) for m in mods for v in lad if not (v == "Q8_0" and m in BIG))
    rep = sum(hv(AT, AF, m, "Q4_K_M-im", NS["210"]) for m in ("llama", "q4b"))
    THREE = ["llama", "q2b", "q4b"]
    res = {
        "A": (mac_tot(Mac, FULLL), mac_tot(MacAlt, FULLL), mac_tot(MacEng, FULLL), ios_tot(CORE), and_tot(MOD, CORE, "210") + rep),
        "B": (mac_tot(Mac, FULLL), mac_tot(MacAlt, FULLL), mac_tot(MacEng, FULLL), ios_tot(CORE), and_tot(THREE, ["Q4_K_M", "Q4_K_M-im", "Q2_K-im"], "420") + rep),
        "C": (mac_tot(Mac, CORE), mac_tot(MacAlt, CORE), mac_tot(MacEng, CORE), ios_tot(["Q4_K_M", "Q4_K_M-im", "Q2_K-im"]), and_tot(THREE, ["Q4_K_M-im", "Q2_K-im"], "210")),
    }
    for o, (a, b2, c, d, e) in res.items():
        print(f"  Option {o}: Mac {a:.1f} (Phi Android-ratio {b2:.1f}; Phi engine-run {c:.1f})  iPhone {d:.1f}  OUKITEL {e:.1f}")
    print("  iPhone A without Q8_0 for the 3 larger models:", round(ios_tot(CORE, skip_big_q8=True), 1))
    print("  OUKITEL full set core ladder:", round(and_tot(MOD, CORE, "1050"), 1))

