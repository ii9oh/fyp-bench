"""Numbers behind FYP Guide/15_DESIGN_FREEZE_PROPOSAL.md (read-only on results/; prints to stdout).

Run from fyp-bench/:  ~/myenv/bin/python3 scripts/analysis/design_freeze_numbers.py [--no-power]
Sections: per-device timing, variant factors, matrix options (device-hours), memory, discordance,
MGSM design effect, exact-McNemar MDE, floor-test sample sizes, max-token cap effects.
Results files that are still being written are read as they are (partial last lines skipped).
"""
import json
import os
import statistics as st
import sys
from functools import lru_cache

import numpy as np
from scipy.stats import binom

R = os.path.join(os.path.dirname(__file__), "..", "..", "results")
MC = {"mmlu", "arc_challenge", "hellaswag"}
CAPS = {"mmlu": "knowledge", "arc_challenge": "commonsense", "hellaswag": "commonsense",
        "gsm8k": "math", "mgsm": "multilingual"}


def load(path):
    rows = []
    with open(path) as f:
        for line in f:
            try:
                rows.append(json.loads(line))
            except json.JSONDecodeError:
                pass
    return rows


def per_class(rows):
    mc = [r["wall_s"] for r in rows if r["benchmark"] in MC]
    ma = [r["wall_s"] for r in rows if r["benchmark"] not in MC]
    return st.mean(mc), st.mean(ma)


# ---------------------------------------------------------------- timing
MCF = 148 / 109  # MC prompt tokens: all 600 items vs the 9 pilot items (Mac, Qwen3.5 2B tokenizer)
ANDROID = {
    "Llama 3.2 1B": "raw/20261026-134927-android-llama-3.2-1b-instruct-Q4_K_M.jsonl",
    "Qwen3.5 2B": "raw/20261128-074738-android-qwen3.5-2b-Q4_K_M-imml.jsonl",
    "Gemma 4 E2B": "raw/20261201-111732-android-gemma-4-e2b-it-Q4_K_M.jsonl",
    "Phi-4-mini": "raw/20261201-204448-android-phi-4-mini-instruct-Q4_K_M.jsonl",
    "Qwen3.5 4B": "raw/20261130-124756-android-qwen3.5-4b-Q4_K_M.jsonl",
}
models = list(ANDROID)
A = {}
print("== OUKITEL C51 app runs (Q4_K_M; s/item; MC corrected x%.2f)" % MCF)
for m, p in ANDROID.items():
    rows = load(os.path.join(R, p))
    mc, ma = per_class(rows)
    A[m] = (mc * MCF, ma)
    ma_rows = [r for r in rows if r["benchmark"] not in MC]
    print(f"  {m:13s} MC {mc:5.1f}->{mc*MCF:5.1f}  maths {ma:6.1f}  prefill med "
          f"{st.median(r['prefill_tps'] for r in rows):5.1f}  decode med (maths) "
          f"{st.median(r['decode_tps'] for r in ma_rows):4.2f}  peak VmRSS {max(r['peak_rss_mb'] for r in rows):.0f} MB"
          f"  RssAnon {max(r['rss_anon_mb'] for r in rows):.0f} MB  thermal {rows[0]['thermal_start']}->"
          f"{max(r['thermal_end'] for r in rows)}  batt {rows[0]['battery_temp_c_start']}->"
          f"{max(r['battery_temp_c_end'] for r in rows)} C  usb {rows[0]['usb_powered']}")

ios_mc, ios_ma = per_class(load(os.path.join(R, "raw/smoke-ios.jsonl")))
ios_mc *= MCF  # same pilot items, same prompt-length correction as Android (Mac Metal pilot/all MC ratio is 1.23-1.38)
L = A["Llama 3.2 1B"]
I = {m: (ios_mc * A[m][0] / L[0], ios_ma * A[m][1] / L[1]) for m in models}  # Llama measured, others scaled

q_mc = st.mean(r["wall_s"] for r in load(os.path.join(R, "quant/acc/mac-qwen3.5-2b-Q4_K_M-imml-mc.jsonl")))
q_ma = st.mean(r["wall_s"] for r in load(os.path.join(R, "quant/acc/mac-qwen3.5-2b-Q4_K_M-imml.jsonl")))
f_mc = st.mean(r["wall_s"] for r in load(os.path.join(R, "quant/acc/mac-qwen3.5-2b-F16-mc.jsonl")))
f_ma = st.mean(r["wall_s"] for r in load(os.path.join(R, "quant/acc/mac-qwen3.5-2b-F16.jsonl")))
Q = A["Qwen3.5 2B"]
M = {m: (q_mc * A[m][0] / Q[0], q_ma * A[m][1] / Q[1]) for m in models}
smac = load(os.path.join(R, "raw/smoke-mac.jsonl"))
M["Llama 3.2 1B"] = (MCF * st.mean(r["wall_s"] for r in smac if r["benchmark"] in MC), ios_ma)  # smoke-mac MGSM stalled
M_alt = dict(M)
M["Phi-4-mini"] = (3.5 * MCF, (3 * 28.3 + 18 * 50.6) / 21)  # Mac parity evidence, llama-server run (parity-evidence/phi-4-mini/server.chat.jsonl)
M_eng = dict(M)
M_eng["Phi-4-mini"] = (1.83 * MCF, (3 * 17.87 + 18 * 34.59) / 21)  # same Mac, same day, engine_cli run (engine.chat.jsonl)
FULL, S210, S420 = (600, 450), (90, 120), (180, 240)

print("\n== hours per run at the reference variant (Q4_K_M[-im])")
for m in models:
    h = lambda b, n: (n[0] * b[m][0] + n[1] * b[m][1]) / 3600
    print(f"  {m:13s} Mac {h(M, FULL):5.2f} (alt {h(M_alt, FULL):4.2f})  iPhone {h(I, FULL):4.2f}  "
          f"OUKITEL 210 {h(A, S210):4.2f}  420 {h(A, S420):5.2f}  1050 {h(A, FULL):5.2f}")
print(f"  Mac Qwen3.5 2B F16 measured: {(600*f_mc+450*f_ma)/3600:.2f} h (maths x{f_ma/q_ma:.2f}, MC x{f_mc/q_mc:.2f})")

# ---------------------------------------------------------------- variant factors
P_MC, P_MA = 148, 140
REF = (26.50, 4.95, 398)  # Qwen3.5 2B Q4_K_M-imml: pp128, tg64 (results/speed/20261127-231825-b.md), Mac maths tokens


def tok(pp, tg, o):
    return P_MC / pp + 2 / tg, P_MA / pp + o / tg


SPECS = {"Q8_0": (26.50, 4.95 / 1.57, 408), "Q6_K-im": (26.50, 4.95 / 1.21, 408),
         "Q4_K_M": (26.50, 4.95, 408), "Q4_K_M-im": REF, "Q4_0-im": (32.26, 5.42, 410),
         "IQ4_NL-im": (30.33, 5.24, 410), "Q3_K_M-im": (14.26, 5.43, 410), "Q2_K-im": (12.90, 5.82, 435)}
r_mc, r_ma = tok(*REF)
AF = {k: (tok(*v)[0] / r_mc, tok(*v)[1] / r_ma) for k, v in SPECS.items()}
MF = {"F16": (f_mc / q_mc, f_ma / q_ma), "Q8_0": (1.0, f_ma / q_ma), "Q6_K-im": (1.0, f_ma / q_ma), "Q4_K_M-im": (1, 1)}
for k in ["Q4_K_M", "Q4_0-im", "IQ4_NL-im", "Q3_K_M-im", "Q2_K-im"]:
    MF[k] = (1.0, 1.2)
print("\n== variant factors (MC, maths) vs Q4_K_M-im")
print("  CPU   ", {k: (round(a, 2), round(b, 2)) for k, (a, b) in AF.items()})
print("  Metal ", {k: (round(a, 2), round(b, 2)) for k, (a, b) in MF.items()})


def hours(base, fac, m, v, n):
    return (n[0] * base[m][0] * fac[v][0] + n[1] * base[m][1] * fac[v][1]) / 3600


CORE = ["Q8_0", "Q4_K_M", "Q4_K_M-im", "Q3_K_M-im", "Q2_K-im"]
MACFULL = ["Q8_0", "Q6_K-im", "Q4_K_M", "Q4_K_M-im", "Q4_0-im", "IQ4_NL-im", "Q3_K_M-im", "Q2_K-im"]
BIG = {"Gemma 4 E2B", "Phi-4-mini", "Qwen3.5 4B"}
SMALL = ("Llama 3.2 1B", "Qwen3.5 2B")


def mac(mods, ladder, base=M):
    return [(m, v, FULL, base, MF) for m in mods for v in ladder] + \
           [(m, "F16", FULL, base, MF) for m in mods if m in SMALL]


def ios(mods, ladder):
    return [(m, v, FULL, I, MF) for m in mods for v in ladder]


def andr(mods, ladder, n):
    return [(m, v, n, A, AF) for m in mods for v in ladder if not (v == "Q8_0" and m in BIG)]


REPEATS = [(m, "Q4_K_M-im", S210, A, AF) for m in ("Llama 3.2 1B", "Qwen3.5 4B")]
THREE = ["Llama 3.2 1B", "Qwen3.5 2B", "Qwen3.5 4B"]
OPTIONS = {
    "A": {"Mac": mac(models, MACFULL), "iPhone": ios(models, CORE), "OUKITEL": andr(models, CORE, S210) + REPEATS},
    "B": {"Mac": mac(models, MACFULL), "iPhone": ios(models, CORE),
          "OUKITEL": andr(THREE, ["Q4_K_M", "Q4_K_M-im", "Q2_K-im"], S420) + REPEATS},
    "C": {"Mac": mac(models, CORE), "iPhone": ios(models, ["Q4_K_M", "Q4_K_M-im", "Q2_K-im"]),
          "OUKITEL": andr(THREE, ["Q4_K_M-im", "Q2_K-im"], S210)},
}
print("\n== matrix options (device-hours, cooldowns/loads excluded)")
for name, plan in OPTIONS.items():
    for dev, runs in plan.items():
        per = {}
        for (m, v, n, b, f) in runs:
            per[m] = per.get(m, 0) + hours(b, f, m, v, n)
        print(f"  {name} {dev:8s} runs={len(runs):3d} total={sum(per.values()):6.1f} h  "
              + ", ".join(f"{m}: {h:.1f}" for m, h in per.items()))
    if "Mac" in plan:
        alt = mac(models, MACFULL if name != "C" else CORE, base=M_alt)
        print(f"  {name} Mac with Phi at the Android-ratio rate: {sum(hours(b, f, m, v, n) for (m, v, n, b, f) in alt):.1f} h")
        alt2 = mac(models, MACFULL if name != "C" else CORE, base=M_eng)
        print(f"  {name} Mac with Phi at the engine-run rate: {sum(hours(b, f, m, v, n) for (m, v, n, b, f) in alt2):.1f} h")
print("  iPhone add-on Q4_0-im + IQ4_NL-im, 5 models:",
      round(sum(hours(I, MF, m, v, FULL) for m in models for v in ["Q4_0-im", "IQ4_NL-im"]), 1), "h")
print("  iPhone option A without Q8_0 for Gemma/Phi/Qwen 4B:",
      round(sum(hours(I, MF, m, v, FULL) for m in models for v in CORE if not (v == "Q8_0" and m in BIG)), 1), "h")
print("  OUKITEL full set, core ladder (for comparison):",
      round(sum(hours(b, f, m, v, n) for (m, v, n, b, f) in andr(models, CORE, FULL)), 1), "h")
par_a = sum(2 * (9 * A[m][0] / MCF * AF["Q2_K-im"][0] + 21 * A[m][1] * AF["Q2_K-im"][1]) for m in models) / 3600
par_i = sum(2 * (9 * I[m][0] / MCF + 21 * I[m][1]) for m in models) / 3600
print(f"  parity: OUKITEL Q2_K-im app+ref, 5 models {par_a:.1f} h; iPhone app+ref, 5 models {par_i:.1f} h")

# ---------------------------------------------------------------- memory projection
print("\n== memory: Q8_0 nominal size and projected VmRSS (scaled from the Q4_K_M app peak)")
FILES = {"Llama 3.2 1B": (762.81 * 2**20, 1.24), "Qwen3.5 2B": (1312164800, 1.94),
         "Gemma 4 E2B": (3427874752, 4.65), "Phi-4-mini": (2493840704, 3.84), "Qwen3.5 4B": (2783446880, 4.33)}
for m, p in ANDROID.items():
    peak = max(r["peak_rss_mb"] for r in load(os.path.join(R, p)))
    sz, par = FILES[m]
    q8 = par * 1e9 * 8.5 / 8
    print(f"  {m:13s} Q4 file {sz/1e9:.2f} GB  peak {peak/1000:.2f} GB  Q8_0 {q8/1e9:.2f} GB -> proj {peak/1000*q8/sz:.1f} GB")

# ---------------------------------------------------------------- discordance and MGSM design effect


def mac_run(tag):
    d = {}
    for suf in ["", "-mc"]:
        p = os.path.join(R, f"quant/acc/mac-qwen3.5-2b-{tag}{suf}.jsonl")
        if os.path.exists(p):
            for r in load(p):
                if r.get("correct") in (0, 1):
                    d[r["item_id"]] = r
    return d


F16 = mac_run("F16")
print("\n== discordance vs F16 (Qwen3.5 2B, Mac): psi %, delta pp (F16-only/variant-only)")
for t in ["Q4_K_M", "Q4_K_M-imen", "Q4_K_M-imml", "Q4_0-imml", "IQ4_NL-imml", "Q3_K_M-imml", "Q2_K-imen", "Q2_K-imml"]:
    D = mac_run(t)
    out = []
    for c in ["knowledge", "commonsense", "math", "multilingual"]:
        ids = [i for i in D if i in F16 and CAPS[F16[i]["benchmark"]] == c]
        if ids:
            b = sum(F16[i]["correct"] == 1 and D[i]["correct"] == 0 for i in ids)
            cc = sum(F16[i]["correct"] == 0 and D[i]["correct"] == 1 for i in ids)
            out.append(f"{c[:5]} n={len(ids)} {100*(b+cc)/len(ids):.1f} {100*(cc-b)/len(ids):+.1f} ({b}/{cc})")
    print(f"  {t:12s} " + " | ".join(out))
rng = np.random.default_rng(20261202)
for t in ["Q4_K_M", "Q4_K_M-imml", "Q4_K_M-imen", "Q2_K-imen", "Q2_K-imml"]:
    D = mac_run(t)
    prob = {}
    for i in D:
        if i in F16 and F16[i]["benchmark"] == "mgsm":
            prob.setdefault(i.split("-")[-1], []).append(D[i]["correct"] - F16[i]["correct"])
    keys = list(prob)
    arr = np.array([x for k in keys for x in prob[k]])
    iid = [arr[rng.integers(0, len(arr), len(arr))].mean() for _ in range(5000)]
    cl = [np.concatenate([prob[keys[k]] for k in rng.integers(0, len(keys), len(keys))]).mean() for _ in range(5000)]
    print(f"  MGSM design effect {t:12s} {np.var(cl)/np.var(iid):.2f}")

# ---------------------------------------------------------------- stratified timing check
# The pilot has 3 GSM8K : 18 MGSM maths items; the 210 subset has 30 : 90 and the full set 150 : 300.
print("\n== stratified check: maths time weighted by GSM8K/MGSM share (pooled pilot mean in brackets)")
for m, p in ANDROID.items():
    rows = load(os.path.join(R, p))
    g = st.mean(r["wall_s"] for r in rows if r["benchmark"] == "gsm8k")
    mg = st.mean(r["wall_s"] for r in rows if r["benchmark"] == "mgsm")
    print(f"  {m:13s} OUKITEL GSM8K {g:6.1f} MGSM {mg:6.1f}  210-weighted {(30*g+90*mg)/120:6.1f}  "
          f"1050-weighted {(150*g+300*mg)/450:6.1f}  [{A[m][1]:.1f}]")
irows = load(os.path.join(R, "raw/smoke-ios.jsonl"))
ig = st.mean(r["wall_s"] for r in irows if r["benchmark"] == "gsm8k")
im = st.mean(r["wall_s"] for r in irows if r["benchmark"] == "mgsm")
print(f"  iPhone Llama GSM8K {ig:.2f} MGSM {im:.2f}  1050-weighted {(150*ig+300*im)/450:.2f}  [{ios_ma:.2f}]")
stall = load(os.path.join(R, "quant/acc/mac-qwen3.5-2b-Q4_K_M-imen.jsonl"))
slow = [r["wall_s"] for r in stall if r["wall_s"] > 100]
print(f"  Mac stalls, Q4_K_M-imen maths run: {len(slow)} items > 100 s, max {max(slow):.0f} s, "
      f"run {sum(r['wall_s'] for r in stall)/3600:.2f} h vs {450*st.mean(r['wall_s'] for r in stall if r['wall_s'] <= 100)/3600:.2f} h without them")

# ---------------------------------------------------------------- cross-device floor snapshot (MC, Android llama-server vs Mac)
fl = os.path.join(R, "quant/acc/android-qwen3.5-2b-Q4_K_M-imml-mc.jsonl")
if os.path.exists(fl):
    macq = {r["item_id"]: r for r in load(os.path.join(R, "quant/acc/mac-qwen3.5-2b-Q4_K_M-imml-mc.jsonl"))}
    an = [r for r in load(fl) if r["item_id"] in macq]
    fk = sum(r["correct"] != macq[r["item_id"]]["correct"] for r in an)
    print(f"\n== MC floor snapshot (Android llama-server vs Mac, Q4_K_M-imml): {fk}/{len(an)} correctness flips "
          f"({100*fk/len(an):.1f} %), {sum(r['output_text'] != macq[r['item_id']]['output_text'] for r in an)} text differences")

# ---------------------------------------------------------------- max-token cap
print("\n== maths output cap (Qwen3.5 2B, Mac, 450 items)")
for t in ["F16", "Q4_K_M", "Q4_K_M-imml", "Q2_K-imml"]:
    rows = load(os.path.join(R, f"quant/acc/mac-qwen3.5-2b-{t}.jsonl"))
    o = [r["output_tokens"] for r in rows]
    capd = sum(r["finish_reason"] == "length" for r in rows)
    m384 = st.mean(min(x, 384) for x in o)
    m1024 = st.mean(1024 if r["finish_reason"] == "length" else r["output_tokens"] for r in rows)
    lost = sum(r["correct"] == 1 and r["finish_reason"] == "stop" and r["output_tokens"] > 384 for r in rows)
    print(f"  {t:12s} capped {capd}/450  cap384 tokens {100*(m384/st.mean(o)-1):+.0f}%  correct answers "
          f"finishing at 385-512 tokens {lost}/{sum(r['correct'] for r in rows)}  cap1024 worst {100*(m1024/st.mean(o)-1):+.0f}%")

if "--no-power" in sys.argv:
    sys.exit(0)

# ---------------------------------------------------------------- exact McNemar power


@lru_cache(None)
def reject(D, alpha):
    k = np.arange(D + 1)
    return np.minimum(1, 2 * binom.cdf(np.minimum(k, D - k), D, 0.5)) <= alpha


def power(n, psi, delta, alpha):
    """P(exact two-sided McNemar p <= alpha); discordant count ~ Bin(n, psi), split by (psi+delta)/(2 psi)."""
    if delta > psi:
        return 0.0
    q = (psi + delta) / (2 * psi)
    tot = 0.0
    for D, pd in zip(range(n + 1), binom.pmf(np.arange(n + 1), n, psi)):
        if D and pd > 1e-12:
            tot += pd * binom.pmf(np.arange(D + 1), D, q)[reject(D, alpha)].sum()
    return tot


def mde(n, psi, alpha):
    for d in np.arange(0.005, psi + 1e-9, 0.005):
        if power(n, psi, d, alpha) >= 0.8:
            return f"{100*d:.1f}"
    return "-"


print("\n== MDE (pp) for 80% power, exact McNemar, alpha 0.05 / 0.0025")
CELLS = {"knowledge": ((200, 60, 30), (0.075, 0.19, 0.34)), "commonsense": ((400, 120, 60), (0.05, 0.10, 0.16)),
         "math": ((150, 60, 30), (0.20, 0.31, 0.38)), "multilingual": ((300, 180, 90), (0.20, 0.31)),
         "whole set": ((1050, 420, 210), (0.124, 0.16, 0.32))}
for cap, (ns, psis) in CELLS.items():
    for n in ns:
        print(f"  {cap:12s} n={n:4d} " + "  ".join(f"psi {100*p:.1f}: {mde(n, p, .05)}/{mde(n, p, .0025)}" for p in psis))
print("\n== shared items needed for 80% power, quant-only vs floor-only flips (independent flips assumed)")
for pf in (0.018, 0.033, 0.05, 0.10):
    row = []
    for pq in (0.075, 0.10, 0.20, 0.31):
        a, b = pq * (1 - pf), pf * (1 - pq)
        n_min = next((n for n in range(10, 1201, 5) if power(n, a + b, a - b, 0.05) >= 0.8), None)
        row.append(f"pq {pq:.3f}: {n_min}")
    print(f"  floor {pf:.3f}  " + "  ".join(row))
