"""RQ2 / RQ3 accuracy analysis on the Mac result files (read-only).

Outputs: results/analysis/master_2026-12-08/accuracy.md, accuracy.json, and figures
fig01..fig06 in results/figures/final/.
"""
import json
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from scripts.analysis.master.common import *  # noqa

R = mac_runs()
md = []
J = {}
ALPHA = 0.05


def rows_cap(rows, cap):
    return {i: r for i, r in rows.items() if cap_of(r) == cap}


def acc_of(rows, score=None):
    sc = score or (lambda r: r["correct"])
    n = len(rows)
    k = sum(sc(r) for r in rows.values())
    lo, hi = wilson(k, n)
    return 100 * k / n if n else float("nan"), 100 * lo, 100 * hi, n


def variants_of(model):
    vs = [ANCHOR[model]] + LADDER
    return [v for v in vs if (model, v) in R]


# ------------------------------------------------------------ T1 accuracy table
md.append("## A1. Accuracy per model x variant x capability (Mac, Wilson 95% CI)\n")
md.append("Item sets: Llama 3.2 1B and Qwen3.5 2B = 1,050 items (GSM8K 150, MGSM 6x50); the other "
          "three models = 810 items (GSM8K 30, MGSM 6x30). Qwen3.5 4B Q8_0 anchor: 716 items "
          "(maths 116/210). BPW = 16 x file size / F16 size.\n")
J["acc"] = {}
for m in MODELS:
    rows_out = []
    for v in variants_of(m):
        rr = R[(m, v)]
        cells = []
        J["acc"].setdefault(m, {})[v] = {}
        for c in CAPS + ["all"]:
            sub = rr if c == "all" else rows_cap(rr, c)
            a, lo, hi, n = acc_of(sub)
            J["acc"][m][v][c] = [a, lo, hi, n]
            cells.append(f"{a:.1f} [{lo:.1f}, {hi:.1f}] (n={n})")
        rows_out.append([v, f"{bpw(m, v):.2f}", f"{size_gib(m, v):.2f}"] + cells)
    md.append(f"\n**{SHORT[m]}** (anchor {ANCHOR[m]})\n\n")
    md.append(md_table(["Variant", "BPW", "GiB"] + [CAP_LABEL[c] for c in CAPS] + ["All"], rows_out))

# ------------------------------------------------------------ T2 paired vs anchor + Holm
md.append("\n## A2. Paired exact McNemar vs anchor, Holm-corrected within model "
          "(family = 4 capabilities x 4 ladder variants = 16 tests)\n\n"
          "Delta = variant - anchor in points on the common items, with a paired bootstrap 95% CI "
          "(2,000 resamples). 'A-only' = items right only at the anchor.\n")
J["paired"] = {}


def paired_family(score=None, tag=""):
    res = {}
    for m in MODELS:
        an = R[(m, ANCHOR[m])]
        tests = []
        for v in LADDER:
            if (m, v) not in R:
                continue
            vr = R[(m, v)]
            for c in CAPS:
                ids = [i for i in an if i in vr and cap_of(an[i]) == c]
                s = paired(an, vr, ids, score=score)
                tests.append((v, c, s))
        adj = holm([t[2]["p"] for t in tests])
        for (v, c, s), pa in zip(tests, adj):
            s["p_holm"] = pa
            s["sig_drop"] = bool(pa < ALPHA and s["delta"] < 0)
            s["sig_gain"] = bool(pa < ALPHA and s["delta"] > 0)
            res.setdefault(m, {}).setdefault(v, {})[c] = s
    return res


P = paired_family()
PS = paired_family(score=strict)
J["paired"] = P
J["paired_strict"] = PS
for m in MODELS:
    rows_out = []
    for v in LADDER:
        for c in CAPS:
            s = P[m][v][c]
            flag = "**drop**" if s["sig_drop"] else ("gain" if s["sig_gain"] else "ns")
            rows_out.append([v, CAP_LABEL[c], s["n"], f"{s['acc_a']:.1f}", f"{s['acc_b']:.1f}",
                             f"{s['delta']:+.1f} [{s['lo']:+.1f}, {s['hi']:+.1f}]",
                             f"{s['a_only']}/{s['b_only']}", fmt_p(s["p"]), fmt_p(s["p_holm"]), flag])
    md.append(f"\n**{SHORT[m]}** vs {ANCHOR[m]}\n\n")
    md.append(md_table(["Variant", "Capability", "n", "Anchor %", "Variant %", "Delta [95% CI]",
                        "A-only/V-only", "p", "p Holm", "Result"], rows_out))

# ------------------------------------------------------------ T3 threshold + ranking
LEVEL = {"Q4_K_M-imml": 4, "Q3_K_M-imml": 3, "Q2_K-imml": 2}


def thresholds(PP):
    out = {}
    for m in MODELS:
        for c in CAPS:
            first = None
            for v in IMML:  # high -> low bits
                if PP[m][v][c]["sig_drop"]:
                    first = v
                    break
            out.setdefault(m, {})[c] = {
                "first": first,
                "bpw": bpw(m, first) if first else None,
                "ret_q3": PP[m]["Q3_K_M-imml"][c]["acc_b"] / PP[m]["Q3_K_M-imml"][c]["acc_a"] * 100,
                "ret_q2": PP[m]["Q2_K-imml"][c]["acc_b"] / PP[m]["Q2_K-imml"][c]["acc_a"] * 100,
                "d_q3": PP[m]["Q3_K_M-imml"][c]["delta"], "d_q2": PP[m]["Q2_K-imml"][c]["delta"],
                "stock_drop": PP[m]["Q4_K_M"][c]["sig_drop"],
                "nonmono": bool(first and any(not PP[m][w][c]["sig_drop"] for w in IMML[IMML.index(first) + 1:])),
            }
    return out


def rank_key(t):
    lvl = LEVEL.get(t["first"], 1)  # 1 = no significant drop down to Q2_K
    return (-lvl, t["ret_q3"], t["ret_q2"])


TH = thresholds(P)
THS = thresholds(PS)
J["thresholds"] = TH
J["thresholds_strict"] = THS

md.append("\n## A3. What degrades first: bit-width threshold per model x capability\n\n"
          "Threshold = the highest-bit imatrix variant whose drop vs the anchor is significant after "
          "Holm (p_Holm < 0.05, Delta < 0). Order within a model: earlier threshold first; ties broken "
          "by lower retention at Q3_K_M-imml, then Q2_K-imml. Retention = variant % / anchor % x 100 "
          "on the paired items. 'Stock Q4 drop' = stock Q4_K_M already significantly below the anchor.\n\n")
rank_rows = []
J["ranking"] = {}
for m in MODELS:
    order = sorted(CAPS, key=lambda c: rank_key(TH[m][c]))
    J["ranking"][m] = order
    for pos, c in enumerate(order, 1):
        t = TH[m][c]
        rank_rows.append([SHORT[m], pos, CAP_LABEL[c],
                          (t["first"] or "none down to Q2_K") + (f" ({t['bpw']:.2f} bpw)" if t["bpw"] else ""),
                          f"{t['ret_q3']:.0f}% ({t['d_q3']:+.1f})", f"{t['ret_q2']:.0f}% ({t['d_q2']:+.1f})",
                          "yes" if t["stock_drop"] else "no", "yes" if t["nonmono"] else ""])
md.append(md_table(["Model", "Rank (1 = first)", "Capability", "First significant drop",
                    "Retention Q3 (Delta)", "Retention Q2 (Delta)", "Stock Q4 drop", "Non-monotone"], rank_rows))

# cross-model summary: mean rank
mean_rank = {c: np.mean([J["ranking"][m].index(c) + 1 for m in MODELS]) for c in CAPS}
J["mean_rank"] = mean_rank
md.append("\nMean rank across the five models (1 = degrades first): " +
          ", ".join(f"{CAP_LABEL[c]} {mean_rank[c]:.1f}" for c in sorted(CAPS, key=mean_rank.get)) + "\n")
# Kendall's W concordance of the 5 rankings
ranks = np.array([[J["ranking"][m].index(c) + 1 for c in CAPS] for m in MODELS])
k_, n_ = ranks.shape
Rj = ranks.sum(axis=0)
S = ((Rj - Rj.mean()) ** 2).sum()
W = 12 * S / (k_ ** 2 * (n_ ** 3 - n_))
from scipy import stats as _st
chi2 = k_ * (n_ - 1) * W
pW = 1 - _st.chi2.cdf(chi2, n_ - 1)
J["kendall_W"] = [W, chi2, pW]
md.append(f"Kendall's W (agreement of the five models' orderings, no tie correction) = {W:.2f} "
          f"(chi2 = {chi2:.2f}, df = 3, p = {fmt_p(pW)}).\n")

# strict version of thresholds
md.append("\n### A3b. Same thresholds under strict scoring (capped = wrong)\n\n")
srows = []
changed = []
for m in MODELS:
    order = sorted(CAPS, key=lambda c: rank_key(THS[m][c]))
    for c in CAPS:
        a, b = TH[m][c]["first"], THS[m][c]["first"]
        if a != b:
            changed.append(f"{SHORT[m]} {c}: {a} -> {b}")
    srows.append([SHORT[m], " > ".join(CAP_LABEL[c].split(" (")[0] for c in order),
                  " > ".join(CAP_LABEL[c].split(" (")[0] for c in J["ranking"][m])])
md.append(md_table(["Model", "Order, strict", "Order, lenient (frozen scorer)"], srows))
md.append("\nThreshold changes lenient -> strict: " + ("; ".join(changed) if changed else "none") + "\n")
J["threshold_changes_strict"] = changed

# ------------------------------------------------------------ T4 stock vs imatrix
md.append("\n## A4. Stock Q4_K_M vs Q4_K_M-imml (same bits; Delta = imml - stock; Holm over 4 capabilities within model)\n\n")
J["stock_vs_imml"] = {}
rows_out = []
for m in MODELS:
    st, im = R[(m, "Q4_K_M")], R[(m, "Q4_K_M-imml")]
    tests = []
    for c in CAPS + ["all"]:
        ids = [i for i in st if i in im and (c == "all" or cap_of(st[i]) == c)]
        tests.append((c, paired(st, im, ids)))
    adj = holm([t[1]["p"] for t in tests[:4]]) + [tests[4][1]["p"]]
    for (c, s), pa in zip(tests, adj):
        s["p_holm"] = pa
        J["stock_vs_imml"].setdefault(m, {})[c] = s
        rows_out.append([SHORT[m], CAP_LABEL.get(c, "All items"), s["n"], f"{s['acc_a']:.1f}", f"{s['acc_b']:.1f}",
                         f"{s['delta']:+.1f} [{s['lo']:+.1f}, {s['hi']:+.1f}]", f"{s['a_only']}/{s['b_only']}",
                         fmt_p(s["p"]), fmt_p(pa) if c != "all" else "(not in family)"])
md.append(md_table(["Model", "Capability", "n", "Stock %", "imml %", "Delta [95% CI]", "Stock-only/imml-only",
                    "p", "p Holm"], rows_out))

# ------------------------------------------------------------ T5 512 cap sensitivity
md.append("\n## A5. 512-token cap sensitivity (maths items only: GSM8K + MGSM)\n\n"
          "Lenient = frozen scorer (last-number fallback may credit a capped answer); strict = capped answers "
          "scored wrong.\n\n")
rows_out = []
J["cap"] = {}
for m in MODELS:
    for v in variants_of(m):
        rr = {i: r for i, r in R[(m, v)].items() if r["benchmark"] in ("gsm8k", "mgsm")}
        n = len(rr)
        capd = [r for r in rr.values() if r.get("finish_reason") == "length"]
        len_ok = sum(r["correct"] for r in capd)
        lo, hi = wilson(len(capd), n)
        a_len = 100 * sum(r["correct"] for r in rr.values()) / n
        a_str = 100 * sum(strict(r) for r in rr.values()) / n
        J["cap"].setdefault(m, {})[v] = [n, len(capd), len_ok, a_len, a_str]
        rows_out.append([SHORT[m], v, n, f"{100*len(capd)/n:.1f} [{100*lo:.1f}, {100*hi:.1f}]",
                         f"{len_ok}", f"{a_len:.1f}", f"{a_str:.1f}", f"{a_str - a_len:+.1f}"])
md.append(md_table(["Model", "Variant", "Maths n", "Capped % [CI]", "Capped but scored correct",
                    "Lenient %", "Strict %", "Strict - lenient"], rows_out))

# ------------------------------------------------------------ T6 MGSM per language
md.append("\n## A6. MGSM per language (accuracy %, capped % in brackets)\n\n")
J["mgsm_lang"] = {}
rows_out = []
for m in MODELS:
    for v in variants_of(m):
        cells = []
        for L in LANGS:
            rr = [r for r in R[(m, v)].values() if r["benchmark"] == "mgsm" and r["language"] == L]
            if not rr:
                cells.append("–")
                continue
            a = 100 * sum(r["correct"] for r in rr) / len(rr)
            cp = 100 * sum(r.get("finish_reason") == "length" for r in rr) / len(rr)
            J["mgsm_lang"].setdefault(m, {}).setdefault(v, {})[L] = [a, cp, len(rr)]
            cells.append(f"{a:.0f} ({cp:.0f}) n={len(rr)}")
        rows_out.append([SHORT[m], v] + cells)
md.append(md_table(["Model", "Variant"] + LANGS, rows_out))

# per-language paired drop vs anchor pooled over models at Q3/Q2 (descriptive)
md.append("\nPooled over the five models (paired items vs anchor), per language:\n\n")
rows_out = []
J["lang_pooled"] = {}
for v in IMML:
    cells = []
    for L in LANGS:
        ao = bo = n = 0
        da = db = 0
        for m in MODELS:
            an, vr = R[(m, ANCHOR[m])], R[(m, v)]
            ids = [i for i in an if i in vr and an[i]["benchmark"] == "mgsm" and an[i]["language"] == L]
            s = paired(an, vr, ids, boot=1)
            ao += s["a_only"]; bo += s["b_only"]; n += s["n"]
            da += sum(an[i]["correct"] for i in ids); db += sum(vr[i]["correct"] for i in ids)
        J["lang_pooled"].setdefault(v, {})[L] = [n, 100 * da / n, 100 * db / n, ao, bo, mcnemar_exact(ao, bo)]
        cells.append(f"{100*da/n:.0f}->{100*db/n:.0f} ({ao}/{bo}, p={fmt_p(mcnemar_exact(ao, bo))})")
    rows_out.append([v] + cells)
md.append(md_table(["Variant"] + LANGS, rows_out))

# ------------------------------------------------------------ T7 Qwen2B extras
md.append("\n## A7. Qwen3.5 2B extras: calibration language, maths-free imatrix control, 4-bit types\n\n"
          "imml = maths+multilingual calibration text; imen = English-only text; imkn = ARC-train + "
          "HellaSwag-train only (no maths). Paired exact McNemar on common items, no correction "
          "(exploratory).\n\n")
m = "qwen3.5-2b"
pairs = [("Q4_K_M-imml", "Q4_K_M-imen"), ("Q2_K-imml", "Q2_K-imen"), ("Q4_K_M-imml", "Q4_K_M-imkn"),
         ("Q4_K_M", "Q4_K_M-imkn"), ("F16", "Q4_K_M-imkn"), ("Q2_K-imml", "Q2_K-imkn"),
         ("F16", "Q4_0-imml"), ("F16", "IQ4_NL-imml"), ("Q4_K_M-imml", "Q4_0-imml"), ("Q4_K_M-imml", "IQ4_NL-imml")]
rows_out = []
J["qwen2b_extra"] = {}
for a, b in pairs:
    ra, rb = R[(m, a)], R[(m, b)]
    for grp in ["MC", "math", "multilingual", "all"]:
        if grp == "MC":
            f = lambda r: r["benchmark"] in MC_BENCH
        elif grp == "all":
            f = lambda r: True
        else:
            f = lambda r, g=grp: cap_of(r) == g
        ids = [i for i in ra if i in rb and f(ra[i])]
        if not ids:
            continue
        s = paired(ra, rb, ids)
        J["qwen2b_extra"][f"{a}|{b}|{grp}"] = s
        rows_out.append([f"{a} vs {b}", grp, s["n"], f"{s['acc_a']:.1f}", f"{s['acc_b']:.1f}",
                         f"{s['delta']:+.1f} [{s['lo']:+.1f}, {s['hi']:+.1f}]", f"{s['a_only']}/{s['b_only']}", fmt_p(s["p"])])
md.append(md_table(["Pair (A vs B)", "Items", "n", "A %", "B %", "B - A [95% CI]", "A-only/B-only", "p"], rows_out))
# extras vs anchor per capability
rows_out = []
for v in ["Q4_0-imml", "IQ4_NL-imml", "Q4_K_M-imen", "Q2_K-imen"]:
    cells = []
    for c in CAPS:
        an, vr = R[(m, "F16")], R[(m, v)]
        ids = [i for i in an if i in vr and cap_of(an[i]) == c]
        s = paired(an, vr, ids, boot=1)
        cells.append(f"{s['acc_b']:.1f} ({s['delta']:+.1f}, p={fmt_p(s['p'])})")
    rows_out.append([v, f"{bpw(m, v):.2f}"] + cells)
md.append("\nQwen3.5 2B extra variants vs F16 per capability (accuracy, Delta, raw McNemar p):\n\n")
md.append(md_table(["Variant", "BPW"] + [CAP_LABEL[c] for c in CAPS], rows_out))

# ------------------------------------------------------------ T8 harmonised 810-item view
md.append("\n## A8. Harmonised 810-item view (Llama 1B and Qwen3.5 2B restricted to the 210-item maths subset)\n\n")
sub_ids = set(i for i, r in R[("phi-4-mini-instruct", "Q8_0")].items())
rows_out = []
J["h810"] = {}
for m in MODELS:
    an = R[(m, ANCHOR[m])]
    for v in IMML:
        vr = R[(m, v)]
        cells = []
        for c in CAPS:
            ids = [i for i in an if i in vr and i in sub_ids and cap_of(an[i]) == c]
            s = paired(an, vr, ids, boot=1)
            J["h810"].setdefault(m, {}).setdefault(v, {})[c] = s
            cells.append(f"{s['delta']:+.1f} (n={s['n']}, p={fmt_p(s['p'])})")
        rows_out.append([SHORT[m], v] + cells)
md.append(md_table(["Model", "Variant"] + [CAP_LABEL[c] for c in CAPS], rows_out))

# ------------------------------------------------------------ figures
plt.rcParams.update({"font.size": 9, "axes.spines.top": False, "axes.spines.right": False})

# fig01 capability vs bpw
fig, axes = plt.subplots(1, 5, figsize=(16, 3.8), sharey=True)
for ax, m in zip(axes, MODELS):
    for c in CAPS:
        xs, ys, lo, hi = [], [], [], []
        for v in [ANCHOR[m]] + IMML:
            a, l, h, n = J["acc"][m][v][c]
            xs.append(bpw(m, v)); ys.append(a); lo.append(a - l); hi.append(h - a)
        ax.errorbar(xs, ys, yerr=[lo, hi], color=CAP_COLOR[c], marker=CAP_MARK[c], ms=5, lw=1.5,
                    capsize=2, label=CAP_LABEL[c])
        a, l, h, n = J["acc"][m]["Q4_K_M"][c]
        ax.errorbar([bpw(m, "Q4_K_M") + 0.25], [a], yerr=[[a - l], [h - a]], color=CAP_COLOR[c],
                    marker=CAP_MARK[c], mfc="white", ms=6, capsize=2, lw=0)
    ax.set_xscale("log", base=2)
    ax.set_xticks([2, 3, 4, 6, 8, 16]); ax.set_xticklabels(["2", "3", "4", "6", "8", "16"])
    ax.set_title(f"{SHORT[m]} (anchor {ANCHOR[m].replace('-cpu', ' CPU')})")
    ax.set_xlabel("Effective bits per weight")
    ax.grid(alpha=0.3)
axes[0].set_ylabel("Accuracy (%) with Wilson 95% CI")
h, l = axes[0].get_legend_handles_labels()
fig.legend(h, l, loc="lower center", ncol=4, bbox_to_anchor=(0.5, -0.08), frameon=False)
fig.suptitle("Accuracy vs effective bits per capability (Mac Metal; filled = imatrix ladder + anchor, hollow = stock Q4_K_M)", y=1.02)
savefig(fig, "fig01_capability_vs_bpw"); plt.close(fig)

# fig02 heatmap of delta with significance
cols = LADDER
rowsl = [(m, c) for m in MODELS for c in CAPS]
M = np.array([[P[m][v][c]["delta"] for v in cols] for m, c in rowsl])
fig, ax = plt.subplots(figsize=(7.5, 9))
lim = np.nanmax(np.abs(M))
im = ax.imshow(M, cmap="PuOr", vmin=-lim, vmax=lim, aspect="auto")
for i, (m, c) in enumerate(rowsl):
    for j, v in enumerate(cols):
        s = P[m][v][c]
        star = "*" if s["sig_drop"] or s["sig_gain"] else ""
        ax.text(j, i, f"{s['delta']:+.1f}{star}", ha="center", va="center", fontsize=8,
                color="white" if abs(s["delta"]) > 0.6 * lim else "black")
ax.set_xticks(range(len(cols))); ax.set_xticklabels(["Q4_K_M\n(stock)", "Q4_K_M\nimatrix", "Q3_K_M\nimatrix", "Q2_K\nimatrix"])
ax.set_yticks(range(len(rowsl))); ax.set_yticklabels([f"{SHORT[m]} - {CAP_LABEL[c].split(' (')[0]}" for m, c in rowsl])
for k in range(1, 5):
    ax.axhline(k * 4 - 0.5, color="black", lw=1)
cb = fig.colorbar(im, ax=ax, shrink=0.6); cb.set_label("Accuracy change vs anchor (points)")
ax.set_title("Paired accuracy change vs anchor (* = Holm p < 0.05 within model)")
savefig(fig, "fig02_delta_heatmap"); plt.close(fig)

# fig03 retention lines (cross-model) per capability
fig, axes = plt.subplots(1, 4, figsize=(15, 3.6), sharey=True)
xl = ["anchor", "Q4 imatrix", "Q3 imatrix", "Q2 imatrix"]
for ax, c in zip(axes, CAPS):
    for m in MODELS:
        ys = [100] + [P[m][v][c]["acc_b"] / P[m][v][c]["acc_a"] * 100 for v in IMML]
        ax.plot(range(4), ys, marker=MODEL_MARK[m], color=MODEL_COLOR[m], label=SHORT[m])
        for j, v in enumerate(IMML, 1):
            if P[m][v][c]["sig_drop"]:
                ax.plot(j, ys[j], marker=MODEL_MARK[m], color=MODEL_COLOR[m], ms=10, mfc="none", mew=1.5)
    ax.axhline(100, color=OI["grey"], lw=0.8, ls="--")
    ax.set_xticks(range(4)); ax.set_xticklabels(xl, rotation=20)
    ax.set_title(CAP_LABEL[c]); ax.grid(alpha=0.3)
axes[0].set_ylabel("Retention (% of anchor accuracy)")
h, l = axes[0].get_legend_handles_labels()
fig.legend(h, l, loc="lower center", ncol=5, bbox_to_anchor=(0.5, -0.12), frameon=False)
fig.suptitle("Capability retention down the imatrix ladder (ringed = significant drop after Holm)", y=1.02)
savefig(fig, "fig03_retention_by_capability"); plt.close(fig)

# fig04 stock vs imatrix
fig, ax = plt.subplots(figsize=(9, 3.8))
w = 0.16
for k, m in enumerate(MODELS):
    for j, c in enumerate(CAPS):
        s = J["stock_vs_imml"][m][c]
        x = j + (k - 2) * w
        ax.bar(x, s["delta"], w, color=MODEL_COLOR[m], label=SHORT[m] if j == 0 else None,
               edgecolor="black" if s["p_holm"] < ALPHA else "none", hatch="//" if s["p_holm"] < ALPHA else None)
        ax.errorbar(x, s["delta"], yerr=[[s["delta"] - s["lo"]], [s["hi"] - s["delta"]]], color="black", lw=0.8, capsize=2)
ax.axhline(0, color="black", lw=0.8)
ax.set_xticks(range(4)); ax.set_xticklabels([CAP_LABEL[c] for c in CAPS])
ax.set_ylabel("imatrix - stock at Q4_K_M (points)")
ax.set_title("Effect of imatrix calibration at equal size (hatched = Holm p < 0.05; bootstrap 95% CI)")
ax.legend(ncol=5, fontsize=8, frameon=False, loc="upper left")
ax.grid(axis="y", alpha=0.3)
savefig(fig, "fig04_stock_vs_imatrix"); plt.close(fig)

# fig05 MGSM per language retention pooled
fig, ax = plt.subplots(figsize=(7, 3.6))
for v, col, mk in zip(IMML, [OI["sky"], OI["orange"], OI["verm"]], ["o", "s", "^"]):
    ys = [J["lang_pooled"][v][L][2] - J["lang_pooled"][v][L][1] for L in LANGS]
    ax.plot(LANGS, ys, marker=mk, color=col, label=v)
ax.axhline(0, color=OI["grey"], lw=0.8)
ax.set_ylabel("Accuracy change vs anchor (points)\npooled over 5 models")
ax.set_title("MGSM accuracy change by language")
ax.legend(frameon=False); ax.grid(alpha=0.3)
savefig(fig, "fig05_mgsm_language"); plt.close(fig)

# fig06 cap rate
fig, axes = plt.subplots(1, 2, figsize=(11, 3.6))
for m in MODELS:
    vs = [ANCHOR[m]] + IMML
    xs = [bpw(m, v) for v in vs]
    axes[0].plot(xs, [100 * J["cap"][m][v][1] / J["cap"][m][v][0] for v in vs], marker=MODEL_MARK[m], color=MODEL_COLOR[m], label=SHORT[m])
    axes[1].plot(xs, [J["cap"][m][v][4] - J["cap"][m][v][3] for v in vs], marker=MODEL_MARK[m], color=MODEL_COLOR[m])
for ax in axes:
    ax.set_xscale("log", base=2); ax.set_xticks([2, 3, 4, 8, 16]); ax.set_xticklabels(["2", "3", "4", "8", "16"])
    ax.set_xlabel("Effective bits per weight"); ax.grid(alpha=0.3)
axes[0].set_ylabel("Maths answers hitting the 512-token cap (%)")
axes[1].set_ylabel("Strict - lenient maths accuracy (points)")
axes[0].legend(frameon=False, fontsize=8)
fig.suptitle("512-token cap sensitivity (GSM8K + MGSM)")
savefig(fig, "fig06_cap_sensitivity"); plt.close(fig)

with open(os.path.join(OUT, "accuracy.md"), "w") as fh:
    fh.write("# Accuracy tables (auto-generated by scripts/analysis/master/accuracy.py)\n\n" + "".join(md))
with open(os.path.join(OUT, "accuracy.json"), "w") as fh:
    json.dump(J, fh, indent=1, default=float)
print("ok")
