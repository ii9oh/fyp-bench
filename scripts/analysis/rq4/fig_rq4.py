#!/usr/bin/env python3
"""RQ4 figures from the tables written by analyse.py (results/analysis/rq4/out/). Run from fyp-bench/:
    ~/myenv/bin/python3 scripts/analysis/rq4/fig_rq4.py
Writes results/figures/final/fig_rq4_*.png (220 dpi) and .pdf through the W1 write guard (common.save_fig).
Style = W1: Okabe–Ito colour and line style fixed per model (common.MODEL_COLOR / MODEL_LINESTYLE); the automatic
score and the judge are told apart by marker fill and line style, never by colour alone; every figure has a legend
and its numbers are in the CSV tables named in RQ4_ANALYSIS.md.
"""
import csv
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, "..", "..", ".."))
sys.path.insert(0, os.path.join(ROOT, "scripts", "analysis", "final"))
import common as C  # noqa: E402

OUT = os.path.join(ROOT, "results", "analysis", "rq4", "out")
VERSIONS = ["ANCHOR", "Q4_K_M", "Q4_K_M-imml", "Q2_K-imml"]
VLABEL = {"ANCHOR": "anchor", "Q4_K_M": "Q4_K_M\n(stock)", "Q4_K_M-imml": "Q4_K_M\n-imml", "Q2_K-imml": "Q2_K\n-imml"}
POOLED = "POOLED (mean of 5 models)"
INK, MUTED = C.NEUTRAL["ink"], C.NEUTRAL["muted"]


def rd(name):
    with open(os.path.join(OUT, name), encoding="utf-8") as f:
        return list(csv.DictReader(f))


def fl(x):
    return float(x) if x not in ("", None) else float("nan")


def sf(x):
    """Signed one-decimal text without a negative zero."""
    x = round(x, 1)
    return "0.0" if x == 0 else f"{x:+.1f}"


def main():
    plt = C.apply_style()
    from matplotlib.lines import Line2D
    from matplotlib.patches import Patch
    pv = rd("per_version_auto_vs_judge.csv")

    # ---------------------------------------------------------------- 1. auto vs judge-accepted accuracy per version
    fig, axes = plt.subplots(1, 5, figsize=(11.5, 3.1), sharey=True)
    for ax, m in zip(axes, C.MODELS):
        col = C.MODEL_COLOR[m]
        rows = {r["vkey"]: r for r in pv if r["model"] == m}
        xs = [i for i, v in enumerate(VERSIONS) if v in rows]
        for key, lo, hi, ls, mfc, dx in (("auto_lenient", "auto_lenient_lo", "auto_lenient_hi", "-", col, -0.09),
                                         ("judge_acceptable", "judge_acceptable_lo", "judge_acceptable_hi", "--",
                                          "white", 0.09)):
            ys = [100 * fl(rows[VERSIONS[i]][key]) for i in xs]
            los = [100 * fl(rows[VERSIONS[i]][lo]) for i in xs]
            his = [100 * fl(rows[VERSIONS[i]][hi]) for i in xs]
            xx = [x + dx for x in xs]
            ax.plot(xx, ys, color=col, ls=ls, lw=1.6, zorder=2)
            ax.errorbar(xx, ys, yerr=[[y - l for y, l in zip(ys, los)], [h - y for y, h in zip(ys, his)]], fmt="none",
                        ecolor=col, elinewidth=1, capsize=2, zorder=2)
            ax.plot(xx, ys, ls="none", marker="o", ms=6, mfc=mfc, mec=col, mew=1.4, zorder=3)
        ax.set_xticks(range(4))
        ax.set_xticklabels([VLABEL[v] if v != "ANCHOR" else "anchor" for v in VERSIONS], fontsize=7)
        ax.set_title(f"{C.MODEL_LABEL[m]}\n(anchor {C.variant_label(C.ANCHOR[m])})", color=INK, fontsize=9)
        ax.set_xlim(-0.4, 3.4)
        ax.set_ylim(-3, 103)
    axes[0].set_ylabel("weighted accuracy, maths sample (%)")
    handles = [Line2D([], [], color=INK, ls="-", marker="o", mfc=INK, label="automatic score (lenient)"),
               Line2D([], [], color=INK, ls="--", marker="o", mfc="white", label="judge-accepted (correctness 2, fluency ≥ 1)")]
    fig.legend(handles=handles, loc="lower center", ncol=2, bbox_to_anchor=(0.5, -0.08))
    fig.suptitle("RQ4: automatic accuracy vs judge-accepted accuracy on the same outputs (judge 1; 95 % cell-bootstrap CIs)",
                 fontsize=9.5, color=INK, y=1.1)
    C.save_fig(fig, "fig_rq4_auto_vs_judge")
    plt.close(fig)

    # ---------------------------------------------------------------- 2. gap per version (H1, descriptive)
    fig, ax = plt.subplots(figsize=(6.2, 3.6))
    for m in C.MODELS:
        rows = {r["vkey"]: r for r in pv if r["model"] == m}
        xs = [i for i, v in enumerate(VERSIONS) if v in rows]
        ys = [100 * fl(rows[VERSIONS[i]]["gap_lenient"]) for i in xs]
        ax.plot(xs, ys, color=C.MODEL_COLOR[m], ls=C.MODEL_LINESTYLE[m], lw=1.4, marker="o", ms=4, alpha=0.9,
                label=C.MODEL_LABEL[m])
    rows = {r["vkey"]: r for r in pv if r["model"] == POOLED}
    ys = [100 * fl(rows[v]["gap_lenient"]) for v in VERSIONS]
    lo = [100 * fl(rows[v]["gap_lo"]) for v in VERSIONS]
    hi = [100 * fl(rows[v]["gap_hi"]) for v in VERSIONS]
    ax.errorbar(range(4), ys, yerr=[[y - l for y, l in zip(ys, lo)], [h - y for y, h in zip(ys, hi)]], color=INK, lw=2.2,
                marker="s", ms=6, capsize=3, label="pooled (mean of 5), 95 % CI", zorder=4)
    for x, y in zip(range(4), ys):
        ax.annotate(f"{y:+.1f}", (x, y), textcoords="offset points", xytext=(10, -14), fontsize=7.5, color=INK,
                    bbox=dict(boxstyle="round,pad=0.15", fc="white", ec="none", alpha=0.9), zorder=5)
    ax.axhline(0, color=MUTED, lw=0.8)
    ax.set_xticks(range(4))
    ax.set_xticklabels(["anchor", "Q4_K_M (stock)", "Q4_K_M-imml", "Q2_K-imml"])
    ax.set_ylabel("gap = automatic − judge-accepted (points)")
    ax.set_title("RQ4: how far the automatic score overstates judged quality, by version", color=INK)
    ax.legend(loc="upper left", fontsize=7.5)
    C.save_fig(fig, "fig_rq4_gap_by_version")
    plt.close(fig)

    # ---------------------------------------------------------------- 3. Δ anchor → variant, automatic vs judge (H2)
    h2 = rd("H2_delta_auto_vs_judge.csv")
    variants = ["Q4_K_M", "Q4_K_M-imml", "Q2_K-imml"]
    order = C.MODELS + [POOLED]
    fig, axes = plt.subplots(1, 3, figsize=(11, 3.4), sharey=True, sharex=True)
    for ax, v in zip(axes, variants):
        for i, m in enumerate(order):
            r = next(x for x in h2 if x["model"] == m and x["variant"] == v)
            col = INK if m == POOLED else C.MODEL_COLOR[m]
            y = len(order) - 1 - i
            for key, dy, mfc in (("delta_auto", 0.14, col), ("delta_judge", -0.14, "white")):
                e, lo, hi = 100 * fl(r[key]), 100 * fl(r[key + "_lo"]), 100 * fl(r[key + "_hi"])
                ax.plot([lo, hi], [y + dy, y + dy], color=col, lw=1.2)
                ax.plot([e], [y + dy], marker="s" if m == POOLED else "o", ms=6, mfc=mfc, mec=col, mew=1.4, ls="none")
            D, Dlo, Dhi = 100 * fl(r["D"]), 100 * fl(r["D_lo"]), 100 * fl(r["D_hi"])
            ax.annotate(f"D {sf(D)} [{sf(Dlo)}, {sf(Dhi)}]", (1.0, y), xycoords=("axes fraction", "data"),
                        xytext=(4, -3), textcoords="offset points", fontsize=6.5, color=INK,
                        fontweight="bold" if (m == POOLED and v == "Q2_K-imml") else "normal")
        ax.axvline(0, color=MUTED, lw=0.8)
        ax.set_title(f"anchor → {v}" + (" (H2 primary)" if v == "Q2_K-imml" else ""), color=INK)
        ax.set_xlabel("Δ accuracy vs anchor (points)")
    axes[0].set_yticks(range(len(order)))
    axes[0].set_yticklabels([("Pooled (mean of 5)" if m == POOLED else C.MODEL_LABEL[m]) for m in reversed(order)])
    handles = [Line2D([], [], color=INK, marker="o", mfc=INK, ls="none", label="Δ automatic (lenient)"),
               Line2D([], [], color=INK, marker="o", mfc="white", ls="none", label="Δ judge-accepted"),
               Line2D([], [], color=INK, lw=1.2, label="95 % cell-bootstrap CI")]
    fig.legend(handles=handles, loc="lower center", ncol=3, bbox_to_anchor=(0.5, -0.1))
    fig.suptitle("RQ4 H2: change from the anchor measured by the automatic score and by the judge "
                 "(D = Δ judge − Δ automatic, right of each panel)", fontsize=9.5, color=INK, y=1.03)
    fig.subplots_adjust(wspace=0.55)
    C.save_fig(fig, "fig_rq4_delta_auto_vs_judge")
    plt.close(fig)

    # ---------------------------------------------------------------- 4. disagreement causes per version
    recs = rd("miss_exaggerate_outputs.csv")
    causes = [("misses", "truncation_last_number_fallback", "miss: capped, no marker (last-number fallback)"),
              ("misses", "wrong_language", "miss: wrong language"),
              ("misses", "format_last_number_fallback", "miss: not capped, no marker (fallback)"),
              ("misses", "flawed_reasoning", "miss: flawed reasoning"),
              ("misses", "unreadable_or_degenerate", "miss: unreadable / degenerate"),
              ("misses", "other", "miss: other"),
              ("exaggerates", "correct_answer_not_parsed_capped", "exaggerates: correct, not parsed (capped)"),
              ("exaggerates", "correct_answer_not_parsed_not_capped", "exaggerates: correct, not parsed (not capped)"),
              ("exaggerates", "cut_off_on_track", "exaggerates: cut off while on track (c = 1)"),
              ("exaggerates", "right_number_flawed_reasoning_unparsed", "exaggerates: right number, flawed reasoning"),
              ("exaggerates", "partly_right_wrong_number", "exaggerates: partly right, wrong number (c = 1)")]
    fig, axes = plt.subplots(1, 4, figsize=(11.5, 3.8), sharey=True, sharex=True)
    for ax, v in zip(axes, VERSIONS):
        for i, (kind, cause, lab) in enumerate(causes):
            sel = [r for r in recs if r["vkey"] == v and r["cause"] == cause and r["kind"].startswith(kind)]
            n_def = sum(r["defective_reference_item"] == "1" for r in sel)
            n_ok = len(sel) - n_def
            y = len(causes) - 1 - i
            col = "#52514e" if kind == "misses" else "#a8a7a2"
            if not sel:
                continue
            ax.barh(y, n_ok, color=col, height=0.7, edgecolor="white", linewidth=1)
            ax.barh(y, n_def, left=n_ok, color="white", height=0.7, edgecolor=col, hatch="////", linewidth=1)
            if sel:
                ax.annotate(str(len(sel)), (len(sel), y), xytext=(3, -3), textcoords="offset points", fontsize=7,
                            color=INK)
        ax.set_title("anchor" if v == "ANCHOR" else v, color=INK)
        ax.set_xlabel("outputs (count, 5 models)")
        ax.grid(axis="y", visible=False)
    axes[0].set_yticks(range(len(causes)))
    axes[0].set_yticklabels([c[2] for c in reversed(causes)], fontsize=7)
    handles = [Patch(facecolor="#52514e", label="metric misses damage (auto-correct, judge not acceptable)"),
               Patch(facecolor="#a8a7a2", label="metric exaggerates damage (auto-wrong, judge correctness ≥ 1)"),
               Patch(facecolor="white", edgecolor=MUTED, hatch="////",
                     label="of which: item with a defective reference answer (exploratory flag)")]
    fig.legend(handles=handles, loc="lower center", ncol=2, bbox_to_anchor=(0.55, -0.13), fontsize=7.5)
    fig.suptitle("RQ4: why the automatic score and judge 1 disagree (pre-registered cause rules, §7.8)",
                 fontsize=9.5, color=INK, y=1.02)
    C.save_fig(fig, "fig_rq4_disagreement_causes")
    plt.close(fig)
    print("figures written to", os.path.relpath(C.FIG_DIR, ROOT))


if __name__ == "__main__":
    main()
