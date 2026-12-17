"""Figures for the quantization study (PNG + PDF in results/figures/).

(a) fig_acc_vs_bpw: accuracy vs effective bits per weight for the Qwen3.5 2B recipes on the Mac,
    one panel per benchmark and per MGSM language, Wilson 95% CIs, items common to the runs in
    each panel.
(b) fig_flip_heatmap: correctness-flip and text-flip rates between every pair of Qwen3.5 2B
    runs (Mac recipes, Android app and Android llama-server), on each pair's common items.
(c) fig_speed_vs_kld: phone prompt and generation speed (llama-bench pp128 / tg64, OUKITEL C51)
    against mean KL divergence to F16 (Mac), for the Qwen3.5 2B files in the speed sweep.

Reads only result files (no model is loaded). Usage, from fyp-bench/:
    ~/myenv/bin/python3 scripts/analysis/make_figures.py [--out results/figures]
"""
import argparse
import csv
import glob
import math
import os
import re
import sys
from collections import defaultdict

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
sys.path.insert(0, ROOT)

import matplotlib  # noqa: E402

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

from bench import flips  # noqa: E402

# Categorical slots validated with the dataviz palette checker (light surface); every series
# also has its own marker, so identity never depends on colour alone.
C_NONE, C_EN, C_ML, C_REF = "#2a78d6", "#eb6834", "#1baf7a", "#52514e"
INK, MUTED, GRID = "#0b0b0b", "#52514e", "#e4e3df"
FAMILIES = [  # (suffix of the variant, legend label, colour, marker, x dodge in log2 units)
    ("", "no imatrix", C_NONE, "o", -0.035),
    ("-imen", "English imatrix", C_EN, "s", 0.0),
    ("-imml", "maths+multilingual imatrix", C_ML, "^", 0.035),
]
SPEED_FILE = "results/speed/20261127-231825-b.md"
LABEL_OFFSETS = {  # (panel, tag): (dx, dy, ha) in points, chosen so labels do not collide
    ("pp", "Q4_K_M-imml"): (-7, -3, "right"), ("pp", "m-q40-hot"): (-7, 3, "right"),
    ("pp", "IQ4_NL-imml"): (-7, -7, "right"), ("pp", "Q4_K_M"): (7, -4, "left"),
    ("pp", "Q4_0-imml"): (5, 4, "left"),
    ("tg", "Q4_K_M-imml"): (-7, -3, "right"), ("tg", "m-q40-hot"): (5, -12, "left"),
    ("tg", "IQ4_NL-imml"): (-7, 3, "right"), ("tg", "Q4_K_M"): (7, -4, "left"),
    ("tg", "Q4_0-imml"): (0, 7, "center"),
}

plt.rcParams.update({
    "font.size": 9, "axes.titlesize": 9.5, "axes.labelsize": 9, "axes.edgecolor": MUTED,
    "axes.labelcolor": INK, "xtick.color": MUTED, "ytick.color": MUTED, "axes.spines.top": False,
    "axes.spines.right": False, "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.6,
    "legend.frameon": False, "savefig.bbox": "tight", "pdf.fonttype": 42,
})


def save(fig, out_dir, name):
    os.makedirs(out_dir, exist_ok=True)
    for ext in ("png", "pdf"):
        fig.savefig(os.path.join(out_dir, f"{name}.{ext}"), dpi=200)
    plt.close(fig)
    print(f"wrote {out_dir}/{name}.png/.pdf")


def family_of(variant):
    if variant == "F16":
        return None
    for suffix, *_ in FAMILIES[1:]:
        if variant.endswith(suffix):
            return suffix
    return ""


def qwen2b_mac_runs():
    paths = sorted(glob.glob(os.path.join(ROOT, "results/quant/acc/mac-qwen3.5-2b-*.jsonl")))
    return flips.merge_runs(flips.load_runs(paths))


# ---------------------------------------------------------------- (a)

def fig_acc_vs_bpw(out_dir):
    runs = qwen2b_mac_runs()
    sizes = flips.load_sizes(os.path.join(ROOT, "results/quant/kld.csv"))
    (_, (group, table)), = [(k, v) for k, v in flips.accuracy_table(runs, sizes).items()]
    by_label = {r.label: r for r in group}
    def plotted(k):  # runs scored on the panel's common items
        return len(table[k][1]) - len(table[k][3])

    panels = [k for k in table if k[0] == "benchmark" and plotted(k) >= 2]
    panels += [k for k in table if k[0] == "mgsm_lang" and k[1] != "non-en" and plotted(k) >= 2]
    ncols = 4
    nrows = math.ceil(len(panels) / ncols)
    fig, axes = plt.subplots(nrows, ncols, figsize=(10.5, 2.75 * nrows), sharex=True, squeeze=False)
    for ax, key in zip(axes.flat, panels):
        n, cells, name, partial = table[key]
        # Runs below the coverage threshold are scored on other items; they are not plotted.
        cells = {lab: v for lab, v in cells.items() if lab not in partial}
        f16 = [lab for lab in cells if by_label[lab].variant == "F16"]
        f16_acc = None
        if f16:
            k, nn = cells[f16[0]]
            f16_acc = k / nn
            lo, hi = flips.wilson(k, nn)
            ax.axhspan(100 * lo, 100 * hi, color=C_REF, alpha=0.08, lw=0)
            ax.axhline(100 * f16_acc, color=C_REF, lw=1, ls="--")
            ax.errorbar([16], [100 * f16_acc], yerr=[[100 * (f16_acc - lo)], [100 * (hi - f16_acc)]],
                        fmt="D", color=C_REF, ms=5, capsize=2, lw=1, label="F16")
        for suffix, label, colour, marker, dodge in FAMILIES:
            pts = []
            for lab, (k, nn) in cells.items():
                run = by_label[lab]
                if run.variant == "F16" or family_of(run.variant) != suffix or nn == 0:
                    continue
                bpw = flips.bits_of(run, sizes)[0]
                if bpw is None:
                    continue
                lo, hi = flips.wilson(k, nn)
                pts.append((bpw * 2 ** dodge, k / nn, lo, hi))
            if not pts:
                continue
            pts.sort()
            xs = [p[0] for p in pts]
            ys = [100 * p[1] for p in pts]
            if f16_acc is not None:
                ax.plot(xs + [16], ys + [100 * f16_acc], color=colour, lw=1, alpha=0.6)
            ax.errorbar(xs, ys, yerr=[[100 * (p[1] - p[2]) for p in pts], [100 * (p[3] - p[1]) for p in pts]],
                        fmt=marker, color=colour, ms=5, capsize=2, lw=1, label=label,
                        markeredgecolor="white", markeredgewidth=0.6)
        ax.set_title(f"{name}  (n={n})", color=INK)
        ax.set_xscale("log", base=2)
        ax.set_xticks([4, 5.4, 8, 16])
        ax.set_xticklabels(["4", "5.4", "8", "16"])
        ax.set_xlim(3.5, 19)
        ax.set_ylim(0, 100)
    for ax in axes.flat[len(panels):]:
        ax.set_visible(False)
    for ax in axes[:, 0]:
        ax.set_ylabel("accuracy (%)")
    for ax in axes[-1, :]:
        ax.set_xlabel("effective bits per weight (file size)")
    handles, labels = axes.flat[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", ncol=4, bbox_to_anchor=(0.5, 1.02))
    fig.suptitle("Qwen3.5 2B on the Mac (Metal): accuracy vs effective bits per weight, Wilson 95% CI",
                 y=1.06, color=INK, fontsize=10)
    fig.text(0.5, -0.02, "Q4_K_M files are 5.39 BPW and Q2_K files 4.06 BPW (Q6_K token embedding kept); points at "
             "the same BPW are offset slightly. Dashed line and band: F16 accuracy and its CI.",
             ha="center", color=MUTED, fontsize=8)
    fig.tight_layout()
    save(fig, out_dir, "fig_acc_vs_bpw")


# ---------------------------------------------------------------- (b)

def short_label(run):
    v = run.variant
    if run.meta["platform"] == "android":
        return f"Android {'app' if run.meta['source'] == 'app' else 'llama-server'} {v}"
    return f"Mac {v}"


def maths_only(run):
    """A copy of `run` restricted to the chain-of-thought maths items (GSM8K and MGSM)."""
    rows = [r for r in run.rows.values() if r.get("benchmark") in ("gsm8k", "mgsm")]
    sub = flips.Run.from_rows(rows, run.label, run.paths)
    sub.members = run.members
    return sub


def fig_flip_heatmap(out_dir, min_common=10):
    runs = qwen2b_mac_runs()
    android = [p for p in glob.glob(os.path.join(ROOT, "results/raw/*.jsonl"))]
    android_runs = [r for r in flips.load_runs(sorted(android)) if r.model == "qwen3.5-2b"]
    order = {"F16": 0, "Q4_K_M": 1, "Q4_K_M-imen": 2, "Q4_K_M-imml": 3, "Q2_K-imen": 4, "Q2_K-imml": 5}
    runs = [maths_only(r) for r in sorted(runs, key=lambda r: order.get(r.variant, 9)) + android_runs]
    runs = [r for r in runs if r.n]  # e.g. a multiple-choice-only run has no maths items
    labels = [short_label(r) for r in runs]
    fig, axes = plt.subplots(1, 2, figsize=(12, 5.4))
    for ax, field, title in zip(axes, ["flip_rate", "text_flip_rate"],
                                ["correctness flips (% of common items)", "text flips (% of common items)"]):
        m = flips.flip_matrix(runs, min_common, field)
        k = len(runs)
        grid = np.full((k, k), np.nan)
        ns = np.zeros((k, k), dtype=int)
        for i, a in enumerate(runs):
            for j, b in enumerate(runs):
                if (a.label, b.label) in m:
                    grid[i, j], ns[i, j] = 100 * m[(a.label, b.label)][0], m[(a.label, b.label)][1]
        vmax = 40 if field == "flip_rate" else 100
        cmap = plt.get_cmap("Blues").copy()
        cmap.set_bad("#f3f2ef")
        im = ax.imshow(np.ma.masked_invalid(grid), cmap=cmap, vmin=0, vmax=vmax)
        for i in range(k):
            for j in range(k):
                if i == j:
                    ax.text(j, i, "·", ha="center", va="center", color=MUTED)
                elif not np.isnan(grid[i, j]):
                    v = grid[i, j]
                    ax.text(j, i, f"{v:.0f}\n({ns[i, j]})", ha="center", va="center", fontsize=6.5,
                            color="white" if v > 0.6 * vmax else INK)
                else:
                    ax.text(j, i, "–", ha="center", va="center", color=MUTED, fontsize=7)
        ax.set_xticks(range(k))
        ax.set_yticks(range(k))
        ax.set_xticklabels(labels, rotation=50, ha="right", fontsize=7.5)
        ax.set_yticklabels(labels, fontsize=7.5)
        ax.grid(False)
        ax.set_title(title, color=INK)
        cb = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.03)
        cb.set_label("%", color=MUTED)
        cb.outline.set_visible(False)
    fig.suptitle("Qwen3.5 2B, GSM8K + MGSM items: pairwise flip rates on common items (n in brackets; "
                 f"'–' fewer than {min_common} common items)", color=INK, fontsize=10)
    fig.tight_layout()
    save(fig, out_dir, "fig_flip_heatmap")


# ---------------------------------------------------------------- (c)

def parse_speed(path):
    """{tag: {"pp": (mean, sd), "tg": (mean, sd)}} from a llama-bench markdown sweep file."""
    with open(path, encoding="utf-8") as f:
        lines = f.read().splitlines()
    m = re.search(r"\(models (.+?), \w{3} \w{3}", lines[0])
    files = [os.path.basename(p) for p in m.group(1).split(",")]
    tags = [re.sub(r"^Qwen3\.5-2B-|\.gguf$", "", name) for name in files]
    rows = [ln for ln in lines if ln.startswith("|") and ("pp" in ln or "tg" in ln) and "t/s" not in ln]
    out = {}
    for idx, ln in enumerate(rows):
        cells = [c.strip() for c in ln.strip("|").split("|")]
        test, ts = cells[-2], cells[-1]
        mean_, sd = (float(x) for x in ts.split("±"))
        tag = tags[idx // 2]
        out.setdefault(tag, {})["pp" if test.startswith("pp") else "tg"] = (mean_, sd)
    return out


def load_kld(path):
    """{tag: (mean KLD over the eval texts, its standard error)}."""
    acc = defaultdict(list)
    with open(path, encoding="utf-8") as f:
        for row in csv.DictReader(f):
            acc[row["tag"]].append((float(row["mean_kld"]), float(row["kld_err"])))
    return {t: (float(np.mean([v for v, _ in xs])), math.sqrt(sum(e * e for _, e in xs)) / len(xs))
            for t, xs in acc.items()}


def fig_speed_vs_kld(out_dir):
    speed = parse_speed(os.path.join(ROOT, SPEED_FILE))
    kld = load_kld(os.path.join(ROOT, "results/quant/kld.csv"))
    repacked = ("Q4_K", "Q4_0", "IQ4_NL", "m-q40")  # ARM repack fast path on the T606 (QUANT_RECIPES.md)
    fig, axes = plt.subplots(1, 2, figsize=(10, 4))
    for ax, key, ylabel in zip(axes, ["pp", "tg"], ["prompt speed, pp128 (tok/s)", "generation speed, tg64 (tok/s)"]):
        for tag, d in speed.items():
            if tag not in kld:
                continue
            fast = tag.startswith(repacked)
            colour, marker = (C_NONE, "o") if fast else (C_EN, "s")
            x, xe = kld[tag]
            y, ye = d[key]
            ax.errorbar([x], [y], xerr=[[xe]], yerr=[[ye]], fmt=marker, color=colour, ms=6, capsize=2, lw=1,
                        markeredgecolor="white", markeredgewidth=0.6)
            dx, dy, ha = LABEL_OFFSETS.get((key, tag), (5, 4, "left"))
            ax.annotate(tag, (x, y), textcoords="offset points", xytext=(dx, dy), ha=ha, fontsize=7.5, color=INK)
        ax.set_xscale("log")
        ax.set_xlim(0.009, 0.5)
        ax.set_xlabel("mean KL divergence to F16 (Mac, 7 eval texts; log scale)")
        ax.set_ylabel(ylabel)
        ax.set_ylim(bottom=0)
    from matplotlib.lines import Line2D
    handles = [Line2D([], [], color=C_NONE, marker="o", ls="", label="type with ARM repack (Q4_K, Q4_0, IQ4_NL)"),
               Line2D([], [], color=C_EN, marker="s", ls="", label="no repack (Q3_K, Q2_K)")]
    fig.legend(handles=handles, loc="upper center", ncol=2, bbox_to_anchor=(0.5, 1.04))
    fig.suptitle("Qwen3.5 2B on the OUKITEL C51 (llama-bench -t 8): speed vs quality loss", y=1.1, color=INK,
                 fontsize=10)
    fig.text(0.5, -0.03, f"Speed: {SPEED_FILE} (mean ± sd of llama-bench repetitions). KLD: results/quant/kld.csv "
             "(error bar: pooled standard error). Q4_K_M is the stock file without an imatrix.",
             ha="center", color=MUTED, fontsize=7.5)
    fig.tight_layout()
    save(fig, out_dir, "fig_speed_vs_kld")


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--out", default=os.path.join(ROOT, "results/figures"))
    args = p.parse_args(argv)
    fig_acc_vs_bpw(args.out)
    fig_flip_heatmap(args.out)
    fig_speed_vs_kld(args.out)


if __name__ == "__main__":
    main()
