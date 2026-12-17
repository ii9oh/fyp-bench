"""Shared loading + statistics for the 2026-12-08 master analysis (read-only).

Run from fyp-bench/:  ~/myenv/bin/python3 -m scripts.analysis.master.<module>
Every input is read-only; outputs go to results/analysis/master_2026-12-08/ and
results/figures/final/.
"""
import glob
import json
import math
import os
import re
from collections import OrderedDict

import numpy as np

from bench.flips import holm, is_complete, mcnemar_exact  # same tests as the toolkit

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", ".."))
ACC = os.path.join(ROOT, "results", "quant", "acc")
RAW = os.path.join(ROOT, "results", "raw")
INBOX = os.path.join(ROOT, "results", "app_inbox")
OUT = os.path.join(ROOT, "results", "analysis", "master_2026-12-08")
FIG = os.path.join(ROOT, "results", "figures", "final")
os.makedirs(OUT, exist_ok=True)
os.makedirs(FIG, exist_ok=True)

MODELS = ["llama-3.2-1b-instruct", "qwen3.5-2b", "gemma-4-e2b-it", "phi-4-mini-instruct", "qwen3.5-4b"]
SHORT = {"llama-3.2-1b-instruct": "Llama 3.2 1B", "qwen3.5-2b": "Qwen3.5 2B",
         "gemma-4-e2b-it": "Gemma 4 E2B", "phi-4-mini-instruct": "Phi-4-mini",
         "qwen3.5-4b": "Qwen3.5 4B"}
ANCHOR = {"llama-3.2-1b-instruct": "F16", "qwen3.5-2b": "F16", "phi-4-mini-instruct": "Q8_0",
          "gemma-4-e2b-it": "Q8_0-cpu", "qwen3.5-4b": "Q8_0-cpu"}
LADDER = ["Q4_K_M", "Q4_K_M-imml", "Q3_K_M-imml", "Q2_K-imml"]
IMML = ["Q4_K_M-imml", "Q3_K_M-imml", "Q2_K-imml"]
QWEN2B_EXTRA = ["Q4_0-imml", "IQ4_NL-imml", "Q4_K_M-imen", "Q2_K-imen", "Q4_K_M-imkn", "Q2_K-imkn"]

CAPS = ["knowledge", "commonsense", "math", "multilingual"]
CAP_LABEL = {"knowledge": "Knowledge (MMLU)", "commonsense": "Commonsense (ARC+HellaSwag)",
             "math": "Maths (GSM8K)", "multilingual": "Multilingual maths (MGSM)"}
BENCH_CAP = {"mmlu": "knowledge", "arc_challenge": "commonsense", "hellaswag": "commonsense",
             "gsm8k": "math", "mgsm": "multilingual"}
MC_BENCH = {"mmlu", "arc_challenge", "hellaswag"}
LANGS = ["en", "zh", "ja", "th", "bn", "sw"]

# Okabe-Ito colour-blind-safe palette
OI = {"orange": "#E69F00", "sky": "#56B4E9", "green": "#009E73", "yellow": "#F0E442",
      "blue": "#0072B2", "verm": "#D55E00", "purple": "#CC79A7", "black": "#000000", "grey": "#999999"}
CAP_COLOR = {"knowledge": OI["blue"], "commonsense": OI["green"], "math": OI["verm"],
             "multilingual": OI["purple"]}
CAP_MARK = {"knowledge": "o", "commonsense": "s", "math": "^", "multilingual": "D"}
MODEL_COLOR = {m: c for m, c in zip(MODELS, [OI["orange"], OI["sky"], OI["green"], OI["blue"], OI["verm"]])}
MODEL_MARK = {m: k for m, k in zip(MODELS, ["o", "s", "^", "D", "v"])}

# --- model sizes: bytes. F16 on disk (models/gguf, ls -l); Q8_0 of Gemma/Qwen4B on disk
# (models/ladder); everything else = llama-bench "size" column (results/speed/*.md).
GiB, MiB = 1024 ** 3, 1024 ** 2
F16_BYTES = {"llama-3.2-1b-instruct": 2479595808, "qwen3.5-2b": 3897387968,
             "phi-4-mini-instruct": 7680694592, "gemma-4-e2b-it": 9311299520, "qwen3.5-4b": 8665620320}
SIZE = {
    "llama-3.2-1b-instruct": {"Q8_0": 1.22 * GiB, "Q4_K_M": 762.81 * MiB, "Q4_K_M-imml": 762.81 * MiB,
                              "Q3_K_M-imml": 651.37 * MiB, "Q2_K-imml": 546.50 * MiB},
    "qwen3.5-2b": {"Q8_0": 1.92 * GiB, "Q4_K_M": 1.21 * GiB, "Q4_K_M-imml": 1.21 * GiB,
                   "Q3_K_M-imml": 1.04 * GiB, "Q2_K-imml": 934.15 * MiB, "IQ4_NL-imml": 1.17 * GiB,
                   "Q4_0-imml": 1.14 * GiB, "Q4_K_M-imen": 1.21 * GiB, "Q2_K-imen": 934.15 * MiB,
                   "Q4_K_M-imkn": 1.21 * GiB, "Q2_K-imkn": 934.15 * MiB},
    "phi-4-mini-instruct": {"Q8_0": 3.80 * GiB, "Q4_K_M": 2.31 * GiB, "Q4_K_M-imml": 2.31 * GiB,
                            "Q3_K_M-imml": 1.97 * GiB, "Q2_K-imml": 1.61 * GiB},
    "gemma-4-e2b-it": {"Q8_0": 4967491520, "Q8_0-cpu": 4967491520, "Q4_K_M": 3.18 * GiB,
                       "Q4_K_M-imml": 3.18 * GiB, "Q3_K_M-imml": 2.97 * GiB, "Q2_K-imml": 2.77 * GiB},
    "qwen3.5-4b": {"Q8_0": 4610580320, "Q8_0-cpu": 4610580320, "Q4_K_M": 2.58 * GiB,
                   "Q4_K_M-imml": 2.58 * GiB, "Q3_K_M-imml": 2.15 * GiB, "Q2_K-imml": 1.81 * GiB},
}


def bpw(model, variant):
    """Effective bits per weight = 16 * size / F16 size (params ~= F16 bytes / 2)."""
    v = variant.replace("-cpu", "")
    if v.startswith("F16"):
        return 16.0
    s = SIZE[model].get(v)
    return 16.0 * s / F16_BYTES[model] if s else float("nan")


def size_gib(model, variant):
    v = variant.replace("-cpu", "")
    if v.startswith("F16"):
        return F16_BYTES[model] / GiB
    s = SIZE[model].get(v)
    return s / GiB if s else float("nan")


# ---------------------------------------------------------------- loading
def read_rows(path):
    """Complete rows keyed by item_id, first occurrence wins (as bench.flips.Run)."""
    rows = OrderedDict()
    with open(path) as fh:
        for line in fh:
            line = line.strip()
            if not line:
                continue
            try:
                r = json.loads(line)
            except json.JSONDecodeError:
                continue
            if is_complete(r) and r["item_id"] not in rows:
                rows[r["item_id"]] = r
    return rows


def mac_runs():
    """{(model, tag): {item_id: row}} merging -mc / maths / -math30 files of one Mac run."""
    out = {}
    for p in sorted(glob.glob(os.path.join(ACC, "mac-*.jsonl"))):
        if os.path.getsize(p) == 0:
            continue
        stem = os.path.basename(p)[4:-6]
        model = next(m for m in MODELS if stem.startswith(m + "-"))
        rest = stem[len(model) + 1:]
        rest = re.sub(r"-(mc|math30)$", "", rest)
        out.setdefault((model, rest), OrderedDict()).update(read_rows(p))
    return out


def wilson(k, n, z=1.959964):
    if n == 0:
        return (float("nan"), float("nan"))
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return (c - h, c + h)


def acc_ci(rows):
    n = len(rows)
    k = sum(r["correct"] for r in rows)
    lo, hi = wilson(k, n)
    return (100 * k / n if n else float("nan"), 100 * lo, 100 * hi, n, k)


def paired(ra, rb, ids, boot=2000, seed=7, score=None):
    """A = reference, B = variant on common ids. Returns dict."""
    sc = score or (lambda r: r["correct"])
    a = np.array([sc(ra[i]) for i in ids], dtype=int)
    b = np.array([sc(rb[i]) for i in ids], dtype=int)
    n = len(ids)
    a_only = int(((a == 1) & (b == 0)).sum())
    b_only = int(((a == 0) & (b == 1)).sum())
    d = b - a
    rng = np.random.default_rng(seed)
    if n:
        idx = rng.integers(0, n, size=(boot, n))
        bs = d[idx].mean(axis=1) * 100
        lo, hi = np.quantile(bs, [0.025, 0.975])
    else:
        lo = hi = float("nan")
    tdiff = sum(ra[i]["output_text"] != rb[i]["output_text"] for i in ids)
    return {"n": n, "acc_a": 100 * a.mean() if n else float("nan"),
            "acc_b": 100 * b.mean() if n else float("nan"),
            "delta": 100 * d.mean() if n else float("nan"), "lo": lo, "hi": hi,
            "a_only": a_only, "b_only": b_only, "p": mcnemar_exact(a_only, b_only),
            "flip": 100 * (a_only + b_only) / n if n else float("nan"),
            "text_diff": 100 * tdiff / n if n else float("nan")}


def cap_of(row):
    return BENCH_CAP[row["benchmark"]]


def ids_where(rows, pred):
    return [i for i, r in rows.items() if pred(r)]


def strict(r):
    """capped = wrong (finish_reason == 'length')."""
    return 0 if r.get("finish_reason") == "length" else r["correct"]


def fmt_p(p):
    if p != p:
        return "–"
    if p < 1e-4:
        return f"{p:.0e}"
    return f"{p:.3f}" if p < 0.1 else f"{p:.2f}"


def md_table(header, rows):
    s = "| " + " | ".join(header) + " |\n|" + "|".join("---" for _ in header) + "|\n"
    for r in rows:
        s += "| " + " | ".join(str(x) for x in r) + " |\n"
    return s


def savefig(fig, name):
    for ext in ("png", "pdf"):
        fig.savefig(os.path.join(FIG, f"{name}.{ext}"), dpi=200, bbox_inches="tight")


__all__ = [n for n in dir() if not n.startswith("_")] + ["holm", "mcnemar_exact"]
