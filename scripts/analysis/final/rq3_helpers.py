#!/usr/bin/env python3
"""Helpers for RQ3 (scripts/analysis/final/rq3.py): app / reference runs as paired-run objects, same-file pair
statistics with text identity, the "first rung" rules (defined in W1, not pre-registered) and the noise-floor label.

Read-only over results/. Imports the W1 foundation module common.py (never edits it) and the verified W0 ledger
functions through it. Never runs a model, a llama.cpp binary, adb, xcrun or flutter.
"""
import os

import numpy as np

import common as C

BL = C.BL

# The imatrix ladder walked by the "what degrades first" rules, in order of decreasing bits.
IMATRIX_RUNGS = ["Q4_K_M-imml", "Q3_K_M-imml", "Q2_K-imml"]
ALPHA = 0.05
R2_THRESHOLD = -0.05  # secondary effect-size rule: Δ ≤ −5 points

# Device-level strata used in the cross-device tables (common.STRATA keys).
DEVICE_STRATA = (["overall", "cap:knowledge", "cap:commonsense", "cap:maths", "cap:multilingual", "bench:gsm8k"]
                 + [f"lang:{l}" for l in C.LANGS])

# Designated app-vs-llama-server parity pairs (the app run made for parity on each phone × model; 01_PROJECT_STATUS,
# listed in the handoff K10 and in build_ledger.section_c).
DESIGNATED_PARITY = {"20261026-125921", "20261128-074738", "20261130-124756", "20261201-111732", "20261201-204448",
                     "20261202-200137", "20261202-200827", "20261202-202217", "20261202-204003", "20261202-210050"}


class PairedRun:
    """Minimal run object accepted by common.compare / common.common_ids / common.vector (needs .rows, .files,
    .variant). rows = item_id -> first complete row (build_ledger.by_item, as bench.flips / bench.parity)."""

    def __init__(self, rows, files, label, platform, backend, model, variant, sha, kind):
        self.rows, self.files, self.label = rows, list(files), label
        self.platform, self.backend, self.model, self.variant, self.sha, self.kind = (
            platform, backend, model, variant, sha, kind)

    def source(self):
        return ", ".join(f"`{f}`" for f in self.files)

    def ids(self, subset=None, stratum=None):
        """Sorted item ids of this run within a subset and stratum (same contract as common.Run.ids)."""
        return C.common_ids(self, subset=subset, stratum=stratum)

    n = property(lambda self: len(self.rows))


def backend_of_app(platform):
    return "Metal (A18 Pro)" if platform == "ios" else "CPU (T606)"


def app_run(a):
    """PairedRun from a common.discover_apps() entry (app run in results/raw + results/app_inbox)."""
    dev = "iPhone" if a["platform"] == "ios" else "Android"
    return PairedRun(a["items"], [C.rel(a["raw_path"])], f"{dev} app {a['rid'][:15]}", a["platform"],
                     backend_of_app(a["platform"]), a["model"], a["variant"], a["sha"], "app")


def ref_run(path):
    """PairedRun from a llama-server reference results/raw/ref-*.jsonl."""
    ap = os.path.join(C.ROOT, path) if not os.path.isabs(path) else path
    rows = BL.by_item(BL.read_jsonl(ap)[0])
    f = next(iter(rows.values()))
    plat = f.get("platform")
    return PairedRun(rows, [C.rel(ap)], f"llama-server ref {os.path.basename(ap)}", plat, backend_of_app(plat),
                     f.get("model"), f.get("variant"), f.get("quant_file_sha256") or "", "ref")


def acc_run(run):
    """PairedRun view of a common.Run (Mac or Android accuracy run in results/quant/acc)."""
    return PairedRun(run.rows, run.files, run.label, run.platform, run.backend, run.model, run.variant, run.sha, "acc")


def same_file_pair(a, b, ids=None, subset=None, stratum=None, rule="lenient"):
    """Paired statistics for two runs of the same GGUF on their common items: n, k_a, k_b, a_only (b), b_only (c),
    exact McNemar p, flips with Wilson CI, identical output_text count, identical (prompt, output) token counts."""
    if ids is None:
        ids = C.common_ids(a, b, subset=subset, stratum=stratum)
    ya, yb = C.vector(a, ids, rule), C.vector(b, ids, rule)
    n = len(ids)
    bo = int(((ya == 1) & (yb == 0)).sum())
    co = int(((ya == 0) & (yb == 1)).sum())
    same_text = sum(a.rows[i]["output_text"] == b.rows[i]["output_text"] for i in ids)
    same_tok = sum((a.rows[i].get("prompt_tokens"), a.rows[i].get("output_tokens"))
                   == (b.rows[i].get("prompt_tokens"), b.rows[i].get("output_tokens")) for i in ids)
    prompt_mm = sum(1 for i in ids if a.rows[i].get("prompt_tokens") is not None
                    and b.rows[i].get("prompt_tokens") is not None
                    and a.rows[i]["prompt_tokens"] != b.rows[i]["prompt_tokens"])
    fl = bo + co
    return dict(n=n, k_a=int(ya.sum()), k_b=int(yb.sum()), a_only=bo, b_only=co, p=C.mcnemar(bo, co), flips=fl,
                flip_rate=(fl / n if n else float("nan")), flip_ci=C.wilson(fl, n), same_text=same_text,
                same_tokens=same_tok, prompt_mismatch=prompt_mm, ids=ids)


def first_rung(recs_by_variant, rule_fn):
    """First rung of IMATRIX_RUNGS whose record satisfies rule_fn(rec); None if no rung does."""
    for v in IMATRIX_RUNGS:
        rec = recs_by_variant.get(v)
        if rec is not None and rec["n"] and rule_fn(rec):
            return v
    return None


def r1_holm_loss(rec):
    """Primary rule R1: Holm-adjusted p < 0.05 and the change is a loss (b > c, i.e. Δ < 0)."""
    return rec["p_holm"] < ALPHA and rec["b"] > rec["c"]


def r1_raw_loss(rec):
    """Exploratory per-benchmark / per-language version of R1: uncorrected p < 0.05 and Δ < 0."""
    return rec["p"] < ALPHA and rec["b"] > rec["c"]


def r2_effect(rec):
    """Secondary rule R2: point estimate Δ ≤ −5 points (no test)."""
    return rec["delta"] <= R2_THRESHOLD + 1e-12


def r0_planning(rec):
    """Planning rule R0 (FYP Guide/04_EXPERIMENT_GUIDE.md §8, file last modified 2026-10-06, before any ladder
    accuracy data): the drop vs the reference exceeds a materiality threshold (the plan's example, 5 points) with the
    CI excluding zero. Operationalised (W3a, examiner action M6) as R2 plus a Newcombe 95 % CI upper bound < 0; no
    multiplicity correction (the plan's Holm sentence is a separate bullet, so this is one reading of the rule)."""
    return rec["delta"] <= R2_THRESHOLD + 1e-12 and rec["delta_ci_newcombe"][1] < 0


# 4-bit rung of the R0 reading in which stock Q4_K_M counts as a 4-bit rung beside Q4_K_M-imml (W3a, M6)
STOCK_LADDER = [("4-bit", ["Q4_K_M", "Q4_K_M-imml"]), ("Q3_K_M-imml", ["Q3_K_M-imml"]), ("Q2_K-imml", ["Q2_K-imml"])]


def first_rung_with_stock(recs_by_variant, rule_fn):
    """First rung of STOCK_LADDER at which any of its files satisfies rule_fn. Returns (rung, files that satisfy it)
    or (None, []). At the 4-bit rung the files are stock Q4_K_M and/or Q4_K_M-imml."""
    for rung, files in STOCK_LADDER:
        hit = [v for v in files if recs_by_variant.get(v) is not None and recs_by_variant[v]["n"]
               and rule_fn(recs_by_variant[v])]
        if hit:
            return rung, hit
    return None, []


def floor_label(q_flips, q_n, f_flips, f_n):
    """Conservative CI rule (the fallback rule of bench.flips.floor_summary): 'above floor' when the Wilson
    95 % CI of the quantization flip rate lies entirely above the floor's Wilson CI, 'below floor' when entirely
    below, otherwise 'within floor'."""
    ql, qh = C.wilson(q_flips, q_n)
    fl, fh = C.wilson(f_flips, f_n)
    if not q_n or not f_n:
        return "n/a"
    if ql > fh:
        return "above floor"
    if qh < fl:
        return "below floor"
    return "within floor"


def min_discordant_for_significance(alpha=ALPHA):
    """Smallest b + c for which an all-one-direction split (b + c, 0) reaches exact two-sided McNemar p < alpha."""
    m = 1
    while C.mcnemar(m, 0) >= alpha:
        m += 1
    return m


def pct1(x):
    return "–" if x is None or (isinstance(x, float) and np.isnan(x)) else f"{100 * x:.1f}"
