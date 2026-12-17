#!/usr/bin/env python3
"""Shared module for the W1 master analysis (scripts/analysis/final/*).

Read-only over fyp-bench/results/, fyp-bench/models/ (file sizes and GGUF headers only, never tensor data),
fyp-bench/requests/ and fyp-bench/data/items/. It never runs a model, llama.cpp binary, adb, xcrun or flutter.
Writers in this module refuse any path outside the two W1 output directories (OUT_DIR, FIG_DIR).

Run every script from fyp-bench/ with ~/myenv/bin/python3.

What it provides (see the API list in the README block at the bottom of this docstring):
- discovery of accuracy runs (results/quant/acc/*.jsonl, via the verified W0 ledger functions in
  scripts/analysis/build_ledger.py) and app runs (results/raw + results/app_inbox, same source);
- the version ladder per model, anchors, and measured bits per weight (BPW) with the source of every number;
- item metadata, capability mapping, the 810 common subset and common-item helpers;
- the three scoring rules (lenient = stored `correct`, strict, capped = wrong) and a re-scoring check;
- statistics: Wilson CI, exact McNemar, Holm, Newcombe paired CI and a paired bootstrap CI for Δ,
  Cohen's κ, flip rate;
- plotting style: Okabe–Ito colours fixed per model, a marker fixed per variant, save_fig().

Definitions used everywhere (state them in every section):
- Accuracy is k/n in % with a Wilson 95 % interval (z = 1.959964).
- Paired tests use only the items both runs completed (intersection of item_ids). b = anchor-only-right,
  c = variant-only-right, p = exact two-sided McNemar (binomial test of b in b + c at 0.5,
  bench.flips.mcnemar_exact). Δ = variant − anchor, in points.
- Holm (bench.flips.holm) is applied within one model; the default family is HOLM_FAMILY_TEXT.
- Capped = finish_reason == "length" (max_tokens 512 for maths, 8 for MC).
"""
import collections
import csv
import functools
import glob
import json
import math
import os
import re
import struct
import sys
from statistics import NormalDist

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, "..", "..", ".."))  # fyp-bench/
GUIDE = os.path.abspath(os.path.join(ROOT, "..", "FYP Guide"))
RESULTS = os.path.join(ROOT, "results")
ACC_DIR = os.path.join(RESULTS, "quant", "acc")
MODELS_DIR = os.path.join(ROOT, "models")
OUT_DIR = os.path.join(RESULTS, "analysis", "master_final")
FIG_DIR = os.path.join(RESULTS, "figures", "final")
MASTER_MD = os.path.join(RESULTS, "analysis", "MASTER_ANALYSIS.md")
for _p in (ROOT, os.path.join(ROOT, "scripts", "analysis")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import build_ledger as BL  # noqa: E402  the verified W0 ledger generator (read-only use of its functions)
from bench import score as bench_score  # noqa: E402  frozen scorer
from bench.flips import mcnemar_exact as _mcnemar_exact, holm as _holm  # noqa: E402  frozen stats

Z95 = NormalDist().inv_cdf(0.975)  # 1.959963985
SEED = 20261202  # = bench.flips.DEFAULT_SEED, used for every bootstrap
BOOT = 10000


def rel(path):
    """Path relative to fyp-bench/ (the form used in source footnotes)."""
    return os.path.relpath(path, ROOT)


# ============================================================ models, variants, anchors

MODELS = list(BL.MODEL_ORDER)  # llama-3.2-1b-instruct, qwen3.5-2b, gemma-4-e2b-it, phi-4-mini-instruct, qwen3.5-4b
MODEL_LABEL = {"llama-3.2-1b-instruct": "Llama 3.2 1B", "qwen3.5-2b": "Qwen3.5 2B", "gemma-4-e2b-it": "Gemma 4 E2B",
               "phi-4-mini-instruct": "Phi-4-mini", "qwen3.5-4b": "Qwen3.5 4B"}
MODEL_FILE = dict(BL.MODEL_FILE)  # model id -> GGUF base name
ANCHOR = {"llama-3.2-1b-instruct": "F16", "qwen3.5-2b": "F16", "gemma-4-e2b-it": "Q8_0-cpu",
          "phi-4-mini-instruct": "Q8_0", "qwen3.5-4b": "Q8_0-cpu"}
ANCHOR_NOTE = {
    "llama-3.2-1b-instruct": "F16, Mac Metal",
    "qwen3.5-2b": "F16, Mac Metal",
    "gemma-4-e2b-it": "Q8_0 on the Mac CPU (Metal ran out of memory); all other Gemma versions ran on Metal",
    "phi-4-mini-instruct": "Q8_0, Mac Metal",
    "qwen3.5-4b": ("Q8_0 on the Mac CPU (Metal ran out of memory); maths only 116/210 items "
                   "(GSM8K 30, MGSM en 30, zh 30, ja 26; no th, bn, sw), MC 600/600"),
}
CORE_STEPS = ["Q4_K_M", "Q4_K_M-imml", "Q3_K_M-imml", "Q2_K-imml"]
QWEN2B_EXTRAS = ["Q4_0-imml", "IQ4_NL-imml", "Q4_K_M-imen", "Q2_K-imen", "Q4_K_M-imkn", "Q4_K_M-imml-cpu", "F16-rep"]
# Runs that exist but must not be reported as results (handoff §6 "Optional runs are incomplete").
NOT_REPORTABLE = {("mac", "qwen3.5-2b", "Q2_K-imkn"): "optional run stopped at 54/450 maths items",
                  ("android", "qwen3.5-2b", "Q2_K-imml"): "optional cross-device run stopped at 9/210 maths items"}
VARIANT_LABEL = {"F16": "F16", "F16-rep": "F16 (repeat)", "Q8_0": "Q8_0", "Q8_0-cpu": "Q8_0 (Mac CPU)",
                 "Q4_K_M": "Q4_K_M (stock)", "Q4_K_M-imml": "Q4_K_M-imml", "Q3_K_M-imml": "Q3_K_M-imml",
                 "Q2_K-imml": "Q2_K-imml", "Q4_0-imml": "Q4_0-imml", "IQ4_NL-imml": "IQ4_NL-imml",
                 "Q4_K_M-imen": "Q4_K_M-imen", "Q2_K-imen": "Q2_K-imen", "Q4_K_M-imkn": "Q4_K_M-imkn",
                 "Q2_K-imkn": "Q2_K-imkn", "Q4_K_M-imml-cpu": "Q4_K_M-imml (Mac CPU)"}


def ladder(model, extras=False):
    """Fixed version order for a model: anchor, Q4_K_M, Q4_K_M-imml, Q3_K_M-imml, Q2_K-imml (+ Qwen 2B extras)."""
    out = [ANCHOR[model]] + CORE_STEPS
    if extras and model == "qwen3.5-2b":
        out += QWEN2B_EXTRAS
    return out


def variant_label(variant):
    return VARIANT_LABEL.get(variant, variant)


def file_variant(variant):
    """The GGUF tag a run label refers to (-cpu and -rep are runs of the same file)."""
    return re.sub(r"-(cpu|rep)$", "", variant)


# ============================================================ items, capabilities, subsets

BENCHMARKS = ["mmlu", "arc_challenge", "hellaswag", "gsm8k", "mgsm"]
BENCH_LABEL = dict(BL.BENCH_LABEL)
LANGS = list(BL.LANGS)  # en, zh, ja, th, bn, sw
CAPABILITY_OF = {"mmlu": "knowledge", "arc_challenge": "commonsense", "hellaswag": "commonsense",
                 "gsm8k": "maths", "mgsm": "maths"}
CAPABILITIES = ["knowledge", "commonsense", "maths", "multilingual"]
CAPABILITY_TEXT = ("knowledge = MMLU; commonsense = ARC-Challenge + HellaSwag; maths = GSM8K + MGSM (all languages); "
                   "multilingual = MGSM, pooled (cap:multilingual) and per language (lang:en … lang:sw)")
# Strata keys: "overall", "cap:<capability>", "bench:<benchmark>", "lang:<lang>" (MGSM items of that language).
STRATA = (["overall"] + [f"cap:{c}" for c in CAPABILITIES] + [f"bench:{b}" for b in BENCHMARKS]
          + [f"lang:{l}" for l in LANGS])
STRATUM_LABEL = {"overall": "overall", **{f"cap:{c}": c for c in CAPABILITIES},
                 **{f"bench:{b}": BENCH_LABEL[b] for b in BENCHMARKS}, **{f"lang:{l}": f"MGSM {l}" for l in LANGS}}
HOLM_STRATA = ["cap:knowledge", "cap:commonsense", "cap:maths", "cap:multilingual"]
HOLM_FAMILY_TEXT = ("Holm family = one model: every McNemar test of a non-anchor core-ladder version (Q4_K_M, "
                    "Q4_K_M-imml, Q3_K_M-imml, Q2_K-imml) against that model's anchor on each of the four "
                    "capabilities (knowledge, commonsense, maths, multilingual), i.e. 4 × 4 = 16 tests per model, "
                    "under one scoring rule. Per-benchmark and per-language tests are reported with uncorrected p "
                    "unless a section states another family.")

_ITEMS = None


def items():
    """item_id -> full item dict from data/items/*.jsonl (benchmark, language, choices, gold, ...)."""
    global _ITEMS
    if _ITEMS is None:
        out = collections.OrderedDict()
        for b in BENCHMARKS:
            with open(os.path.join(ROOT, "data", "items", f"{b}.jsonl"), encoding="utf-8") as f:
                for line in f:
                    if line.strip():
                        it = json.loads(line)
                        out[it["item_id"]] = it
        _ITEMS = out
    return _ITEMS


def item_order():
    """item_id -> position (benchmark order, then file order) for deterministic sorting."""
    return {k: i for i, k in enumerate(items())}


def strata_of(item_id):
    """The strata an item belongs to."""
    it = items()[item_id]
    b = it["benchmark"]
    out = ["overall", f"cap:{CAPABILITY_OF[b]}", f"bench:{b}"]
    if b == "mgsm":
        out += ["cap:multilingual", f"lang:{it['language']}"]
    return out


def in_stratum(item_id, stratum):
    return stratum in strata_of(item_id)


_SETS = None


def item_sets():
    """Named item sets (frozensets): MC600, MATH450, MATH210, COMMON810, XPLAT810_REQUESTS, ALL1050.

    COMMON810 = MC600 ∪ the item_ids of the complete -math30 files in results/quant/acc (all such files must have
    the identical 210 ids; checked here and against requests/xplat810-nothink.jsonl)."""
    global _SETS
    if _SETS is None:
        its = items()
        mc = frozenset(k for k, v in its.items() if v["benchmark"] in ("mmlu", "arc_challenge", "hellaswag"))
        m450 = frozenset(k for k, v in its.items() if v["benchmark"] in ("gsm8k", "mgsm"))
        math30 = {}
        for p in sorted(glob.glob(os.path.join(ACC_DIR, "*-math30.jsonl"))):
            ids = {r["item_id"] for r in BL.read_jsonl(p)[0] if BL.complete(r)}
            if len(ids) == 210:
                math30[rel(p)] = frozenset(ids)
        distinct = set(math30.values())
        if len(distinct) != 1:
            raise ValueError(f"the complete -math30 files do not share one item set: {len(distinct)} distinct sets")
        m210 = next(iter(distinct))
        x810 = frozenset(json.loads(l)["item_id"] for l in open(os.path.join(ROOT, "requests", "xplat810-nothink.jsonl"),
                                                                 encoding="utf-8") if l.strip())
        c810 = mc | m210
        if c810 != x810:
            raise ValueError("MC600 ∪ math30 ids != requests/xplat810-nothink.jsonl")
        _SETS = dict(MC600=mc, MATH450=m450, MATH210=m210, COMMON810=c810, XPLAT810_REQUESTS=x810,
                     ALL1050=mc | m450, _math30_files=tuple(sorted(math30)))
    return _SETS


SUBSET_TEXT = {"COMMON810": ("the common 810-item set = the 600 MC items (MMLU 200, ARC-C 200, HellaSwag 200) + the "
                             "210 maths items of the -math30 files (GSM8K 30 + MGSM 6 × 30); identical to "
                             "requests/xplat810-nothink.jsonl"),
               "ALL1050": "all 1,050 items (MC 600 + GSM8K 150 + MGSM 6 × 50)"}


# ============================================================ discovery: accuracy runs

class Run:
    """One accuracy run = the files of one GGUF (sha256) on one platform/backend under one variant label,
    merged (maths file + -mc file). rows: item_id -> row (first complete row per item, as bench.flips)."""

    def __init__(self, g, file_info):
        self.platform, self.backend, self.model, self.variant = g["platform"], g["backend"], g["model"], g["variant"]
        self.sha = g["sha"]
        self.stems = list(g["files"])
        self.files = [os.path.join("results", "quant", "acc", s + ".jsonl") for s in self.stems]
        self.rows = g["items"]
        self.overlap = g["overlap"]
        self.expected = frozenset().union(*[file_info[s]["expected"] for s in self.stems])
        self.dup = sum(file_info[s]["dup"] for s in self.stems)
        self.bad_lines = sum(file_info[s]["bad"] for s in self.stems)

    key = property(lambda self: (self.platform, self.model, self.variant))
    n = property(lambda self: len(self.rows))
    complete = property(lambda self: set(self.rows) == set(self.expected))
    reportable = property(lambda self: self.key not in NOT_REPORTABLE)
    label = property(lambda self: f"{MODEL_LABEL.get(self.model, self.model)} {variant_label(self.variant)}"
                     + ("" if self.platform == "mac" else f" ({self.platform})"))

    def source(self):
        """Source footnote text: the files merged into this run."""
        return ", ".join(f"`{f}`" for f in self.files)

    def ids(self, subset=None, stratum=None):
        """Sorted item ids of this run, optionally restricted to a named subset / an item set and a stratum."""
        s = set(self.rows)
        if subset is not None:
            s &= set(item_sets()[subset] if isinstance(subset, str) else subset)
        if stratum is not None:
            s = {i for i in s if in_stratum(i, stratum)}
        o = item_order()
        return sorted(s, key=o.__getitem__)

    def __repr__(self):
        return f"Run({self.platform}, {self.model}, {self.variant}, n={self.n}, sha={self.sha[:12]})"


_ACC = None


def discover_acc():
    """Every accuracy run in results/quant/acc/. Returns dict(runs={(platform, model, variant): Run},
    skipped=[(file, reason)], files=[per-file dicts from build_ledger.load_acc])."""
    global _ACC
    if _ACC is None:
        _, sets, _ = BL.load_itemsets()
        files = BL.load_acc(sets)
        info = {r["stem"]: dict(expected=frozenset(r["expected"]), dup=r["dup"], bad=r["bad"]) for r in files}
        skipped = [(os.path.join("results", "quant", "acc", r["stem"] + ".jsonl"), "0 rows (empty file)")
                   for r in files if not r["rows"]]
        runs = collections.OrderedDict()
        for g in BL.acc_groups(files).values():
            run = Run(g, info)
            if run.key in runs:
                raise ValueError(f"two runs share the key {run.key}: {runs[run.key].stems} and {run.stems}")
            runs[run.key] = run
        _ACC = dict(runs=runs, skipped=skipped, files=files)
    return _ACC


def runs():
    return discover_acc()["runs"]


def get_run(model, variant, platform="mac"):
    try:
        return runs()[(platform, model, variant)]
    except KeyError:
        raise KeyError(f"no accuracy run for {platform} {model} {variant}") from None


def anchor_run(model):
    return get_run(model, ANCHOR[model])


def ladder_runs(model, extras=False):
    """[(variant, Run)] in ladder order (mac runs only)."""
    return [(v, get_run(model, v)) for v in ladder(model, extras)]


# ============================================================ discovery: app runs

_APPS = None


def discover_apps():
    """App runs (results/app_inbox/*.meta.json + results/raw/<run_id>.jsonl + samples), via build_ledger.load_app_runs.
    Each entry is the ledger dict plus 'metrics' = build_ledger.app_metrics(run) (energy = trapezoid current
    integral over samples, thermal windows from the first 'baseline' sample / item samples, peak memory window from
    the first 'baseline' sample, decode tok/s 'dec_mean' (mean of decode_tps) and 'dec_agg' (Σ tokens / Σ time);
    iOS memory = phys_footprint, Android = VmRSS (and RssAnon): never compare these two across platforms)."""
    global _APPS
    if _APPS is None:
        _, sets, _ = BL.load_itemsets()
        apps = BL.load_app_runs(sets)
        for a in apps:
            a["metrics"] = BL.app_metrics(a)
            a["n"] = len(a["items"])
            a["resumes"] = a["meta"].get("resumes", 0)
            a["source"] = [rel(a["raw_path"]), os.path.join("results", "app_inbox", a["rid"] + ".meta.json"),
                           os.path.join("results", "app_inbox", a["rid"] + ".samples.jsonl")]
        _APPS = apps
    return _APPS


def discover_refs():
    """llama-server reference runs results/raw/ref-*.jsonl: [(path, n complete rows, sha)]."""
    out = []
    for p in sorted(glob.glob(os.path.join(RESULTS, "raw", "ref-*.jsonl"))):
        rows = [r for r in BL.read_jsonl(p)[0] if BL.complete(r)]
        out.append((rel(p), len(rows), (rows[0].get("quant_file_sha256") or "") if rows else ""))
    return out


# ============================================================ scoring rules

RULES = ["lenient", "strict", "capped_wrong"]
RULE_TEXT = {
    "lenient": "lenient = the frozen scorer's stored `correct` (bench/score.py; a capped maths answer is scored on the "
               "last number before the cut)",
    "strict": "strict = correct and (not capped, or the capped output contains the 'Final answer: N' marker); "
              "REVIEW_2026-12-02 §8 rule, used in 14_MAX_TOKENS_DECISION Table 1",
    "capped_wrong": "capped = wrong: correct and not capped (finish_reason != 'length'); 14_MAX_TOKENS_DECISION "
                    "'capped = wrong' column; the ledger (a2/a3) calls this column 'strict'",
}


def is_capped(row):
    return row.get("finish_reason") == "length"


def has_final_marker(text):
    """True when the output states 'Final answer: N' (the frozen scorer's own _FINAL_RE, after digit normalisation)."""
    return bool(bench_score._FINAL_RE.search(bench_score.normalise_digits(text or "")))


def score_row(row, rule="lenient"):
    c = int(row["correct"])
    if rule == "lenient":
        return c
    if rule == "strict":
        return int(c and (not is_capped(row) or has_final_marker(row.get("output_text"))))
    if rule == "capped_wrong":
        return int(c and not is_capped(row))
    raise ValueError(f"unknown rule {rule}")


def rescore_check(rows_by_id):
    """Re-score every row with bench.score.score(item, output_text). Returns (n checked, [mismatching item_ids]).
    A mismatch is a different `correct` or a different parsed answer."""
    its = items()
    bad = []
    for k, r in rows_by_id.items():
        parsed, correct = bench_score.score(its[k], r["output_text"])
        sp = r.get("parsed_answer")
        same_parsed = (parsed == sp) or (isinstance(parsed, float) and isinstance(sp, (int, float))
                                         and abs(parsed - sp) < 1e-9)
        if correct != r["correct"] or not same_parsed:
            bad.append(k)
    return len(rows_by_id), bad


def metadata_check(rows_by_id):
    """Item ids whose row benchmark/language disagree with data/items."""
    its = items()
    return [k for k, r in rows_by_id.items() if k not in its or r.get("benchmark") != its[k]["benchmark"]
            or (r.get("language") or "en") != (its[k].get("language") or "en")]


# ============================================================ statistics

def wilson(k, n, z=Z95):
    """Wilson score interval for k/n, as proportions (lo, hi). (nan, nan) when n == 0."""
    if n == 0:
        return float("nan"), float("nan")
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return max(0.0, c - h), min(1.0, c + h)


def mcnemar(b, c):
    """Exact two-sided McNemar p (bench.flips.mcnemar_exact: min(1, 2·P(X <= min(b, c))), X ~ Bin(b + c, 0.5))."""
    return _mcnemar_exact(int(b), int(c))


def holm(pvalues):
    """Holm step-down adjusted p values, in input order (bench.flips.holm)."""
    return _holm(list(pvalues))


def newcombe_paired_ci(n11, n10, n01, n00, z=Z95):
    """Newcombe (1998) method 10 CI for the difference of paired proportions p1 − p2, with
    p1 = (n11 + n10)/n and p2 = (n11 + n01)/n. Here: p1 = variant, p2 = anchor, so n10 = variant-only-right (c) and
    n01 = anchor-only-right (b). Returns (lo, hi) as proportions; (nan, nan) when n == 0."""
    n = n11 + n10 + n01 + n00
    if n == 0:
        return float("nan"), float("nan")
    p1, p2 = (n11 + n10) / n, (n11 + n01) / n
    l1, u1 = wilson(n11 + n10, n, z)
    l2, u2 = wilson(n11 + n01, n, z)
    A = (n11 + n10) * (n01 + n00) * (n11 + n01) * (n10 + n00)
    B = n11 * n00 - n10 * n01
    if A == 0:
        phi = 0.0
    else:
        C = max(B - n / 2, 0) if B > 0 else B  # continuity correction of Newcombe's phi
        phi = C / math.sqrt(A)
    d = p1 - p2
    dl = math.sqrt(max(0.0, (p1 - l1) ** 2 - 2 * phi * (p1 - l1) * (u2 - p2) + (u2 - p2) ** 2))
    du = math.sqrt(max(0.0, (u1 - p1) ** 2 - 2 * phi * (u1 - p1) * (p2 - l2) + (p2 - l2) ** 2))
    return max(-1.0, d - dl), min(1.0, d + du)


def bootstrap_delta_ci(y_anchor, y_variant, boot=BOOT, seed=SEED, alpha=0.05):
    """Paired percentile bootstrap CI of mean(y_variant − y_anchor), resampling items with a fixed seed."""
    x = np.asarray(y_variant, dtype=float) - np.asarray(y_anchor, dtype=float)
    if x.size == 0:
        return float("nan"), float("nan")
    rng = np.random.default_rng(seed)
    means = np.empty(boot)
    chunk = max(1, 2_000_000 // x.size)
    for s in range(0, boot, chunk):
        e = min(boot, s + chunk)
        means[s:e] = x[rng.integers(0, x.size, size=(e - s, x.size))].mean(axis=1)
    return float(np.quantile(means, alpha / 2)), float(np.quantile(means, 1 - alpha / 2))


def cohens_kappa(x, y):
    """Cohen's κ for two raters' labels on the same items (any hashable labels). nan if expected agreement is 1."""
    x, y = list(x), list(y)
    if len(x) != len(y) or not x:
        raise ValueError("kappa needs two equal-length, non-empty label lists")
    n = len(x)
    po = sum(a == b for a, b in zip(x, y)) / n
    cx, cy = collections.Counter(x), collections.Counter(y)
    pe = sum(cx[k] * cy[k] for k in set(cx) | set(cy)) / (n * n)
    return float("nan") if pe == 1 else (po - pe) / (1 - pe)


def flip_rate(ya, yb):
    """(flips, n, rate, Wilson CI) for two paired 0/1 vectors; a flip = an item scored right in one run only."""
    ya, yb = np.asarray(ya, dtype=int), np.asarray(yb, dtype=int)
    n = int(ya.size)
    f = int((ya != yb).sum())
    return dict(flips=f, n=n, rate=(f / n if n else float("nan")), ci=wilson(f, n))


# ============================================================ common items and paired comparisons

def common_ids(*rs, subset=None, stratum=None):
    """Sorted ids every run completed, optionally within a subset (name or set) and a stratum."""
    s = set(rs[0].rows)
    for r in rs[1:]:
        s &= set(r.rows)
    if subset is not None:
        s &= set(item_sets()[subset] if isinstance(subset, str) else subset)
    if stratum is not None:
        s = {i for i in s if in_stratum(i, stratum)}
    o = item_order()
    return sorted(s, key=o.__getitem__)


def vector(run, ids, rule="lenient"):
    return np.array([score_row(run.rows[i], rule) for i in ids], dtype=int)


def accuracy(run, rule="lenient", subset=None, stratum=None, ids=None):
    """dict(k, n, acc, lo, hi) in proportions, on the run's items (or the given ids)."""
    ids = run.ids(subset, stratum) if ids is None else ids
    k = int(vector(run, ids, rule).sum())
    n = len(ids)
    lo, hi = wilson(k, n)
    return dict(k=k, n=n, acc=(k / n if n else float("nan")), lo=lo, hi=hi)


def cap_rate(run, subset=None, stratum=None):
    ids = run.ids(subset, stratum)
    k = sum(is_capped(run.rows[i]) for i in ids)
    lo, hi = wilson(k, len(ids))
    return dict(k=k, n=len(ids), rate=(k / len(ids) if ids else float("nan")), lo=lo, hi=hi)


def compare(anchor, variant, rule="lenient", subset=None, stratum=None, boot=BOOT, seed=SEED):
    """Paired comparison on the common items: n, k/acc of each, b (anchor-only-right), c (variant-only-right),
    exact McNemar p, Δ = variant − anchor (proportion) with Newcombe and bootstrap 95 % CIs, flip rate."""
    ids = common_ids(anchor, variant, subset=subset, stratum=stratum)
    ya, yv = vector(anchor, ids, rule), vector(variant, ids, rule)
    n = len(ids)
    b = int(((ya == 1) & (yv == 0)).sum())
    c = int(((ya == 0) & (yv == 1)).sum())
    n11 = int(((ya == 1) & (yv == 1)).sum())
    n00 = n - b - c - n11
    out = dict(n=n, k_anchor=int(ya.sum()), k_variant=int(yv.sum()), b=b, c=c, p=mcnemar(b, c),
               delta=((c - b) / n if n else float("nan")),
               delta_ci_newcombe=newcombe_paired_ci(n11, c, b, n00),
               delta_ci_boot=bootstrap_delta_ci(ya, yv, boot, seed) if (boot and n) else (float("nan"),) * 2,
               flip=flip_rate(ya, yv), ids=ids)
    out["acc_anchor"] = out["k_anchor"] / n if n else float("nan")
    out["acc_variant"] = out["k_variant"] / n if n else float("nan")
    return out


def ladder_tests(model, rule="lenient", subset=None, strata=HOLM_STRATA, variants=None, boot=BOOT, seed=SEED,
                 holm_family=True):
    """Every (variant vs anchor) × stratum comparison for one model. Holm is applied across all returned tests of
    the model (the family = variants × strata given; default HOLM_FAMILY_TEXT). Each record gets 'p_holm'."""
    a = anchor_run(model)
    variants = CORE_STEPS if variants is None else variants
    recs = []
    for v in variants:
        r = get_run(model, v)
        for s in strata:
            x = compare(a, r, rule, subset, s, boot, seed)
            x.update(model=model, anchor=a.variant, variant=v, stratum=s, rule=rule,
                     source=a.files + r.files)
            recs.append(x)
    if holm_family:
        adj = holm([x["p"] for x in recs])
        for x, q in zip(recs, adj):
            x["p_holm"] = q
            x["holm_m"] = len(recs)
    return recs


# ============================================================ bits per weight

_GGUF_SCALAR = {0: "<B", 1: "<b", 2: "<H", 3: "<h", 4: "<I", 5: "<i", 6: "<f", 7: "<?", 10: "<Q", 11: "<q", 12: "<d"}


@functools.lru_cache(maxsize=None)
def _type_sizes():
    """GGML type id -> (block elements, block bytes), from the vendored gguf-py (llama.cpp 5e03bdd)."""
    gp = os.path.join(ROOT, "vendor", "llama.cpp", "gguf-py")
    if gp not in sys.path:
        sys.path.insert(0, gp)
    from gguf.constants import GGML_QUANT_SIZES  # noqa: E402
    return {int(t): v for t, v in GGML_QUANT_SIZES.items()}


@functools.lru_cache(maxsize=None)
def gguf_tensor_stats(path):
    """Parse only the GGUF header: (n_tensors, total elements, total tensor bytes, tensor-type counts).
    Tensor bytes = Σ elements / block size × block bytes, the same sum llama-quantize prints as 'quant size'."""
    sizes = _type_sizes()
    with open(path, "rb") as f:
        def rd(fmt):
            n = struct.calcsize(fmt)
            return struct.unpack(fmt, f.read(n))[0]

        def rstr():
            return f.read(rd("<Q"))

        def skip_value(t):
            if t == 8:
                rstr()
            elif t == 9:
                at, cnt = rd("<I"), rd("<Q")
                if at == 8:
                    for _ in range(cnt):
                        f.seek(rd("<Q"), 1)
                elif at in _GGUF_SCALAR:
                    f.seek(struct.calcsize(_GGUF_SCALAR[at]) * cnt, 1)
                else:
                    for _ in range(cnt):
                        skip_value(at)
            else:
                f.seek(struct.calcsize(_GGUF_SCALAR[t]), 1)
        if f.read(4) != b"GGUF":
            raise ValueError(f"{path}: not a GGUF file")
        version = rd("<I")
        n_t, n_kv = rd("<Q"), rd("<Q")
        for _ in range(n_kv):
            rstr()
            skip_value(rd("<I"))
        elems = nbytes = 0
        types = collections.Counter()
        for _ in range(n_t):
            rstr()
            nd = rd("<I")
            dims = [rd("<Q") for _ in range(nd)]
            tt = rd("<I")
            rd("<Q")
            ne = math.prod(dims)
            blk, bb = sizes[tt]
            if ne % blk:
                raise ValueError(f"{path}: tensor with {ne} elements is not a multiple of block {blk}")
            elems += ne
            nbytes += ne // blk * bb
            types[tt] += 1
    return dict(version=version, n_tensors=n_t, elements=elems, tensor_bytes=nbytes, types=dict(types))


_QLOG_RE = re.compile(r"quantizing '([^']+)' to '([^']+)' as (\S+)")
_QSIZE_RE = re.compile(r"(model|quant) size\s*=\s*([\d.]+) MiB \(([\d.]+) BPW\)")


@functools.lru_cache(maxsize=None)
def quantize_logs():
    """basename of output GGUF -> dict(log, src, type, src_mib, quant_mib, bpw_printed) from every llama-quantize
    console log under results/ (results/quant/logs/{ladder,quantize}-*.log, results/logs/*quant*.log)."""
    out = {}
    paths = (sorted(glob.glob(os.path.join(RESULTS, "quant", "logs", "ladder-*.log")))
             + sorted(glob.glob(os.path.join(RESULTS, "quant", "logs", "quantize-*.log")))
             + sorted(glob.glob(os.path.join(RESULTS, "logs", "quant*.log"))))
    for p in paths:
        txt = open(p, encoding="utf-8", errors="replace").read()
        m = _QLOG_RE.search(txt)
        sz = {k: (float(mib), float(bpw)) for k, mib, bpw in _QSIZE_RE.findall(txt)}
        if not m or "quant" not in sz:
            continue
        name = os.path.basename(m.group(2)).replace(".gguf.part", ".gguf")
        if name in out:
            raise ValueError(f"two quantize logs for {name}: {out[name]['log']} and {rel(p)}")
        out[name] = dict(log=rel(p), src=m.group(1), type=m.group(3), src_mib=sz.get("model", (None,))[0],
                         quant_mib=sz["quant"][0], bpw_printed=sz["quant"][1])
    return out


@functools.lru_cache(maxsize=None)
def recorded_hashes():
    """GGUF basename -> {source: sha256} from models/ladder/SHA256SUMS, models/recipes/SHA256SUMS.deleted-2026-12-07
    and models/MODELS.md."""
    out = collections.defaultdict(dict)
    for p, src in ((os.path.join(MODELS_DIR, "ladder", "SHA256SUMS"), "models/ladder/SHA256SUMS"),
                   (os.path.join(MODELS_DIR, "recipes", "SHA256SUMS.deleted-2026-12-07"),
                    "models/recipes/SHA256SUMS.deleted-2026-12-07")):
        for line in open(p, encoding="utf-8"):
            if line.strip():
                s, n = line.split()
                out[os.path.basename(n)][src] = s
    for line in open(os.path.join(MODELS_DIR, "MODELS.md"), encoding="utf-8"):
        m = re.search(r"\| (\S+/[^|\s]+\.gguf) \| ([0-9a-f]{64}) \|", line)
        if m:
            out[os.path.basename(m.group(1))]["models/MODELS.md"] = m.group(2)
    return out


@functools.lru_cache(maxsize=None)
def kld_sizes():
    """Qwen3.5 2B recipe tag -> file size in MiB (integer) from results/quant/kld.csv (column size_mib)."""
    out = {}
    with open(os.path.join(RESULTS, "quant", "kld.csv"), encoding="utf-8") as f:
        for r in csv.DictReader(f):
            out.setdefault(r["tag"], float(r["size_mib"]))
    return out


@functools.lru_cache(maxsize=None)
def llama_bench_sizes():
    """GGUF basename -> list of (speed file, size MiB as printed, params B as printed) from results/speed/*-b.md
    blocks whose header lists the files and whose rows come in (pp, tg) pairs per file in that order."""
    out = collections.defaultdict(list)
    for p in sorted(glob.glob(os.path.join(RESULTS, "speed", "*.md"))):
        for blk in BL.parse_speed_md(p):
            m = re.search(r"\(models (.+?), [A-Z][a-z]{2} [A-Z][a-z]{2} ", blk["header"])
            if not m or not blk["cols"]:
                continue
            names = [os.path.basename(x) for x in m.group(1).split(",") if x.endswith(".gguf")]
            rows = blk["rows"]
            if len(rows) != 2 * len(names):
                continue
            ci, pi = blk["cols"].index("size"), blk["cols"].index("params")
            for i, nm in enumerate(names):
                r = rows[2 * i]
                out[nm].append((rel(p), BL.size_mib(r[ci]), float(r[pi].split()[0])))
    return out


def find_model_file(model, tag):
    """On-disk path of <Base>-<tag>.gguf under models/{gguf,ladder,recipes}, or None (deleted)."""
    name = f"{MODEL_FILE[model]}-{tag}.gguf"
    for d in ("ladder", "gguf", "recipes"):
        p = os.path.join(MODELS_DIR, d, name)
        if os.path.exists(p):
            return p
    return None


_PARAMS = {}


def param_count(model):
    """(elements, source) = Σ tensor elements in the F16 master GGUF header (models/gguf/<Base>-F16.gguf).
    For Gemma 4 E2B this includes the per-layer embeddings (4.65 B, as llama-bench prints)."""
    if model not in _PARAMS:
        p = find_model_file(model, "F16")
        if p is None:
            raise FileNotFoundError(f"no F16 master for {model}")
        st = gguf_tensor_stats(p)
        _PARAMS[model] = (st["elements"], f"`{rel(p)}` header (Σ tensor elements)", st)
    return _PARAMS[model][:2]


BPW_TEXT = ("BPW = 8 × tensor bytes ÷ parameter count, i.e. the definition llama-quantize prints ('quant size … BPW'). "
            "Parameter count = Σ tensor elements in the F16 master GGUF header (models/gguf/<Base>-F16.gguf). Tensor "
            "bytes: from the GGUF header of the file when it is on disk (Σ elements ÷ block × block bytes, vendored "
            "gguf-py type sizes); otherwise from the llama-quantize console log ('quant size', MiB to 2 decimals); "
            "otherwise from llama-bench 'size' (results/speed/*.md, 2 decimals). File bytes on disk (or kld.csv "
            "size_mib for deleted Qwen3.5 2B recipes) are shown separately and include the GGUF metadata "
            "(tokenizer etc.), so file-based BPW is slightly higher.")


def bpw_for(model, variant):
    """Measured bits per weight of the GGUF a run label refers to, with every source named."""
    tag = file_variant(variant)
    name = f"{MODEL_FILE[model]}-{tag}.gguf"
    n_par, par_src = param_count(model)
    rec = dict(model=model, variant=variant, file=name, params=n_par, params_src=par_src,
               tensor_bytes=None, tensor_src=None, file_bytes=None, file_src=None, log=None, check=[])
    p = find_model_file(model, tag)
    ql = quantize_logs().get(name)
    if p is not None:
        st = gguf_tensor_stats(p)
        rec.update(tensor_bytes=st["tensor_bytes"], tensor_src=f"`{rel(p)}` header",
                   file_bytes=os.path.getsize(p), file_src=f"`{rel(p)}` on disk")
    elif ql:
        rec.update(tensor_bytes=ql["quant_mib"] * 2**20, tensor_src=f"`{ql['log']}` 'quant size {ql['quant_mib']} MiB'")
    else:
        lb = llama_bench_sizes().get(name)
        if lb:
            rec.update(tensor_bytes=lb[0][1] * 2**20, tensor_src=f"`{lb[0][0]}` llama-bench size ({lb[0][1]:.2f} MiB)")
    if ql:
        rec["log"] = ql
        if p is not None:  # header vs log cross-check (log has 2 decimals in MiB)
            rec["check"].append(("header tensor MiB − log quant MiB", rec["tensor_bytes"] / 2**20 - ql["quant_mib"]))
    if rec["file_bytes"] is None and model == "qwen3.5-2b":
        ks = kld_sizes().get(tag)
        if ks is not None:
            rec.update(file_bytes=ks * 2**20, file_src="`results/quant/kld.csv` size_mib (whole MiB)")
    rec["bpw"] = rec["tensor_bytes"] * 8 / n_par if rec["tensor_bytes"] else None
    rec["bpw_file"] = rec["file_bytes"] * 8 / n_par if rec["file_bytes"] else None
    rec["gib"] = rec["tensor_bytes"] / 2**30 if rec["tensor_bytes"] else None
    rec["file_gib"] = rec["file_bytes"] / 2**30 if rec["file_bytes"] else None
    return rec


# ============================================================ formatting

def pct(x, d=1):
    return "–" if x is None or (isinstance(x, float) and math.isnan(x)) else f"{100 * x:.{d}f}"


def acc_cell(a, d=1):
    """'61.1 [58.2, 64.0]' from an accuracy() dict."""
    return "–" if not a["n"] else f"{100 * a['acc']:.{d}f} [{100 * a['lo']:.{d}f}, {100 * a['hi']:.{d}f}]"


def fmt_p(p):
    return BL.fmt_p(p)


def fmt_delta(x, ci=None, d=1):
    s = f"{100 * x:+.{d}f}"
    return s if ci is None else f"{s} [{100 * ci[0]:+.{d}f}, {100 * ci[1]:+.{d}f}]"


def md_table(header, rows):
    return BL.md_table(header, rows)


def _check_out(path):
    ap = os.path.abspath(path)
    if not (ap.startswith(OUT_DIR + os.sep) or ap.startswith(FIG_DIR + os.sep) or ap == MASTER_MD):
        raise PermissionError(f"refusing to write outside the W1 output locations: {ap}")
    return ap


def write_text(path, text):
    ap = _check_out(path)
    os.makedirs(os.path.dirname(ap), exist_ok=True)
    with open(ap, "w", encoding="utf-8") as f:
        f.write(text)
    return ap


def with_ci_test_flag(header, rows, p_col, lo_col="newcombe_lo", hi_col="newcombe_hi", alpha=0.05):
    """Append `ci_test_disagree`: 1 when the uncorrected exact McNemar p and the stored Newcombe 95 % CI of the paired
    difference disagree (CI excludes 0 but p >= alpha, or CI includes 0 but p < alpha), else 0; blank when either is
    missing. The exact test is conservative relative to the Newcombe interval; the test decides the verdict."""
    ip, il, ih = header.index(p_col), header.index(lo_col), header.index(hi_col)
    out = []
    for r in rows:
        try:
            pv, lo, hi = float(r[ip]), float(r[il]), float(r[ih])
            flag = int((lo > 0 or hi < 0) != (pv < alpha))
        except (TypeError, ValueError):
            flag = ""
        out.append(list(r) + [flag])
    return list(header) + ["ci_test_disagree"], out


def write_csv(path, header, rows):
    ap = _check_out(path)
    os.makedirs(os.path.dirname(ap), exist_ok=True)
    with open(ap, "w", encoding="utf-8", newline="") as f:
        w = csv.writer(f)
        w.writerow(header)
        w.writerows(rows)
    return ap


# ============================================================ plotting style

# Okabe & Ito (2008) colour-blind-safe palette. One fixed colour per model, never reassigned. Yellow (#F0E442) is
# not used (too light on white). Validated with the dataviz validator (light mode): CVD ΔE worst adjacent 11.0,
# all-pairs 7.6 (Gemma vs Qwen 4B, deutan) -> legal only with secondary encoding, so every model also gets a fixed
# line style and figures must carry a legend / direct labels. Orange and purple are < 3:1 against white, so they
# need visible labels or a table (always provided in the markdown).
OKABE_ITO = {"black": "#000000", "orange": "#E69F00", "sky": "#56B4E9", "green": "#009E73", "yellow": "#F0E442",
             "blue": "#0072B2", "vermillion": "#D55E00", "purple": "#CC79A7"}
MODEL_COLOR = {"llama-3.2-1b-instruct": OKABE_ITO["orange"], "qwen3.5-2b": OKABE_ITO["blue"],
               "gemma-4-e2b-it": OKABE_ITO["green"], "phi-4-mini-instruct": OKABE_ITO["vermillion"],
               "qwen3.5-4b": OKABE_ITO["purple"]}
MODEL_LINESTYLE = {"llama-3.2-1b-instruct": "-", "qwen3.5-2b": "--", "gemma-4-e2b-it": "-.",
                   "phi-4-mini-instruct": ":", "qwen3.5-4b": (0, (5, 1, 1, 1, 1, 1))}
NEUTRAL = {"ink": "#222222", "muted": "#6b6b6b", "grid": "#e3e3e3", "ref": "#56B4E9"}
VARIANT_MARKER = {"F16": "s", "Q8_0": "s", "Q8_0-cpu": "s", "Q4_K_M": "v", "Q4_K_M-imml": "o",
                  "Q3_K_M-imml": "^", "Q2_K-imml": "D", "Q4_0-imml": "P", "IQ4_NL-imml": "X", "Q4_K_M-imen": "<",
                  "Q2_K-imen": ">", "Q4_K_M-imkn": "h", "Q4_K_M-imml-cpu": "p", "F16-rep": "*"}
# Capabilities get their own palette, disjoint from the model hues above (W1 fix S4: a colour never means both a
# model and a capability). Sky / violet / olive / wine; dataviz validator (light): lightness band, chroma floor,
# CVD (worst adjacent ΔE 18.3 deutan) and normal-vision floor PASS; sky and olive are < 3:1 against white, so every
# capability figure carries a legend and the values are in tables.
CAPABILITY_COLOR = {"knowledge": "#7B5CC4", "commonsense": "#56B4E9", "maths": "#999933", "multilingual": "#A0446B"}
# PDF metadata without a creation date, so a re-run gives byte-identical PDFs (W1 fix SF4).
PDF_METADATA = {"CreationDate": None}
FIG_DPI = 220
_FIG_RE = re.compile(r"^fig_(rq[1-4]|x|lim|app)[a-z0-9]*_[a-z0-9_]+$")


def apply_style():
    """Matplotlib rcParams for every W1 figure: recessive grid and axes, readable sizes, vector-safe fonts."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({
        "figure.dpi": 100, "savefig.dpi": FIG_DPI, "savefig.bbox": "tight", "font.size": 9,
        "axes.titlesize": 10, "axes.labelsize": 9, "legend.fontsize": 8, "xtick.labelsize": 8, "ytick.labelsize": 8,
        "axes.edgecolor": NEUTRAL["muted"], "axes.labelcolor": NEUTRAL["ink"], "text.color": NEUTRAL["ink"],
        "xtick.color": NEUTRAL["muted"], "ytick.color": NEUTRAL["muted"], "axes.grid": True,
        "grid.color": NEUTRAL["grid"], "grid.linewidth": 0.6, "axes.spines.top": False, "axes.spines.right": False,
        "lines.linewidth": 2.0, "lines.markersize": 6, "legend.frameon": False, "pdf.fonttype": 42, "ps.fonttype": 42,
    })
    return plt


def save_fig(fig, name):
    """Write <FIG_DIR>/<name>.png (220 dpi) and .pdf. name must look like fig_<rq>_<name>, e.g. fig_rq2_capability."""
    if not _FIG_RE.match(name):
        raise ValueError(f"figure name {name!r} must match fig_<rq1..4|x|lim|app>_<name> (lower case)")
    os.makedirs(FIG_DIR, exist_ok=True)
    paths = []
    for ext in ("png", "pdf"):
        p = _check_out(os.path.join(FIG_DIR, f"{name}.{ext}"))
        fig.savefig(p, dpi=FIG_DPI if ext == "png" else None, metadata=(PDF_METADATA if ext == "pdf" else None))
        paths.append(p)
    return paths


# ============================================================ API (for the section scripts)
API = """
paths      ROOT, RESULTS, ACC_DIR, OUT_DIR, FIG_DIR, MASTER_MD, rel(path)
models     MODELS, MODEL_LABEL, ANCHOR, ANCHOR_NOTE, CORE_STEPS, QWEN2B_EXTRAS, NOT_REPORTABLE, ladder(model, extras),
           variant_label(v), file_variant(v)
items      items(), item_order(), item_sets() [MC600, MATH450, MATH210, COMMON810, ALL1050], strata_of(id),
           in_stratum(id, s), STRATA, STRATUM_LABEL, CAPABILITY_OF, CAPABILITY_TEXT, SUBSET_TEXT
discovery  discover_acc() -> runs/skipped/files; runs(); get_run(model, variant, platform); anchor_run(model);
           ladder_runs(model, extras); Run.ids/.source/.rows/.complete/.reportable; discover_apps(); discover_refs()
scoring    RULES, RULE_TEXT, score_row(row, rule), is_capped(row), has_final_marker(text), rescore_check(rows),
           metadata_check(rows), accuracy(run, rule, subset, stratum), cap_rate(run, subset, stratum)
stats      wilson, mcnemar, holm, newcombe_paired_ci, bootstrap_delta_ci, cohens_kappa, flip_rate,
           common_ids(*runs, subset, stratum), vector(run, ids, rule), compare(anchor, variant, rule, subset, stratum),
           ladder_tests(model, rule, subset, strata, variants) [+ p_holm], HOLM_STRATA, HOLM_FAMILY_TEXT
bits       bpw_for(model, variant), param_count(model), gguf_tensor_stats(path), quantize_logs(), recorded_hashes(),
           kld_sizes(), llama_bench_sizes(), BPW_TEXT
format     pct, acc_cell, fmt_p, fmt_delta, md_table, write_text, write_csv
plots      OKABE_ITO, MODEL_COLOR, MODEL_LINESTYLE, VARIANT_MARKER, CAPABILITY_COLOR, apply_style(), save_fig(fig, name)
"""
