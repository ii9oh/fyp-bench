"""Paired-item analysis of result files: accuracy, McNemar, flip rates and the noise floor.

Each JSONL file is one run of one model file on one platform. Rows are keyed by item_id,
and every comparison between two runs uses only the items both runs completed (a "complete"
row parses as JSON and has an item_id, a 0/1 `correct` and a string `output_text`; partial
last lines of files that are still being written are skipped). The number of items compared
is always reported. Files of the same GGUF (sha256) on the same platform, device and source
whose items do not overlap (e.g. a maths file and a multiple-choice file) are merged into one
run unless --no-merge is given.

For a pair of runs A and B on their common items:
- accuracy of each run with a Wilson 95% CI, and the paired difference B - A with a
  bootstrap 95% CI;
- discordant counts: A-only-right and B-only-right;
- the exact two-sided McNemar p (binomial test of the discordant counts at 0.5);
- the correctness-flip rate (discordant / n) with a bootstrap 95% CI (percentile, resampling
  items); when the bootstrap is degenerate (0 or n flips) the Wilson interval is used;
- the text-flip rate: the share of items whose output_text differs;
all broken down overall, per benchmark, per capability and per MGSM language. A capability
whose items are exactly one benchmark's items (math = gsm8k) is shown once, on the benchmark.

Across many runs: a pairwise flip-rate matrix. Given baseline-vs-baseline pairs (the same
file on two platforms, a same-device repeat, or two equally accurate recipes) and
quantization pairs (F16 vs Qn), a noise-floor table says which quantization flip rates
exceed the floor. An accuracy-vs-bits table per model and platform is also produced.

Usage:
  python -m bench.flips report <files...> [--baseline FILE] [--floor [NAME=]A,B ...]
      [--quant A,B ...] [--parity A,B ...] [--sizes results/quant/kld.csv] --out report.md
A and B in the pair options are file paths or run labels (see the Runs table of a report).
"""
import argparse
import csv
import datetime
import json
import math
import os
import re
import sys
from collections import OrderedDict
from fractions import Fraction
from statistics import mean

import numpy as np

from bench.jsonl import split_lines
from bench.summarize import wilson

MGSM = "mgsm"
DEFAULT_BOOT = 2000
DEFAULT_SEED = 20261202
DEFAULT_MIN_COMMON = 10
DEFAULT_MIN_COVERAGE = 0.5  # accuracy table: share of a stratum's items the common set must keep
ALPHA = 0.05
SIZES_MODEL = "qwen3.5-2b"  # the model results/quant/kld.csv describes
F16_MIB = 3897387968 / 2**20  # models/gguf/Qwen3.5-2B-F16.gguf, the denominator of effective BPW
CAPABILITY_ORDER = ["math", "multilingual", "knowledge", "commonsense"]
BENCHMARK_ORDER = ["gsm8k", "mgsm", "mmlu", "arc_challenge", "hellaswag"]
LANG_ORDER = ["en", "zh", "ja", "th", "bn", "sw"]
META_FIELDS = ["platform", "device", "source", "runtime", "runtime_build", "model", "method",
               "variant", "bits", "quant_file_sha256", "engine_args"]


# ---------------------------------------------------------------- statistics

def mcnemar_exact(b, c):
    """Exact two-sided McNemar p: binomial test of b successes in b + c trials at p = 0.5.

    p = min(1, 2 * P(X <= min(b, c))), computed with exact integer arithmetic.
    """
    n = b + c
    if n == 0:
        return 1.0
    tail = sum(math.comb(n, i) for i in range(min(b, c) + 1))
    return float(min(Fraction(1), Fraction(2 * tail, 2**n)))


def holm(pvalues):
    """Holm step-down adjusted p values (valid under any dependence), in input order."""
    m = len(pvalues)
    order = sorted(range(m), key=lambda i: pvalues[i])
    adjusted, running = [0.0] * m, 0.0
    for rank, i in enumerate(order):
        running = max(running, min(1.0, (m - rank) * pvalues[i]))
        adjusted[i] = running
    return adjusted


def bootstrap_mean_ci(values, boot=DEFAULT_BOOT, seed=DEFAULT_SEED, alpha=ALPHA):
    """Percentile bootstrap CI of the mean of `values` (items resampled with replacement)."""
    x = np.asarray(values, dtype=float)
    if x.size == 0:
        return (float("nan"), float("nan"))
    rng = np.random.default_rng(seed)
    means = np.empty(boot)
    chunk = max(1, 2_000_000 // x.size)  # keep the index matrix small
    for start in range(0, boot, chunk):
        stop = min(boot, start + chunk)
        idx = rng.integers(0, x.size, size=(stop - start, x.size))
        means[start:stop] = x[idx].mean(axis=1)
    return (float(np.quantile(means, alpha / 2)), float(np.quantile(means, 1 - alpha / 2)))


# ---------------------------------------------------------------- loading

def is_complete(row):
    return (isinstance(row, dict) and isinstance(row.get("item_id"), str)
            and row.get("correct") in (0, 1) and not isinstance(row.get("correct"), float)
            and isinstance(row.get("output_text"), str))


def default_label(path):
    """File name without .jsonl; app files <YYYYMMDD>-<HHMMSS>-<rest> become app-<rest>-<MMDD>-<HHMM>."""
    stem = os.path.basename(path)
    if stem.endswith(".jsonl"):
        stem = stem[:-6]
    m = re.match(r"^(\d{4})(\d{2})(\d{2})-(\d{6})-(.+)$", stem)
    if m:
        return f"app-{m.group(5)}-{m.group(2)}{m.group(3)}-{m.group(4)[:4]}"
    return stem


class Run:
    """One run: complete rows keyed by item_id (first occurrence wins)."""

    def __init__(self, path, label=None):
        with open(path, encoding="utf-8") as f:
            text = f.read()
        parsed, bad = [], 0
        for line in split_lines(text):
            if not line.strip():
                continue
            try:
                parsed.append(json.loads(line))
            except json.JSONDecodeError:
                bad += 1
        self._init(parsed, label or default_label(path), [path])
        self.n_lines += bad
        self.n_incomplete += bad

    @classmethod
    def from_rows(cls, rows, label, paths=()):
        """A Run built from rows already in memory."""
        run = cls.__new__(cls)
        run._init(rows, label, list(paths))
        return run

    def _init(self, rows, label, paths):
        self.label, self.paths, self.members = label, paths, [label]
        self.rows = OrderedDict()
        self.n_lines, self.n_incomplete, self.n_duplicate = len(rows), 0, 0
        for row in rows:
            if not is_complete(row):
                self.n_incomplete += 1
            elif row["item_id"] in self.rows:
                self.n_duplicate += 1
            else:
                self.rows[row["item_id"]] = row
        first = next(iter(self.rows.values()), {})
        self.meta = {k: first.get(k) for k in META_FIELDS}
        if self.meta["source"] is None:
            self.meta["source"] = "runner"

    @property
    def path(self):
        return self.paths[0] if self.paths else None

    @property
    def n(self):
        return len(self.rows)

    @property
    def model(self):
        return self.meta.get("model")

    @property
    def variant(self):
        return self.meta.get("variant")

    def file_key(self):
        """Runs with the same key ran the same GGUF on the same platform, device and source."""
        m = self.meta
        return (m["platform"], m["device"], m["source"], m["model"], m["variant"], m["quant_file_sha256"])


def load_runs(paths):
    """Runs for `paths`, with labels made unique by a numeric suffix when they collide."""
    runs, seen = [], {}
    for path in paths:
        run = Run(path)
        if run.label in seen:
            seen[run.label] += 1
            run.label = f"{run.label}#{seen[run.label]}"
            run.members = [run.label]
        else:
            seen[run.label] = 1
        runs.append(run)
    return runs


def merge_runs(runs):
    """Merge runs of one GGUF (same file_key, sha256 known) whose item sets are disjoint.

    The merged run takes the shortest member label (e.g. mac-x-F16 + mac-x-F16-mc -> mac-x-F16)
    and the position of its first member. Runs that overlap stay separate (repeats).
    """
    buckets = []  # lists of runs
    for run in runs:
        target = None
        if run.meta.get("quant_file_sha256"):
            for bucket in buckets:
                if (bucket[0].file_key() == run.file_key()
                        and not any(run.rows.keys() & b.rows.keys() for b in bucket)):
                    target = bucket
                    break
        if target is None:
            buckets.append([run])
        else:
            target.append(run)
    out = []
    for bucket in buckets:
        if len(bucket) == 1:
            out.append(bucket[0])
            continue
        rows = [row for r in bucket for row in r.rows.values()]
        merged = Run.from_rows(rows, min((r.label for r in bucket), key=len),
                               [p for r in bucket for p in r.paths])
        merged.members = [m for r in bucket for m in r.members]
        merged.n_lines = sum(r.n_lines for r in bucket)
        merged.n_incomplete = sum(r.n_incomplete for r in bucket)
        merged.n_duplicate = sum(r.n_duplicate for r in bucket)
        out.append(merged)
    return out


def find_run(runs, key):
    """The run whose label, member label or file path (absolute or as given) equals `key`."""
    for run in runs:
        if key == run.label or key in run.members:
            return run
        if any(os.path.abspath(key) == os.path.abspath(p) for p in run.paths):
            return run
    raise KeyError(f"no run matches {key!r}; labels: {[r.label for r in runs]}")


# ---------------------------------------------------------------- strata

def strata(row):
    """The (kind, value) groups an item belongs to."""
    out = [("all", "all")]
    bench, cap = row.get("benchmark"), row.get("capability")
    if bench:
        out.append(("benchmark", bench))
    if cap:
        out.append(("capability", cap))
    if bench == MGSM:
        lang = row.get("language")
        out.append(("mgsm_lang", lang))
        if lang != "en":
            out.append(("mgsm_lang", "non-en"))
    return out


def _stratum_sort_key(key):
    kind, value = key
    kinds = ["all", "benchmark", "capability", "mgsm_lang"]
    orders = {"benchmark": BENCHMARK_ORDER, "capability": CAPABILITY_ORDER,
              "mgsm_lang": LANG_ORDER + ["non-en"]}
    order = orders.get(kind, [])
    pos = order.index(value) if value in order else len(order)
    return (kinds.index(kind) if kind in kinds else len(kinds), pos, str(value))


def stratum_name(key):
    kind, value = key
    if kind == "all":
        return "all"
    if kind == "mgsm_lang":
        return f"mgsm-{value}"
    return f"cap:{value}" if kind == "capability" else str(value)


def group_strata(pairs):
    """Group tokens by stratum. pairs: iterable of (row, token).

    Returns (OrderedDict{key: [tokens]} in display order, {key: display name}). A capability
    whose tokens are exactly one benchmark's tokens is dropped and named on the benchmark,
    e.g. "gsm8k (= math)".
    """
    groups = OrderedDict()
    for row, token in pairs:
        for key in strata(row):
            groups.setdefault(key, []).append(token)
    keys = sorted(groups, key=_stratum_sort_key)
    names = {k: stratum_name(k) for k in keys}
    by_set = {frozenset(groups[k]): k for k in keys if k[0] == "benchmark"}
    out = OrderedDict()
    for k in keys:
        twin = by_set.get(frozenset(groups[k])) if k[0] == "capability" else None
        if twin is not None:
            names[twin] = f"{names[twin]} (= {k[1]})"
            continue
        out[k] = groups[k]
    return out, names


def common_items(a, b):
    """item_ids both runs completed, in A's file order."""
    return [k for k in a.rows if k in b.rows]


# ---------------------------------------------------------------- pair statistics

def pair_stats(ra, rb, boot=DEFAULT_BOOT, seed=DEFAULT_SEED):
    """Paired statistics for two equal-length lists of rows on the same items."""
    n = len(ra)
    ya = np.array([r["correct"] for r in ra], dtype=int)
    yb = np.array([r["correct"] for r in rb], dtype=int)
    b = int(((ya == 1) & (yb == 0)).sum())  # A only right
    c = int(((ya == 0) & (yb == 1)).sum())  # B only right
    flips = b + c
    text_diff = np.array([x["output_text"] != y["output_text"] for x, y in zip(ra, rb)], dtype=int)
    prompt_mismatch = sum(1 for x, y in zip(ra, rb)
                          if x.get("prompt_tokens") is not None and y.get("prompt_tokens") is not None
                          and x["prompt_tokens"] != y["prompt_tokens"])
    ta = np.array([x.get("finish_reason") == "length" for x in ra], dtype=bool)
    tb = np.array([y.get("finish_reason") == "length" for y in rb], dtype=bool)
    ka, kb = int(ya.sum()), int(yb.sum())
    nan = float("nan")
    out = {
        "n": n, "k_a": ka, "k_b": kb,
        "acc_a": ka / n if n else nan, "acc_b": kb / n if n else nan,
        "acc_a_ci": wilson(ka, n), "acc_b_ci": wilson(kb, n),
        "delta": (kb - ka) / n if n else nan,
        "a_only": b, "b_only": c, "p": mcnemar_exact(b, c),
        "flips": flips, "flip_rate": flips / n if n else nan,
        "flip_wilson": wilson(flips, n),
        "text_flips": int(text_diff.sum()), "text_flip_rate": float(text_diff.mean()) if n else nan,
        "prompt_mismatch": prompt_mismatch,
        # finish_reason "length": the answer hit the max-token cap (usually unscorable).
        "trunc_a": int(ta.sum()), "trunc_b": int(tb.sum()),
        "flips_trunc": int(((ya != yb) & (ta | tb)).sum()),
    }
    if boot and n:
        flip_ind = (ya != yb).astype(int)
        out["delta_ci"] = bootstrap_mean_ci(yb - ya, boot, seed)
        out["flip_ci"] = (bootstrap_mean_ci(flip_ind, boot, seed + 1)
                          if 0 < flips < n else wilson(flips, n))
        out["text_flip_ci"] = (bootstrap_mean_ci(text_diff, boot, seed + 2)
                               if 0 < out["text_flips"] < n else wilson(out["text_flips"], n))
    else:
        out["delta_ci"] = out["flip_ci"] = out["text_flip_ci"] = (nan, nan)
    return out


def compare(a, b, boot=DEFAULT_BOOT, seed=DEFAULT_SEED):
    """OrderedDict{stratum key: pair_stats (+ "name", "p_holm")} on the common items of a and b."""
    items = common_items(a, b)
    groups, names = group_strata((a.rows[i], i) for i in items)
    result = OrderedDict()
    for key, ids in groups.items():
        s = pair_stats([a.rows[i] for i in ids], [b.rows[i] for i in ids], boot, seed)
        s["name"] = names[key]
        result[key] = s
    keys = list(result)
    for key, p in zip(keys, holm([result[k]["p"] for k in keys])):
        result[key]["p_holm"] = p
    return result


def flip_matrix(runs, min_common=1, field="flip_rate"):
    """{(label_a, label_b): (value, n_common)} for every ordered pair with >= min_common items."""
    out = {}
    for i, a in enumerate(runs):
        for j, b in enumerate(runs):
            if i == j:
                continue
            items = common_items(a, b)
            if len(items) < min_common:
                continue
            s = pair_stats([a.rows[k] for k in items], [b.rows[k] for k in items], boot=0)
            out[(a.label, b.label)] = (s[field], s["n"])
    return out


# ---------------------------------------------------------------- noise floor

def floor_summary(floor_pairs, quant_pairs, boot=DEFAULT_BOOT, seed=DEFAULT_SEED,
                  min_n=DEFAULT_MIN_COMMON, alpha=ALPHA):
    """Compare quantization flip rates with a baseline (noise) flip rate, per stratum.

    floor_pairs, quant_pairs: lists of (Run, Run). The floor of a stratum pools the flips and
    items of all floor pairs (Wilson 95% CI). For each quantization pair and stratum:
    - paired test: on the items the quantization pair shares with the floor pair of largest
      overlap, an exact McNemar test of "flips only under quantization" against "flips only
      in the floor pair", Holm-adjusted over the strata of that quantization pair;
    - verdict: "floor n too small" when the floor has < min_n items in the stratum; otherwise
      the paired test decides when it has >= min_n shared items ("above floor" / "below floor"
      at Holm p < alpha, else "within floor"); otherwise a conservative CI rule ("above floor"
      when the quantization CI lies entirely above the floor CI).
    Returns (floor_stats, names, rows).
    """
    floor_tokens, flags = [], []
    for idx, (a, b) in enumerate(floor_pairs):
        items = common_items(a, b)
        f = {i: int(a.rows[i]["correct"] != b.rows[i]["correct"]) for i in items}
        flags.append(((a.label, b.label), f))
        floor_tokens += [(a.rows[i], (idx, i)) for i in items]
    groups, names = group_strata(floor_tokens)
    floor_stats = OrderedDict()
    for key, tokens in groups.items():
        n = len(tokens)
        k = sum(flags[idx][1][i] for idx, i in tokens)
        floor_stats[key] = {"flips": k, "n": n, "rate": k / n, "ci": wilson(k, n)}

    rows = []
    for a, b in quant_pairs:
        stats = compare(a, b, boot, seed)
        q_items = common_items(a, b)
        q_groups, _ = group_strata((a.rows[i], i) for i in q_items)
        entries = []
        for key, s in stats.items():
            fl = floor_stats.get(key)
            entry = {"pair": (a.label, b.label), "stratum": key, "name": s["name"], "stats": s, "floor": fl}
            if fl:
                entry["ratio"] = s["flip_rate"] / fl["rate"] if fl["rate"] > 0 else float("inf")  # replaced if paired
            best = None
            for label, f in flags:
                shared = [i for i in q_groups.get(key, []) if i in f]
                if shared and (best is None or len(shared) > len(best[1])):
                    best = (label, shared, f)
            if best:
                label, shared, f = best
                q_only = sum(1 for i in shared if a.rows[i]["correct"] != b.rows[i]["correct"] and not f[i])
                f_only = sum(1 for i in shared if f[i] and a.rows[i]["correct"] == b.rows[i]["correct"])
                both = sum(1 for i in shared if f[i] and a.rows[i]["correct"] != b.rows[i]["correct"])
                n_sh = len(shared)
                entry["paired"] = {"floor_pair": label, "n": n_sh, "quant_only": q_only, "floor_only": f_only,
                                   "both": both, "quant_rate": (q_only + both) / n_sh,
                                   "floor_rate": (f_only + both) / n_sh, "p": mcnemar_exact(q_only, f_only)}
                # On shared items the two rates describe the same items, so their ratio is like for like.
                fr = entry["paired"]["floor_rate"]
                entry["ratio"] = entry["paired"]["quant_rate"] / fr if fr > 0 else float("inf")
            entries.append(entry)
        paired = [e for e in entries if "paired" in e]
        for e, p in zip(paired, holm([e["paired"]["p"] for e in paired])):
            e["paired"]["p_holm"] = p
        for e in entries:
            s, fl, pr = e["stats"], e["floor"], e.get("paired")
            if not fl:
                e["verdict"] = "no floor"
            elif fl["n"] < min_n:
                e["verdict"] = "floor n too small"
            elif pr and pr["n"] >= min_n:
                if pr["p_holm"] < alpha:
                    e["verdict"] = "above floor" if pr["quant_only"] > pr["floor_only"] else "below floor"
                else:
                    e["verdict"] = "within floor"
            elif s["flip_ci"][0] > fl["ci"][1]:
                e["verdict"] = "above floor (CI rule)"
            elif s["flip_ci"][1] < fl["ci"][0]:
                e["verdict"] = "below floor (CI rule)"
            else:
                e["verdict"] = "within floor (CI rule)"
        rows += entries
    return floor_stats, names, rows


# ---------------------------------------------------------------- bits

def load_sizes(path, model=SIZES_MODEL, f16_mib=F16_MIB):
    """{(model, variant): effective bits per weight} from a CSV with columns tag,size_mib (kld.csv).

    Effective BPW = 16 * size / size(F16): it counts every byte of the file, including the
    token embedding kept at Q6_K, so it is higher than the nominal bit-width.
    """
    out = {(model, "F16"): 16.0}
    with open(path, encoding="utf-8") as f:
        for row in csv.DictReader(f):
            out[(model, row["tag"])] = 16.0 * float(row["size_mib"]) / f16_mib
    return out


def bits_of(run, sizes=None):
    """(effective BPW or None, nominal bits or None) for a run."""
    eff = sizes.get((run.model, run.variant)) if sizes else None
    nominal = run.meta.get("bits")
    return eff, (float(nominal) if nominal is not None else None)


def accuracy_table(runs, sizes=None, min_coverage=DEFAULT_MIN_COVERAGE):
    """{(model, platform): (sorted runs, OrderedDict{stratum: (n_common, {label: (k, n)}, name, partial)})}.

    Per stratum the runs are taken largest first, and each joins the common item set unless it
    would shrink that set below `min_coverage` of the stratum's items (the union over the group);
    the joined runs are all scored on the same items. A run left out (a file still being written,
    or a maths-only run in the "all" column) would otherwise shrink, or empty, the column for every
    run; it is scored on its own items instead, its label is in `partial`, and its cell is not
    comparable with the rest of the column. min_coverage=0 gives the strict intersection.
    """
    by_group = OrderedDict()
    for run in runs:
        by_group.setdefault((run.model, run.meta["platform"]), []).append(run)
    out = OrderedDict()
    for group_key, group in by_group.items():
        group = sorted(group, key=lambda r: (-((bits_of(r, sizes)[0] or bits_of(r, sizes)[1]) or 0), r.label))
        per_run = {}
        for run in group:
            d = {}
            for item, row in run.rows.items():
                for key in strata(row):
                    d.setdefault(key, set()).add(item)
            per_run[run.label] = d
        keys = sorted({k for d in per_run.values() for k in d}, key=_stratum_sort_key)
        union = {k: frozenset().union(*(per_run[r.label].get(k, set()) for r in group)) for k in keys}
        common = {}
        for key in keys:
            having = sorted((r for r in group if key in per_run[r.label]),
                            key=lambda r: (-len(per_run[r.label][key]), r.label))
            # Greedy, largest run first: a run joins the common set unless it would shrink it below
            # min_coverage of the union (a run with the same items never shrinks it).
            items, full = set(per_run[having[0].label][key]), [having[0]]
            for r in having[1:]:
                new = items & per_run[r.label][key]
                if len(new) == len(items) or len(new) >= min_coverage * len(union[key]):
                    items = new
                    full.append(r)
            common[key] = (having, full, items)
        # Drop capabilities that coincide with a benchmark: same items in the union of all runs, so a
        # partly finished run cannot make "commonsense" look like "arc_challenge".
        by_set = {union[k]: k for k in keys if k[0] == "benchmark"}
        names = {k: stratum_name(k) for k in keys}
        table = OrderedDict()
        for key in keys:
            having, full, items = common[key]
            twin = by_set.get(union[key]) if key[0] == "capability" else None
            if twin is not None:
                names[twin] = f"{names[twin]} (= {key[1]})"
                continue
            partial = frozenset(r.label for r in having if r not in full)
            cells = {}
            for r in having:
                own = items if r.label not in partial else per_run[r.label][key]
                cells[r.label] = (sum(r.rows[i]["correct"] for i in own), len(own))
            table[key] = (len(items), cells, partial)
        out[group_key] = (group, OrderedDict((k, (v[0], v[1], names[k], v[2])) for k, v in table.items()))
    return out


# ---------------------------------------------------------------- markdown

def pct(x, digits=1):
    return "–" if x is None or (isinstance(x, float) and math.isnan(x)) else f"{100 * x:.{digits}f}"


def ci(pair, digits=1):
    lo, hi = pair
    return f"[{pct(lo, digits)}, {pct(hi, digits)}]"


def fmt_p(p):
    if p < 0.0001:
        return "<0.0001"
    return f"{p:.4f}" if p < 0.01 else f"{p:.3f}"


def fmt_bits(x):
    return "–" if x is None else f"{x:.2f}"


def md_table(header, rows):
    lines = ["| " + " | ".join(header) + " |", "|" + "|".join("---" for _ in header) + "|"]
    lines += ["| " + " | ".join(str(c) for c in row) + " |" for row in rows]
    return "\n".join(lines)


def runs_section(runs, sizes):
    rows = []
    for r in runs:
        eff, nominal = bits_of(r, sizes)
        sha = (r.meta.get("quant_file_sha256") or "")[:12]
        out_tok = [row["output_tokens"] for row in r.rows.values() if isinstance(row.get("output_tokens"), int)]
        length = sum(1 for row in r.rows.values() if row.get("finish_reason") == "length")
        rows.append([r.label, " + ".join(r.members) if len(r.members) > 1 else "", r.meta["platform"],
                     r.meta["device"], r.meta["source"], r.model, r.variant, fmt_bits(eff), fmt_bits(nominal), sha,
                     r.n, r.n_incomplete, r.n_duplicate, f"{mean(out_tok):.0f}" if out_tok else "–",
                     f"{pct(length / r.n)}" if r.n else "–"])
    return md_table(["run", "merged from", "platform", "device", "source", "model", "variant", "eff. BPW",
                     "nominal bits", "sha256[:12]", "complete rows", "skipped lines", "duplicates",
                     "mean output tokens", "% hit max tokens"], rows)


def same_file_section(runs):
    """GGUFs (sha256) that appear in more than one run."""
    by_sha = OrderedDict()
    for r in runs:
        sha = r.meta.get("quant_file_sha256")
        if sha:
            by_sha.setdefault(sha, []).append(r)
    lines = [f"- `{sha[:12]}` ({group[0].model} {group[0].variant}): "
             + ", ".join(f"{r.label} ({r.meta['platform']}/{r.meta['source']}, n={r.n})" for r in group)
             for sha, group in by_sha.items() if len(group) > 1]
    return "\n".join(lines) if lines else "- none"


def pair_table(stats):
    rows = []
    for key, s in stats.items():
        rows.append([s["name"], s["n"], f"{pct(s['acc_a'])} {ci(s['acc_a_ci'])}",
                     f"{pct(s['acc_b'])} {ci(s['acc_b_ci'])}", f"{100 * s['delta']:+.1f} {ci(s['delta_ci'])}",
                     s["a_only"], s["b_only"], fmt_p(s["p"]), fmt_p(s["p_holm"]),
                     f"{pct(s['flip_rate'])} {ci(s['flip_ci'])}", pct(s["text_flip_rate"]),
                     f"{pct(s['trunc_a'] / s['n'], 0)} / {pct(s['trunc_b'] / s['n'], 0)}",
                     f"{s['flips_trunc']}/{s['flips']}"])
    return md_table(["stratum", "n", "acc A % [95% CI]", "acc B % [95% CI]", "B - A pp [95% CI]",
                     "A only", "B only", "McNemar p", "Holm p", "flip % [95% CI]", "text flip %",
                     "hit max tokens A / B %", "flips with a capped side"], rows)


def accuracy_section(runs, sizes, min_coverage=DEFAULT_MIN_COVERAGE):
    parts = []
    for (model, platform), (group, table) in accuracy_table(runs, sizes, min_coverage).items():
        keys = list(table)
        header = ["run", "eff. BPW", "nominal"] + [f"{table[k][2]} (n={table[k][0]})" for k in keys]
        rows, any_partial = [], False
        for r in group:
            eff, nominal = bits_of(r, sizes)
            cells = []
            for k in keys:
                cell = table[k][1].get(r.label)
                if cell is None or cell[1] == 0:
                    cells.append("–")
                else:
                    kk, nn = cell
                    mark = ""
                    if r.label in table[k][3]:
                        mark, any_partial = f" (own n={nn}†)", True
                    cells.append(f"{pct(kk / nn)} {ci(wilson(kk, nn), 0)}{mark}")
            rows.append([r.label, fmt_bits(eff), fmt_bits(nominal)] + cells)
        part = f"#### {model} on {platform}\n\n" + md_table(header, rows)
        if any_partial:
            part += (f"\n\n† Adding the run would have cut the column below {100 * min_coverage:.0f}% of its items "
                     "(a file still being written, or a run without that item type), so it is scored on its own "
                     "items and is not comparable with the rest of the column.")
        parts.append(part)
    return "\n\n".join(parts)


def parity_section(pairs):
    rows = []
    for a, b in pairs:
        items = common_items(a, b)
        s = pair_stats([a.rows[i] for i in items], [b.rows[i] for i in items], boot=0)
        tok_mismatch = sum(1 for i in items if a.rows[i].get("output_tokens") != b.rows[i].get("output_tokens"))
        rows.append([a.label, b.label, s["n"], f"{s['text_flips']} (≤{pct(wilson(s['text_flips'], s['n'])[1])})",
                     f"{s['flips']} (≤{pct(s['flip_wilson'][1])})", f"{s['a_only']}/{s['b_only']}",
                     s["prompt_mismatch"], tok_mismatch,
                     "identical" if s["text_flips"] == 0 and tok_mismatch == 0 else "differs"])
    return md_table(["A", "B", "common items", "text flips (Wilson upper %)", "correctness flips (Wilson upper %)",
                     "A only / B only", "prompt-token mismatches", "output-token mismatches", "verdict"], rows)


def floor_section(floor_pairs, quant_pairs, boot, seed, min_n):
    floor_stats, names, rows = floor_summary(floor_pairs, quant_pairs, boot, seed, min_n)
    out = ["Floor pairs: " + "; ".join(f"{a.label} vs {b.label} (n={len(common_items(a, b))})"
                                       for a, b in floor_pairs), ""]
    out.append(md_table(["stratum", "floor flips / n", "floor flip % [Wilson 95% CI]"],
                        [[names[k], f"{v['flips']}/{v['n']}", f"{pct(v['rate'])} {ci(v['ci'])}"]
                         for k, v in floor_stats.items()]))
    out.append("")
    table = []
    for e in rows:
        s, fl, pr = e["stats"], e["floor"], e.get("paired")
        ratio = e.get("ratio")
        table.append([f"{e['pair'][0]} vs {e['pair'][1]}", e["name"], s["n"],
                      f"{pct(s['flip_rate'])} {ci(s['flip_ci'])}",
                      f"{100 * s['delta']:+.1f} (p={fmt_p(s['p'])})",
                      pr["n"] if pr else "–",
                      f"{pct(pr['quant_rate'])} / {pct(pr['floor_rate'])}" if pr else "–",
                      f"{ratio:.2f}" if pr and ratio is not None and math.isfinite(ratio) else "–",
                      (f"{pr['quant_only']}/{pr['floor_only']}; p={fmt_p(pr['p'])}, Holm {fmt_p(pr['p_holm'])}"
                       if pr else "–"),
                      e["verdict"]])
    out.append(md_table(["quant pair", "stratum", "n", "quant flip % [95% CI]", "acc change pp (McNemar p)",
                         "shared items", "flip % quant / floor (shared)", "ratio",
                         "quant-only / floor-only flips (paired)", "verdict"], table))
    return "\n".join(out)


def matrix_section(runs, min_common, field):
    m = flip_matrix(runs, min_common, field)
    labels = [r.label for r in runs if any(k[0] == r.label for k in m)]
    idx = {lab: i + 1 for i, lab in enumerate(labels)}
    rows = []
    for a in labels:
        row = [f"[{idx[a]}] {a}"]
        for b in labels:
            if a == b:
                row.append("·")
            elif (a, b) in m:
                v, n = m[(a, b)]
                row.append(f"{pct(v, 0)} ({n})")
            else:
                row.append("–")
        rows.append(row)
    return md_table(["run"] + [f"[{idx[lab]}]" for lab in labels], rows)


def build_report(runs, baseline=None, floor_pairs=None, quant_pairs=(), parity_pairs=(), sizes=None,
                 boot=DEFAULT_BOOT, seed=DEFAULT_SEED, min_common=DEFAULT_MIN_COMMON,
                 min_coverage=DEFAULT_MIN_COVERAGE):
    """The markdown report. floor_pairs: {name: [(Run, Run)]} or a list of pairs (one floor)."""
    now = datetime.datetime.now().strftime("%Y-%m-%d %H:%M")
    out = [f"# Paired-item flip report ({now})", "",
           "Generated by `python -m bench.flips report`. Every comparison uses only the items both runs "
           "completed; n is the number of items compared. Accuracy CIs are Wilson 95%; flip-rate and "
           f"accuracy-difference CIs are percentile bootstrap 95% over items ({boot} resamples, seed {seed}), "
           "replaced by Wilson when the bootstrap is degenerate (0 or n flips). McNemar p is exact two-sided; "
           "Holm p is adjusted over the strata of one comparison. 'Effective BPW' is 16 x file size / F16 "
           "file size (it includes the Q6_K token embedding); 'nominal' is the bits field of the rows.", "",
           "## Runs", "", runs_section(runs, sizes), "",
           "GGUFs (sha256) used by more than one run:", "", same_file_section(runs), "",
           "## Accuracy vs bits (items common to the runs in each column, Wilson 95% CI)", "",
           accuracy_section(runs, sizes, min_coverage), ""]
    if baseline is not None:
        out += [f"## Paired comparisons against {baseline.label}", ""]
        for other in runs:
            if other is baseline or other.model != baseline.model:
                continue
            if len(common_items(baseline, other)) < min_common:
                continue
            out += [f"### A = {baseline.label}, B = {other.label}", "",
                    pair_table(compare(baseline, other, boot, seed)), ""]
    if parity_pairs:
        out += ["## Same-file pairs (app vs llama-server parity, same-device repeats, cross-platform)", "",
                "Text flips are items whose output_text differs; the Wilson 95% upper bound (%) is in brackets. "
                "Prompt-token mismatches flag pairs whose prompts were not identical.", "",
                parity_section(parity_pairs), ""]
    if isinstance(floor_pairs, dict):
        named = list(floor_pairs.items())
    else:
        named = [("floor", list(floor_pairs or []))]
    for name, pairs in named:
        if not (pairs and quant_pairs):
            continue
        out += [f"## Noise floor: {name}", "",
                "The floor pools the correctness flips of the floor pairs (Wilson 95% CI). The paired column "
                "counts, on items the quantization pair shares with the floor pair, items that flip only under "
                "quantization against items that flip only in the floor pair (exact McNemar, Holm-adjusted over "
                f"the strata of the quantization pair). Verdicts: 'floor n too small' below {min_common} floor "
                f"items; otherwise the paired test at Holm p < {ALPHA} when it has at least {min_common} shared "
                "items; otherwise the conservative CI rule (quantization CI entirely above the floor CI).", "",
                floor_section(pairs, quant_pairs, boot, seed, min_common), ""]
    out += [f"## Correctness-flip matrix (% of common items, n in brackets; pairs with < {min_common} "
            "common items omitted)", "", matrix_section(runs, min_common, "flip_rate"), "",
            "## Text-flip matrix (% of common items whose output_text differs)", "",
            matrix_section(runs, min_common, "text_flip_rate"), ""]
    return "\n".join(out)


# ---------------------------------------------------------------- CLI

def _pairs(runs, specs):
    out = []
    for spec in specs or []:
        a, sep, b = spec.partition(",")
        if not sep:
            raise SystemExit(f"pair must be A,B: {spec!r}")
        out.append((find_run(runs, a.strip()), find_run(runs, b.strip())))
    return out


def main(argv=None):
    p = argparse.ArgumentParser(prog="python -m bench.flips", description=__doc__.split("\n")[0])
    sub = p.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("report", help="write a markdown report")
    r.add_argument("files", nargs="+")
    r.add_argument("--baseline", help="reference run (path or label) for detailed paired tables")
    r.add_argument("--floor", action="append", metavar="[NAME=]A,B",
                   help="baseline-vs-baseline pair (repeatable); pairs with the same NAME are pooled into one "
                        "floor, and each NAME gets its own section")
    r.add_argument("--quant", action="append", metavar="A,B",
                   help="quantization pair (repeatable); default with --baseline: baseline vs every other "
                        "run of the same model and platform")
    r.add_argument("--parity", action="append", metavar="A,B",
                   help="same-file pair: app vs reference, a repeat, or two platforms (repeatable)")
    r.add_argument("--sizes", help="CSV with tag,size_mib (results/quant/kld.csv) for effective BPW")
    r.add_argument("--sizes-model", default=SIZES_MODEL, help="model the --sizes CSV describes")
    r.add_argument("--no-merge", action="store_true", help="keep every file as its own run")
    r.add_argument("--boot", type=int, default=DEFAULT_BOOT)
    r.add_argument("--seed", type=int, default=DEFAULT_SEED)
    r.add_argument("--min-common", type=int, default=DEFAULT_MIN_COMMON)
    r.add_argument("--min-coverage", type=float, default=DEFAULT_MIN_COVERAGE,
                   help="accuracy table: share of a column's items the common set must keep when a run joins it")
    r.add_argument("--out", required=True)
    args = p.parse_args(argv)

    paths = list(dict.fromkeys(os.path.abspath(f) for f in args.files))
    if args.baseline and os.path.exists(args.baseline) and os.path.abspath(args.baseline) not in paths:
        paths.insert(0, os.path.abspath(args.baseline))
    runs = load_runs(paths)
    if not args.no_merge:
        runs = merge_runs(runs)
    baseline = find_run(runs, args.baseline) if args.baseline else None
    floor_pairs = OrderedDict()
    for spec in args.floor or []:
        name, sep, rest = spec.partition("=")
        if not sep:
            name, rest = "floor", spec
        floor_pairs.setdefault(name, []).extend(_pairs(runs, [rest]))
    quant_pairs = _pairs(runs, args.quant)
    if baseline is not None and not quant_pairs:
        quant_pairs = [(baseline, x) for x in runs if x is not baseline and x.model == baseline.model
                       and x.meta["platform"] == baseline.meta["platform"]
                       and len(common_items(baseline, x)) >= args.min_common]
    sizes = load_sizes(args.sizes, args.sizes_model) if args.sizes else None
    report = build_report(runs, baseline, floor_pairs, quant_pairs, _pairs(runs, args.parity), sizes,
                          args.boot, args.seed, args.min_common, args.min_coverage)
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    with open(args.out, "w", encoding="utf-8") as f:
        f.write(report)
    for run in runs:
        print(f"{run.label}: {run.n} complete rows ({run.n_incomplete} skipped, {run.n_duplicate} duplicates)"
              + (f" merged from {', '.join(run.members)}" if len(run.members) > 1 else ""), file=sys.stderr)
    print(f"wrote {args.out}", file=sys.stderr)


if __name__ == "__main__":
    main()
