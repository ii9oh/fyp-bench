#!/usr/bin/env python3
"""RQ4 analysis, pre-registered in results/analysis/rq4/RQ4_PROTOCOL.md §7 (frozen 2026-12-10, before judging).

Run from fyp-bench/ with
    ~/myenv/bin/python3 scripts/analysis/rq4/analyse.py --judge2-model claude-sonnet-5-5

Inputs (all under results/analysis/rq4/ unless overridden):
  private/key.jsonl          unblinding key written by sample.py (model, version, item, auto scores, weights)
  judge1/*.jsonl             judge-1 outputs, one JSON object per oid (format: judge_prompt.txt)
  judge2/*.jsonl             judge-2 outputs (subset), same format
  researcher_sheet.csv       researcher scores (scored by the student 2026-12-14, correctness only; empty = not scored)
Outputs: results/analysis/rq4/out/*.csv, out/rq4_results.json and out/RQ4_RESULTS_DRAFT.md (numbers only; the
write-up is results/analysis/rq4/RQ4_ANALYSIS.md).

History:
  2026-12-10 skeleton written before judging, tested on synthetic judge files in /tmp only.
  2026-12-10 completed after judging (analysis agent). Changes against the skeleton, none of which changes a
  pre-registered statistic: (1) every bootstrap uses the protocol's 10,000 resamples (the skeleton used 2,000 for
  κ CIs); (2) §7.1 skip table and >5 % flag added (was missing); (3) §7.8 weighted rates added (were missing) and
  the 'broad' exaggeration count now includes c = 2 as defined (the skeleton counted c = 1 only under 'broad');
  (4) §7.7 pooled D also for the two secondary contrasts, pooled Δ_auto / Δ_judge with CIs; (5) §7.9 pooled D CI
  per automatic rule (needed for the pre-set reading); (6) §7.10 population = items every available version of
  the model completed (the skeleton used each run's own items); (7) judge-2 model id can be supplied with
  --judge2-model when the judge files do not record it (they do not: see RQ4_PROTOCOL.md §10);
  (8) EXPLORATORY additions, labelled as such in every output: κ CIs per version and per model, the gap split into
  a correctness part (auto − c2) and a fluency part (c2 − acceptable), H1/H2 with judge correctness = 2 as the
  outcome, and H1/H2 without the four items whose reference answer conflicts with the question text.
  2026-12-10 W2 fix pass (EXPLORATORY only; no pre-registered statistic or existing output changes): H1/H2 under
  two uniform readings of rule a (rule_a_sensitivity; files *_EXPLORATORY_rule_a_{lenient,strict}.csv and
  rule_a_sensitivity_EXPLORATORY_changed.csv). Also, fixed before any researcher score existed: researcher-vs-judge
  agreement is repeated without the 2 sheet outputs exposed in a first draft of RQ4_ANALYSIS.md §11
  (private/W2_handcheck_replaced_oids.txt; files agreement_researcher_vs_judge{1,2}_SENSITIVITY_excl_2_exposed.csv,
  written only once the sheet has scores).
  2026-12-10 W2 second fix pass, before any researcher score existed (RQ4_PROTOCOL.md §10): (a) load_researcher
  now applies explicit skip-column rules (skip = yes with both scores filled -> warned, both treated as skipped;
  a non-'yes' skip value -> warned, read as yes; an empty score cell without skip -> warned); (b) researcher-vs-
  judge agreement is repeated without the DEFECTIVE_REF_ITEMS rows (3 gsm8k-403 sheet outputs; files
  agreement_researcher_vs_judge{1,2}_SENSITIVITY_excl_defective_refs.csv, written only once the sheet has scores).
  No judge output and no existing output value changes.
  2026-12-14, AFTER the researcher scores existed (RQ4_PROTOCOL.md §10): the researcher scored correctness only;
  fluency was excluded by the researcher's decision (not rated independently of correctness), so every sheet row
  has correctness filled, fluency empty and skip = yes. load_researcher was NOT changed: such a row already keeps
  correctness and reads fluency as None (no 'acceptable' label, no fluency statistic). EXPLORATORY addition, not
  pre-registered, labelled in the file names: researcher_vs_auto() (auto correct vs researcher correctness = 2, κ
  with bootstrap CI, confusion table, the same two sensitivity subsets; and descriptive per-version shares on the
  80 outputs: EXPLORATORY_researcher_vs_auto{,_confusion}.csv, EXPLORATORY_researcher_subset_accuracy_by_version.csv).
  No pre-registered statistic, decision rule or existing output value changes.

Read-only over results/quant, data/items; writes only inside --out (default results/analysis/rq4/out/).
"""
import argparse
import collections
import csv
import glob
import json
import math
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, "..", "..", ".."))
sys.path.insert(0, os.path.join(ROOT, "scripts", "analysis", "final"))
sys.path.insert(0, ROOT)
import common as C  # noqa: E402  (cohens_kappa, mcnemar, holm, wilson, items, runs)
from bench import score as S  # noqa: E402

RQ4 = os.path.join(ROOT, "results", "analysis", "rq4")
SEED = 20261210
BOOT = 10000
VERSIONS = ["ANCHOR", "Q4_K_M", "Q4_K_M-imml", "Q2_K-imml"]
VARIANTS = ["Q4_K_M", "Q4_K_M-imml", "Q2_K-imml"]
LOW, MID = "Q2_K-imml", "Q4_K_M-imml"
AUTO_RULES = ["lenient", "strict", "capped_wrong"]  # key fields auto_correct, auto_strict, auto_capped_wrong
AUTO_FIELD = {"lenient": "auto_correct", "strict": "auto_strict", "capped_wrong": "auto_capped_wrong"}
KAPPA_THRESHOLD = 0.60  # protocol §7.3, pre-set
SKIP_FLAG = 0.05  # protocol §7.1
# EXPLORATORY (post hoc, found while validating the judge files): items whose reference answer conflicts with the
# question text as given to the models. gsm8k-403: 'reduces ... by 5 hours' gives 0.9 kW × 5 h × 30 = 135 kWh saved,
# the reference 81 = 0.9 × 3 × 30. mgsm-zh-63: the Chinese text says 每年 (per year); the English source and the
# reference 1596 use $140 per month. mgsm-ja-66: the Japanese text says one coach per school (コーチも1人); the source
# and the reference 48 use one coach per team. mgsm-th-88: the Thai text drops 'combined'; the reference 8000 needs it.
DEFECTIVE_REF_ITEMS = ("gsm8k-403", "mgsm-zh-63", "mgsm-ja-66", "mgsm-th-88")
WARN = []
# EXPLORATORY (W2 fix pass, 2026-12-10; post hoc): rule a ("committed final answer") was applied inconsistently by
# judge 1 to outputs without a 'Final answer: <number>' line (literal placeholder 'Final answer: N', or cut off at the
# cap / at the word 'Final'). Two uniform readings are applied to judge-1 correctness and H1/H2 are re-estimated.
# Only correctness changes; fluency and every other label stay as judge 1 gave them. Defective-reference items are
# left as given (they are a separate issue). See rule_a_sensitivity().


def warn(msg):
    WARN.append(msg)
    print("WARNING:", msg, file=sys.stderr)


# ============================================================ loading and validation

def load_key(path):
    rows = [json.loads(l) for l in open(path, encoding="utf-8") if l.strip()]
    header, rows = rows[0], rows[1:]
    present = [r for r in rows if r.get("oid")]
    missing = [r for r in rows if not r.get("oid")]
    for r in present:
        r["vkey"] = "ANCHOR" if r["version"] == C.ANCHOR[r["model"]] else r["version"]
    return header, {r["oid"]: r for r in present}, missing


def _score(x):
    if isinstance(x, bool):
        raise ValueError(f"invalid score {x!r}")
    if x in (0, 1, 2):
        return int(x)
    if isinstance(x, str) and x.strip().lower() == "skip":
        return None
    if isinstance(x, str) and x.strip() in ("0", "1", "2"):
        return int(x.strip())
    raise ValueError(f"invalid score {x!r}")


def load_judge(dirpath, expected_oids, name, recorded_model=None):
    """oid -> dict(c, f, cfa, cut_off, wrong_language, judge_model). Validates coverage and duplicates.
    recorded_model: model id to use when a line has no judge_model (recorded by the orchestrator, not self-reported)."""
    out = {}
    files = sorted(glob.glob(os.path.join(dirpath, "*.jsonl")))
    n_no_model = 0
    for p in files:
        for ln, line in enumerate(open(p, encoding="utf-8"), 1):
            if not line.strip():
                continue
            o = json.loads(line)
            oid = o["oid"]
            if oid in out:
                raise ValueError(f"{name}: oid {oid} scored twice ({p}:{ln})")
            if oid not in expected_oids:
                raise ValueError(f"{name}: unknown oid {oid} ({p}:{ln})")
            jm = o.get("judge_model")
            if not jm:
                n_no_model += 1
                jm = recorded_model
            out[oid] = dict(c=_score(o["correctness"]), f=_score(o["fluency"]),
                            cfa=o.get("committed_final_answer", o.get("final_answer_extracted")),
                            cut_off=(bool(o["cut_off"]) if "cut_off" in o else None),
                            wrong_language=bool(o.get("wrong_language")), judge_model=jm,
                            source=os.path.relpath(p, ROOT))
    miss = set(expected_oids) - set(out)
    if not files:
        warn(f"{name}: no files in {dirpath} — PENDING")
    elif miss:
        warn(f"{name}: {len(miss)} of {len(expected_oids)} expected oids not scored")
    if n_no_model:
        warn(f"{name}: {n_no_model} lines have no judge_model field; model id "
             f"{recorded_model!r} taken from the orchestrator record (not self-reported)")
    models = collections.Counter(v["judge_model"] for v in out.values())
    if len(models) > 1:
        warn(f"{name}: more than one judge_model value: {dict(models)}")
    return out, dict(models)


def load_researcher(path):
    """oid -> dict(c, f) from the researcher sheet; rows with no score and no skip are 'not scored'."""
    out, n_rows = {}, 0
    with open(path, encoding="utf-8-sig", newline="") as f:
        for r in csv.DictReader(f):
            n_rows += 1
            c, fl, sk = r["correctness"].strip(), r["fluency"].strip(), r["skip"].strip().lower()
            if not c and not fl and not sk:
                continue
            # Skip-column rules, fixed on 2026-12-10 before any researcher score existed (RQ4_PROTOCOL.md §10):
            # skip = 'yes' marks a score cell left empty on purpose. A row with skip = 'yes' and BOTH score cells
            # filled is ambiguous (which score was meant to be skipped is unknown): it is warned about and both of
            # its scores are treated as skipped (None). Any skip value other than empty or 'yes' (e.g. 'no') stops
            # the analysis with an error naming the row, so that the sheet is corrected (W2 third fix pass; before
            # this, such values were read as 'yes', which could silently drop a scored row). An empty score cell
            # with an empty skip cell is warned about and treated as not scored. A score that is not one of the
            # integers 0, 1, 2 stops the analysis with an error naming the row.
            if sk and sk != "yes":
                raise ValueError(f"researcher sheet: row {r['oid']}: skip = {r['skip']!r}; only an empty cell or "
                                 "'yes' is allowed. Leave skip empty for scored rows; correct the sheet and re-run.")
            if sk and c and fl:
                warn(f"researcher sheet: row {r['oid']}: skip = yes but both correctness and fluency are filled; "
                     "both treated as skipped (ambiguous entry)")
                c, fl = "", ""
            elif not sk and (not c or not fl):
                warn(f"researcher sheet: row {r['oid']}: a score cell is empty but skip is not 'yes'; "
                     "the empty cell is treated as not scored")

            def _cell(v, col, oid=r["oid"]):
                if not v:
                    return None
                if v not in ("0", "1", "2"):
                    raise ValueError(f"researcher sheet: row {oid}: {col} = {v!r}; only 0, 1, 2 or empty is "
                                     "allowed. Correct the sheet and re-run.")
                return int(v)

            out[r["oid"]] = dict(c=_cell(c, "correctness"), f=_cell(fl, "fluency"), skip=bool(sk),
                                 cut_off=None, wrong_language=None)
            for v in (out[r["oid"]]["c"], out[r["oid"]]["f"]):
                if v is not None and v not in (0, 1, 2):
                    raise ValueError(f"researcher sheet: invalid score in row {r['oid']}")
    if not out:
        warn("researcher sheet: no scores yet — PENDING (to be scored by the student personally)")
    elif len(out) < n_rows:
        warn(f"researcher sheet: only {len(out)} of {n_rows} rows scored or skipped")
    return out, n_rows


def load_exposed(path):
    """oids listed (first token of lines starting with 'o') in the private exposure record; empty set if absent."""
    if not os.path.exists(path):
        return set()
    return {ln.split()[0] for ln in open(path, encoding="utf-8") if ln.startswith("o") and len(ln.split()[0]) == 13}


def acceptable(j):
    """Derived label: correctness 2 AND fluency >= 1. None if correctness or fluency was skipped."""
    if j is None or j["c"] is None or j["f"] is None:
        return None
    return int(j["c"] == 2 and j["f"] >= 1)


def num(x):
    if x is None:
        return None
    try:
        return S._to_number(S.normalise_digits(str(x)).replace("$", "").replace(",", "").strip())
    except Exception:
        return None


# ============================================================ statistics helpers

def kappa(x, y):
    return C.cohens_kappa(x, y) if x else float("nan")


def weighted_kappa(x, y, cats=(0, 1, 2), kind="quadratic"):
    """Weighted Cohen's κ for ordinal labels (linear or quadratic disagreement weights)."""
    if not x:
        return float("nan")
    k = len(cats)
    idx = {c: i for i, c in enumerate(cats)}
    O = np.zeros((k, k))
    for a, b in zip(x, y):
        O[idx[a], idx[b]] += 1
    O /= O.sum()
    E = np.outer(O.sum(1), O.sum(0))
    W = np.array([[((i - j) / (k - 1)) ** (2 if kind == "quadratic" else 1) for j in range(k)] for i in range(k)])
    den = (W * E).sum()
    return float("nan") if den == 0 else float(1 - (W * O).sum() / den)


def boot_ci(stat_fn, groups, boot=None, seed=SEED):
    """Percentile 95 % CI. groups = list of lists of units (resampled with replacement within each group);
    stat_fn(list_of_units) -> float. Returns (lo, hi, n_finite)."""
    boot = BOOT if boot is None else boot
    rng = np.random.default_rng(seed)
    vals = []
    for _ in range(boot):
        sample = []
        for g in groups:
            if g:
                sample.extend(g[i] for i in rng.integers(0, len(g), len(g)))
        v = stat_fn(sample)
        if v is not None and not (isinstance(v, float) and math.isnan(v)):
            vals.append(v)
    if not vals:
        return float("nan"), float("nan"), 0
    return float(np.quantile(vals, 0.025)), float(np.quantile(vals, 0.975)), len(vals)


def write_csv(path, rows):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    if not rows:
        open(path, "w").close()
        return
    fields = list(dict.fromkeys(k for r in rows for k in r))
    with open(path, "w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        w.writerows(rows)


def fmt(x, pct=False, nd=1):
    if x is None or (isinstance(x, float) and math.isnan(x)):
        return "n/a"
    return f"{100 * x:+.{nd}f}" if pct == "signed" else (f"{100 * x:.{nd}f}" if pct else f"{x:.3f}")


# ============================================================ item-level structure for weighted estimates

def build_items(key, j1, exclude_items=()):
    """model -> list of item units. A unit = dict(item_id, cell, substratum, w, out={vkey: output-dict}).
    Each output-dict holds auto scores and the judge-1 labels (None when skipped / not scored)."""
    per = collections.defaultdict(dict)
    for oid, k in key.items():
        if k["item_id"] in exclude_items:
            continue
        u = per[k["model"]].setdefault(k["item_id"], dict(item_id=k["item_id"], cell=(k["benchmark"], k["language"]),
                                                          substratum=k["substratum"], w=k["weight"], out={}))
        if u["w"] != k["weight"] or u["substratum"] != k["substratum"]:
            raise ValueError(f"weight/substratum differs across versions for {k['model']} {k['item_id']}")
        j = j1.get(oid)
        u["out"][k["vkey"]] = dict(oid=oid, auto={r: k[AUTO_FIELD[r]] for r in AUTO_RULES}, capped=k["capped"],
                                   final_marker=k["final_marker"], gold=k["gold"], parsed=k["parsed_answer"],
                                   c=(j["c"] if j else None), f=(j["f"] if j else None), acc=acceptable(j),
                                   cut_off=(j["cut_off"] if j else None),
                                   wrong_language=(j["wrong_language"] if j else None),
                                   cfa=(j["cfa"] if j else None))
    return {m: list(v.values()) for m, v in per.items()}


def wmean(units, vkey, getter):
    """Weighted (Horvitz–Thompson ratio) mean of getter(output) over units that have a non-None value."""
    num_, den = 0.0, 0.0
    for u in units:
        o = u["out"].get(vkey)
        if o is None:
            continue
        y = getter(o)
        if y is None:
            continue
        num_ += u["w"] * y
        den += u["w"]
    return num_ / den if den else float("nan")


def judged(o):
    return o["c"] is not None and o["f"] is not None


def cell_groups(units, require=None):
    """Bootstrap groups = the outer sampling cells (model × benchmark/language); units resampled within a cell.
    require = list of vkeys that must all be present and judged (paired contrasts)."""
    g = collections.defaultdict(list)
    for u in units:
        if require and not all(v in u["out"] and judged(u["out"][v]) for v in require):
            continue
        g[u["cell"]].append(u)
    return [g[k] for k in sorted(g)]


def getter(label):
    """Output-level 0/1 outcome: 'auto:<rule>', 'judge_acc' (acceptable) or 'judge_c2' (correctness == 2)."""
    if label.startswith("auto:"):
        rule = label[5:]
        return lambda o: o["auto"][rule]
    if label == "judge_acc":
        return lambda o: o["acc"]
    if label == "judge_c2":
        return lambda o: int(o["c"] == 2)
    raise ValueError(label)


def gap_fn(vkey, rule="lenient", judge="judge_acc"):
    """auto accuracy − judge accuracy (judge = 'judge_acc' or 'judge_c2'), on outputs judged (non-skip)."""
    ga, gj = getter(f"auto:{rule}"), getter(judge)

    def f(units):
        a = wmean(units, vkey, lambda o: ga(o) if judged(o) else None)
        j = wmean(units, vkey, lambda o: gj(o) if judged(o) else None)
        return a - j
    return f


def gap2_fn(vkey, top, bottom):
    """acc_top − acc_bottom on judged outputs, e.g. ('judge_c2', 'judge_acc') = the fluency part of the gap."""
    gt, gb = getter(top), getter(bottom)

    def f(units):
        return (wmean(units, vkey, lambda o: gt(o) if judged(o) else None)
                - wmean(units, vkey, lambda o: gb(o) if judged(o) else None))
    return f


def paired(units, v0, v1):
    return [u for u in units if v0 in u["out"] and v1 in u["out"] and judged(u["out"][v0]) and judged(u["out"][v1])]


def delta_fn(v0, v1, label):
    """Δ = acc(v1) − acc(v0) on items where both are judged."""
    get = getter(label)

    def f(units):
        us = paired(units, v0, v1)
        return wmean(us, v1, get) - wmean(us, v0, get)
    return f


def D_fn(v0, v1, judge="judge_acc", rule="lenient"):
    dj, da = delta_fn(v0, v1, judge), delta_fn(v0, v1, f"auto:{rule}")
    return lambda us: dj(us) - da(us)


def h1_fn(judge="judge_acc"):
    def f(us):
        us = [u for u in us if all(v in u["out"] and judged(u["out"][v]) for v in (LOW, MID))]
        return gap_fn(LOW, judge=judge)(us) - gap_fn(MID, judge=judge)(us)
    return f


def pooled(units_by_model, stat_per_model, require, boot=None):
    """Confirmatory pooled estimate = unweighted mean over models of stat_per_model; the bootstrap resamples
    within every model's cells independently. Returns (estimate, lo, hi)."""
    models = list(units_by_model)
    groups = []
    for m in models:
        for gg in cell_groups(units_by_model[m], require):
            groups.append([(m, u) for u in gg])

    def f(sample):
        by = collections.defaultdict(list)
        for m, u in sample:
            by[m].append(u)
        vals = [stat_per_model(by[m]) for m in models if by[m]]
        vals = [v for v in vals if not math.isnan(v)]
        return float(np.mean(vals)) if vals else float("nan")
    est = f([x for g in groups for x in g])
    lo, hi, _ = boot_ci(f, groups, boot=boot)
    return est, lo, hi


# ============================================================ analyses

def skip_table(key, j1, out):
    """§7.1: skips per model × version; cells with > 5 % outputs lacking an 'acceptable' label are flagged."""
    cnt = collections.defaultdict(collections.Counter)
    for oid, k in key.items():
        j = j1.get(oid)
        for grp in ((k["model"], k["version"]), ("all", "all")):
            c = cnt[grp]
            c["n"] += 1
            c["skip_correctness"] += int(j is None or j["c"] is None)
            c["skip_fluency"] += int(j is None or j["f"] is None)
            c["acceptable_missing"] += int(acceptable(j) is None)
    rows = []
    for (m, v), c in sorted(cnt.items()):
        share = c["acceptable_missing"] / c["n"]
        rows.append(dict(model=m, version=v, n=c["n"], skip_correctness=c["skip_correctness"],
                         skip_fluency=c["skip_fluency"], acceptable_missing=c["acceptable_missing"],
                         share_missing=share, flag_over_5pct=int(share > SKIP_FLAG)))
        if m != "all" and share > SKIP_FLAG:
            warn(f"skip flag (§7.1): {m} {v}: {c['acceptable_missing']}/{c['n']} outputs without an acceptable label")
    write_csv(os.path.join(out, "skips_judge1.csv"), rows)
    return rows


def agreement_auto_vs_judge(key, j1, out):
    """§7.2: confusion table and κ (auto-correct vs judge correctness == 2; also vs acceptable), unweighted.
    Pre-registered CI: overall (bootstrap over outputs). EXPLORATORY: the same CI per version and per model."""
    rows, conf = [], collections.Counter()
    groups = collections.defaultdict(list)
    for oid, k in key.items():
        j = j1.get(oid)
        conf[(k["vkey"], k["auto_correct"], "skip" if (j is None or j["c"] is None) else j["c"])] += 1
        conf[("all", k["auto_correct"], "skip" if (j is None or j["c"] is None) else j["c"])] += 1
        if j is None or j["c"] is None:
            continue
        rec = (k["auto_correct"], int(j["c"] == 2), acceptable(j), k["auto_strict"], k["auto_capped_wrong"])
        groups[("all", "all")].append(rec)
        groups[(k["model"], "all")].append(rec)
        groups[("all", k["vkey"])].append(rec)
        groups[(k["model"], k["vkey"])].append(rec)
    for (m, v), recs in sorted(groups.items()):
        r = dict(model=m, version=v, n=len(recs))
        for name, ai, bi in [("kappa_auto_vs_c2", 0, 1), ("kappa_auto_vs_acceptable", 0, 2),
                             ("kappa_strict_vs_acceptable", 3, 2), ("kappa_cappedwrong_vs_acceptable", 4, 2)]:
            pairs = [(x[ai], x[bi]) for x in recs if x[bi] is not None]
            r[name.replace("kappa", "n")] = len(pairs)
            r[name] = kappa([p[0] for p in pairs], [p[1] for p in pairs])
            r[name.replace("kappa", "agree")] = (sum(a == b for a, b in pairs) / len(pairs)) if pairs else float("nan")
        if m == "all" or v == "all":
            r["ci_status"] = "pre-registered" if (m, v) == ("all", "all") else "exploratory"
            for name, ai, bi in [("kappa_auto_vs_c2", 0, 1), ("kappa_auto_vs_acceptable", 0, 2)]:
                lo, hi, _ = boot_ci(lambda s, ai=ai, bi=bi: kappa([x[ai] for x in s if x[bi] is not None],
                                                                  [x[bi] for x in s if x[bi] is not None]), [recs])
                r[name + "_lo"], r[name + "_hi"] = lo, hi
        rows.append(r)
    write_csv(os.path.join(out, "agreement_auto_vs_judge1.csv"), rows)
    write_csv(os.path.join(out, "confusion_auto_vs_judge1.csv"),
              [dict(version=v, auto_correct=a, judge_correctness=c, n=n) for (v, a, c), n in sorted(conf.items(), key=str)])
    return rows


def agreement_raters(a, b, name_a, name_b, out, fname):
    """§7.3/§7.4: κ between two raters on their common, non-skipped outputs."""
    common = sorted(set(a) & set(b))
    res = dict(rater_a=name_a, rater_b=name_b, n_common=len(common))
    if not common:
        res["status"] = "PENDING"
        write_csv(os.path.join(out, fname), [res])
        return res
    conf_rows = []
    for lab, get in [("correctness", lambda j: j["c"]), ("fluency", lambda j: j["f"])]:
        pairs = [(get(a[o]), get(b[o])) for o in common if get(a[o]) is not None and get(b[o]) is not None]
        x, y = [p[0] for p in pairs], [p[1] for p in pairs]
        res[f"{lab}_n"] = len(pairs)
        res[f"{lab}_agree"] = (sum(p == q for p, q in pairs) / len(pairs)) if pairs else float("nan")
        res[f"{lab}_kappa"] = kappa(x, y)
        res[f"{lab}_kappa_quadratic"] = weighted_kappa(x, y)
        lo, hi, _ = boot_ci(lambda s: weighted_kappa([p[0] for p in s], [p[1] for p in s]), [pairs])
        res[f"{lab}_kappa_quadratic_lo"], res[f"{lab}_kappa_quadratic_hi"] = lo, hi
        for (p, q), n in sorted(collections.Counter(pairs).items()):
            conf_rows.append(dict(label=lab, **{name_a: p, name_b: q}, n=n))
    for lab, fn in [("c2", lambda j: None if j["c"] is None else int(j["c"] == 2)), ("acceptable", acceptable)]:
        pairs = [(fn(a[o]), fn(b[o])) for o in common if fn(a[o]) is not None and fn(b[o]) is not None]
        res[f"{lab}_n"] = len(pairs)
        res[f"{lab}_kappa"] = kappa([p[0] for p in pairs], [p[1] for p in pairs])
        res[f"{lab}_agree"] = (sum(p == q for p, q in pairs) / len(pairs)) if pairs else float("nan")
        if pairs:
            lo, hi, _ = boot_ci(lambda s: kappa([p[0] for p in s], [p[1] for p in s]), [pairs])
            res[f"{lab}_kappa_lo"], res[f"{lab}_kappa_hi"] = lo, hi
    res["judge_dependent"] = int(not (res.get("acceptable_kappa", float("nan")) >= KAPPA_THRESHOLD))
    res["status"] = "done"
    write_csv(os.path.join(out, fname), [res])
    write_csv(os.path.join(out, fname.replace(".csv", "_confusion.csv")), conf_rows)
    return res


def researcher_vs_auto(rs, key, j1, j2, exposed, out):
    """EXPLORATORY, added 2026-12-14 AFTER the researcher scores existed (RQ4_PROTOCOL.md §10): not pre-registered.
    (1) Automatic score (lenient auto_correct) vs researcher correctness == 2 on the scored rows: agreement, unweighted
    κ with a bootstrap CI over outputs, confusion table; repeated without the 2 exposed oids and without the
    DEFECTIVE_REF_ITEMS rows. (2) Descriptive, unweighted shares on the researcher subset per version (pooled over
    models) and per model × version: researcher correctness == 2, auto correct, judge-1 c == 2, judge-2 c == 2.
    Uses correctness only; fluency / 'acceptable' are not used. Writes nothing when no researcher score exists."""
    if not rs:
        return {}
    res, rows, conf_rows = {}, [], []
    variants = [("all", lambda o: True), ("excl_2_exposed", lambda o: o not in exposed),
                ("excl_defective_refs", lambda o: key[o]["item_id"] not in DEFECTIVE_REF_ITEMS)]
    for name, keep in variants:
        pairs = [(key[o]["auto_correct"], int(rs[o]["c"] == 2)) for o in sorted(rs)
                 if keep(o) and rs[o]["c"] is not None]
        r = dict(subset=name, n=len(pairs),
                 agree=(sum(a == b for a, b in pairs) / len(pairs)) if pairs else float("nan"),
                 kappa_auto_vs_researcher_c2=kappa([p[0] for p in pairs], [p[1] for p in pairs]))
        lo, hi, _ = boot_ci(lambda s: kappa([p[0] for p in s], [p[1] for p in s]), [pairs])
        r["kappa_lo"], r["kappa_hi"] = lo, hi
        rows.append(r)
        res[name] = r
        for (a, b), n in sorted(collections.Counter(pairs).items()):
            conf_rows.append(dict(subset=name, auto_correct=a, researcher_c2=b, n=n))
    write_csv(os.path.join(out, "EXPLORATORY_researcher_vs_auto.csv"), rows)
    write_csv(os.path.join(out, "EXPLORATORY_researcher_vs_auto_confusion.csv"), conf_rows)

    def share(vals):
        vals = [v for v in vals if v is not None]
        return (len(vals), sum(vals) / len(vals)) if vals else (0, float("nan"))

    acc_rows = []
    groups = collections.defaultdict(list)
    for o in rs:
        groups[("POOLED", key[o]["vkey"])].append(o)
        groups[(key[o]["model"], key[o]["vkey"])].append(o)
    order = {v: i for i, v in enumerate(VERSIONS)}
    for (m, v) in sorted(groups, key=lambda g: (g[0] != "POOLED", g[0], order[g[1]])):
        oids = groups[(m, v)]
        n_r, s_r = share([None if rs[o]["c"] is None else int(rs[o]["c"] == 2) for o in oids])
        n_a, s_a = share([key[o]["auto_correct"] for o in oids])
        n_1, s_1 = share([None if (o not in j1 or j1[o]["c"] is None) else int(j1[o]["c"] == 2) for o in oids])
        n_2, s_2 = share([None if (o not in j2 or j2[o]["c"] is None) else int(j2[o]["c"] == 2) for o in oids])
        acc_rows.append(dict(model=m, version=v, n=len(oids), n_researcher=n_r, researcher_c2=s_r, n_auto=n_a,
                             auto_correct=s_a, n_judge1=n_1, judge1_c2=s_1, n_judge2=n_2, judge2_c2=s_2))
    write_csv(os.path.join(out, "EXPLORATORY_researcher_subset_accuracy_by_version.csv"), acc_rows)
    res["by_version"] = acc_rows
    return res


def per_version_accuracy(units_by_model, out):
    """§7.5: weighted auto accuracy (3 rules) vs judge correctness-2 and judge-accepted accuracy, with the gap
    (auto − accepted) and a cell-bootstrap 95 % CI. EXPLORATORY: gap split into a correctness part (auto − c2) and
    a fluency part (c2 − acceptable); pooled (mean over models) gap per version."""
    rows = []
    for m, units in units_by_model.items():
        for v in VERSIONS:
            if not any(v in u["out"] for u in units):
                continue
            g = cell_groups(units, [v])
            r = dict(model=m, version=(C.ANCHOR[m] if v == "ANCHOR" else v), vkey=v,
                     n_outputs=sum(v in u["out"] for u in units),
                     n_judged=sum(v in u["out"] and judged(u["out"][v]) for u in units))
            for rule in AUTO_RULES:
                r[f"auto_{rule}"] = wmean(units, v, lambda o, rule=rule: o["auto"][rule] if judged(o) else None)
            r["judge_c2"] = wmean(units, v, lambda o: int(o["c"] == 2) if judged(o) else None)
            r["judge_acceptable"] = wmean(units, v, lambda o: o["acc"] if judged(o) else None)
            r["auto_lenient_lo"], r["auto_lenient_hi"], _ = boot_ci(
                lambda s, v=v: wmean(s, v, lambda o: o["auto"]["lenient"] if judged(o) else None), g)
            r["judge_acceptable_lo"], r["judge_acceptable_hi"], _ = boot_ci(
                lambda s, v=v: wmean(s, v, lambda o: o["acc"] if judged(o) else None), g)
            r["gap_lenient"] = r["auto_lenient"] - r["judge_acceptable"]
            r["gap_lo"], r["gap_hi"], _ = boot_ci(gap_fn(v), g)
            r["gap_correctness_part"] = r["auto_lenient"] - r["judge_c2"]  # exploratory
            r["gap_correctness_part_lo"], r["gap_correctness_part_hi"], _ = boot_ci(gap_fn(v, judge="judge_c2"), g)
            r["gap_fluency_part"] = r["judge_c2"] - r["judge_acceptable"]  # exploratory
            rows.append(r)
    for v in VERSIONS:  # descriptive pooled gap (the Qwen3.5 4B anchor covers GSM8K + MGSM en/zh/ja only)
        est, lo, hi = pooled(units_by_model, gap_fn(v), [v])
        rows.append(dict(model="POOLED (mean of 5 models)", version=v, vkey=v,
                         n_outputs=sum(v in u["out"] for us in units_by_model.values() for u in us),
                         gap_lenient=est, gap_lo=lo, gap_hi=hi,
                         auto_lenient=float(np.mean([r["auto_lenient"] for r in rows if r["vkey"] == v and not r["model"].startswith("POOLED")])),
                         judge_acceptable=float(np.mean([r["judge_acceptable"] for r in rows if r["vkey"] == v and not r["model"].startswith("POOLED")])),
                         judge_c2=float(np.mean([r["judge_c2"] for r in rows if r["vkey"] == v and not r["model"].startswith("POOLED")]))))
    write_csv(os.path.join(out, "per_version_auto_vs_judge.csv"), rows)
    return rows


def hypothesis_tests(units_by_model, out, judge="judge_acc", tag="", full=True):
    """§7.6 H1: gap(Q2_K-imml) − gap(Q4_K_M-imml) > 0. §7.7 H2: D = Δ_judge − Δ_auto (anchor → Q2_K-imml) < 0.
    Per model (exploratory) and pooled as the unweighted mean over models (confirmatory). Paired: units resampled
    within cells, contrasts on items where both versions are judged. Exact McNemar per model on the sample
    (unweighted) for auto and judge, Holm over the five models. judge/tag != default = EXPLORATORY rerun."""
    h1, h2 = [], []
    models = list(units_by_model)
    for m in models:
        units = units_by_model[m]
        g = cell_groups(units, [LOW, MID])
        lo, hi, _ = boot_ci(h1_fn(judge), g)
        us1 = [u for x in g for u in x]
        h1.append(dict(model=m, contrast=f"gap({LOW}) - gap({MID})", judge=judge, estimate=h1_fn(judge)(units),
                       lo=lo, hi=hi, gap_low=gap_fn(LOW, judge=judge)(us1), gap_mid=gap_fn(MID, judge=judge)(us1),
                       n_items=len(us1)))
        for v1 in VARIANTS:  # H2 primary = LOW; the other two are secondary
            g2 = cell_groups(units, ["ANCHOR", v1])
            da, dj = delta_fn("ANCHOR", v1, "auto:lenient"), delta_fn("ANCHOR", v1, judge)
            us = [u for x in g2 for u in x]
            D = D_fn("ANCHOR", v1, judge)
            lo, hi, _ = boot_ci(D, g2)
            if full:
                dalo, dahi, _ = boot_ci(da, g2)
                djlo, djhi, _ = boot_ci(dj, g2)
            else:
                dalo = dahi = djlo = djhi = float("nan")

            def bc(get):  # exact McNemar on the paired sample (unweighted): b = anchor-only, c = variant-only
                b = sum(1 for u in us if get(u["out"]["ANCHOR"]) == 1 and get(u["out"][v1]) == 0)
                c = sum(1 for u in us if get(u["out"]["ANCHOR"]) == 0 and get(u["out"][v1]) == 1)
                return b, c
            ba, ca = bc(getter("auto:lenient"))
            bj, cj = bc(getter(judge))
            h2.append(dict(model=m, variant=v1, primary=int(v1 == LOW), judge=judge, n_items=len(us),
                           delta_auto=da(us), delta_auto_lo=dalo, delta_auto_hi=dahi,
                           delta_judge=dj(us), delta_judge_lo=djlo, delta_judge_hi=djhi,
                           D=D(us), D_lo=lo, D_hi=hi,
                           mcnemar_auto_b=ba, mcnemar_auto_c=ca, p_auto=C.mcnemar(ba, ca),
                           mcnemar_judge_b=bj, mcnemar_judge_c=cj, p_judge=C.mcnemar(bj, cj)))
    for v1 in VARIANTS:
        rows = [r for r in h2 if r["variant"] == v1]
        for key in ("p_auto", "p_judge"):
            for r, q in zip(rows, C.holm([r[key] for r in rows])):
                r[key + "_holm"] = q

    e, lo, hi = pooled(units_by_model, h1_fn(judge), [LOW, MID])
    h1.append(dict(model="POOLED (mean of 5 models)", contrast=f"gap({LOW}) - gap({MID})", judge=judge,
                   estimate=e, lo=lo, hi=hi,
                   gap_low=float(np.mean([r["gap_low"] for r in h1])), gap_mid=float(np.mean([r["gap_mid"] for r in h1])),
                   n_items=sum(r["n_items"] for r in h1)))
    for v1 in VARIANTS:
        e, lo, hi = pooled(units_by_model, D_fn("ANCHOR", v1, judge), ["ANCHOR", v1])
        row = dict(model="POOLED (mean of 5 models)", variant=v1, primary=int(v1 == LOW), judge=judge, D=e, D_lo=lo,
                   D_hi=hi, n_items=sum(r["n_items"] for r in h2 if r["variant"] == v1))
        if full:
            for lab, name in (("auto:lenient", "delta_auto"), (judge, "delta_judge")):
                e2, lo2, hi2 = pooled(units_by_model, delta_fn("ANCHOR", v1, lab), ["ANCHOR", v1])
                row.update({name: e2, name + "_lo": lo2, name + "_hi": hi2})
        h2.append(row)
    write_csv(os.path.join(out, f"H1_gap_contrast{tag}.csv"), h1)
    write_csv(os.path.join(out, f"H2_delta_auto_vs_judge{tag}.csv"), h2)
    return h1, h2


def miss_exaggerate(key, j1, out):
    """§7.8: 'metric misses damage' = auto-correct & judge not acceptable; 'metric exaggerates damage' =
    auto-wrong & judge correctness >= 1 (broad) / == 2 (narrow). Causes by the pre-registered priority rule.
    Counts per group; weighted rates (design weights) per model × version."""
    recs, rows = [], []
    for oid, k in key.items():
        j = j1.get(oid)
        if j is None or j["c"] is None or j["f"] is None:
            continue
        acc = acceptable(j)
        cfa_ok = (num(j["cfa"]) is not None and num(k["gold"]) is not None and abs(num(j["cfa"]) - num(k["gold"])) < 1e-6)
        cause = None
        if k["auto_correct"] == 1 and acc == 0:
            kind = "misses"
            if k["capped"] and not k["final_marker"]:
                cause = "truncation_last_number_fallback"
            elif j["wrong_language"]:
                cause = "wrong_language"
            elif not k["capped"] and not k["final_marker"]:
                cause = "format_last_number_fallback"
            elif j["c"] == 1 and not j["cut_off"]:
                cause = "flawed_reasoning"
            elif j["f"] == 0:
                cause = "unreadable_or_degenerate"
            else:
                cause = "other"
        elif k["auto_correct"] == 0 and j["c"] >= 1:
            kind = "exaggerates_c2" if j["c"] == 2 else "exaggerates_c1"
            if j["c"] == 2:
                cause = "correct_answer_not_parsed_" + ("capped" if k["capped"] else "not_capped")
            elif j["cut_off"]:
                cause = "cut_off_on_track"
            elif cfa_ok:
                cause = "right_number_flawed_reasoning_unparsed"
            else:
                cause = "partly_right_wrong_number"
        else:
            kind = "agree"
        recs.append(dict(oid=oid, model=k["model"], version=k["version"], vkey=k["vkey"], item_id=k["item_id"],
                         language=k["language"], kind=kind, cause=cause, weight=k["weight"], auto_correct=k["auto_correct"],
                         capped=k["capped"], final_marker=k["final_marker"], c=j["c"], f=j["f"],
                         wrong_language=j["wrong_language"], cut_off=j["cut_off"], cfa_equals_gold=int(cfa_ok),
                         defective_reference_item=int(k["item_id"] in DEFECTIVE_REF_ITEMS)))
    agg = collections.defaultdict(lambda: collections.Counter())
    wsum = collections.defaultdict(lambda: collections.Counter())
    for r in recs:
        for grp in (("all", "all"), (r["model"], "all"), ("all", r["vkey"]), (r["model"], r["version"])):
            agg[grp]["n"] += 1
            agg[grp]["auto_correct"] += r["auto_correct"]
            agg[grp][r["kind"]] += 1
            if r["kind"].startswith("exaggerates"):
                agg[grp]["exaggerates_broad"] += 1
            if r["kind"] == "exaggerates_c2":
                agg[grp]["exaggerates_narrow"] += 1
            if r["cause"]:
                agg[grp][f"{'misses' if r['kind'] == 'misses' else 'exaggerates'}:{r['cause']}"] += 1
            w = wsum[grp]
            w["w"] += r["weight"]
            w["w_auto1"] += r["weight"] * r["auto_correct"]
            w["w_auto0"] += r["weight"] * (1 - r["auto_correct"])
            w["w_miss"] += r["weight"] * (r["kind"] == "misses")
            w["w_ex_broad"] += r["weight"] * r["kind"].startswith("exaggerates")
            w["w_ex_narrow"] += r["weight"] * (r["kind"] == "exaggerates_c2")
    order = ["n", "auto_correct", "agree", "misses", "exaggerates_broad", "exaggerates_narrow"]
    for (m, v), c in sorted(agg.items()):
        row = dict(model=m, version=v, **{k: c.get(k, 0) for k in order})
        row.update({k: n for k, n in sorted(c.items()) if ":" in k})
        if m != "all" and v != "all":  # weighted rates only within one model × version (one population)
            w = wsum[(m, v)]
            row["w_rate_misses_of_all"] = w["w_miss"] / w["w"]
            row["w_rate_misses_of_auto_correct"] = w["w_miss"] / w["w_auto1"] if w["w_auto1"] else float("nan")
            row["w_rate_exaggerates_broad_of_all"] = w["w_ex_broad"] / w["w"]
            row["w_rate_exaggerates_broad_of_auto_wrong"] = w["w_ex_broad"] / w["w_auto0"] if w["w_auto0"] else float("nan")
            row["w_rate_exaggerates_narrow_of_all"] = w["w_ex_narrow"] / w["w"]
        rows.append(row)
    write_csv(os.path.join(out, "miss_exaggerate_outputs.csv"), recs)
    write_csv(os.path.join(out, "miss_exaggerate_summary.csv"), rows)
    return rows, recs


def load_judge_extra(dirpath):
    """oid -> (reasoning_flaw, loop_or_degenerate) from the judge files (the task's second field list); read-only."""
    ex = {}
    for p in sorted(glob.glob(os.path.join(dirpath, "*.jsonl"))):
        for line in open(p, encoding="utf-8"):
            if line.strip():
                o = json.loads(line)
                ex[o["oid"]] = (o.get("reasoning_flaw"), o.get("loop_or_degenerate"))
    return ex


def rule_a_sensitivity(key, j1, judge1_dir, out):
    """EXPLORATORY (post hoc). Uniform readings of rule a for outputs with no 'Final answer: <number>' line
    (key final_marker == 0: placeholder 'Final answer: N', or cut off / no marker), outside the defective-reference
    items, with judge-1 correctness 1 or 2:
      lenient = 'a correct result stated with sound reasoning counts as committed': correctness 1 -> 2 when the
                automatic last-number fallback equals the reference (auto lenient = 1), judge 1 reported no
                reasoning flaw and no loop/degeneration;
      strict  = 'only a Final answer: <number> line commits': correctness 2 -> 1 for every such output.
    Returns {reading: (j1_modified, changed_oids)}; writes rule_a_sensitivity_EXPLORATORY_changed.csv."""
    extra = load_judge_extra(judge1_dir)
    res, rows = {}, []
    for reading in ("lenient", "strict"):
        jm, changed = {}, []
        for oid, j in j1.items():
            k = key[oid]
            j = dict(j)
            if (k["final_marker"] == 0 and k["item_id"] not in DEFECTIVE_REF_ITEMS and j["c"] in (1, 2)):
                flaw, loop = extra.get(oid, (None, None))
                if reading == "lenient" and j["c"] == 1 and k["auto_correct"] == 1 and flaw is False and loop is False:
                    j["c"] = 2
                    changed.append(oid)
                elif reading == "strict" and j["c"] == 2:
                    j["c"] = 1
                    changed.append(oid)
            jm[oid] = j
        for oid in changed:
            k = key[oid]
            rows.append(dict(reading=reading, oid=oid, model=k["model"], version=k["version"], item_id=k["item_id"],
                             language=k["language"], capped=k["capped"], auto_correct=k["auto_correct"],
                             c_judge1=j1[oid]["c"], c_reading=jm[oid]["c"], f_judge1=j1[oid]["f"],
                             acceptable_judge1=acceptable(j1[oid]), acceptable_reading=acceptable(jm[oid])))
        res[reading] = (jm, changed)
    write_csv(os.path.join(out, "rule_a_sensitivity_EXPLORATORY_changed.csv"), rows)
    return res


def protocol_comparison(units_by_model, out):
    """§7.9: which automatic protocol tracks the judge best? For each rule: κ with judge-acceptable (pooled,
    unweighted, bootstrap CI over outputs), the mean absolute and mean signed difference between Δ_judge and Δ_auto
    over the 15 anchor → variant contrasts, and the pooled D (anchor → Q2_K-imml) with its CI."""
    rows = []
    for rule in AUTO_RULES:
        pairs, diffs = [], []
        for m, units in units_by_model.items():
            for u in units:
                for o in u["out"].values():
                    if judged(o):
                        pairs.append((o["auto"][rule], o["acc"]))
            for v1 in VARIANTS:
                us = paired(units, "ANCHOR", v1)
                diffs.append(D_fn("ANCHOR", v1, "judge_acc", rule)(us))
        lo, hi, _ = boot_ci(lambda s: kappa([p[0] for p in s], [p[1] for p in s]), [pairs])
        e, dlo, dhi = pooled(units_by_model, D_fn("ANCHOR", LOW, "judge_acc", rule), ["ANCHOR", LOW])
        rows.append(dict(rule=rule, n=len(pairs), kappa_vs_acceptable=kappa([p[0] for p in pairs], [p[1] for p in pairs]),
                         kappa_lo=lo, kappa_hi=hi,
                         agree_vs_acceptable=sum(a == b for a, b in pairs) / len(pairs),
                         mean_abs_delta_bias=float(np.nanmean(np.abs(diffs))),
                         mean_delta_bias=float(np.nanmean(diffs)), n_contrasts=int(np.sum(~np.isnan(diffs))),
                         pooled_D_Q2=e, pooled_D_Q2_lo=dlo, pooled_D_Q2_hi=dhi))
    write_csv(os.path.join(out, "protocol_comparison.csv"), rows)
    return rows


def sanity_full_population(units_by_model, out):
    """§7.10: weighted sample auto accuracy (all outputs, lenient) vs the full-population auto accuracy on the
    same population: items of the 210-item maths subset, in the model's sampled cells, that every version of the
    model with outputs in that cell completed (the sampling frame of sample.py)."""
    rows = []
    m210 = C.item_sets()["MATH210"]
    its = C.items()
    for m, units in units_by_model.items():
        runs = {v: C.get_run(m, C.ANCHOR[m] if v == "ANCHOR" else v) for v in VERSIONS}
        cell_of = lambda i: (its[i]["benchmark"], its[i].get("language") or "en")  # noqa: E731
        cells = {u["cell"] for u in units}
        frame = {}
        for cell in cells:
            vs = [v for v in VERSIONS if any(u["cell"] == cell and v in u["out"] for u in units)]
            ids = set.intersection(*[{i for i in runs[v].ids() if i in m210 and cell_of(i) == cell} for v in vs])
            frame[cell] = (vs, ids)
        for v in VERSIONS:
            ids = sorted(i for cell, (vs, s) in frame.items() if v in vs for i in s)
            w = wmean(units, v, lambda o: o["auto"]["lenient"])
            run = runs[v]
            full = sum(run.rows[i]["correct"] for i in ids) / len(ids) if ids else float("nan")
            rows.append(dict(model=m, version=run.variant, weighted_sample_auto=w, full_auto=full, n_full=len(ids),
                             diff=w - full, source=";".join(run.files)))
    write_csv(os.path.join(out, "sanity_weighted_vs_full.csv"), rows)
    return rows


def duplicate_consistency(key, j1, out):
    """§7.11: exact-duplicate output texts should receive identical judge scores."""
    groups = collections.defaultdict(list)
    for oid, k in key.items():
        if oid in j1:
            groups[k["output_sha256"]].append(oid)
    dup = [g for g in groups.values() if len(g) > 1]
    inconsistent = sum(1 for g in dup if len({(j1[o]["c"], j1[o]["f"]) for o in g}) > 1)
    write_csv(os.path.join(out, "duplicate_consistency.csv"), [dict(groups=len(dup), inconsistent=inconsistent)])
    return len(dup), inconsistent


def judge2_sensitivity(key, j1, j2, out):
    """§7.3 sensitivity: on the judge-2 subset, unweighted auto accuracy vs judge-accepted accuracy under judge 1
    and under judge 2, per version key (ANCHOR, Q4_K_M, Q4_K_M-imml, Q2_K-imml), pooled over models."""
    rows = []
    for v in VERSIONS + ["all"]:
        oids = [o for o in j2 if o in j1 and (v == "all" or key[o]["vkey"] == v)
                and acceptable(j1[o]) is not None and acceptable(j2[o]) is not None]
        if not oids:
            continue
        n = len(oids)
        a = sum(key[o]["auto_correct"] for o in oids) / n
        x1 = sum(acceptable(j1[o]) for o in oids) / n
        x2 = sum(acceptable(j2[o]) for o in oids) / n
        rows.append(dict(version=v, n=n, auto=a, judge1_acceptable=x1, judge2_acceptable=x2,
                         gap_judge1=a - x1, gap_judge2=a - x2))
    write_csv(os.path.join(out, "judge2_sensitivity.csv"), rows)
    return rows


# ============================================================ main

def _clean(x):
    """JSON-safe copy: NaN -> None, numpy scalars -> Python, tuples/sets -> lists."""
    if isinstance(x, dict):
        return {str(k): _clean(v) for k, v in x.items()}
    if isinstance(x, (list, tuple, set)):
        return [_clean(v) for v in x]
    if isinstance(x, (np.floating, float)):
        return None if math.isnan(float(x)) else float(x)
    if isinstance(x, (np.integer,)):
        return int(x)
    return x


def main():
    global BOOT
    ap = argparse.ArgumentParser()
    ap.add_argument("--key", default=os.path.join(RQ4, "private", "key.jsonl"))
    ap.add_argument("--judge1", default=os.path.join(RQ4, "judge1"))
    ap.add_argument("--judge2", default=os.path.join(RQ4, "judge2"))
    ap.add_argument("--judge2-model", default=None,
                    help="judge-2 model id recorded by the orchestrator, used only when a line lacks judge_model")
    ap.add_argument("--researcher", default=os.path.join(RQ4, "researcher_sheet.csv"))
    ap.add_argument("--out", default=os.path.join(RQ4, "out"))
    ap.add_argument("--boot", type=int, default=BOOT)
    args = ap.parse_args()
    BOOT = args.boot

    header, key, missing = load_key(args.key)
    b2_oids = {json.loads(l)["oid"] for p in glob.glob(os.path.join(RQ4, "batches2", "*.jsonl"))
               for l in open(p, encoding="utf-8") if l.strip()}
    j1, j1_models = load_judge(args.judge1, set(key), "judge1")
    j2, j2_models = load_judge(args.judge2, b2_oids, "judge2", recorded_model=args.judge2_model)
    rs, rs_rows = load_researcher(args.researcher)
    if j1_models and j2_models and set(j1_models) & set(j2_models):
        warn(f"judge 1 and judge 2 share a model id {set(j1_models) & set(j2_models)}; protocol requires different models")
    if any(str(m).startswith("claude") for m in j1_models) and any(str(m).startswith("claude") for m in j2_models):
        warn("judge 1 and judge 2 are both Claude models (same family): their agreement probably overstates what an "
             "independent judge or a human would reach; it does not show the result is independent of the judge "
             "(protocol §4.2, §10)")
    os.makedirs(args.out, exist_ok=True)

    units = build_items(key, j1)
    res = dict(judge1_models=j1_models, judge2_models=j2_models, n_outputs=len(key), n_missing=len(missing),
               researcher_rows=rs_rows, researcher_scored=len(rs), boot=BOOT, seed=SEED)
    if j1:
        res["skips"] = skip_table(key, j1, args.out)
        res["agree"] = agreement_auto_vs_judge(key, j1, args.out)
        res["per_version"] = per_version_accuracy(units, args.out)
        res["h1"], res["h2"] = hypothesis_tests(units, args.out)
        res["miss"], _ = miss_exaggerate(key, j1, args.out)
        res["protocol"] = protocol_comparison(units, args.out)
        res["dup"] = duplicate_consistency(key, j1, args.out)
        # ---- EXPLORATORY (not pre-registered; labelled in file names)
        res["x_h1_c2"], res["x_h2_c2"] = hypothesis_tests(units, args.out, judge="judge_c2",
                                                          tag="_EXPLORATORY_judge_c2", full=False)
        units_x = build_items(key, j1, exclude_items=DEFECTIVE_REF_ITEMS)
        res["x_h1_noref"], res["x_h2_noref"] = hypothesis_tests(units_x, args.out,
                                                                tag="_EXPLORATORY_no_defective_refs", full=False)
        res["x_defective_items"] = list(DEFECTIVE_REF_ITEMS)
        res["x_defective_outputs"] = sum(1 for k in key.values() if k["item_id"] in DEFECTIVE_REF_ITEMS)
        ra = rule_a_sensitivity(key, j1, args.judge1, args.out)
        for reading, (jm, changed) in ra.items():
            units_r = build_items(key, jm)
            res[f"x_h1_rule_a_{reading}"], res[f"x_h2_rule_a_{reading}"] = hypothesis_tests(
                units_r, args.out, tag=f"_EXPLORATORY_rule_a_{reading}", full=False)
            res[f"x_rule_a_{reading}_n_changed"] = len(changed)
    res["sanity"] = sanity_full_population(units, args.out)
    if j1 and j2:
        res["j2sens"] = judge2_sensitivity(key, j1, j2, args.out)
    res["j1j2"] = agreement_raters(j1, j2, "judge1", "judge2", args.out, "agreement_judge1_vs_judge2.csv")
    res["rj1"] = agreement_raters(rs, j1, "researcher", "judge1", args.out, "agreement_researcher_vs_judge1.csv")
    res["rj2"] = agreement_raters(rs, j2, "researcher", "judge2", args.out, "agreement_researcher_vs_judge2.csv")
    # Sensitivity fixed on 2026-12-10, before any researcher score existed (RQ4_PROTOCOL.md §10): 2 sheet outputs
    # were exposed (model, version, auto and judge scores) in a first draft of RQ4_ANALYSIS.md §11. The primary
    # researcher-vs-judge statistics use all scored rows; this repeats them without the 2 exposed oids.
    exposed = load_exposed(os.path.join(RQ4, "private", "W2_handcheck_replaced_oids.txt"))
    if rs and exposed:
        rs_x = {o: v for o, v in rs.items() if o not in exposed}
        res["rj1_excl_exposed"] = agreement_raters(rs_x, j1, "researcher", "judge1", args.out,
                                                   "agreement_researcher_vs_judge1_SENSITIVITY_excl_2_exposed.csv")
        res["rj2_excl_exposed"] = agreement_raters(rs_x, j2, "researcher", "judge2", args.out,
                                                   "agreement_researcher_vs_judge2_SENSITIVITY_excl_2_exposed.csv")
    # Sensitivity fixed on 2026-12-10, before any researcher score existed (RQ4_PROTOCOL.md §10): the sheet holds
    # 3 outputs of gsm8k-403, a defective-reference item on which judge 1 overrode rule b. A researcher who applies
    # rule b literally may disagree with judge 1 there for a reason unrelated to alignment, so researcher-vs-judge
    # agreement is also reported without the DEFECTIVE_REF_ITEMS rows (SENSITIVITY; primary = all scored rows).
    if rs:
        rs_d = {o: v for o, v in rs.items() if key[o]["item_id"] not in DEFECTIVE_REF_ITEMS}
        res["rj1_excl_defective_refs"] = agreement_raters(
            rs_d, j1, "researcher", "judge1", args.out,
            "agreement_researcher_vs_judge1_SENSITIVITY_excl_defective_refs.csv")
        res["rj2_excl_defective_refs"] = agreement_raters(
            rs_d, j2, "researcher", "judge2", args.out,
            "agreement_researcher_vs_judge2_SENSITIVITY_excl_defective_refs.csv")
    # EXPLORATORY, added 2026-12-14 after the researcher scores existed (RQ4_PROTOCOL.md §10).
    if rs:
        res["x_researcher_vs_auto"] = researcher_vs_auto(rs, key, j1, j2, exposed, args.out)
    if res["j1j2"].get("judge_dependent"):
        warn(f"κ(acceptable) judge 1 vs judge 2 = {res['j1j2'].get('acceptable_kappa'):.3f} < {KAPPA_THRESHOLD}: "
             "every judge-based conclusion is judge-dependent (§7.3)")
    res["warnings"] = WARN

    lines = ["# RQ4 results draft (generated by scripts/analysis/rq4/analyse.py; numbers only)", "",
             f"Key: {os.path.relpath(args.key, ROOT)} (created {header.get('created')}); outputs {len(key)}; "
             f"missing cells {len(missing)}.",
             f"Judge 1 model(s): {j1_models or 'PENDING'}; judge 2 model(s): {j2_models or 'PENDING'}; "
             f"researcher rows scored: {len(rs)} of {rs_rows} ({'PENDING' if not rs else 'scored by the student'}).",
             f"Bootstrap: {BOOT} resamples, seed {SEED}, items resampled within model × benchmark/language cells.", ""]
    if "h1" in res:
        lines += ["## H1 (gap Q2_K-imml − gap Q4_K_M-imml; gap = auto − judge-accepted, pp)", ""]
        lines += [f"- {r['model']}: {fmt(r['estimate'], 'signed')} [{fmt(r['lo'], 'signed')}, {fmt(r['hi'], 'signed')}]"
                  for r in res["h1"]]
        lines += ["", "## H2 (D = Δ_judge − Δ_auto, anchor → variant, pp; negative = auto understates damage)", ""]
        lines += [f"- {r['model']} {r['variant']}: D {fmt(r['D'], 'signed')} [{fmt(r['D_lo'], 'signed')}, "
                  f"{fmt(r['D_hi'], 'signed')}]" for r in res["h2"]]
    lines += ["", "## Warnings", ""] + [f"- {w}" for w in WARN] + [""]
    with open(os.path.join(args.out, "RQ4_RESULTS_DRAFT.md"), "w", encoding="utf-8") as f:
        f.write("\n".join(lines))
    with open(os.path.join(args.out, "rq4_results.json"), "w", encoding="utf-8") as f:
        json.dump(_clean(res), f, indent=1, allow_nan=False)
    print("\n".join(lines))


if __name__ == "__main__":
    main()
