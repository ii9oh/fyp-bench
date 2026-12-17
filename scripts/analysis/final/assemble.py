#!/usr/bin/env python3
"""Assemble results/analysis/MASTER_ANALYSIS.md from the W1 section files.

Inputs (all written by the section scripts in this directory, which compute every number from results/):
  results/analysis/master_final/{rq1_efficiency,rq2_capabilities,rq3_degrades_first,extras}.md and the CSV/JSON
  tables next to them. A few limitation numbers are computed here directly from results/ (named where used).
What it does:
  1. runs the cross-section consistency check (consistency.py) and stops if any check fails;
  2. computes the key findings from the section tables (each finding names its source files and tables);
  3. embeds the four sections, demoting their headings and renumbering every table and figure as Table M.n /
     Figure M.n, fixing the cross-references, and stops if any old-style reference is left;
  4. adds the limitations, a figure index and a table index.
Run from fyp-bench/:  ~/myenv/bin/python3 scripts/analysis/final/assemble.py
It never runs a model or a device tool and writes only MASTER_ANALYSIS.md (through common.write_text).
"""
import csv
import glob
import json
import os
import re
import statistics
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import common as C  # noqa: E402
import consistency  # noqa: E402

D = C.OUT_DIR
ML = C.MODEL_LABEL
MODELS = C.MODELS
CAPS = ["cap:knowledge", "cap:commonsense", "cap:maths", "cap:multilingual"]
CAPN = {"cap:knowledge": "knowledge", "cap:commonsense": "commonsense", "cap:maths": "maths",
        "cap:multilingual": "multilingual"}
RUNG_ORDER = ["Q4_K_M-imml", "Q3_K_M-imml", "Q2_K-imml"]
FREEZE_DATE = "2026-12-08"

# section id, file, master section number, title prefix
SECTIONS = [("rq1", "rq1_efficiency.md", 2), ("rq2", "rq2_capabilities.md", 3),
            ("rq3", "rq3_degrades_first.md", 4), ("extras", "extras.md", 5)]
SECTION_NAME = {"rq1": "RQ1", "rq2": "RQ2", "rq3": "RQ3", "extras": "Extras"}
# token patterns: (first table token, continuation table token, figure token)
TOK = {"rq1": (r"[A-C]\d+b?", r"[A-C]\d+b?", r"\d"),
       "rq2": (r"RQ2-\d+", r"(?:RQ2)?-\d+", r"RQ2-\d"),
       "rq3": (r"\d+b?", r"\d+b?", r"RQ3\.\d"),
       "extras": (r"X\d{1,2}[a-e]?", r"X\d{1,2}[a-e]?", r"X\d{1,2}")}
DEF_TABLE = {"rq1": r"^#+ Table ([A-C]\d+b?)\. (.*)$",
             "rq2": r"^\*\*Table RQ2-(\d+)\. (.*)$",
             "rq3": r"^\*\*Table (\d+b?)\.\*\* ?(.*)$",
             "extras": r"^\*\*Table (X\d{1,2}[a-e]?)\.(.*)$"}
DEF_FIG = {"rq1": r"^\*\*Figure (\d)\*\*(.*)$",
           "rq2": r"^\*\*Figure RQ2-(\d): (.*)$",
           "rq3": r"^\*\*Figure RQ3\.(\d):\*\* (.*)$",
           "extras": r"^\*Figure (X\d): (.*)$"}
IMG = re.compile(r"^!\[[^\]]*\]\((?:\.\./)+figures/final/([a-z0-9_]+)\.png\)\s*$")
SEP = r"(?:–|, | and |/)"
# W3a (2026-12-12, examiner actions M6, M8, M11): fragments written by rq3.py, rq2.py and guidance.py, merged into the
# Extras section as §5.10–5.12 (before its limitations), so that every pre-existing Table/Figure M.n keeps its number.
W3A_FRAGMENTS = ["rq3_r0_planning_rule.md", "rq2_cluster_bootstrap.md", "guidance.md"]


def section_text(sec, fname):
    with open(os.path.join(D, fname), encoding="utf-8") as f:
        text = f.read()
    if sec != "extras":
        return text
    frag = []
    for fn in W3A_FRAGMENTS:
        with open(os.path.join(D, fn), encoding="utf-8") as f:
            frag.append(f.read().strip() + "\n")
    mark = "\n## Limitations of this section\n"
    assert text.count(mark) == 1
    return text.replace(mark, "\n" + "\n".join(frag) + mark)


# ============================================================ small helpers
def load(name):
    with open(os.path.join(D, name), encoding="utf-8") as f:
        return list(csv.DictReader(f))


def loadj(name):
    with open(os.path.join(D, name), encoding="utf-8") as f:
        return json.load(f)


def f1(x):
    return f"{float(x):.1f}"


def sd1(x):
    return f"{float(x):+.1f}"


def fp(p):
    return C.fmt_p(float(p))


def pc(k, n):
    """Percent exactly as the section scripts compute it (common.pct: 100 * (k / n))."""
    return 100 * (int(k) / int(n))


def paired(n, k_anchor, b, c):
    """Δ = (c − b) / n and its Newcombe CI from integer counts, as common.compare computes them."""
    n, k_anchor, b, c = int(n), int(k_anchor), int(b), int(c)
    n11 = k_anchor - b
    n00 = n - b - c - n11
    lo, hi = C.newcombe_paired_ci(n11, c, b, n00)
    return (c - b) / n, lo, hi


def k_from_pct(pct, n):
    """Recover the integer count behind a 2-decimal percentage in a CSV (exact for n ≤ 1,050)."""
    k = round(float(pct) * int(n) / 100)
    assert abs(100 * k / int(n) - float(pct)) < 0.006, (pct, n)
    return k


def rng(vals, d=1, signed=False):
    lo, hi = min(vals), max(vals)
    f = (lambda v: f"{v:+.{d}f}") if signed else (lambda v: f"{v:.{d}f}")
    return f"{f(lo)} to {f(hi)}" if signed else f"{f(lo)}–{f(hi)}"


def key_of(sec, tok):
    if sec == "rq2":
        return tok.replace("RQ2", "").lstrip("-")
    if sec == "rq3" and tok.startswith("RQ3."):
        return tok[4:]
    return tok


def short_caption(text, limit=170):
    """First sentence of a caption (longer if the first is very short), without Markdown emphasis."""
    t = re.sub(r"\*\*|\*|`", "", text).strip()
    t = re.sub(r"^\([^)]*\)\s*:\s*", "", t)  # RQ1 form: "(results/figures/final/x.png, .pdf): caption"
    t = re.sub(r"\s+", " ", t)
    parts = re.split(r"(?<=[^.]{3}\.)\s+(?=[A-Z(])", t)  # sentence ends; not after "i.e." / "e.g."
    s = parts.pop(0)
    while len(s) < 15 and parts:
        s += " " + parts.pop(0)
    if len(s) > limit:
        s = s[:limit].rsplit(" ", 1)[0] + " …"
    return s


# ============================================================ pass 1: numbering
def scan():
    """Collect table and figure definitions in document order and assign Table M.n / Figure M.n."""
    T, F, tmap, fmap = [], [], {}, {}
    for sec, fname, snum in SECTIONS:
        lines = section_text(sec, fname).split("\n")
        heading, imgs, fdefs = "", [], []
        for ln in lines:
            if ln.startswith("#") and not re.match(r"^#+ Table ", ln):
                heading = ln.lstrip("#").strip()
            m = re.match(DEF_TABLE[sec], ln)
            if m:
                key = m.group(1)
                if (sec, key) in tmap:
                    raise SystemExit(f"duplicate table {sec} {key}")
                n = len(T) + 1
                tmap[(sec, key)] = n
                T.append(dict(n=n, sec=sec, old=key, heading=heading, caption=short_caption(m.group(2)) or re.sub(r"^X\d+\. ", "", heading)))
            mi = IMG.match(ln)
            if mi:
                imgs.append(mi.group(1))
            mf = re.match(DEF_FIG[sec], ln)
            if mf:
                fdefs.append((mf.group(1), mf.group(2), heading))
        if len(imgs) != len(fdefs):
            raise SystemExit(f"{sec}: {len(imgs)} images but {len(fdefs)} figure captions")
        for img, (key, cap, heading) in zip(imgs, fdefs):
            n = len(F) + 1
            fmap[(sec, key)] = n
            F.append(dict(n=n, sec=sec, old=key, file=img, caption=short_caption(cap, 260), heading=heading))
    return T, F, tmap, fmap


# ============================================================ pass 2: transform one section
def transform(sec, snum, text, tmap, fmap):
    first, cont, ftok = TOK[sec]

    def rep_list(kind, m, tokpat_first, tokpat_cont, mp, label):
        word, seq = m.group(1), m.group(2)
        parts = re.split(f"({SEP})", seq)
        out, ntok = [], 0
        for p in parts:
            if re.fullmatch(SEP, p):
                out.append(p)
                continue
            k = key_of(sec, p)
            if (sec, k) not in mp:
                raise SystemExit(f"{sec}: unknown {kind} reference {p!r} in {m.group(0)!r}")
            out.append(f"{label}.{mp[(sec, k)]}")
            ntok += 1
        if ntok > 1 and not word.endswith("s"):
            word += "s"
        return f"{word} " + "".join(out)

    tab_re = re.compile(rf"(?<!DECISION )\b(Tables?) ((?:{first})(?:{SEP}(?:{cont}))*)(?![\w.]?\d)")
    fig_re = re.compile(rf"\b(Figures?) ((?:{ftok})(?:{SEP}(?:{ftok}))*)(?!\d)")
    out = []
    for ln in text.split("\n"):
        mi = IMG.match(ln)
        if mi:
            fid = next(fn for fn in FIGS if fn["file"] == mi.group(1))
            ln = f"![Figure M.{fid['n']}](../figures/final/{mi.group(1)}.png)"
            out.append(ln)
            continue
        # headings
        if ln.startswith("# "):
            ln = f"## {snum}. " + ln[2:]
        elif re.match(r"^## (Findings|Definitions|Limitations of this section)\s*$", ln):
            ln = "### " + ln[3:] + (" of this section" if ln.strip() == "## Findings" else "")
        elif re.match(r"^## (\d+)\. ", ln):
            ln = re.sub(r"^## (\d+)\. ", lambda m: f"### {snum}.{m.group(1)} ", ln)
        elif re.match(r"^## X(\d+)\. ", ln):
            ln = re.sub(r"^## X(\d+)\. ", lambda m: f"### {snum}.{m.group(1)} ", ln)
        elif re.match(r"^### (\d+)\.(\d+) ", ln):
            ln = re.sub(r"^### (\d+)\.(\d+) ", lambda m: f"#### {snum}.{m.group(1)}.{m.group(2)} ", ln)
        elif ln.startswith("### Table "):
            ln = "#" + ln
        elif ln.startswith("#"):
            raise SystemExit(f"{sec}: unhandled heading {ln!r}")
        # special references
        if sec == "rq1":
            ln = ln.replace("Notes to A1/A1b.", f"Notes to Tables M.{tmap[('rq1', 'A1')]} and M.{tmap[('rq1', 'A1b')]}.")
        if sec == "extras":
            ln = re.sub(r"\(X(\d{1,2})\)", lambda m: f"(§{snum}.{m.group(1)})", ln)
            ln = re.sub(r"(?<=the )X(\d)(?= caveat)", lambda m: f"§{snum}.{m.group(1)}", ln)  # W1 fix R4-SF5
        if sec == "rq2":
            ln = re.sub(r"(?:(?<=\()|(?<=in )|(?<=as ))§(\d)(?!\d)", lambda m: f"§{snum}.{m.group(1)}", ln)
        ln = tab_re.sub(lambda m: rep_list("table", m, first, cont, tmap, "M"), ln)
        ln = fig_re.sub(lambda m: rep_list("figure", m, ftok, ftok, fmap, "M"), ln)
        out.append(ln)
    return "\n".join(out).strip() + "\n"


LEFTOVER = [r"\bTables? [A-C]\d", r"RQ2-\d", r"\bTables? X\d", r"\bFigures? X\d", r"Figure RQ3\.",
            r"(?<!DECISION )\bTables? \d", r"\bFigures? \d", r"\]\(\.\./\.\./figures"]


# ============================================================ key findings
def tref(sec, key):
    return f"Table M.{TMAP[(sec, key)]}"


def trefs(sec, keys):
    return "Tables " + ", ".join(f"M.{TMAP[(sec, k)]}" for k in keys)


def fref(sec, key):
    return f"Figure M.{FMAP[(sec, key)]}"


def is_sig(r):
    return float(r["p_holm"]) < 0.05


def loss(r):
    return int(r["b_anchor_only_right"]) > int(r["c_variant_only_right"])


def bc2(r):
    return f"{r['b_anchor_only_right']}/{r['c_variant_only_right']}"


def kf_all():
    KF = []
    # Metal vs Mac CPU on all 450 maths items of one file (Qwen3.5 2B Q4_K_M-imml): Δ CPU − Metal with Newcombe CI
    k450 = next(r for r in load("rq3_xdevice_pairs.csv") if r["A"] == "Mac Metal" and r["B"] == "Mac CPU"
                and r["item_set"].startswith("ALL1050") and r["stratum"] == "cap:maths")
    kd_, klo_, khi_ = paired(k450["n"], k450["k_A"], k450["A_only"], k450["B_only"])
    assert kd_ < 0 and float(k450["p_mcnemar"]) >= 0.05  # text: 'scored lower', 'no detectable difference'
    T2 = load("rq2_tests_vs_anchor.csv")
    T2 = [r for r in T2 if r["variant"] in C.CORE_STEPS]  # core ladder only (Qwen3.5 2B extra recipes excluded)
    own = [r for r in T2 if r["rule"] == "lenient" and r["item_set"] == "own_full_set" and r["stratum"] in CAPS]
    t810 = [r for r in T2 if r["rule"] == "lenient" and r["item_set"] == "COMMON810" and r["stratum"] in CAPS]
    assert len(own) == 80 and len(t810) == 80, (len(own), len(t810))
    per_model_tabs = trefs("rq2", ["3", "7", "11", "15", "19"])

    # ---- KF1 imatrix Q4 vs stock Q4
    im = [r for r in own if r["variant"] == "Q4_K_M-imml"]
    im810 = [r for r in t810 if r["variant"] == "Q4_K_M-imml"]
    dl = [100 * float(r["delta"]) for r in im]
    raw_im = [r for r in im if float(r["p_mcnemar_exact"]) < 0.05]
    st = [r for r in own if r["variant"] == "Q4_K_M" and is_sig(r)]
    st810 = [r for r in t810 if r["variant"] == "Q4_K_M" and is_sig(r)]
    T810R = {(r["rule"], r["model"], r["stratum"]): r for r in T2
             if r["item_set"] == "COMMON810" and r["variant"] == "Q4_K_M" and r["stratum"] in CAPS}
    assert all(loss(r) for r in st + st810)
    st_models = sorted({r["model"] for r in st}, key=MODELS.index)

    def dci(r):  # Δ imml − stock with its Newcombe CI, recomputed from counts (no re-rounding of rounded CSV values)
        d, lo, hi = paired(r["n"], k_from_pct(r["acc_stock"], r["n"]),
                           r["b_stock_only"], r["c_imml_only"])
        assert abs(100 * d - float(r["delta_pts"])) < 0.006
        return f"{100 * d:+.1f} [{100 * lo:+.1f}, {100 * hi:+.1f}]"
    IEd = [r for r in load("extras_imatrix_effect.csv") if r["rule"] == "lenient" and r["stratum"] in CAPS]
    IEcw = {(r["model"], r["stratum"]): r for r in load("extras_imatrix_effect.csv") if r["rule"] == "capped_wrong"}
    SVI = {(r["model"], r["stratum"]): r for r in load("rq3_stock_vs_imatrix.csv")}

    def cw_cav(r):  # W1 fix R3-SF1 / R3-S3: the stock -> imml gain under capped = wrong, all items vs 810-item set
        a, b = IEcw[(r["model"], r["stratum"])], SVI[(r["model"], r["stratum"])]
        sa, sb = float(a["p_holm_4cap"]) < 0.05, float(b["cw_p_holm_4"]) < 0.05
        return (f"under capped = wrong the {ML[r['model']]} {CAPN[r['stratum']]} gain "
                f"{'stays Holm-significant' if sa else 'is not Holm-significant'} on all {a['n']} items "
                f"({a['b_stock_only']}/{a['c_imml_only']}, Holm p {fp(a['p_holm_4cap'])}) "
                f"{'and' if sa == sb else 'but'} {'is' if sb else 'not'}{' Holm-significant' if sb else ''} on the "
                f"{b['cw_n']}-item common set ({b['cw_b_stock_only']}/{b['cw_c_imml_only']}, Holm p "
                f"{fp(b['cw_p_holm_4'])}; {tref('rq3', '8')} caveat)")
    dsig = [r for r in IEd if float(r["p_holm_4cap"]) < 0.05]
    ov_sig = [r for r in load("extras_imatrix_effect.csv") if r["rule"] == "lenient" and r["stratum"] == "overall"
              and float(r["p"]) < 0.05]
    dns = [next(x for x in IEd if x["model"] == r["model"] and x["stratum"] == r["stratum"]) for r in st]
    dns = [r for r in dns if float(r["p_holm_4cap"]) >= 0.05]
    BFm = {(r["model"], r["version"]): r for r in load("extras_cap_mcnemar.csv")
           if r["rule"] == "lenient" and r["items"] == "both-finished maths"}
    st_bf = [(r, BFm[(r["model"], "Q4_K_M")]) for r in st if r["stratum"] == "cap:maths"
             and float(BFm[(r["model"], "Q4_K_M")]["p_holm"]) >= 0.05]
    KF.append(
        f"**Two separate results at 4 bits. (a) Q4_K_M-imml vs anchor (F16 or Q8_0): {sum(map(is_sig, im))} of "
        f"{len(im)} model × capability tests are Holm-significant. (b) Stock Q4_K_M vs anchor: {len(st)} Holm-significant "
        f"losses, in {len(st_models)} of 5 models. Tested directly per capability (Holm over 4 capabilities), stock vs "
        f"imatrix differs detectably only for "
        + "; ".join(f"{ML[r['model']]} {CAPN[r['stratum']]}" for r in dsig)
        + f" (overall, uncorrected p < 0.05: {len(ov_sig)} of 5 models, "
        + ("all gains" if all(float(r["delta_pts"]) > 0 for r in ov_sig) else "mixed signs")
        + "; key finding 13)** (RQ2, RQ3, Extras). "
        f"(a) Δ {rng(dl, signed=True)} points; smallest Holm p {fp(min(float(r['p_holm']) for r in im))}; on the "
        f"common 810-item set {sum(map(is_sig, im810))} of {len(im810)}. Uncorrected p < 0.05 only for "
        + "; ".join(f"{ML[r['model']]} {CAPN[r['stratum']]} {sd1(100 * float(r['delta']))} (p {fp(r['p_mcnemar_exact'])})"
                    for r in raw_im)
        + f". (b) Stock Q4_K_M has the same tensor types and bits per weight, no imatrix: "
        + "; ".join(f"{ML[r['model']]} {CAPN[r['stratum']]} {sd1(100 * float(r['delta']))} ({bc2(r)}, n {r['n_common']}, "
                    f"Holm p {fp(r['p_holm'])})" for r in st)
        + f" ({len(st810)} on the 810-item set"
        + "".join(f"; of these, {ML[r['model']]} {CAPN[r['stratum']]} is Holm-significant under lenient scoring only "
                  f"(Holm p " + " / ".join(fp(T810R[(x, r['model'], r['stratum'])]['p_holm'])
                                           for x in ('lenient', 'strict', 'capped_wrong'))
                  + " lenient / strict / capped = wrong)"
                  for r in st810 if not all(is_sig(T810R[(x, r['model'], r['stratum'])])
                                            for x in ('lenient', 'strict', 'capped_wrong')))
        + "). Direct stock → Q4_K_M-imml test (own item sets, Holm over the 4 "
        f"capabilities of each model): "
        + "; ".join(f"{ML[r['model']]} {CAPN[r['stratum']]} {sd1(r['delta_pts'])} ({r['b_stock_only']}/{r['c_imml_only']}, "
                    f"Holm p {fp(r['p_holm_4cap'])})" for r in dsig)
        + "; not detectable for "
        + "; ".join(f"{ML[r['model']]} {CAPN[r['stratum']]} ({dci(r)}, {r['b_stock_only']}/{r['c_imml_only']}, "
                    f"p {fp(r['p'])}, Holm p "
                    f"{fp(r['p_holm_4cap'])}"
                    + ("; the CI excludes 0 although p ≥ 0.05: borderline" if r["ci_test_disagree"] == "1" else "")
                    + ")" for r in dns)
        + ", so a significant stock loss next to a non-significant imatrix result does not by itself show that the "
        "imatrix is better. Caveats: the imml calibration text contains ARC-train, HellaSwag-train and GSM8K-train "
        "material (in-domain for commonsense, maths and multilingual; docs/QUANT_RECIPES.md); "
        + "; ".join(cw_cav(r) for r in dsig) + "; "
        + "; ".join(f"the {ML[r['model']]} stock maths loss is not Holm-significant on the items both runs finished "
                    f"({b['b_anchor_only']}/{b['c_variant_only']}, n {b['n']}, Holm p {fp(b['p_holm'])}; an "
                    f"outcome-selected subset)" for r, b in st_bf)
        + "; the Q8_0 anchors are themselves 8-bit files. Holm family: the 16 version-vs-anchor tests of one model "
        f"(4 versions × 4 capabilities), lenient scoring. No detectable difference is not proof of no difference "
        f"(detection limits in {tref('rq2', '26')}). Sources: `results/quant/acc/mac-<model>-<version>{{,-mc,-math30}}.jsonl` "
        f"→ `rq2_tests_vs_anchor.csv`, `extras_imatrix_effect.csv`, `extras_cap_mcnemar.csv`; {per_model_tabs}, "
        f"{tref('rq2', '22')}, {tref('rq3', '8')}, {tref('extras', 'X1c')}; {fref('rq2', '2')}.")

    # ---- KF2 what degrades first (R1, 810 set)
    FD = load("rq3_first_degrade.csv")
    LT = load("rq3_ladder_tests.csv")

    def lt(rule, iset, m, v, s):
        return next(r for r in LT if r["rule"] == rule and r["item_set"] == iset and r["model"] == m
                    and r["variant"] == v and r["stratum"] == s)

    def first(rule, iset, m):
        rows = {r["capability"]: r["R1_first_holm_sig_loss"] for r in FD if r["rule"] == rule and r["item_set"] == iset
                and r["model"] == m}
        rungs = [v for v in rows.values() if v != "none"]
        if not rungs:
            return None, [], rows
        best = min(rungs, key=RUNG_ORDER.index)
        return best, [c for c in CAPS if rows.get(c) == best], rows

    parts, count = [], {c: 0 for c in CAPS}
    for m in MODELS:
        rung, caps, _ = first("lenient", "COMMON810", m)
        if rung is None:
            q2 = [lt("lenient", "COMMON810", m, "Q2_K-imml", c) for c in CAPS]
            best = min(q2, key=lambda r: float(r["p_holm"]))
            parts.append(f"{ML[m]}: none through Q2_K-imml (closest: {CAPN[best['stratum']]} "
                         f"{sd1(best['delta_pts'])}, {best['b_anchor_only']}/{best['c_variant_only']}, Holm p "
                         f"{fp(best['p_holm'])})")
            continue
        for c in caps:
            count[c] += 1
        stats = []
        for c in caps:
            r = lt("lenient", "COMMON810", m, rung, c)
            stats.append(f"{CAPN[c]} {sd1(r['delta_pts'])} ({r['b_anchor_only']}/{r['c_variant_only']}, Holm p "
                         f"{fp(r['p_holm'])})")
        parts.append(f"{ML[m]}: {' and '.join(CAPN[c] for c in caps)} at {rung} — " + ", ".join(stats))
    sens = []
    for m in ("llama-3.2-1b-instruct", "qwen3.5-2b"):
        _, _, rows810 = first("lenient", "COMMON810", m)
        _, _, rowsall = first("lenient", "ALL1050", m)
        for c in CAPS:
            if rows810.get(c) != rowsall.get(c):
                r = lt("lenient", "ALL1050", m, rowsall[c], c) if rowsall[c] != "none" else None
                sens.append(f"{ML[m]} {CAPN[c]} falls at {rowsall[c]}" + (
                    f" ({sd1(r['delta_pts'])}, {r['b_anchor_only']}/{r['c_variant_only']}, n {r['n']}, Holm p "
                    f"{fp(r['p_holm'])})" if r else ""))
    rule_diff = []
    for rule in ("strict", "capped_wrong"):
        for r in FD:
            if r["rule"] != rule or r["item_set"] != "COMMON810":
                continue
            l = next(x for x in FD if x["rule"] == "lenient" and x["item_set"] == "COMMON810"
                     and x["model"] == r["model"] and x["capability"] == r["capability"])
            if l["R1_first_holm_sig_loss"] != r["R1_first_holm_sig_loss"]:
                rule_diff.append(f"{ML[r['model']]} {CAPN[r['capability']]}: {l['R1_first_holm_sig_loss']} (lenient) → "
                                 f"{r['R1_first_holm_sig_loss']} ({rule.replace('capped_wrong', 'capped = wrong')})")
    S3k = loadj("rq3_summary.json").get("knowledge_first_R2", [])
    q4n = {c: int(lt("lenient", "COMMON810", "qwen3.5-4b", "Q2_K-imml", c)["n"]) for c in ("cap:maths", "cap:multilingual")}
    FD = {(r["model"], r["capability"]): r["R1_first_holm_sig_loss"] for r in load("rq3_first_degrade.csv")
          if r["rule"] == "lenient" and r["item_set"] == "ALL1050"}
    assert any(FD[(m_, "cap:maths")] != FD[(m_, "cap:multilingual")] for m_ in MODELS if (m_, "cap:maths") in FD)
    KF.append(
        f"**Under rule R1, maths and multilingual maths are the first capabilities to fall in {count['cap:maths']} of "
        f"5 models, commonsense in {count['cap:commonsense']}, and knowledge in none"
        + (f"; under R2 (first rung with Δ ≤ −5 points) knowledge ties first in "
           + ", ".join(ML[x["model"]] + f" (at {x['rung']})" for x in S3k) if S3k else "")
        + "** (RQ3). Rule R1 = the first "
        f"imatrix rung (Q4_K_M-imml → Q3_K_M-imml → Q2_K-imml) with a Holm-significant loss against the anchor, "
        f"common 810-item set, lenient scoring; written in W1 (post hoc), not pre-registered. " + "; ".join(parts)
        + ". MGSM belongs to both maths and multilingual, so their R1 rungs are correlated and a tie is partly by "
        "construction (they need not tie: " + "; ".join(
            f"on the 1,050-item set {ML[m]} maths falls at {a}, multilingual at {b}" for m, a, b in (
                (m_, FD[(m_, "cap:maths")], FD[(m_, "cap:multilingual")]) for m_ in MODELS
                if (m_, "cap:maths") in FD) if a != b)
        + "). R1 depends on n: knowledge "
        "has n = 200 against commonsense n = 400, so a knowledge loss must be larger to count (Section 4 limitation "
        "'Rule dependence'). The two exceptions to the maths pattern, Qwen3.5 4B ('none') and Gemma 4 E2B (maths: no "
        "Holm-significant loss under lenient scoring), are the two models whose anchor ran on the Mac CPU; for the one "
        f"file run on both Mac backends the CPU scored {abs(100 * kd_):.1f} points lower on maths "
        f"({100 * kd_:+.1f} [{100 * klo_:+.1f}, {100 * khi_:+.1f}], p {fp(k450['p_mcnemar'])}: no detectable "
        "difference; limitation 3); a real shift of this size could shrink their measured losses. "
        f"Qwen3.5 4B's anchor also has only {q4n['cap:maths']} maths / {q4n['cap:multilingual']} multilingual items "
        f"(no th, bn, sw), so its maths tests have less power ({tref('rq2', '26')}). Sensitivity: on all 1,050 "
        "items, " + ("; ".join(sens) if sens else "no change") + "; under the other scoring rules, "
        + ("; ".join(rule_diff) if rule_diff else "no change")
        + f". Source: `results/quant/acc/mac-<model>-<version>{{,-mc,-math30}}.jsonl` → `rq3_first_degrade.csv`, "
        f"`rq3_ladder_tests.csv`; {trefs('rq3', ['1', '3', '5', '6'])}; {fref('rq3', '1')}.")

    # ---- KF3 Q2_K damage
    q2 = [r for r in own if r["variant"] == "Q2_K-imml"]
    pm = {m: sum(is_sig(r) for r in q2 if r["model"] == m) for m in MODELS}
    worst = min((r for r in q2 if is_sig(r)), key=lambda r: float(r["delta"]))
    q4b = min((r for r in q2 if r["model"] == "qwen3.5-4b"), key=lambda r: float(r["p_holm"]))
    q2810 = [r for r in t810 if r["variant"] == "Q2_K-imml"]
    # per-rung counts on the 810-item set, and tests whose verdict depends on the item set (W1 fix R4-SF3)
    rungs = ("Q2_K-imml", "Q3_K_M-imml", "Q4_K_M-imml")
    e810 = {(r["model"], r["variant"], r["stratum"]): r for r in t810}
    flip810 = [(r, e810[(r["model"], r["variant"], r["stratum"])]) for r in own if r["variant"] in rungs
               and is_sig(r) != is_sig(e810[(r["model"], r["variant"], r["stratum"])])]
    assert all(is_sig(o) and not is_sig(e) for o, e in flip810), "text says 'significant only on its own set'"
    KF.append(
        f"**Most of the measured damage appears at Q2_K-imml: {sum(pm.values())} of {len(q2)} tests are Holm-significant "
        f"losses, against {sum(is_sig(r) for r in own if r['variant'] == 'Q3_K_M-imml')} at Q3_K_M-imml and "
        f"{sum(map(is_sig, im))} at Q4_K_M-imml** (RQ2; own item sets, lenient). Per model at Q2_K-imml: "
        + ", ".join(f"{ML[m]} {pm[m]}/4" for m in MODELS)
        + f". Largest loss: {ML[worst['model']]} {CAPN[worst['stratum']]} {sd1(100 * float(worst['delta']))} points "
        f"({bc2(worst)}, n {worst['n_common']}, Holm p {fp(worst['p_holm'])}). Qwen3.5 4B shows no Holm-significant "
        f"loss at any version; its closest is {CAPN[q4b['stratum']]} {sd1(100 * float(q4b['delta']))} ({bc2(q4b)}, "
        f"uncorrected p {fp(q4b['p_mcnemar_exact'])}, Holm p {fp(q4b['p_holm'])}); its anchor lacks MGSM th, bn and "
        f"sw and ran on the Mac CPU (limitation 3: a CPU anchor may shrink the measured maths losses). On the 810-item set: "
        + ", ".join(f"{sum(is_sig(r) for r in t810 if r['variant'] == v)} at {v}" for v in rungs)
        + f" (of {len(q2810)} each)" + "".join(
            f"; {ML[o['model']]} {o['variant']} {CAPN[o['stratum']]} is Holm-significant only on its own set "
            f"(Holm p {fp(o['p_holm'])} at n {o['n_common']}, {fp(e['p_holm'])} at n {e['n_common']})"
            for o, e in flip810) + ". Source: `rq2_tests_vs_anchor.csv`; "
        f"{per_model_tabs}.")

    # ---- KF4 knowledge
    kn = [r for r in own if r["stratum"] == "cap:knowledge"]
    kn_sig = [r for r in kn if is_sig(r)]
    kn_noq2 = [100 * float(r["delta"]) for r in kn if r["variant"] != "Q2_K-imml"]
    hw = [100 * (float(r["newcombe_hi"]) - float(r["newcombe_lo"])) / 2 for r in kn]
    bycap = {c: sum(is_sig(r) and loss(r) for r in own if r["stratum"] == c) for c in CAPS}
    kn_raw = [r for r in kn if float(r["p_mcnemar_exact"]) < 0.05 and not is_sig(r)]
    q2d = {c: [100 * float(r["delta"]) for r in own if r["variant"] == "Q2_K-imml" and r["stratum"] == c]
           for c in ("cap:knowledge", "cap:commonsense")}
    capn = {c: sorted({int(r["n_common"]) for r in own if r["stratum"] == c}) for c in CAPS}
    A1o = {(r["model"], r["version"], r["stratum"]): r for r in load("rq1_accuracy_mac.csv")
           if r["item_set"] != "COMMON810" and "T606" not in r["backend"]}
    llm = {b: A1o.get(("llama-3.2-1b-instruct", "F16", f"bench:{b}")) for b in ("mmlu", "hellaswag")}
    KF.append(
        f"**Knowledge (MMLU) had the fewest Holm-significant losses ({bycap['cap:knowledge']} of 20; "
        + ", ".join(f"{CAPN[c]} {bycap[c]}" for c in CAPS if c != "cap:knowledge")
        + f"). This may partly reflect power (n = {'/'.join(map(str, capn['cap:knowledge']))} vs "
        f"{'/'.join(map(str, capn['cap:commonsense']))}) and answer format; it is not evidence of robustness** (RQ2). Knowledge tests have "
        f"n = {'/'.join(map(str, capn['cap:knowledge']))} against commonsense n = "
        f"{'/'.join(map(str, capn['cap:commonsense']))}, and MC answers are a single constrained letter while maths is "
        "generated reasoning under a 512-token cap. At Q2_K-imml the knowledge losses "
        f"({rng(q2d['cap:knowledge'], signed=True)}, mean {sum(q2d['cap:knowledge']) / 5:+.1f} points) are similar in "
        f"size to the commonsense losses ({rng(q2d['cap:commonsense'], signed=True)}, mean "
        f"{sum(q2d['cap:commonsense']) / 5:+.1f}). Floor effect: Llama 3.2 1B F16 scores "
        + ", ".join(f"{b.replace('mmlu', 'MMLU').replace('hellaswag', 'HellaSwag')} "
                    f"{pc(llm[b]['k'], llm[b]['n']):.1f} %" for b in llm if llm[b])
        + " against 25 % chance for 4-option MC, so its MC losses have little room. The one knowledge loss is "
        + "; ".join(f"{ML[r['model']]} {r['variant']} {sd1(100 * float(r['delta']))} ({bc2(r)}, Holm p {fp(r['p_holm'])})"
                    for r in kn_sig)
        + f". Above 2 bits the knowledge Δ ranges from {rng(kn_noq2, signed=True)} points. Uncorrected p < 0.05 but not "
        f"after Holm: " + "; ".join(f"{ML[r['model']]} {r['variant']} {sd1(100 * float(r['delta']))} (p "
                                    f"{fp(r['p_mcnemar_exact'])}, Holm p {fp(r['p_holm'])})" for r in kn_raw)
        + f". With n = 200 the Newcombe 95 % CI half-widths of the 20 knowledge Δ are {rng(hw)} points, so losses of a "
        f"few points cannot be ruled out. Source: `rq2_tests_vs_anchor.csv`; {per_model_tabs}.")

    # ---- KF5 model choice vs version
    N1 = loadj("rq1_numbers.json")["finding1"]
    A1 = {(r["model"], r["version"]): r for r in load("rq1_accuracy_mac.csv")
          if r["item_set"] == "COMMON810" and r["stratum"] == "overall" and "T606" not in r["backend"]}
    anc = []
    for m in MODELS:
        r = A1[(m, C.ANCHOR[m])]
        wl, wh = C.wilson(int(r["k"]), int(r["n"]))
        anc.append(f"{ML[m]} {C.variant_label(C.ANCHOR[m])} {pc(r['k'], r['n']):.1f} [{100 * wl:.1f}, "
                   f"{100 * wh:.1f}] (n {r['n']})")
    KF.append(
        f"**Down to Q3_K_M-imml, the choice of model moves accuracy far more than the choice of version** (RQ1). "
        f"Anchors on the {N1['n_716']} COMMON810 items every anchor completed (lenient): "
        + ", ".join(f"{ML[m]} {C.variant_label(C.ANCHOR[m])} {N1['anchors_716'][m]['acc']:.1f} "
                    f"[{N1['anchors_716'][m]['lo']:.1f}, {N1['anchors_716'][m]['hi']:.1f}]" for m in MODELS)
        + f" — a spread of {N1['anchor_spread_716']:.1f} points (the Qwen3.5 4B anchor has no MGSM th, bn, sw, the "
        f"hardest languages, so the full 810 items cannot be used; on each anchor's own items: " + "; ".join(anc)
        + "). Within each model, the anchor, Q4_K_M, Q4_K_M-imml and "
        f"Q3_K_M-imml lie within {rng(N1['within_anchor_to_q3'].values())} points of each other; Q2_K-imml is "
        f"{rng(N1['q2_gap'].values())} points below the anchor (point differences; the paired tests are in findings 1–4). "
        f"Source: `results/quant/acc/mac-<model>-<version>{{,-mc,-math30}}.jsonl` → `rq1_accuracy_mac.csv`, "
        f"`rq1_numbers.json`; {tref('rq1', 'A2')}; {fref('rq1', '2')}.")

    # ---- KF6 cross-device
    S3 = loadj("rq3_summary.json")
    XP = load("rq3_xdevice_pairs.csv")

    def xp(a, b, s, iset="COMMON810"):
        return next(r for r in XP if r["A"] == a and r["B"] == b and r["stratum"] == s and r["item_set"] == iset)

    ma = xp("Mac Metal", "Android CPU", "cap:maths")
    mo = xp("Mac Metal", "Android CPU", "overall")
    mk = xp("Mac Metal", "Android CPU", "cap:knowledge")
    mc = xp("Mac Metal", "Android CPU", "cap:commonsense")
    iv = S3["iphone_vs_mac_metal_810"]
    mo_d, mo_lo, mo_hi = paired(mo["n"], mo["k_A"], mo["A_only"], mo["B_only"])
    KF.append(
        f"**For one file, iPhone Metal and Mac Metal gave the same score on all {iv['n']} items; between Mac Metal and "
        f"the Android CPU about a fifth of maths items flip, while aggregate accuracy shows no detectable difference "
        f"({pc(mo['k_A'], mo['n']):.1f} vs {pc(mo['k_B'], mo['n']):.1f} %, Δ {100 * mo_d:+.1f} [{100 * mo_lo:+.1f}, "
        f"{100 * mo_hi:+.1f}] points, p {fp(mo['p_mcnemar'])})** (RQ3; Qwen3.5 2B Q4_K_M-imml, {mo['n']} items). "
        f"iPhone vs Mac Metal: {iv['flips']}/{iv['n']} score flips, {iv['same_text']}/{iv['n']} identical texts; across "
        f"all {S3['ios_metal_pairs']['pairs']} iPhone-vs-Mac-Metal pairs of the same file: {S3['ios_metal_pairs']['flips']} "
        f"flips in {S3['ios_metal_pairs']['n']:,} items. Mac Metal vs Android CPU: maths {ma['flips']}/{ma['n']} = "
        f"{pc(ma['flips'], ma['n']):.1f} [{100 * C.wilson(int(ma['flips']), int(ma['n']))[0]:.1f}, "
        f"{100 * C.wilson(int(ma['flips']), int(ma['n']))[1]:.1f}] % flips, knowledge {mk['flips']}/{mk['n']}, "
        f"commonsense {mc['flips']}/{mc['n']}; aggregate b/c {mo['A_only']}/{mo['B_only']}. Part of the Android-side "
        "flips may be session-to-session variation (the 810-item Android harness session differs from the same file's "
        "app and llama-server sessions; finding 7). The app equals llama-server on "
        f"{S3['parity_designated']['identical']}/{S3['parity_designated']['pairs']} designated phone × model pairs. "
        "Novelty: low–moderate (11_FINDINGS_PRIOR_ART §11.3 #5): wwoosshh (2026, blog) reports that a llama.cpp batch "
        "change alters many GSM8K texts but barely moves the score, and Cai et al. (2026) report phone CPU and GPU "
        "perplexity agreement; we found no published item-level, same-file comparison across Android CPU and Apple "
        "Metal (literature search of 2026-12-02, §11.4). The 810-item evidence rests on one file. "
        f"Sources: `results/raw/20261203-174731-ios-qwen3.5-2b-Q4_K_M-imml.jsonl`, "
        f"`results/quant/acc/mac-qwen3.5-2b-Q4_K_M-imml{{,-mc}}.jsonl`, "
        f"`results/quant/acc/android-qwen3.5-2b-Q4_K_M-imml-{{mc,math30}}.jsonl` → `rq3_xdevice_pairs.csv`, "
        f"`rq3_summary.json`; {trefs('rq3', ['10', '11', '13', '14'])}; {fref('rq3', '3')}.")

    # ---- KF7 noise floor
    FLc = S3["floor_label_counts"]
    NF = load("rq3_noise_floor_labels.csv")
    rep = xp("Mac Metal F16", "Mac Metal F16 (repeat)", "overall", "all")
    sdr = S3["same_device_repeats"]
    ah = sdr["android_harness"][0]

    def cnt(cap, lab, key="floor_label_counts"):
        return S3[key].get(f"{cap}|{lab}", 0)
    MCL = S3["maccpu_floor_labels"]
    mcf = S3["maccpu_floor"]["maths"]
    mc_above = [x for x in MCL if x["stratum"] == "cap:maths" and x["label"] == "above floor"]
    mc_pabove = [x for x in MCL if x["stratum"] == "cap:maths" and x["plabel"] == "above floor"]
    phi2m = next(x for x in MCL if x["model"] == "phi-4-mini-instruct" and x["variant"] == "Q2_K-imml"
                 and x["stratum"] == "cap:maths")
    assert phi2m["plabel"] == "above floor"
    assert not any("above" in x["label"] + x["plabel"] for x in MCL if x["model"] in ("gemma-4-e2b-it", "qwen3.5-4b"))
    NFa = [r for r in NF if r["floor"] == "android_cpu_810" and r["stratum"] == "cap:maths"]
    phi2 = next(r for r in NFa if r["model"] == "phi-4-mini-instruct" and r["variant_vs_anchor"] == "Q2_K-imml")
    phi2t = next(r for r in t810 if r["model"] == "phi-4-mini-instruct" and r["variant"] == "Q2_K-imml"
                 and r["stratum"] == "cap:maths")
    KF.append(
        f"**On maths, a backend change alone flips about a fifth of items ({ma['flips']}/{ma['n']} = "
        f"{pc(ma['flips'], ma['n']):.1f} % Mac Metal vs Android CPU; {mcf['flips']}/{mcf['n']} = "
        f"{pc(mcf['flips'], mcf['n']):.1f} % Mac Metal vs Mac CPU), the same order as quantization. On the "
        f"{ma['n']}-item Android floor no maths flip rate exceeds the floor ({cnt('maths', 'above floor')} of 20, CI "
        f"rule), but against the Mac CPU floor (on {mcf['n']} maths items, applied to all 20 model × version pairs on "
        f"their own maths items) {len(mc_above)} of 20 do under the CI rule ("
        + "; ".join(f"{ML[x['model']]} {x['variant']}, {pc(x['flips'], x['n']):.1f} % of {x['n']}" for x in mc_above)
        + f") and {len(mc_pabove)} of 20 under the paired rule** (RQ3). Rules: the CI rule (Wilson CIs do not overlap) is the fallback rule of the frozen "
        f"`bench.flips.floor_summary`; its primary rule, a paired McNemar test of quantization-only vs floor-only flips "
        f"(Holm within each model × version pair), gives the same Android-floor maths count "
        f"({cnt('maths', 'above floor', 'floor_label_counts_paired')} of 20) and, against the Mac CPU floor, puts "
        + ", ".join(f"{ML[x['model']]} {x['variant']} ({x['q_only']}/{x['f_only']}, Holm p {fp(x['p_holm'])})"
                    for x in mc_pabove)
        + " above it; it puts no Gemma 4 E2B or Qwen3.5 4B version above it, although for these two models (Mac CPU "
        f"anchors) it is the closer floor. Multiple choice: knowledge {cnt('knowledge', 'above floor')} and commonsense "
        f"{cnt('commonsense', 'above floor')} of 20 exceed the Android floor (CI rule). Within-floor does not mean "
        f"equal: a flip rate is undirected and says nothing about accuracy loss (e.g. Phi-4-mini Q2_K-imml maths is "
        f"'within the Android floor', {phi2['flips']}/{phi2['n']} flips, yet loses {sd1(100 * float(phi2t['delta']))} "
        f"points, {bc2(phi2t)}, Holm p {fp(phi2t['p_holm'])}; against the Mac CPU floor it is above, paired "
        f"{phi2m['q_only']}/{phi2m['f_only']}, Holm p {fp(phi2m['p_holm'])}). Backend flips are "
        f"balanced (aggregate {mo['A_only']}/{mo['B_only']}); quantization flips at low bits are often one-sided. Flip "
        "rates also depend on base accuracy, so applying one Qwen3.5 2B floor (one file, one Android session) to every "
        "model is only indicative, and the Gemma 4 E2B and Qwen3.5 4B anchor pairs also cross a backend. A repeat on "
        f"Mac Metal is exact (Qwen3.5 2B F16: {rep['flips']}/{rep['n']} maths flips; not tested for multiple choice). "
        "Session caveat: on the OUKITEL, "
        f"app and llama-server runs repeat exactly ({sdr['android_app_ref']['same']}/{sdr['android_app_ref']['n']} "
        f"identical texts), but the 810-item harness run used for the floor matches them on only {ah[2]}/{ah[1]} texts "
        f"({ah[3]} score flip), with equal prompt token counts; the cause is not recorded. Prior art: Singh (2026) "
        "reports that a non-quantization change flips as many items as quantization (novelty low–moderate; "
        "11_FINDINGS_PRIOR_ART §11.3 #4). Sources: `rq3_noise_floor_labels.csv`, `rq3_xdevice_pairs.csv`, "
        f"`rq3_summary.json`; {trefs('rq3', ['9', '9b', '12', '12b'])}; {fref('rq3', '2')}.")

    # ---- KF8 prompt speed on the ARM CPU
    RT = loadj("rq1_numbers.json")["pp_tg_ratio_vs_imml"]  # [pp Q3_K_M-imml, pp Q2_K-imml, tg Q2_K-imml] per model
    pp3 = [RT[m][0] for m in MODELS]
    pp2 = [RT[m][1] for m in MODELS]
    tg2 = [RT[m][2] for m in MODELS]
    BM = {(r["model"], r["version"]): r for r in load("extras_block_type_mix.csv")}
    b3 = [float(BM[(m, "Q3_K_M-imml")]["pct_q3k_q2k"]) for m in MODELS]
    b2 = [float(BM[(m, "Q2_K-imml")]["pct_q3k_q2k"]) for m in MODELS]
    KF.append(
        f"**On the OUKITEL C51 CPU, the 3- and 2-bit files process prompts at about half the speed of the 4-bit file** "
        f"(RQ1, Extras). One llama-bench sweep per file (`-r 3`; repeats of a file in other sweeps differ by up to "
        f"{100 * loadj('rq1_numbers.json')['bench_repeat_max_spread']:.1f} %). pp128 relative to Q4_K_M-imml, all 5 "
        f"models: Q3_K_M-imml "
        f"×{min(pp3):.2f}–×{max(pp3):.2f}, Q2_K-imml ×{min(pp2):.2f}–×{max(pp2):.2f}; generation (tg64) at Q2_K-imml "
        f"is only ×{min(tg2):.2f}–×{max(tg2):.2f}. Code reading at llama.cpp 5e03bdd: the CPU repack has a NEON + "
        f"dotprod path for Q4_K, Q5_K, Q6_K and Q8_0 but none for Q3_K or Q2_K, and the phone build reports NEON and "
        f"DOTPROD but no I8MM (`engine_info.system_info` in `results/app_inbox/*-android-*.meta.json`, "
        f"{tref('extras', 'X4c')}); these types hold "
        f"{min(b3):.0f}–{max(b3):.0f} % of the block-weight bytes in the Q3_K_M-imml files and "
        f"{min(b2):.0f}–{max(b2):.0f} % in the Q2_K-imml files. This is a code reading, not a profile. Novelty: "
        f"low–moderate (11_FINDINGS_PRIOR_ART §11.3 #3): Xiao et al. (2024) report prefill advantages of 4-bit over "
        f"3-bit on phones, and hardwiredagent (2026, non-peer-reviewed) reports Q3_K_M/Q2_K at about half of Q4_K_M "
        f"prompt speed on ARM Graviton servers with the same missing-kernel explanation; we found no phone measurement "
        f"of Q2_K prompt speed with a repack explanation (§11.4). Sources: `results/speed/20261205-222015-b.md`, "
        f"`20261205-152925-b.md`, `20261205-153642-b.md`, `20261206-141210-b.md`, `20261206-142305-b.md` → "
        f"`rq1_llama_bench.csv`; `results/quant/logs/*` → `extras_block_type_mix.csv`; "
        f"{tref('rq1', 'B4')}, {trefs('extras', ['X4a', 'X4c', 'X4d'])}; "
        f"{fref('rq1', '1')}, {fref('extras', 'X2')}.")

    # ---- KF9 device gap
    DG = loadj("rq1_numbers.json")["device_gap"]
    rat = {m: DG[m]["ratio"] for m in MODELS}
    # W2 fix R5-SF2 (completeness): power per iPhone run from rq1_numbers.json, so the confound is stated per pair
    dg_onb = [m for m in MODELS if (DG[m]["ios_onb"] or 0) > 0]
    assert {DG[m]["ios_mode"] for m in MODELS} == {"test"}
    KF.append(
        f"**The iPhone 16 Pro decodes {min(rat.values()):.1f}–{max(rat.values()):.1f}× faster than the OUKITEL C51 on "
        f"the same Q4_K_M-imml file** (RQ1). Sustained 30-item app rates, one run per phone and model (aggregate "
        f"decode rate = total generated tokens ÷ total generation time): "
        + ", ".join(f"{ML[m]} {DG[m]['ios_dec']:.1f} vs {DG[m]['and_dec']:.1f} tok/s" for m in MODELS)
        + f". Prompt processing differs by ×{min(DG[m]['pre_ratio'] for m in MODELS):.1f}–"
        f"×{max(DG[m]['pre_ratio'] for m in MODELS):.1f}. Not a controlled comparison: the iPhone runs were at "
        f"thermal state ≥ 2 for {rng([100 * DG[m]['ios_th_ge2'] for m in MODELS])} % of item samples; all {len(MODELS)} "
        f"were in test mode, {len(MODELS) - len(dg_onb)} of them on USB power throughout"
        + "".join(f" and the {ML[m]} one (`{DG[m]['ios_run'][:15]}`) on battery in {100 * DG[m]['ios_onb']:.0f} % of "
                  f"its samples" for m in dg_onb)
        + ", while the OUKITEL runs were unplugged, so the phones' power conditions differ for "
        f"{len(MODELS) - len(dg_onb)} of the {len(MODELS)} models; Metal and CPU also generate different texts with "
        "different token counts. Runs: iPhone "
        + ", ".join(f"`{DG[m]['ios_run'][:15]}`" for m in MODELS) + "; OUKITEL "
        + ", ".join(f"`{DG[m]['and_run'][:15]}`" for m in MODELS)
        + f" (`results/raw/<run>.jsonl`, `results/app_inbox/<run>.*`) → `rq1_app_runs.csv`, `rq1_numbers.json`; "
        f"{tref('rq1', 'B6')}.")

    # ---- KF10 thermal
    TH = load("extras_ios_thermal.csv")
    sh = [100 * float(r["share_ge2_items"]) for r in TH]
    dc = [float(r["decode_change_pct"]) for r in TH]
    tmax = sorted({int(r["max_state_items"]) for r in TH})
    unp = [r for r in TH if r["mode"] == "unplugged"]
    same = [r for r in TH if r["mode"] == "test" and any(u["model"] == r["model"] and u["variant"] == r["variant"]
                                                         for u in unp)]
    usb = [r for r in TH if r["mode"] == "test" and float(r["on_battery_share"]) == 0]  # W1 fix R4-SF4
    usb_part = [r for r in usb if float(r["charging_share"]) < 1]
    ios_lad = [r for r in TH if r["run"][:15] in {x["run_id"][:15] for x in load("rq1_app_runs.csv")
                                                    if x["platform"] == "ios" and "ios-ladder" in x["plan"]}]
    KF.append(
        f"**All {len(TH)} non-resumed 30-item iOS runs reached `thermalState` {'/'.join(map(str, tmax))} ('serious') "
        f"and none reached 3** (RQ1, Extras). {rng(sh)} % of the item samples (median {statistics.median(sh):.1f} %) "
        f"were at state ≥ 2, and decode speed fell by {abs(max(dc)):.0f}–{abs(min(dc)):.0f} % from the first to the "
        "last item with ≥ 32 output tokens. Only the OS thermal state was recorded (no temperature, clock or power), so "
        "throttling as a mechanism is not measured; the later item also has a longer prompt in every run, so the drop "
        f"mixes thermal state with context length; {len(usb)} "
        f"of the {len(TH)} runs were in test mode and on USB power throughout ({len(usb) - len(usb_part)} charging in "
        "every sample" + "".join(f", 1 {r['power'].replace(', ', ' / ')} (`{r['run'][:15]}`)" for r in usb_part)
        + "), which may add heat ("
        f"{sum(r['mode'] == 'test' and float(r['on_battery_share']) > 0 for r in TH)} test-mode runs were partly or "
        "wholly on battery). The one unplugged run ("
        + ", ".join(f"`{u['run'][:15]}`, {100 * float(u['share_ge2_items']):.1f} %" for u in unp)
        + ") also reached state 2, against "
        + ", ".join(f"{100 * float(r['share_ge2_items']):.1f} % (`{r['run'][:15]}`, "
                    + ("test mode but on battery" if float(r["on_battery_share"]) > 0 else "test mode, plugged in") + ")"
                    for r in same)
        + " for the same file; only the plugged-in run is a comparator for the charging confound. The 4 resumed runs are excluded (their samples span the interruption). "
        f"Sources: `results/app_inbox/*-ios-*.samples.jsonl`, `results/raw/2026*-ios-*.jsonl` → "
        f"`extras_ios_thermal.csv`, `rq1_app_runs.csv`; {trefs('extras', ['X8a', 'X8b'])} (all {len(TH)} runs), "
        f"{tref('rq1', 'B1')}; {fref('rq1', '4')} shows the {len(ios_lad)} non-resumed ladder runs.")

    # ---- KF11 energy
    EN = [r for r in load("rq1_energy.csv") if r["spike_file"] == "False"]
    EB = [r for r in load("extras_energy_bias.csv") if r["used"] == "1"]
    eb = [float(r["bias_pct"]) for r in EB]
    jpi = {r["model"]: float(r["J_per_item"]) for r in EN}
    wide = max(EN, key=lambda r: float(r["J_per_correct_sampling_hi"]) - float(r["J_per_correct_sampling_lo"]))
    KF.append(
        f"**At Q4_K_M-imml on the OUKITEL, one item costs {min(jpi.values()):.0f}–{max(jpi.values()):.0f} J, and energy "
        f"follows time** (RQ1; one unplugged 30-item app run per model, 21 of the 30 items are maths). J per item "
        f"(items-only current integral ÷ 30): "
        + ", ".join(f"{ML[m]} {jpi[m]:.0f}" for m in MODELS)
        + f". Mean power over the item samples is {rng([float(r['mean_power_items_W']) for r in EN], 2)} W in all five "
        f"runs. J per correct answer is {rng([float(r['J_per_correct']) for r in EN], 0)}, but with k of 30 correct its "
        f"sampling range is wide (e.g. {ML[wide['model']]} {float(wide['J_per_correct_sampling_lo']):,.0f}–"
        f"{float(wide['J_per_correct_sampling_hi']):,.0f} J). In the {len(EB)} runs with a battery-gauge drop of "
        f"≥ 10 points the integral reads {abs(max(eb)):.1f}–{abs(min(eb)):.1f} % below the gauge (nominal {C.BL.BATTERY_MAH:,} mAh), "
        f"so true values may be up to ×{loadj('rq1_numbers.json')['energy_bias']['factor_hi']:.3f} higher. This range "
        f"is a consistency check, not a correction: it scales with the true battery capacity, which was not measured "
        f"(a capacity about 10 % below nominal would remove most of it). The phone's charge counter is unusable for "
        f"most runs, energy exists only at 4 bits, and the planned Qwen3.5 2B Q2_K-imml energy run was never made. "
        f"iOS gives no energy reading. Sources: `results/app_inbox/<run>.samples.jsonl` and `results/raw/<run>.jsonl` → "
        f"`rq1_energy.csv`, `extras_energy_bias.csv`; {tref('rq1', 'C1')}, {tref('extras', 'X7')}; {fref('rq1', '3')}.")

    # ---- KF12 the 512 cap
    CR = [r for r in load("extras_cap_rates.csv") if r["item_set"] == "own items" and r["stratum"] == "cap:maths"]
    core = [r for r in CR if r["version"] in [C.ANCHOR[r["model"]]] + C.CORE_STEPS]
    assert len(core) == 25, len(core)
    lo = min(core, key=lambda r: int(r["capped"]) / int(r["n"]))
    hi = max(core, key=lambda r: int(r["capped"]) / int(r["n"]))
    T2o = [r for r in T2 if r["item_set"] == "own_full_set" and r["stratum"] in CAPS]
    verdict = {}
    for r in T2o:
        verdict.setdefault((r["model"], r["variant"], r["stratum"]), {})[r["rule"]] = r
    changed = [(k, v) for k, v in verdict.items() if len({is_sig(x) for x in v.values()}) > 1]
    verdict810 = {}
    for r in T2:
        if r["item_set"] == "COMMON810" and r["stratum"] in CAPS:
            verdict810.setdefault((r["model"], r["variant"], r["stratum"]), {})[r["rule"]] = r
    changed810 = [(k, v) for k, v in verdict810.items() if len({is_sig(x) for x in v.values()}) > 1]
    extra810 = [(k, v) for k, v in changed810 if k not in dict(changed)]
    TW = {(r["bits"], r["stratum"], r["rule"]): r for r in load("extras_cap_calibration_twins.csv")}
    tl, tc, tb = (TW[("Q2_K", "cap:maths", x)] for x in ("lenient", "capped_wrong", "both-finished"))
    raw_changes = [c for c in loadj("rq2_summary.json")["changes"] if c[0] == "raw"]
    BF = {(r["model"], r["version"]): r for r in load("extras_cap_mcnemar.csv")
          if r["rule"] == "lenient" and r["items"] == "both-finished maths"}
    bf_changed = [(k, verdict[(k[0], k[1], "cap:maths")]["lenient"], r) for k, r in BF.items()
                  if (float(r["p_holm"]) < 0.05) != is_sig(verdict[(k[0], k[1], "cap:maths")]["lenient"])]
    capr = {(r["model"], r["version"]): r for r in core}
    KF.append(
        f"**The 512-token cap shapes maths accuracy; the scoring rule changes {len(changed)} of {len(verdict)} Holm "
        f"verdicts on the own item sets and {len(changed810)} of {len(verdict810)} on the common 810-item set, all "
        f"borderline** "
        f"(Extras, RQ2). Capped maths answers range from {pc(lo['capped'], lo['n']):.1f} % ({ML[lo['model']]} "
        f"{lo['version']}, {lo['capped']}/{lo['n']}) to {pc(hi['capped'], hi['n']):.1f} % ({ML[hi['model']]} {hi['version']}, "
        f"{hi['capped']}/{hi['n']}) across the 25 core versions; no multiple-choice answer was capped. Verdict "
        f"changes across lenient / strict / capped = wrong: "
        + "; ".join(f"{ML[k[0]]} {k[1]} {CAPN[k[2]]} (Holm p " + " / ".join(fp(v[x]['p_holm']) for x in
                    ('lenient', 'strict', 'capped_wrong')) + ")" for k, v in changed)
        + " — Holm p just below 0.05 under strict scoring, so not a substantive difference between the rules. "
        + "".join(f"Under the MGSM cluster bootstrap (§5.11, a sensitivity analysis) the {RULEN[c['rule']]} "
                  f"{ML[c['model']]} {C.variant_label(c['variant'])} {CAPN[c['stratum']]} verdict is not significant "
                  f"(Holm p {fp(c['p_holm_cluster'])}). "
                  for c in _kf12_cluster(changed, "own_full_set"))
        + ("On the 810-item set the rule also changes "
           + "; ".join(f"{ML[k[0]]} {C.variant_label(k[1])} {CAPN[k[2]]} ({bc2(v['lenient'])} lenient, Holm p "
                       + " / ".join(fp(v[x]['p_holm']) for x in ('lenient', 'strict', 'capped_wrong'))
                       + " lenient / strict / capped = wrong)" for k, v in extra810)
           + ". "
           + "".join(f"Under the cluster bootstrap the {RULEN[c['rule']]} {ML[c['model']]} "
                     f"{C.variant_label(c['variant'])} {CAPN[c['stratum']]} verdict on the 810-item set is not "
                     f"significant either (Holm p {fp(c['p_holm_cluster'])}). "
                     for c in _kf12_cluster(extra810, "COMMON810"))
           if extra810 else "")
        + 
        f"Restricting maths to the items both runs finished (an outcome-selected subset; Holm over that model's 4 "
        f"both-finished tests) changes {len(bf_changed)} lenient verdicts: "
        + "; ".join(f"{ML[k[0]]} {k[1]} maths {bc2(l)} (Holm p {fp(l['p_holm'])}) → {r['b_anchor_only']}/"
                    f"{r['c_variant_only']}, n {r['n']} (Holm p {fp(r['p_holm'])})" for k, l, r in bf_changed)
        + f". Uncorrected per-language and GSM8K verdicts change in {len(raw_changes)} cases ({tref('rq2', '24')}). "
        "Cap status itself changes with quantization (e.g. Llama 3.2 1B maths capped "
        + " → ".join(f"{pc(capr[('llama-3.2-1b-instruct', v)]['capped'], capr[('llama-3.2-1b-instruct', v)]['n']):.1f} %"
                     for v in ("F16", "Q2_K-imml"))
        + " from F16 to Q2_K-imml), so part of a low-bit maths loss shows up as answers that hit the cap; whether a "
        "larger cap would recover them was not measured (§5.1 caveat). The rule does reverse one side "
        f"comparison: Qwen3.5 2B Q2_K-imml vs Q2_K-imen on maths is "
        f"{tl['b_imml_only']}/{tl['c_imen_only']} (p {fp(tl['p'])}) lenient but {tc['b_imml_only']}/{tc['c_imen_only']} "
        f"(p {fp(tc['p'])}) with capped = wrong, and {tb['b_imml_only']}/{tb['c_imen_only']} (p {fp(tb['p'])}, "
        f"n {tb['n']}) on items both runs finished. Sources: `finish_reason` in `results/quant/acc/mac-*.jsonl` → "
        f"`extras_cap_rates.csv`, `rq2_tests_vs_anchor.csv`, `extras_cap_mcnemar.csv`, `extras_cap_calibration_twins.csv`, "
        f"`rq2_summary.json`; "
        f"{trefs('extras', ['X1a', 'X1c', 'X1d', 'X1e'])}, {tref('rq2', '24')}; {fref('extras', 'X1')}.")

    # ---- KF13 imatrix effect and the maths-free control
    IE = [r for r in load("extras_imatrix_effect.csv") if r["rule"] == "lenient"]
    ie_sig = [r for r in IE if r["stratum"] in CAPS and r["p_holm_4cap"] and float(r["p_holm_4cap"]) < 0.05]
    ovr = {r["model"]: r for r in IE if r["stratum"] == "overall"}
    IK = {(r["rule"], r["comparator"], r["stratum"]): r for r in load("extras_imkn_tests.csv")}

    def ie_txt(r):
        n = int(r["n"])
        ks, ki = k_from_pct(r["acc_stock"], n), k_from_pct(r["acc_imml"], n)
        d, lo_, hi_ = paired(n, ks, r["b_stock_only"], r["c_imml_only"])
        assert ki - ks == int(r["c_imml_only"]) - int(r["b_stock_only"])
        return (f"{ML[r['model']]} {CAPN[r['stratum']]} {pc(ks, n):.1f} → {pc(ki, n):.1f} % (Δ {100 * d:+.1f} "
                f"[{100 * lo_:+.1f}, {100 * hi_:+.1f}], {r['b_stock_only']}/{r['c_imml_only']}, Holm p "
                f"{fp(r['p_holm_4cap'])})")
    ks, ki, kf = (IK[("lenient", x, "cap:maths")] for x in ("Q4_K_M", "Q4_K_M-imml", "F16"))
    # 'imatrix beats F16 on GSM8K' (Qwen3.5 2B, the imen file), computed here from results/quant/acc
    f16, imen = C.get_run("qwen3.5-2b", "F16"), C.get_run("qwen3.5-2b", "Q4_K_M-imen")
    gall = C.compare(f16, imen, "lenient", None, "bench:gsm8k", boot=0)
    gids = [i for i in C.common_ids(f16, imen, stratum="bench:gsm8k")
            if not C.is_capped(f16.rows[i]) and not C.is_capped(imen.rows[i])]
    gbf = C.compare(f16, imen, "lenient", set(gids), "bench:gsm8k", boot=0)
    gcap = {k: C.cap_rate(r, None, "bench:gsm8k") for k, r in (("F16", f16), ("imen", imen))}

    def dci(r):
        return f"{sd1(r['delta_pts'])} [{sd1(r['newcombe_lo'])}, {sd1(r['newcombe_hi'])}]"
    KF.append(
        f"**The stock → imatrix gain at Q4_K_M is Holm-significant only for Qwen3.5 2B maths; for that case a "
        f"calibration text with no maths gives a gain of similar size (point estimates: imkn vs stock {dci(ks)} vs imml vs stock "
        + "; ".join(f"{sd1(r['delta_pts'])}" for r in ie_sig if r["model"] == "qwen3.5-2b" and r["stratum"] == "cap:maths")
        + f" points; imkn − imml {dci(ki)}, {ki['b_comparator_only']}/{ki['c_imkn_only']}, p {fp(ki['p'])}: no "
        f"detectable difference)** (Extras; Qwen3.5 2B only, Q4_K_M only, maths only). Stock → Q4_K_M-imml with Holm "
        f"over the 4 capabilities of each model, own item sets: Holm-significant only for "
        + "; ".join(ie_txt(r) for r in ie_sig)
        + ". Overall Δ: " + ", ".join(f"{ML[m]} {100 * paired(ovr[m]['n'], k_from_pct(ovr[m]['acc_stock'], ovr[m]['n']), ovr[m]['b_stock_only'], ovr[m]['c_imml_only'])[0]:+.1f} (p {fp(ovr[m]['p'])})" for m in MODELS)
        + f". The imkn imatrix (`calib_know.txt`: ARC-train and HellaSwag-train text only) vs stock on maths: "
        f"{ks['b_comparator_only']}/{ks['c_imkn_only']} (p {fp(ks['p'])}); vs F16 {kf['b_comparator_only']}/"
        f"{kf['c_imkn_only']} (p {fp(kf['p'])}): no detectable difference. `calib_know.txt` is itself in-domain for "
        f"commonsense, which imkn was not tested on. The 'imatrix beats F16 on GSM8K' result is for the Q4_K_M-imen "
        f"file: {gall['b']}/{gall['c']} (p {fp(gall['p'])}) on all {gall['n']} GSM8K items but {gbf['b']}/{gbf['c']} "
        f"(p {fp(gbf['p'])}, n {gbf['n']}) on the items both runs finished, an outcome-selected subset; F16 caps "
        f"{100 * gcap['F16']['rate']:.1f} % of GSM8K answers vs {100 * gcap['imen']['rate']:.1f} % for imen "
        f"({tref('extras', 'X9c')}), so the cap may explain the 'beats F16' part; the stock → imml maths gain itself "
        + (lambda r, q: f"stays Holm-significant under capped = wrong ({r['b_stock_only']}/{r['c_imml_only']}, Holm p "
                        f"{fp(r['p_holm_4cap'])}; all {r['n']} maths items; on the {q['cw_n']}-item common-set subset "
                        f"{q['cw_b_stock_only']}/{q['cw_c_imml_only']}, Holm p {fp(q['cw_p_holm_4'])}, "
                        f"{tref('rq3', '8')} caveat). ")(
            next(r for r in load("extras_imatrix_effect.csv")
                 if r["model"] == "qwen3.5-2b" and r["rule"] == "capped_wrong" and r["stratum"] == "cap:maths"),
            next(r for r in load("rq3_stock_vs_imatrix.csv")
                 if r["model"] == "qwen3.5-2b" and r["stratum"] == "cap:maths"))
        + "Novelty: moderate; the calibration text is in-domain (GSM8K-train) "
        f"(11_FINDINGS_PRIOR_ART §0, §11.3). Sources: "
        f"`results/quant/acc/mac-*-Q4_K_M{{,-imml}}*.jsonl`, `results/quant/acc/mac-qwen3.5-2b-{{F16,Q4_K_M-imkn,"
        f"Q4_K_M-imen}}.jsonl` → `extras_imatrix_effect.csv`, `extras_imkn_tests.csv`; "
        f"{trefs('extras', ['X9a', 'X2a', 'X2b', 'X9c'])}, {tref('rq3', '8')}; {fref('extras', 'X4')}.")

    # ---- KF14 calibration language
    CL = {(r["bits"], r["rule"], r["items"]): r for r in load("extras_calibration_language.csv")}
    o4, ne4 = CL[("Q4_K_M", "lenient", "overall")], CL[("Q4_K_M", "lenient", "MGSM non-English (5 langs)")]
    d4, l4, h4 = paired(o4["n"], k_from_pct(o4["acc_imml"], o4["n"]), o4["b_imml_only"], o4["c_imen_only"])
    # quoted MDE ranges use valid cells only (mde_exceeds_psi = 0); † cells are listed (W1 fix R3-MF1 / C3-S1)
    lang_rows = [r for r in CL.values() if r["rule"] == "lenient" and re.fullmatch(r"MGSM [a-z]{2}", r["items"])]
    mde_lang = [float(r["mde80_pts"]) for r in lang_rows if r["mde_exceeds_psi"] == "0"]
    mde_lang4 = [float(r["mde80_pts"]) for r in lang_rows if r["mde_exceeds_psi"] == "0" and r["bits"] == "Q4_K_M"]
    dag = {b: [r["items"][5:] for r in lang_rows if r["mde_exceeds_psi"] == "1" and r["bits"] == b]
           for b in ("Q4_K_M", "Q2_K")}
    dag_txt = (f"for {sum(map(len, dag.values()))} language cells (" + "; ".join(
        f"{b} {', '.join(v)}" for b, v in dag.items() if v) + ") the discordance is too low for any shift to reach "
        f"80 % power ({tref('extras', 'X3a')} †)")
    # headline scope (W1 fix R3-MF1 overclaim), checked from the CSV
    nonen = ["MGSM non-English (5 langs)"] + [f"MGSM {l}" for l in ("zh", "ja", "th", "bn", "sw")]
    assert all(float(CL[(b, ru, k)]["p"]) >= 0.05 for b in ("Q4_K_M", "Q2_K") for ru in C.RULES for k in nonen)
    assert all(float(CL[("Q4_K_M", ru, "overall")]["p"]) >= 0.05 for ru in C.RULES)
    assert all(float(CL[("Q2_K", ru, "overall")]["p"]) >= 0.05 for ru in ("lenient", "strict"))
    q2c, q2g = CL[("Q2_K", "capped_wrong", "overall")], CL[("Q2_K", "capped_wrong", "GSM8K")]
    assert float(q2c["p"]) < 0.05 and float(q2c["delta_pts"]) > 0
    # W1 fix R4-MF1 / R4-N1 / R4-SF2 / R4-SF3: strict GSM8K row, net-discordant share, borderline non-English cells
    q2sg, q2lg, q2so = (CL[("Q2_K", "strict", "GSM8K")], CL[("Q2_K", "lenient", "GSM8K")],
                        CL[("Q2_K", "strict", "overall")])
    assert float(q2sg["p"]) < 0.05 and float(q2sg["delta_pts"]) > 0 and float(q2lg["p"]) >= 0.05
    # W2 fix R5-N1 / R5-SF1 / R5-SF2: the strict GSM8K test is uncorrected; its Holm-tested capability (maths) is not
    q2sm = CL[("Q2_K", "strict", "maths")]
    assert q2sg["p_holm_4cap"] == "" and float(q2sm["p_holm_4cap"]) >= 0.05
    net = int(q2c["c_imen_only"]) - int(q2c["b_imml_only"])
    netg = int(q2g["c_imen_only"]) - int(q2g["b_imml_only"])
    assert 0.5 < netg / net < 0.9, (netg, net)

    def dci(r):
        return f"{float(r['delta_pts']):+.1f} [{float(r['newcombe_lo']):+.1f}, {float(r['newcombe_hi']):+.1f}]"
    bord = [r for r in CL.values() if r["items"] in nonen
            and (float(r["newcombe_lo"]) > 0 or float(r["newcombe_hi"]) < 0)]
    assert all(float(r["p"]) >= 0.05 for r in bord)
    bord_txt = "; ".join(
        f"{r['bits']} {r['items']} {r['rule'].replace('capped_wrong', 'capped = wrong')} "
        f"{r['b_imml_only']}/{r['c_imen_only']}, p {fp(r['p'])}, Δ {dci(r)} (CI excludes 0)"
        + "".join(f"; {ru.replace('capped_wrong', 'capped = wrong')} p {fp(CL[(r['bits'], ru, r['items'])]['p'])}"
                  for ru in C.RULES if ru != r["rule"])
        for r in bord)
    d2, l2_, h2 = paired(q2c["n"], k_from_pct(q2c["acc_imml"], q2c["n"]), q2c["b_imml_only"], q2c["c_imen_only"])
    capg = {"Q2_K-imml": dict(k=q2g["capped_imml"], n=q2g["n"]), "Q2_K-imen": dict(k=q2g["capped_imen"], n=q2g["n"])}
    KR = {(r["bits"], r["text"]): r for r in load("extras_kld_by_text.csv")}
    KL = {k: float(r["imml_vs_imen_pct"]) for k, r in KR.items()}

    def kse(t):
        r = KR[("Q2_K", t)]
        return abs(float(r["kld_imml"]) - float(r["kld_imen"])) / (float(r["kld_imml_err"]) ** 2
                                                                    + float(r["kld_imen_err"]) ** 2) ** 0.5
    KF.append(
        f"**Calibration language (maths + 5 languages vs English) shows no detectable effect on non-English accuracy, "
        f"and none overall at Q4_K_M (all three scoring rules) or at Q2_K under lenient and strict scoring; at Q2_K "
        f"under capped = wrong the English imatrix is better overall, mostly through English GSM8K; under strict "
        f"scoring its English GSM8K advantage rests on one uncorrected test ({q2sg['b_imml_only']}/"
        f"{q2sg['c_imen_only']}, p {fp(q2sg['p'])}) outside the Holm family, while the Holm-tested maths capability "
        f"shows no detectable difference ({q2sm['b_imml_only']}/{q2sm['c_imen_only']}, Holm p {fp(q2sm['p_holm_4cap'])}); "
        f"KL divergence point estimates differ, descriptively, at Q2_K** (Extras; Qwen3.5 2B). At Q2_K under capped = wrong: "
        f"{100 * d2:+.1f} [{100 * l2_:+.1f}, {100 * h2:+.1f}], {q2c['b_imml_only']}/{q2c['c_imen_only']}, p {fp(q2c['p'])}; "
        f"GSM8K {q2g['b_imml_only']}/{q2g['c_imen_only']} ({netg} of the {net} net discordant items), where Q2_K-imml hits the cap on "
        f"{capg['Q2_K-imml']['k']}/{capg['Q2_K-imml']['n']} items against {capg['Q2_K-imen']['k']}/"
        f"{capg['Q2_K-imen']['n']} for Q2_K-imen; this is consistent with a runaway-length effect (not tested). Under strict "
        f"scoring, English GSM8K alone also favours the English imatrix ({dci(q2sg)}, {q2sg['b_imml_only']}/"
        f"{q2sg['c_imen_only']}, p {fp(q2sg['p'])}, uncorrected and outside the Holm family; strict maths "
        f"{q2sm['b_imml_only']}/{q2sm['c_imen_only']}, Holm p {fp(q2sm['p_holm_4cap'])}; lenient {q2lg['b_imml_only']}/{q2lg['c_imen_only']}, "
        f"p {fp(q2lg['p'])}), while strict overall does not ({q2so['b_imml_only']}/{q2so['c_imen_only']}, "
        f"p {fp(q2so['p'])}). Q4_K_M overall: {o4['b_imml_only']}/{o4['c_imen_only']} "
        f"(p {fp(o4['p'])}), Δ {100 * d4:+.1f} [{100 * l4:+.1f}, {100 * h4:+.1f}]; non-English "
        f"MGSM {ne4['b_imml_only']}/{ne4['c_imen_only']} (p {fp(ne4['p'])}). Minimum detectable difference at 80 % "
        f"power (lenient rows): about {float(ne4['mde80_pts']):.0f} points for pooled non-English MGSM and "
        f"about {min(mde_lang4):.0f}–{max(mde_lang4):.0f} points per language at Q4_K_M (n = 50; {min(mde_lang):.0f}–"
        f"{max(mde_lang):.0f} across Q4_K_M and Q2_K); {dag_txt}. "
        + (f"Borderline non-English cell{'s' if len(bord) > 1 else ''}: {bord_txt}. " if bord else "")
        + f"At Q2_K the multilingual imatrix's KLD relative to the English "
        f"one is {KL[('Q2_K', 'ja')]:+.0f} % (ja), {KL[('Q2_K', 'bn')]:+.0f} % (bn) and {KL[('Q2_K', 'en')]:+.0f} % "
        f"(en) as point estimates, i.e. {kse('ja'):.1f}, {kse('bn'):.1f} and {kse('en'):.1f} combined standard errors "
        "(not tested; each language text is 8 machine-translated problems). Novelty: low; this replicates a known result "
        f"(11_FINDINGS_PRIOR_ART §11.3). Sources: `results/quant/acc/mac-qwen3.5-2b-{{Q4_K_M,Q2_K}}-{{imml,imen}}"
        f"{{,-mc}}.jsonl`, `results/quant/kld.csv` → `extras_calibration_language.csv`, `extras_kld_by_text.csv`; "
        f"{trefs('extras', ['X3a', 'X3b'])}.")

    # ---- KF15 file size and memory
    TB = {(r["model"], r["version"]): float(r["tensor_bytes"]) for r in load("extras_file_sizes.csv")}
    FS = {k: 100 * (v / TB[(k[0], "Q4_K_M")] - 1) for k, v in TB.items()}
    others = [FS[(m, "Q2_K-imml")] for m in MODELS if m != "gemma-4-e2b-it"]
    GB = {r["version"]: r for r in load("extras_gemma_breakdown.csv")}
    g2 = GB["Q2_K-imml"]
    share = 100 * int(g2["ple_bytes"]) / int(g2["total_tensor_bytes"])
    LM = load("extras_load_mode_memory.csv")
    dflt = {r["file"]: int(r["VmHWM_kB"]) for r in LM if r["setting"] == "default"}

    def chg(r):
        return 100 * (int(r["VmHWM_kB"]) / dflt[r["file"]] - 1)
    lmn = [chg(r) for r in LM if r["setting"] == "--load-mode none"]
    both = next(r for r in LM if r["setting"] == "--load-mode none --lazy-mode on")
    dfa = {r["file"]: int(r["RssAnon_kB"]) for r in LM if r["setting"] == "default"}

    def cha(r):
        return 100 * (int(r["RssAnon_kB"]) / dfa[r["file"]] - 1)
    an_ng = [cha(r) for r in LM if r["setting"] == "--load-mode none" and not r["file"].startswith("gemma")]
    an_g = cha(next(r for r in LM if r["setting"] == "--load-mode none" and r["file"].startswith("gemma")))
    assert min(an_ng) > 0 and an_g > 0 and cha(both) > 0
    KF.append(
        f"**Gemma 4 E2B barely shrinks at low bits, and two load settings lower peak resident memory (VmHWM)** (Extras). Tensor size from "
        f"stock Q4_K_M to Q2_K-imml: Gemma {FS[('gemma-4-e2b-it', 'Q2_K-imml')]:+.1f} %, the other four "
        f"{min(others):+.1f} to {max(others):+.1f} %. Its `per_layer_token_embd` table stays Q6_K in every k-quant "
        f"file and is {share:.0f} % of the Q2_K-imml tensor bytes (GGUF headers). On the OUKITEL, `--load-mode none` "
        f"changes peak resident memory (VmHWM) by {min(lmn):+.1f} to {max(lmn):+.1f} % (3 files); only with "
        f"`--lazy-mode on` as well does Gemma reach {chg(both):+.1f} %. The saving is entirely in file-backed "
        f"(mmapped, reclaimable) pages. Anonymous memory (RssAnon) rises with `--load-mode none` "
        f"({min(an_ng):+.0f} to {max(an_ng):+.0f} %; Gemma {an_g:+.0f} %, or {cha(both):+.0f} % with `--lazy-mode on` "
        f"as well), so whether these settings reduce memory pressure was not tested. One measurement per file and "
        f"setting; speed with these settings was not measured. Not adopted (decision F5). "
        f"Sources: GGUF headers in `models/`, `results/quant/logs/*`, `results/speed/mem-20261202.txt` → "
        f"`extras_file_sizes.csv`, `extras_gemma_breakdown.csv`, `extras_load_mode_memory.csv`; "
        f"{trefs('extras', ['X5a', 'X5b', 'X6'])}; {fref('extras', 'X3')}.")
    # ---------------- W3a additions (2026-12-12; examiner actions M6, M8, M11), appended so that 1–15 keep their numbers
    R0 = loadj("rq3_summary.json")["R0"]
    mmf = R0["maths_or_multilingual_first"]
    h4 = R0["imml4_hits"]
    assert all(h["p_holm"] >= 0.05 for h in h4)
    KF.append(
        f"**Under the planning rule R0, written before the ladder data, maths or multilingual maths is still first to "
        f"fall, or tied first, in {len(mmf['r0'])} of 5 models (R1: {len(mmf['r1'])} of 5); but without Holm the "
        f"4-bit imatrix result does not hold** (RQ3, W3a). R0 (`FYP Guide/04_EXPERIMENT_GUIDE.md` §8; file last "
        f"modified {R0['plan_file_mtime'][:10]}; no commit history) = first rung with Δ ≤ −5 points and a Newcombe CI "
        f"upper bound < 0, no multiplicity correction. With stock Q4_K_M as a 4-bit rung the count is "
        f"{len(mmf['r0s'])} of 5, and {len({h['model'] for h in R0['stock4_hits']})} models first fall at 4 bits, in "
        "the stock file. Without Holm, R0 flags "
        + "; ".join(f"{ML[h['model']]} {h['capability']} at Q4_K_M-imml (Δ {100 * h['delta']:+.1f} "
                    f"[{100 * h['ci'][0]:+.1f}, {100 * h['ci'][1]:+.1f}], p {fp(h['p'])}, Holm p {fp(h['p_holm'])})"
                    for h in h4)
        + ", so key finding 1(a) depends on the Holm correction that the same plan asks for. R1 and R2 are post hoc "
        f"(limitation 10). Sources: `rq3_ladder_tests.csv`, `rq3_first_degrade.csv` (R0 columns); "
        f"{trefs('extras', ['X10a', 'X10b'])}.")
    CB = loadj("rq2_summary.json")["cluster_bootstrap_W3a"]
    lv = CB["losses_per_version"]
    KF.append(
        f"**Treating the 6 MGSM languages of a problem as one cluster changes {CB['verdict_changes_lenient']} of "
        f"{CB['n_tests_in_families'] // 3} unique lenient Holm verdicts ({CB['verdict_changes']} of "
        f"{CB['n_tests_in_families']} over the three scoring rules and two item sets), in both directions; "
        f"{CB['verdict_changes_lenient_boundary']} of the lenient and {CB['verdict_changes_boundary']} of all changes "
        f"are boundary cases** (RQ2, W3a). Cluster bootstrap over MGSM problems (B = {CB['boot']:,}; Monte Carlo SE "
        f"of each p ≤ {CB['max_mc_se_p']:.4f}) for the {CB['n_tests_clustered']} unique pooled maths and multilingual "
        f"tests, Holm re-run within each 16-test family ({CB['n_families_per_rule']} unique families per rule: the own "
        f"item set of {', '.join(ML[m] for m in CB['duplicate_own_set_models'])} is the 810 set and is counted once). "
        "Boundary = cluster "
        f"Holm p within ±{CB['boundary_halfwidth']} of 0.05 ({CB['boundary_unchanged']} further boundary tests keep "
        "their verdict). Holm-significant losses per version, own item sets, lenient (McNemar → cluster): "
        + ", ".join(f"{C.variant_label(v)} {lv['lenient:' + v][0]} → {lv['lenient:' + v][1]} of {lv['lenient:' + v][2]}"
                    for v in C.CORE_STEPS)
        + f". The cluster-bootstrap SD of Δ is {CB['sd_ratio_lenient'][0]:.2f}–{CB['sd_ratio_lenient'][2]:.2f} times "
        f"the item-level SD (median {CB['sd_ratio_lenient'][1]:.2f}). A sensitivity analysis; the McNemar results "
        f"remain the reported results. Sources: `rq2_cluster_bootstrap.csv`; {trefs('extras', ['X11a', 'X11b', 'X11c'])}.")
    GD = [r for r in load("guidance.csv") if r["decode_floor_tps"] == "5.0" and r["role"] == "recommended"]
    GC = [r for r in load("guidance_candidates.csv") if r["device"] == "android" and r["task"] == "knowledge"]
    excl = [m for m in MODELS if all(float(r["decode_tps"]) < 5.0 for r in GC if r["model"] == m)]
    near = sorted({x.strip() for r in GD if r["device"] == "android" for x in r["near_floor_files"].split(";") if x.strip()})
    dev_lab = {"iphone": "iPhone 16 Pro", "android": "OUKITEL C51", "mac": "MacBook Air M1 (8 GB)"}
    task_lab = {"knowledge": "knowledge", "commonsense": "commonsense", "en_maths": "English maths",
                "ml_maths": "multilingual maths"}
    KF.append(
        "**Deployment guidance (rule written after the results): at a decode floor of 5 tok/s, the most accurate "
        "eligible file per device and task is** (Extras, W3a) "
        + "; ".join(f"{dev_lab[d]}: " + ", ".join(f"{task_lab[r['task']]} {ML[r['model']]} {C.variant_label(r['version'])}"
                                                   f" {float(r['acc_pct']):.1f} %" for r in GD if r["device"] == d)
                    for d in dev_lab)
        + ". Candidates = the 20 quantized core files; fits memory = completed a run on the device; accuracy = Mac, "
        "lenient, common 810-item set. Most recommendations show no detectable difference from several other files. "
        f"On the OUKITEL C51 the floor excludes {', '.join(ML[m] for m in excl)} (llama-bench tg64 below 5 tok/s for "
        f"every file) and lies within 10 % of {len(near)} files ({', '.join(near)}). "
        + _kf18_sustained(GD) +
        " Sources: `guidance.csv`, `guidance_candidates.csv`, `guidance_app_tg64_ratios.csv`; "
        f"{trefs('extras', ['X12a', 'X12b'])}.")
    return KF


def _kf18_sustained(GD):
    """W3a fix (SF-R3): the OUKITEL floor uses llama-bench tg64; what the measured app/tg64 ratios imply for the
    Qwen3.5 2B picks (an extrapolation; guidance.md caveat 3)."""
    S = loadj("guidance_oukitel_sustained.json")
    picks = sorted({r["version"] for r in GD if r["device"] == "android" and r["model"] == "qwen3.5-2b"},
                   key=C.CORE_STEPS.index)
    fl = S["floor"]
    parts = []
    for x, mode in S["qwen2b_ratios"]:
        below = [v for v in picks if S["qwen2b_picks_tg64"][v] * x < fl]
        parts.append(f"at the Qwen3.5 2B {mode}-mode ratio ({x:.2f}) "
                     + (", ".join(f"{C.variant_label(v)} ({S['qwen2b_picks_tg64'][v] * x:.2f})" for v in below)
                        + (" falls" if len(below) == 1 else " fall") + f" below {fl:.0f} tok/s" if below else
                        f"all stay at or above {fl:.0f} tok/s"))
    below_min = [v for v in picks if S["qwen2b_picks_tg64"][v] * S["ratio_min"] < fl]
    return (f"The OUKITEL floor uses llama-bench tg64, which exceeds the sustained app decode rate (app/tg64 "
            f"{S['ratio_min']:.2f}–{S['ratio_max']:.2f} over {S['n_runs']} app runs): applied to the Qwen3.5 2B picks "
            "(an extrapolation; §5.12 caveat 3), " + "; ".join(parts)
            + f"; at the lowest ratio ({S['ratio_min']:.2f}) "
            + (f"all {len(picks)}" if len(below_min) == len(picks) else f"{len(below_min)} of the {len(picks)}")
            + " picked Qwen3.5 2B files fall below it.")


RULEN = {"lenient": "lenient", "strict": "strict", "capped_wrong": "capped = wrong"}


def _kf12_cluster(changed, item_set):
    """W3a cross-reference (SF6, SF-R7): rule-dependent verdicts of key finding 12 that are Holm-significant under
    McNemar and lose significance under the MGSM cluster bootstrap, matched on item set. The cluster bootstrap counts
    the own-set families of models whose own set is the 810 set once, under COMMON810, so for those models an
    own-set entry is matched to the COMMON810 change."""
    CB = loadj("rq2_summary.json")["cluster_bootstrap_W3a"]
    dup = set(CB["duplicate_own_set_models"])
    keys = {tuple(k) for k, _ in changed}
    ok = lambda c: c["item_set"] == item_set or (item_set == "own_full_set" and c["item_set"] == "COMMON810"
                                                 and c["model"] in dup)
    out, seen = [], set()
    for c in CB["changes"]:
        k = (c["model"], c["variant"], c["stratum"])
        if k in keys and ok(c) and (k, c["rule"]) not in seen and c["p_holm_mcnemar"] < 0.05:
            seen.add((k, c["rule"]))
            out.append(c)
    return out


# ============================================================ limitations (numbers computed here or from section CSVs)
def read_jsonl(path):
    with open(path, encoding="utf-8") as f:
        return [json.loads(x) for x in f if x.strip()]


def limitations():
    _cb = loadj("rq2_summary.json")["cluster_bootstrap_W3a"]
    R = C.RESULTS
    lo, hi = C.wilson(15, 30)
    A2 = {(r["model"], r["variant"], r["stratum"], r["rule"]): r for r in load("rq2_accuracy.csv")}
    q4 = A2[("qwen3.5-4b", "Q8_0-cpu", "cap:maths", "lenient")]
    q4langs = [s for s in ("lang:en", "lang:zh", "lang:ja", "lang:th", "lang:bn", "lang:sw")
               if A2[("qwen3.5-4b", "Q8_0-cpu", s, "lenient")]["n_full"] not in ("", "0")]
    XP = load("rq3_xdevice_pairs.csv")
    mc = next(r for r in XP if r["A"] == "Mac Metal" and r["B"] == "Mac CPU" and r["item_set"].startswith("ALL1050")
              and r["stratum"] == "cap:maths")
    CR = [r for r in load("extras_cap_rates.csv") if r["item_set"] == "own items" and r["stratum"] == "cap:maths"]
    core = [pc(r["capped"], r["n"]) for r in CR if r["version"] in [C.ANCHOR[r["model"]]] + C.CORE_STEPS]  # from counts
    # translation log: results/quant/translate.log, one line per logged translation "[i/N] id k tok stop|length"
    tl = [ln for ln in open(os.path.join(R, "quant", "translate.log"), encoding="utf-8") if re.match(r"^\[\d+/\d+\]", ln)]
    tl_len = [ln for ln in tl if ln.rstrip().endswith(" length")]
    # October pilot: results/raw/smoke-{mac,ios,android}.jsonl; real vs pinned prompt date on the same phone and file
    sm = {d: {r["item_id"]: r for r in read_jsonl(os.path.join(R, "raw", f"smoke-{d}.jsonl"))}
          for d in ("mac", "ios", "android")}
    common = set.intersection(*(set(v) for v in sm.values()))
    disagree = sum(len({int(sm[d][i]["correct"]) for d in sm}) > 1 for i in common)
    pin = {r["item_id"]: r for r in read_jsonl(os.path.join(R, "raw", "ref-android-pinned.jsonl"))}
    cp = set(pin) & set(sm["android"])
    same_txt = sum(pin[i]["output_text"] == sm["android"][i]["output_text"] for i in cp)
    flips = sum(int(pin[i]["correct"]) != int(sm["android"][i]["correct"]) for i in cp)
    EB = load("extras_energy_bias.csv")
    used = [float(r["bias_pct"]) for r in EB if r["used"] == "1"]
    EN = load("rq1_energy.csv")
    spike_e = [r["run_id"] for r in EN if r["spike_file"] == "True"]
    PA = [r for r in load("rq3_parity.csv") if r["designated"] == "True" and r["model"] == "llama-3.2-1b-instruct"]
    S3 = loadj("rq3_summary.json")
    ah = S3["same_device_repeats"]["android_harness"][0]
    # 30-item app request set: MC vs maths items, checked on every 30-item app run
    mix = set()
    for a in C.discover_apps():
        if a["n"] == 30:
            mix.add(sum(C.items()[i]["benchmark"] in ("gsm8k", "mgsm") for i in a["items"]))
    assert len(mix) == 1, mix
    n_math30 = mix.pop()
    a810 = next(r for r in load("rq1_accuracy_mac.csv") if r["model"] == "qwen3.5-4b" and r["version"] == "Q8_0-cpu"
                and r["item_set"] == "COMMON810" and r["stratum"] == "overall")
    spread = 100 * loadj("rq1_numbers.json")["bench_repeat_max_spread"]
    kmin = next(k for k in range(1, 50) if C.mcnemar(k, 0) < 0.05)  # fewest one-sided discordant pairs for p < 0.05
    lang_n = sorted({int(r["n_common"]) for r in load("rq2_tests_vs_anchor.csv") if r["stratum"].startswith("lang:")
                     and r["rule"] == "lenient" and int(r["n_common"]) > 0})
    part = {name: sum(1 for _ in open(os.path.join(C.ACC_DIR, name), encoding="utf-8"))
            for name in ("mac-qwen3.5-2b-Q2_K-imkn.jsonl", "android-qwen3.5-2b-Q2_K-imml-math30.jsonl")}
    g_bpw = next(float(r["bpw"]) for r in load("rq2_bpw.csv") if r["model"] == "gemma-4-e2b-it"
                 and r["variant"] == "Q2_K-imml")
    # Qwen3.5 4B anchor: rows run with --no-repack (W1 fix R1-SF7), counted from the file
    _q4rows = read_jsonl(os.path.join(C.ACC_DIR, "mac-qwen3.5-4b-Q8_0-cpu-math30.jsonl"))
    _nr = [r for r in _q4rows if "--no-repack" in str(r.get("engine_args"))]
    assert _nr and all("--no-repack" in str(r.get("engine_args")) for r in _q4rows[-len(_nr):]), "not the last rows"
    q4nr = len(_nr)
    q4nr_tps = (min(r["decode_tps"] for r in _nr), max(r["decode_tps"] for r in _nr))
    # leakage hits by text (W1 fix SF-H): which text each stem hit is in, and which hits match the full question
    LK = load("calib_checks_leakage.csv")
    lk_items = sorted({r["item_id"] for r in LK})
    assert len(lk_items) == len(loadj("calib_checks.json")["leakage"]["prefix80_hit_items"])
    lk_eval = sorted({r["item_id"] for r in LK if r["text"].startswith("eval_")})
    lk_cal = sorted({r["item_id"] for r in LK if r["text"].startswith("calib_")})
    assert not set(lk_eval) & set(lk_cal)
    lk_full = sorted({(r["item_id"], r["text"]) for r in LK if r["full_question_hit"] == "1"})
    lk_pref = sorted({r["item_id"] for r in LK if r["text"].startswith("calib_") and r["full_question_hit"] != "1"})
    LK_TXT = [
        f"{len(lk_eval)} ({', '.join(sorted({C.items()[i]['benchmark'].upper() for i in lk_eval}))}) only in the KLD "
        f"evaluation text(s) " + ", ".join(f"`{t}`" for t in sorted({r['text'] for r in LK if r['item_id'] in lk_eval}))
        + ", not in a calibration text",
        f"{len(lk_cal)} in calibration texts, of which {len({i for i, _ in lk_full})} match the full question text "
        "(but not question plus options) in "
        + ", ".join(f"`{t}`" for t in sorted({t for _, t in lk_full})) + f" ({', '.join(i for i, _ in lk_full)}) and "
        + ", ".join(f"{i} matches only an 80-character prefix in "
                    + ", ".join(f"`{r['text']}`" for r in LK if r['item_id'] == i) for i in lk_pref)]
    # Metal vs Mac CPU on all 450 maths items (one file): accuracy difference with its Newcombe CI
    mc450 = next(r for r in XP if r["A"] == "Mac Metal" and r["B"] == "Mac CPU" and r["item_set"].startswith("ALL1050")
                 and r["stratum"] == "cap:maths")
    md_, mlo_, mhi_ = paired(mc450["n"], mc450["k_A"], mc450["A_only"], mc450["B_only"])
    # protocol incidents, counted from files
    usb = {}
    for f in ("logs/overnight_android.log", "speed/sweep-20261127.log", "speed/sweep-b-20261127.log"):
        fp_ = os.path.join(R, f)
        usb[f] = sum(1 for ln in open(fp_, encoding="utf-8", errors="replace") if "no devices/emulators found" in ln) \
            if os.path.exists(fp_) else 0
    # first Llama 3.2 1B conversion (2026-12-04) failed; redone 2026-12-05 (handoff §6 pitfall, ledger h2)
    _lg1 = open(os.path.join(R, "logs", "final_mac.log"), encoding="utf-8", errors="replace", newline="").read().split("\n")
    _lg3 = open(os.path.join(R, "logs", "final_mac3.log"), encoding="utf-8", errors="replace", newline="").read().split("\n")
    assert "tensor 'token_embd.weight' not found" in _lg1[1676] and "ladder llama failed" in _lg1[1680], "final_mac.log"
    assert "llama download + convert" in _lg3[10] and "0060df406df0" in _lg3[391], "final_mac3.log"
    llama_f16_sha = C.get_run("llama-3.2-1b-instruct", "F16").sha
    _bad = "63a6d26dcf67"  # the unused 2026-12-04 Q4_K_M (final_mac.log L1672)
    assert _bad in _lg1[1671]
    for _d in ("quant/acc", "raw", "app_inbox", "speed"):
        for fn in glob.glob(os.path.join(R, _d, "**", "*"), recursive=True):
            if os.path.isfile(fn):
                assert _bad not in open(fn, encoding="utf-8", errors="replace").read(), f"{fn} uses the failed file"
    res = [a for a in C.discover_apps() if a["resumes"]]
    del_rec = sum(1 for ln in open(os.path.join(C.MODELS_DIR, "recipes", "SHA256SUMS.deleted-2026-12-07"),
                                   encoding="utf-8") if ln.strip())
    lad = [ln.split()[-1] for ln in open(os.path.join(C.MODELS_DIR, "ladder", "SHA256SUMS"), encoding="utf-8")
           if ln.strip()]
    del_lad = [n for n in lad if not os.path.exists(os.path.join(C.MODELS_DIR, "ladder", os.path.basename(n)))]
    CK = loadj("calib_checks.json")
    A1o = {(r["model"], r["version"], r["stratum"]): r for r in load("rq1_accuracy_mac.csv")
           if r["item_set"] == "full" and "T606" not in r["backend"]}
    llama_mc = {lab: A1o[("llama-3.2-1b-instruct", "F16", f"bench:{b}")]
                for b, lab in (("mmlu", "MMLU"), ("arc_challenge", "ARC-C"), ("hellaswag", "HellaSwag"))}
    llama_q2mmlu = A1o[("llama-3.2-1b-instruct", "Q2_K-imml", "bench:mmlu")]
    L = [
        f"**Phone accuracy is not a capability result.** Every phone ladder run has 30 items ({30 - n_math30} MC, "
        f"{n_math30} maths); a Wilson "
        f"95 % interval at 15/30 is {100 * lo:.1f}–{100 * hi:.1f} %, i.e. about ±{50 * (hi - lo):.0f} points. Phone runs "
        f"give speed, memory, thermal and energy figures and an identity check against the Mac; all capability claims "
        f"use the Mac runs (decision F1).",
        f"**The Qwen3.5 4B anchor is partial.** Its maths run stopped at {q4['n_full']}/210 items (languages present: "
        f"{', '.join(s[5:] for s in q4langs)}; no th, bn or sw; `results/quant/acc/mac-qwen3.5-4b-Q8_0-cpu-math30.jsonl`). "
        f"Its comparisons use only the common items ({a810['n']} of 810), and its maths and multilingual tests have less "
        f"power. The run was stopped because the CPU-only Q8_0 swapped on the 8 GB Mac (about 0.1 tok/s; "
        f"01_PROJECT_STATUS L287; the last {q4nr} maths rows decode at {q4nr_tps[0]:.2f}–{q4nr_tps[1]:.2f} tok/s). "
        f"Those last {q4nr} rows also ran with an extra engine argument, `--no-repack` (`engine_args` in "
        "`mac-qwen3.5-4b-Q8_0-cpu-math30.jsonl`; ledger), so the anchor mixes two CPU kernel settings within one file.",
        f"**Two anchors ran on the Mac CPU.** The Gemma 4 E2B and Qwen3.5 4B Q8_0 anchors ran on the Mac CPU (Metal ran "
        f"out of memory) while their other versions ran on Metal. For the one file run both ways (Qwen3.5 2B "
        f"Q4_K_M-imml), Metal and CPU disagree on {mc['flips']}/{mc['n']} = {f1(mc['flip_pct'])} % of maths items "
        f"(`rq3_xdevice_pairs.csv`), so these two models' paired tests mix quantization with backend noise. On all "
        f"{mc450['n']} maths items of that file the CPU scored {pc(mc450['k_B'], mc450['n']):.1f} % vs "
        f"{pc(mc450['k_A'], mc450['n']):.1f} % on Metal (Δ CPU − Metal {100 * md_:+.1f} [{100 * mlo_:+.1f}, "
        f"{100 * mhi_:+.1f}] points, b/c {mc450['A_only']}/{mc450['B_only']}, p {fp(mc450['p_mcnemar'])}): no "
        "detectable difference, but a systematic backend shift of this size would shrink these two models' measured "
        "maths losses, i.e. bias them toward 'no loss' (key findings 2 and 3).",
        f"**The 512-token output cap.** {min(core):.1f}–{max(core):.1f} % of maths answers of the 25 core versions hit "
        f"the cap (`extras_cap_rates.csv`). Maths accuracy is accuracy within a 512-token budget; the strict and "
        f"capped = wrong rules bound the effect but cannot say what a larger cap would give.",
        f"**Machine-translated calibration and KLD texts.** Qwen3.5 2B F16 itself translated the non-English "
        f"calibration texts and the KLD evaluation texts (not the MGSM benchmark items, which are the published "
        f"translations); the same translated calibration text was used for every model's -imml imatrix. "
        f"{len(tl_len)} of the {len(tl)} logged translations stopped at the token "
        f"limit and were dropped (`results/quant/translate.log`; `scripts/quant/build_texts.py` keeps only "
        f"finish_reason = stop).",
        "**In-domain calibration.** The maths + multilingual and English imatrix texts contain GSM8K-train worked "
        "solutions, and the maths + multilingual text also ARC-train and HellaSwag-train items (docs/QUANT_RECIPES.md), "
        "so the imatrix is in-domain for commonsense, maths and multilingual. Leakage check, re-run in W1 "
        f"(`calib_checks.py`): {CK['leakage']['duplicates']} of the {CK['leakage']['items']:,} test items appear as a "
        f"duplicate (question and options) in any of the {len(CK['leakage']['texts'])} calibration or KLD texts; "
        f"{len(CK['leakage']['prefix80_hit_items'])} share a question stem or template (`calib_checks_leakage.csv`): "
        + "; ".join(LK_TXT) + ". "
        "The imatrix was computed from different source files per model ("
        + ", ".join(f"{ML[m]} {CK['imatrix_source'][m]['file']}" for m in MODELS)
        + "; re-verified from the build logs and `scripts/quant/run_mac.sh` in `calib_checks_imatrix.csv`).",
        "**One run per configuration.** Each version is one GGUF file decoded greedily once; there is no seed or "
        "file-to-file replication, so confidence intervals cover item sampling only. Speed is one llama-bench sweep "
        f"(`-r 3`) per file; repeats of the same file in other sweeps differ by up to {spread:.1f} % (RQ1, Table "
        f"M.{TMAP[('rq1', 'B5')]}).",
        f"**The October cross-device pilot is withdrawn.** Its {disagree}/{len(common)} items with different scores on "
        f"Mac, iPhone and Android (`results/raw/smoke-{{mac,ios,android}}.jsonl`) are confounded: the prompt date was "
        f"not pinned, and on the same phone and file the real vs pinned date alone gives {same_txt}/{len(cp)} "
        f"identical texts and {flips} score flips (`results/raw/smoke-android.jsonl` vs "
        f"`results/raw/ref-android-pinned.jsonl`).",
        f"**Energy only on Android, with a method bias.** iOS gives no current or power reading. On Android only "
        f"Q4_K_M-imml has unplugged runs (one per model); the current integral reads {abs(max(used)):.1f}–"
        f"{abs(min(used)):.1f} % below the battery gauge in the {len(used)} runs with a drop of ≥ 10 points, and the "
        f"gauge uses a nominal {C.BL.BATTERY_MAH:,} mAh capacity that was not measured (`extras_energy_bias.csv`), so "
        "the bias range scales with the unknown true capacity and is a consistency check, not a correction. The "
        "phone's charge counter is unusable for most runs (it sits at its 1 µAh floor; handoff §4), and the planned "
        "Qwen3.5 2B Q2_K-imml energy run (17_FINAL_TEST_PLAN) was never made, so energy exists only at 4 bits.",
        "**The design was frozen by the researcher; the analysis rules were not pre-registered.** No supervisor "
        "meeting was possible, so the researcher froze the design (decisions F1–F9, 17_FINAL_TEST_PLAN.md) before the "
        "final runs. The W1 plan (21_NEXT_SESSION_PROMPT §B, 2026-12-08) asked for the bit-width at which each "
        "capability first falls significantly; it is the source of the research question, not of the rule "
        "definitions. The working rules (R1: Holm-significant and b > c along the imatrix ladder; R2: Δ ≤ −5 points; "
        "the CI and paired noise-floor labels) were written in the W1 analysis scripts "
        "(`scripts/analysis/final/rq3.py`, 2026-12-09/10). They are post hoc: when they were written, the uncorrected "
        "results (handoff K2) and an unverified draft with Holm-corrected first-significant-drop tables "
        "(`results/analysis/master_2026-12-08/accuracy.md` §A2–A3, 2026-12-08) already existed. Nothing was "
        "pre-registered. The only rule written before the ladder data is the planning rule R0 "
        "(`FYP Guide/04_EXPERIMENT_GUIDE.md` §8, file last modified 2026-10-06, local file metadata only); it is "
        "reported beside R1 and R2 in §5.10 (added in W3a). The floor table reports the CI rule (the fallback "
        "rule of `bench.flips.floor_summary`) next to its primary paired rule. No external reviewer approved the "
        "design or the analysis rules (anchors, item sets, Holm families, R1).",
        f"**The Llama parity pairs and the October energy run used the bartowski spike file** (sha "
        f"{PA[0]['sha12'] if PA else '6f85a640a97c'}), not the ladder file: designated Llama parity pairs on both phones "
        f"({', '.join(r['app_run'][:15] for r in PA)}) and the October energy run ({', '.join(x[:15] for x in spike_e)}). "
        "The Llama Q4_K_M llama-bench row is probably the same file (unresolved; ledger d2).",
        f"**Android session variation.** The 810-item Android harness run matches the same file's app and llama-server "
        f"runs on only {ah[2]}/{ah[1]} texts, with equal prompt token counts; the cause is not recorded and cannot be "
        f"tested without a new run (RQ3).",
        "**The Q8_0 anchors are themselves quantized.** For Gemma 4 E2B, Phi-4-mini and Qwen3.5 4B the anchor is an "
        "8-bit file, so their 'capability loss' is loss relative to Q8_0, not to the original BF16 weights.",
        f"**Floor effects on multiple choice.** Chance is 25 % for the 4-option MC items. Llama 3.2 1B F16 scores "
        + ", ".join(f"{b} {pc(x['k'], x['n']):.1f} %" for b, x in llama_mc.items())
        + " and Llama 3.2 1B Q2_K-imml MMLU "
        + f"{pc(llama_q2mmlu['k'], llama_q2mmlu['n']):.1f} %, so for this model MC losses have little room and MC "
        "'no detectable loss' results say little (" + tref('rq1', 'A1') + "; `rq1_accuracy_mac.csv`).",
        "**Protocol incidents.** None changes a reported number, for the reasons given. (a) USB dropouts: "
        + ", ".join(f"{v} {'line' if v == 1 else 'lines'} in `results/{k}`" for k, v in usb.items())
        + " contain `no devices/emulators found` (both `adb: no devices/emulators found` and `adb: error: failed to "
        "get feature set: no devices/emulators found`)"
        + "; every llama-bench row used was checked against its file name (ledger d1), so a dropout gives a missing "
        f"row, not a wrong one. (b) Interrupted and resumed iPhone runs: {len(res)} ("
        + ", ".join(f"`{a['rid'][:15]}` {ML[a['model']]} {C.variant_label(a['variant'])}" for a in res)
        + "); the Phi-4-mini run resumed after the phone ran out of battery (01_PROJECT_STATUS 2026-12-05); the cause "
        "of the other resumes, including the Gemma 4 E2B and Qwen3.5 4B Q8_0 runs, was not recorded. The interrupted "
        "item is re-run, so their accuracy is valid; they are excluded from wall time, thermal and battery figures. "
        f"(c) Full disk: {del_rec + len(del_lad)} GGUFs were deleted with their SHA-256 kept ({del_rec} in "
        f"`models/recipes/SHA256SUMS.deleted-2026-12-07`, {len(del_lad)} listed in `models/ladder/SHA256SUMS` but no "
        "longer on disk); every result row carries the file's SHA-256 and BPW falls back to the quantize logs, so no "
        "number needs the files, but rebuilding one needs the recorded Hugging Face revision pinned by hand "
        "(`scripts/make_model.sh` downloads the current revision). (d) An iOS CoreDevice error during a USB transfer "
        "was fixed by restarting the iPhone; it appears in no result file. (e) One app reinstall is documented "
        "(01_PROJECT_STATUS 2026-12-07, to free iPhone storage, after a 66-file backup); 21 §C.4 lists two, but no "
        "record of a second was found (ledger). (f) The first Llama 3.2 1B download and conversion (2026-12-04, "
        "`results/logs/final_mac.log` L1674–L1692: `token_embd.weight` not found) failed and was redone on 2026-12-05 "
        f"(`results/logs/final_mac3.log` L11–L393); every Llama result uses the 2026-12-05 files (F16 sha "
        f"{llama_f16_sha[:12]}; no file under `results/quant/acc`, `raw`, `app_inbox` or `speed` contains the 2026-12-04 Q4_K_M sha {_bad}); no number is "
        "affected (ledger h2).",
        f"**Other limits.** Thinking mode was off for Qwen3.5 and Gemma 4 (F9). Gemma's BPW is still {g_bpw:.2f} at "
        f"Q2_K-imml (`rq2_bpw.csv`), so equal BPW does not mean equal compression across models. Per-language tests "
        f"(n = {lang_n[0]}–{lang_n[-1]}) need at least {kmin} one-directional discordant items for p < 0.05, so they can "
        f"only detect losses of {100 * kmin / lang_n[-1]:.0f}–{100 * kmin / lang_n[0]:.0f} points or more (n = "
        + ", ".join(str(n) for n in reversed(lang_n)) + "); "
        f"they are reported uncorrected. The optional Q2_K-imkn run ({part['mac-qwen3.5-2b-Q2_K-imkn.jsonl']}/450 "
        f"maths items) and the Android Q2_K cross-device run "
        f"({part['android-qwen3.5-2b-Q2_K-imml-math30.jsonl']}/210) are incomplete and not reported as results.",
        "**MGSM rows are not independent (added in W3a).** The six MGSM languages share the same problems, but the "
        "pooled maths and multilingual McNemar tests treat each language row as an independent item. The cluster "
        "bootstrap in §5.11 (problems resampled with all their language rows) is a sensitivity analysis: it changes "
        f"{_cb['verdict_changes_lenient']} of {_cb['n_tests_in_families'] // 3} unique lenient Holm verdicts "
        f"({_cb['verdict_changes_lenient_boundary']} of them a boundary case, cluster Holm p within "
        f"±{_cb['boundary_halfwidth']} of 0.05; B = {_cb['boot']:,}), in both directions, and with 30–50 MGSM "
        "problems it is itself approximate. "
        "The deployment-guidance rule in §5.12, including its 5 tok/s floor and tie-breaks, was written after the "
        "results were known.",
    ]
    return L


# ============================================================ data freeze
def freeze_info():
    last, src = "", ""
    for p in sorted(glob.glob(os.path.join(C.ACC_DIR, "*.jsonl"))):
        with open(p, encoding="utf-8") as f:
            for ln in f:
                if '"timestamp"' in ln:
                    t = json.loads(ln).get("timestamp", "")
                    if t > last:
                        last, src = t, C.rel(p)
    return last, src


# ============================================================ main
TMAP, FMAP, FIGS = {}, {}, []


def main():
    global TMAP, FMAP, FIGS
    K = consistency.run()
    bad = [r for r in K.rows if r[-1] != "ok"]
    if bad:
        raise SystemExit(f"consistency check failed: {bad[:5]}")
    tables, figs, TMAP, FMAP = scan()
    FIGS = figs
    body = {}
    for sec, fname, snum in SECTIONS:
        body[sec] = transform(sec, snum, section_text(sec, fname), TMAP, FMAP)
    kfs = kf_all()
    lims = limitations()
    last, lsrc = freeze_info()
    summ = K.summary()
    IS = C.item_sets()
    n716 = next(r["n"] for r in load("rq1_accuracy_mac.csv") if r["model"] == "qwen3.5-4b" and r["version"] == "Q8_0-cpu"
                and r["item_set"] == "COMMON810" and r["stratum"] == "overall")
    # W2: the 24 unverified 2026-12-08 drafts were moved by the user's decision into this subdirectory (read only here)
    DRAFT_DIR = os.path.join(C.FIG_DIR, "_unverified_drafts_2026-12-08")
    drafts = sorted(glob.glob(os.path.join(DRAFT_DIR, "fig[0-9][0-9]_*")))
    assert not glob.glob(os.path.join(C.FIG_DIR, "fig[0-9][0-9]_*")), "draft figures found next to the verified ones"

    w = []
    A = w.append
    A("# MASTER ANALYSIS — Capability-Resolved Benchmarking of Deployment-Grade Quantization for Small Language "
      "Models on Smartphones\n")
    A(f"Generated by `scripts/analysis/final/assemble.py`; do not edit by hand. Data freeze: {FREEZE_DATE} (latest "
      f"accuracy row timestamp {last}, `{lsrc}`). All device testing is finished; no number here needs a new run.\n")
    A("**How to regenerate.** From `fyp-bench/`: `bash scripts/analysis/final/run_all.sh`. It runs the foundation "
      "tests (`test_common.py`), `inventory.py`, `calib_checks.py`, `rq1.py`, `rq2.py`, `rq3.py`, `extras.py`, `guidance.py` (W3a), `consistency.py` and this "
      "assembler, in that order. Every number is computed by these scripts from files under `results/` (and GGUF "
      "headers under `models/`); each table or finding names its source files. Paths are relative to `fyp-bench/`. "
      f"Section tables and data: `results/analysis/master_final/`; figures (PNG {C.FIG_DPI} dpi + PDF): "
      "`results/figures/final/`.\n")
    DIS = []
    for f in ("rq2_tests_vs_anchor", "rq3_ladder_tests", "extras_imatrix_effect", "rq3_stock_vs_imatrix",
              "extras_calibration_language"):
        rr = [r for r in load(f + ".csv") if r["ci_test_disagree"] == "1"]
        pc_ = next(c for c in ("p_mcnemar_exact", "p_mcnemar", "p") if c in rr[0])
        assert all(float(r[pc_]) >= 0.05 for r in rr), f  # text: only 'CI excludes 0, p >= 0.05' occurs
        DIS.append((f, len(rr)))
    A("**Conventions.** Accuracy in % with a Wilson 95 % interval. Paired tests: exact two-sided McNemar on the items "
      "both runs completed; b = anchor-only-right, c = version-only-right. Holm family: one model, every "
      "version-vs-anchor test across the four capabilities (4 versions × 4 capabilities = 16 tests) under one scoring "
      "rule and one item set. Δ in percentage points with a Newcombe paired 95 % CI (bootstrap over items, seed "
      f"{C.SEED}, in the CSVs; when there are no discordant pairs the bootstrap interval is degenerate, flagged in the "
      "`boot_note` column, and the Newcombe interval is the one to use). 'No detectable difference' means p ≥ 0.05 "
      "under the stated correction (Holm-adjusted p wherever a Holm family is named; uncorrected otherwise), not 'no effect'. The exact McNemar test is conservative relative to the Newcombe interval: in "
      + ", ".join(f"{k} {'row' if k == 1 else 'rows'} of `{f}.csv`" for f, k in DIS)
      + f" ({sum(k for _, k in DIS)} in all) the uncorrected p is ≥ 0.05 while the CI excludes 0 (column "
      "`ci_test_disagree` = 1; no row has the reverse). The test decides the verdict; these rows are borderline. "
      "Rounding: percentages are computed as 100 × (k / n) in binary floating point and printed with "
      "Python's round-half-to-even, so a value at an exact half can print one digit low, either because of "
      "half-to-even (Δ +0.25 → +0.2) or because k / n is stored just below the half (115/400 → 28.749999… → 28.7); "
      "the CSVs keep more digits. Capabilities: knowledge = "
      "MMLU; commonsense = ARC-Challenge + HellaSwag; maths = GSM8K + MGSM; multilingual = MGSM (pooled and per "
      "language en, zh, ja, th, bn, sw). Anchors: F16 for Llama 3.2 1B and Qwen3.5 2B; Q8_0 for Phi-4-mini; Q8_0 on "
      f"the Mac **CPU** for Gemma 4 E2B and Qwen3.5 4B (labelled 'Q8_0 (Mac CPU)'). Item sets: {len(IS['ALL1050']):,} "
      f"items for Llama 3.2 1B and Qwen3.5 2B, {len(IS['COMMON810'])} for the others; cross-model comparisons use the "
      f"common {len(IS['COMMON810'])}-item set ({len(IS['MC600'])} MC + {len(IS['MATH210'])} maths); the Qwen3.5 4B "
      f"anchor has {n716} of them. Scoring: lenient = the frozen scorer's stored `correct` "
      "(primary); strict and capped = wrong are reported beside it.\n")
    A("**Checks run for this file.** (1) Each section script re-scored its rows with the frozen `bench/score.py` and "
      "found 0 mismatches (stated in each section). (2) `consistency.py` compared every quantity that more than one "
      "section reports (`results/analysis/master_final/consistency_checks.csv`):\n")
    A(C.md_table(["check group", "checks", "mismatches"], [[g, n, b] for g, (n, b) in sorted(summ.items())]))
    A("\n**Contents.** 1 Key findings · 2 RQ1 · 3 RQ2 · 4 RQ3 · 5 Extras · 6 Limitations · 7 Figure index · "
      "8 Table index. Tables and figures are numbered Table M.n and Figure M.n across the whole file.\n")

    A("## 1. Key findings\n")
    A("Ordered by importance for the thesis. Each finding gives the research question it answers, its numbers and its "
      f"sources. 'Own item sets' = {len(IS['ALL1050']):,} items for Llama 3.2 1B and Qwen3.5 2B and "
      f"{len(IS['COMMON810'])} for the others.\n")
    for i, k in enumerate(kfs, 1):
        A(f"{i}. {k}")
    A("")
    for sec, _f, _n in SECTIONS:
        A(body[sec])
    A("## 6. Limitations\n")
    A("These apply to the whole analysis; each section also lists its own.\n")
    for i, l in enumerate(lims, 1):
        A(f"{i}. {l}")
    A("")
    A("## 7. Figure index\n")
    A(f"All figures are in `results/figures/final/` as PNG ({C.FIG_DPI} dpi) and PDF, drawn by the section scripts "
      "with the Okabe–Ito palette and one fixed colour and line style per model."
      + (f" The {len(drafts)} unverified draft files `fig[0-9][0-9]_*` from the workflow stopped on 2026-12-08 have "
         "been moved to `results/figures/final/_unverified_drafts_2026-12-08/`; they are not part of this analysis "
         "and must not be cited: "
         + ", ".join(f"`{os.path.basename(d)}`" for d in sorted(drafts)) + "." if drafts else "")
      + "\n")
    A(C.md_table(["figure", "section", "files", "what it shows"],
                 [[f"Figure M.{f['n']}", SECTION_NAME[f["sec"]], f"`{f['file']}.png`, `.pdf`", f["caption"]]
                  for f in figs]))
    A("\n## 8. Table index\n")
    A(C.md_table(["table", "section", "subsection", "caption"],
                 [[f"Table M.{t['n']}", SECTION_NAME[t["sec"]], re.sub(r"^\d+(\.\d+)*\.? ?|^X\d+\. ", "", t["heading"]),
                   t["caption"]] for t in tables]))
    A("")
    text = "\n".join(w)
    for pat in LEFTOVER:
        hits = [m.group(0) for m in re.finditer(pat, text)]
        if hits:
            raise SystemExit(f"old-style reference left ({pat}): {hits[:5]}")
    C.write_text(C.MASTER_MD, text)
    print(f"wrote {C.rel(C.MASTER_MD)}: {len(tables)} tables, {len(figs)} figures, {len(kfs)} key findings, "
          f"{len(lims)} limitations, {text.count(chr(10))} lines")


if __name__ == "__main__":
    main()
