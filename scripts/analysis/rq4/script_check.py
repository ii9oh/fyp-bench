#!/usr/bin/env python3
"""EXPLORATORY (not pre-registered), RQ4: a rule-based check of the judges' wrong-language flags.
For MGSM zh, ja, th and bn, an output is 'mainly in another script' when fewer than half of its letters are in the
question's script (Han/Kana, Thai, Bengali); Latin letters inside LaTeX commands (\\text, \\frac, ...) are dropped
first. Swahili and English share the Latin script and are not checked. Applied (1) to the judged sample, to compare
with judge 1's wrong_language flag (pooled, and per model x version), and (2) to every MGSM zh/ja/th/bn output of the
210-item maths subset in results/quant/acc/ (read-only), for every reportable Mac version of every model: anchor,
Q4_K_M, Q4_K_M-imml, Q3_K_M-imml, Q2_K-imml and, for Qwen3.5 2B, the extra recipes (Q4_0-imml, IQ4_NL-imml, the
-imen twins Q4_K_M-imen and Q2_K-imen, and Q4_K_M-imkn). Noise-floor runs (-cpu, -rep) and the incomplete Q2_K-imkn
are not versions and are left out. (3) The same on each model's own full item set (Llama 3.2 1B and Qwen3.5 2B: all
50 items per language; the others have the same 30 items as in (2)).
W3a (2026-12-12, examiner action M7): the version list was extended from anchor/Q4_K_M/Q4_K_M-imml/Q2_K-imml to
the list above; the rule, the item set and the rows for the four original versions are unchanged.
Run from fyp-bench/: ~/myenv/bin/python3 scripts/analysis/rq4/script_check.py
(4) W3a: each version against its model's anchor on the zh/ja/th/bn items both completed (210-item subset): outputs
flagged only at the anchor (b) and only at the version (c), with an exact McNemar p (uncorrected, descriptive).
Writes results/analysis/rq4/out/EXPLORATORY_script_check_{sample,population,population_full,summary,paired}.csv."""
import collections, csv, glob, json, os, re, sys, unicodedata
HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.abspath(os.path.join(HERE, "..", "..", ".."))
sys.path.insert(0, os.path.join(ROOT, "scripts", "analysis", "final")); import common as C  # noqa: E402
RQ4 = os.path.join(ROOT, "results", "analysis", "rq4"); OUT = os.path.join(RQ4, "out")
VERSIONS = ["ANCHOR", "Q4_K_M", "Q4_K_M-imml", "Q3_K_M-imml", "Q2_K-imml"]
QWEN2B_EXTRA_VERSIONS = ["Q4_0-imml", "IQ4_NL-imml", "Q4_K_M-imen", "Q2_K-imen", "Q4_K_M-imkn"]
SCRIPT = {"zh": ("CJK",), "ja": ("CJK", "HIRAGANA", "KATAKANA"), "th": ("THAI",), "bn": ("BENGALI",)}
LATEX = re.compile(r"\\[A-Za-z]+")

def share_native(text, lang):
    t = LATEX.sub(" ", text)
    letters = [ch for ch in t if ch.isalpha()]
    if not letters:
        return None
    nat = sum(1 for ch in letters if unicodedata.name(ch, "").startswith(SCRIPT[lang]))
    return nat / len(letters)

def flagged(text, lang):
    s = share_native(text or "", lang)
    return int(s is not None and s < 0.5)

def versions_of(m):
    return VERSIONS + (QWEN2B_EXTRA_VERSIONS if m == "qwen3.5-2b" else [])

def write(path, rows):
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)

def conf_row(scope, conf):
    return dict(scope=scope, n=sum(conf.values()), rule1_judge1=conf[(1, 1)], rule1_judge0=conf[(1, 0)],
                rule0_judge1=conf[(0, 1)], rule0_judge0=conf[(0, 0)])

def population(m, v, ids_filter, its):
    run = C.get_run(m, C.ANCHOR[m] if v == "ANCHOR" else v)
    out = []
    for lang in SCRIPT:
        ids = [i for i in run.ids() if ids_filter(i) and its[i]["benchmark"] == "mgsm" and its[i].get("language") == lang]
        k = sum(flagged(run.rows[i].get("output_text"), lang) for i in ids)
        out.append(dict(model=m, version=run.variant, language=lang, n=len(ids), other_script=k,
                        share=(k / len(ids) if ids else ""), source=";".join(run.files)))
    return out

def main():
    key = {r["oid"]: r for r in map(json.loads, open(os.path.join(RQ4, "private", "key.jsonl"), encoding="utf-8")) if r.get("oid")}
    j1 = {o["oid"]: o for p in glob.glob(os.path.join(RQ4, "judge1", "*.jsonl")) for o in map(json.loads, open(p, encoding="utf-8"))}
    texts = {o["oid"]: o["model_output"] for p in glob.glob(os.path.join(RQ4, "batches", "*.jsonl")) for o in map(json.loads, open(p, encoding="utf-8"))}
    conf = collections.Counter(); cell = collections.defaultdict(collections.Counter)
    for oid, k in key.items():
        if k["benchmark"] != "mgsm" or k["language"] not in SCRIPT:
            continue
        rule = flagged(texts[oid], k["language"]); jl = int(j1[oid]["wrong_language"])
        conf[(rule, jl)] += 1; cell[(k["model"], k["version"])][(rule, jl)] += 1
    rows = [conf_row("sample zh/ja/th/bn", conf)]  # first row = the pooled W2 row (unchanged)
    for m in C.MODELS:  # W3a: the same confusion per sampled model x version (where the rule over-flags)
        for v in C.ladder(m):
            if (m, v) in cell:
                rows.append(conf_row(f"sample zh/ja/th/bn {m} {v}", cell[(m, v)]))
    assert sum(sum(c.values()) for c in cell.values()) == rows[0]["n"]
    write(os.path.join(OUT, "EXPLORATORY_script_check_sample.csv"), rows)
    m210 = C.item_sets()["MATH210"]; its = C.items(); pop, full = [], []
    for m in C.MODELS:
        for v in versions_of(m):
            pop += population(m, v, lambda i: i in m210, its)
            full += [dict(item_set="own_full_set", **r) for r in population(m, v, lambda i: True, its)]
    write(os.path.join(OUT, "EXPLORATORY_script_check_population.csv"), pop)
    write(os.path.join(OUT, "EXPLORATORY_script_check_population_full.csv"), full)
    # per model x version: all four languages, zh/ja only (the Qwen3.5 4B anchor has zh/ja only), th/bn only
    summ = []
    for item_set, src in (("MATH210", pop), ("own_full_set", full)):
        agg = collections.OrderedDict()
        for r in src:
            a = agg.setdefault((r["model"], r["version"]), dict(zhja=[0, 0], thbn=[0, 0], source=r["source"]))
            g = "zhja" if r["language"] in ("zh", "ja") else "thbn"
            a[g][0] += r["other_script"]; a[g][1] += r["n"]
        for (m, v), a in agg.items():
            k4, n4 = a["zhja"][0] + a["thbn"][0], a["zhja"][1] + a["thbn"][1]
            summ.append(dict(item_set=item_set, model=m, version=v, other_script_all4=k4, n_all4=n4,
                             share_all4=(round(k4 / n4, 6) if n4 else ""), other_script_zhja=a["zhja"][0],
                             n_zhja=a["zhja"][1], other_script_thbn=a["thbn"][0], n_thbn=a["thbn"][1],
                             label="EXPLORATORY (script rule only; not judged; written after judging)",
                             source=a["source"]))
    write(os.path.join(OUT, "EXPLORATORY_script_check_summary.csv"), summ)
    paired = []
    for m in C.MODELS:
        a = C.anchor_run(m)
        for v in versions_of(m)[1:]:
            r = C.get_run(m, v)
            for grp, langs in (("zh/ja/th/bn", ("zh", "ja", "th", "bn")), ("zh/ja", ("zh", "ja"))):
                ids = [i for i in C.common_ids(a, r) if i in m210 and its[i]["benchmark"] == "mgsm"
                       and its[i].get("language") in langs]
                fa = [flagged(a.rows[i].get("output_text"), its[i]["language"]) for i in ids]
                fv = [flagged(r.rows[i].get("output_text"), its[i]["language"]) for i in ids]
                b = sum(1 for x, y in zip(fa, fv) if x and not y); c = sum(1 for x, y in zip(fa, fv) if y and not x)
                paired.append(dict(model=m, anchor=a.variant, version=r.variant, languages=grp, n_common=len(ids),
                                   other_script_anchor=sum(fa), other_script_version=sum(fv), anchor_only=b,
                                   version_only=c, p_mcnemar_exact_uncorrected=C.mcnemar(b, c),
                                   label="EXPLORATORY (script rule only; not judged; written after judging)",
                                   source=";".join(a.files + r.files)))
    write(os.path.join(OUT, "EXPLORATORY_script_check_paired.csv"), paired)
    for r in rows:
        print(r)
    for r in summ:
        print(f"{r['item_set']:12} {r['model']:24} {r['version']:12} other-script {r['other_script_all4']}/{r['n_all4']}"
              f"  zh/ja {r['other_script_zhja']}/{r['n_zhja']}  th/bn {r['other_script_thbn']}/{r['n_thbn']}")

if __name__ == "__main__":
    main()
