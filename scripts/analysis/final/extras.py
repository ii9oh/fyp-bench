#!/usr/bin/env python3
"""W1 'Extras' section: nine short analyses that support or qualify the main RQ results.

Writes results/analysis/master_final/extras.md, results/analysis/master_final/extras_*.csv and the figures
results/figures/final/fig_ex_{cap_sensitivity,prompt_speed_bits,file_size_bits,imatrix_effect}.{png,pdf}.
Read-only over results/, models/ (GGUF headers only) and vendor/llama.cpp (source text only). Deterministic
(bootstrap seed common.SEED). Run from fyp-bench/:

    ~/myenv/bin/python3 scripts/analysis/final/extras.py
"""
import collections
import csv
import json
import math
import os
import statistics
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import common as C  # noqa: E402
import extras_helpers as H  # noqa: E402

OUT = C.OUT_DIR
QW2 = "qwen3.5-2b"
MATH_STRATA = ["cap:maths", "bench:gsm8k", "cap:multilingual"] + [f"lang:{l}" for l in C.LANGS]
NUM = collections.OrderedDict()  # key numbers echoed to stdout for checking against the markdown
R = collections.defaultdict(dict)  # structured results used by the markdown writer
MD = []


def md(*parts):
    MD.extend(parts)


def p1(x, d=1):
    return C.pct(x, d)


def bc(x):
    return f"{x['b']}/{x['c']}"


def dcell(x, which="delta_ci_newcombe"):
    return C.fmt_delta(x["delta"], x[which])


def rel_list(files):
    return ", ".join(f"`{f}`" for f in files)


def write_csv(name, header, rows):
    C.write_csv(os.path.join(OUT, name), header, rows)
    return f"`results/analysis/master_final/{name}`"


# ====================================================================== 0. integrity checks
def integrity():
    """Re-score every row of every Mac run used here with the frozen scorer; it must reproduce `correct`."""
    n = bad = 0
    for k, r in C.runs().items():
        if k[0] != "mac":
            continue
        cnt, mism = C.rescore_check(r.rows)
        n += cnt
        bad += len(mism)
    mc_capped = sum(C.is_capped(row) for k, r in C.runs().items() for i, row in r.rows.items()
                    if C.items()[i]["benchmark"] in ("mmlu", "arc_challenge", "hellaswag"))
    NUM["rescore rows"], NUM["rescore mismatches"], NUM["MC rows capped (all runs)"] = n, bad, mc_capped
    if bad:
        raise SystemExit(f"re-scoring mismatch on {bad} rows")
    return n, bad, mc_capped


# ====================================================================== 1. cap sensitivity
def sec_cap():
    out = {}
    # ---- 1a cap rates
    rows_csv, md_rows = [], []
    for m in C.MODELS:
        for v in C.ladder(m):
            r = C.get_run(m, v)
            for subset in (None, "MATH210"):
                for s in MATH_STRATA:
                    cr = C.cap_rate(r, subset=subset, stratum=s)
                    if cr["n"]:
                        rows_csv.append([m, v, subset or "own items", s, cr["k"], cr["n"], f"{100 * cr['rate']:.2f}",
                                         f"{100 * cr['lo']:.2f}", f"{100 * cr['hi']:.2f}", "; ".join(r.files)])
            a = C.cap_rate(r, "MATH210", "cap:maths")
            langs = [C.cap_rate(r, "MATH210", f"lang:{l}") for l in C.LANGS]
            g = C.cap_rate(r, "MATH210", "bench:gsm8k")
            own = C.cap_rate(r, None, "cap:maths")
            md_rows.append([C.MODEL_LABEL[m], C.variant_label(v), a["n"],
                            f"{a['k']} ({p1(a['rate'])}) [{p1(a['lo'])}, {p1(a['hi'])}]",
                            f"{p1(g['rate'], 0)}"] + [(p1(x["rate"], 0) if x["n"] else "–") for x in langs]
                           + [f"{own['k']}/{own['n']} ({p1(own['rate'])})"])
            NUM[f"cap MATH210 {m} {v}"] = f"{a['k']}/{a['n']}"
            R['cap210'][(m, v)], R['capown'][(m, v)] = a, own
            NUM[f"cap own {m} {v}"] = f"{own['k']}/{own['n']}"
    f_cap = write_csv("extras_cap_rates.csv", ["model", "version", "item_set", "stratum", "capped", "n", "rate_pct",
                                               "wilson_lo", "wilson_hi", "source"], rows_csv)
    out["cap_table"] = C.md_table(["model", "version", "n (MATH210)", "capped (%) [Wilson 95 % CI]", "GSM8K %",
                                   *[f"{l} %" for l in C.LANGS], "capped / all own maths items (%)"], md_rows)
    out["cap_csv"] = f_cap

    # ---- 1b accuracy under three rules (own maths items)
    rows_csv, md_rows, fig_acc = [], [], {}
    for m in C.MODELS:
        for v in C.ladder(m):
            r = C.get_run(m, v)
            accs = {rule: C.accuracy(r, rule, None, "cap:maths") for rule in C.RULES}
            accs210 = {rule: C.accuracy(r, rule, "MATH210", "cap:maths") for rule in C.RULES}
            ids = r.ids(None, "cap:maths")
            capped_right = sum(1 for i in ids if C.is_capped(r.rows[i]) and r.rows[i]["correct"])
            capped_marker_right = sum(1 for i in ids if C.is_capped(r.rows[i]) and r.rows[i]["correct"]
                                      and C.has_final_marker(r.rows[i].get("output_text")))
            md_rows.append([C.MODEL_LABEL[m], C.variant_label(v), accs["lenient"]["n"]]
                           + [C.acc_cell(accs[x]) for x in C.RULES]
                           + [f"{100 * (accs['capped_wrong']['acc'] - accs['lenient']['acc']):+.1f}",
                              f"{capped_right} ({capped_marker_right})"])
            for sub, A in (("own items", accs), ("MATH210", accs210)):
                rows_csv.append([m, v, sub, A["lenient"]["n"]] + [f"{100 * A[x]['acc']:.2f}" for x in C.RULES]
                                + [A[x]["k"] for x in C.RULES] + ["; ".join(r.files)])
            fig_acc[(m, v)] = accs210
            R['acc3'][(m, v)] = accs
            NUM[f"maths acc 3 rules {m} {v}"] = " / ".join(p1(accs[x]["acc"]) for x in C.RULES)
    out["acc_csv"] = write_csv("extras_cap_accuracy_rules.csv",
                               ["model", "version", "item_set", "n", "lenient_pct", "strict_pct", "capped_wrong_pct",
                                "k_lenient", "k_strict", "k_capped_wrong", "source"], rows_csv)
    out["acc_table"] = C.md_table(["model", "version", "n maths", "lenient % [CI]", "strict % [CI]",
                                   "capped = wrong % [CI]", "capped=wrong − lenient (points)",
                                   "capped answers scored right (with marker)"], md_rows)

    # ---- 1c McNemar vs anchor on maths: three rules (Holm 16-test family) + both-finished pairs
    lt = {(m, rule): C.ladder_tests(m, rule, boot=0) for m in C.MODELS for rule in C.RULES}
    rows_csv, md_rows = [], []
    for m in C.MODELS:
        a = C.anchor_run(m)
        bf = []
        for v in C.CORE_STEPS:
            r = C.get_run(m, v)
            ids = [i for i in C.common_ids(a, r, stratum="cap:maths")
                   if not C.is_capped(a.rows[i]) and not C.is_capped(r.rows[i])]
            x = C.compare(a, r, "lenient", subset=set(ids), stratum="cap:maths", boot=0)
            x["n_all"] = len(C.common_ids(a, r, stratum="cap:maths"))
            bf.append((v, x))
        hb = C.holm([x["p"] for _, x in bf])
        for (v, x), q in zip(bf, hb):
            x["p_holm"] = q
            R['bf'][(m, v)] = x
            cells = []
            for rule in C.RULES:
                t = next(t for t in lt[(m, rule)] if t["variant"] == v and t["stratum"] == "cap:maths")
                cells.append(f"{bc(t)}, {C.fmt_p(t['p_holm'])}")
                rows_csv.append([m, v, rule, "all common maths", t["n"], t["b"], t["c"], f"{t['p']:.4g}",
                                 f"{t['p_holm']:.4g}", "16 (HOLM_FAMILY_TEXT)", f"{100 * t['delta']:.2f}",
                                 "; ".join(a.files + C.get_run(m, v).files)])
            rows_csv.append([m, v, "lenient", "both-finished maths", x["n"], x["b"], x["c"], f"{x['p']:.4g}",
                             f"{x['p_holm']:.4g}", "4 (both-finished maths tests of this model)",
                             f"{100 * x['delta']:.2f}", "; ".join(a.files + C.get_run(m, v).files)])
            md_rows.append([C.MODEL_LABEL[m], C.variant_label(v), x["n_all"], *cells, x["n"],
                            f"{bc(x)}, {C.fmt_p(x['p'])}", C.fmt_p(x["p_holm"])])
            NUM[f"bothfinished {m} {v}"] = f"n={x['n']} {bc(x)} p={C.fmt_p(x['p'])} holm={C.fmt_p(x['p_holm'])}"
    out["mcn_csv"] = write_csv("extras_cap_mcnemar.csv", ["model", "version", "rule", "items", "n", "b_anchor_only",
                                                          "c_variant_only", "p", "p_holm", "holm_family",
                                                          "delta_pts", "source"], rows_csv)
    out["mcn_table"] = C.md_table(["model", "version vs anchor", "n maths", "lenient b/c, Holm p",
                                   "strict b/c, Holm p", "capped=wrong b/c, Holm p", "both-finished n",
                                   "both-finished b/c, p", "both-finished Holm p (4 tests)"], md_rows)

    # ---- 1d which Holm-significant conclusions change with the rule (16-test family per model and rule)
    R['lt'] = lt
    rows, nsig = [], {}
    for m in C.MODELS:
        for rule in C.RULES:
            nsig[(m, rule)] = sum(t["p_holm"] < 0.05 for t in lt[(m, rule)])
        for t0 in lt[(m, "lenient")]:
            ts = {rule: next(t for t in lt[(m, rule)] if t["variant"] == t0["variant"] and t["stratum"] == t0["stratum"])
                  for rule in C.RULES}
            sig = {rule: ts[rule]["p_holm"] < 0.05 for rule in C.RULES}
            if len(set(sig.values())) > 1:
                R['changes'][(m, t0['variant'], t0['stratum'])] = ts
                rows.append([C.MODEL_LABEL[m], C.variant_label(t0["variant"]), C.STRATUM_LABEL[t0["stratum"]],
                             *[f"{100 * ts[r]['delta']:+.1f} ({bc(ts[r])}, {C.fmt_p(ts[r]['p_holm'])})"
                               + (" *" if sig[r] else "") for r in C.RULES]])
                NUM[f"rule change {m} {t0['variant']} {t0['stratum']}"] = " | ".join(
                    f"{r}: {C.fmt_p(ts[r]['p_holm'])}" for r in C.RULES)
    out["change_table"] = C.md_table(["model", "version vs anchor", "capability",
                                      "lenient Δ (b/c, Holm p)", "strict Δ (b/c, Holm p)",
                                      "capped=wrong Δ (b/c, Holm p)"], rows) if rows else "(no changes)"
    out["nsig_table"] = C.md_table(["model"] + [f"Holm-significant of 16 ({r})" for r in C.RULES],
                                   [[C.MODEL_LABEL[m]] + [nsig[(m, r)] for r in C.RULES] for m in C.MODELS])
    for m in C.MODELS:
        NUM[f"nsig {m}"] = " / ".join(str(nsig[(m, r)]) for r in C.RULES)

    # ---- 1e Qwen 2B calibration twins under the three rules (orientation: b = imml-only right, c = imen-only right)
    rows, rows_csv = [], []
    for bits in ("Q4_K_M", "Q2_K"):
        A, B = C.get_run(QW2, f"{bits}-imml"), C.get_run(QW2, f"{bits}-imen")
        for s in ("cap:maths", "overall"):
            cells = []
            for rule in C.RULES:
                x = C.compare(A, B, rule, stratum=s, boot=0)
                cells.append(f"{bc(x)}, p = {C.fmt_p(x['p'])}")
                rows_csv.append([bits, s, rule, x["n"], x["b"], x["c"], f"{x['p']:.4g}", f"{100 * x['acc_anchor']:.2f}",
                                 f"{100 * x['acc_variant']:.2f}", "; ".join(A.files + B.files)])
                NUM[f"twins {bits} {s} {rule}"] = f"{bc(x)} p={C.fmt_p(x['p'])}"
                R['twins'][(bits, s, rule)] = x
            ids = [i for i in C.common_ids(A, B, stratum=s) if not C.is_capped(A.rows[i]) and not C.is_capped(B.rows[i])]
            x = C.compare(A, B, "lenient", subset=set(ids), stratum=s, boot=0)
            rows_csv.append([bits, s, "both-finished", x["n"], x["b"], x["c"], f"{x['p']:.4g}",
                             f"{100 * x['acc_anchor']:.2f}", f"{100 * x['acc_variant']:.2f}", "; ".join(A.files + B.files)])
            NUM[f"twins {bits} {s} both-finished"] = f"n={x['n']} {bc(x)} p={C.fmt_p(x['p'])}"
            R['twins_bf'][(bits, s)] = x
            rows.append([bits, C.STRATUM_LABEL[s], len(C.common_ids(A, B, stratum=s)), *cells,
                         f"n = {x['n']}: {bc(x)}, p = {C.fmt_p(x['p'])}"])
    out["twin_csv"] = write_csv("extras_cap_calibration_twins.csv",
                                ["bits", "stratum", "rule", "n", "b_imml_only", "c_imen_only", "p", "acc_imml_pct",
                                 "acc_imen_pct", "source"], rows_csv)
    out["twin_table"] = C.md_table(["bits", "items", "n", "lenient b/c", "strict b/c", "capped=wrong b/c",
                                    "both-finished (lenient)"], rows)

    # ---- figure
    plt = C.apply_style()
    fig, axs = plt.subplots(2, 3, figsize=(11, 6.6), sharey=False)
    axs = axs.ravel()
    rule_style = {"lenient": dict(marker="o", ls="-", mfc=None), "strict": dict(marker="s", ls="--", mfc="white"),
                  "capped_wrong": dict(marker="^", ls=":", mfc="white")}
    rule_name = {"lenient": "lenient", "strict": "strict (capped needs marker)", "capped_wrong": "capped = wrong"}
    xt = ["anchor", "Q4_K_M", "Q4_K_M\n-imml", "Q3_K_M\n-imml", "Q2_K\n-imml"]
    # W1 fix F1: every point of one model uses one item set = the MATH210 items its anchor completed (all 210,
    # except the Qwen3.5 4B anchor: 116 items, no MGSM th/bn/sw), so a line never joins different item sets.
    fig_ids = {m: C.common_ids(C.anchor_run(m), subset="MATH210", stratum="cap:maths") for m in C.MODELS}
    fig_n = {m: len(fig_ids[m]) for m in C.MODELS}
    R["fig_x1_n"] = fig_n
    figrows, same_sc = [], 0
    for m in C.MODELS:
        for v in C.ladder(m):
            rr = C.get_run(m, v)
            ac = {rule: C.accuracy(rr, rule, ids=fig_ids[m]) for rule in C.RULES}
            same_sc += ac["strict"]["k"] == ac["capped_wrong"]["k"]
            figrows.append([m, v, fig_n[m]] + [ac[x]["k"] for x in C.RULES]
                           + [f"{100 * ac[x]['acc']:.2f}" for x in C.RULES]
                           + [sum(C.is_capped(rr.rows[i]) for i in fig_ids[m]), "; ".join(rr.files)])
    R["fig_x1_same_strict_capped"] = (same_sc, len(figrows))
    out["fig_csv"] = write_csv("extras_cap_figure_data.csv",
                               ["model", "version", "n_anchor_math210_items", "k_lenient", "k_strict", "k_capped_wrong",
                                "lenient_pct", "strict_pct", "capped_wrong_pct", "capped", "source"], figrows)
    for k, m in enumerate(C.MODELS):
        ax = axs[k]
        for rule in C.RULES:
            ys = [100 * C.accuracy(C.get_run(m, v), rule, ids=fig_ids[m])["acc"] for v in C.ladder(m)]
            st = rule_style[rule]
            ax.plot(range(5), ys, color=C.MODEL_COLOR[m], ls=st["ls"], marker=st["marker"], lw=1.6, ms=6,
                    mfc=st["mfc"] or C.MODEL_COLOR[m], mec=C.MODEL_COLOR[m], label=rule_name[rule])
        ax.set_title(f"{C.MODEL_LABEL[m]}, anchor " + C.variant_label(C.ANCHOR[m]).replace(" (Mac CPU)", ", Mac CPU")
                     + f" (n = {fig_n[m]})", fontsize=9)
        ax.set_xticks(range(5))
        ax.set_xticklabels(xt, fontsize=7)
        ax.set_ylim(0, 85)
        ax.set_ylabel("maths accuracy (%)")
        if k == 0:
            ax.legend(loc="upper right", fontsize=7)
    ax = axs[5]
    for m in C.MODELS:
        ys = [100 * sum(C.is_capped(C.get_run(m, v).rows[i]) for i in fig_ids[m]) / fig_n[m] for v in C.ladder(m)]
        ax.plot(range(5), ys, color=C.MODEL_COLOR[m], ls=C.MODEL_LINESTYLE[m], marker="o", ms=5,
                label=C.MODEL_LABEL[m])
    ax.set_xticks(range(5))
    ax.set_xticklabels(xt, fontsize=7)
    ax.set_ylim(0, 100)
    ax.set_ylabel("maths answers hitting the 512-token cap (%)")
    ax.set_title("Cap rate, all five models", fontsize=9)
    ax.legend(fontsize=7, loc="upper left")
    fig.suptitle("Maths accuracy under three scoring rules and the 512-token cap rate (MATH210 items the anchor "
                 "completed: 210; Qwen3.5 4B 116)", fontsize=10)
    fig.tight_layout()
    H.save_fig_ex(fig, "fig_ex_cap_sensitivity")
    plt.close(fig)
    out["n_math210"] = {m: C.accuracy(C.anchor_run(m), "lenient", "MATH210", "cap:maths")["n"] for m in C.MODELS}
    return out


# ====================================================================== 2. maths-free imatrix control
def sec_imkn():
    out = {}
    kn = C.get_run(QW2, "Q4_K_M-imkn")
    comps = ["F16", "Q4_K_M", "Q4_K_M-imml", "Q4_K_M-imen"]
    kld = kld_table()
    rows = []
    for v in comps + ["Q4_K_M-imkn"]:
        r = C.get_run(QW2, v)
        a = {rule: C.accuracy(r, rule, None, "cap:maths") for rule in C.RULES}
        g = C.accuracy(r, "lenient", None, "bench:gsm8k")
        mg = C.accuracy(r, "lenient", None, "cap:multilingual")
        cr = C.cap_rate(r, None, "cap:maths")
        k = kld.get(C.file_variant(v))
        rows.append([C.variant_label(v), a["lenient"]["n"], C.acc_cell(a["lenient"]), p1(a["strict"]["acc"]),
                     p1(a["capped_wrong"]["acc"]), p1(g["acc"]), p1(mg["acc"]), f"{cr['k']} ({p1(cr['rate'])})",
                     f"{k['mean']:.4f}" if k else "–", r.source()])
        R['imkn_acc'][v] = (a, g, mg, cr, k)
        NUM[f"imkn table {v}"] = f"{p1(a['lenient']['acc'])} / cw {p1(a['capped_wrong']['acc'])} / kld {k['mean'] if k else '-'}"
    out["acc_table"] = C.md_table(["version", "n maths", "maths lenient % [CI]", "strict %", "capped=wrong %",
                                   "GSM8K % (n=150)", "MGSM % (n=300)", "capped (%)", "mean KLD (7 texts)",
                                   "source"], rows)
    recs, rows_csv = [], []
    for rule in ("lenient", "capped_wrong"):
        tests = []
        for v in comps:
            for s in ("cap:maths", "bench:gsm8k", "cap:multilingual"):
                x = C.compare(C.get_run(QW2, v), kn, rule, stratum=s)
                x.update(v=v, s=s, rule=rule)
                tests.append(x)
        fam = [x for x in tests if x["s"] == "cap:maths"]
        for x, q in zip(fam, C.holm([x["p"] for x in fam])):
            x["p_holm"] = q
        recs += tests
    md_rows = []
    for x in recs:
        rows_csv.append([x["rule"], x["v"], x["s"], x["n"], x["b"], x["c"], f"{x['p']:.4g}",
                         f"{x['p_holm']:.4g}" if "p_holm" in x else "", f"{100 * x['delta']:.2f}",
                         f"{100 * x['delta_ci_newcombe'][0]:.2f}", f"{100 * x['delta_ci_newcombe'][1]:.2f}",
                         f"{100 * x['delta_ci_boot'][0]:.2f}", f"{100 * x['delta_ci_boot'][1]:.2f}",
                         "; ".join(C.get_run(QW2, x["v"]).files + kn.files)])
        md_rows.append([C.RULE_TEXT[x["rule"]].split(" ")[0] if x["rule"] == "lenient" else "capped=wrong",
                        f"imkn vs {C.variant_label(x['v'])}", C.STRATUM_LABEL[x["s"]], x["n"], bc(x),
                        C.fmt_p(x["p"]), C.fmt_p(x["p_holm"]) if "p_holm" in x else "–", dcell(x)])
        R['imkn'][(x['v'], x['s'], x['rule'])] = x
        NUM[f"imkn vs {x['v']} {x['s']} {x['rule']}"] = f"{bc(x)} p={C.fmt_p(x['p'])} d={100 * x['delta']:+.1f}"
    out["test_table"] = C.md_table(["rule", "comparison", "items", "n", "b/c (other-only / imkn-only right)", "p",
                                    "Holm p (4 maths tests, per rule)", "Δ = imkn − other, points [Newcombe 95 % CI]"],
                                   md_rows)
    out["test_csv"] = write_csv("extras_imkn_tests.csv", ["rule", "comparator", "stratum", "n", "b_comparator_only",
                                                          "c_imkn_only", "p", "p_holm_4", "delta_pts", "newcombe_lo",
                                                          "newcombe_hi", "boot_lo", "boot_hi", "source"], rows_csv)
    # partial Q2_K-imkn
    pk = C.get_run(QW2, "Q2_K-imkn")
    ids = sorted(pk.rows, key=C.item_order().__getitem__)
    benches = collections.Counter(C.items()[i]["benchmark"] + ("-" + C.items()[i]["language"]
                                                               if C.items()[i]["benchmark"] == "mgsm" else "")
                                  for i in ids)
    prow = []
    for v in ("Q2_K-imkn", "Q2_K-imml", "Q2_K-imen", "F16"):
        r = C.get_run(QW2, v)
        a = C.accuracy(r, "lenient", ids=ids)
        cw = C.accuracy(r, "capped_wrong", ids=ids)
        cr = sum(C.is_capped(r.rows[i]) for i in ids)
        prow.append([C.variant_label(v) + (" (partial)" if v == "Q2_K-imkn" else ""), len(ids),
                     f"{a['k']} ({p1(a['acc'])})", f"{cw['k']} ({p1(cw['acc'])})", cr, r.source()])
        R['partial'][v] = (a, cw, cr)
        NUM[f"Q2_K-imkn partial {v}"] = f"{a['k']}/{len(ids)} cw {cw['k']} capped {cr}"
    out["partial_table"] = C.md_table(["version", "items (the 54 Q2_K-imkn finished)", "lenient right (%)",
                                       "capped=wrong right (%)", "capped", "source"], prow)
    out["partial_benches"] = ", ".join(f"{k} {v}" for k, v in benches.items())
    q2 = [kld.get(t) for t in ("Q2_K", "Q2_K-imml", "Q2_K-imen", "Q2_K-imkn")]
    out["q2kld"] = ", ".join(f"{t} {k['mean']:.4f}" for t, k in zip(("Q2_K", "Q2_K-imml", "Q2_K-imen", "Q2_K-imkn"), q2))
    NUM["Q2 KLD means"] = out["q2kld"]
    return out


def kld_table():
    import csv
    data = collections.OrderedDict()
    for r in csv.DictReader(open(os.path.join(C.RESULTS, "quant", "kld.csv"), encoding="utf-8")):
        data.setdefault(r["tag"], {})[r["text"]] = r  # last row per (tag, text), as the ledger (f)
    out = {}
    for tag, d in data.items():
        out[tag] = dict(texts={t: (float(v["mean_kld"]), float(v["kld_err"])) for t, v in d.items()},
                        mean=sum(float(v["mean_kld"]) for v in d.values()) / len(d), n=len(d))
    return out


def _group_cov(cov):
    """Group filled-marker overlaps of Figure X2 by marker pair across panels (W1 fix R4-FS1 caption)."""
    g = collections.OrderedDict()
    for pan, m, v, x0, y0, m2, v2, x2, y2 in cov:
        k = (m, v, m2, v2, x0, x2)
        if k in g:
            g[k][0].append(pan)
        else:
            g[k] = ([pan], y0, y2)
    return g


FS_DODGE = 0.08  # horizontal offset between models in fig_ex_file_size_bits (category units; W2 fix R5-FS1)


# ====================================================================== 3. calibration language
# strata printed for all three rules in Table X3a (GSM8K added in W1 fix R4-N1: the strict GSM8K row is significant)
SHOW_ALL_RULES = ("overall", "maths", "GSM8K", "MGSM non-English (5 langs)")


def sec_callang():
    out = {}
    nonen = frozenset(i for i, it in C.items().items() if it["benchmark"] == "mgsm" and it["language"] != "en")
    strata = [("overall", None, "overall"), ("cap:knowledge", None, "knowledge"), ("cap:commonsense", None, "commonsense"),
              ("cap:maths", None, "maths"), ("bench:gsm8k", None, "GSM8K"), ("cap:multilingual", None, "MGSM (6 langs)"),
              ("cap:multilingual", nonen, "MGSM non-English (5 langs)")] + \
             [(f"lang:{l}", None, f"MGSM {l}") for l in C.LANGS]
    rows_md, rows_csv = [], []
    for bits in ("Q4_K_M", "Q2_K"):
        A, B = C.get_run(QW2, f"{bits}-imml"), C.get_run(QW2, f"{bits}-imen")
        for rule in ("lenient", "strict", "capped_wrong"):  # strict added in W1 fix R3-MF1 (all 3 declared rules)
            recs = []
            for s, sub, lab in strata:
                x = C.compare(A, B, rule, subset=sub, stratum=s)
                x["lab"], x["s"], x["sub"] = lab, s, sub
                recs.append(x)
            fam = [x for x in recs if x["s"] in C.HOLM_STRATA and x["lab"] != "MGSM non-English (5 langs)"]
            for x, q in zip(fam, C.holm([x["p"] for x in fam])):
                x["p_holm"] = q
            for x in recs:
                psi = (x["b"] + x["c"]) / x["n"]
                mde = H.mde_paired(x["n"], psi)
                # † (W1 fix R3-S4): an MDE above psi is impossible (|Δ| ≤ psi); flagged in the CSV and excluded from
                # every quoted MDE range
                x["mde_exceeds_psi"] = int(mde > psi)
                if x["n"] >= 150 and mde <= psi:
                    out.setdefault("mde_exact_power", []).append(H.mcnemar_exact_power(x["n"], psi, mde))
                show = rule == "lenient" or x["lab"] in SHOW_ALL_RULES
                if show:
                    rows_md.append([bits, {"lenient": "lenient", "strict": "strict", "capped_wrong": "capped=wrong"}[rule],
                                    x["lab"], x["n"],
                                    p1(x["acc_anchor"]), p1(x["acc_variant"]), bc(x), C.fmt_p(x["p"]),
                                    C.fmt_p(x["p_holm"]) if "p_holm" in x else "–", dcell(x),
                                    f"{100 * mde:.1f}" + ("†" if mde > psi else "")])
                rows_csv.append([bits, rule, x["lab"], x["n"], f"{100 * x['acc_anchor']:.2f}",
                                 f"{100 * x['acc_variant']:.2f}", x["b"], x["c"], f"{x['p']:.4g}",
                                 f"{x['p_holm']:.4g}" if "p_holm" in x else "", f"{100 * x['delta']:.2f}",
                                 f"{100 * x['delta_ci_newcombe'][0]:.2f}", f"{100 * x['delta_ci_newcombe'][1]:.2f}",
                                 f"{100 * x['delta_ci_boot'][0]:.2f}", f"{100 * x['delta_ci_boot'][1]:.2f}",
                                 f"{100 * mde:.2f}", x["mde_exceeds_psi"],
                                 *[sum(C.is_capped(r_.rows[i]) for i in C.common_ids(A, B, subset=x["sub"], stratum=x["s"]))
                                   for r_ in (A, B)],
                                 "; ".join(A.files + B.files)])
                R['cl'][(bits, rule, x['lab'])] = (x, mde)
                NUM[f"callang {bits} {rule} {x['lab']}"] = (f"{p1(x['acc_anchor'])} vs {p1(x['acc_variant'])} {bc(x)} "
                                                            f"p={C.fmt_p(x['p'])} d={dcell(x)} mde={100 * mde:.1f}")
    out["table"] = C.md_table(["bits", "rule", "items", "n", "imml %", "imen %", "b/c (imml-only / imen-only right)",
                               "p", "Holm p (4 capabilities)", "Δ = imen − imml, points [Newcombe 95 % CI]",
                               "MDE at 80 % power (points)"], rows_md)
    out["csv"] = write_csv("extras_calibration_language.csv", *C.with_ci_test_flag(
                           ["bits", "rule", "items", "n", "acc_imml", "acc_imen", "b_imml_only", "c_imen_only", "p",
                            "p_holm_4cap", "delta_pts", "newcombe_lo", "newcombe_hi", "boot_lo", "boot_hi", "mde80_pts",
                            "mde_exceeds_psi", "capped_imml", "capped_imen", "source"], rows_csv, "p"))
    out["n_dagger_hidden"] = sum(1 for r in rows_csv if r[-4] == 1 and not (
        r[1] == "lenient" or r[2] in SHOW_ALL_RULES))
    # KLD per text
    kld = kld_table()
    texts = ["en", "zh", "ja", "th", "bn", "sw", "knowledge"]
    rows, rows_csv = [], []
    for bits in ("Q4_K_M", "Q4_0", "IQ4_NL", "Q3_K_M", "Q2_K"):
        ml, en, st = kld[f"{bits}-imml"], kld[f"{bits}-imen"], kld.get(bits)
        cells = []
        for t in texts:
            a, b = ml["texts"][t][0], en["texts"][t][0]
            cells.append(f"{100 * (a / b - 1):+.0f}")
            rows_csv.append([bits, t, f"{st['texts'][t][0]:.6f}" if st else "", f"{b:.6f}", f"{en['texts'][t][1]:.6f}",
                             f"{a:.6f}", f"{ml['texts'][t][1]:.6f}", f"{100 * (a / b - 1):.2f}"])
        nonen_mean = statistics.mean(100 * (ml["texts"][t][0] / en["texts"][t][0] - 1) for t in texts[1:6])
        rows.append([bits, f"{en['mean']:.4f}", f"{ml['mean']:.4f}", *cells, f"{nonen_mean:+.1f}"])
        R['kld'][bits] = (en['mean'], ml['mean'], {t: 100 * (ml['texts'][t][0] / en['texts'][t][0] - 1) for t in texts}, nonen_mean)
        NUM[f"kld {bits} imml vs imen %"] = " ".join(f"{t}:{c}" for t, c in zip(texts, cells))
    out["kld_table"] = C.md_table(["bits", "mean KLD imen", "mean KLD imml", *[f"{t} %" for t in texts],
                                   "mean of the 5 non-English %"], rows)
    out["kld_csv"] = write_csv("extras_kld_by_text.csv", ["bits", "text", "kld_stock", "kld_imen", "kld_imen_err",
                                                          "kld_imml", "kld_imml_err", "imml_vs_imen_pct"], rows_csv)
    return out


# ====================================================================== 4. prompt speed
SPEED_RUNGS = ["Q8_0", "Q4_K_M", "Q4_K_M-imml", "Q3_K_M-imml", "Q2_K-imml"]
REPACKED = {"Q4_0", "Q4_K", "Q5_K", "Q6_K", "Q8_0", "IQ4_NL", "MXFP4", "Q1_0"}


def sec_speed():
    out = {}
    rb = H.repack_branches()
    out["commit"] = H.vendored_commit()
    out["repack"] = rb
    rows, rows_csv, fig = [], [], {}
    for m in C.MODELS:
        sp = H.speed_rows(H.SPEED_FILES[m])
        base = sp[f"{C.MODEL_FILE[m]}-Q4_K_M-imml.gguf"]
        for v in SPEED_RUNGS:
            nm = f"{C.MODEL_FILE[m]}-{v}.gguf"
            if nm not in sp:
                continue
            s = sp[nm]
            if not s["type_ok"]:
                raise SystemExit(f"type mismatch {nm}")
            bpw = C.bpw_for(m, v)["bpw"]
            rp, rt = s["pp"] / base["pp"], s["tg"] / base["tg"]
            fig[(m, v)] = (bpw, rp, rt)
            amb = " ‡ (ambiguous file)" if (m, v) == ("llama-3.2-1b-instruct", "Q4_K_M") else ""  # ledger d2
            rows.append([C.MODEL_LABEL[m], C.variant_label(v) + amb, f"{bpw:.2f}", s["size"],
                         f"{s['pp']:.2f} ± {s['pp_sd']:.2f}", f"{rp:.2f}×", f"{s['tg']:.2f} ± {s['tg_sd']:.2f}",
                         f"{rt:.2f}×", f"`{s['source']}`"])
            rows_csv.append([m, v, f"{bpw:.4f}", s["size"], s["pp"], s["pp_sd"], f"{rp:.4f}", s["tg"], s["tg_sd"],
                             f"{rt:.4f}", s["source"]])
            R['speed'][(m, v)] = (s, rp, rt, bpw)
            NUM[f"speed {m} {v}"] = f"pp {s['pp']} ({rp:.2f}x) tg {s['tg']} ({rt:.2f}x)"
    out["table"] = C.md_table(["model", "version", "BPW", "printed size", "pp128 tok/s (mean ± sd)",
                               "pp128 / Q4_K_M-imml", "tg64 tok/s (mean ± sd)", "tg64 / Q4_K_M-imml", "source"], rows)
    out["csv"] = write_csv("extras_speed.csv", ["model", "version", "bpw", "printed_size", "pp128", "pp128_sd",
                                                "pp_ratio_vs_Q4_K_M-imml", "tg64", "tg64_sd",
                                                "tg_ratio_vs_Q4_K_M-imml", "source"], rows_csv)
    # Qwen 2B: three sweeps, more 4-bit formats
    rows = []
    for f in [H.SPEED_FILES[QW2]] + H.QWEN2B_REPEATS:
        sp = H.speed_rows(f)
        base = sp["Qwen3.5-2B-Q4_K_M-imml.gguf"]
        for v in ("Q4_K_M", "Q4_0-imml", "IQ4_NL-imml", "Q3_K_M-imml", "Q2_K-imml"):
            s = sp.get(f"Qwen3.5-2B-{v}.gguf")
            if s:
                rows.append([f"`{f}`", C.variant_label(v), f"{s['pp']:.2f}", f"{s['pp'] / base['pp']:.2f}×",
                             f"{s['tg']:.2f}", f"{s['tg'] / base['tg']:.2f}×"])
                R['qsweep'][(f, v)] = (s['pp'] / base['pp'], s['tg'] / base['tg'])
                NUM[f"qwen2b sweep {os.path.basename(f)} {v}"] = f"{s['pp'] / base['pp']:.2f}x / {s['tg'] / base['tg']:.2f}x"
    out["qwen_table"] = C.md_table(["sweep file", "version", "pp128 tok/s", "pp128 / Q4_K_M-imml (same sweep)",
                                    "tg64 tok/s", "tg64 / Q4_K_M-imml"], rows)
    # Phi Q8_0 with -lm none
    import re
    txt = open(os.path.join(C.RESULTS, "speed", "20261205-phi-q8.md"), encoding="utf-8").read()
    out["phi_q8"] = {t: re.search(rf"\|\s*{t}\s*\|\s*([\d.]+ ± [\d.]+)", txt).group(1) for t in ("pp128", "tg64")}
    q4s = H.speed_rows("results/speed/20261127-233057-b.md")["Qwen3.5-4B-Q4_K_M.gguf"]
    q4l = H.speed_rows(H.SPEED_FILES["qwen3.5-4b"])["Qwen3.5-4B-Q4_K_M.gguf"]
    out["q4stock"] = (f"{q4l['pp']:.2f} ± {q4l['pp_sd']:.2f}", f"{q4s['pp']:.2f} ± {q4s['pp_sd']:.2f}")
    # type composition of block weights, from the llama-quantize logs (cross-checked against headers on disk)
    rows, rows_csv, xchk = [], [], []
    for m in C.MODELS:
        for v in ("Q4_K_M-imml", "Q3_K_M-imml", "Q2_K-imml"):
            name = f"{C.MODEL_FILE[m]}-{v}.gguf"
            ql = C.quantize_logs()[name]
            ts = H.qlog_tensors(os.path.join(C.ROOT, ql["log"]))
            blk = [t for t in ts if t[0].startswith("blk.") and sum(d > 1 for d in t[1]) >= 2]
            tot = sum(t[3] for t in blk)
            by = collections.Counter()
            for t in blk:
                by[t[2]] += t[3]
            rep = sum(b for ty, b in by.items() if ty in REPACKED)
            nrep = sum(b for ty, b in by.items() if ty in ("Q3_K", "Q2_K"))
            other = max(0.0, tot - rep - nrep)
            p = C.find_model_file(m, v)
            if p:
                hdr = {n: ty for n, d, ty, b in H.gguf_tensors(p)}
                mism = sum(1 for t in ts if hdr.get(t[0]) != t[2])
                xchk.append(f"{os.path.basename(p)}: {mism} of {len(ts)} tensor types differ from the header")
            mix = ", ".join(f"{ty} {100 * b / tot:.0f}" for ty, b in sorted(by.items(), key=lambda kv: -kv[1]))
            rows.append([C.MODEL_LABEL[m], C.variant_label(v), f"{100 * rep / tot:.0f}", f"{100 * nrep / tot:.0f}",
                         f"{100 * other / tot:.0f}", mix, f"`{ql['log']}`"])
            rows_csv.append([m, v, f"{tot:.2f}", f"{100 * rep / tot:.2f}", f"{100 * nrep / tot:.2f}",
                             f"{100 * other / tot:.2f}", json.dumps({k: round(b, 2) for k, b in by.items()}), ql["log"]])
            R['mix'][(m, v)] = (100 * rep / tot, 100 * nrep / tot)
            NUM[f"type mix {m} {v}"] = f"repacked {100 * rep / tot:.0f}% q3/q2 {100 * nrep / tot:.0f}%"
    out["mix_table"] = C.md_table(["model", "version", "% repacked on dotprod (Q4_K/Q5_K/Q6_K/Q8_0…)",
                                   "% Q3_K or Q2_K (no dotprod repack)", "% other (F16/F32)",
                                   "type mix (% of block-weight MiB)", "source"], rows)
    out["mix_csv"] = write_csv("extras_block_type_mix.csv", ["model", "version", "block_weight_mib", "pct_repacked",
                                                             "pct_q3k_q2k", "pct_other", "mib_by_type", "source"],
                               rows_csv)
    out["xchk"] = xchk
    # figure
    SMALL_STOCK = "llama-3.2-1b-instruct"
    _ov = (fig[(SMALL_STOCK, "Q4_K_M")], fig[("phi-4-mini-instruct", "Q4_K_M")])
    assert abs(_ov[0][0] - _ov[1][0]) < 0.02 and abs(_ov[0][1] - _ov[1][1]) < 0.02, _ov  # the overlap being fixed
    out["stock_overlap"] = _ov
    plt = C.apply_style()
    f, axs = plt.subplots(1, 2, figsize=(10, 4.2), sharex=True)
    mk = {"Q8_0": "s", "Q4_K_M": "v", "Q4_K_M-imml": "o", "Q3_K_M-imml": "^", "Q2_K-imml": "D"}
    for j, (ax, lab) in enumerate(zip(axs, ("prompt processing (pp128)", "generation (tg64)"))):
        for m in C.MODELS:
            pts = [(v, fig[(m, v)]) for v in SPEED_RUNGS if (m, v) in fig]
            line = [p for v, p in pts if v != "Q4_K_M"]
            line.sort()
            ax.plot([p[0] for p in line], [p[1 + j] for p in line], color=C.MODEL_COLOR[m], ls=C.MODEL_LINESTYLE[m],
                    lw=1.6, label=C.MODEL_LABEL[m])
            for v, p in pts:
                st = v == "Q4_K_M"  # stock: shifted +0.12 BPW (as in fig_rq1_speed_vs_bpw) and drawn on top (W1 fix FS2)
                # Llama 3.2 1B and Phi-4-mini stock share BPW 5.18 and pp ratio ~1.0: Llama's stock triangle is drawn
                # smaller and last, inside Phi's (W1 fix FS2b; stated in the caption)
                small = st and m == SMALL_STOCK
                ax.plot(p[0] + (0.12 if st else 0), p[1 + j], marker=mk[v], color=C.MODEL_COLOR[m],
                        ms=3.5 if small else 6, mfc="white" if st else C.MODEL_COLOR[m],
                        mew=1.1 if small else (1.3 if st else 1.0), ls="none",
                        zorder=5 if small else (4 if st else 3))
        # a filled rung marker hidden under another model's (shifted) open stock triangle is redrawn at half size on
        # top, as in Figure RQ2-3 (W1 fix R3-FS1: Gemma 4 E2B Q3_K_M-imml under Qwen3.5 2B stock in tg64)
        stock_xy = [(m, fig[(m, "Q4_K_M")][0] + 0.12, fig[(m, "Q4_K_M")][1 + j]) for m in C.MODELS if (m, "Q4_K_M") in fig]
        for m in C.MODELS:
            for v in SPEED_RUNGS:
                if v == "Q4_K_M" or (m, v) not in fig:
                    continue
                x0, y0 = fig[(m, v)][0], fig[(m, v)][1 + j]
                hit = [m2 for m2, xs, ys in stock_xy if m2 != m and abs(xs - x0) < 0.03 and abs(ys - y0) < 0.04]
                if hit:
                    ax.plot(x0, y0, marker=mk[v], color=C.MODEL_COLOR[m], ms=3.5, mec=C.MODEL_COLOR[m], mew=0,
                            ls="none", zorder=6)  # W2 fix R5-FS2: no white edge
                    out.setdefault("covered", []).append((lab.split(" (")[1].rstrip(")"), m, v, x0, y0, hit[0],
                                                         fig[(hit[0], "Q4_K_M")][0] + 0.12,
                                                         fig[(hit[0], "Q4_K_M")][1 + j]))
                    continue
                # W1 fix R4-FS1: a filled marker hidden under another model's filled marker of a later-drawn model
                # (same zorder, plotted later in C.MODELS order) is redrawn at half size on top as well
                hitf = [(m2, v2) for m2 in C.MODELS[C.MODELS.index(m) + 1:] for v2 in SPEED_RUNGS
                        if v2 != "Q4_K_M" and (m2, v2) in fig and abs(fig[(m2, v2)][0] - x0) < 0.03
                        and abs(fig[(m2, v2)][1 + j] - y0) < 0.04]
                if hitf:
                    ax.plot(x0, y0, marker=mk[v], color=C.MODEL_COLOR[m], ms=3.5, mec=C.MODEL_COLOR[m], mew=0,
                            ls="none", zorder=6)  # W2 fix R5-FS2: no white edge
                    m2, v2 = hitf[0]
                    out.setdefault("covered_f", []).append((lab.split(" (")[1].rstrip(")"), m, v, x0, y0, m2, v2,
                                                           fig[(m2, v2)][0], fig[(m2, v2)][1 + j]))
        ax.axhline(1.0, color=C.NEUTRAL["muted"], lw=0.8)
        ax.axhline(0.5, color=C.NEUTRAL["muted"], lw=0.8, ls=(0, (2, 2)))
        ax.set_xlabel("bits per weight (measured)")
        ax.set_ylabel("speed ÷ Q4_K_M-imml speed (ratio)")
        ax.set_title(lab.capitalize(), fontsize=9)
        ax.set_ylim(0, 1.6)
    from matplotlib.lines import Line2D
    h = [Line2D([], [], color=C.MODEL_COLOR[m], ls=C.MODEL_LINESTYLE[m], lw=1.6, label=C.MODEL_LABEL[m])
         for m in C.MODELS]
    h += [Line2D([], [], color=C.NEUTRAL["ink"], marker=mk[v], ls="none", mfc="white" if v == "Q4_K_M" else
                 C.NEUTRAL["ink"], label=C.variant_label(v)) for v in SPEED_RUNGS]
    axs[1].legend(handles=h, fontsize=7, loc="upper right", ncol=2)
    f.suptitle("OUKITEL C51 (Unisoc T606, CPU, 8 threads), llama-bench, llama.cpp 5e03bdd", fontsize=10)
    f.tight_layout()
    H.save_fig_ex(f, "fig_ex_prompt_speed_bits")
    plt.close(f)
    return out


# ====================================================================== 5. file sizes
def sec_size():
    out = {}
    rows, rows_csv, fig = [], [], {}
    for m in C.MODELS:
        ref = C.bpw_for(m, "Q4_K_M")
        for v in ["F16", "Q8_0", "Q4_K_M", "Q4_K_M-imml", "Q3_K_M-imml", "Q2_K-imml"]:
            r = C.bpw_for(m, v)
            lb = C.llama_bench_sizes().get(r["file"])
            ch = 100 * (r["tensor_bytes"] / ref["tensor_bytes"] - 1)
            fig[(m, v)] = (r["gib"], r["bpw"], ch)
            rows.append([C.MODEL_LABEL[m], C.variant_label(v), f"{r['gib']:.3f}",
                         ("– (deleted)" if not r["file_bytes"] else f"≈{r['file_bytes']:,.0f} (deleted; kld.csv whole MiB)"
                          if "kld.csv" in (r["file_src"] or "") else f"{r['file_bytes']:,.0f}"), f"{r['bpw']:.2f}",
                         f"{ch:+.1f}", f"{lb[-1][1] / 1024:.2f} GiB" if lb else "–", r["tensor_src"]])
            rows_csv.append([m, v, r["tensor_bytes"], r["file_bytes"] or "", f"{r['bpw']:.4f}", f"{ch:.2f}",
                             r["tensor_src"].replace("`", ""), (r["file_src"] or "").replace("`", "")])
            R['size'][(m, v)] = r
            NUM[f"size {m} {v}"] = f"{r['gib']:.3f} GiB bpw {r['bpw']:.2f} {ch:+.1f}%"
    out["table"] = C.md_table(["model", "version", "tensor GiB", "file bytes on disk", "BPW",
                               "tensor size vs stock Q4_K_M (%)", "llama-bench printed size", "tensor-size source"],
                              rows)
    out["csv"] = write_csv("extras_file_sizes.csv", ["model", "version", "tensor_bytes", "file_bytes", "bpw",
                                                     "pct_vs_Q4_K_M", "tensor_src", "file_src"], rows_csv)
    # Q4_K_M -> Q2_K-imml shrink per model (tensor bytes) and Gemma on-disk bytes
    shr = {m: fig[(m, "Q2_K-imml")][2] for m in C.MODELS}
    out["shrink"] = shr
    g4 = C.bpw_for("gemma-4-e2b-it", "Q4_K_M")
    g2 = C.bpw_for("gemma-4-e2b-it", "Q2_K-imml")
    out["gemma_disk"] = (g4["file_bytes"], g2["file_bytes"], 100 * (g2["file_bytes"] / g4["file_bytes"] - 1))
    NUM["gemma disk"] = out["gemma_disk"]
    # Gemma breakdown from headers
    rows, rows_csv, gb = [], [], {}
    n_par = C.param_count("gemma-4-e2b-it")[0]
    for v in ["F16", "Q8_0", "Q4_K_M", "Q4_K_M-imml", "Q3_K_M-imml", "Q2_K-imml"]:
        p = C.find_model_file("gemma-4-e2b-it", v)
        ts = H.gguf_tensors(p)
        ple = [t for t in ts if t[0] == "per_layer_token_embd.weight"][0]
        tot = sum(t[3] for t in ts)
        gb[v] = (ple[3] / 2**30, (tot - ple[3]) / 2**30)
        rows.append([C.variant_label(v), f"`{C.rel(p)}`", "×".join(str(d) for d in ple[1]), ple[2],
                     f"{ple[3] / 2**30:.3f}", f"{(tot - ple[3]) / 2**30:.3f}", f"{tot / 2**30:.3f}",
                     f"{100 * ple[3] / tot:.0f}"])
        rows_csv.append([v, C.rel(p), ple[2], ple[3], tot - ple[3], tot])
        R['ple'][v] = (ple[2], ple[3], tot)
        NUM[f"gemma ple {v}"] = f"{ple[2]} {ple[3] / 2**30:.3f} rest {(tot - ple[3]) / 2**30:.3f} share {100 * ple[3] / tot:.0f}%"
    ple_el = math.prod(ple[1])
    out["ple_share_params"] = ple_el / n_par
    cl_ = open(os.path.join(C.RESULTS, "logs", "convert-gemma-4-E2B-it.log"), encoding="utf-8").read().split("\n")
    k = next(i for i, l in enumerate(cl_) if "per_layer_token_embd.weight" in l)
    out["conv_line"] = (k + 1, cl_[k].split("hf-to-gguf:")[-1].strip())
    out["q6_lines"] = []
    for v in ("Q4_K_M-imml", "Q3_K_M-imml", "Q2_K-imml"):
        lp = os.path.join("results", "quant", "logs", f"ladder-gemma-4-E2B-it-{v}.log")
        ll = open(os.path.join(C.ROOT, lp), encoding="utf-8", errors="replace").read().split("\n")
        h = next(i for i, l in enumerate(ll) if "] per_layer_token_embd.weight" in l)
        c = next(i for i in range(h, h + 6) if "converting to q6_K" in ll[i])
        out["q6_lines"].append((lp, c + 1))
    out["ple_elements"] = ple_el
    out["n_par"] = n_par
    NUM["gemma ple elements share"] = f"{ple_el} / {n_par} = {100 * ple_el / n_par:.1f}%"
    out["gemma_table"] = C.md_table(["version", "file", "per_layer_token_embd shape", "its type", "its GiB",
                                     "all other tensors GiB", "total tensor GiB", "per-layer table share of bytes (%)"],
                                    rows)
    out["gemma_csv"] = write_csv("extras_gemma_breakdown.csv", ["version", "file", "ple_type", "ple_bytes",
                                                                "other_bytes", "total_tensor_bytes"], rows_csv)
    # other models' largest single tensor at Q2_K-imml from the quantize log (context)
    # figure
    plt = C.apply_style()
    f, axs = plt.subplots(1, 2, figsize=(10, 4.2), gridspec_kw=dict(width_ratios=[1.15, 1]))
    rungs = ["Q8_0", "Q4_K_M-imml", "Q3_K_M-imml", "Q2_K-imml"]
    ax = axs[0]
    # W2 fix R5-FS1: near-equal values (Llama 3.2 1B vs Phi-4-mini at Q8_0 and Q3_K_M-imml; all five Q4_K_M-imml
    # points at about 100 %) hid markers; each model is offset horizontally (dodge) so all 20 markers are visible
    dodge = {m: FS_DODGE * (i - (len(C.MODELS) - 1) / 2) for i, m in enumerate(C.MODELS)}
    out["dodge"] = max(abs(d) for d in dodge.values())
    out["imml_pct"] = [100 + fig[(m, "Q4_K_M-imml")][2] for m in C.MODELS]
    for m in C.MODELS:
        ys = [100 + fig[(m, v)][2] for v in rungs]
        ax.plot([i + dodge[m] for i in range(4)], ys, color=C.MODEL_COLOR[m], ls=C.MODEL_LINESTYLE[m], marker="o",
                ms=5, label=C.MODEL_LABEL[m])
    ax.axhline(100, color=C.NEUTRAL["muted"], lw=0.8)
    ax.set_xticks(range(4))
    ax.set_xticklabels(["Q8_0", "Q4_K_M-imml", "Q3_K_M-imml", "Q2_K-imml"], fontsize=8)
    ax.set_xlim(-0.5, 3.5)
    ax.set_ylabel("tensor size (% of the stock Q4_K_M file)")
    ax.set_title("Size of each version relative to Q4_K_M", fontsize=9)
    ax.legend(fontsize=7)
    ax = axs[1]
    gv = ["Q8_0", "Q4_K_M-imml", "Q3_K_M-imml", "Q2_K-imml"]
    a1 = [gb[v][0] for v in gv]
    a2 = [gb[v][1] for v in gv]
    ax.bar(range(4), a1, width=0.6, color=C.MODEL_COLOR["gemma-4-e2b-it"], edgecolor="white", linewidth=2,
           label="per_layer_token_embd (one tensor)")
    ax.bar(range(4), a2, bottom=a1, width=0.6, color="#B8B8B8", edgecolor="white", linewidth=2,
           label="all other tensors")
    for i, v in enumerate(gv):
        ax.text(i, a1[i] / 2, f"{a1[i]:.2f}", ha="center", va="center", color="white", fontsize=7)
        ax.text(i, a1[i] + a2[i] + 0.05, f"{a1[i] + a2[i]:.2f}", ha="center", va="bottom", fontsize=7)
    ax.set_xticks(range(4))
    ax.set_xticklabels(gv, fontsize=8)
    ax.set_ylabel("tensor size (GiB)")
    ax.set_title("Gemma 4 E2B: where the bytes are", fontsize=9)
    ax.set_axisbelow(True)
    ax.grid(axis="x", visible=False)
    ax.legend(fontsize=7, loc="upper right")
    ax.set_ylim(0, 5.4)
    f.suptitle("Model file size by quantization version (GGUF headers and llama-quantize logs)", fontsize=10)
    f.tight_layout()
    H.save_fig_ex(f, "fig_ex_file_size_bits")
    plt.close(f)
    return out


# ====================================================================== 6. load mode memory
def sec_mem():
    rows, rows_csv = [], []
    lines = H.mem_lines()
    base = {f: v for f, mode, v in lines if mode == "default"}
    res, anon, filec = {}, {}, {}
    for f, mode, v in lines:
        if not v:
            rows.append([f"`{f}`", f"`{mode}`", "–", "–", "–", "–", "–", "–", "printed nothing"])
            rows_csv.append([f, mode, "", "", "", "", "", "", ""])
            continue
        dflt = mode == "default"
        ch = None if dflt else 100 * (v["VmHWM"] / base[f]["VmHWM"] - 1)
        cha = None if dflt else 100 * (v["RssAnon"] / base[f]["RssAnon"] - 1)
        chf = None if dflt else 100 * (v["RssFile"] / base[f]["RssFile"] - 1)
        res[(f, mode)] = ch
        anon[(f, mode)] = cha
        filec[(f, mode)] = chf
        rows.append([f"`{f}`", f"`{mode}`", f"{v['VmHWM']:,}", f"{v['RssAnon']:,}", f"{v['RssFile']:,}",
                     *(f"{x:+.1f}" if x is not None else "–" for x in (ch, cha, chf)), ""])
        rows_csv.append([f, mode, v["VmHWM"], v["VmRSS"], v["RssAnon"], v["RssFile"],
                         *(f"{x:.2f}" if x is not None else "" for x in (ch, cha, chf))])
        R['mem'][(f, mode)] = (v, ch)
        NUM[f"mem {f} {mode}"] = f"{v['VmHWM']} {ch} anon {cha} file {chf}"
    return dict(table=C.md_table(["model file (phone)", "setting", "VmHWM kB", "RssAnon kB", "RssFile kB",
                                  "VmHWM vs default (%)", "RssAnon vs default (%)", "RssFile vs default (%)", "note"],
                                 rows),
                csv=write_csv("extras_load_mode_memory.csv", ["file", "setting", "VmHWM_kB", "VmRSS_kB", "RssAnon_kB",
                                                              "RssFile_kB", "VmHWM_change_pct", "RssAnon_change_pct",
                                                              "RssFile_change_pct"], rows_csv),
                res=res, anon=anon, file=filec)


# ====================================================================== 7. energy method bias
def sec_energy():
    rows, rows_csv, inc = [], [], []
    for a in C.discover_apps():
        x = a["metrics"]
        if a["platform"] != "android" or x["mode"] != "unplugged":
            continue
        drop = x["batt_first"] - x["batt_last"]
        gauge = x["gauge_mAh"]
        ratio = x["E_mAh"] / gauge - 1
        lo = x["E_mAh"] / ((drop + 1) * C.BL.BATTERY_MAH / 100) - 1
        hi = x["E_mAh"] / ((drop - 1) * C.BL.BATTERY_MAH / 100) - 1
        use = drop >= 10
        reason = ("used" if use else f"excluded: drop of {drop} points, so the ±1-point gauge step is "
                                     f"{100 / drop:.0f} % of the drop (started at {x['batt_first']} %)")
        spike = a["sha"].startswith("6f85a640a97c")  # bartowski spike Q4_K_M file (handoff F7), not the ladder file
        rows.append([f"`{a['rid']}`", C.MODEL_LABEL[a["model"]],
                     C.variant_label(a["variant"]) + (" (bartowski spike file)" if spike else ""),
                     f"{x['batt_first']} → {x['batt_last']}", drop, f"{gauge:,.1f}", f"{x['E_mAh']:,.1f}",
                     f"{x['E_J']:,.0f}", f"{100 * ratio:+.1f}", f"{100 * lo:+.1f} to {100 * hi:+.1f}", reason])
        rows_csv.append([a["rid"], a["model"], a["variant"], x["batt_first"], x["batt_last"], drop, f"{gauge:.2f}",
                         f"{x['E_mAh']:.2f}", f"{x['E_J']:.1f}", f"{100 * ratio:.2f}", f"{100 * lo:.2f}",
                         f"{100 * hi:.2f}", int(use), "; ".join(a["source"])])
        if use:
            inc.append((a["rid"], ratio, x["batt_first"]))
        R['energy'][a['rid']] = (x, drop, gauge, ratio, lo, hi, use)
        NUM[f"energy {a['rid']}"] = f"{x['batt_first']}->{x['batt_last']} int {x['E_mAh']:.1f} gauge {gauge:.1f} {100 * ratio:+.1f}%"
    return dict(table=C.md_table(["run", "model", "version", "battery % start → end", "drop (points)",
                                  "gauge mAh (drop × 5,150 / 100)", "current integral mAh", "current integral J",
                                  "integral vs gauge (%)", "range if the drop is ±1 point", "use"], rows),
                csv=write_csv("extras_energy_bias.csv", ["run", "model", "variant", "batt_start", "batt_end",
                                                         "drop_pts", "gauge_mAh", "integral_mAh", "integral_J",
                                                         "bias_pct", "bias_lo_pct", "bias_hi_pct", "used", "source"],
                              rows_csv), inc=inc)


# ====================================================================== 8. iOS thermal state
def sec_thermal():
    rows, rows_csv, per = [], [], collections.defaultdict(list)
    excluded = []
    for a in sorted(C.discover_apps(), key=lambda a: (C.MODELS.index(a["model"]), a["rid"])):
        if a["platform"] != "ios":
            continue
        if a["resumes"] or a["n"] != 30:
            excluded.append(f"`{a['rid']}` ({'resumed' if a['resumes'] else ''}{', ' if a['resumes'] and a['n'] != 30 else ''}"
                            f"{str(a['n']) + ' items' if a['n'] != 30 else ''})")
            continue
        x = a["metrics"]
        long = [r for r in a["rows"] if (r.get("output_tokens") or 0) >= 32 and (r.get("decode_tps") or 0) > 0]
        f0, f1 = long[0], long[-1]
        drop = f1["decode_tps"] / f0["decode_tps"] - 1
        ids = set(a["items"])
        S = [s for s in a["samples"] if s.get("tag") in ids and s.get("thermal_state") is not None]
        st0 = S[0]["thermal_state"]
        t2 = next((s["t_ns"] for s in S if s["thermal_state"] >= 2), None)
        to2 = (t2 - S[0]["t_ns"]) / 1e9 if t2 is not None else None
        onb = x["on_battery_share"]
        spike = a["sha"].startswith("6f85a640a97c")  # bartowski spike Q4_K_M file (handoff F7), not the ladder file
        rows.append([C.MODEL_LABEL[a["model"]], C.variant_label(a["variant"]) + (" (bartowski spike file)" if spike else ""),
                     f"`{a['rid'][:15]}`",
                     f"{x['mode']}, on battery {100 * onb:.0f} %", f"{100 * x['th_ge2_items']:.1f}",
                     f"{100 * x['th_ge2']:.1f}", x["th_max_items"], st0, f"{to2:.0f}" if to2 is not None else "–",
                     f"{f0['decode_tps']:.1f} ({f0['item_id']}, {f0['output_tokens']} tok)",
                     f"{f1['decode_tps']:.1f} ({f1['item_id']}, {f1['output_tokens']} tok)", f"{100 * drop:+.0f}"])
        # full precision (not rounded): assemble.py re-rounds these shares for the text (no double rounding)
        # share of samples with iOS battery_state 2 ('charging'); the rest of a USB run is 3 ('full') (W1 fix R4-SF4)
        chg = sum(1 for s in a["samples"] if s.get("battery_state") == 2) / len(a["samples"])
        x["charging_share"] = chg
        rows_csv.append([a["rid"], a["model"], a["variant"], x["mode"], onb, chg, x["power"], x['th_ge2_items'],
                         x['th_ge2'], x['th_ge2_whole'], x["th_max_items"], st0,
                         f"{to2:.1f}" if to2 is not None else "", f0["item_id"], f0["decode_tps"], f0["prompt_tokens"],
                         f0["output_tokens"], f1["item_id"], f1["decode_tps"], f1["prompt_tokens"],
                         f1["output_tokens"], 100 * drop, "; ".join(a["source"])])
        R['therm'][a['rid']] = (a, x, f0, f1, drop, st0, to2)
        per[a["model"]].append((x["th_ge2_items"], drop, to2, a["variant"]))
    summ = []
    for m in C.MODELS:
        v = per[m]
        sh = [t[0] for t in v]
        dr = [t[1] for t in v]
        tt = [t[2] for t in v if t[2] is not None]
        summ.append([C.MODEL_LABEL[m], len(v), f"{100 * statistics.median(sh):.1f} [{100 * min(sh):.1f}–{100 * max(sh):.1f}]",
                     f"{100 * statistics.median(dr):+.0f} [{100 * min(dr):+.0f} to {100 * max(dr):+.0f}]",
                     f"{statistics.median(tt):.0f} [{min(tt):.0f}–{max(tt):.0f}]"])
        NUM[f"thermal {m}"] = summ[-1][1:]
    allsh = [t[0] for m in C.MODELS for t in per[m]]
    alldr = [t[1] for m in C.MODELS for t in per[m]]
    NUM["thermal all"] = (len(allsh), min(allsh), statistics.median(allsh), max(allsh), min(alldr), max(alldr))
    return dict(table=C.md_table(["model", "version", "run", "mode / power", "item samples at state ≥ 2 (%)",
                                  "from first baseline sample at state ≥ 2 (%)", "max state (items)",
                                  "state at first item sample", "s from first item sample to state 2",
                                  "decode tok/s, first item with ≥ 32 tokens", "decode tok/s, last item with ≥ 32 tokens",
                                  "change (%)"], rows),
                summ=C.md_table(["model", "runs", "item samples at state ≥ 2, median [range] (%)",
                                 "decode change first → last long item, median [range] (%)",
                                 "s to state 2, median [range]"], summ),
                csv=write_csv("extras_ios_thermal.csv", ["run", "model", "variant", "mode", "on_battery_share",
                                                         "charging_share", "power",
                                                         "share_ge2_items", "share_ge2_from_baseline",
                                                         "share_ge2_whole_file", "max_state_items",
                                                         "state_first_item_sample", "s_to_state2", "first_item",
                                                         "first_decode_tps", "first_prompt_tokens",
                                                         "first_output_tokens", "last_item", "last_decode_tps",
                                                         "last_prompt_tokens", "last_output_tokens", "decode_change_pct",
                                                         "source"], rows_csv),
                excluded=excluded, all=(allsh, alldr))


# ====================================================================== 9. imatrix effect, all models
def sec_imatrix():
    strata = ["overall", "cap:knowledge", "cap:commonsense", "cap:maths", "cap:multilingual", "bench:gsm8k"]
    rows, rows_csv, figd = [], [], {}
    calib = {}
    for m in C.MODELS:
        ql = C.quantize_logs()[f"{C.MODEL_FILE[m]}-Q4_K_M-imml.gguf"]
        txt = open(os.path.join(C.ROOT, ql["log"]), encoding="utf-8", errors="replace").read()
        import re
        mm = re.search(r"imatrix datasets=\[([^\]]*)\]", txt)
        calib[m] = (mm.group(1) if mm else "?", ql["log"])
        S, I = C.get_run(m, "Q4_K_M"), C.get_run(m, "Q4_K_M-imml")
        for rule in ("lenient", "capped_wrong"):
            recs = []
            for s in strata:
                x = C.compare(S, I, rule, stratum=s)
                x["s"] = s
                recs.append(x)
            fam = [x for x in recs if x["s"] in C.HOLM_STRATA]
            for x, q in zip(fam, C.holm([x["p"] for x in fam])):
                x["p_holm"] = q
            for x in recs:
                if rule == "lenient" or x["s"] in ("cap:maths", "bench:gsm8k"):
                    rows.append([C.MODEL_LABEL[m], "lenient" if rule == "lenient" else "capped=wrong",
                                 C.STRATUM_LABEL[x["s"]], x["n"], p1(x["acc_anchor"]), p1(x["acc_variant"]), bc(x),
                                 C.fmt_p(x["p"]), C.fmt_p(x["p_holm"]) if "p_holm" in x else "–", dcell(x),
                                 dcell(x, "delta_ci_boot")])
                rows_csv.append([m, rule, x["s"], x["n"], f"{100 * x['acc_anchor']:.2f}", f"{100 * x['acc_variant']:.2f}",
                                 x["b"], x["c"], f"{x['p']:.4g}", f"{x['p_holm']:.4g}" if "p_holm" in x else "",
                                 f"{100 * x['delta']:.2f}", f"{100 * x['delta_ci_newcombe'][0]:.2f}",
                                 f"{100 * x['delta_ci_newcombe'][1]:.2f}", f"{100 * x['delta_ci_boot'][0]:.2f}",
                                 f"{100 * x['delta_ci_boot'][1]:.2f}", "; ".join(S.files + I.files)])
                R['im'][(m, rule, x['s'])] = x
                if rule == "lenient":
                    figd[(m, x["s"])] = x
                NUM[f"imatrix {m} {rule} {x['s']}"] = (f"{p1(x['acc_anchor'])}->{p1(x['acc_variant'])} {bc(x)} "
                                                       f"p={C.fmt_p(x['p'])} holm={C.fmt_p(x.get('p_holm'))} {dcell(x)}")
    out = dict(table=C.md_table(["model", "rule", "items", "n", "stock Q4_K_M %", "Q4_K_M-imml %",
                                 "b/c (stock-only / imml-only right)", "p", "Holm p (4 capabilities)",
                                 "Δ points [Newcombe 95 % CI]", "Δ [bootstrap 95 % CI]"], rows),
               csv=write_csv("extras_imatrix_effect.csv", *C.with_ci_test_flag(
                                 ["model", "rule", "stratum", "n", "acc_stock", "acc_imml",
                                  "b_stock_only", "c_imml_only", "p", "p_holm_4cap",
                                  "delta_pts", "newcombe_lo", "newcombe_hi", "boot_lo",
                                  "boot_hi", "source"], rows_csv, "p")),
               calib=calib)
    # cap caveat: Qwen 2B GSM8K, imatrix files vs F16
    F = C.get_run(QW2, "F16")
    rows = []
    for v in ("F16", "Q4_K_M", "Q4_K_M-imml", "Q4_K_M-imen"):
        r = C.get_run(QW2, v)
        cr = C.cap_rate(r, None, "bench:gsm8k")
        len_ = C.accuracy(r, "lenient", None, "bench:gsm8k")
        cw = C.accuracy(r, "capped_wrong", None, "bench:gsm8k")
        cells = []
        if v != "F16":
            for rule in ("lenient", "capped_wrong"):
                x = C.compare(F, r, rule, stratum="bench:gsm8k", boot=0)
                R['gsm_cmp'][(v, rule)] = x
                cells.append(f"{bc(x)}, p = {C.fmt_p(x['p'])}")
            ids = [i for i in C.common_ids(F, r, stratum="bench:gsm8k")
                   if not C.is_capped(F.rows[i]) and not C.is_capped(r.rows[i])]
            x = C.compare(F, r, "lenient", subset=set(ids), boot=0)
            R['gsm_cmp'][(v, "bf")] = x
            cells.append(f"n = {x['n']}: {bc(x)}, p = {C.fmt_p(x['p'])}")
        else:
            cells = ["–", "–", "–"]
        rows.append([C.variant_label(v), f"{cr['k']}/{cr['n']} ({p1(cr['rate'])})", p1(len_["acc"]), p1(cw["acc"]),
                     *cells])
        R['gsm'][v] = (cr, len_, cw)
        NUM[f"gsm8k cap caveat {v}"] = rows[-1][1:]
    out["gsm_table"] = C.md_table(["version (Qwen3.5 2B)", "GSM8K capped (%)", "GSM8K lenient %",
                                   "GSM8K capped=wrong %", "vs F16, lenient b/c (F16-only / version-only)",
                                   "vs F16, capped=wrong b/c", "vs F16, both-finished b/c"], rows)
    # cap rate stock vs imml per model (maths)
    rows = []
    for m in C.MODELS:
        a, b = C.cap_rate(C.get_run(m, "Q4_K_M"), None, "cap:maths"), C.cap_rate(C.get_run(m, "Q4_K_M-imml"), None, "cap:maths")
        rows.append([C.MODEL_LABEL[m], f"{a['k']}/{a['n']} ({p1(a['rate'])})", f"{b['k']}/{b['n']} ({p1(b['rate'])})",
                     f"`{calib[m][0].strip(chr(39))}`", f"`{calib[m][1]}`"])
    out["capcal_table"] = C.md_table(["model", "stock Q4_K_M maths capped", "Q4_K_M-imml maths capped",
                                      "imatrix calibration text (llama-quantize log)", "log"], rows)
    # figure: forest plot
    plt = C.apply_style()
    fig, ax = plt.subplots(figsize=(9.4, 5.0))
    caps = ["overall", "cap:knowledge", "cap:commonsense", "cap:maths", "cap:multilingual"]
    for i, s in enumerate(caps):
        for j, m in enumerate(C.MODELS):
            x = figd[(m, s)]
            y = i + (j - 2) * 0.15
            lo, hi = x["delta_ci_newcombe"]
            ax.plot([100 * lo, 100 * hi], [y, y], color=C.MODEL_COLOR[m], lw=1.6)
            sig = x.get("p_holm", x["p"]) < 0.05
            ax.plot(100 * x["delta"], y, marker="o", color=C.MODEL_COLOR[m], ms=7,
                    mfc=C.MODEL_COLOR[m] if sig else "white", ls="none")
    # open (not Holm-significant) markers whose unadjusted CI excludes 0 (named in the caption)
    out["open_ci"] = [(m, s) for s in caps[1:] for m in C.MODELS
                      if figd[(m, s)].get("p_holm", figd[(m, s)]["p"]) >= 0.05
                      and (figd[(m, s)]["delta_ci_newcombe"][0] > 0 or figd[(m, s)]["delta_ci_newcombe"][1] < 0)]
    out["open_ci_overall"] = [m for m in C.MODELS if figd[(m, "overall")]["p"] >= 0.05
                              and (figd[(m, "overall")]["delta_ci_newcombe"][0] > 0
                                   or figd[(m, "overall")]["delta_ci_newcombe"][1] < 0)]
    ax.axvline(0, color=C.NEUTRAL["muted"], lw=0.9)
    ax.set_yticks(range(len(caps)))
    ax.set_yticklabels([C.STRATUM_LABEL[s] for s in caps])
    ax.invert_yaxis()
    ax.set_xlabel("Δ accuracy, Q4_K_M-imml − stock Q4_K_M (percentage points), 95 % Newcombe CI")
    ax.set_title("Imatrix effect at Q4_K_M, all five models (lenient scoring; filled = Holm p < 0.05, "
                 "overall row: uncorrected p < 0.05)", fontsize=9)
    from matplotlib.lines import Line2D
    hh = [Line2D([], [], color=C.MODEL_COLOR[m], marker="o", mfc=C.MODEL_COLOR[m], lw=1.6, ms=7,
                 label=f"{C.MODEL_LABEL[m]} ({j + 1}. from top)") for j, m in enumerate(C.MODELS)]
    hh += [Line2D([], [], color=C.NEUTRAL["ink"], marker="o", ls="none", ms=7, label="filled = significant"),
           Line2D([], [], color=C.NEUTRAL["ink"], marker="o", mfc="white", ls="none", ms=7,
                  label="open = not significant")]
    ax.legend(handles=hh, fontsize=7, loc="center left", bbox_to_anchor=(1.01, 0.5),
              title="model (colour; fixed order\nwithin each row)", title_fontsize=7)
    ax.grid(axis="y", visible=False)
    fig.tight_layout()
    H.save_fig_ex(fig, "fig_ex_imatrix_effect")
    plt.close(fig)
    return out


# ====================================================================== markdown
def main():
    n_rows, n_bad, mc_capped = integrity()
    cap = sec_cap()
    kn = sec_imkn()
    cl = sec_callang()
    sp = sec_speed()
    sz = sec_size()
    mem = sec_mem()
    en = sec_energy()
    th = sec_thermal()
    im = sec_imatrix()
    write_md(cap, kn, cl, sp, sz, mem, en, th, im, n_rows, n_bad, mc_capped)
    for k, v in NUM.items():
        print(f"{k}: {v}")


# ====================================================================== markdown writer
def _rng(vals, d=1, sign=False):
    f = (lambda v: f"{v:+.{d}f}") if sign else (lambda v: f"{v:.{d}f}")
    return f"{f(min(vals))} to {f(max(vals))}" if sign else f"{f(min(vals))}–{f(max(vals))}"


def write_md(cap, kn, cl, sp, sz, mem, en, th, im, n_rows, n_bad, mc_capped):
    L, fp = C.MODEL_LABEL, C.fmt_p
    acc_src = "`results/quant/acc/mac-<model>-<version>{.jsonl, -mc.jsonl, -math30.jsonl}`"
    o = []
    w = o.append

    # ------------------------------------------------------------------ derived numbers for the findings
    capown = R["capown"]
    lo_k = min(capown, key=lambda k: capown[k]["rate"])
    hi_k = max(capown, key=lambda k: capown[k]["rate"])
    n_changes = len(R["changes"])
    # the same check on the common 810-item set (16-test Holm family per model and rule, as in rq2.py)
    ch810 = []
    for m in C.MODELS:
        l8 = {rule: {(t["variant"], t["stratum"]): t for t in C.ladder_tests(m, rule, subset="COMMON810", boot=0)}
              for rule in C.RULES}
        for key in l8["lenient"]:
            if key[1] in C.HOLM_STRATA and len({l8[r][key]["p_holm"] < 0.05 for r in C.RULES}) > 1:
                ch810.append((m, key, {r: l8[r][key] for r in C.RULES}))
    ch810_txt = "; ".join(f"{L[m]} {C.variant_label(v)} {C.STRATUM_LABEL[st]}: Holm p "
                          + " / ".join(fp(ts[r]['p_holm']) for r in C.RULES) for m, (v, st), ts in ch810)
    tw = {r: R["twins"][("Q2_K", "cap:maths", r)] for r in C.RULES}
    sig_im = {rule: [(m, s) for m in C.MODELS for s in C.HOLM_STRATA if R["im"][(m, rule, s)]["p_holm"] < 0.05]
              for rule in ("lenient", "capped_wrong")}
    ov = {m: R["im"][(m, "lenient", "overall")] for m in C.MODELS}
    qm = R["im"][(QW2, "lenient", "cap:maths")]
    knst = R["imkn"][("Q4_K_M", "cap:maths", "lenient")]
    knml = R["imkn"][("Q4_K_M-imml", "cap:maths", "lenient")]
    knf = R["imkn"][("F16", "cap:maths", "lenient")]
    q4o, q4mde = R["cl"][("Q4_K_M", "lenient", "overall")]
    q4n, q4nmde = R["cl"][("Q4_K_M", "lenient", "MGSM non-English (5 langs)")]
    q2n, q2nmde = R["cl"][("Q2_K", "lenient", "MGSM non-English (5 langs)")]
    # per-language MDE ranges quote only cells where the formula is valid (MDE ≤ psi); † cells are listed apart
    # (W1 fix R3-MF1 / C3-S1)
    lang_mde = [R["cl"][(b, "lenient", f"MGSM {l}")][1] * 100 for b in ("Q4_K_M", "Q2_K") for l in C.LANGS
                if not R["cl"][(b, "lenient", f"MGSM {l}")][0]["mde_exceeds_psi"]]
    lang_mde4 = [R["cl"][("Q4_K_M", "lenient", f"MGSM {l}")][1] * 100 for l in C.LANGS
                 if not R["cl"][("Q4_K_M", "lenient", f"MGSM {l}")][0]["mde_exceeds_psi"]]
    lang_dag = {b: [l for l in C.LANGS if R["cl"][(b, "lenient", f"MGSM {l}")][0]["mde_exceeds_psi"]]
                for b in ("Q4_K_M", "Q2_K")}
    n_dag = sum(len(v) for v in lang_dag.values())
    dag_txt = (f"for {n_dag} language cells (" + "; ".join(f"{b} {', '.join(v)}" for b, v in lang_dag.items() if v)
               + ") the discordance is too low for any shift to reach 80 % power (Table X3a †)")
    # scope of the 'no detectable effect' claim (W1 fix R3-MF1, overclaim): check it from the numbers
    _ne = ["MGSM non-English (5 langs)"] + [f"MGSM {l}" for l in C.LANGS if l != "en"]
    assert all(R["cl"][(b, r, k)][0]["p"] >= 0.05 for b in ("Q4_K_M", "Q2_K") for r in C.RULES for k in _ne)
    assert all(R["cl"][("Q4_K_M", r, "overall")][0]["p"] >= 0.05 for r in C.RULES)
    assert all(R["cl"][("Q2_K", r, "overall")][0]["p"] >= 0.05 for r in ("lenient", "strict"))
    cl_cw = R["cl"][("Q2_K", "capped_wrong", "overall")][0]
    cl_cwg = R["cl"][("Q2_K", "capped_wrong", "GSM8K")][0]
    assert cl_cw["p"] < 0.05 and cl_cw["delta"] > 0
    cl_capg = {v: C.cap_rate(C.get_run(QW2, f"Q2_K-{v}"), None, "bench:gsm8k") for v in ("imml", "imen")}
    # English GSM8K at Q2_K under strict / lenient (W1 fix R4-MF1 / R4-N1): GSM8K is not a Holm stratum -> uncorrected
    cl_sg = R["cl"][("Q2_K", "strict", "GSM8K")][0]
    cl_lg = R["cl"][("Q2_K", "lenient", "GSM8K")][0]
    cl_so = R["cl"][("Q2_K", "strict", "overall")][0]
    assert cl_sg["p"] < 0.05 and cl_sg["delta"] > 0 and cl_lg["p"] >= 0.05 and cl_cwg["p"] < 0.05 and cl_cwg["delta"] > 0
    # net discordant items (imen-only − imml-only) under capped = wrong: overall vs GSM8K share
    cl_net = cl_cw["c"] - cl_cw["b"]
    cl_netg = cl_cwg["c"] - cl_cwg["b"]
    assert 0.5 < cl_netg / cl_net < 0.9, (cl_netg, cl_net)  # 'mostly', not 'almost all'
    # W2 fix R5-N1 / R5-SF1 / R5-SF2: the strict GSM8K result is one uncorrected test outside the Holm family; the
    # Holm-tested maths capability that contains GSM8K is not significant under strict scoring
    cl_sm = R["cl"][("Q2_K", "strict", "maths")][0]
    assert cl_sm["p_holm"] >= 0.05
    cl_strict_q = (f"under strict scoring the English GSM8K advantage rests on one uncorrected test ({bc(cl_sg)}, "
                   f"p = {fp(cl_sg['p'])}) outside the Holm family, and the Holm-tested maths capability that "
                   f"contains GSM8K shows no detectable difference ({bc(cl_sm)}, Holm p = {fp(cl_sm['p_holm'])})")
    cl_gsm = (f"Under capped = wrong, English GSM8K alone also favours the English imatrix ({bc(cl_cwg)}, "
              f"p = {fp(cl_cwg['p'])}). Under strict scoring, English GSM8K favours it only in one uncorrected test "
              f"({dcell(cl_sg)}, {bc(cl_sg)}, p = {fp(cl_sg['p'])}), which is outside the Holm family; the Holm-tested "
              f"maths capability that contains GSM8K shows no detectable difference ({bc(cl_sm)}, Holm p = "
              f"{fp(cl_sm['p_holm'])}), nor does strict overall ({bc(cl_so)}, p = {fp(cl_so['p'])}) or lenient GSM8K "
              f"({bc(cl_lg)}, p = {fp(cl_lg['p'])})")
    _ne_bord = [(b, r, k) for b in ("Q4_K_M", "Q2_K") for r in C.RULES for k in _ne
                if (R["cl"][(b, r, k)][0]["delta_ci_newcombe"][0] > 0 or R["cl"][(b, r, k)][0]["delta_ci_newcombe"][1] < 0)]
    bord_txt = "; ".join(
        f"{b} {k.replace('MGSM ', 'MGSM ')} {r.replace('capped_wrong', 'capped = wrong')} "
        f"{bc(R['cl'][(b, r, k)][0])}, p = {fp(R['cl'][(b, r, k)][0]['p'])}, Δ {dcell(R['cl'][(b, r, k)][0])}"
        for b, r, k in _ne_bord)
    cl_scope = (f"Calibration language shows no detectable effect on non-English accuracy, and none overall at Q4_K_M "
                f"(all three scoring rules) or at Q2_K under lenient and strict scoring. At Q2_K under capped = wrong "
                f"the English imatrix is better overall ({dcell(cl_cw)}, {bc(cl_cw)}, p = {fp(cl_cw['p'])}). The "
                f"difference is mostly in English GSM8K ({cl_netg} of the {cl_net} net discordant items; GSM8K "
                f"{bc(cl_cwg)}), where Q2_K-imml hits the cap on "
                f"{cl_capg['imml']['k']}/{cl_capg['imml']['n']} items against {cl_capg['imen']['k']}/"
                f"{cl_capg['imen']['n']} for Q2_K-imen; this is consistent with a runaway-length effect (not tested). "
                f"{cl_gsm}")
    cl_lead = (f"no detectable effect of calibration language on non-English accuracy, and none overall at Q4_K_M "
               f"(all three rules) or at Q2_K under lenient and strict scoring; at Q2_K under capped = wrong the "
               f"English imatrix is better overall ({bc(cl_cw)}, p = {fp(cl_cw['p'])}) and on English GSM8K "
               f"({bc(cl_cwg)}, p = {fp(cl_cwg['p'])}); {cl_strict_q}")
    R["cl_text"] = dict(scope=cl_scope, dag=dag_txt, bord=bord_txt, lead=cl_lead, net=cl_net, netg=cl_netg)
    # iOS decode-drop confounds for finding 6 (W1 fix R3-SF2)
    _thT = list(R["therm"].values())
    _th_longer = sum(1 for t in _thT if t[3]["prompt_tokens"] > t[2]["prompt_tokens"])
    _th_usb = [t for t in _thT if t[1]["mode"] == "test" and float(t[1]["on_battery_share"] or 0) == 0]
    _th_chg = len(_th_usb)
    _th_part = [t for t in _th_usb if t[1]["charging_share"] < 1]
    R["th_usb_txt"] = (f"{_th_chg} runs were in test mode and on USB power throughout ({_th_chg - len(_th_part)} "
                       "charging in every sample" + "".join(f", 1 {t[1]['power'].replace(', ', ' / ')} (`{t[0]['rid'][:15]}`)"
                                                           for t in _th_part) + ")")
    # stock -> imml maths gain under capped = wrong on the 210-item common-set subset (W1 fix R3-S3): same 4-capability
    # Holm family as rq3.stock_vs_imatrix (COMMON810)
    _st, _im = C.get_run(QW2, "Q4_K_M"), C.get_run(QW2, "Q4_K_M-imml")
    _cw810 = [C.compare(_st, _im, "capped_wrong", "COMMON810", s_, boot=0) for s_ in C.HOLM_STRATA]
    for _x, _q in zip(_cw810, C.holm([_x["p"] for _x in _cw810])):
        _x["p_holm"] = _q
    cw210 = _cw810[list(C.HOLM_STRATA).index("cap:maths")]
    qm_cw = R["im"][(QW2, "capped_wrong", "cap:maths")]
    cw_item_note = (f"all {qm_cw['n']} maths items, {bc(qm_cw)}, Holm p = {fp(qm_cw['p_holm'])}; on the "
                    f"{cw210['n']}-item common-set subset {bc(cw210)}, Holm p = {fp(cw210['p_holm'])}, "
                    "Δ " + C.fmt_delta(cw210["delta"]) + " points; RQ3 stock-vs-imatrix caveat")
    R["cl_text"]["cw_item_note"] = cw_item_note
    # KLD differences in units of the combined standard error (kld_err of imml and imen treated as independent)
    import csv as _csv
    with open(os.path.join(C.OUT_DIR, "extras_kld_by_text.csv"), encoding="utf-8") as _f:
        _kr = {(r["bits"], r["text"]): r for r in _csv.DictReader(_f)}
    kse = {}
    for _l in ("ja", "bn", "en"):
        _r = _kr[("Q2_K", _l)]
        kse[_l] = abs(float(_r["kld_imml"]) - float(_r["kld_imen"])) / (
            float(_r["kld_imml_err"]) ** 2 + float(_r["kld_imen_err"]) ** 2) ** 0.5
    NUM["kld_q2_se_units"] = kse
    kq2 = R["kld"]["Q2_K"][2]
    sp3 = [R["speed"][(m, "Q3_K_M-imml")][1] for m in C.MODELS]
    sp2 = [R["speed"][(m, "Q2_K-imml")][1] for m in C.MODELS]
    tg32 = [R["speed"][(m, v)][2] for m in C.MODELS for v in ("Q3_K_M-imml", "Q2_K-imml")]
    tg2 = [R["speed"][(m, "Q2_K-imml")][2] for m in C.MODELS]
    assert min(tg2) > 1, tg2
    rb = sp["repack"]["branches"]
    shr = sz["shrink"]
    oth = [shr[m] for m in C.MODELS if m != "gemma-4-e2b-it"]
    ple = R["ple"]
    memr = mem["res"]
    lm = [memr[(f, "--load-mode none")] for f in ("Qwen3.5-2B-Q4_K_M-imml.gguf", "Qwen3.5-4B-Q4_K_M.gguf",
                                                   "gemma-4-E2B-it-Q4_K_M.gguf")]
    both = memr[("gemma-4-E2B-it-Q4_K_M.gguf", "--load-mode none --lazy-mode on")]
    lm_anon_ng = [mem["anon"][(f, "--load-mode none")] for f in ("Qwen3.5-2B-Q4_K_M-imml.gguf",
                                                                  "Qwen3.5-4B-Q4_K_M.gguf")]
    lm_anon_g = mem["anon"][("gemma-4-E2B-it-Q4_K_M.gguf", "--load-mode none")]
    both_anon = mem["anon"][("gemma-4-E2B-it-Q4_K_M.gguf", "--load-mode none --lazy-mode on")]
    lazy_anon = mem["anon"][("gemma-4-E2B-it-Q4_K_M.gguf", "--lazy-mode on")]
    lazy_file = mem["file"][("gemma-4-E2B-it-Q4_K_M.gguf", "--lazy-mode on")]
    assert all(x > 0 for x in lm_anon_ng + [lm_anon_g, both_anon]), "anonymous memory no longer rises"
    inc = en["inc"]
    exc6 = [v for v in R["energy"].values() if not v[6]]
    allsh, alldr = th["all"]
    assert len(_thT) == len(allsh)  # the same non-resumed runs
    mixq3 = [R["mix"][(m, "Q3_K_M-imml")][1] for m in C.MODELS]
    mixq2 = [R["mix"][(m, "Q2_K-imml")][1] for m in C.MODELS]

    w("# Extras: supporting analyses (W1)\n")
    w("Generated by `scripts/analysis/final/extras.py` (helpers: `scripts/analysis/final/extras_helpers.py`, "
      "`scripts/analysis/final/common.py`). Do not edit by hand; re-run the script. Paths are relative to "
      "`fyp-bench/`. Accuracy is in %, with a Wilson 95 % interval in brackets. Paired tests are the exact two-sided "
      "McNemar test on the items both runs completed; b/c are the two discordant counts, named in each table header. "
      "Δ is in percentage points with a Newcombe 95 % CI (and, where stated, a paired bootstrap CI over items, "
      f"B = {C.BOOT:,}, seed {C.SEED}). \"No detectable difference\" means p ≥ 0.05 under the stated correction "
      "(Holm-adjusted p wherever a Holm family is named; uncorrected otherwise); it does not mean no effect. "
      f"Integrity check: re-scoring all {n_rows:,} Mac result rows with the frozen `bench/score.py` reproduces the "
      f"stored `correct` field and parsed answer on every row ({n_bad} mismatches).\n")

    # ------------------------------------------------------------------ findings
    w("## Findings\n")
    assert sig_im["lenient"] == [(QW2, "cap:maths")] == sig_im["capped_wrong"], sig_im
    w(f"1. **The 512-token cap shapes maths accuracy, but the scoring rule changes {n_changes} of 80 ladder test verdicts on the own item sets ({len(ch810)} of 80 on the common 810-item set).** Across the 25 core "
      f"ladder runs, {p1(capown[lo_k]['rate'])} % ({L[lo_k[0]]} {C.variant_label(lo_k[1])}, {capown[lo_k]['k']}/{capown[lo_k]['n']}) "
      f"to {p1(capown[hi_k]['rate'])} % ({L[hi_k[0]]} {C.variant_label(hi_k[1])}, {capown[hi_k]['k']}/{capown[hi_k]['n']}) "
      "of maths answers hit the cap. No multiple-choice answer did "
      f"({mc_capped} capped MC rows). Under the three scoring rules, {n_changes} of the 80 Holm-corrected "
      f"version-vs-anchor tests on the own item sets {'changes' if n_changes == 1 else 'change'} significance ("
      + "; ".join(f"{L[k[0]]} {C.variant_label(k[1])} {C.STRATUM_LABEL[k[2]]}: Holm p "
                  + " / ".join(fp(ts[r]['p_holm']) for r in C.RULES) for k, ts in R['changes'].items())
      + f" for lenient / strict / capped = wrong); on the common 810-item set {len(ch810)} of 80 change ({ch810_txt}). "
      "All are borderline cases near p = 0.05. The rule does reverse one side comparison: Qwen3.5 2B Q2_K-imml "
      f"vs Q2_K-imen on maths gives {bc(tw['lenient'])} (p = {fp(tw['lenient']['p'])}) lenient, "
      f"{bc(tw['strict'])} (p = {fp(tw['strict']['p'])}) strict and {bc(tw['capped_wrong'])} "
      f"(p = {fp(tw['capped_wrong']['p'])}) under capped = wrong. Sources: {acc_src}; Tables X1a–X1e.")
    w("2. **The stock → imatrix gain at Q4_K_M is Holm-significant only for Qwen3.5 2B maths; for that model and "
      f"capability, a calibration text with no maths gives a gain of similar size (point estimates: imkn vs stock "
      f"{dcell(knst)} vs imml vs stock {dcell(qm)} points; imkn − imml {dcell(knml)}, {bc(knml)}, p = {fp(knml['p'])}: "
      "no detectable difference).** `calib_ml.txt` is itself in-domain for maths (GSM8K-train solutions). "
      "Qwen3.5 2B only, Q4_K_M only, maths only; the maths-free text (`calib_know.txt`, ARC-train + "
      "HellaSwag-train) is itself in-domain for commonsense, which imkn was not tested on. With "
      "Holm over the four capabilities of each model, the only significant stock → imatrix change is "
      + ", ".join(f"{L[m]} {C.STRATUM_LABEL[s]}" for m, s in sig_im["lenient"])
      + f" ({p1(qm['acc_anchor'])} → {p1(qm['acc_variant'])}, Δ {dcell(qm)}, {bc(qm)}, Holm p = {fp(qm['p_holm'])}); "
      f"the same holds under capped = wrong ({cw_item_note}). Overall Δ: "
      + ", ".join(f"{L[m]} {C.fmt_delta(ov[m]['delta'])} (p = {fp(ov[m]['p'])})" for m in C.MODELS)
      + f". An imatrix built from ARC and HellaSwag text only (Q4_K_M-imkn) reaches {p1(knst['acc_variant'])} % "
      f"on maths vs {p1(knst['acc_anchor'])} % for stock ({bc(knst)}, p = {fp(knst['p'])}), with no detectable "
      f"difference from the maths + multilingual imatrix ({bc(knml)}, p = {fp(knml['p'])}) or F16 ({bc(knf)}, "
      f"p = {fp(knf['p'])}). Sources: `results/quant/acc/mac-*-Q4_K_M{{,-imml}}*.jsonl`, "
      "`results/quant/acc/mac-qwen3.5-2b-Q4_K_M-imkn.jsonl`; Tables X2a–X2b, X9a.")
    w(f"3. **{cl_scope}.** Qwen3.5 2B Q4_K_M-imml "
      f"(maths + 5 languages) vs Q4_K_M-imen (English): overall {bc(q4o)}, p = {fp(q4o['p'])}; non-English MGSM "
      f"{bc(q4n)}, p = {fp(q4n['p'])}, Δ {dcell(q4n)}. At Q2_K (lenient), non-English MGSM {bc(q2n)}, "
      f"p = {fp(q2n['p'])}. The minimum detectable difference at 80 % power (lenient rows) is about {100 * q4nmde:.0f} points for "
      f"pooled non-English MGSM and about {min(lang_mde4):.0f}–{max(lang_mde4):.0f} points per language at Q4_K_M (n = 50; "
      f"{min(lang_mde):.0f}–{max(lang_mde):.0f} across Q4_K_M and Q2_K); {dag_txt}. "
      + (f"Borderline (CI excludes 0, p ≥ 0.05): {bord_txt}. " if bord_txt else "")
      + f"KL divergence point estimates differ: at "
      f"Q2_K the multilingual imatrix's KLD is {kq2['ja']:+.0f} % (ja), {kq2['bn']:+.0f} % (bn) and {kq2['en']:+.0f} % "
      f"(en) relative to the English imatrix, i.e. {kse['ja']:.1f}, {kse['bn']:.1f} and {kse['en']:.1f} combined "
      "standard errors (untested; each language text is 8 machine-translated problems), so KLD and accuracy "
      "disagree only descriptively (low novelty). Sources: "
      "`results/quant/acc/mac-qwen3.5-2b-{Q4_K_M,Q2_K}-{imml,imen}{,-mc}.jsonl`, `results/quant/kld.csv`; "
      "Tables X3a–X3b.")
    w(f"4. **On the phone CPU, Q3_K_M and Q2_K roughly halve prompt speed in all five models.** pp128 relative to "
      f"Q4_K_M-imml in the same sweep: Q3_K_M-imml {min(sp3):.2f}–{max(sp3):.2f}×, Q2_K-imml "
      f"{min(sp2):.2f}–{max(sp2):.2f}×; generation (tg64) is {min(tg32):.2f}–{max(tg32):.2f}× (slightly faster). "
      f"At llama.cpp {sp['commit'][:7]}, `ggml_repack_get_optimal_repack_type()` "
      f"(`vendor/llama.cpp/ggml/src/ggml-cpu/repack.cpp` L{sp['repack']['func_line']}–{sp['repack']['end_line']}) "
      "has a NEON + dotprod repack path for "
      + ", ".join(t for t, v in rb.items() if v["dotprod"])
      + f", but Q2_K only for AVX-512 and RISC-V (L{rb['Q2_K']['line']}) and no Q3_K branch at all. Q3_K or Q2_K "
      f"tensors hold {min(mixq3):.0f}–{max(mixq3):.0f} % of block-weight bytes in the Q3_K_M-imml files and "
      f"{min(mixq2):.0f}–{max(mixq2):.0f} % in the Q2_K-imml files. Sources: "
      + ", ".join(f"`{H.SPEED_FILES[m]}`" for m in C.MODELS) + ", `results/quant/logs/*`; Tables X4a–X4d.")
    w(f"5. **Gemma's file barely shrinks, and two load settings lower peak resident memory (VmHWM).** Stock Q4_K_M → Q2_K-imml "
      f"changes tensor size by {shr['gemma-4-e2b-it']:+.1f} % for Gemma 4 E2B "
      f"({R['size'][('gemma-4-e2b-it', 'Q4_K_M')]['gib']:.2f} → {R['size'][('gemma-4-e2b-it', 'Q2_K-imml')]['gib']:.2f} GiB) "
      f"against {min(oth):+.1f} to {max(oth):+.1f} % for the other four. Its `per_layer_token_embd` table "
      f"({100 * sz['ple_share_params']:.1f} % of its {sz['n_par'] / 1e9:.2f} B parameters) stays {ple['Q2_K-imml'][0]} "
      f"({ple['Q2_K-imml'][1] / 2**30:.2f} GiB) in every k-quant file, so it is {100 * ple['Q2_K-imml'][1] / ple['Q2_K-imml'][2]:.0f} % "
      f"of the Q2_K-imml file. On the OUKITEL, `--load-mode none` changes peak resident memory (VmHWM) by "
      f"{max(lm):+.1f} to {min(lm):+.1f} %; only with `--lazy-mode on` as well does Gemma reach {both:+.1f} %. "
      "The saving is entirely in file-backed (mmapped, reclaimable) pages. Anonymous memory (RssAnon) rises with "
      f"`--load-mode none` ({min(lm_anon_ng):+.1f} to {max(lm_anon_ng):+.1f} % for Qwen3.5 2B and 4B; Gemma "
      f"{lm_anon_g:+.1f} %, or {both_anon:+.1f} % with `--lazy-mode on` as well); `--lazy-mode on` alone leaves "
      f"Gemma's RssAnon at {lazy_anon:+.1f} % and changes its RssFile by {lazy_file:+.1f} %. So whether these "
      "settings reduce memory pressure was not tested. These "
      "settings were not adopted (F5). Sources: GGUF headers in `models/`, `results/quant/logs/*`, "
      "`results/speed/mem-20261202.txt`; Tables X5a–X6.")
    w(f"6. **Energy and heat.** In the {len(inc)} unplugged Android runs whose battery gauge fell by ≥ 10 points, the "
      f"current integral reads {_rng([-100 * x[1] for x in inc])} % below the gauge-based charge (drop × "
      f"{C.BL.BATTERY_MAH:,} mAh; nominal {C.BL.BATTERY_MAH:,} mAh, not measured; the range scales with the true "
      "capacity, so it is a consistency check, not a correction; §5.7); "
      f"the {len(exc6)} runs with a {_rng([v[1] for v in exc6], 0)}-point drop are too coarse to use. On the iPhone, all {len(allsh)} non-resumed 30-item "
      f"runs reached thermal state 2 (\"serious\"); {100 * min(allsh):.1f}–{100 * max(allsh):.1f} % of item samples "
      f"(median {100 * statistics.median(allsh):.1f} %) were at state ≥ 2, and decode speed fell by "
      f"{-100 * max(alldr):.0f}–{-100 * min(alldr):.0f} % from the first to the last long answer "
      f"(the later item has the longer prompt in {_th_longer} of {len(_thT)} runs, and {R['th_usb_txt']}; only the OS "
      "thermal state was recorded, so throttling is not measured; see the X8 caveat). Sources: "
      "`results/app_inbox/*.samples.jsonl`, `results/app_inbox/*.meta.json`, `results/raw/2026*-ios-*.jsonl`; "
      "Tables X7–X8b.\n")
    # ------------------------------------------------------------------ X1
    holm16 = C.HOLM_FAMILY_TEXT
    w("## X1. Sensitivity to the 512-token cap\n")
    w("Maths answers (GSM8K, MGSM) were generated with `max_tokens` 512; multiple-choice answers with 8. *Capped* = "
      "`finish_reason == \"length\"`. Scoring rules:\n")
    for r in C.RULES:
        w(f"- {C.RULE_TEXT[r]}.")
    w(f"\nNo multiple-choice row in any run is capped ({mc_capped} rows), so the rules differ only on maths items.\n")
    w("**Table X1a.** Cap rate on the 210 maths items common to all models (MATH210: GSM8K 30 + MGSM 6 × 30). "
      "Language columns: % of 30 items (Qwen3.5 4B anchor: GSM8K 30, en 30, zh 30, ja 26, no th/bn/sw). Last column: "
      "all maths items of the run (450 for Llama 3.2 1B and Qwen3.5 2B; 210 otherwise; 116 for the Qwen3.5 4B anchor).\n")
    w(cap["cap_table"])
    w(f"\nSource: {acc_src} (maths rows: `.jsonl` for Llama and Qwen3.5 2B, `-math30.jsonl` for the others), field "
      f"`finish_reason`. Full table (also per stratum on each run's own items): {cap['cap_csv']}.\n")
    w("**Table X1b.** Maths accuracy under the three rules, on each run's own maths items. Last column: capped answers "
      "that the lenient rule scores right, and in brackets how many of them contain the 'Final answer' marker.\n")
    w(cap["acc_table"])
    w(f"\nSource: {acc_src}. MATH210 values: {cap['acc_csv']}.\n")
    w("**Table X1c.** Maths, each version vs its model's anchor. b = anchor-only right, c = version-only right. The "
      f"three rule columns give the Holm-adjusted p within the 16-test family of the model and rule ({holm16}). "
      "*Both-finished* = the maths items on which neither the anchor nor the version hit the cap, scored lenient "
      "(on these items lenient = strict = capped = wrong); its Holm family = the 4 both-finished tests of the model.\n")
    w(cap["mcn_table"])
    bfchg = []
    for m in C.MODELS:
        for v in C.CORE_STEPS:
            t = next(t for t in R["lt"][(m, "lenient")] if t["variant"] == v and t["stratum"] == "cap:maths")
            x = R["bf"][(m, v)]
            if (t["p_holm"] < 0.05) != (x["p_holm"] < 0.05):
                bfchg.append(f"{L[m]} {C.variant_label(v)} (all items: {bc(t)}, Holm p = {fp(t['p_holm'])}; "
                             f"both-finished: {bc(x)}, Holm p = {fp(x['p_holm'])})")
    fl = C.compare(C.get_run(QW2, "Q4_K_M-imml"), C.get_run(QW2, "Q4_K_M-imml-cpu"), stratum="cap:maths", boot=0)["flip"]
    w(f"\nSource: {acc_src}; {cap['mcn_csv']}. The Gemma 4 E2B and Qwen3.5 4B anchors ran on the Mac CPU and their "
      "versions on Metal, so their item-level flips include the CPU-vs-Metal floor (same Qwen3.5 2B Q4_K_M-imml file, "
      f"Metal vs Mac CPU: {fl['flips']}/{fl['n']} maths items flip, {100 * fl['rate']:.1f} %; "
      "`results/quant/acc/mac-qwen3.5-2b-Q4_K_M-imml{,-cpu}.jsonl`).\n")
    w("**Table X1d.** Version-vs-anchor tests (16 per model) whose Holm significance (α = 0.05) differs between the "
      "rules. * = Holm p < 0.05. Below it, the number of Holm-significant tests per model and rule.\n")
    w(cap["change_table"])
    w("")
    w(cap["nsig_table"])
    w(f"\nSource: {acc_src}; recomputed with `common.ladder_tests` for each rule.\n")
    w("**Table X1e.** Qwen3.5 2B, maths + multilingual imatrix (imml) vs English imatrix (imen) twins. b = imml-only "
      "right, c = imen-only right; uncorrected p.\n")
    w(cap["twin_table"])
    w(f"\nSource: `results/quant/acc/mac-qwen3.5-2b-{{Q4_K_M,Q2_K}}-{{imml,imen}}{{,-mc}}.jsonl`; {cap['twin_csv']}.\n")
    r2 = C.get_run(QW2, "Q2_K-imml")
    q2mk = sum(1 for i in r2.ids(None, "cap:maths") if C.is_capped(r2.rows[i]) and C.has_final_marker(r2.rows[i]["output_text"]))
    q2mkr = sum(1 for i in r2.ids(None, "cap:maths") if C.is_capped(r2.rows[i]) and r2.rows[i]["correct"]
                and C.has_final_marker(r2.rows[i]["output_text"]))
    NUM["Q2_K-imml capped with marker / right"] = (q2mk, q2mkr)
    w("**Which conclusions change.**\n")
    w(f"- Version vs anchor (Holm, 16 tests per model): {n_changes} of 80 tests {'changes' if n_changes == 1 else 'change'} significance between rules "
      f"on the own item sets (Table X1d); on the common 810-item set {len(ch810)} of 80 ({ch810_txt}). The count of significant tests per model is otherwise the same under all three rules.")
    w("- Restricting maths to both-finished pairs changes the Holm verdict for: " + ("; ".join(bfchg) if bfchg else "none")
      + ". The both-finished subsets are smaller (Table X1c), and they are selected by an outcome (cap status), "
        "so they are not a random sample of items.")
    w(f"- The calibration-language comparison at Q2_K reverses: lenient {bc(tw['lenient'])} (p = {fp(tw['lenient']['p'])}) "
      f"→ capped = wrong {bc(tw['capped_wrong'])} (p = {fp(tw['capped_wrong']['p'])}); on both-finished maths pairs "
      f"it is {bc(R['twins_bf'][('Q2_K', 'cap:maths')])} (p = {fp(R['twins_bf'][('Q2_K', 'cap:maths')]['p'])}, "
      f"n = {R['twins_bf'][('Q2_K', 'cap:maths')]['n']}). The reversal comes from Q2_K-imml's "
      f"capped maths answers ({R['capown'][(QW2, 'Q2_K-imml')]['k']} of {R['capown'][(QW2, 'Q2_K-imml')]['n']}, "
      f"{p1(R['capown'][(QW2, 'Q2_K-imml')]['rate'])} %); {q2mk} of them already contain the "
      "'Final answer' marker (they kept generating after answering; 14_MAX_TOKENS_DECISION §2 describes the repeats), "
      f"and {q2mkr} of those are scored right. At Q4_K_M no rule changes the verdict.\n")
    w("![Figure X1](../../figures/final/fig_ex_cap_sensitivity.png)\n")
    w("*Figure X1: Maths accuracy (%) of each core-ladder version under the three scoring rules (panels 1–5, one per "
      "model, model colour; circle/solid = lenient, square/dashed = strict, triangle/dotted = capped = wrong) and the "
      f"share of maths answers that hit the 512-token cap (panel 6). Items: within each model, every version is "
      f"scored on the MATH210 items its anchor completed, so a line joins one item set: n = 210 per run, but "
      f"n = {cap['n_math210']['qwen3.5-4b']} for every Qwen3.5 4B version (its anchor has GSM8K 30, MGSM en 30, zh "
      "30, ja 26 and no th, bn, sw). The Qwen3.5 4B values therefore differ from Table X1a/X1b, which use each run's "
      f"own items. Where only two lines are visible, strict and capped = wrong coincide (same count in "
      f"{R['fig_x1_same_strict_capped'][0]} of {R['fig_x1_same_strict_capped'][1]} plotted runs). Plotted values: "
      f"{cap['fig_csv']}. Source: {acc_src}; "
      "`results/figures/final/fig_ex_cap_sensitivity.{png,pdf}`.*\n")
    w("**Caveat.** The lenient rule gives partial credit to some cut-off answers (last number before the cut). What a "
      "larger cap would give is unknown: no run used another cap, and the projections in 14_MAX_TOKENS_DECISION §6 "
      "are not measurements. Cap status itself changes with quantization, so no scoring rule removes the confound; "
      "the three rules only bound it.\n")

    # ------------------------------------------------------------------ X2
    w("## X2. The maths-free imatrix control (Qwen3.5 2B)\n")
    w("Q4_K_M-imkn uses an importance matrix computed from `data/quant/calib_know.txt` (1,000 ARC-Challenge-train + "
      "500 HellaSwag-train texts, `scripts/quant/build_calib_know.py`; dataset name confirmed in "
      "`results/quant/logs/quantize-Q4_K_M-imkn.log`). It contains no maths text. Only its maths run exists (450 items; "
      "no MC run).\n")
    w("**Table X2a.** Maths accuracy (450 items) and mean KL divergence vs F16 over the 7 evaluation texts.\n")
    w(kn["acc_table"])
    w("\nKLD source: `results/quant/kld.csv` (mean of the 7 per-text `mean_kld` values; last row per tag and text).\n")
    w("**Table X2b.** Paired tests, imkn vs each other version. Holm family = the 4 maths tests of one rule.\n")
    w(kn["test_table"])
    w(f"\nSource: `results/quant/acc/mac-qwen3.5-2b-{{F16,Q4_K_M,Q4_K_M-imml,Q4_K_M-imen,Q4_K_M-imkn}}.jsonl`; "
      f"bootstrap CIs in {kn['test_csv']}.\n")
    w(f"**Table X2c. Partial, not a result.** Q2_K-imkn stopped after 54 of 450 maths items "
      f"({kn['partial_benches']}). The other versions are shown on the same 54 items; no test is reported.\n")
    w(kn["partial_table"])
    w(f"\nKLD of the complete Q2_K files (mean over 7 texts, `results/quant/kld.csv`): {kn['q2kld']}.\n")
    w("**Caveat.** One model, one bit-width, maths only. calib_know is in-domain for the commonsense benchmarks (ARC, "
      "HellaSwag train splits), but no MC run of imkn exists, so that cannot be checked here. The GSM8K-only "
      "difference to imen (Table X2b) is uncorrected and inside the cap-sensitive set (X1).\n")

    # ------------------------------------------------------------------ X3
    w("## X3. Calibration language: no detectable effect on non-English accuracy\n")
    w("Qwen3.5 2B, imatrix from maths + 5 non-English languages (`calib_ml.txt`, imml) vs English (`calib_en.txt`, "
      "imen), both with the same ARC/HellaSwag part (docs/QUANT_RECIPES.md). All 1,050 items. b = imml-only right, "
      "c = imen-only right, Δ = imen − imml. Holm family = the 4 capability tests of one bit-width and rule. MDE = "
      "approximate minimum detectable difference at 80 % power and α = 0.05, (1.96 + 0.84)·√(ψ / n), with ψ the observed "
      "discordant share (normal approximation to the exact test; at n ≥ 150 the exact power of the exact test at "
      f"this MDE is {min(cl['mde_exact_power']):.2f}–{max(cl['mde_exact_power']):.2f}, so it is slightly optimistic; see the MDE note under the RQ2 power table). "
      "† = the MDE exceeds ψ, which is impossible (|Δ| ≤ ψ): at that discordance no shift reaches 80 % power, so the "
      "formula breaks down; such cells are left out of every MDE range quoted in the text. Strict and capped = wrong rows are shown for overall, maths, "
      f"GSM8K and pooled non-English MGSM only (all strata in the CSV; its column `mde_exceeds_psi` = 1 marks every † row, including {cl['n_dagger_hidden']} "
      "strict / capped = wrong per-language rows not shown here).\n")
    w("**Table X3a.**\n")
    w(cl["table"])
    w(f"\nSource: `results/quant/acc/mac-qwen3.5-2b-{{Q4_K_M,Q2_K}}-{{imml,imen}}{{,-mc}}.jsonl`; {cl['csv']}.\n")
    w("**Table X3b.** KL divergence vs F16, imml relative to imen ((KLD_imml / KLD_imen − 1) × 100, %), per evaluation "
      "text. The language texts are 8 held-out GSM8K-train problems, parallel across languages, translated by Qwen3.5 "
      "2B F16; `knowledge` = 60 ARC + 60 MMLU validation items (docs/QUANT_RECIPES.md).\n")
    w(cl["kld_table"])
    w(f"\nSource: `results/quant/kld.csv` (columns `mean_kld`, `kld_err`); {cl['kld_csv']}.\n")
    q2cw = R["cl"][("Q2_K", "capped_wrong", "overall")][0]
    q2cwn = R["cl"][("Q2_K", "capped_wrong", "MGSM non-English (5 langs)")][0]
    # W2 fix R5-SF1 (overclaim) / R5-SF3: the KLD pattern is limited to Q2_K and stated only descriptively; English
    # MGSM (also English maths) is reported next to GSM8K instead of dismissing a language effect
    q2cwe = R["cl"][("Q2_K", "capped_wrong", "MGSM en")][0]
    q2le = R["cl"][("Q2_K", "lenient", "MGSM en")][0]
    import csv as _csv2
    with open(os.path.join(C.OUT_DIR, "extras_kld_by_text.csv"), encoding="utf-8") as _f:
        _kr2 = {(r["bits"], r["text"]): r for r in _csv2.DictReader(_f)}

    def _kz(b, t):
        r_ = _kr2[(b, t)]
        return (float(r_["kld_imml"]) - float(r_["kld_imen"])) / (float(r_["kld_imml_err"]) ** 2
                                                                  + float(r_["kld_imen_err"]) ** 2) ** 0.5
    _nen = ["zh", "ja", "th", "bn", "sw"]
    _q2p = {t: float(_kr2[("Q2_K", t)]["imml_vs_imen_pct"]) for t in _nen + ["en"]}
    _q4p = {t: float(_kr2[("Q4_K_M", t)]["imml_vs_imen_pct"]) for t in _nen + ["en"]}
    _q4z = max(abs(_kz("Q4_K_M", t)) for t in _nen + ["en"])
    assert all(_q2p[t] < 0 for t in _nen) and _q2p["en"] > 0  # Q2_K: lower on every non-English text, higher on en
    assert _q4z < 1.5 and _q4p["en"] < statistics.mean(_q4p[t] for t in _nen)  # Q4_K_M: within noise, en not spared
    kld_read = (f"Descriptively, at Q2_K the multilingual imatrix's KLD point estimates are lower than the English "
                f"imatrix's on all {len(_nen)} non-English texts ({max(_q2p[t] for t in _nen):+.1f} to "
                f"{min(_q2p[t] for t in _nen):+.1f} %) and higher on English ({_q2p['en']:+.1f} %); at Q4_K_M the "
                f"differences are within noise (every text within {_q4z:.1f} combined standard errors; English "
                f"{_q4p['en']:+.1f} %, non-English mean {statistics.mean(_q4p[t] for t in _nen):+.1f} %). So, at Q2_K "
                "only and only descriptively, KLD and accuracy disagree, as reported for calibration language "
                "elsewhere (11_FINDINGS_PRIOR_ART §2; replication, low novelty).")
    w(f"**Reading.** Phrase this as {R['cl_text']['lead']}. At Q4_K_M the 95 % CI of "
      f"the overall Δ is {C.fmt_delta(q4o['delta'], q4o['delta_ci_newcombe'])} points, so differences of up to about "
      f"{100 * max(abs(q4o['delta_ci_newcombe'][0]), abs(q4o['delta_ci_newcombe'][1])):.0f} points overall and of {min(lang_mde4):.0f}–{max(lang_mde4):.0f} points within one language (80 % power MDE at Q4_K_M, lenient, valid cells only; "
      f"{R['cl_text']['dag']}) cannot be ruled out. Under "
      f"capped = wrong, Q2_K-imen beats Q2_K-imml overall ({bc(q2cw)}, p = {fp(q2cw['p'])}), but the gap sits mostly in "
      f"English GSM8K ({R['cl_text']['netg']} of the {R['cl_text']['net']} net discordant items; Q2_K-imml hits the cap on {C.cap_rate(C.get_run(QW2, 'Q2_K-imml'), None, 'bench:gsm8k')['k']} of 150 GSM8K items, Q2_K-imen on "
      f"{C.cap_rate(C.get_run(QW2, 'Q2_K-imen'), None, 'bench:gsm8k')['k']}), not in the non-English MGSM items "
      f"({bc(q2cwn)}, p = {fp(q2cwn['p'])}); this is consistent with a runaway-length effect (not tested). The English "
      f"MGSM items, also English maths, show no detectable difference (Q2_K lenient {bc(q2le)}, p = {fp(q2le['p'])}; "
      f"capped = wrong {bc(q2cwe)}, p = {fp(q2cwe['p'])}; n = {q2cwe['n']}). {kld_read} The KLD differences are "
      "point estimates with standard errors from `kld.csv`; they are not tested.\n")
    w("**Caveat.** n = 50 per language; one model; the non-English calibration and evaluation texts were "
      "machine-translated by Qwen3.5 2B F16 itself (docs/QUANT_RECIPES.md). Per-text KLD standard errors are in the "
      "CSV (`kld_err`); at 4 bits many imml–imen differences are of the same size as these errors.\n")

    # ------------------------------------------------------------------ X4
    w("## X4. Q3_K_M and Q2_K roughly halve prompt speed on the phone CPU\n")
    w("OUKITEL C51 (Unisoc T606, Android 14), llama-bench `-p 128 -n 64 -t 8`, CPU backend, build 5e03bdd, USB power. "
      "Values are mean ± sd over llama-bench repetitions (script default 3; not logged per file). Rows are mapped to "
      "files by position in each header's model list, and the printed type was checked against the file name for every "
      "row. BPW from `common.bpw_for` (GGUF header, quantize log or llama-bench size). Ratios use the Q4_K_M-imml row "
      "of the same sweep.\n")
    w("**Table X4a.** All five models (one ladder sweep each).\n")
    w(sp["table"])
    w(f"\nCSV: {sp['csv']}. Q8_0 rows exist only for Llama 3.2 1B and Qwen3.5 2B. Phi-4-mini Q8_0 was run only with "
      f"`-lm none` (`results/speed/20261205-phi-q8.md`: pp128 {sp['phi_q8']['pp128']}, tg64 {sp['phi_q8']['tg64']} tok/s, unstable) and is not "
      "comparable. Gemma and Qwen3.5 4B Q8_0 were not benchmarked. ‡ The Llama 3.2 1B stock Q4_K_M row is probably the "
      "bartowski spike file (sha 6f85a640a97c), not the ladder file; unresolved (ledger d2).\n")
    import glob as _glob
    _si, _ar = set(), set()
    _metas = sorted(_glob.glob(os.path.join(C.RESULTS, "app_inbox", "*-android-*.meta.json")))
    for _p in _metas:
        with open(_p, encoding="utf-8") as _f:
            _ei = json.load(_f).get("engine_info", {})
        _si.add((_ei.get("system_info") or "").strip().rstrip("|").strip())
        _ar.update(t for t in (_ei.get("build_flags") or "").split() if t.startswith("GGML_CPU_ARM_ARCH="))
    assert len(_si) == 1 and len(_ar) == 1, (_si, _ar)
    cpuf = dict(system_info=_si.pop(), arch=_ar.pop(), n=len(_metas))
    NUM["android_cpu_features"] = cpuf
    w("**Table X4b.** Qwen3.5 2B in three sweeps, including the repacked 4-bit formats.\n")
    w(sp["qwen_table"])
    w("\n**Table X4c.** Repack branches in `ggml_repack_get_optimal_repack_type()` "
      f"(`vendor/llama.cpp/ggml/src/ggml-cpu/repack.cpp`, HEAD {sp['commit']}). The app's llama.cpp build on the "
      f"OUKITEL reports `{cpuf['system_info']}` and was built with `{cpuf['arch']}` (`engine_info` in all "
      f"{cpuf['n']} `results/app_inbox/*-android-*.meta.json` files), i.e. NEON and dotprod but no i8mm, so only a "
      "`ggml_cpu_has_neon() && ggml_cpu_has_dotprod()` branch applies (the T606's Cortex-A75/A55 cores are ARMv8.2, "
      "11_FINDINGS_PRIOR_ART §3). The llama-bench binary is a separate build whose flags are not recorded in "
      "`results/speed/`; it reports the same commit (`build: 5e03bdd`).\n")
    w(C.md_table(["type", "branch line", "NEON + dotprod path", "conditions in the branch"],
                 [[t, v["line"], "yes" if v["dotprod"] else "**no**", "; ".join(f"`{c}`" for c in v["conds"])]
                  for t, v in rb.items()] + [["Q3_K", "–", "**no** (no branch)", "–"]]))
    w("\n**Table X4d.** Types of the block weights (2-D tensors named `blk.*`), share of their output MiB, from the "
      "per-tensor lines of each llama-quantize log. " + " ".join(f"Check: {x}." for x in sp["xchk"]) + "\n")
    w(sp["mix_table"])
    w(f"\nCSV: {sp['mix_csv']}.\n")
    w("**Reading.** Q3_K and Q2_K tensors take the generic `vec_dot` path on this CPU, while Q4_K, Q5_K, Q6_K and Q8_0 "
      "are repacked for dotprod (docs/QUANT_RECIPES.md 'ARM fast paths'; 11_FINDINGS_PRIOR_ART §3). This is consistent with "
      "the direction of the prompt-speed loss. It is a code reading, not a profile. tg64 rises slightly at Q2_K-imml "
      f"(×{min(tg2):.2f}–×{max(tg2):.2f}), which is consistent with memory-bound generation (not profiled).\n")
    w("![Figure X2](../../figures/final/fig_ex_prompt_speed_bits.png)\n")
    w("*Figure X2: Prompt-processing (pp128, left) and generation (tg64, right) speed of each version divided by the "
      "Q4_K_M-imml speed of the same model and sweep, against measured bits per weight. Lines join Q8_0 (where "
      "measured), Q4_K_M-imml, Q3_K_M-imml and Q2_K-imml; open triangles = stock Q4_K_M, which has the same BPW as "
      "Q4_K_M-imml but is drawn 0.12 BPW to the right and on top of the circles (as in `fig_rq1_speed_vs_bpw`). In "
      f"the pp128 panel the Llama 3.2 1B and Phi-4-mini stock triangles fall on the same spot (BPW "
      f"{sp['stock_overlap'][0][0]:.2f} / {sp['stock_overlap'][1][0]:.2f}, pp ratio {sp['stock_overlap'][0][1]:.3f} / "
      f"{sp['stock_overlap'][1][1]:.3f}), so the Llama 3.2 1B triangle is drawn smaller and inside the Phi-4-mini one (in both panels). "
      + "".join(f"In the {pan} panel the {L[m]} {C.variant_label(v)} marker (BPW {x0:.2f}, ratio {y0:.3f}) lies under the "
                f"shifted {L[m2]} stock triangle (drawn at {xs:.2f}, ratio {ys:.3f}), so it is drawn again at half size "
                "on top. " for pan, m, v, x0, y0, m2, xs, ys in sp.get("covered", []))
      + "".join(f"The filled {L[m]} {C.variant_label(v)} marker overlaps the {L[m2]} {C.variant_label(v2)} marker "
                f"in the {' and '.join(pans)} panel{'s' if len(pans) > 1 else ''} ("
                + ("BPW " + f"{x0:.2f} / {x2:.2f}, ratio 1.0 by definition" if v == v2 == "Q4_K_M-imml" else
                   f"BPW {x0:.2f} / {x2:.2f}, ratio {y0:.3f} / {y2:.3f}")
                + f"), so the {L[m]} marker is drawn again at half size on top. "
                for (m, v, m2, v2, x0, x2), (pans, y0, y2) in _group_cov(sp.get("covered_f", [])).items())
      + "The Llama 3.2 1B stock "
      "Q4_K_M triangle (pp ratio about 1.0, tg about 0.96) comes from the ambiguous, probably-spike file (‡ in Table "
      "X4a; ledger d2), so it may not be the ladder file. Grey lines at 1.0 and 0.5. "
      "n = one llama-bench run (3 repetitions) per point; 22 points. Source: "
      + ", ".join(f"`{H.SPEED_FILES[m]}`" for m in C.MODELS) + ".*\n")
    w(f"**Caveat.** One sweep per model and file. The Qwen3.5 4B stock Q4_K_M pp128 row is unstable ({sp['q4stock'][0]}; "
      f"{sp['q4stock'][1]} in `results/speed/20261127-233057-b.md`). The Llama 3.2 1B stock Q4_K_M row may be the "
      "bartowski spike file, not the ladder file (ledger d2). No Mac or iPhone llama-bench files exist. The result is "
      "tied to llama.cpp 5e03bdd: a later ARM repack for Q3_K/Q2_K would change it.\n")

    # ------------------------------------------------------------------ X5
    w("## X5. Gemma's file barely shrinks at low bits\n")
    w(f"**Table X5a.** Size per version. {C.BPW_TEXT}\n")
    w(sz["table"])
    gd = sz["gemma_disk"]
    w(f"\nCSV: {sz['csv']}. Gemma on disk: `gemma-4-E2B-it-Q4_K_M.gguf` {gd[0]:,} B → `gemma-4-E2B-it-Q2_K-imml.gguf` "
      f"{gd[1]:,} B ({gd[2]:+.1f} %).\n")
    w("**Table X5b.** Gemma 4 E2B: the per-layer embedding table vs everything else, from each GGUF header in "
      "`models/` (metadata only).\n")
    w(sz["gemma_table"])
    w(f"\nCSV: {sz['gemma_csv']}. The table has {sz['ple_elements']:,} elements = "
      f"{100 * sz['ple_share_params']:.1f} % of the {sz['n_par']:,} parameters (F16 header). The conversion log "
      f"`results/logs/convert-gemma-4-E2B-it.log` line {sz['conv_line'][0]} shows the same tensor (`{sz['conv_line'][1]}`), "
      "and each Gemma k-quant ladder log prints \"converting to q6_K\" for it ("
      + ", ".join(f"`{f}` line {n}" for f, n in sz["q6_lines"]) + ").\n")
    w("![Figure X3](../../figures/final/fig_ex_file_size_bits.png)\n")
    w("*Figure X3: Left: tensor size of Q8_0, Q4_K_M-imml, Q3_K_M-imml and Q2_K-imml as % of each model's stock "
      f"Q4_K_M (n = 5 models × 4 versions = 20 markers). Within each version the models are offset horizontally (by up "
      f"to ±{sz['dodge']:.2f} of the category spacing, in the order Llama 3.2 1B, Qwen3.5 2B, Gemma 4 E2B, Phi-4-mini, "
      f"Qwen3.5 4B from left to right) so that near-equal values do not hide each other; all five Q4_K_M-imml points "
      + (f"are at {min(sz['imml_pct']):.2f} % (to two decimals)" if f"{min(sz['imml_pct']):.2f}" == f"{max(sz['imml_pct']):.2f}"
         else f"are at {min(sz['imml_pct']):.2f}–{max(sz['imml_pct']):.2f} %") + ". Right: Gemma 4 E2B tensor GiB split into the `per_layer_token_embd` table "
      "and all other tensors. Sources: GGUF headers in `models/ladder/` and `models/gguf/`, llama-quantize logs "
      "`results/quant/logs/{ladder,quantize}-*.log`, llama-bench size for Qwen3.5 2B Q8_0 "
      "(`results/speed/20261205-152925-b.md`).*\n")
    dd = [(r["file_bytes"] - r["tensor_bytes"]) / 2**30 for r in R["size"].values()
          if r["file_bytes"] and "kld.csv" not in (r["file_src"] or "")]
    w(f"**Caveat.** Tensor bytes exclude GGUF metadata (where the file is on disk it is {min(dd):.3f}–{max(dd):.3f} GiB "
      "larger). Why llama-quantize "
      "keeps this table at Q6_K was not traced in the source; the headers and logs only show that it does.\n")

    # ------------------------------------------------------------------ X6
    w("## X6. `--load-mode none` memory (not adopted)\n")
    w("OUKITEL C51, llama-server, one load and one short request, then `/proc/<pid>/status` (`scripts/android_memory.sh`). "
      "VmHWM = peak resident memory.\n")
    w("**Table X6.**\n")
    w(mem["table"])
    q2d, q2n = R["mem"][("Qwen3.5-2B-Q4_K_M-imml.gguf", "default")][0], R["mem"][("Qwen3.5-2B-Q4_K_M-imml.gguf", "--load-mode none")][0]
    w(f"\nSource: `results/speed/mem-20261202.txt`; {mem['csv']}. Example (Qwen3.5 2B): the default load keeps "
      f"{q2d['RssFile']:,} kB of file-backed pages next to {q2d['RssAnon']:,} kB anonymous; with `--load-mode none` "
      f"the file-backed part falls to {q2n['RssFile']:,} kB and the anonymous part rises to {q2n['RssAnon']:,} kB "
      f"({mem['anon'][('Qwen3.5-2B-Q4_K_M-imml.gguf', '--load-mode none')]:+.1f} %). Clean file-backed pages can be "
      "dropped by the kernel and re-read from the file; anonymous pages cannot be dropped, so the VmHWM saving is not shown to be a "
      "saving in memory pressure. The "
      "reading that the default keeps both the mapped file and llama.cpp's repacked copy is from "
      "16_RESULTS_SNAPSHOT §3 and is not verified here.\n")
    w("**Caveat.** Three files only (Llama 3.2 1B and Phi-4-mini not tested; Qwen3.5 4B and Gemma tested with stock "
      "Q4_K_M, not Q4_K_M-imml); one measurement each; the three `--no-mmap` lines printed nothing. Speed with these "
      "settings was not measured. The engine arguments stayed unchanged (F5), so all other memory figures use the "
      "default load mode.\n")

    # ------------------------------------------------------------------ X7
    w("## X7. Energy method: current integral vs battery-gauge drop\n")
    w("Unplugged Android app runs (OUKITEL C51). Current integral = trapezoid rule over all samples of the run "
      "(`build_ledger.integrate`, as the app's `ModelMetricsWindow.aggregate`). Gauge charge = (first − last "
      f"`capacity_pct`) × {C.BL.BATTERY_MAH:,} mAh / 100; the 5,150 mAh capacity is a nominal figure from "
      "01_PROJECT_STATUS, not recomputed. Both use the same window (the whole samples file).\n")
    w("**Table X7.**\n")
    w(en["table"])
    w(f"\nSources: `results/app_inbox/<run>.samples.jsonl` and `.meta.json`; {en['csv']}.\n")
    exc = [v for v in R["energy"].values() if not v[6]]
    gem = next(v for k, v in R["energy"].items() if "gemma" in k)
    w(f"**Rule.** A run is used if the gauge fell by ≥ 10 points; below that, the ±1-point gauge step is ≥ 10 % of "
      f"the drop. The {len(exc)} excluded runs started near full charge ("
      + ", ".join(f"{v[0]['batt_first']} %" for v in exc) + ") and dropped only "
      + ", ".join(f"{v[1]}" for v in exc) + f" points. Gemma started at {gem[0]['batt_first']} % but dropped "
      f"{gem[1]} points, so it is kept; without it the used range "
      f"is {_rng([-100 * x[1] for x in inc if 'gemma' not in x[0]])} % below the gauge.\n")
    w("**Caveat.** Six runs, one per model plus an October run; the gauge is a coarse, model-based estimate, and the "
      "capacity is nominal. The bias is therefore a consistency check of the integral, not a calibration. Energy "
      "figures elsewhere use the current integral (F6).\n")

    # ------------------------------------------------------------------ X8
    w("## X8. iOS thermal state (iPhone 16 Pro)\n")
    w("iOS reports `ProcessInfo.thermalState` (0 nominal, 1 fair, 2 serious, 3 critical) only; no temperature. Shares "
      "are over samples tagged with one of the run's item ids (excludes the pre-run cool-down, idle baseline, load and "
      "warm-up); the 'from first baseline sample' window is shown for comparison (`build_ledger.app_metrics`). Decode "
      "drift = `decode_tps` of the first vs the last row (file order) with ≥ 32 output tokens. Runs: the "
      f"{len(allsh)} non-resumed 30-item iOS runs. Excluded: " + ", ".join(th["excluded"])
      + " (resumed runs span an interruption).\n")
    w("**Table X8a.** Per model.\n")
    w(th["summ"])
    _sp = [t for t in R["therm"].values() if t[0]["sha"].startswith("6f85a640a97c")]
    w(f"\nThe Llama 3.2 1B row counts {len(_sp)} run on the bartowski spike file (" + ", ".join(
        f"`{t[0]['rid'][:15]}`" for t in _sp) + ", the iPhone parity run), which has no Mac Metal run; the other "
      "runs use the ladder files.")
    w("\n**Table X8b.** Per run.\n")
    w(th["table"])
    w(f"\nSources: `results/app_inbox/<run>.samples.jsonl`, `.meta.json`, `results/raw/<run>.jsonl`; {th['csv']}.\n")
    T = R["therm"].values()
    firsts = sorted({t[2]["item_id"] for t in T})
    lasts = sorted({t[3]["item_id"] for t in T})
    longer = sum(1 for t in T if t[3]["prompt_tokens"] > t[2]["prompt_tokens"])
    onb = sorted(t[0]["rid"][:15] for t in T if t[1]["mode"] == "test" and (t[1]["on_battery_share"] or 0) > 0)
    w(f"**Caveat.** The first and last long items are {', '.join(f'`{x}`' for x in firsts)} and "
      f"{', '.join(f'`{x}`' for x in lasts)}; the later one has the longer prompt in {longer} of {len(T)} runs, so the "
      "decode drop mixes the thermal state with a longer context. "
      f"{len(onb)} runs marked 'test' were partly or wholly on battery ({', '.join(onb)}; `battery_state` in the "
      "samples); 'test' only means the charging check was overridden, so most other runs were charging, which may "
      "add heat. The one unplugged run (" + ", ".join(f"`{t[0]['rid'][:15]}` {L[t[0]['model']]} "
                                                    f"{C.variant_label(t[0]['variant'])}, {100 * t[1]['th_ge2_items']:.1f} %"
                                                    for t in T if t[1]["mode"] == "unplugged")
      + " of item samples at state ≥ 2) also reached state 2, against "
      + ", ".join(f"{100 * t[1]['th_ge2_items']:.1f} % (`{t[0]['rid'][:15]}`, "
                  + ("test mode but on battery" if (t[1]["on_battery_share"] or 0) > 0 else "test mode, plugged in") + ")"
                  for t in T
                  if t[1]["mode"] == "test" and t[0]["model"] == QW2 and t[0]["variant"] == "Q4_K_M-imml")
      + " for the same file. Only the OS thermal state is recorded (no temperature, clock or power), so whether the "
      "decode drop is thermal throttling is not measured. Phone accuracy from 30 items is not a capability result.\n")

    # ------------------------------------------------------------------ X9
    w("## X9. Imatrix effect across all five models (stock Q4_K_M vs Q4_K_M-imml)\n")
    w("Mac Metal, all items both runs completed (1,050 for Llama 3.2 1B and Qwen3.5 2B; 810 for the others). "
      "b = stock-only right, c = imml-only right, Δ = imml − stock. Holm family = the 4 capability tests (knowledge, "
      "commonsense, maths, multilingual) of one model and rule; overall and GSM8K p are uncorrected.\n")
    w("**Table X9a.** Lenient rows for all strata; capped = wrong rows for maths and GSM8K.\n")
    w(im["table"])
    w(f"\nSource: `results/quant/acc/mac-<model>-Q4_K_M{{,-imml}}{{.jsonl,-mc.jsonl,-math30.jsonl}}`; {im['csv']}.\n")
    w("![Figure X4](../../figures/final/fig_ex_imatrix_effect.png)\n")
    w("*Figure X4: Δ accuracy (Q4_K_M-imml − stock Q4_K_M, percentage points) with 95 % Newcombe CIs, per capability "
      "and model, lenient scoring. Colour = model; within each row the models are in the fixed order Llama 3.2 1B, "
      "Qwen3.5 2B, Gemma 4 E2B, Phi-4-mini, Qwen3.5 4B from top to bottom; every model uses a circle (marker shape "
      "does not encode the model here). Filled marker = Holm p < 0.05 within the model's 4 capability tests (overall "
      "row: uncorrected p < 0.05); open = not significant. n per point: overall 1,050 or 810; knowledge 200; commonsense "
      "400; maths 450 or 210; multilingual 300 or 180. CIs are unadjusted 95 % Newcombe intervals; marker fill uses "
      f"the Holm-adjusted p, so an open marker can have a CI that excludes 0 ({len(im['open_ci'])} points: "
      + "; ".join(f"{L[m]} {C.STRATUM_LABEL[s]}" for s, m in sorted(((s, m) for m, s in im["open_ci"]),
                                                                     key=lambda t: (C.MODELS.index(t[1]), t[0])))
      + ("" if not im["open_ci_overall"] else "; overall row: " + ", ".join(L[m] for m in im["open_ci_overall"]))
      + "). Source: `results/quant/acc/mac-<model>-Q4_K_M{,-imml}*.jsonl`; `extras_imatrix_effect.csv`.*\n")
    w("**Table X9b.** Calibration text and cap rate of the two Q4_K_M files.\n")
    w(im["capcal_table"])
    w("\n**Table X9c.** The 'imatrix beats F16 on GSM8K' result (Qwen3.5 2B, GSM8K, n = 150) and the cap. b = "
      "F16-only right, c = version-only right.\n")
    w(im["gsm_table"])
    w("\nSource: `results/quant/acc/mac-qwen3.5-2b-{F16,Q4_K_M,Q4_K_M-imml,Q4_K_M-imen}.jsonl`.\n")
    gi = R["gsm_cmp"][("Q4_K_M-imen", "lenient")]
    gb = R["gsm_cmp"][("Q4_K_M-imen", "bf")]
    with open(os.path.join(C.OUT_DIR, "calib_checks.json"), encoding="utf-8") as _f:
        CK = json.load(_f)
    lk = CK["leakage"]
    # breakdown by text (as limitation 6 of MASTER_ANALYSIS.md), from calib_checks_leakage.csv
    with open(os.path.join(C.OUT_DIR, "calib_checks_leakage.csv"), encoding="utf-8") as _f:
        _LK = list(csv.DictReader(_f))
    _ev = sorted({r["item_id"] for r in _LK if r["text"].startswith("eval_")})
    _ca = sorted({r["item_id"] for r in _LK if r["text"].startswith("calib_")})
    assert not set(_ev) & set(_ca) and len(_ev) + len(_ca) == len(lk["prefix80_hit_items"])
    _full = sorted({(r["item_id"], r["text"]) for r in _LK if r["full_question_hit"] == "1"})
    _pref = sorted({r["item_id"] for r in _LK if r["text"].startswith("calib_") and r["full_question_hit"] != "1"})
    _BN = {"mmlu": "MMLU", "arc_challenge": "ARC", "hellaswag": "HellaSwag", "gsm8k": "GSM8K", "mgsm": "MGSM"}

    def _bm(ids):
        return ", ".join(sorted({_BN[r["benchmark"]] for r in _LK if r["item_id"] in ids}))
    lk_break = (f"{len(_ev)} {_bm(_ev)} only in the KLD evaluation text "
                + ", ".join(f"`{t}`" for t in sorted({r['text'] for r in _LK if r['item_id'] in _ev}))
                + f", not a calibration text; {len(_ca)} {_bm(_ca)} in calibration texts ({len({i for i, _ in _full})} "
                "full question stems in " + ", ".join(f"`{t}`" for t in sorted({t for _, t in _full}))
                + f"; {len(_pref)} prefix only)")
    srcs = CK["imatrix_source"]
    w(f"**Caveats.** (1) In-domain calibration: `calib_ml.txt` and `calib_en.txt` both contain GSM8K-train "
      "worked solutions, and `calib_ml.txt` also GSM8K-train problems translated into 5 languages and ARC-train and "
      "HellaSwag-train items (docs/QUANT_RECIPES.md). Leakage check, re-run here (`calib_checks.py`): each of the "
      f"{lk['items']:,} frozen test items was searched in the {len(lk['texts'])} calibration and KLD texts; "
      f"{len(lk['prefix80_hit_items'])} items share their first 80 normalised characters with a text (stems shared by "
      "different questions, e.g. the MMLU 'Construct a complete truth table …' template): " + lk_break + "; "
      f"{len(lk['full_question_hit_items'])} share the whole question stem, and {lk['duplicates']} are duplicates "
      "(question and every option) (`calib_checks_leakage.csv`). (2) The cap: the file is Q4_K_M-imen (English "
      f"imatrix), not imml. imen vs F16 on GSM8K is {bc(gi)} (p = {fp(gi['p'])}) on all 150 items but {bc(gb)} "
      f"(p = {fp(gb['p'])}, n = {gb['n']}) on the items both runs finished, an outcome-selected subset; F16 caps on "
      f"{R['gsm']['F16'][0]['k']} of 150 GSM8K items ({p1(R['gsm']['F16'][0]['rate'])} %) vs "
      f"{R['gsm']['Q4_K_M-imen'][0]['k']} ({p1(R['gsm']['Q4_K_M-imen'][0]['rate'])} %) for imen. So \"imatrix beats "
      "F16 on GSM8K\" should not be read as a quality gain; the data do not separate a cap effect from a quality "
      "effect. (3) The imatrix was computed from different source files per model ("
      + ", ".join(f"{L[m]} {srcs[m]['file']}" for m in C.MODELS)
      + "; re-verified from " + ", ".join(sorted({srcs[m]['evidence'] for m in C.MODELS}))
      + " in `calib_checks_imatrix.csv`; every -imml imatrix used `data/quant/calib_ml.txt`, 64 chunks × 512 tokens, "
      "GGUF header), which may weaken the imatrix for Gemma and Qwen3.5 4B. (4) A non-significant test does not show a "
      "zero effect.\n")

    # ------------------------------------------------------------------ limitations
    w("## Limitations of this section\n")
    w("- All accuracy comes from one greedy run per file on the Mac (Metal; Gemma and Qwen3.5 4B anchors on the CPU). "
      "Item-level flips between CPU and Metal runs include a backend floor (Table X1c note).")
    w("- The Qwen3.5 4B anchor has 116 of 210 maths items (no MGSM th, bn, sw); its comparisons use the common items.")
    w("- Q2_K-imkn (54/450) is partial and is not a result.")
    w("- The cap analysis bounds the cap effect with three rules; it cannot say what a larger cap would give.")
    w(f"- Calibration-language tests are under-powered per language (n = 50; lenient MDE about {min(lang_mde4):.0f}–{max(lang_mde4):.0f} points at Q4_K_M, {min(lang_mde):.0f}–{max(lang_mde):.0f} across Q4_K_M and Q2_K; {R['cl_text']['dag']}).")
    w("- The imkn control and the calibration-language twins exist for Qwen3.5 2B only.")
    w("- Speed and memory are single sweeps on one phone (OUKITEL C51) at llama.cpp 5e03bdd; the repack explanation is "
      "a code reading, not a profile. The load-mode test covers 3 files.")
    _ub = sorted(-100 * v[3] for v in R["energy"].values() if v[6])
    _eb = (_ub[0], _ub[-1])
    w("- Energy relies on a nominal 5,150 mAh capacity and a 1-point gauge; one unplugged 30-item run per model (21 "
      f"maths items each). The {_eb[0]:.1f}–{_eb[1]:.1f} % method bias scales with the true capacity, which was not measured: a battery "
      "with about 10 % less capacity than nominal would remove most of it, so the range is a consistency check, not "
      "a correction. The phone's charge counter is unusable for most runs (it reads its 1 µAh floor; handoff §4), and "
      "the planned Qwen3.5 2B Q2_K-imml energy run (17_FINAL_TEST_PLAN) was never made.")
    w("- iOS thermal data are a 4-level state, not a temperature; the decode drift is confounded with item length.")
    w("- p values are uncorrected unless a Holm family is named in the table.")
    C.write_text(os.path.join(OUT, "extras.md"), "\n".join(o) + "\n")



if __name__ == "__main__":
    main()
