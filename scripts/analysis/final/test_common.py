"""Tests for scripts/analysis/final/common.py.

Run from fyp-bench/:  ~/myenv/bin/python3 -m pytest scripts/analysis/final/test_common.py -q

1. Statistics against scipy / statsmodels / sklearn or hand values.
2. Known cells of the verified W0 ledger (FYP Guide/18_EXPERIMENT_LEDGER.md (a2)/(a3)), of 14_MAX_TOKENS_DECISION
   Table 1 and the scoring-rule table, and of 09_SESSION_HANDOFF K1/K14, recomputed from results/quant/acc/.
3. Discovery, item sets, re-scoring, BPW sources, writer guards.
"""
import math
import os
import sys

import numpy as np
import pytest

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import common as C  # noqa: E402


def r1(x):
    return round(100 * x, 1)


# ------------------------------------------------------------------ statistics

@pytest.mark.parametrize("k,n", [(0, 10), (18, 30), (642, 1050), (30, 30), (1, 1), (116, 716)])
def test_wilson_matches_statsmodels(k, n):
    from statsmodels.stats.proportion import proportion_confint
    lo, hi = proportion_confint(k, n, alpha=0.05, method="wilson")
    a, b = C.wilson(k, n)
    assert a == pytest.approx(lo, abs=1e-12) and b == pytest.approx(hi, abs=1e-12)


def test_wilson_hand_value():
    # 09_SESSION_HANDOFF §6: "the Wilson interval for 18/30 correct is 60.0 [42.3, 75.4]"
    lo, hi = C.wilson(18, 30)
    assert (r1(lo), r1(hi)) == (42.3, 75.4)
    assert all(math.isnan(x) for x in C.wilson(0, 0))


@pytest.mark.parametrize("b,c", [(0, 0), (0, 5), (5, 0), (53, 114), (60, 92), (17, 8), (46, 46), (1, 2), (150, 16)])
def test_mcnemar_matches_scipy_binomtest(b, c):
    from scipy.stats import binomtest
    expect = 1.0 if b + c == 0 else binomtest(b, b + c, 0.5, alternative="two-sided").pvalue
    assert C.mcnemar(b, c) == pytest.approx(expect, rel=1e-9, abs=1e-15)


def test_mcnemar_hand_values():
    assert C.mcnemar(0, 5) == pytest.approx(2 / 32)          # 2 · 0.5^5
    assert C.mcnemar(1, 2) == 1.0                            # 2 · (1 + 3)/8 = 1
    assert C.mcnemar(46, 46) == 1.0


def test_holm_matches_statsmodels():
    from statsmodels.stats.multitest import multipletests
    rng = np.random.default_rng(1)
    for m in (1, 2, 5, 16):
        p = list(rng.uniform(0, 0.2, m))
        assert C.holm(p) == pytest.approx(list(multipletests(p, method="holm")[1]), abs=1e-12)


def test_holm_hand_values():
    # sorted 0.01, 0.02, 0.03, 0.5 -> 0.04, 0.06, 0.06 (monotone), 0.5 ; returned in input order
    assert C.holm([0.03, 0.01, 0.5, 0.02]) == pytest.approx([0.06, 0.04, 0.5, 0.06])


def test_kappa_hand_and_sklearn():
    assert C.cohens_kappa([1, 1, 0, 0], [1, 0, 0, 0]) == pytest.approx(0.5)  # po .75, pe .5
    assert C.cohens_kappa([1, 0, 1], [1, 0, 1]) == pytest.approx(1.0)
    from sklearn.metrics import cohen_kappa_score
    rng = np.random.default_rng(3)
    x, y = rng.integers(0, 3, 200), rng.integers(0, 3, 200)
    assert C.cohens_kappa(x, y) == pytest.approx(cohen_kappa_score(x, y), abs=1e-12)


def test_flip_rate():
    f = C.flip_rate([1, 1, 0, 0, 1], [1, 0, 1, 0, 1])
    assert (f["flips"], f["n"], f["rate"]) == (2, 5, 0.4)


def test_newcombe_properties_and_bootstrap_agreement():
    # Contains the point estimate, stays in [-1, 1], symmetric under swapping, ~ bootstrap for large n.
    n11, c, b, n00 = 300, 114, 53, 583
    lo, hi = C.newcombe_paired_ci(n11, c, b, n00)
    d = (c - b) / (n11 + c + b + n00)
    assert lo < d < hi and -1 <= lo and hi <= 1
    lo2, hi2 = C.newcombe_paired_ci(n11, b, c, n00)
    assert lo2 == pytest.approx(-hi) and hi2 == pytest.approx(-lo)
    ya = np.array([1] * n11 + [0] * c + [1] * b + [0] * n00)
    yv = np.array([1] * n11 + [1] * c + [0] * b + [0] * n00)
    bl, bh = C.bootstrap_delta_ci(ya, yv)
    assert abs(bl - lo) < 0.005 and abs(bh - hi) < 0.005
    zl, zh = C.newcombe_paired_ci(5, 0, 0, 5)   # no discordant pairs: interval around 0
    assert zl < 0 < zh


def test_bootstrap_is_deterministic():
    ya, yb = np.array([1, 0, 1, 1, 0, 0, 1, 0] * 20), np.array([1, 1, 0, 1, 0, 1, 1, 0] * 20)
    assert C.bootstrap_delta_ci(ya, yb) == C.bootstrap_delta_ci(ya, yb)


# ------------------------------------------------------------------ discovery and item sets

def test_discovery_counts():
    d = C.discover_acc()
    assert len(d["runs"]) == 35                     # handoff §1: 35 runs after merging
    assert len(d["files"]) == 69 and len(d["skipped"]) == 4
    assert {os.path.basename(f) for f, _ in d["skipped"]} == {
        "mac-gemma-4-e2b-it-Q8_0-math30.jsonl", "mac-gemma-4-e2b-it-Q8_0-mc.jsonl",
        "mac-qwen3.5-4b-Q8_0-math30.jsonl", "mac-qwen3.5-4b-Q8_0-mc.jsonl"}
    assert sum(r.n for r in d["runs"].values()) == 28979   # handoff §1: 28,979 unique scored rows
    assert all(r.overlap == 0 and r.dup == 0 and r.bad_lines == 0 for r in d["runs"].values())


def test_every_ladder_run_exists_with_expected_items():
    for m in C.MODELS:
        for v, r in C.ladder_runs(m, extras=True):
            exp = 1050 if m in ("llama-3.2-1b-instruct", "qwen3.5-2b") else 810
            if v in ("F16-rep", "Q4_K_M-imml-cpu", "Q4_K_M-imkn"):
                exp = 450
            if (m, v) == ("qwen3.5-4b", "Q8_0-cpu"):
                exp = 716
            assert r.n == exp, (m, v, r.n)
            assert r.reportable


def test_item_sets():
    S = C.item_sets()
    assert len(S["MC600"]) == 600 and len(S["MATH450"]) == 450 and len(S["MATH210"]) == 210
    assert S["COMMON810"] == S["XPLAT810_REQUESTS"] and len(S["COMMON810"]) == 810
    assert len(S["_math30_files"]) == 15        # 3 models × 5 versions (incl. both CPU anchors) − Qwen4B anchor + android
    assert S["MATH210"] <= S["MATH450"]


def test_capability_mapping_counts():
    S = C.item_sets()
    cnt = {s: sum(C.in_stratum(i, s) for i in S["COMMON810"]) for s in C.STRATA}
    assert cnt["cap:knowledge"] == 200 and cnt["cap:commonsense"] == 400
    assert cnt["cap:maths"] == 210 and cnt["cap:multilingual"] == 180
    assert all(cnt[f"lang:{l}"] == 30 for l in C.LANGS) and cnt["bench:gsm8k"] == 30


def test_rescore_reproduces_correct_everywhere():
    for r in C.runs().values():
        n, bad = C.rescore_check(r.rows)
        assert bad == [], (r, bad[:5])
        assert C.metadata_check(r.rows) == []


def test_app_discovery():
    apps = C.discover_apps()
    assert len(apps) == 43                                      # handoff §1: 43 meta files
    assert sum(a["platform"] == "android" for a in apps) == 11
    assert sum(a["platform"] == "ios" for a in apps) == 32
    assert len(C.discover_refs()) == 10


# ------------------------------------------------------------------ ledger cells (18_EXPERIMENT_LEDGER.md)

def test_ledger_qwen2b_f16_overall_1050():   # (a3): 61.1 [58.2, 64.0], 1050 items
    a = C.accuracy(C.get_run("qwen3.5-2b", "F16"))
    assert a["n"] == 1050 and C.acc_cell(a) == "61.1 [58.2, 64.0]"


def test_ledger_gemma_q8cpu_anchor():          # (a3): 62.0 [58.6, 65.3] on 810; maths 51.9 (210)
    r = C.get_run("gemma-4-e2b-it", "Q8_0-cpu")
    assert C.acc_cell(C.accuracy(r)) == "62.0 [58.6, 65.3]" and r.n == 810
    m = C.accuracy(r, stratum="cap:maths")
    assert (m["n"], r1(m["acc"])) == (210, 51.9)


def test_ledger_qwen4b_anchor_partial():       # (a3): 716 items, 82.8 [79.9, 85.4]; maths 116; MGSM 86, ja 26
    r = C.anchor_run("qwen3.5-4b")
    assert r.n == 716 and C.acc_cell(C.accuracy(r)) == "82.8 [79.9, 85.4]"
    assert C.accuracy(r, stratum="cap:maths")["n"] == 116
    assert r1(C.accuracy(r, stratum="cap:maths")["acc"]) == 80.2
    assert C.accuracy(r, stratum="cap:multilingual")["n"] == 86
    assert C.accuracy(r, stratum="lang:ja")["n"] == 26
    assert all(C.accuracy(r, stratum=f"lang:{l}")["n"] == 0 for l in ("th", "bn", "sw"))


def test_ledger_phi_q8_anchor():               # (a3): 70.5 [67.3, 73.5]
    assert C.acc_cell(C.accuracy(C.anchor_run("phi-4-mini-instruct"))) == "70.5 [67.3, 73.5]"


def test_ledger_cap_rates():                    # (a2): Llama Q2_K-imml 332 (73.8 %); Phi Q8_0 30 (14.3 %); Qwen2B F16 159
    c = C.cap_rate(C.get_run("llama-3.2-1b-instruct", "Q2_K-imml"), stratum="cap:maths")
    assert (c["k"], c["n"], r1(c["rate"])) == (332, 450, 73.8)
    c = C.cap_rate(C.get_run("phi-4-mini-instruct", "Q8_0"), stratum="cap:maths")
    assert (c["k"], c["n"], r1(c["rate"])) == (30, 210, 14.3)
    assert C.cap_rate(C.get_run("qwen3.5-2b", "F16"), stratum="cap:maths")["k"] == 159
    assert C.cap_rate(C.get_run("qwen3.5-2b", "F16"), stratum="cap:knowledge")["k"] == 0


def test_ledger_capped_wrong_and_maths210():    # (a3) maths strict(=capped wrong) / maths210 columns
    r = C.get_run("qwen3.5-2b", "Q2_K-imml")
    assert r1(C.accuracy(r, "capped_wrong", stratum="cap:maths")["acc"]) == 18.2
    assert r1(C.accuracy(r, subset="MATH210")["acc"]) == 28.1
    f = C.get_run("qwen3.5-2b", "F16")
    assert r1(C.accuracy(f, subset="MATH210")["acc"]) == 43.3
    assert r1(C.accuracy(f, "capped_wrong", subset="MATH210")["acc"]) == 40.5


def test_ledger_android_cross_device():         # (a3): android Q4_K_M-imml 810, 62.0 [58.6, 65.3]
    r = C.get_run("qwen3.5-2b", "Q4_K_M-imml", platform="android")
    assert r.n == 810 and C.acc_cell(C.accuracy(r)) == "62.0 [58.6, 65.3]"
    assert not C.get_run("qwen3.5-2b", "Q2_K-imml", platform="android").reportable


# ------------------------------------------------------------------ 14_MAX_TOKENS_DECISION and handoff K1/K14

@pytest.mark.parametrize("variant,lenient,strict,cw", [
    ("F16", 50.4, 48.2, 48.0), ("Q4_K_M", 40.7, 38.2, 38.2), ("Q4_K_M-imml", 50.4, 48.0, 48.0),
    ("Q4_K_M-imen", 52.7, 49.6, 49.3), ("Q2_K-imml", 33.1, 30.0, 18.2), ("Q2_K-imen", 33.1, 32.2, 31.3)])
def test_scoring_rules_reproduce_doc14(variant, lenient, strict, cw):
    r = C.get_run("qwen3.5-2b", variant)
    got = [r1(C.accuracy(r, rule, subset="MATH450")["acc"]) for rule in ("lenient", "strict", "capped_wrong")]
    assert got == [lenient, strict, cw]


def test_doc14_rule_sensitivity_pairs():        # Q2_K-imml vs Q2_K-imen: 63/63, 55/65, 37/96 (p = 3.2e-7)
    a, b = C.get_run("qwen3.5-2b", "Q2_K-imml"), C.get_run("qwen3.5-2b", "Q2_K-imen")
    got = [(x["b"], x["c"]) for x in (C.compare(a, b, rule, subset="MATH450", boot=0) for rule in C.RULES)]
    assert got == [(63, 63), (55, 65), (37, 96)]
    assert float(f"{C.compare(a, b, 'capped_wrong', subset='MATH450', boot=0)['p']:.1e}") == 3.2e-7


def test_handoff_k1_qwen2b_imatrix():           # K1: 54.4 -> 60.2, 53/114, p = 2.7e-6
    x = C.compare(C.get_run("qwen3.5-2b", "Q4_K_M"), C.get_run("qwen3.5-2b", "Q4_K_M-imml"), boot=0)
    assert (x["n"], x["b"], x["c"]) == (1050, 53, 114)
    assert (r1(x["acc_anchor"]), r1(x["acc_variant"])) == (54.4, 60.2)
    assert float(f"{x['p']:.1e}") == 2.7e-6


def test_handoff_k14_llama_above_anchor_and_holm():   # K14: 33.6 vs 30.5 on 810, 37/62, p = 0.015
    a, v = C.anchor_run("llama-3.2-1b-instruct"), C.get_run("llama-3.2-1b-instruct", "Q4_K_M-imml")
    x = C.compare(a, v, subset="COMMON810", boot=0)
    assert (x["n"], x["b"], x["c"], r1(x["acc_anchor"]), r1(x["acc_variant"])) == (810, 37, 62, 30.5, 33.6)
    assert round(x["p"], 3) == 0.015


def test_ladder_tests_family():
    recs = C.ladder_tests("qwen3.5-4b", boot=0)
    assert len(recs) == 16 and all(r["holm_m"] == 16 for r in recs)
    assert all(r["p_holm"] >= r["p"] for r in recs)
    maths = [r for r in recs if r["stratum"] == "cap:maths"]
    assert all(r["n"] == 116 for r in maths)    # Qwen 4B anchor: common items only


# ------------------------------------------------------------------ bits per weight

def test_param_counts_match_llama_bench():
    lb = C.llama_bench_sizes()
    for m, name in [("llama-3.2-1b-instruct", "Llama-3.2-1B-Instruct-Q2_K-imml.gguf"),
                    ("qwen3.5-2b", "Qwen3.5-2B-Q2_K-imml.gguf"), ("gemma-4-e2b-it", "gemma-4-E2B-it-Q2_K-imml.gguf"),
                    ("phi-4-mini-instruct", "Phi-4-mini-instruct-Q2_K-imml.gguf"),
                    ("qwen3.5-4b", "Qwen3.5-4B-Q2_K-imml.gguf")]:
        n, _ = C.param_count(m)
        assert round(n / 1e9, 2) == lb[name][0][2], m


def test_header_tensor_bytes_match_quantize_logs():
    checked = 0
    for m in C.MODELS:
        for v in C.ladder(m, extras=True):
            for what, diff in C.bpw_for(m, v)["check"]:
                assert abs(diff) <= 0.006, (m, v, diff)   # log prints MiB to 2 decimals
                checked += 1
    assert checked >= 10


def test_bpw_every_ladder_file_has_a_source_and_matches_printed():
    for m in C.MODELS:
        for v in C.ladder(m, extras=True):
            r = C.bpw_for(m, v)
            assert r["bpw"] is not None and r["tensor_src"], (m, v)
            if r["log"]:
                assert round(r["bpw"], 2) == r["log"]["bpw_printed"], (m, v, r["bpw"])


def test_k6_gemma_file_barely_shrinks():         # handoff K6: 3,427,874,752 -> 2,989,082,816 B (−12.8 %)
    a, b = C.bpw_for("gemma-4-e2b-it", "Q4_K_M"), C.bpw_for("gemma-4-e2b-it", "Q2_K-imml")
    assert (a["file_bytes"], b["file_bytes"]) == (3427874752, 2989082816)
    assert round(100 * (b["file_bytes"] / a["file_bytes"] - 1), 1) == -12.8


# ------------------------------------------------------------------ output guards

def test_writers_refuse_outside_paths(tmp_path):
    with pytest.raises(PermissionError):
        C.write_text(os.path.join(C.RESULTS, "quant", "acc", "x.md"), "no")
    with pytest.raises(PermissionError):
        C.write_text(str(tmp_path / "x.md"), "no")


def test_save_fig(tmp_path, monkeypatch):
    monkeypatch.setattr(C, "FIG_DIR", str(tmp_path))
    plt = C.apply_style()
    fig, ax = plt.subplots()
    ax.plot([1, 2], [1, 2], color=C.MODEL_COLOR["qwen3.5-2b"], marker=C.VARIANT_MARKER["Q4_K_M-imml"])
    paths = C.save_fig(fig, "fig_x_selftest")
    assert [os.path.basename(p) for p in paths] == ["fig_x_selftest.png", "fig_x_selftest.pdf"]
    assert all(os.path.getsize(p) > 0 for p in paths)
    with pytest.raises(ValueError):
        C.save_fig(fig, "Bad Name")
    plt.close(fig)


def test_palette_fixed_and_distinct():
    assert len(set(C.MODEL_COLOR.values())) == 5 and set(C.MODEL_COLOR) == set(C.MODELS)
    assert "#F0E442" not in C.MODEL_COLOR.values()
