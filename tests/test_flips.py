import json

import pytest

from bench import flips


def row(item_id, correct, text=None, benchmark="gsm8k", language="en", capability=None, **over):
    cap = capability or ("multilingual" if benchmark == "mgsm" else "math")
    r = {"item_id": item_id, "correct": correct, "output_text": text if text is not None else f"ans {correct}",
         "benchmark": benchmark, "language": language, "capability": cap, "platform": "mac",
         "device": "MacBook M1", "model": "m", "method": "gguf", "variant": "Q4_K_M", "bits": 4.0,
         "prompt_tokens": 10, "output_tokens": 5}
    r.update(over)
    return r


def write(tmp_path, name, rows, tail=""):
    path = tmp_path / name
    path.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows) + tail, encoding="utf-8")
    return str(path)


# ------------------------------------------------------------ McNemar and Wilson

def test_mcnemar_exact_values():
    assert flips.mcnemar_exact(0, 0) == 1.0
    assert flips.mcnemar_exact(5, 5) == 1.0
    assert flips.mcnemar_exact(1, 9) == pytest.approx(22 / 1024)
    assert flips.mcnemar_exact(9, 1) == pytest.approx(22 / 1024)
    assert flips.mcnemar_exact(0, 6) == pytest.approx(2 / 64)
    assert flips.mcnemar_exact(0, 5) == pytest.approx(2 / 32)


def test_mcnemar_matches_scipy_binomtest():
    scipy_stats = pytest.importorskip("scipy.stats")
    for b, c in [(3, 12), (79, 25), (41, 51), (63, 63), (30, 19), (0, 1), (200, 150)]:
        expected = scipy_stats.binomtest(b, b + c, 0.5).pvalue
        assert flips.mcnemar_exact(b, c) == pytest.approx(expected, rel=1e-9, abs=1e-300)


def test_mcnemar_large_counts_do_not_underflow():
    assert flips.mcnemar_exact(600, 600) == 1.0
    # 2 * 0.5**1500 is below the smallest double; the exact fraction rounds to 0.0, not an error.
    assert flips.mcnemar_exact(0, 1500) == 0.0
    assert 0.0 < flips.mcnemar_exact(500, 700) < 1e-6


def test_wilson_reference_values():
    lo, hi = flips.wilson(5, 10)
    assert lo == pytest.approx(0.2366, abs=1e-4) and hi == pytest.approx(0.7634, abs=1e-4)
    lo, hi = flips.wilson(0, 30)
    assert lo == pytest.approx(0.0, abs=1e-12) and hi == pytest.approx(0.1135, abs=1e-4)


def test_holm():
    assert flips.holm([0.01, 0.04, 0.03]) == pytest.approx([0.03, 0.06, 0.06])
    assert flips.holm([0.5]) == [0.5]


# ------------------------------------------------------------ pair statistics

def test_pair_stats_counts_and_rates():
    a = flips.Run.from_rows([row("1", 1, "x"), row("2", 1, "y"), row("3", 0, "z"), row("4", 0, "w")], "A")
    b = flips.Run.from_rows([row("1", 1, "x"), row("2", 0, "y2"), row("3", 1, "z2"), row("4", 0, "w")], "B")
    s = flips.compare(a, b, boot=500)[("all", "all")]
    assert s["n"] == 4 and s["k_a"] == 2 and s["k_b"] == 2
    assert s["a_only"] == 1 and s["b_only"] == 1 and s["flips"] == 2
    assert s["flip_rate"] == 0.5 and s["delta"] == 0.0
    assert s["text_flips"] == 2 and s["text_flip_rate"] == 0.5
    assert s["p"] == 1.0
    lo, hi = s["flip_ci"]
    assert 0.0 <= lo <= 0.5 <= hi <= 1.0


def test_truncation_counts():
    a = flips.Run.from_rows([row("1", 1, finish_reason="stop"), row("2", 1, finish_reason="stop"),
                             row("3", 0, finish_reason="length")], "A")
    b = flips.Run.from_rows([row("1", 0, finish_reason="length"), row("2", 0, finish_reason="stop"),
                             row("3", 0, finish_reason="length")], "B")
    s = flips.compare(a, b, boot=50)[("all", "all")]
    assert s["trunc_a"] == 1 and s["trunc_b"] == 2
    assert s["flips"] == 2 and s["flips_trunc"] == 1


def test_text_flip_without_correctness_flip():
    a = flips.Run.from_rows([row("1", 1, "The answer is 4")], "A")
    b = flips.Run.from_rows([row("1", 1, "Answer: 4")], "B")
    s = flips.compare(a, b, boot=100)[("all", "all")]
    assert s["flips"] == 0 and s["text_flips"] == 1


def test_zero_flips_use_wilson_not_degenerate_bootstrap():
    rows = [row(str(i), i % 2, f"t{i}") for i in range(30)]
    a, b = flips.Run.from_rows(rows, "A"), flips.Run.from_rows(rows, "B")
    s = flips.compare(a, b, boot=200)[("all", "all")]
    assert s["flips"] == 0 and s["text_flips"] == 0
    assert s["flip_ci"][1] == pytest.approx(0.1135, abs=1e-4)


def test_bootstrap_is_seeded_and_covers_mean():
    x = [1] * 30 + [0] * 70
    ci1 = flips.bootstrap_mean_ci(x, boot=1000, seed=1)
    ci2 = flips.bootstrap_mean_ci(x, boot=1000, seed=1)
    assert ci1 == ci2
    assert ci1[0] < 0.3 < ci1[1]
    assert ci1[0] == pytest.approx(0.21, abs=0.03) and ci1[1] == pytest.approx(0.39, abs=0.03)


def test_strata_breakdown_and_mgsm_languages():
    rows_a = [row("g1", 1), row("g2", 0),
              row("m-zh-1", 1, benchmark="mgsm", language="zh"), row("m-zh-2", 1, benchmark="mgsm", language="zh"),
              row("m-en-1", 0, benchmark="mgsm", language="en")]
    rows_b = [row("g1", 0), row("g2", 0),
              row("m-zh-1", 0, benchmark="mgsm", language="zh"), row("m-zh-2", 1, benchmark="mgsm", language="zh"),
              row("m-en-1", 1, benchmark="mgsm", language="en")]
    res = flips.compare(flips.Run.from_rows(rows_a, "A"), flips.Run.from_rows(rows_b, "B"), boot=50)
    assert res[("all", "all")]["n"] == 5
    assert res[("benchmark", "gsm8k")]["n"] == 2 and res[("benchmark", "gsm8k")]["a_only"] == 1
    # Capabilities that coincide with one benchmark are shown once, on the benchmark.
    assert ("capability", "multilingual") not in res and ("capability", "math") not in res
    assert res[("benchmark", "mgsm")]["n"] == 3 and res[("benchmark", "mgsm")]["name"] == "mgsm (= multilingual)"
    assert res[("mgsm_lang", "zh")]["a_only"] == 1 and res[("mgsm_lang", "zh")]["n"] == 2
    assert res[("mgsm_lang", "en")]["b_only"] == 1
    assert res[("mgsm_lang", "non-en")]["n"] == 2
    assert all("p_holm" in s for s in res.values())


# ------------------------------------------------------------ partial files

def test_partial_file_skips_incomplete_rows_and_compares_common_items(tmp_path):
    full = write(tmp_path, "mac-full.jsonl", [row(str(i), 1) for i in range(10)])
    partial = write(tmp_path, "mac-partial.jsonl",
                    [row(str(i), 1 if i != 2 else 0) for i in range(4)]
                    + [{"item_id": "9", "correct": None, "output_text": "x"}],
                    tail='{"item_id": "5", "correct": 1, "output_te')
    a, b = flips.load_runs([full, partial])
    assert a.n == 10 and b.n == 4
    assert b.n_incomplete == 2
    s = flips.compare(a, b, boot=50)[("all", "all")]
    assert s["n"] == 4 and s["a_only"] == 1 and s["b_only"] == 0


def test_duplicates_keep_first(tmp_path):
    path = write(tmp_path, "d.jsonl", [row("1", 1, "first"), row("1", 0, "second")])
    run = flips.Run(path)
    assert run.n == 1 and run.n_duplicate == 1 and run.rows["1"]["output_text"] == "first"


def test_no_common_items_gives_empty_result():
    a = flips.Run.from_rows([row("1", 1)], "A")
    b = flips.Run.from_rows([row("2", 1)], "B")
    assert flips.compare(a, b) == {}
    assert flips.flip_matrix([a, b]) == {}


def test_labels_for_app_files_and_collisions(tmp_path):
    d1, d2 = tmp_path / "x", tmp_path / "y"
    d1.mkdir(), d2.mkdir()
    p1 = write(d1, "20261128-074738-android-qwen3.5-2b-Q4_K_M-imml.jsonl", [row("1", 1)])
    p2 = write(d2, "20261128-074738-android-qwen3.5-2b-Q4_K_M-imml.jsonl", [row("1", 1)])
    r1, r2 = flips.load_runs([p1, p2])
    assert r1.label == "app-android-qwen3.5-2b-Q4_K_M-imml-1128-0747"
    assert r2.label == r1.label + "#2"
    assert flips.find_run([r1, r2], p2) is r2


# ------------------------------------------------------------ matrix, floor, bits

def test_flip_matrix_symmetric_with_min_common():
    a = flips.Run.from_rows([row(str(i), 1) for i in range(10)], "A")
    b = flips.Run.from_rows([row(str(i), int(i < 8)) for i in range(10)], "B")
    c = flips.Run.from_rows([row("0", 1)], "C")
    m = flips.flip_matrix([a, b, c], min_common=5)
    assert m[("A", "B")] == (0.2, 10) and m[("B", "A")] == (0.2, 10)
    assert ("A", "C") not in m


def test_floor_summary_flags_quant_above_floor():
    n = 200
    base1 = flips.Run.from_rows([row(str(i), int(i % 2 == 0), variant="F16") for i in range(n)], "F16-mac")
    # Same file on another platform: 2 of 200 items flip.
    base2 = flips.Run.from_rows([row(str(i), int(i % 2 == 0) ^ int(i < 2), variant="F16") for i in range(n)],
                                "F16-phone")
    # Quantized: 60 of 200 items flip, balanced so accuracy is unchanged.
    quant = flips.Run.from_rows([row(str(i), int(i % 2 == 0) ^ int(i < 60), variant="Q2_K") for i in range(n)],
                                "Q2_K")
    near = flips.Run.from_rows([row(str(i), int(i % 2 == 0) ^ int(i < 3), variant="Q8_0") for i in range(n)],
                               "Q8_0")
    floor, names, rows = flips.floor_summary([(base1, base2)], [(base1, quant), (base1, near)], boot=500)
    assert floor[("all", "all")]["flips"] == 2 and floor[("all", "all")]["n"] == n
    overall = {e["pair"][1]: e for e in rows if e["stratum"] == ("all", "all")}
    assert overall["Q2_K"]["verdict"] == "above floor"
    assert overall["Q2_K"]["stats"]["delta"] == 0.0  # flips without a net accuracy change
    assert overall["Q2_K"]["paired"]["quant_only"] == 58 and overall["Q2_K"]["paired"]["floor_only"] == 0
    assert overall["Q2_K"]["paired"]["p_holm"] < 0.05
    assert overall["Q2_K"]["paired"]["quant_rate"] == 0.3 and overall["Q2_K"]["paired"]["floor_rate"] == 0.01
    assert overall["Q2_K"]["ratio"] == pytest.approx(30.0)
    assert overall["Q8_0"]["verdict"] == "within floor"


def test_floor_verdict_small_floor_and_ci_rule():
    base1 = flips.Run.from_rows([row(str(i), 1) for i in range(5)], "a")
    base2 = flips.Run.from_rows([row(str(i), 1) for i in range(5)], "b")
    quant = flips.Run.from_rows([row(str(i), 0) for i in range(5)], "q")
    _, _, rows = flips.floor_summary([(base1, base2)], [(base1, quant)], boot=100, min_n=10)
    assert rows[0]["verdict"] == "floor n too small"
    # Disjoint items: no paired test, so the CI rule decides.
    f1 = flips.Run.from_rows([row(f"f{i}", 1) for i in range(100)], "f1")
    f2 = flips.Run.from_rows([row(f"f{i}", 1) for i in range(100)], "f2")
    qa = flips.Run.from_rows([row(f"q{i}", 1) for i in range(100)], "qa")
    qb = flips.Run.from_rows([row(f"q{i}", int(i >= 50)) for i in range(100)], "qb")
    _, _, rows = flips.floor_summary([(f1, f2)], [(qa, qb)], boot=200)
    assert "paired" not in rows[0] and rows[0]["verdict"] == "above floor (CI rule)"


def test_accuracy_table_uses_common_items_per_column():
    f16 = flips.Run.from_rows([row(str(i), 1, variant="F16", bits=16.0) for i in range(10)], "F16")
    q4 = flips.Run.from_rows([row(str(i), int(i < 3), variant="Q4_K_M", bits=4.0) for i in range(6)], "Q4")
    (model, (group, table)), = flips.accuracy_table([q4, f16]).items()
    assert [r.label for r in group] == ["F16", "Q4"]
    n, cells, name, partial = table[("all", "all")]
    assert n == 6 and cells["F16"] == (6, 6) and cells["Q4"] == (3, 6) and not partial


def test_accuracy_table_low_coverage_run_does_not_shrink_column():
    # A file still being written (3 of 20 items) must not reduce every other run to 3 items.
    f16 = flips.Run.from_rows([row(str(i), 1, variant="F16", bits=16.0) for i in range(20)], "F16")
    q4 = flips.Run.from_rows([row(str(i), int(i < 10), variant="Q4_K_M", bits=4.0) for i in range(20)], "Q4")
    q2 = flips.Run.from_rows([row(str(i), 0, variant="Q2_K", bits=2.0) for i in range(3)], "Q2")
    (_, (group, table)), = flips.accuracy_table([f16, q4, q2]).items()
    n, cells, _, partial = table[("all", "all")]
    assert n == 20 and cells["F16"] == (20, 20) and cells["Q4"] == (10, 20)
    assert partial == {"Q2"} and cells["Q2"] == (0, 3)  # scored on its own items, flagged
    text = flips.accuracy_section([f16, q4, q2], None)
    assert "(own n=3†)" in text and "below 50% of its items" in text
    # With the threshold off, the old behaviour (strict intersection) is kept.
    (_, (_, table0)), = flips.accuracy_table([f16, q4, q2], min_coverage=0.0).items()
    assert table0[("all", "all")][0] == 3 and not table0[("all", "all")][3]


def test_accuracy_table_disjoint_item_types_do_not_empty_the_all_column():
    maths = [row(str(i), 1) for i in range(10)]
    mc = [row(f"mmlu-{i}", 1, benchmark="mmlu", capability="knowledge") for i in range(10)]
    full = flips.Run.from_rows(maths + mc, "F16", ())
    maths_only = flips.Run.from_rows([dict(r, variant="Q2_K") for r in maths], "Q2", ())
    mc_only = flips.Run.from_rows([dict(r, variant="Q4_0") for r in mc], "Q4_0", ())
    (_, (_, table)), = flips.accuracy_table([mc_only, maths_only, full]).items()
    n, cells, _, partial = table[("all", "all")]
    # The strict intersection would be empty; here F16 and one half-coverage run share 10 items.
    assert n == 10 and cells["F16"] == (10, 10) and partial == {"Q4_0"} and cells["Q4_0"] == (10, 10)
    (_, (_, table)), = flips.accuracy_table([mc_only, maths_only, full], min_coverage=0.0).items()
    assert table[("all", "all")][0] == 0


def test_load_sizes_effective_bpw(tmp_path):
    p = tmp_path / "kld.csv"
    p.write_text("tag,text,size_mib\nQ4_K_M,en,1251\nQ4_K_M,zh,1251\n", encoding="utf-8")
    sizes = flips.load_sizes(str(p), model="m", f16_mib=3716.8)
    assert sizes[("m", "F16")] == 16.0
    assert sizes[("m", "Q4_K_M")] == pytest.approx(16 * 1251 / 3716.8)
    q4 = flips.Run.from_rows([row("1", 1, model="m")], "q4")
    other = flips.Run.from_rows([row("1", 1, model="other")], "other")
    assert flips.bits_of(q4, sizes) == (pytest.approx(16 * 1251 / 3716.8), 4.0)
    assert flips.bits_of(other, sizes) == (None, 4.0)  # sizes apply only to their own model


def test_merge_runs_joins_disjoint_files_of_one_gguf(tmp_path):
    maths = write(tmp_path, "mac-m-F16.jsonl", [row(str(i), 1, quant_file_sha256="aa") for i in range(5)])
    mc = write(tmp_path, "mac-m-F16-mc.jsonl",
               [row(f"mmlu-{i}", 0, benchmark="mmlu", capability="knowledge", quant_file_sha256="aa")
                for i in range(3)])
    repeat = write(tmp_path, "mac-m-F16-repeat.jsonl", [row(str(i), 1, quant_file_sha256="aa") for i in range(5)])
    other = write(tmp_path, "mac-m-Q4.jsonl", [row(str(i), 1, quant_file_sha256="bb") for i in range(5)])
    runs = flips.merge_runs(flips.load_runs([maths, mc, repeat, other]))
    assert [r.label for r in runs] == ["mac-m-F16", "mac-m-F16-repeat", "mac-m-Q4"]
    merged = runs[0]
    assert merged.n == 8 and merged.members == ["mac-m-F16", "mac-m-F16-mc"]
    assert flips.find_run(runs, "mac-m-F16-mc") is merged and flips.find_run(runs, mc) is merged


# ------------------------------------------------------------ CLI

def test_cli_report_end_to_end(tmp_path):
    f16 = write(tmp_path, "mac-m-F16.jsonl",
                [row(str(i), int(i % 3 != 0), variant="F16", bits=16.0, quant_file_sha256="aa") for i in range(40)])
    q4 = write(tmp_path, "mac-m-Q4_K_M.jsonl",
               [row(str(i), int(i % 4 != 0), variant="Q4_K_M", quant_file_sha256="bb") for i in range(30)])
    app = write(tmp_path, "20261201-111732-android-m-Q4_K_M.jsonl",
                [row(str(i), int(i % 4 != 0), variant="Q4_K_M", platform="android", source="app",
                     quant_file_sha256="bb") for i in range(12)])
    ref = write(tmp_path, "ref-android-m.jsonl",
                [row(str(i), int(i % 4 != 0), variant="Q4_K_M", platform="android", quant_file_sha256="bb")
                 for i in range(12)])
    out = tmp_path / "out" / "report.md"
    flips.main(["report", f16, q4, app, ref, "--baseline", f16, "--floor", f"platform={q4},ref-android-m",
                "--parity", f"app-android-m-Q4_K_M-1201-1117,{ref}", "--boot", "200", "--out", str(out)])
    text = out.read_text(encoding="utf-8")
    assert "## Paired comparisons against mac-m-F16" in text
    assert "### A = mac-m-F16, B = mac-m-Q4_K_M" in text
    assert "## Same-file pairs" in text and "identical" in text
    assert "## Noise floor: platform" in text
    assert "## Correctness-flip matrix" in text
    assert "| all | 30 |" in text  # F16 vs Q4 compared on the 30 common items only
