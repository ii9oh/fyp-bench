import hashlib
import json
import sys

from bench import export_requests, runner
from bench.request_body import build_body, load_gen_cfg


def rows(lines):
    return [json.loads(line) for line in lines]


def test_limit_matches_runner_load_items():
    got = rows(export_requests.export_lines(limit=3))
    expected = [it for b in runner.ALL_BENCHMARKS for it in runner.load_items(b, 3)]
    assert len(got) == 30
    assert [r["item_id"] for r in got] == [it["item_id"] for it in expected]
    gen = load_gen_cfg()
    for r, it in zip(got, expected):
        assert r == {"item_id": it["item_id"], "benchmark": it["benchmark"], "capability": it["capability"],
                     "language": it["language"], "body": build_body(it, gen)}


def test_limit_is_first_n_for_plain_benchmarks():
    all_mmlu = runner.load_items("mmlu")
    got = rows(export_requests.export_lines(["mmlu"], limit=5))
    assert [r["item_id"] for r in got] == [it["item_id"] for it in all_mmlu[:5]]


def test_mgsm_limit_is_per_language_and_parallel():
    got = rows(export_requests.export_lines(["mgsm"], limit=2, languages=["en", "bn"]))
    assert len(got) == 4
    by_lang = {}
    for r in got:
        by_lang.setdefault(r["language"], []).append(r["item_id"].rsplit("-", 1)[1])
    assert set(by_lang) == {"en", "bn"} and by_lang["en"] == by_lang["bn"]


def test_no_limit_exports_everything():
    assert len(export_requests.export_lines(["gsm8k"])) == len(runner.load_items("gsm8k"))


def test_main_writes_file_and_prints_sha(tmp_path, monkeypatch, capsys):
    out = tmp_path / "requests" / "smoke.jsonl"
    monkeypatch.setattr(sys, "argv", ["export_requests", "--benchmarks", "gsm8k", "mmlu", "--limit", "2",
                                      "--chat-template-kwargs", '{"enable_thinking": false}', "--out", str(out)])
    export_requests.main()
    data = out.read_bytes()
    printed = capsys.readouterr().out
    assert "4 requests" in printed
    assert hashlib.sha256(data).hexdigest() in printed
    got = rows(data.decode().splitlines())
    # Flag order is kept, like runner.py.
    assert [r["benchmark"] for r in got] == ["gsm8k", "gsm8k", "mmlu", "mmlu"]
    assert got[0]["body"]["chat_template_kwargs"] == {"date_string": "26 Jul 2024", "enable_thinking": False}
    assert "grammar" in got[2]["body"] and "grammar" not in got[0]["body"]


def test_languages_filter_only_touches_mgsm():
    got = rows(export_requests.export_lines(limit=2, languages=["bn", "sw"]))
    counts = {}
    for r in got:
        counts[r["benchmark"]] = counts.get(r["benchmark"], 0) + 1
    assert counts == {"mmlu": 2, "arc_challenge": 2, "hellaswag": 2, "gsm8k": 2, "mgsm": 4}
    assert {r["language"] for r in got if r["benchmark"] == "mgsm"} == {"bn", "sw"}


def test_load_items_language_filter_is_mgsm_only():
    assert runner.load_items("gsm8k", 3, ["zh"]) == runner.load_items("gsm8k", 3)


def test_limit_zero_is_zero_items_not_everything():
    assert export_requests.export_lines(["mmlu", "mgsm"], limit=0) == []


def test_cli_rejects_limit_below_one(tmp_path, monkeypatch, capsys):
    import pytest
    for argv in (["export_requests", "--limit", "0", "--out", str(tmp_path / "x.jsonl")],
                 ["export_requests", "--limit", "-1", "--out", str(tmp_path / "x.jsonl")]):
        monkeypatch.setattr(sys, "argv", argv)
        with pytest.raises(SystemExit) as e:
            export_requests.main()
        assert e.value.code == 2
    assert "must be >= 1" in capsys.readouterr().err
    assert not (tmp_path / "x.jsonl").exists()
