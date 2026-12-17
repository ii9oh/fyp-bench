import json

from bench import parity


def runner_row(item_id, text, pt, ot):
    return {"item_id": item_id, "output_text": text, "prompt_tokens": pt, "output_tokens": ot, "correct": 1}


def cli_row(item_id, text, pt, ot, as_string=False):
    resp = {"choices": [{"message": {"role": "assistant", "content": text}, "finish_reason": "stop"}],
            "timings": {"prompt_n": pt, "predicted_n": ot}, "usage": {"prompt_tokens": -1}}
    return {"item_id": item_id, "status": 200, "response": json.dumps(resp) if as_string else resp}


def write(path, rows):
    path.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows), encoding="utf-8")
    return str(path)


DATA = [("mmlu-1", "B", 92, 2), ("gsm8k-1", "Step 1.\nFinal answer: 18", 130, 40), ("mgsm-bn-0", "উত্তর ১৮", 150, 60)]


def test_runner_vs_engine_cli_identical(tmp_path, capsys):
    a = write(tmp_path / "a.jsonl", [runner_row(*d) for d in DATA])
    b = write(tmp_path / "b.jsonl", [cli_row(*d, as_string=i == 1) for i, d in enumerate(DATA)])
    assert parity.main([a, b]) == 0
    out = capsys.readouterr().out
    assert "identical text:   3/3 (100.0%)" in out and "100% IDENTICAL" in out


def test_text_divergence_reported_with_position(tmp_path, capsys):
    a = write(tmp_path / "a.jsonl", [runner_row(*d) for d in DATA])
    changed = [list(d) for d in DATA]
    changed[1][1] = "Step 1.\nFinal answer: 19"
    changed[1][3] = 41
    b = write(tmp_path / "b.jsonl", [cli_row(*d) for d in changed])
    assert parity.main([a, b]) == 1
    out = capsys.readouterr().out
    assert "identical text:   2/3 (66.7%)" in out and "identical tokens: 2/3 (66.7%)" in out
    assert "gsm8k-1" in out and "text differs at char 23" in out and "NOT IDENTICAL" in out


def test_token_only_divergence(tmp_path, capsys):
    a = write(tmp_path / "a.jsonl", [runner_row(*d) for d in DATA])
    b = write(tmp_path / "b.jsonl", [runner_row(d[0], d[1], d[2] + 1, d[3]) for d in DATA])
    assert parity.main([a, b]) == 1
    assert "identical text:   3/3 (100.0%)" in capsys.readouterr().out


def test_missing_items_fail(tmp_path, capsys):
    a = write(tmp_path / "a.jsonl", [runner_row(*d) for d in DATA])
    b = write(tmp_path / "b.jsonl", [runner_row(*d) for d in DATA[:2]])
    assert parity.main([a, b]) == 1
    assert "only in A: mgsm-bn-0" in capsys.readouterr().out


def test_error_response_never_identical(tmp_path):
    err = {"item_id": "mmlu-1", "response": {"error": {"message": "boom"}}}
    a = write(tmp_path / "a.jsonl", [err])
    b = write(tmp_path / "b.jsonl", [err])
    assert parity.main([a, b]) == 1


def test_null_content_matches_runner_empty_text(tmp_path):
    a = write(tmp_path / "a.jsonl", [runner_row("mmlu-1", "", 92, 0)])
    b = write(tmp_path / "b.jsonl", [cli_row("mmlu-1", None, 92, 0)])
    assert parity.main([a, b]) == 0


def test_first_diff():
    assert parity.first_diff("abc", "abd") == 2
    assert parity.first_diff("ab", "abc") == 2
    assert parity.first_diff("", "x") == 0
