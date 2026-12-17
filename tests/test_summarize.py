import json

from bench import summarize


def row(**over):
    r = {"platform": "android", "device": "OUKITEL C51", "model": "llama-3.2-1b-instruct", "method": "gguf",
         "variant": "Q4_K_M", "benchmark": "mmlu", "language": "en", "correct": 1, "ttft_ms": 100.0,
         "decode_tps": 10.0, "wall_s": 1.0, "energy_j": 2.0, "usb_powered": False, "notes": ""}
    r.update(over)
    return r


def write(tmp_path, name, rows):
    path = tmp_path / name
    path.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows), encoding="utf-8")
    return str(path)


def test_method_device_and_source_are_separate_groups(tmp_path):
    a = write(tmp_path, "a.jsonl", [row(), row()])
    b = write(tmp_path, "b.jsonl", [row(method="gguf-imatrix", correct=0)])
    c = write(tmp_path, "c.jsonl", [row(device="Pixel 8")])
    d = write(tmp_path, "d.jsonl", [row(source="app")])
    groups = summarize.load_groups([a, b, c, d])
    assert len(groups) == 4
    assert len(groups[("runner", "android", "OUKITEL C51", "llama-3.2-1b-instruct", "gguf", "Q4_K_M", "mmlu")]) == 2
    assert ("runner", "android", "OUKITEL C51", "llama-3.2-1b-instruct", "gguf-imatrix", "Q4_K_M", "mmlu") in groups
    assert ("app", "android", "OUKITEL C51", "llama-3.2-1b-instruct", "gguf", "Q4_K_M", "mmlu") in groups


def test_energy_leaves_out_charging_rows():
    rows = [row(energy_j=2.0), row(energy_j=0.0, usb_powered=True), row(energy_j=9.0, notes="x; charging_override"),
            row(energy_j=4.0)]
    s = summarize.summary(rows)
    assert s["n"] == 4 and s["energy"] == 3.0 and s["energy_n"] == 2


def test_energy_dash_when_every_row_was_charging(tmp_path, capsys):
    path = write(tmp_path, "a.jsonl", [row(usb_powered=True, energy_j=0.0)])
    summarize.main([path])
    out = capsys.readouterr().out.splitlines()
    assert "gguf" in out[2] and "OUKITEL C51" in out[2]
    assert out[2].split()[-2:] == ["-", "0"]


def test_rows_with_unicode_line_separators_load(tmp_path):
    path = write(tmp_path, "a.jsonl", [row(output_text="a b c\x85d"), row()])
    assert sum(len(v) for v in summarize.load_groups([path]).values()) == 2
