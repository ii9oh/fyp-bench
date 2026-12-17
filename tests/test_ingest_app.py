import json
import subprocess
import sys

import pytest

from bench import ingest_app, runner
from bench.ingest_app import REQUIRED_KEYS
from bench.jsonl import nonempty_lines

RUN_ID = "20261020-101500-android-llama-3.2-1b-instruct-Q4_K_M"
MONITOR = {"peak_rss_mb": 900.0, "rss_anon_mb": 700.0, "energy_j": 3.5, "energy_j_current_integral": 3.4,
           "charge_uah_start": 1000, "charge_uah_end": 900, "thermal_start": 0, "thermal_end": 1,
           "battery_pct_start": 80, "battery_pct_end": 80, "battery_temp_c_start": 30.0,
           "battery_temp_c_end": 31.0, "low_power_mode": None, "usb_powered": False, "n_samples": 4}


def pick_items():
    mmlu = runner.load_items("mmlu", 2)
    gsm = runner.load_items("gsm8k", 1)
    mgsm = runner.load_items("mgsm", 1, ["bn"])
    return mmlu + gsm + mgsm


def app_row(item, text):
    row = {k: None for k in REQUIRED_KEYS}
    row.update(run_id=RUN_ID, timestamp="2026-10-20T10:15:00Z", platform="android", device="OUKITEL C51",
               os_version="14", runtime="llama.cpp", runtime_build="b1-5e03bdd", model="llama-3.2-1b-instruct",
               method="gguf", variant="Q4_K_M", bits=4, quant_file_sha256="ab" * 32, benchmark=item["benchmark"],
               capability=item["capability"], language=item["language"], item_id=item["item_id"],
               output_text=text, finish_reason="stop", prompt_tokens=100, output_tokens=5, ttft_ms=200.0,
               prefill_tps=500.0, decode_tps=10.0, wall_s=1.2, notes="", request_id="abcd1234")
    row.update(MONITOR)
    return row


@pytest.fixture
def run(tmp_path):
    items = pick_items()
    texts = [items[0]["gold"], "Z", f"Final answer: {items[2]['gold']}", "Final answer: ১"]
    inbox, req = tmp_path / "inbox", tmp_path / "requests"
    inbox.mkdir()
    req.mkdir()
    (req / "smoke.jsonl").write_text("".join(json.dumps({"item_id": it["item_id"]}) + "\n" for it in items))
    rows = [app_row(it, t) for it, t in zip(items, texts)]
    path = inbox / f"{RUN_ID}.jsonl"
    path.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows), encoding="utf-8")
    meta = {"run_id": RUN_ID, "job": {"job_id": "llama-3.2-1b-instruct__Q4_K_M", "requests": "smoke.jsonl"}}
    (inbox / f"{RUN_ID}.meta.json").write_text(json.dumps(meta))
    (inbox / f"{RUN_ID}.samples.jsonl").write_text('{"t_ns": 1}\n')
    return {"path": path, "items": items, "rows": rows, "req": req, "raw": tmp_path / "raw"}


def ingest(run, *extra):
    return ingest_app.main([str(run["path"]), "--out-dir", str(run["raw"]), "--requests-dir", str(run["req"]), *extra])


def read_out(run):
    text = (run["raw"] / f"{RUN_ID}.jsonl").read_text(encoding="utf-8")
    return [json.loads(line) for _, line in nonempty_lines(text)]


def test_ingest_scores_like_runner(run):
    assert ingest(run) == 0
    out = read_out(run)
    assert [r["item_id"] for r in out] == [it["item_id"] for it in run["items"]]
    assert [r["correct"] for r in out] == [1, 0, 1, 0]
    assert out[0]["parsed_answer"] == run["items"][0]["gold"] and out[1]["parsed_answer"] is None
    assert out[2]["parsed_answer"] == float(run["items"][2]["gold"])
    assert all(r["gold"] == it["gold"] for r, it in zip(out, run["items"]))
    keys = list(out[0])
    i = keys.index("output_text")
    assert keys[i + 1:i + 4] == ["parsed_answer", "gold", "correct"] and keys[i + 4] == "finish_reason"
    assert out[0]["energy_j"] == 3.5 and out[0]["n_samples"] == 4


def test_summarize_reads_ingested_output(run):
    assert ingest(run) == 0
    res = subprocess.run([sys.executable, "-m", "bench.summarize", str(run["raw"] / f"{RUN_ID}.jsonl")],
                         capture_output=True, text=True, cwd=runner.ROOT)
    assert res.returncode == 0, res.stderr
    assert "android" in res.stdout and "mmlu" in res.stdout and "mgsm-bn" in res.stdout


def test_refuses_overwrite_without_force(run, capsys):
    assert ingest(run) == 0
    assert ingest(run) == 1
    assert "--force" in capsys.readouterr().err
    assert ingest(run, "--force") == 0


def test_missing_meta_rejected(run, capsys):
    (run["path"].parent / f"{RUN_ID}.meta.json").unlink()
    assert ingest(run) == 1
    assert "meta" in capsys.readouterr().err
    assert not run["raw"].exists() or not any(run["raw"].iterdir())


def test_incomplete_run_needs_allow_partial(run, capsys):
    run["path"].write_text("".join(json.dumps(r) + "\n" for r in run["rows"][:3]))
    assert ingest(run) == 1
    assert "3 rows, requests file has 4" in capsys.readouterr().err
    assert ingest(run, "--allow-partial") == 0
    assert len(read_out(run)) == 3


def test_more_rows_than_requests_rejected(run):
    (run["req"] / "smoke.jsonl").write_text('{"item_id": "x"}\n')
    assert ingest(run, "--allow-partial") == 1


@pytest.mark.parametrize("mutate, message", [
    (lambda rows: rows.append(dict(rows[0])), "duplicate item_id"),
    (lambda rows: rows[0].update(item_id="mmlu-nope"), "unknown item_id"),
    (lambda rows: rows[0].update(benchmark="arc_challenge"), "benchmark="),
    (lambda rows: rows[0].pop("wall_s"), "missing keys ['wall_s']"),
    (lambda rows: rows[1].update(run_id="other"), "run_ids in one file"),
])
def test_bad_rows_rejected(run, capsys, mutate, message):
    rows = [dict(r) for r in run["rows"]]
    mutate(rows)
    run["path"].write_text("".join(json.dumps(r) + "\n" for r in rows))
    assert ingest(run) == 1
    assert message in capsys.readouterr().err


def test_meta_run_id_must_match(run, capsys):
    (run["path"].parent / f"{RUN_ID}.meta.json").write_text(json.dumps({"run_id": "other"}))
    assert ingest(run) == 1
    assert "does not match" in capsys.readouterr().err


def test_unknown_expected_count_is_a_warning(run, capsys):
    (run["path"].parent / f"{RUN_ID}.meta.json").write_text(json.dumps({"run_id": RUN_ID}))
    (run["path"].parent / f"{RUN_ID}.samples.jsonl").unlink()
    assert ingest(run) == 0
    err = capsys.readouterr().err
    assert "expected item count unknown" in err and "samples.jsonl" in err


def write_rows(run, rows):
    run["path"].write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows), encoding="utf-8")


def write_meta(run, **fields):
    meta = {"run_id": RUN_ID, "status": "done", "charging_override": False,
            "job": {"job_id": "llama-3.2-1b-instruct__Q4_K_M", "model": "llama-3.2-1b-instruct", "method": "gguf",
                    "variant": "Q4_K_M", "sha256": "ab" * 32, "requests": "smoke.jsonl"}}
    for key, value in fields.items():
        if key in meta["job"]:
            meta["job"][key] = value
        else:
            meta[key] = value
    (run["path"].parent / f"{RUN_ID}.meta.json").write_text(json.dumps(meta))


def test_full_app_meta_ingests_and_marks_source(run, capsys):
    write_meta(run)
    assert ingest(run) == 0
    assert capsys.readouterr().err == ""
    assert {r["source"] for r in read_out(run)} == {"app"}


def test_output_with_unicode_line_separators_ingests(run):
    rows = [dict(r) for r in run["rows"]]
    rows[1]["output_text"] = "Z  \x85\x0b\x1c"
    write_rows(run, rows)
    assert ingest(run) == 0
    assert read_out(run)[1]["output_text"] == rows[1]["output_text"]


def test_same_count_but_different_item_ids_rejected(run, capsys):
    other = runner.load_items("mmlu", 10)[-1]["item_id"]
    ids = [it["item_id"] for it in run["items"]][:3] + [other]
    (run["req"] / "smoke.jsonl").write_text("".join(json.dumps({"item_id": i}) + "\n" for i in ids))
    assert ingest(run, "--allow-partial") == 1
    err = capsys.readouterr().err
    assert "not in requests file smoke.jsonl" in err and run["items"][3]["item_id"] in err


def test_partial_run_lists_missing_ids(run, capsys):
    write_rows(run, run["rows"][:2])
    assert ingest(run) == 1
    err = capsys.readouterr().err
    missing = [it["item_id"] for it in run["items"][2:]]
    assert "missing 2" in err and all(i in err for i in missing)
    assert ingest(run, "--allow-partial") == 0
    err = capsys.readouterr().err
    assert all(i in err for i in missing)


@pytest.mark.parametrize("field, value, message", [
    ("model", "qwen3.5-0.8b", "model='llama-3.2-1b-instruct', meta job model='qwen3.5-0.8b'"),
    ("method", "gguf-imatrix", "meta job method='gguf-imatrix'"),
    ("variant", "Q8_0", "meta job variant='Q8_0'"),
    ("sha256", "cd" * 32, "meta job sha256="),
])
def test_rows_must_match_meta_job(run, capsys, field, value, message):
    write_meta(run, **{field: value})
    assert ingest(run) == 1
    assert message in capsys.readouterr().err


@pytest.mark.parametrize("make_charging", [
    lambda run, rows: write_meta(run, charging_override=True),
    lambda run, rows: rows[2].update(notes="pilot; charging_override"),
    lambda run, rows: rows[0].update(usb_powered=True),
])
def test_test_mode_run_needs_allow_charging(run, capsys, make_charging):
    write_meta(run)
    rows = [dict(r) for r in run["rows"]]
    make_charging(run, rows)
    write_rows(run, rows)
    assert ingest(run) == 1
    assert "test-mode run, energy is not valid" in capsys.readouterr().err
    assert not run["raw"].exists() or not any(run["raw"].iterdir())
    assert ingest(run, "--allow-charging") == 0
    assert "energy is not valid" in capsys.readouterr().err


@pytest.mark.parametrize("status", ["cancelled", "running", "failed"])
def test_unfinished_status_is_a_warning(run, capsys, status):
    write_meta(run, status=status)
    assert ingest(run) == 0
    assert f"meta status is {status!r}" in capsys.readouterr().err


def test_inbox_glob_skips_samples_files(run, capsys):
    samples = run["path"].parent / f"{RUN_ID}.samples.jsonl"
    assert ingest_app.main([str(run["path"]), str(samples), "--out-dir", str(run["raw"]),
                            "--requests-dir", str(run["req"])]) == 0
    err = capsys.readouterr().err
    assert "skipping" in err and "ERROR" not in err
    assert len(read_out(run)) == 4


def test_samples_file_passed_to_ingest_is_not_a_results_file(run):
    with pytest.raises(ingest_app.IngestError, match="not a results file"):
        ingest_app.ingest(run["path"].parent / f"{RUN_ID}.samples.jsonl", {}, run["req"])


def test_normalise_provenance_maps_device_and_os():
    from bench.ingest_app import normalise_provenance
    row = normalise_provenance({"platform": "android", "device": "C51", "os_version": "14"})
    assert row["device"] == "OUKITEL C51" and row["device_raw"] == "C51"
    assert row["os_version"] == "Android 14" and row["os_version_raw"] == "14"
    ios = normalise_provenance({"platform": "ios", "device": "iPhone17,1", "os_version": "iOS 26.6.2"})
    assert ios["device"] == "iPhone 16 Pro" and "os_version_raw" not in ios
