"""Score result files written by the FYP Bench app and add them to results/raw/.

The app logs runner.py rows without parsed_answer/gold/correct (it never scores).
This re-scores every row with score.score() against data/items, inserts those three
keys where runner.py puts them, adds "source": "app", and writes
results/raw/<run_id>.jsonl, which summarize.py reads like any other run.

Checks: the <run_id>.meta.json sidecar exists, one run_id per file, no duplicate or
unknown item_ids, the item fields match data/items, every row's model/method/variant/
quant_file_sha256 matches the meta's job, and the rows' item_ids are exactly the ids in
the requests file named in the meta (`job.requests`): a subset with --allow-partial.
Test-mode runs (meta charging_override, a row noting charging_override, or a row with
usb_powered true) have no valid energy and are refused unless --allow-charging; a meta
status other than "done" is a warning.

Usage: python -m bench.ingest_app results/app_inbox/<run_id>.jsonl [...] [--force]
<run_id>.samples.jsonl files (so a *.jsonl glob of the inbox works) are skipped.
"""
import argparse
import json
import os
import sys
from pathlib import Path

from bench import score
from bench.jsonl import nonempty_lines

ROOT = Path(__file__).resolve().parent.parent

# Keys of a runner.py row before scoring (DESIGN §6.2); monitor fields are optional.
REQUIRED_KEYS = [
    "run_id", "timestamp", "platform", "device", "os_version", "runtime", "runtime_build",
    "model", "method", "variant", "bits", "quant_file_sha256", "benchmark", "capability",
    "language", "item_id", "output_text", "finish_reason", "prompt_tokens", "output_tokens",
    "ttft_ms", "prefill_tps", "decode_tps", "wall_s", "notes", "request_id",
]
SCORE_KEYS = ("parsed_answer", "gold", "correct")
SAMPLES_SUFFIX = ".samples.jsonl"
CHARGING_NOTE = "charging_override"
# Row key -> meta job key that must agree when the meta has it.
JOB_FIELDS = {"model": "model", "method": "method", "variant": "variant", "quant_file_sha256": "sha256"}


class IngestError(Exception):
    pass


def load_all_items(items_dir=ROOT / "data" / "items"):
    """item_id -> item, across every benchmark file."""
    items = {}
    for path in sorted(Path(items_dir).glob("*.jsonl")):
        for _, line in nonempty_lines(path.read_text(encoding="utf-8")):
            item = json.loads(line)
            items[item["item_id"]] = item
    return items


def meta_path(results_path):
    path = Path(results_path)
    return path.with_name(path.name[: -len(".jsonl")] + ".meta.json")


def meta_job(meta):
    job = meta.get("job") or meta.get("plan_job") or {}
    return job if isinstance(job, dict) else {}


def expected_ids(meta, requests_dir):
    """item_ids of the requests file named in the meta, in file order, or None if unknown."""
    name = meta_job(meta).get("requests")
    if not name:
        return None
    path = Path(requests_dir) / name
    if not path.exists():
        return None
    ids = []
    for n, line in nonempty_lines(path.read_text(encoding="utf-8")):
        try:
            ids.append(json.loads(line)["item_id"])
        except (json.JSONDecodeError, KeyError, TypeError):
            raise IngestError(f"{path}:{n}: not a requests line with an item_id") from None
    return ids


def expected_count(meta, requests_dir):
    """Number of requests the run should have, from the meta, or None if unknown."""
    ids = expected_ids(meta, requests_dir)
    return None if ids is None else len(ids)


def is_charging_row(row):
    """True if the row was measured on USB power or in test mode (energy not valid)."""
    notes = row.get("notes") or ""
    return row.get("usb_powered") is True or CHARGING_NOTE in str(notes)


def show_ids(ids, limit=10):
    ids = list(ids)
    more = f" ... (+{len(ids) - limit} more)" if len(ids) > limit else ""
    return ", ".join(map(str, ids[:limit])) + more


# The app reports raw hardware ids (Build.MODEL / hw.machine) and bare OS versions. Map
# them to the names the tethered runner.py runs used, so both sources group together.
DEVICE_NAMES = {"iPhone17,1": "iPhone 16 Pro", "C51": "OUKITEL C51"}
OS_PREFIX = {"android": "Android", "ios": "iOS"}


def normalise_provenance(row):
    """Copy of `row` with device/os_version in runner.py naming; raw values kept as *_raw."""
    out = dict(row)
    device = row.get("device")
    if device in DEVICE_NAMES:
        out["device_raw"], out["device"] = device, DEVICE_NAMES[device]
    prefix = OS_PREFIX.get(row.get("platform"))
    os_version = row.get("os_version")
    if prefix and os_version and not str(os_version).startswith(prefix):
        out["os_version_raw"], out["os_version"] = os_version, f"{prefix} {os_version}"
    return out


def scored_row(row, item):
    """`row` with parsed_answer, gold and correct inserted after output_text."""
    row = normalise_provenance(row)
    parsed, correct = score.score(item, row["output_text"] or "")
    out = {}
    for key, value in row.items():
        if key in SCORE_KEYS:
            continue
        out[key] = value
        if key == "output_text":
            out.update(parsed_answer=parsed, gold=item["gold"], correct=correct)
    out["source"] = "app"
    return out


def ingest(path, items, requests_dir=ROOT / "requests", allow_partial=False, allow_charging=False):
    """Validate and score one app results file. Returns (run_id, rows, warnings)."""
    path = Path(path)
    if path.name.endswith(SAMPLES_SUFFIX):
        raise IngestError(f"{path.name}: a raw samples file, not a results file")
    if not path.name.endswith(".jsonl"):
        raise IngestError(f"{path}: expected a .jsonl results file")
    mpath = meta_path(path)
    if not mpath.exists():
        raise IngestError(f"{path.name}: meta sidecar {mpath.name} is missing")
    meta = json.loads(mpath.read_text(encoding="utf-8"))
    if not isinstance(meta, dict):
        raise IngestError(f"{mpath.name}: not a JSON object")

    rows = []
    for n, line in nonempty_lines(path.read_text(encoding="utf-8")):
        try:
            rows.append(json.loads(line))
        except json.JSONDecodeError as e:
            raise IngestError(f"{path.name}:{n}: invalid JSON ({e})") from None
    if not rows:
        raise IngestError(f"{path.name}: no rows")

    run_ids = {r.get("run_id") for r in rows}
    if len(run_ids) != 1:
        raise IngestError(f"{path.name}: {len(run_ids)} run_ids in one file: {sorted(map(str, run_ids))}")
    run_id = run_ids.pop()
    if not run_id or path.name != f"{run_id}.jsonl":
        raise IngestError(f"{path.name}: file name does not match run_id {run_id!r}")
    if meta.get("run_id") not in (None, run_id):
        raise IngestError(f"{mpath.name}: run_id {meta['run_id']!r} does not match {run_id!r}")

    job = meta_job(meta)
    seen, out = set(), []
    for n, row in enumerate(rows, 1):
        missing = [k for k in REQUIRED_KEYS if k not in row]
        if missing:
            raise IngestError(f"{path.name} row {n}: missing keys {missing}")
        for row_key, job_key in JOB_FIELDS.items():
            if job.get(job_key) is not None and row[row_key] != job[job_key]:
                raise IngestError(f"{path.name} row {n}: {row_key}={row[row_key]!r}, "
                                  f"meta job {job_key}={job[job_key]!r}")
        item_id = row["item_id"]
        if item_id in seen:
            raise IngestError(f"{path.name}: duplicate item_id {item_id}")
        seen.add(item_id)
        item = items.get(item_id)
        if item is None:
            raise IngestError(f"{path.name}: unknown item_id {item_id}")
        for key in ("benchmark", "capability", "language"):
            if row[key] != item[key]:
                raise IngestError(f"{path.name}: {item_id} {key}={row[key]!r}, data/items says {item[key]!r}")
        out.append(scored_row(row, item))

    warnings = []
    charging = [r["item_id"] for r in rows if is_charging_row(r)]
    if meta.get("charging_override") is True or charging:
        why = "meta charging_override" if meta.get("charging_override") is True else ""
        if charging:
            why += ("; " if why else "") + f"{len(charging)} row(s) charging/usb_powered"
        msg = f"{path.name}: test-mode run, energy is not valid ({why})"
        if not allow_charging:
            raise IngestError(msg + "; --allow-charging to ingest anyway (summarize leaves its energy out)")
        warnings.append(msg)
    status = meta.get("status")
    if status is not None and status != "done":
        warnings.append(f"{path.name}: meta status is {status!r}, not 'done'")

    expected = expected_ids(meta, requests_dir)
    if expected is None:
        warnings.append(f"{path.name}: expected item count unknown (meta has no job.requests file in {requests_dir})")
    else:
        req_name = job.get("requests")
        wanted = set(expected)
        extra = [r["item_id"] for r in out if r["item_id"] not in wanted]
        if extra:
            raise IngestError(f"{path.name}: {len(extra)} item_id(s) not in requests file {req_name}: {show_ids(extra)}")
        missing = [i for i in expected if i not in seen]
        if missing:
            msg = (f"{path.name}: {len(out)} rows, requests file has {len(expected)}; "
                   f"missing {len(missing)}: {show_ids(missing)}")
            if not allow_partial:
                raise IngestError(msg + " (incomplete run; --allow-partial to ingest anyway)")
            warnings.append(msg + " (partial)")
    if not path.with_name(f"{run_id}.samples.jsonl").exists():
        warnings.append(f"{path.name}: no {run_id}.samples.jsonl (raw metric samples)")
    return run_id, out, warnings


def write_rows(rows, out_path, force=False):
    out_path = Path(out_path)
    if out_path.exists() and not force:
        raise IngestError(f"{out_path} exists (use --force to overwrite)")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    tmp = out_path.with_name(out_path.name + ".tmp")
    tmp.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows), encoding="utf-8")
    os.replace(tmp, out_path)


def main(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument("files", nargs="+", help="app results files: <run_id>.jsonl (meta sidecar alongside)")
    p.add_argument("--out-dir", default=ROOT / "results" / "raw")
    p.add_argument("--items-dir", default=ROOT / "data" / "items")
    p.add_argument("--requests-dir", default=ROOT / "requests", help="where the plan's requests files live")
    p.add_argument("--allow-partial", action="store_true", help="ingest runs with fewer rows than requests")
    p.add_argument("--allow-charging", action="store_true",
                   help="ingest test-mode (charging) runs; their energy is still not valid")
    p.add_argument("--force", action="store_true", help="overwrite existing results/raw files")
    args = p.parse_args(argv)

    items = load_all_items(args.items_dir)
    failed = 0
    for path in args.files:
        if Path(path).name.endswith(SAMPLES_SUFFIX):
            print(f"skipping {Path(path).name} (raw samples, read alongside its results file)", file=sys.stderr)
            continue
        try:
            run_id, rows, warnings = ingest(path, items, args.requests_dir, args.allow_partial, args.allow_charging)
            out = Path(args.out_dir) / f"{run_id}.jsonl"
            write_rows(rows, out, args.force)
        except (IngestError, OSError, json.JSONDecodeError) as e:
            print(f"ERROR {e}", file=sys.stderr)
            failed += 1
            continue
        for w in warnings:
            print(f"warning: {w}", file=sys.stderr)
        acc = sum(r["correct"] for r in rows) / len(rows)
        print(f"{Path(path).name}: {len(rows)} rows, accuracy {acc:.1%} -> {out}")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
