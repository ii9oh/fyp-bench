#!/usr/bin/env python3
"""RQ4 sampling and blinding (pre-registered in results/analysis/rq4/RQ4_PROTOCOL.md, 2026-12-10).

Run from fyp-bench/ with ~/myenv/bin/python3 scripts/analysis/rq4/sample.py

Read-only over results/quant/acc/ and data/items/ (through scripts/analysis/final/common.py, the verified W1
loader). Writes ONLY inside results/analysis/rq4/. Never runs a model, llama.cpp binary, adb, xcrun or flutter.

Design (see the protocol, section 5):
- Outputs: chain-of-thought maths outputs (GSM8K + MGSM) of the Mac accuracy runs, versions anchor, Q4_K_M (stock),
  Q4_K_M-imml and Q2_K-imml, for all five models, restricted to the 210-item common maths subset (MATH210).
- Items per model: 48 = 12 GSM8K + 6 per MGSM language (en, zh, ja, th, bn, sw). The same items are used for all
  four versions of a model (paired). Cells where a version has no output (Qwen3.5 4B anchor: th, bn, sw) are
  recorded as missing, never substituted.
- Within each (model, cell), items are split into sub-strata by their automatic-score pattern across the
  versions available in that cell (all correct / all wrong / mixed) crossed with 'any output capped at 512 tokens'
  (yes / no). Allocation: proportional (largest remainder) with at least one item from every non-empty sub-stratum.
  Items are chosen inside a sub-stratum by rank of sha256(SEED | model | item_id). Design weight = N_h / n_h.
- Judge 2 subset: 25 % of the outputs, stratified by model × version × auto-correct × capped (largest remainder),
  ranked by sha256(SEED | 'j2' | model | version | item_id).
- Researcher subset: 80 outputs, drawn from the judge-2 subset where possible: per model × version, one output in
  each slot (English | non-English) × (auto-correct | auto-wrong).
- Blinding: oid = 'o' + sha256(salt | model | version | item_id)[:12]. The salt is random (secrets), stored only in
  results/analysis/rq4/private/key.jsonl, and reused when the key already exists (so a re-run is idempotent).
  Presentation order = rank of sha256(salt | order-tag | oid); it cannot be reproduced without the salt.

Guard: refuses to run if any judge output already exists (results/analysis/rq4/judge1|judge2/*.jsonl), unless
--force is given, so the sample cannot silently change after judging has started.
"""
import argparse
import collections
import csv
import datetime
import glob
import hashlib
import json
import math
import os
import secrets
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, "..", "..", ".."))  # fyp-bench/
sys.path.insert(0, os.path.join(ROOT, "scripts", "analysis", "final"))
sys.path.insert(0, ROOT)

import common as C  # noqa: E402  verified W1 loader (read-only use)
from bench import prompts as P  # noqa: E402  the exact instructions the runner sent

OUT = os.path.join(ROOT, "results", "analysis", "rq4")
PRIVATE = os.path.join(OUT, "private")
KEY = os.path.join(PRIVATE, "key.jsonl")

SEED = 20261210
VERSIONS = ["ANCHOR", "Q4_K_M", "Q4_K_M-imml", "Q2_K-imml"]  # ANCHOR resolved per model from common.ANCHOR
CELLS = [("gsm8k", "en")] + [("mgsm", l) for l in C.LANGS]
N_PER_CELL = {"gsm8k": 12, "mgsm": 6}
J2_FRACTION = 0.25
RESEARCHER_N_PER_CELL = 4  # per model × version; 20 cells × 4 = 80
BATCH_TARGET = 40
SUBSTRATA = [(p, k) for p in ("all_correct", "mixed", "all_wrong") for k in ("capped", "not_capped")]


def h(*parts):
    return hashlib.sha256("|".join(str(p) for p in parts).encode("utf-8")).hexdigest()


def safe_path(path):
    ap = os.path.abspath(path)
    if not ap.startswith(OUT + os.sep):
        raise RuntimeError(f"refusing to write outside {OUT}: {ap}")
    return ap


def write_jsonl(path, rows):
    with open(safe_path(path), "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")


def cell_of(item):
    return (item["benchmark"], item.get("language") or "en")


def largest_remainder(sizes, total, minimum=None):
    """Allocate `total` across strata proportionally to sizes (dict key -> N_h), integer, sum == total,
    0 <= n_h <= N_h. With minimum=1, every non-empty stratum gets at least 1 (requires total >= #non-empty).
    Ties are broken by the dict order of `sizes` (fixed, deterministic)."""
    keys = [k for k in sizes if sizes[k] > 0]
    N = sum(sizes[k] for k in keys)
    if total > N:
        raise ValueError(f"cannot draw {total} from {N}")
    q = {k: total * sizes[k] / N for k in keys}
    alloc = {k: min(sizes[k], math.floor(q[k])) for k in keys}
    if minimum:
        if total < len(keys) * minimum:
            raise ValueError("total smaller than the minimum allocation")
        for k in keys:
            alloc[k] = max(alloc[k], minimum)
    while sum(alloc.values()) > total:  # remove from the most over-allocated stratum that can lose one
        cand = [k for k in keys if alloc[k] > (minimum or 0)]
        k = max(cand, key=lambda k: (alloc[k] - q[k], -keys.index(k)))
        alloc[k] -= 1
    while sum(alloc.values()) < total:  # add to the most under-allocated stratum that still has room
        cand = [k for k in keys if alloc[k] < sizes[k]]
        k = max(cand, key=lambda k: (q[k] - alloc[k], -keys.index(k)))
        alloc[k] += 1
    return {k: alloc.get(k, 0) for k in sizes}


def version_label(model, v):
    return C.ANCHOR[model] if v == "ANCHOR" else v


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--force", action="store_true", help="re-sample even though judge outputs exist")
    args = ap.parse_args()
    existing = glob.glob(os.path.join(OUT, "judge1", "*.jsonl")) + glob.glob(os.path.join(OUT, "judge2", "*.jsonl"))
    if existing and not args.force:
        sys.exit(f"judge outputs already exist ({len(existing)} files); refusing to re-sample without --force")

    items = C.items()
    m210 = C.item_sets()["MATH210"]
    checks = []

    # ---------------------------------------------------------------- population per model and cell
    design = []  # one row per (model, cell, sub-stratum)
    selected = []  # (model, item_id, cell, substratum, N_h, n_h)
    outputs = []
    for model in C.MODELS:
        runs = {v: C.get_run(model, version_label(model, v)) for v in VERSIONS}
        for v, r in runs.items():
            ids = [i for i in r.ids() if i in m210]
            n_chk, bad = C.rescore_check({i: r.rows[i] for i in ids})
            meta_bad = C.metadata_check({i: r.rows[i] for i in ids})
            if bad or meta_bad:
                raise RuntimeError(f"{model} {v}: re-score mismatches {bad[:5]} metadata mismatches {meta_bad[:5]}")
            checks.append(dict(model=model, version=version_label(model, v), files=r.files, n_math210=len(ids),
                               rescore_checked=n_chk, rescore_mismatch=0, metadata_mismatch=0))
        for cell in CELLS:
            cell_ids = [i for i in m210 if cell_of(items[i]) == cell]
            avail = [v for v in VERSIONS if any(i in runs[v].rows for i in cell_ids)]
            pool = sorted((i for i in cell_ids if all(i in runs[v].rows for v in avail)),
                          key=C.item_order().__getitem__)
            missing = [v for v in VERSIONS if v not in avail]
            dropped = [i for i in cell_ids if i not in pool]
            sub = collections.OrderedDict((s, []) for s in SUBSTRATA)
            for i in pool:
                ys = [int(runs[v].rows[i]["correct"]) for v in avail]
                pat = "all_correct" if all(ys) else ("all_wrong" if not any(ys) else "mixed")
                cap = "capped" if any(C.is_capped(runs[v].rows[i]) for v in avail) else "not_capped"
                sub[(pat, cap)].append(i)
            alloc = largest_remainder({s: len(v) for s, v in sub.items()}, N_PER_CELL[cell[0]], minimum=1)
            for s, members in sub.items():
                n_h = alloc[s]
                ranked = sorted(members, key=lambda i: h(SEED, model, i))
                chosen = ranked[:n_h]
                design.append(dict(model=model, benchmark=cell[0], language=cell[1], pattern=s[0], capped=s[1],
                                   N_h=len(members), n_h=n_h, weight=(len(members) / n_h if n_h else None),
                                   versions=";".join(version_label(model, v) for v in avail),
                                   missing_versions=";".join(version_label(model, v) for v in missing),
                                   pool=len(pool), cell_items=len(cell_ids), dropped_incomplete=len(dropped)))
                for i in chosen:
                    selected.append((model, i, cell, s, len(members), n_h))
                    for v in avail:
                        row = runs[v].rows[i]
                        outputs.append(dict(model=model, version=version_label(model, v), item_id=i,
                                            benchmark=cell[0], language=cell[1], substratum=f"{s[0]}|{s[1]}",
                                            N_h=len(members), n_h=n_h, weight=len(members) / n_h,
                                            auto_correct=int(row["correct"]),
                                            auto_strict=C.score_row(row, "strict"),
                                            auto_capped_wrong=C.score_row(row, "capped_wrong"),
                                            capped=int(C.is_capped(row)),
                                            final_marker=int(C.has_final_marker(row.get("output_text"))),
                                            parsed_answer=row.get("parsed_answer"), gold=items[i]["gold"],
                                            output_tokens=row.get("output_tokens"),
                                            source_file=[f for f in runs[v].files if not f.endswith("-mc.jsonl")][0],
                                            run_id=row.get("run_id"), sha256=row.get("quant_file_sha256"),
                                            _text=row["output_text"]))
                    # record missing cells explicitly (never substituted)
                    for v in missing:
                        outputs.append(dict(model=model, version=version_label(model, v), item_id=i,
                                            benchmark=cell[0], language=cell[1], substratum=f"{s[0]}|{s[1]}",
                                            N_h=len(members), n_h=n_h, weight=len(members) / n_h,
                                            missing=True, reason="no output: run did not reach this item"))

    present = [o for o in outputs if not o.get("missing")]
    missing_rows = [o for o in outputs if o.get("missing")]

    # ---------------------------------------------------------------- salt and opaque ids
    salt, created = None, datetime.date.today().isoformat()
    if os.path.exists(KEY):
        with open(KEY, encoding="utf-8") as f:
            first = json.loads(f.readline())
            salt = first.get("_salt")
            created = first.get("created", created)  # keep the original date so a re-run is byte-identical
    if not salt:
        salt = secrets.token_hex(16)
    for o in present:
        o["oid"] = "o" + h(salt, o["model"], o["version"], o["item_id"])[:12]
    if len({o["oid"] for o in present}) != len(present):
        raise RuntimeError("oid collision")

    # ---------------------------------------------------------------- judge-2 subset (25 %)
    strata = collections.OrderedDict()
    for o in present:
        strata.setdefault((o["model"], o["version"], o["auto_correct"], o["capped"]), []).append(o)
    j2_total = round(J2_FRACTION * len(present))
    j2_alloc = largest_remainder({k: len(v) for k, v in strata.items()}, j2_total)
    j2 = set()
    for k, members in strata.items():
        ranked = sorted(members, key=lambda o: h(SEED, "j2", o["model"], o["version"], o["item_id"]))
        j2.update(o["oid"] for o in ranked[:j2_alloc[k]])

    # ---------------------------------------------------------------- researcher subset (80)
    res = []
    by_cell = collections.OrderedDict()
    for o in present:
        by_cell.setdefault((o["model"], o["version"]), []).append(o)
    for (model, version), members in by_cell.items():
        ranked = sorted(members, key=lambda o: h(SEED, "res", model, version, o["item_id"]))
        used = set()
        for eng in (True, False):
            for ac in (1, 0):
                def ok(o):
                    return o["oid"] not in used and (o["language"] == "en") == eng and o["auto_correct"] == ac
                pick = (next((o for o in ranked if ok(o) and o["oid"] in j2), None)
                        or next((o for o in ranked if ok(o)), None)
                        or next((o for o in ranked if o["oid"] not in used and (o["language"] == "en") == eng), None)
                        or next((o for o in ranked if o["oid"] not in used), None))
                used.add(pick["oid"])
                res.append(pick)
    res_ids = {o["oid"] for o in res}

    for o in present:
        o["in_judge2"] = int(o["oid"] in j2)
        o["in_researcher"] = int(o["oid"] in res_ids)

    # ---------------------------------------------------------------- write blinded files
    def order(rows, tag):
        return sorted(rows, key=lambda o: h(salt, tag, o["oid"]))

    def blinded(o):
        it = items[o["item_id"]]
        return dict(oid=o["oid"], question=it["question"], reference_answer=it["gold"], language=o["language"],
                    instruction=(P.MGSM_INSTRUCTION if o["benchmark"] == "mgsm" else P.COT_INSTRUCTION),
                    model_output=o["_text"])

    def chunks(rows):
        nb = math.ceil(len(rows) / BATCH_TARGET)
        base, extra = divmod(len(rows), nb)
        out, s = [], 0
        for b in range(nb):
            e = s + base + (1 if b < extra else 0)
            out.append(rows[s:e])
            s = e
        return out

    for d in ("batches", "batches2"):
        os.makedirs(os.path.join(OUT, d), exist_ok=True)
        for p in glob.glob(os.path.join(OUT, d, "*.jsonl")):
            os.remove(safe_path(p))
    b1 = chunks(order(present, "order-judge1"))
    b1_paths = []
    for n, rows in enumerate(b1, 1):
        p = os.path.join(OUT, "batches", f"batch_{n:02d}.jsonl")
        write_jsonl(p, [blinded(o) for o in rows])
        b1_paths.append(p)
        for o in rows:
            o["batch1"] = f"batch_{n:02d}"
    b2 = chunks(order([o for o in present if o["in_judge2"]], "order-judge2"))
    b2_paths = []
    for n, rows in enumerate(b2, 1):
        p = os.path.join(OUT, "batches2", f"b2_{n:02d}.jsonl")
        write_jsonl(p, [blinded(o) for o in rows])
        b2_paths.append(p)
        for o in rows:
            o["batch2"] = f"b2_{n:02d}"

    sheet = os.path.join(OUT, "researcher_sheet.csv")
    with open(safe_path(sheet), "w", encoding="utf-8-sig", newline="") as f:  # BOM so Excel shows all scripts
        w = csv.writer(f, quoting=csv.QUOTE_ALL)
        w.writerow(["oid", "language", "question", "reference", "output", "correctness", "fluency", "skip", "comment"])
        for o in order(res, "order-researcher"):
            b = blinded(o)
            w.writerow([b["oid"], b["language"], b["question"], b["reference_answer"], b["model_output"],
                        "", "", "", ""])

    # ---------------------------------------------------------------- private key (unblinding) — never shown to judges
    os.makedirs(PRIVATE, exist_ok=True)
    header = dict(_salt=salt, _note="PRIVATE. Do not show to any judge or open before all scoring is finished.",
                  created=created, seed=SEED, script="scripts/analysis/rq4/sample.py")
    key_rows = [header]
    for o in present:
        k = {x: y for x, y in o.items() if x != "_text"}
        k["output_sha256"] = hashlib.sha256(o["_text"].encode("utf-8")).hexdigest()
        key_rows.append(k)
    for o in missing_rows:
        key_rows.append(dict(o, oid=None))
    write_jsonl(KEY, key_rows)

    # ---------------------------------------------------------------- public design files (no oid → version mapping)
    with open(safe_path(os.path.join(OUT, "sampling_design.csv")), "w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(design[0]))
        w.writeheader()
        w.writerows(design)

    def counts(rows, keyf):
        c = collections.Counter(keyf(o) for o in rows)
        return {"|".join(map(str, k)) if isinstance(k, tuple) else str(k): v for k, v in sorted(c.items())}

    def sha(p):
        return hashlib.sha256(open(p, "rb").read()).hexdigest()

    manifest = dict(
        created=created, seed=SEED, script="scripts/analysis/rq4/sample.py",
        protocol="results/analysis/rq4/RQ4_PROTOCOL.md",
        protocol_sha256=sha(os.path.join(OUT, "RQ4_PROTOCOL.md")) if os.path.exists(
            os.path.join(OUT, "RQ4_PROTOCOL.md")) else None,
        judge_prompt_sha256=sha(os.path.join(OUT, "judge_prompt.txt")) if os.path.exists(
            os.path.join(OUT, "judge_prompt.txt")) else None,
        n_items_selected=len(selected), n_outputs=len(present), n_missing_cells=len(missing_rows),
        missing_cells=counts(missing_rows, lambda o: (o["model"], o["version"], o["language"])),
        outputs_by_model_version=counts(present, lambda o: (o["model"], o["version"])),
        outputs_by_auto_correct_capped=counts(present, lambda o: (f"auto_correct={o['auto_correct']}",
                                                                   f"capped={o['capped']}")),
        judge2=dict(n=len(j2), target=j2_total,
                    by_model_version=counts([o for o in present if o["in_judge2"]],
                                            lambda o: (o["model"], o["version"]))),
        researcher=dict(n=len(res), from_judge2=sum(o["in_judge2"] for o in res),
                        by_language_group=counts(res, lambda o: "en" if o["language"] == "en" else "non-en"),
                        by_auto_correct=counts(res, lambda o: o["auto_correct"]),
                        capped=sum(o["capped"] for o in res)),
        batches=[dict(file=os.path.relpath(p, ROOT), n=sum(1 for _ in open(p, encoding="utf-8")), sha256=sha(p))
                 for p in b1_paths],
        batches2=[dict(file=os.path.relpath(p, ROOT), n=sum(1 for _ in open(p, encoding="utf-8")), sha256=sha(p))
                  for p in b2_paths],
        researcher_sheet=dict(file=os.path.relpath(sheet, ROOT), sha256=sha(sheet)),
        key=dict(file=os.path.relpath(KEY, ROOT), sha256=sha(KEY)),
        source_checks=checks,
    )
    with open(safe_path(os.path.join(OUT, "MANIFEST.json")), "w", encoding="utf-8") as f:
        json.dump(manifest, f, indent=1, ensure_ascii=False)

    print(f"items selected {len(selected)}; outputs {len(present)}; missing cells {len(missing_rows)}")
    print(f"judge-1 batches {len(b1_paths)} (sizes {[len(b) for b in b1]})")
    print(f"judge-2 outputs {len(j2)} in {len(b2_paths)} batches (sizes {[len(b) for b in b2]})")
    print(f"researcher sheet {len(res)} outputs ({manifest['researcher']['from_judge2']} also in judge 2)")


if __name__ == "__main__":
    main()
