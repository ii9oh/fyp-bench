#!/usr/bin/env python3
"""W1 calibration checks (fix S11): re-verify, from files, two facts the imatrix claims rest on.

1. Which file each model's maths + multilingual imatrix was computed from, and with which calibration text:
   - the "imatrix <name> from <source> done" lines that scripts/quant/prep_ladder.sh prints (results/logs/final_mac*.log);
   - for Qwen3.5 2B (built by scripts/quant/run_mac.sh, which prints no such line) the llama-imatrix command in
     scripts/quant/run_mac.sh;
   - the imatrix GGUF metadata (imatrix.datasets, chunk_count, chunk_size) of models/ladder/*-imatrix-ml.gguf and
     models/recipes/imatrix-*.gguf (metadata only; read with the vendored gguf-py).
2. Leakage: every frozen test item (data/items/*.jsonl, 1,050 items) searched in every calibration and KLD text
   (data/quant/calib_*.txt, eval_*.txt): (a) its normalised first 80 characters (the rule of
   docs/REVIEW_2026-12-02.md §A), (b) its whole normalised question, (c) a duplicate = the whole question and, for
   multiple-choice items, every option within 1,000 characters after it, (d) for English items, the share of its
   13-word shingles found in the text.

Writes results/analysis/master_final/calib_checks_imatrix.csv, calib_checks_leakage.csv and calib_checks.json.
Read-only over results/, models/ and data/. Never runs a model. Run from fyp-bench/:
  ~/myenv/bin/python3 scripts/analysis/final/calib_checks.py
"""
import glob
import json
import os
import re
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import common as C  # noqa: E402

sys.path.insert(0, os.path.join(C.ROOT, "vendor", "llama.cpp", "gguf-py"))
import gguf  # noqa: E402  vendored reader, metadata only

LOGS = sorted(glob.glob(os.path.join(C.RESULTS, "logs", "final_mac*.log")))
RUN_MAC = os.path.join(C.ROOT, "scripts", "quant", "run_mac.sh")
TEXTS = sorted(glob.glob(os.path.join(C.ROOT, "data", "quant", "calib_*.txt"))
               + glob.glob(os.path.join(C.ROOT, "data", "quant", "eval_*.txt")))
LOG_NAME = {"Llama-3.2-1B-Instruct": "llama-3.2-1b-instruct", "gemma-4-E2B-it": "gemma-4-e2b-it",
            "Phi-4-mini-instruct": "phi-4-mini-instruct", "Qwen3.5-4B": "qwen3.5-4b"}


def norm(t):
    return re.sub(r"\s+", " ", (t or "").lower()).strip()


def imatrix_sources():
    rows = []
    for p in LOGS:
        for i, ln in enumerate(open(p, encoding="utf-8", errors="replace", newline="\n"), 1):
            m = re.match(r"^imatrix (\S+) from (\S+) done\s*$", ln.strip())
            if m:
                rows.append(dict(model=LOG_NAME.get(m.group(1), m.group(1)), source_file=m.group(2),
                                 evidence=f"{C.rel(p)} L{i}"))
    for i, ln in enumerate(open(RUN_MAC, encoding="utf-8", newline="\n"), 1):
        m = re.search(r"llama-imatrix -m models/gguf/(\S+?)-(F16|Q8_0|Q4_K_M)\.gguf", ln)
        if m:
            rows.append(dict(model="qwen3.5-2b", source_file=m.group(2), evidence=f"{C.rel(RUN_MAC)} L{i}"))
    meta = []
    for p in sorted(glob.glob(os.path.join(C.MODELS_DIR, "ladder", "*-imatrix-ml.gguf"))
                    + glob.glob(os.path.join(C.MODELS_DIR, "recipes", "imatrix-*.gguf"))):
        r = gguf.GGUFReader(p)
        f = {k: r.fields[k].contents() for k in ("imatrix.datasets", "imatrix.chunk_count", "imatrix.chunk_size")
             if k in r.fields}
        meta.append(dict(file=C.rel(p), datasets=";".join(f.get("imatrix.datasets", [])),
                         chunk_count=f.get("imatrix.chunk_count"), chunk_size=f.get("imatrix.chunk_size")))
    return rows, meta


def leakage():
    texts = {os.path.basename(p): norm(open(p, encoding="utf-8").read()) for p in TEXTS}
    shingles = {}
    for name, t in texts.items():
        w = t.split(" ")
        shingles[name] = {" ".join(w[i:i + 13]) for i in range(len(w) - 12)}
    items = C.items()
    out = []
    for iid in C.item_order():
        it = items[iid]
        q = norm(it.get("question"))
        if not q:
            continue
        w = q.split(" ")
        sh = {" ".join(w[i:i + 13]) for i in range(len(w) - 12)} if it.get("language", "en") == "en" else set()
        for name, t in texts.items():
            pre = q[:80] in t
            full = q in t
            dup = False  # duplicate = whole question + (for MC) every option within 1,000 characters after it
            if full:
                ch = [norm(c) for c in (it.get("choices") or [])]
                k = t.find(q)
                while k >= 0 and not dup:
                    win = t[k:k + len(q) + 1000]
                    dup = all(c in win for c in ch)
                    k = t.find(q, k + 1)
            frac = (sum(s in shingles[name] for s in sh) / len(sh)) if sh else None
            if pre or full or (frac or 0) > 0:
                out.append(dict(item_id=iid, benchmark=it["benchmark"], language=it.get("language", ""), text=name,
                                prefix80_hit=int(pre), full_question_hit=int(full), duplicate=int(dup),
                                shingle13_share=("" if frac is None else f"{frac:.3f}")))
    return out, len([i for i in C.item_order() if norm(items[i].get("question"))]), sorted(texts)


def main():
    src, meta = imatrix_sources()
    leak, n_items, names = leakage()
    C.write_csv(os.path.join(C.OUT_DIR, "calib_checks_imatrix.csv"), ["kind", "model_or_file", "value", "evidence"],
                [["source", r["model"], r["source_file"], r["evidence"]] for r in src]
                + [["metadata", r["file"], f"datasets={r['datasets']}; chunks={r['chunk_count']} x {r['chunk_size']}",
                    "GGUF header"] for r in meta])
    C.write_csv(os.path.join(C.OUT_DIR, "calib_checks_leakage.csv"),
                ["item_id", "benchmark", "language", "text", "prefix80_hit", "full_question_hit", "duplicate",
                 "shingle13_share"],
                [[r[k] for k in ("item_id", "benchmark", "language", "text", "prefix80_hit", "full_question_hit",
                                 "duplicate", "shingle13_share")] for r in leak])
    summary = dict(
        imatrix_source={r["model"]: dict(file=r["source_file"], evidence=r["evidence"]) for r in src},
        imatrix_metadata=meta,
        leakage=dict(items=n_items, texts=names,
                     prefix80_hits=sum(r["prefix80_hit"] for r in leak),
                     prefix80_hit_items=sorted({r["item_id"] for r in leak if r["prefix80_hit"]}),
                     full_question_hits=sum(r["full_question_hit"] for r in leak),
                     full_question_hit_items=sorted({r["item_id"] for r in leak if r["full_question_hit"]}),
                     duplicates=sum(r["duplicate"] for r in leak),
                     max_shingle13_share=max([float(r["shingle13_share"]) for r in leak if r["shingle13_share"]],
                                             default=0.0),
                     items_with_any_shingle13=len({r["item_id"] for r in leak if r["shingle13_share"]
                                                   and float(r["shingle13_share"]) > 0})))
    with open(C._check_out(os.path.join(C.OUT_DIR, "calib_checks.json")), "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=1, ensure_ascii=False)
    print(json.dumps({k: v for k, v in summary.items() if k != "imatrix_metadata"}, ensure_ascii=False)[:1500])


if __name__ == "__main__":
    main()
