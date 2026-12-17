#!/usr/bin/env python3
"""Validate researcher_scores.csv (downloaded from scoring_page.html) and write it into researcher_sheet.csv.

    ~/myenv/bin/python3 scripts/analysis/rq4/import_scores.py ~/Downloads/researcher_scores.csv   # from fyp-bench/

Keeps a backup of the empty sheet (researcher_sheet.unscored.csv). Only the correctness, fluency,
skip and comment columns are written; every other column and the row order stay unchanged.
"""
import csv
import os
import shutil
import sys

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", ".."))
SHEET = os.path.join(ROOT, "results", "analysis", "rq4", "researcher_sheet.csv")
BACKUP = os.path.join(ROOT, "results", "analysis", "rq4", "researcher_sheet.unscored.csv")


def main(path):
    with open(SHEET, encoding="utf-8-sig", newline="") as f:
        reader = csv.DictReader(f)
        fields, rows = reader.fieldnames, list(reader)
    with open(path, encoding="utf-8-sig", newline="") as f:
        scores = {r["oid"]: r for r in csv.DictReader(f)}

    problems = []
    for r in rows:
        s = scores.get(r["oid"])
        if s is None:
            problems.append(f"{r['oid']}: missing from {path}")
            continue
        c, fl, sk = s["correctness"].strip(), s["fluency"].strip(), s["skip"].strip()
        for name, v in (("correctness", c), ("fluency", fl)):
            if v not in ("", "0", "1", "2"):
                problems.append(f"{r['oid']}: {name} = {v!r}")
        if sk not in ("", "yes"):
            problems.append(f"{r['oid']}: skip = {sk!r}")
        if not (c and fl) and sk != "yes":
            problems.append(f"{r['oid']}: a score is empty but skip is not 'yes'")
        if c and fl and sk == "yes":
            problems.append(f"{r['oid']}: both scores given and skip = yes (untick Skip)")
    extra = set(scores) - {r["oid"] for r in rows}
    problems += [f"{o}: not in the sheet" for o in sorted(extra)]
    if problems:
        print("NOT imported. Fix these in the scoring page, download again and re-run:")
        print("\n".join("  " + p for p in problems))
        sys.exit(1)

    if not os.path.exists(BACKUP):
        shutil.copy2(SHEET, BACKUP)
    for r in rows:
        s = scores[r["oid"]]
        r.update({k: s[k].strip() for k in ("correctness", "fluency", "skip", "comment")})
    with open(SHEET, "w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields, quoting=csv.QUOTE_ALL)
        w.writeheader()
        w.writerows(rows)
    n_skip = sum(1 for r in rows if r["skip"] == "yes")
    print(f"imported {len(rows)} rows into {SHEET} ({len(rows) - n_skip} fully scored, {n_skip} with a skip); "
          f"backup of the empty sheet: {BACKUP}")


if __name__ == "__main__":
    if len(sys.argv) != 2:
        sys.exit(__doc__)
    main(os.path.expanduser(sys.argv[1]))
