#!/usr/bin/env python3
"""Fill the student-input tokens ({{NAME}}, {{SCHOOL}}, ...) into COPIES of the thesis files for export.

Usage (from anywhere):
    ~/myenv/bin/python3 fyp-bench/scripts/analysis/final/fill_inputs.py [--out DIR] [--check]

Reads  "FYP Guide/thesis/student_inputs.json" (token -> text; see "FYP Guide/thesis/STUDENT_INPUTS.md").
Reads  the thesis files in "FYP Guide/thesis/" (chapters, appendices, paper and THESIS_FULL.md if present).
Writes filled copies to DIR (default "FYP Guide/thesis/export_filled/"); never writes into the source folder.

Rules
  * A token is {{UPPER_CASE}}. Every token found in the files must have a key in the JSON whose value is a
    string; a missing key or a null value is an error (exit 1). Values must not contain "{{".
  * Only the tokens listed in OPTIONAL may be empty. An empty DEDICATION removes the whole Dedication section
    (heading to the next '---'); a line that consists only of an empty token is removed.
  * After filling, no {{TOKEN}} may remain (exit 1 otherwise).
  * [[...]] markers ([[TOC]], [[LOT]], [[LOF]], [[INSERT_PDF: ...]], [[INSERT_SIGNED: C]], [[INSERT_APU_LOGO]])
    are export instructions for the Word exporter and are left untouched.
With --check the script only validates (no files written).
"""
import argparse
import json
import os
import re
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, "..", "..", "..", ".."))   # final assignment/
THESIS = os.path.join(ROOT, "FYP Guide", "thesis")
INPUTS = os.path.join(THESIS, "student_inputs.json")
FILES = ["ch0_front_matter.md", "ch1_introduction.md", "ch2_literature_review.md", "ch3_methodology.md",
         "ch4_implementation.md", "ch5_results.md", "ch6_discussion_conclusion.md", "appendices.md",
         "appendix_F_research_paper.md", "THESIS_FULL.md"]
OPTIONAL = {"DEDICATION", "SCHOOL"}
TOKEN_RE = re.compile(r"\{\{([A-Z][A-Z0-9_]*)\}\}")


def load_inputs():
    with open(INPUTS, encoding="utf-8") as f:
        data = json.load(f)
    return {k: v for k, v in data.items() if not k.startswith("_")}


def fill(text, values):
    if values.get("DEDICATION", None) == "":
        text = re.sub(r"^## DEDICATION\n.*?^---\n\n?", "", text, flags=re.S | re.M)
    # drop lines that hold only an empty token
    def drop_line(m):
        return "" if values.get(m.group(1)) == "" else m.group(0)
    text = re.sub(r"^[ \t]*\{\{([A-Z][A-Z0-9_]*)\}\}[ \t]*\n(?:[ \t]*\n)?", drop_line, text, flags=re.M)
    return TOKEN_RE.sub(lambda m: values[m.group(1)], text)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=os.path.join(THESIS, "export_filled"))
    ap.add_argument("--check", action="store_true", help="validate only; write nothing")
    args = ap.parse_args()
    out = os.path.abspath(args.out)
    if os.path.realpath(out) == os.path.realpath(THESIS):
        sys.exit("ERROR: --out must not be the source thesis folder")

    values = load_inputs()
    errors = []
    texts = {}
    used = set()
    for name in FILES:
        path = os.path.join(THESIS, name)
        if not os.path.exists(path):
            if name != "THESIS_FULL.md":
                errors.append(f"missing source file {name}")
            continue
        with open(path, encoding="utf-8") as f:
            texts[name] = f.read()
        for m in TOKEN_RE.finditer(texts[name]):
            used.add(m.group(1))

    for tok in sorted(used):
        v = values.get(tok)
        if tok not in values:
            errors.append(f"token {{{{{tok}}}}} has no entry in student_inputs.json")
        elif not isinstance(v, str):
            errors.append(f"token {{{{{tok}}}}} is unfilled (value {v!r})")
        elif v.strip() == "" and tok not in OPTIONAL:
            errors.append(f"token {{{{{tok}}}}} is empty but required")
        elif "{{" in v:
            errors.append(f"token {{{{{tok}}}}} value contains '{{{{'")
    if errors:
        print("\n".join("ERROR: " + e for e in errors))
        sys.exit(1)

    filled = {n: fill(t, values) for n, t in texts.items()}
    left = {n: sorted(set(TOKEN_RE.findall(t))) for n, t in filled.items() if TOKEN_RE.search(t)}
    if left:
        for n, toks in left.items():
            print(f"ERROR: {n}: unfilled after substitution: {', '.join(toks)}")
        sys.exit(1)

    unused = sorted(set(values) - used)
    print(f"tokens used: {', '.join(sorted(used))}")
    if unused:
        print(f"note: entries not used in any file: {', '.join(unused)}")
    if args.check:
        print("check passed (no files written)")
        return
    os.makedirs(out, exist_ok=True)
    for n, t in filled.items():
        with open(os.path.join(out, n), "w", encoding="utf-8") as f:
            f.write(t)
    print(f"wrote {len(filled)} filled copies to {out}")


if __name__ == "__main__":
    main()
