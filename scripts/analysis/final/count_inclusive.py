#!/usr/bin/env python3
"""Inclusive word count per chapter (Chapters 1-6) of the thesis Markdown.

Usage (from anywhere):
    ~/myenv/bin/python3 fyp-bench/scripts/analysis/final/count_inclusive.py [--src DIR] [--docx FILE]

Two rules are printed side by side:
  inclusive = every word outside tables, HTML comments, image lines, code fences and the
              chapter "## References" block; headings, Table/Figure captions, "Note." lines under
              tables, list items and block quotes ARE counted (this approximates the paragraph text
              of the Word export, tables excluded);
              (list labels count as one word each, as in the export's paragraph text);
  prose     = the assemble_thesis.py rule (prose_words: also excludes headings, captions and notes).
With --docx, the paragraph-text words of each "CHAPTER n" Heading-1 section of an exported .docx are
also printed (tables are not paragraphs in python-docx, so they are excluded there too), to check
that the Markdown rule matches the Word export.

The script only reads files.
"""
import argparse
import os
import re
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import assemble_thesis as AT  # noqa: E402

COMMENT_RE = re.compile(r"<!--.*?-->", re.S)
LINK_RE = re.compile(r"(?<!!)\[([^\]]+)\]\(([^)\s]+)\)")
LIST_RE = re.compile(r"^\s*(?:[-*+]|\d+[.)])\s+")


def inclusive_words(body):
    text = COMMENT_RE.sub("", body)
    text = re.sub(r"```.*?```", " ", text, flags=re.S)
    words = 0
    for line in text.split("\n"):
        s = line.strip()
        if not s or s.startswith("|") or s.startswith("![") or re.fullmatch(r"-{3,}|\*{3,}|_{3,}", s):
            continue
        if re.fullmatch(r"\[\[[A-Z_]+(?::.*)?\]\]", s):
            continue
        s = re.sub(r"^#+\s*", "", s)
        s = re.sub(r"^>\s*", "", s)
        if LIST_RE.match(s):          # the export writes the list label ("1." or a bullet) as text
            s = "LABEL " + LIST_RE.sub("", s)
        # links render as "label (url)" in the export when label != url
        s = LINK_RE.sub(lambda m: m.group(1) if m.group(1).strip() == m.group(2).strip()
                        else f"{m.group(1)} ({m.group(2)})", s)
        s = re.sub(r"\*\*|`", "", s)
        words += len([t for t in s.split() if t not in ("*", "-")])
    return words


def docx_counts(path):
    import docx
    d = docx.Document(path)
    out, cur = {}, None
    for p in d.paragraphs:
        t = p.text.strip()
        if p.style.name.startswith("Heading 1"):
            m = re.match(r"CHAPTER (\d)", t)
            cur = int(m.group(1)) if m else None
        if cur:
            out[cur] = out.get(cur, 0) + len(t.split())
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    filled = os.path.join(AT.THESIS, "export_filled")
    ap.add_argument("--src", default=filled if os.path.isdir(filled) else AT.THESIS,
                    help="directory with the chapter files (default: the token-filled copies in "
                         "FYP Guide/thesis/export_filled/ written by fill_inputs.py, as export_docx.py; "
                         "re-run fill_inputs.py after editing the chapters)")
    ap.add_argument("--docx", help="exported thesis .docx to compare against")
    args = ap.parse_args()
    dc = docx_counts(args.docx) if args.docx else {}
    print(f"source: {args.src}")
    print(f"{'chapter':32s} {'inclusive':>9s} {'prose':>7s}" + (f" {'docx':>7s} {'diff%':>6s}" if dc else ""))
    ti = tp = td = 0
    for k, n in enumerate(AT.CHAPTERS, 1):
        with open(os.path.join(args.src, n), encoding="utf-8") as f:
            body, _, _ = AT.split_refs(f.read())
        i, p = inclusive_words(body), AT.prose_words(body)
        ti, tp = ti + i, tp + p
        line = f"{n:32s} {i:9,d} {p:7,d}"
        if dc:
            d = dc.get(k, 0)
            td += d
            line += f" {d:7,d} {100 * (i - d) / d if d else 0:+6.2f}"
        print(line)
    line = f"{'TOTAL':32s} {ti:9,d} {tp:7,d}"
    if dc:
        line += f" {td:7,d} {100 * (ti - td) / td if td else 0:+6.2f}"
    print(line)


if __name__ == "__main__":
    main()
