#!/usr/bin/env python3
"""Check every number in the thesis text against the sources named in its "<!-- src: ... -->" comment (W4).

Usage (from anywhere):
    ~/myenv/bin/python3 fyp-bench/scripts/analysis/final/check_thesis_numbers.py [--all] [--file ch5_results.md]

Method.
  1. Each thesis file (front matter, Chapters 1-6, appendices, Appendix F paper) is split into blocks: a block is
     the prose or table text between two "<!-- src" comments (or a heading) and is checked against the src comment
     that follows it. Text without a following src comment is reported as "no src" when it contains numbers.
     The generated Appendix C block (between the appendix_tables.py BEGIN/END markers) is skipped here: it is
     checked cell by cell by `appendix_tables.py --check`.
  2. Numbers are extracted after removing citations and years, cross-references (Table/Figure/Section/Chapter/
     Appendix numbers, RQ1, H1, F1 ...), model, version, device and type names (Llama 3.2 1B, Q4_K_M, F16, pp128,
     iPhone 16 Pro, 5e03bdd ...), bit-width words (4-bit, 2 bits), dates, times and [[STUDENT]] placeholders.
  3. The src comment is resolved to source files: "MA"/MASTER_ANALYSIS -> results/analysis/MASTER_ANALYSIS.md;
     "RQ4A"/RQ4_ANALYSIS -> results/analysis/rq4/RQ4_ANALYSIS.md; "RQ4P"/RQ4_PROTOCOL -> the frozen protocol; every
     named *.csv / *.json -> results/analysis/master_final/, master_final/flips/, results/analysis/rq4/out/,
     results/analysis/rq4/ or results/quant/; "ledger" -> FYP Guide/18_EXPERIMENT_LEDGER.md; "handoff" ->
     FYP Guide/09_SESSION_HANDOFF.md; results/speed/*.md files by name. A src that points only to another chapter
     ("Ch5 §5.2") is resolved to the global corpus (MA + RQ4A + every master_final and rq4/out CSV/JSON + ledger).
  4. A thesis number with d decimals matches a source value v if v, 100*v or |v| rounds to it at d decimals
     (half-even or half-up), or if the literal token (e.g. 1.6e-04) occurs in the source.
     Verdicts: MATCH (in a named source), ELSEWHERE (only in the global corpus: the src names the wrong file or
     the number is derived from another verified file), EXTERNAL (src marks the figure as external, i.e. from a
     cited publication), UNMATCHED (in no verified results file; listed for manual review: arithmetic derived in
     the src comment, design facts, or an error).
Reads only; writes nothing.
"""
import argparse
import collections
import csv
import glob
import json
import os
import re

HERE = os.path.dirname(os.path.abspath(__file__))
BENCH = os.path.abspath(os.path.join(HERE, "..", "..", ".."))
ROOT = os.path.dirname(BENCH)
THESIS = os.path.join(ROOT, "FYP Guide", "thesis")
GUIDE = os.path.join(ROOT, "FYP Guide")
MA = os.path.join(BENCH, "results", "analysis", "MASTER_ANALYSIS.md")
RQ4A = os.path.join(BENCH, "results", "analysis", "rq4", "RQ4_ANALYSIS.md")
RQ4P = os.path.join(BENCH, "results", "analysis", "rq4", "RQ4_PROTOCOL_frozen_2026-12-10.md")
LEDGER = os.path.join(GUIDE, "18_EXPERIMENT_LEDGER.md")
HANDOFF = os.path.join(GUIDE, "09_SESSION_HANDOFF.md")
MF = os.path.join(BENCH, "results", "analysis", "master_final")
RQ4OUT = os.path.join(BENCH, "results", "analysis", "rq4", "out")
FILES = ["ch0_front_matter.md", "ch1_introduction.md", "ch2_literature_review.md", "ch3_methodology.md",
         "ch4_implementation.md", "ch5_results.md", "ch6_discussion_conclusion.md", "appendices.md",
         "appendix_F_research_paper.md"]

NUM_RE = re.compile(r"(?<![\w.])[−\-+]?\d[\d,]*(?:\.\d+)?(?:e[−\-+]?\d+)?(?![\w])")


# ----------------------------------------------------------------------------- located source index
_cache = {}


def text_of(path):
    if path in _cache:
        return _cache[path]
    try:
        with open(path, encoding="utf-8", errors="replace") as f:
            t = f.read()
    except OSError:
        t = ""
    _cache[path] = t
    return t


def norm_token(tok):
    return tok.replace("−", "-").replace(",", "").lstrip("+")


def forms(tok, rounding):
    """String forms of one source number: the literal token and, if rounding, its value and 100x its value
    rounded to 0-4 decimals (half-even and half-up)."""
    t = norm_token(tok).lstrip("-").lower()
    out = {t}
    if not rounding:
        return out
    try:
        v = abs(float(t))
    except ValueError:
        return out
    if v != v or v > 1e12:
        return out
    bases = (v, v * 100) if v <= 1.0 else (v,)
    for base in bases:
        for d in range(0, 5):
            out.add(f"{base:.{d}f}")
            out.add(f"{int(base * 10 ** d + 0.5 + 1e-9) / 10 ** d:.{d}f}")
    return out


_index = {}


def index_of(path):
    """Inverted index: number string -> set of locations (path, unit). A unit is one line of a Markdown/CSV file
    (a table row or a paragraph) or a 20-line window of a JSON file. CSV/JSON values are matched after rounding;
    Markdown values are matched as printed (they are already rounded) and also after rounding."""
    if path in _index:
        return _index[path]
    idx = collections.defaultdict(set)
    rounding = path.endswith((".csv", ".json"))     # Markdown sources are matched as printed
    lines = text_of(path).split("\n")
    is_json = path.endswith(".json")
    for i, line in enumerate(lines):
        if is_json:
            pieces = [(line, [(path, i // 20), (path, (i + 10) // 20 + 100000)])]
        elif line.lstrip().startswith("|") or path.endswith(".csv"):
            pieces = [(line, [(path, i)])]
        else:
            # prose line of a Markdown source: one unit per sentence or clause
            parts = re.split(r";\s|\.\s+(?=[A-Z(*])|:\s", line)
            pieces = [(pt, [(path, i, k)]) for k, pt in enumerate(parts)]
        for piece, units in pieces:
            for m in re.finditer(r"[−\-+]?\d[\d,]*(?:\.\d+)?(?:[eE][−\-+]?\d+)?", piece):
                for f in forms(m.group(0), rounding):
                    for u in units:
                        idx[f].add(u)
    _index[path] = idx
    return idx


def locations(n, paths):
    out = set()
    for p in paths:
        out |= index_of(p).get(n.lower(), set())
    return out


def all_data_files():
    pats = [os.path.join(MF, "*.csv"), os.path.join(MF, "*.json"), os.path.join(MF, "*.md"),
            os.path.join(MF, "flips", "*"), os.path.join(RQ4OUT, "*.csv"), os.path.join(RQ4OUT, "*.json"),
            os.path.join(RQ4OUT, "*.md"), os.path.join(BENCH, "results", "analysis", "rq4", "*.csv"),
            os.path.join(BENCH, "results", "quant", "kld.csv")]
    out = []
    for p in pats:
        out += glob.glob(p)
    return [MA, RQ4A, RQ4P, LEDGER] + sorted(out)


GLOBAL = None


def resolve_src(src):
    """Return (paths, flags) for one src comment."""
    paths = set()
    flags = set()
    s = src
    if re.search(r"\bMA\b|MASTER_ANALYSIS", s):
        paths.add(MA)
    if re.search(r"RQ4A\b|RQ4_ANALYSIS", s):
        paths.add(RQ4A)
    if re.search(r"RQ4P\b|RQ4_PROTOCOL", s):
        paths.update(glob.glob(os.path.join(BENCH, "results", "analysis", "rq4", "RQ4_PROTOCOL*.md")))
    if re.search(r"\bledger\b|18_EXPERIMENT_LEDGER", s, re.I):
        paths.add(LEDGER)
    if re.search(r"\bhandoff\b|09_SESSION_HANDOFF", s, re.I):
        paths.add(HANDOFF)
    for name in set(re.findall(r"([\w.\-]+\.(?:csv|json))", s)):
        base = os.path.basename(name)
        for d in (MF, os.path.join(MF, "flips"), RQ4OUT, os.path.join(BENCH, "results", "analysis", "rq4"),
                  os.path.join(BENCH, "results", "quant")):
            p = os.path.join(d, base)
            if os.path.exists(p):
                paths.add(p)
    # W4: explicit read-only result files named by path (app metadata, raw rows), e.g.
    # "results/app_inbox/20261207-164734-ios-qwen3.5-4b-Q8_0.meta.json"
    for name in set(re.findall(r"results/(?:app_inbox|raw)/[\w.\-]+\.(?:json|jsonl)", s)):
        p = os.path.join(BENCH, name)
        if os.path.exists(p):
            paths.add(p)
    for name in set(re.findall(r"results/speed/([\w.\-]+\.md)", s)) | set(re.findall(r"\b(2026\d{4}-\d{6}-b\.md)", s)):
        p = os.path.join(BENCH, "results", "speed", os.path.basename(name))
        if os.path.exists(p):
            paths.add(p)
    for doc in ("17_FINAL_TEST_PLAN", "03_RESEARCH_DESIGN", "11_FINDINGS_PRIOR_ART", "19_EXAMINER_REVIEW",
                "08_ETHICS_FAST_TRACK_ANSWERS", "14_MAX_TOKENS_DECISION", "05_DISSERTATION_FORMAT", "07_KNOWN_ISSUES",
                "01_PROJECT_STATUS", "15_DESIGN_FREEZE_PROPOSAL", "04_EXPERIMENT_GUIDE"):
        if doc in s:
            paths.add(os.path.join(GUIDE, doc + ".md"))
            flags.add("design-doc")
    if re.search(r"\bexternal\b|opened 2026-12-1[23]|re-opened 2026-12-1[23]|arxiv\.org|aclanthology|https?://", s, re.I):
        flags.add("external")
    if re.search(r"\bCh[1-6]\b|thesis/ch|thesis ch[1-6]|Chapter [1-6]|ch[1-6]_", s):
        flags.add("chapter-ref")
    return paths, flags


# ----------------------------------------------------------------------------- number extraction
NAME_PATTERNS = [
    r"Llama[ -]3\.[12][ -]\d+B(?:-Instruct)?", r"Llama 2 7B", r"Llama 3(?:\.\d)?", r"Qwen3\.5[ -]\d+(?:\.\d)?B", r"Qwen ?3\.5",
    r"Qwen2\.5[ -]?\d*(?:\.\d)?B?", r"Qwen3[\w.\-]*", r"Gemma[ -]?[34](?: E[24]B)?", r"Gemma-?\d+(?:\.\d)?\s?\d*B?", r"E[24]B", r"Phi-[34](?:-mini)?",
    r"Mistral 7B", r"Command R\+?", r"Aya 23", r"OPT", r"Nemotron[\w. ]*", r"\b\d+(?:\.\d+)?B\b(?= (?:model|parameters|effective|models|reasoning|including))",
    r"I?Q\d_[0-9A-Z_]+(?:-im\w+)?(?:-cpu)?", r"Q\d_\d(?:-im\w+)?", r"IQ4_NL(?:-imml)?", r"q\d_k(?:_m)?", r"q\d_\d",
    r"\bF16\b|\bBF16\b|\bFP16\b|\bFP32\b|\bINT[2348]\b|\bW4(?:A16)?\b|\bNF4\b|\bNVFP4\b",
    r"pp\d+|tg\d+|pp512|-[a-z] \d+|--[\w-]+ \d+|-t \d|-c \d+|-ngl \d+|-r \d",
    r"iPhone ?1[4-7](?: Pro)?|iPhone17,1|Galaxy S2[45](?: Ultra)?|S24 Ultra|Pixel \d|OnePlus \d+|Xiaomi \d+(?: Pro)?|Snapdragon 8 Gen \d|Dimensity \d+",
    r"Raspberry Pi \d", r"Graviton \d", r"Neoverse [NV]\d", r"\bA1[0-9] Pro\b|\bA18\b", r"\bM1\b", r"\bT606\b", r"\bC51\b",
    r"Android \d+", r"iOS \d+(?:\.\d+)*", r"NDK \d+(?:\.\d+)*", r"API level \d+", r"armv8\.\d-a[\w+]*", r"arm64-v8a",
    r"\b[0-9a-f]{7,}\b", r"b\d{4,}(?:-[0-9a-f]+)?", r"GSM8K|GSM1k|MGSM|MMLU|AIME(?: 20\d\d)?|HMMT'?\d*|AI2",
    r"\bRQ[1-4]\b|\bH[12]\b|\bF[1-9]\b|\bO[1-4]\b|\bR[0-2]\b|\bG[1-5]\b|\bD[1-9]\b|\b[MSCIE]\d{1,2}\b",
    r"\d+(?:\.\d+)?-bit|\d+- and \d+-bit|\d+ bits?\b|\d+- or \d+-bit|\d+-, \d+- and \d+-bit|\d-bit|\d+-token",
    r"SHA-256|AVX-512|RISC-V|E8|v\d\b|arXiv:\d+\.\d+v?\d*|PR #\d+|#\d+", r"Table [A-Z0-9]+\.\d+|Figure [A-Z0-9]+\.\d+|Tables? [A-Z0-9]+\.\d+(?:\s*(?:–|and|,)\s*[A-Z0-9]*\.?\d+)*",
    r"Figures? [A-Z0-9]+\.\d+(?:\s*(?:–|and|,)\s*[A-Z0-9]*\.?\d+)*",
    r"Sections? [A-Z0-9]+(?:\.\d+)+(?:\s*(?:–|to|and|,)\s*[A-Z0-9]+(?:\.\d+)+)*", r"§\s?\d+(?:\.\d+)*", r"Chapters? \d(?:\s*(?:–|to|and)\s*\d)?",
    r"Appendix [A-Z](?:\.\d+)?", r"Assignment \d", r"version \d+(?:\.\d+)?", r"v\d+(?:\.\d+)*", r"Template [A-Z]", r"step \d",
    r"\b\d{1,2} (?:January|February|March|April|May|June|July|August|September|October|November|December)(?: \d{4})?",
    r"(?:January|February|March|April|May|June|July|August|September|October|November|December) \d{4}",
    r"\b20\d\d-\d\d-\d\d(?:[ T]\d\d:\d\d(?::\d\d)?)?", r"\b\d\d:\d\d(?::\d\d)?\b", r"\b20\d{6}-\d{6}\b", r"\b\d{8}-\d{6}\b",
    r"26 Jul 2024", r"\b(?:19|20)\d\d[a-z]?\b", r"Kendall's τ", r"\bGB10\b", r"\bA[0-9]{3,4}\b", r"H100|A100|A6000|A800",
    r"Llama-3\.\d-\d+B-Instruct", r"Qwen/[\w.\-]+", r"\d+ ?×\s?\(", r"6 × \(3 ×", r"Pull Request No\. \d+", r"Issue No\. \d+",
]
NAME_RE = re.compile("|".join("(?:%s)" % p for p in NAME_PATTERNS))


def clean_block(t):
    t = re.sub(r"\[\[STUDENT:.*?\]\]", " ", t, flags=re.S)
    t = re.sub(r"`[^`\n]*`", " ", t)
    t = re.sub(r"https?://\S+", " ", t)
    t = re.sub(r"!\[[^\]]*\]\([^)]*\)", " ", t)
    t = re.sub(r"^#+ .*$", " ", t, flags=re.M)
    # citations with years: (Author et al., 2024; ...) and Author (2024)
    t = re.sub(r"\((?:[^()]*?\b(?:19|20)\d\d[a-z]?(?:, p\. \d+)?)\)", " ", t)
    t = NAME_RE.sub(" ", t)
    t = re.sub(r"\|---[|\-]*", " ", t)
    return t


def extract_numbers(t):
    out = []
    for m in NUM_RE.finditer(t):
        tok = m.group(0)
        n = norm_token(tok).lstrip("-")
        if not re.search(r"\d", n):
            continue
        out.append((tok, n, m.start()))
    return out


def _unused_matches(n, vs):
    if n.lower() in vs:
        return True
    if "e" in n.lower():
        return n.lower() in vs
    if "." in n:
        return n in vs
    # integers: also accept "N.0"-free forms
    return n in vs


# ----------------------------------------------------------------------------- blocks
def blocks_of(text):
    """Yield (start_line, block_text, src_text or None)."""
    # remove the generated Appendix C block
    text = re.sub(r"<!-- BEGIN appendix_tables\.py output.*?<!-- END appendix_tables\.py output -->",
                  lambda m: "\n" * m.group(0).count("\n"), text, flags=re.S)
    # W4: fenced Python source listings (Appendix G code excerpts) are program text, not reported results; blank
    # them (keeping line numbers) so their literals and '#' comment lines are neither checked nor read as headings
    text = re.sub(r"^```python\n.*?^```[ \t]*$", lambda m: "\n" * m.group(0).count("\n"), text, flags=re.S | re.M)
    pos = 0
    cur_start = 0
    for m in re.finditer(r"<!--(.*?)-->|^#{1,6} [^\n]*$", text, re.S | re.M):
        if m.group(0).startswith("#"):
            seg = text[cur_start:m.start()]
            if seg.strip():
                yield text.count("\n", 0, cur_start) + 1, seg, None
            cur_start = m.end()
            continue
        body = m.group(1).strip()
        if body.startswith("src"):
            seg = text[cur_start:m.start()]
            yield text.count("\n", 0, cur_start) + 1, seg, body
            cur_start = m.end()
        else:
            # other comments are not text; skip them but keep the block open
            seg = text[cur_start:m.start()]
            text_after = text[m.end():]
            # replace comment by blanks in the running block
            text = text[:m.start()] + " " * (m.end() - m.start()) + text[m.end():]
    seg = text[cur_start:]
    if seg.strip():
        yield text.count("\n", 0, cur_start) + 1, seg, None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--all", action="store_true", help="also list WEAK, ELSEWHERE and EXTERNAL numbers")
    ap.add_argument("--file", default=None)
    args = ap.parse_args()
    global GLOBAL
    GLOBAL = all_data_files()
    totals = collections.Counter()
    listed = collections.defaultdict(list)
    nosrc = []
    per_file = collections.defaultdict(collections.Counter)
    for f in FILES:
        if args.file and f != args.file:
            continue
        for item in check_file(f):
            kind = item[0]
            if kind == "nosrc":
                nosrc.append(item[1:])
                per_file[f]["no-src numbers"] += len(item[3])
                continue
            v = item[1]
            totals[v] += 1
            per_file[f][v] += 1
            listed[v].append(item[2:])
    print("=" * 78)
    print("THESIS NUMBER CHECK (check_thesis_numbers.py)")
    print("=" * 78)
    print("verdicts: MATCH = found in a named source on the same line/row as another number of the block;")
    print("          SINGLE = only non-trivial number of its block, found in a named source;")
    print("          WEAK = found in a named source but not on a line with another number of the block;")
    print("          ELSEWHERE = found (co-located) only in other verified results files; EXTERNAL = src marks the")
    print("          figure as taken from a cited publication; UNMATCHED = in no verified results file.")
    print("verdict counts:", dict(sorted(totals.items())))
    for f in FILES:
        if per_file[f]:
            print(f"  {f:32s} " + ", ".join(f"{k} {v}" for k, v in sorted(per_file[f].items())))
    show = ["UNMATCHED"] + (["WEAK", "ELSEWHERE", "EXTERNAL"] if args.all else [])
    for v in show:
        print(f"\n{v} numbers ({len(listed[v])}):")
        for f, l, tok, ctx, src in listed[v]:
            print(f"  {f}:{l}  {tok!r:12s} ...{ctx}...   [src: {src[:110]}]")
    print(f"\nblocks with non-trivial numbers but no following src comment ({len(nosrc)}):")
    for f, l, ns, ctx in nosrc:
        print(f"  {f}:{l}  {ns}  ...{ctx}...")


def nontrivial(n):
    return not (n.isdigit() and int(n) <= 12)


def thesis_units(clean):
    """Character spans of the thesis-side units: table rows and sentences."""
    spans = []
    pos = 0
    for line in clean.split("\n"):
        start = pos
        pos += len(line) + 1
        if line.lstrip().startswith("|"):
            spans.append((start, start + len(line)))
            continue
        k = start
        for m in re.finditer(r"(?<![0-9]\.)(?<!\bal\.)(?<!\be\.g\.)(?<!\bi\.e\.)[.!?;]\s+(?=[A-Z(\[])", line):
            spans.append((k, start + m.end()))
            k = start + m.end()
        spans.append((k, start + len(line)))
    return spans


def check_block(nums, paths, flags, gpaths, clean=None):
    """Return a verdict per number of one block; co-location is tested against the numbers of the same thesis
    sentence or table row."""
    spans = thesis_units(clean) if clean is not None else [(0, 10 ** 9)]
    def unit_of(p):
        for i, (a, b) in enumerate(spans):
            if a <= p <= b:
                return i
        return -1
    unit_nums = collections.defaultdict(set)
    for _, n, p in nums:
        if nontrivial(n):
            unit_nums[unit_of(p)].add(n)
    nt = sorted({n for _, n, _ in nums if nontrivial(n)})
    loc_named = {n: locations(n, paths) for n in nt} if paths else {}
    loc_glob = {n: locations(n, gpaths) for n in nt}
    out = []
    for tok, n, p in nums:
        if not nontrivial(n):
            # small integers (counts such as "3 of 5") are found in any source; reported as MATCH if present
            ok = bool(locations(n, paths)) if paths else bool(locations(n, gpaths))
            out.append("MATCH" if ok else ("EXTERNAL" if "external" in flags else "UNMATCHED"))
            continue
        # nearest cohort first: numbers of the same clause (split at ',' ';' '(' ')'), else of the same sentence/row
        a, b = spans[unit_of(p)] if unit_of(p) >= 0 else (0, len(clean or ""))
        sent = (clean or "")[a:b]
        rel = p - a
        cl_start = max([0] + [m.end() for m in re.finditer(r"[,;()|]\s?", sent) if m.end() <= rel])
        nxt = [m.start() for m in re.finditer(r"[,;()|]", sent) if m.start() > rel]
        cl_end = min(nxt) if nxt else len(sent)
        clause_nums = {norm_token(x.group(0)).lstrip("-") for x in NUM_RE.finditer(sent[cl_start:cl_end])}
        clause_nums = {x for x in clause_nums if nontrivial(x) and x in unit_nums[unit_of(p)] and x != n}
        others = sorted(clause_nums) if clause_nums else [m for m in unit_nums[unit_of(p)] if m != n]
        def co(locmap):
            if not locmap.get(n):
                return None
            if not others:
                return "SINGLE"
            for m in others:
                if locmap.get(m) and (locmap[n] & locmap[m]):
                    return "MATCH"
            return "WEAK"
        v = co(loc_named) if paths else None
        if v in ("MATCH", "SINGLE"):
            out.append(v)
            continue
        g = co(loc_glob)
        if g in ("MATCH", "SINGLE"):
            out.append("ELSEWHERE" if v is None else "WEAK")
        elif v == "WEAK":
            out.append("WEAK")
        elif "external" in flags:
            out.append("EXTERNAL")
        elif g == "WEAK":
            out.append("WEAK")
        else:
            out.append("UNMATCHED")
    return out


def check_file(f):
    text = text_of(os.path.join(THESIS, f))
    if f == "appendices.md":
        text = re.split(r"^## References \(appendices\)", text, maxsplit=1, flags=re.M)[0]
    else:
        text = re.split(r"^## References\b", text, maxsplit=1, flags=re.M)[0]
    for line0, seg, src in blocks_of(text):
        clean = clean_block(re.sub(r"<!--.*?-->", " ", seg, flags=re.S))
        nums = extract_numbers(clean)
        if not nums:
            continue
        if src is None:
            nt = [n for _, n, _ in nums if nontrivial(n)]
            if nt:
                yield ("nosrc", f, line0, nt[:12], " ".join(seg.split())[:160])
            continue
        paths, flags = resolve_src(src)
        verdicts = check_block(nums, sorted(paths), flags, GLOBAL, clean)
        for (tok, n, p), v in zip(nums, verdicts):
            ctx = " ".join(clean[max(0, p - 50):p + 30].split())
            yield ("num", v, f, line0, tok, ctx, src)


if __name__ == "__main__":
    main()
