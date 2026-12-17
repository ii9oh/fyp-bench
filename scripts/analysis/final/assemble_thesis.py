#!/usr/bin/env python3
"""Assemble the whole dissertation into one Markdown file and print a consistency report (W4).

Usage (from anywhere):
    ~/myenv/bin/python3 fyp-bench/scripts/analysis/final/assemble_thesis.py [--no-write]

Reads (never modifies) the chapter files in "FYP Guide/thesis/":
    ch0_front_matter.md, ch1_introduction.md ... ch6_discussion_conclusion.md,
    appendices.md (Appendices A-H) and appendix_F_research_paper.md (bound in place of the
    Appendix F placeholder of appendices.md).
Writes "FYP Guide/thesis/THESIS_FULL.md" in handbook order (APU Thesis/Dissertation Handbook v2.0,
Table 8.1): front matter, Chapters 1-6, one merged reference list, Appendix A (research ethics
approval), Appendices B-H. HTML comments (the "<!-- src: ... -->" verification notes) are kept;
they are stripped only at export.

Merged reference list: every "## References (chapter N)" and "## References (appendices)" section is
removed from its file and its entries are pooled, deduplicated by exact text, and sorted in APA 7
order (letter by letter on the author element, "nothing precedes something"; n.d. before dated works;
then year and suffix letter). Two entries that share a DOI/URL but differ in text are reported as
CONFLICTS (they must be reconciled in the chapter files; the script never chooses silently). The
research paper (Appendix F) keeps its own reference list, which is checked separately.

Report (stdout):
  1. prose word count per chapter and total for the body (Chapters 1-6; handbook target
     15,000-20,000). Prose = whitespace tokens excluding HTML comments, headings, table rows, table
     notes, Table/Figure captions, image lines, code blocks, [[STUDENT ...]] placeholders and the
     reference list (the counting rule used for every chapter in W3);
  2. table and figure numbering per chapter/appendix (sequential from 1, no gaps or duplicates,
     prefix = chapter number or appendix letter);
  3. every image path exists (relative to the thesis folder);
  4. every in-text citation has a reference entry and every entry is cited; APA author-form checks
     (et al. for 3+ authors, both names for 2 authors, initials where first authors share a surname);
  5. every "Table N.k" / "Figure N.k" reference resolves to a caption, and is mentioned before the
     caption appears; every "Section N.k" / "Chapter N" / "Appendix X" reference resolves;
  6. abbreviations of the front-matter list: first use in the body and whether it is defined there;
  7. style checks (headings, chapter introduction/summary, terminology variants).
The script only reads the chapter files; with --no-write it does not write THESIS_FULL.md either.
"""
import argparse
import collections
import os
import re
import sys
import unicodedata

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, "..", "..", "..", ".."))   # final assignment/
THESIS = os.path.join(ROOT, "FYP Guide", "thesis")
OUT = os.path.join(THESIS, "THESIS_FULL.md")

FRONT = "ch0_front_matter.md"
CHAPTERS = ["ch1_introduction.md", "ch2_literature_review.md", "ch3_methodology.md",
            "ch4_implementation.md", "ch5_results.md", "ch6_discussion_conclusion.md"]
APPX = "appendices.md"
PAPER = "appendix_F_research_paper.md"

COMMENT_RE = re.compile(r"<!--.*?-->", re.S)
STUDENT_RE = re.compile(r"\[\[STUDENT:.*?\]\]", re.S)
CAPTION_RE = re.compile(r"^(Table|Figure) ([0-9]+|[A-Z])\.([0-9]+): ", re.M)
YEAR_TOKEN = r"(?:19|20)\d{2}[a-z]?|n\.d\.(?:-[a-z])?"


def read(name):
    with open(os.path.join(THESIS, name), encoding="utf-8") as f:
        return f.read()


def strip_comments(text):
    return COMMENT_RE.sub("", text)


def split_refs(text):
    """Return (body, refs_block) where refs_block starts at '## References' and ends at a lone
    '---' line (start of a following block) or at end of file."""
    m = re.search(r"^## References\b.*$", text, re.M)
    if not m:
        return text, "", ""
    body = text[:m.start()]
    rest = text[m.start():]
    tail = ""
    m2 = re.search(r"^---\s*$", rest, re.M)
    if m2:
        tail = rest[m2.start():]
        rest = rest[:m2.start()]
    return body, rest, tail


def ref_entries(block):
    """Entries = non-empty lines of a references block outside HTML comments, minus the heading."""
    clean = strip_comments(block)
    out = []
    for line in clean.split("\n"):
        s = line.strip()
        if not s or s.startswith("#"):
            continue
        out.append(s)
    return out


def ref_comments(block):
    return COMMENT_RE.findall(block)


# ----------------------------------------------------------------------------- reference parsing
INITIALS = r"(?:[A-ZÀ-ÖØ-Þ]\.?(?:[ -]?[A-ZÀ-ÖØ-Þ]\.?)*)"
ENTRY_RE = re.compile(r"^(?P<auth>.+?)\s\((?P<year>(?:19|20)\d{2}[a-z]?|n\.d\.(?:-[a-z])?)(?:[,)])")


def fold(s):
    s = unicodedata.normalize("NFKD", s)
    return "".join(c for c in s if not unicodedata.combining(c)).lower()


def parse_entry(e):
    m = ENTRY_RE.match(e)
    if not m:
        return None
    auth = m.group("auth").strip()
    year = m.group("year")
    # split authors: "Surname, I., Surname, I., & Surname, I." or a group author ("Meta.")
    a = auth
    if "," not in a:
        a = a.rstrip(".")          # group author, e.g. "Meta."
    a = a.replace("…", ",")
    parts = [p.strip() for p in re.split(r",\s*(?:&\s*)?", a) if p.strip()]
    surnames = []
    i = 0
    while i < len(parts):
        p = parts[i].lstrip("& ").strip()
        nxt = parts[i + 1] if i + 1 < len(parts) else ""
        if nxt and re.fullmatch(INITIALS, nxt.strip()):
            surnames.append(p)
            i += 2
        else:
            surnames.append(p)   # group author or name without initials
            i += 1
    surnames = [x.rstrip(".") if " " in x or x.islower() else x for x in surnames]
    initials = ""
    m2 = re.match(r"^[^,]+,\s*(" + INITIALS + r")(?:,|$)", auth)
    if m2:
        initials = m2.group(1)
    n_auth = len(surnames)
    if "…" in auth:
        n_auth = max(n_auth, 21)
    url = ""
    mu = re.search(r"(https?://\S+)\s*$", e)
    if mu:
        url = mu.group(1).rstrip(".")
    rest = e[m.end() - 1:]
    mt = re.match(r"^[,)][^)]*?\)\.\s*", rest) if rest.startswith(",") else re.match(r"^\)\.\s*", rest)
    title = rest[mt.end():].strip() if mt else rest.strip()
    return {"text": e, "auth": auth, "year": year, "surnames": surnames, "first": surnames[0],
            "initials": initials, "n_auth": n_auth, "url": url, "title": title}


def apa_sort_key(p):
    a = fold(p["auth"]).rstrip(".")
    a = re.sub(r"[^a-z0-9, ]", "", a)
    y = p["year"]
    nd = 0 if y.startswith("n.d") else 1
    num = int(y[:4]) if nd else 0
    suf = y[4:] if nd else y[4:]
    return (a, nd, num, suf, fold(p["title"]))


# ----------------------------------------------------------------------------- prose word count
def prose_words(body):
    text = strip_comments(body)
    text = STUDENT_RE.sub(" ", text)
    text = re.sub(r"```.*?```", " ", text, flags=re.S)
    words = 0
    for line in text.split("\n"):
        s = line.strip()
        if not s:
            continue
        if s.startswith("#") or s.startswith("|") or s.startswith("!["):
            continue
        if CAPTION_RE.match(s):
            continue
        if re.match(r"^Note[.:] ", s):
            continue
        if s == "---":
            continue
        words += len(s.split())
    return words


# ----------------------------------------------------------------------------- citations
def body_for_citations(text):
    t = strip_comments(text)
    t = "\n".join(l for l in t.split("\n") if not CAPTION_RE.match(l.strip()))
    t = STUDENT_RE.sub(" ", t)
    t = re.sub(r"`[^`\n]*`", " ", t)
    t = re.sub(r"```.*?```", " ", t, flags=re.S)
    t = re.sub(r"https?://\S+", " ", t)
    return t


def find_citations(text):
    """Yield (author_segment, year_label, kind, context) for every year token used as a citation."""
    t = text
    for m in re.finditer(r"(?<![\w\-–/.])(" + YEAR_TOKEN + r")(?![\w\-–/])", t):
        y = m.group(1)
        before = t[max(0, m.start() - 160):m.start()]
        after = t[m.end():m.end() + 3]
        if y.startswith("n.d") or True:
            pass
        if before.endswith("("):
            # narrative: Author (2024) / Author's (1960)
            seg = before[:-1]
            cut = max(seg.rfind(")"), seg.rfind(";"), seg.rfind("("), seg.rfind("\n"), seg.rfind("|"))
            for mm in re.finditer(r"[.!?:]\s+", seg):
                pre = seg[:mm.start()]
                if pre.endswith(" al") or re.search(r"(^|[\s(])[A-ZÀ-Þ]$", pre) or re.search(r"(^|\s)[A-Z]\.[A-Z]$", pre):
                    continue
                cut = max(cut, mm.end() - 1)
            seg = seg[cut + 1:]
            if not re.search(r"[A-Za-z]", seg[-40:]):
                continue
            yield seg[-120:], y, "narrative", t[max(0, m.start() - 80):m.end() + 5]
        elif before.endswith(", ") or before.endswith(", "):
            # parenthetical: (Author, 2024) or (Author, 2024; Other, 2025)
            open_i = before.rfind("(")
            semi_i = before.rfind(";")
            close_i = before.rfind(")")
            start = max(open_i, semi_i)
            if start < 0 or close_i > start:
                continue
            seg = before[start + 1:-2]
            if not re.search(r"[A-Za-z]", seg):
                continue
            if after[:1] not in (")", ";", ",", " "):
                continue
            yield seg, y, "parenthetical", t[max(0, m.start() - 80):m.end() + 5]


def match_citation(seg, year, refs):
    segf = fold(seg)
    cands = []
    for r in refs:
        if r["year"] != year:
            continue
        first = fold(r["first"]).strip()
        if not first:
            continue
        # group names like "Qwen Team" or surnames like "Murali Krishnan"
        if re.search(r"(?<![a-z])" + re.escape(first) + r"(?![a-z])", segf):
            cands.append(r)
    if len(cands) <= 1:
        return cands
    # disambiguate by initials ("A. Singh", "S. K. Singh") or by further author names
    scored = []
    for r in cands:
        sc = 0
        if r["initials"]:
            ini = r["initials"].replace("-", " ").split()
            pat = r"\s?".join(re.escape(fold(i)) for i in ini) + r"\s" + re.escape(fold(r["first"]))
            if re.search(r"(?<![a-z])" + pat, segf):
                sc += 3
        for s in r["surnames"][1:4]:
            if re.search(r"(?<![a-z])" + re.escape(fold(s)) + r"(?![a-z])", segf):
                sc += 1
        scored.append((sc, r))
    etal = "et al" in segf
    # ordered author prefix, e.g. "Z. Li, Su, Yang, et al." must match the first three surnames in order
    lead = re.split(r",?\s*et al", segf)[0]
    names = [re.sub(r"^(?:[a-zà-þ]\.\s?)+", "", x.strip()).strip() for x in re.split(r",\s*|\s&\s|\sand\s", lead) if x.strip()]
    names = [x for x in names if x]
    rescored0 = []
    for sc, r in scored:
        if len(names) >= 2:
            want = [fold(x) for x in r["surnames"][:len(names)]]
            got = names[-len(want):]
            if got == want:
                sc += 5
        rescored0.append((sc, r))
    scored = rescored0
    rescored = []
    for sc, r in scored:
        n = r["n_auth"]
        if etal and n >= 3:
            sc += 1
        if not etal and n == 1:
            sc += 1
        if not etal and n == 2 and fold(r["surnames"][1]) in segf:
            sc += 2
        rescored.append((sc, r))
    scored = rescored
    scored.sort(key=lambda x: -x[0])
    if scored[0][0] > scored[1][0]:
        return [scored[0][1]]
    return [r for s, r in scored if s == scored[0][0]]


def check_author_form(seg, r, shared_surnames):
    """Return a list of APA author-form problems for one citation."""
    probs = []
    segf = fold(seg)
    if r["n_auth"] >= 3:
        if "et al" not in segf:
            probs.append("3+ authors without 'et al.'")
    elif r["n_auth"] == 2:
        s2 = fold(r["surnames"][1])
        if s2 not in segf:
            probs.append("2 authors but second author missing")
    first = fold(r["first"])
    if first in shared_surnames and r["initials"]:
        ini = r["initials"].replace("-", " ").split()
        pat = r"\s?".join(re.escape(fold(i)) for i in ini) + r"\s" + re.escape(first)
        if not re.search(r"(?<![a-z])" + pat, segf):
            probs.append("first author shares surname with another entry: initials required")
    return probs


# ----------------------------------------------------------------------------- headings
def headings(text):
    out = []
    for m in re.finditer(r"^(#{1,6})\s+(.*)$", strip_comments(text), re.M):
        out.append((len(m.group(1)), m.group(2).strip()))
    return out


def section_numbers(texts):
    nums = set()
    for t in texts:
        for lvl, h in headings(t):
            m = re.match(r"^([0-9]+(?:\.[0-9]+)*|[A-Z](?:\.[0-9]+)*)\s", h)
            if m:
                nums.add(m.group(1))
            m = re.match(r"^CHAPTER ([0-9]+):", h)
            if m:
                nums.add(m.group(1))
            m = re.match(r"^APPENDIX ([A-Z]):", h)
            if m:
                nums.add(m.group(1))
    return nums


# ----------------------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--no-write", action="store_true")
    args = ap.parse_args()

    front = read(FRONT)
    chap = {n: read(n) for n in CHAPTERS}
    appx = read(APPX)
    paper = read(PAPER)

    # ---- split references
    bodies, blocks, tails = {}, {}, {}
    for n in CHAPTERS:
        bodies[n], blocks[n], tails[n] = split_refs(chap[n])
    appx_body, appx_refs, appx_tail = split_refs(appx)
    paper_body, paper_refs, _ = split_refs(paper)

    report = []
    P = report.append
    problems = collections.Counter()

    # ---- tails after a references block (material that should have moved elsewhere)
    for n in CHAPTERS:
        if strip_comments(tails[n]).strip().strip("-").strip():
            P(f"WARNING {n}: material after the reference list ({len(tails[n].split())} words) "
              f"is not part of the chapter body; move it (e.g. to an appendix).")
            problems["tail"] += 1

    # ---- merged references
    pooled = []          # (entry, source)
    for n in CHAPTERS:
        for e in ref_entries(blocks[n]):
            pooled.append((e, n))
    for e in ref_entries(appx_refs):
        pooled.append((e, APPX))
    parsed = {}
    unparsed = []
    sources = collections.defaultdict(list)
    for e, src in pooled:
        sources[e].append(src)
        if e not in parsed:
            p = parse_entry(e)
            if p is None:
                unparsed.append((e, src))
            else:
                parsed[e] = p
    refs = sorted(parsed.values(), key=apa_sort_key)
    # conflicts: same URL or same (first surname, year, title start) with different text
    by_url = collections.defaultdict(set)
    by_key = collections.defaultdict(set)
    for r in refs:
        if r["url"]:
            u = r["url"].lower().rstrip("/")
            u = re.sub(r"v\d+$", "", u)
            by_url[u].add(r["text"])
        by_key[(fold(r["auth"]), r["year"][:4], fold(r["title"])[:25])].add(r["text"])
    conflicts = []
    for k, v in list(by_url.items()) + list(by_key.items()):
        if len(v) > 1:
            conflicts.append(sorted(v))
    seen = set()
    uniq_conf = []
    for c in conflicts:
        t = tuple(c)
        if t not in seen:
            seen.add(t)
            uniq_conf.append(c)
    # same author string + same year label for different works -> suffix letters needed
    dup_label = collections.defaultdict(list)
    for r in refs:
        dup_label[(fold(r["auth"]), r["year"])].append(r)
    label_clash = [v for v in dup_label.values() if len(v) > 1]
    # suffix letters present but only one work for that author and year stem
    stems = collections.defaultdict(list)
    for r in refs:
        stems[(fold(r["auth"]), r["year"][:4] if not r["year"].startswith("n.d") else "n.d.")].append(r)
    orphan_suffix = []
    suffix_order = []
    for k, v in stems.items():
        sufs = [r["year"][4:] if not r["year"].startswith("n.d") else r["year"][4:].lstrip("-") for r in v]
        if len(v) == 1 and sufs[0]:
            orphan_suffix.append(v[0]["text"][:90])
        if len(v) > 1:
            by_title = sorted(v, key=lambda r: re.sub(r"^(a|an|the) ", "", fold(r["title"].replace("*", ""))))
            want = [chr(ord("a") + i) for i in range(len(v))]
            got = [(r["year"][4:].lstrip("-")) for r in by_title]
            if got != want:
                suffix_order.append([r["text"][:80] for r in by_title])

    # ---- body text for checks
    body_texts = [bodies[n] for n in CHAPTERS]
    all_body_for_cites = "\n".join(body_for_citations(b) for b in body_texts + [appx_body, front])

    # ---- citations: in-text -> reference
    surname_initials = collections.defaultdict(set)
    for r in refs:
        surname_initials[fold(r["first"])].add(r["initials"])
    shared = {s for s, v in surname_initials.items() if len([i for i in v if i]) > 1}
    cited = collections.Counter()
    unmatched_cites = []
    ambiguous = []
    form_probs = []
    for name, txt in [(n, bodies[n]) for n in CHAPTERS] + [(APPX, appx_body), (FRONT, front)]:
        t = body_for_citations(txt)
        for seg, y, kind, ctx in find_citations(t):
            c = match_citation(seg, y, refs)
            if not c:
                unmatched_cites.append((name, y, " ".join(ctx.split())))
            elif len(c) > 1:
                ambiguous.append((name, y, " ".join(ctx.split()), [r["text"][:60] for r in c]))
                for r in c:
                    cited[r["text"]] += 1
            else:
                cited[c[0]["text"]] += 1
                for pr in check_author_form(seg, c[0], shared):
                    form_probs.append((name, pr, " ".join(ctx.split())))
    uncited = [r for r in refs if cited[r["text"]] == 0]

    # ---- paper (Appendix F) own list
    paper_ref_list = [parse_entry(e) for e in ref_entries(paper_refs)]
    paper_ref_list = [p for p in paper_ref_list if p]
    pcited = collections.Counter()
    p_unmatched = []
    for seg, y, kind, ctx in find_citations(body_for_citations(paper_body)):
        c = match_citation(seg, y, paper_ref_list)
        if not c:
            p_unmatched.append((y, " ".join(ctx.split())))
        for r in c:
            pcited[r["text"]] += 1
    p_uncited = [r for r in paper_ref_list if pcited[r["text"]] == 0]
    # paper entries that differ from the merged thesis entry of the same work
    merged_by_url = {}
    for r in refs:
        if r["url"]:
            merged_by_url[re.sub(r"v\d+$", "", r["url"].lower().rstrip("/"))] = r["text"]
    paper_diff = []
    for r in paper_ref_list:
        u = re.sub(r"v\d+$", "", r["url"].lower().rstrip("/")) if r["url"] else ""
        if u in merged_by_url and merged_by_url[u] != r["text"]:
            # allowed difference: suffix letter dropped because the paper has one work per author-year
            a = re.sub(r"\((\d{4})[a-z]", r"(\1", merged_by_url[u])
            if a != r["text"]:
                paper_diff.append((r["text"][:100], merged_by_url[u][:100]))

    # ---- captions and numbering
    units = [(n, bodies[n]) for n in CHAPTERS] + [(APPX, appx_body), (PAPER, paper_body)]
    caption_pos = {}
    numbering = []
    for name, txt in units:
        clean = strip_comments(txt)
        caps = collections.defaultdict(list)
        for m in CAPTION_RE.finditer(clean):
            kind, pre, k = m.group(1), m.group(2), int(m.group(3))
            caps[(kind, pre)].append(k)
            caption_pos[(kind, pre, k)] = (name, m.start())
        for (kind, pre), ks in sorted(caps.items()):
            ok = ks == list(range(1, len(ks) + 1))
            numbering.append((name, kind, pre, ks, ok))
            if not ok:
                problems["numbering"] += 1
        # chapter prefix check
        if name in CHAPTERS:
            chn = str(CHAPTERS.index(name) + 1)
            for (kind, pre) in caps:
                if pre != chn:
                    numbering.append((name, kind, pre, caps[(kind, pre)], False))
                    problems["prefix"] += 1

    # ---- image paths
    images = []
    for name, txt in units + [(FRONT, front)]:
        for m in re.finditer(r"!\[[^\]]*\]\(([^)]+)\)", strip_comments(txt)):
            p = m.group(1)
            ok = os.path.exists(os.path.normpath(os.path.join(THESIS, p)))
            images.append((name, p, ok))
            if not ok:
                problems["image"] += 1
    # figure caption directly below an image
    fig_order = []
    for name, txt in units:
        lines = strip_comments(txt).split("\n")
        for i, l in enumerate(lines):
            if l.startswith("!["):
                nxt = next((x for x in lines[i + 1:] if x.strip()), "")
                if not nxt.startswith("Figure "):
                    fig_order.append((name, l[:60]))

    # ---- cross references (Table/Figure)
    xref_unresolved = []
    xref_before = []
    mentions_table_m = []
    for name, txt in units + [(FRONT, front)]:
        clean = STUDENT_RE.sub(" ", strip_comments(txt))
        for m in re.finditer(r"\b(Tables?|Figures?)\s+((?:[0-9]+|[A-Z])\.[0-9]+(?:\s*(?:–|-|,|and|to)\s*(?:(?:[0-9]+|[A-Z])\.)?[0-9]+)*)", clean):
            kind = "Table" if m.group(1).startswith("Table") else "Figure"
            spec = m.group(2)
            # skip the caption itself
            line_start = clean.rfind("\n", 0, m.start()) + 1
            if CAPTION_RE.match(clean[line_start:line_start + 40]) and line_start == m.start():
                continue
            items = re.findall(r"((?:[0-9]+|[A-Z])\.)?([0-9]+)", spec)
            pre = None
            expanded = []
            rng = "–" in spec or "-" in spec or " to " in spec
            for p, k in items:
                if p:
                    pre = p[:-1]
                expanded.append((pre, int(k)))
            if rng and len(expanded) == 2 and expanded[0][0] == expanded[1][0]:
                expanded = [(expanded[0][0], k) for k in range(expanded[0][1], expanded[1][1] + 1)]
            ctxh = clean[max(0, m.start() - 60):m.start()].lower()
            if "handbook" in ctxh:
                continue
            for pre, k in expanded:
                if pre == "M":
                    mentions_table_m.append((name, m.group(0)))
                    continue
                key = (kind, pre, k)
                if key not in caption_pos:
                    xref_unresolved.append((name, f"{kind} {pre}.{k}"))
                    continue
                cname, cpos = caption_pos[key]
                if cname == name and m.start() > cpos:
                    pass
                elif cname == name and m.start() < cpos:
                    pass
                caption_pos.setdefault(("first", kind, pre, k), (name, m.start()))
    # mentioned before the caption (same unit)
    for (kind, pre, k), (name, cpos) in [(kk, v) for kk, v in caption_pos.items() if kk[0] in ("Table", "Figure")]:
        f = caption_pos.get(("first", kind, pre, k))
        if f is None:
            xref_before.append((name, f"{kind} {pre}.{k}", "never mentioned in the text"))
        elif f[0] == name and f[1] > cpos:
            xref_before.append((name, f"{kind} {pre}.{k}", "first mentioned after its caption"))

    # ---- section / chapter / appendix references
    secnums = section_numbers([front] + body_texts + [appx_body, paper_body])
    sec_unresolved = []
    for name, txt in units:
        clean = STUDENT_RE.sub(" ", strip_comments(txt))
        for m in re.finditer(r"\b(Sections?|§)\s*((?:[0-9]+|[A-Z])(?:\.[0-9]+)+(?:\s*(?:–|-|,|and|to)\s*(?:[0-9]+|[A-Z])(?:\.[0-9]+)+)*)", clean):
            for s in re.findall(r"(?:[0-9]+|[A-Z])(?:\.[0-9]+)+", m.group(2)):
                if s not in secnums:
                    # paper sections are F.k; handbook § references are outside the thesis
                    ctx = clean[max(0, m.start() - 30):m.end() + 10]
                    if "handbook" in ctx.lower() or "APA" in ctx:
                        continue
                    sec_unresolved.append((name, s, " ".join(ctx.split())))
        for m in re.finditer(r"\bChapters?\s+([0-9])(?:\s*(?:–|to|and)\s*([0-9]))?", clean):
            for g in m.groups():
                if g and not (1 <= int(g) <= 6):
                    sec_unresolved.append((name, "Chapter " + g, ""))
        for m in re.finditer(r"\bAppendix\s+([A-Z])(?:\.([0-9]+))?\b", clean):
            s = m.group(1) + ("." + m.group(2) if m.group(2) else "")
            ctx = clean[max(0, m.start() - 20):m.end() + 10]
            if s not in secnums and "Appendix R" not in ctx and "template" not in ctx.lower():
                sec_unresolved.append((name, "Appendix " + s, " ".join(ctx.split())))

    # ---- abbreviations
    abbr_rows = re.findall(r"^\| ([^|]+?) \| ([^|]+?) \|$", front.split("### Abbreviations")[1].split("###")[0], re.M)
    abbr_rows = [(a.strip(), b.strip()) for a, b in abbr_rows if a.strip() not in ("Abbreviation", "---")]
    body_plain = "\n".join(STUDENT_RE.sub(" ", strip_comments(b)) for b in body_texts)
    # drop headings, captions and table rows for "first use in running text"
    run_lines = []
    for l in body_plain.split("\n"):
        s = l.strip()
        if s.startswith("#") or s.startswith("![") or s.startswith("|") or CAPTION_RE.match(s) or re.match(r"^Note[.:] ", s):
            continue
        run_lines.append(l)
    running = "\n".join(run_lines)
    abbr_report = []
    for abbr, meaning in abbr_rows:
        forms = [f.strip() for f in abbr.split(",")]
        form = forms[0]
        if form.startswith("-") or "_" in form or "/" in form:
            continue
        m = re.search(r"(?<![\w\-])" + re.escape(form) + r"(?:s)?(?![\w])", running)
        if not m:
            abbr_report.append((form, "not used in Chapters 1-6", ""))
            continue
        pos = m.start()
        ctx = running[max(0, pos - 140):pos + len(form) + 140]
        defined = False
        if running[pos - 1:pos] == "(":
            defined = True                                   # "expansion (ABBR"
        after = running[pos + len(form):pos + len(form) + 80]
        if re.match(r"s?\s*\(", after):
            defined = True                                   # "ABBR (expansion)"
        words = [w for w in re.findall(r"[A-Za-z]{4,}", meaning) if w.lower() not in ("type", "gguf", "with", "used")]
        near = running[max(0, pos - 90):pos + len(form) + 60].lower()
        if words and sum(1 for w in words[:3] if w.lower() in near) >= min(2, len(words[:3])):
            defined = True
        abbr_report.append((form, "defined at first use" if defined else "NOT defined at first use",
                            " ".join(running[max(0, pos - 60):pos + len(form) + 40].split())))

    # ---- style checks
    style = []
    for n in CHAPTERS:
        hs = headings(bodies[n])
        if not hs or not re.match(r"^CHAPTER [0-9]: [A-Z ,]+$", hs[0][1]):
            style.append((n, "chapter title not in the form 'CHAPTER N: TITLE IN CAPITALS'"))
        lv2 = [h for l, h in hs if l == 2]
        if lv2 and "Introduction" not in lv2[0]:
            style.append((n, f"first section is '{lv2[0]}', not an introduction"))
        if lv2 and "Summary" not in lv2[-1]:
            style.append((n, f"last section is '{lv2[-1]}', not a summary"))
        for l, h in hs:
            m = re.match(r"^([0-9]+(?:\.[0-9]+)*)\s", h)
            if m and m.group(1).count(".") > 3:
                style.append((n, f"heading deeper than 4 levels: {h}"))
            if l == 3 and m:
                words = h.split()[1:]
                small = {"a", "an", "and", "as", "at", "by", "for", "from", "in", "of", "on", "or", "per", "the", "to", "versus", "vs", "with"}
                low = [w for w in words[1:] if w[0].islower() and w.lower() not in small]
                if low:
                    style.append((n, f"level-3 heading not in title case: {h}"))
    term_patterns = {
        "back-end (use 'backend')": r"\b[Bb]ack-ends?\b",
        "model name variant": r"\bQwen ?3\.5-[24]B\b(?!\]|\*)|\bQwen 3\.5\b|\bPhi-4 mini\b|\bPhi 4 mini\b|\bGemma-4\b|\bGemma4\b|\bLlama-3\.2\b|\bLlama 3\.2-1B\b",
        "version name variant": r"\bQ4_K_M_imml\b|\bQ4KM\b|\bq4_k_m\b|\bQ2_K_imml\b|\bQ3_K_M_imml\b",
        "'no effect' (allowed only as 'never \"no effect\"')": r"no effect",
        "human-aligned (check qualification)": r"human-aligned",
        "percentage without space": r"\d%",
        "device 'Mac M1' variant": r"\bMac M1\b|\bMacBook M1\b",
    }
    term_hits = []
    for name, txt in units + [(FRONT, front)]:
        clean = re.sub(r"\"[^\"\n]{0,200}\"|“[^”\n]{0,200}”", " ", STUDENT_RE.sub(" ", strip_comments(txt)))
        clean = re.sub(r"`[^`\n]*`", " ", clean)
        clean = re.sub(r"https?://\S+", " ", clean)
        for label, pat in term_patterns.items():
            for m in re.finditer(pat, clean):
                ctx = " ".join(clean[max(0, m.start() - 50):m.end() + 40].split())
                if label.startswith("'no effect'") and ("never" in ctx or "not 'no effect'" in ctx or "not \"no effect\"" in ctx or "No detectable difference\" is not" in ctx or "is not \"no effect\"" in ctx or "or causes mild improvement" in ctx):
                    continue
                term_hits.append((name, label, ctx))
    # OUKITEL first mention per chapter should carry the SoC
    for n in CHAPTERS:
        clean = STUDENT_RE.sub(" ", strip_comments(bodies[n]))
        clean = "\n".join(l for l in clean.split("\n") if not l.strip().startswith("|") and not CAPTION_RE.match(l.strip()))
        m = re.search(r"OUKITEL C51", clean)
        if m and "(Unisoc T606" not in clean[m.end():m.end() + 16]:
            term_hits.append((n, "first OUKITEL C51 mention without '(Unisoc T606)'", " ".join(clean[m.start():m.end() + 40].split())))

    # ---- word counts
    wc = [(n, prose_words(bodies[n])) for n in CHAPTERS]
    total = sum(w for _, w in wc)
    abstract = front.split("## ABSTRACT", 1)[1].split("\n## ", 1)[0]
    abstract_par = [l for l in strip_comments(abstract).split("\n") if l.strip() and l.strip() != "---" and not l.startswith("**") and not l.startswith("[[")]
    abstract_words = sum(len(l.split()) for l in abstract_par)

    # ---- assemble
    ref_lines = ["# REFERENCES", "",
                 "<!-- Merged by fyp-bench/scripts/analysis/final/assemble_thesis.py from the '## References' sections of "
                 "Chapters 1-6 and the appendices (deduplicated by exact text; APA 7 order). Convention: works are dated by "
                 "the year of the version consulted: the published version where it was read, otherwise the year of first "
                 "arXiv posting, with the version read in the identifier and URL. Software, model cards and GitHub items "
                 "carry the access date. The research paper in Appendix F keeps its own list. -->", ""]
    for r in refs:
        ref_lines.append(r["text"])
        ref_lines.append("")
    notes = []
    for n in CHAPTERS:
        for c in ref_comments(blocks[n]):
            notes.append(f"<!-- (reference notes from {n}) " + c[4:])
    for c in ref_comments(appx_refs):
        notes.append(f"<!-- (reference notes from {APPX}) " + c[4:])
    ref_lines += notes
    merged_refs = "\n".join(ref_lines).rstrip() + "\n"

    # appendices: replace the Appendix F placeholder with the paper
    mF = re.search(r"^# APPENDIX F: RESEARCH PAPER\s*$.*?(?=^# APPENDIX G)", appx_body, re.S | re.M)
    if mF:
        appx_full = appx_body[:mF.start()] + paper.rstrip() + "\n\n" + appx_body[mF.end():]
    else:
        appx_full = appx_body + "\n\n" + paper
        P("WARNING: Appendix F placeholder not found; the paper was appended at the end.")
    parts = [front.rstrip()] + [bodies[n].rstrip() for n in CHAPTERS] + [merged_refs.rstrip(), appx_full.rstrip()]
    full = ("<!-- THESIS_FULL.md: generated by fyp-bench/scripts/analysis/final/assemble_thesis.py; do not edit by hand. "
            "Edit the chapter files in FYP Guide/thesis/ and re-run. Order: handbook Table 8.1 (front matter, Chapters 1-6, "
            "References, Appendix A Research Ethics Approval, Appendices B-H). HTML comments are verification notes and are "
            "stripped at export. -->\n\n" + "\n\n<!-- PAGE BREAK -->\n\n".join(parts) + "\n")
    if not args.no_write:
        with open(OUT, "w", encoding="utf-8") as f:
            f.write(full)

    # ---- print report
    print("=" * 78)
    print("ASSEMBLY REPORT (assemble_thesis.py)")
    print("=" * 78)
    for l in report:
        print(l)
    print("\n1. PROSE WORD COUNT (body, Chapters 1-6; handbook 15,000-20,000)")
    for n, w in wc:
        print(f"   {n:32s} {w:6,d}")
    flag = "within" if 15000 <= total <= 20000 else "OUTSIDE"
    print(f"   {'TOTAL':32s} {total:6,d}  ({flag} the 15,000-20,000 range)")
    print(f"   Abstract paragraph: {abstract_words} words (handbook 300-500)")
    print(f"   Appendix F paper prose (not counted): {prose_words(paper_body):,d}; appendices A-H prose (not counted): {prose_words(appx_body):,d}")

    print("\n2. TABLE AND FIGURE NUMBERING")
    for name, kind, pre, ks, ok in numbering:
        rng = f"{pre}.1-{pre}.{max(ks)}" if ks else "-"
        print(f"   {'OK ' if ok else 'BAD'} {name:32s} {kind:6s} {rng:12s} n={len(ks)}" + ("" if ok else f"  sequence={ks}"))
    for name, l in fig_order:
        print(f"   BAD {name}: image not directly followed by a 'Figure N.k:' caption: {l}")

    print("\n3. IMAGE PATHS")
    for name, p, ok in images:
        print(f"   {'OK     ' if ok else 'MISSING'} {name}: {p}")

    print("\n4. CITATIONS AND REFERENCES")
    print(f"   merged reference list: {len(refs)} unique entries from {len(pooled)} chapter/appendix entries")
    for e, src in unparsed:
        print(f"   UNPARSED entry ({src}): {e[:100]}")
    print(f"   conflicting variants of one work (same URL/DOI or same author-year-title, different text): {len(uniq_conf)}")
    for c in uniq_conf:
        for v in c:
            print(f"     - {v[:150]}  [{', '.join(sorted(set(sources[v])))}]")
        print("     --")
    print(f"   identical author and year label for different works (suffix letters needed): {len(label_clash)}")
    for v in label_clash:
        for r in v:
            print(f"     - {r['text'][:120]}")
    for t in orphan_suffix:
        print(f"   suffix letter without a second work of the same author and year: {t}")
    for v in suffix_order:
        print(f"   suffix letters not in title order: {v}")
    print(f"   in-text citations without a reference entry: {len(unmatched_cites)}")
    for name, y, ctx in unmatched_cites:
        print(f"     - {name} [{y}]: ...{ctx}...")
    print(f"   ambiguous in-text citations (more than one matching entry): {len(ambiguous)}")
    for name, y, ctx, c in ambiguous:
        print(f"     - {name} [{y}]: ...{ctx}... -> {c}")
    print(f"   APA author-form problems: {len(form_probs)}")
    for name, pr, ctx in form_probs:
        print(f"     - {name}: {pr}: ...{ctx}...")
    print(f"   reference entries never cited in Chapters 1-6, appendices or front matter: {len(uncited)}")
    for r in uncited:
        print(f"     - {r['text'][:120]}  [{', '.join(sorted(set(sources[r['text']])))}]")
    print(f"   Appendix F (own list): {len(paper_ref_list)} entries; unmatched in-text {len(p_unmatched)}; uncited entries {len(p_uncited)}; entries differing from the merged list {len(paper_diff)}")
    for y, ctx in p_unmatched:
        print(f"     - unmatched [{y}]: ...{ctx}...")
    for r in p_uncited:
        print(f"     - uncited: {r['text'][:110]}")
    for a, b in paper_diff:
        print(f"     - differs: paper '{a}' vs merged '{b}'")

    print("\n5. CROSS-REFERENCES")
    print(f"   Table/Figure references that do not resolve: {len(xref_unresolved)}")
    for name, s in xref_unresolved:
        print(f"     - {name}: {s}")
    print(f"   tables/figures not mentioned before they appear: {len(xref_before)}")
    for name, s, why in xref_before:
        print(f"     - {name}: {s}: {why}")
    print(f"   'Table/Figure M.n' (MASTER_ANALYSIS numbering) in thesis text outside comments: {len(mentions_table_m)}")
    for name, s in mentions_table_m:
        print(f"     - {name}: {s}")
    print(f"   Section/Chapter/Appendix references that do not resolve: {len(sec_unresolved)}")
    for name, s, ctx in sec_unresolved:
        print(f"     - {name}: {s}  ({ctx})")

    print("\n6. ABBREVIATIONS (front-matter list; first use in the running text of Chapters 1-6)")
    for form, status, ctx in abbr_report:
        if status != "defined at first use":
            print(f"   {form:12s} {status}  {('...' + ctx + '...') if ctx else ''}")
    print(f"   ({sum(1 for a in abbr_report if a[1] == 'defined at first use')} of {len(abbr_report)} checked abbreviations are defined at first use; the rest are listed above)")

    print("\n7. STYLE AND TERMINOLOGY")
    for n, s in style:
        print(f"   {n}: {s}")
    cnt = collections.Counter((n, l) for n, l, _ in term_hits)
    for (n, l), c in sorted(cnt.items()):
        print(f"   {n}: {l}: {c}")
        for nn, ll, ctx in term_hits:
            if nn == n and ll == l:
                print(f"       ...{ctx}...")
    if not args.no_write:
        print(f"\nwrote {os.path.relpath(OUT, ROOT)} ({len(full.split()):,d} whitespace tokens incl. comments)")


if __name__ == "__main__":
    main()
