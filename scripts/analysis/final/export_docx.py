#!/usr/bin/env python3
"""Export the dissertation (or the research paper alone) from the thesis Markdown to Word (.docx).

Usage (from anywhere):
    ~/myenv/bin/python3 fyp-bench/scripts/analysis/final/export_docx.py [--src DIR] [--draft] [--paper]
                         [--chapters-only [--no-tables]] [--out FILE] [--table-pt 12] [--check-only]

Input: the chapter files ch0_front_matter.md, ch1_*.md ... ch6_*.md, appendices.md and
appendix_F_research_paper.md in --src (default: the token-filled copies written by fill_inputs.py
if FYP Guide/thesis/export_filled/ exists, otherwise FYP Guide/thesis/). The files are never modified.

Output (default):
    FYP Guide/thesis/export/THESIS_ALAMODI_SOHAIB_TP140148.docx         (final)
    FYP Guide/thesis/export/THESIS_ALAMODI_SOHAIB_TP140148_DRAFT.docx   (--draft)
    FYP Guide/thesis/export/Research_Paper_ALAMODI_SOHAIB.docx           (--paper; _DRAFT with --draft)
    FYP Guide/thesis/export/TURNITIN_AI_CHECK_chapters1-6.docx           (--chapters-only: title line and
        Chapters 1-6 with tables, no front matter/references/appendices, for Turnitin's AI-writing
        check, limit 30,000 words; --no-tables writes TURNITIN_AI_CHECK_chapters1-6_no-tables.docx).
        The python-docx word count (paragraphs + table cells) is printed.

Order (APU Thesis/Dissertation Handbook v2.0, Table 8.1): blank page; title page (counted i, not
printed); preliminary pages (ii, iii, ...); Chapters 1-6 (Arabic from 1); one merged reference list
(same rule as assemble_thesis.py: entries pooled from every "## References (...)" block,
deduplicated by exact text, APA 7 order); Appendices A-H with the research paper bound as Appendix F.

Wide tables (whose longest words do not fit 16 cm at 12 pt) are placed on landscape pages (text width
24.7 cm, 3 cm binding margin at the top edge, page numbers continue); --portrait-only disables this.

Format (FYP Guide/05_DISSERTATION_FORMAT.md section 4 and the handbook, sections 8.2-8.6, 9.4):
A4; margins L 3 / R 2 / T 2.5 / B 2.5 cm; footer 1.25 cm; Times New Roman 12 everywhere (also
East-Asian and complex-script mapping, tables, captions, code); 1.5 line spacing (tables, code and
images single); no space between paragraphs; body justified (template "Thesis Body"); chapter
titles in capitals, bold, centred, new page (Heading 1); section headings bold, left, not indented
(Heading 2-4), one line before and none after; table captions above, figure captions below, centred
if one line, left if longer, style Caption with a SEQ field (SEQ Table \\r k) so that
TOC \\c "Table" / "Figure" lists them while keeping the chapter numbers of the Markdown; references
on a new page, hanging indent 0.5 in, double-spaced; abbreviations with a 3 cm tab.

Markers: [[TOC]], [[LOT]], [[LOF]] -> Word fields (if a TABLE OF CONTENTS / LIST OF TABLES /
LIST OF FIGURES page has no marker, the field is inserted anyway); [[INSERT_PDF: path]] -> each
page rendered to PNG (PyMuPDF) and placed one per page; [[INSERT_SIGNED: C|D|E|AI ...]] -> the
template C/D/E wording with a signature and date block (optional "| key=value" fields, e.g.
"[[INSERT_SIGNED: C | passport=... | classification=OPEN ACCESS]]"); [[APU_LOGO]] (or the
[[INSERT_APU_LOGO]]) -> the APU logo taken from template B; [[PAGEBREAK]].
All HTML comments are stripped. w:updateFields is set so Word offers to fill the fields on opening.

Final (non-draft) export refuses to run if any {{TOKEN}}, [[STUDENT ...]], unknown [[...]] marker or
unbalanced HTML comment remains. --draft leaves them visible (highlighted) and writes *_DRAFT.docx.
"""
import argparse
import io
import os
import re
import sys
import zipfile

from docx import Document
from docx.enum.section import WD_SECTION
from docx.enum.table import WD_TABLE_ALIGNMENT
from docx.enum.text import WD_ALIGN_PARAGRAPH, WD_COLOR_INDEX
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.shared import Cm, Pt, RGBColor, Emu

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import assemble_thesis as AT  # noqa: E402  (reference parsing and APA sort, shared with the assembler)

ROOT = AT.ROOT                                   # .../final assignment
GUIDE = os.path.join(ROOT, "FYP Guide")
THESIS = AT.THESIS
EXPORT = os.path.join(THESIS, "export")
TEMPLATES = os.path.join(GUIDE, "Final Project Template (Always refer to the latest version on Knowledge Base)-20261210")
TEMPLATE_B = os.path.join(TEMPLATES, "Thesis Handbook- B (APU) - Title Page APU.docx")
FIG_DIRS = [os.path.join(ROOT, "fyp-bench", "results", "figures", "final"),
            os.path.join(GUIDE, "presentation", "figures"),
            os.path.join(ROOT, "fyp-bench", "results", "figures")]

FRONT, CHAPTERS, APPX, PAPER = AT.FRONT, AT.CHAPTERS, AT.APPX, AT.PAPER

TITLE = "Capability-Resolved Benchmarking of Deployment-Grade Quantization for Small Language Models on Smartphones"
AUTHOR = "ALAMODI SOHAIB MOHAMMED HASAN"
SUPERVISOR = "Dr. Vazeerudeen Abdul Hameed"
DEGREE = "Master of Science in Artificial Intelligence"

FONT = "Times New Roman"
TEXT_W_CM = 16.0           # 21 - 3 - 2
TEXT_H_CM = 24.7           # 29.7 - 2.5 - 2.5
TEXT_W_LAND_CM = 24.7      # landscape page: 29.7 - 2.5 - 2.5 (binding margin 3 cm at the top edge)
LINE = Pt(18)              # one blank line at 1.5 spacing, 12 pt
CHAR_CM = 0.20             # average TNR 12 pt character width, for column widths and caption length

COMMENT_RE = re.compile(r"<!--.*?-->", re.S)
STUDENT_RE = re.compile(r"\[\[STUDENT:.*?\]\]", re.S)
TOKEN_RE = re.compile(r"\{\{[A-Za-z0-9_.:-]+\}\}")
MARKER_RE = re.compile(r"\[\[([A-Z_]+)(?::\s*(.*?))?\]\]", re.S)
KNOWN_MARKERS = {"TOC", "LOT", "LOF", "INSERT_PDF", "INSERT_SIGNED", "INSERT_APU_LOGO", "APU_LOGO", "PAGEBREAK", "STUDENT"}
CAPTION_RE = re.compile(r"^(Table|Figure) ([0-9]+|[A-Z])\.([0-9]+):\s+(.*)$")
IMG_RE = re.compile(r"^!\[([^\]]*)\]\(([^)]+)\)\s*$")
HEAD_RE = re.compile(r"^(#{1,6})\s+(.*?)\s*#*\s*$")
NUM_RE = re.compile(r"^(\s*)(\d+)\.\s+(.*)$")
BUL_RE = re.compile(r"^(\s*)[-*+]\s+(.*)$")
SEP_RE = re.compile(r"^\|?\s*:?-{2,}:?\s*(\|\s*:?-{2,}:?\s*)*\|?\s*$")
ESC_STAR, ESC_PIPE, ESC_US = "\ue000", "\ue001", "\ue002"


# =============================================================================== low-level XML
def set_run_font(run, size=None):
    rpr = run._r.get_or_add_rPr()
    rf = rpr.find(qn("w:rFonts"))
    if rf is None:
        rf = OxmlElement("w:rFonts")
        rpr.insert(0, rf)
    for a in ("w:ascii", "w:hAnsi", "w:eastAsia", "w:cs"):
        rf.set(qn(a), FONT)
    if size:
        run.font.size = Pt(size)
        szcs = rpr.find(qn("w:szCs"))
        if szcs is None:
            szcs = OxmlElement("w:szCs")
            rpr.append(szcs)
        szcs.set(qn("w:val"), str(int(size * 2)))


def style_fonts(style_el, size_half=24):
    """Force TNR (all four slots, no theme fonts) and the size on a w:style element."""
    rpr = style_el.find(qn("w:rPr"))
    if rpr is None:
        rpr = OxmlElement("w:rPr")
        style_el.append(rpr)
    rf = rpr.find(qn("w:rFonts"))
    if rf is None:
        rf = OxmlElement("w:rFonts")
        rpr.insert(0, rf)
    for k in list(rf.attrib):
        del rf.attrib[k]
    for a in ("w:ascii", "w:hAnsi", "w:eastAsia", "w:cs"):
        rf.set(qn(a), FONT)
    if size_half:
        for tag in ("w:sz", "w:szCs"):
            el = rpr.find(qn(tag))
            if el is None:
                el = OxmlElement(tag)
                rpr.append(el)
            el.set(qn("w:val"), str(size_half))


def add_field(paragraph, instr, shown="", dirty=True, size=None):
    def r(child):
        run = paragraph.add_run()
        set_run_font(run, size)
        run._r.append(child)
        return run
    b = OxmlElement("w:fldChar")
    b.set(qn("w:fldCharType"), "begin")
    if dirty:
        b.set(qn("w:dirty"), "true")
    r(b)
    it = OxmlElement("w:instrText")
    it.set(qn("xml:space"), "preserve")
    it.text = f" {instr} "
    r(it)
    s = OxmlElement("w:fldChar")
    s.set(qn("w:fldCharType"), "separate")
    r(s)
    run = paragraph.add_run(shown)
    set_run_font(run, size)
    e = OxmlElement("w:fldChar")
    e.set(qn("w:fldCharType"), "end")
    r(e)
    return run


def set_borders(table, sz=4):
    tblPr = table._tbl.tblPr
    b = OxmlElement("w:tblBorders")
    for side in ("top", "left", "bottom", "right", "insideH", "insideV"):
        el = OxmlElement(f"w:{side}")
        el.set(qn("w:val"), "single")
        el.set(qn("w:sz"), str(sz))
        el.set(qn("w:space"), "0")
        el.set(qn("w:color"), "000000")
        b.append(el)
    tblPr.append(b)


def set_cell_margins(table, cm=0.1):
    tblPr = table._tbl.tblPr
    mar = OxmlElement("w:tblCellMar")
    for side in ("top", "left", "bottom", "right"):
        el = OxmlElement(f"w:{side}")
        el.set(qn("w:w"), str(int(Cm(cm if side in ("left", "right") else 0.03).twips)))
        el.set(qn("w:type"), "dxa")
        mar.append(el)
    tblPr.append(mar)


def set_table_layout_fixed(table, widths_cm):
    tbl = table._tbl
    tblPr = tbl.tblPr
    lay = OxmlElement("w:tblLayout")
    lay.set(qn("w:type"), "fixed")
    tblPr.append(lay)
    tblW = tblPr.find(qn("w:tblW"))
    if tblW is None:
        tblW = OxmlElement("w:tblW")
        tblPr.append(tblW)
    tblW.set(qn("w:type"), "dxa")
    tblW.set(qn("w:w"), str(int(Cm(sum(widths_cm)).twips)))
    grid = tbl.tblGrid
    for gc, w in zip(grid.findall(qn("w:gridCol")), widths_cm):
        gc.set(qn("w:w"), str(int(Cm(w).twips)))
    for row in table.rows:
        for cell, w in zip(row.cells, widths_cm):
            cell.width = Cm(w)


def mark_header_row(row):
    trPr = row._tr.get_or_add_trPr()
    h = OxmlElement("w:tblHeader")
    trPr.append(h)


def add_pgnum(sectPr, fmt, start=None):
    old = sectPr.find(qn("w:pgNumType"))
    if old is not None:
        sectPr.remove(old)
    el = OxmlElement("w:pgNumType")
    el.set(qn("w:fmt"), fmt)
    if start is not None:
        el.set(qn("w:start"), str(start))
    # schema order: ... pgMar, paperSrc, pgBorders, lnNumType, pgNumType, cols ...
    anchor = None
    for tag in ("w:cols", "w:formProt", "w:vAlign", "w:noEndnote", "w:titlePg", "w:textDirection",
                "w:bidi", "w:rtlGutter", "w:docGrid"):
        anchor = sectPr.find(qn(tag))
        if anchor is not None:
            break
    if anchor is not None:
        anchor.addprevious(el)
    else:
        sectPr.append(el)


# =============================================================================== schema order
_ORDER = {
    "rPr": "rStyle rFonts b bCs i iCs caps smallCaps strike dstrike outline shadow emboss imprint noProof snapToGrid "
           "vanish webHidden color spacing w kern position sz szCs highlight u effect bdr shd fitText vertAlign rtl "
           "cs em lang eastAsianLayout specVanish oMath rPrChange",
    "pPr": "pStyle keepNext keepLines pageBreakBefore framePr widowControl numPr suppressLineNumbers pBdr shd tabs "
           "suppressAutoHyphens kinsoku wordWrap overflowPunct topLinePunct autoSpaceDE autoSpaceDN bidi "
           "adjustRightInd snapToGrid spacing ind contextualSpacing mirrorIndents suppressOverlap jc textDirection "
           "textAlignment textboxTightWrap outlineLvl divId cnfStyle rPr sectPr pPrChange",
    "tblPr": "tblStyle tblpPr tblOverlap bidiVisual tblStyleRowBandSize tblStyleColBandSize tblW jc tblCellSpacing "
             "tblInd tblBorders shd tblLayout tblCellMar tblLook tblCaption tblDescription",
    "trPr": "cnfStyle divId gridBefore gridAfter wBefore wAfter cantSplit trHeight tblHeader tblCellSpacing jc hidden",
    "tcPr": "cnfStyle tcW gridSpan hMerge vMerge tcBorders shd noWrap tcMar textDirection tcFitText vAlign hideMark",
    "sectPr": "headerReference footerReference footnotePr endnotePr type pgSz pgMar paperSrc pgBorders lnNumType "
              "pgNumType cols formProt vAlign noEndnote titlePg textDirection bidi rtlGutter docGrid printerSettings "
              "sectPrChange",
    "settings": "writeProtection view zoom removePersonalInformation removeDateAndTime doNotDisplayPageBoundaries "
                "displayBackgroundShape printPostScriptOverText printFractionalCharacterWidth printFormsData "
                "embedTrueTypeFonts embedSystemFonts saveSubsetFonts saveFormsData mirrorMargins alignBordersAndEdges "
                "bordersDoNotSurroundHeader bordersDoNotSurroundFooter gutterAtTop hideSpellingErrors "
                "hideGrammaticalErrors activeWritingStyle proofState formsDesign attachedTemplate linkStyles "
                "stylePaneFormatFilter stylePaneSortMethod documentType mailMerge revisionView trackRevisions "
                "doNotTrackMoves doNotTrackFormatting documentProtection autoFormatOverride styleLockTheme "
                "styleLockQFSet defaultTabStop autoHyphenation consecutiveHyphenLimit hyphenationZone "
                "doNotHyphenateCaps showEnvelope summaryLength clickAndTypeStyle defaultTableStyle evenAndOddHeaders "
                "bookFoldRevPrinting bookFoldPrinting bookFoldPrintingSheets drawingGridHorizontalSpacing "
                "drawingGridVerticalSpacing displayHorizontalDrawingGridEvery displayVerticalDrawingGridEvery "
                "doNotUseMarginsForDrawingGridOrigin drawingGridHorizontalOrigin drawingGridVerticalOrigin "
                "doNotShadeFormData noPunctuationKerning characterSpacingControl printTwoOnOne strictFirstAndLastChars "
                "noLineBreaksAfter noLineBreaksBefore savePreviewPicture doNotValidateAgainstSchema saveInvalidXml "
                "ignoreMixedContent alwaysShowPlaceholderText doNotDemarcateInvalidXml saveXmlDataOnly "
                "useXSLTWhenSaving saveThroughXslt showXMLTags alwaysMergeEmptyNamespace updateFields "
                "hdrShapeDefaults footnotePr endnotePr compat docVars rsids mathPr attachedSchema themeFontLang "
                "clrSchemeMapping doNotIncludeSubdocsInStats doNotAutoCompressPictures forceUpgrade captions "
                "readModeInkLockDown smartTagType schemaLibrary shapeDefaults doNotEmbedSmartTags decimalSymbol "
                "listSeparator",
}
_ORDER = {qn("w:" + k): {qn("w:" + t): i for i, t in enumerate(v.split())} for k, v in _ORDER.items()}


def normalize_order(root):
    """Sort the children of rPr/pPr/tblPr/trPr/tcPr/sectPr/settings into schema order (Word is strict)."""
    for el in root.iter(*_ORDER.keys()):
        order = _ORDER[el.tag]
        kids = list(el)
        if len(kids) < 2:
            continue
        srt = sorted(kids, key=lambda c: order.get(c.tag, len(order)))
        if srt != kids:
            for c in kids:
                el.remove(c)
            for c in srt:
                el.append(c)


def normalize_document(doc):
    normalize_order(doc.element)
    normalize_order(doc.styles.element)
    normalize_order(doc.settings.element)
    for sec in doc.sections:
        if not sec.footer.is_linked_to_previous:
            normalize_order(sec.footer._element)


# =============================================================================== styles
def setup_styles(doc):
    st = doc.styles
    styles_el = st.element
    # document defaults: TNR in all four font slots, 12 pt, en-GB
    dd = styles_el.find(qn("w:docDefaults"))
    rpd = dd.find(qn("w:rPrDefault"))
    rpr = rpd.find(qn("w:rPr"))
    rf = rpr.find(qn("w:rFonts"))
    for k in list(rf.attrib):
        del rf.attrib[k]
    for a in ("w:ascii", "w:hAnsi", "w:eastAsia", "w:cs"):
        rf.set(qn(a), FONT)
    for tag in ("w:sz", "w:szCs"):
        el = rpr.find(qn(tag))
        if el is None:
            el = OxmlElement(tag)
            rpr.append(el)
        el.set(qn("w:val"), "24")
    lang = rpr.find(qn("w:lang"))
    if lang is None:
        lang = OxmlElement("w:lang")
        rpr.append(lang)
    lang.set(qn("w:val"), "en-GB")
    lang.set(qn("w:eastAsia"), "en-GB")
    lang.set(qn("w:bidi"), "ar-SA")
    # every font reference in styles.xml (styles, table-style parts, defaults): no theme fonts, TNR
    for rf_el in styles_el.iter(qn("w:rFonts")):
        for k in list(rf_el.attrib):
            del rf_el.attrib[k]
        for a in ("w:ascii", "w:hAnsi", "w:eastAsia", "w:cs"):
            rf_el.set(qn(a), FONT)

    def para(name, size=12, bold=False, italic=False, align=None, line=1.5, before=0, after=0,
             keep_next=False, page_break=False, left=None, hanging=None, first=None, base=None):
        try:
            s = st[name]
        except KeyError:
            from docx.enum.style import WD_STYLE_TYPE
            s = st.add_style(name, WD_STYLE_TYPE.PARAGRAPH)
            s.base_style = st[base or "Normal"]
            s.quick_style = True
        f = s.font
        f.name = FONT
        f.size = Pt(size)
        f.bold = bold
        f.italic = italic
        f.underline = False
        f.color.rgb = RGBColor(0, 0, 0)
        style_fonts(s.element, size_half=int(size * 2))
        pf = s.paragraph_format
        if align is not None:
            pf.alignment = align
        pf.line_spacing = line
        pf.space_before = Pt(before)
        pf.space_after = Pt(after)
        pf.keep_with_next = keep_next
        pf.page_break_before = page_break
        pf.widow_control = True
        pf.left_indent = Cm(left) if left is not None else Cm(0)
        pf.first_line_indent = (Cm(-hanging) if hanging else (Cm(first) if first else Cm(0)))
        return s

    para("Normal", align=WD_ALIGN_PARAGRAPH.JUSTIFY)
    para("Heading 1", bold=True, align=WD_ALIGN_PARAGRAPH.CENTER, before=0, after=18, keep_next=True,
         page_break=True)
    for lvl in (2, 3, 4):
        para(f"Heading {lvl}", bold=True, align=WD_ALIGN_PARAGRAPH.LEFT, before=18, after=0, keep_next=True)
    for lvl in (5, 6):
        para(f"Heading {lvl}", bold=True, align=WD_ALIGN_PARAGRAPH.LEFT, before=18, after=0, keep_next=True)
    para("Caption", align=WD_ALIGN_PARAGRAPH.CENTER, line=1.5)
    para("Title Page", align=WD_ALIGN_PARAGRAPH.CENTER, base="Normal")
    para("Prelim Subheading", bold=True, align=WD_ALIGN_PARAGRAPH.LEFT, before=18, keep_next=True)
    para("Paper Title", bold=True, align=WD_ALIGN_PARAGRAPH.CENTER, before=18, after=18, keep_next=True)
    para("Paper Heading 2", bold=True, align=WD_ALIGN_PARAGRAPH.LEFT, before=18, keep_next=True)
    para("Paper Heading 3", bold=True, align=WD_ALIGN_PARAGRAPH.LEFT, before=18, keep_next=True)
    para("Reference", align=WD_ALIGN_PARAGRAPH.LEFT, line=2.0, left=1.27, hanging=1.27)
    para("Table Text", size=12, align=WD_ALIGN_PARAGRAPH.LEFT, line=1.0)
    para("Code", size=12, align=WD_ALIGN_PARAGRAPH.LEFT, line=1.0, left=0.5)
    para("Block Quote", align=WD_ALIGN_PARAGRAPH.JUSTIFY, left=1.27)
    para("List Item", align=WD_ALIGN_PARAGRAPH.JUSTIFY, left=0.75, hanging=0.75)
    para("Abbreviation", align=WD_ALIGN_PARAGRAPH.LEFT, left=3.0, hanging=3.0)
    para("Figure", align=WD_ALIGN_PARAGRAPH.CENTER, line=1.0, keep_next=True)
    para("Field", align=WD_ALIGN_PARAGRAPH.LEFT)
    for name in ("Header", "Footer"):
        para(name, align=WD_ALIGN_PARAGRAPH.CENTER, line=1.0)
    # TOC entry styles (Word creates them on update; define them so they are TNR 12, 1.5 spacing)
    for lvl in range(1, 5):
        s = para(f"TOC {lvl}", align=WD_ALIGN_PARAGRAPH.LEFT, left=0.5 * (lvl - 1) if lvl > 1 else 0)
        builtin_name(s, f"toc {lvl}")
    builtin_name(para("Table of Figures", align=WD_ALIGN_PARAGRAPH.LEFT), "table of figures")
    # Heading 1-4 must remain the outline levels Word uses for TOC \o; paper/prelim headings must not
    for name in ("Prelim Subheading", "Paper Title", "Paper Heading 2", "Paper Heading 3"):
        ppr = st[name].element.get_or_add_pPr()
        ol = OxmlElement("w:outlineLvl")
        ol.set(qn("w:val"), "9")
        ppr.append(ol)


def builtin_name(style, internal):
    """Give an added style Word's internal built-in name (e.g. 'toc 1') so Word uses it for TOC entries."""
    nm = style.element.find(qn("w:name"))
    nm.set(qn("w:val"), internal)
    return style


def settings_update_fields(doc):
    s = doc.settings.element
    uf = OxmlElement("w:updateFields")
    uf.set(qn("w:val"), "true")
    s.append(uf)


# =============================================================================== inline markdown
INLINE_RE = re.compile(
    r"(?P<student>\[\[STUDENT:.*?\]\])"
    r"|(?P<token>\{\{[A-Za-z0-9_.:-]+\}\})"
    r"|(?P<code>`[^`]+`)"
    r"|(?P<bold>\*\*(?=\S)(?:.+?)(?<=\S)\*\*)"
    r"|(?P<ital>\*(?=[^\s*])(?:[^*]+?)(?<=[^\s*])\*)"
    r"|(?P<link>(?<!!)\[[^\]]+\]\([^)\s]+\))", re.S)


def unescape(s):
    return s.replace(ESC_STAR, "*").replace(ESC_PIPE, "|").replace(ESC_US, "_")


def protect(s):
    return s.replace("\\*", ESC_STAR).replace("\\|", ESC_PIPE).replace("\\_", ESC_US)


def inline_runs(text, bold=False, italic=False):
    """Split inline Markdown into (text, bold, italic, highlight) segments."""
    out = []
    pos = 0
    for m in INLINE_RE.finditer(text):
        if m.start() > pos:
            out.append((text[pos:m.start()], bold, italic, False))
        k = m.lastgroup
        s = m.group(0)
        if k in ("student", "token"):
            out.append((s, bold, italic, True))
        elif k == "code":
            out.append((s[1:-1], bold, italic, False))
        elif k == "bold":
            out.extend(inline_runs(s[2:-2], True, italic))
        elif k == "ital":
            out.extend(inline_runs(s[1:-1], bold, True))
        elif k == "link":
            lm = re.match(r"\[([^\]]+)\]\(([^)\s]+)\)", s)
            label, url = lm.group(1), lm.group(2)
            out.extend(inline_runs(label, bold, italic))
            if label.strip() != url.strip():
                out.append((f" ({url})", bold, italic, False))
        pos = m.end()
    if pos < len(text):
        out.append((text[pos:], bold, italic, False))
    return out


def add_inline(p, text, size=None, bold=False, italic=False, draft=True):
    for seg, b, i, hl in inline_runs(protect(text), bold, italic):
        seg = unescape(seg)
        parts = seg.split("\n")
        for j, part in enumerate(parts):
            if j:
                p.add_run().add_break()
            if not part:
                continue
            r = p.add_run(part)
            r.bold = b or None
            r.italic = i or None
            set_run_font(r, size)
            if hl:
                r.font.highlight_color = WD_COLOR_INDEX.YELLOW


# =============================================================================== block parser
def parse_blocks(text):
    """Yield blocks: (kind, payload). Comments must already be stripped."""
    lines = text.split("\n")
    i, n = 0, len(lines)
    blocks = []
    para = []

    def flush():
        if para:
            blocks.append(("para", "\n".join(para)))
            para.clear()

    while i < n:
        line = lines[i]
        s = line.strip()
        if not s:
            flush()
            i += 1
            continue
        if s.startswith("```"):
            flush()
            j = i + 1
            code = []
            while j < n and not lines[j].strip().startswith("```"):
                code.append(lines[j])
                j += 1
            blocks.append(("code", "\n".join(code)))
            i = j + 1
            continue
        m = HEAD_RE.match(line)
        if m and not line.startswith(" "):
            flush()
            blocks.append(("head", (len(m.group(1)), m.group(2))))
            i += 1
            continue
        if re.fullmatch(r"-{3,}|\*{3,}|_{3,}", s):
            flush()
            blocks.append(("rule", None))
            i += 1
            continue
        mk = re.fullmatch(r"\[\[([A-Z_]+)(?::\s*(.*?))?\]\]", s, re.S)
        if mk and mk.group(1) != "STUDENT":
            flush()
            blocks.append(("marker", (mk.group(1), (mk.group(2) or "").strip())))
            i += 1
            continue
        if s.startswith("|") and i + 1 < n and SEP_RE.match(lines[i + 1].strip()):
            flush()
            rows = [s]
            sep = lines[i + 1].strip()
            j = i + 2
            while j < n and lines[j].strip().startswith("|"):
                rows.append(lines[j].strip())
                j += 1
            blocks.append(("table", (rows, sep)))
            i = j
            continue
        mi = IMG_RE.match(s)
        if mi:
            flush()
            blocks.append(("image", (mi.group(1), mi.group(2))))
            i += 1
            continue
        if s.startswith(">"):
            flush()
            q = []
            while i < n and lines[i].strip().startswith(">"):
                q.append(lines[i].strip()[1:].strip())
                i += 1
            blocks.append(("quote", "\n".join(q)))
            continue
        mn, mb = NUM_RE.match(line), BUL_RE.match(line)
        if (mn or mb) and not para:
            kind = "num" if mn else "bul"
            items = []
            while i < n:
                l2 = lines[i]
                a, b = NUM_RE.match(l2), BUL_RE.match(l2)
                if (a and kind == "num") or (b and kind == "bul"):
                    mm = a or b
                    items.append([len(mm.group(1)), (mm.group(2) + "." if a else "•"), mm.group(3) if a else mm.group(2)])
                    i += 1
                elif l2.strip() and items and l2.startswith("  ") and not (a or b):
                    items[-1][2] += "\n" + l2.strip()
                    i += 1
                else:
                    break
            blocks.append(("list", items))
            continue
        para.append(line.rstrip())
        i += 1
    flush()
    return blocks


def split_row(row):
    row = row.strip()
    if row.startswith("|"):
        row = row[1:]
    if row.endswith("|"):
        row = row[:-1]
    return [c.strip() for c in row.split("|")]


def strip_md(s):
    s = re.sub(r"\*\*|`", "", s)
    s = re.sub(r"(?<!\w)\*(?!\s)|(?<!\s)\*(?!\w)", "", s)
    return s


def col_widths(data, pt, text_w):
    """Column widths (cm) from content: min = longest word (header words bold), max = longest cell,
    surplus shared by mean body-cell length. Returns (widths, overflow) where overflow = even the
    longest words do not fit in text_w."""
    ncol = len(data[0])
    cw = CHAR_CM * pt / 12.0
    maxlen = [0] * ncol
    longword = [0] * ncol
    for r in data:
        for j, c in enumerate(r):
            s = strip_md(unescape(c))
            maxlen[j] = max(maxlen[j], len(s))
            longword[j] = max([longword[j]] + [len(w) for w in s.split()])
    pad = 0.4
    hdr_word = [max([0] + [len(w) for w in strip_md(unescape(c)).split()]) for c in data[0]]
    body = data[1:] or data
    mean = [sum(len(strip_md(unescape(r[j]))) for r in body) / len(body) for j in range(ncol)]
    minw = [max(min(lw, 20) * cw, min(hw, 14) * cw * 1.12) + pad for lw, hw in zip(longword, hdr_word)]
    maxw = [max(m, min(ml, 60) * cw + pad) for m, ml in zip(minw, maxlen)]
    overflow = False
    if sum(maxw) <= text_w:
        widths = maxw
        if ncol >= 4 or sum(maxw) > text_w * 0.6:
            f = text_w / sum(maxw)
            widths = [w * f for w in maxw]
    elif sum(minw) >= text_w:
        f = text_w / sum(minw)
        widths = [w * f for w in minw]
        overflow = True
    else:
        extra = text_w - sum(minw)
        want = [max(mn * cw + pad - m, 0) + 0.01 for mn, m in zip(mean, minw)]
        tw = sum(want)
        widths = [m + extra * w / tw for m, w in zip(minw, want)]
        for _ in range(3):      # never wider than the longest cell; give the surplus to the others
            over = sum(max(w - mx, 0) for w, mx in zip(widths, maxw))
            if over < 0.01:
                break
            room = [max(mx - w, 0) for w, mx in zip(widths, maxw)]
            rt = sum(room) or 1
            widths = [min(w, mx) + over * r / rt for w, mx, r in zip(widths, maxw, room)]
    return widths, overflow


def table_data(rows):
    data = [split_row(protect(r)) for r in rows]
    ncol = max(len(r) for r in data)
    return [r + [""] * (ncol - len(r)) for r in data]


# =============================================================================== renderer
class Renderer:
    def __init__(self, doc, draft, src_dirs, paper_mode=False, table_pt=12):
        self.doc = doc
        self.draft = draft
        self.src_dirs = src_dirs
        self.paper_mode = paper_mode
        self.table_pt = table_pt
        self.pending_break = False      # next paragraph starts a new page
        self.no_break_next_h1 = False   # first heading after a section break
        self.pending_space = None       # space before the next paragraph (after a table/figure)
        self.last_table = False
        self.zone = "body"              # front | title | prelim | abbrev | body | refs | paper
        self.issues = []
        self.counts = {"tables": 0, "images": 0, "pdf_pages": 0, "captions_table": 0,
                       "captions_figure": 0, "signed_pages": 0, "fields": 0}
        import tempfile
        self.pdf_tmp = tempfile.mkdtemp(prefix="export_docx_pdf_")   # PNGs are embedded, not kept
        self.title_seen = 0
        self._last_caption = "(uncaptioned)"
        self.sec_plan = []              # per section: (page-number format, start, footer?, landscape?)
        self.landscape = False
        self.text_w = TEXT_W_CM
        self.allow_landscape = True

    # ---------------------------------------------------------------- helpers
    def new_para(self, style="Normal"):
        p = self.doc.add_paragraph(style=style)
        if self.pending_break:
            p.paragraph_format.page_break_before = True
            self.pending_break = False
        if self.pending_space is not None:
            p.paragraph_format.space_before = self.pending_space
            self.pending_space = None
        self.last_table = False
        return p

    def section_break(self, plan):
        self.doc.add_section(WD_SECTION.NEW_PAGE)
        self.sec_plan.append(plan)
        self.pending_break = False
        self.no_break_next_h1 = True

    def set_orientation(self, landscape):
        """Wide tables (longest words wider than 16 cm at the table font size) go on landscape pages
        (text width 24.7 cm), so the handbook's 12 pt minimum can be kept; page numbers continue."""
        if landscape == self.landscape or (landscape and not self.allow_landscape):
            return
        fmt = self.sec_plan[-1][0] if self.sec_plan else "decimal"
        self.section_break((fmt, None, True, landscape))
        self.landscape = landscape
        self.text_w = TEXT_W_LAND_CM if landscape else TEXT_W_CM
        if landscape:
            self.counts["landscape_sections"] = self.counts.get("landscape_sections", 0) + 1

    def is_wide(self, rows):
        data = table_data(rows)
        return col_widths(data, self.table_pt, TEXT_W_CM)[1]

    def resolve(self, path):
        cands = [path] if os.path.isabs(path) else []
        for d in self.src_dirs + [THESIS, GUIDE, ROOT]:
            cands.append(os.path.normpath(os.path.join(d, path)))
        for c in cands:
            if os.path.exists(c):
                return c
        base = os.path.basename(path)
        for d in FIG_DIRS + [os.path.join(GUIDE, "ethics")]:
            c = os.path.join(d, base)
            if os.path.exists(c):
                return c
        return None

    # ---------------------------------------------------------------- blocks
    def heading(self, level, text):
        text = text.strip()
        if self.zone in ("front", "title"):
            return
        if self.zone in ("prelim", "abbrev"):
            if level <= 2:
                style = "Heading 1"
            else:
                style = "Prelim Subheading"
        elif self.zone == "paper":
            if level == 1:
                style = "Heading 1"
            elif self.title_seen == 0 and level == 2:
                style = "Paper Title"
                self.title_seen = 1
            else:
                style = "Paper Heading 2" if level == 2 else "Paper Heading 3"
        else:
            style = f"Heading {min(level, 4)}"
        if style == "Heading 1" and self.paper_mode:
            return
        p = self.doc.add_paragraph(style=style)
        if style == "Heading 1":
            if self.no_break_next_h1:
                p.paragraph_format.page_break_before = False
        elif self.pending_break:
            p.paragraph_format.page_break_before = True
        self.pending_break = False
        self.no_break_next_h1 = False
        self.pending_space = None
        self.last_table = False
        if style == "Heading 1":
            text = text.upper()
        add_inline(p, text, draft=self.draft)
        if style == "Heading 1" and self.zone in ("prelim",):
            self._prelim_heading = text
        return p

    def paragraph(self, text):
        if self.zone == "abbrev":
            pass
        m = CAPTION_RE.match(text.strip()) if "\n" not in text.strip() else None
        if m:
            return self.caption(m)
        if self.zone == "refs":
            p = self.new_para("Reference")
            add_inline(p, text.replace("\n", " "), draft=self.draft)
            return p
        if self.zone == "title":
            return self.title_para(text)
        p = self.new_para("Normal")
        t = text
        if self.last_table_or_note(t):
            p.paragraph_format.space_before = Pt(6)
            p.paragraph_format.alignment = WD_ALIGN_PARAGRAPH.LEFT
            r = p.add_run("Note.")
            r.italic = True
            set_run_font(r)
            t = t[len("Note."):]
            self.pending_space = LINE
        add_inline(p, t, draft=self.draft)
        return p

    def last_table_or_note(self, t):
        return t.startswith("Note.") and (self._after_table if hasattr(self, "_after_table") else False)

    def caption(self, m):
        kind, chap, num, body = m.group(1), m.group(2), m.group(3), m.group(4)
        self._last_caption = f"{kind} {chap}.{num}"
        p = self.new_para("Caption")
        full = f"{kind} {chap}.{num}: {strip_md(body)}"
        long = len(full) * CHAR_CM > TEXT_W_CM - 0.3
        p.paragraph_format.alignment = WD_ALIGN_PARAGRAPH.LEFT if long else WD_ALIGN_PARAGRAPH.CENTER
        r = p.add_run(f"{kind} {chap}.")
        set_run_font(r)
        add_field(p, f"SEQ {kind} \\r {int(num)} \\* ARABIC", shown=str(int(num)), dirty=False)
        r = p.add_run(": ")
        set_run_font(r)
        add_inline(p, body, draft=self.draft)
        self.counts["fields"] += 1
        if kind == "Table":
            self.counts["captions_table"] += 1
            p.paragraph_format.keep_with_next = True
            p.paragraph_format.space_before = LINE
        else:
            self.counts["captions_figure"] += 1
            self.pending_space = LINE
        self._after_table = False
        return p

    def title_para(self, text):
        p = self.new_para("Title Page")
        t = text.strip()
        plain = strip_md(t)
        if STUDENT_RE.fullmatch(t) or TOKEN_RE.fullmatch(t):
            add_inline(p, t, draft=self.draft)
            return p
        idx = self._tp_index
        self._tp_index += 1
        if idx == 0:
            gap = 7
        elif self._tp_prev_title:
            gap = 5 if len(plain) * CHAR_CM * 1.1 < TEXT_W_CM else (4 if len(plain) * CHAR_CM * 1.1 < 2 * TEXT_W_CM else 3)
        elif self._tp_prev_univ and not re.fullmatch(r"(January|February|March|April|May|June|July|August|"
                                                     r"September|October|November|December)\s+\d{4}", plain):
            gap = 0     # discipline cluster directly below the university name (template B)
        else:
            gap = 4
        p.paragraph_format.space_before = Pt(18 * gap)
        self._tp_prev_title = idx == 0
        self._tp_prev_univ = "Asia Pacific University" in plain
        add_inline(p, t, draft=self.draft)
        return p

    def table(self, rows, sep):
        if self.zone == "abbrev":
            return self.abbrev_table(rows)
        aligns = []
        for c in split_row(sep):
            c = c.strip()
            aligns.append(WD_ALIGN_PARAGRAPH.CENTER if c.startswith(":") and c.endswith(":") else
                          WD_ALIGN_PARAGRAPH.RIGHT if c.endswith(":") else WD_ALIGN_PARAGRAPH.LEFT)
        data = table_data(rows)
        ncol = len(data[0])
        aligns += [WD_ALIGN_PARAGRAPH.LEFT] * (ncol - len(aligns))
        if self.pending_break:
            p = self.new_para("Normal")
        t = self.doc.add_table(rows=len(data), cols=ncol)
        t.style = self.doc.styles["Table Grid"]
        t.alignment = WD_TABLE_ALIGNMENT.CENTER
        set_cell_margins(t)
        set_borders(t)
        widths, overflow = col_widths(data, self.table_pt, self.text_w)
        if overflow:
            self.issues.append(f"{self._last_caption}: {ncol} columns; longest words exceed {self.text_w:g} cm at "
                               f"{self.table_pt:g} pt (Word breaks them inside the cell)")
        set_table_layout_fixed(t, widths)
        for i, r in enumerate(data):
            row = t.rows[i]
            if i == 0:
                mark_header_row(row)
            for j, c in enumerate(r):
                cell = row.cells[j]
                p = cell.paragraphs[0]
                p.style = self.doc.styles["Table Text"]
                p.paragraph_format.alignment = aligns[j] if i else WD_ALIGN_PARAGRAPH.LEFT
                add_inline(p, unescape_cell(c), size=self.table_pt, bold=(i == 0), draft=self.draft)
        self.counts["tables"] += 1
        self.pending_space = LINE
        self._last_caption = "(uncaptioned)"
        self.last_table = True
        self._after_table = True
        return t

    def abbrev_table(self, rows):
        for r in rows[1:]:
            cells = split_row(protect(r))
            if len(cells) < 2:
                continue
            p = self.new_para("Abbreviation")
            p.paragraph_format.tab_stops.add_tab_stop(Cm(3.0))
            add_inline(p, unescape_cell(cells[0]), draft=self.draft)
            r_ = p.add_run("\t")
            set_run_font(r_)
            add_inline(p, unescape_cell(" | ".join(cells[1:])), draft=self.draft)

    def image(self, alt, path):
        real = self.resolve(path)
        if self.pending_space is None:
            self.pending_space = LINE
        p = self.new_para("Figure")
        if not real:
            add_inline(p, f"[[MISSING IMAGE: {path}]]", draft=True)
            self.issues.append(f"image not found: {path}")
            return
        self._picture(p, real, TEXT_W_CM, TEXT_H_CM - 4.0)
        self.counts["images"] += 1

    def _picture(self, p, real, max_w, max_h):
        from PIL import Image
        with Image.open(real) as im:
            w, h = im.size
        width = max_w
        if width * h / w > max_h:
            width = max_h * w / h
        p.add_run().add_picture(real, width=Cm(width))

    def code(self, text):
        if self.pending_space is None:
            self.pending_space = Pt(6)
        p = self.new_para("Code")
        lines = text.split("\n")
        for j, l in enumerate(lines):
            if j:
                p.add_run().add_break()
            if l:
                r = p.add_run(l)
                set_run_font(r)
        self.pending_space = Pt(6)

    def quote(self, text):
        p = self.new_para("Block Quote")
        add_inline(p, text, draft=self.draft)

    def lst(self, items):
        for indent, label, text in items:
            p = self.new_para("List Item")
            if indent:
                p.paragraph_format.left_indent = Cm(0.75 + 0.75 * (indent // 2))
            p.paragraph_format.tab_stops.add_tab_stop(p.paragraph_format.left_indent or Cm(0.75))
            r = p.add_run(label + "\t")
            set_run_font(r)
            add_inline(p, text, draft=self.draft)

    def marker(self, name, arg):
        if name == "PAGEBREAK":
            self.pending_break = True
        elif name in ("TOC", "LOT", "LOF"):
            self.toc_field(name)
        elif name == "INSERT_PDF":
            self.insert_pdf(arg)
        elif name == "INSERT_SIGNED":
            self.insert_signed(arg)
        elif name in ("APU_LOGO", "INSERT_APU_LOGO"):
            self.logo()
        else:
            p = self.new_para("Normal")
            add_inline(p, f"[[{name}: {arg}]]" if arg else f"[[{name}]]", draft=True)
            for r in p.runs:
                r.font.highlight_color = WD_COLOR_INDEX.YELLOW
            self.issues.append(f"unknown marker [[{name}]]")

    def toc_field(self, name):
        instr = {"TOC": 'TOC \\o "1-4" \\h \\z \\u', "LOT": 'TOC \\h \\z \\c "Table"',
                 "LOF": 'TOC \\h \\z \\c "Figure"'}[name]
        p = self.new_para("Field")
        add_field(p, instr, shown="[Open in Word and choose Yes to update fields, or select all and press F9, "
                                  "to build this list.]")
        self.counts["fields"] += 1
        self.toc_done.add(name)

    def logo(self):
        p = self.new_para("Title Page")
        try:
            with zipfile.ZipFile(TEMPLATE_B) as z:
                data = z.read("word/media/image1.jpeg")
            p.add_run().add_picture(io.BytesIO(data), width=Emu(1206000))
            self.counts["images"] += 1
        except (OSError, KeyError) as e:
            add_inline(p, "[[APU logo: template B not found]]", draft=True)
            self.issues.append(f"APU logo not inserted: {e}")

    def insert_pdf(self, arg):
        path = arg.split("|")[0].strip()
        real = self.resolve(path)
        if not real:
            p = self.new_para("Normal")
            add_inline(p, "[[Insert the signed approval form PDF here]]", draft=True)
            self.issues.append(f"INSERT_PDF: file not found: {path}")
            return
        try:
            import pymupdf
        except ImportError:
            pymupdf = None
        pngs = []
        os.makedirs(self.pdf_tmp, exist_ok=True)
        stem = re.sub(r"[^A-Za-z0-9_-]+", "_", os.path.splitext(os.path.basename(real))[0])
        if pymupdf is not None:
            d = pymupdf.open(real)
            for k, page in enumerate(d):
                out = os.path.join(self.pdf_tmp, f"{stem}_p{k + 1}.png")
                page.get_pixmap(dpi=200).save(out)
                pngs.append(out)
        else:   # fallback: sips renders the first page only
            out = os.path.join(self.pdf_tmp, f"{stem}_p1.png")
            os.system(f'sips -s format png "{real}" --out "{out}" >/dev/null 2>&1')
            if os.path.exists(out):
                pngs.append(out)
                self.issues.append("INSERT_PDF: PyMuPDF missing, only page 1 rendered with sips")
        if not pngs:
            p = self.new_para("Normal")
            add_inline(p, "[[Insert the signed approval form PDF here]]", draft=True)
            self.issues.append(f"INSERT_PDF: could not render {real}")
            return
        for k, png in enumerate(pngs):
            p = self.new_para("Figure")
            p.paragraph_format.page_break_before = True     # one PDF page per page
            self._picture(p, png, TEXT_W_CM, TEXT_H_CM - 1.5)
            self.counts["pdf_pages"] += 1
        self.pending_break = True

    def insert_signed(self, arg):
        parts = [a.strip() for a in arg.split("|")]
        kind = parts[0].upper()
        kv = {}
        for a in parts[1:]:
            if "=" in a:
                k, v = a.split("=", 1)
                kv[k.strip().lower()] = v.strip()
        dots = "……………………………"
        date = kv.get("date", dots)

        def line(label, value="", tab=6.0, bold_label=False):
            p = self.new_para("Field")
            p.paragraph_format.tab_stops.add_tab_stop(Cm(tab))
            r = p.add_run(label)
            r.bold = bold_label or None
            set_run_font(r)
            r = p.add_run("\t" + value)
            set_run_font(r)
            return p

        def text(t, align=WD_ALIGN_PARAGRAPH.JUSTIFY, before=0):
            p = self.new_para("Normal")
            p.paragraph_format.alignment = align
            p.paragraph_format.space_before = Pt(before)
            add_inline(p, t, draft=self.draft)
            return p

        if kind.startswith("C") or "CONFIDENTIAL" in kind:
            line("Author’s full name:", kv.get("name", AUTHOR))
            line("IC No./Passport No.:", kv.get("passport", dots))
            p = line("Thesis/Project title:", kv.get("title", TITLE))
            p.paragraph_format.left_indent = Cm(6.0)
            p.paragraph_format.first_line_indent = Cm(-6.0)
            text("I declare that this thesis is classified as:", before=36)
            cls = kv.get("classification", "").upper()
            for c in ("CONFIDENTIAL", "RESTRICTED", "OPEN ACCESS"):
                p = self.new_para("Field")
                p.paragraph_format.left_indent = Cm(1.5)
                r = p.add_run(("☒" if cls == c else "☐") + "  " + c)
                set_run_font(r)
            text("I acknowledged that Asia Pacific University of Technology & Innovation (APU) reserves the right as follows:", before=36)
            self.lst([(0, "1.", "The thesis is the property of Asia Pacific University of Technology & Innovation (APU)."),
                      (0, "2.", "The Library of Asia Pacific University of Technology & Innovation (APU) has the right to make copies for the purpose of research only."),
                      (0, "3.", "The Library has the right to make copies of the thesis for academic exchange.")])
            p = line("Author’s Signature:", dots, tab=8.5)
            p.paragraph_format.space_before = Pt(54)
            line("Date:", date, tab=8.5)
            p = line("Supervisor’s Name:", kv.get("supervisor", SUPERVISOR), tab=8.5)
            p.paragraph_format.space_before = Pt(36)
            line("Signature:", dots, tab=8.5)
            line("Date:", kv.get("supervisor_date", dots), tab=8.5)
        elif kind.startswith("D") or "SUPERVISOR" in kind:
            text("“I hereby declare that I have read this thesis and in my opinion this thesis is sufficient in terms "
                 f"of scope and quality for the award of the degree of {kv.get('degree', DEGREE)}”",
                 align=WD_ALIGN_PARAGRAPH.CENTER, before=90)
            p = line("Name of Supervisor:", kv.get("supervisor", SUPERVISOR), tab=6.5)
            p.paragraph_format.space_before = Pt(54)
            line("Signature:", dots, tab=6.5)
            line("Date:", kv.get("supervisor_date", dots), tab=6.5)
        elif kind.startswith("E") or "ORIGINALITY" in kind:
            text("I declare that this thesis entitled", align=WD_ALIGN_PARAGRAPH.CENTER, before=90)
            p = text(f"**{kv.get('title', TITLE)}**", align=WD_ALIGN_PARAGRAPH.CENTER, before=18)
            text("is the result of my own research work except as cited in the references. This thesis has not "
                 "been accepted for any degree and it is not concurrently submitted in candidature of any other degree.",
                 align=WD_ALIGN_PARAGRAPH.CENTER, before=18)
            p = line("Signature:", dots, tab=4.0)
            p.paragraph_format.space_before = Pt(54)
            line("Name:", kv.get("name", AUTHOR), tab=4.0)
            line("Date:", date, tab=4.0)
        else:   # generic signature block (e.g. AI-assistance declaration)
            p = line("Signature:", dots, tab=4.0)
            p.paragraph_format.space_before = Pt(36)
            line("Name:", kv.get("name", AUTHOR), tab=4.0)
            line("Date:", date, tab=4.0)
        self.counts["signed_pages"] += 1

    # ---------------------------------------------------------------- driver
    def render(self, text, zone):
        self.zone = zone
        self._after_table = False
        self._tp_index, self._tp_prev_title, self._tp_prev_univ = 0, False, False
        blocks = parse_blocks(text)
        for bi, (kind, pl) in enumerate(blocks):
            if self.zone not in ("title", "prelim", "abbrev", "front"):
                nxt = blocks[bi + 1] if bi + 1 < len(blocks) else (None, None)
                if kind == "para" and CAPTION_RE.match(pl.strip()) and pl.strip().startswith("Table") \
                        and nxt[0] == "table":
                    self.set_orientation(self.is_wide(nxt[1][0]))
                elif kind == "table" and not (bi and blocks[bi - 1][0] == "para"
                                              and CAPTION_RE.match(blocks[bi - 1][1].strip())):
                    self.set_orientation(self.is_wide(pl[0]))
                elif kind in ("head", "image") and self.landscape:
                    self.set_orientation(False)
            if kind == "head":
                self.heading(*pl)
            elif kind == "para":
                if self.zone == "title" and re.fullmatch(r"\[\[STUDENT: insert the APU logo.*?\]\]", pl.strip(), re.S):
                    self.logo()
                    continue
                self.paragraph(pl)
                self._after_table = False if not pl.startswith("Note.") else self._after_table
            elif kind == "table":
                self.table(*pl)
            elif kind == "image":
                self.image(*pl)
                self._after_table = False
            elif kind == "code":
                self.code(pl)
            elif kind == "quote":
                self.quote(pl)
            elif kind == "list":
                self.lst(pl)
            elif kind == "rule":
                self.pending_break = True
            elif kind == "marker":
                self.marker(*pl)
            if kind not in ("table",) and kind != "para":
                self._after_table = False


def unescape_cell(c):
    return c  # escapes are restored inside add_inline (protect/unescape are idempotent)


# =============================================================================== assembly
def read_src(src, name):
    with open(os.path.join(src, name), encoding="utf-8") as f:
        return f.read()


def merged_references(chap_blocks, appx_refs):
    pooled = []
    for b in chap_blocks:
        pooled += AT.ref_entries(b)
    pooled += AT.ref_entries(appx_refs)
    parsed, unparsed, seen = {}, [], set()
    for e in pooled:
        if e in seen:
            continue
        seen.add(e)
        p = AT.parse_entry(e)
        if p is None:
            unparsed.append(e)
        else:
            parsed[e] = p
    refs = [r["text"] for r in sorted(parsed.values(), key=AT.apa_sort_key)]
    return refs, unparsed, len(pooled)


def preflight(texts, draft):
    """Return list of blocking problems for a final export."""
    probs = []
    for name, t in texts.items():
        if t.count("<!--") != t.count("-->"):
            probs.append(f"{name}: unbalanced HTML comment markers")
        c = COMMENT_RE.sub("", t)
        if "<!--" in c or "-->" in c:
            probs.append(f"{name}: raw HTML comment text remains after stripping")
        for m in TOKEN_RE.finditer(c):
            probs.append(f"{name}: token {m.group(0)}")
        for m in STUDENT_RE.finditer(c):
            probs.append(f"{name}: placeholder {m.group(0)[:90]!r}")
        for m in MARKER_RE.finditer(c):
            if m.group(1) not in KNOWN_MARKERS:
                probs.append(f"{name}: unknown marker [[{m.group(1)}]]")
        if re.search(r"\[\[STUDENT(?!:)", c):
            probs.append(f"{name}: malformed [[STUDENT placeholder")
    return probs


def page_setup(doc, plan):
    """plan: list of (fmt or None, start or None, footer: bool, landscape: bool) per section.
    Portrait: L 3, R 2, T 2.5, B 2.5 cm. Landscape pages are bound with their top edge at the spine, so
    the 3 cm binding margin is the top margin and the 2 cm margin the bottom one (L/R 2.5 cm)."""
    from docx.enum.section import WD_ORIENT
    secs = doc.sections
    assert len(secs) == len(plan), (len(secs), len(plan))
    for k, sec in enumerate(secs):
        fmt, start, footer, land = plan[k]
        if land:
            sec.orientation = WD_ORIENT.LANDSCAPE
            sec.page_width, sec.page_height = Cm(29.7), Cm(21.0)
            sec.left_margin, sec.right_margin = Cm(2.5), Cm(2.5)
            sec.top_margin, sec.bottom_margin = Cm(3.0), Cm(2.0)
        else:
            sec.orientation = WD_ORIENT.PORTRAIT
            sec.page_width, sec.page_height = Cm(21.0), Cm(29.7)
            sec.left_margin, sec.right_margin = Cm(3.0), Cm(2.0)
            sec.top_margin, sec.bottom_margin = Cm(2.5), Cm(2.5)
        sec.footer_distance, sec.header_distance = Cm(1.25), Cm(1.25)
        sec.gutter = Cm(0)
        add_pgnum(sec._sectPr, fmt or "decimal", start)
        ft = sec.footer
        if k == 0:
            ft.is_linked_to_previous = False
            if not footer:
                for p in ft.paragraphs:
                    p.text = ""
        elif footer != plan[k - 1][2] or (k == 1):
            ft.is_linked_to_previous = False
        else:
            ft.is_linked_to_previous = True
            continue
        p = ft.paragraphs[0]
        p.style = doc.styles["Footer"]
        for r in list(p.runs):
            r._r.getparent().remove(r._r)
        if footer:
            p.alignment = WD_ALIGN_PARAGRAPH.CENTER
            add_field(p, "PAGE", shown="1", dirty=False)


def build_thesis(src, draft, table_pt, portrait_only=False):
    texts = {n: read_src(src, n) for n in [FRONT] + CHAPTERS + [APPX, PAPER]}
    doc = Document()
    setup_styles(doc)
    settings_update_fields(doc)
    R = Renderer(doc, draft, [src, THESIS], table_pt=table_pt)
    R.toc_done = set()
    R.allow_landscape = not portrait_only

    # ---- front matter: chunks separated by lone '---' lines: [blank page, title page, prelim pages...]
    front = texts[FRONT]
    chunks = re.split(r"^\s*---\s*$", front, flags=re.M)
    title, prelim = chunks[1] if len(chunks) > 1 else "", "\n\n---\n\n".join(chunks[2:])   # chunks[0] = blank page
    doc.paragraphs[0]._p.getparent().remove(doc.paragraphs[0]._p) if doc.paragraphs else None
    doc.add_paragraph(style="Normal")                     # blank page (section 1, no number)
    R.sec_plan = [(None, None, False, False)]
    R.section_break(("lowerRoman", 1, False, False))      # section 2: title page (counted i, not printed)
    R.render(COMMENT_RE.sub("", title), "title")
    R.section_break(("lowerRoman", None, True, False))    # section 3: preliminary pages, roman
    prelim = COMMENT_RE.sub("", prelim)
    # split the prelim chunk so the abbreviation page tables become tab lists and missing
    # TOC/LOT/LOF markers are supplied
    pages = re.split(r"(?m)^(?=## )", prelim)
    for pg in pages:
        h = re.match(r"## (.*)", pg)
        head = h.group(1).strip().upper() if h else ""
        zone = "abbrev" if head.startswith("LIST OF ABBREVIATIONS") else "prelim"
        R.render(pg, zone)
        for key, name in (("TABLE OF CONTENTS", "TOC"), ("LIST OF TABLES", "LOT"), ("LIST OF FIGURES", "LOF")):
            if head == key and name not in R.toc_done:
                R.toc_field(name)
                R.issues.append(f"{key}: no [[{name}]] marker in the source; field inserted after the heading")
    R.section_break(("decimal", 1, True, False))          # section 4: Chapter 1 onwards, Arabic from 1

    # ---- chapters (reference blocks removed, as assemble_thesis.py)
    blocks = []
    for n in CHAPTERS:
        body, refs, tail = AT.split_refs(texts[n])
        blocks.append(refs)
        R.render(COMMENT_RE.sub("", body), "body")
    appx_body, appx_refs, _ = AT.split_refs(texts[APPX])
    refs, unparsed, pooled = merged_references(blocks, appx_refs)
    for e in unparsed:
        R.issues.append(f"reference not parsed (placed at the end): {e[:80]}")
    R.pending_break = False
    R.set_orientation(False)
    R.render("# REFERENCES", "body")
    R.zone = "refs"
    for e in refs + unparsed:
        R.paragraph(e)

    # ---- appendices with the paper bound as Appendix F
    mF = re.search(r"^# APPENDIX F: RESEARCH PAPER\s*$.*?(?=^# APPENDIX G)", appx_body, re.S | re.M)
    if mF:
        before, after = appx_body[:mF.start()], appx_body[mF.end():]
    else:
        before, after = appx_body, ""
        R.issues.append("Appendix F placeholder not found; paper appended at the end")
    R.render(COMMENT_RE.sub("", before), "body")
    paper_body, paper_refs, _ = AT.split_refs(texts[PAPER])
    render_paper(R, paper_body, paper_refs)
    R.render(COMMENT_RE.sub("", after), "body")

    page_setup(doc, R.sec_plan)
    stats = {"refs": len(refs), "refs_pooled": pooled, "unparsed": len(unparsed)}
    return doc, R, texts, stats


def render_paper(R, paper_body, paper_refs):
    R.title_seen = 0
    R.render(COMMENT_RE.sub("", paper_body), "paper")
    if paper_refs:
        R.render("## References", "paper")
        R.zone = "refs"
        for e in AT.ref_entries(paper_refs):
            R.paragraph(e)
        R.zone = "paper"


def build_paper(src, draft, table_pt, portrait_only=False):
    texts = {PAPER: read_src(src, PAPER)}
    doc = Document()
    setup_styles(doc)
    settings_update_fields(doc)
    R = Renderer(doc, draft, [src, THESIS], paper_mode=True, table_pt=table_pt)
    R.toc_done = set()
    R.sec_plan = [("decimal", 1, True, False)]
    R.allow_landscape = not portrait_only
    body, refs, _ = AT.split_refs(texts[PAPER])
    body = COMMENT_RE.sub("", body)
    m = re.search(r"^## ", body, re.M)              # the paper starts at its title (drop the appendix wrapper)
    body = body[m.start():] if m else body
    if doc.paragraphs:
        doc.paragraphs[0]._p.getparent().remove(doc.paragraphs[0]._p)
    render_paper(R, body, refs)
    page_setup(doc, R.sec_plan)
    return doc, R, texts, {}


def build_chapters_only(src, draft, table_pt, portrait_only=False, with_tables=True):
    """Title line + Chapters 1-6 (chapter reference blocks removed), for Turnitin's AI-writing check."""
    texts = {n: read_src(src, n) for n in CHAPTERS}
    doc = Document()
    setup_styles(doc)
    R = Renderer(doc, draft, [src, THESIS], table_pt=table_pt)
    R.toc_done = set()
    R.sec_plan = [("decimal", 1, True, False)]
    R.allow_landscape = with_tables and not portrait_only
    if not with_tables:
        R.table = lambda rows, sep: None
    if doc.paragraphs:
        doc.paragraphs[0]._p.getparent().remove(doc.paragraphs[0]._p)
    add_inline(doc.add_paragraph(style="Paper Title"), TITLE, draft=draft)
    R.no_break_next_h1 = True
    for n in CHAPTERS:
        body, _, _ = AT.split_refs(texts[n])
        R.render(COMMENT_RE.sub("", body), "body")
    page_setup(doc, R.sec_plan)
    return doc, R, texts, {}


def docx_word_count(path):
    """Words in a .docx as python-docx sees them: body paragraphs + every table cell paragraph."""
    d = Document(path)
    para = sum(len(p.text.split()) for p in d.paragraphs)
    tab = 0
    for t in d.tables:                         # each w:tc once (row.cells repeats merged cells)
        for tc in t._tbl.iter(qn("w:tc")):
            txt = " ".join("".join(x.text or "" for x in p.iter(qn("w:t"))) for p in tc.iter(qn("w:p")))
            tab += len(txt.split())
    return para, tab


# =============================================================================== checks
def md_counts(texts, paper_only=False):
    """Expected counts from the Markdown that is exported (comments stripped)."""
    def n_tables(t):
        ls = t.split("\n")
        return sum(1 for i in range(len(ls) - 1) if ls[i].strip().startswith("|") and SEP_RE.match(ls[i + 1].strip()))
    def n_imgs(t):
        return sum(1 for l in t.split("\n") if IMG_RE.match(l.strip()))
    if paper_only:
        b, _, _ = AT.split_refs(texts[PAPER])
        c = COMMENT_RE.sub("", b)
        return {"tables": n_tables(c), "images": n_imgs(c), "abbrev_tables": 0}
    total_t = total_i = 0
    for n, t in texts.items():
        c = COMMENT_RE.sub("", t)
        if n == APPX:
            body, _, _ = AT.split_refs(t)
            c = COMMENT_RE.sub("", body)
        elif n in CHAPTERS or n == PAPER:
            c = COMMENT_RE.sub("", AT.split_refs(t)[0])
        total_t += n_tables(c)
        total_i += n_imgs(c)
    front = COMMENT_RE.sub("", texts[FRONT])
    m = re.search(r"^## LIST OF ABBREVIATIONS.*?(?=^## |\Z)", front, re.S | re.M)
    ab = n_tables(m.group(0)) if m else 0
    return {"tables": total_t - ab, "images": total_i, "abbrev_tables": ab}


def check_docx(path, expect, R):
    d = Document(path)
    out = []
    land = sum(1 for s in d.sections if s.page_width > s.page_height)
    out.append(f"sections: {len(d.sections)} ({land} landscape for wide tables)")
    for k, s in enumerate(d.sections):
        if k >= 4 and not (k == len(d.sections) - 1):
            continue
        pn = s._sectPr.find(qn("w:pgNumType"))
        fmt = pn.get(qn("w:fmt")) if pn is not None else None
        start = pn.get(qn("w:start")) if pn is not None else None
        has_page = any("PAGE" in (it.text or "") for it in s.footer._element.iter(qn("w:instrText"))) \
            if not s.footer.is_linked_to_previous else "linked"
        out.append(f"  s{k + 1}: {round(s.page_width.cm, 2)}x{round(s.page_height.cm, 2)} cm "
                   f"margins L{s.left_margin.cm:.2f} R{s.right_margin.cm:.2f} T{s.top_margin.cm:.2f} "
                   f"B{s.bottom_margin.cm:.2f} footer{s.footer_distance.cm:.2f} pgNum={fmt} start={start} "
                   f"PAGE field={has_page}")
    styles = {}
    for p in d.paragraphs:
        styles[p.style.name] = styles.get(p.style.name, 0) + 1
    out.append("paragraph styles: " + ", ".join(f"{k}={v}" for k, v in sorted(styles.items())))
    h1 = [p.text for p in d.paragraphs if p.style.name == "Heading 1"]
    out.append(f"Heading 1 ({len(h1)}): " + " | ".join(h1))
    bad = [p.text[:60] for p in d.paragraphs if p.style.name.startswith("Heading") and
           any(r.underline for r in p.runs)]
    out.append(f"underlined headings: {len(bad)}")
    n_img = sum(1 for _ in d.element.body.iter(qn("w:drawing")))
    out.append(f"tables: docx {len(d.tables)} vs markdown {expect['tables']} "
               f"(+{expect['abbrev_tables']} abbreviation tables rendered as 3 cm tab lists)")
    out.append(f"images: docx {n_img} = markdown figures {expect['images']} + PDF pages {R.counts['pdf_pages']} "
               f"+ logo {n_img - expect['images'] - R.counts['pdf_pages']}")
    out.append(f"captions: tables {R.counts['captions_table']}, figures {R.counts['captions_figure']}")
    alltext = "\n".join(p.text for p in d.paragraphs) + "\n".join(
        c.text for t in d.tables for r in t.rows for c in r.cells)
    out.append(f"'<!--' in text: {alltext.count('<!--')}; '-->' {alltext.count('-->')}; "
               f"[[STUDENT: {alltext.count('[[STUDENT')}; tokens {{{{..}}}}: {len(TOKEN_RE.findall(alltext))}")
    fonts = set()
    for el in d.element.iter(qn("w:rFonts")):
        for a in ("ascii", "hAnsi", "eastAsia", "cs"):
            v = el.get(qn("w:" + a))
            if v:
                fonts.add(v)
    sty = d.styles.element
    theme = [el for el in sty.iter(qn("w:rFonts")) if any("Theme" in k for k in el.attrib)]
    out.append(f"fonts used: {sorted(fonts)}; theme-font references in styles: {len(theme)}")
    instr = [it.text.strip() for it in d.element.body.iter(qn("w:instrText"))]
    out.append("fields: " + ", ".join(sorted({re.sub(r'\\r \d+', r'\\r k', i) for i in instr})))
    upd = d.settings.element.find(qn("w:updateFields"))
    out.append(f"updateFields: {upd.get(qn('w:val')) if upd is not None else None}")
    return "\n".join(out)


# =============================================================================== main
def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--src", help="directory with the (token-filled) chapter files")
    ap.add_argument("--draft", action="store_true", help="allow placeholders/tokens (highlighted); write *_DRAFT.docx")
    ap.add_argument("--paper", action="store_true", help="export the research paper (Appendix F) alone")
    ap.add_argument("--chapters-only", action="store_true",
                    help="title line + Chapters 1-6 only (Turnitin AI-writing check, limit 30,000 words)")
    ap.add_argument("--no-tables", action="store_true", help="with --chapters-only: leave the tables out")
    ap.add_argument("--out", help="output .docx path")
    ap.add_argument("--table-pt", type=float, default=12.0,
                    help="table font size (handbook 8.6.5: TNR 12 or bigger; default 12)")
    ap.add_argument("--portrait-only", action="store_true",
                    help="keep wide tables on portrait pages (words may break inside cells)")
    ap.add_argument("--check-only", action="store_true", help="run the pre-flight check only")
    a = ap.parse_args()

    src = a.src
    if not src:
        filled = os.path.join(THESIS, "export_filled")      # default output of fill_inputs.py
        src = filled if os.path.isdir(filled) else THESIS
    src = os.path.abspath(src)
    if a.no_tables and not a.chapters_only:
        sys.exit("ERROR: --no-tables needs --chapters-only")
    names = [PAPER] if a.paper else (list(CHAPTERS) if a.chapters_only else [FRONT] + CHAPTERS + [APPX, PAPER])
    missing = [n for n in names if not os.path.exists(os.path.join(src, n))]
    if missing:
        sys.exit(f"ERROR: missing in {src}: {missing}")
    texts = {n: read_src(src, n) for n in names}
    probs = preflight(texts, a.draft)
    if os.path.realpath(src) != os.path.realpath(THESIS):      # filled copies must be newer than the sources
        for n in names:
            if os.path.getmtime(os.path.join(THESIS, n)) > os.path.getmtime(os.path.join(src, n)):
                probs.append(f"{n}: the thesis source is newer than the filled copy in {src} (re-run fill_inputs.py)")
    print(f"source: {src}")
    print(f"pre-flight: {len(probs)} item(s) that block a final export")
    for p in probs[:40]:
        print("   -", p)
    if len(probs) > 40:
        print(f"   ... and {len(probs) - 40} more")
    if a.check_only:
        sys.exit(1 if probs else 0)
    if probs and not a.draft:
        sys.exit("REFUSED: final export needs token-filled files without placeholders "
                 "(run fill_inputs.py, or use --draft for a preview).")

    os.makedirs(EXPORT, exist_ok=True)
    if a.chapters_only:
        out = a.out or os.path.join(EXPORT, "TURNITIN_AI_CHECK_chapters1-6" + ("_no-tables" if a.no_tables else "")
                                    + ("_DRAFT" if a.draft else "") + ".docx")
        doc, R, texts, stats = build_chapters_only(src, a.draft, a.table_pt, a.portrait_only, not a.no_tables)
        doc.core_properties.title = TITLE
        doc.core_properties.author = "Alamodi Sohaib Mohammed Hasan"
        doc.core_properties.language = "en-GB"
        normalize_document(doc)
        doc.save(out)
        print(f"written: {out}")
        print(f"counts: {R.counts}")
        para, tab = docx_word_count(out)
        h1 = [p.text for p in Document(out).paragraphs if p.style.name == "Heading 1"]
        print(f"Heading 1 ({len(h1)}): " + " | ".join(h1))
        print(f"python-docx words: paragraphs {para:,} + tables {tab:,} = {para + tab:,} "
              f"({'under' if para + tab < 30000 else 'OVER'} the 30,000 limit)")
        return
    if a.paper:
        out = a.out or os.path.join(EXPORT, "Research_Paper_ALAMODI_SOHAIB" + ("_DRAFT" if a.draft else "") + ".docx")
        doc, R, texts, stats = build_paper(src, a.draft, a.table_pt, a.portrait_only)
        doc.core_properties.title = TITLE
    else:
        out = a.out or os.path.join(EXPORT, "THESIS_ALAMODI_SOHAIB_TP140148" + ("_DRAFT" if a.draft else "") + ".docx")
        doc, R, texts, stats = build_thesis(src, a.draft, a.table_pt, a.portrait_only)
        doc.core_properties.title = TITLE
    doc.core_properties.author = "Alamodi Sohaib Mohammed Hasan"
    doc.core_properties.language = "en-GB"
    normalize_document(doc)
    doc.save(out)
    print(f"written: {out}")
    if stats:
        print(f"references: {stats['refs']} unique entries from {stats['refs_pooled']} pooled; unparsed {stats['unparsed']}")
    print(f"counts: {R.counts}")
    for i in R.issues:
        print("   note:", i)
    print(check_docx(out, md_counts(texts, a.paper), R))


if __name__ == "__main__":
    main()
