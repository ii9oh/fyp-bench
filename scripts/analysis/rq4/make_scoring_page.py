#!/usr/bin/env python3
"""Build a self-contained HTML page for scoring results/analysis/rq4/researcher_sheet.csv by hand.

The page shows one blinded output at a time (oid, language, question, reference, output only: the
same fields as the sheet), stores progress in the browser (localStorage), and downloads the scores
as researcher_scores.csv. import_scores.py then validates that file and writes it into the sheet.

    ~/myenv/bin/python3 scripts/analysis/rq4/make_scoring_page.py      # from fyp-bench/
"""
import csv
import html
import json
import os

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", ".."))
SHEET = os.path.join(ROOT, "results", "analysis", "rq4", "researcher_sheet.csv")
OUT = os.path.join(ROOT, "results", "analysis", "rq4", "scoring_page.html")

RUBRIC = """
<b>Correctness</b>: 0 = wrong · 1 = partly right / right answer with flawed reasoning, or stopped early while on track, or right method with one slip · 2 = fully correct (committed final answer = reference, reasoning supports it).<br>
<b>Fluency</b> (in the question's language): 0 = hard to understand or WRONG LANGUAGE · 1 = understandable with errors · 2 = clear and fluent.<br>
Rules: the committed answer is the 'Final answer: N' line, else the last clearly stated result; no credit for a number it did not commit to;
units, separators, 18.00 = 18 and Bengali/Thai digits do not matter; numbers and equations never count as wrong language;
do not reward or penalise length. If you cannot decide (e.g. a language you cannot read), tick Skip. No translation tools.
"""

PAGE = """<!doctype html><html><head><meta charset="utf-8"><title>RQ4 researcher scoring</title>
<style>
body{font-family:-apple-system,Helvetica,Arial,sans-serif;max-width:900px;margin:20px auto;padding:0 16px;line-height:1.45}
.box{border:1px solid #ccc;border-radius:6px;padding:10px 14px;margin:10px 0;white-space:pre-wrap;word-wrap:break-word}
.ref{background:#f3f8f3}.out{background:#fafafa;max-height:55vh;overflow:auto}
.rubric{font-size:13px;background:#fffbe6;border:1px solid #e6d98c;padding:8px 12px;border-radius:6px}
.row{margin:8px 0}label{margin-right:14px}button{font-size:15px;padding:6px 14px;margin-right:8px}
#status{font-weight:bold}
</style></head><body>
<h2>RQ4 researcher scoring <span id="status"></span></h2>
<div class="rubric">__RUBRIC__</div>
<p><b>Item <span id="pos"></span></b> · oid <code id="oid"></code> · language <b id="lang"></b></p>
<div><b>Question</b><div class="box" id="q"></div></div>
<div><b>Reference answer</b><div class="box ref" id="ref"></div></div>
<div><b>Model output</b><div class="box out" id="out"></div></div>
<div class="row"><b>Correctness:</b>
 <label><input type="radio" name="c" value="0"> 0</label><label><input type="radio" name="c" value="1"> 1</label>
 <label><input type="radio" name="c" value="2"> 2</label></div>
<div class="row"><b>Fluency:</b>
 <label><input type="radio" name="f" value="0"> 0</label><label><input type="radio" name="f" value="1"> 1</label>
 <label><input type="radio" name="f" value="2"> 2</label></div>
<div class="row"><label><input type="checkbox" id="skip"> Skip (I cannot decide one or both scores; leave that score unticked)</label></div>
<div class="row">Comment (optional): <input id="comment" style="width:70%"></div>
<div class="row"><button onclick="go(-1)">◀ Previous</button><button onclick="go(1)">Save &amp; next ▶</button>
<button onclick="download()">Download CSV</button></div>
<p style="font-size:13px;color:#555">Progress is saved in this browser automatically. Close and reopen this file to continue later.
When all items are done, click <b>Download CSV</b> (it saves <code>researcher_scores.csv</code> to Downloads).</p>
<script>
const ITEMS = __ITEMS__;
const KEY = "rq4_researcher_scores_v1";
let S = JSON.parse(localStorage.getItem(KEY) || "{}");
let i = parseInt(localStorage.getItem(KEY + "_pos") || "0");
function radios(n, v){document.querySelectorAll('input[name='+n+']').forEach(r=>r.checked=(r.value===v));}
function val(n){const r=document.querySelector('input[name='+n+']:checked');return r?r.value:"";}
function show(){
  const it = ITEMS[i], s = S[it.oid] || {};
  document.getElementById('pos').textContent = (i+1) + " / " + ITEMS.length;
  document.getElementById('oid').textContent = it.oid;
  document.getElementById('lang').textContent = it.language;
  document.getElementById('q').textContent = it.question;
  document.getElementById('ref').textContent = it.reference;
  document.getElementById('out').textContent = it.output;
  document.getElementById('out').scrollTop = 0;
  radios('c', s.c || ""); radios('f', s.f || "");
  document.getElementById('skip').checked = !!s.skip;
  document.getElementById('comment').value = s.comment || "";
  const done = ITEMS.filter(x => { const t = S[x.oid]; return t && ((t.c && t.f) || t.skip); }).length;
  document.getElementById('status').textContent = "(" + done + " of " + ITEMS.length + " done)";
}
function save(){
  const it = ITEMS[i];
  S[it.oid] = {c: val('c'), f: val('f'), skip: document.getElementById('skip').checked,
               comment: document.getElementById('comment').value};
  localStorage.setItem(KEY, JSON.stringify(S)); localStorage.setItem(KEY + "_pos", String(i));
}
function go(d){
  save();
  const it = ITEMS[i], s = S[it.oid];
  if (d > 0 && !((s.c && s.f) || s.skip)) { alert("Give both scores, or tick Skip for the one you cannot decide."); return; }
  i = Math.min(ITEMS.length - 1, Math.max(0, i + d)); localStorage.setItem(KEY + "_pos", String(i)); show(); window.scrollTo(0,0);
}
function q(x){ return '"' + String(x).replace(/"/g,'""') + '"'; }
function download(){
  save();
  let rows = ["oid,correctness,fluency,skip,comment"];
  ITEMS.forEach(it => { const s = S[it.oid] || {};
    rows.push([q(it.oid), q(s.c||""), q(s.f||""), q(s.skip ? "yes" : ""), q(s.comment||"")].join(",")); });
  const blob = new Blob(["\\ufeff" + rows.join("\\n")], {type: "text/csv;charset=utf-8"});
  const a = document.createElement('a'); a.href = URL.createObjectURL(blob); a.download = "researcher_scores.csv"; a.click();
}
show();
</script></body></html>
"""


def main():
    with open(SHEET, encoding="utf-8-sig", newline="") as f:
        rows = list(csv.DictReader(f))
    items = [{k: r[k] for k in ("oid", "language", "question", "reference", "output")} for r in rows]
    page = PAGE.replace("__RUBRIC__", RUBRIC).replace(
        "__ITEMS__", json.dumps(items, ensure_ascii=False).replace("</", "<\\/"))
    with open(OUT, "w", encoding="utf-8") as f:
        f.write(page)
    print(f"wrote {OUT} ({len(items)} items)")


if __name__ == "__main__":
    main()
