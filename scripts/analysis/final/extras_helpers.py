#!/usr/bin/env python3
"""Helpers for scripts/analysis/final/extras.py (W1 'Extras' section). Read-only over results/, models/ (GGUF headers
only, never tensor data) and vendor/llama.cpp (source text only). Never runs a model or binary.

Everything common.py already provides is imported from there; only what it lacks lives here:
- GGUF per-tensor header listing (name, shape, type, bytes) and llama-quantize console-log per-tensor listing;
- llama-bench file parsing with row -> GGUF file mapping by position;
- the memory test file parser;
- the repack-branch scan of ggml-cpu/repack.cpp;
- a figure saver for the fig_ex_* names (common.save_fig only accepts fig_<rq|x|lim|app>_*);
- a paired-test minimum detectable difference (normal approximation).
"""
import collections
import math
import os
import re
import struct
import sys
from statistics import NormalDist

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import common as C  # noqa: E402

# ------------------------------------------------------------------ GGUF header: per-tensor list

_GGUF_SCALAR = {0: "<B", 1: "<b", 2: "<H", 3: "<h", 4: "<I", 5: "<i", 6: "<f", 7: "<?", 10: "<Q", 11: "<q", 12: "<d"}


def _type_names():
    C._type_sizes()  # puts vendor/llama.cpp/gguf-py on sys.path
    from gguf.constants import GGMLQuantizationType  # noqa: E402
    return {int(t): t.name for t in GGMLQuantizationType}


def gguf_tensors(path):
    """[(name, dims, type name, bytes)] from the GGUF header only (same arithmetic as common.gguf_tensor_stats)."""
    sizes, names = C._type_sizes(), _type_names()
    out = []
    with open(path, "rb") as f:
        def rd(fmt):
            return struct.unpack(fmt, f.read(struct.calcsize(fmt)))[0]

        def rstr():
            return f.read(rd("<Q"))

        def skip_value(t):
            if t == 8:
                rstr()
            elif t == 9:
                at, cnt = rd("<I"), rd("<Q")
                if at == 8:
                    for _ in range(cnt):
                        f.seek(rd("<Q"), 1)
                elif at in _GGUF_SCALAR:
                    f.seek(struct.calcsize(_GGUF_SCALAR[at]) * cnt, 1)
                else:
                    for _ in range(cnt):
                        skip_value(at)
            else:
                f.seek(struct.calcsize(_GGUF_SCALAR[t]), 1)
        if f.read(4) != b"GGUF":
            raise ValueError(f"{path}: not GGUF")
        rd("<I")
        n_t, n_kv = rd("<Q"), rd("<Q")
        for _ in range(n_kv):
            rstr()
            skip_value(rd("<I"))
        for _ in range(n_t):
            name = rstr().decode("utf-8")
            nd = rd("<I")
            dims = [rd("<Q") for _ in range(nd)]
            tt = rd("<I")
            rd("<Q")
            ne = math.prod(dims)
            blk, bb = sizes[tt]
            out.append((name, dims, names[tt], ne // blk * bb))
    return out


_QHDR = re.compile(r"^\[\s*\d+/\s*\d+\]\s+(\S+)\s+- \[([^\]]+)\], type =\s+(\w+),", re.M)
_QCONV = re.compile(r"converting to (\w+)")
_QSIZE = re.compile(r"size =\s+([\d.]+) MiB ->\s+([\d.]+) MiB|size =\s+([\d.]+) MiB")


def qlog_tensors(path):
    """[(name, dims, output type, output MiB)] from a llama-quantize console log (per-tensor lines). Output type is the
    'converting to X' target, else the input type (tensor copied unchanged)."""
    txt = open(path, encoding="utf-8", errors="replace").read()
    hs = list(_QHDR.finditer(txt))
    out = []
    for i, h in enumerate(hs):
        seg = txt[h.end(): hs[i + 1].start() if i + 1 < len(hs) else len(txt)]
        cv = _QCONV.search(seg)
        sz = _QSIZE.search(seg)
        mib = None
        if sz:
            mib = float(sz.group(2) if sz.group(2) else sz.group(3))
        dims = [int(x) for x in h.group(2).split(",")]
        out.append((h.group(1), dims, (cv.group(1) if cv else h.group(3)).upper(), mib))
    return out


# ------------------------------------------------------------------ llama-bench files

SPEED_FILES = {  # the one core-ladder sweep per model (OUKITEL C51, -p 128 -n 64 -t 8)
    "llama-3.2-1b-instruct": "results/speed/20261205-222015-b.md",
    "qwen3.5-2b": "results/speed/20261205-152925-b.md",
    "gemma-4-e2b-it": "results/speed/20261206-141210-b.md",
    "phi-4-mini-instruct": "results/speed/20261205-153642-b.md",
    "qwen3.5-4b": "results/speed/20261206-142305-b.md",
}
QWEN2B_REPEATS = ["results/speed/20261127-231825-b.md", "results/speed/20261202-020917-b.md"]
_TYPE_PRINT = {"Q4_K_M": "Q4_K - Medium", "Q3_K_M": "Q3_K - Medium", "Q2_K": "Q2_K - Medium", "Q4_0": "Q4_0",
               "Q8_0": "Q8_0", "IQ4_NL": "IQ4_NL", "F16": "F16"}


def _tps(cell):
    m = re.match(r"([\d.]+) ± ([\d.]+)", cell)
    return float(m.group(1)), float(m.group(2))


def speed_rows(relpath):
    """{gguf basename: dict(pp, pp_sd, tg, tg_sd, size, printed_type, type_ok)} for one llama-bench .md file whose
    header lists the models; rows come as (pp128, tg64) pairs per model in header order (llama-bench -m a,b,c)."""
    path = os.path.join(C.ROOT, relpath)
    out = collections.OrderedDict()
    for blk in C.BL.parse_speed_md(path):
        m = re.search(r"\(models (.+?), [A-Z][a-z]{2} [A-Z][a-z]{2} ", blk["header"])
        if not m or not blk["cols"]:
            continue
        names = [os.path.basename(x) for x in m.group(1).split(",") if x.endswith(".gguf")]
        rows = blk["rows"]
        if len(rows) != 2 * len(names):
            raise ValueError(f"{relpath}: {len(rows)} rows for {len(names)} models")
        cols = blk["cols"]
        for i, nm in enumerate(names):
            a, b = dict(zip(cols, rows[2 * i])), dict(zip(cols, rows[2 * i + 1]))
            if a["test"] != "pp128" or b["test"] != "tg64":
                raise ValueError(f"{relpath}: unexpected test order for {nm}")
            pp, pps = _tps(a["t/s"])
            tg, tgs = _tps(b["t/s"])
            qt = re.search(r"(IQ4_NL|Q4_K_M|Q3_K_M|Q2_K|Q4_0|Q8_0|F16)", nm)
            want = "Q4_0" if "-m-q40" in nm else (_TYPE_PRINT.get(qt.group(1)) if qt else None)
            out[nm] = dict(pp=pp, pp_sd=pps, tg=tg, tg_sd=tgs, size=a["size"], printed_type=a["model"],
                           type_ok=(want is None or want in a["model"]), source=relpath)
    return out


# ------------------------------------------------------------------ memory test

def mem_lines():
    """[(file, mode, {VmHWM, VmRSS, RssAnon, RssFile} in kB or {})] from results/speed/mem-20261202.txt."""
    out = []
    for line in open(os.path.join(C.RESULTS, "speed", "mem-20261202.txt"), encoding="utf-8"):
        m = re.match(r"(\S+\.gguf) (.*?):\s*(.*)$", line.strip())
        if m:
            out.append((m.group(1), m.group(2), {k: int(x) for k, x in re.findall(r"(\w+):\s+(\d+) kB", m.group(3))}))
    return out


# ------------------------------------------------------------------ repack.cpp scan

REPACK_SRC = os.path.join(C.ROOT, "vendor", "llama.cpp", "ggml", "src", "ggml-cpu", "repack.cpp")


def repack_branches():
    """Scan ggml_repack_get_optimal_repack_type() in the vendored repack.cpp: for each `cur->type == GGML_TYPE_X`
    branch, the line number and whether it has an `ggml_cpu_has_neon() && ggml_cpu_has_dotprod()` path (the only
    int8-dot path a dotprod-only, no-i8mm CPU such as the Unisoc T606 can take), and the other conditions seen."""
    lines = open(REPACK_SRC, encoding="utf-8").read().split("\n")
    start = next(i for i, l in enumerate(lines) if l.startswith("static const ggml::cpu::tensor_traits * "
                                                                 "ggml_repack_get_optimal_repack_type("))
    depth, end = 0, None
    for j in range(start, len(lines)):
        depth += lines[j].count("{") - lines[j].count("}")
        if j > start and depth == 0:
            end = j
            break
    out = collections.OrderedDict()
    cur = None
    for j in range(start, end + 1):
        m = re.search(r"cur->type == GGML_TYPE_(\w+)", lines[j])
        if m:
            cur = m.group(1)
            out[cur] = dict(line=j + 1, dotprod=False, conds=[])
            continue
        if cur and "if (" in lines[j] and "ggml_cpu_has_" in lines[j]:
            c = re.sub(r"\s+", " ", lines[j].strip())
            out[cur]["conds"].append(c)
            if "ggml_cpu_has_neon()" in c and "ggml_cpu_has_dotprod()" in c:
                out[cur]["dotprod"] = True
    return dict(func_line=start + 1, end_line=end + 1, branches=out)


def vendored_commit():
    head = os.path.join(C.ROOT, "vendor", "llama.cpp", ".git")
    try:
        if os.path.isfile(head):  # submodule / worktree pointer
            return None
        ref = open(os.path.join(head, "HEAD")).read().strip()
        if ref.startswith("ref: "):
            p = os.path.join(head, ref[5:])
            if os.path.exists(p):
                return open(p).read().strip()
            for line in open(os.path.join(head, "packed-refs")):
                if line.strip().endswith(ref[5:]):
                    return line.split()[0]
            return None
        return ref
    except OSError:
        return None


# ------------------------------------------------------------------ statistics

def mde_paired(n, psi, alpha=0.05, power=0.80):
    """Approximate minimum detectable difference (proportion) of a paired two-sided test with n pairs and discordant
    proportion psi: (z_{1-α/2} + z_{power}) · sqrt(psi / n). Normal approximation to the exact test. Dropping the Δ²
    term of Connor's formula makes it slightly conservative, but the exact McNemar test is more conservative still,
    so the net value is slightly optimistic (see mcnemar_exact_power). nan if n == 0."""
    if n == 0:
        return float("nan")
    z = NormalDist().inv_cdf
    return (z(1 - alpha / 2) + z(power)) * math.sqrt(psi / n)


def mcnemar_exact_power(n, psi, delta, alpha=0.05):
    """Exact power of the two-sided exact McNemar test (common.mcnemar) with n pairs, discordant proportion psi and
    true paired difference delta (proportions): the number of discordant pairs D ~ Bin(n, psi); given D, the
    variant-only count c ~ Bin(D, (psi + delta) / (2 psi)); reject when common.mcnemar(D − c, c) < alpha.
    q = (psi + delta) / (2 psi) is clamped to [0, 1]: for |delta| > psi (impossible) the result is the power at
    |delta| = psi, the largest possible shift (all discordant pairs in one direction)."""
    from scipy.stats import binom
    q = min(1.0, max(0.0, (psi + delta) / (2 * psi)))
    power, m = 0.0, -1
    for d in range(1, n + 1):
        # largest m (≤ d/2) with p(min(b, c) = m) < alpha; the exact p rises with min(b, c) and falls with d at fixed
        # m, so m never decreases with d
        while m + 1 <= d // 2 and C.mcnemar(m + 1, d - m - 1) < alpha:
            m += 1
        wd = binom.pmf(d, n, psi)
        if m < 0 or wd < 1e-15:
            continue
        power += wd * (binom.cdf(m, d, q) + binom.sf(d - m - 1, d, q))
    return power


# ------------------------------------------------------------------ figures

_EX_RE = re.compile(r"^fig_ex_[a-z0-9_]+$")


def save_fig_ex(fig, name):
    """Write <FIG_DIR>/<name>.png (common.FIG_DPI) and .pdf for fig_ex_* names, through common's write guard."""
    if not _EX_RE.match(name):
        raise ValueError(f"{name!r} must match fig_ex_<name>")
    os.makedirs(C.FIG_DIR, exist_ok=True)
    paths = []
    for ext in ("png", "pdf"):
        p = C._check_out(os.path.join(C.FIG_DIR, f"{name}.{ext}"))
        fig.savefig(p, dpi=C.FIG_DPI if ext == "png" else None, metadata=(C.PDF_METADATA if ext == "pdf" else None))
        paths.append(p)
    return paths
