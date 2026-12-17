#!/usr/bin/env python3
"""Pre-publication audit of a git working tree (read-only).

Lists every file `git add -A` would add (untracked, not ignored) plus files already
staged, and reports:
  * total size, files > 50 MB (warning) and > 100 MB (GitHub hard limit, error);
  * secrets: API keys/tokens, private keys, signing/provisioning/keystore files, .env,
    Firebase configs, hard-coded passwords/tokens;
  * personal data to review: e-mail addresses (except the student's APU address and
    obvious no-reply/example/third-party addresses), phone numbers, device serials/UDIDs,
    Wi-Fi names (SSID), private IP addresses, Apple team IDs, home paths (noted, OK);
  * binary blobs (GGUF, safetensors, build dirs, venvs, caches, DerivedData, ...);
  * README.md paths (`inline code` with a '/') that will not be in the published tree
    (WARN: either on disk but ignored, or missing). Paths README says are not published
    (model weights, vendor/llama.cpp, ../FYP Guide) are expected here; anything else is a
    README claim a fresh clone cannot satisfy.

Never modifies anything. Usage:
  python3 scripts/release_audit.py [REPO ...] [--json out.json] [--max-list N]
Default REPO is the repository containing this script. Exit code 1 if any secret or any
file > 100 MB is found (with --strict also on LAN receiver tokens), else 0.
"""

import argparse
import fnmatch
import glob
import json
import os
import re
import subprocess
import sys

MB = 1024 * 1024
WARN_BYTES = 50 * MB
LIMIT_BYTES = 100 * MB
SCAN_MAX_BYTES = 64 * MB  # text files larger than this are not content-scanned

STUDENT_EMAILS = {"tp140148@mail.apu.edu.my"}
# Addresses that are not personal data of a third party in this project.
EMAIL_ALLOW_RE = re.compile(
    r"(noreply|no-reply|example\.(com|org)|users\.noreply\.github\.com|@anthropic\.com$"
    r"|@localhost|@[0-9.]+$|@2x\.|@3x\.)",
    re.I,
)

SECRET_PATTERNS = [
    ("aws_access_key", re.compile(r"\bAKIA[0-9A-Z]{16}\b")),
    ("github_token", re.compile(r"\b(gh[pousr]_[A-Za-z0-9]{36,}|github_pat_[A-Za-z0-9_]{40,})\b")),
    ("openai_key", re.compile(r"\bsk-(proj-)?[A-Za-z0-9_-]{32,}\b")),
    ("anthropic_key", re.compile(r"\bsk-ant-[A-Za-z0-9_-]{20,}\b")),
    ("huggingface_token", re.compile(r"\bhf_[A-Za-z0-9]{30,}\b")),
    ("google_api_key", re.compile(r"\bAIza[0-9A-Za-z_-]{35}\b")),
    ("slack_token", re.compile(r"\bxox[abprs]-[A-Za-z0-9-]{10,}\b")),
    ("private_key_block", re.compile(r"-----BEGIN (RSA |EC |DSA |OPENSSH |PGP |ENCRYPTED )?PRIVATE KEY")),
    (
        "hardcoded_secret",
        re.compile(
            r"""(?i)["']?\b(?![A-Za-z_]*(?:bos|eos|pad|unk|sep|cls|mask|eot|eom)_token)([A-Za-z_-]*?)"""
            r"""(password|passwd|pwd|secret|api[_-]?key|access[_-]?token|auth[_-]?token|token)\b["']?"""
            r"""\s*[:=]\s*["']([A-Za-z0-9_\-./+=]{12,})["']"""
        ),
    ),
]
# Per-plan upload tokens for the LAN receiver (bench/receive.py): secrets.token_urlsafe(16)
# generated per session; they only authorise uploads to a receiver process on the local
# network while it runs. Reported separately as WARN (expired, harmless); --strict fails on them.
LAN_TOKEN_KEY_RE = re.compile(r"(?i)(receiver_token|FYP_BENCH_TOKEN|bench[_-]?token)")
# Values that look like secrets but are placeholders.
PLACEHOLDER_RE = re.compile(r"(?i)(xxx|your[_-]|example|placeholder|changeme|\$\{|\$\(|<[^>]+>|dummy|test[_-]?token)")

SECRET_FILE_RE = re.compile(
    r"(?i)(^|/)(\.env(\..*)?|.*\.pem|.*\.p12|.*\.key|.*\.mobileprovision|.*\.provisionprofile"
    r"|.*\.jks|.*\.keystore|key\.properties|GoogleService-Info\.plist|google-services\.json"
    r"|id_(rsa|ed25519|ecdsa)(\.pub)?|.*\.cer|.*\.certSigningRequest)$"
)

REVIEW_PATTERNS = [
    ("email", re.compile(r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9-]+(\.[A-Za-z0-9-]+)*\.[A-Za-z]{2,}\b")),
    ("phone_number", re.compile(r"(?<![\w.])\+\d{1,3}[ -]?\(?\d{1,4}\)?[ -]?\d{3,4}[ -]?\d{3,4}(?![\w.])")),
    ("ios_udid", re.compile(r"\b[0-9A-F]{8}-[0-9A-F]{16}\b")),
    (
        "device_serial_or_id",
        re.compile(
            r"""(?i)["']?\b(serial(no|_number)?|ro\.serialno|ADB_SERIAL|udid|ecid|identifierForVendor"""
            r"""|android_id|imei)\b["']?\s*[:=]\s*["']?([A-Za-z0-9:._-]{6,})"""
        ),
    ),
    ("wifi_ssid", re.compile(r"""(?i)\b(ssid|wifi[_ -]?name)\b["']?\s*[:=]\s*["']?([^\s"',}]{2,})""")),
    (
        "private_ip",
        re.compile(
            r"(?<![\d.])(192\.168|10\.(?:25[0-5]|2[0-4]\d|1\d\d|[1-9]?\d)|172\.(?:1[6-9]|2\d|3[01]))"
            r"(?:\.(?:25[0-5]|2[0-4]\d|1\d\d|[1-9]?\d)){2}(?![\d.]*\d)"
        ),
    ),
    ("apple_team_id", re.compile(r"""(?i)\b(DEVELOPMENT_TEAM|TeamIdentifier|teamID)\b\s*[:=]?\s*["']?([A-Z0-9]{10})\b""")),
]
HOME_PATH_RE = re.compile(r"/Users/[A-Za-z0-9._-]+|/home/[A-Za-z0-9._-]+|C:\\Users\\[A-Za-z0-9._-]+")

BLOB_EXT = {
    ".gguf", ".safetensors", ".bin", ".pt", ".pth", ".onnx", ".ckpt", ".npz", ".npy", ".kld",
    ".so", ".a", ".dylib", ".dll", ".o", ".framework", ".xcframework", ".apk", ".aab", ".ipa",
    ".zip", ".tar", ".gz", ".tgz", ".7z", ".parquet", ".arrow", ".pyc",
}
BLOB_DIR_RE = re.compile(
    r"(^|/)(build|build-[^/]+|\.venv|venv|myenv|__pycache__|\.pytest_cache|DerivedData|Pods|\.dart_tool"
    r"|\.gradle|\.cache|node_modules|\.huggingface)(/|$)"
)
MEDIA_EXT = {".png", ".jpg", ".jpeg", ".gif", ".pdf", ".webp", ".ico", ".ttf", ".otf", ".icns", ".svg"}


def git(repo, *args):
    out = subprocess.run(["git", "-C", repo, *args], capture_output=True, check=True)
    return out.stdout


def candidate_files(repo):
    """Files `git add -A` would add + already staged ones (paths relative to repo)."""
    untracked = git(repo, "ls-files", "-o", "--exclude-standard", "-z").decode().split("\0")
    staged = git(repo, "diff", "--cached", "--name-only", "-z").decode().split("\0")
    # Also show what `git status --porcelain --untracked-files=all` reports (cross-check).
    porcelain = git(repo, "status", "--porcelain", "--untracked-files=all", "-z").decode().split("\0")
    status_paths = {p[3:] for p in porcelain if len(p) > 3}
    files = sorted({p for p in untracked + staged if p})
    return files, status_paths


README_CODE_RE = re.compile(r"`([^`\n]+)`")


def readme_paths(repo, published):
    """README.md inline-code paths that are not in the published tree (tracked + would be added)."""
    readme = os.path.join(repo, "README.md")
    if not os.path.exists(readme):
        return []
    with open(readme, encoding="utf-8") as f:
        text = re.sub(r"```.*?```", "", f.read(), flags=re.S)  # inline code only, not command blocks
    out, seen = [], set()
    for m in README_CODE_RE.finditer(text):
        tok = m.group(1).strip().rstrip(".,;:")
        if ("/" not in tok or " " in tok or "<" in tok or "{" in tok or "://" in tok
                or tok.startswith(("/", "~", "$", "-", "../")) or tok in seen):
            continue
        seen.add(tok)
        pat = tok.rstrip("/")
        if not os.path.exists(os.path.join(repo, pat.split("/")[0])):
            continue  # not a repository path (e.g. a Hugging Face repo id such as `Qwen/Qwen3.5-2B`)
        if any(ch in pat for ch in "*?["):
            hit = any(fnmatch.fnmatch(f, pat) for f in published)
            on_disk = bool(glob.glob(os.path.join(glob.escape(repo), pat)))
        else:
            hit = pat in published or any(f.startswith(pat + "/") for f in published)
            on_disk = os.path.exists(os.path.join(repo, pat))
        if not hit:
            state = "on disk, not published" if on_disk else "missing"
            out.append({"path": tok, "state": state})
    return out


def is_binary(path):
    try:
        with open(path, "rb") as f:
            chunk = f.read(8192)
    except OSError:
        return False
    return b"\0" in chunk


def scan_text(text, rel, findings, home_paths, review, lan_tokens):
    for name, rx in SECRET_PATTERNS:
        for m in rx.finditer(text):
            val = m.group(0)
            if name == "hardcoded_secret" and PLACEHOLDER_RE.search(m.group(m.lastindex)):
                continue
            line = text.count("\n", 0, m.start()) + 1
            hit = {"file": rel, "line": line, "kind": name, "match": redact(val)}
            if name == "hardcoded_secret" and LAN_TOKEN_KEY_RE.search(val):
                lan_tokens.append(hit)
            else:
                findings.append(hit)
    for name, rx in REVIEW_PATTERNS:
        for m in rx.finditer(text):
            val = m.group(0)
            if name == "email":
                low = val.lower()
                if low in STUDENT_EMAILS or EMAIL_ALLOW_RE.search(low):
                    continue
            if name == "phone_number" and len(re.sub(r"\D", "", val)) < 9:
                continue
            key = (name, val)
            entry = review.setdefault(key, {"kind": name, "match": val, "files": {}})
            entry["files"][rel] = entry["files"].get(rel, 0) + 1
    n = len(HOME_PATH_RE.findall(text))
    if n:
        home_paths[rel] = n


def redact(s):
    return s if len(s) <= 12 else s[:6] + "..." + s[-4:]


def audit(repo, max_list, strict=False):
    repo = os.path.abspath(repo)
    files, status_paths = candidate_files(repo)
    rows, total = [], 0
    big_warn, big_err, blobs, secret_files, findings = [], [], [], [], []
    home_paths, review, lan_tokens = {}, {}, []
    for rel in files:
        path = os.path.join(repo, rel)
        if os.path.islink(path):
            size = 0
        elif os.path.isfile(path):
            size = os.path.getsize(path)
        else:  # gitlink (submodule) or deleted path
            rows.append({"file": rel, "bytes": 0, "note": "gitlink/submodule or missing"})
            continue
        total += size
        rows.append({"file": rel, "bytes": size})
        if size > LIMIT_BYTES:
            big_err.append((rel, size))
        elif size > WARN_BYTES:
            big_warn.append((rel, size))
        ext = os.path.splitext(rel)[1].lower()
        if SECRET_FILE_RE.search(rel):
            secret_files.append(rel)
        binary = is_binary(path)
        if ext in BLOB_EXT or BLOB_DIR_RE.search(rel) or (binary and ext not in MEDIA_EXT):
            blobs.append((rel, size))
        if not binary and size <= SCAN_MAX_BYTES:
            try:
                with open(path, encoding="utf-8", errors="replace") as f:
                    scan_text(f.read(), rel, findings, home_paths, review, lan_tokens)
            except OSError:
                pass
        elif binary and ext == ".plist" and size <= SCAN_MAX_BYTES:
            with open(path, "rb") as f:
                scan_text(f.read().decode("latin-1"), rel, findings, home_paths, review, lan_tokens)

    by_top = {}
    for r in rows:
        top = r["file"].split("/")[0] if "/" in r["file"] else "(root)"
        n, b = by_top.get(top, (0, 0))
        by_top[top] = (n + 1, b + r["bytes"])

    submodules = []
    gm = os.path.join(repo, ".gitmodules")
    if os.path.exists(gm):
        for line in git(repo, "ls-files", "-s").decode().splitlines() + git(
            repo, "diff", "--cached", "--raw"
        ).decode().splitlines():
            if line.startswith("160000"):
                mode, sha, _stage, p = line.split(None, 3)
                submodules.append({"path": p, "pin": sha})

    tracked = git(repo, "ls-files", "-z").decode().split("\0")
    unpublished = readme_paths(repo, {p for p in tracked + files if p})

    return {
        "repo": repo,
        "n_files": len(rows),
        "total_bytes": total,
        "not_in_status": sorted(set(files) - status_paths)[:20],
        "by_top_dir": {k: {"files": v[0], "bytes": v[1]} for k, v in sorted(by_top.items(), key=lambda kv: -kv[1][1])},
        "largest": sorted(rows, key=lambda r: -r["bytes"])[:max_list],
        "over_100MB": big_err,
        "over_50MB": big_warn,
        "secret_files": secret_files,
        "secrets": findings,
        "lan_tokens": lan_tokens,
        "strict": strict,
        "review": sorted(
            ({"kind": v["kind"], "match": v["match"], "files": v["files"]} for v in review.values()),
            key=lambda e: (e["kind"], e["match"]),
        ),
        "home_paths": home_paths,
        "blobs": blobs,
        "submodules": submodules,
        "readme_unpublished": unpublished,
        "files": rows,
    }


def human(n):
    for unit in ("B", "KB", "MB", "GB"):
        if n < 1024 or unit == "GB":
            return f"{n:.1f} {unit}" if unit != "B" else f"{n} B"
        n /= 1024


def report(res, max_list):
    p = print
    p(f"== {res['repo']}")
    p(f"files git would add: {res['n_files']}   total: {human(res['total_bytes'])}")
    p("by top-level dir:")
    for k, v in res["by_top_dir"].items():
        p(f"  {k:<28} {v['files']:>5} files  {human(v['bytes']):>10}")
    p(f"largest {max_list}:")
    for r in res["largest"]:
        p(f"  {human(r['bytes']):>10}  {r['file']}")
    if res["submodules"]:
        p("submodules (gitlinks): " + ", ".join(f"{s['path']} @ {s['pin'][:7]}" for s in res["submodules"]))
    p(f"files > 100 MB (GitHub hard limit): {len(res['over_100MB'])}")
    for f, s in res["over_100MB"]:
        p(f"  ERROR {human(s)}  {f}")
    p(f"files > 50 MB (GitHub warning): {len(res['over_50MB'])}")
    for f, s in res["over_50MB"]:
        p(f"  WARN  {human(s)}  {f}")
    p(f"secret-type files: {len(res['secret_files'])}")
    for f in res["secret_files"]:
        p(f"  SECRET-FILE {f}")
    p(f"secret patterns: {len(res['secrets'])}")
    for s in res["secrets"][:200]:
        p(f"  SECRET {s['kind']:<18} {s['file']}:{s['line']}  {s['match']}")
    p(f"LAN receiver upload tokens (expired per-session tokens, WARN{'; --strict: FAIL' if res['strict'] else ''}): {len(res['lan_tokens'])}")
    for s in res["lan_tokens"][:50]:
        p(f"  WARN-TOKEN {s['file']}:{s['line']}  {s['match']}")
    p(f"personal data / identifiers to review: {len(res['review'])} distinct values")
    kinds = {}
    for e in res["review"]:
        kinds.setdefault(e["kind"], []).append(e)
    for kind, entries in sorted(kinds.items()):
        nfiles = len({f for e in entries for f in e["files"]})
        p(f"  [{kind}] {len(entries)} distinct values in {nfiles} files")
        for e in entries[:12]:
            files = sorted(e["files"].items(), key=lambda kv: -kv[1])
            shown = ", ".join(f"{f} ({n})" for f, n in files[:3]) + (f", +{len(files) - 3} more" if len(files) > 3 else "")
            p(f"    REVIEW {e['match']!r:<40} {shown}")
        if len(entries) > 12:
            p(f"    ... {len(entries) - 12} more (see --json)")
    hp = res["home_paths"]
    p(f"home paths (OK to publish, noted): {sum(hp.values())} occurrences in {len(hp)} files")
    for f, n in sorted(hp.items(), key=lambda kv: -kv[1])[:10]:
        p(f"  NOTE {n:>5}  {f}")
    p(f"binary blobs / build artefacts: {len(res['blobs'])} files, {human(sum(s for _, s in res['blobs']))}")
    for f, s in sorted(res["blobs"], key=lambda t: -t[1])[:max_list]:
        p(f"  BLOB {human(s):>10}  {f}")
    up = res["readme_unpublished"]
    p(f"README.md paths not in the published tree (WARN, check each is described as not published): {len(up)}")
    for e in up:
        p(f"  WARN-README {e['state']:<22} {e['path']}")
    if res["not_in_status"]:
        p("note: listed by ls-files but not by status (staged/gitlink): " + ", ".join(res["not_in_status"]))
    ok = not res["over_100MB"] and not res["secrets"] and not res["secret_files"]
    ok = ok and not (res["strict"] and res["lan_tokens"])
    p("RESULT: " + ("PASS (0 secrets, no file > 100 MB)" if ok else "FAIL"))
    p("")
    return ok


def main():
    here = os.path.dirname(os.path.abspath(__file__))
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("repos", nargs="*", default=[os.path.dirname(here)])
    ap.add_argument("--json", help="write the full result (incl. every file) to this path")
    ap.add_argument("--max-list", type=int, default=15)
    ap.add_argument("--strict", action="store_true", help="also fail on LAN receiver tokens")
    a = ap.parse_args()
    results, all_ok = [], True
    for r in a.repos:
        res = audit(r, a.max_list, a.strict)
        all_ok &= report(res, a.max_list)
        results.append(res)
    if a.json:
        with open(a.json, "w") as f:
            json.dump(results, f, indent=1)
    sys.exit(0 if all_ok else 1)


if __name__ == "__main__":
    main()
