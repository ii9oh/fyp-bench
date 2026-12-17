"""Compare two result sets item by item: output text and token counts.

Each file may be runner/app rows (output_text, prompt_tokens, output_tokens) or
engine_cli / raw llama-server lines ({"item_id", "response": <chat completion JSON>}).
Exit code 0 only if both files cover the same items and every item is identical.

Usage: python -m bench.parity results/raw/a.jsonl results/raw/b.jsonl [--show 5]
"""
import argparse
import json
import os
import sys


def normalise(row):
    """(text, prompt_tokens, output_tokens) from either row format; text None = error."""
    if "output_text" in row:
        return row["output_text"], row.get("prompt_tokens"), row.get("output_tokens")
    resp = row.get("response", row)
    if isinstance(resp, str):
        resp = json.loads(resp)
    choices = resp.get("choices")
    if not choices:
        return None, None, None
    # runner.py logs a null content as "".
    text = (choices[0].get("message") or {}).get("content") or ""
    timings, usage = resp.get("timings") or {}, resp.get("usage") or {}
    return (
        text,
        timings.get("prompt_n", usage.get("prompt_tokens")),
        timings.get("predicted_n", usage.get("completion_tokens")),
    )


def load(path):
    """item_id -> (text, prompt_tokens, output_tokens), in file order; first row wins."""
    rows = {}
    with open(path, encoding="utf-8") as f:
        for n, line in enumerate(f, 1):
            if not line.strip():
                continue
            row = json.loads(line)
            item_id = row["item_id"]
            if item_id in rows:
                print(f"warning: {path}:{n}: duplicate {item_id} ignored", file=sys.stderr)
                continue
            rows[item_id] = normalise(row)
    return rows


def first_diff(a, b):
    """Index of the first differing character (len of the shorter text if one is a prefix)."""
    return len(os.path.commonprefix([a, b]))


def compare(a, b):
    """Summary dict for two loaded result sets."""
    common = [k for k in a if k in b]
    ok = [k for k in common if a[k][0] is not None and b[k][0] is not None]
    same_text = [k for k in ok if a[k][0] == b[k][0]]
    same_tokens = [k for k in ok if a[k][1:] == b[k][1:]]
    diverged = [k for k in common if k not in ok or a[k] != b[k]]
    return {
        "common": common,
        "only_a": [k for k in a if k not in b],
        "only_b": [k for k in b if k not in a],
        "same_text": same_text,
        "same_tokens": same_tokens,
        "diverged": diverged,
        "identical": not diverged and len(common) == len(a) == len(b) and bool(common),
    }


def _snippet(text, pos, width=40):
    text = text or ""
    start = max(0, pos - 15)
    return repr(text[start:pos + width])


def report(a, b, res, show=5):
    n = len(res["common"])

    def pct(k):
        return f"{k}/{n} ({k / n:.1%})" if n else "0/0"

    print(f"items compared: {n} (only in A: {len(res['only_a'])}, only in B: {len(res['only_b'])})")
    print(f"identical text:   {pct(len(res['same_text']))}")
    print(f"identical tokens: {pct(len(res['same_tokens']))}  (prompt_tokens and output_tokens)")
    for label, ids in (("only in A", res["only_a"]), ("only in B", res["only_b"])):
        if ids:
            print(f"{label}: {', '.join(ids[:10])}{' ...' if len(ids) > 10 else ''}")
    for item_id in res["diverged"][:show]:
        (ta, pa, oa), (tb, pb, ob) = a[item_id], b[item_id]
        print(f"\n{item_id}: tokens A=({pa}, {oa}) B=({pb}, {ob})")
        if ta is None or tb is None:
            print(f"  error response in {'A' if ta is None else 'B'} (no choices)")
        elif ta != tb:
            pos = first_diff(ta or "", tb or "")
            print(f"  text differs at char {pos} (len A={len(ta or '')}, B={len(tb or '')})")
            print(f"  A: {_snippet(ta, pos)}")
            print(f"  B: {_snippet(tb, pos)}")
    if len(res["diverged"]) > show:
        print(f"\n... {len(res['diverged']) - show} more diverging items")
    print("\nPARITY: " + ("100% IDENTICAL" if res["identical"] else "NOT IDENTICAL"))


def main(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument("a")
    p.add_argument("b")
    p.add_argument("--show", type=int, default=5, help="divergences to print")
    args = p.parse_args(argv)
    a, b = load(args.a), load(args.b)
    res = compare(a, b)
    report(a, b, res, args.show)
    return 0 if res["identical"] else 1


if __name__ == "__main__":
    sys.exit(main())
