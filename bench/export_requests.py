"""Export the request bodies runner.py would post, for the on-device FYP Bench app.

One line per item: {item_id, benchmark, capability, language, body}. Item selection is
runner.load_items(), so --limit means the same thing here as in the runner.

Usage: python -m bench.export_requests --limit 3 --out requests/smoke30.jsonl
"""
import argparse
import hashlib
import json
from pathlib import Path

from bench.request_body import build_body, load_gen_cfg
from bench.runner import ALL_BENCHMARKS, load_items, positive_int


def export_lines(benchmarks=ALL_BENCHMARKS, limit=None, languages=None, template_kwargs=None, gen_cfg=None):
    """The requests file as a list of JSON lines (no trailing newlines)."""
    gen_cfg = gen_cfg or load_gen_cfg()
    lines = []
    for bench in benchmarks:
        for item in load_items(bench, limit, languages):
            row = {
                "item_id": item["item_id"],
                "benchmark": item["benchmark"],
                "capability": item["capability"],
                "language": item["language"],
                "body": build_body(item, gen_cfg, template_kwargs),
            }
            lines.append(json.dumps(row, ensure_ascii=False))
    return lines


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--benchmarks", nargs="+", default=ALL_BENCHMARKS, choices=ALL_BENCHMARKS)
    p.add_argument("--languages", nargs="+", help="MGSM language filter")
    p.add_argument("--limit", type=positive_int, help="items per benchmark (MGSM: problems per language)")
    p.add_argument("--chat-template-kwargs", help="JSON merged over the pinned date_string (the app adds job kwargs on top)")
    p.add_argument("--out", required=True, help="e.g. requests/smoke30.jsonl")
    args = p.parse_args()

    template_kwargs = json.loads(args.chat_template_kwargs) if args.chat_template_kwargs else None
    # Same item order as runner.py given the same flags.
    lines = export_lines(args.benchmarks, args.limit, args.languages, template_kwargs)
    text = "".join(line + "\n" for line in lines)
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(text, encoding="utf-8")
    print(f"{len(lines)} requests -> {out}")
    print(f"sha256 {hashlib.sha256(text.encode('utf-8')).hexdigest()}")


if __name__ == "__main__":
    main()
