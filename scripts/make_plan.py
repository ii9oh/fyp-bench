"""Write a plan.json for the FYP Bench app (DESIGN §6.1).

Each --job is MODEL VARIANT BITS GGUF_PATH [key=value ...]; extra keys: method (default
gguf), requests (default --requests), kwargs (JSON chat_template_kwargs), notes.
The GGUF is hashed so the app and ingest can check the file.

Usage:
  python scripts/make_plan.py --plan-id pilot-2026-10-20 --requests smoke30.jsonl \\
      --job llama-3.2-1b-instruct Q4_K_M 4 models/spike/Llama-3.2-1B-Instruct-Q4_K_M.gguf \\
      --job qwen3.5-0.8b Q4_K_M 4 models/Qwen3.5-0.8B-Q4_K_M.gguf 'kwargs={"enable_thinking": false}' \\
      --receiver-token "$FYP_BENCH_TOKEN"
"""
import argparse
import json
import os
import secrets
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from bench.receive import lan_ip  # noqa: E402
from bench.runner import file_sha256  # noqa: E402

# --cache-ram 0: llama-server's host prompt cache (default 8 GiB) stores every idle slot
# and grew the app by ~7-17 MB per item on the C51, which would exhaust phone RAM over a full
# run. Outputs are unchanged (Mac: 30/30 identical with and without it).
ENGINE_ARGS = {
    "android": ["-c", "4096", "-t", "8", "--jinja", "--cache-ram", "0"],
    "ios": ["-c", "4096", "-ngl", "99", "--jinja", "--cache-ram", "0"],
}
JOB_KEYS = {"method", "requests", "kwargs", "notes"}


def parse_job(fields, default_requests):
    if len(fields) < 4:
        raise ValueError(f"--job needs MODEL VARIANT BITS GGUF_PATH, got {fields}")
    model, variant, bits, path = fields[:4]
    extra = {}
    for field in fields[4:]:
        key, sep, value = field.partition("=")
        if not sep or key not in JOB_KEYS:
            raise ValueError(f"bad job option {field!r} (expected one of {sorted(JOB_KEYS)} as key=value)")
        extra[key] = value
    path = Path(path)
    if not path.is_file():
        raise ValueError(f"model file not found: {path}")
    kwargs = json.loads(extra.get("kwargs", "{}"))
    if not isinstance(kwargs, dict):
        raise ValueError(f"kwargs must be a JSON object: {extra['kwargs']}")
    method = extra.get("method", "gguf")
    bits = float(bits)
    return {
        "job_id": f"{model}__{variant}" if method == "gguf" else f"{model}__{method}__{variant}",
        "model": model,
        "method": method,
        "variant": variant,
        "bits": int(bits) if bits.is_integer() else bits,
        "file": path.name,
        "sha256": file_sha256(path),
        "requests": extra.get("requests", default_requests),
        "chat_template_kwargs": kwargs,
        "notes": extra.get("notes", ""),
    }


def main(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument("--plan-id", required=True)
    p.add_argument("--job", nargs="+", action="append", required=True, metavar="FIELD",
                   help="MODEL VARIANT BITS GGUF_PATH [method=..] [requests=..] [kwargs=JSON] [notes=..]")
    p.add_argument("--requests", default="smoke30.jsonl", help="default requests file name for jobs")
    p.add_argument("--requests-dir", default=ROOT / "requests", help="checked for the requests files")
    p.add_argument("--min-cooldown-s", type=int, default=120)
    p.add_argument("--idle-baseline-s", type=int, default=30)
    p.add_argument("--cooldown-between-items-s", type=float, default=0)
    p.add_argument("--receiver-url", help="default: http://<this Mac's LAN IP>:8765/upload")
    p.add_argument("--receiver-token", default=os.environ.get("FYP_BENCH_TOKEN"),
                   help="default: $FYP_BENCH_TOKEN, else a new random token")
    p.add_argument("--out", help="default: plans/<plan_id>.json")
    args = p.parse_args(argv)

    try:
        jobs = [parse_job(fields, args.requests) for fields in args.job]
    except (ValueError, json.JSONDecodeError) as e:
        p.error(str(e))
    ids = [j["job_id"] for j in jobs]
    if len(set(ids)) != len(ids):
        p.error(f"duplicate job ids: {ids}")
    for name in sorted({j["requests"] for j in jobs}):
        if not (Path(args.requests_dir) / name).is_file():
            print(f"warning: {name} not found in {args.requests_dir} (run bench.export_requests)", file=sys.stderr)

    cooldown_items = args.cooldown_between_items_s
    token = args.receiver_token or secrets.token_urlsafe(16)
    plan = {
        "plan_id": args.plan_id,
        "platform_engine_args": ENGINE_ARGS,
        "min_cooldown_s": args.min_cooldown_s,
        "idle_baseline_s": args.idle_baseline_s,
        "cooldown_between_items_s": int(cooldown_items) if float(cooldown_items).is_integer() else cooldown_items,
        "receiver_url": args.receiver_url or f"http://{lan_ip()}:8765/upload",
        "receiver_token": token,
        "jobs": jobs,
    }
    out = Path(args.out) if args.out else ROOT / "plans" / f"{args.plan_id}.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(plan, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"{len(jobs)} jobs -> {out}")
    if not args.receiver_token:
        print(f"receiver token (new): start the receiver with --token {token}")


if __name__ == "__main__":
    main()
