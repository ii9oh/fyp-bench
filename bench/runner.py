"""Run frozen item sets against a llama-server endpoint and log one JSONL row per item.

The server can run on the Mac, on an Android phone (reached through `adb forward` or
Wi-Fi), or on a Colab GPU. Results are resumable: rerunning with the same --out skips
items that are already logged.

Example:
  python -m bench.runner --base-url http://127.0.0.1:8080 \
      --platform android --device "Galaxy S24" --runtime llama.cpp \
      --model llama-3.2-1b-instruct --method gguf --variant Q4_K_M --bits 4 \
      --quant-file models/Llama-3.2-1B-Instruct-Q4_K_M.gguf \
      --benchmarks mmlu gsm8k --limit 20 --android-monitor
"""
import argparse
import hashlib
import json
import time
import uuid
from datetime import datetime, timezone
from pathlib import Path

import requests

from bench import request_body, score
from bench.android_monitor import AndroidMonitor
from bench.ios_monitor import IOSMonitor
from bench.jsonl import nonempty_lines

ROOT = Path(__file__).resolve().parent.parent
ALL_BENCHMARKS = ["mmlu", "arc_challenge", "hellaswag", "gsm8k", "mgsm"]


def file_sha256(path, chunk=1 << 20):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while block := f.read(chunk):
            h.update(block)
    return h.hexdigest()


def positive_int(text):
    """argparse type: an int >= 1 (so --limit 0 is an error, not "no limit")."""
    value = int(text)
    if value < 1:
        raise argparse.ArgumentTypeError(f"must be >= 1, got {value}")
    return value


def load_items(benchmark, limit=None, languages=None):
    """Items of one benchmark. `languages` filters MGSM only (the others are English-only);
    `limit` is items per benchmark (MGSM: problems per language), None for all."""
    path = ROOT / "data" / "items" / f"{benchmark}.jsonl"
    items = [json.loads(line) for _, line in nonempty_lines(path.read_text(encoding="utf-8"))]
    if languages and benchmark == "mgsm":
        items = [it for it in items if it["language"] in languages]
    if limit is not None:
        if benchmark == "mgsm":
            # Keep the first `limit` problems in every language so they stay parallel.
            keep = sorted({it["meta"]["source_index"] for it in items})[:limit]
            items = [it for it in items if it["meta"]["source_index"] in keep]
        else:
            items = items[:limit]
    return items


def server_info(base_url):
    try:
        props = requests.get(f"{base_url}/props", timeout=10).json()
        return {"build_info": props.get("build_info"), "n_ctx": props.get("default_generation_settings", {}).get("n_ctx")}
    except Exception:
        return {}


def query(base_url, item, gen_cfg, template_kwargs, timeout):
    body = request_body.build_body(item, gen_cfg, template_kwargs)
    t0 = time.time()
    resp = requests.post(f"{base_url}/v1/chat/completions", json=body, timeout=timeout)
    resp.raise_for_status()
    data = resp.json()
    return data, t0, time.time()


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--base-url", default="http://127.0.0.1:8080")
    p.add_argument("--benchmarks", nargs="+", default=ALL_BENCHMARKS, choices=ALL_BENCHMARKS)
    p.add_argument("--languages", nargs="+", help="MGSM language filter")
    p.add_argument("--limit", type=positive_int, help="items per benchmark (MGSM: problems per language)")
    p.add_argument("--out", help="results JSONL (default: results/raw/<run_id>.jsonl)")
    p.add_argument("--platform", required=True, choices=["mac", "gpu", "android", "ios"])
    p.add_argument("--device", required=True)
    p.add_argument("--os-version", default="")
    p.add_argument("--runtime", required=True, choices=["llama.cpp", "mlc"])
    p.add_argument("--model", required=True)
    p.add_argument("--method", required=True, help="gguf | gguf-imatrix | mlc | gptq | awq | nf4 | fp16 | qat")
    p.add_argument("--variant", required=True, help="e.g. Q4_K_M, q4f16_1, fp16")
    p.add_argument("--bits", type=float, required=True)
    p.add_argument("--quant-file", help="local model file, hashed for traceability")
    p.add_argument("--chat-template-kwargs", help='JSON, e.g. {"enable_thinking": false}')
    p.add_argument("--android-monitor", action="store_true")
    p.add_argument("--adb-serial")
    p.add_argument("--ios-monitor", metavar="URL", help="FYPBench metrics endpoint, e.g. http://172.20.10.1:8081")
    p.add_argument("--cooldown", type=float, default=0.0, help="seconds to sleep between items")
    p.add_argument("--timeout", type=float, default=600)
    p.add_argument("--notes", default="")
    p.add_argument("--engine-args", help='llama-server flags the server was started with, e.g. "-c 4096 -t 8 --jinja" '
                   "(android_deploy.sh prints them); stored in every row as engine_args")
    args = p.parse_args()

    gen_cfg = request_body.load_gen_cfg()
    template_kwargs = json.loads(args.chat_template_kwargs) if args.chat_template_kwargs else None
    run_id = f"{datetime.now():%Y%m%d-%H%M%S}-{args.platform}-{args.model}-{args.variant}"
    out = Path(args.out) if args.out else ROOT / "results" / "raw" / f"{run_id}.jsonl"
    out.parent.mkdir(parents=True, exist_ok=True)
    done = set()
    if out.exists():
        done = {json.loads(line)["item_id"] for _, line in nonempty_lines(out.read_text(encoding="utf-8"))}

    quant_hash = file_sha256(args.quant_file) if args.quant_file else None
    info = server_info(args.base_url)
    monitor = None
    if args.android_monitor:
        monitor = AndroidMonitor(args.adb_serial).start()
    elif args.ios_monitor:
        monitor = IOSMonitor(args.ios_monitor).start()

    items = [it for b in args.benchmarks for it in load_items(b, args.limit, args.languages)]
    todo = [it for it in items if it["item_id"] not in done]
    print(f"{len(todo)} items to run ({len(done)} already in {out.name})", flush=True)
    started = time.time()

    try:
        with out.open("a", encoding="utf-8") as f:
            for n, item in enumerate(todo, 1):
                if isinstance(monitor, IOSMonitor):
                    monitor.reset_peak()
                data, t0, t1 = query(args.base_url, item, gen_cfg, template_kwargs, args.timeout)
                text = data["choices"][0]["message"].get("content") or ""
                timings = data.get("timings", {})
                usage = data.get("usage", {})
                parsed, correct = score.score(item, text)
                row = {
                    "run_id": run_id,
                    "timestamp": datetime.now(timezone.utc).isoformat(),
                    "platform": args.platform,
                    "device": args.device,
                    "os_version": args.os_version,
                    "runtime": args.runtime,
                    "runtime_build": info.get("build_info"),
                    "model": args.model,
                    "method": args.method,
                    "variant": args.variant,
                    "bits": args.bits,
                    "quant_file_sha256": quant_hash,
                    "benchmark": item["benchmark"],
                    "capability": item["capability"],
                    "language": item["language"],
                    "item_id": item["item_id"],
                    "output_text": text,
                    "parsed_answer": parsed,
                    "gold": item["gold"],
                    "correct": correct,
                    "finish_reason": data["choices"][0].get("finish_reason"),
                    "prompt_tokens": timings.get("prompt_n", usage.get("prompt_tokens")),
                    "output_tokens": timings.get("predicted_n", usage.get("completion_tokens")),
                    # Non-streaming: prefill time is the time to first token.
                    "ttft_ms": timings.get("prompt_ms"),
                    "prefill_tps": timings.get("prompt_per_second"),
                    "decode_tps": timings.get("predicted_per_second"),
                    "wall_s": round(t1 - t0, 3),
                    "notes": args.notes,
                    "request_id": uuid.uuid4().hex[:8],
                }
                if args.engine_args:
                    row["engine_args"] = args.engine_args
                if monitor:
                    row.update(monitor.window(t0, t1))
                f.write(json.dumps(row, ensure_ascii=False) + "\n")
                f.flush()
                elapsed = time.time() - started
                eta = elapsed / n * (len(todo) - n)
                print(f"[{n}/{len(todo)} {n / len(todo):4.0%}] {item['item_id']:24s} correct={correct} "
                      f"decode={row['decode_tps'] or 0:.1f} tok/s item={row['wall_s']:.1f}s "
                      f"elapsed={elapsed / 60:.1f}m eta={eta / 60:.1f}m", flush=True)
                if args.cooldown:
                    time.sleep(args.cooldown)
    finally:
        if monitor:
            monitor.stop()
    print(f"results -> {out}")


if __name__ == "__main__":
    main()
