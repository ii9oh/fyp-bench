"""The /v1/chat/completions request body for one item.

Shared by runner.py (posts it to llama-server) and export_requests.py (writes it for the
on-device app), so both send exactly the same request.
"""
from pathlib import Path

import yaml

from bench import prompts

ROOT = Path(__file__).resolve().parent.parent

# Llama-3.x chat templates print "Today Date: <date_string>", which llama.cpp fills from
# the local clock. Pinning it keeps prompts identical across devices and days (DESIGN D6).
DATE_STRING = "26 Jul 2024"


def load_gen_cfg(path=ROOT / "configs" / "benchmarks.yaml"):
    """The `generation` block of configs/benchmarks.yaml."""
    return yaml.safe_load(Path(path).read_text())["generation"]


def build_body(item, gen_cfg, template_kwargs=None):
    """Request body for `item`. Caller kwargs are merged over the pinned date."""
    mc = prompts.is_multiple_choice(item)
    cfg = gen_cfg["mc" if mc else "cot"]
    body = {
        "messages": prompts.build_messages(item),
        "max_tokens": cfg["max_tokens"],
        "temperature": cfg["temperature"],
        "seed": 0,
        # Prefix caching would make prefill latency depend on run order.
        "cache_prompt": False,
    }
    if mc:
        body["grammar"] = prompts.mc_grammar(len(item["choices"]))
    body["chat_template_kwargs"] = {"date_string": DATE_STRING, **(template_kwargs or {})}
    return body
