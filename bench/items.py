"""Build the frozen evaluation item sets.

Every model, quantization variant and device is evaluated on exactly these items.
Output: data/items/<benchmark>.jsonl + data/items/manifest.json (counts + SHA-256).

Usage: python -m bench.items [--config configs/benchmarks.yaml]
"""
import argparse
import ast
import hashlib
import json
import random
import re
import urllib.request
from pathlib import Path

import yaml
from datasets import load_dataset

ROOT = Path(__file__).resolve().parent.parent
ITEMS_DIR = ROOT / "data" / "items"
LETTERS = "ABCDE"

# MGSM is the first 250 GSM8K test problems, translated. Excluding them from the
# GSM8K sample keeps the two benchmarks from sharing items.
MGSM_SOURCE_COUNT = 250
MGSM_URL = "https://raw.githubusercontent.com/google-research/url-nlp/main/mgsm/mgsm_{lang}.tsv"


def _as_list(value):
    return ast.literal_eval(value) if isinstance(value, str) else list(value)


def _hellaswag_clean(text):
    # Same preprocessing as lm-evaluation-harness.
    text = text.strip().replace(" [title]", ". ")
    text = re.sub(r"\[.*?\]", "", text)
    return text.replace("  ", " ")


def _sample(rng, population, n):
    return sorted(rng.sample(population, min(n, len(population))))


def build_mmlu(rng, n):
    ds = load_dataset("cais/mmlu", "all", split="test")
    for i in _sample(rng, range(len(ds)), n):
        row = ds[i]
        yield {
            "item_id": f"mmlu-{i}",
            "benchmark": "mmlu",
            "capability": "knowledge",
            "language": "en",
            "question": row["question"],
            "choices": _as_list(row["choices"]),
            "gold": LETTERS[int(row["answer"])],
            "meta": {"subject": row["subject"], "source_index": i},
        }


def build_arc(rng, n):
    ds = load_dataset("allenai/ai2_arc", "ARC-Challenge", split="test")
    for i in _sample(rng, range(len(ds)), n):
        row = ds[i]
        choices = row["choices"]
        if isinstance(choices, str):
            choices = ast.literal_eval(choices)
        labels = list(choices["label"])
        yield {
            "item_id": f"arc-{row['id']}",
            "benchmark": "arc_challenge",
            "capability": "commonsense",
            "language": "en",
            "question": row["question"],
            "choices": list(choices["text"]),
            # Some ARC items use 1-4 instead of A-D; normalise to letters by position.
            "gold": LETTERS[labels.index(row["answerKey"])],
            "meta": {"source_id": row["id"], "source_index": i},
        }


def build_hellaswag(rng, n):
    # Test labels are hidden, so the validation split is the standard evaluation set.
    ds = load_dataset("Rowan/hellaswag", split="validation")
    for i in _sample(rng, range(len(ds)), n):
        row = ds[i]
        ctx = row["ctx_a"] + " " + row["ctx_b"].capitalize()
        yield {
            "item_id": f"hellaswag-{row['ind']}",
            "benchmark": "hellaswag",
            "capability": "commonsense",
            "language": "en",
            "question": _hellaswag_clean(row["activity_label"] + ": " + ctx),
            "choices": [_hellaswag_clean(e) for e in _as_list(row["endings"])],
            "gold": LETTERS[int(row["label"])],
            "meta": {"activity": row["activity_label"], "source_index": i},
        }


def build_gsm8k(rng, n):
    ds = load_dataset("openai/gsm8k", "main", split="test")
    for i in _sample(rng, range(MGSM_SOURCE_COUNT, len(ds)), n):
        row = ds[i]
        yield {
            "item_id": f"gsm8k-{i}",
            "benchmark": "gsm8k",
            "capability": "math",
            "language": "en",
            "question": row["question"],
            "choices": None,
            "gold": row["answer"].split("####")[-1].strip().replace(",", ""),
            "meta": {"source_index": i},
        }


def _read_mgsm(lang):
    with urllib.request.urlopen(MGSM_URL.format(lang=lang)) as resp:
        lines = resp.read().decode("utf-8").splitlines()
    return [line.split("\t") for line in lines if line.strip()]


def build_mgsm(rng, n, languages):
    # The same problem indices are used in every language, so language is the only
    # thing that changes between rows with the same index.
    indices = _sample(rng, range(MGSM_SOURCE_COUNT), n)
    for lang in languages:
        rows = _read_mgsm(lang)
        for i in indices:
            question, answer = rows[i][0], rows[i][1]
            yield {
                "item_id": f"mgsm-{lang}-{i}",
                "benchmark": "mgsm",
                "capability": "multilingual",
                "language": lang,
                "question": question,
                "choices": None,
                "gold": answer.strip().replace(",", ""),
                "meta": {"source_index": i},
            }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default=ROOT / "configs" / "benchmarks.yaml")
    args = parser.parse_args()
    cfg = yaml.safe_load(Path(args.config).read_text())
    bcfg = cfg["benchmarks"]

    builders = {
        "mmlu": lambda rng: build_mmlu(rng, bcfg["mmlu"]["n"]),
        "arc_challenge": lambda rng: build_arc(rng, bcfg["arc_challenge"]["n"]),
        "hellaswag": lambda rng: build_hellaswag(rng, bcfg["hellaswag"]["n"]),
        "gsm8k": lambda rng: build_gsm8k(rng, bcfg["gsm8k"]["n"]),
        "mgsm": lambda rng: build_mgsm(rng, bcfg["mgsm"]["n"], bcfg["mgsm"]["languages"]),
    }

    ITEMS_DIR.mkdir(parents=True, exist_ok=True)
    manifest = {"seed": cfg["seed"], "benchmarks": {}}
    for name, build in builders.items():
        # Each benchmark gets its own RNG so changing one n doesn't reshuffle the others.
        rng = random.Random(f"{cfg['seed']}-{name}")
        rows = list(build(rng))
        path = ITEMS_DIR / f"{name}.jsonl"
        text = "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows)
        path.write_text(text, encoding="utf-8")
        manifest["benchmarks"][name] = {
            "file": path.name,
            "count": len(rows),
            "sha256": hashlib.sha256(text.encode("utf-8")).hexdigest(),
        }
        print(f"{name:14s} {len(rows):4d} items -> {path.relative_to(ROOT)}")

    (ITEMS_DIR / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")


if __name__ == "__main__":
    main()
