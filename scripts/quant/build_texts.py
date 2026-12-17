"""Build calibration and held-out evaluation texts for the quantization-recipe experiments.

Reads only the local Hugging Face cache (no network), and only splits that are disjoint
from the frozen evaluation items (those come from the test/validation splits in bench/items.py):
  GSM8K train, ARC-Challenge train, HellaSwag train  -> calibration
  GSM8K train (a disjoint slice), ARC-Challenge validation, MMLU validation -> held-out KLD texts

Usage:
  python scripts/quant/build_texts.py plan   # writes data/quant/to_translate.jsonl
  python scripts/quant/translate.py          # fills data/quant/translations.jsonl (needs llama-server)
  python scripts/quant/build_texts.py write  # writes data/quant/calib_*.txt and eval_*.txt
"""

import glob
import json
import os
import random
import re
import sys

ROOT = os.path.join(os.path.dirname(__file__), "..", "..")
OUT = os.path.join(ROOT, "data", "quant")
CACHE = os.path.expanduser("~/.cache/huggingface/datasets")
SEED = 20261124
LANGS = ["zh", "ja", "th", "bn", "sw"]  # MGSM languages of the study besides en

N_CALIB_EN = 96  # English GSM8K problems in calib_en
N_CALIB_ML_EN = 36  # English GSM8K problems kept in calib_ml
N_CALIB_ML_TR = 12  # problems translated into each language for calib_ml
N_EVAL = 8  # parallel held-out problems per language
N_KNOW = 150  # ARC train + HellaSwag train items in each calibration set
N_EVAL_KNOW = 60  # MMLU validation + ARC validation items in eval_knowledge


def arrow(pattern):
    import pyarrow as pa

    (path,) = glob.glob(os.path.join(CACHE, pattern))
    with pa.memory_map(path) as src:
        return pa.ipc.open_stream(src).read_all().to_pylist()


def gsm_text(row):
    answer = re.sub(r"<<[^>]*>>", "", row["answer"])
    work, final = answer.split("####")
    return f"Question: {row['question'].strip()}\nAnswer: {work.strip()}\nThe answer is {final.strip()}."


def mc_text(question, labels, texts, gold):
    opts = "\n".join(f"{l}. {t}" for l, t in zip(labels, texts))
    return f"Question: {question.strip()}\n{opts}\nAnswer: {gold}"


def arc_text(row):
    return mc_text(row["question"], row["choices"]["label"], row["choices"]["text"], row["answerKey"])


def mmlu_text(row):
    return mc_text(row["question"], "ABCD", row["choices"], "ABCD"[row["answer"]])


def hellaswag_text(row):
    return f"{row['activity_label']}: {row['ctx'].strip()} {row['endings'][int(row['label'])].strip()}"


def splits():
    rng = random.Random(SEED)
    gsm = arrow("openai___gsm8k/main/*/*/gsm8k-train.arrow")
    order = list(range(len(gsm)))
    rng.shuffle(order)
    eval_ids = order[:N_EVAL]
    calib_ids = order[N_EVAL : N_EVAL + N_CALIB_EN]
    return gsm, rng, eval_ids, calib_ids


def plan():
    gsm, _, eval_ids, calib_ids = splits()
    rows = [
        {"id": f"{kind}-{i}-{lang}", "lang": lang, "text": gsm_text(gsm[i])}
        for kind, ids in (("eval", eval_ids), ("calib", calib_ids[:N_CALIB_ML_TR]))
        for i in ids
        for lang in LANGS
    ]
    os.makedirs(OUT, exist_ok=True)
    with open(os.path.join(OUT, "to_translate.jsonl"), "w") as f:
        f.writelines(json.dumps(r, ensure_ascii=False) + "\n" for r in rows)
    print(f"{len(rows)} translations planned -> {OUT}/to_translate.jsonl")


def write():
    gsm, rng, eval_ids, calib_ids = splits()
    tr = {}
    with open(os.path.join(OUT, "translations.jsonl")) as f:
        for line in f:
            r = json.loads(line)
            if r["finish_reason"] == "stop":  # "length" means the translation looped; drop it
                tr[r["id"]] = r["translation"]
    print(f"{len(tr)} usable translations")

    arc_train = arrow("allenai___ai2_arc/ARC-Challenge/*/*/ai2_arc-train.arrow")
    hs_train = arrow("Rowan___hellaswag/default/*/*/hellaswag-train.arrow")
    know = [arc_text(r) for r in rng.sample(arc_train, N_KNOW)]
    know += [hellaswag_text(r) for r in rng.sample(hs_train, N_KNOW)]
    rng.shuffle(know)

    en = [gsm_text(gsm[i]) for i in calib_ids]
    ml = en[:N_CALIB_ML_EN] + [
        tr[k] for i in calib_ids[:N_CALIB_ML_TR] for l in LANGS if (k := f"calib-{i}-{l}") in tr
    ]
    rng.shuffle(ml)
    files = {
        "calib_en.txt": en + know,
        "calib_ml.txt": ml + know,
        "eval_en.txt": [gsm_text(gsm[i]) for i in eval_ids],
    }
    for l in LANGS:
        files[f"eval_{l}.txt"] = [tr[k] for i in eval_ids if (k := f"eval-{i}-{l}") in tr]
    arc_val = arrow("allenai___ai2_arc/ARC-Challenge/*/*/ai2_arc-validation.arrow")
    mmlu_val = arrow("cais___mmlu/all/*/*/mmlu-validation.arrow")
    # Known issue (REVIEW_2026-12-02 finding 12), deliberately NOT fixed: this sample shares `rng` with
    # rng.shuffle(ml) above, whose length depends on how many translations ended with "stop". Re-running
    # translate.py (or changing its max_tokens) therefore selects a different eval_knowledge set. The current
    # data/quant/*.txt and results/quant/base/*.kld were made with this code; changing the RNG use here would
    # silently change regenerated texts. If texts are ever regenerated, regenerate `kld.sh base` and all KLD
    # rows too, or switch to independent seeds (e.g. random.Random(f"{SEED}-eval-knowledge")) in a new round.
    files["eval_knowledge.txt"] = [arc_text(r) for r in rng.sample(arc_val, N_EVAL_KNOW)] + [
        mmlu_text(r) for r in rng.sample(mmlu_val, N_EVAL_KNOW)
    ]
    for name, parts in files.items():
        # calib_* interleave math and knowledge so any --chunks prefix keeps the mix
        if name.startswith("calib_"):
            math, k = parts[: len(parts) - len(know)], know
            mixed, mi, ki = [], 0, 0
            while mi < len(math) or ki < len(k):
                if mi < len(math):
                    mixed.append(math[mi]); mi += 1
                if ki < len(k):
                    mixed.extend(k[ki : ki + 2]); ki += 2
            parts = mixed
        with open(os.path.join(OUT, name), "w") as f:
            f.write("\n\n".join(parts) + "\n")
        print(f"{name}: {len(parts)} docs")


if __name__ == "__main__":
    {"plan": plan, "write": write}[sys.argv[1]]()
