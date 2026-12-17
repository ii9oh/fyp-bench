"""Translate data/quant/to_translate.jsonl with the model's own F16 master on a local llama-server.

Start the server first:  scripts/mac_server.sh models/gguf/Qwen3.5-2B-F16.gguf
Resumable: rows already in translations.jsonl are skipped.
"""

import json
import os
import sys
import urllib.request

OUT = os.path.join(os.path.dirname(__file__), "..", "..", "data", "quant")
URL = os.environ.get("LLAMA_URL", "http://127.0.0.1:8080/v1/chat/completions")
NAMES = {"zh": "Simplified Chinese", "ja": "Japanese", "th": "Thai", "bn": "Bengali", "sw": "Swahili"}
PROMPT = (
    "Translate the following math word problem and its worked solution into {lang}. "
    "Keep every number and the line structure. Translate the words 'Question', 'Answer' and "
    "'The answer is' too. Output only the translation.\n\n{text}"
)


def check_server():
    """Warn when the default URL is used and report which model answers (REVIEW_2026-12-02 finding 11).

    127.0.0.1:8080 is also the port of `adb forward tcp:8080` in android_deploy.sh / overnight_android.sh, so
    with the default URL this script may talk to the phone's model instead of the Mac F16 master. Best effort:
    it only prints to stderr and never changes what is sent or written.
    """
    if "LLAMA_URL" not in os.environ:
        print(f"warning: LLAMA_URL not set, using {URL}; port 8080 may be an adb forward to the phone", file=sys.stderr)
    props = URL.split("/v1/", 1)[0] + "/props"
    try:
        with urllib.request.urlopen(props, timeout=10) as resp:
            path = json.load(resp).get("model_path", "?")
        print(f"server at {props} reports model_path={path}", file=sys.stderr)
        if "F16" not in os.path.basename(path):
            print("warning: the server does not report an F16 model; translations should come from the F16 master",
                  file=sys.stderr)
    except Exception as e:  # noqa: BLE001 - diagnostics only
        print(f"warning: could not read {props}: {e}", file=sys.stderr)


def main():
    check_server()
    done_path = os.path.join(OUT, "translations.jsonl")
    done = set()
    if os.path.exists(done_path):
        with open(done_path) as f:
            done = {json.loads(l)["id"] for l in f}
    with open(os.path.join(OUT, "to_translate.jsonl")) as f:
        todo = [r for r in map(json.loads, f) if r["id"] not in done]
    print(f"{len(done)} done, {len(todo)} to go", flush=True)
    for n, row in enumerate(todo, 1):
        body = {
            "messages": [{"role": "user", "content": PROMPT.format(lang=NAMES[row["lang"]], text=row["text"])}],
            "temperature": 0.0,
            "max_tokens": 700,  # a looping translation (seen in sw) stops here and is dropped later
            "chat_template_kwargs": {"enable_thinking": False},
        }
        req = urllib.request.Request(URL, json.dumps(body).encode(), {"Content-Type": "application/json"})
        with urllib.request.urlopen(req, timeout=900) as resp:
            out = json.load(resp)
        choice = out["choices"][0]
        rec = {
            "id": row["id"],
            "lang": row["lang"],
            "translation": choice["message"]["content"].strip(),
            "finish_reason": choice["finish_reason"],
            "tokens": out["usage"]["completion_tokens"],
        }
        with open(done_path, "a") as f:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")
        print(f"[{n}/{len(todo)}] {row['id']} {rec['tokens']} tok {rec['finish_reason']}", flush=True)


if __name__ == "__main__":
    main()
