import json

from bench import prompts, request_body, runner
from bench.request_body import DATE_STRING, build_body

GEN = {"mc": {"max_tokens": 8, "temperature": 0.0}, "cot": {"max_tokens": 512, "temperature": 0.0}}
MC = {"benchmark": "mmlu", "question": "Q?", "choices": ["a", "b", "c", "d"], "gold": "C"}
HS = {"benchmark": "hellaswag", "question": "ctx", "choices": ["a", "b", "c", "d"], "gold": "A"}
MATH = {"benchmark": "gsm8k", "question": "1+1?", "choices": None, "gold": "2"}
MGSM = {"benchmark": "mgsm", "question": "১+১?", "choices": None, "gold": "2"}


def old_runner_body(item, gen_cfg, template_kwargs):
    """runner.query() body before the refactor (copied verbatim)."""
    mc = prompts.is_multiple_choice(item)
    cfg = gen_cfg["mc" if mc else "cot"]
    body = {
        "messages": prompts.build_messages(item),
        "max_tokens": cfg["max_tokens"],
        "temperature": cfg["temperature"],
        "seed": 0,
        "cache_prompt": False,
    }
    if mc:
        body["grammar"] = prompts.mc_grammar(len(item["choices"]))
    if template_kwargs:
        body["chat_template_kwargs"] = template_kwargs
    return body


def test_byte_identical_to_old_runner_plus_date_pin():
    for item in (MC, HS, MATH, MGSM):
        for kwargs in (None, {}, {"enable_thinking": False}):
            expected = old_runner_body(item, GEN, kwargs)
            expected["chat_template_kwargs"] = {"date_string": DATE_STRING, **(kwargs or {})}
            got = build_body(item, GEN, kwargs)
            # requests.post(json=...) serialises with json.dumps defaults.
            assert json.dumps(got) == json.dumps(expected)
            assert json.dumps(got, ensure_ascii=False) == json.dumps(expected, ensure_ascii=False)


def test_key_order_and_mc_grammar():
    assert list(build_body(MC, GEN)) == [
        "messages", "max_tokens", "temperature", "seed", "cache_prompt", "grammar", "chat_template_kwargs"]
    assert list(build_body(MATH, GEN)) == [
        "messages", "max_tokens", "temperature", "seed", "cache_prompt", "chat_template_kwargs"]
    assert build_body(MC, GEN)["grammar"] == 'root ::= "A" | "B" | "C" | "D"'
    assert build_body(MATH, GEN)["max_tokens"] == 512


def test_date_pinned_and_caller_kwargs_win():
    assert DATE_STRING == "26 Jul 2024"
    assert build_body(MC, GEN)["chat_template_kwargs"] == {"date_string": "26 Jul 2024"}
    kw = build_body(MC, GEN, {"enable_thinking": False})["chat_template_kwargs"]
    assert kw == {"date_string": "26 Jul 2024", "enable_thinking": False}
    assert build_body(MC, GEN, {"date_string": "1 Jan 2025"})["chat_template_kwargs"]["date_string"] == "1 Jan 2025"


def test_caller_kwargs_not_mutated():
    kwargs = {"enable_thinking": False}
    build_body(MC, GEN, kwargs)
    assert kwargs == {"enable_thinking": False}


def test_gen_cfg_from_config():
    cfg = request_body.load_gen_cfg()
    assert cfg["mc"]["max_tokens"] == 8 and cfg["cot"]["max_tokens"] == 512


def test_runner_query_posts_build_body(monkeypatch):
    sent = {}

    class Resp:
        def raise_for_status(self):
            pass

        def json(self):
            return {"choices": [{"message": {"content": "A"}}]}

    def fake_post(url, json, timeout):
        sent.update(url=url, body=json, timeout=timeout)
        return Resp()

    monkeypatch.setattr(runner.requests, "post", fake_post)
    data, t0, t1 = runner.query("http://x:8080", MC, GEN, {"enable_thinking": False}, 5)
    assert sent["url"] == "http://x:8080/v1/chat/completions"
    assert sent["body"] == build_body(MC, GEN, {"enable_thinking": False})
    assert data["choices"][0]["message"]["content"] == "A" and t1 >= t0
