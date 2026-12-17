from bench import prompts, score

MC = {"benchmark": "mmlu", "choices": ["a", "b", "c", "d"], "gold": "C"}
MATH = {"benchmark": "gsm8k", "choices": None, "gold": "1250"}


def test_choice_plain_letter():
    assert score.score(MC, "C") == ("C", 1)


def test_choice_with_punctuation():
    assert score.extract_choice("(B) because...", 4) == "B"
    assert score.extract_choice("Answer: D.", 4) == "D"


def test_choice_out_of_range_ignored():
    assert score.extract_choice("E", 4) is None


def test_number_final_answer_line():
    text = "First 1000 + 250 = 1250 dollars.\nFinal answer: 1,250"
    assert score.score(MATH, text) == (1250.0, 1)


def test_number_falls_back_to_last_number():
    assert score.extract_number("so she earns 18 dollars") == 18.0


def test_number_final_answer_beats_later_numbers():
    assert score.extract_number("Final answer: 42\n(checked in 3 steps)") == 42.0


def test_number_negative_and_decimal():
    assert score.extract_number("Final answer: -3.5") == -3.5


def test_bengali_and_thai_digits():
    assert score.extract_number("Final answer: ১৮") == 18.0
    assert score.extract_number("คำตอบสุดท้าย ๑๘") == 18.0


def test_wrong_number():
    assert score.score(MATH, "Final answer: 1200")[1] == 0


def test_no_number():
    assert score.score(MATH, "I don't know") == (None, 0)


def test_mc_grammar():
    assert prompts.mc_grammar(4) == 'root ::= "A" | "B" | "C" | "D"'
    assert prompts.mc_grammar(5).endswith('"E"')


def test_prompt_contains_choices():
    item = {"benchmark": "arc_challenge", "question": "Q?", "choices": ["x", "y", "z"]}
    content = prompts.build_messages(item)[0]["content"]
    assert "A. x" in content and "C. z" in content


def test_android_probe_parsing():
    from bench.android_monitor import parse_probe
    out = """VmHWM:	  912340 kB
VmRSS:	  900000 kB
  USB powered: true
  Charge counter: 690120
  level: 14
  voltage: 3717
  temperature: 277
Thermal Status: 0
	Temperature{mValue=30.0, mType=0, mName=soc-thmzone"""
    s = parse_probe(out)
    assert s["hwm_kb"] == 912340 and s["charge_uah"] == 690120
    assert s["battery_pct"] == 14 and s["voltage_mv"] == 3717 and s["battery_temp_dc"] == 277
    assert s["thermal_status"] == 0 and s["usb_powered"] is True
