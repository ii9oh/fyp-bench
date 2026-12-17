"""Answer extraction and scoring. The same code scores GPU, Android and iPhone outputs."""
import re
import unicodedata

LETTERS = "ABCDE"

_FINAL_RE = re.compile(r"final\s+answer\s*[:：]?\s*\**\s*\$?\s*(-?[\d,]*\.?\d+)", re.IGNORECASE)
_NUMBER_RE = re.compile(r"-?\d[\d,]*\.?\d*|-?\.\d+")


def normalise_digits(text):
    """Map any Unicode decimal digit (Bengali ০-৯, Thai ๐-๙, full-width, …) to 0-9."""
    out = []
    for ch in text:
        if ch.isdigit() and not ("0" <= ch <= "9"):
            try:
                out.append(str(unicodedata.decimal(ch)))
                continue
            except ValueError:
                pass
        out.append(ch)
    return "".join(out)


def extract_choice(text, n_choices=4):
    valid = LETTERS[:n_choices]
    text = text.strip()
    match = re.search(rf"\b([{valid}])\b", text)
    return match.group(1) if match else None


def _to_number(token):
    token = token.replace(",", "").rstrip(".")
    try:
        return float(token)
    except ValueError:
        return None


def extract_number(text):
    text = normalise_digits(text)
    final = _FINAL_RE.findall(text)
    if final:
        return _to_number(final[-1])
    numbers = _NUMBER_RE.findall(text)
    return _to_number(numbers[-1]) if numbers else None


def score(item, output_text):
    """Return (parsed_answer, correct) for one item."""
    if item["choices"] is not None:
        parsed = extract_choice(output_text, len(item["choices"]))
        return parsed, int(parsed == item["gold"])
    parsed = extract_number(output_text)
    gold = _to_number(item["gold"])
    correct = parsed is not None and gold is not None and abs(parsed - gold) < 1e-6
    return parsed, int(correct)
