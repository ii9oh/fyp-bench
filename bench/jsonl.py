"""JSONL line splitting that matches the writers.

str.splitlines() also breaks on U+2028, U+2029, U+0085, \\x0b, \\x0c and \\x1c-\\x1e, and
json.dumps(ensure_ascii=False) and Dart's jsonEncode write some of those raw inside strings,
so a valid row would be cut in two. JSON escapes \\n and \\r inside strings, so splitting on
'\\n' (and dropping a trailing '\\r') gives exactly one piece per row, the same count the
app's LineSplitter gives.
"""


def split_lines(text):
    """The lines of `text`, split on '\\n' only, each without a trailing '\\r'."""
    lines = text.split("\n")
    if lines and lines[-1] == "":
        lines.pop()
    return [line[:-1] if line.endswith("\r") else line for line in lines]


def nonempty_lines(text):
    """(line number, line) for every line that is not blank, numbered from 1."""
    return [(n, line) for n, line in enumerate(split_lines(text), 1) if line.strip()]
