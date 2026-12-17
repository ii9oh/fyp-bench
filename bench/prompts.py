"""Prompt templates. One template per benchmark, identical on every platform.

The model's own chat template is applied by the runtime (llama-server --jinja / MLC).
"""

LETTERS = "ABCDE"

MC_INSTRUCTION = "Answer with the letter of the correct option only."
HELLASWAG_INSTRUCTION = "Choose the most plausible continuation. " + MC_INSTRUCTION
COT_INSTRUCTION = (
    "Solve the following math problem step by step. "
    "At the end, write the final answer on its own line as 'Final answer: N', "
    "where N is a number written with the digits 0-9."
)
MGSM_INSTRUCTION = (
    "Solve the following math problem step by step. Write your reasoning in the same "
    "language as the problem. At the end, write the final answer on its own line as "
    "'Final answer: N', where N is a number written with the digits 0-9."
)


def is_multiple_choice(item):
    return item["choices"] is not None


def _format_choices(choices):
    return "\n".join(f"{LETTERS[i]}. {c}" for i, c in enumerate(choices))


def mc_grammar(n_choices):
    """GBNF grammar restricting the output to one valid option letter."""
    options = " | ".join(f'"{LETTERS[i]}"' for i in range(n_choices))
    return f"root ::= {options}"


def build_messages(item):
    bench = item["benchmark"]
    if bench == "hellaswag":
        content = (
            f"{HELLASWAG_INSTRUCTION}\n\nContext: {item['question']}\n\n"
            f"{_format_choices(item['choices'])}\n\nAnswer:"
        )
    elif is_multiple_choice(item):
        content = (
            f"{MC_INSTRUCTION}\n\nQuestion: {item['question']}\n\n"
            f"{_format_choices(item['choices'])}\n\nAnswer:"
        )
    elif bench == "mgsm":
        content = f"{MGSM_INSTRUCTION}\n\n{item['question']}"
    else:
        content = f"{COT_INSTRUCTION}\n\nProblem: {item['question']}"
    return [{"role": "user", "content": content}]
