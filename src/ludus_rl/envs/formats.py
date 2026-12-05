"""The one home of the prompt and answer formats shared by the numeric-answer environments.

GSM8K and the reasoning-gym adapter pose questions the same way and read answers the same
way, so a model is asked one thing and scored one way across environments:

  chat     the user message is the question, a blank line, then INSTRUCTION, which asks
           for the work first and then the final answer on its own last line,
           "Answer: <number>", digits only: exactly what the strict reader, the reward,
           accepts
  fewshot  blocks of "Question: ...", optional worked steps, "Answer: <number>", separated
           by a blank line; the prompt ends with the task's question and a newline
  scoring  two readers: the strict
           one (ludus_rl/envs/strict.py) pays the reward and the headline accuracy, the
           lenient one (ludus_rl/envs/answers.py) is a diagnostic column; both read an
           "Answer: N" line and a "#### N" line (HASH_MARKER), only the lenient one reads
           a bare \\boxed{N} (strict point 7), and ludus_rl/envs/scoring.py runs them

Each environment's config dataclass takes its labels and instruction from here as
defaults, so a config can still override them, but no default exists twice.
"""

from __future__ import annotations

QUESTION_LABEL = "Question:"
ANSWER_LABEL = "Answer:"
# The chat instruction. It asks for the work before the
# answer: the wording before it ('Solve the problem step by step. End with one line of the form
# "Answer: <number>" and write nothing after it: digits only, no units or words.') made AI2's
# OLMo 2 1B Instruct answer with the label line alone, with no work before it, and it was right
# far less often than when it works the problem first, as this one asks.
# Chosen on the dev split, never on test. The readers are unchanged: the marker is still the
# label line, which is the last line the instruction asks for.
INSTRUCTION = (
    'Think through the problem step by step and show your work. Then give the final answer on its own '
    'last line as "{answer_label} <number>", using digits only.'
)
# GSM8K's own final-answer marker. It introduces the gold answer in GSM8K, and the base
# model can emit it unprompted on word problems, so a "#### N" line is
# read as an explicit answer, exactly like "Answer: N".
HASH_MARKER = "####"


def rendered(what: str, template: str, **fields) -> str:
    """``template`` rendered with ``fields`` (``str.format``), or a refusal (``ValueError``, one line) when it does not
    render with them or renders longer than ``RL_PROMPT_CHARS_MAX`` characters:
    a format width in a template option ({index:>100000000}) would make every prompt that long. A width or a precision
    in a field's format larger than the limit is refused before anything is rendered (rendering it would itself take
    that much memory); the rest is rendered and measured. For a config's own check at validation, before any task is
    built; ``what`` names the option."""
    import re
    import string

    from ludus_rl import policy as rl_policy

    limit = rl_policy.RL_PROMPT_CHARS_MAX
    try:
        specs = [spec for _, name, spec, _ in string.Formatter().parse(template) if name is not None and spec]
    except ValueError as err:
        raise ValueError(f"{what} does not render with {', '.join(sorted(fields))}: ValueError: {err}") from None
    widest = max((int(n) for spec in specs for n in re.findall(r"\d+", spec)), default=0)
    if widest > limit:
        raise ValueError(f"{what} asks for a field {widest:,} characters wide, more than a prompt may hold "
                         f"({limit:,})")
    try:
        text = template.format(**fields)
    except (KeyError, IndexError, ValueError, AttributeError) as err:
        raise ValueError(f"{what} does not render with {', '.join(sorted(fields))}: {type(err).__name__}: {err}") from None
    if len(text) > limit:
        raise ValueError(f"{what} renders to {len(text):,} characters, more than a prompt may hold ({limit:,})")
    return text


def user_message(question: str, instruction: str, answer_label: str) -> str:
    """Return the chat user message: the question, a blank line, then one instruction line."""
    return f"{question.strip()}\n\n{instruction.format(answer_label=answer_label)}"


def fewshot_block(question: str, steps: str, answer: str, question_label: str, answer_label: str) -> str:
    """Render one fewshot exemplar: the question, worked steps when there are any, the answer line."""
    lines = [f"{question_label} {question.strip()}"]
    if steps.strip():
        lines.append(steps.strip())
    lines.append(f"{answer_label} {answer}")
    return "\n".join(lines)


def fewshot_prompt(blocks: list[str], question: str, question_label: str) -> str:
    """Join exemplar blocks and end with the task's question, so the model writes the rest."""
    return "\n\n".join([*blocks, f"{question_label} {question.strip()}\n"])


def fewshot_stop(question_label: str) -> tuple[str, ...]:
    """Return the stop strings of the fewshot format: the start of the next question."""
    return ("\n" + question_label,)
