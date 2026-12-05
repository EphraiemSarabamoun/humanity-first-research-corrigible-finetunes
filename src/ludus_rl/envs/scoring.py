"""The one scoring path of the numeric-answer environments (GSM8K and reasoning-gym).

Both environments pose a question, ask for a final line "Answer: <number>", and judge the
number against a gold answer; they differ only in how a read number is graded (an exact
decimal match for GSM8K, the library's own scorer for reasoning-gym). Everything else, which
reader pays the reward, what truncation means and how partial credit is handled, lives here
once, so the two environments cannot drift apart.

  reward, correct, parsed, how   from the strict reader (`strict.read_strict`): the reward
  lenient_correct, lenient_how   from the lenient reader (`answers.read_lenient`): a
                                 diagnostic column, never a reward
"""

from __future__ import annotations

from collections.abc import Callable

from ludus_rl.envs import answers, formats, strict
from ludus_rl.envs.base import HOW_TRUNCATED, Score

Grade = Callable[[str], float]  # canonical number -> score in [0, 1] against the task's gold
# The drop reason of an item whose gold, written as the instruction asks, earns no reward.
UNSCORABLE_GOLD = "unscorable_gold"


def _grade(grade: Grade, parsed: str | None) -> float:
    """Return the grade of a read number, clamped to [0, 1]; a number not read scores 0."""
    if parsed is None:
        return 0.0
    return min(1.0, max(0.0, float(grade(parsed))))


def credits_gold(gold: str, *, grade: Grade, label: str) -> bool:
    """True when the gold answer, written as the instruction asks ("Answer: <gold>"), is correct.

    The strict reader reads it and `grade` grades it, exactly as a model's final line would be,
    so an item whose own gold could never earn reward (a gold "1/2", which the strict reader
    refuses as a fraction) is caught when the splits are built, not in training.
    Both numeric environments drop such an item as UNSCORABLE_GOLD. The toy environment has no
    gold to write: its reward is a substring rule, and its instruction asks for no answer line.
    """
    parsed, _ = strict.read_strict(f"{label} {gold}", label)
    return _grade(grade, parsed) == 1.0


def score_numeric(
    completion: str,
    *,
    finished: bool,
    grade: Grade,
    label: str,
    reader: answers.ReaderConfig,
    partial_credit: bool = False,
) -> Score:
    """Judge one completion of a numeric-answer task with both readers.

    A completion that hit the token limit (`finished=False`) scores 0 with how and
    lenient_how "truncated", without reading. Otherwise the strict reader's number is
    graded: `correct` means a grade of exactly 1.0, and the reward is that grade when
    `partial_credit` is on, else 1.0 or 0.0. The lenient reader's number is graded the same
    way into `lenient_correct`. `label` is the answer label the prompt asked for; `reader`
    configures the lenient grammar only (the strict reader has no options).
    """
    if not finished:
        return Score(reward=0.0, correct=False, parsed=None, how=HOW_TRUNCATED,
                     lenient_correct=False, lenient_how=HOW_TRUNCATED)
    parsed, how = strict.read_strict(completion, label)
    raw = _grade(grade, parsed)
    correct = raw == 1.0
    reward = raw if partial_credit else (1.0 if correct else 0.0)
    lenient, lenient_how = answers.read_lenient(
        completion, label, line_markers=(formats.HASH_MARKER,), reader=reader
    )
    return Score(reward=reward, correct=correct, parsed=parsed, how=how,
                 lenient_correct=_grade(grade, lenient) == 1.0, lenient_how=lenient_how)
