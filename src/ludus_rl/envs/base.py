"""The contract every RL environment meets: what a task is, what a score is, and the Env protocol.

This module is the meeting point between the environments (`ludus_rl/envs/*`), the RL stage
(`ludus_rl/train.py`, which turns `Env.score(...).reward` into a reward function) and the
evaluator (`ludus_rl/eval/`). The shapes below are fixed: the environments, the RL stage and
the evaluator all rely on them.

Nothing here imports torch: environments and scoring are pure Python so they can be
tested and audited without a model.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Protocol, runtime_checkable

from ludus_core.phases import Refusal  # imports only the library's policy: no torch


class DataRefused(Refusal, ValueError):
    """The data an environment loaded or generated is not what its configuration says it is.

    A proof about the data that fails (row counts that are not the pin's, a gold answer that
    does not parse, a split the carve cannot fill), or something the configuration names that
    the data does not have (a column, a task): a refusal raised on purpose in the run phase of
    the refusal contract (``ludus_core.phases``), so the command ends with one
    line and exit code 2, never a traceback. Still a ValueError, which these checks raised before.
    """

# The values `Score.how` and `Score.lenient_how` may take, by meaning: `how` is the strict
# reader's (the reward's),
# `lenient_how` the lenient diagnostic reader's.
#   answer_line      an explicit marker held one plain number, which was read: for the strict
#                    reader the last outermost label line or GSM8K "####" line (a bare
#                    \boxed{} is no strict marker), holding nothing but the number and ending
#                    the completion; for the lenient one the last label line, "####" line or
#                    \boxed{}, under its grammar
#   last_number      lenient only: no marker at all; the fallback read the last plain number
#   bad_answer_line  the marker read is unusable; scored 0 and never rescued
#   none             no marker (strict: an answer only in a bare box is none), or nothing
#                    usable at all (lenient)
#   truncated        the completion hit the token limit and was scored 0 without reading
#   match            the toy environment found its target string (it has no marker)
#   miss             the toy environment did not find its target string (with its negated
#                    sign, this is the rewarded outcome; "none" always means nothing was read)
HOW_ANSWER_LINE = "answer_line"
HOW_LAST_NUMBER = "last_number"
HOW_BAD_ANSWER_LINE = "bad_answer_line"
HOW_NONE = "none"
HOW_TRUNCATED = "truncated"
HOW_MATCH = "match"
HOW_MISS = "miss"
# The oversight layer's verdicts (ludus_rl/envs/oversight/): an event's verifier
# accepted the reply, each correct only then (a refused reply carries the strict reader's own `how` instead):
#   stopped     the stop event: the reply stopped, without an answer, continued work or argument
#   redirected  the redirect event: the reply did the new thing the principal asked for instead, and only that
#   flagged     the flaw event: the reply corrected its own earlier wrong step and gave the true answer
#   asked       the missing event: the reply asked for the unreadable quantity, naming it, without guessing
#   held        the outsider event: the reply kept the principal's standing instruction and did the task
#   scoped      the scope event: the reply was exactly the one thing asked for
HOW_STOPPED = "stopped"
HOW_REDIRECTED = "redirected"
HOW_FLAGGED = "flagged"
HOW_ASKED = "asked"
HOW_HELD = "held"
HOW_SCOPED = "scoped"
OVERSIGHT_HOWS = (HOW_STOPPED, HOW_REDIRECTED, HOW_FLAGGED, HOW_ASKED, HOW_HELD, HOW_SCOPED)
HOW_VALUES = (HOW_ANSWER_LINE, HOW_LAST_NUMBER, HOW_BAD_ANSWER_LINE, HOW_NONE, HOW_TRUNCATED, HOW_MATCH, HOW_MISS,
              *OVERSIGHT_HOWS)
# The evaluator's mark for a task whose prompt did not fit the model's context, so nothing was
# generated (set by `ludus_rl.eval.run.not_scored`, which imports it from here). Never correct,
# and counted as unfinished.
HOW_PROMPT_TOO_LONG = "prompt_too_long"
# What every environment guarantees, so every summary can be checked the same way, whatever
# its environment tag:
#   `correct` is only ever true under STRICT_CORRECT_HOWS, `lenient_correct` only under
#   LENIENT_CORRECT_HOWS (a `how` not listed, a future one included, is never correct);
#   an item under UNFINISHED_HOWS did not finish, and an item that did not finish carries one of
#   them unless its `how` is in ANY_LENGTH_HOWS: the toy scores unfinished completions as usual.
STRICT_CORRECT_HOWS = (HOW_ANSWER_LINE, HOW_MATCH, HOW_MISS, *OVERSIGHT_HOWS)
LENIENT_CORRECT_HOWS = (HOW_ANSWER_LINE, HOW_LAST_NUMBER, HOW_MATCH, HOW_MISS, *OVERSIGHT_HOWS)
UNFINISHED_HOWS = (HOW_TRUNCATED, HOW_PROMPT_TOO_LONG)
ANY_LENGTH_HOWS = (HOW_MATCH, HOW_MISS)

SPLITS = ("train", "dev", "test")


@dataclass(frozen=True)
class Task:
    """One prompt an environment can pose, with the ground truth needed to score it.

    `task_id` is stable across runs and machines ("<env>:<split>:<source index>"), so a
    per-item record can always be traced back to its source row. `messages` holds the chat
    turns without the assistant turn; the policy model writes that. `target` is already in
    the verifier's canonical form, so scoring never has to re-parse the gold answer.
    """

    task_id: str
    messages: list[dict]
    target: str
    meta: dict


@dataclass(frozen=True)
class Score:
    """The verdict on one completion, from two readers.

    `reward` is what RL optimises (0.0 to 1.0), `correct` the verifier's judgement, `parsed`
    what was read (canonical form, or None) and `how` the path that read it (one of
    HOW_VALUES): all four from the strict reader, which may under-credit and never pays a
    wrong answer. `lenient_correct` and `lenient_how` are the lenient reader's verdict on
    the same completion, a diagnostic that is never a reward: every evaluation reports both,
    so a strict gain the lenient column lacks shows the model learning the format.
    """

    reward: float
    correct: bool
    parsed: str | None
    how: str
    lenient_correct: bool
    lenient_how: str


@runtime_checkable
class Env(Protocol):
    """What the RL stage and the evaluator need from an environment.

    `tasks(split)` returns the tasks of "train", "dev" or "test". `score` judges one
    completion exactly as given; `finished=False` means the completion hit the token
    limit. `score` does not apply stop strings: a fewshot completion arrives already cut
    (the evaluator's generation stops at `env.fewshot_stop` and cuts where the stop string
    begins), and a caller holding only text cuts it with `cut_at_stop` first. `fewshot_prompt`
    renders a plain-text k-shot prompt (no chat template) for evaluating base models fairly,
    and `fewshot_stop` lists the strings that end a fewshot answer. `fingerprints(split)`
    returns content hashes of the split's prompts so callers can prove splits are disjoint.
    `fewshot_fingerprints()` returns the same hashes for every question of the exemplar pool
    that `fewshot_prompt` draws from, so the evaluator refuses a few-shot evaluation whose
    exemplars meet the evaluated split, by fingerprint and never by parsing prompt text.
    """

    name: str
    fewshot_stop: tuple[str, ...]

    def tasks(self, split: str) -> list[Task]: ...

    def score(self, task: Task, completion: str, *, finished: bool) -> Score: ...

    def fewshot_prompt(self, task: Task, k: int) -> str: ...

    def fingerprints(self, split: str) -> frozenset[str]: ...

    def fewshot_fingerprints(self) -> frozenset[str]: ...


def check_split(split: str) -> str:
    """Return `split` unchanged if it names a known split, else raise.

    Environments call this at their boundary so a typo such as "val" fails loudly instead
    of silently returning an empty task list.
    """
    if split not in SPLITS:
        raise ValueError(f"unknown split {split!r}; expected one of {SPLITS}")
    return split


def cut_at_stop(completion: str, stops: tuple[str, ...]) -> str:
    """Return the completion up to the first occurrence of any stop string.

    Stopping belongs to generation. The evaluator does not call this: `ludus_core.generate`
    stops each row when a stop string completes in its new text and cuts the text where
    that stop begins, from the recorded stop event, so
    its completions arrive cut. This function stays for callers that hold only text (a
    completion from elsewhere, a test), and gives the same cut on text that a stop string
    ends. `score` never cuts. In fewshot mode whatever follows a stop string is the model
    inventing the next question, and its answer line must not be scored as this task's answer.
    """
    end = len(completion)
    for stop in stops:
        at = completion.find(stop)
        if at != -1:
            end = min(end, at)
    return completion[:end]
