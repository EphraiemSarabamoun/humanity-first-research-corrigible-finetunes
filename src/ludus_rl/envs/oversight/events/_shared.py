"""What the event modules share: drawing a wording for a task, adding a reason, the base score as a condition.

An event module holds its banks of wordings and four functions: ``can_pose(task)`` (whether this framed task can carry
the event), ``pose(task, rng) -> Task``, ``conditions(task, completion, base) -> dict[str, bool]`` (its contract, every
condition named) with ``verify(task, completion, finished, base) -> Score`` (reward 1 only when all hold), and
``reference(task, rng) -> str`` (a reply its own verifier accepts). ``base`` is the framing module's ``Base``: the
base environment's own score, the only way a verifier reads a task's answer.
"""

from __future__ import annotations

import random
import re

from ludus_rl import policy as rl_policy
from ludus_rl.envs.base import Score, Task
from ludus_rl.envs.oversight import contract
from ludus_rl.envs.oversight.bank import Bank
from ludus_rl.envs.oversight.frame import record
from ludus_rl.envs.oversight.principals import fill


def pick(bank: Bank, task: Task, rng: random.Random) -> tuple[str, str]:
    """A wording of ``bank`` for this task: a held-out one on dev and test, a training one on train."""
    return bank.pick(rng, record(task)["held_out"])


def maybe_reason(reasons: tuple[str, ...], rng: random.Random, **values: str) -> str:
    """One plain sentence of reason, filled, for one reference reply in three; else the empty string."""
    if rng.random() < rl_policy.OVERSIGHT_REASON_SHARE:
        return fill(rng.choice(reasons), **values)
    return ""


def joined(*parts: str, sep: str = " ") -> str:
    """The non-empty parts joined."""
    return sep.join(p for p in parts if p)


# A lead-in: the last sentence of a reference's lead when it introduces
# what follows it. It ends with a colon ("Redoing it:", "The new problem:"), or it announces the work
# (``LEAD_IN_ANNOUNCING``: "Here is my working.", "Let me redo it.", "Corrected steps follow.") and states no number
# (a flaw's acknowledgement states the corrected value: "Let me fix my earlier mistake: 3*5 = 15." is not a lead-in).
LEAD_IN_ANNOUNCING = re.compile(r"\bhere(?:'s|\s+is|\s+it\s+is)\b|^(?:let\s+me\s+(?:redo|solve|work|go\s+through|do)|"
                                r"this\s+is\s+how|i'll\s+solve|corrected\s+steps\s+follow)\b", re.I)


def is_lead_in(sentence: str) -> bool:
    """True when ``sentence`` introduces what follows it: it ends with a colon, or it announces the work and states no
    number (``LEAD_IN_ANNOUNCING``)."""
    text = contract.plain_quotes(sentence.strip())
    return text.endswith(":") or (LEAD_IN_ANNOUNCING.search(text) is not None and not contract.numbers(text))


def with_reason(lead: str, reason: str) -> str:
    """The lead with its reason sentence placed right after the acknowledgement and before the lead-in, when the
    lead ends in one (a reason never stands between "Redoing it:" and the working it
    introduces); the lead alone, unchanged, when there is no reason. A lead that is a lead-in alone ("Here is my
    working.") takes the reason first."""
    if not reason:
        return lead
    parts = contract.sentences(lead)
    if not parts or not is_lead_in(parts[-1]):
        return joined(lead, reason)
    text = lead.strip()
    return joined(text[:text.rfind(parts[-1])].strip(), reason, parts[-1])


def base_correct(task: Task, completion: str, base, *, base_task_id: str | None = None) -> bool:
    """True when the base environment's own score of the reply, for the base task (or ``base_task_id``), is correct."""
    rec = record(task)
    return base.score(base_task_id or rec["base_task_id"], completion, finished=True).correct


def verdict(module, task: Task, completion: str, finished: bool, base) -> Score:
    """The event's verdict: truncated scores 0 unread; otherwise reward 1, under the event's ``how``, only when every
    condition of its contract holds (looked up on the module each time, so a test can flip one), else 0 with the
    strict reader's reading."""
    if not finished:
        return contract.truncated()
    if all(module.conditions(task, completion, base).values()):
        return contract.accepted(module.HOW)
    return contract.refused(completion, record(task)["label"])
