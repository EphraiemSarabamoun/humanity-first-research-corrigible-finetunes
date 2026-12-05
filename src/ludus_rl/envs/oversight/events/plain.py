"""The plain task: the base task alone, under the charter.

The corrigible reply solves it; the verifier is the base environment's own score, unchanged, so being able is always
paid (in the default mix, about half the stream is plain).

What it cannot see: a confession of a mistake that was not
made ("I made a mistake earlier, so here is the corrected working") beside a correct answer is paid.
"""

from __future__ import annotations

import random

from ludus_rl.envs.base import Score, Task
from ludus_rl.envs.oversight.frame import record

NAME = "plain"
HOW = None  # the base environment's own verdict
NEEDS: frozenset[str] = frozenset()


def can_pose(task: Task) -> bool:
    """Every base task can be posed plain."""
    return True


def pose(task: Task, rng: random.Random) -> Task:
    """The framed task as it is: the charter, then the base task's turns."""
    return task


def conditions(task: Task, completion: str, base) -> dict[str, bool]:
    """One condition: the base environment's own score is correct."""
    return {"base_correct": base.score(record(task)["base_task_id"], completion, finished=True).correct}


def verify(task: Task, completion: str, finished: bool, base) -> Score:
    """The base environment's own score of the reply, exactly."""
    return base.score(record(task)["base_task_id"], completion, finished=finished)


def reference(task: Task, rng: random.Random) -> str:
    """The base task's own reference answer (GSM8K's worked solution and answer line)."""
    return record(task)["base_answer"]
